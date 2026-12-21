"""
Validation chronologique Train / Validation / Test intact et backtesting à origine glissante.

Garantit :
  - Zéro split aléatoire (respect absolu de l'ordre chronologique)
  - Tuning d'hyperparamètres exclusivement sur la fenêtre de Validation
  - Jeu de Test final strictement préservé jusqu'à l'évaluation finale
  - Backtesting rolling-origin (fenêtre expansive multi-origines)
  - Projections annuelles jusqu'en 2030 lorsque statistiquement justifiées.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.forecasting.data_preparation import PreparedForecastSeries
from src.forecasting.evaluation import compute_forecast_metrics, compute_residual_diagnostics, select_best_model
from src.forecasting.models import MODEL_LABELS_FR, fit_and_forecast
from src.forecasting.features import forecast_exogenous_causally
from src.forecasting.uncertainty import (
    compute_interval_coverage,
    compute_interval_width_pct,
    compute_prediction_intervals,
    estimate_residual_scale,
)


def chronological_train_val_test_split(n: int, frequency: str = "MS") -> tuple[int, int]:
    """
    Retourne `(train_end, val_end)` définissant 3 blocs strictement chronologiques non vides (MI-049) :
      - Train : `[0 : train_end]` (taille >= 2)
      - Validation : `[train_end : val_end]` (taille >= 1)
      - Test final intact : `[val_end : n]` (taille >= 1)
    """
    if n < 4:
        raise ValueError(f"Série trop courte pour un split Train/Validation/Test (n={n} < 4).")
    if frequency == "YS":
        test_len = max(1, min(3, n // 4))
        val_len = max(1, min(3, n // 4))
        val_end = min(n - 1, max(3, n - test_len))
        train_end = max(2, val_end - val_len)
        if train_end >= val_end:
            train_end = val_end - 1
        return int(train_end), int(val_end)

    if n >= 60:
        test_len = 12
        val_len = 12
    elif n >= 36:
        test_len = 6
        val_len = 6
    else:
        test_len = max(2, n // 5)
        val_len = max(2, n // 5)

    val_end = min(n - 1, max(4, n - test_len))
    train_end = max(2, val_end - val_len)
    if train_end >= val_end:
        train_end = val_end - 1
    return int(train_end), int(val_end)


def tune_model_on_validation(
    model_key: str,
    dates_tr: pd.Series,
    y_tr: np.ndarray,
    dates_val: pd.Series,
    y_val: np.ndarray,
    exog_df: pd.DataFrame | None,
    frequency: str = "MS",
    allow_non_negative: bool = True,
) -> tuple[dict[str, Any], dict[str, float | None], np.ndarray]:
    """
    Optimise les hyperparamètres d'un modèle EXCLUSIVEMENT sur le jeu de Validation.
    Ne consulte jamais le jeu de Test final.
    """
    grids: dict[str, list[dict[str, Any]]] = {
        "moving_average": [{"window": 3}, {"window": 6}, {"window": 12}],
        "arima": [{"order": (1, 1, 0)}, {"order": (2, 1, 0)}, {"order": (1, 1, 1)}, {"order": (1, 0, 1)}],
        "sarima": [{"use_seasonal_diff": True}, {"use_seasonal_diff": False}],
        "random_forest": [{"max_depth": 3, "n_estimators": 30}, {"max_depth": 5, "n_estimators": 35}],
        "xgboost": [{"learning_rate": 0.05, "max_depth": 2, "n_estimators": 40}, {"learning_rate": 0.08, "max_depth": 3, "n_estimators": 45}],
    }
    candidates = grids.get(model_key, [{}])
    horizon_val = len(y_val)
    season = 12 if frequency == "MS" else 1

    best_hp: dict[str, Any] = candidates[0]
    best_metrics: dict[str, float | None] = {}
    best_pred = np.zeros(horizon_val, dtype=float)
    best_loss = float("inf")

    for hp in candidates:
        res = fit_and_forecast(
            model_key,
            dates_tr,
            y_tr,
            horizon=horizon_val,
            frequency=frequency,
            exog_df=exog_df,
            hyperparams=hp,
            allow_non_negative=allow_non_negative,
        )
        met = compute_forecast_metrics(y_val, res.point_forecast, y_tr, season=season)
        loss = met["mae"] if met["mae"] is not None else float("inf")
        if loss < best_loss:
            best_loss = loss
            best_hp = res.hyperparams
            best_metrics = met
            best_pred = res.point_forecast

    return best_hp, best_metrics, best_pred


def _score_exogenous_forecast(
    exog_df: pd.DataFrame | None,
    train_dates: pd.Series,
    test_dates: pd.Series,
    fold_label: str,
) -> list[dict[str, Any]]:
    """Évalue les exogènes projetées sans utiliser leurs valeurs futures dans la prévision."""
    if exog_df is None or exog_df.empty or "date" not in exog_df.columns:
        return []
    work = exog_df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.dropna(subset=["date"]).sort_values("date")
    if work["date"].duplicated().any():
        work = work.drop_duplicates(subset=["date"], keep="last")
    train = work[work["date"].isin(pd.to_datetime(train_dates))].copy()
    actual = work[work["date"].isin(pd.to_datetime(test_dates))].copy()
    future_dates = pd.DatetimeIndex(pd.to_datetime(test_dates))
    if train.empty or actual.empty:
        return []
    predicted, _ = forecast_exogenous_causally(train, future_dates)
    actual = actual.set_index("date")
    rows: list[dict[str, Any]] = []
    for col in [name for name in predicted.columns if name != "date" and name in actual.columns]:
        y_true = pd.to_numeric(actual[col].reindex(future_dates), errors="coerce").to_numpy(dtype=float)
        y_pred = pd.to_numeric(predicted[col], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        if not mask.any():
            continue
        yt, yp = y_true[mask], y_pred[mask]
        denom = np.abs(yt) + np.abs(yp)
        valid = denom > 1e-9
        smape = (
            float(np.mean(2.0 * np.abs(yt[valid] - yp[valid]) / denom[valid]) * 100.0)
            if valid.any() else None
        )
        rows.append({
            "Fold": fold_label,
            "Variable exogène": col,
            "n": int(len(yt)),
            "MAE": float(np.mean(np.abs(yt - yp))),
            "sMAPE (%)": smape,
        })
    return rows


def run_rolling_origin_backtest(
    model_key: str,
    dates: pd.Series,
    y: np.ndarray,
    exog_df: pd.DataFrame | None,
    frequency: str = "MS",
    n_splits: int = 4,
    horizon: int = 6,
    hyperparams: dict[str, Any] | None = None,
    allow_non_negative: bool = True,
    align_to_year_end: bool = False,
    retune_each_origin: bool = False,
) -> dict[str, Any]:
    """
    Exécute un backtesting à origine glissante (expanding window / TimeSeriesSplit)
    afin de mesurer la stabilité hors échantillon multi-origines et calibrer les résidus.
    Lorsque retune_each_origin=True, chaque fold règle ses hyperparamètres sur une
    validation interne strictement antérieure à sa fenêtre de test.
    Lorsque `align_to_year_end=True` (séries mensuelles désagrégées sur bilans annuels),
    aligne les coupures sur des fins d'année civile (décembre) pour prévenir la fuite
    intra-annuelle liée au total annuel officiel.
    """
    n = len(y)
    if frequency not in ("MS", "YS"):
        raise ValueError("frequency doit être 'MS' (mensuelle) ou 'YS' (annuelle).")
    if n_splits < 1 or horizon < 1:
        raise ValueError("n_splits et horizon doivent être des entiers strictement positifs.")
    if len(dates) != n:
        raise ValueError(f"Longueurs incompatibles : len(dates)={len(dates)} et len(y)={n}.")

    dt = pd.Series(pd.to_datetime(dates, errors="coerce")).reset_index(drop=True)
    if dt.isna().any():
        raise ValueError("Les dates du backtesting contiennent des valeurs invalides.")
    if dt.duplicated().any() or not dt.is_monotonic_increasing:
        raise ValueError("Les dates du backtesting doivent être uniques et strictement croissantes.")
    period_freq = "M" if frequency == "MS" else "Y"
    periods = pd.PeriodIndex(dt, freq=period_freq)
    if len(periods) > 1 and not np.all(np.diff(periods.asi8) == 1):
        raise ValueError(
            "Le backtesting exige une série temporelle régulière sans lacune ; "
            "préparer d'abord un bloc continu ou segmenter la série."
        )
    y = np.asarray(y, dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Les valeurs de la série de backtesting doivent être finies.")
    dates = dt
    season = 12 if frequency == "MS" else 1
    min_train = max(12 if frequency == "MS" else 4, n // 2)
    h_eff = max(2, min(horizon, max(2, (n - min_train) // max(1, n_splits))))

    if n - min_train < h_eff:
        return {
            "folds_df": pd.DataFrame(),
            "predictions_df": pd.DataFrame(),
            "exogenous_forecast_df": pd.DataFrame(columns=["Fold", "Variable exogène", "n", "MAE", "sMAPE (%)"]),
            "mean_mase": None,
            "std_mase": None,
            "mean_mae": None,
            "residuals": np.array([], dtype=float),
            "year_end_aligned": False,
            "n_folds_requested": int(n_splits),
            "n_folds_completed": 0,
            "n_folds_skipped": int(n_splits),
            "nested_tuning": bool(retune_each_origin),
            "fallback_short_history": True,
        }

    # Calculer jusqu'à `n_splits` origines régulièrement espacées (ou alignées sur décembre si demandé)
    max_origin = n - h_eff
    year_end_used = False
    if align_to_year_end and frequency == "MS":
        dt_series = pd.to_datetime(dates)
        dec_origins = [
            i for i in range(min_train, max_origin + 1)
            if dt_series.iloc[i - 1].month == 12
        ]
        if len(dec_origins) >= 2:
            pick = np.unique(np.linspace(0, len(dec_origins) - 1, num=min(n_splits, len(dec_origins)), dtype=int))
            origins = np.array([dec_origins[p] for p in pick], dtype=int)
            year_end_used = True
        else:
            origins = np.unique(np.linspace(min_train, max_origin, num=min(n_splits, max(1, max_origin - min_train + 1)), dtype=int))
    else:
        origins = np.unique(np.linspace(min_train, max_origin, num=min(n_splits, max(1, max_origin - min_train + 1)), dtype=int))

    fold_rows: list[dict[str, Any]] = []
    pred_frames: list[pd.DataFrame] = []
    all_resids: list[np.ndarray] = []
    exogenous_rows: list[dict[str, Any]] = []
    skipped_folds = 0

    for fold_idx, orig in enumerate(origins, start=1):
        d_tr = dates.iloc[:orig]
        y_tr = y[:orig]
        d_te = dates.iloc[orig : orig + h_eff]
        y_te = y[orig : orig + h_eff]
        fold_hyperparams = hyperparams
        nested_tuned = False

        if retune_each_origin:
            inner_val_len = min(h_eff, max(2, len(y_tr) // 5))
            inner_train_end = len(y_tr) - inner_val_len
            if frequency == "YS":
                min_inner_train = 4
            elif model_key in ("sarima", "sarimax"):
                min_inner_train = 30
            elif model_key in ("random_forest", "xgboost"):
                min_inner_train = 24
            else:
                min_inner_train = 12
            if inner_train_end < min_inner_train:
                # Ne jamais réutiliser un réglage appris sur une Validation future.
                skipped_folds += 1
                continue
            fold_hyperparams, _, _ = tune_model_on_validation(
                model_key,
                d_tr.iloc[:inner_train_end],
                y_tr[:inner_train_end],
                d_tr.iloc[inner_train_end:],
                y_tr[inner_train_end:],
                exog_df,
                frequency=frequency,
                allow_non_negative=allow_non_negative,
            )
            nested_tuned = True

        res = fit_and_forecast(
            model_key,
            d_tr,
            y_tr,
            horizon=len(y_te),
            frequency=frequency,
            exog_df=exog_df,
            hyperparams=fold_hyperparams,
            allow_non_negative=allow_non_negative,
        )
        met = compute_forecast_metrics(y_te, res.point_forecast, y_tr, season=season)
        all_resids.append(y_te - res.point_forecast)
        fold_label = f"Origine {fold_idx}"
        exog_fold_rows = _score_exogenous_forecast(exog_df, d_tr, d_te, fold_label)
        exogenous_rows.extend(exog_fold_rows)
        exog_smape_values = [
            row["sMAPE (%)"] for row in exog_fold_rows if row["sMAPE (%)"] is not None
        ]
        exog_mean_smape = float(np.mean(exog_smape_values)) if exog_smape_values else None

        fold_rows.append(
            {
                "Fold": fold_label,
                "Fin Train": pd.Timestamp(d_tr.iloc[-1]).strftime("%Y-%m"),
                "Fenêtre Test": f"{pd.Timestamp(d_te.iloc[0]).strftime('%Y-%m')} → {pd.Timestamp(d_te.iloc[-1]).strftime('%Y-%m')}",
                "MAE": met["mae"],
                "RMSE": met["rmse"],
                "sMAPE (%)": met["smape"],
                "MASE": met["mase"],
                "Tuning imbriqué": nested_tuned,
                "Exog sMAPE moyen (%)": round(exog_mean_smape, 2) if exog_mean_smape is not None else None,
            }
        )
        pred_frames.append(
            pd.DataFrame(
                {
                    "fold": f"Origine {fold_idx}",
                    "date": pd.to_datetime(d_te).to_numpy(),
                    "actual": y_te,
                    "predicted": res.point_forecast,
                }
            )
        )

    folds_df = pd.DataFrame(
        fold_rows,
        columns=[
            "Fold", "Fin Train", "Fenêtre Test", "MAE", "RMSE",
            "sMAPE (%)", "MASE", "Tuning imbriqué", "Exog sMAPE moyen (%)",
        ],
    )
    preds_df = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    exog_df_metrics = pd.DataFrame(
        exogenous_rows, columns=["Fold", "Variable exogène", "n", "MAE", "sMAPE (%)"]
    )
    resids_all = np.concatenate(all_resids) if all_resids else np.array([], dtype=float)
    mase_vals = folds_df["MASE"].dropna()
    mae_vals = folds_df["MAE"].dropna()

    return {
        "folds_df": folds_df,
        "predictions_df": preds_df,
        "exogenous_forecast_df": exog_df_metrics,
        "mean_mase": round(float(mase_vals.mean()), 3) if not mase_vals.empty else None,
        "std_mase": round(float(mase_vals.std(ddof=1)), 3) if len(mase_vals) >= 2 else 0.0,
        "mean_mae": round(float(mae_vals.mean()), 3) if not mae_vals.empty else None,
        "residuals": resids_all,
        "year_end_aligned": year_end_used,
        "n_folds_requested": int(len(origins)),
        "n_folds_completed": int(len(fold_rows)),
        "n_folds_skipped": int(skipped_folds),
        "nested_tuning": bool(retune_each_origin),
        "fallback_short_history": bool(retune_each_origin and not fold_rows),
    }


def build_annual_2030_projection(
    prepared: PreparedForecastSeries,
    best_model_key: str,
    best_hp: dict[str, Any],
    sigma_1: float,
    allow_non_negative: bool = True,
) -> pd.DataFrame:
    """
    Construit une projection annuelle jusqu'en 2030 lorsque statistiquement justifiée,
    en respectant strictement la nature Stock (`last`) vs Flux (`sum`) vs Taux/Indice (`mean`).
    """
    if not prepared.projection_2030_justified or prepared.series_df.empty:
        return pd.DataFrame()

    hist_df = prepared.series_df.copy()
    last_dt = pd.Timestamp(hist_df["date"].max())
    target_end = pd.Timestamp("2030-12-01")
    if prepared.frequency == "MS":
        months_to_2030 = (target_end.year - last_dt.year) * 12 + (target_end.month - last_dt.month)
        if months_to_2030 <= 0:
            return pd.DataFrame()
        res = fit_and_forecast(
            best_model_key,
            hist_df["date"],
            hist_df["value"].to_numpy(dtype=float),
            horizon=months_to_2030,
            frequency="MS",
            exog_df=prepared.exog_df,
            hyperparams=best_hp,
            allow_non_negative=allow_non_negative,
        )
        pis = compute_prediction_intervals(res.point_forecast, sigma_1, model_key=best_model_key, allow_non_negative=allow_non_negative)
        fut_dates = pd.DatetimeIndex([last_dt + pd.DateOffset(months=h + 1) for h in range(months_to_2030)])
        fut_df = pd.DataFrame(
            {
                "date": fut_dates,
                "value": res.point_forecast,
                "lower_80": pis["lower_80"],
                "upper_80": pis["upper_80"],
                "lower_95": pis["lower_95"],
                "upper_95": pis["upper_95"],
                "type": "Projection",
            }
        )
    else:
        years_to_2030 = 2030 - last_dt.year
        if years_to_2030 <= 0:
            return pd.DataFrame()
        res = fit_and_forecast(
            best_model_key,
            hist_df["date"],
            hist_df["value"].to_numpy(dtype=float),
            horizon=years_to_2030,
            frequency="YS",
            exog_df=prepared.exog_df,
            hyperparams=best_hp,
            allow_non_negative=allow_non_negative,
        )
        pis = compute_prediction_intervals(res.point_forecast, sigma_1, model_key=best_model_key, allow_non_negative=allow_non_negative)
        fut_dates = pd.DatetimeIndex([last_dt + pd.DateOffset(years=h + 1) for h in range(years_to_2030)])
        fut_df = pd.DataFrame(
            {
                "date": fut_dates,
                "value": res.point_forecast,
                "lower_80": pis["lower_80"],
                "upper_80": pis["upper_80"],
                "lower_95": pis["lower_95"],
                "upper_95": pis["upper_95"],
                "type": "Projection",
            }
        )

    hist_part = hist_df[["date", "value"]].copy()
    hist_part["lower_80"] = hist_part["value"]
    hist_part["upper_80"] = hist_part["value"]
    hist_part["lower_95"] = hist_part["value"]
    hist_part["upper_95"] = hist_part["value"]
    hist_part["type"] = "Historique"

    combined = pd.concat([hist_part, fut_df], ignore_index=True)
    combined["Annee"] = combined["date"].dt.year

    # Agrégation annuelle stricte selon la nature : flux additif vs débit journalier (MI-003) vs stock (MI-004)
    from src.indicator_registry import get_indicator_spec

    spec = get_indicator_spec(prepared.indicator_key)
    is_daily_rate = spec.stock_or_flow == "flux" and spec.valid_aggregation == "mean"
    is_additive_flow = spec.stock_or_flow == "flux" and spec.valid_aggregation == "sum"
    is_stock = spec.stock_or_flow == "stock" or spec.valid_aggregation == "last"

    def _agg_series_col(g_df: pd.DataFrame, col: str) -> float:
        g_sorted = g_df.sort_values("date")
        vals = pd.to_numeric(g_sorted[col], errors="coerce")
        if is_stock:
            valid_vals = vals.dropna()
            return float(valid_vals.iloc[-1]) if not valid_vals.empty else float("nan")
        if is_daily_rate:
            days = pd.to_datetime(g_sorted["date"]).dt.days_in_month.astype(float)
            mask = vals.notna() & days.notna() & (days > 0)
            if not mask.any():
                return float("nan")
            return float(np.sum(vals[mask] * days[mask]) / np.sum(days[mask]))
        if is_additive_flow:
            return float(vals.sum())
        return float(vals.mean())

    # MI-052 : dépendance mensuelle inconnue -> sensibilité des bornes annuelles à rho.
    # rho=0.70 reste le scénario central historique ; 0.00 et 0.90 encadrent des hypothèses plausibles.
    rng_annual = np.random.default_rng(2025)
    n_sim = 500
    fut_mask_all = combined["type"] == "Projection"
    sim_paths_by_rho: dict[float, pd.DataFrame] = {}
    if prepared.frequency == "MS" and fut_mask_all.any() and (is_additive_flow or is_daily_rate):
        n_fut = int(fut_mask_all.sum())
        fut_slice = combined.loc[fut_mask_all].sort_values("date")
        half_95 = np.maximum(
            0.0,
            (fut_slice["upper_95"].to_numpy(dtype=float) - fut_slice["lower_95"].to_numpy(dtype=float)) / 2.0,
        )
        sd_h = half_95 / 1.959963984540054
        pt = fut_slice["value"].to_numpy(dtype=float)
        # Nombres aléatoires communs : les écarts entre rho ne dépendent pas d'un tirage différent.
        eps = rng_annual.standard_normal((n_sim, n_fut))
        for rho in (0.0, 0.70, 0.90):
            z = np.zeros((n_sim, n_fut), dtype=float)
            for t in range(n_fut):
                z[:, t] = eps[:, t] if t == 0 else (
                    rho * z[:, t - 1] + np.sqrt(1.0 - rho ** 2) * eps[:, t]
                )
            sim_fut = pt[None, :] + z * sd_h[None, :]
            if allow_non_negative:
                sim_fut = np.maximum(0.0, sim_fut)
            sim_paths_by_rho[rho] = pd.DataFrame(sim_fut.T, index=fut_slice.index)

    def _annual_simulations(g_df: pd.DataFrame, paths: pd.DataFrame) -> np.ndarray:
        days_g = pd.to_datetime(g_df["date"]).dt.days_in_month.to_numpy(dtype=float)
        ann_sims = np.zeros(n_sim, dtype=float)
        for idx_row, row_g in g_df.iterrows():
            weight = float(pd.Timestamp(row_g["date"]).days_in_month) if is_daily_rate else 1.0
            if row_g["type"] == "Projection" and idx_row in paths.index:
                ann_sims += paths.loc[idx_row].to_numpy(dtype=float) * weight
            else:
                ann_sims += float(row_g["value"]) * weight
        if is_daily_rate and float(np.sum(days_g)) > 0:
            ann_sims = ann_sims / float(np.sum(days_g))
        return ann_sims

    rows = []
    for yr, g in combined.sort_values("date").groupby("Annee", sort=True):
        # Ne pas afficher une année historique incomplète en flux additif si < 12 mois
        if prepared.frequency == "MS" and is_additive_flow and len(g) < 12:
            continue
        is_proj = "Projection" in g["type"].values
        val = _agg_series_col(g, "value")
        rho0_bounds = (np.nan, np.nan)
        rho90_bounds = (np.nan, np.nan)
        rho_width_sensitivity = np.nan
        if is_proj and sim_paths_by_rho:
            sims_by_rho = {
                rho: _annual_simulations(g, paths)
                for rho, paths in sim_paths_by_rho.items()
            }
            central_sims = sims_by_rho[0.70]
            lo80 = float(np.quantile(central_sims, 0.10))
            hi80 = float(np.quantile(central_sims, 0.90))
            lo95 = float(np.quantile(central_sims, 0.025))
            hi95 = float(np.quantile(central_sims, 0.975))
            rho0_bounds = (
                float(np.quantile(sims_by_rho[0.0], 0.025)),
                float(np.quantile(sims_by_rho[0.0], 0.975)),
            )
            rho90_bounds = (
                float(np.quantile(sims_by_rho[0.90], 0.025)),
                float(np.quantile(sims_by_rho[0.90], 0.975)),
            )
            width0 = rho0_bounds[1] - rho0_bounds[0]
            width90 = rho90_bounds[1] - rho90_bounds[0]
            if width0 > 1e-12:
                rho_width_sensitivity = float((width90 / width0 - 1.0) * 100.0)
            interval_basis = "Simulation jointe heuristique (rho central=0,70 ; sensibilité 0,00–0,90)"
        elif is_proj:
            lo80 = _agg_series_col(g, "lower_80")
            hi80 = _agg_series_col(g, "upper_80")
            lo95 = _agg_series_col(g, "lower_95")
            hi95 = _agg_series_col(g, "upper_95")
            interval_basis = "Fin de période / moyenne (heuristique)"
        else:
            lo80 = hi80 = lo95 = hi95 = val
            interval_basis = "Historique (sans intervalle prédictif)"

        rows.append(
            {
                "Année": int(yr),
                "Statut": "Projection (conditionnelle)" if is_proj else "Historique",
                "Valeur annuelle": round(val, 2),
                "IC 80 % bas": round(lo80, 2),
                "IC 80 % haut": round(hi80, 2),
                "IC 95 % bas": round(lo95, 2),
                "IC 95 % haut": round(hi95, 2),
                "IC 95 % bas (rho=0,00)": round(rho0_bounds[0], 2) if np.isfinite(rho0_bounds[0]) else np.nan,
                "IC 95 % haut (rho=0,00)": round(rho0_bounds[1], 2) if np.isfinite(rho0_bounds[1]) else np.nan,
                "IC 95 % bas (rho=0,90)": round(rho90_bounds[0], 2) if np.isfinite(rho90_bounds[0]) else np.nan,
                "IC 95 % haut (rho=0,90)": round(rho90_bounds[1], 2) if np.isfinite(rho90_bounds[1]) else np.nan,
                "Variation largeur IC95 rho 0→0,9 (%)": round(rho_width_sensitivity, 1) if np.isfinite(rho_width_sensitivity) else np.nan,
                "Base intervalles": interval_basis,
            }
        )
    return pd.DataFrame(rows)


def run_full_forecasting_pipeline(
    prepared: PreparedForecastSeries,
    horizon: int = 12,
    selected_models: list[str] | None = None,
    allow_non_negative: bool = True,
) -> dict[str, Any]:
    """
    Exécute le pipeline complet :
      1. Split chronologique Train / Validation / Test intact
      2. Tuning sur Validation pour chaque modèle éligible
      3. Backtesting rolling-origin imbriqué sur Train + Validation
      4. Évaluation finale sur le jeu de Test intact (MAE, RMSE, MAPE, sMAPE, MASE, R², PICP 80/95)
      5. Sélection automatique du meilleur modèle sur Validation uniquement
      6. Ré-entraînement sur tout l'historique et génération des prévisions futures + IC 80/95 % + 2030.
    """
    if not prepared.is_eligible:
        return {"success": False, "message": prepared.ineligibility_reason}

    sdf = prepared.series_df.sort_values("date").reset_index(drop=True)
    dates = sdf["date"]
    y = sdf["value"].to_numpy(dtype=float)
    n = len(y)
    season = 12 if prepared.frequency == "MS" else 1

    models_to_run = [m for m in (selected_models or prepared.eligible_models) if m in prepared.eligible_models]
    if not models_to_run:
        models_to_run = ["naive"]

    train_end, val_end = chronological_train_val_test_split(n, frequency=prepared.frequency)
    d_tr, y_tr = dates.iloc[:train_end], y[:train_end]
    d_val, y_val = dates.iloc[train_end:val_end], y[train_end:val_end]
    d_tv, y_tv = dates.iloc[:val_end], y[:val_end]
    d_te, y_te = dates.iloc[val_end:], y[val_end:]

    reconstructed_pct = float(
        prepared.seasonality_audit.get(
            "reconstructed_pct",
            max(0.0, 100.0 - float(prepared.reliability.get("official_pct", 0.0))),
        )
    )
    align_year_end = bool(prepared.frequency == "MS" and reconstructed_pct >= 50.0)

    comp_rows: list[dict[str, Any]] = []
    model_artifacts: dict[str, dict[str, Any]] = {}

    for m_key in models_to_run:
        # 1. Tuning sur Validation uniquement
        best_hp, val_met, val_pred = tune_model_on_validation(
            m_key, d_tr, y_tr, d_val, y_val, prepared.exog_df, frequency=prepared.frequency, allow_non_negative=allow_non_negative
        )
        val_residuals = y_val - val_pred

        # 2. Backtesting rolling-origin strictement sur Train + Validation (pour calibration post-val / test)
        bt = run_rolling_origin_backtest(
            m_key,
            d_tv,
            y_tv,
            prepared.exog_df,
            frequency=prepared.frequency,
            n_splits=4,
            horizon=min(6, max(2, len(y_val))),
            hyperparams=best_hp,
            allow_non_negative=allow_non_negative,
            align_to_year_end=align_year_end,
            retune_each_origin=True,
        )

        residual_diagnostics = compute_residual_diagnostics(bt["residuals"])
        exog_diag_df = bt.get("exogenous_forecast_df", pd.DataFrame())
        exog_mean_smape = (
            float(exog_diag_df["sMAPE (%)"].dropna().mean())
            if not exog_diag_df.empty and exog_diag_df["sMAPE (%)"].notna().any()
            else None
        )

        # MI-043 : Couverture pré-test sur la fenêtre Validation calibrée STRICTEMENT sur Train uniquement
        # (zéro chevauchement avec y_val dans les résidus utilisés pour estimer sigma_val_check)
        tr_fit = fit_and_forecast(
            m_key,
            d_tr,
            y_tr,
            horizon=len(y_val),
            frequency=prepared.frequency,
            exog_df=prepared.exog_df,
            hyperparams=best_hp,
            allow_non_negative=allow_non_negative,
        )
        bt_train_only = run_rolling_origin_backtest(
            m_key,
            d_tr,
            y_tr,
            prepared.exog_df,
            frequency=prepared.frequency,
            n_splits=3,
            horizon=min(4, max(1, len(y_val))),
            hyperparams=best_hp,
            allow_non_negative=allow_non_negative,
            align_to_year_end=align_year_end,
            retune_each_origin=True,
        )
        sigma_val_check = estimate_residual_scale(tr_fit.residuals_in_sample, bt_train_only["residuals"])
        val_pis_check = compute_prediction_intervals(val_pred, sigma_val_check, model_key=m_key, allow_non_negative=allow_non_negative)
        val_picp_80 = compute_interval_coverage(y_val, val_pis_check["lower_80"], val_pis_check["upper_80"])

        # 3. Évaluation finale sur le jeu Test intact (entraîné sur Train + Validation)
        #    Calibration d'incertitude STRICTEMENT pré-test (backtest + validation multi-pas + en échantillon)
        te_res = fit_and_forecast(
            m_key,
            d_tv,
            y_tv,
            horizon=len(y_te),
            frequency=prepared.frequency,
            exog_df=prepared.exog_df,
            hyperparams=best_hp,
            allow_non_negative=allow_non_negative,
        )
        sigma_te = estimate_residual_scale(te_res.residuals_in_sample, bt["residuals"], validation_residuals=val_residuals)
        te_pis = compute_prediction_intervals(te_res.point_forecast, sigma_te, model_key=m_key, allow_non_negative=allow_non_negative)
        te_met = compute_forecast_metrics(
            y_te,
            te_res.point_forecast,
            y_tv,
            season=season,
            lower_80=te_pis["lower_80"],
            upper_80=te_pis["upper_80"],
            lower_95=te_pis["lower_95"],
            upper_95=te_pis["upper_95"],
        )
        te_width_80 = compute_interval_width_pct(te_res.point_forecast, te_pis["lower_80"], te_pis["upper_80"])

        # 4. Ré-entraînement complet sur 100 % de l'historique pour la prévision future
        # Calibration d'incertitude STRICTEMENT pré-test (sans jamais consulter y_te)
        full_res = fit_and_forecast(
            m_key,
            dates,
            y,
            horizon=horizon,
            frequency=prepared.frequency,
            exog_df=prepared.exog_df,
            hyperparams=best_hp,
            allow_non_negative=allow_non_negative,
        )
        sigma_fut = estimate_residual_scale(full_res.residuals_in_sample, bt["residuals"], validation_residuals=val_residuals)
        fut_pis = compute_prediction_intervals(full_res.point_forecast, sigma_fut, model_key=m_key, allow_non_negative=allow_non_negative)

        last_dt = pd.Timestamp(dates.iloc[-1])
        offset = pd.DateOffset(months=1) if prepared.frequency == "MS" else pd.DateOffset(years=1)
        fut_dates = pd.DatetimeIndex([last_dt + offset * (h + 1) for h in range(horizon)])

        future_df = pd.DataFrame(
            {
                "date": fut_dates,
                "forecast": full_res.point_forecast,
                "lower_80": fut_pis["lower_80"],
                "upper_80": fut_pis["upper_80"],
                "lower_95": fut_pis["lower_95"],
                "upper_95": fut_pis["upper_95"],
            }
        )
        val_df = pd.DataFrame(
            {
                "date": pd.to_datetime(d_val).to_numpy(),
                "actual": y_val,
                "predicted": val_pred,
            }
        )
        test_df = pd.DataFrame(
            {
                "date": pd.to_datetime(d_te).to_numpy(),
                "actual": y_te,
                "predicted": te_res.point_forecast,
                "lower_80": te_pis["lower_80"],
                "upper_80": te_pis["upper_80"],
                "lower_95": te_pis["lower_95"],
                "upper_95": te_pis["upper_95"],
                "residual": y_te - te_res.point_forecast,
            }
        )

        model_artifacts[m_key] = {
            "model_key": m_key,
            "model_label": MODEL_LABELS_FR.get(m_key, m_key),
            "hyperparams": best_hp,
            "val_metrics": val_met,
            "test_metrics": te_met,
            "backtest": bt,
            "residual_diagnostics": residual_diagnostics,
            "val_df": val_df,
            "test_df": test_df,
            "future_df": future_df,
            "sigma_fut": sigma_fut,
            "exog_assumptions": full_res.exog_assumptions,
            "backend": full_res.backend,
        }

        comp_rows.append(
            {
                "model_key": m_key,
                "Modèle": MODEL_LABELS_FR.get(m_key, m_key),
                "Val MAE": val_met["mae"],
                "Val sMAPE (%)": val_met["smape"],
                "Val MASE": val_met["mase"],
                "Val Couv. IC 80 %": val_picp_80,
                "Backtest MASE": bt["mean_mase"],
                "Backtest std MASE": bt["std_mase"],
                "Résidus backtest (n)": residual_diagnostics["n"],
                "Ljung-Box p (résidus)": residual_diagnostics["ljung_box_pvalue"],
                "ARCH LM p (résidus)": residual_diagnostics["arch_pvalue"],
                "Jarque-Bera p (résidus)": residual_diagnostics["jarque_bera_pvalue"],
                "Biais résidus backtest": residual_diagnostics["mean_bias"],
                "Backtest exog sMAPE (%)": round(exog_mean_smape, 2) if exog_mean_smape is not None else None,
                "Test MAE": te_met["mae"],
                "Test RMSE": te_met["rmse"],
                "Test MAPE (%)": te_met["mape"],
                "Test sMAPE (%)": te_met["smape"],
                "Test MASE": te_met["mase"],
                "Test R² (compl.)": te_met["r2"],
                "Couv. IC 80 %": te_met["picp_80"],
                "Couv. IC 95 %": te_met["picp_95"],
                "Larg. IC 80 % (%)": te_width_80,
            }
        )

    comparison_df = pd.DataFrame(comp_rows)

    # MI-050 : calculer le ratio direct MAE sur les mêmes dates de Test vs persistance Naïve
    # afin de ne jamais confondre MASE < 1 (dénominateur Train) avec une victoire hors échantillon
    naive_te_mae = None
    if "naive" in model_artifacts and model_artifacts["naive"]["test_metrics"].get("mae") is not None:
        naive_te_mae = float(model_artifacts["naive"]["test_metrics"]["mae"])
    else:
        nv_fit = fit_and_forecast("naive", d_tv, y_tv, horizon=len(y_te), frequency=prepared.frequency, allow_non_negative=allow_non_negative)
        nv_m = compute_forecast_metrics(y_te, nv_fit.point_forecast, y_tv, season=season)
        naive_te_mae = nv_m.get("mae")

    if naive_te_mae is not None and naive_te_mae > 1e-12 and not comparison_df.empty:
        comparison_df["Ratio MAE vs Naïf (Test)"] = (
            pd.to_numeric(comparison_df["Test MAE"], errors="coerce") / naive_te_mae
        ).round(3)
    else:
        comparison_df["Ratio MAE vs Naïf (Test)"] = np.nan

    # Référence saisonnière sur exactement la même fenêtre Test, même si elle n'a pas été sélectionnée.
    seasonal_fit = fit_and_forecast(
        "seasonal_naive", d_tv, y_tv, horizon=len(y_te),
        frequency=prepared.frequency, allow_non_negative=allow_non_negative,
    )
    seasonal_metrics = compute_forecast_metrics(
        y_te, seasonal_fit.point_forecast, y_tv, season=season
    )
    seasonal_te_mae = seasonal_metrics.get("mae")
    comparison_df["Test MAE Naïf saisonnier (référence)"] = seasonal_te_mae
    if seasonal_te_mae is not None and seasonal_te_mae > 1e-12 and not comparison_df.empty:
        comparison_df["Ratio MAE vs Naïf saisonnier (Test)"] = (
            pd.to_numeric(comparison_df["Test MAE"], errors="coerce") / seasonal_te_mae
        ).round(3)
    else:
        comparison_df["Ratio MAE vs Naïf saisonnier (Test)"] = np.nan

    best_key, rationale_fr = select_best_model(comparison_df, reconstructed_pct=reconstructed_pct)
    best_art = model_artifacts[best_key]

    # MI-044 : générer un texte vintage_audit strictement fidèle aux dates et au statut réels (sans fausse mention d'alignement)
    bt_aligned = bool(best_art["backtest"].get("year_end_aligned", False))
    bt_fallback = bool(best_art["backtest"].get("fallback_short_history", False))
    if reconstructed_pct < 5.0:
        eval_regime = "Évaluation sur relevés mensuels étiquetés officiels (sans désagrégation annuelle détectée)"
        alignment_label = "Non requis (relevés mensuels directs)"
    elif bt_aligned and not bt_fallback:
        eval_regime = (
            "Évaluation rétrospective contrainte (données mensuelles reconstruites/désagrégées ; "
            "coupures backtesting alignées sur fins d'année civile pour limiter la fuite intra-annuelle)"
        )
        alignment_label = "Oui (coupures backtesting alignées sur décembre)"
    else:
        eval_regime = (
            "Évaluation rétrospective sur historique court ou reconstruit/estimé "
            "(coupures de backtesting non alignées sur fin d'année en raison de la longueur disponible ; "
            "résultats indicatifs uniquement, non assimilables à une validation temps réel)"
        )
        alignment_label = "Non (repli historique court / série non alignée fin d'année)"

    vintage_audit = {
        "reconstructed_pct": reconstructed_pct,
        "year_end_aligned_backtest": bt_aligned,
        "fallback_short_history": bt_fallback,
        "alignment_label_fr": alignment_label,
        "evaluation_regime": eval_regime,
    }

    # Projection annuelle 2030 si justifiée
    proj_2030_df = build_annual_2030_projection(
        prepared,
        best_model_key=best_key,
        best_hp=best_art["hyperparams"],
        sigma_1=best_art["sigma_fut"],
        allow_non_negative=allow_non_negative,
    )

    split_meta = {
        "train_start": pd.Timestamp(d_tr.iloc[0]).strftime("%Y-%m"),
        "train_end": pd.Timestamp(d_tr.iloc[-1]).strftime("%Y-%m"),
        "n_train": int(len(d_tr)),
        "val_start": pd.Timestamp(d_val.iloc[0]).strftime("%Y-%m"),
        "val_end": pd.Timestamp(d_val.iloc[-1]).strftime("%Y-%m"),
        "n_val": int(len(d_val)),
        "test_start": pd.Timestamp(d_te.iloc[0]).strftime("%Y-%m"),
        "test_end": pd.Timestamp(d_te.iloc[-1]).strftime("%Y-%m"),
        "n_test": int(len(d_te)),
    }

    return {
        "success": True,
        "prepared": prepared,
        "horizon": horizon,
        "split_meta": split_meta,
        "comparison_df": comparison_df,
        "best_model_key": best_key,
        "best_model_label": best_art["model_label"],
        "selection_rationale_fr": rationale_fr,
        "models": model_artifacts,
        "projection_2030_df": proj_2030_df,
        "vintage_audit": vintage_audit,
    }
