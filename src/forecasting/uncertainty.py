"""
Quantification de l'incertitude prédictive et sensibilité aux données reconstruites.

Calcule :
  - Intervalles heuristiques à 80 % et 95 % construits à partir d'une échelle résiduelle
    pré-test et d'un élargissement dépendant de l'horizon h (couverture non garantie)
  - Couverture empirique des intervalles de prévision (PICP 80 % et PICP 95 %)
  - Analyse de sensibilité aux modes de fiabilité (Officiel seul vs Mixte vs Complet).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.forecasting.data_preparation import prepare_forecast_series
from src.forecasting.models import fit_and_forecast

Z_80 = 1.28155
Z_95 = 1.95996


def estimate_residual_scale(
    in_sample_residuals: np.ndarray,
    backtest_residuals: np.ndarray | None = None,
    validation_residuals: np.ndarray | None = None,
    gamma: float = 0.45,
) -> float:
    """
    Estime une échelle résiduelle heuristique pré-test en combinant des résidus de
    backtesting, de validation et d'ajustement. Ce calcul n'est PAS une calibration
    conformelle : les résidus de validation peuvent avoir servi au tuning des hyperparamètres,
    et les hypothèses de normalité / indépendance ne sont pas vérifiées ici.
    Le jeu de Test final n'est jamais consulté.
    """
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma doit être un réel fini strictement positif.")

    scales: list[float] = []

    if backtest_residuals is not None and len(backtest_residuals) >= 6:
        bt = np.asarray(backtest_residuals, dtype=float)
        bt = bt[np.isfinite(bt)]
        if len(bt) >= 6:
            bt_rms = float(np.sqrt(np.mean(bt ** 2)))
            bt_mad = float(1.4826 * np.median(np.abs(bt)))
            scales.append(0.6 * bt_rms + 0.4 * bt_mad)

    if validation_residuals is not None and len(validation_residuals) >= 3:
        vr = np.asarray(validation_residuals, dtype=float)
        mask_v = np.isfinite(vr)
        if int(mask_v.sum()) >= 3:
            h_idx = np.arange(1, len(vr) + 1, dtype=float)[mask_v]
            # Normaliser l'erreur à l'horizon h vers l'échelle à 1 pas
            norm_vr = vr[mask_v] / (h_idx ** gamma)
            v_rms = float(np.sqrt(np.mean(norm_vr ** 2)))
            v_q80 = float(np.quantile(np.abs(norm_vr), 0.80) / Z_80)
            scales.append(0.55 * v_rms + 0.45 * v_q80)

    ins = np.asarray(in_sample_residuals, dtype=float)
    ins = ins[np.isfinite(ins)]
    if len(ins) > 12:
        ins = ins[min(6, len(ins) // 5) :]
    ins_scale = 0.0
    if len(ins) >= 3:
        std_val = float(np.std(ins, ddof=1))
        mad_val = float(1.4826 * np.median(np.abs(ins - np.median(ins))))
        ins_scale = float(0.5 * std_val + 0.5 * mad_val) if mad_val > 1e-12 else std_val

    if not scales:
        return ins_scale

    # Prendre le maximum pondéré (évite qu'un backtest artificiellement plat sur profil répété écrase l'erreur de validation)
    pretest_scale = float(max(np.mean(scales), 0.80 * np.max(scales)))
    if ins_scale > 0:
        return float(max(pretest_scale, 0.50 * ins_scale))
    return pretest_scale


def compute_interval_width_pct(
    point_forecast: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float | None:
    """Calcule la largeur relative moyenne de l'intervalle `(upper - lower) / |point_forecast|` en %."""
    pf = np.asarray(point_forecast, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if pf.ndim != 1 or lo.ndim != 1 or hi.ndim != 1 or not (pf.shape == lo.shape == hi.shape):
        raise ValueError("Prévision et bornes d'intervalle doivent être des vecteurs 1D de même longueur.")
    valid_bounds = np.isfinite(lo) & np.isfinite(hi)
    if np.any(lo[valid_bounds] > hi[valid_bounds]):
        raise ValueError("Chaque borne inférieure doit être inférieure ou égale à la borne supérieure.")
    mask = np.isfinite(pf) & np.isfinite(lo) & np.isfinite(hi) & (np.abs(pf) > 1e-6)
    if int(mask.sum()) == 0:
        return None
    return round(float(np.mean((hi[mask] - lo[mask]) / np.abs(pf[mask])) * 100.0), 1)


def compute_prediction_intervals(
    point_forecast: np.ndarray,
    sigma_1: float,
    model_key: str = "arima",
    allow_non_negative: bool = True,
) -> dict[str, np.ndarray]:
    """
    Calcule les bornes inférieures et supérieures à 80 % et 95 % avec croissance d'incertitude
    proportionnelle à l'horizon h (`h ** gamma`).
    """
    preds = np.asarray(point_forecast, dtype=float)
    if preds.ndim != 1 or not np.isfinite(preds).all():
        raise ValueError("point_forecast doit être un vecteur 1D de valeurs toutes finies.")
    if not np.isfinite(sigma_1) or sigma_1 < 0:
        raise ValueError("sigma_1 doit être un réel fini positif ou nul.")
    h_idx = np.arange(1, len(preds) + 1, dtype=float)

    # Exposant d'élargissement d'incertitude adapté à la famille de modèle
    if model_key in ("naive", "seasonal_naive"):
        gamma = 0.50  # marche aléatoire : écart-type ~ sqrt(h)
    elif model_key in ("exponential_smoothing", "holt_winters", "arima", "sarima", "sarimax"):
        gamma = 0.45
    else:
        gamma = 0.42

    sigmas_h = sigma_1 * (h_idx ** gamma)
    lo_80 = preds - Z_80 * sigmas_h
    hi_80 = preds + Z_80 * sigmas_h
    lo_95 = preds - Z_95 * sigmas_h
    hi_95 = preds + Z_95 * sigmas_h

    if allow_non_negative:
        lo_80 = np.maximum(0.0, lo_80)
        lo_95 = np.maximum(0.0, lo_95)

    return {
        "lower_80": lo_80,
        "upper_80": hi_80,
        "lower_95": lo_95,
        "upper_95": hi_95,
        "sigma_h": sigmas_h,
        "calibration_basis": f"Intervalle heuristique pré-test (σ₁ · h^{gamma:.2f}) — couverture nominale non garantie ; erreur de reconstruction non propagée",
    }


def compute_interval_coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float | None:
    """Calcule la couverture empirique (PICP, %) des intervalles de prévision sur la période test."""
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if yt.ndim != 1 or lo.ndim != 1 or hi.ndim != 1 or not (yt.shape == lo.shape == hi.shape):
        raise ValueError("Valeurs réelles et bornes doivent être des vecteurs 1D de même longueur.")
    valid_bounds = np.isfinite(lo) & np.isfinite(hi)
    if np.any(lo[valid_bounds] > hi[valid_bounds]):
        raise ValueError("Chaque borne inférieure doit être inférieure ou égale à la borne supérieure.")
    mask = np.isfinite(yt) & np.isfinite(lo) & np.isfinite(hi)
    if int(mask.sum()) == 0:
        return None
    covered = (yt[mask] >= lo[mask]) & (yt[mask] <= hi[mask])
    return round(float(np.mean(covered) * 100.0), 1)


def compute_forecast_reliability_sensitivity(
    df: pd.DataFrame,
    indicator_key: str,
    segment: str | None,
    zone: str | None,
    model_key: str,
    horizon: int,
    frequency: str = "MS",
    hyperparams: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, str]:
    """
    Mesure la sensibilité des prévisions à l'exclusion des données reconstruites/estimées
    en comparant les 3 modes de fiabilité sur UNE ORIGINE DE PRÉVISION COMMUNE et le MÊME MODÈLE (MI-075) :
      1. Officielles uniquement
      2. Officielles + Mixtes
      3. Toutes observations (incluant interpolées & estimées)
    """
    modes = [
        ("official_only", "1. Officielles uniquement"),
        ("official_and_mixed", "2. Officielles + Mixtes"),
        ("all_observations", "3. Toutes observations"),
    ]
    preps: dict[str, Any] = {}
    for m_code, _ in modes:
        preps[m_code] = prepare_forecast_series(
            df,
            indicator_key=indicator_key,
            segment=segment,
            zone=zone,
            frequency=frequency,
            reliability_mode=m_code,
        )

    # MI-075 : aligner les dates d'origine avant tout contraste pour ne jamais comparer 2014 vs 2023 !
    eligible_end_dates = [
        pd.Timestamp(p.series_df["date"].max())
        for p in preps.values()
        if p.is_eligible and p.n_observed >= 12 and not p.series_df.empty
    ]
    common_origin = min(eligible_end_dates) if len(eligible_end_dates) >= 2 else None

    # Si une origine commune existe (ex: 2013-12 pour Bus_Casa), reconstruire chaque mode jusqu'à cette origine
    # afin qu'un mode à lacunes (ex: official_and_mixed ayant 2005-2013 et 2019-2022) s'aligne sur la même origine !
    if common_origin is not None and "Date" in df.columns:
        df_dates = pd.to_datetime(df["Date"].astype(str).str.strip(), format="%Y-%m", errors="coerce")
        if df_dates.isna().any():
            df_dates = df_dates.fillna(pd.to_datetime(df["Date"], errors="coerce"))
        df_cut = df.loc[df_dates <= common_origin].copy()
        for m_code, _ in modes:
            p_cut = prepare_forecast_series(
                df_cut,
                indicator_key=indicator_key,
                segment=segment,
                zone=zone,
                frequency=frequency,
                reliability_mode=m_code,
            )
            if p_cut.is_eligible and p_cut.n_observed >= 12:
                preps[m_code] = p_cut

    # Déterminer un modèle commun éligible sur tous les modes alignés
    common_model = model_key
    for p in preps.values():
        if p.is_eligible and p.n_observed >= 12:
            if common_model not in p.eligible_models:
                common_model = "exponential_smoothing"
                break

    rows: list[dict[str, Any]] = []
    forecasts_by_mode: dict[str, np.ndarray] = {}
    origins_by_mode: dict[str, pd.Timestamp] = {}

    for m_code, m_label in modes:
        prep = preps[m_code]
        if not prep.is_eligible or prep.n_observed < 12:
            rows.append(
                {
                    "Mode de fiabilité": m_label,
                    "Origine utilisée": "—",
                    "Obs. continues (n)": prep.n_observed,
                    "Part officielle (%)": prep.reliability.get("official_pct", 0.0),
                    "Modèle utilisé": "Non éligible (effectif insuffisant)",
                    "Prévision moyenne": np.nan,
                    "Fin d'horizon": np.nan,
                    "Écart vs Complet (%)": np.nan,
                }
            )
            continue

        sdf = prep.series_df.sort_values("date").reset_index(drop=True)
        if common_origin is not None:
            sdf_aligned = sdf[sdf["date"] <= common_origin].reset_index(drop=True)
            if len(sdf_aligned) >= 12:
                sdf = sdf_aligned

        origin_dt = pd.Timestamp(sdf["date"].max())
        origins_by_mode[m_code] = origin_dt
        ex_sub = prep.exog_df[prep.exog_df["date"].isin(sdf["date"])].reset_index(drop=True) if not prep.exog_df.empty else pd.DataFrame()
        res = fit_and_forecast(
            common_model,
            sdf["date"],
            sdf["value"].to_numpy(dtype=float),
            horizon=horizon,
            frequency=frequency,
            exog_df=ex_sub,
            hyperparams=hyperparams if common_model == model_key else None,
        )
        forecasts_by_mode[m_code] = res.point_forecast
        rows.append(
            {
                "Mode de fiabilité": m_label,
                "Origine utilisée": origin_dt.strftime("%Y-%m"),
                "Obs. continues (n)": int(len(sdf)),
                "Part officielle (%)": prep.reliability.get("official_pct", 0.0),
                "Modèle utilisé": res.model_label,
                "Prévision moyenne": round(float(np.mean(res.point_forecast)), 2),
                "Fin d'horizon": round(float(res.point_forecast[-1]), 2),
                "Écart vs Complet (%)": np.nan,
            }
        )

    out_df = pd.DataFrame(rows)
    if "all_observations" in forecasts_by_mode:
        ref_mean = float(np.mean(forecasts_by_mode["all_observations"]))
        ref_origin = origins_by_mode.get("all_observations")
        for idx, m_code in enumerate(["official_only", "official_and_mixed", "all_observations"]):
            if m_code in forecasts_by_mode and abs(ref_mean) > 1e-12:
                # Ne calculer l'écart % QUE si les deux modes partagent la même origine calendaire !
                if origins_by_mode.get(m_code) == ref_origin:
                    m_mean = float(np.mean(forecasts_by_mode[m_code]))
                    out_df.loc[idx, "Écart vs Complet (%)"] = round((m_mean - ref_mean) / abs(ref_mean) * 100.0, 2)

    if "official_only" not in forecasts_by_mode:
        summary = (
            "Série non prévisible en mode « Officielles uniquement » (effectif continu insuffisant) : "
            "les prévisions dépendent donc directement des données mixtes, interpolées ou estimées. "
            "Les intervalles de prévision ne quantifient pas l'erreur de reconstruction."
        )
    elif pd.isna(out_df.loc[0, "Écart vs Complet (%)"]):
        summary = (
            "Origines calendaires incompatibles entre le mode officiel seul et le jeu complet : "
            "contraste numérique masqué pour éviter toute confusion d'horizon (MI-075)."
        )
    else:
        shift = float(out_df.loc[0, "Écart vs Complet (%)"])
        orig_txt = common_origin.strftime("%Y-%m") if common_origin is not None else "commune"
        if abs(shift) >= 10.0:
            summary = (
                f"Forte sensibilité détectée à origine commune ({orig_txt}) : la prévision moyenne varie de {shift:+.1f} % "
                "lorsqu'on exclut les observations reconstruites/estimées."
            )
        else:
            summary = (
                f"Stabilité satisfaisante à origine commune ({orig_txt}) entre le périmètre officiel seul et complet "
                f"(écart moyen de {shift:+.1f} % sur l'horizon de {horizon} pas)."
            )

    return out_df, summary
