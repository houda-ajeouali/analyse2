"""
Moteur d'analyse des séries temporelles — Mobility Insights Casablanca–Settat.

Implémente sans mélanger les fréquences mensuelles et annuelles :
  - Préparation de séries régulières avec respect strict stock vs flux
  - Variations MoM, YoY, CAGR, moyennes mobiles (3, 6, 12 mois), écart-type et CV mobiles
  - Indices Base 100, pente de tendance OLS, accélération, volatilité, pics et creux
  - Corrélation mobile entre deux séries alignées
  - Décompositions Additive, Multiplicative (si strictement positive) et STL (si n >= 24)
  - Fonctions d'autocorrélation ACF et PACF
  - Tests de stationnarité ADF (Dickey–Fuller augmenté) et KPSS + différenciation
  - Détection de ruptures structurelles croisées avec les événements vérifiés.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

try:
    from statsmodels.tsa.seasonal import STL as _SM_STL
    from statsmodels.tsa.seasonal import seasonal_decompose as _sm_seasonal_decompose
except ImportError:
    _SM_STL = None
    _sm_seasonal_decompose = None

from src.indicator_registry import (
    ADDITIVE_REGIONAL_STOCK_KEYS,
    get_indicator_spec,
    has_heterogeneous_units,
    resolve_non_overlapping_geographic_grain,
)
from src.statistical_reliability import compute_reliability_profile
from src.statistical_validation import detect_reconstructed_seasonality


def _aggregate_stock_by_period(
    work: pd.DataFrame,
    indicator_key: str,
    period_col: str,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Agrège un indicateur de STOCK par période de manière strictement invariante à l'ordre des lignes (MI-002) :
      1. Trie chronologiquement et canoniquement par (_date, Segment, Zone).
      2. Prend la dernière observation valide en fin de période POUR CHAQUE entité (Segment, Zone).
      3. Ne somme entre territoires que pour une partition homogène et mutuellement exclusive
         (ex. population des 9 préfectures/provinces de Casablanca–Settat).
    """
    warnings_list: list[str] = []
    ordered = work.sort_values(["_date", "Segment", "Zone"]).copy()
    per_entity = (
        ordered.groupby([period_col, "Segment", "Zone"], sort=True, as_index=False)
        .agg(
            _entity_val=("_value", "last"),
            _entity_date=("_date", "last"),
            _entity_n=("_value", "count"),
        )
    )

    has_event = "Evenement_Reel_Verifie" in ordered.columns
    if has_event:
        def _join_events(s: pd.Series) -> str:
            vals = [str(v).strip() for v in s.dropna().unique() if str(v).strip() and str(v).strip().lower() != "nan"]
            return " ; ".join(vals[:2])

        events_by_period = ordered.groupby(period_col, sort=True)["Evenement_Reel_Verifie"].agg(_join_events)
    else:
        events_by_period = pd.Series(dtype=str)

    rows: list[dict[str, Any]] = []
    ambiguous_periods = 0
    for period_val, grp in per_entity.groupby(period_col, sort=True):
        n_segs = int(grp["Segment"].nunique())
        n_zones = int(grp["Zone"].nunique())
        if len(grp) == 1:
            agg_val = float(grp["_entity_val"].iloc[0])
        elif n_segs == 1 and indicator_key in ADDITIVE_REGIONAL_STOCK_KEYS:
            agg_val = float(grp["_entity_val"].sum())
        else:
            ambiguous_periods += 1
            agg_val = np.nan

        rows.append(
            {
                period_col: period_val,
                "value": agg_val,
                "n_records": int(grp["_entity_n"].sum()),
                "n_entities": int(len(grp)),
                "event": str(events_by_period.get(period_val, "")) if has_event else "",
            }
        )

    if ambiguous_periods > 0:
        warnings_list.append(
            f"Agrégation de stock refusée sur {ambiguous_periods} période(s) : "
            "plusieurs segments ou périmètres incompatibles coexistent sans partition additive vérifiée. "
            "Filtrer par segment et/ou territoire unique."
        )
    return pd.DataFrame(rows), warnings_list


def _compute_day_weighted_annual(work: pd.DataFrame, period_col: str) -> pd.DataFrame:
    """
    Agrège un débit journalier (ex. TMJA véh./jour ou voyageurs/jour) à l'échelle annuelle
    par moyenne pondérée par le nombre de jours calendaires de chaque mois (MI-003).
    """
    ordered = work.sort_values(["_date", "Segment", "Zone"]).copy()
    ordered["_ym"] = ordered["_date"].dt.to_period("M").dt.to_timestamp()
    # D'abord obtenir une valeur mensuelle propre (moyenne si plusieurs zones disjointes, sinon valeur unique)
    monthly = (
        ordered.groupby([period_col, "_ym"], sort=True, as_index=False)
        .agg(_m_val=("_value", "mean"), _m_n=("_value", "count"))
    )
    monthly["_days"] = monthly["_ym"].dt.days_in_month.astype(float)

    has_event = "Evenement_Reel_Verifie" in ordered.columns
    if has_event:
        def _join_events(s: pd.Series) -> str:
            vals = [str(v).strip() for v in s.dropna().unique() if str(v).strip() and str(v).strip().lower() != "nan"]
            return " ; ".join(vals[:2])

        events_by_period = ordered.groupby(period_col, sort=True)["Evenement_Reel_Verifie"].agg(_join_events)
    else:
        events_by_period = pd.Series(dtype=str)

    rows: list[dict[str, Any]] = []
    for period_val, grp in monthly.groupby(period_col, sort=True):
        w = grp["_days"].to_numpy(dtype=float)
        v = grp["_m_val"].to_numpy(dtype=float)
        total_w = float(np.sum(w))
        val = float(np.sum(v * w) / total_w) if total_w > 0 else np.nan
        rows.append(
            {
                period_col: period_val,
                "value": val,
                "n_records": int(grp["_m_n"].sum()),
                "n_months": int(len(grp)),
                "covered_days": int(round(total_w)),
                "event": str(events_by_period.get(period_val, "")) if has_event else "",
            }
        )
    return pd.DataFrame(rows)


def prepare_regular_time_series(
    clean_df: pd.DataFrame,
    indicator_key: str,
    frequency: str = "MS",
    exclude_incomplete_years: bool = False,
) -> dict[str, Any]:
    """
    Agrège proprement une extraction nettoyée en série temporelle régulière mensuelle ('MS')
    ou annuelle ('YS'), en respectant :
      - l'anti-double comptage géographique (MI-001)
      - la réduction chronologique par entité pour les stocks, invariante à l'ordre des lignes (MI-002)
      - la moyenne pondérée par jours calendaires pour les débits journaliers annuels (MI-003)
      - l'interdiction d'agréger des unités hétérogènes (MI-030)
      - le signalement des années civiles incomplètes (MI-016).
    """
    spec = get_indicator_spec(indicator_key)
    empty_return: dict[str, Any] = {
        "series_df": pd.DataFrame(columns=["date", "value", "event"]),
        "frequency": frequency,
        "n_observed": 0,
        "n_expected": 0,
        "missing_periods": 0,
        "completeness_pct": 0.0,
        "incomplete_years": [],
        "unit_conflict": False,
        "geographic_grain": {},
        "reliability": compute_reliability_profile(clean_df),
        "seasonality_audit": detect_reconstructed_seasonality(clean_df),
        "warnings": [],
    }
    if clean_df.empty or "_date" not in clean_df.columns or "_value" not in clean_df.columns:
        empty_return["warnings"] = ["Aucune observation disponible pour construire la série temporelle."]
        return empty_return

    work = clean_df.dropna(subset=["_date", "_value"]).copy()
    if work.empty:
        empty_return["warnings"] = ["Dates ou valeurs manquantes après nettoyage."]
        return empty_return

    # MI-030 : bloquer le mélange d'unités incompatibles (ex: voyageurs/j et véhicules/j)
    unit_conflict, unit_msg = has_heterogeneous_units(work, indicator_key)
    if unit_conflict:
        empty_return["unit_conflict"] = True
        empty_return["warnings"] = [unit_msg]
        return empty_return

    # MI-001 / MI-002 : résoudre un grain géographique non chevauchant et déterministe
    work, grain_meta = resolve_non_overlapping_geographic_grain(work, indicator_key)
    if work.empty:
        empty_return["geographic_grain"] = grain_meta
        empty_return["warnings"] = ["Aucune observation retenue après résolution du grain géographique."]
        return empty_return

    ts_warnings: list[str] = list(grain_meta.get("warnings", []))

    if frequency == "YS":
        work["_period"] = pd.to_datetime(work["_date"].dt.year.astype(str) + "-01-01")
    else:
        work["_period"] = work["_date"].dt.to_period("M").dt.to_timestamp()

    is_stock = spec.stock_or_flow == "stock" or spec.valid_aggregation == "last"
    is_daily_rate = spec.stock_or_flow == "flux" and spec.valid_aggregation == "mean"

    if is_stock:
        agg_fn = "last"
        grouped, stock_warns = _aggregate_stock_by_period(work, indicator_key, "_period")
        ts_warnings.extend(stock_warns)
    elif frequency == "YS" and is_daily_rate:
        agg_fn = "day_weighted_mean"
        grouped = _compute_day_weighted_annual(work, "_period")
    else:
        agg_fn = "sum" if spec.valid_aggregation == "sum" else "mean"
        ordered = work.sort_values(["_date", "Segment", "Zone"])
        has_event = "Evenement_Reel_Verifie" in ordered.columns
        if has_event:
            def _join_events(s: pd.Series) -> str:
                vals = [str(v).strip() for v in s.dropna().unique() if str(v).strip() and str(v).strip().lower() != "nan"]
                return " ; ".join(vals[:2])

            grouped = ordered.groupby("_period", sort=True, as_index=False).agg(
                value=("_value", agg_fn),
                n_records=("_value", "count"),
                event=("Evenement_Reel_Verifie", _join_events),
            )
        else:
            grouped = ordered.groupby("_period", sort=True, as_index=False).agg(
                value=("_value", agg_fn),
                n_records=("_value", "count"),
            )
            grouped["event"] = ""

    # Calculer la couverture mensuelle réelle par année (MI-016)
    incomplete_years: list[int] = []
    if frequency == "YS" and not grouped.empty:
        months_per_year = (
            work.assign(_yr=work["_date"].dt.year, _mo=work["_date"].dt.month)
            .groupby("_yr")["_mo"]
            .nunique()
            .to_dict()
        )
        grouped["n_months"] = grouped["_period"].dt.year.map(lambda yr: int(months_per_year.get(int(yr), 0)))
        grouped["is_complete_year"] = grouped["n_months"] >= 12
        incomplete_years = sorted(
            int(yr) for yr in grouped.loc[~grouped["is_complete_year"], "_period"].dt.year.tolist()
        )
        if incomplete_years:
            yr_labels = ", ".join(f"{yr} ({months_per_year.get(yr, 0)} mois)" for yr in incomplete_years)
            if exclude_incomplete_years:
                grouped = grouped[grouped["is_complete_year"]].copy()
                ts_warnings.append(
                    f"Année(s) civile(s) incomplète(s) exclue(s) de la série annuelle (< 12 mois) : {yr_labels}."
                )
            else:
                ts_warnings.append(
                    f"Attention couverture annuelle (MI-016) : année(s) incomplète(s) détectée(s) ({yr_labels}) — "
                    "ne pas comparer directement un cumul partiel à une année complète de 12 mois."
                )

    grouped = grouped.rename(columns={"_period": "date"}).sort_values("date").reset_index(drop=True)
    if grouped.empty or grouped["value"].notna().sum() == 0:
        empty_return["geographic_grain"] = grain_meta
        empty_return["incomplete_years"] = incomplete_years
        empty_return["warnings"] = ts_warnings or ["Aucune observation agrégeable après contrôle de cohérence."]
        return empty_return

    # Grille régulière complète pour mesurer les trous sans jamais imputer silencieusement
    full_idx = pd.date_range(grouped["date"].min(), grouped["date"].max(), freq="YS" if frequency == "YS" else "MS")
    reg = pd.DataFrame({"date": full_idx}).merge(grouped, on="date", how="left")
    reg["event"] = reg["event"].fillna("")

    n_obs = int(reg["value"].notna().sum())
    n_exp = int(len(reg))
    missing = n_exp - n_obs
    comp_pct = round((n_obs / n_exp) * 100.0, 1) if n_exp > 0 else 0.0

    if missing > 0:
        ts_warnings.append(
            f"{missing} période(s) manquante(s) détectée(s) sur la plage {reg['date'].min().strftime('%Y-%m')} → {reg['date'].max().strftime('%Y-%m')} (complétude {comp_pct} %)."
        )
    seas_audit = detect_reconstructed_seasonality(work)
    if frequency == "MS" and seas_audit["has_reconstructed_seasonality"]:
        ts_warnings.append(
            f"Attention : {seas_audit['reconstructed_pct']} % des points mensuels proviennent d'une désagrégation ou estimation "
            "(ne pas interpréter la saisonnalité reconstruite comme un comportement mensuel directement mesuré)."
        )

    return {
        "series_df": reg,
        "frequency": frequency,
        "agg_rule": agg_fn,
        "n_observed": n_obs,
        "n_expected": n_exp,
        "missing_periods": missing,
        "completeness_pct": comp_pct,
        "incomplete_years": incomplete_years,
        "unit_conflict": False,
        "geographic_grain": grain_meta,
        "reliability": compute_reliability_profile(work),
        "seasonality_audit": seas_audit,
        "warnings": ts_warnings,
    }


def compute_time_series_metrics(
    series_df: pd.DataFrame,
    frequency: str = "MS",
) -> dict[str, Any]:
    """
    Calcule les dynamiques temporelles complètes :
    MoM, YoY, CAGR, moyennes/écarts-types/CV mobiles, Base 100, pente, accélération, volatilité, pics/creux.
    """
    if series_df.empty or "value" not in series_df.columns:
        return {"enriched_df": pd.DataFrame(), "kpis": {}}

    df = series_df.sort_values("date").copy()
    v = pd.to_numeric(df["value"], errors="coerce")
    df["value"] = v

    yoy_lag = 12 if frequency == "MS" else 1

    # MI-038 : masquer strictement les dénominateurs nuls et les valeurs non finies
    def _safe_pct_change(s: pd.Series, periods: int) -> pd.Series:
        prev = s.shift(periods)
        valid_den = prev.notna() & s.notna() & (prev.abs() > 1e-12)
        out = pd.Series(np.nan, index=s.index, dtype=float)
        out.loc[valid_den] = ((s.loc[valid_den] - prev.loc[valid_den]) / prev.loc[valid_den]) * 100.0
        return out.replace([np.inf, -np.inf], np.nan)

    df["mom_pct"] = _safe_pct_change(v, 1) if frequency == "MS" else np.nan
    df["yoy_pct"] = _safe_pct_change(v, yoy_lag)
    df["diff_1"] = v.diff(1)
    df["diff_seasonal"] = v.diff(yoy_lag)

    df["ma_3"] = v.rolling(3, min_periods=2).mean()
    df["ma_6"] = v.rolling(6, min_periods=3).mean() if frequency == "MS" else np.nan
    df["ma_12"] = v.rolling(12, min_periods=6).mean() if frequency == "MS" else np.nan
    df["rolling_std_6"] = v.rolling(6, min_periods=3).std(ddof=1) if frequency == "MS" else np.nan
    df["rolling_std_12"] = v.rolling(12, min_periods=6).std(ddof=1) if frequency == "MS" else np.nan
    df["rolling_cv_12"] = np.where(
        df["ma_12"].notna() & (df["ma_12"] > 0),
        (df["rolling_std_12"] / df["ma_12"]) * 100.0,
        np.nan,
    )

    valid = df.dropna(subset=["value"])
    base_val = None
    pos_valid = valid[valid["value"] > 0]
    if not pos_valid.empty:
        base_val = float(pos_valid["value"].iloc[0])
        df["base_100"] = (v / base_val) * 100.0
    else:
        df["base_100"] = np.nan

    finite_yoy = df["yoy_pct"].replace([np.inf, -np.inf], np.nan).dropna()
    finite_mom = df["mom_pct"].replace([np.inf, -np.inf], np.nan).dropna()
    kpis: dict[str, Any] = {
        "n_valid": int(len(valid)),
        "start_date": valid["date"].min().strftime("%Y-%m") if not valid.empty else None,
        "end_date": valid["date"].max().strftime("%Y-%m") if not valid.empty else None,
        "first_value": float(valid["value"].iloc[0]) if not valid.empty else None,
        "last_value": float(valid["value"].iloc[-1]) if not valid.empty else None,
        "total_change_pct": None,
        "cagr_pct": None,
        "trend_slope_per_year": None,
        "trend_r2": None,
        "growth_acceleration": None,
        "historical_volatility_pct": None,
        "peak_date": None,
        "peak_value": None,
        "trough_date": None,
        "trough_value": None,
        "mean_yoy_pct": float(finite_yoy.mean()) if not finite_yoy.empty else None,
        "mean_mom_pct": float(finite_mom.mean()) if not finite_mom.empty else None,
        "undefined_mom_zero_base": int(
            (v.shift(1).notna() & (v.shift(1).abs() <= 1e-12) & v.notna()).sum()
        )
        if frequency == "MS"
        else 0,
    }

    if len(valid) >= 2:
        v0, v1 = float(valid["value"].iloc[0]), float(valid["value"].iloc[-1])
        d0, d1 = valid["date"].iloc[0], valid["date"].iloc[-1]
        years_span = (d1 - d0).days / 365.25
        if v0 != 0:
            kpis["total_change_pct"] = float(((v1 - v0) / abs(v0)) * 100.0)
        if years_span >= 0.75 and v0 > 0 and v1 > 0:
            kpis["cagr_pct"] = float(((v1 / v0) ** (1.0 / years_span) - 1.0) * 100.0)

        # Pente de tendance linéaire (unités / an) et accélération (2e moitié vs 1re moitié)
        t_years = (valid["date"] - d0).dt.days.to_numpy(dtype=float) / 365.25
        y_arr = valid["value"].to_numpy(dtype=float)
        if not np.isclose(np.std(t_years), 0.0) and not np.isclose(np.std(y_arr), 0.0):
            slope, intercept = np.polyfit(t_years, y_arr, 1)
            y_hat = intercept + slope * t_years
            ss_res = float(np.sum((y_arr - y_hat) ** 2))
            ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
            kpis["trend_slope_per_year"] = float(slope)
            kpis["trend_r2"] = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

            if len(valid) >= 6:
                mid = len(valid) // 2
                s1, _ = np.polyfit(t_years[:mid], y_arr[:mid], 1)
                s2, _ = np.polyfit(t_years[mid:], y_arr[mid:], 1)
                kpis["growth_acceleration"] = float(s2 - s1)

        # Volatilité historique (écart-type des variations YoY ou MoM finies)
        ret = finite_yoy if len(finite_yoy) >= 3 else finite_mom
        if len(ret) >= 2:
            std_val = float(ret.std(ddof=1))
            kpis["historical_volatility_pct"] = std_val if np.isfinite(std_val) else None

        idx_max = valid["value"].idxmax()
        idx_min = valid["value"].idxmin()
        kpis["peak_date"] = df.loc[idx_max, "date"].strftime("%Y-%m")
        kpis["peak_value"] = float(df.loc[idx_max, "value"])
        kpis["trough_date"] = df.loc[idx_min, "date"].strftime("%Y-%m")
        kpis["trough_value"] = float(df.loc[idx_min, "value"])

    return {"enriched_df": df, "kpis": kpis}


def compute_rolling_correlation(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    window: int = 12,
    use_diff: bool = False,
) -> pd.DataFrame:
    """Calcule la corrélation mobile sur fenêtre glissante entre deux séries alignées par date."""
    if df_a.empty or df_b.empty:
        return pd.DataFrame(columns=["date", "rolling_corr"])
    merged = (
        df_a[["date", "value"]]
        .rename(columns={"value": "a"})
        .merge(df_b[["date", "value"]].rename(columns={"value": "b"}), on="date", how="inner")
        .dropna()
        .sort_values("date")
    )
    if use_diff:
        merged[["a", "b"]] = merged[["a", "b"]].diff()
        merged = merged.dropna()
    if len(merged) < max(4, window):
        return pd.DataFrame(columns=["date", "rolling_corr"])
    merged["rolling_corr"] = merged["a"].rolling(window, min_periods=max(4, window // 2)).corr(merged["b"])
    return merged[["date", "rolling_corr"]].dropna().reset_index(drop=True)


def _loess_1d(y: np.ndarray, weights: np.ndarray, span: int) -> np.ndarray:
    """Lissage local linéaire (LOESS 1D à noyau tricubique) pondéré en NumPy pur."""
    n = len(y)
    q = max(3, min(n, int(span)))
    x = np.arange(n, dtype=float)
    out = np.empty(n, dtype=float)
    for i in range(n):
        dists = np.abs(x - x[i])
        idx = np.argpartition(dists, q - 1)[:q]
        max_d = float(np.max(dists[idx]))
        if max_d <= 1e-12:
            out[i] = float(y[i])
            continue
        u = dists[idx] / (max_d * 1.0001)
        w = ((1.0 - u ** 3) ** 3) * weights[idx]
        if float(np.sum(w)) <= 1e-12:
            out[i] = float(np.mean(y[idx]))
            continue
        xi = x[idx] - x[i]
        yi = y[idx]
        sw = float(np.sum(w))
        sx = float(np.sum(w * xi))
        sxx = float(np.sum(w * xi * xi))
        sy = float(np.sum(w * yi))
        sxy = float(np.sum(w * xi * yi))
        det = sw * sxx - sx * sx
        if abs(det) <= 1e-12:
            out[i] = sy / sw
        else:
            out[i] = (sxx * sy - sx * sxy) / det
    return out


def _pure_classical_decompose(y: np.ndarray, period: int = 12, model: str = "additive") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Décomposition classique (moyenne mobile centrée 2xP + extrapolation linéaire des extrémités)."""
    n = len(y)
    s = pd.Series(y, dtype=float)
    if period % 2 == 0:
        trend_s = s.rolling(period, center=True).mean().rolling(2, center=True).mean().shift(-1)
    else:
        trend_s = s.rolling(period, center=True).mean()
    # Extrapolation propre des bords (équivalent extrapolate_trend="freq")
    valid_idx = np.where(trend_s.notna().to_numpy())[0]
    trend = trend_s.to_numpy(dtype=float)
    if len(valid_idx) >= 2:
        k_edge = min(period, len(valid_idx))
        # Bord gauche
        sl_l, ic_l = np.polyfit(valid_idx[:k_edge], trend[valid_idx[:k_edge]], 1)
        for i in range(0, valid_idx[0]):
            trend[i] = ic_l + sl_l * i
        # Bord droit
        sl_r, ic_r = np.polyfit(valid_idx[-k_edge:], trend[valid_idx[-k_edge:]], 1)
        for i in range(valid_idx[-1] + 1, n):
            trend[i] = ic_r + sl_r * i
    else:
        trend = np.full(n, float(np.mean(y)))

    if model == "multiplicative":
        detrended = y / np.where(np.abs(trend) > 1e-12, trend, 1.0)
        seas_avg = np.array([float(np.nanmean(detrended[i::period])) for i in range(period)])
        seas_avg = seas_avg / max(1e-12, float(np.mean(seas_avg)))
        seasonal = np.array([seas_avg[i % period] for i in range(n)])
        resid = y / np.where(np.abs(trend * seasonal) > 1e-12, trend * seasonal, 1.0)
    else:
        detrended = y - trend
        seas_avg = np.array([float(np.nanmean(detrended[i::period])) for i in range(period)])
        seas_avg = seas_avg - float(np.mean(seas_avg))
        seasonal = np.array([seas_avg[i % period] for i in range(n)])
        resid = y - trend - seasonal
    return trend, seasonal, resid


def _moving_avg_centered(arr: np.ndarray, w: int) -> np.ndarray:
    """Moyenne mobile centrée avec réflexion aux bords (pour le filtre passe-bas STL de Cleveland)."""
    if w <= 1:
        return arr.copy()
    s = pd.Series(arr, dtype=float)
    ma = s.rolling(w, center=True, min_periods=1).mean()
    return ma.to_numpy(dtype=float)


def _pure_stl_decompose(y: np.ndarray, period: int = 12, outer_iters: int = 3, inner_iters: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Décomposition STL robuste (Cleveland et al. 1990) avec filtre passe-bas exact MA(p)->MA(p)->MA(3)."""
    n = len(y)
    trend = np.zeros(n, dtype=float)
    seasonal = np.zeros(n, dtype=float)
    r_weights = np.ones(n, dtype=float)
    trend_span = int(np.ceil(1.5 * period / (1.0 - 1.5 / max(7, period)))) | 1
    trend_span = max(period + 1, min(n, trend_span))

    for _ in range(outer_iters):
        for _ in range(inner_iters):
            detrended = y - trend
            raw_seas = np.zeros(n, dtype=float)
            for m in range(period):
                sub_idx = np.arange(m, n, period)
                sub_y = detrended[sub_idx]
                sub_w = r_weights[sub_idx]
                if len(sub_idx) >= 4:
                    raw_seas[sub_idx] = _loess_1d(sub_y, sub_w, span=max(3, min(len(sub_idx), 7)))
                else:
                    raw_seas[sub_idx] = float(np.average(sub_y, weights=sub_w)) if np.sum(sub_w) > 0 else float(np.mean(sub_y))
            # Filtre passe-bas canonique de Cleveland : MA(p) -> MA(p) -> MA(3) (préserve 100% du signal périodique)
            lp = _moving_avg_centered(_moving_avg_centered(_moving_avg_centered(raw_seas, period), period), 3)
            seasonal = raw_seas - lp
            deseasonalized = y - seasonal
            trend = _loess_1d(deseasonalized, r_weights, span=trend_span)

        resid = y - trend - seasonal
        h = 6.0 * float(np.median(np.abs(resid)))
        if h > 1e-12:
            u = np.clip(np.abs(resid) / h, 0.0, 1.0)
            r_weights = (1.0 - u ** 2) ** 2
        else:
            r_weights = np.ones(n, dtype=float)

    resid = y - trend - seasonal
    return trend, seasonal, resid


def compute_decomposition(
    series_df: pd.DataFrame,
    method: str = "stl",
    period: int = 12,
    is_reconstructed: bool = False,
) -> dict[str, Any]:
    """
    Exécute une décomposition saisonnière (STL, additive ou multiplicative).
    Refuse proprement la décomposition si n < 2 * period ou si les lacunes sont trop importantes.
    """
    res: dict[str, Any] = {
        "success": False,
        "method": method,
        "period": period,
        "components_df": pd.DataFrame(),
        "seasonal_strength": None,
        "trend_strength": None,
        "message": "",
        "warnings": [],
    }
    if series_df.empty or "value" not in series_df.columns:
        res["message"] = "Série vide : décomposition impossible."
        return res

    df = series_df.sort_values("date").copy()
    s = pd.Series(df["value"].to_numpy(dtype=float), index=pd.DatetimeIndex(df["date"]))
    n_valid = int(s.notna().sum())

    if n_valid < 2 * period:
        res["message"] = (
            f"Données insuffisantes pour une décomposition saisonnière de période {period} "
            f"({n_valid} observations valides < {2 * period} requises)."
        )
        return res

    if np.isclose(s.dropna().std(), 0.0):
        res["message"] = "Série constante (variance nulle) : décomposition sans objet."
        return res

    # Vérifier la longueur maximale d'un trou consécutif
    is_na = s.isna()
    max_gap = int((is_na.groupby((~is_na).cumsum()).cumsum()).max()) if is_na.any() else 0
    if max_gap > 3:
        res["message"] = (
            f"Lacune temporelle trop longue ({max_gap} périodes consécutives manquantes > 3) : "
            "la décomposition saisonnière serait artificiellement biaisée."
        )
        return res

    s_work = s.copy()
    if is_na.any():
        s_work = s_work.interpolate(method="time", limit=3).dropna()
        res["warnings"].append(
            f"{int(is_na.sum())} trou(s) ponctuel(s) (≤ 3 mois) interpolé(s) temporairement pour la décomposition uniquement."
        )

    if len(s_work) < 2 * period:
        res["message"] = f"Série continue insuffisante ({len(s_work)} < {2 * period})."
        return res

    m = method.lower()
    if m == "multiplicative" and (s_work <= 0).any():
        res["message"] = "La décomposition multiplicative requiert des valeurs strictement positives (> 0)."
        return res

    try:
        if m == "stl":
            if _SM_STL is not None:
                stl_fit = _SM_STL(s_work, period=period, robust=True).fit()
                trend = np.asarray(stl_fit.trend, dtype=float)
                seasonal = np.asarray(stl_fit.seasonal, dtype=float)
                resid = np.asarray(stl_fit.resid, dtype=float)
            else:
                trend, seasonal, resid = _pure_stl_decompose(s_work.to_numpy(dtype=float), period=period)
        elif m in ("additive", "multiplicative"):
            if _sm_seasonal_decompose is not None:
                dec = _sm_seasonal_decompose(s_work, model=m, period=period, extrapolate_trend="freq")
                trend = np.asarray(dec.trend, dtype=float)
                seasonal = np.asarray(dec.seasonal, dtype=float)
                resid = np.asarray(dec.resid, dtype=float)
            else:
                trend, seasonal, resid = _pure_classical_decompose(s_work.to_numpy(dtype=float), period=period, model=m)
        else:
            res["message"] = f"Méthode de décomposition non reconnue : {method}"
            return res
    except Exception as exc:
        res["message"] = f"Échec de la décomposition ({exc})."
        return res

    comp = pd.DataFrame(
        {
            "date": s_work.index,
            "observed": s_work.to_numpy(dtype=float),
            "trend": np.asarray(trend, dtype=float),
            "seasonal": np.asarray(seasonal, dtype=float),
            "resid": np.asarray(resid, dtype=float),
        }
    )

    # Forces de tendance et de saisonnalité (Wang, Smith & Hyndman 2006) sur échelle additive
    if m != "multiplicative":
        var_r = float(np.nanvar(comp["resid"]))
        var_sr = float(np.nanvar(comp["seasonal"] + comp["resid"]))
        var_tr = float(np.nanvar(comp["trend"] + comp["resid"]))
        res["seasonal_strength"] = round(max(0.0, 1.0 - var_r / var_sr), 3) if var_sr > 0 else 0.0
        res["trend_strength"] = round(max(0.0, 1.0 - var_r / var_tr), 3) if var_tr > 0 else 0.0

    if is_reconstructed:
        res["warnings"].append(
            "La composante saisonnière reflète en tout ou partie une désagrégation statistique reconstruite, "
            "et non exclusivement une saisonnalité mesurée de façon indépendante."
        )

    res.update(
        {
            "success": True,
            "components_df": comp,
            "message": f"Décomposition {method.upper()} calculée sur {len(comp)} observations.",
        }
    )
    return res


def _extract_longest_contiguous_block(series: pd.Series) -> tuple[pd.Series, dict[str, Any]]:
    """
    Extrait le plus long bloc contigu sans trou calendaire (MI-077).
    Empêche .dropna() de comprimer des lacunes (ex: 2018-2019 absents -> Déc 2017 collé à Jan 2020)
    avant les tests ACF/PACF/ADF/KPSS.
    """
    s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    total_valid = int(s.notna().sum())
    if total_valid == 0:
        return s.iloc[0:0], {"had_gaps": False, "omitted_valid": 0, "n_gaps": 0, "block_len": 0}

    # Reconstituer la grille calendaire mensuelle OU annuelle avant de rechercher les blocs.
    # Sans cette étape, deux années séparées par un trou pourraient être considérées adjacentes.
    if isinstance(s.index, pd.DatetimeIndex) and len(s) >= 2:
        diffs = pd.Series(s.index).diff().dropna().dt.days
        min_step = int(diffs.min()) if not diffs.empty else 30
        if 25 <= min_step <= 35:
            s.index = s.index.to_period("M").to_timestamp(how="start")
            full_idx = pd.date_range(s.index.min(), s.index.max(), freq="MS")
            s = s.reindex(full_idx)
        elif 300 <= min_step <= 400:
            s.index = s.index.to_period("Y").to_timestamp(how="start")
            full_idx = pd.date_range(s.index.min(), s.index.max(), freq="YS")
            s = s.reindex(full_idx)

    is_valid = s.notna().to_numpy()
    best_start, best_end = 0, 0
    cur_start: int | None = None
    n_blocks = 0
    for idx, ok in enumerate(is_valid):
        if ok:
            if cur_start is None:
                cur_start = idx
                n_blocks += 1
        else:
            if cur_start is not None:
                if (idx - cur_start) >= (best_end - best_start):
                    best_start, best_end = cur_start, idx
                cur_start = None
    if cur_start is not None and (len(is_valid) - cur_start) >= (best_end - best_start):
        best_start, best_end = cur_start, len(is_valid)

    block = s.iloc[best_start:best_end]
    omitted = total_valid - int(len(block))
    had_gaps = n_blocks > 1 or omitted > 0
    return block, {
        "had_gaps": had_gaps,
        "omitted_valid": int(omitted),
        "n_blocks": int(n_blocks),
        "block_len": int(len(block)),
    }


def compute_acf_pacf(series: pd.Series, max_lags: int = 24) -> dict[str, Any]:
    """
    Calcule les fonctions d'autocorrélation (ACF) et d'autocorrélation partielle (PACF)
    exclusivement sur le plus long bloc calendaire contigu (MI-077).
    """
    clean, gap_info = _extract_longest_contiguous_block(series)
    n = int(len(clean))
    if n < 10 or np.isclose(clean.std(), 0.0):
        gap_note = (
            f" (plus long bloc continu = {n} après exclusion de {gap_info['omitted_valid']} obs. séparées par des lacunes)"
            if gap_info["had_gaps"]
            else ""
        )
        return {
            "success": False,
            "table": pd.DataFrame(columns=["lag", "acf", "pacf", "ci_bound"]),
            "gap_info": gap_info,
            "message": f"Effectif contigu insuffisant (n = {n} < 10){gap_note} ou série constante pour ACF/PACF.",
        }

    nlags = min(max_lags, max(2, n // 2 - 2))
    acf_vals = acf(clean.to_numpy(dtype=float), nlags=nlags, fft=False)
    try:
        pacf_vals = pacf(clean.to_numpy(dtype=float), nlags=nlags, method="ywm")
    except Exception:
        pacf_vals = np.full(nlags + 1, np.nan)

    bound = float(1.96 / np.sqrt(n))
    tbl = pd.DataFrame(
        {
            "lag": np.arange(0, nlags + 1),
            "acf": acf_vals,
            "pacf": pacf_vals,
            "ci_bound": bound,
        }
    )
    msg = f"ACF/PACF calculées sur le plus long bloc contigu ({n} observations, lags 0 à {nlags})."
    if gap_info["had_gaps"]:
        msg += f" {gap_info['omitted_valid']} observation(s) hors bloc continu écartée(s) pour ne pas comprimer les lacunes."
    return {
        "success": True,
        "n": n,
        "nlags": nlags,
        "ci_bound": bound,
        "gap_info": gap_info,
        "table": tbl,
        "message": msg,
    }


def compute_stationarity_tests(series: pd.Series, alpha: float = 0.05) -> dict[str, Any]:
    """
    Exécute les tests ADF (H0: racine unitaire / non stationnaire) et KPSS (H0: stationnaire)
    en niveau et en différence première sur le plus long bloc calendaire contigu (MI-077).
    """
    if not np.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha doit être strictement compris entre 0 et 1.")
    clean, gap_info = _extract_longest_contiguous_block(series)
    n = int(len(clean))
    if n < 12 or np.isclose(clean.std(), 0.0):
        gap_note = (
            f" (bloc continu maximal = {n}, {gap_info['omitted_valid']} obs. séparées par lacunes)"
            if gap_info["had_gaps"]
            else ""
        )
        return {
            "success": False,
            "gap_info": gap_info,
            "message": f"Échantillon contigu insuffisant (n = {n} < 12){gap_note} ou série constante pour les tests ADF/KPSS.",
        }

    def _run_pair(arr: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {
            "n": int(len(arr)),
            "adf_stat": None,
            "adf_p": None,
            "kpss_stat": None,
            "kpss_p": None,
            "conclusion_fr": "Non testable",
        }
        if len(arr) < 10 or np.isclose(np.std(arr), 0.0):
            return out
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                adf_res = adfuller(arr, autolag="AIC")
                out["adf_stat"] = float(adf_res[0])
                out["adf_p"] = float(adf_res[1])
            except Exception:
                pass
            try:
                kpss_res = kpss(arr, regression="c", nlags="auto")
                out["kpss_stat"] = float(kpss_res[0])
                out["kpss_p"] = float(kpss_res[1])
            except Exception:
                pass

        ap, kp = out["adf_p"], out["kpss_p"]
        if ap is not None and kp is not None:
            if ap < alpha and kp >= alpha:
                out["conclusion_fr"] = "Série stationnaire (ADF rejette H0, KPSS ne rejette pas H0)."
            elif ap >= alpha and kp < alpha:
                out["conclusion_fr"] = "Série non stationnaire (racine unitaire probable : différenciation recommandée)."
            elif ap < alpha and kp < alpha:
                out["conclusion_fr"] = "Stationnarité autour d'une tendance ou rupture structurelle (ADF et KPSS rejettent tous deux H0)."
            else:
                out["conclusion_fr"] = "Résultat indéterminé (puissance limitée de l'échantillon)."
        return out

    level_res = _run_pair(clean.to_numpy(dtype=float))
    diff_clean = clean.diff().dropna()
    diff_res = _run_pair(diff_clean.to_numpy(dtype=float))

    tests_available = any(
        level_res.get(k) is not None or diff_res.get(k) is not None
        for k in ("adf_p", "kpss_p")
    )
    if not tests_available:
        return {
            "success": False,
            "alpha": alpha,
            "gap_info": gap_info,
            "level": level_res,
            "first_diff": diff_res,
            "message": "Les tests ADF/KPSS n'ont fourni aucun résultat exploitable sur ce bloc.",
        }
    return {
        "success": True,
        "alpha": alpha,
        "gap_info": gap_info,
        "level": level_res,
        "first_diff": diff_res,
    }



def detect_structural_breaks(
    series_df: pd.DataFrame,
    z_threshold: float = 2.5,
    window: int = 6,
) -> pd.DataFrame:
    """
    Signale les variations atypiques par Z-score robuste, sans franchir les lacunes calendaires.
    Ce détecteur de chocs n'est pas un test formel de rupture structurelle.
    """
    columns = [
        "Date", "Valeur", "Variation (%)", "Écart vs MM préc. (%)",
        "Score Z (variation)", "Type de rupture", "Événement vérifié",
    ]
    if (
        series_df.empty
        or not {"date", "value"}.issubset(series_df.columns)
        or not np.isfinite(z_threshold)
        or z_threshold <= 0
        or window < 2
    ):
        return pd.DataFrame(columns=columns)

    df = series_df[["date", "value"] + (["event"] if "event" in series_df.columns else [])].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    if df.empty or df["date"].duplicated().any():
        return pd.DataFrame(columns=columns)
    if "event" not in df.columns:
        df["event"] = ""

    # Déterminer la maille calendaire pour ne jamais calculer une différence au travers d'un trou.
    day_steps = df["date"].diff().dt.days.dropna()
    median_step = float(day_steps.median()) if not day_steps.empty else 30.0
    if 25 <= median_step <= 35:
        periods = df["date"].dt.to_period("M")
    elif 300 <= median_step <= 400:
        periods = df["date"].dt.to_period("Y")
    else:
        return pd.DataFrame(columns=columns)

    valid = df["value"].notna().to_numpy()
    period_values = periods.astype("int64").to_numpy()
    runs: list[pd.DataFrame] = []
    run_start: int | None = None
    for idx in range(len(df)):
        contiguous = (
            idx > 0
            and valid[idx]
            and valid[idx - 1]
            and period_values[idx] - period_values[idx - 1] == 1
        )
        if valid[idx] and (run_start is None or contiguous):
            if run_start is None:
                run_start = idx
        else:
            if run_start is not None:
                if idx - run_start >= 2:
                    runs.append(df.iloc[run_start:idx].copy())
                run_start = idx if valid[idx] else None
    if run_start is not None and len(df) - run_start >= 2:
        runs.append(df.iloc[run_start:].copy())
    if not runs:
        return pd.DataFrame(columns=columns)

    # Construire les variations uniquement à l'intérieur de chaque séquence continue.
    pieces: list[pd.DataFrame] = []
    for run in runs:
        run = run.copy()
        run["diff_1"] = run["value"].diff()
        run["pct_change"] = run["value"].pct_change(fill_method=None) * 100.0
        run["prev_ma"] = run["value"].shift(1).rolling(
            window, min_periods=max(2, window // 2)
        ).mean()
        run["shift_vs_prev_ma_pct"] = np.where(
            run["prev_ma"] > 0,
            (run["value"] - run["prev_ma"]) / run["prev_ma"] * 100.0,
            np.nan,
        )
        pieces.append(run.dropna(subset=["diff_1"]))

    changes = pd.concat(pieces, ignore_index=True)
    if len(changes) < 6:
        return pd.DataFrame(columns=columns)
    diffs = changes["diff_1"].to_numpy(dtype=float)
    med = float(np.median(diffs))
    mad = float(np.median(np.abs(diffs - med)))
    scale = 1.4826 * mad if mad > 1e-12 else float(np.std(diffs, ddof=1))
    if not np.isfinite(scale) or scale <= 1e-12:
        return pd.DataFrame(columns=columns)

    changes["z_change"] = (changes["diff_1"] - med) / scale
    breaks = changes.loc[changes["z_change"].abs() >= z_threshold].copy()
    if breaks.empty:
        return pd.DataFrame(columns=columns)

    breaks["Type de rupture"] = np.where(
        breaks["z_change"] > 0, "Hausse brutale", "Chute brutale"
    )
    out = pd.DataFrame(
        {
            "Date": breaks["date"].dt.strftime("%Y-%m"),
            "Valeur": breaks["value"].round(2),
            "Variation (%)": breaks["pct_change"].round(1),
            "Écart vs MM préc. (%)": breaks["shift_vs_prev_ma_pct"].round(1),
            "Score Z (variation)": breaks["z_change"].round(2),
            "Type de rupture": breaks["Type de rupture"],
            "Événement vérifié": breaks["event"].fillna("").replace("", "—"),
        }
    )
    return out[columns].sort_values("Date").reset_index(drop=True)

