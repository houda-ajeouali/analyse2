"""
Moteur d'analyse des corrélations et dépendances — Mobility Insights Casablanca–Settat.

Implémente :
  - Corrélations de Pearson, Spearman et Kendall avec n, p-value et IC Fisher-z
  - Correction pour tests multiples Benjamini–Hochberg (FDR)
  - Comparaison systématique corrélation brute vs séries différenciées (détrendées)
  - Corrélation partielle (contrôle du temps ou d'une covariable tierce)
  - Corrélation croisée avec décalages temporels (lagged cross-correlation)
  - Alignement rigoureux par date et granularité géographique sans duplication macro
  - Garde-fous : corrélation ≠ causalité, dépendance mécanique, données reconstruites.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.indicator_registry import (
    extract_clean_indicator_frame,
    get_indicator_spec,
)
from src.statistical_reliability import compute_reliability_profile
from src.statistical_validation import check_indicator_pair_validity

# Paires de recherche mobilité préconfigurées correspondant aux axes analytiques clés
PRECONFIGURED_RESEARCH_PAIRS: list[dict[str, str]] = [
    {
        "id": "pop_vs_demand",
        "label_fr": "Population régionale vs Fréquentation mensuelle",
        "key_x": "population",
        "key_y": "monthly_passengers",
        "default_segment_y": "Tramway_Casa",
        "note": "Aligne la démographie de Casablanca–Settat sur la demande mensuelle du segment choisi.",
    },
    {
        "id": "fare_vs_ridership",
        "label_fr": "Tarif moyen vs Fréquentation mensuelle",
        "key_x": "average_fare",
        "key_y": "monthly_passengers",
        "default_segment_y": "Tramway_Casa",
        "note": "Vérifie si les variations tarifaires s'accompagnent d'un mouvement de demande (souvent en paliers).",
    },
    {
        "id": "fuel_vs_traffic",
        "label_fr": "IPC Carburants vs Trafic routier / Autoroute A3–A31",
        "key_x": "ipc_fuel",
        "key_y": "daily_flow",
        "default_segment_y": "Autoroute_A3_A31",
        "note": "Croise l'indice officiel HCP des carburants avec le trafic autoroutier ou les postes permanents.",
    },
    {
        "id": "fuel_vs_transit",
        "label_fr": "IPC Carburants vs Fréquentation transport public",
        "key_x": "ipc_fuel",
        "key_y": "monthly_passengers",
        "default_segment_y": "Tramway_Casa",
        "note": "Explore un éventuel co-mouvement entre coût des carburants et usage des transports collectifs.",
    },
    {
        "id": "fleet_vs_demand",
        "label_fr": "Taille de flotte vs Fréquentation mensuelle",
        "key_x": "fleet_size",
        "key_y": "monthly_passengers",
        "default_segment_y": "Tramway_Casa",
        "note": "Compare l'extension du parc de véhicules/rames à l'évolution de la demande.",
    },
    {
        "id": "network_vs_demand",
        "label_fr": "Longueur de réseau vs Fréquentation mensuelle",
        "key_x": "network_length",
        "key_y": "monthly_passengers",
        "default_segment_y": "Tramway_Casa",
        "note": "Mesure l'association entre extension kilométrique des lignes et fréquentation.",
    },
    {
        "id": "freq_vs_saturation",
        "label_fr": "Fréquence de passage vs Taux de saturation",
        "key_x": "frequency",
        "key_y": "saturation_rate",
        "default_segment_y": "Tramway_Casa",
        "note": "Mesure l'association entre fréquence horaire (passages/h) et taux de saturation.",
    },
    {
        "id": "unemployment_vs_demand",
        "label_fr": "Taux de chômage vs Fréquentation transport public",
        "key_x": "unemployment_rate",
        "key_y": "monthly_passengers",
        "default_segment_y": "Tramway_Casa",
        "note": "Croise la conjoncture du marché du travail (HCP) avec la demande de mobilité.",
    },
    {
        "id": "ipc_transport_vs_demand",
        "label_fr": "IPC Transport vs Fréquentation transport public",
        "key_x": "ipc_transport",
        "key_y": "monthly_passengers",
        "default_segment_y": "Tramway_Casa",
        "note": "Croise l'indice officiel HCP des prix du transport avec l'usage des réseaux.",
    },
    {
        "id": "urbanization_vs_vehicles",
        "label_fr": "Taux d'urbanisation vs Parc automobile (Grand Casablanca)",
        "key_x": "urbanization_rate",
        "key_y": "vehicle_stock",
        "default_segment_y": "Parc_Automobile",
        "note": "Attention : deux séries stocks tendancielles sur Grand Casablanca (vérifier la série différenciée).",
    },
    {
        "id": "registrations_vs_accidents",
        "label_fr": "Nouvelles immatriculations vs Accidents de la route",
        "key_x": "new_registrations",
        "key_y": "accidents",
        "default_segment_y": "Securite_Routiere",
        "note": "Aligné par date et province canonique sur les provinces communes.",
    },
]


def _strength_label_fr(r: float | None) -> str:
    if r is None or np.isnan(r):
        return "Non calculable"
    a = abs(r)
    if a >= 0.80:
        lvl = "Très forte"
    elif a >= 0.60:
        lvl = "Forte"
    elif a >= 0.40:
        lvl = "Modérée"
    elif a >= 0.20:
        lvl = "Faible"
    else:
        lvl = "Négligeable"
    direction = "positive" if r > 0 else ("négative" if r < 0 else "nulle")
    return f"{lvl} ({direction})" if a >= 0.10 else "Négligeable"


def _fisher_z_ci(r: float, n: int, alpha: float = 0.05) -> tuple[float | None, float | None]:
    if n < 4 or np.isnan(r) or abs(r) >= 0.999999:
        return None, None
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return float(np.tanh(z - z_crit * se)), float(np.tanh(z + z_crit * se))


def compute_pairwise_correlation(
    x: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
    method: str = "pearson",
    alpha: float = 0.05,
    is_reconstructed: bool = False,
) -> dict[str, Any]:
    """Calcule une corrélation bivariée (Pearson, Spearman ou Kendall) avec IC et garde-fous."""
    sx = pd.Series(x, dtype="float64").replace([np.inf, -np.inf], np.nan)
    sy = pd.Series(y, dtype="float64").replace([np.inf, -np.inf], np.nan)
    pair = pd.DataFrame({"x": sx.to_numpy(), "y": sy.to_numpy()}).dropna()
    n = int(len(pair))

    result: dict[str, Any] = {
        "method": method,
        "n": n,
        "r": None,
        "p_value": None,
        "ci_low": None,
        "ci_high": None,
        "strength_fr": "Non calculable",
        "significant_nominal": False,
        "p_value_valid": not is_reconstructed,
        "warnings": [],
    }

    if n < 4:
        result["warnings"].append(f"Échantillon insuffisant (n = {n} < 4) pour estimer une corrélation fiable.")
        return result

    xv = pair["x"].to_numpy()
    yv = pair["y"].to_numpy()
    if np.isclose(np.std(xv), 0.0) or np.isclose(np.std(yv), 0.0):
        result["warnings"].append("Au moins une des deux variables est constante sur la période alignée (variance nulle).")
        return result

    m = method.lower()
    tie_share_x = 1.0 - (len(np.unique(xv)) / max(1, n))
    tie_share_y = 1.0 - (len(np.unique(yv)) / max(1, n))
    heavy_ties = max(tie_share_x, tie_share_y) > 0.25

    # Détection rapide d'autocorrélation lag-1 (MI-033)
    lag1_ac = 0.0
    if n >= 8:
        try:
            ac_x = float(np.corrcoef(xv[:-1], xv[1:])[0, 1]) if not np.isclose(np.std(xv[:-1]), 0.0) and not np.isclose(np.std(xv[1:]), 0.0) else 0.0
            ac_y = float(np.corrcoef(yv[:-1], yv[1:])[0, 1]) if not np.isclose(np.std(yv[:-1]), 0.0) and not np.isclose(np.std(yv[1:]), 0.0) else 0.0
            lag1_ac = max(abs(ac_x), abs(ac_y))
        except Exception:
            lag1_ac = 0.0

    if m == "pearson":
        r, p = stats.pearsonr(xv, yv)
        ci_low, ci_high = _fisher_z_ci(float(r), n, alpha=alpha)
    elif m == "spearman":
        r, p = stats.spearmanr(xv, yv)
        # MI-033 : ne pas appliquer l'approximation de Fisher-z sur des rangs fortement ex-aequo
        ci_low, ci_high = (None, None) if heavy_ties else _fisher_z_ci(float(r), n, alpha=alpha)
    elif m == "kendall":
        r, p = stats.kendalltau(xv, yv)
        ci_low, ci_high = None, None
    else:
        raise ValueError(f"Méthode de corrélation non supportée : {method}")

    r_f = float(r)
    p_f = float(p)
    autocorr_risk = lag1_ac > 0.55
    p_valid = (not is_reconstructed) and (not autocorr_risk) and (not heavy_ties)
    result.update(
        {
            "r": r_f,
            "p_value": p_f,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "strength_fr": _strength_label_fr(r_f),
            "significant_nominal": bool(p_f < alpha),
            "p_value_valid": p_valid,
            "lag1_autocorr_max": round(lag1_ac, 3),
            "heavy_ties": heavy_ties,
        }
    )

    if is_reconstructed:
        result["warnings"].append(
            "Présence d'observations reconstruites/interpolées sur l'intersection : la p-value nominale iid surestime la significativité."
        )
    if autocorr_risk:
        result["warnings"].append(
            f"Forte autocorrélation temporelle détectée (|ρ₁| = {lag1_ac:.2f}) : les tests iid ne sont pas calibrés ; privilégier l'analyse en différence première (Δ₁)."
        )
    if heavy_ties:
        result["warnings"].append(
            "Paliers/valeurs répétées importants (> 25 % d'ex-aequo) : le nombre effectif de degrés de liberté est inférieur à n."
        )
    return result


def _diff_within_territory_calendar(
    df_aligned: pd.DataFrame,
    cols: list[str],
    date_col: str = "_date",
    territory_col: str = "territory_id",
) -> pd.DataFrame:
    """
    Calcule les variations premières Δ₁ strictement à l'intérieur de chaque territoire
    sur une grille mensuelle complète (MI-031) : ne franchit jamais ni un changement de territoire
    ni une lacune calendaire (ex. 2018–2019).
    """
    has_date = date_col in df_aligned.columns and pd.api.types.is_datetime64_any_dtype(df_aligned[date_col])
    has_terr = territory_col in df_aligned.columns and df_aligned[territory_col].nunique(dropna=True) > 1

    if not has_date and not has_terr:
        return df_aligned[cols].dropna().diff().dropna()

    parts: list[pd.DataFrame] = []
    groups = df_aligned.groupby(territory_col, sort=True) if has_terr else [("__all__", df_aligned)]
    for _, grp in groups:
        sub = grp.dropna(subset=cols).copy()
        if sub.empty:
            continue
        if has_date:
            sub = sub.sort_values(date_col).drop_duplicates(subset=[date_col])
            grid = pd.date_range(sub[date_col].min(), sub[date_col].max(), freq="MS")
            reidx = pd.DataFrame({date_col: grid}).merge(sub[[date_col] + cols], on=date_col, how="left")
            d = reidx[cols].diff().dropna()
        else:
            d = sub[cols].diff().dropna()
        if not d.empty:
            parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def compute_raw_vs_detrended_correlation(
    df_aligned: pd.DataFrame,
    col_x: str,
    col_y: str,
    method: str = "pearson",
    alpha: float = 0.05,
    is_reconstructed: bool = False,
) -> dict[str, Any]:
    """
    Compare la corrélation brute (en niveau) à la corrélation en variations premières (détrendée)
    calculée par territoire sur grille calendaire complète (MI-031).
    """
    if df_aligned.empty or col_x not in df_aligned.columns or col_y not in df_aligned.columns:
        return {"raw": compute_pairwise_correlation([], [], method=method), "detrended": compute_pairwise_correlation([], [], method=method), "spurious_trend_risk": False}

    keep_cols = [col_x, col_y]
    for meta_c in ("_date", "territory_id"):
        if meta_c in df_aligned.columns:
            keep_cols.append(meta_c)
    work = df_aligned[keep_cols].dropna(subset=[col_x, col_y])
    raw_res = compute_pairwise_correlation(work[col_x], work[col_y], method=method, alpha=alpha, is_reconstructed=is_reconstructed)

    diff_df = _diff_within_territory_calendar(work, [col_x, col_y])
    det_res = compute_pairwise_correlation(diff_df[col_x], diff_df[col_y], method=method, alpha=alpha, is_reconstructed=is_reconstructed)

    spurious = False
    if raw_res["r"] is not None and det_res["r"] is not None:
        if abs(raw_res["r"]) >= 0.55 and (abs(det_res["r"]) < 0.25 or np.sign(raw_res["r"]) != np.sign(det_res["r"])):
            spurious = True

    return {
        "raw": raw_res,
        "detrended": det_res,
        "spurious_trend_risk": spurious,
    }


def compute_partial_correlation(
    df_panel: pd.DataFrame,
    col_x: str,
    col_y: str,
    control_cols: list[str],
    method: str = "pearson",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Calcule la corrélation partielle entre col_x et col_y en contrôlant `control_cols` (MI-078)."""
    cols = [col_x, col_y] + [c for c in control_cols if c not in (col_x, col_y)]
    missing_cols = [c for c in cols if c not in df_panel.columns]
    if missing_cols:
        return {"r": None, "p_value": None, "n": 0, "warnings": [f"Colonnes manquantes : {missing_cols}"]}

    sub = df_panel[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    n = int(len(sub))
    k = len(control_cols)
    if n <= k + 4:
        return {"r": None, "p_value": None, "n": n, "warnings": ["Effectif insuffisant pour la corrélation partielle."]}

    m = method.lower()
    partial_warnings: list[str] = []
    if m == "kendall":
        # MI-078 : ne jamais exécuter silencieusement Pearson sous le nom Kendall ; utiliser les rangs Spearman explicitement
        work = sub.rank()
        effective_method = "spearman_rank_residuals"
        partial_warnings.append(
            "La corrélation partielle de Kendall n'est pas définie par résidus MCO : calcul exécuté sur rangs (Spearman partiel)."
        )
    elif m == "spearman":
        work = sub.rank()
        effective_method = "spearman"
    else:
        work = sub.copy()
        effective_method = "pearson"

    z = work[control_cols].to_numpy(dtype=float)
    z_design = np.column_stack([np.ones(n), z])

    x = work[col_x].to_numpy(dtype=float)
    y = work[col_y].to_numpy(dtype=float)
    if np.isclose(np.std(x), 0.0) or np.isclose(np.std(y), 0.0):
        return {"r": None, "p_value": None, "n": n, "warnings": ["Variable constante après alignement."]}

    bx, *_ = np.linalg.lstsq(z_design, x, rcond=None)
    by, *_ = np.linalg.lstsq(z_design, y, rcond=None)
    rx = x - z_design @ bx
    ry = y - z_design @ by
    if np.isclose(np.std(rx), 0.0) or np.isclose(np.std(ry), 0.0):
        return {"r": None, "p_value": None, "n": n, "warnings": ["Les variables de contrôle expliquent totalement la variance."]}

    r = float(np.corrcoef(rx, ry)[0, 1])
    r = float(np.clip(r, -0.9999999, 0.9999999))
    dof = n - k - 2
    t_stat = r * np.sqrt(dof / max(1e-12, 1.0 - r * r))
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=dof))
    ci_low, ci_high = _fisher_z_ci(r, max(4, n - k), alpha=alpha)

    return {
        "r": r,
        "p_value": p_val,
        "n": n,
        "dof": dof,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "strength_fr": _strength_label_fr(r),
        "controls": control_cols,
        "method": effective_method,
        "warnings": partial_warnings,
    }


def compute_lagged_cross_correlation(
    series_x: pd.Series,
    series_y: pd.Series,
    max_lag: int = 12,
    use_diff: bool = True,
    dates: pd.Series | None = None,
    territories: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Calcule la corrélation croisée décalée (lags -max_lag .. +max_lag) sans jamais franchir
    un changement de territoire ni une lacune calendaire (MI-031).
    """
    base = pd.DataFrame(
        {
            "x": pd.to_numeric(series_x, errors="coerce").to_numpy(dtype=float),
            "y": pd.to_numeric(series_y, errors="coerce").to_numpy(dtype=float),
        }
    )
    if dates is not None:
        base["_date"] = pd.to_datetime(dates, errors="coerce").to_numpy()
    if territories is not None:
        base["_terr"] = pd.Series(territories).astype(str).to_numpy()

    base = base.dropna(subset=["x", "y"]).copy()
    if len(base) < 8:
        return pd.DataFrame(columns=["lag", "r", "n", "ci_bound"])

    has_date = "_date" in base.columns and base["_date"].notna().any()
    has_terr = "_terr" in base.columns and base["_terr"].nunique() > 1

    # Construire une grille mensuelle régulière par territoire
    grid_parts: list[pd.DataFrame] = []
    groups = base.groupby("_terr", sort=True) if has_terr else [("__all__", base)]
    for t_key, grp in groups:
        sub = grp.copy()
        if has_date:
            sub = sub.sort_values("_date").drop_duplicates(subset=["_date"])
            full_idx = pd.date_range(sub["_date"].min(), sub["_date"].max(), freq="MS")
            reidx = pd.DataFrame({"_date": full_idx}).merge(sub[["_date", "x", "y"]], on="_date", how="left")
            if use_diff:
                reidx[["x", "y"]] = reidx[["x", "y"]].diff()
            reidx["_terr"] = t_key
            grid_parts.append(reidx)
        else:
            if use_diff:
                sub[["x", "y"]] = sub[["x", "y"]].diff()
            sub["_terr"] = t_key
            grid_parts.append(sub)

    if not grid_parts:
        return pd.DataFrame(columns=["lag", "r", "n", "ci_bound"])

    max_group_len = max(int(g[["x", "y"]].dropna().shape[0]) for g in grid_parts)
    if max_group_len < 6:
        return pd.DataFrame(columns=["lag", "r", "n", "ci_bound"])

    eff_max = min(max_lag, max(1, max_group_len // 3))
    rows = []
    for lag in range(-eff_max, eff_max + 1):
        xs_all = []
        ys_all = []
        for g in grid_parts:
            shifted = g["x"].shift(lag)
            pair = pd.DataFrame({"xs": shifted, "y": g["y"]}).dropna()
            if not pair.empty:
                xs_all.append(pair["xs"].to_numpy(dtype=float))
                ys_all.append(pair["y"].to_numpy(dtype=float))
        if xs_all:
            x_cat = np.concatenate(xs_all)
            y_cat = np.concatenate(ys_all)
            n_pair = len(x_cat)
            if n_pair < 6 or np.isclose(np.std(x_cat), 0.0) or np.isclose(np.std(y_cat), 0.0):
                r_val = np.nan
            else:
                r_val = float(np.corrcoef(x_cat, y_cat)[0, 1])
        else:
            n_pair = 0
            r_val = np.nan
        rows.append(
            {
                "lag": lag,
                "r": r_val,
                "n": int(n_pair),
                "ci_bound": float(1.96 / np.sqrt(max(1, n_pair))),
            }
        )
    return pd.DataFrame(rows)


def _collapse_indicator_series(
    clean_df: pd.DataFrame,
    indicator_key: str,
    spec_agg: str,
    by_territory: bool = False,
) -> pd.DataFrame:
    """
    Agrège proprement un indicateur à la maille (_date) ou (_date, territory_id) en appliquant
    l'anti-double comptage géographique et l'agrégation stock par entité (MI-001, MI-002, MI-032).
    """
    if clean_df.empty:
        return pd.DataFrame()
    from src.indicator_registry import ADDITIVE_REGIONAL_STOCK_KEYS, resolve_non_overlapping_geographic_grain

    work, _ = resolve_non_overlapping_geographic_grain(clean_df, indicator_key)
    if work.empty:
        return pd.DataFrame()
    status_col = "_cell_status" if "_cell_status" in work.columns else "Statut_Donnee"
    work = work.sort_values(["_date", "Segment", "Zone"]).copy()

    if by_territory:
        keys = ["_date", "territory_id"]
        agg_fn = "sum" if spec_agg == "sum" else ("last" if spec_agg == "last" else "mean")
        return (
            work.groupby(keys, sort=True, as_index=False)
            .agg(
                value=("_value", agg_fn),
                official_share=(status_col, lambda s: float(s.isin(["Reelle_Officielle", "Calculee_Donnees_Reelles"]).mean())),
            )
        )

    # Maille date agrégée sur le périmètre : pour un stock additif (population), sommer après last par entité
    if spec_agg == "last" and indicator_key in ADDITIVE_REGIONAL_STOCK_KEYS:
        per_ent = (
            work.groupby(["_date", "Segment", "Zone"], sort=True, as_index=False)
            .agg(
                _v=("_value", "last"),
                _off=(status_col, lambda s: float(s.isin(["Reelle_Officielle", "Calculee_Donnees_Reelles"]).mean())),
            )
        )
        return (
            per_ent.groupby("_date", sort=True, as_index=False)
            .agg(value=("_v", "sum"), official_share=("_off", "mean"))
        )

    agg_fn = "sum" if spec_agg == "sum" else ("last" if spec_agg == "last" else "mean")
    return (
        work.groupby("_date", sort=True, as_index=False)
        .agg(
            value=("_value", agg_fn),
            official_share=(status_col, lambda s: float(s.isin(["Reelle_Officielle", "Calculee_Donnees_Reelles"]).mean())),
        )
    )


def build_aligned_indicator_panel(
    df: pd.DataFrame,
    indicator_keys: list[str],
    reliability_mode: str = "all_observations",
    segment_filter: str | None = None,
    zone_filter: str | None = None,
    year_range: tuple[int, int] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Construit un panel multi-indicateurs rigoureusement aligné dans le temps (et par territoire
    lorsque tous les indicateurs sélectionnés partagent une maille provinciale).

    Chaque indicateur est lu UNIQUEMENT sur son segment natif afin d'éliminer les colonnes
    macroéconomiques/démographiques diffusées (broadcast).
    """
    if not indicator_keys:
        return pd.DataFrame(), {"alignment_grain": "aucun", "warnings": ["Aucun indicateur sélectionné."]}

    extracted: dict[str, pd.DataFrame] = {}
    specs = {}
    warnings: list[str] = []
    official_shares: list[float] = []

    for key in indicator_keys:
        spec = get_indicator_spec(key)
        specs[key] = spec
        # N'appliquer segment_filter que s'il fait partie des segments natifs de cet indicateur
        segs = [segment_filter] if (segment_filter and segment_filter in spec.native_segments) else None
        zones = [zone_filter] if zone_filter else None
        frame = extract_clean_indicator_frame(
            df,
            indicator_key=key,
            reliability_mode=reliability_mode,
            exclude_national=True,
            exclude_composite=True,
            exclude_regional_aggregates=(zone_filter is None and key in ("new_registrations", "accidents", "fatalities", "severe_injuries")),
            segments=segs,
            zones=zones,
            year_range=year_range,
        )
        # MI-032 : ne jamais substituer silencieusement la population d'une autre zone ;
        # seul l'IPC régional macro peut être aligné explicitement par date sur une zone sans IPC propre
        if frame.empty and zone_filter is not None and spec.native_segments == ("Contexte_Economique_IPC",):
            frame = extract_clean_indicator_frame(
                df,
                indicator_key=key,
                reliability_mode=reliability_mode,
                exclude_national=True,
                exclude_composite=True,
                segments=segs,
                zones=None,
                year_range=year_range,
            )
            if not frame.empty:
                warnings.append(
                    f"« {spec.label_fr} » (macro HCP) est disponible à l'échelle Casablanca/Settat et a été aligné par date sur « {zone_filter} »."
                )

        if not frame.empty:
            rel = compute_reliability_profile(frame)
            official_shares.append(rel["official_pct"])
        extracted[key] = frame

    # Déterminer si l'alignement peut se faire par (_date, territory_id) ou par (_date)
    multi_terr_keys = [
        k for k, fr in extracted.items() if not fr.empty and fr["territory_id"].nunique() > 1
    ]
    use_territory = len(multi_terr_keys) == len(indicator_keys) and len(indicator_keys) >= 2 and zone_filter is None

    panel: pd.DataFrame | None = None
    merge_keys = ["_date", "territory_id"] if use_territory else ["_date"]
    grain_label = "Date × Territoire canonique" if use_territory else "Date mensuelle (agrégée sur le périmètre)"

    off_cols: list[str] = []
    for key in indicator_keys:
        fr = extracted[key]
        if fr.empty:
            warnings.append(f"Aucune observation disponible pour « {specs[key].label_fr} » avec les filtres actifs.")
            continue
        collapsed = _collapse_indicator_series(fr, key, specs[key].valid_aggregation, by_territory=use_territory)
        off_col = f"_off_{key}"
        collapsed = collapsed.rename(columns={"value": key, "official_share": off_col})[merge_keys + [key, off_col]]
        off_cols.append(off_col)
        if panel is None:
            panel = collapsed
        else:
            panel = panel.merge(collapsed, on=merge_keys, how="outer")

    if panel is None or panel.empty:
        return pd.DataFrame(), {
            "alignment_grain": grain_label,
            "n_rows": 0,
            "official_pct_mean": 0.0,
            "is_heavily_reconstructed": True,
            "warnings": warnings,
        }

    panel = panel.sort_values(merge_keys).reset_index(drop=True)
    panel["_time_idx"] = (panel["_date"].dt.year - panel["_date"].dt.year.min()) * 12 + panel["_date"].dt.month

    # MI-033 : calculer la part officielle sur les lignes réellement intersectées du panel (pas moyenne globale avant jointure)
    present_keys = [k for k in indicator_keys if k in panel.columns]
    if len(present_keys) >= 2 and off_cols:
        joint_rows = panel.dropna(subset=present_keys)
        if not joint_rows.empty:
            paired_min_off = joint_rows[off_cols].min(axis=1)
            mean_off = round(float(paired_min_off.mean() * 100.0), 1)
        else:
            mean_off = 0.0
    else:
        mean_off = round(float(np.mean(official_shares)), 1) if official_shares else 0.0
    panel = panel.drop(columns=off_cols, errors="ignore")

    return panel, {
        "alignment_grain": grain_label,
        "n_rows": int(len(panel)),
        "period_start": panel["_date"].min().strftime("%Y-%m"),
        "period_end": panel["_date"].max().strftime("%Y-%m"),
        "official_pct_mean": mean_off,
        "is_heavily_reconstructed": mean_off < 50.0,
        "warnings": warnings,
    }


def compute_correlation_matrix(
    df_panel: pd.DataFrame,
    indicator_keys: list[str],
    method: str = "pearson",
    alpha: float = 0.05,
    apply_fdr: bool = True,
    is_reconstructed: bool = False,
) -> dict[str, Any]:
    """
    Calcule la matrice de corrélation complète (r, p-value, n) et le classement des paires
    avec correction de Benjamini–Hochberg (FDR) et comparaison brut vs différencié.
    """
    present = [k for k in indicator_keys if k in df_panel.columns]
    if len(present) < 2:
        return {
            "corr_matrix": pd.DataFrame(),
            "p_matrix": pd.DataFrame(),
            "n_matrix": pd.DataFrame(),
            "ranked_pairs": pd.DataFrame(),
        }

    corr_mat = pd.DataFrame(np.nan, index=present, columns=present, dtype=float)
    p_mat = pd.DataFrame(np.nan, index=present, columns=present, dtype=float)
    n_mat = pd.DataFrame(0, index=present, columns=present, dtype=int)
    pair_rows: list[dict[str, Any]] = []

    for i, ki in enumerate(present):
        corr_mat.loc[ki, ki] = 1.0
        p_mat.loc[ki, ki] = 0.0
        n_mat.loc[ki, ki] = int(df_panel[ki].notna().sum())
        for j in range(i + 1, len(present)):
            kj = present[j]
            cmp_res = compute_raw_vs_detrended_correlation(
                df_panel, ki, kj, method=method, alpha=alpha, is_reconstructed=is_reconstructed
            )
            raw = cmp_res["raw"]
            det = cmp_res["detrended"]
            compat = check_indicator_pair_validity(ki, kj)

            corr_mat.loc[ki, kj] = corr_mat.loc[kj, ki] = raw["r"] if raw["r"] is not None else np.nan
            p_mat.loc[ki, kj] = p_mat.loc[kj, ki] = raw["p_value"] if raw["p_value"] is not None else np.nan
            n_mat.loc[ki, kj] = n_mat.loc[kj, ki] = raw["n"]

            spec_i = get_indicator_spec(ki)
            spec_j = get_indicator_spec(kj)
            pair_rows.append(
                {
                    "Indicateur X": spec_i.label_fr,
                    "Indicateur Y": spec_j.label_fr,
                    "key_x": ki,
                    "key_y": kj,
                    "n": raw["n"],
                    "r (brut)": round(raw["r"], 4) if raw["r"] is not None else None,
                    "IC 95 % bas": round(raw["ci_low"], 3) if raw["ci_low"] is not None else None,
                    "IC 95 % haut": round(raw["ci_high"], 3) if raw["ci_high"] is not None else None,
                    "p-value brute": raw["p_value"],
                    "p-value iid exploitable": bool(raw.get("p_value_valid", False)),
                    "r (différencié)": round(det["r"], 4) if det["r"] is not None else None,
                    "Risque tendance fallacieuse": "Oui" if cmp_res["spurious_trend_risk"] else "Non",
                    "Dépendance mécanique": "Oui" if compat.mechanical_dependency else "Non",
                    "Intensité": raw["strength_fr"],
                }
            )

    ranked = pd.DataFrame(pair_rows)
    if not ranked.empty:
        valid_p = ranked["p-value brute"].notna() & ranked["p-value iid exploitable"]
        ranked["p-value FDR (BH)"] = np.nan
        ranked["Significatif (FDR)"] = np.where(
            ranked["p-value brute"].notna() & ~ranked["p-value iid exploitable"],
            "Non testable (hypothèses iid)",
            "Non testable",
        )
        if apply_fdr and int(valid_p.sum()) >= 1:
            reject, p_adj, _, _ = multipletests(
                ranked.loc[valid_p, "p-value brute"].to_numpy(dtype=float),
                alpha=alpha,
                method="fdr_bh",
            )
            ranked.loc[valid_p, "p-value FDR (BH)"] = p_adj
            ranked.loc[valid_p, "Significatif (FDR)"] = ["Oui" if rj else "Non" for rj in reject]
        ranked["_abs_r"] = ranked["r (brut)"].abs().fillna(-1.0)
        ranked = ranked.sort_values("_abs_r", ascending=False).drop(columns=["_abs_r"]).reset_index(drop=True)

    return {
        "corr_matrix": corr_mat,
        "p_matrix": p_mat,
        "n_matrix": n_mat,
        "ranked_pairs": ranked,
    }
