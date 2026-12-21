"""
Préparation et audit des séries temporelles pour la prévision — Mobility Insights Casablanca–Settat.

Réutilise le registre centralisé (`src/indicator_registry.py`) et les modules statistiques existants :
  - Séparation stricte mensuelle ('MS') vs annuelle ('YS')
  - Respect stock vs flux, exclusion TCSP combiné, benchmarks nationaux et zéros pré-ouverture
  - Extraction du plus long segment continu récent en cas de lacune > 3 mois (sans imputation silencieuse)
  - Détection des variables constantes / quasi-constantes et ruptures structurelles
  - Transparence intégrale sur la part officielle vs reconstruite (~93,1 % globalement sur la base)
  - Éligibilité scientifique des familles de modèles selon la taille d'échantillon et la qualité.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.indicator_registry import (
    extract_clean_indicator_frame,
    get_indicator_spec,
)
from src.statistical_reliability import compute_reliability_profile
from src.statistical_validation import detect_reconstructed_seasonality
from src.time_series_analysis import detect_structural_breaks, prepare_regular_time_series

# Paliers scientifiques d'éligibilité des modèles selon le nombre d'observations valides
MODEL_TIERS: dict[str, dict[str, Any]] = {
    "naive": {"min_obs_m": 12, "min_obs_y": 4, "tier": "Référence", "label_fr": "Naïf (persistance)"},
    "seasonal_naive": {"min_obs_m": 24, "min_obs_y": 5, "tier": "Référence", "label_fr": "Naïf saisonnier"},
    "moving_average": {"min_obs_m": 12, "min_obs_y": 4, "tier": "Référence", "label_fr": "Moyenne mobile"},
    "exponential_smoothing": {"min_obs_m": 14, "min_obs_y": 5, "tier": "Statistique", "label_fr": "Lissage exponentiel (SES)"},
    "holt_winters": {"min_obs_m": 24, "min_obs_y": 6, "tier": "Statistique", "label_fr": "Holt-Winters (amorti)"},
    "arima": {"min_obs_m": 24, "min_obs_y": 8, "tier": "Statistique", "label_fr": "ARIMA"},
    "sarima": {"min_obs_m": 36, "min_obs_y": 999, "tier": "Statistique avancé", "label_fr": "SARIMA (saisonnier)"},
    "sarimax": {"min_obs_m": 36, "min_obs_y": 999, "tier": "Statistique exogène", "label_fr": "SARIMAX (exogènes causaux)"},
    "random_forest": {"min_obs_m": 48, "min_obs_y": 14, "tier": "Machine Learning", "label_fr": "Random Forest Regressor (CART)"},
    "xgboost": {"min_obs_m": 48, "min_obs_y": 14, "tier": "Machine Learning", "label_fr": "GBDT régularisé L2 (style XGBoost)"},
}

# Catalogue des séries cibles principales éligibles à la prévision
FORECAST_TARGET_CATALOG: list[dict[str, Any]] = [
    {
        "id": "tramway_passengers",
        "label_fr": "Demande Tramway Casablanca (Voyageurs/mois)",
        "domain": "Transport public",
        "indicator_key": "monthly_passengers",
        "segment": "Tramway_Casa",
        "zone": None,
        "allow_non_negative": True,
    },
    {
        "id": "tnr_passengers",
        "label_fr": "Demande Train TNR Casa–Settat (Voyageurs/mois)",
        "domain": "Transport ferroviaire",
        "indicator_key": "monthly_passengers",
        "segment": "TNR_Casa_Settat",
        "zone": None,
        "allow_non_negative": True,
    },
    {
        "id": "bus_passengers",
        "label_fr": "Demande Bus Casablanca (Voyageurs/mois)",
        "domain": "Transport public",
        "indicator_key": "monthly_passengers",
        "segment": "Bus_Casa",
        "zone": None,
        "allow_non_negative": True,
    },
    {
        "id": "busway_passengers",
        "label_fr": "Demande Busway Casablanca (Voyageurs/mois — série courte)",
        "domain": "Transport public",
        "indicator_key": "monthly_passengers",
        "segment": "Busway_Casa",
        "zone": None,
        "allow_non_negative": True,
    },
    {
        "id": "highway_a3_traffic",
        "label_fr": "Trafic Autoroutes A3–A31 (Véhicules/jour TMJA)",
        "domain": "Trafic routier",
        "indicator_key": "daily_flow",
        "segment": "Autoroute_A3_A31",
        "zone": None,
        "allow_non_negative": True,
    },
    {
        "id": "permanent_posts_traffic",
        "label_fr": "Trafic Postes Permanents Routiers (Véhicules/jour)",
        "domain": "Trafic routier",
        "indicator_key": "daily_flow",
        "segment": "Trafic_Routier_Postes_Permanents",
        "zone": None,
        "allow_non_negative": True,
    },
    {
        "id": "tramway_saturation",
        "label_fr": "Taux de saturation — Tramway Casablanca (%)",
        "domain": "Saturation",
        "indicator_key": "saturation_rate",
        "segment": "Tramway_Casa",
        "zone": None,
        "allow_non_negative": True,
    },
    {
        "id": "highway_saturation",
        "label_fr": "Taux de saturation — Autoroutes A3–A31 (%)",
        "domain": "Saturation",
        "indicator_key": "saturation_rate",
        "segment": "Autoroute_A3_A31",
        "zone": None,
        "allow_non_negative": True,
    },
    {
        "id": "ipc_transport_casa",
        "label_fr": "IPC Transport — Casablanca (Base 2017 · 100 % Officiel)",
        "domain": "Prix des transports",
        "indicator_key": "ipc_transport",
        "segment": "Contexte_Economique_IPC",
        "zone": "Casablanca",
        "allow_non_negative": True,
    },
    {
        "id": "ipc_fuel_casa",
        "label_fr": "IPC Carburants — Casablanca (Base 2017 · 100 % Officiel)",
        "domain": "Prix des transports",
        "indicator_key": "ipc_fuel",
        "segment": "Contexte_Economique_IPC",
        "zone": "Casablanca",
        "allow_non_negative": True,
    },
    {
        "id": "new_registrations_region",
        "label_fr": "Nouvelles immatriculations — Casablanca–Settat (véh./mois)",
        "domain": "Parc automobile",
        "indicator_key": "new_registrations",
        "segment": "Parc_Automobile",
        "zone": "Casablanca-Settat",
        "allow_non_negative": True,
    },
    {
        "id": "population_casablanca",
        "label_fr": "Population — Préfecture de Casablanca (habitants)",
        "domain": "Démographie",
        "indicator_key": "population",
        "segment": "Contexte_Demographique",
        "zone": "Préfecture de Casablanca",
        "allow_non_negative": True,
    },
    {
        "id": "accidents_grand_casa",
        "label_fr": "Accidents corporels — Grand Casablanca (2007–2013, accidents/mois)",
        "domain": "Sécurité routière",
        "indicator_key": "accidents",
        "segment": "Securite_Routiere",
        "zone": "Grand Casablanca",
        "allow_non_negative": True,
    },
]


@dataclass
class PreparedForecastSeries:
    indicator_key: str
    indicator_label: str
    unit: str
    stock_or_flow: str
    segment: str
    zone: str
    frequency: str
    series_df: pd.DataFrame
    exog_df: pd.DataFrame
    n_observed: int
    n_raw_observed: int
    completeness_pct: float
    max_gap: int
    is_eligible: bool
    ineligibility_reason: str = ""
    eligible_models: list[str] = field(default_factory=list)
    excluded_models: dict[str, str] = field(default_factory=dict)
    projection_2030_justified: bool = False
    projection_2030_reason: str = ""
    reliability: dict[str, Any] = field(default_factory=dict)
    seasonality_audit: dict[str, Any] = field(default_factory=dict)
    structural_breaks: pd.DataFrame = field(default_factory=pd.DataFrame)
    warnings: list[str] = field(default_factory=list)


def _extract_latest_contiguous_block(reg_df: pd.DataFrame, max_allowed_internal_gap: int = 2) -> tuple[pd.DataFrame, bool]:
    """
    Si la série contient une lacune supérieure à `max_allowed_internal_gap` périodes consécutives,
    extrait le bloc contigu le plus récent afin d'éviter toute imputation artificielle sur une longue période.
    """
    if reg_df.empty:
        return reg_df, False
    is_na = reg_df["value"].isna().to_numpy()
    if not is_na.any():
        return reg_df.reset_index(drop=True), False

    # Repérer les runs de NaN > max_allowed_internal_gap
    split_cut = 0
    run_len = 0
    for idx, missing in enumerate(is_na):
        if missing:
            run_len += 1
        else:
            if run_len > max_allowed_internal_gap:
                split_cut = idx
            run_len = 0

    truncated = split_cut > 0
    sub = reg_df.iloc[split_cut:].copy()
    # Retirer d'éventuels NaN en début/fin
    first_valid = sub["value"].first_valid_index()
    last_valid = sub["value"].last_valid_index()
    if first_valid is None or last_valid is None:
        return pd.DataFrame(columns=reg_df.columns), truncated
    sub = sub.loc[first_valid:last_valid].reset_index(drop=True)
    return sub, truncated


def prepare_exogenous_predictors(
    df: pd.DataFrame,
    target_dates: pd.Series,
    frequency: str = "MS",
    reliability_mode: str = "all_observations",
    exclude_indicator: str | None = None,
    as_of_cutoff: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Prépare des prédicteurs exogènes macroéconomiques/démographiques alignés strictement sur `target_dates`
    à partir de leurs segments natifs uniquement (MI-041 : zéro backfill depuis le futur, filtrage causal).
    """
    if target_dates.empty:
        return pd.DataFrame()

    exog_specs = [
        ("ipc_fuel", "Contexte_Economique_IPC", "Casablanca", "exog_ipc_fuel"),
        ("ipc_transport", "Contexte_Economique_IPC", "Casablanca", "exog_ipc_transport"),
        ("unemployment_rate", "Contexte_Economique_IPC", None, "exog_unemployment"),
        ("population", "Contexte_Demographique", "Préfecture de Casablanca", "exog_population_casa"),
    ]
    out = pd.DataFrame({"date": pd.to_datetime(target_dates)}).sort_values("date").reset_index(drop=True)
    min_d, max_d = out["date"].min(), out["date"].max()
    screen_cutoff = pd.Timestamp(as_of_cutoff) if as_of_cutoff is not None else max_d

    for ind_key, seg, zone, col_name in exog_specs:
        if ind_key == exclude_indicator:
            continue
        clean = extract_clean_indicator_frame(
            df,
            indicator_key=ind_key,
            reliability_mode=reliability_mode,
            exclude_national=True,
            exclude_composite=True,
            segments=[seg],
            zones=[zone] if zone else None,
        )
        if clean.empty:
            continue
        prep = prepare_regular_time_series(clean, ind_key, frequency=frequency)
        sdf = prep["series_df"][["date", "value"]].rename(columns={"value": col_name})
        sdf = sdf[(sdf["date"] >= min_d) & (sdf["date"] <= max_d)]
        merged = out[["date"]].merge(sdf, on="date", how="left")

        # MI-041 : évaluer disponibilité et variance uniquement jusqu'à as_of_cutoff, sans aucun bfill du futur
        screen_slice = merged.loc[merged["date"] <= screen_cutoff, col_name]
        if screen_slice.empty or pd.isna(merged[col_name].iloc[0]):
            # Ne jamais rétro-propager une valeur future vers une date antérieure non observée (ex. 2014 -> 2012)
            continue
        coverage = float(screen_slice.notna().mean())
        if coverage >= 0.75 and screen_slice.dropna().nunique() >= 4:
            # Remplissage strictement causal (forward-fill uniquement, zéro bfill)
            filled = merged[col_name].ffill()
            if filled.notna().all() and not np.isclose(filled.loc[merged["date"] <= screen_cutoff].std(ddof=1), 0.0):
                out[col_name] = filled.to_numpy(dtype=float)

    return out


def _unit_for_frequency(spec_unit: str, stock_or_flow: str, valid_aggregation: str, frequency: str) -> str:
    """Adapte explicitement l'unité affichée à la fréquence (MI-076 : évite voyageurs/mois sur totaux annuels)."""
    if frequency != "YS":
        return spec_unit
    if stock_or_flow == "flux" and valid_aggregation == "sum":
        return spec_unit.replace("/mois", "/an")
    if stock_or_flow == "flux" and valid_aggregation == "mean":
        return f"{spec_unit} (TMJA annuel)"
    return spec_unit


def prepare_forecast_series(
    df: pd.DataFrame,
    indicator_key: str,
    segment: str | None = None,
    zone: str | None = None,
    frequency: str = "MS",
    reliability_mode: str = "all_observations",
    use_longest_contiguous: bool = True,
) -> PreparedForecastSeries:
    """
    Prépare une série temporelle rigoureusement auditée et prête pour l'entraînement,
    le backtesting et la prévision.
    """
    spec = get_indicator_spec(indicator_key)
    eff_unit = _unit_for_frequency(spec.unit, spec.stock_or_flow, spec.valid_aggregation, frequency)
    clean = extract_clean_indicator_frame(
        df,
        indicator_key=indicator_key,
        reliability_mode=reliability_mode,
        exclude_national=True,
        exclude_composite=True,
        segments=[segment] if segment else None,
        zones=[zone] if zone else None,
    )

    # MI-016 : exclure les années civiles incomplètes (< 12 mois) lors d'une prévision annuelle
    prep = prepare_regular_time_series(
        clean,
        indicator_key=indicator_key,
        frequency=frequency,
        exclude_incomplete_years=(frequency == "YS"),
    )
    reg_df = prep["series_df"].copy()
    n_raw = int(prep["n_observed"])
    rel = prep["reliability"]
    seas_audit = prep["seasonality_audit"]
    warns = list(prep["warnings"])

    if reg_df.empty or n_raw == 0:
        return PreparedForecastSeries(
            indicator_key=indicator_key,
            indicator_label=spec.label_fr,
            unit=eff_unit,
            stock_or_flow=spec.stock_or_flow,
            segment=segment or "Tous natifs",
            zone=zone or "Agrégé",
            frequency=frequency,
            series_df=pd.DataFrame(columns=["date", "value", "event"]),
            exog_df=pd.DataFrame(),
            n_observed=0,
            n_raw_observed=0,
            completeness_pct=0.0,
            max_gap=0,
            is_eligible=False,
            ineligibility_reason="Aucune observation disponible avec les filtres sélectionnés.",
            reliability=rel,
            seasonality_audit=seas_audit,
            warnings=warns,
        )

    is_na_raw = reg_df["value"].isna()
    max_gap_raw = int((is_na_raw.groupby((~is_na_raw).cumsum()).cumsum()).max()) if is_na_raw.any() else 0

    work_df = reg_df.copy()
    truncated = False
    if use_longest_contiguous and max_gap_raw > 2:
        work_df, truncated = _extract_latest_contiguous_block(reg_df, max_allowed_internal_gap=2)
        if truncated and not work_df.empty:
            warns.append(
                f"Lacune historique majeure ({max_gap_raw} périodes manquantes consécutives) : "
                f"le segment continu le plus récent ({work_df['date'].min().strftime('%Y-%m')} → "
                f"{work_df['date'].max().strftime('%Y-%m')}, n = {int(work_df['value'].notna().sum())}) "
                "a été retenu afin d'éviter toute imputation artificielle."
            )

    # Remplissage contrôlé uniquement pour les micro-trous isolés (<= 2 périodes) via ffill causal
    n_micro_gaps = int(work_df["value"].isna().sum())
    if n_micro_gaps > 0:
        work_df["value"] = work_df["value"].ffill(limit=2)
        warns.append(f"{n_micro_gaps} trou(s) ponctuel(s) (≤ 2 périodes) comblé(s) par report causal (forward-fill).")
    work_df = work_df.dropna(subset=["value"]).reset_index(drop=True)

    # MI-042 : recalculer la fiabilité et l'audit saisonnier STRICTEMENT sur les dates retenues après troncature
    if not work_df.empty and not clean.empty:
        d_start_ret = work_df["date"].min()
        d_end_ret = work_df["date"].max()
        if frequency == "YS":
            retained_clean = clean[clean["_date"].dt.year.between(d_start_ret.year, d_end_ret.year)].copy()
        else:
            retained_clean = clean[clean["_date"].between(d_start_ret, d_end_ret)].copy()
        if not retained_clean.empty:
            rel = compute_reliability_profile(retained_clean)
            seas_audit = detect_reconstructed_seasonality(retained_clean)

    n_obs = int(len(work_df))
    vals = work_df["value"].to_numpy(dtype=float)
    n_uniq = int(pd.Series(vals).nunique())
    std_v = float(np.std(vals, ddof=1)) if n_obs >= 2 else 0.0
    mean_v = float(np.mean(vals)) if n_obs >= 1 else 0.0
    cv = abs(std_v / mean_v) if mean_v != 0 else 0.0

    # Avertissement majeur sur la fiabilité des données reconstruites (limitation centrale)
    rec_pct = float(seas_audit.get("reconstructed_pct", 0.0))
    if rec_pct >= 50.0:
        warns.append(
            f"Limitation majeure de fiabilité : {rec_pct:.1f} % des observations retenues sont mixtes, "
            "interpolées ou estimées (~93,1 % sur l'ensemble du dataset). Les prévisions héritent des hypothèses de reconstruction."
        )

    # MI-054 : alerter explicitement si la dernière observation est ancienne (< 2022)
    last_year = int(work_df["date"].dt.year.max()) if not work_df.empty else 0
    if last_year > 0 and last_year < 2022:
        warns.append(
            f"Origine historique ancienne (dernière observation en {last_year}) : les valeurs projetées constituent "
            "un scénario historique post-clôture et non une prévision actuelle."
        )

    # Détection de ruptures structurelles
    breaks_df = detect_structural_breaks(work_df, z_threshold=2.8) if n_obs >= 12 else pd.DataFrame()
    if not breaks_df.empty:
        warns.append(
            f"{len(breaks_df)} rupture(s) structurelle(s) détectée(s) (ex. {breaks_df['Date'].iloc[0]}) : "
            "les erreurs historiques peuvent être amplifiées sur les périodes de choc (COVID-19, nouvelles lignes)."
        )

    # Vérification d'éligibilité générale (MI-049 : exiger >= 6 points annuels pour un split 3-blocs valide)
    min_needed = 12 if frequency == "MS" else 6
    is_eligible = True
    inelig_reason = ""
    if n_obs < min_needed:
        is_eligible = False
        inelig_reason = f"Série trop courte (n = {n_obs} < {min_needed} observations requises pour la fréquence {'mensuelle' if frequency == 'MS' else 'annuelle'})."
    elif n_uniq <= 3 or (n_obs >= 6 and cv < 0.002):
        is_eligible = False
        inelig_reason = f"Variable constante ou en paliers ({n_uniq} valeurs uniques, CV = {cv * 100:.2f} %) : la prévision statistique est sans objet."

    # Prédicteurs exogènes alignés avec screening causal jusqu'à la fin estimée de Train+Val (MI-041)
    train_val_cutoff = work_df["date"].iloc[max(0, int(n_obs * 0.75) - 1)] if n_obs > 0 else None
    exog_df = (
        prepare_exogenous_predictors(
            df,
            work_df["date"],
            frequency=frequency,
            reliability_mode=reliability_mode,
            exclude_indicator=indicator_key,
            as_of_cutoff=train_val_cutoff,
        )
        if is_eligible
        else pd.DataFrame()
    )
    has_exog = len([c for c in exog_df.columns if c != "date"]) >= 1

    # Éligibilité modèle par modèle (MI-048, MI-054 : verrouiller ML sur fenêtre utile réelle & exclure seasonal_naive annuel)
    eligible_models: list[str] = []
    excluded_models: dict[str, str] = {}
    if is_eligible:
        for m_key, m_meta in MODEL_TIERS.items():
            req = m_meta["min_obs_m"] if frequency == "MS" else m_meta["min_obs_y"]
            # MI-054 : en fréquence annuelle (season=1), Naïf saisonnier est identique à la persistance Naïve
            if frequency == "YS" and m_key == "seasonal_naive":
                excluded_models[m_key] = "Redondant avec le Naïf (persistance) en fréquence annuelle (saison = 1)."
                continue
            # MI-048 : en ML récursif, exiger suffisamment de lignes supervisées après warmup dans le bloc Train
            if m_key in ("random_forest", "xgboost"):
                req_ml = 48 if frequency == "MS" else 24
                if n_obs < req_ml:
                    excluded_models[m_key] = (
                        f"Fenêtre d'entraînement supervisée insuffisante après décalages (n = {n_obs} < {req_ml} requis pour éviter le repli SES)."
                    )
                    continue
            if m_key == "sarimax" and not has_exog:
                excluded_models[m_key] = "Aucun prédicteur exogène causal disponible sans backfill (couverture ≥ 75 %)."
            elif n_obs < req:
                excluded_models[m_key] = (
                    "Non applicable en fréquence annuelle."
                    if req >= 999
                    else f"Historique insuffisant (n = {n_obs} < {req} observations requises)."
                )
            else:
                eligible_models.append(m_key)

    # Éligibilité des projections annuelles jusqu'en 2030 : l'historique doit couvrir au moins
    # autant de périodes que l'horizon extrapolé (en plus du minimum de données de base).
    last_observed_date = pd.Timestamp(work_df["date"].max()) if not work_df.empty else pd.NaT
    if frequency == "MS":
        projection_horizon = (
            (2030 - last_observed_date.year) * 12 + (12 - last_observed_date.month)
            if pd.notna(last_observed_date) else 0
        )
        minimum_history = 36
    else:
        projection_horizon = max(0, 2030 - last_year)
        minimum_history = 6

    if not is_eligible:
        proj_2030_ok = False
        proj_2030_reason = inelig_reason
    elif last_year < 2022:
        proj_2030_ok = False
        proj_2030_reason = f"Dernière observation trop ancienne ({last_year} < 2022) : extrapolation jusqu'en 2030 non justifiable scientifiquement."
    elif projection_horizon <= 0:
        proj_2030_ok = False
        proj_2030_reason = "La série atteint déjà ou dépasse décembre 2030 : aucune extrapolation future vers 2030 n'est nécessaire."
    elif n_obs < minimum_history or n_obs < projection_horizon:
        proj_2030_ok = False
        proj_2030_reason = (
            f"Historique insuffisant pour l'horizon jusqu'en 2030 : {n_obs} période(s) observée(s) "
            f"pour {projection_horizon} période(s) à extrapoler (minimum de base : {minimum_history})."
        )
    else:
        proj_2030_ok = True
        proj_2030_reason = (
            f"Projection conditionnelle jusqu'en 2030 calculable (historique jusqu'en {last_year}, "
            f"n = {n_obs}, horizon = {projection_horizon} période(s)). "
            "L'horizon extrapolé ne dépasse pas la longueur de l'historique observé."
        )

    return PreparedForecastSeries(
        indicator_key=indicator_key,
        indicator_label=spec.label_fr,
        unit=eff_unit,
        stock_or_flow=spec.stock_or_flow,
        segment=segment or "Tous natifs",
        zone=zone or (str(clean["Zone"].iloc[0]) if not clean.empty and clean["Zone"].nunique() == 1 else "Agrégé"),
        frequency=frequency,
        series_df=work_df,
        exog_df=exog_df,
        n_observed=n_obs,
        n_raw_observed=n_raw,
        completeness_pct=float(prep["completeness_pct"]),
        max_gap=max_gap_raw,
        is_eligible=is_eligible,
        ineligibility_reason=inelig_reason,
        eligible_models=eligible_models,
        excluded_models=excluded_models,
        projection_2030_justified=proj_2030_ok,
        projection_2030_reason=proj_2030_reason,
        reliability=rel,
        seasonality_audit=seas_audit,
        structural_breaks=breaks_df,
        warnings=warns,
    )


def audit_forecastable_series(df: pd.DataFrame, reliability_mode: str = "all_observations") -> pd.DataFrame:
    """Audite l'ensemble du catalogue de séries prévisibles et retourne un tableau d'éligibilité."""
    rows = []
    for item in FORECAST_TARGET_CATALOG:
        p = prepare_forecast_series(
            df,
            indicator_key=item["indicator_key"],
            segment=item["segment"],
            zone=item["zone"],
            frequency="MS",
            reliability_mode=reliability_mode,
        )
        period_str = (
            f"{p.series_df['date'].min().strftime('%Y-%m')} → {p.series_df['date'].max().strftime('%Y-%m')}"
            if not p.series_df.empty
            else "—"
        )
        rows.append(
            {
                "Série cible": item["label_fr"],
                "Domaine": item["domain"],
                "Obs. retenues (n)": p.n_observed,
                "Période continue": period_str,
                "Part officielle (%)": p.reliability.get("official_pct", 0.0),
                "Part reconstruite (%)": p.seasonality_audit.get("reconstructed_pct", 0.0),
                "Modèles éligibles": len(p.eligible_models),
                "Projection 2030": "Oui (conditionnelle)" if p.projection_2030_justified else "Non justifiée",
                "Statut": "Éligible" if p.is_eligible else f"Restreinte ({p.ineligibility_reason[:48]})",
            }
        )
    return pd.DataFrame(rows)
