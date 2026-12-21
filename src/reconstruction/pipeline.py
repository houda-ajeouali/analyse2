"""
Orchestrateur complet du pipeline de reconstruction historique (Phases 7, 8 & 13).

Génère de façon 100 % déterministe et reproductible :
  - `data/reconstruction/mobilite_casa_settat_candidate.csv` (même schéma exact de 48 colonnes)
  - `data/reconstruction/reconstruction_metadata.csv` (provenance & incertitude au niveau indicateur)
  - `data/reconstruction/reconstruction_change_log.csv` (journal exhaustif de chaque cellule modifiée)
  - `data/reconstruction/reconstruction_validation_results.csv`
  - Tous les rapports Markdown (`RECONSTRUCTION_BASELINE_AUDIT.md`, `RECONSTRUCTION_VALIDATION.md`,
    `DATASET_COMPARISON.md`, `STATISTICAL_SENSITIVITY_ANALYSIS.md`).

Garanties invariantes :
  - Le fichier original `mobilite_casa_settat_final.csv` n'est JAMAIS modifié (vérifié SHA-256).
  - Les 462 observations officielles (`Reelle_Officielle` + `Calculee_Donnees_Reelles`) restent
    strictement identiques octet par octet.
  - Le taux d'authenticité reste rigoureusement égal à 6,87 % avant et après.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.reconstruction.audit import run_baseline_audit, write_baseline_audit_report
from src.reconstruction.indicator_registry import (
    OFFICIAL_STATUSES,
    RECONSTRUCTION_SPECS,
    RELIABILITY_CATEGORIES,
)
from src.reconstruction.interpolation import (
    estimate_empirical_seasonal_factors,
    kalman_state_space_smooth,
    linear_interpolate,
    pchip_interpolate,
)
from src.reconstruction.method_selection import select_best_methods_from_validation
from src.reconstruction.provenance import (
    METADATA_COLUMNS,
    infer_indicator_level_provenance,
    verify_official_rows_preserved,
    verify_original_dataset_immutability,
)
from src.reconstruction.reconciliation import (
    hamilton_integer_round,
    reconcile_securite_routiere_geography,
    reconcile_tcsp_2025,
    verify_physical_constraints,
)
from src.reconstruction.temporal_disaggregation import (
    denton_cholette_proportional,
    month_days_vector,
)
from src.reconstruction.uncertainty import (
    CalibratedUncertaintyModel,
    apply_calibrated_interval,
    calibrate_uncertainty_models,
)
from src.reconstruction.validation import run_all_validation_experiments, write_validation_report

logger = logging.getLogger(__name__)


def _apply_denton_to_block(
    cand: pd.DataFrame,
    mask: pd.Series,
    column: str,
    constraint_type: str = "sum",
    use_neutral_indicator: bool = False,
    integer_valued: bool = True,
    round_decimals: int | None = None,
) -> dict[int, tuple[float, float]]:
    """
    Applique Denton–Cholette proportionnel sur un bloc temporel consécutif d'observations
    reconstruites (en excluant toute ligne officielle) et retourne les écarts annuels.
    """
    sub = cand.loc[mask].sort_values("Date").copy()
    if sub.empty or sub["Statut_Donnee"].isin(OFFICIAL_STATUSES).any():
        return {}
    vals = pd.to_numeric(sub[column], errors="coerce").to_numpy(dtype=float)
    if np.any(~np.isfinite(vals)):
        return {}

    dates = pd.to_datetime(sub["Date"], errors="coerce")
    if dates.isna().any():
        return {}
    yrs = sub["Annee"].to_numpy(dtype=int)
    mos = sub["Mois"].to_numpy(dtype=int)
    date_years = dates.dt.year.to_numpy(dtype=int)
    date_months = dates.dt.month.to_numpy(dtype=int)
    serial = date_years * 12 + date_months
    if (
        len(np.unique(serial)) != len(serial)
        or (len(serial) > 1 and not np.all(np.diff(serial) == 1))
        or not np.array_equal(yrs, date_years)
        or not np.array_equal(mos, date_months)
    ):
        return {}
    days = month_days_vector(yrs, mos)

    annual_targets: dict[int, float] = {}
    for yr in np.unique(yrs):
        idx = np.where(yrs == yr)[0]
        if len(idx) == 12 and np.array_equal(np.sort(mos[idx]), np.arange(1, 13)):
            if constraint_type == "sum":
                raw_sum = float(np.sum(vals[idx]))
                annual_targets[int(yr)] = float(int(round(raw_sum))) if integer_valued else raw_sum
            elif constraint_type == "calendar_weighted_mean":
                w = days[idx] / float(np.sum(days[idx]))
                annual_targets[int(yr)] = float(np.sum(w * vals[idx]))
            else:
                annual_targets[int(yr)] = float(np.mean(vals[idx]))

    if not annual_targets:
        return {}

    if use_neutral_indicator:
        ind = (days / 30.4375) if constraint_type == "sum" else np.ones(len(vals), dtype=float)
    else:
        # Utiliser le profil intra-annuel documenté existant (parts mensuelles médianes par mois)
        shares = np.ones(len(vals), dtype=float)
        for yr in np.unique(yrs):
            idx = np.where(yrs == yr)[0]
            if len(idx) == 12 and np.array_equal(np.sort(mos[idx]), np.arange(1, 13)) and float(np.mean(vals[idx])) > 1e-9:
                shares[idx] = vals[idx] / float(np.mean(vals[idx]))
        prof = np.array([float(np.median(shares[mos == m])) if np.any(mos == m) else 1.0 for m in range(1, 13)])
        prof = prof / max(1e-9, float(np.mean(prof)))
        ind = np.array([prof[m - 1] for m in mos], dtype=float)

    new_vals = denton_cholette_proportional(
        yrs,
        mos,
        ind,
        annual_targets,
        constraint_type=constraint_type,
        non_negative=True,
    )

    if integer_valued and constraint_type == "sum":
        for yr, tgt in annual_targets.items():
            idx = np.where(yrs == yr)[0]
            if len(idx) == 12 and np.array_equal(np.sort(mos[idx]), np.arange(1, 13)):
                new_vals[idx] = hamilton_integer_round(new_vals[idx], target_sum=int(round(tgt))).astype(float)
    elif round_decimals is not None:
        new_vals = np.round(new_vals, round_decimals)

    cand.loc[sub.index, column] = new_vals

    # Retourner vérification des totaux annuels (avant, après)
    reconcil: dict[int, tuple[float, float]] = {}
    for yr, tgt in annual_targets.items():
        idx = np.where(yrs == yr)[0]
        if constraint_type == "sum":
            after_v = float(np.sum(new_vals[idx]))
        elif constraint_type == "calendar_weighted_mean":
            w = days[idx] / float(np.sum(days[idx]))
            after_v = float(np.sum(w * new_vals[idx]))
        else:
            after_v = float(np.mean(new_vals[idx]))
        reconcil[yr] = (tgt, after_v)
    return reconcil


def _recompute_derived_transport_columns(
    orig: pd.DataFrame,
    cand: pd.DataFrame,
    segment: str,
    zone: str,
    primary_col: str,
) -> None:
    """
    Met à jour de façon algébriquement cohérente les colonnes dérivées (`Usagers_ou_Vehicules_Jour_Estime`,
    `Taux_Saturation_Pct`, `Indice_Frequentation_Base100`, `Variation_Mensuelle_Pct`, `Variation_Annuelle_Pct`)
    EXCLUSIVEMENT sur les lignes reconstruites dont le flux primaire a évolué.
    """
    mask = (cand["Segment"] == segment) & (cand["Zone"] == zone)
    sub_idx = cand.loc[mask].sort_values("Date").index
    if len(sub_idx) == 0:
        return

    is_off = cand.loc[sub_idx, "Statut_Donnee"].isin(OFFICIAL_STATUSES).to_numpy()
    yrs = cand.loc[sub_idx, "Annee"].to_numpy(dtype=int)
    mos = cand.loc[sub_idx, "Mois"].to_numpy(dtype=int)
    days = month_days_vector(yrs, mos)

    orig_p = pd.to_numeric(orig.loc[sub_idx, primary_col], errors="coerce").to_numpy(dtype=float)
    cand_p = pd.to_numeric(cand.loc[sub_idx, primary_col], errors="coerce").to_numpy(dtype=float)

    # 1. Si primary_col == Voyageurs_Mois, synchroniser Usagers_ou_Vehicules_Jour_Estime sur jours calendaires
    if primary_col == "Voyageurs_Mois":
        new_daily = cand.loc[sub_idx, "Usagers_ou_Vehicules_Jour_Estime"].to_numpy(dtype=float).copy()
        for i in range(len(sub_idx)):
            if not is_off[i] and np.isfinite(cand_p[i]) and np.isfinite(orig_p[i]) and abs(cand_p[i] - orig_p[i]) > 1e-6 and np.isfinite(new_daily[i]):
                new_daily[i] = round(float(cand_p[i] / days[i]), 1)
        cand.loc[sub_idx, "Usagers_ou_Vehicules_Jour_Estime"] = new_daily

    # 2. Ajuster Taux_Saturation_Pct uniquement si le flux primaire de la ligne a été réellement modifié
    if cand.loc[sub_idx, "Taux_Saturation_Pct"].notna().any():
        sat = cand.loc[sub_idx, "Taux_Saturation_Pct"].to_numpy(dtype=float).copy()
        for i in range(len(sub_idx)):
            if (
                not is_off[i]
                and np.isfinite(sat[i])
                and np.isfinite(orig_p[i])
                and orig_p[i] > 1e-6
                and np.isfinite(cand_p[i])
                and abs(cand_p[i] - orig_p[i]) > 1e-6
            ):
                sat[i] = round(min(150.0, max(0.0, sat[i] * (cand_p[i] / orig_p[i]))), 1)
        cand.loc[sub_idx, "Taux_Saturation_Pct"] = sat

    # 3. Ajuster Indice_Frequentation_Base100 uniquement sur les lignes effectivement modifiées
    if cand.loc[sub_idx, "Indice_Frequentation_Base100"].notna().any():
        idx100 = cand.loc[sub_idx, "Indice_Frequentation_Base100"].to_numpy(dtype=float).copy()
        for i in range(len(sub_idx)):
            if (
                not is_off[i]
                and np.isfinite(idx100[i])
                and np.isfinite(orig_p[i])
                and orig_p[i] > 1e-6
                and np.isfinite(cand_p[i])
                and abs(cand_p[i] - orig_p[i]) > 1e-6
            ):
                idx100[i] = round(max(0.0, idx100[i] * (cand_p[i] / orig_p[i])), 1)
        cand.loc[sub_idx, "Indice_Frequentation_Base100"] = idx100

    # 4. Recalculer Variation_Mensuelle_Pct et Variation_Annuelle_Pct sur lignes reconstruites affectées
    v_mom = cand.loc[sub_idx, "Variation_Mensuelle_Pct"].to_numpy(dtype=float).copy()
    v_yoy = cand.loc[sub_idx, "Variation_Annuelle_Pct"].to_numpy(dtype=float).copy()
    serial = yrs * 12 + mos
    changed_mask = np.isfinite(cand_p) & np.isfinite(orig_p) & (np.abs(cand_p - orig_p) > 1e-6)
    for i in range(len(sub_idx)):
        if is_off[i]:
            continue
        if i >= 1 and serial[i] - serial[i - 1] == 1 and np.isfinite(v_mom[i]):
            if changed_mask[i] or changed_mask[i - 1]:
                if np.isfinite(cand_p[i]) and np.isfinite(cand_p[i - 1]) and cand_p[i - 1] > 1e-6:
                    v_mom[i] = round(100.0 * (cand_p[i] - cand_p[i - 1]) / cand_p[i - 1], 2)
                else:
                    v_mom[i] = np.nan
        if i >= 12 and serial[i] - serial[i - 12] == 12 and np.isfinite(v_yoy[i]):
            if changed_mask[i] or changed_mask[i - 12]:
                if np.isfinite(cand_p[i]) and np.isfinite(cand_p[i - 12]) and cand_p[i - 12] > 1e-6:
                    v_yoy[i] = round(100.0 * (cand_p[i] - cand_p[i - 12]) / cand_p[i - 12], 2)
                else:
                    v_yoy[i] = np.nan
    cand.loc[sub_idx, "Variation_Mensuelle_Pct"] = v_mom
    cand.loc[sub_idx, "Variation_Annuelle_Pct"] = v_yoy


def build_candidate_dataset(
    original_df: pd.DataFrame,
    validation_out: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """
    Génère le jeu de données candidat amélioré de manière sélective, guidée par les résultats
    empiriques de la Phase 4, ainsi que :
      - `candidate_df` (exactement 6 724 × 48, schéma strictement identique)
      - `metadata_df` (`reconstruction_metadata.csv`)
      - `change_log_df` (`reconstruction_change_log.csv`)
      - `reconciliation_summary` (vérifications annuelles, géographiques, TCSP et physiques).
    """
    cand = original_df.copy(deep=True)
    res_df: pd.DataFrame = validation_out["results_df"]
    empirical_residuals: dict[tuple[str, str, int], np.ndarray] = validation_out["empirical_residuals"]
    decisions = select_best_methods_from_validation(res_df)
    unc_models = calibrate_uncertainty_models(empirical_residuals, level=0.80, min_residuals=8, seed=seed)

    # Registre des méthodes appliquées et raisons par `(row_idx, col)` pour la traçabilité complète
    applied_info: dict[tuple[int, str], dict[str, Any]] = {}
    kalman_std_store: dict[tuple[int, str], float] = {}
    reconcil_logs: list[dict[str, Any]] = []

    def _tag_block(
        indices: pd.Index,
        col: str,
        method_name: str,
        reason: str,
        benchmark_ref: str,
        benchmark_period: str,
        rel_cat: str,
        val_status: str,
        gap_len: int,
        val_family: str | None = None,
        val_method_key: str | None = None,
        val_gap_key: int | None = None,
    ) -> None:
        # A model benchmark cannot be described as direct validation when the production gap is longer.
        if val_gap_key is not None and gap_len > val_gap_key:
            val_status = f"Validation extrapolée (lacune {gap_len} mois > banc {val_gap_key} mois)"
        for idx in indices:
            if cand.at[idx, "Statut_Donnee"] in OFFICIAL_STATUSES:
                continue
            applied_info[(int(idx), col)] = {
                "method": method_name,
                "reason": reason,
                "benchmark_ref": benchmark_ref,
                "benchmark_period": benchmark_period,
                "reliability_category": rel_cat,
                "validation_status": val_status,
                "gap_length": gap_len,
                "val_family": val_family,
                "val_method_key": val_method_key,
                "val_gap_key": val_gap_key,
            }

    # =========================================================================
    # 1. SÉCURITÉ ROUTIÈRE (Nombre_Accidents, Nombre_Deces, Blesses_Graves, Blesses_Legers)
    #    - 2016, 2017, 2020 Mixte : Denton-Cholette neutre + arrondi entier Hamilton
    #    - Réconciliation géographique régionale = somme des composantes provinciales
    #    - 2008–2011 Grand Casablanca Interpolée : Lisseur de Kalman RTS + arrondi entier
    # =========================================================================
    sr_cols = ["Nombre_Accidents", "Nombre_Deces", "Nombre_Blesses_Graves", "Nombre_Blesses_Legers"]
    sr_mixte = cand[(cand["Segment"] == "Securite_Routiere") & (cand["Statut_Donnee"] == "Mixte_Reelle_Estimee")]
    for zone in sorted(sr_mixte["Zone"].unique()):
        for col in sr_cols:
            # 2016-2017 bloc consécutif et 2020 isolé
            for yr_list in ([2016, 2017], [2020]):
                m = (
                    (cand["Segment"] == "Securite_Routiere")
                    & (cand["Zone"] == zone)
                    & (cand["Annee"].isin(yr_list))
                    & (cand["Statut_Donnee"] == "Mixte_Reelle_Estimee")
                )
                if m.sum() == 0 or cand.loc[m, col].isna().any():
                    continue
                rec = _apply_denton_to_block(
                    cand,
                    m,
                    col,
                    constraint_type="sum",
                    use_neutral_indicator=True,
                    integer_valued=True,
                )
                for yr, (tgt, aft) in rec.items():
                    reconcil_logs.append(
                        {"Segment": "Securite_Routiere", "Zone": zone, "Indicateur": col, "Annee": yr, "Cible": tgt, "Apres": aft, "Ecart": round(aft - tgt, 6)}
                    )
                val_st = "Empiriquement validée (directe)" if col in ("Nombre_Accidents", "Nombre_Deces") else "Validation transférée (même domaine)"
                _tag_block(
                    cand.loc[m].index,
                    col,
                    "Denton-Cholette neutre + arrondi entier Hamilton",
                    "Suppression des valeurs décimales impossibles (-24,4 % sMAPE vs pro-rata 2007) et conservation exacte des totaux annuels NARSA/MTL.",
                    "Bilans annuels provinciaux MTL / NARSA",
                    f"{min(yr_list)}–{max(yr_list)}",
                    RELIABILITY_CATEGORIES["validated_constrained"] if col in ("Nombre_Accidents", "Nombre_Deces") else RELIABILITY_CATEGORIES["weakly_validated_constrained"],
                    val_st,
                    gap_len=12,
                    val_family="road_safety",
                    val_method_key="denton_cholette_neutral",
                    val_gap_key=12,
                )

    # Réconciliation géographique régionale Casablanca-Settat = somme des provinces disjointes (2016, 2017, 2020)
    geo_sr_logs = reconcile_securite_routiere_geography(cand)

    # Grand Casablanca 2008–2011 (Interpolee entre 2007 officiel et 2012–2013 officiel) -> Kalman RTS + entier
    gc_sr_mask = (cand["Segment"] == "Securite_Routiere") & (cand["Zone"] == "Grand Casablanca")
    gc_idx = cand.loc[gc_sr_mask].sort_values("Date").index
    if len(gc_idx) == 84:
        gc_off = cand.loc[gc_idx, "Statut_Donnee"].isin(OFFICIAL_STATUSES).to_numpy()
        gc_mos = cand.loc[gc_idx, "Mois"].to_numpy(dtype=int)
        for col in ("Nombre_Accidents", "Nombre_Deces"):
            raw = pd.to_numeric(cand.loc[gc_idx, col], errors="coerce").to_numpy(dtype=float)
            sparse = np.where(gc_off, raw, np.nan)
            smooth_m, smooth_s = kalman_state_space_smooth(sparse, months=gc_mos, seasonal=False, non_negative=True)
            rounded = np.where(gc_off, raw, np.round(smooth_m))
            cand.loc[gc_idx, col] = rounded
            interp_indices = gc_idx[~gc_off]
            for pos_i, row_i in enumerate(gc_idx):
                if not gc_off[pos_i]:
                    kalman_std_store[(int(row_i), col)] = float(smooth_s[pos_i])
            _tag_block(
                interp_indices,
                col,
                "Lisseur d'espace d'états Kalman RTS + arrondi entier",
                "Remplacement de l'interpolation décimale 2008–2011 par lisseur Kalman RTS validé (-3,8 % sMAPE) avec entiers exacts.",
                "Ancres mensuelles officielles Gendarmerie Royale (2007, 2012–2013)",
                "2008–2011",
                RELIABILITY_CATEGORIES["unconstrained_model"],
                "Validation extrapolée (lacune 48 mois > banc 6 mois)",
                gap_len=48,
                val_family="road_safety",
                val_method_key="kalman_state_space",
                val_gap_key=6,
            )

    # =========================================================================
    # 1b. RECALCUL DES KPI DÉPENDANTS (MoM / YoY) SUR SÉCURITÉ ROUTIÈRE
    # =========================================================================
    for zone in sorted(cand.loc[cand["Segment"] == "Securite_Routiere", "Zone"].unique()):
        _recompute_derived_transport_columns(original_df, cand, "Securite_Routiere", zone, "Nombre_Accidents")

    # =========================================================================
    # 2. TRAFIC ROUTIER POSTES PERMANENTS (42 mois Calculee_Donnees_Reelles verrouillés)
    #    - Lacunes intérieures 2018, 2019, 2023 et fin 2024 : PCHIP validé (-37,3 % vs complétion saisonnière)
    #    - 2020 (choc COVID-19) conservé intact car le confinement mars-juin 2020 est exogène
    # =========================================================================
    trp_mask = cand["Segment"] == "Trafic_Routier_Postes_Permanents"
    trp_idx = cand.loc[trp_mask].sort_values("Date").index
    if len(trp_idx) == 84:
        trp_off = cand.loc[trp_idx, "Statut_Donnee"].isin(OFFICIAL_STATUSES).to_numpy()
        trp_yrs = cand.loc[trp_idx, "Annee"].to_numpy(dtype=int)
        raw_trp = pd.to_numeric(cand.loc[trp_idx, "Usagers_ou_Vehicules_Jour_Estime"], errors="coerce").to_numpy(dtype=float)
        # Garder 2020 (COVID), les 42 mois réels et les bords hors plage (pas d'extrapolation de bord) comme ancres fixes
        anchor_mask = trp_off | (trp_yrs == 2020)
        first_real = int(np.argmax(trp_off))
        last_real = len(trp_off) - 1 - int(np.argmax(trp_off[::-1]))
        interior_trp = np.zeros(len(trp_off), dtype=bool)
        interior_trp[first_real : last_real + 1] = True
        mod_mask_trp = interior_trp & (~anchor_mask)
        sparse_trp = np.where(~mod_mask_trp, raw_trp, np.nan)
        pchip_trp = np.round(pchip_interpolate(sparse_trp, non_negative=True), 1)
        cand.loc[trp_idx, "Usagers_ou_Vehicules_Jour_Estime"] = np.where(mod_mask_trp, pchip_trp, raw_trp)
        _recompute_derived_transport_columns(original_df, cand, "Trafic_Routier_Postes_Permanents", "Region Casablanca-Settat", "Usagers_ou_Vehicules_Jour_Estime")
        mod_trp_idx = trp_idx[mod_mask_trp]
        _tag_block(
            mod_trp_idx,
            "Usagers_ou_Vehicules_Jour_Estime",
            "Interpolation PCHIP préservant la forme (hors choc COVID 2020)",
            "Validée sur 2021–2022 (sMAPE 6,95 % vs 11,08 % pour la complétion saisonnière) ; supprime les sauts janvier artificiels de 34 %.",
            "Comptages réels MEE/DGR postes permanents (42 mois)",
            "2018–2024 (hors 2020)",
            RELIABILITY_CATEGORIES["unconstrained_model"],
            "Empiriquement validée (directe)",
            gap_len=6,
            val_family="road_traffic",
            val_method_key="pchip",
            val_gap_key=6,
        )

    # =========================================================================
    # 3. BUS_CASA (72 mois Reelle_Officielle 2006–2007 & 2010–2013 verrouillés)
    #    - 2014–2018 (60 mois Interpolee) : Lisseur Kalman RTS saisonnier (-37,0 % sMAPE vs linéaire)
    #    - Blocs Mixte (1997–2002, 2008–2009, 2019–2022) : Denton-Cholette proportionnel + Hamilton
    # =========================================================================
    bus_mask = (cand["Segment"] == "Bus_Casa") & (cand["Zone"] == "Grand Casablanca")
    bus_idx = cand.loc[bus_mask].sort_values("Date").index
    if len(bus_idx) > 0:
        # Profil saisonnier empirique appris UNIQUEMENT sur les 72 mois officiels de Bus_Casa
        bus_off_df = cand.loc[bus_idx]
        bus_off_df = bus_off_df[bus_off_df["Statut_Donnee"] == "Reelle_Officielle"]
        bus_seas = estimate_empirical_seasonal_factors(
            bus_off_df["Voyageurs_Mois"].to_numpy(dtype=float),
            bus_off_df["Mois"].to_numpy(dtype=int),
        )

        # 3a. Blocs Mixte avec bilans annuels officiels
        for yr_block in (list(range(1997, 2003)), [2008, 2009], [2019, 2020, 2021, 2022]):
            bm = bus_mask & cand["Annee"].isin(yr_block) & (cand["Statut_Donnee"] == "Mixte_Reelle_Estimee") & cand["Voyageurs_Mois"].notna()
            if bm.sum() >= 24:
                rec = _apply_denton_to_block(
                    cand,
                    bm,
                    "Voyageurs_Mois",
                    constraint_type="sum",
                    use_neutral_indicator=False,
                    integer_valued=True,
                )
                for yr, (tgt, aft) in rec.items():
                    reconcil_logs.append(
                        {"Segment": "Bus_Casa", "Zone": "Grand Casablanca", "Indicateur": "Voyageurs_Mois", "Annee": yr, "Cible": tgt, "Apres": aft, "Ecart": round(aft - tgt, 6)}
                    )
                _tag_block(
                    cand.loc[bm].index,
                    "Voyageurs_Mois",
                    "Denton-Cholette proportionnel + arrondi entier Hamilton",
                    "Suppression des discontinuités décembre→janvier (41,7 % dans l'original) tout en conservant exactement les bilans annuels officiels.",
                    "Bilans annuels RATC / M'dina Bus / Casabus Alsa / Cour des Comptes",
                    f"{min(yr_block)}–{max(yr_block)}",
                    RELIABILITY_CATEGORIES["validated_constrained"],
                    "Empiriquement validée (directe)",
                    gap_len=12,
                    val_family="passenger_demand",
                    val_method_key="denton_cholette_proportional",
                    val_gap_key=12,
                )

        # 3b. Lacune interpolée 2014–2018 (60 mois) : Kalman RTS saisonnier ancré sur 2010–2013 (officiel) et 2019 (Mixte)
        gap_win = cand.loc[bus_mask & cand["Annee"].between(2010, 2019)].sort_values("Date")
        if len(gap_win) == 120:
            gw_idx = gap_win.index
            is_gap = (gap_win["Statut_Donnee"] == "Interpolee").to_numpy()
            raw_gw = gap_win["Voyageurs_Mois"].to_numpy(dtype=float)
            mos_gw = gap_win["Mois"].to_numpy(dtype=int)
            sparse_gw = np.where(is_gap, np.nan, raw_gw)
            k_mean, k_std = kalman_state_space_smooth(
                sparse_gw,
                months=mos_gw,
                seasonal=True,
                seasonal_factors=bus_seas,
                non_negative=True,
            )
            cand.loc[gw_idx[is_gap], "Voyageurs_Mois"] = np.round(k_mean[is_gap])
            for pos_i, row_i in enumerate(gw_idx):
                if is_gap[pos_i]:
                    kalman_std_store[(int(row_i), "Voyageurs_Mois")] = float(k_std[pos_i])
            _tag_block(
                gw_idx[is_gap],
                "Voyageurs_Mois",
                "Lisseur d'espace d'états Kalman RTS saisonnier",
                "Validé directement sur Bus_Casa officiel 2010–2013 (-37,0 % sMAPE vs linéaire, -41,2 % vs PCHIP).",
                "Ancres officielles M'dina Bus 2010–2013 et bilan 2019",
                "2014–2018",
                RELIABILITY_CATEGORIES["unconstrained_model"],
                "Validation extrapolée (lacune 60 mois > banc 12 mois)",
                gap_len=60,
                val_family="passenger_demand",
                val_method_key="kalman_state_space",
                val_gap_key=12,
            )

        _recompute_derived_transport_columns(original_df, cand, "Bus_Casa", "Grand Casablanca", "Voyageurs_Mois")

    # =========================================================================
    # 4. RÉCONCILIATION MULTIMODALE TCSP 2025 UNIQUEMENT
    #    Décision d'audit scientifique (Phase 2 v1.1.0) :
    #      - ACCEPTÉ : Réconciliation comptable exacte TCSP 2025 (85,8 M + 24,2 M = 110,0 M chaque mois,
    #        ramenant l'écart mensuel de 520 à 0 voyageur).
    #      - REJETÉ (original conservé) : Denton-Cholette transféré sur Tramway 2013–2024, Autoroute A3–A31,
    #        Autoroutes Nationales ADM et Train National ONCF (absence de banc mensuel officiel direct,
    #        détérioration prédictive sur Tramway/A3–A31 et 209 modifications non validées de Taux_Saturation_Pct).
    # =========================================================================
    tcsp_res = reconcile_tcsp_2025(cand)
    if tcsp_res.get("applied"):
        for seg_tcsp in ("Tramway_Casa", "Busway_Casa", "TCSP_Casa_Combine"):
            m25 = (cand["Segment"] == seg_tcsp) & (cand["Annee"] == 2025)
            _tag_block(
                cand.loc[m25].index,
                "Voyageurs_Mois",
                "Réconciliation hiérarchique TCSP + arrondi entier Hamilton",
                "Garantit TCSP_Casa_Combine(m) == Tramway(m) + Busway(m) chaque mois (écart ramené de 520 à 0 voyageur) et totaux exacts 85,8M + 24,2M = 110M.",
                "Bilan combiné TCSP Casablanca 2025 (110 M voyages)",
                "2025",
                RELIABILITY_CATEGORIES["weakly_validated_constrained"],
                "Réconciliation comptable exacte",
                gap_len=12,
                val_family="passenger_demand",
                val_method_key="denton_cholette_proportional",
                val_gap_key=12,
            )

    _recompute_derived_transport_columns(original_df, cand, "Tramway_Casa", "Casablanca", "Voyageurs_Mois")
    _recompute_derived_transport_columns(original_df, cand, "Busway_Casa", "Casablanca", "Voyageurs_Mois")
    _recompute_derived_transport_columns(original_df, cand, "TCSP_Casa_Combine", "Casablanca", "Voyageurs_Mois")

    # =========================================================================
    # 5. CONTEXTE DÉMOGRAPHIQUE (Population_Totale sur les 4 territoires multi-RGPH)
    #    - Validation croisée Leave-One-Interior-Census-Out (10 RGPH) :
    #      Linéaire (sMAPE = 9,08 %) bat PCHIP (11,97 %, -24,2 %) ET préserve
    #      l'additivité géographique exacte entre territoires !
    #    - Tous les 30 points RGPH officiels restent strictement verrouillés.
    # =========================================================================
    demo_dec = decisions.get(("demographic", "census_loo"))
    if demo_dec is not None and demo_dec.adopt_change and demo_dec.selected_method == "linear_interpolation":
        demo_df = cand[cand["Segment"] == "Contexte_Demographique"]
        for zone, g in demo_df.groupby("Zone"):
            off_cnt = int((g["Statut_Donnee"] == "Reelle_Officielle").sum())
            if off_cnt < 3:
                continue  # Sur 2 points RGPH, PCHIP == linéaire
            z_idx = g.sort_values("Date").index
            is_off = (cand.loc[z_idx, "Statut_Donnee"] == "Reelle_Officielle").to_numpy()
            raw_pop = cand.loc[z_idx, "Population_Totale"].to_numpy(dtype=float)
            sparse_pop = np.where(is_off, raw_pop, np.nan)
            # N'interpoler qu'entre le premier et le dernier recensement officiel (conserver les bords originaux)
            first_k = int(np.argmax(is_off))
            last_k = len(is_off) - 1 - int(np.argmax(is_off[::-1]))
            lin_pop = np.round(linear_interpolate(sparse_pop, non_negative=True))
            updated = raw_pop.copy()
            interior_mask = np.zeros(len(is_off), dtype=bool)
            interior_mask[first_k : last_k + 1] = True
            mod_mask = interior_mask & (~is_off)
            updated[mod_mask] = lin_pop[mod_mask]
            cand.loc[z_idx, "Population_Totale"] = updated

            _tag_block(
                z_idx[mod_mask],
                "Population_Totale",
                "Interpolation linéaire intercensitaire RGPH",
                "Validée par CV Leave-One-Interior-Census-Out sur 10 recensements RGPH (sMAPE 9,08 % vs 11,97 % pour PCHIP, -24,2 %) et préserve l'additivité géographique.",
                "Recensements officiels HCP RGPH (1960–2024)",
                f"{cand.loc[z_idx[first_k], 'Date']} → {cand.loc[z_idx[last_k], 'Date']}",
                RELIABILITY_CATEGORIES["validated_constrained"],
                "Empiriquement validée (directe)",
                gap_len=120,
                val_family="demographic",
                val_method_key="linear_interpolation",
                val_gap_key=120,
            )
            # Recalculer Variation_Mensuelle_Pct et Variation_Annuelle_Pct sur les lignes interpolées modifiées
            _recompute_derived_transport_columns(original_df, cand, "Contexte_Demographique", zone, "Population_Totale")

    # =========================================================================
    # 6. CONTRÔLE STRICT D'INTÉGRITÉ DES LIGNES OFFICIELLES
    # =========================================================================
    preserv_check = verify_official_rows_preserved(original_df, cand)
    if not preserv_check["passed"]:
        raise RuntimeError(f"ÉCHEC CRITIQUE — intégrité officielle violée : {preserv_check}")

    # =========================================================================
    # 7. GÉNÉRATION DU JOURNAL DES CHANGEMENTS (`reconstruction_change_log.csv`)
    #    ET DES MÉTADONNÉES DE PROVENANCE/INCERTITUDE (`reconstruction_metadata.csv`)
    # =========================================================================
    # Indexer les métriques de validation par (family, method, gap_length)
    val_lookup: dict[tuple[str, str, int], dict[str, Any]] = {}
    for _, vr in res_df.iterrows():
        key = (str(vr["family"]), str(vr["method"]), int(vr["gap_length"]))
        val_lookup[key] = {
            "n": int(vr["n_eval"]),
            "mae": vr["mae"],
            "rmse": vr["rmse"],
            "smape": vr["smape_pct"],
        }

    change_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []

    # Parcourir tous les indicateurs natifs du registre pour bâtir `reconstruction_metadata.csv`
    # avec clé unique (Date, Segment, Zone, Indicator)
    for col, spec in RECONSTRUCTION_SPECS.items():
        if col not in cand.columns:
            continue
        nat_mask = cand["Segment"].isin(spec.native_segments) & (
            original_df[col].notna() | cand[col].notna()
        )
        nat_idx = cand.loc[nat_mask].index
        for idx in nat_idx:
            o_val = original_df.at[idx, col]
            c_val = cand.at[idx, col]
            o_num = float(o_val) if pd.notna(o_val) else np.nan
            c_num = float(c_val) if pd.notna(c_val) else np.nan
            changed = bool(
                (np.isfinite(o_num) and np.isfinite(c_num) and abs(c_num - o_num) > 1e-6)
                or (np.isfinite(o_num) != np.isfinite(c_num))
            )

            row_orig = original_df.loc[idx]
            orig_st = str(row_orig["Statut_Donnee"])
            prov = infer_indicator_level_provenance(row_orig, col)
            tag = applied_info.get((int(idx), col))

            if orig_st in OFFICIAL_STATUSES:
                method_used = "Observation directe officielle (verrouillée)"
                bench_ref = str(row_orig["Source_Reference"])
                bench_per = str(row_orig["Date"])
                rel_cat = prov["reliability_category"]
                val_st = "Observation officielle (non reconstruite)"
                gap_l = 0
                reason = "Préservée à l'identique (immutabilité officielle)"
                v_n = v_mae = v_rmse = v_smape = np.nan
                u_info = {"lower": np.nan, "upper": np.nan, "level": np.nan, "method": "Non applicable (donnée officielle)"}
            elif tag is not None:
                method_used = tag["method"]
                bench_ref = tag["benchmark_ref"]
                bench_per = tag["benchmark_period"]
                rel_cat = tag["reliability_category"]
                val_st = tag["validation_status"]
                gap_l = int(tag["gap_length"])
                reason = tag["reason"] if changed else f"Vérifié par {tag['method']} (valeur déjà conforme)"

                # Associer métriques de validation & incertitude calibrée
                vk = (tag["val_family"], tag["val_method_key"], tag["val_gap_key"])
                v_hit = val_lookup.get(vk)
                v_n = v_hit["n"] if v_hit else np.nan
                v_mae = v_hit["mae"] if v_hit else np.nan
                v_rmse = v_hit["rmse"] if v_hit else np.nan
                v_smape = v_hit["smape"] if v_hit else np.nan

                u_mod: CalibratedUncertaintyModel | None = unc_models.get(vk)
                k_std = kalman_std_store.get((int(idx), col))
                u_info = apply_calibrated_interval(
                    c_num,
                    model=u_mod,
                    non_negative=spec.non_negative,
                    upper_bound=spec.upper_bound,
                    kalman_std=k_std,
                )
            else:
                method_used = str(row_orig["Methode_Estimation"])
                bench_ref = str(row_orig["Indicateur_Macro_Officiel"])[:120] if pd.notna(row_orig["Indicateur_Macro_Officiel"]) else "—"
                bench_per = str(row_orig["Annee"])
                rel_cat = prov["reliability_category"]
                val_st = (
                    "Non validée — ajustement dérivé cohérent"
                    if changed
                    else "Non validée — valeur originale conservée"
                )
                gap_l = np.nan
                reason = (
                    "Ajustement dérivé cohérent avec le flux primaire réconcilié"
                    if changed
                    else "Conservée à l'identique (aucune amélioration validée justifiant modification)"
                )
                v_n = v_mae = v_rmse = v_smape = np.nan
                u_info = {"lower": np.nan, "upper": np.nan, "level": np.nan, "method": "Indisponible (non calibrable)"}

            meta_rows.append(
                {
                    "Date": row_orig["Date"],
                    "Segment": row_orig["Segment"],
                    "Zone": row_orig["Zone"],
                    "Indicator": col,
                    "Original_Value": o_num,
                    "Reconstructed_Value": c_num,
                    "Original_Status": orig_st,
                    "Candidate_Status": orig_st,  # JAMAIS promu en officiel
                    "Source_Reference": row_orig["Source_Reference"],
                    "Reconstruction_Method": method_used,
                    "Benchmark_Reference": bench_ref,
                    "Benchmark_Period": bench_per,
                    "Validation_Sample_Size": v_n,
                    "Validation_MAE": v_mae,
                    "Validation_RMSE": v_rmse,
                    "Validation_sMAPE": v_smape,
                    "Uncertainty_Lower": u_info["lower"],
                    "Uncertainty_Upper": u_info["upper"],
                    "Interval_Level": u_info["level"],
                    "Calibration_Method": u_info["method"],
                    "Reliability_Category": rel_cat,
                    "Validation_Status": val_st,
                    "Gap_Length": gap_l,
                    "Change_Reason": reason,
                }
            )

            if changed:
                delta = c_num - o_num if (np.isfinite(c_num) and np.isfinite(o_num)) else np.nan
                rel_pct = (100.0 * delta / abs(o_num)) if (np.isfinite(delta) and abs(o_num) > 1e-9) else np.nan
                change_rows.append(
                    {
                        "Date": row_orig["Date"],
                        "Segment": row_orig["Segment"],
                        "Zone": row_orig["Zone"],
                        "Indicator": col,
                        "Original_Status": orig_st,
                        "Original_Value": round(o_num, 4) if np.isfinite(o_num) else np.nan,
                        "Candidate_Value": round(c_num, 4) if np.isfinite(c_num) else np.nan,
                        "Delta": round(delta, 4) if np.isfinite(delta) else np.nan,
                        "Delta_Pct": round(rel_pct, 3) if np.isfinite(rel_pct) else np.nan,
                        "Method": method_used,
                        "Reason": reason,
                    }
                )

    metadata_df = pd.DataFrame(meta_rows, columns=METADATA_COLUMNS)
    change_log_df = pd.DataFrame(change_rows)

    phys_orig = verify_physical_constraints(original_df)
    phys_cand = verify_physical_constraints(cand)

    return {
        "candidate_df": cand,
        "metadata_df": metadata_df,
        "change_log_df": change_log_df,
        "decisions": decisions,
        "uncertainty_models": unc_models,
        "preservation_check": preserv_check,
        "reconciliation_logs": reconcil_logs,
        "geo_reconciliation_logs": geo_sr_logs,
        "tcsp_reconciliation": tcsp_res,
        "physical_original": phys_orig,
        "physical_candidate": phys_cand,
    }


def run_reconstruction_pipeline(
    original_csv: str | Path = "mobilite_casa_settat_final.csv",
    output_dir: str | Path = "data/reconstruction/staging",
    reports_dir: str | Path = "reports/staging",
    mode: str = "full",
    seed: int = 42,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """
    Point d'entrée unifié du pipeline hors-ligne (MI-007 : sorties isolées en staging par défaut
    afin de ne jamais écraser les artefacts de production ni déposer de candidat dans `data/reconstruction/`).
    `mode` : `"audit-only"` | `"validate-methods"` | `"generate-candidate"` | `"compare"` | `"full"`.
    """
    from src.reconstruction.comparison import compare_original_vs_candidate, write_comparison_report
    from src.reconstruction.provenance import (
        ARCHIVED_ORIGINAL_CSV_SHA256,
        ORIGINAL_CSV_SHA256,
    )
    from src.reconstruction.sensitivity import run_statistical_sensitivity, write_sensitivity_report

    out_dir = Path(output_dir)
    rep_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    immut = verify_original_dataset_immutability(
        original_csv,
        expected_sha256=expected_sha256 if expected_sha256 is not None else ORIGINAL_CSV_SHA256,
    )
    if not immut["immutable"] and expected_sha256 is None:
        # Autoriser également une reconstruction reproductible à partir du CSV v1.0.0 archivé
        immut_v1 = verify_original_dataset_immutability(original_csv, expected_sha256=ARCHIVED_ORIGINAL_CSV_SHA256)
        if immut_v1["immutable"]:
            immut = immut_v1
            immut["baseline_version"] = "v1.0.0_archived"
    if not immut["immutable"]:
        raise RuntimeError(
            f"SHA-256 du CSV d'entrée non conforme ! Attendu={immut['expected_sha256']}, "
            f"Canonique LF={immut['canonical_lf_sha256']}, Brut={immut['actual_sha256']}"
        )

    original_df = pd.read_csv(original_csv, low_memory=False)
    outputs: dict[str, Any] = {"immutability": immut}

    # Phase 1 — Audit
    if mode in ("audit-only", "full"):
        audit = run_baseline_audit(original_df, original_csv)
        audit_path = write_baseline_audit_report(audit, rep_dir / "RECONSTRUCTION_BASELINE_AUDIT.md")
        outputs["audit"] = audit
        outputs["audit_report"] = str(audit_path)
        logger.info("Audit de référence écrit : %s", audit_path)
        if mode == "audit-only":
            return outputs

    # Phase 4 — Validation empirique
    if mode in ("validate-methods", "generate-candidate", "compare", "full"):
        val_out = run_all_validation_experiments(original_df, seed=seed)
        val_rep, val_csv = write_validation_report(
            val_out,
            report_path=rep_dir / "RECONSTRUCTION_VALIDATION.md",
            csv_path=out_dir / "reconstruction_validation_results.csv",
        )
        outputs["validation"] = val_out
        outputs["validation_report"] = str(val_rep)
        outputs["validation_csv"] = str(val_csv)
        logger.info("Validation empirique écrite : %s", val_rep)
        if mode == "validate-methods":
            return outputs

    # Phases 5, 6, 7, 8 — Génération du jeu de données candidat & métadonnées
    cand_path = out_dir / "mobilite_casa_settat_candidate.csv"
    meta_path = out_dir / "reconstruction_metadata.csv"
    log_path = out_dir / "reconstruction_change_log.csv"

    if mode in ("generate-candidate", "full") or not cand_path.exists():
        cand_out = build_candidate_dataset(original_df, outputs["validation"], seed=seed)
        cand_out["candidate_df"].to_csv(cand_path, index=False, encoding="utf-8")
        cand_out["metadata_df"].to_csv(meta_path, index=False, encoding="utf-8")
        cand_out["change_log_df"].to_csv(log_path, index=False, encoding="utf-8")
        outputs["candidate"] = cand_out
        outputs["candidate_csv"] = str(cand_path)
        outputs["metadata_csv"] = str(meta_path)
        outputs["change_log_csv"] = str(log_path)
        logger.info(
            "Candidat généré (%d modifications, %d entrées métadonnées) : %s",
            len(cand_out["change_log_df"]),
            len(cand_out["metadata_df"]),
            cand_path,
        )
        if mode == "generate-candidate":
            return outputs

    # Phase 9 & 10 — Comparaison Original vs Candidat & Sensibilité statistique
    if mode in ("compare", "full"):
        cand_df = (
            outputs["candidate"]["candidate_df"]
            if "candidate" in outputs
            else pd.read_csv(cand_path, low_memory=False)
        )
        meta_df = (
            outputs["candidate"]["metadata_df"]
            if "candidate" in outputs
            else pd.read_csv(meta_path, low_memory=False)
        )
        chg_df = (
            outputs["candidate"]["change_log_df"]
            if "candidate" in outputs
            else pd.read_csv(log_path, low_memory=False)
        )

        comp = compare_original_vs_candidate(
            original_df,
            cand_df,
            meta_df,
            chg_df,
            outputs["validation"],
            original_csv_path=original_csv,
            expected_original_sha256=immut["expected_sha256"],
        )
        comp_path = write_comparison_report(comp, rep_dir / "DATASET_COMPARISON.md")
        outputs["comparison"] = comp
        outputs["comparison_report"] = str(comp_path)

        sens = run_statistical_sensitivity(original_df, cand_df, outputs["validation"], seed=seed)
        sens_path = write_sensitivity_report(sens, rep_dir / "STATISTICAL_SENSITIVITY_ANALYSIS.md")
        outputs["sensitivity"] = sens
        outputs["sensitivity_report"] = str(sens_path)

    # Re-vérifier l'immutabilité absolue du CSV original en fin de pipeline
    immut_after = verify_original_dataset_immutability(
        original_csv,
        expected_sha256=immut["expected_sha256"],
    )
    if not immut_after["immutable"]:
        raise RuntimeError("ALTÉRATION DÉTECTÉE sur le CSV original après exécution du pipeline !")
    outputs["immutability_after"] = immut_after
    return outputs
