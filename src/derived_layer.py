"""Couche analytique dérivée, non destructive, pour Mobility Insights.

Les données de production restent inchangées. Les corrections arithmétiques sont
calculées dans une copie en mémoire, uniquement pour les lignes reconstruites.
Les colonnes historiques de variation ne sont jamais écrasées.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

OFFICIAL_STATUSES = frozenset(
    {"Reelle_Officielle", "Calculee_Donnees_Reelles"}
)

SEGMENT_PRIMARY_GROWTH_COL: dict[str, str] = {
    "Contexte_Demographique": "Population_Totale",
    "Tramway_Casa": "Voyageurs_Mois",
    "Busway_Casa": "Voyageurs_Mois",
    "TCSP_Casa_Combine": "Voyageurs_Mois",
    "Bus_Casa": "Voyageurs_Mois",
    "TNR_Casa_Settat": "Voyageurs_Mois",
    "Train_Regional_ONCF": "Voyageurs_Mois",
    "Train_National_ONCF": "Voyageurs_Mois",
    "Autoroute_A3_A31": "Usagers_ou_Vehicules_Jour_Estime",
    "Autoroutes_National_ADM": "Usagers_ou_Vehicules_Jour_Estime",
    "Trafic_Routier_Postes_Permanents": "Usagers_ou_Vehicules_Jour_Estime",
    "Securite_Routiere": "Nombre_Accidents",
    "Parc_Automobile": "Immatriculations_Nouvelles",
    "Contexte_Economique_IPC": "IPC_Transport_Base2017",
    "Reseau_Routier_Terrestre": "Reseau_Km_Reel",
    "Taxi_Casa": "Nombre_Taxis",
}


def compute_consistent_growth_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Ajoute des variations MoM/YoY sur mois calendaires exacts, sans écraser l'existant."""
    out = data.copy()
    out["Variation_Mensuelle_Recalculee_Pct"] = np.nan
    out["Variation_Annuelle_Recalculee_Pct"] = np.nan
    out["Base_Variation_Recalculee"] = ""

    required = {"Segment", "Zone", "Annee", "Mois"}
    if out.empty or not required.issubset(out.columns):
        return out

    serial = pd.to_numeric(out["Annee"], errors="coerce") * 12 + pd.to_numeric(
        out["Mois"], errors="coerce"
    )
    for (segment, _zone), group in out.groupby(["Segment", "Zone"], sort=False, dropna=False):
        base = SEGMENT_PRIMARY_GROWTH_COL.get(str(segment))
        if not base or base not in out.columns:
            continue
        positions = out.index.get_indexer(group.index)
        valid = serial.loc[group.index].to_numpy(dtype=float)
        order = np.argsort(np.where(np.isfinite(valid), valid, np.inf), kind="stable")
        ordered_positions = positions[order]
        months = valid[order]
        values = pd.to_numeric(out.iloc[ordered_positions][base], errors="coerce").to_numpy(dtype=float)
        lookup = {
            int(month): float(value)
            for month, value in zip(months, values)
            if np.isfinite(month) and np.isfinite(value)
        }
        mom = np.full(len(ordered_positions), np.nan)
        yoy = np.full(len(ordered_positions), np.nan)
        for i, (month, value) in enumerate(zip(months, values)):
            if not np.isfinite(month) or not np.isfinite(value):
                continue
            previous = lookup.get(int(month) - 1)
            if previous is not None and previous > 0:
                mom[i] = round(100.0 * (value - previous) / previous, 2)
            previous_year = lookup.get(int(month) - 12)
            if previous_year is not None and previous_year > 0:
                yoy[i] = round(100.0 * (value - previous_year) / previous_year, 2)
        out.iloc[ordered_positions, out.columns.get_loc("Variation_Mensuelle_Recalculee_Pct")] = mom
        out.iloc[ordered_positions, out.columns.get_loc("Variation_Annuelle_Recalculee_Pct")] = yoy
        out.iloc[ordered_positions, out.columns.get_loc("Base_Variation_Recalculee")] = base
    return out


def apply_derived_analytical_layer(
    data: pd.DataFrame, *, include_growth_helpers: bool = True, tolerance_pp: float = 0.011
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Retourne une copie analytique et un rapport; le DataFrame fourni n'est jamais modifié.

    Le taux d'urbanisation est réconcilié uniquement si les deux populations sont
    positives/cohérentes, que le taux source existe, et que la ligne n'est pas officielle.
    Le seuil de 0,011 point évite de recalculer les simples écarts d'arrondi.
    """
    if tolerance_pp < 0:
        raise ValueError("tolerance_pp doit être positif ou nul.")
    out = data.copy(deep=True)
    report: dict[str, Any] = {
        "layer_version": "1.0.0",
        "urbanization_pairs_checked": 0,
        "urbanization_cells_recalculated": 0,
        "urbanization_official_cells_untouched": 0,
        "urbanization_incompatible_rows": 0,
        "changes": [],
    }
    required = {"Population_Urbaine", "Population_Totale", "Taux_Urbanisation_Pct"}
    if required.issubset(out.columns):
        urban = pd.to_numeric(out["Population_Urbaine"], errors="coerce")
        total = pd.to_numeric(out["Population_Totale"], errors="coerce")
        source_rate = pd.to_numeric(out["Taux_Urbanisation_Pct"], errors="coerce")
        status = (
            out["Statut_Donnee"].fillna("").astype(str).str.strip()
            if "Statut_Donnee" in out.columns
            else pd.Series("", index=out.index)
        )
        complete = urban.notna() & total.notna() & source_rate.notna() & (total > 0)
        incompatible = complete & ((urban < 0) | (urban > total))
        eligible = complete & ~incompatible
        recalculated = (100.0 * urban / total).round(2)
        delta = (recalculated - source_rate).abs()
        needs_change = eligible & (delta > tolerance_pp)
        official = status.isin(OFFICIAL_STATUSES)
        apply_mask = needs_change & ~official
        report["urbanization_pairs_checked"] = int(complete.sum())
        report["urbanization_incompatible_rows"] = int(incompatible.sum())
        report["urbanization_official_cells_untouched"] = int((needs_change & official).sum())
        report["urbanization_cells_recalculated"] = int(apply_mask.sum())

        out["Taux_Urbanisation_Pct_Source"] = source_rate
        out["Taux_Urbanisation_Derived_Flag"] = False
        out.loc[apply_mask, "Taux_Urbanisation_Pct"] = recalculated.loc[apply_mask]
        out.loc[apply_mask, "Taux_Urbanisation_Derived_Flag"] = True
        for idx in out.index[apply_mask]:
            report["changes"].append(
                {
                    "index": str(idx),
                    "segment": str(out.at[idx, "Segment"]) if "Segment" in out else "",
                    "zone": str(out.at[idx, "Zone"]) if "Zone" in out else "",
                    "source_status": str(status.at[idx]),
                    "source_value": float(source_rate.at[idx]),
                    "derived_value": float(recalculated.at[idx]),
                    "delta_pp": float(recalculated.at[idx] - source_rate.at[idx]),
                }
            )

    if include_growth_helpers:
        out = compute_consistent_growth_columns(out)
    out.attrs["derived_layer_report"] = {
        key: value for key, value in report.items() if key != "changes"
    }
    return out, report
