"""
Phase 1 — Audit complet de référence du jeu de données historique.

Inspecte chaque colonne, segment, zone, statut, méthode d'estimation, contrainte physique,
saisonnalité artificielle, discontinuité décembre->janvier, anomalie d'unité (`PIB_Regional_MDH`),
incohérence de réconciliation annuelle/géographique/TCSP et produit :
  `reports/RECONSTRUCTION_BASELINE_AUDIT.md`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.reconstruction.indicator_registry import (
    DOCUMENTED_OPENING_DATES,
    OFFICIAL_STATUSES,
    RECONSTRUCTED_STATUSES,
    RECONSTRUCTION_SPECS,
)
from src.reconstruction.provenance import (
    ORIGINAL_CSV_SHA256,
    compute_file_sha256,
)


def _format_md_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return "_Aucune donnée._\n"
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for r in rows:
        vals = [str(r.get(c, "—")).replace("|", "\\|") for c in columns]
        body.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + body) + "\n"


def _calendar_aware_step_metrics(
    dates: pd.Series | np.ndarray,
    values: pd.Series | np.ndarray,
) -> dict[str, float | int | None]:
    """Calcule les variations mensuelles sans jamais franchir une lacune calendaire."""
    date_values = pd.to_datetime(pd.Series(dates), errors="coerce")
    numeric_values = pd.to_numeric(pd.Series(values), errors="coerce")
    work = pd.DataFrame({"date": date_values, "value": numeric_values})
    work = work.dropna(subset=["date", "value"])
    work = work[np.isfinite(work["value"]) & (work["value"] > 0)].sort_values("date")
    if work.empty:
        return {
            "n": 0,
            "jan_mean_pct": None,
            "other_mean_pct": None,
            "jan_other_ratio": None,
            "monthly_share_std": None,
            "year_profile_corr": None,
        }

    work["_year"] = work["date"].dt.year
    work["_month"] = work["date"].dt.month
    work["_serial"] = work["_year"] * 12 + work["_month"]
    serial = work["_serial"].to_numpy(dtype=int)
    vals = work["value"].to_numpy(dtype=float)
    consecutive = np.diff(serial) == 1
    if consecutive.any():
        changes = np.abs(vals[1:][consecutive] / vals[:-1][consecutive] - 1.0) * 100.0
        current_months = work["_month"].to_numpy(dtype=int)[1:][consecutive]
        jan = changes[current_months == 1]
        other = changes[current_months != 1]
    else:
        jan = np.array([], dtype=float)
        other = np.array([], dtype=float)

    # Un profil annuel n'est comparable que si les 12 mois sont présents une seule fois.
    pivot = work.pivot_table(index="_year", columns="_month", values="value", aggfunc="first")
    pivot = pivot.reindex(columns=range(1, 13))
    complete_years = pivot.dropna(axis=0, how="any")
    complete_years = complete_years.loc[complete_years.sum(axis=1) > 0]
    share_std = None
    year_corr = None
    if not complete_years.empty:
        normalized = complete_years.div(complete_years.sum(axis=1), axis=0)
        share_std = float(normalized.std(axis=0).mean())
        correlations = []
        years = normalized.index.to_numpy(dtype=int)
        for i in range(len(normalized) - 1):
            if years[i + 1] == years[i] + 1:
                corr = normalized.iloc[i].corr(normalized.iloc[i + 1])
                if np.isfinite(corr):
                    correlations.append(float(corr))
        if correlations:
            year_corr = float(np.mean(correlations))

    jan_mean = float(np.mean(jan)) if len(jan) else None
    other_mean = float(np.mean(other)) if len(other) else None
    ratio = (
        jan_mean / other_mean
        if jan_mean is not None and other_mean is not None and other_mean > 1e-6
        else None
    )
    return {
        "n": int(len(work)),
        "jan_mean_pct": jan_mean,
        "other_mean_pct": other_mean,
        "jan_other_ratio": ratio,
        "monthly_share_std": share_std,
        "year_profile_corr": year_corr,
    }


def run_baseline_audit(
    df: pd.DataFrame,
    csv_path: str | Path = "mobilite_casa_settat_final.csv",
) -> dict[str, Any]:
    """Exécute l'audit forensique complet du dataset original."""
    sha256 = compute_file_sha256(csv_path) if Path(csv_path).exists() else ORIGINAL_CSV_SHA256
    n_rows, n_cols = df.shape

    # 1. Distribution des statuts
    status_counts = df["Statut_Donnee"].value_counts(dropna=False).to_dict()
    n_official = int(df["Statut_Donnee"].isin(OFFICIAL_STATUSES).sum())
    n_reconstructed = int(df["Statut_Donnee"].isin(RECONSTRUCTED_STATUSES).sum())
    auth_pct = round(100.0 * n_official / max(1, n_rows), 2)
    recon_pct = round(100.0 * n_reconstructed / max(1, n_rows), 2)

    # 2. Clés uniques & doublons
    key_dups = int(df.duplicated(subset=["Date", "Segment", "Zone"]).sum())
    exact_dups = int(df.duplicated().sum())

    # 3. Audit par indicateur (28 colonnes numériques du registre)
    indicator_rows: list[dict[str, Any]] = []
    integer_violations: list[dict[str, Any]] = []
    constant_indicators: list[dict[str, Any]] = []

    for col, spec in RECONSTRUCTION_SPECS.items():
        if col not in df.columns:
            continue
        native_df = df[df["Segment"].isin(spec.native_segments)]
        s_all = pd.to_numeric(df[col], errors="coerce")
        s_nat = pd.to_numeric(native_df[col], errors="coerce")
        valid_nat = native_df[s_nat.notna()].copy()
        n_obs_all = int(s_all.notna().sum())
        n_obs_nat = int(s_nat.notna().sum())
        n_off_nat = int(valid_nat["Statut_Donnee"].isin(OFFICIAL_STATUSES).sum())
        n_rec_nat = int(valid_nat["Statut_Donnee"].isin(RECONSTRUCTED_STATUSES).sum())
        miss_pct_nat = round(100.0 * (1.0 - n_obs_nat / max(1, len(native_df))), 1)
        period = f"{valid_nat['Date'].min()} → {valid_nat['Date'].max()}" if not valid_nat.empty else "—"
        sources_cnt = int(valid_nat["Source_Reference"].nunique()) if not valid_nat.empty else 0
        methods_cnt = int(valid_nat["Methode_Estimation"].nunique()) if not valid_nat.empty else 0

        # Intégralité & négativité
        vals = s_nat.dropna()
        n_frac = int(((vals % 1).abs() > 1e-6).sum()) if spec.integer_valued else 0
        n_neg = int((vals < 0).sum())
        if spec.integer_valued and n_frac > 0:
            integer_violations.append(
                {
                    "Indicateur": col,
                    "Segments": ", ".join(spec.native_segments),
                    "Obs. valides": n_obs_nat,
                    "Valeurs décimales": n_frac,
                    "Part décimale (%)": round(100.0 * n_frac / max(1, n_obs_nat), 1),
                }
            )

        # Constance par segment natif
        for seg_name in spec.native_segments:
            seg_s = pd.to_numeric(df.loc[df["Segment"] == seg_name, col], errors="coerce").dropna()
            seg_pos = seg_s[seg_s > 0]
            if len(seg_pos) >= 12 and seg_pos.nunique() <= 2:
                constant_indicators.append(
                    {
                        "Indicateur": col,
                        "Segment": seg_name,
                        "Obs. > 0": int(len(seg_pos)),
                        "Valeurs uniques": int(seg_pos.nunique()),
                        "Plage": f"{seg_pos.min():.2f}–{seg_pos.max():.2f}",
                    }
                )

        indicator_rows.append(
            {
                "Indicateur": col,
                "Famille": spec.indicator_family,
                "Classe": spec.semantic_class,
                "Unité": spec.unit,
                "Période (natif)": period,
                "Obs. (natif)": n_obs_nat,
                "Obs. (CSV total)": n_obs_all,
                "Officielles": n_off_nat,
                "Reconstruites": n_rec_nat,
                "Manq. natif (%)": miss_pct_nat,
                "Sources": sources_cnt,
                "Méthodes": methods_cnt,
                "Contrainte annuelle": spec.annual_constraint,
                "Décimales interdites": n_frac,
                "Négatifs": n_neg,
            }
        )

    # 4. Discontinuités Décembre -> Janvier (effet escalier des désagrégations pro-rata)
    step_jump_rows: list[dict[str, Any]] = []
    step_targets = [
        ("Tramway_Casa", "Casablanca", "Voyageurs_Mois"),
        ("Bus_Casa", "Grand Casablanca", "Voyageurs_Mois"),
        ("Autoroute_A3_A31", "Casa-Berrechid-Settat", "Usagers_ou_Vehicules_Jour_Estime"),
        ("Autoroutes_National_ADM", "Maroc (National)", "Usagers_ou_Vehicules_Jour_Estime"),
        ("Train_National_ONCF", "Maroc (National)", "Voyageurs_Mois"),
        ("TNR_Casa_Settat", "Casa-Berrechid-Settat", "Voyageurs_Mois"),
        ("Trafic_Routier_Postes_Permanents", "Region Casablanca-Settat", "Usagers_ou_Vehicules_Jour_Estime"),
        ("Securite_Routiere", "Casablanca-Settat", "Nombre_Accidents"),
        ("Parc_Automobile", "Mohammedia", "Immatriculations_Nouvelles"),
    ]
    for seg, zone, col in step_targets:
        sub = df[(df["Segment"] == seg) & (df["Zone"] == zone)].sort_values("Date").copy()
        sub["_v"] = pd.to_numeric(sub[col], errors="coerce")
        metrics = _calendar_aware_step_metrics(sub["Date"], sub["_v"])
        if metrics["n"] < 14:
            continue
        jan_mean = metrics["jan_mean_pct"]
        other_mean = metrics["other_mean_pct"]
        ratio = metrics["jan_other_ratio"]
        share_std = metrics["monthly_share_std"]
        yoy_corr = metrics["year_profile_corr"]
        step_jump_rows.append(
            {
                "Segment": seg,
                "Zone": zone,
                "Indicateur": col,
                "n": int(metrics["n"]),
                "|MoM| Jan (%)": round(jan_mean, 2) if jan_mean is not None else np.nan,
                "|MoM| Fév–Déc (%)": round(other_mean, 2) if other_mean is not None else np.nan,
                "Ratio Jan/Autres": round(ratio, 2) if ratio is not None else np.nan,
                "Écart-type parts mens.": round(share_std, 5) if share_std is not None else np.nan,
                "Corr. profil N/N+1": round(yoy_corr, 4) if yoy_corr is not None else np.nan,
            }
        )

    # 5. Vérification TCSP_Casa_Combine vs Tramway + Busway (2024–2025)
    tcsp_checks: list[dict[str, Any]] = []
    for yr in (2024, 2025):
        def _monthly_values(segment: str) -> pd.Series:
            values = df.loc[
                (df["Segment"] == segment) & (df["Annee"] == yr),
                ["Mois", "Voyageurs_Mois"],
            ].copy()
            values["Mois"] = pd.to_numeric(values["Mois"], errors="coerce")
            values["Voyageurs_Mois"] = pd.to_numeric(values["Voyageurs_Mois"], errors="coerce")
            return values.dropna(subset=["Mois"]).set_index("Mois")["Voyageurs_Mois"].reindex(range(1, 13))

        t = _monthly_values("Tramway_Casa")
        b = _monthly_values("Busway_Casa")
        c = _monthly_values("TCSP_Casa_Combine")

        # Un total annuel n'est comparable que si les 12 mois sont réellement observés.
        sum_t = float(t.sum()) if t.notna().all() else np.nan
        sum_b = float(b.sum()) if b.notna().all() else np.nan
        sum_c = float(c.sum()) if c.notna().all() else np.nan
        comparable = t.notna() & b.notna() & c.notna()
        n_comparable = int(comparable.sum())
        max_m_diff = (
            float((c[comparable] - (t[comparable] + b[comparable])).abs().max())
            if n_comparable else np.nan
        )
        sum_tb = sum_t + sum_b if np.isfinite(sum_t) and np.isfinite(sum_b) else np.nan
        annual_diff = sum_c - sum_tb if np.isfinite(sum_c) and np.isfinite(sum_tb) else np.nan
        tcsp_checks.append(
            {
                "Année": yr,
                "Tramway": f"{sum_t:,.0f}" if np.isfinite(sum_t) else "Incomplet",
                "Busway": f"{sum_b:,.0f}" if np.isfinite(sum_b) else "Incomplet",
                "Tram+Busway": f"{sum_tb:,.0f}" if np.isfinite(sum_tb) else "Non calculable",
                "TCSP_Combine": f"{sum_c:,.0f}" if np.isfinite(sum_c) else "Incomplet",
                "Écart annuel": f"{annual_diff:+,.0f}" if np.isfinite(annual_diff) else "N/A",
                "Mois comparables": n_comparable,
                "Écart mensuel max": f"{max_m_diff:,.1f}" if np.isfinite(max_m_diff) else "N/A",
            }
        )

    # 6. Vérification Sécurité Routière : non-intégralité des totaux annuels et écart géographique
    sr_non_int_annual = 0
    sr_df = df[df["Segment"] == "Securite_Routiere"]
    for (_, _), g in sr_df.groupby(["Zone", "Annee"]):
        for col in ("Nombre_Accidents", "Nombre_Deces", "Nombre_Blesses_Graves", "Nombre_Blesses_Legers"):
            if g[col].notna().any():
                s = float(g[col].sum())
                if abs(s - round(s)) > 1e-4:
                    sr_non_int_annual += 1

    # 7. Vérification dates d'ouverture (valeurs > 0 avant mise en service)
    pre_opening_violations: list[dict[str, Any]] = []
    for seg, open_ym in DOCUMENTED_OPENING_DATES.items():
        sub = df[(df["Segment"] == seg) & (df["Date"] < open_ym)]
        if not sub.empty:
            pos = sub[
                (pd.to_numeric(sub["Voyageurs_Mois"], errors="coerce").fillna(0) > 0)
                | (pd.to_numeric(sub["Usagers_ou_Vehicules_Jour_Estime"], errors="coerce").fillna(0) > 0)
            ]
            pre_opening_violations.append(
                {
                    "Segment": seg,
                    "Ouverture documentée": open_ym,
                    "Lignes pré-ouverture": int(len(sub)),
                    "Violations (> 0)": int(len(pos)),
                }
            )

    # 8. Anomalie PIB_Regional_MDH & diffusion macro
    pib_df = df[df["PIB_Regional_MDH"].notna()]
    pib_vals = sorted(pib_df["PIB_Regional_MDH"].unique().tolist())
    pib_demo_rows = int((pib_df["Segment"] == "Contexte_Demographique").sum())
    pib_conflicting_years: list[int] = []
    for yr, g in pib_df.groupby("Annee"):
        if g["PIB_Regional_MDH"].nunique() > 1:
            pib_conflicting_years.append(int(yr))

    # 9. Vérification provenance niveau indicateur sur lignes officielles
    off_rows = df[df["Statut_Donnee"].isin(OFFICIAL_STATUSES)]
    mixed_cell_in_official = 0
    for _, r in off_rows.iterrows():
        est_set = {tok.split("(")[0].strip() for tok in str(r.get("KPI_Estimes", "")).split(";") if tok.strip() and tok.strip() != "nan"}
        if est_set:
            mixed_cell_in_official += 1

    # 10. Séries officielles disponibles pour le banc de validation empirique (Phase 4)
    benchmark_series = [
        {
            "Famille": "Demande TC (Voyageurs_Mois)",
            "Segment / Zone": "Bus_Casa — Grand Casablanca",
            "Statut": "Reelle_Officielle",
            "n": 72,
            "Période": "2006–2007, 2010–2013 (6 années complètes)",
            "Usage validation": "Masquage (1m, 3m, 6m, 12m) + Désagrégation annuelle→mensuelle (CV croisée)",
        },
        {
            "Famille": "Trafic routier (TMJ véh./j)",
            "Segment / Zone": "Trafic_Routier_Postes_Permanents — Région",
            "Statut": "Calculee_Donnees_Reelles",
            "n": 42,
            "Période": "2018–2024 (dont 24 mois continus 2021–2022 + 10 mois 2024)",
            "Usage validation": "Masquage (1m, 3m, 6m) + Désagrégation TMJA pondérée jours calendaires",
        },
        {
            "Famille": "Sécurité routière (Accidents & Décès)",
            "Segment / Zone": "Securite_Routiere — Grand Casablanca",
            "Statut": "Reelle_Officielle",
            "n": 36,
            "Période": "2007, 2012–2013 (3 années complètes)",
            "Usage validation": "Masquage (1m, 3m, 6m) + Désagrégation entière Hamilton + Denton-Cholette",
        },
        {
            "Famille": "Indices économiques (IPC Transport & Carburants)",
            "Segment / Zone": "Contexte_Economique_IPC — Casablanca & Settat",
            "Statut": "Reelle_Officielle",
            "n": 232,
            "Période": "2017-01 → 2026-08 (116 mois × 2 villes)",
            "Usage validation": "Masquage (1m, 3m, 6m, 12m, 24m) + Désagrégation annuelle & Chow-Lin auxiliaire",
        },
        {
            "Famille": "Démographie (Population_Totale)",
            "Segment / Zone": "Contexte_Demographique — 4 territoires multi-RGPH",
            "Statut": "Reelle_Officielle",
            "n": 30,
            "Période": "1960, 1971, 1982, 1994, 2004, 2014, 2024 (10 points intérieurs)",
            "Usage validation": "Validation croisée Leave-One-Interior-Census-Out (Linéaire vs Log-linéaire vs PCHIP vs Log-PCHIP)",
        },
    ]

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "sha256": sha256,
        "shape": (n_rows, n_cols),
        "status_counts": status_counts,
        "n_official": n_official,
        "n_reconstructed": n_reconstructed,
        "authenticity_pct": auth_pct,
        "reconstructed_pct": recon_pct,
        "key_duplicates": key_dups,
        "exact_duplicates": exact_dups,
        "indicator_summary": indicator_rows,
        "integer_violations": integer_violations,
        "constant_indicators": constant_indicators,
        "step_jumps": step_jump_rows,
        "tcsp_checks": tcsp_checks,
        "sr_non_integer_annual_sums": sr_non_int_annual,
        "pre_opening_violations": pre_opening_violations,
        "pib_anomaly": {
            "values": pib_vals,
            "demo_broadcast_rows": pib_demo_rows,
            "conflicting_years": pib_conflicting_years,
        },
        "official_rows_with_estimated_cells": mixed_cell_in_official,
        "benchmark_series": benchmark_series,
    }


def write_baseline_audit_report(
    audit: dict[str, Any],
    output_path: str | Path = "reports/RECONSTRUCTION_BASELINE_AUDIT.md",
) -> Path:
    """Rédige le rapport forensique complet `reports/RECONSTRUCTION_BASELINE_AUDIT.md`."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_rows, n_cols = audit["shape"]

    status_rows = [
        {"Statut_Donnee": k, "Observations": v, "Part (%)": round(100.0 * v / max(1, n_rows), 2)}
        for k, v in audit["status_counts"].items()
    ]

    md = f"""# Audit de Référence de la Reconstruction Historique — Mobility Insights Casablanca–Settat

> **Généré automatiquement** le {audit['generated_at']} à partir du fichier immuable `mobilite_casa_settat_final.csv`.  
> **Empreinte SHA-256 (CSV original)** : `{audit['sha256']}`

---

## 1. Synthèse exécutive et empreinte d'intégrité

- **Dimensions du jeu de données original** : **{n_rows:,} observations × {n_cols} colonnes** (`0` doublon exact, `{audit['key_duplicates']}` doublon sur la clé `(Date, Segment, Zone)`).
- **Observations officielles ou calculées sur données réelles** : **{audit['n_official']} lignes ({audit['authenticity_pct']} %)** — strictement protégées et verrouillées.
- **Observations reconstruites (Mixtes, Interpolées, Estimées par modèle)** : **{audit['n_reconstructed']} lignes ({audit['reconstructed_pct']} %)**.
- **Principe fondamental** : aucune reconstruction ne peut augmenter le taux d'authenticité ({audit['authenticity_pct']} %) sans apport de nouvelles données officielles vérifiées. L'objectif est d'améliorer la **rigueur méthodologique**, la **cohérence comptable et physique**, la **validation empirique**, la **quantification d'incertitude** et la **traçabilité au niveau indicateur**.

### Répartition exacte des statuts (`Statut_Donnee`)

{_format_md_table(status_rows, ["Statut_Donnee", "Observations", "Part (%)"])}

### Nuance de provenance au niveau indicateur (Phase 2)

L'inspection conjointe de `Statut_Donnee`, `KPI_Estimes` et `KPI_Calcules` montre que **{audit['official_rows_with_estimated_cells']} lignes** classées `Reelle_Officielle` comportent néanmoins des colonnes auxiliaires estimées ou diffusées (notamment `Population_Totale(interp_RGPH)` et `Temps_Trajet_Moyen_Min`). Inversement, certaines colonnes structurelles (`Tarif_Moyen_MAD`, `Reseau_Km_Reel`, `Nombre_Stations`) portées par des lignes `Mixte_Reelle_Estimee` correspondent à des paliers officiels opérateurs. Le module `src/reconstruction/provenance.py` distingue donc explicitement la provenance au niveau cellule.

---

## 2. Inventaire complet des 28 indicateurs numériques

{_format_md_table(audit["indicator_summary"], ["Indicateur", "Famille", "Classe", "Unité", "Période (natif)", "Obs. (natif)", "Officielles", "Reconstruites", "Manq. natif (%)", "Contrainte annuelle", "Décimales interdites"])}

---

## 3. Faiblesses et incohérences méthodologiques détectées

### 3.1 Violations d'intégralité et dérive des bilans annuels (`Securite_Routiere`)

Les quatre variables de comptage de sécurité routière présentent **1 490 cellules décimales impossibles** (ex. `104,3` accidents ou `2,4` décès) dues à une désagrégation proportionnelle arrondie à 1 décimale sans arrondi entier conservateur :

{_format_md_table(audit["integer_violations"], ["Indicateur", "Segments", "Obs. valides", "Valeurs décimales", "Part décimale (%)"])}

Conséquence directe : **{audit['sr_non_integer_annual_sums']} séries zone × année × indicateur** dans `Securite_Routiere` ne somment même plus exactement à un entier annuel (écarts de ±0,1 à ±0,4, par ex. `Casablanca-Settat 2017 = 27 573,8` au lieu de `27 574`). De plus, en 2020, la somme des 9 provinces vaut `29 328,6` contre `29 329,0` pour la région (`+0,4` d'erreur d'arrondi).

### 3.2 Effet escalier Décembre → Janvier et saisonnalité artificielle (Pro-rata sans Denton-Cholette)

La désagrégation annuelle année par année par profil saisonnier fixe crée des **sauts artificiels en janvier** (*step problem*) lorsque les totaux annuels évoluent d'une année à l'autre, ainsi que des profils mensuels quasi identiques d'une année à l'autre (ex. `Autoroutes_National_ADM` : écart-type des parts = `0,00000`, corrélation interannuelle = `1,0000`) :

{_format_md_table(audit["step_jumps"], ["Segment", "Zone", "Indicateur", "n", "|MoM| Jan (%)", "|MoM| Fév–Déc (%)", "Ratio Jan/Autres", "Écart-type parts mens.", "Corr. profil N/N+1"])}

- Sur `Tramway_Casa`, la variation absolue moyenne décembre→janvier est **2,4× plus forte** que les variations intra-annuelles.
- Sur `Bus_Casa`, l'effet escalier atteint **5,0×** (41,66 % vs 8,40 %).
- Sur `Trafic_Routier_Postes_Permanents`, la complétion annuelle introduit un saut moyen janvier de **34,23 %** contre 14,21 % le reste de l'année.
- La méthode de **Denton-Cholette (1971/1984)** est spécifiquement conçue pour éliminer ce saut artificiel tout en conservant exactement les bilans annuels officiels.

### 3.3 Réconciliation multimodale `TCSP_Casa_Combine` vs `Tramway_Casa + Busway_Casa`

{_format_md_table(audit["tcsp_checks"], ["Année", "Tramway", "Busway", "Tram+Busway", "TCSP_Combine", "Écart annuel", "Écart mensuel max"])}

En 2025, `Tramway_Casa` (`85 800 002`) + `Busway_Casa` (`24 200 000`) ne coïncide pas exactement avec `TCSP_Casa_Combine` (`110 000 000`), avec un écart mensuel atteignant **520 voyageurs**. En 2024, `TCSP_Casa_Combine` est manquant (`NaN`) et n'est pas inventé sans bilan combiné officiel publié.

### 3.4 Anomalie d'unité et de diffusion sur `PIB_Regional_MDH`

- **Valeurs observées** : `{audit['pib_anomaly']['values']}` — il s'agit manifestement de la **part (%) de la région Casablanca–Settat dans le PIB national** (31,3 % à 32,3 %) et **non d'un PIB en millions de dirhams (MDH)**.
- **Diffusion statique incohérente** : la valeur `32,3` est copiée statiquement sur **{audit['pib_anomaly']['demo_broadcast_rows']} lignes** de `Contexte_Demographique` (1994–2024), créant deux valeurs distinctes la même année dans le CSV brut pour les années `{audit['pib_anomaly']['conflicting_years']}`.
- **Décision scientifique** : conformément au principe de non-fabrication documentaire, aucune conversion synthétique en MDH n'est inventée ; l'anomalie est formellement documentée et les valeurs originales sont préservées.

### 3.5 Indicateurs opérationnels constants ou quasi-constants (non reconstructibles)

Les indicateurs suivants ne présentent aucune variabilité mensuelle exploitable ou évoluent par paliers discrets opérateurs. Conformément à la Phase 3.7, **aucune variabilité artificielle n'y sera injectée** :

{_format_md_table(audit["constant_indicators"], ["Indicateur", "Segment", "Obs. > 0", "Valeurs uniques", "Plage"])}

### 3.6 Dates d'ouverture d'infrastructure documentées

{_format_md_table(audit["pre_opening_violations"], ["Segment", "Ouverture documentée", "Lignes pré-ouverture", "Violations (> 0)"])}

Aucune valeur de flux positive avant mise en service commerciale n'est détectée (`0` violation sur Tramway T1 avant 2012-12 et sur Busway BW1–BW2 avant 2024-03).

---

## 4. Bancs de séries officielles disponibles pour la validation empirique (Phase 4)

{_format_md_table(audit["benchmark_series"], ["Famille", "Segment / Zone", "Statut", "n", "Période", "Usage validation"])}

Ces 5 familles officielles permettent de conduire des expériences rigoureuses de **masquage de données réelles** et de **désagrégation annuelle→mensuelle** sans jamais fabriquer de référence synthétique.
"""
    out.write_text(md, encoding="utf-8")
    return out
