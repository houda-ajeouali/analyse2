"""
Contexte de données partagé et mis en cache — Mobility Insights Casablanca–Settat.

Préserve intégralement la logique de chargement, les nomenclatures et le fichier CSV
`mobilite_casa_settat_final.csv` sans aucune modification des valeurs sources.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "mobilite_casa_settat_final.csv"
RECONSTRUCTION_DIR = BASE_DIR / "data" / "reconstruction"
RECONSTRUCTION_METADATA_FILE = RECONSTRUCTION_DIR / "reconstruction_metadata.csv"
RECONSTRUCTION_VALIDATION_FILE = RECONSTRUCTION_DIR / "reconstruction_validation_results.csv"
RECONSTRUCTION_CHANGELOG_FILE = RECONSTRUCTION_DIR / "reconstruction_change_log.csv"

MODE_NAMES = {
    "Tramway_Casa": "Tramway de Casablanca",
    "Busway_Casa": "Busway de Casablanca",
    "TCSP_Casa_Combine": "TCSP Combiné (Tramway + Busway)",
    "Bus_Casa": "Bus Urbain (M'dina Bus / Casabus)",
    "Taxi_Casa": "Taxis de Casablanca",
    "TNR_Casa_Settat": "Train TNR Casa–Settat",
    "Train_Regional_ONCF": "Train Régional ONCF (Gares)",
    "Autoroute_A3_A31": "Autoroutes A3–A31",
    "Trafic_Routier_Postes_Permanents": "Trafic Routier Régional (Postes)",
    "Train_National_ONCF": "Train National ONCF (Benchmark)",
    "Autoroutes_National_ADM": "Autoroutes Nationales ADM (Benchmark)",
    "Parc_Automobile": "Parc Automobile & Immatriculations",
    "Reseau_Routier_Terrestre": "Réseau Routier Classé",
    "Securite_Routiere": "Sécurité Routière",
    "Contexte_Demographique": "Contexte Démographique (RGPH)",
    "Contexte_Economique_IPC": "Contexte Économique & IPC",
}

SEGMENT_FAMILIES = {
    "Tramway_Casa": "Mobilité & Réseaux Régionaux",
    "Busway_Casa": "Mobilité & Réseaux Régionaux",
    "TCSP_Casa_Combine": "Mobilité & Réseaux Régionaux",
    "Bus_Casa": "Mobilité & Réseaux Régionaux",
    "Taxi_Casa": "Mobilité & Réseaux Régionaux",
    "TNR_Casa_Settat": "Mobilité & Réseaux Régionaux",
    "Train_Regional_ONCF": "Mobilité & Réseaux Régionaux",
    "Autoroute_A3_A31": "Mobilité & Réseaux Régionaux",
    "Trafic_Routier_Postes_Permanents": "Mobilité & Réseaux Régionaux",
    "Train_National_ONCF": "Benchmarks Nationaux (Maroc)",
    "Autoroutes_National_ADM": "Benchmarks Nationaux (Maroc)",
    "Parc_Automobile": "Parc Auto, Routes & Sécurité",
    "Reseau_Routier_Terrestre": "Parc Auto, Routes & Sécurité",
    "Securite_Routiere": "Parc Auto, Routes & Sécurité",
    "Contexte_Demographique": "Contexte Démo & Économique",
    "Contexte_Economique_IPC": "Contexte Démo & Économique",
}

FAMILIES_ORDER = [
    "Mobilité & Réseaux Régionaux",
    "Benchmarks Nationaux (Maroc)",
    "Parc Auto, Routes & Sécurité",
    "Contexte Démo & Économique",
]

TRANSPORT_SEGMENTS = {
    "Tramway_Casa",
    "Busway_Casa",
    "TCSP_Casa_Combine",
    "Bus_Casa",
    "Taxi_Casa",
    "TNR_Casa_Settat",
    "Train_Regional_ONCF",
    "Autoroute_A3_A31",
    "Trafic_Routier_Postes_Permanents",
    "Train_National_ONCF",
    "Autoroutes_National_ADM",
}

NATIONAL_BENCHMARK_SEGMENTS = {"Train_National_ONCF", "Autoroutes_National_ADM"}

NATIONAL_ZONES = {
    "Maroc (National)",
    "Morocco (National)",
    "Maroc (Réseau Routier National)",
}

MODE_TRANSPORT_LABELS = {
    "tramway": "Tramway",
    "busway": "Busway (BHNS)",
    "multimodal_tcsp": "TCSP Multimodal",
    "bus": "Autobus Urbain",
    "taxi": "Taxis (Petits & Grands)",
    "rail": "Ferroviaire (ONCF)",
    "highway": "Autoroutes",
    "road_traffic": "Comptages Routiers",
    "road_vehicles": "Parc Automobile",
    "road_infrastructure": "Infrastructure Routière",
    "road_safety": "Sécurité Routière",
    "demographics": "Démographie (RGPH)",
    "transport_economy": "Économie & IPC Transport",
}

STATUS_LABELS = {
    "Reelle_Officielle": "Réelle officielle",
    "Calculee_Donnees_Reelles": "Calculée sur données réelles",
    "Mixte_Reelle_Estimee": "Mixte (bilan réel + désagrégation)",
    "Interpolee": "Interpolée (intercensitaire / série)",
    "Estimee_Modele": "Estimée par modèle calibré",
}

OBS_TYPE_LABELS = {
    "Observation_Reelle": "Observation réelle directe",
    "Serie_Mensuelle_Reconstruite": "Série mensuelle reconstruite",
    "Contexte_Demographique": "Contexte démographique",
    "Contexte_Economique": "Contexte économique",
}

INTERNAL_HELPER_COLS = {
    "Mode",
    "Famille",
    "Mode_Transport_Label",
    "Statut_Label",
    "Type_Observation_Label",
    "Est_Benchmark_National",
    "Trimestre_Raw",
    "Methode_Effective_Cellule",
}

REQUIRED_COLUMNS = (
    "Date",
    "Annee",
    "Segment",
    "Zone",
    "Statut_Donnee",
    "Voyageurs_Mois",
    "Usagers_ou_Vehicules_Jour_Estime",
)

NUMERIC_COLUMNS = [
    "Annee",
    "Mois",
    "Reseau_Km_Reel",
    "Usagers_ou_Vehicules_Jour_Estime",
    "Indice_Frequentation_Base100",
    "Temps_Trajet_Moyen_Min",
    "Taux_Saturation_Pct",
    "Tarif_Moyen_MAD",
    "Voyageurs_Mois",
    "Variation_Mensuelle_Pct",
    "Variation_Annuelle_Pct",
    "Nombre_Lignes",
    "Nombre_Stations",
    "Nombre_Vehicules_Flotte",
    "Routes_Revetues_Km",
    "Frequence_Passage_Heure",
    "Recettes_Transport_MDH",
    "IPC_Transport_Base2017",
    "IPC_Carburants_Base2017",
    "PIB_Regional_MDH",
    "Taux_Chomage_Pct",
    "Taux_Activite_Pct",
    "Population_Totale",
    "Population_Urbaine",
    "Taux_Urbanisation_Pct",
    "Nombre_Menages",
    "Parc_Automobile_Total",
    "Immatriculations_Nouvelles",
    "Nombre_Taxis",
    "Nombre_Accidents",
    "Nombre_Deces",
    "Nombre_Blesses_Graves",
    "Nombre_Blesses_Legers",
]

OFFICIAL_SOURCES_RECORDS = [
    ("HCP RGPH / Archives Démographiques", "Contexte_Demographique", "1960-01 → 2024-12", 2568),
    ("NARSA / METL / DRET / Archives Historiques", "Parc_Automobile", "1965-01 → 2023-12", 2052),
    ("MTL / NARSA Bilans Provinciaux", "Securite_Routiere", "2016-01 → 2020-12", 384),
    ("Casa Transports / RATP Dev Casablanca", "Tramway_Casa, Busway_Casa, TCSP_Casa_Combine", "2012-01 → 2025-12", 252),
    ("MEE / HCP Annuaires Statistiques", "Reseau_Routier_Terrestre", "2017-01 → 2024-12", 240),
    ("HCP Base de Données Statistiques (IPC Base 2017)", "Contexte_Economique_IPC", "2017-01 → 2026-08", 232),
    ("M'dina Bus / Cour des Comptes", "Bus_Casa", "2006-01 → 2018-12", 132),
    ("Wilaya / Ministère de l'Intérieur / HCP", "Taxi_Casa", "2003-01 → 2014-12", 120),
    ("MEE/DGR Recensement Circulation Routière & ADM", "Autoroute_A3_A31", "2017-01 → 2025-12", 108),
    ("ADM Rapports Financiers", "Autoroutes_National_ADM", "2019-01 → 2025-12", 84),
    ("ONCF / AMMC Rapports annuels", "Train_National_ONCF", "2019-01 → 2025-12", 84),
    ("ONCF / AMMC Rapports annuels (modèle corridor TNR)", "TNR_Casa_Settat", "2019-01 → 2025-12", 84),
    ("Gendarmerie Royale / HCP", "Securite_Routiere", "2007-01 → 2013-12", 84),
    ("MEE/DGR Postes Permanents de Comptage", "Trafic_Routier_Postes_Permanents", "2018-01 → 2024-12", 84),
    ("RATC / ECI Al Baida / HCP", "Bus_Casa", "1997-01 → 2003-12", 84),
    ("Casabus Alsa / ECI Al Baida / HCP", "Bus_Casa", "2019-01 → 2022-12", 48),
    ("M'dina Bus / ECI Al Baida / HCP", "Bus_Casa", "2004-01 → 2009-12", 48),
    ("ONCF / HCP Annuaire Statistique Régional 2023", "Train_Regional_ONCF", "2023-01 → 2023-12", 36),
]


def _file_content_fingerprint(path: Path) -> str:
    """Calcule une empreinte rapide (taille + mtime_ns + SHA-256) pour invalider le cache dès modification (MI-058)."""
    if not path.exists():
        return "missing"
    stat = path.stat()
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return f"{stat.st_size}:{stat.st_mtime_ns}:{h.hexdigest()[:16]}"


def validate_mobility_dataframe(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Valide le contrat de schéma, l'unicité des clés composites (Date, Segment, Zone),
    la validité des dates/identifiants et la finitude numérique (MI-056, MI-057).
    """
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing_cols:
        raise ValueError(
            f"Schéma CSV invalide : colonne(s) obligatoire(s) absente(s) : {', '.join(missing_cols)}."
        )

    report: dict[str, Any] = {
        "raw_rows": int(len(data)),
        "quarantined_invalid_date": 0,
        "quarantined_null_key": 0,
        "non_finite_numeric_cells": 0,
        "overflow_numeric_cells": 0,
        "duplicate_keys_detected": 0,
        "warnings": [],
    }

    if data.empty:
        report["warnings"].append("Le fichier CSV ne contient aucune ligne d'observation.")
        return data, report

    # Préserver la représentation brute du Trimestre (ex: T1–T4) pour export fidèle (MI-060)
    if "Trimestre" in data.columns:
        data["Trimestre_Raw"] = data["Trimestre"].copy()

    # Dates strictement validées
    raw_dates = data["Date"].astype(str).str.strip()
    parsed_ym = pd.to_datetime(raw_dates, format="%Y-%m", errors="coerce")
    if parsed_ym.isna().any():
        parsed_ym = parsed_ym.fillna(pd.to_datetime(raw_dates, format="mixed", errors="coerce"))
    invalid_date_mask = parsed_ym.isna()
    report["quarantined_invalid_date"] = int(invalid_date_mask.sum())
    data["Date"] = parsed_ym

    # Identifiants clés non nuls
    seg_raw = data["Segment"]
    zone_raw = data["Zone"]
    null_key_mask = (
        seg_raw.isna()
        | zone_raw.isna()
        | (seg_raw.astype(str).str.strip() == "")
        | (zone_raw.astype(str).str.strip() == "")
        | (seg_raw.astype(str).str.strip().str.lower() == "nan")
        | (zone_raw.astype(str).str.strip().str.lower() == "nan")
    )
    report["quarantined_null_key"] = int(null_key_mask.sum())

    bad_rows = invalid_date_mask | null_key_mask
    if bad_rows.any():
        report["warnings"].append(
            f"{int(bad_rows.sum())} ligne(s) malformée(s) écartée(s) en quarantaine "
            f"(dates invalides={report['quarantined_invalid_date']}, clés nulles={report['quarantined_null_key']})."
        )
        data = data.loc[~bad_rows].copy()

    data["Segment"] = data["Segment"].astype(str).str.strip()
    data["Zone"] = data["Zone"].astype(str).str.strip()

    # Unicité stricte de la clé composite (Date, Segment, Zone) (MI-056)
    dup_mask = data.duplicated(subset=["Date", "Segment", "Zone"], keep=False)
    if dup_mask.any():
        n_dups = int(dup_mask.sum())
        report["duplicate_keys_detected"] = n_dups
        raise ValueError(
            f"Clés composites (Date, Segment, Zone) dupliquées détectées ({n_dups} lignes en doublon) : "
            "chargement bloqué pour empêcher tout double comptage silencieux."
        )

    # Conversion numérique contrôlée avec détection d'infinités et débordements (MI-057)
    for column in NUMERIC_COLUMNS:
        if column in data.columns:
            num = pd.to_numeric(data[column], errors="coerce")
            inf_mask = np.isinf(num.to_numpy(dtype=float, na_value=0.0))
            if inf_mask.any():
                report["non_finite_numeric_cells"] += int(inf_mask.sum())
                num = num.replace([np.inf, -np.inf], np.nan)
            # Garde contre les valeurs déraisonnables/overflow (> 1e15)
            overflow_mask = num.abs() > 1e15
            if overflow_mask.any():
                report["overflow_numeric_cells"] += int(overflow_mask.sum())
                num = num.mask(overflow_mask, np.nan)
            data[column] = num

    if report["non_finite_numeric_cells"] > 0 or report["overflow_numeric_cells"] > 0:
        report["warnings"].append(
            f"Valeurs numériques non finies ({report['non_finite_numeric_cells']}) ou hors bornes (>1e15 : "
            f"{report['overflow_numeric_cells']}) neutralisées en NaN."
        )

    return data, report


@st.cache_data(show_spinner=False, max_entries=4)
def _load_mobility_dataset_cached(file_path_str: str, content_fingerprint: str) -> pd.DataFrame:
    """Charge et enrichit le dataset principal sans altérer aucune valeur observée (clé liée au contenu)."""
    _ = content_fingerprint
    target = Path(file_path_str)
    data = pd.read_csv(target, encoding="utf-8-sig", low_memory=False)
    data, validation_report = validate_mobility_dataframe(data)

    if "Trimestre" in data.columns:
        trimestre_num = pd.to_numeric(data["Trimestre"], errors="coerce")
        trimestre_text = data["Trimestre"].astype(str).str.extract(r"([1-4])", expand=False)
        data["Trimestre"] = trimestre_num.fillna(pd.to_numeric(trimestre_text, errors="coerce"))

    if "Mois" not in data.columns and "Date" in data.columns and data["Date"].notna().any():
        data["Mois"] = data["Date"].dt.month
    if "Trimestre" not in data.columns and "Date" in data.columns and data["Date"].notna().any():
        data["Trimestre"] = data["Date"].dt.quarter

    data["Mode"] = data["Segment"].map(MODE_NAMES).fillna(data["Segment"])
    data["Famille"] = data["Segment"].map(SEGMENT_FAMILIES).fillna("Autres séries")

    if "Mode_Transport" in data.columns:
        data["Mode_Transport_Label"] = (
            data["Mode_Transport"].astype(str).str.strip().map(MODE_TRANSPORT_LABELS).fillna(data["Mode_Transport"].astype(str))
        )
    else:
        data["Mode_Transport_Label"] = data["Mode"]

    if "Statut_Donnee" not in data.columns:
        data["Statut_Donnee"] = "Non renseigné"
    data["Statut_Label"] = (
        data["Statut_Donnee"]
        .fillna("Non renseigné")
        .astype(str)
        .str.strip()
        .map(STATUS_LABELS)
        .fillna(data["Statut_Donnee"].fillna("Non renseigné").astype(str))
    )

    if "Type_Observation" not in data.columns:
        data["Type_Observation"] = "Non renseigné"
    data["Type_Observation_Label"] = (
        data["Type_Observation"]
        .fillna("Non renseigné")
        .astype(str)
        .str.strip()
        .map(OBS_TYPE_LABELS)
        .fillna(data["Type_Observation"].fillna("Non renseigné").astype(str))
    )

    if "Source_Reference" not in data.columns:
        data["Source_Reference"] = "Non renseignée"
    if "Methode_Estimation" not in data.columns:
        data["Methode_Estimation"] = "Non renseignée"

    data["Est_Benchmark_National"] = (
        data["Segment"].isin(NATIONAL_BENCHMARK_SEGMENTS) | data["Zone"].isin(NATIONAL_ZONES)
    )
    data.attrs["validation_report"] = validation_report
    data.attrs["content_fingerprint"] = content_fingerprint
    return data


def load_mobility_dataset(file_path: str | None = None) -> pd.DataFrame:
    """Charge le dataset principal avec invalidation automatique du cache dès modification du fichier (MI-058)."""
    target = Path(file_path) if file_path else DATA_FILE
    fp = _file_content_fingerprint(target)
    return _load_mobility_dataset_cached(str(target.resolve()), fp)


def get_official_sources_df() -> pd.DataFrame:
    return pd.DataFrame(
        OFFICIAL_SOURCES_RECORDS,
        columns=["Source officielle (Source_Reference)", "Segments couverts", "Période", "Lignes"],
    )


@st.cache_data(show_spinner=False, max_entries=6)
def _load_support_csv_cached(file_path_str: str, content_fingerprint: str) -> pd.DataFrame:
    _ = content_fingerprint
    p = Path(file_path_str)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p, low_memory=False)


def load_reconstruction_metadata(file_path: str | Path | None = None) -> pd.DataFrame:
    target = Path(file_path) if file_path else RECONSTRUCTION_METADATA_FILE
    if not target.exists():
        return pd.DataFrame()
    return _load_support_csv_cached(str(target.resolve()), _file_content_fingerprint(target))


def load_reconstruction_validation_results(file_path: str | Path | None = None) -> pd.DataFrame:
    target = Path(file_path) if file_path else RECONSTRUCTION_VALIDATION_FILE
    if not target.exists():
        return pd.DataFrame()
    return _load_support_csv_cached(str(target.resolve()), _file_content_fingerprint(target))


def load_reconstruction_change_log(file_path: str | Path | None = None) -> pd.DataFrame:
    target = Path(file_path) if file_path else RECONSTRUCTION_CHANGELOG_FILE
    if not target.exists():
        return pd.DataFrame()
    return _load_support_csv_cached(str(target.resolve()), _file_content_fingerprint(target))


def attach_effective_reconstruction_methods(df: pd.DataFrame) -> pd.DataFrame:
    """
    Joint la méthode effective de reconstruction au niveau (Date, Segment, Zone) depuis
    `reconstruction_metadata.csv` sans écraser `Methode_Estimation` d'origine (MI-011).
    """
    out = df.copy()
    meta = load_reconstruction_metadata()
    if meta.empty or not {"Date", "Segment", "Zone", "Indicator", "Reconstruction_Method"}.issubset(meta.columns):
        out["Methode_Effective_Cellule"] = out.get("Methode_Estimation", "Non renseignée")
        return out

    key_df = meta[["Date", "Segment", "Zone", "Indicator", "Reconstruction_Method"]].dropna(subset=["Reconstruction_Method"]).copy()
    key_df["Date_Str"] = key_df["Date"].astype(str).str.slice(0, 7)
    key_df["Entry"] = key_df["Indicator"].astype(str) + ": " + key_df["Reconstruction_Method"].astype(str)
    grouped = (
        key_df.groupby(["Date_Str", "Segment", "Zone"], sort=False)["Entry"]
        .apply(lambda s: " | ".join(dict.fromkeys(s.tolist())))
        .reset_index()
        .rename(columns={"Entry": "_meta_effective"})
    )

    if pd.api.types.is_datetime64_any_dtype(out["Date"]):
        out["_date_str"] = out["Date"].dt.strftime("%Y-%m")
    else:
        out["_date_str"] = out["Date"].astype(str).str.slice(0, 7)

    merged = out.merge(
        grouped,
        left_on=["_date_str", "Segment", "Zone"],
        right_on=["Date_Str", "Segment", "Zone"],
        how="left",
    )
    merged["Methode_Effective_Cellule"] = merged["_meta_effective"].fillna(
        merged.get("Methode_Estimation", "Non renseignée")
    )
    return merged.drop(columns=["_date_str", "Date_Str", "_meta_effective"], errors="ignore")
