"""
Cadre de fiabilité statistique, analyse de sensibilité et incertitude (Block Bootstrap).

Trois modes d'analyse supportés :
  1. `official_only` : Observations réelles officielles et calculées sur réel.
  2. `official_and_mixed` : Officielles + Mixtes (bilans officiels désagrégés).
  3. `all_observations` : Toutes les observations (incluant interpolées et estimées).

Règle scientifique : un intervalle de confiance (y compris par block bootstrap)
mesure la variabilité d'échantillonnage et ne quantifie jamais l'incertitude de
spécification des données synthétiques/reconstruites.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.indicator_registry import (
    RELIABILITY_MODES,
    extract_clean_indicator_frame,
    get_indicator_spec,
)
from src.statistical_validation import detect_reconstructed_seasonality


def compute_reliability_profile(
    subset_df: pd.DataFrame,
    indicator_key: str | None = None,
    total_possible_rows: int | None = None,
) -> dict[str, Any]:
    """Calcule le profil complet de fiabilité, couverture et traçabilité d'un sous-ensemble."""
    if subset_df is None or subset_df.empty:
        return {
            "effective_n": 0,
            "n_valid": 0,
            "missing_pct": 100.0,
            "official_pct": 0.0,
            "mixed_pct": 0.0,
            "interpolated_pct": 0.0,
            "estimated_pct": 0.0,
            "temporal_coverage": "—",
            "period_str": "—",
            "geographic_coverage": "0 zone",
            "n_territories": 0,
            "n_segments": 0,
            "sources": [],
            "has_reconstructed_seasonality": False,
            "reliability_grade": "Insuffisante",
            "limitations": ["Aucune observation disponible pour les filtres actifs."],
        }

    n = int(len(subset_df))
    status_col = "_cell_status" if "_cell_status" in subset_df.columns else "Statut_Donnee"
    statuses = subset_df[status_col].fillna("Non renseigné").astype(str).str.strip()
    official_n = int(statuses.isin(["Reelle_Officielle", "Calculee_Donnees_Reelles"]).sum())
    mixed_n = int((statuses == "Mixte_Reelle_Estimee").sum())
    interp_n = int((statuses == "Interpolee").sum())
    est_n = int(statuses.isin(["Estimee_Modele", "Estimee_Dans_Ligne_Officielle"]).sum())

    official_pct = round(official_n / n * 100.0, 1)
    mixed_pct = round(mixed_n / n * 100.0, 1)
    interp_pct = round(interp_n / n * 100.0, 1)
    est_pct = round(est_n / n * 100.0, 1)

    if total_possible_rows and total_possible_rows > 0:
        missing_pct = round(max(0.0, 1.0 - n / total_possible_rows) * 100.0, 1)
    else:
        missing_pct = 0.0

    # Couverture temporelle
    if "_date" in subset_df.columns and subset_df["_date"].notna().any():
        d0 = subset_df["_date"].min().strftime("%Y-%m")
        d1 = subset_df["_date"].max().strftime("%Y-%m")
        temporal_cov = f"{d0} → {d1}"
    elif "Annee" in subset_df.columns and subset_df["Annee"].notna().any():
        temporal_cov = f"{int(subset_df['Annee'].min())} → {int(subset_df['Annee'].max())}"
    else:
        temporal_cov = "—"

    n_zones = int(subset_df["Zone"].nunique()) if "Zone" in subset_df.columns else 0
    n_segs = int(subset_df["Segment"].nunique()) if "Segment" in subset_df.columns else 0
    geo_cov = f"{n_zones} zone(s)"
    sources = (
        sorted(subset_df["Source_Reference"].dropna().astype(str).unique().tolist())
        if "Source_Reference" in subset_df.columns
        else []
    )
    seas_audit = detect_reconstructed_seasonality(subset_df)

    # Indice synthétique transparent
    if official_pct >= 80.0:
        grade = "Élevée (majorité officielle directe)"
    elif (official_pct + mixed_pct) >= 70.0:
        grade = "Modérée à élevée (ancrée sur bilans officiels)"
    elif interp_pct >= 50.0:
        grade = "Intermédiaire (majorité interpolée)"
    else:
        grade = "Prudente (part importante estimée / modélisée)"

    limitations: list[str] = []
    if indicator_key:
        try:
            spec = get_indicator_spec(indicator_key)
            limitations.append(spec.statistical_limitations)
        except KeyError:
            pass
    if seas_audit["has_reconstructed_seasonality"]:
        limitations.append(
            f"{seas_audit['reconstructed_pct']:.1f} % des observations reposent sur une désagrégation, "
            "interpolation ou modélisation : les intervalles de confiance ne capturent pas l'erreur de modèle."
        )
    if n < 30:
        limitations.append(f"Effectif réduit (n = {n} < 30) : puissance statistique limitée.")

    return {
        "effective_n": n,
        "n_valid": n,
        "missing_pct": missing_pct,
        "official_pct": official_pct,
        "mixed_pct": mixed_pct,
        "interpolated_pct": interp_pct,
        "estimated_pct": est_pct,
        "temporal_coverage": temporal_cov,
        "period_str": temporal_cov,
        "geographic_coverage": geo_cov,
        "n_territories": n_zones,
        "n_segments": n_segs,
        "sources": sources,
        "has_reconstructed_seasonality": seas_audit["has_reconstructed_seasonality"],
        "reliability_grade": grade,
        "limitations": limitations,
    }


def moving_block_bootstrap_ci(
    values: np.ndarray | pd.Series,
    statistic_fn=np.mean,
    block_length: int | None = None,
    n_boot: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
    dates: pd.Series | np.ndarray | None = None,
    groups: pd.Series | np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Moving Block Bootstrap avec blocs temporels réellement contigus.

    En panel, chaque cluster de date est rééchantillonné en entier. Les blocs
    candidats sont construits séparément dans chaque séquence de dates régulières :
    aucune fenêtre ne peut franchir une lacune temporelle. Les IC restent des IC
    d'échantillonnage et ne quantifient pas l'incertitude de reconstruction des données.
    """
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError("n_boot doit être un entier strictement positif.")
    if not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence doit être strictement comprise entre 0 et 1.")
    if block_length is not None and (
        not isinstance(block_length, (int, np.integer)) or block_length < 1
    ):
        raise ValueError("block_length doit être un entier strictement positif.")

    raw_values = pd.to_numeric(pd.Series(values), errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    use_panel = dates is not None and groups is not None

    if use_panel:
        date_values = pd.to_datetime(pd.Series(dates), errors="coerce")
        group_values = pd.Series(groups).astype("string")
        if not (len(raw_values) == len(date_values) == len(group_values)):
            raise ValueError("values, dates et groups doivent avoir exactement la même longueur.")

        panel = pd.DataFrame(
            {"v": raw_values.to_numpy(), "d": date_values.to_numpy(), "g": group_values.to_numpy()}
        ).dropna(subset=["v", "d", "g"])
        panel = panel.sort_values(["d", "g"], kind="stable").reset_index(drop=True)
        uniq_dates = pd.DatetimeIndex(panel["d"].drop_duplicates().sort_values())
        n_t = len(uniq_dates)

        if n_t < 6:
            return {
                "valid": False,
                "estimate": float(statistic_fn(panel["v"].to_numpy(dtype=float))) if not panel.empty else np.nan,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "block_length": int(block_length or 0),
                "n_boot": int(n_boot),
                "confidence": float(confidence),
                "resampling_mode": "date_cluster_block",
                "valid_block_starts": 0,
                "max_contiguous_run": int(n_t),
                "note": (
                    "Effectif temporel insuffisant pour un bootstrap par dates "
                    f"(n = {n_t} périodes distinctes ; minimum requis = 6)."
                ),
            }

        if n_t >= 6:
            deltas = np.diff(uniq_dates.asi8)
            positive_deltas = deltas[deltas > 0]
            typical_step = int(np.median(positive_deltas)) if len(positive_deltas) else 0
            # Tolérance de 50 % : une fenêtre ne traverse pas une période absente.
            contiguous = np.ones(n_t - 1, dtype=bool)
            if typical_step > 0:
                contiguous = deltas <= int(typical_step * 1.5)

            run_ids = np.zeros(n_t, dtype=int)
            if n_t > 1:
                run_ids[1:] = np.cumsum(~contiguous)
            runs = [
                np.flatnonzero(run_ids == run_id)
                for run_id in np.unique(run_ids)
            ]
            max_run = max((len(run) for run in runs), default=0)

            requested = (
                int(block_length)
                if block_length is not None
                else max(2, min(12, int(round(n_t ** (1.0 / 3.0)))))
            )
            b_len = min(requested, max_run) if block_length is None else requested
            if b_len < 2 or b_len > max_run:
                return {
                    "valid": False,
                    "estimate": float(statistic_fn(panel["v"].to_numpy(dtype=float))),
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "block_length": int(b_len),
                    "n_boot": int(n_boot),
                    "confidence": float(confidence),
                    "resampling_mode": "date_cluster_block",
                    "valid_block_starts": 0,
                    "max_contiguous_run": int(max_run),
                    "note": (
                        "Bootstrap panel impossible sans franchir une lacune temporelle : "
                        f"taille de bloc demandée = {b_len}, plus longue séquence contiguë = {max_run} dates."
                    ),
                }

            valid_starts: list[int] = []
            for run in runs:
                if len(run) >= b_len:
                    valid_starts.extend(int(run[offset]) for offset in range(len(run) - b_len + 1))

            date_buckets = [
                panel.loc[panel["d"] == dt, "v"].to_numpy(dtype=float)
                for dt in uniq_dates
            ]
            rng = np.random.default_rng(seed)
            boot_stats = np.empty(n_boot, dtype=float)
            bootstrap_sample_sizes = np.empty(n_boot, dtype=int)
            for i in range(n_boot):
                sampled_dates: list[np.ndarray] = []
                sampled_rows = 0
                # Tirer des blocs complets jusqu'à atteindre l'effectif cible.
                # Ne jamais tronquer le dernier cluster-date : le panel peut être déséquilibré.
                while sampled_rows < len(panel):
                    start_pos = int(rng.choice(valid_starts))
                    for date_pos in range(start_pos, start_pos + b_len):
                        bucket = date_buckets[date_pos]
                        sampled_dates.append(bucket)
                        sampled_rows += len(bucket)
                        if sampled_rows >= len(panel):
                            break
                sample = np.concatenate(sampled_dates)
                bootstrap_sample_sizes[i] = len(sample)
                boot_stats[i] = float(statistic_fn(sample))

            alpha = 1.0 - confidence
            return {
                "valid": True,
                "estimate": float(statistic_fn(panel["v"].to_numpy(dtype=float))),
                "ci_low": float(np.quantile(boot_stats, alpha / 2.0)),
                "ci_high": float(np.quantile(boot_stats, 1.0 - alpha / 2.0)),
                "block_length": int(b_len),
                "n_boot": int(n_boot),
                "confidence": float(confidence),
                "resampling_mode": "date_cluster_block",
                "valid_block_starts": int(len(valid_starts)),
                "max_contiguous_run": int(max_run),
                "bootstrap_sample_size_min": int(bootstrap_sample_sizes.min()),
                "bootstrap_sample_size_max": int(bootstrap_sample_sizes.max()),
                "note": (
                    f"Bootstrap par clusters de dates : blocs de {b_len} périodes contiguës, "
                    f"{len(valid_starts)} départs admissibles, {n_t} dates et "
                    f"{panel['g'].nunique()} territoires. Aucune lacune franchie."
                ),
            }

    arr = np.asarray(raw_values.dropna(), dtype=float)
    n = len(arr)
    if n < 6:
        return {
            "valid": False,
            "estimate": float(statistic_fn(arr)) if n > 0 else np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "block_length": 0,
            "note": "Effectif insuffisant (n < 6) pour un block bootstrap fiable.",
        }

    b_len = int(block_length) if block_length is not None else max(2, min(12, int(round(n ** (1.0 / 3.0)))))
    if b_len > n:
        return {
            "valid": False,
            "estimate": float(statistic_fn(arr)),
            "ci_low": np.nan,
            "ci_high": np.nan,
            "block_length": b_len,
            "note": f"Taille de bloc ({b_len}) supérieure à l'effectif disponible (n = {n}).",
        }
    n_blocks_avail = n - b_len + 1
    n_blocks_draw = int(np.ceil(n / b_len))
    rng = np.random.default_rng(seed)
    boot_stats = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        starts = rng.integers(0, n_blocks_avail, size=n_blocks_draw)
        sample = np.concatenate([arr[s : s + b_len] for s in starts])[:n]
        boot_stats[i] = float(statistic_fn(sample))

    alpha = 1.0 - confidence
    return {
        "valid": True,
        "estimate": float(statistic_fn(arr)),
        "ci_low": float(np.quantile(boot_stats, alpha / 2.0)),
        "ci_high": float(np.quantile(boot_stats, 1.0 - alpha / 2.0)),
        "block_length": int(b_len),
        "n_boot": int(n_boot),
        "confidence": float(confidence),
        "resampling_mode": "univariate_block",
        "note": (
            f"Block bootstrap mobile (taille de bloc = {b_len} observations, {n_boot} rééchantillonnages) "
            "tenant compte de la dépendance temporelle locale ; ne mesure pas l'incertitude des données reconstruites."
        ),
    }

def compare_reliability_modes_sensitivity(
    df: pd.DataFrame,
    indicator_key: str,
    segments: list[str] | None = None,
    zones: list[str] | None = None,
    year_range: tuple[int, int] | None = None,
    months: list[int] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Compare les résultats clés (effectif, moyenne, médiane, écart-type, IC block bootstrap)
    entre les 3 modes de fiabilité pour mesurer la sensibilité aux données reconstruites.
    """
    rows = []
    estimates: dict[str, float] = {}
    for mode_key, mode_meta in RELIABILITY_MODES.items():
        sub = extract_clean_indicator_frame(
            df,
            indicator_key=indicator_key,
            reliability_mode=mode_key,
            segments=segments,
            zones=zones,
            year_range=year_range,
            months=months,
        )
        n = int(len(sub))
        if n == 0:
            rows.append(
                {
                    "Mode de fiabilité": mode_meta["short_label"],
                    "Effectif (n)": 0,
                    "Moyenne": np.nan,
                    "Médiane": np.nan,
                    "Écart-type": np.nan,
                    "IC 95 % inf (Bootstrap)": np.nan,
                    "IC 95 % sup (Bootstrap)": np.nan,
                    "Part officielle (%)": 0.0,
                }
            )
            continue

        vals = sub["_value"].to_numpy(dtype=float)
        mean_v = float(np.mean(vals))
        med_v = float(np.median(vals))
        std_v = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        bci = moving_block_bootstrap_ci(vals, statistic_fn=np.mean, n_boot=300)
        prof = compute_reliability_profile(sub, indicator_key=indicator_key)
        estimates[mode_key] = mean_v

        rows.append(
            {
                "Mode de fiabilité": mode_meta["short_label"],
                "Effectif (n)": n,
                "Moyenne": round(mean_v, 2),
                "Médiane": round(med_v, 2),
                "Écart-type": round(std_v, 2),
                "IC 95 % inf (Bootstrap)": round(bci["ci_low"], 2) if bci["valid"] else np.nan,
                "IC 95 % sup (Bootstrap)": round(bci["ci_high"], 2) if bci["valid"] else np.nan,
                "Part officielle (%)": prof["official_pct"],
            }
        )

    # Diagnostic de sensibilité
    all_mean = estimates.get("all_observations")
    off_mean = estimates.get("official_only")
    mix_mean = estimates.get("official_and_mixed")

    rel_diff_off = (
        abs(all_mean - off_mean) / abs(off_mean) * 100.0
        if (all_mean is not None and off_mean is not None and off_mean != 0)
        else None
    )
    rel_diff_mix = (
        abs(all_mean - mix_mean) / abs(mix_mean) * 100.0
        if (all_mean is not None and mix_mean is not None and mix_mean != 0)
        else None
    )

    if off_mean is None:
        sensitivity_verdict = (
            "Aucune observation 100 % officielle directe sur ce périmètre : "
            "les conclusions reposent intégralement sur des données mixtes, interpolées ou estimées."
        )
        is_sensitive = True
    elif rel_diff_off is not None and rel_diff_off > 15.0:
        sensitivity_verdict = (
            f"Sensibilité élevée : écart relatif de {rel_diff_off:.1f} % entre les observations "
            "officielles seules et l'ensemble complet (incluant données reconstruites)."
        )
        is_sensitive = True
    elif rel_diff_off is not None and rel_diff_off > 5.0:
        sensitivity_verdict = (
            f"Sensibilité modérée : écart relatif de {rel_diff_off:.1f} % entre le périmètre officiel "
            "et la base complète."
        )
        is_sensitive = False
    else:
        sensitivity_verdict = (
            "Résultats stables entre les observations officielles et la base complète "
            f"(écart relatif : {rel_diff_off:.1f} %)."
            if rel_diff_off is not None
            else "Comparaison partielle uniquement."
        )
        is_sensitive = False

    return pd.DataFrame(rows), {
        "relative_diff_official_vs_all_pct": round(rel_diff_off, 2) if rel_diff_off is not None else None,
        "relative_diff_mixed_vs_all_pct": round(rel_diff_mix, 2) if rel_diff_mix is not None else None,
        "is_sensitive": is_sensitive,
        "verdict_fr": sensitivity_verdict,
    }
