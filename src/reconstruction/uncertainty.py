"""
Quantification de l'incertitude de reconstruction (Phase 6).

Principe fondamental :
  - N'assigne JAMAIS de pourcentages arbitraires (±10 %, ±20 %).
  - Calibre les bornes inférieures et supérieures (niveau 80 % ou 95 %) exclusivement à partir
    des résidus empiriques issus des expériences de validation de la Phase 4, via :
      1. Quantiles empiriques des erreurs relatives par (famille, méthode, longueur de lacune)
      2. Moving-Block Bootstrap (blocs de 3 mois) pour les séries mensuelles autocorrélées
      3. Écart-type a posteriori de l'espace d'états (Kalman) lorsqu'un lisseur est appliqué.
  - Lorsqu'aucune donnée de validation calibrable n'existe (ex. tarifs, infrastructures,
    immatriculations sans référence mensuelle officielle), marque explicitement l'incertitude
    comme indisponible (`NaN` / `"Indisponible — échantillon de validation insuffisant"`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CalibratedUncertaintyModel:
    family: str
    method: str
    gap_length: int
    n_residuals: int
    interval_level: float  # 0.80 ou 0.95
    rel_lower_q: float     # ex. -0.072 (soit -7.2 %)
    rel_upper_q: float     # ex. +0.081 (soit +8.1 %)
    empirical_coverage_pct: float
    calibration_method: str


def moving_block_bootstrap_quantiles(
    residuals: np.ndarray,
    level: float = 0.80,
    block_size: int = 3,
    n_boot: int = 400,
    seed: int = 42,
) -> tuple[float, float]:
    """
    Calcule les quantiles empiriques (alpha/2, 1 - alpha/2) des erreurs relatives via
    Moving-Block Bootstrap afin de préserver la structure d'autocorrélation temporelle.
    """
    arr = np.asarray(residuals, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    alpha = (1.0 - level) / 2.0
    if n < 8:
        return float(np.quantile(arr, alpha)), float(np.quantile(arr, 1.0 - alpha))

    rng = np.random.default_rng(seed)
    bs = max(1, min(block_size, n // 3))
    n_blocks = int(np.ceil(n / bs))
    max_start = max(1, n - bs + 1)

    q_lo_list = np.empty(n_boot, dtype=float)
    q_hi_list = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        sample = np.concatenate([arr[s : s + bs] for s in starts])[:n]
        q_lo_list[b] = float(np.quantile(sample, alpha))
        q_hi_list[b] = float(np.quantile(sample, 1.0 - alpha))

    # Prendre la moyenne des quantiles bootstrap (stabilité) et garantir l'encadrement symétrique minimal
    return float(np.mean(q_lo_list)), float(np.mean(q_hi_list))


def calibrate_uncertainty_models(
    empirical_residuals: dict[tuple[str, str, int], np.ndarray],
    level: float = 0.80,
    min_residuals: int = 8,
    seed: int = 42,
) -> dict[tuple[str, str, int], CalibratedUncertaintyModel]:
    """
    Construit le catalogue des modèles d'incertitude calibrés à partir des résidus réels de la Phase 4.
    Refuse toute calibration en dessous de `min_residuals` observations.
    """
    models: dict[tuple[str, str, int], CalibratedUncertaintyModel] = {}
    for (family, method, gap_len), raw_res in empirical_residuals.items():
        res = np.asarray(raw_res, dtype=float)
        res = res[np.isfinite(res)]
        if len(res) < min_residuals:
            continue

        if gap_len >= 12 and family != "demographic":
            q_lo, q_hi = moving_block_bootstrap_quantiles(res, level=level, block_size=3, n_boot=400, seed=seed)
            cal_name = f"Moving-Block Bootstrap (b=3, n={len(res)})"
        else:
            alpha = (1.0 - level) / 2.0
            q_lo = float(np.quantile(res, alpha))
            q_hi = float(np.quantile(res, 1.0 - alpha))
            cal_name = f"Quantiles empiriques de validation (n={len(res)})"

        # Convention : res = (y_pred - y_true) / y_true => y_true = y_pred / (1 + res) ≈ y_pred * (1 - res)
        # Donc la borne basse correspond à -q_hi et la borne haute à -q_lo
        rel_lo = min(-abs(q_hi) if q_hi > 0 else -q_hi, -q_hi)
        rel_hi = max(abs(q_lo) if q_lo < 0 else -q_lo, -q_lo)
        # S'assurer que rel_lo <= 0 <= rel_hi (intervalle cohérent autour de l'estimation centrale)
        rel_lo = min(0.0, -q_hi)
        rel_hi = max(0.0, -q_lo)

        # Vérifier la couverture empirique sur les résidus
        covered = (res >= -rel_hi) & (res <= -rel_lo)
        cov_pct = round(100.0 * float(np.mean(covered)), 1)

        models[(family, method, int(gap_len))] = CalibratedUncertaintyModel(
            family=family,
            method=method,
            gap_length=int(gap_len),
            n_residuals=int(len(res)),
            interval_level=level,
            rel_lower_q=round(rel_lo, 5),
            rel_upper_q=round(rel_hi, 5),
            empirical_coverage_pct=cov_pct,
            calibration_method=cal_name,
        )
    return models


def apply_calibrated_interval(
    central_value: float,
    model: CalibratedUncertaintyModel | None,
    non_negative: bool = True,
    upper_bound: float | None = None,
    kalman_std: float | None = None,
) -> dict[str, Any]:
    """
    Calcule les bornes d'incertitude autour d'une estimation centrale reconstruite.
    Retourne `None` pour les bornes lorsque aucun modèle calibré n'est disponible.
    """
    if not np.isfinite(central_value):
        return {
            "lower": np.nan,
            "upper": np.nan,
            "level": np.nan,
            "method": "Indisponible",
        }

    # Priorité 1 : incertitude d'espace d'états (Kalman) si explicitement disponible et positive
    if kalman_std is not None and np.isfinite(kalman_std) and kalman_std > 0:
        z80 = 1.28155
        lo = central_value - z80 * kalman_std
        hi = central_value + z80 * kalman_std
        if non_negative:
            lo = max(0.0, lo)
        if upper_bound is not None:
            hi = min(upper_bound, hi)
        return {
            "lower": round(float(min(lo, central_value)), 3),
            "upper": round(float(max(hi, central_value)), 3),
            "level": 0.80,
            "method": "Variance a posteriori Kalman RTS (80 %)",
        }

    # Priorité 2 : modèle empirique calibré sur résidus de validation (Phase 4)
    if model is None:
        return {
            "lower": np.nan,
            "upper": np.nan,
            "level": np.nan,
            "method": "Indisponible (non calibrable)",
        }

    lo = central_value * (1.0 + model.rel_lower_q)
    hi = central_value * (1.0 + model.rel_upper_q)
    if non_negative:
        lo = max(0.0, lo)
    if upper_bound is not None:
        hi = min(upper_bound, hi)

    lo = min(lo, central_value)
    hi = max(hi, central_value)
    return {
        "lower": round(float(lo), 3),
        "upper": round(float(hi), 3),
        "level": model.interval_level,
        "method": model.calibration_method,
    }


def generate_reconciled_trajectories(
    central_series: np.ndarray,
    years: np.ndarray,
    months: np.ndarray,
    rel_residuals: np.ndarray,
    annual_targets: dict[int, float] | None = None,
    constraint_type: str = "sum",
    n_trajectories: int = 20,
    seed: int = 42,
) -> np.ndarray:
    """
    Génère `n_trajectories` trajectoires plausibles reconstruites par rééchantillonnage par blocs
    des résidus empiriques, tout en préservant EXACTEMENT les contraintes annuelles officielles
    dans chaque trajectoire (Phase 6 & Phase 10).
    """
    from src.reconstruction.reconciliation import reconcile_annual_flow, reconcile_calendar_weighted_tmja

    base = np.asarray(central_series, dtype=float)
    years_raw = np.asarray(years)
    months_raw = np.asarray(months)
    if base.ndim != 1 or years_raw.ndim != 1 or months_raw.ndim != 1:
        raise ValueError("central_series, years et months doivent être des vecteurs 1D.")
    if len(years_raw) != len(base) or len(months_raw) != len(base):
        raise ValueError("central_series, years et months doivent avoir la même longueur.")
    if not np.all(np.isfinite(base)):
        raise ValueError("central_series doit contenir uniquement des valeurs finies.")
    try:
        years_numeric = years_raw.astype(float)
        months_numeric = months_raw.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("years et months doivent être numériques.") from exc
    if (
        not np.all(np.isfinite(years_numeric))
        or not np.all(np.isfinite(months_numeric))
        or not np.all(years_numeric == np.floor(years_numeric))
        or not np.all((months_numeric >= 1) & (months_numeric <= 12) & (months_numeric == np.floor(months_numeric)))
    ):
        raise ValueError("years doit être entier et months doit être un entier entre 1 et 12.")
    try:
        trajectory_count = int(n_trajectories)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("n_trajectories doit être un entier strictement positif.") from exc
    if trajectory_count < 1 or trajectory_count != n_trajectories:
        raise ValueError("n_trajectories doit être un entier strictement positif.")
    n_trajectories = trajectory_count
    if constraint_type not in {"sum", "calendar_weighted_mean"}:
        raise ValueError("constraint_type doit être 'sum' ou 'calendar_weighted_mean'.")
    yrs = years_numeric.astype(int)
    mos = months_numeric.astype(int)
    res = np.asarray(rel_residuals, dtype=float)
    if res.ndim != 1:
        raise ValueError("rel_residuals doit être un vecteur 1D.")
    res = res[np.isfinite(res)]
    T = len(base)

    if T == 0:
        return np.empty((n_trajectories, 0), dtype=float)

    rng = np.random.default_rng(seed)
    trajs = np.zeros((n_trajectories, T), dtype=float)
    bs = max(1, min(3, len(res) // 3))
    max_s = max(1, len(res) - bs + 1)
    n_blk = int(np.ceil(T / bs))

    for k in range(n_trajectories):
        if len(res) < 4:
            # Sans assez de résidus, conserver la trajectoire centrale mais appliquer
            # tout de même les contraintes annuelles vérifiables ci-dessous.
            sim = base.copy()
        else:
            starts = rng.integers(0, max_s, size=n_blk)
            noise = np.concatenate([res[s : s + bs] for s in starts])[:T]
            # Limiter la perturbation aux bornes plausibles [-0.5, +0.5]
            noise = np.clip(noise, -0.5, 0.5)
            sim = np.maximum(0.0, base * (1.0 - noise))

        if annual_targets:
            for yr, tgt in annual_targets.items():
                idx = np.where(yrs == int(yr))[0]
                if len(idx) == 12 and np.array_equal(np.sort(mos[idx]), np.arange(1, 13)) and np.isfinite(tgt):
                    if constraint_type == "sum":
                        sim[idx] = reconcile_annual_flow(sim[idx], tgt, integer_valued=False, non_negative=True)
                    elif constraint_type == "calendar_weighted_mean":
                        sim[idx] = reconcile_calendar_weighted_tmja(sim[idx], yrs[idx], mos[idx], tgt, non_negative=True)
        trajs[k] = sim
    return trajs
