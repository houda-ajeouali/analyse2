"""
Phase 4 — Banc automatisé de validation empirique des méthodes de reconstruction historique.

Principe scientifique :
  Utilise EXCLUSIVEMENT les 5 familles d'observations officielles vérifiées présentes dans
  `mobilite_casa_settat_final.csv` pour conduire des expériences contrôlées et reproductibles
  (graine fixe `seed=42`) :
    1. Masquage artificiel de lacunes (isolées, 3m, 6m, 12m, 24m) — reconstruction rétrospective
    2. Désagrégation temporelle annuelle → mensuelle avec profil saisonnier hors échantillon
    3. Validation croisée intercensitaire Leave-One-Interior-Census-Out (10 points RGPH).

Ne fabrique jamais de métrique de validation : les familles sans données officielles suffisantes
sont explicitement classées comme non validées ou à validation transférée.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.reconstruction.interpolation import (
    estimate_empirical_seasonal_factors,
    kalman_state_space_smooth,
    linear_interpolate,
    log_linear_interpolate,
    log_pchip_interpolate,
    pchip_interpolate,
    seasonal_interpolate,
)
from src.reconstruction.reconciliation import hamilton_integer_round
from src.reconstruction.temporal_disaggregation import (
    chow_lin_disaggregate,
    denton_cholette_additive,
    denton_cholette_proportional,
    month_days_vector,
    proportional_disaggregate,
    uniform_disaggregate,
)


def compute_reconstruction_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eval_mask: np.ndarray | None = None,
    years: np.ndarray | None = None,
    months: np.ndarray | None = None,
    constraint_type: str = "sum",
) -> dict[str, float | int | None]:
    """
    Calcule l'ensemble complet des métriques demandées en Phase 4.4 :
    MAE, RMSE, Median_AE, MAPE (si valide), sMAPE, NRMSE, MBE,
    Annual_Reconciliation_Error_Pct, Growth_Rate_Distortion, Seasonal_Profile_Distortion,
    et Boundary_Step_Ratio (Jan |MoM| / Autres |MoM|).
    """
    yt_full = np.asarray(y_true, dtype=float)
    yp_full = np.asarray(y_pred, dtype=float)
    if yt_full.ndim != 1 or yp_full.ndim != 1:
        raise ValueError("y_true et y_pred doivent être des vecteurs 1D.")
    if len(yt_full) != len(yp_full):
        raise ValueError("y_true et y_pred doivent avoir la même longueur.")
    if constraint_type not in {"sum", "calendar_weighted_mean", "mean"}:
        raise ValueError("constraint_type doit être 'sum', 'calendar_weighted_mean' ou 'mean'.")

    if eval_mask is None:
        mask = np.isfinite(yt_full) & np.isfinite(yp_full)
    else:
        eval_mask_array = np.asarray(eval_mask, dtype=bool)
        if eval_mask_array.ndim != 1 or len(eval_mask_array) != len(yt_full):
            raise ValueError("eval_mask doit être un vecteur 1D de même longueur que y_true.")
        mask = eval_mask_array & np.isfinite(yt_full) & np.isfinite(yp_full)

    if (years is None) != (months is None):
        raise ValueError("years et months doivent être fournis ensemble.")
    if years is not None and months is not None:
        years_array = np.asarray(years)
        months_array = np.asarray(months)
        if years_array.ndim != 1 or months_array.ndim != 1:
            raise ValueError("years et months doivent être des vecteurs 1D.")
        if len(years_array) != len(yt_full) or len(months_array) != len(yt_full):
            raise ValueError("years et months doivent avoir la même longueur que y_true.")
        try:
            years_numeric = years_array.astype(float)
            months_numeric = months_array.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError("years et months doivent contenir des valeurs numériques.") from exc
        if not np.all(np.isfinite(years_numeric)) or not np.all(np.isfinite(months_numeric)):
            raise ValueError("years et months doivent contenir des valeurs finies.")
        if not np.all(years_numeric == np.floor(years_numeric)):
            raise ValueError("years doit contenir des années entières.")
        if not np.all((months_numeric >= 1) & (months_numeric <= 12) & (months_numeric == np.floor(months_numeric))):
            raise ValueError("months doit contenir des entiers compris entre 1 et 12.")

    yt = yt_full[mask]
    yp = yp_full[mask]
    n = int(len(yt))
    if n == 0:
        return {
            "n_eval": 0,
            "mae": None,
            "rmse": None,
            "median_ae": None,
            "mape_pct": None,
            "smape_pct": None,
            "nrmse_pct": None,
            "mbe": None,
            "annual_reconcil_err_pct": None,
            "growth_distortion_pp": None,
            "seasonal_distortion_pp": None,
            "jan_step_ratio": None,
        }

    err = yp - yt
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    median_ae = float(np.median(abs_err))
    mbe = float(np.mean(err))
    mean_abs_y = float(np.mean(np.abs(yt)))
    nrmse_pct = float(100.0 * rmse / mean_abs_y) if mean_abs_y > 1e-9 else None

    mape_pct = float(100.0 * np.mean(abs_err / np.abs(yt))) if np.all(np.abs(yt) > 1e-6) else None
    denom = np.abs(yt) + np.abs(yp)
    valid_s = denom > 1e-9
    smape_pct = float(100.0 * np.mean(2.0 * abs_err[valid_s] / denom[valid_s])) if np.any(valid_s) else None

    # Erreur de réconciliation annuelle, distorsion de croissance MoM et distorsion saisonnière (sur série complète)
    ann_err_pct: float | None = None
    growth_dist: float | None = None
    seas_dist: float | None = None
    jan_ratio: float | None = None

    both_ok = np.isfinite(yt_full) & np.isfinite(yp_full)
    if years is not None and months is not None and int(both_ok.sum()) >= 12:
        yrs = np.asarray(years, dtype=int)
        mos = np.asarray(months, dtype=int)
        days = month_days_vector(yrs, mos)

        # Réconciliation annuelle sur années complètes (12 mois)
        rel_errs = []
        for yr in np.unique(yrs):
            idx = np.where((yrs == yr) & both_ok)[0]
            if len(idx) == 12 and np.array_equal(np.sort(mos[idx]), np.arange(1, 13)):
                if constraint_type == "sum":
                    t_agg = float(np.sum(yt_full[idx]))
                    p_agg = float(np.sum(yp_full[idx]))
                elif constraint_type == "calendar_weighted_mean":
                    w = days[idx] / float(np.sum(days[idx]))
                    t_agg = float(np.sum(w * yt_full[idx]))
                    p_agg = float(np.sum(w * yp_full[idx]))
                else:
                    t_agg = float(np.mean(yt_full[idx]))
                    p_agg = float(np.mean(yp_full[idx]))
                if abs(t_agg) > 1e-9:
                    rel_errs.append(100.0 * abs(p_agg - t_agg) / abs(t_agg))
        if rel_errs:
            # Conserver le pire écart annuel : la moyenne peut masquer une année non réconciliée.
            ann_err_pct = float(np.max(rel_errs))

        # Distorsion du taux de croissance MoM (en points de pourcentage)
        valid_pos = both_ok & (yt_full > 1e-9) & (yp_full > 1e-9)
        if int(valid_pos.sum()) >= 6:
            idx_v = np.where(valid_pos)[0]
            serial = yrs[idx_v] * 12 + mos[idx_v]
            consec = np.where(np.diff(serial) == 1)[0]
            if len(consec) >= 3:
                g_t = 100.0 * (yt_full[idx_v[consec + 1]] - yt_full[idx_v[consec]]) / yt_full[idx_v[consec]]
                g_p = 100.0 * (yp_full[idx_v[consec + 1]] - yp_full[idx_v[consec]]) / yp_full[idx_v[consec]]
                growth_dist = float(np.mean(np.abs(g_p - g_t)))

                # Ratio de saut janvier vs autres mois sur la série reconstruite
                next_months = mos[idx_v[consec + 1]]
                jan_g = np.abs(g_p[next_months == 1])
                oth_g = np.abs(g_p[next_months != 1])
                if len(jan_g) > 0 and len(oth_g) > 0 and float(np.mean(oth_g)) > 1e-6:
                    jan_ratio = float(np.mean(jan_g) / np.mean(oth_g))

        # Distorsion du profil saisonnier (RMSE des parts mensuelles en points de %)
        shares_t = []
        shares_p = []
        for yr in np.unique(yrs):
            idx = np.where((yrs == yr) & both_ok)[0]
            if len(idx) == 12 and np.array_equal(np.sort(mos[idx]), np.arange(1, 13)) and float(np.sum(yt_full[idx])) > 1e-9 and float(np.sum(yp_full[idx])) > 1e-9:
                shares_t.append(100.0 * yt_full[idx] / float(np.sum(yt_full[idx])))
                shares_p.append(100.0 * yp_full[idx] / float(np.sum(yp_full[idx])))
        if shares_t:
            prof_t = np.mean(np.vstack(shares_t), axis=0)
            prof_p = np.mean(np.vstack(shares_p), axis=0)
            seas_dist = float(np.sqrt(np.mean((prof_p - prof_t) ** 2)))

    return {
        "n_eval": n,
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "median_ae": round(median_ae, 3),
        "mape_pct": round(mape_pct, 3) if mape_pct is not None else None,
        "smape_pct": round(smape_pct, 3) if smape_pct is not None else None,
        "nrmse_pct": round(nrmse_pct, 3) if nrmse_pct is not None else None,
        "mbe": round(mbe, 3),
        "annual_reconcil_err_pct": round(ann_err_pct, 5) if ann_err_pct is not None else None,
        "growth_distortion_pp": round(growth_dist, 3) if growth_dist is not None else None,
        "seasonal_distortion_pp": round(seas_dist, 3) if seas_dist is not None else None,
        "jan_step_ratio": round(jan_ratio, 3) if jan_ratio is not None else None,
    }


def _build_gap_masks(n: int, scenarios: list[str], seed: int = 42) -> list[tuple[str, int, np.ndarray]]:
    """Construit des masques déterministes de lacunes intérieures (en gardant les bords observables)."""
    rng = np.random.default_rng(seed)
    masks: list[tuple[str, int, np.ndarray]] = []
    if n < 12:
        return masks

    for sc in scenarios:
        if sc == "isolated_random":
            # MI-014 : 5 tirages aléatoires reproductibles de points strictement isolés
            # (aucun indice adjacent autorisé -> longueur maximale de lacune consécutive == 1)
            for rep in range(5):
                m = np.zeros(n, dtype=bool)
                k_target = max(2, int(round(0.15 * (n - 2))))
                candidates = list(rng.permutation(np.arange(1, n - 1)))
                chosen: list[int] = []
                for idx_c in candidates:
                    if len(chosen) >= k_target:
                        break
                    if (idx_c - 1) not in chosen and (idx_c + 1) not in chosen:
                        chosen.append(int(idx_c))
                if chosen:
                    m[chosen] = True
                    masks.append((f"Lacunes isolées strictes (max=1, tirage {rep + 1})", 1, m))
        elif sc.startswith("block_"):
            gap_len = int(sc.split("_")[1])
            if n >= gap_len + 6:
                # Placer jusqu'à 3 fenêtres intérieures réparties sur la série
                lo = max(2, n // 6)
                hi = min(n - gap_len - 2, n - max(2, n // 6) - gap_len)
                if hi >= lo:
                    starts = sorted(set(np.linspace(lo, hi, num=min(3, hi - lo + 1), dtype=int).tolist()))
                    for s in starts:
                        m = np.zeros(n, dtype=bool)
                        m[s : s + gap_len] = True
                        masks.append((f"Lacune consécutive {gap_len} mois", gap_len, m))
    return masks


def _run_gap_benchmark_on_series(
    family: str,
    series_label: str,
    column: str,
    years: np.ndarray,
    months: np.ndarray,
    y_true: np.ndarray,
    scenarios: list[str],
    integer_valued: bool = False,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, int], np.ndarray]]:
    """
    Exécute les expériences de masquage sur une série mensuelle officielle continue.
    Retourne `(result_rows, residual_store)` où `residual_store` stocke les erreurs relatives
    empiriques `(y_pred - y_true) / y_true` pour la calibration de l'incertitude (Phase 6).
    """
    n = len(y_true)
    mask_specs = _build_gap_masks(n, scenarios, seed=seed)
    methods = ["linear_interpolation", "pchip", "seasonal_interpolation", "kalman_state_space"]

    # Agréger les prédictions par (scenario_group, method, gap_len)
    bucket_true: dict[tuple[str, str, int], list[np.ndarray]] = {}
    bucket_pred: dict[tuple[str, str, int], list[np.ndarray]] = {}
    bucket_rel_err: dict[tuple[str, str, int], list[np.ndarray]] = {}

    for _sc_name, gap_len, mask in mask_specs:
        sc_group = "Lacunes isolées (1 mois)" if gap_len == 1 else f"Lacune consécutive {gap_len} mois"
        y_masked = y_true.copy()
        y_masked[mask] = np.nan

        for meth in methods:
            if meth == "linear_interpolation":
                y_hat = linear_interpolate(y_masked, non_negative=True)
            elif meth == "pchip":
                y_hat = pchip_interpolate(y_masked, non_negative=True)
            elif meth == "seasonal_interpolation":
                y_hat = seasonal_interpolate(y_masked, months, non_negative=True)
            elif meth == "kalman_state_space":
                y_hat, _ = kalman_state_space_smooth(y_masked, months=months, seasonal=True, non_negative=True)
            else:
                continue

            if integer_valued:
                y_hat = np.round(np.maximum(0.0, y_hat))

            key = (sc_group, meth, gap_len)
            yt_m = y_true[mask]
            yp_m = y_hat[mask]
            bucket_true.setdefault(key, []).append(yt_m)
            bucket_pred.setdefault(key, []).append(yp_m)
            valid_pos = np.abs(yt_m) > 1e-6
            if np.any(valid_pos):
                bucket_rel_err.setdefault(key, []).append((yp_m[valid_pos] - yt_m[valid_pos]) / yt_m[valid_pos])

    rows: list[dict[str, Any]] = []
    residuals_out: dict[tuple[str, str, int], np.ndarray] = {}

    for (sc_group, meth, gap_len), yt_list in bucket_true.items():
        yt_all = np.concatenate(yt_list)
        yp_all = np.concatenate(bucket_pred[(sc_group, meth, gap_len)])
        met = compute_reconstruction_metrics(yt_all, yp_all)
        rows.append(
            {
                "family": family,
                "series": series_label,
                "indicator": column,
                "experiment_type": "gap_masking",
                "scenario": sc_group,
                "gap_length": gap_len,
                "method": meth,
                **met,
            }
        )
        if (sc_group, meth, gap_len) in bucket_rel_err:
            residuals_out[(family, meth, gap_len)] = np.concatenate(bucket_rel_err[(sc_group, meth, gap_len)])

    return rows, residuals_out


def _run_disaggregation_benchmark_on_series(
    family: str,
    series_label: str,
    column: str,
    years: np.ndarray,
    months: np.ndarray,
    y_true: np.ndarray,
    oos_seasonal_factors: np.ndarray,
    constraint_type: str = "sum",
    integer_valued: bool = False,
    aux_X: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, int], np.ndarray]]:
    """
    Phase 4.3 : Agrège les observations mensuelles officielles en totaux/moyennes annuels,
    masque les mois réels, désagrège par les méthodes concurrentes (avec profil saisonnier
    appris strictement hors échantillon) et compare aux observations officielles masquées.
    """
    days = month_days_vector(years, months)
    annual_targets: dict[int, float] = {}
    for yr in np.unique(years):
        idx = np.where(years == yr)[0]
        if len(idx) == 12 and np.array_equal(np.sort(months[idx]), np.arange(1, 13)):
            if constraint_type == "sum":
                annual_targets[int(yr)] = float(np.sum(y_true[idx]))
            elif constraint_type == "calendar_weighted_mean":
                w = days[idx] / float(np.sum(days[idx]))
                annual_targets[int(yr)] = float(np.sum(w * y_true[idx]))
            else:
                annual_targets[int(yr)] = float(np.mean(y_true[idx]))

    if len(annual_targets) < 2:
        return [], {}

    ind_series = np.array([oos_seasonal_factors[int(m) - 1] for m in months], dtype=float)
    # Indicateur neutre pondéré par jours calendaires (sans profil saisonnier potentiellement obsolète)
    ind_neutral = (days / 30.4375) if constraint_type == "sum" else np.ones(len(months), dtype=float)
    # Indicateur saisonnier hors échantillon pondéré par jours calendaires
    ind_cal = ind_series * (days / 30.4375) if constraint_type == "sum" else ind_series

    candidates: dict[str, np.ndarray] = {
        "uniform_baseline": uniform_disaggregate(years, months, annual_targets, constraint_type=constraint_type),
        "proportional_disaggregation": proportional_disaggregate(years, months, ind_cal, annual_targets, constraint_type=constraint_type),
        "denton_cholette_neutral": denton_cholette_proportional(years, months, ind_neutral, annual_targets, constraint_type=constraint_type),
        "denton_cholette_proportional": denton_cholette_proportional(years, months, ind_cal, annual_targets, constraint_type=constraint_type),
        "denton_cholette_additive": denton_cholette_additive(
            years,
            months,
            ind_cal * (float(np.mean(y_true)) / max(1e-9, float(np.mean(ind_cal)))),
            annual_targets,
            constraint_type=constraint_type,
        ),
    }

    if aux_X is not None:
        cl_hat, _ = chow_lin_disaggregate(years, months, aux_X, annual_targets, constraint_type=constraint_type)
        candidates["chow_lin_auxiliary"] = cl_hat
    else:
        cl_hat, _ = chow_lin_disaggregate(years, months, ind_neutral, annual_targets, constraint_type=constraint_type)
        candidates["chow_lin_neutral"] = cl_hat

    rows: list[dict[str, Any]] = []
    residuals_out: dict[tuple[str, str, int], np.ndarray] = {}

    for meth, y_hat in candidates.items():
        yh = y_hat.copy()
        if integer_valued and constraint_type == "sum":
            for yr, tgt in annual_targets.items():
                idx = np.where(years == yr)[0]
                if len(idx) == 12 and np.array_equal(np.sort(months[idx]), np.arange(1, 13)) and np.all(np.isfinite(yh[idx])):
                    yh[idx] = hamilton_integer_round(yh[idx], target_sum=int(round(tgt))).astype(float)

        met = compute_reconstruction_metrics(
            y_true,
            yh,
            years=years,
            months=months,
            constraint_type=constraint_type,
        )
        rows.append(
            {
                "family": family,
                "series": series_label,
                "indicator": column,
                "experiment_type": "annual_disaggregation",
                "scenario": f"Désagrégation annuelle→mensuelle ({len(annual_targets)} ans)",
                "gap_length": 12,
                "method": meth,
                **met,
            }
        )
        valid = np.isfinite(y_true) & np.isfinite(yh) & (np.abs(y_true) > 1e-6)
        if np.any(valid):
            residuals_out[(family, meth, 12)] = (yh[valid] - y_true[valid]) / y_true[valid]

    return rows, residuals_out


def _run_demographic_census_loo(df: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[tuple[str, str, int], np.ndarray]]:
    """
    Validation croisée Leave-One-Interior-Census-Out sur les 4 territoires disposant de 4 à 6
    recensements RGPH officiels (`Grand Casablanca`, `Médiouna`, `Nouaceur`, `Mohammadia`).
    Total : 10 points de recensement intérieurs masqués un par un et reconstruits entre recensements voisins.
    """
    demo_off = df[
        (df["Segment"] == "Contexte_Demographique")
        & (df["Statut_Donnee"] == "Reelle_Officielle")
        & (df["Population_Totale"].notna())
    ].sort_values(["Zone", "Date"])

    methods = ["linear_interpolation", "log_linear", "pchip", "log_pchip"]
    preds_by_m: dict[str, list[float]] = {m: [] for m in methods}
    trues_by_m: dict[str, list[float]] = {m: [] for m in methods}
    rel_by_m: dict[str, list[float]] = {m: [] for m in methods}

    for zone, g in demo_off.groupby("Zone"):
        if len(g) < 3:
            continue
        g = g.sort_values("Date").reset_index(drop=True)
        # Temps en mois depuis le premier recensement
        dt = pd.to_datetime(g["Date"] + "-01")
        t_months = ((dt.dt.year - dt.dt.year.iloc[0]) * 12 + (dt.dt.month - dt.dt.month.iloc[0])).to_numpy(dtype=int)
        vals = g["Population_Totale"].to_numpy(dtype=float)
        grid_len = int(t_months[-1]) + 1

        # Masquer chaque recensement intérieur un par un
        for hold_idx in range(1, len(g) - 1):
            sparse = np.full(grid_len, np.nan, dtype=float)
            for j in range(len(g)):
                if j != hold_idx:
                    sparse[t_months[j]] = vals[j]
            pos = t_months[hold_idx]
            y_true_pt = vals[hold_idx]

            for meth in methods:
                if meth == "linear_interpolation":
                    hat = linear_interpolate(sparse, non_negative=True)[pos]
                elif meth == "log_linear":
                    hat = log_linear_interpolate(sparse, non_negative=True)[pos]
                elif meth == "pchip":
                    hat = pchip_interpolate(sparse, non_negative=True)[pos]
                else:
                    hat = log_pchip_interpolate(sparse, non_negative=True)[pos]
                hat = float(round(hat))
                preds_by_m[meth].append(hat)
                trues_by_m[meth].append(y_true_pt)
                rel_by_m[meth].append((hat - y_true_pt) / y_true_pt)

    rows: list[dict[str, Any]] = []
    residuals_out: dict[tuple[str, str, int], np.ndarray] = {}
    for meth in methods:
        yt = np.asarray(trues_by_m[meth], dtype=float)
        yp = np.asarray(preds_by_m[meth], dtype=float)
        met = compute_reconstruction_metrics(yt, yp)
        rows.append(
            {
                "family": "demographic",
                "series": "Contexte_Demographique (4 territoires multi-RGPH)",
                "indicator": "Population_Totale",
                "experiment_type": "census_loo",
                "scenario": "Leave-One-Interior-Census-Out (10 RGPH)",
                "gap_length": 120,
                "method": meth,
                **met,
            }
        )
        residuals_out[("demographic", meth, 120)] = np.asarray(rel_by_m[meth], dtype=float)

    return rows, residuals_out


def run_all_validation_experiments(
    df: pd.DataFrame,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Exécute l'ensemble du banc de validation empirique sur les 5 familles officielles.
    Retourne `results_df` (DataFrame complet) et `empirical_residuals` (pour la Phase 6).
    """
    all_rows: list[dict[str, Any]] = []
    all_residuals: dict[tuple[str, str, int], np.ndarray] = {}

    def _merge_res(res_dict: dict[tuple[str, str, int], np.ndarray]) -> None:
        for k, v in res_dict.items():
            if k in all_residuals:
                all_residuals[k] = np.concatenate([all_residuals[k], v])
            else:
                all_residuals[k] = v

    # ------------------------------------------------------------------
    # 1. DEMANDE TC — Bus_Casa (Reelle_Officielle, 2006–2007 & 2010–2013)
    # ------------------------------------------------------------------
    bus = df[(df["Segment"] == "Bus_Casa") & (df["Statut_Donnee"] == "Reelle_Officielle")].sort_values("Date")
    bus_10_13 = bus[bus["Annee"].between(2010, 2013)].reset_index(drop=True)
    bus_06_07 = bus[bus["Annee"].between(2006, 2007)].reset_index(drop=True)

    if len(bus_10_13) == 48:
        r_gap, res_gap = _run_gap_benchmark_on_series(
            family="passenger_demand",
            series_label="Bus_Casa Officiel (2010–2013, n=48)",
            column="Voyageurs_Mois",
            years=bus_10_13["Annee"].to_numpy(dtype=int),
            months=bus_10_13["Mois"].to_numpy(dtype=int),
            y_true=bus_10_13["Voyageurs_Mois"].to_numpy(dtype=float),
            scenarios=["isolated_random", "block_3", "block_6", "block_12"],
            integer_valued=True,
            seed=seed,
        )
        all_rows.extend(r_gap)
        _merge_res(res_gap)

        # Profil saisonnier STRICTEMENT HORS ÉCHANTILLON (appris sur 2006–2007 pour désagréger 2010–2013)
        f_06_07 = estimate_empirical_seasonal_factors(
            bus_06_07["Voyageurs_Mois"].to_numpy(dtype=float),
            bus_06_07["Mois"].to_numpy(dtype=int),
        )
        r_dis, res_dis = _run_disaggregation_benchmark_on_series(
            family="passenger_demand",
            series_label="Bus_Casa Officiel (2010–2013, profil OOS 2006–2007)",
            column="Voyageurs_Mois",
            years=bus_10_13["Annee"].to_numpy(dtype=int),
            months=bus_10_13["Mois"].to_numpy(dtype=int),
            y_true=bus_10_13["Voyageurs_Mois"].to_numpy(dtype=float),
            oos_seasonal_factors=f_06_07,
            constraint_type="sum",
            integer_valued=True,
        )
        all_rows.extend(r_dis)
        _merge_res(res_dis)

    # ------------------------------------------------------------------
    # 2. TRAFIC ROUTIER — Postes Permanents (Calculee_Donnees_Reelles, 2021–2022)
    # ------------------------------------------------------------------
    trp = df[
        (df["Segment"] == "Trafic_Routier_Postes_Permanents")
        & (df["Statut_Donnee"] == "Calculee_Donnees_Reelles")
    ].sort_values("Date")
    trp_21_22 = trp[trp["Annee"].between(2021, 2022)].reset_index(drop=True)
    trp_other = trp[~trp["Annee"].between(2021, 2022)].reset_index(drop=True)

    if len(trp_21_22) == 24:
        r_gap, res_gap = _run_gap_benchmark_on_series(
            family="road_traffic",
            series_label="Postes Permanents Officiel (2021–2022, n=24)",
            column="Usagers_ou_Vehicules_Jour_Estime",
            years=trp_21_22["Annee"].to_numpy(dtype=int),
            months=trp_21_22["Mois"].to_numpy(dtype=int),
            y_true=trp_21_22["Usagers_ou_Vehicules_Jour_Estime"].to_numpy(dtype=float),
            scenarios=["isolated_random", "block_3", "block_6"],
            integer_valued=False,
            seed=seed + 1,
        )
        all_rows.extend(r_gap)
        _merge_res(res_gap)

        # Profil saisonnier OOS à partir des 18 autres mois réels (2018–2020, 2024)
        f_trp_oos = estimate_empirical_seasonal_factors(
            trp_other["Usagers_ou_Vehicules_Jour_Estime"].to_numpy(dtype=float),
            trp_other["Mois"].to_numpy(dtype=int),
        )
        r_dis, res_dis = _run_disaggregation_benchmark_on_series(
            family="road_traffic",
            series_label="Postes Permanents Officiel (2021–2022, TMJA pondéré jours)",
            column="Usagers_ou_Vehicules_Jour_Estime",
            years=trp_21_22["Annee"].to_numpy(dtype=int),
            months=trp_21_22["Mois"].to_numpy(dtype=int),
            y_true=trp_21_22["Usagers_ou_Vehicules_Jour_Estime"].to_numpy(dtype=float),
            oos_seasonal_factors=f_trp_oos,
            constraint_type="calendar_weighted_mean",
            integer_valued=False,
        )
        all_rows.extend(r_dis)
        _merge_res(res_dis)

    # ------------------------------------------------------------------
    # 3. SÉCURITÉ ROUTIÈRE — Grand Casablanca (Reelle_Officielle, 2007 & 2012–2013)
    # ------------------------------------------------------------------
    sr = df[(df["Segment"] == "Securite_Routiere") & (df["Statut_Donnee"] == "Reelle_Officielle")].sort_values("Date")
    sr_12_13 = sr[sr["Annee"].between(2012, 2013)].reset_index(drop=True)
    sr_07 = sr[sr["Annee"] == 2007].reset_index(drop=True)

    for sr_col in ("Nombre_Accidents", "Nombre_Deces"):
        if len(sr_12_13) == 24 and sr_12_13[sr_col].notna().all():
            r_gap, res_gap = _run_gap_benchmark_on_series(
                family="road_safety",
                series_label=f"Sécurité Routière Grand Casa (2012–2013, {sr_col})",
                column=sr_col,
                years=sr_12_13["Annee"].to_numpy(dtype=int),
                months=sr_12_13["Mois"].to_numpy(dtype=int),
                y_true=sr_12_13[sr_col].to_numpy(dtype=float),
                scenarios=["isolated_random", "block_3", "block_6"],
                integer_valued=True,
                seed=seed + 2,
            )
            all_rows.extend(r_gap)
            _merge_res(res_gap)

            # Profil saisonnier OOS issu de l'année officielle 2007
            f_sr_07 = sr_07[sr_col].to_numpy(dtype=float) / max(1e-9, float(sr_07[sr_col].mean()))
            if len(f_sr_07) != 12:
                f_sr_07 = np.ones(12, dtype=float)
            r_dis, res_dis = _run_disaggregation_benchmark_on_series(
                family="road_safety",
                series_label=f"Sécurité Routière Grand Casa (2012–2013, profil OOS 2007, {sr_col})",
                column=sr_col,
                years=sr_12_13["Annee"].to_numpy(dtype=int),
                months=sr_12_13["Mois"].to_numpy(dtype=int),
                y_true=sr_12_13[sr_col].to_numpy(dtype=float),
                oos_seasonal_factors=f_sr_07,
                constraint_type="sum",
                integer_valued=True,
            )
            all_rows.extend(r_dis)
            _merge_res(res_dis)

    # ------------------------------------------------------------------
    # 4. INDICES ÉCONOMIQUES — IPC Transport Casablanca (Reelle_Officielle, n=116)
    # ------------------------------------------------------------------
    ipc = df[
        (df["Segment"] == "Contexte_Economique_IPC")
        & (df["Zone"] == "Casablanca")
        & (df["Statut_Donnee"] == "Reelle_Officielle")
    ].sort_values("Date").reset_index(drop=True)

    if len(ipc) >= 108:
        r_gap, res_gap = _run_gap_benchmark_on_series(
            family="economic",
            series_label="IPC Transport Casablanca (2017–2026, n=116)",
            column="IPC_Transport_Base2017",
            years=ipc["Annee"].to_numpy(dtype=int),
            months=ipc["Mois"].to_numpy(dtype=int),
            y_true=ipc["IPC_Transport_Base2017"].to_numpy(dtype=float),
            scenarios=["isolated_random", "block_3", "block_6", "block_12", "block_24"],
            integer_valued=False,
            seed=seed + 3,
        )
        all_rows.extend(r_gap)
        _merge_res(res_gap)

        ipc_full_yrs = ipc[ipc["Annee"].between(2017, 2025)].reset_index(drop=True)
        # Auxiliaire documenté : IPC Carburants officiel (composante majeure de l'IPC Transport)
        aux_fuel = ipc_full_yrs["IPC_Carburants_Base2017"].to_numpy(dtype=float)
        r_dis, res_dis = _run_disaggregation_benchmark_on_series(
            family="economic",
            series_label="IPC Transport Casablanca (2017–2025, 9 ans, aux=IPC Carburants)",
            column="IPC_Transport_Base2017",
            years=ipc_full_yrs["Annee"].to_numpy(dtype=int),
            months=ipc_full_yrs["Mois"].to_numpy(dtype=int),
            y_true=ipc_full_yrs["IPC_Transport_Base2017"].to_numpy(dtype=float),
            oos_seasonal_factors=np.ones(12, dtype=float),
            constraint_type="mean",
            integer_valued=False,
            aux_X=aux_fuel,
        )
        all_rows.extend(r_dis)
        _merge_res(res_dis)

    # ------------------------------------------------------------------
    # 5. DÉMOGRAPHIE — Leave-One-Interior-Census-Out (10 points RGPH)
    # ------------------------------------------------------------------
    r_demo, res_demo = _run_demographic_census_loo(df)
    all_rows.extend(r_demo)
    _merge_res(res_demo)

    results_df = pd.DataFrame(all_rows)
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "seed": seed,
        "results_df": results_df,
        "empirical_residuals": all_residuals,
    }


def write_validation_report(
    validation_out: dict[str, Any],
    report_path: str | Path = "reports/RECONSTRUCTION_VALIDATION.md",
    csv_path: str | Path = "data/reconstruction/reconstruction_validation_results.csv",
) -> tuple[Path, Path]:
    """Sauvegarde les résultats chiffrés en CSV et génère `reports/RECONSTRUCTION_VALIDATION.md`."""
    res_df: pd.DataFrame = validation_out["results_df"]
    c_path = Path(csv_path)
    c_path.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(c_path, index=False, encoding="utf-8")

    r_path = Path(report_path)
    r_path.parent.mkdir(parents=True, exist_ok=True)

    def _df_to_md(sub: pd.DataFrame, cols: list[str]) -> str:
        if sub.empty:
            return "_Aucun résultat._\n"
        lines = [
            "| " + " | ".join(cols) + " |",
            "| " + " | ".join("---" for _ in cols) + " |",
        ]
        for _, row in sub.iterrows():
            vals = []
            for c in cols:
                v = row.get(c)
                if pd.isna(v):
                    vals.append("—")
                elif isinstance(v, float):
                    vals.append(f"{v:,.3f}".replace(",", " "))
                else:
                    vals.append(str(v))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines) + "\n"

    cols_gap = ["series", "scenario", "method", "n_eval", "mae", "rmse", "smape_pct", "nrmse_pct", "mbe"]
    cols_dis = [
        "series",
        "method",
        "n_eval",
        "mae",
        "rmse",
        "smape_pct",
        "annual_reconcil_err_pct",
        "growth_distortion_pp",
        "seasonal_distortion_pp",
        "jan_step_ratio",
    ]

    dis_df = res_df[res_df["experiment_type"] == "annual_disaggregation"]
    gap_df = res_df[res_df["experiment_type"] == "gap_masking"]
    demo_df = res_df[res_df["experiment_type"] == "census_loo"]

    md = f"""# Validation Empirique des Méthodes de Reconstruction Historique

> **Généré automatiquement** le {validation_out['generated_at']} · Graine reproductible `seed={validation_out['seed']}`  
> **Table brute** : `data/reconstruction/reconstruction_validation_results.csv` ({len(res_df)} expériences évaluées)

---

## 1. Protocole scientifique de validation

Toutes les expériences ci-dessous reposent **exclusivement sur les observations officielles vérifiées** (`Reelle_Officielle` et `Calculee_Donnees_Reelles`) du jeu de données `mobilite_casa_settat_final.csv` :

1. **Reconstruction rétrospective de lacunes** : masquage contrôlé de lacunes intérieures (isolées 1 mois, consécutives 3m, 6m, 12m, 24m) où les observations avant et après la lacune sont légitimement disponibles. Ce protocole est strictement distingué de la prévision temps réel (où aucune information future n'est autorisée).
2. **Désagrégation temporelle annuelle → mensuelle** : agrégation des mois officiels en bilans annuels, masquage complet des mois réels, puis reconstruction avec profils saisonniers **appris strictement hors échantillon** (sur d'autres années officielles).
3. **Validation croisée intercensitaire (RGPH)** : masquage successif des **10 points de recensement intérieurs** des 4 territoires multi-RGPH (`Grand Casablanca`, `Médiouna`, `Nouaceur`, `Mohammadia`).

---

## 2. Résultats — Désagrégation temporelle annuelle → mensuelle (Phase 4.3)

{_df_to_md(dis_df, cols_dis)}

---

## 3. Résultats — Masquage de lacunes intérieures (Phase 4.1)

{_df_to_md(gap_df, cols_gap)}

---

## 4. Résultats — Validation croisée démographique RGPH (Leave-One-Interior-Census-Out)

{_df_to_md(demo_df, cols_gap)}

---

## 5. Analyse de transférabilité et limites (Phase 4.5)

| Famille d'indicateurs | Banc officiel direct disponible | Statut de transférabilité | Limite méthodologique |
| --- | --- | --- | --- |
| **Demande TC (`Voyageurs_Mois`)** | `Bus_Casa` (72 mois officiels, 6 ans) | **Validation directe** sur Bus ; **transférée même domaine** sur Tramway/ONCF/TCSP | Le Tramway et le TNR n'ont pas de série mensuelle officielle pluriannuelle directe ; leurs chocs d'extension (T2, T3/T4) diffèrent du bus historique. |
| **Trafic routier (`Usagers_ou_Vehicules_Jour_Estime`)** | `Postes Permanents` (42 mois réels) | **Validation directe** sur Postes Permanents ; **transférée** sur A3–A31 et ADM | L'effectif continu de référence est limité à 24 mois consécutifs (2021–2022) + 10 mois (2024). |
| **Sécurité routière (`Nombre_Accidents`, `Nombre_Deces`, blessés)** | `Grand Casablanca` (36 mois officiels : 2007, 2012–2013) | **Validation directe** sur Accidents et Décès ; **transférée** sur Blessés graves/légers | Seules 3 années mensuelles officielles existent (rupture 2008–2011 et changement de nomenclature 2016–2020). |
| **Démographie (`Population_Totale`)** | 30 points RGPH (10 holdouts intérieurs) | **Validation directe** sur 4 territoires multi-RGPH ; **limitée** sur 5 provinces à 2 points (2014–2024) | Entre 2 points uniques (2014–2024), toute courbe lisse dépend d'une hypothèse de régime de croissance (linéaire vs géométrique). |
| **Indices économiques (`IPC_Transport`, `IPC_Carburants`)** | 232 mois officiels (Casablanca & Settat) | **100 % officiel (non modifié)** — non transférable à la demande de mobilité | Une méthode performante sur l'IPC ne garantit pas sa validité sur la fréquentation TC ou les accidents. |
| **Immatriculations (`Immatriculations_Nouvelles`)** | Aucun mois officiel direct dans le CSV | **Transférée / faiblement validée** (bilan annuel NARSA contraint) | Aucune validation mensuelle directe disponible : seules les contraintes annuelles et la continuité interannuelle (Denton-Cholette) sont garanties. |
| **Tarifs, infrastructures, opérationnels (`Tarif_Moyen_MAD`, `Temps_Trajet`, `Frequence`, `Recettes`, `Parc_Auto`, `PIB_Regional_MDH`)** | Paliers discrets / constants | **Non validé — conservé à l'identique** | Aucune variabilité mensuelle artificielle n'est fabriquée. |

---

## 6. Limites explicites des lacunes longues et des ancres RGPH

Le banc empirique masque des lacunes intérieures jusqu'à **24 mois**. Il ne valide donc pas directement les lacunes de production plus longues :

| Série | Lacune de production | Horizon du banc de référence | Statut |
| --- | ---: | ---: | --- |
| Bus_Casa, Grand Casablanca (2014–2018) | 60 mois | 12 mois | Validation extrapolée, non validation directe sur 60 mois. |
| Sécurité routière, Grand Casablanca (2008–2011) | 48 mois | 6 mois | Validation extrapolée, non validation directe sur 48 mois. |

Les intervalles issus de la variance a posteriori de Kalman sur ces longues lacunes ne démontrent pas une couverture empirique sur 48 ou 60 mois.

Les neuf ancres provinciales HCP contrôlées au mois du recensement totalisent **6 861 739** habitants en 2014-09 et **7 688 967** en 2024-09. Le tableau national détaillé RGPH 2024 concorde avec le CSV ; une page régionale HCP affiche séparément **7 866 967**, écart de 178 000 documenté en attente de clarification. Le fichier de métadonnées doit être régénéré après cette mise à jour du pipeline.

"""
    r_path.write_text(md, encoding="utf-8")
    return r_path, c_path
