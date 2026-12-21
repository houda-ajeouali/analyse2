"""
Métriques d'évaluation et sélection scientifique de modèles de prévision.

Calcule : MAE, RMSE, MAPE (uniquement si valide), sMAPE, MASE, R² (complémentaire)
et couverture empirique des intervalles de prévision à 80 % et 95 % (PICP).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import jarque_bera
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

from src.forecasting.uncertainty import compute_interval_coverage

SIMPLE_BASELINES = {"naive", "seasonal_naive", "moving_average", "exponential_smoothing"}


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    season: int = 12,
    lower_80: np.ndarray | None = None,
    upper_80: np.ndarray | None = None,
    lower_95: np.ndarray | None = None,
    upper_95: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Calcule l'ensemble des métriques standard de prévision hors échantillon."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    ytr = np.asarray(y_train, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[mask]
    yp = yp[mask]

    if len(yt) == 0:
        return {
            "mae": None,
            "rmse": None,
            "mape": None,
            "smape": None,
            "mase": None,
            "r2": None,
            "picp_80": None,
            "picp_95": None,
        }

    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    # MAPE uniquement si toutes les valeurs réelles sont strictement non nulles
    if np.all(np.abs(yt) > 1e-6):
        mape = float(np.mean(np.abs(err / yt)) * 100.0)
    else:
        mape = None

    denom_smape = np.abs(yt) + np.abs(yp)
    valid_s = denom_smape > 1e-9
    smape = float(np.mean(2.0 * np.abs(err[valid_s]) / denom_smape[valid_s]) * 100.0) if np.any(valid_s) else None

    # MASE : ratio MAE / MAE naïve en échantillon (lag saisonnier si n_train > season, sinon lag 1)
    m = season if len(ytr) > season + 2 else 1
    if len(ytr) > m:
        naive_scale = float(np.mean(np.abs(ytr[m:] - ytr[:-m])))
        mase = float(mae / naive_scale) if naive_scale > 1e-9 else None
    else:
        mase = None

    # R² complémentaire (uniquement si variance réelle > 0 et n >= 2)
    if len(yt) >= 2 and not np.isclose(np.std(yt), 0.0):
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else None
    else:
        r2 = None

    picp_80 = compute_interval_coverage(yt, lower_80[mask], upper_80[mask]) if (lower_80 is not None and upper_80 is not None) else None
    picp_95 = compute_interval_coverage(yt, lower_95[mask], upper_95[mask]) if (lower_95 is not None and upper_95 is not None) else None

    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "mape": round(mape, 2) if mape is not None else None,
        "smape": round(smape, 2) if smape is not None else None,
        "mase": round(mase, 3) if mase is not None else None,
        "r2": round(r2, 3) if r2 is not None else None,
        "picp_80": picp_80,
        "picp_95": picp_95,
    }


def select_best_model(
    comparison_df: pd.DataFrame,
    reconstructed_pct: float = 0.0,
) -> tuple[str, str]:
    """
    Sélectionne le modèle exclusivement sur la métrique de Validation, sans utiliser
    les scores de Test ni les scores de backtesting. La parcimonie favorise une baseline
    lorsque son score de Validation est proche de celui du meilleur modèle complexe.
    """
    if comparison_df is None or comparison_df.empty:
        return "naive", "Aucun modèle évalué ; repli sur la référence naïve."

    work = comparison_df.copy()
    score_col = "Val MASE" if work["Val MASE"].notna().any() else "Val sMAPE (%)"
    work = work.dropna(subset=[score_col]).copy()
    if work.empty:
        first_key = str(comparison_df["model_key"].iloc[0])
        return first_key, "Scores de validation indisponibles ; premier modèle éligible retenu."

    # Sélection du modèle fondée uniquement sur Validation.
    # Le backtesting imbriqué reste un diagnostic de stabilité ; il n'entre pas dans la sélection.
    work["_selection_score"] = pd.to_numeric(work[score_col], errors="coerce").astype(float)

    work = work.sort_values("_selection_score", ascending=True).reset_index(drop=True)

    top_row = work.iloc[0]
    best_key = str(top_row["model_key"])
    best_score = float(top_row["_selection_score"])

    # Règle de parcimonie pré-test : marge de tolérance sur la métrique Validation uniquement.
    high_recon = reconstructed_pct >= 50.0
    parsimony_factor = 1.15 if high_recon else 1.02

    if best_key not in SIMPLE_BASELINES:
        simple_rows = work[work["model_key"].isin(SIMPLE_BASELINES)]
        if not simple_rows.empty:
            best_simple = simple_rows.iloc[0]
            simple_score = float(best_simple["_selection_score"])
            if simple_score <= best_score * parsimony_factor:
                best_key = str(best_simple["model_key"])
                reason_ctx = (
                    f"série à {reconstructed_pct:.1f} % reconstruite (marge parcimonie 15 %)"
                    if high_recon
                    else "écart < 2 % en validation"
                )
                rationale = (
                    f"« {best_simple['Modèle']} » retenu par principe de parcimonie ({reason_ctx}) : "
                    f"baseline robuste ({score_col} = {best_simple[score_col]:.3f}) préférée au modèle complexe "
                    f"« {top_row['Modèle']} » ({score_col} = {top_row[score_col]:.3f}) afin d'éviter le sur-ajustement "
                    "sur données reconstruites ou ruptures structurelles. Le jeu de test final est resté strictement intact."
                )
                return best_key, rationale

    beats_naive = ""
    if "Val MASE" in top_row and pd.notna(top_row["Val MASE"]):
        val_mase = float(top_row["Val MASE"])
        beats_naive = (
            f" (MASE validation = {val_mase:.3f} < 1,0 : erreur inférieure à l'échelle naïve d'entraînement)"
            if val_mase < 1.0
            else f" (MASE validation = {val_mase:.3f} ≥ 1,0 : ne bat pas l'échelle naïve d'entraînement)"
        )
    rationale = (
        f"« {top_row['Modèle']} » sélectionné automatiquement sur la validation chronologique "
        f"({score_col} = {top_row[score_col]:.3f}){beats_naive}. "
        "Le jeu de test final est resté strictement intact jusqu'à l'évaluation finale."
    )
    return best_key, rationale



def compute_residual_diagnostics(residuals: np.ndarray | pd.Series) -> dict[str, Any]:
    """
    Diagnostics descriptifs des résidus hors échantillon :
    Ljung–Box (autocorrélation), ARCH LM (hétéroscédasticité conditionnelle)
    et Jarque–Bera (normalité). Ne constituent pas des preuves d'hypothèses.
    """
    arr = np.asarray(residuals, dtype=float)
    if arr.ndim != 1:
        raise ValueError("residuals doit être un vecteur 1D.")
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    result: dict[str, Any] = {
        "n": n,
        "mean_bias": None,
        "std": None,
        "ljung_box_lag": None,
        "ljung_box_pvalue": None,
        "arch_lag": None,
        "arch_pvalue": None,
        "jarque_bera_pvalue": None,
        "status": "Effectif insuffisant pour les diagnostics résiduels (n < 12).",
    }
    if n < 12 or np.isclose(np.std(arr), 0.0):
        return result

    result["mean_bias"] = float(np.mean(arr))
    result["std"] = float(np.std(arr, ddof=1))
    lb_lag = min(10, max(1, n // 5), n - 1)
    arch_lag = min(5, max(1, n // 5), n // 4)
    try:
        lb = acorr_ljungbox(arr, lags=[lb_lag], return_df=True)
        result["ljung_box_lag"] = int(lb_lag)
        result["ljung_box_pvalue"] = float(lb["lb_pvalue"].iloc[-1])
    except Exception:
        pass
    try:
        if n > arch_lag + 5:
            arch = het_arch(arr, nlags=arch_lag)
            result["arch_lag"] = int(arch_lag)
            result["arch_pvalue"] = float(arch[1])
    except Exception:
        pass
    try:
        jb = jarque_bera(arr)
        result["jarque_bera_pvalue"] = float(jb.pvalue)
    except Exception:
        pass

    available = [
        result[k] for k in ("ljung_box_pvalue", "arch_pvalue", "jarque_bera_pvalue")
        if result[k] is not None and np.isfinite(result[k])
    ]
    result["status"] = (
        "Diagnostics calculés à titre descriptif ; p-values sensibles au faible effectif et à la dépendance des folds."
        if available else "Diagnostics non calculables sur cet échantillon."
    )
    return result
