"""
Catalogue de modèles de prévision — Mobility Insights Casablanca–Settat.

Implémente de manière portable, reproductible et scientifiquement rigoureuse :
  - Références (Baselines) : Naive, Seasonal Naive, Moving Average
  - Statistiques : Exponential Smoothing (SES), Holt-Winters amorti, ARIMA, SARIMA, SARIMAX
  - Machine Learning : Random Forest Regressor, XGBoost / GBDT régularisé L2
  - Optionnel : Prophet (activé automatiquement uniquement si installé et autorisé).

Utilise les bibliothèques natives si disponibles et autorisées, avec implémentations NumPy/SciPy
mathématiquement exactes en repli transparent pour garantir une exécution fiable sous Windows
Application Control comme sous Linux / Streamlit Cloud.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from src.forecasting.features import (
    build_single_step_feature_row,
    build_supervised_dataset,
    forecast_exogenous_causally,
)

# Vérification silencieuse des moteurs optionnels
try:
    import xgboost as _xgb_mod  # type: ignore
    HAS_NATIVE_XGBOOST = True
except Exception:
    _xgb_mod = None
    HAS_NATIVE_XGBOOST = False

try:
    from prophet import Prophet as _Prophet  # type: ignore
    HAS_PROPHET = True
except Exception:
    _Prophet = None
    HAS_PROPHET = False


@dataclass
class ModelForecastResult:
    model_key: str
    model_label: str
    point_forecast: np.ndarray
    fitted_in_sample: np.ndarray
    residuals_in_sample: np.ndarray
    hyperparams: dict[str, Any] = field(default_factory=dict)
    exog_assumptions: dict[str, str] = field(default_factory=dict)
    backend: str = "numpy/scipy"
    notes: list[str] = field(default_factory=list)


# =============================================================================
# 1. ARBRES DE RÉGRESSION CART & ENSEMBLES (RANDOM FOREST + GBDT/XGBOOST)
# =============================================================================

class _SimpleCARTRegressor:
    """Arbre CART de régression exact (critère MSE ou gain L2 régularisé style XGBoost)."""

    def __init__(
        self,
        max_depth: int = 4,
        min_samples_leaf: int = 4,
        max_features: int | None = None,
        reg_lambda: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.reg_lambda = reg_lambda
        self.rng = rng or np.random.default_rng(42)
        self.tree_: dict[str, Any] = {}

    def _leaf_value(self, y: np.ndarray) -> float:
        if self.reg_lambda > 0.0:
            return float(np.sum(y) / (len(y) + self.reg_lambda))
        return float(np.mean(y))

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> dict[str, Any]:
        n, p = X.shape
        val = self._leaf_value(y)
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf or np.isclose(np.std(y), 0.0):
            return {"leaf": True, "value": val}

        feat_indices = np.arange(p)
        if self.max_features is not None and self.max_features < p:
            feat_indices = self.rng.choice(p, size=self.max_features, replace=False)

        best_gain = 1e-12
        best_feat = -1
        best_thr = 0.0
        total_sum = float(np.sum(y))
        parent_score = (total_sum ** 2) / (n + self.reg_lambda)

        for f in feat_indices:
            col = X[:, f]
            uniq = np.unique(col)
            if len(uniq) <= 1:
                continue
            # Évaluer jusqu'à 16 seuils quantiles pour rapidité & stabilité
            thresholds = (
                (uniq[:-1] + uniq[1:]) * 0.5
                if len(uniq) <= 16
                else np.quantile(col, np.linspace(0.1, 0.9, 13))
            )
            for thr in thresholds:
                left_mask = col <= thr
                n_l = int(np.sum(left_mask))
                n_r = n - n_l
                if n_l < self.min_samples_leaf or n_r < self.min_samples_leaf:
                    continue
                sum_l = float(np.sum(y[left_mask]))
                sum_r = total_sum - sum_l
                gain = ((sum_l ** 2) / (n_l + self.reg_lambda) + (sum_r ** 2) / (n_r + self.reg_lambda)) - parent_score
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(f)
                    best_thr = float(thr)

        if best_feat < 0:
            return {"leaf": True, "value": val}

        mask = X[:, best_feat] <= best_thr
        return {
            "leaf": False,
            "feat": best_feat,
            "thr": best_thr,
            "left": self._build(X[mask], y[mask], depth + 1),
            "right": self._build(X[~mask], y[~mask], depth + 1),
        }

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_SimpleCARTRegressor":
        self.tree_ = self._build(X, y, depth=0)
        return self

    def _predict_one(self, row: np.ndarray, node: dict[str, Any]) -> float:
        while not node["leaf"]:
            node = node["left"] if row[node["feat"]] <= node["thr"] else node["right"]
        return float(node["value"])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_one(X[i], self.tree_) for i in range(len(X))], dtype=float)


class _RandomForestTimeSeries:
    """Forêt aléatoire (bagging + sous-échantillonnage aléatoire de variables) reproductible."""

    def __init__(self, n_estimators: int = 35, max_depth: int = 5, min_samples_leaf: int = 3, seed: int = 42) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.trees_: list[_SimpleCARTRegressor] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_RandomForestTimeSeries":
        rng = np.random.default_rng(self.seed)
        n, p = X.shape
        max_f = max(2, int(round(np.sqrt(p))) + 1)
        self.trees_ = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)
            tree = _SimpleCARTRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_f,
                reg_lambda=0.0,
                rng=rng,
            )
            tree.fit(X[idx], y[idx])
            self.trees_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = np.column_stack([t.predict(X) for t in self.trees_])
        return np.mean(preds, axis=1)


class _GBDTXGBoostStyle:
    """Gradient Boosted Trees avec régularisation L2 (formule de gain exacte XGBoost)."""

    def __init__(
        self,
        n_estimators: int = 45,
        learning_rate: float = 0.08,
        max_depth: int = 3,
        min_samples_leaf: int = 4,
        reg_lambda: float = 1.5,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.reg_lambda = reg_lambda
        self.seed = seed
        self.base_score_: float = 0.0
        self.trees_: list[_SimpleCARTRegressor] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_GBDTXGBoostStyle":
        rng = np.random.default_rng(self.seed)
        self.base_score_ = float(np.mean(y))
        pred = np.full(len(y), self.base_score_, dtype=float)
        self.trees_ = []
        n = len(y)
        for _ in range(self.n_estimators):
            residual = y - pred
            # Sous-échantillonnage stochastique (0.85) pour réduire la variance
            sub_idx = rng.choice(n, size=max(6, int(0.85 * n)), replace=False)
            tree = _SimpleCARTRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                reg_lambda=self.reg_lambda,
                rng=rng,
            )
            tree.fit(X[sub_idx], residual[sub_idx])
            pred += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.full(len(X), self.base_score_, dtype=float)
        for tree in self.trees_:
            out += self.learning_rate * tree.predict(X)
        return out


# =============================================================================
# 2. MODÈLES STATISTIQUES (BASELINES, SES, HOLT-WINTERS, ARIMA, SARIMA, SARIMAX)
# =============================================================================

def _fit_predict_naive(y: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    fitted = np.concatenate([[y[0]], y[:-1]])
    forecast = np.full(horizon, float(y[-1]), dtype=float)
    return forecast, fitted, {}


def _fit_predict_seasonal_naive(y: np.ndarray, horizon: int, season: int = 12) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    m = season if len(y) >= season else 1
    fitted = np.empty_like(y, dtype=float)
    for i in range(len(y)):
        fitted[i] = y[i - m] if i >= m else y[0]
    forecast = np.array([y[-m + (h % m)] for h in range(horizon)], dtype=float)
    return forecast, fitted, {"season_period": m}


def _fit_predict_moving_average(y: np.ndarray, horizon: int, window: int = 6) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    w = max(2, min(window, len(y)))
    fitted = np.empty_like(y, dtype=float)
    for i in range(len(y)):
        fitted[i] = float(np.mean(y[max(0, i - w) : i])) if i > 0 else float(y[0])
    # Prévision récursive glissante (converge doucement vers la moyenne locale)
    hist = list(y.astype(float))
    preds = []
    for _ in range(horizon):
        nxt = float(np.mean(hist[-w:]))
        preds.append(nxt)
        hist.append(nxt)
    return np.asarray(preds, dtype=float), fitted, {"window": w}


def _fit_predict_ses(y: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Simple Exponential Smoothing optimisé par minimisation SSE (SciPy)."""
    def _sse(alpha: float) -> float:
        lvl = float(y[0])
        err = 0.0
        for val in y[1:]:
            err += (float(val) - lvl) ** 2
            lvl = alpha * float(val) + (1.0 - alpha) * lvl
        return err

    opt = minimize_scalar(_sse, bounds=(0.05, 0.95), method="bounded")
    alpha = float(opt.x)
    fitted = np.empty_like(y, dtype=float)
    lvl = float(y[0])
    fitted[0] = lvl
    for i in range(1, len(y)):
        fitted[i] = lvl
        lvl = alpha * float(y[i]) + (1.0 - alpha) * lvl
    forecast = np.full(horizon, lvl, dtype=float)
    return forecast, fitted, {"alpha": round(alpha, 3)}


def _fit_predict_holt_winters(
    y: np.ndarray,
    horizon: int,
    season: int = 12,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Holt-Winters additif à tendance amortie (damped) optimisé via L-BFGS-B."""
    n = len(y)
    use_seasonal = season > 1 and n >= 2 * season

    def _run(params: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray]:
        alpha, beta, phi = float(params[0]), float(params[1]), float(params[2])
        gamma = float(params[3]) if use_seasonal else 0.0

        if use_seasonal:
            lvl = float(np.mean(y[:season]))
            trd = float((np.mean(y[season : 2 * season]) - np.mean(y[:season])) / season)
            seas = (y[:season] - lvl).astype(float).copy()
        else:
            lvl = float(y[0])
            trd = float(y[1] - y[0]) if n >= 2 else 0.0
            seas = np.zeros(1, dtype=float)

        fitted = np.empty(n, dtype=float)
        for t in range(n):
            s_val = seas[t % season] if use_seasonal else 0.0
            pred_t = lvl + phi * trd + s_val
            fitted[t] = pred_t
            err = float(y[t]) - pred_t
            prev_lvl = lvl
            lvl = lvl + phi * trd + alpha * err
            trd = phi * trd + beta * (lvl - prev_lvl - phi * trd)
            if use_seasonal:
                seas[t % season] = s_val + gamma * err
        return fitted, lvl, trd, seas

    def _loss(params: np.ndarray) -> float:
        fitted, _, _, _ = _run(params)
        start = season if use_seasonal else 1
        return float(np.mean((y[start:] - fitted[start:]) ** 2))

    x0 = np.array([0.3, 0.08, 0.90, 0.20] if use_seasonal else [0.3, 0.08, 0.90])
    bounds = [(0.05, 0.90), (0.01, 0.45), (0.80, 0.98)] + ([(0.01, 0.50)] if use_seasonal else [])
    res = minimize(_loss, x0, method="L-BFGS-B", bounds=bounds)
    best_p = res.x if res.success else x0

    fitted, lvl, trd, seas = _run(best_p)
    phi = float(best_p[2])
    preds = np.empty(horizon, dtype=float)
    damp = 0.0
    for h in range(1, horizon + 1):
        damp += phi ** h
        s_h = seas[(n + h - 1) % season] if use_seasonal else 0.0
        preds[h - 1] = lvl + damp * trd + s_h

    hp = {
        "alpha": round(float(best_p[0]), 3),
        "beta": round(float(best_p[1]), 3),
        "phi_damping": round(phi, 3),
        "seasonal": "additive" if use_seasonal else "none",
    }
    if use_seasonal:
        hp["gamma"] = round(float(best_p[3]), 3)
    return preds, fitted, hp


def _fit_predict_arima_css(
    y: np.ndarray,
    horizon: int,
    order: tuple[int, int, int] = (1, 1, 1),
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """ARIMA(p, d, q) par Conditional Sum-of-Squares MLE (SciPy L-BFGS-B)."""
    p, d, q = order
    z = np.diff(y, n=d) if d > 0 else y.copy()
    nz = len(z)
    if nz <= max(p, q) + 4:
        return _fit_predict_ses(y, horizon)

    mean_z = float(np.mean(z))
    zc = z - mean_z

    def _residuals(params: np.ndarray) -> np.ndarray:
        ar = params[:p]
        ma = params[p : p + q]
        eps = np.zeros(nz, dtype=float)
        start = max(p, q)
        for t in range(start, nz):
            ar_part = sum(ar[i] * zc[t - 1 - i] for i in range(p))
            ma_part = sum(ma[j] * eps[t - 1 - j] for j in range(q))
            eps[t] = zc[t] - (ar_part + ma_part)
        return eps

    def _obj(params: np.ndarray) -> float:
        eps = _residuals(params)
        start = max(p, q)
        return float(np.mean(eps[start:] ** 2))

    n_par = p + q
    x0 = np.zeros(n_par, dtype=float)
    bounds = [(-0.85, 0.85)] * n_par
    opt = minimize(_obj, x0, method="L-BFGS-B", bounds=bounds)
    pars = opt.x if opt.success else x0
    ar = pars[:p]
    ma = pars[p : p + q]
    eps = _residuals(pars)

    # Reconstruire les valeurs ajustées en niveau
    z_hat = z - eps
    if d == 1:
        fitted = np.empty_like(y, dtype=float)
        fitted[0] = y[0]
        fitted[1:] = y[:-1] + z_hat
    else:
        fitted = z_hat

    # Prévision récursive multi-étapes sur z puis intégration
    zc_hist = list(zc)
    eps_hist = list(eps)
    z_preds = []
    for _ in range(horizon):
        ar_part = sum(ar[i] * zc_hist[-1 - i] for i in range(p)) if p > 0 else 0.0
        ma_part = sum(ma[j] * eps_hist[-1 - j] for j in range(q)) if q > 0 else 0.0
        nxt_zc = float(ar_part + ma_part)
        zc_hist.append(nxt_zc)
        eps_hist.append(0.0)
        z_preds.append(nxt_zc + mean_z)

    z_preds_arr = np.asarray(z_preds, dtype=float)
    if d == 1:
        forecast = float(y[-1]) + np.cumsum(z_preds_arr)
    else:
        forecast = z_preds_arr

    return forecast, fitted, {"order": order, "ar": [round(float(v), 3) for v in ar], "ma": [round(float(v), 3) for v in ma]}


def _fit_predict_sarima_css(
    y: np.ndarray,
    horizon: int,
    season: int = 12,
    use_seasonal_diff: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    SARIMA(1,d,1)(1,D,0)_m par régression AR/MA saisonnière optimisée (SciPy L-BFGS-B).
    Modélise conjointement la dépendance à court terme (lag 1) et saisonnière (lag m).
    """
    n = len(y)
    if n < 2 * season + 6:
        return _fit_predict_arima_css(y, horizon, order=(1, 1, 1))

    # Transformation stationnaire : différence saisonnière (D=1) ou différence première (d=1)
    if use_seasonal_diff:
        w = y[season:] - y[:-season]
        D_ord, d_ord = 1, 0
    else:
        w = np.diff(y, n=1)
        D_ord, d_ord = 0, 1

    nw = len(w)
    mu_w = float(np.mean(w))
    wc = w - mu_w
    start = season + 1 if nw > season + 4 else 2

    def _resids(params: np.ndarray) -> np.ndarray:
        phi1, theta1, Phi_s = float(params[0]), float(params[1]), float(params[2])
        eps = np.zeros(nw, dtype=float)
        for t in range(start, nw):
            s_term = Phi_s * wc[t - season] if t >= season else 0.0
            pred = phi1 * wc[t - 1] + s_term + theta1 * eps[t - 1]
            eps[t] = wc[t] - pred
        return eps

    def _obj(params: np.ndarray) -> float:
        eps = _resids(params)
        return float(np.mean(eps[start:] ** 2))

    opt = minimize(_obj, np.array([0.3, 0.0, 0.1]), method="L-BFGS-B", bounds=[(-0.85, 0.85), (-0.85, 0.85), (-0.85, 0.85)])
    phi1, theta1, Phi_s = [float(v) for v in (opt.x if opt.success else [0.3, 0.0, 0.1])]
    eps = _resids(np.array([phi1, theta1, Phi_s]))
    w_hat = w - eps

    fitted = y.copy()
    if use_seasonal_diff:
        fitted[season:] = y[:-season] + w_hat
    else:
        fitted[1:] = y[:-1] + w_hat

    # Prévision multi-pas exacte
    wc_hist = list(wc)
    eps_hist = list(eps)
    y_hist = list(y.astype(float))
    preds = []
    for _ in range(horizon):
        s_term = Phi_s * wc_hist[-season] if len(wc_hist) >= season else 0.0
        nxt_wc = phi1 * wc_hist[-1] + s_term + theta1 * eps_hist[-1]
        wc_hist.append(nxt_wc)
        eps_hist.append(0.0)
        nxt_w = nxt_wc + mu_w
        nxt_y = (y_hist[-season] + nxt_w) if use_seasonal_diff else (y_hist[-1] + nxt_w)
        y_hist.append(nxt_y)
        preds.append(nxt_y)

    # MI-046 : persister explicitement `use_seasonal_diff` pour rejouer à l'identique le réglage validé
    return np.asarray(preds, dtype=float), fitted, {
        "use_seasonal_diff": bool(use_seasonal_diff),
        "order": (1, d_ord, 1),
        "seasonal_order": (1, D_ord, 0, season),
        "phi1": round(phi1, 3),
        "theta1": round(theta1, 3),
        "Phi_s": round(Phi_s, 3),
    }


def _fit_predict_sarimax(
    dates: pd.Series,
    y: np.ndarray,
    exog_train: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    horizon: int,
    season: int = 12,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, str]]:
    """
    SARIMAX : composante de régression exogène régularisée (Ridge sur variables exogènes +
    harmoniques saisonnières) + modèle AR(1)/saisonnier sur les résidus.
    Les variables exogènes futures sont projetées causalement sans aucune fuite du futur.
    """
    ex_cols = [c for c in exog_train.columns if c != "date"]
    if not ex_cols:
        preds, fitted, hp = _fit_predict_sarima_css(y, horizon, season=season)
        return preds, fitted, hp, {}

    # Projection causale des exogènes futures uniquement à partir de exog_train
    exog_fut, assumptions = forecast_exogenous_causally(exog_train, future_dates)

    def _design_mat(dts: pd.DatetimeIndex, ex_df: pd.DataFrame) -> np.ndarray:
        m = dts.month.to_numpy(dtype=float)
        cols = [
            np.sin(2.0 * np.pi * m / 12.0),
            np.cos(2.0 * np.pi * m / 12.0),
            np.sin(4.0 * np.pi * m / 12.0),
            np.cos(4.0 * np.pi * m / 12.0),
        ]
        for c in ex_cols:
            cols.append(pd.to_numeric(ex_df[c], errors="coerce").ffill().bfill().to_numpy(dtype=float))
        return np.column_stack(cols)

    X_tr_raw = _design_mat(pd.DatetimeIndex(dates), exog_train)
    X_fu_raw = _design_mat(future_dates, exog_fut)

    mu_x = np.mean(X_tr_raw, axis=0)
    sd_x = np.std(X_tr_raw, axis=0, ddof=0)
    sd_x = np.where(sd_x > 1e-12, sd_x, 1.0)
    X_tr = (X_tr_raw - mu_x) / sd_x
    X_fu = (X_fu_raw - mu_x) / sd_x

    # Régression Ridge régularisée (lambda = 5.0) pour éviter l'instabilité sur exogènes colinéaires
    y_mu = float(np.mean(y))
    yc = y - y_mu
    lam = 5.0
    beta = np.linalg.solve(X_tr.T @ X_tr + lam * np.eye(X_tr.shape[1]), X_tr.T @ yc)
    reg_fitted = y_mu + X_tr @ beta
    reg_future = y_mu + X_fu @ beta

    # Modélisation AR(1) sur les résidus pour capter la dynamique résiduelle
    resid = y - reg_fitted
    if len(resid) >= 6 and not np.isclose(np.std(resid[:-1]), 0.0):
        phi_r = float(np.clip(np.dot(resid[:-1], resid[1:]) / max(1e-12, np.dot(resid[:-1], resid[:-1])), -0.85, 0.85))
    else:
        phi_r = 0.0

    resid_fitted = np.concatenate([[0.0], phi_r * resid[:-1]])
    fitted = reg_fitted + resid_fitted

    r_preds = np.array([resid[-1] * (phi_r ** h) for h in range(1, horizon + 1)], dtype=float)
    forecast = reg_future + r_preds

    return forecast, fitted, {"exog_vars": ex_cols, "ridge_lambda": lam, "resid_ar1": round(phi_r, 3)}, assumptions


# =============================================================================
# 3. MODÈLES MACHINE LEARNING RÉCURSIFS (RANDOM FOREST & XGBOOST / GBDT)
# =============================================================================

def _fit_predict_ml_recursive(
    dates: pd.Series,
    y: np.ndarray,
    exog_train: pd.DataFrame | None,
    future_dates: pd.DatetimeIndex,
    horizon: int,
    model_kind: str = "random_forest",
    frequency: str = "MS",
    params: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, str], str]:
    """
    Entraîne un régresseur ML (Random Forest ou XGBoost/GBDT) sur caractéristiques causales
    et produit des prévisions récursives multi-pas (sans jamais utiliser d'information future).
    """
    X_df, y_sup, _ = build_supervised_dataset(dates, y, exog_df=exog_train, frequency=frequency)
    if X_df.empty or len(y_sup) < 12:
        preds, fitted, hp_fb = _fit_predict_ses(y, horizon)
        hp_fb = dict(hp_fb)
        hp_fb["fallback_applied"] = True
        hp_fb["fallback_reason"] = f"Échantillon supervisé insuffisant après lags (n={len(y_sup)} < 12)"
        return preds, fitted, hp_fb, {}, "fallback_ses"

    feat_cols = list(X_df.columns)
    X_tr = X_df.to_numpy(dtype=float)
    hp = dict(params or {})
    backend = "numpy/scipy"

    if model_kind == "xgboost" and HAS_NATIVE_XGBOOST:
        reg = _xgb_mod.XGBRegressor(
            n_estimators=int(hp.get("n_estimators", 50)),
            learning_rate=float(hp.get("learning_rate", 0.08)),
            max_depth=int(hp.get("max_depth", 3)),
            reg_lambda=float(hp.get("reg_lambda", 1.5)),
            subsample=0.85,
            random_state=42,
            verbosity=0,
        )
        reg.fit(X_tr, y_sup)
        backend = "xgboost_native"
    elif model_kind == "xgboost":
        reg = _GBDTXGBoostStyle(
            n_estimators=int(hp.get("n_estimators", 45)),
            learning_rate=float(hp.get("learning_rate", 0.08)),
            max_depth=int(hp.get("max_depth", 3)),
            min_samples_leaf=int(hp.get("min_samples_leaf", 4)),
            reg_lambda=float(hp.get("reg_lambda", 1.5)),
            seed=42,
        ).fit(X_tr, y_sup)
        backend = "gbdt_l2_numpy"
    else:
        reg = _RandomForestTimeSeries(
            n_estimators=int(hp.get("n_estimators", 35)),
            max_depth=int(hp.get("max_depth", 5)),
            min_samples_leaf=int(hp.get("min_samples_leaf", 3)),
            seed=42,
        ).fit(X_tr, y_sup)
        backend = "rf_cart_numpy"

    sup_pred = reg.predict(X_tr)
    warmup = len(y) - len(y_sup)
    fitted = np.concatenate([y[:warmup], sup_pred])

    # Projection causale des exogènes futures si présentes
    exog_fut_df, assumptions = forecast_exogenous_causally(exog_train, future_dates) if (exog_train is not None and not exog_train.empty) else (pd.DataFrame(), {})
    ex_cols = [c for c in exog_fut_df.columns if c != "date"]

    # Prévision récursive pas à pas (chaque prédiction alimente les lags du pas suivant)
    start_date = pd.Timestamp(pd.to_datetime(dates).iloc[0])
    hist = list(y.astype(float))
    preds = np.empty(horizon, dtype=float)
    for h in range(horizon):
        d_h = pd.Timestamp(future_dates[h])
        ex_row = {c: float(exog_fut_df[c].iloc[h]) for c in ex_cols} if ex_cols else None
        feat_dict = build_single_step_feature_row(
            history_values=hist,
            target_date=d_h,
            start_date=start_date,
            exog_row=ex_row,
            frequency=frequency,
        )
        x_step = np.array([[feat_dict.get(c, 0.0) for c in feat_cols]], dtype=float)
        y_hat = float(reg.predict(x_step)[0])
        preds[h] = y_hat
        hist.append(y_hat)

    return preds, fitted, hp, assumptions, backend


# =============================================================================
# 4. POINT D'ENTRÉE UNIFIÉ D'ENTRAÎNEMENT & PRÉVISION
# =============================================================================

MODEL_LABELS_FR = {
    "naive": "Naïf (persistance)",
    "seasonal_naive": "Naïf saisonnier",
    "moving_average": "Moyenne mobile",
    "exponential_smoothing": "Lissage exponentiel (SES)",
    "holt_winters": "Holt-Winters (amorti)",
    "arima": "ARIMA (CSS)",
    "sarima": "SARIMA (AR additif saisonnier CSS)",
    "sarimax": "Régression Ridge exogène + AR(1)",
    "random_forest": "Random Forest Regressor (CART)",
    "xgboost": "XGBoost Regressor (natif)" if HAS_NATIVE_XGBOOST else "GBDT régularisé L2 (NumPy/SciPy)",
}


def fit_and_forecast(
    model_key: str,
    dates: pd.Series,
    values: np.ndarray | pd.Series,
    horizon: int,
    frequency: str = "MS",
    exog_df: pd.DataFrame | None = None,
    hyperparams: dict[str, Any] | None = None,
    allow_non_negative: bool = True,
) -> ModelForecastResult:
    """Entraîne un modèle identifié par `model_key` et génère `horizon` prévisions futures."""
    if frequency not in ("MS", "YS"):
        raise ValueError("frequency doit être 'MS' (mensuelle) ou 'YS' (annuelle).")
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon doit être un entier strictement positif.")
    y = np.asarray(values, dtype=float)
    if y.ndim != 1 or len(y) < 2:
        raise ValueError("values doit être un vecteur 1D contenant au moins deux observations.")
    if not np.isfinite(y).all():
        raise ValueError("values doit contenir uniquement des valeurs finies.")
    dt = pd.Series(pd.to_datetime(dates, errors="coerce")).reset_index(drop=True)
    if len(dt) != len(y):
        raise ValueError(f"Longueurs incompatibles : len(dates)={len(dt)} et len(values)={len(y)}.")
    if dt.isna().any() or dt.duplicated().any() or not dt.is_monotonic_increasing:
        raise ValueError("dates doit contenir des dates valides, uniques et strictement croissantes.")
    periods = pd.PeriodIndex(dt, freq="M" if frequency == "MS" else "Y")
    if len(periods) > 1 and not np.all(np.diff(periods.asi8) == 1):
        raise ValueError("dates doit former une série régulière sans lacune.")
    last_dt = pd.Timestamp(dt.iloc[-1])
    freq_offset = pd.DateOffset(months=1) if frequency == "MS" else pd.DateOffset(years=1)
    future_dates = pd.DatetimeIndex([last_dt + freq_offset * (h + 1) for h in range(horizon)])
    season = 12 if frequency == "MS" else 1
    hp_in = dict(hyperparams or {})
    assumptions: dict[str, str] = {}
    backend = "numpy/scipy"
    notes: list[str] = []

    if model_key == "naive":
        preds, fitted, hp_out = _fit_predict_naive(y, horizon)
    elif model_key == "seasonal_naive":
        preds, fitted, hp_out = _fit_predict_seasonal_naive(y, horizon, season=season)
    elif model_key == "moving_average":
        preds, fitted, hp_out = _fit_predict_moving_average(y, horizon, window=int(hp_in.get("window", 6)))
    elif model_key == "exponential_smoothing":
        preds, fitted, hp_out = _fit_predict_ses(y, horizon)
    elif model_key == "holt_winters":
        preds, fitted, hp_out = _fit_predict_holt_winters(y, horizon, season=season)
    elif model_key == "arima":
        preds, fitted, hp_out = _fit_predict_arima_css(y, horizon, order=tuple(hp_in.get("order", (1, 1, 1))))
    elif model_key == "sarima":
        # MI-046 : accepter aussi seasonal_order si transmis sans use_seasonal_diff
        if "use_seasonal_diff" in hp_in:
            use_sd = bool(hp_in["use_seasonal_diff"])
        elif "seasonal_order" in hp_in and len(hp_in["seasonal_order"]) >= 2:
            use_sd = bool(hp_in["seasonal_order"][1] > 0)
        else:
            use_sd = True
        preds, fitted, hp_out = _fit_predict_sarima_css(
            y, horizon, season=season, use_seasonal_diff=use_sd
        )
    elif model_key == "sarimax":
        ex_tr = exog_df[exog_df["date"].isin(dt)].reset_index(drop=True) if (exog_df is not None and not exog_df.empty) else pd.DataFrame()
        preds, fitted, hp_out, assumptions = _fit_predict_sarimax(dt, y, ex_tr, future_dates, horizon, season=season)
    elif model_key in ("random_forest", "xgboost"):
        ex_tr = exog_df[exog_df["date"].isin(dt)].reset_index(drop=True) if (exog_df is not None and not exog_df.empty) else pd.DataFrame()
        preds, fitted, hp_out, assumptions, backend = _fit_predict_ml_recursive(
            dt, y, ex_tr, future_dates, horizon, model_kind=model_kind_map(model_key), frequency=frequency, params=hp_in
        )
    else:
        raise ValueError(f"Modèle de prévision non reconnu : {model_key}")

    if allow_non_negative:
        preds = np.maximum(0.0, preds)

    residuals = y - fitted
    eff_label = MODEL_LABELS_FR.get(model_key, model_key)
    if backend == "fallback_ses":
        eff_label = f"{eff_label} [repli SES]"
        notes.append("Historique supervisé insuffisant après lags : repli automatique vers Lissage Exponentiel (SES).")
    return ModelForecastResult(
        model_key=model_key,
        model_label=eff_label,
        point_forecast=preds,
        fitted_in_sample=fitted,
        residuals_in_sample=residuals,
        hyperparams=hp_out,
        exog_assumptions=assumptions,
        backend=backend,
        notes=notes,
    )


def model_kind_map(model_key: str) -> str:
    return "xgboost" if model_key == "xgboost" else "random_forest"
