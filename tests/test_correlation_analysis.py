"""Tests automatisés pour l'analyse des corrélations, FDR, détrendage et lags."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.correlation_analysis import (
    build_aligned_indicator_panel,
    compute_correlation_matrix,
    compute_lagged_cross_correlation,
    compute_pairwise_correlation,
    compute_partial_correlation,
    compute_raw_vs_detrended_correlation,
)

DATA_PATH = Path(__file__).resolve().parents[1] / "mobilite_casa_settat_final.csv"


def test_controlled_pearson_spearman_kendall() -> None:
    x = np.arange(1.0, 51.0)
    y_lin = 3.0 * x + 5.0
    r_p = compute_pairwise_correlation(x, y_lin, method="pearson")
    assert r_p["r"] == pytest.approx(1.0, abs=1e-9)
    assert r_p["n"] == 50

    y_mono = np.exp(x / 10.0)
    r_s = compute_pairwise_correlation(x, y_mono, method="spearman")
    r_k = compute_pairwise_correlation(x, y_mono, method="kendall")
    assert r_s["r"] == pytest.approx(1.0, abs=1e-9)
    assert r_k["r"] == pytest.approx(1.0, abs=1e-9)


def test_spurious_trend_detection() -> None:
    rng = np.random.default_rng(123)
    t = np.arange(100, dtype=float)
    # Deux séries avec forte tendance linéaire commune mais innovations indépendantes
    x = 2.0 * t + rng.normal(0, 1.5, size=100)
    y = 5.0 * t + rng.normal(0, 2.0, size=100)
    df = pd.DataFrame({"x": x, "y": y})
    res = compute_raw_vs_detrended_correlation(df, "x", "y", method="pearson")
    assert res["raw"]["r"] > 0.95
    assert abs(res["detrended"]["r"]) < 0.25
    assert res["spurious_trend_risk"] is True


def test_partial_correlation_removes_confounder() -> None:
    rng = np.random.default_rng(42)
    z = np.linspace(0, 10, 120)
    x = 3.0 * z + rng.normal(0, 1.0, 120)
    y = -2.0 * z + rng.normal(0, 1.0, 120)
    panel = pd.DataFrame({"x": x, "y": y, "z": z})
    raw = compute_pairwise_correlation(panel["x"], panel["y"], method="pearson")
    part = compute_partial_correlation(panel, "x", "y", control_cols=["z"], method="pearson")
    assert abs(raw["r"]) > 0.85
    assert abs(part["r"]) < 0.25


def test_lagged_cross_correlation_recovers_lead() -> None:
    rng = np.random.default_rng(99)
    n = 120
    dx = rng.normal(0, 1, size=n)
    x = np.cumsum(dx)
    # Y réagit aux variations de X avec 2 périodes de retard (X précède Y de lag = +2)
    dy = np.roll(dx, 2) + rng.normal(0, 0.2, size=n)
    dy[:2] = 0.0
    y = np.cumsum(dy)
    lag_df = compute_lagged_cross_correlation(pd.Series(x), pd.Series(y), max_lag=6, use_diff=True)
    best_lag = int(lag_df.loc[lag_df["r"].idxmax(), "lag"])
    assert best_lag == 2


def test_fdr_multiple_testing_and_real_panel_alignment() -> None:
    df = pd.read_csv(DATA_PATH)
    keys = ["monthly_passengers", "ipc_transport", "ipc_fuel", "unemployment_rate"]
    panel, meta = build_aligned_indicator_panel(df, keys, segment_filter="Tramway_Casa", year_range=(2017, 2025))
    assert not panel.empty
    assert meta["n_rows"] >= 40
    mat = compute_correlation_matrix(panel, keys, method="spearman", apply_fdr=True, is_reconstructed=meta["is_heavily_reconstructed"])
    ranked = mat["ranked_pairs"]
    assert not ranked.empty
    assert "p-value FDR (BH)" in ranked.columns
    # Vérifier que p_fdr >= p_raw pour les tests valides
    valid = ranked.dropna(subset=["p-value brute", "p-value FDR (BH)"])
    assert (valid["p-value FDR (BH)"] >= valid["p-value brute"] - 1e-12).all()


def test_fdr_does_not_label_iid_invalid_correlations_as_significant() -> None:
    rng = np.random.default_rng(20261221)
    n = 72
    dates = pd.date_range("2018-01-01", periods=n, freq="MS")
    innovations_x = rng.normal(0.0, 1.0, n)
    innovations_y = 0.8 * innovations_x + rng.normal(0.0, 0.3, n)
    x = np.cumsum(innovations_x)
    y = np.cumsum(innovations_y)

    panel = pd.DataFrame(
        {
            "_date": dates,
            "monthly_passengers": x,
            "ipc_transport": y,
        }
    )
    result = compute_correlation_matrix(
        panel,
        ["monthly_passengers", "ipc_transport"],
        method="pearson",
        apply_fdr=True,
    )
    pair = result["ranked_pairs"].iloc[0]

    assert pair["p-value brute"] < 0.05
    assert not pair["p-value iid exploitable"]
    assert pd.isna(pair["p-value FDR (BH)"])
    assert pair["Significatif (FDR)"] == "Non testable (hypothèses iid)"
