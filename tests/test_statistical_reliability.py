"""Tests automatisés pour la fiabilité, le block bootstrap, le multivarié et les insights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.multivariate_analysis import (
    build_provincial_multivariate_table,
    run_pca_analysis,
    run_territorial_clustering,
)
from src.statistical_insights import generate_automated_statistical_insights
from src.statistical_reliability import (
    compare_reliability_modes_sensitivity,
    compute_reliability_profile,
    moving_block_bootstrap_ci,
)

DATA_PATH = Path(__file__).resolve().parents[1] / "mobilite_casa_settat_final.csv"


@pytest.fixture(scope="module")
def real_df() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def test_block_bootstrap_reproducibility() -> None:
    rng = np.random.default_rng(12)
    s = pd.Series(rng.normal(100.0, 5.0, size=60))
    b1 = moving_block_bootstrap_ci(s, statistic_fn=np.mean, block_length=4, n_boot=300, seed=42)
    b2 = moving_block_bootstrap_ci(s, statistic_fn=np.mean, block_length=4, n_boot=300, seed=42)
    assert b1["valid"] is True
    assert b1["ci_low"] == pytest.approx(b2["ci_low"])
    assert b1["ci_high"] == pytest.approx(b2["ci_high"])
    assert b1["ci_low"] < b1["estimate"] < b1["ci_high"]


def test_reliability_modes_filtering_and_sensitivity(real_df: pd.DataFrame) -> None:
    sens_df, diag = compare_reliability_modes_sensitivity(real_df, "monthly_passengers", segments=["Bus_Casa"])
    assert len(sens_df) == 3
    # Mode 1 (officiel) <= Mode 2 (officiel+mixte) <= Mode 3 (toutes)
    n1, n2, n3 = sens_df["Effectif (n)"].tolist()
    assert n1 <= n2 <= n3
    assert isinstance(diag["verdict_fr"], str) and len(diag["verdict_fr"]) > 10

    # Profil sur IPC officiel = 100 % officiel
    ipc_df = real_df[real_df["Segment"] == "Contexte_Economique_IPC"].copy()
    ipc_df["_date"] = pd.to_datetime(ipc_df["Date"], format="%Y-%m")
    prof = compute_reliability_profile(ipc_df)
    assert prof["official_pct"] == 100.0


def test_provincial_multivariate_no_monthly_duplication(real_df: pd.DataFrame) -> None:
    prov_df, _ = build_provincial_multivariate_table(real_df, reliability_mode="all_observations")
    assert not prov_df.empty
    # Jamais plus de 9 provinces/préfectures canoniques
    assert len(prov_df) <= 9
    assert prov_df["territory_id"].nunique() == len(prov_df)

    feat_cols = [c for c in prov_df.columns if c not in ("territory_id", "canonical_name")]
    pca = run_pca_analysis(prov_df, feat_cols, label_col="canonical_name")
    assert pca["success"] is True
    assert pca["scree_df"]["Variance cumulée (%)"].iloc[-1] == pytest.approx(100.0, abs=0.2)

    cl = run_territorial_clustering(prov_df, feat_cols, label_col="canonical_name", n_clusters=3, method="kmeans")
    assert cl["success"] is True
    assert cl["n_entities"] == len(prov_df)


def test_automated_insights_grounded_on_real_csv(real_df: pd.DataFrame) -> None:
    insights = generate_automated_statistical_insights(real_df, reliability_mode="all_observations", year_range=(2000, 2026))
    assert len(insights) >= 4
    for ins in insights:
        assert ins.title
        assert ins.finding_fr
        assert ins.period
        assert ins.reliability_note


def test_panel_bootstrap_never_bridges_missing_time_periods() -> None:
    first = pd.date_range("2020-01-01", periods=6, freq="MS")
    second = pd.date_range("2020-09-01", periods=6, freq="MS")
    dates = first.append(second)
    groups = np.tile(["A", "B"], len(dates))
    panel_dates = np.repeat(dates.to_numpy(), 2)
    values = np.arange(len(panel_dates), dtype=float)

    result = moving_block_bootstrap_ci(
        values,
        dates=panel_dates,
        groups=groups,
        block_length=4,
        n_boot=100,
        seed=7,
    )

    assert result["valid"] is True
    assert result["resampling_mode"] == "date_cluster_block"
    # Deux séquences indépendantes de 6 mois : 3 départs admissibles par séquence.
    assert result["valid_block_starts"] == 6
    assert result["max_contiguous_run"] == 6
    assert "Aucune lacune franchie" in result["note"]


def test_panel_bootstrap_rejects_block_longer_than_contiguous_run() -> None:
    first = pd.date_range("2020-01-01", periods=6, freq="MS")
    second = pd.date_range("2020-09-01", periods=6, freq="MS")
    dates = first.append(second)
    panel_dates = np.repeat(dates.to_numpy(), 2)
    groups = np.tile(["A", "B"], len(dates))
    values = np.arange(len(panel_dates), dtype=float)

    result = moving_block_bootstrap_ci(
        values,
        dates=panel_dates,
        groups=groups,
        block_length=7,
        n_boot=100,
    )

    assert result["valid"] is False
    assert result["valid_block_starts"] == 0
    assert result["max_contiguous_run"] == 6
    assert "sans franchir une lacune" in result["note"]


def test_panel_bootstrap_rejects_misaligned_inputs() -> None:
    with pytest.raises(ValueError, match="même longueur"):
        moving_block_bootstrap_ci(
            np.arange(12, dtype=float),
            dates=pd.date_range("2020-01-01", periods=11, freq="MS"),
            groups=np.tile(["A", "B"], 6),
        )


def test_panel_bootstrap_does_not_fall_back_to_univariate_for_short_series() -> None:
    dates = pd.date_range("2022-01-01", periods=5, freq="MS")
    result = moving_block_bootstrap_ci(
        np.arange(5, dtype=float),
        dates=dates,
        groups=["Casablanca"] * 5,
        n_boot=100,
    )
    assert result["valid"] is False
    assert result["resampling_mode"] == "date_cluster_block"
    assert "minimum requis = 6" in result["note"]


def test_unbalanced_panel_bootstrap_keeps_complete_date_clusters() -> None:
    dates_list = list(pd.date_range("2020-01-01", periods=7, freq="MS")) + list(
        pd.date_range("2020-09-01", periods=8, freq="MS")
    )
    date_values: list[pd.Timestamp] = []
    groups: list[str] = []
    values: list[float] = []
    for i, date in enumerate(dates_list):
        cluster_size = 2 if i % 2 == 0 else 3
        for j in range(cluster_size):
            date_values.append(date)
            groups.append(f"territory_{j}")
            values.append(float(i + j))

    result = moving_block_bootstrap_ci(
        values,
        dates=date_values,
        groups=groups,
        block_length=3,
        n_boot=200,
        seed=123,
    )

    assert result["valid"] is True
    assert result["bootstrap_sample_size_min"] >= len(values)
    # Le bootstrap conserve les clusters complets : certaines réplications dépassent n.
    assert result["bootstrap_sample_size_max"] > len(values)
