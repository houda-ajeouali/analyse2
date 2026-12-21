"""Smoke and regression tests for core statistical Plotly charts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.statistical_visualization import (
    plot_correlation_heatmap,
    plot_ecdf_chart,
    plot_histogram_kde,
    plot_quantiles_chart,
    plot_scatter_with_trendline,
    plot_seasonal_profile_chart,
    plot_time_series_with_ma,
    plot_year_month_heatmap,
)


def test_histogram_kde_and_ecdf_render_expected_traces() -> None:
    values = pd.Series([1.0, 2.0, 2.5, 3.0, 4.0])
    kde = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "density": [0.1, 0.2, 0.2, 0.1]})
    summary = {"mean": 2.5, "median": 2.5}

    hist = plot_histogram_kde(values, kde, summary, "Durée", "min")
    assert len(hist.data) == 2
    assert hist.data[0].type == "histogram"
    assert hist.data[1].name == "Densité KDE (noyau gaussien)"

    ecdf = plot_ecdf_chart(
        pd.DataFrame({"x": [1.0, 2.0, 3.0], "ecdf": [1 / 3, 2 / 3, 1.0]}),
        "Durée",
        "min",
    )
    assert len(ecdf.data) == 1
    assert np.allclose(np.asarray(ecdf.data[0].y, dtype=float), [100 / 3, 200 / 3, 100.0], rtol=1e-12, atol=1e-12)


def test_quantile_chart_omits_unavailable_percentiles() -> None:
    summary = {
        "p5": 1.0,
        "p10": None,
        "p25": 2.0,
        "p50": 3.0,
        "p75": 4.0,
        "p90": None,
        "p95": 5.0,
    }
    fig = plot_quantiles_chart(summary, "Trafic", "véh./j")
    assert list(fig.data[0].x) == ["P5", "Q1 (P25)", "Médiane (P50)", "Q3 (P75)", "P95"]
    assert list(fig.data[0].y) == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_correlation_heatmap_preserves_labels_and_values() -> None:
    matrix = pd.DataFrame([[1.0, -0.5], [-0.5, 1.0]], columns=["x", "y"], index=["x", "y"])
    fig = plot_correlation_heatmap(matrix, {"x": "Population", "y": "Trafic"}, "Spearman")

    assert list(fig.data[0].x) == ["Population", "Trafic"]
    assert list(fig.data[0].y) == ["Population", "Trafic"]
    assert np.asarray(fig.data[0].z).shape == (2, 2)


def test_scatter_plot_adds_trendline_for_non_degenerate_sample() -> None:
    frame = pd.DataFrame(
        {
            "_date": pd.date_range("2020-01-01", periods=5, freq="MS"),
            "population": [10, 20, 30, 40, 50],
            "traffic": [12, 19, 33, 39, 51],
        }
    )
    fig = plot_scatter_with_trendline(
        frame, "population", "traffic", "Population", "Trafic", "hab.", "véh./j"
    )

    assert len(fig.data) == 2
    assert fig.data[0].name == "Observations alignées"
    assert "Tendance linéaire (MCO)" == fig.data[1].name


def test_time_series_chart_includes_available_moving_averages_and_breaks() -> None:
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=4, freq="MS"),
            "value": [10, 12, 11, 15],
            "ma_3": [np.nan, np.nan, 11.0, 12.7],
            "ma_12": [np.nan, np.nan, np.nan, np.nan],
        }
    )
    breaks = pd.DataFrame(
        {"Date": ["2021-03"], "Valeur": [11.0], "Événement vérifié": ["Travaux routiers"]}
    )
    fig = plot_time_series_with_ma(frame, "Trafic", "véh./j", breaks_df=breaks)

    assert [trace.name for trace in fig.data] == [
        "Série observée",
        "MM 3 périodes",
        "Rupture structurelle (|Z| ≥ seuil)",
    ]


def test_year_month_heatmap_and_seasonal_profile_support_empty_series() -> None:
    pivot = pd.DataFrame([[10.0, 12.0], [11.0, 13.0]], index=[2023, 2024], columns=[1, 2])
    heatmap = plot_year_month_heatmap(pivot, "Trafic", "véh./j")
    assert heatmap.data[0].type == "heatmap"
    assert list(heatmap.data[0].y) == ["2023", "2024"]

    empty = pd.DataFrame(columns=["Mois", "Indice saisonnier (Base 100)"])
    profile = pd.DataFrame({"Mois": [1, 2], "Indice saisonnier (Base 100)": [95.0, 105.0]})
    seasonal = plot_seasonal_profile_chart(profile, empty, empty, "Trafic")
    assert [trace.name for trace in seasonal.data] == ["Profil global (Base 100)"]
