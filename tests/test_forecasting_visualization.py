"""Regression tests for forecasting Plotly visualizations."""

from __future__ import annotations

import pandas as pd

from src.forecasting.visualization import (
    plot_annual_2030_bars,
    plot_backtest_trajectories,
    plot_forecast_trajectory,
    plot_model_comparison_mase,
    plot_test_residuals,
)


def test_forecast_trajectory_separates_validation_test_and_future_periods() -> None:
    hist = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=6, freq="MS"),
            "value": [10, 11, 12, 13, 14, 15],
        }
    )
    val = pd.DataFrame(
        {"date": pd.date_range("2023-04-01", periods=2, freq="MS"), "predicted": [12.2, 13.1]}
    )
    test = pd.DataFrame(
        {"date": pd.date_range("2023-06-01", periods=1, freq="MS"), "predicted": [14.2]}
    )
    future = pd.DataFrame(
        {
            "date": pd.date_range("2023-07-01", periods=2, freq="MS"),
            "forecast": [16, 17],
            "lower_95": [13, 14],
            "upper_95": [19, 20],
            "lower_80": [14, 15],
            "upper_80": [18, 19],
        }
    )

    fig = plot_forecast_trajectory(
        hist,
        test,
        future,
        {"val_end": "2023-05"},
        "Demande",
        "Voyageurs",
        "Naïf",
        val_df=val,
    )

    names = [trace.name for trace in fig.data]
    assert "Historique (Train & Validation)" in names
    assert "Série retenue (Test final intact)" in names
    assert "Prédiction Validation (Naïf)" in names
    assert "Prédiction Test (Naïf)" in names
    assert "Intervalle de prévision 95 %" in names
    assert "Intervalle de prévision 80 %" in names
    assert "Prévision future (Naïf)" in names


def test_forecast_trajectory_handles_empty_optional_frames() -> None:
    hist = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=3, freq="MS"), "value": [1, 2, 3]})
    empty = pd.DataFrame(columns=["date", "predicted"])
    future = pd.DataFrame(columns=["date", "forecast", "lower_95", "upper_95", "lower_80", "upper_80"])

    fig = plot_forecast_trajectory(hist, empty, future, {"val_end": "2024-03"}, "Titre", "Unité", "Modèle")
    assert len(fig.data) == 1
    assert fig.data[0].name == "Historique (Train & Validation)"


def test_model_comparison_plot_handles_empty_and_test_metrics() -> None:
    empty = pd.DataFrame(columns=["Val MASE", "Test MASE", "model_key", "Modèle"])
    assert len(plot_model_comparison_mase(empty, "naive").data) == 0

    frame = pd.DataFrame(
        {
            "Val MASE": [0.9, 1.2],
            "Test MASE": [1.0, None],
            "model_key": ["naive", "moving_average"],
            "Modèle": ["Naïf", "Moyenne mobile"],
        }
    )
    fig = plot_model_comparison_mase(frame, "naive")
    assert len(fig.data) == 2
    assert fig.layout.barmode == "group"


def test_backtest_trajectory_plot_groups_folds_and_handles_empty_predictions() -> None:
    hist = pd.DataFrame({"date": pd.date_range("2022-01-01", periods=4, freq="MS"), "value": [1, 2, 3, 4]})
    empty = pd.DataFrame(columns=["date", "predicted", "fold"])
    assert len(plot_backtest_trajectories(hist, empty, "Naïf", "Unité").data) == 1

    preds = pd.DataFrame(
        {
            "date": pd.to_datetime(["2022-03-01", "2022-04-01", "2022-04-01"]),
            "predicted": [2.8, 3.7, 3.9],
            "fold": ["Fold 1", "Fold 1", "Fold 2"],
        }
    )
    fig = plot_backtest_trajectories(hist, preds, "Naïf", "Unité")
    assert [trace.name for trace in fig.data] == ["Série observée", "Fold 1", "Fold 2"]


def test_annual_projection_plot_separates_history_and_projection() -> None:
    columns = ["Année", "Valeur annuelle", "Statut", "IC 95 % bas", "IC 95 % haut"]
    empty = pd.DataFrame(columns=columns)
    assert len(plot_annual_2030_bars(empty, "Projection", "Voyageurs").data) == 0

    frame = pd.DataFrame(
        {
            "Année": [2023, 2024, 2025],
            "Valeur annuelle": [100, 110, 120],
            "Statut": ["Historique", "Historique", "Projection"],
            "IC 95 % bas": [100, 110, 105],
            "IC 95 % haut": [100, 110, 135],
        }
    )
    fig = plot_annual_2030_bars(frame, "Projection", "Voyageurs")
    assert [trace.name for trace in fig.data] == [
        "Historique annuel",
        "Projection conditionnelle (jusqu'en 2030)",
    ]


def test_test_residual_plot_handles_positive_negative_and_empty_residuals() -> None:
    empty = pd.DataFrame(columns=["date", "residual"])
    assert len(plot_test_residuals(empty, "Naïf", "min").data) == 0

    frame = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=3, freq="MS"),
            "residual": [2.0, -1.0, 0.0],
        }
    )
    fig = plot_test_residuals(frame, "Naïf", "min")
    assert len(fig.data) == 1
    assert list(fig.data[0].y) == [2.0, -1.0, 0.0]
    assert fig.data[0].marker.color[0] != fig.data[0].marker.color[1]
