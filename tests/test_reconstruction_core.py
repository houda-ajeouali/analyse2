"""Focused regression tests for reconstruction decisions and validation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.reconstruction.method_selection import select_best_methods_from_validation
from src.reconstruction.validation import _build_gap_masks, compute_reconstruction_metrics


def _validation_rows(family: str = "passenger_demand", experiment: str = "gap_masking") -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "family": family,
                "experiment_type": experiment,
                "method": "linear_interpolation",
                "n_eval": 10,
                "smape_pct": 10.0,
                "rmse": 12.0,
                "annual_reconcil_err_pct": 0.01,
                "jan_step_ratio": 1.8,
                "growth_distortion_pp": 2.0,
            },
            {
                "family": family,
                "experiment_type": experiment,
                "method": "pchip",
                "n_eval": 20,
                "smape_pct": 8.0,
                "rmse": 9.0,
                "annual_reconcil_err_pct": 0.01,
                "jan_step_ratio": 1.1,
                "growth_distortion_pp": 1.0,
            },
        ]
    )


def test_method_selection_handles_empty_and_unusable_validation() -> None:
    assert select_best_methods_from_validation(pd.DataFrame()) == {}

    invalid = _validation_rows()
    invalid["smape_pct"] = np.nan
    assert select_best_methods_from_validation(invalid) == {}


def test_method_selection_prefers_validated_accuracy_and_reports_weighted_n() -> None:
    decisions = select_best_methods_from_validation(_validation_rows())
    decision = decisions[("passenger_demand", "gap_masking")]

    assert decision.selected_method == "pchip"
    assert decision.baseline_method == "linear_interpolation"
    assert decision.selected_smape == 8.0
    assert decision.baseline_smape == 10.0
    assert decision.validation_n == 20
    assert decision.adopt_change is True
    assert decision.validation_status == "Empiriquement validée"


def test_method_selection_never_adopts_changes_for_official_economic_family() -> None:
    decisions = select_best_methods_from_validation(_validation_rows(family="economic"))
    assert decisions[("economic", "gap_masking")].selected_method == "pchip"
    assert decisions[("economic", "gap_masking")].adopt_change is False


def test_annual_method_selection_prefers_neutral_denton_when_near_best() -> None:
    rows = pd.DataFrame(
        [
            {
                "family": "passenger_demand",
                "experiment_type": "annual_disaggregation",
                "method": "proportional_disaggregation",
                "n_eval": 24,
                "smape_pct": 10.0,
                "rmse": 10.0,
                "annual_reconcil_err_pct": 0.0,
                "jan_step_ratio": 1.9,
                "growth_distortion_pp": 2.0,
            },
            {
                "family": "passenger_demand",
                "experiment_type": "annual_disaggregation",
                "method": "pchip",
                "n_eval": 24,
                "smape_pct": 8.0,
                "rmse": 8.0,
                "annual_reconcil_err_pct": 0.0,
                "jan_step_ratio": 1.8,
                "growth_distortion_pp": 2.0,
            },
            {
                "family": "passenger_demand",
                "experiment_type": "annual_disaggregation",
                "method": "denton_cholette_neutral",
                "n_eval": 24,
                "smape_pct": 8.1,
                "rmse": 8.1,
                "annual_reconcil_err_pct": 0.0,
                "jan_step_ratio": 1.1,
                "growth_distortion_pp": 1.0,
            },
        ]
    )

    decision = select_best_methods_from_validation(rows)[("passenger_demand", "annual_disaggregation")]
    assert decision.baseline_method == "proportional_disaggregation"
    assert decision.selected_method == "denton_cholette_neutral"
    assert decision.adopt_change is True


def test_reconstruction_metrics_handle_empty_masks_and_zero_actuals() -> None:
    empty = compute_reconstruction_metrics(
        np.array([1.0, 2.0]),
        np.array([1.1, 2.1]),
        eval_mask=np.array([False, False]),
    )
    assert empty["n_eval"] == 0
    assert empty["mae"] is None
    assert empty["smape_pct"] is None

    metrics = compute_reconstruction_metrics(np.array([0.0, 0.0]), np.array([0.0, 2.0]))
    assert metrics["n_eval"] == 2
    assert metrics["mape_pct"] is None
    assert metrics["smape_pct"] == 200.0
    assert metrics["mae"] == 1.0
    assert metrics["mbe"] == 1.0


def test_reconstruction_metrics_respect_evaluation_mask() -> None:
    metrics = compute_reconstruction_metrics(
        np.array([10.0, 100.0, 20.0]),
        np.array([12.0, 0.0, 19.0]),
        eval_mask=np.array([True, False, True]),
    )
    assert metrics["n_eval"] == 2
    assert metrics["mae"] == 1.5
    assert metrics["mbe"] == 0.5


def test_gap_masks_are_deterministic_and_keep_isolated_gaps_non_adjacent() -> None:
    first = _build_gap_masks(120, ["isolated_random"], seed=42)
    second = _build_gap_masks(120, ["isolated_random"], seed=42)

    assert len(first) == 5
    assert len(second) == len(first)
    for (name_a, gap_a, mask_a), (name_b, gap_b, mask_b) in zip(first, second):
        assert name_a == name_b
        assert gap_a == gap_b == 1
        assert np.array_equal(mask_a, mask_b)
        indices = np.flatnonzero(mask_a)
        assert len(indices) > 0
        assert indices.min() > 0
        assert indices.max() < 119
        assert np.all(np.diff(indices) > 1)


def test_gap_masks_create_interior_blocks_of_requested_lengths() -> None:
    masks = _build_gap_masks(120, ["block_3", "block_12"], seed=7)

    assert masks
    for name, gap_len, mask in masks:
        indices = np.flatnonzero(mask)
        assert len(indices) == gap_len
        assert indices.min() > 0
        assert indices.max() < 119
        assert np.array_equal(indices, np.arange(indices[0], indices[0] + gap_len))
        assert str(gap_len) in name


def test_gap_mask_builder_returns_no_scenarios_for_short_series() -> None:
    assert _build_gap_masks(11, ["isolated_random", "block_3"]) == []

def test_annual_method_selection_rejects_method_violating_reconciliation() -> None:
    rows = pd.DataFrame(
        [
            {
                "family": "passenger_demand",
                "experiment_type": "annual_disaggregation",
                "method": "proportional_disaggregation",
                "n_eval": 24,
                "smape_pct": 10.0,
                "rmse": 10.0,
                "annual_reconcil_err_pct": 0.01,
                "jan_step_ratio": 1.8,
                "growth_distortion_pp": 2.0,
            },
            {
                "family": "passenger_demand",
                "experiment_type": "annual_disaggregation",
                "method": "pchip",
                "n_eval": 24,
                "smape_pct": 2.0,
                "rmse": 2.0,
                "annual_reconcil_err_pct": 0.08,
                "jan_step_ratio": 1.0,
                "growth_distortion_pp": 0.2,
            },
        ]
    )

    decision = select_best_methods_from_validation(rows)[
        ("passenger_demand", "annual_disaggregation")
    ]
    assert decision.selected_method == "proportional_disaggregation"
    assert decision.adopt_change is False


def test_annual_method_selection_rejects_missing_reconciliation_evidence() -> None:
    rows = pd.DataFrame(
        [
            {
                "family": "passenger_demand",
                "experiment_type": "annual_disaggregation",
                "method": "proportional_disaggregation",
                "n_eval": 24,
                "smape_pct": 10.0,
                "rmse": 10.0,
                "annual_reconcil_err_pct": np.nan,
                "jan_step_ratio": 1.8,
                "growth_distortion_pp": 2.0,
            }
        ]
    )

    assert select_best_methods_from_validation(rows) == {}

def test_annual_method_selection_rejects_partial_reconciliation_evidence() -> None:
    rows = pd.DataFrame(
        [
            {
                "family": "passenger_demand",
                "experiment_type": "annual_disaggregation",
                "method": "proportional_disaggregation",
                "n_eval": 12,
                "smape_pct": 2.0,
                "rmse": 2.0,
                "annual_reconcil_err_pct": 0.01,
                "jan_step_ratio": 1.0,
                "growth_distortion_pp": 0.2,
            },
            {
                "family": "passenger_demand",
                "experiment_type": "annual_disaggregation",
                "method": "proportional_disaggregation",
                "n_eval": 12,
                "smape_pct": 2.0,
                "rmse": 2.0,
                "annual_reconcil_err_pct": np.nan,
                "jan_step_ratio": 1.0,
                "growth_distortion_pp": 0.2,
            },
            {
                "family": "passenger_demand",
                "experiment_type": "annual_disaggregation",
                "method": "uniform_baseline",
                "n_eval": 24,
                "smape_pct": 8.0,
                "rmse": 8.0,
                "annual_reconcil_err_pct": 0.01,
                "jan_step_ratio": 1.2,
                "growth_distortion_pp": 0.5,
            },
        ]
    )

    decision = select_best_methods_from_validation(rows)[
        ("passenger_demand", "annual_disaggregation")
    ]
    assert decision.selected_method == "uniform_baseline"


def test_annual_method_selection_uses_worst_reconciliation_scenario() -> None:
    rows = pd.DataFrame(
        [
            {
                "family": "passenger_demand",
                "experiment_type": "annual_disaggregation",
                "method": "proportional_disaggregation",
                "n_eval": 12,
                "smape_pct": 10.0,
                "rmse": 10.0,
                "annual_reconcil_err_pct": 0.01,
                "jan_step_ratio": 1.8,
                "growth_distortion_pp": 2.0,
            },
            {
                "family": "passenger_demand",
                "experiment_type": "annual_disaggregation",
                "method": "proportional_disaggregation",
                "n_eval": 12,
                "smape_pct": 10.0,
                "rmse": 10.0,
                "annual_reconcil_err_pct": 0.09,
                "jan_step_ratio": 1.8,
                "growth_distortion_pp": 2.0,
            },
            {
                "family": "passenger_demand",
                "experiment_type": "annual_disaggregation",
                "method": "denton_cholette_neutral",
                "n_eval": 24,
                "smape_pct": 10.2,
                "rmse": 10.2,
                "annual_reconcil_err_pct": 0.01,
                "jan_step_ratio": 1.0,
                "growth_distortion_pp": 1.0,
            },
        ]
    )

    decision = select_best_methods_from_validation(rows)[
        ("passenger_demand", "annual_disaggregation")
    ]
    assert decision.selected_method == "denton_cholette_neutral"
    assert decision.adopt_change is False

def test_reconstruction_metrics_reject_mismatched_prediction_lengths() -> None:
    with pytest.raises(ValueError, match="même longueur"):
        compute_reconstruction_metrics(np.array([1.0, 2.0]), np.array([1.0]))


def test_reconstruction_metrics_reject_invalid_mask_and_calendar_vectors() -> None:
    with pytest.raises(ValueError, match="eval_mask"):
        compute_reconstruction_metrics(
            np.array([1.0, 2.0]),
            np.array([1.0, 2.0]),
            eval_mask=np.array([True]),
        )

    with pytest.raises(ValueError, match="years et months"):
        compute_reconstruction_metrics(
            np.array([1.0, 2.0]),
            np.array([1.0, 2.0]),
            years=np.array([2020, 2020]),
            months=np.array([1]),
        )

    with pytest.raises(ValueError, match="months"):
        compute_reconstruction_metrics(
            np.array([1.0, 2.0]),
            np.array([1.0, 2.0]),
            years=np.array([2020, 2020]),
            months=np.array([1, 13]),
        )


def test_reconstruction_metrics_reject_unknown_constraint_type() -> None:
    with pytest.raises(ValueError, match="constraint_type"):
        compute_reconstruction_metrics(
            np.array([1.0]),
            np.array([1.0]),
            constraint_type="unknown",
        )

def test_method_selection_validation_n_excludes_unscored_rows() -> None:
    rows = _validation_rows()
    rows.loc[rows["method"] == "pchip", "n_eval"] = 20
    invalid = rows.iloc[[1]].copy()
    invalid["n_eval"] = 100
    invalid["smape_pct"] = np.nan
    rows = pd.concat([rows, invalid], ignore_index=True)

    decision = select_best_methods_from_validation(rows)[
        ("passenger_demand", "gap_masking")
    ]
    assert decision.selected_method == "pchip"
    assert decision.validation_n == 20

def test_reconstruction_annual_metrics_require_each_calendar_month_once() -> None:
    years = np.full(12, 2020)
    months = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11])
    metrics = compute_reconstruction_metrics(
        np.ones(12),
        np.full(12, 2.0),
        years=years,
        months=months,
    )

    assert metrics["annual_reconcil_err_pct"] is None
    assert metrics["seasonal_distortion_pp"] is None

def test_reconstruction_annual_error_reports_worst_complete_year() -> None:
    years = np.repeat([2020, 2021], 12)
    months = np.tile(np.arange(1, 13), 2)
    actual = np.ones(24)
    predicted = np.concatenate([np.ones(12), np.full(12, 2.0)])

    metrics = compute_reconstruction_metrics(
        actual,
        predicted,
        years=years,
        months=months,
    )

    assert metrics["annual_reconcil_err_pct"] == 100.0

def test_reconciled_trajectories_do_not_reconcile_duplicate_month_years() -> None:
    from src.reconstruction.uncertainty import generate_reconciled_trajectories

    years = np.full(12, 2020)
    months = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11])
    central = np.arange(1.0, 13.0)
    trajectories = generate_reconciled_trajectories(
        central,
        years,
        months,
        np.array([0.01, -0.01, 0.02, -0.02]),
        annual_targets={2020: 1000.0},
        n_trajectories=3,
    )

    assert trajectories.shape == (3, 12)
    assert not np.allclose(trajectories.sum(axis=1), 1000.0)


def test_reconciled_trajectories_reject_mismatched_calendar_lengths() -> None:
    from src.reconstruction.uncertainty import generate_reconciled_trajectories

    with pytest.raises(ValueError, match="même longueur"):
        generate_reconciled_trajectories(
            np.array([1.0, 2.0]),
            np.array([2020]),
            np.array([1, 2]),
            np.array([0.01, -0.01, 0.02, -0.02]),
        )

def test_reconciled_trajectories_preserve_targets_with_sparse_residuals() -> None:
    from src.reconstruction.uncertainty import generate_reconciled_trajectories

    years = np.full(12, 2020)
    months = np.arange(1, 13)
    central = np.arange(1.0, 13.0)
    trajectories = generate_reconciled_trajectories(
        central,
        years,
        months,
        np.array([0.01, -0.01, 0.02]),
        annual_targets={2020: 120.0},
        n_trajectories=3,
    )

    assert trajectories.shape == (3, 12)
    assert np.allclose(trajectories.sum(axis=1), 120.0, atol=1e-8)


def test_reconciled_trajectories_reject_non_integer_trajectory_count() -> None:
    from src.reconstruction.uncertainty import generate_reconciled_trajectories

    with pytest.raises(ValueError, match="n_trajectories"):
        generate_reconciled_trajectories(
            np.array([1.0]),
            np.array([2020]),
            np.array([1]),
            np.array([0.01, -0.01, 0.02, -0.02]),
            n_trajectories=1.5,
        )

