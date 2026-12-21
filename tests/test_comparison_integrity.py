"""Regression tests ensuring the comparison report verifies the production CSV hash."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.reconstruction.comparison import (
    _check_change_log_traceability,
    _check_tcsp_sr_integrity,
    _count_physical_observations,
    _check_uncertainty_metadata,
    _check_unvalidated_metadata,
    compare_original_vs_candidate,
)
from src.reconstruction.provenance import ORIGINAL_CSV_SHA256

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_CSV = ROOT / "mobilite_casa_settat_final.csv"


@pytest.fixture(scope="module")
def production_df() -> pd.DataFrame:
    return pd.read_csv(PRODUCTION_CSV, low_memory=False)


def _compare_same_dataset(df: pd.DataFrame, **kwargs):
    metadata = pd.DataFrame(columns=["Uncertainty_Lower", "Original_Status"])
    change_log = pd.DataFrame(columns=["Indicator"])
    validation = {"results_df": pd.DataFrame()}
    return compare_original_vs_candidate(df, df.copy(), metadata, change_log, validation, **kwargs)


def _integrity_criterion(result: dict) -> bool:
    return next(ok for name, ok in result["criteria"] if name.startswith("2."))


def test_comparison_does_not_assume_csv_integrity_without_hash_verification(production_df) -> None:
    result = _compare_same_dataset(production_df)

    assert result["original_file_check"]["immutable"] is False
    assert _integrity_criterion(result) is False


def test_comparison_passes_csv_integrity_only_after_matching_sha256(production_df) -> None:
    result = _compare_same_dataset(
        production_df,
        original_csv_path=PRODUCTION_CSV,
        expected_original_sha256=ORIGINAL_CSV_SHA256,
    )

    assert result["original_file_check"]["immutable"] is True
    assert _integrity_criterion(result) is True


def test_unvalidated_metadata_requires_explicit_preservation_or_derived_reason() -> None:
    metadata = pd.DataFrame(
        [
            {
                "Original_Value": 100.0,
                "Reconstructed_Value": 100.0,
                "Original_Status": "Interpolee",
                "Candidate_Status": "Interpolee",
                "Validation_Status": "Non validée — valeur originale conservée",
                "Change_Reason": "Conservée à l'identique",
            },
            {
                "Original_Value": 200.0,
                "Reconstructed_Value": 220.0,
                "Original_Status": "Mixte_Reelle_Estimee",
                "Candidate_Status": "Mixte_Reelle_Estimee",
                "Validation_Status": "Non validée — ajustement dérivé cohérent",
                "Change_Reason": "Ajustement dérivé cohérent avec le flux primaire réconcilié",
            },
        ]
    )

    assert _check_unvalidated_metadata(metadata) is True


def test_unvalidated_metadata_rejects_unjustified_value_changes() -> None:
    metadata = pd.DataFrame(
        [
            {
                "Original_Value": 100.0,
                "Reconstructed_Value": 110.0,
                "Original_Status": "Interpolee",
                "Candidate_Status": "Interpolee",
                "Validation_Status": "Non validée — valeur originale conservée",
                "Change_Reason": "Aucune justification",
            }
        ]
    )

    assert _check_unvalidated_metadata(metadata) is False


def test_unvalidated_metadata_rejects_status_promotion() -> None:
    metadata = pd.DataFrame(
        [
            {
                "Original_Value": 100.0,
                "Reconstructed_Value": 100.0,
                "Original_Status": "Interpolee",
                "Candidate_Status": "Reelle_Officielle",
                "Validation_Status": "Non validée — valeur originale conservée",
                "Change_Reason": "Conservée à l'identique",
            }
        ]
    )

    assert _check_unvalidated_metadata(metadata) is False


def test_change_log_traceability_requires_unique_documented_metadata_links() -> None:
    metadata = pd.DataFrame(
        [
            {
                "Date": "2024-01",
                "Segment": "Tramway_Casa",
                "Zone": "Casablanca",
                "Indicator": "Voyageurs_Mois",
                "Reconstruction_Method": "Denton-Cholette",
                "Change_Reason": "Réconciliation annuelle",
            },
            {
                "Date": "2024-01",
                "Segment": "Tramway_Casa",
                "Zone": "Casablanca",
                "Indicator": "Valeur_Officielle",
                "Reconstruction_Method": "",
                "Change_Reason": "",
            },
        ]
    )
    change_log = pd.DataFrame(
        [
            {
                "Date": "2024-01",
                "Segment": "Tramway_Casa",
                "Zone": "Casablanca",
                "Indicator": "Voyageurs_Mois",
                "Method": "Denton-Cholette",
                "Reason": "Réconciliation annuelle",
            }
        ]
    )

    assert _check_change_log_traceability(metadata, change_log) is True
    assert _check_change_log_traceability(metadata, change_log.iloc[0:0]) is False

    unmatched = change_log.copy()
    unmatched.loc[0, "Date"] = "2024-02"
    assert _check_change_log_traceability(metadata, unmatched) is False


def test_uncertainty_metadata_requires_ordered_documented_intervals() -> None:
    valid = pd.DataFrame(
        {
            "Reconstructed_Value": [100.0],
            "Uncertainty_Lower": [80.0],
            "Uncertainty_Upper": [120.0],
            "Calibration_Method": ["Bootstrap empirique par blocs"],
        }
    )
    assert _check_uncertainty_metadata(valid) is True

    reversed_bounds = valid.copy()
    reversed_bounds.loc[0, "Uncertainty_Lower"] = 130.0
    assert _check_uncertainty_metadata(reversed_bounds) is False

    undocumented = valid.copy()
    undocumented.loc[0, "Calibration_Method"] = "Indisponible (non calibrable)"
    assert _check_uncertainty_metadata(undocumented) is False


def test_uncertainty_metadata_rejects_arbitrary_fixed_width_intervals() -> None:
    metadata = pd.DataFrame(
        {
            "Reconstructed_Value": [100.0],
            "Uncertainty_Lower": [90.0],
            "Uncertainty_Upper": [110.0],
            "Calibration_Method": ["Intervalle arbitraire ±10%"],
        }
    )

    assert _check_uncertainty_metadata(metadata) is False


def test_tcsp_sr_criterion_requires_complete_monthly_coverage_and_sr_data() -> None:
    months = pd.date_range("2025-01-01", periods=12, freq="MS")
    rows = []
    for segment in ("Tramway_Casa", "Busway_Casa", "TCSP_Casa_Combine"):
        for date in months:
            rows.append(
                {
                    "Segment": segment,
                    "Annee": 2025,
                    "Mois": date.month,
                    "Voyageurs_Mois": 100.0,
                }
            )
    rows.append(
        {
            "Segment": "Securite_Routiere",
            "Annee": 2020,
            "Mois": 1,
            "Voyageurs_Mois": np.nan,
            "Nombre_Accidents": 10,
        }
    )
    frame = pd.DataFrame(rows)
    physical = {"tcsp_2025_max_monthly_error": 0.0, "sr_non_integer_annual_sums": 0}

    assert _check_tcsp_sr_integrity(frame, physical) is True
    assert _check_tcsp_sr_integrity(frame.iloc[:-1], physical) is False
    assert _check_tcsp_sr_integrity(frame, {"tcsp_2025_max_monthly_error": None, "sr_non_integer_annual_sums": 0}) is False


def test_physical_observation_counter_uses_native_indicator_rows() -> None:
    frame = pd.DataFrame(
        {
            "Segment": ["Tramway_Casa", "Bus_Casa"],
            "Voyageurs_Mois": [100.0, 200.0],
        }
    )

    assert _count_physical_observations(frame) >= 1
    assert _count_physical_observations(pd.DataFrame()) == 0

def test_step_jump_metrics_do_not_bridge_missing_months() -> None:
    from src.reconstruction.comparison import _step_jump_metrics

    dates = pd.date_range("2020-01-01", periods=15, freq="MS").delete(7)
    serial = dates.year * 12 + dates.month
    # A skipped month creates a 21% two-month change, which must not be treated as MoM.
    values = 100.0 * (1.1 ** (serial - serial[0]))
    frame = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m"),
            "Annee": dates.year,
            "Mois": dates.month,
            "Segment": "Tramway_Casa",
            "Zone": "Casablanca",
            "Voyageurs_Mois": values,
        }
    )

    jan_mean, other_mean, ratio = _step_jump_metrics(
        frame, "Tramway_Casa", "Casablanca", "Voyageurs_Mois"
    )

    assert jan_mean is not None
    assert other_mean is not None
    assert ratio is not None
    assert np.isclose(other_mean, 10.0, atol=0.02)
    assert np.isclose(ratio, 1.0, atol=0.02)

