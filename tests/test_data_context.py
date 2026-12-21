"""Tests for strict dataset schema, date parsing and invalid-row quarantine."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from ui.data_context import validate_mobility_dataframe


def _minimal_frame(dates: list[str]) -> pd.DataFrame:
    n = len(dates)
    return pd.DataFrame(
        {
            "Date": dates,
            "Annee": [2020] * n,
            "Segment": [f"Segment_{i}" for i in range(n)],
            "Zone": [f"Zone_{i}" for i in range(n)],
            "Statut_Donnee": ["Interpolee"] * n,
            "Voyageurs_Mois": [10.0] * n,
            "Usagers_ou_Vehicules_Jour_Estime": [20.0] * n,
        }
    )


def test_validate_dataframe_parses_mixed_dates_without_inference_warning() -> None:
    frame = _minimal_frame(["2020-01", "2020-02-15", "15/03/2020", "date-invalide"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validated, report = validate_mobility_dataframe(frame)

    assert len(validated) == 3
    assert validated["Date"].notna().all()
    assert validated["Date"].dt.month.tolist() == [1, 2, 3]
    assert report["quarantined_invalid_date"] == 1
    assert not any("Could not infer format" in str(w.message) for w in caught)


def test_validate_dataframe_quarantines_infinite_and_overflow_numeric_values() -> None:
    frame = _minimal_frame(["2020-01", "2020-02", "2020-03"])
    frame["Voyageurs_Mois"] = [100.0, np.inf, 1e16]

    validated, report = validate_mobility_dataframe(frame)

    assert len(validated) == 3
    assert validated["Voyageurs_Mois"].iloc[0] == 100.0
    assert validated["Voyageurs_Mois"].iloc[1:].isna().all()
    assert report["non_finite_numeric_cells"] == 1
    assert report["overflow_numeric_cells"] == 1


def test_validate_dataframe_rejects_missing_required_columns_and_duplicate_keys() -> None:
    missing = _minimal_frame(["2020-01"]).drop(columns=["Zone"])
    with pytest.raises(ValueError, match="Schéma CSV invalide"):
        validate_mobility_dataframe(missing)

    duplicate = _minimal_frame(["2020-01", "2020-01"])
    duplicate.loc[1, "Segment"] = duplicate.loc[0, "Segment"]
    duplicate.loc[1, "Zone"] = duplicate.loc[0, "Zone"]
    with pytest.raises(ValueError, match="Clés composites"):
        validate_mobility_dataframe(duplicate)
