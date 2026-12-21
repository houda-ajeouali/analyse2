"""Focused tests for deterministic reconstruction pipeline helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.reconstruction.pipeline import _apply_denton_to_block, _recompute_derived_transport_columns


def _monthly_block(statuses: list[str] | None = None) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=24, freq="MS")
    return pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m"),
            "Annee": dates.year,
            "Mois": dates.month,
            "Segment": "Tramway_Casa",
            "Zone": "Casablanca",
            "Statut_Donnee": statuses or ["Interpolee"] * 24,
            "Voyageurs_Mois": np.linspace(1000.0, 1800.0, 24),
        }
    )


def test_apply_denton_to_block_preserves_complete_annual_targets() -> None:
    candidate = _monthly_block()
    mask = pd.Series(True, index=candidate.index)
    targets_before = candidate.groupby("Annee")["Voyageurs_Mois"].sum().to_dict()

    result = _apply_denton_to_block(
        candidate,
        mask,
        "Voyageurs_Mois",
        constraint_type="sum",
        use_neutral_indicator=True,
        integer_valued=False,
    )

    assert set(result) == {2020, 2021}
    for year, target in targets_before.items():
        before, after = result[year]
        assert np.isclose(before, target, rtol=1e-12, atol=1e-10)
        assert np.isclose(after, target, atol=1e-5)
        assert np.isclose(
            candidate.loc[candidate["Annee"] == year, "Voyageurs_Mois"].sum(),
            target,
            atol=1e-5,
        )


def test_apply_denton_to_block_refuses_official_rows_without_mutating_data() -> None:
    statuses = ["Reelle_Officielle"] + ["Interpolee"] * 23
    candidate = _monthly_block(statuses)
    original = candidate.copy(deep=True)

    result = _apply_denton_to_block(
        candidate,
        pd.Series(True, index=candidate.index),
        "Voyageurs_Mois",
        integer_valued=False,
    )

    assert result == {}
    pd.testing.assert_frame_equal(candidate, original)


def test_apply_denton_to_block_does_not_modify_when_no_complete_year_exists() -> None:
    candidate = _monthly_block().iloc[:10].copy()
    original = candidate.copy(deep=True)

    result = _apply_denton_to_block(
        candidate,
        pd.Series(True, index=candidate.index),
        "Voyageurs_Mois",
        integer_valued=False,
    )

    assert result == {}
    pd.testing.assert_frame_equal(candidate, original)


def test_recompute_derived_passenger_columns_updates_only_reconstructed_rows() -> None:
    dates = pd.date_range("2024-01-01", periods=3, freq="MS")
    original = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m"),
            "Annee": dates.year,
            "Mois": dates.month,
            "Segment": "Tramway_Casa",
            "Zone": "Casablanca",
            "Statut_Donnee": ["Reelle_Officielle", "Interpolee", "Interpolee"],
            "Voyageurs_Mois": [3100.0, 2900.0, 3100.0],
            "Usagers_ou_Vehicules_Jour_Estime": [100.0, 100.0, 100.0],
            "Taux_Saturation_Pct": [50.0, 50.0, 50.0],
            "Indice_Frequentation_Base100": [100.0, 100.0, 100.0],
            "Variation_Mensuelle_Pct": [np.nan, -6.45, 6.90],
            "Variation_Annuelle_Pct": [np.nan, np.nan, np.nan],
        }
    )
    candidate = original.copy(deep=True)
    candidate.loc[1, "Voyageurs_Mois"] = 5800.0

    _recompute_derived_transport_columns(
        original,
        candidate,
        segment="Tramway_Casa",
        zone="Casablanca",
        primary_col="Voyageurs_Mois",
    )

    assert candidate.loc[0, "Usagers_ou_Vehicules_Jour_Estime"] == 100.0
    assert candidate.loc[0, "Taux_Saturation_Pct"] == 50.0
    assert candidate.loc[1, "Usagers_ou_Vehicules_Jour_Estime"] == 200.0
    assert candidate.loc[1, "Taux_Saturation_Pct"] == 100.0
    assert candidate.loc[1, "Indice_Frequentation_Base100"] == 200.0
    assert candidate.loc[1, "Variation_Mensuelle_Pct"] == round(100.0 * (5800 - 3100) / 3100, 2)
    assert candidate.loc[2, "Variation_Mensuelle_Pct"] == round(100.0 * (3100 - 5800) / 5800, 2)

def test_apply_denton_to_block_rejects_calendar_gaps_without_mutating_data() -> None:
    candidate = _monthly_block().drop(index=5).reset_index(drop=True)
    original = candidate.copy(deep=True)

    result = _apply_denton_to_block(
        candidate,
        pd.Series(True, index=candidate.index),
        "Voyageurs_Mois",
        integer_valued=False,
    )

    assert result == {}
    pd.testing.assert_frame_equal(candidate, original)


def test_apply_denton_to_block_rejects_duplicate_months_without_mutating_data() -> None:
    candidate = _monthly_block()
    candidate.loc[6, "Date"] = candidate.loc[5, "Date"]
    original = candidate.copy(deep=True)

    result = _apply_denton_to_block(
        candidate,
        pd.Series(True, index=candidate.index),
        "Voyageurs_Mois",
        integer_valued=False,
    )

    assert result == {}
    pd.testing.assert_frame_equal(candidate, original)

