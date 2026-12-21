"""Tests unitaires de la couche analytique dérivée non destructive."""
import numpy as np
import pandas as pd

from src.derived_layer import apply_derived_analytical_layer


def test_urbanization_recalculated_only_for_reconstructed_rows():
    raw = pd.DataFrame(
        {
            "Segment": ["Contexte_Demographique"] * 3,
            "Zone": ["A", "B", "C"],
            "Statut_Donnee": ["Interpolee", "Reelle_Officielle", "Interpolee"],
            "Population_Urbaine": [80.0, 80.0, 120.0],
            "Population_Totale": [100.0, 100.0, 100.0],
            "Taux_Urbanisation_Pct": [70.0, 70.0, 90.0],
        }
    )
    before = raw.copy(deep=True)
    derived, report = apply_derived_analytical_layer(raw, include_growth_helpers=False)

    assert derived.loc[0, "Taux_Urbanisation_Pct"] == 80.0
    assert derived.loc[1, "Taux_Urbanisation_Pct"] == 70.0
    assert derived.loc[2, "Taux_Urbanisation_Pct"] == 90.0
    assert report["urbanization_cells_recalculated"] == 1
    assert report["urbanization_official_cells_untouched"] == 1
    pd.testing.assert_frame_equal(raw, before)


def test_growth_helpers_use_exact_calendar_lags_and_preserve_source_columns():
    raw = pd.DataFrame(
        {
            "Segment": ["Tramway_Casa"] * 3,
            "Zone": ["Casa"] * 3,
            "Annee": [2024, 2024, 2025],
            "Mois": [1, 2, 1],
            "Voyageurs_Mois": [100.0, 110.0, 120.0],
            "Variation_Mensuelle_Pct": [999.0, 999.0, 999.0],
            "Variation_Annuelle_Pct": [888.0, 888.0, 888.0],
        }
    )
    derived, _ = apply_derived_analytical_layer(raw)
    assert np.isnan(derived.loc[0, "Variation_Mensuelle_Recalculee_Pct"])
    assert derived.loc[1, "Variation_Mensuelle_Recalculee_Pct"] == 10.0
    assert derived.loc[2, "Variation_Annuelle_Recalculee_Pct"] == 20.0
    assert (derived["Variation_Mensuelle_Pct"] == 999.0).all()
    assert (derived["Variation_Annuelle_Pct"] == 888.0).all()


def test_missing_columns_are_safe_and_empty_input_is_supported():
    result, report = apply_derived_analytical_layer(pd.DataFrame({"x": []}))
    assert result.empty
    assert report["urbanization_cells_recalculated"] == 0


def test_zero_or_inconsistent_denominators_are_not_recalculated():
    raw = pd.DataFrame(
        {
            "Population_Urbaine": [10.0, 120.0],
            "Population_Totale": [0.0, 100.0],
            "Taux_Urbanisation_Pct": [50.0, 90.0],
            "Statut_Donnee": ["Interpolee", "Interpolee"],
        }
    )
    result, report = apply_derived_analytical_layer(raw, include_growth_helpers=False)
    assert result["Taux_Urbanisation_Pct"].tolist() == [50.0, 90.0]
    assert report["urbanization_incompatible_rows"] == 1
