"""Tests unitaires du système de filtres globaux persistants."""

from __future__ import annotations

import pandas as pd
import pytest

import ui.filters as filters


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Annee": [2020, 2021, 2022, 2023, 2024],
            "Famille": ["TC", "TC", "Rail", "Rail", "Road"],
            "Mode": ["Bus", "Bus", "Train", "Train", "Car"],
            "Zone": ["Casa", "Casa", "Settat", "Settat", "Berrechid"],
            "Statut_Label": ["Officielle", "Mixte", "Officielle", "Estimée", "Officielle"],
            "Mois": [1, 2, 3, 4, 5],
            "Est_Benchmark_National": [False, False, False, False, True],
        }
    )


def test_safe_year_bounds_handles_empty_missing_and_invalid_data() -> None:
    assert filters._safe_year_bounds(None) is None
    assert filters._safe_year_bounds(pd.DataFrame()) is None
    assert filters._safe_year_bounds(pd.DataFrame({"Other": [2020]})) is None
    assert filters._safe_year_bounds(pd.DataFrame({"Annee": ["x", None]})) is None
    assert filters._safe_year_bounds(pd.DataFrame({"Annee": [2024, "2020", None]})) == (2020, 2024)


def test_period_presets_are_clamped_to_available_years() -> None:
    presets = filters.get_period_presets(2020, 2024)
    assert list(presets.values())[0] == (2020, 2024)
    assert presets["Ère TCSP & mobilité moderne (2012–2024)"] == (2020, 2024)
    assert presets["Période récente & multimodalité (2019–2024)"] == (2020, 2024)
    assert presets["Focus quinquennal (2021–2025)"] == (2021, 2024)
    assert presets["Historique long terme (1960–2011)"] == (2020, 2020)
    assert filters.get_period_presets(2024, 2024) == {"Toute la base (2024–2024)": (2024, 2024)}


def test_init_filter_state_adopts_widget_values_and_clamps_years(monkeypatch, sample_df) -> None:
    state = {"mi_year_range": (2010, 2030), "mi_modes": ["Train"]}
    monkeypatch.setattr(filters.st, "session_state", state)

    filters.init_filter_state(sample_df)

    assert state["_gf_year_range"] == (2020, 2024)
    assert state["_gf_modes"] == ["Train"]
    assert state["_gf_families"] == []
    assert state["_gf_period_preset"] == "Toute la base (2020–2024)"


def test_init_filter_state_ignores_invalid_persisted_preset(monkeypatch, sample_df) -> None:
    state = {"_gf_period_preset": "Ancienne période", "_gf_year_range": [2021, 2023]}
    monkeypatch.setattr(filters.st, "session_state", state)

    filters.init_filter_state(sample_df)

    assert state["_gf_period_preset"] == "Toute la base (2020–2024)"
    assert state["_gf_year_range"] == (2021, 2023)


def test_reset_global_filters_restores_all_persistent_and_widget_values(monkeypatch, sample_df) -> None:
    state = {"_gf_modes": ["Train"], "mi_modes": ["Train"], "_gf_exclude_national": True}
    monkeypatch.setattr(filters.st, "session_state", state)

    filters.reset_global_filters(sample_df)

    assert state["_gf_year_range"] == (2020, 2024)
    assert state["mi_year_range"] == (2020, 2024)
    for field in ("families", "modes", "zones", "statuses", "months"):
        assert state[f"_gf_{field}"] == []
        assert state[f"mi_{field}"] == []
    assert state["_gf_exclude_national"] is False
    assert state["mi_exclude_national"] is False


def test_apply_global_filters_combines_all_dimensions_without_mutating_source(sample_df) -> None:
    original = sample_df.copy(deep=True)

    result = filters.apply_global_filters(
        sample_df,
        year_range=(2021, 2024),
        families=["Rail"],
        modes=["Train"],
        zones=["Settat"],
        statuses=["Officielle"],
        months=[3],
        exclude_national=True,
    )

    assert result.index.tolist() == [2]
    pd.testing.assert_frame_equal(sample_df, original)


def test_apply_global_filters_reads_persisted_state_and_handles_empty_inputs(monkeypatch, sample_df) -> None:
    state = {
        "_gf_year_range": (2023, 2024),
        "_gf_modes": ["Train"],
        "_gf_exclude_national": True,
    }
    monkeypatch.setattr(filters.st, "session_state", state)

    result = filters.apply_global_filters(sample_df)
    assert result.index.tolist() == [3]
    assert filters.apply_global_filters(None).empty
    empty = sample_df.iloc[0:0]
    assert filters.apply_global_filters(empty).empty


def test_apply_global_filters_tolerates_missing_optional_columns() -> None:
    frame = pd.DataFrame({"Annee": [2020, 2021, 2022], "value": [1, 2, 3]})
    result = filters.apply_global_filters(frame, year_range=(2021, 2022), modes=["Train"])
    assert result["value"].tolist() == [2, 3]


def test_preset_callback_updates_persisted_and_widget_year_range(monkeypatch) -> None:
    presets = {"Toute la base": (2000, 2024), "Période récente": (2019, 2024)}
    state = {"mi_period_preset": "Période récente"}
    monkeypatch.setattr(filters.st, "session_state", state)

    filters._on_preset_change(presets)

    assert state["_gf_period_preset"] == "Période récente"
    assert state["_gf_year_range"] == (2019, 2024)
    assert state["mi_year_range"] == (2019, 2024)


def test_active_filter_summary_reports_only_selected_dimensions(monkeypatch, sample_df) -> None:
    state = {
        "_gf_year_range": (2021, 2024),
        "_gf_families": ["Rail"],
        "_gf_modes": ["Train", "Bus", "Car"],
        "_gf_zones": ["Casa"],
        "_gf_statuses": ["Officielle"],
        "_gf_months": [1, 2],
        "_gf_exclude_national": True,
    }
    monkeypatch.setattr(filters.st, "session_state", state)

    summary = filters.get_active_filter_summary(sample_df)

    assert summary[0] == "Années : 2021–2024"
    assert "Familles : 1" in summary
    assert "Modes : Train, Bus…" in summary
    assert "Territoires : Casa" in summary
    assert "Statuts : 1" in summary
    assert "Mois : 2" in summary
    assert "Hors benchmarks nationaux" in summary
    assert filters.get_active_filter_summary(pd.DataFrame()) == ["Années : non disponibles"]
