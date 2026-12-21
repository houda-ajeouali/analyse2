"""Tests de non-régression pour la refonte UI/UX multipage, filtres partagés et composants."""

from __future__ import annotations

import py_compile
from pathlib import Path

import pandas as pd
import pytest

from ui.chart_theme import (
    apply_plotly_theme,
    compute_transport_comparison,
    format_number,
    positive_mean,
    safe_pct_change,
)
from ui.data_context import DATA_FILE, OFFICIAL_SOURCES_RECORDS, load_mobility_dataset
from ui.filters import apply_global_filters, get_period_presets
from ui.navigation import ACTIVE_PAGES, get_page_spec_by_url
from ui.theme import COLORS, MODE_COLORS, STATUS_COLORS, STYLES_PATH

ROOT = Path(__file__).resolve().parents[1]


def test_navigation_structure_and_no_empty_future_pages() -> None:
    # Exactement 14 pages actives numérotées séquentiellement de 01 à 14 (aucun module réservé non implémenté)
    assert len(ACTIVE_PAGES) == 14
    expected_codes = [f"{i:02d}" for i in range(1, 15)]
    assert [p.code for p in ACTIVE_PAGES] == expected_codes

    import ui.navigation as nav_mod
    assert not hasattr(nav_mod, "RESERVED_FUTURE_MODULES")

    categories = [p.category for p in ACTIVE_PAGES]
    for expected_cat in [
        "PILOTAGE STRATÉGIQUE",
        "ANALYSE DES MOBILITÉS",
        "DATA SCIENCE & INTELLIGENCE PRÉDICTIVE",
        "AIDE À LA DÉCISION",
        "DONNÉES & TRANSPARENCE",
    ]:
        assert expected_cat in categories

    # Chaque script de page active existe réellement et compile sans erreur de syntaxe
    for spec in ACTIVE_PAGES:
        script_file = ROOT / spec.script_path
        assert script_file.exists(), f"Page manquante : {spec.script_path}"
        py_compile.compile(str(script_file), doraise=True)

    # Exactement une page par défaut (01 — Tableau de bord stratégique)
    defaults = [p for p in ACTIVE_PAGES if p.is_default]
    assert len(defaults) == 1
    assert defaults[0].code == "01"
    assert get_page_spec_by_url("tableau-de-bord").code == "01"


def test_design_system_tokens_and_stylesheet_exist() -> None:
    assert STYLES_PATH.exists()
    css = STYLES_PATH.read_text(encoding="utf-8")
    for token_hex in ["#132F3E", "#1B4154", "#246A83", "#48A6A6", "#D69E36", "#6B7FA3", "#9A789A", "#F4F7F6", "#FFFFFF", "#C2553E", "#2E8B57"]:
        assert token_hex in css
    for bp in ["@media (max-width: 1366px)", "@media (max-width: 768px)", "@media (max-width: 480px)"]:
        assert bp in css
    assert COLORS["navy"] == "#132F3E"
    assert COLORS["teal"] == "#246A83"
    assert COLORS["amber"] == "#D69E36"
    assert COLORS["steel"] == "#6B7FA3"
    assert COLORS["plum"] == "#9A789A"
    assert STATUS_COLORS["Réelle officielle"] == "#246A83"
    assert STATUS_COLORS["Interpolée (intercensitaire / série)"] == "#D69E36"
    assert len(MODE_COLORS) == 16


def test_dataset_immutability_and_shared_filters() -> None:
    df_a = load_mobility_dataset(str(DATA_FILE))
    df_b = load_mobility_dataset(str(DATA_FILE))
    assert len(df_a) == 6724
    assert df_a.equals(df_b)
    assert len(OFFICIAL_SOURCES_RECORDS) == 18

    presets = get_period_presets(int(df_a["Annee"].min()), int(df_a["Annee"].max()))
    assert len(presets) >= 4

    # Filtrage identique reproductible
    f1 = apply_global_filters(df_a, year_range=(2019, 2025), modes=["Tramway de Casablanca"], exclude_national=True)
    assert not f1.empty
    assert set(f1["Mode"].unique()) == {"Tramway de Casablanca"}
    assert f1["Annee"].min() >= 2019
    assert f1["Annee"].max() <= 2025

    # État vide propre si combinaison incompatible
    f_empty = apply_global_filters(df_a, year_range=(1960, 1965), modes=["Busway de Casablanca"])
    assert f_empty.empty


def test_ui_formatting_and_chart_theme() -> None:
    import plotly.express as px

    assert format_number(1234.56, 1) == "1 234.6"
    assert format_number(None) == "—"
    assert positive_mean(pd.Series([0, 0, 10, 20, None])) == pytest.approx(15.0)
    assert safe_pct_change(100.0, 125.0) == pytest.approx(25.0)
    assert safe_pct_change(0.0, 10.0) is None

    fig = px.line(pd.DataFrame({"x": [1, 2, 3], "y": [10, 20, 30]}), x="x", y="y", title="Test")
    styled = apply_plotly_theme(fig, height=380, subtitle="Sous-titre", source_note="Source HCP")
    assert styled.layout.height == 380
    assert styled.layout.paper_bgcolor == COLORS["surface"]


def test_transport_comparison_preserves_exact_analytics() -> None:
    df = load_mobility_dataset(str(DATA_FILE))
    comp = compute_transport_comparison(df, include_benchmarks=False)
    assert not comp.empty
    assert "Train National ONCF (Benchmark)" not in comp["Mode de transport"].values
    tram = comp[comp["Mode de transport"] == "Tramway de Casablanca"]
    assert not tram.empty
    assert tram["Temps moyen (min)"].iloc[0] == pytest.approx(26.67, abs=0.1)
