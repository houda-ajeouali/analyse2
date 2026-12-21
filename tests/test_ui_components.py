"""Tests unitaires des composants UI et des helpers de layout."""

from __future__ import annotations

import pandas as pd

import ui.components as components
from ui.layouts import compute_header_stats


def test_page_header_escapes_user_supplied_html(monkeypatch) -> None:
    rendered = []
    monkeypatch.setattr(components.st, "html", rendered.append)

    components.page_header(
        category="<script>alert(1)</script>",
        title="<img src=x onerror=alert(1)>",
        objective="Objectif & contexte",
        period_str="2020–2024",
        n_obs=1234,
        official_anchored_pct=42.5,
        extra_chips=[("<b>chip</b>", "mi-chip")],
    )

    html = rendered[0]
    assert "&lt;script&gt;" in html
    assert "&lt;img" in html
    assert "Objectif &amp; contexte" in html
    assert "1 234 observations" in html
    assert "&lt;b&gt;chip&lt;/b&gt;" in html
    assert html.count("&lt;img") == 1
    assert '<div class="mi-breadcrumb">&lt;script&gt;alert(1)&lt;/script&gt;</div>' in html


def test_kpi_and_insight_components_escape_dynamic_content(monkeypatch) -> None:
    rendered = []
    monkeypatch.setattr(components.st, "html", rendered.append)

    components.kpi_row(
        [
            {
                "label": "<b>Population</b>",
                "value": "7,3M <script>",
                "unit": "hab.",
                "delta": "<img>",
                "period": "2020–2024",
                "reliability": "Mixte",
                "tone": "success",
            }
        ]
    )
    components.insight_card("<svg>", "Texte <script>", category="Analyse", meta="Source", tone="amber")
    components.callout_box("Alerte", "<iframe>", warning=True)

    joined = "\n".join(rendered)
    assert "&lt;b&gt;Population&lt;/b&gt;" in joined
    assert "&lt;script&gt;" in joined
    assert "&lt;img&gt;" in joined
    assert "&lt;svg&gt;" in joined
    assert "&lt;iframe&gt;" in joined


def test_reliability_banner_returns_consistent_status_shares(monkeypatch) -> None:
    rendered = []
    monkeypatch.setattr(components.st, "html", rendered.append)
    frame = pd.DataFrame(
        {
            "Statut_Donnee": [
                "Reelle_Officielle",
                "Calculee_Donnees_Reelles",
                "Mixte_Reelle_Estimee",
                "Interpolee",
                "Estimee_Modele",
                None,
            ],
            "Source_Reference": ["A", "A", "B", "C", None, None],
        }
    )

    result = components.reliability_banner(frame, extra_note="<note>")

    assert result == {
        "official_pct": 33.3,
        "mixed_pct": 16.7,
        "estimated_pct": 33.3,
        "anchored_pct": 50.0,
    }
    normalized_html = " ".join(rendered[0].split())
    assert "<strong>6</strong> obs." in normalized_html
    assert "<strong>3</strong> source(s)" in normalized_html
    assert "&lt;note&gt;" in rendered[0]


def test_reliability_banner_empty_frame_returns_zero_shares() -> None:
    assert components.reliability_banner(pd.DataFrame()) == {
        "official_pct": 0.0,
        "mixed_pct": 0.0,
        "estimated_pct": 0.0,
        "anchored_pct": 0.0,
    }


def test_export_csv_button_skips_empty_frames_and_exports_utf8_sig(monkeypatch) -> None:
    captured = {}
    monkeypatch.setattr(components.st, "download_button", lambda **kwargs: captured.update(kwargs))

    components.export_csv_button(pd.DataFrame(), "empty.csv")
    assert captured == {}

    components.export_csv_button(
        pd.DataFrame({"ville": ["Casablanca"], "value": [1]}),
        "mobility.csv",
        key="export-mobility",
    )

    assert captured["file_name"] == "mobility.csv"
    assert captured["mime"] == "text/csv"
    assert captured["key"] == "export-mobility"
    assert captured["data"].startswith(b"\xef\xbb\xbf")
    assert "Casablanca" in captured["data"].decode("utf-8-sig")


def test_page_footer_uses_documentary_source_wording(monkeypatch) -> None:
    rendered = []
    monkeypatch.setattr(components.st, "html", rendered.append)

    components.page_footer()

    assert "18 références documentaires" in rendered[0]
    assert "18 sources officielles" not in rendered[0]


def test_compute_header_stats_handles_empty_and_mixed_statuses() -> None:
    assert compute_header_stats(pd.DataFrame()) == {
        "period_str": "—",
        "n_obs": 0,
        "anchored_pct": 0.0,
    }

    frame = pd.DataFrame(
        {
            "Annee": [2020, 2021, 2022, 2023],
            "Statut_Donnee": [
                "Reelle_Officielle",
                "Calculee_Donnees_Reelles",
                "Mixte_Reelle_Estimee",
                "Interpolee",
            ],
        }
    )
    assert compute_header_stats(frame) == {
        "period_str": "2020–2023",
        "n_obs": 4,
        "anchored_pct": 75.0,
    }
