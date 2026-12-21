"""
Bibliothèque de composants UI réutilisables — Mobility Insights Casablanca–Settat.

Fournit des composants standardisés et accessibles :
  - page_header (fil d'Ariane, titre, objectif analytique, badges contexte)
  - section_header / section_intro
  - kpi_row / kpi_card (libellé, valeur, unité, période, fiabilité, variation valide)
  - insight_card
  - reliability_banner
  - methodological_note / callout
  - source_caption
  - empty_state
  - export_csv_button
  - page_footer
"""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st


def page_header(
    category: str,
    title: str,
    objective: str,
    period_str: str | None = None,
    n_obs: int | None = None,
    official_anchored_pct: float | None = None,
    extra_chips: list[tuple[str, str]] | None = None,
) -> None:
    """Affiche un en-tête de page institutionnel uniforme avec fil d'Ariane et contexte."""
    chips_html = []
    if period_str:
        chips_html.append(f'<span class="mi-chip mi-chip-teal">Période : {html.escape(period_str)}</span>')
    if n_obs is not None:
        obs_fmt = f"{n_obs:,}".replace(",", " ")
        chips_html.append(f'<span class="mi-chip">{obs_fmt} observations</span>')
    if official_anchored_pct is not None:
        tone_cls = "mi-chip-teal" if official_anchored_pct >= 60.0 else "mi-chip-amber"
        chips_html.append(f'<span class="mi-chip {tone_cls}">Ancrage bilans &amp; réel : {official_anchored_pct:.1f} %</span>')
    for chip_text, chip_cls in extra_chips or []:
        chips_html.append(f'<span class="mi-chip {html.escape(chip_cls)}">{html.escape(chip_text)}</span>')

    chips_block = f'<div class="mi-context-chips">{"".join(chips_html)}</div>' if chips_html else ""
    st.html(
        f"""
        <div class="mi-page-header">
            <div class="mi-breadcrumb">{html.escape(category)}</div>
            <div class="mi-page-title">{html.escape(title)}</div>
            <p class="mi-page-objective">{html.escape(objective)}</p>
            {chips_block}
        </div>
        """
    )


def section_header(title: str, subtitle: str = "") -> None:
    """Affiche un titre de sous-section hiérarchisé sans surcharge visuelle."""
    sub_html = f'<p class="mi-section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.html(
        f"""
        <div class="mi-section-header">
            <div class="mi-section-title">{html.escape(title)}</div>
            {sub_html}
        </div>
        """
    )


def section_intro(text: str) -> None:
    """Compatibilité avec les modules existants (ex. Section 09 SIG)."""
    st.markdown(f'<p class="mi-section-sub" style="margin-bottom:0.75rem;">{html.escape(text)}</p>', unsafe_allow_html=True)


def kpi_row(items: list[dict[str, Any]]) -> None:
    """
    Affiche une grille uniforme de cartes KPI responsives.
    Chaque élément supporte : label, value, unit, period, reliability, delta, delta_tone, tone.
    """
    if not items:
        return
    cards = []
    for it in items:
        tone = str(it.get("tone", "default"))
        tone_cls = f"tone-{tone}" if tone in ("teal", "amber", "success", "error") else ""
        label = html.escape(str(it.get("label", "")))
        value = html.escape(str(it.get("value", "—")))
        unit = html.escape(str(it.get("unit", "")))
        unit_html = f'<span class="mi-kpi-unit">{unit}</span>' if unit else ""

        delta_html = ""
        delta = it.get("delta")
        if delta is not None and str(delta).strip() != "":
            d_tone = str(it.get("delta_tone", "neu"))
            delta_html = f'<div class="mi-kpi-delta {html.escape(d_tone)}">{html.escape(str(delta))}</div>'

        meta_parts = []
        if it.get("period"):
            meta_parts.append(html.escape(str(it["period"])))
        if it.get("reliability"):
            meta_parts.append(html.escape(str(it["reliability"])))
        meta_html = f'<div class="mi-kpi-meta">{" · ".join(meta_parts)}</div>' if meta_parts else ""

        cards.append(
            f"""
            <div class="mi-kpi-card {tone_cls}">
                <div>
                    <div class="mi-kpi-label">{label}</div>
                    <div class="mi-kpi-value-row">
                        <span class="mi-kpi-value">{value}</span>
                        {unit_html}
                    </div>
                    {delta_html}
                </div>
                {meta_html}
            </div>
            """
        )

    st.html(f'<div class="mi-kpi-grid">{"".join(cards)}</div>')


def insight_card(
    title: str,
    body: str,
    category: str = "",
    meta: str = "",
    tone: str = "teal",
) -> None:
    """Carte de constat analytique sobre et structurée."""
    tone_cls = f"tone-{tone}" if tone in ("amber", "error", "navy") else ""
    cat_html = f'<div class="mi-insight-cat">{html.escape(category)}</div>' if category else ""
    meta_html = f'<div class="mi-insight-meta">{html.escape(meta)}</div>' if meta else ""
    st.html(
        f"""
        <div class="mi-insight-card {tone_cls}">
            {cat_html}
            <div class="mi-insight-title">{html.escape(title)}</div>
            <div class="mi-insight-body">{html.escape(body)}</div>
            {meta_html}
        </div>
        """
    )


def callout_box(title: str, text: str, warning: bool = False) -> None:
    cls = "mi-callout mi-callout-warn" if warning else "mi-callout"
    st.html(f'<div class="{cls}"><strong>{html.escape(title)} :</strong> {html.escape(text)}</div>')


def reliability_banner(df_subset: pd.DataFrame, extra_note: str = "") -> dict[str, float]:
    """Affiche un bandeau accessible résumant la composition de fiabilité d'un sous-ensemble."""
    if df_subset is None or df_subset.empty:
        return {"official_pct": 0.0, "mixed_pct": 0.0, "estimated_pct": 0.0, "anchored_pct": 0.0}

    n = len(df_subset)
    st_col = df_subset["Statut_Donnee"].fillna("").astype(str).str.strip()
    off_pct = float(st_col.isin(["Reelle_Officielle", "Calculee_Donnees_Reelles"]).mean() * 100.0)
    mix_pct = float((st_col == "Mixte_Reelle_Estimee").mean() * 100.0)
    est_pct = float(st_col.isin(["Interpolee", "Estimee_Modele"]).mean() * 100.0)
    anchored_pct = off_pct + mix_pct

    n_sources = int(df_subset["Source_Reference"].dropna().nunique()) if "Source_Reference" in df_subset.columns else 0
    note_txt = f" · {html.escape(extra_note)}" if extra_note else ""
    st.html(
        f"""
        <div class="mi-reliability-bar">
            <div class="mi-rel-pills">
                <span class="mi-rel-pill official">Officielles / calculées : {off_pct:.1f} %</span>
                <span class="mi-rel-pill mixed">Mixtes (bilans réels) : {mix_pct:.1f} %</span>
                <span class="mi-rel-pill estimated">Interpolées / modélisées : {est_pct:.1f} %</span>
            </div>
            <div><strong>{n:,}</strong> obs. · <strong>{n_sources}</strong> source(s){note_txt}</div>
        </div>
        """.replace(",", " ")
    )
    return {
        "official_pct": round(off_pct, 1),
        "mixed_pct": round(mix_pct, 1),
        "estimated_pct": round(est_pct, 1),
        "anchored_pct": round(anchored_pct, 1),
    }


def methodological_note(title: str, body_markdown: str, expanded: bool = False) -> None:
    """Encart pliable pour les précisions méthodologiques sans encombrer les résultats clés."""
    with st.expander(title, expanded=expanded):
        st.markdown(body_markdown)


def source_caption(sources: str, limitations: str = "") -> None:
    text = f"**Sources :** {sources}"
    if limitations:
        text += f" · **Limites :** {limitations}"
    st.caption(text)


def empty_state(title: str, guidance: str) -> None:
    """État vide uniforme et actionnable lorsque les filtres ne retournent aucune observation."""
    st.html(
        f"""
        <div class="mi-empty-state">
            <div class="mi-empty-title">{html.escape(title)}</div>
            <p class="mi-empty-desc">{html.escape(guidance)}</p>
        </div>
        """
    )


def export_csv_button(
    df_out: pd.DataFrame,
    filename: str,
    label: str = "Exporter les données (CSV)",
    key: str = "",
) -> None:
    if df_out is None or df_out.empty:
        return
    csv_bytes = df_out.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label=label,
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        key=key or f"export_{filename}",
    )


def page_footer(min_year: int = 1960, max_year: int = 2026) -> None:
    st.html(
        f"""
        <div class="mi-footer">
            <div><strong>MOBILITY INSIGHTS — CASABLANCA–SETTAT</strong> · Plateforme d'intelligence territoriale &amp; statistique</div>
            <div>Base consolidée {min_year}–{max_year} · 16 segments · 48 variables · 18 références documentaires</div>
        </div>
        """
    )
