"""
Design System centralisé — Mobility Insights Casablanca–Settat.

Centralise tous les tokens visuels (couleurs, modes de transport, statuts de fiabilité,
palettes séquentielles/divergentes/catégorielles, typographie, espacements et rayons)
et injecte la feuille de style `assets/styles.css`.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]
STYLES_PATH = BASE_DIR / "assets" / "styles.css"

COLORS = {
    "navy": "#132F3E",
    "navy_soft": "#1B4154",
    "teal": "#246A83",
    "teal_hover": "#1D566A",
    "teal_soft": "#EAF3F6",
    "amber": "#D69E36",
    "amber_soft": "#FBF6E9",
    "amber_border": "#E8D7AA",
    "canvas": "#F4F7F6",
    "surface": "#FFFFFF",
    "surface_subtle": "#F8FBFA",
    "ink": "#1E3A47",
    "muted": "#4B646D",
    "border": "#D6E2DF",
    "border_strong": "#B9CCC7",
    "error": "#C2553E",
    "coral": "#C2553E",
    "success": "#2E8B57",
    "emerald": "#2E8B57",
    "steel": "#6B7FA3",
    "plum": "#9A789A",
    "slate": "#5B6F7D",
    "slate_light": "#7D919E",
    "grid": "#E6EEEC",
}

# Alias de compatibilité ascendante avec les modules existants
THEME = COLORS

# Couleurs sémantiques constantes pour chaque mode / segment sur toute l'application
MODE_COLORS = {
    "Tramway de Casablanca": "#0F766E",
    "Busway de Casablanca": "#2E8B57",
    "TCSP Combiné (Tramway + Busway)": "#0B534D",
    "Bus Urbain (M'dina Bus / Casabus)": "#236B8E",
    "Taxis de Casablanca": "#B87D14",
    "Train TNR Casa–Settat": "#C97A1D",
    "Train Régional ONCF (Gares)": "#A85E1B",
    "Autoroutes A3–A31": "#C2553E",
    "Trafic Routier Régional (Postes)": "#9B4431",
    "Train National ONCF (Benchmark)": "#5B6F7D",
    "Autoroutes Nationales ADM (Benchmark)": "#7D919E",
    "Parc Automobile & Immatriculations": "#2D5A82",
    "Réseau Routier Classé": "#4E6A82",
    "Sécurité Routière": "#B93D28",
    "Contexte Démographique (RGPH)": "#26633D",
    "Contexte Économique & IPC": "#6D5499",
}

STATUS_COLORS = {
    "Réelle officielle": "#246A83",
    "Calculée sur données réelles": "#48A6A6",
    "Mixte (bilan réel + désagrégation)": "#6B7FA3",
    "Interpolée (intercensitaire / série)": "#D69E36",
    "Estimée par modèle calibré": "#9A789A",
    "Non renseigné": "#7D919E",
}

PALETTE_CATEGORICAL = [
    "#246A83",
    "#48A6A6",
    "#D69E36",
    "#6B7FA3",
    "#9A789A",
    "#2E8B57",
    "#C2553E",
    "#132F3E",
    "#7D919E",
    "#B87D14",
]

PALETTE_SEQUENTIAL = ["#EAF3F6", "#B8D6E0", "#78B6C5", "#246A83", "#132F3E"]
PALETTE_DIVERGING = [[0.0, "#C2553E"], [0.5, "#F8FAFC"], [1.0, "#246A83"]]

TYPOGRAPHY = {
    "font_family": "DM Sans, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif",
    "title_size": 15,
    "axis_title_size": 12,
    "tick_size": 11,
    "legend_size": 11,
}

SPACING = {"xs": 4, "sm": 8, "md": 16, "lg": 24, "xl": 32}
RADIUS = {"sm": 6, "md": 10, "lg": 12}


@st.cache_data(show_spinner=False, max_entries=2)
def _read_css_file(path_str: str, mtime_ns: int, size_bytes: int) -> str:
    _ = (mtime_ns, size_bytes)
    p = Path(path_str)
    return p.read_text(encoding="utf-8") if p.exists() else ""


def inject_global_styles() -> None:
    """Injecte une seule fois la feuille de style centralisée (invalidation auto si modifiée, MI-058)."""
    if not STYLES_PATH.exists():
        return
    st_info = STYLES_PATH.stat()
    css = _read_css_file(str(STYLES_PATH), st_info.st_mtime_ns, st_info.st_size)
    if css:
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
