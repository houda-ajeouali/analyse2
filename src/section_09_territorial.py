"""
Section 09 — Cartographie territoriale et intelligence géographique (Interface Streamlit).

Intègre :
  - Carte interactive Folium (75 % largeur desktop) + panneau de filtres & infos (25 %)
  - 7 modes de visualisation (Infrastructures, Choroplèthe, Demande, Saturation, Sécurité, Démographie, Multimodal)
  - 4 fonds de carte, recherche géographique, plein écran, clustering, couches indépendantes, conservation zoom/centre
  - Analyse spatiale métrique (UTM 29N EPSG:32629) : densités & buffers 400m / 500m / 800m (vol d'oiseau)
  - Comparaison territoriale Plotly, registre des sources & préservation intégrale des contributions du groupe.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import html

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.pedestrian_accessibility import (
    accessibility_methodology,
    compute_station_accessibility,
    load_pedestrian_graph,
)
from src.geo_loader import (
    get_layer_availability,
    load_all_layers,
    load_geo_sources,
    load_territory_mapping,
)
from src.geo_processing import (
    GEO_INDICATORS,
    compute_accessibility_buffers,
    compute_corridor_and_network_metrics,
    compute_province_indicator_table,
    compute_spatial_analytics,
    filter_infrastructure_by_year,
)
from src.geo_validation import validate_all_layers, validate_csv_geo_join
from src.geo_visualization import (
    BASEMAPS,
    DEFAULT_CENTER,
    DEFAULT_ZOOM,
    VIZ_MODES,
    build_gis_map,
    build_infrastructure_distribution_chart,
    build_territory_ranking_chart,
)

MONTH_LABELS_FR = {
    0: "Tous les mois",
    1: "Janvier",
    2: "Février",
    3: "Mars",
    4: "Avril",
    5: "Mai",
    6: "Juin",
    7: "Juillet",
    8: "Août",
    9: "Septembre",
    10: "Octobre",
    11: "Novembre",
    12: "Décembre",
}


def _fmt_int(val: int | float) -> str:
    return f"{int(round(val)):,}".replace(",", " ")


def _default_layers_for_mode(viz_mode: str) -> dict[str, bool]:
    base = {
        "region": True,
        "provinces": True,
        "municipalities": False,
        "tramway_routes": False,
        "tramway_stations": False,
        "busway_routes": False,
        "busway_stations": False,
        "railway_routes": False,
        "railway_stations": False,
        "highways": False,
        "highway_nodes": False,
        "major_roads": False,
        "buffers": False,
    }
    if viz_mode == "Carte des infrastructures":
        base.update(
            {
                "tramway_routes": True,
                "tramway_stations": True,
                "busway_routes": True,
                "busway_stations": True,
                "railway_routes": True,
                "railway_stations": True,
                "highways": True,
            }
        )
    elif viz_mode == "Carte multimodale":
        base.update(
            {
                "tramway_routes": True,
                "tramway_stations": False,
                "busway_routes": True,
                "busway_stations": False,
                "railway_routes": True,
                "railway_stations": True,
                "highways": True,
                "major_roads": True,
            }
        )
    elif viz_mode == "Carte de saturation":
        base.update(
            {
                "tramway_routes": True,
                "busway_routes": True,
                "railway_routes": True,
                "highways": True,
            }
        )
    elif viz_mode == "Carte de la demande de mobilité":
        base.update(
            {
                "tramway_routes": True,
                "busway_routes": True,
                "railway_routes": True,
                "highways": True,
            }
        )
    elif viz_mode == "Carte de sécurité routière":
        base.update({"highways": True, "major_roads": False})
    return base


def _default_indicator_for_mode(viz_mode: str) -> str:
    if viz_mode == "Carte de sécurité routière":
        return "accidents"
    if viz_mode == "Carte démographique":
        return "population_density"
    if viz_mode == "Carte de la demande de mobilité":
        return "demande_jour"
    if viz_mode == "Carte de saturation":
        return "saturation"
    return "population"


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_spatial_tab_summary(spatial_year: int, spatial_month: int | None, _df_len: int) -> tuple[pd.DataFrame, dict, pd.DataFrame, dict]:
    """Met en cache les calculs spatiaux UTM 29N et les 3 rayons tampons (400/500/800 m) par (année, mois) (MI-063)."""
    layers = load_all_layers()
    provinces_gdf = layers.get("provinces")
    mapping_df = load_territory_mapping()
    from ui.data_context import load_mobility_dataset

    full_df = load_mobility_dataset()
    pop_gdf, _, pop_meta = compute_province_indicator_table(
        full_df,
        provinces_gdf,
        indicator_key="population",
        mapping_df=mapping_df,
        selected_year=spatial_year,
        selected_month=spatial_month,
        allow_year_fallback=True,
    )
    layers_for_sp = {
        k: filter_infrastructure_by_year(layers.get(k), spatial_year, selected_month=spatial_month)
        for k in (
            "tramway_routes",
            "tramway_stations",
            "busway_routes",
            "busway_stations",
            "railway_routes",
            "railway_stations",
            "highways",
            "major_roads",
        )
    }
    analytics_df, spatial_sum = compute_spatial_analytics(
        provinces_gdf,
        layers_for_sp,
        pop_joined_gdf=pop_gdf,
        selected_year=spatial_year,
    )
    buf_rows = []
    for rad in (400, 500, 800):
        _, bm = compute_accessibility_buffers(
            [layers_for_sp["tramway_stations"], layers_for_sp["busway_stations"], layers_for_sp["railway_stations"]],
            radius_m=rad,
            provinces_gdf=provinces_gdf,
        )
        buf_rows.append(
            {
                "Rayon euclidien (vol d'oiseau)": f"{rad} m",
                "Points d'arrêt OSM inclus": bm["station_count"],
                "Surface couverte région (km²)": bm["covered_area_km2"],
                "Part surface Préfecture de Casablanca (%)": bm["casablanca_area_share_pct"],
                "Projection métrique": bm["crs_used"],
            }
        )
    return analytics_df, spatial_sum, pd.DataFrame(buf_rows), pop_meta


def render_section_09_territorial(
    full_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    style_figure: Callable,
    render_plotly: Callable,
    render_dataframe: Callable,
    styled_table: Callable,
    section_intro: Callable,
    show_header: bool = True,
    show_group_tab: bool = True,
) -> None:
    """Point d'entrée UI complet de la Cartographie territoriale et intelligence géographique."""
    if show_header:
        st.divider()
        st.header("09 — Cartographie territoriale et intelligence géographique")
        section_intro(
            "Plateforme SIG interactive de la région Casablanca–Settat : limites administratives, "
            "réseaux de transport vérifiés (Tramway T1–T4, Busway BW1–BW2, Rail ONCF, Autoroutes ADM), "
            "indicateurs territoriaux connectés à la base consolidée et analyse spatiale métrique."
        )

    # Chargement local mis en cache (zéro appel API au runtime)
    layers_raw = load_all_layers()
    mapping_df = load_territory_mapping()
    sources_registry = load_geo_sources()
    provinces_gdf = layers_raw.get("provinces")
    muni_gdf = layers_raw.get("municipalities")

    has_geo = provinces_gdf is not None and not provinces_gdf.empty
    if not has_geo:
        st.warning(
            "Les couches géographiques locales (`data/geographic/`) ne sont pas encore générées. "
            "Exécutez `python scripts/collect_geographic_data.py` pour collecter les données OpenStreetMap vérifiées."
        )

    tab_labels = [
        "Carte interactive & Territoires",
        "Analyse spatiale & Accessibilité",
        "Sources SIG, Validation & Couverture",
    ]
    if show_group_tab:
        tab_labels.append("Contributions du groupe & Documents")
    tabs_created = st.tabs(tab_labels)
    tab_map, tab_spatial, tab_sources = tabs_created[0], tabs_created[1], tabs_created[2]
    tab_group = tabs_created[3] if show_group_tab else None

    # Initialisation de l'état de vue cartographique (conservation position/zoom)
    st.session_state.setdefault("geo_center", list(DEFAULT_CENTER))
    st.session_state.setdefault("geo_zoom", DEFAULT_ZOOM)
    st.session_state.setdefault("geo_last_territory_key", "all")
    st.session_state.setdefault("geo_prev_viz_mode", VIZ_MODES[0])

    # Plage d'années issue de la sélection globale ou du dataset
    avail_years_df = sorted(filtered_df["Annee"].dropna().astype(int).unique().tolist())
    if not avail_years_df:
        avail_years_df = sorted(full_df["Annee"].dropna().astype(int).unique().tolist())
    default_geo_year = max(avail_years_df) if avail_years_df else 2025

    # =========================================================================
    # ONGLET 1 : CARTE INTERACTIVE & COMPARAISON TERRITORIALE
    # =========================================================================
    with tab_map:
        if not has_geo:
            st.info("Carte indisponible sans fichier `data/geographic/boundaries/provinces.geojson`.")
        else:
            # --- Préparation des filtres géographiques (panneau 25 %) et carte (75 %) ---
            # On pré-lit le mode & l'année depuis session_state pour afficher les KPIs dynamiques en haut
            selected_year_state = int(st.session_state.get("geo_filter_year", default_geo_year))
            if selected_year_state not in avail_years_df:
                selected_year_state = default_geo_year

            # Pré-calcul KPIs dynamiques sur l'année active
            _, spatial_summary_kpi = compute_spatial_analytics(
                provinces_gdf,
                layers_raw,
                pop_joined_gdf=None,
                selected_year=selected_year_state,
            )
            join_diag = validate_csv_geo_join(full_df, provinces_gdf, mapping_df=mapping_df)

            gk1, gk2, gk3, gk4, gk5 = st.columns(5)
            gk1.metric(
                "Territoires couverts",
                f"{join_diag['matched_provinces_count']} / {spatial_summary_kpi.get('total_provinces', 9)}",
                help="Préfectures et provinces de la région Casablanca–Settat présentes en GeoJSON et reliées au CSV.",
            )
            gk2.metric(
                f"Stations cartographiées ({selected_year_state})",
                _fmt_int(spatial_summary_kpi.get("total_stations", 0)),
                help=(
                    f"Tramway : {spatial_summary_kpi.get('total_tram_stations', 0)} · "
                    f"Busway : {spatial_summary_kpi.get('total_busway_stations', 0)} · "
                    f"Gares ONCF : {spatial_summary_kpi.get('total_rail_stations', 0)} "
                    "(stations OSM ouvertes à l'année sélectionnée)."
                ),
            )
            gk3.metric(
                f"Axes / lignes ({selected_year_state})",
                _fmt_int(spatial_summary_kpi.get("total_routes", 0)),
                help="Nombre de lignes/axes structurants cartographiés OSM actifs sur l'année sélectionnée.",
            )
            gk4.metric(
                "Linéaire cartographié OSM",
                f"{spatial_summary_kpi.get('total_mapped_km', 0.0):.1f} km",
                help=(
                    "Couverture partielle/cartographiée OSM (UTM 29N) : "
                    f"Tramway {spatial_summary_kpi.get('km_tramway', 0)} km · "
                    f"Busway {spatial_summary_kpi.get('km_busway', 0)} km · "
                    f"Rail ONCF {spatial_summary_kpi.get('km_railway', 0)} km · "
                    f"Autoroutes {spatial_summary_kpi.get('km_highways', 0)} km. "
                    "Distinct des totaux commerciaux officiels."
                ),
            )
            gk5.metric(
                "Couverture géodata CSV",
                f"{join_diag['coverage_pct']:.1f}%",
                help=f"{join_diag['mapped_csv_zones']} / {join_diag['total_csv_zones']} libellés Zone du CSV normalisés dans territory_mapping.csv.",
            )

            # Mise en page 75 % carte / 25 % panneau de filtres & infos (adaptatif mobile via Streamlit columns)
            map_col, ctrl_col = st.columns([3, 1], gap="medium")

            with ctrl_col:
                st.markdown("#### Paramètres SIG")
                viz_mode = st.selectbox(
                    "Mode de visualisation",
                    options=VIZ_MODES,
                    index=0,
                    key="geo_viz_mode",
                )
                basemap_name = st.selectbox(
                    "Fond de carte",
                    options=list(BASEMAPS.keys()),
                    index=0,
                    key="geo_basemap",
                )

                # Filtres temporels
                geo_year = st.selectbox(
                    "Année d'analyse",
                    options=sorted(avail_years_df, reverse=True),
                    index=0,
                    key="geo_filter_year",
                )
                geo_month_code = st.selectbox(
                    "Mois",
                    options=list(MONTH_LABELS_FR.keys()),
                    index=0,
                    format_func=lambda m: MONTH_LABELS_FR[m],
                    key="geo_filter_month",
                )
                geo_month = None if geo_month_code == 0 else int(geo_month_code)

                # Filtre territoire (Province / Préfecture)
                prov_options = {"all": "Toute la région (9 territoires)"}
                for _, pr in provinces_gdf.sort_values("short_name").iterrows():
                    prov_options[str(pr["territory_id"])] = str(pr["name_fr"])

                sel_prov_key = st.selectbox(
                    "Province / Préfecture",
                    options=list(prov_options.keys()),
                    format_func=lambda k: prov_options[k],
                    key="geo_filter_province",
                )
                selected_province_id = None if sel_prov_key == "all" else sel_prov_key

                # Filtre commune (si disponible)
                selected_municipality_id = None
                if muni_gdf is not None and not muni_gdf.empty:
                    m_sub = (
                        muni_gdf[muni_gdf["province_id"] == selected_province_id]
                        if selected_province_id and "province_id" in muni_gdf.columns
                        else muni_gdf
                    )
                    muni_options = {"all": f"Toutes les communes ({len(m_sub)})"}
                    for _, mr in m_sub.sort_values("name_fr").iterrows():
                        muni_options[str(mr["municipality_id"])] = str(mr["name_fr"])
                    sel_muni_key = st.selectbox(
                        "Commune / Municipalité",
                        options=list(muni_options.keys()),
                        format_func=lambda k: muni_options[k],
                        key="geo_filter_municipality",
                    )
                    selected_municipality_id = None if sel_muni_key == "all" else sel_muni_key

                # Sélecteur d'indicateur statistique
                prov_ind_keys = [k for k, sp in GEO_INDICATORS.items() if sp.granularity == "province"]
                if viz_mode == "Carte de sécurité routière":
                    ind_choices = ["accidents", "deces", "blesses"]
                elif viz_mode == "Carte démographique":
                    ind_choices = ["population_density", "population"]
                else:
                    ind_choices = prov_ind_keys

                default_ind = _default_indicator_for_mode(viz_mode)
                default_ind_idx = ind_choices.index(default_ind) if default_ind in ind_choices else 0
                selected_ind_key = st.selectbox(
                    "Indicateur territorial",
                    options=ind_choices,
                    index=default_ind_idx,
                    format_func=lambda k: GEO_INDICATORS[k].label,
                    key=f"geo_ind_{viz_mode}",
                )

                # Filtre statut de fiabilité
                st_options = sorted(filtered_df["Statut_Label"].dropna().unique().tolist()) if "Statut_Label" in filtered_df.columns else []
                geo_statuses = st.multiselect(
                    "Statut de fiabilité (SIG)",
                    options=st_options,
                    default=[],
                    placeholder="Tous les statuts actifs",
                    key="geo_filter_statuses",
                )

                # Couches activables indépendamment (MI-073 : une seule source d'initialisation via session_state)
                mode_changed = st.session_state.get("geo_prev_viz_mode") != viz_mode
                defaults_for_mode = _default_layers_for_mode(viz_mode)
                for lk, lv in defaults_for_mode.items():
                    skey = f"geo_layer_{lk}"
                    if mode_changed or skey not in st.session_state:
                        st.session_state[skey] = lv
                if mode_changed:
                    st.session_state["geo_prev_viz_mode"] = viz_mode

                with st.expander("Couches géographiques & options", expanded=False):
                    active_layers = {
                        "region": st.checkbox("Limite régionale MA-06", key="geo_layer_region"),
                        "provinces": st.checkbox("Provinces & Préfectures", key="geo_layer_provinces"),
                        "municipalities": st.checkbox("Communes / Municipalités", key="geo_layer_municipalities"),
                        "tramway_routes": st.checkbox("Tramway T1–T4 (tracés)", key="geo_layer_tramway_routes"),
                        "tramway_stations": st.checkbox("Stations Tramway (OSM)", key="geo_layer_tramway_stations"),
                        "busway_routes": st.checkbox("Busway BW1–BW2 (tracés)", key="geo_layer_busway_routes"),
                        "busway_stations": st.checkbox("Stations Busway (OSM)", key="geo_layer_busway_stations"),
                        "railway_routes": st.checkbox("Voies ferrées ONCF", key="geo_layer_railway_routes"),
                        "railway_stations": st.checkbox("Gares ferroviaires ONCF", key="geo_layer_railway_stations"),
                        "highways": st.checkbox("Autoroutes ADM (A3, A31…)", key="geo_layer_highways"),
                        "highway_nodes": st.checkbox("Échangeurs & péages", key="geo_layer_highway_nodes"),
                        "major_roads": st.checkbox("Routes nationales & rég.", key="geo_layer_major_roads"),
                        "buffers": st.checkbox("Zones tampons accessibilité", key="geo_layer_buffers"),
                    }
                    allow_fallback = st.checkbox(
                        "Autoriser la bascule vers la dernière année antérieure disponible",
                        value=True,
                        key="geo_allow_fallback",
                    )
                    buffer_radius = st.radio(
                        "Rayon tampon (vol d'oiseau)",
                        options=[400, 500, 800],
                        index=1,
                        format_func=lambda r: f"{r} m",
                        horizontal=True,
                        key="geo_buffer_radius",
                    )
                    use_clustering = st.checkbox(
                        "Regrouper les stations (Clustering)",
                        value=True,
                        key="geo_use_clustering",
                    )

                # Bouton de réinitialisation de la vue (MI-073 : pas de use_container_width déprécié)
                if st.button("Réinitialiser la vue", key="geo_reset_view", width="stretch"):
                    st.session_state["geo_center"] = list(DEFAULT_CENTER)
                    st.session_state["geo_zoom"] = DEFAULT_ZOOM
                    st.session_state["geo_force_reset"] = True

            # Filtrage temporel strict des couches transport à la granularité YYYY-MM (MI-021)
            layers_for_year = dict(layers_raw)
            for tkey in (
                "tramway_routes",
                "tramway_stations",
                "busway_routes",
                "busway_stations",
                "railway_routes",
                "railway_stations",
                "highways",
                "highway_nodes",
            ):
                layers_for_year[tkey] = filter_infrastructure_by_year(
                    layers_raw.get(tkey),
                    geo_year,
                    selected_month=geo_month,
                )

            # Jointure CSV <-> Provinces pour l'indicateur sélectionné
            prov_joined_gdf, ranking_df, ind_meta = compute_province_indicator_table(
                full_df,
                provinces_gdf,
                indicator_key=selected_ind_key,
                mapping_df=mapping_df,
                selected_year=geo_year,
                selected_month=geo_month,
                selected_statuses=geo_statuses or None,
                allow_year_fallback=allow_fallback,
            )

            # Calcul métriques réseaux/corridors (sans double comptage TCSP / National)
            corridor_df, corr_meta = compute_corridor_and_network_metrics(
                full_df,
                selected_year=geo_year,
                selected_month=geo_month,
                selected_statuses=geo_statuses or None,
            )

            # Calcul optionnel des buffers d'accessibilité (chargés à la demande uniquement si activés)
            buffer_gdf = None
            buffer_meta = None
            if active_layers.get("buffers"):
                buffer_gdf, buffer_meta = compute_accessibility_buffers(
                    [
                        layers_for_year.get("tramway_stations"),
                        layers_for_year.get("busway_stations"),
                        layers_for_year.get("railway_stations"),
                    ],
                    radius_m=int(buffer_radius),
                    provinces_gdf=provinces_gdf,
                )

            # Déterminer s'il faut recadrer la carte (changement de territoire, mode régional ou reset)
            current_territory_key = f"{sel_prov_key}|{selected_municipality_id or 'all'}"
            territory_changed = current_territory_key != st.session_state.get("geo_last_territory_key")
            force_reset = st.session_state.pop("geo_force_reset", False)
            regional_mode_switch = mode_changed and (selected_province_id is None) and viz_mode in {
                "Choroplèthe territoriale",
                "Carte de sécurité routière",
                "Carte de la demande de mobilité",
                "Carte démographique",
            }
            keep_province_focus = selected_province_id is not None and not force_reset
            auto_fit = territory_changed or force_reset or regional_mode_switch or keep_province_focus
            if territory_changed:
                st.session_state["geo_last_territory_key"] = current_territory_key

            # Construction et rendu de la carte principale (75 % largeur)
            with map_col:
                map_title_parts = [viz_mode, f"Année {geo_year}"]
                if geo_month is not None:
                    map_title_parts.append(MONTH_LABELS_FR[geo_month])
                if selected_province_id:
                    map_title_parts.append(prov_options[selected_province_id])
                st.markdown(f"#### {' · '.join(map_title_parts)}")

                # Alertes méthodologiques transparentes
                if ind_meta.get("fallback_note") and viz_mode in {
                    "Choroplèthe territoriale",
                    "Carte de sécurité routière",
                    "Carte démographique",
                }:
                    st.info(ind_meta["fallback_note"])

                if viz_mode == "Carte de sécurité routière":
                    st.caption(
                        "Précision méthodologique : les données d'accidentalité du dataset sont agrégées par province/préfecture "
                        "(sans coordonnées individuelles d'accidents). La représentation combine donc choroplèthe et symboles "
                        "proportionnels provinciaux plutôt qu'une heatmap ponctuelle."
                    )
                elif active_layers.get("buffers") and buffer_meta:
                    st.info(buffer_meta["disclaimer"])

                fmap = build_gis_map(
                    layers=layers_for_year,
                    viz_mode=viz_mode,
                    active_layers=active_layers,
                    basemap_name=basemap_name,
                    provinces_indicator_gdf=prov_joined_gdf,
                    indicator_meta=ind_meta,
                    corridor_metrics_df=corridor_df,
                    buffer_gdf=buffer_gdf,
                    selected_province_id=selected_province_id,
                    selected_municipality_id=selected_municipality_id,
                    use_clustering=use_clustering,
                    center=tuple(st.session_state["geo_center"]),
                    zoom=int(st.session_state["geo_zoom"]),
                    auto_fit_bounds=auto_fit,
                )

                map_state = st_folium(
                    fmap,
                    height=600,
                    use_container_width=True,
                    returned_objects=["center", "zoom", "last_active_drawing"],
                    key="mobility_gis_map",
                )

                # Préserver la position et le niveau de zoom entre interactions filtres
                if isinstance(map_state, dict):
                    c_out = map_state.get("center")
                    z_out = map_state.get("zoom")
                    if isinstance(c_out, dict) and "lat" in c_out and "lng" in c_out and not auto_fit:
                        st.session_state["geo_center"] = [float(c_out["lat"]), float(c_out["lng"])]
                    if isinstance(z_out, (int, float)) and not auto_fit:
                        st.session_state["geo_zoom"] = int(round(z_out))

                st.caption(
                    "Sources cartographiques : © OpenStreetMap contributors (ODbL) via Overpass API · "
                    "Dates d'ouverture vérifiées : Casa Transports / RATP Dev, ONCF, ADM. "
                    "Les tracés représentent la géométrie actuelle du réseau OSM filtrée par date officielle d'ouverture "
                    "(aucune ligne affichée avant sa mise en service)."
                )

            # Encadré synthèse du territoire sélectionné dans la colonne de droite
            with ctrl_col:
                st.markdown("#### Fiche territoire")
                if selected_province_id:
                    sel_row = prov_joined_gdf[prov_joined_gdf["territory_id"] == selected_province_id]
                    if not sel_row.empty:
                        sr = sel_row.iloc[0]
                        val_txt = (
                            f"{sr['value']:,.1f} {ind_meta['unit']}".replace(",", " ")
                            if pd.notna(sr.get("value"))
                            else "Non disponible"
                        )
                        st.html(
                            f"""
                            <div class="insight-card" style="min-height:auto;">
                              <div class="insight-card-title">{html.escape(str(sr['short_name']))}</div>
                              <div class="insight-row">
                                <span class="insight-label">Statut</span>
                                <span class="insight-value">{html.escape(str(sr.get('territory_type', '—')))}</span>
                              </div>
                              <div class="insight-row">
                                <span class="insight-label">Surface (UTM 29N)</span>
                                <span class="insight-value">{sr.get('area_km2', 0):,.1f} km²</span>
                              </div>
                              <div class="insight-row">
                                <span class="insight-label">{html.escape(ind_meta['indicator_label'])}</span>
                                <span class="insight-value">{html.escape(val_txt)}</span>
                              </div>
                              <div class="insight-row">
                                <span class="insight-label">Fiabilité dominante</span>
                                <span class="insight-value">{html.escape(str(sr.get('dominant_status', '—')))}</span>
                              </div>
                            </div>
                            """
                        )
                else:
                    st.html(
                        f"""
                        <div class="insight-card" style="min-height:auto;">
                          <div class="insight-card-title">Région Casablanca–Settat</div>
                          <div class="insight-row">
                            <span class="insight-label">Périmètre administratif</span>
                            <span class="insight-value">9 préfectures &amp; provinces</span>
                          </div>
                          <div class="insight-row">
                            <span class="insight-label">Couverture indicateur</span>
                            <span class="insight-value">{ind_meta['covered_provinces']} / {ind_meta['total_provinces']} territoires</span>
                          </div>
                          <div class="insight-row">
                            <span class="insight-label">Année effective</span>
                            <span class="insight-value">{ind_meta.get('used_year', geo_year)}</span>
                          </div>
                        </div>
                        """
                    )

            # -----------------------------------------------------------------
            # COMPARAISON TERRITORIALE SOUS LA CARTE
            # -----------------------------------------------------------------
            st.subheader("Comparaison territoriale et répartition des infrastructures")

            comp_c1, comp_c2 = st.columns(2)
            with comp_c1:
                if not ranking_df.empty:
                    val_col = f"{ind_meta['indicator_label']} ({ind_meta['unit']})"
                    fig_rank = build_territory_ranking_chart(
                        ranking_df,
                        val_col,
                        title=f"Classement territorial : {ind_meta['indicator_label']} ({ind_meta.get('used_year', geo_year)})",
                    )
                    render_plotly(style_figure(fig_rank, 380))
                else:
                    st.info(
                        f"Aucune observation provinciale disponible pour « {ind_meta['indicator_label']} » "
                        "avec les filtres actifs."
                    )

            with comp_c2:
                fig_dist = build_infrastructure_distribution_chart(spatial_summary_kpi)
                render_plotly(style_figure(fig_dist, 380))

            if not ranking_df.empty:
                st.markdown(f"**Classement détaillé — {ind_meta['indicator_label']}**")
                render_dataframe(styled_table(ranking_df))

            if not corridor_df.empty:
                with st.expander("Indicateurs de mobilité par réseau et corridor (hors double comptage)", expanded=False):
                    render_dataframe(styled_table(corridor_df.round(2)))
                    st.caption(
                        "Les statistiques de flux et de saturation sont conservées à leur granularité réelle "
                        "(ville de Casablanca ou corridor Casa–Berrechid–Settat) et jamais affectées artificiellement à une station individuelle."
                    )

    # =========================================================================
    # ONGLET 2 : ANALYSE SPATIALE & ACCESSIBILITÉ (UTM 29N EPSG:32629)
    # =========================================================================
    with tab_spatial:
        if not has_geo:
            st.info("Analyse spatiale indisponible sans couches géographiques locales.")
        else:
            st.markdown("#### Densité des infrastructures, population par point d'arrêt et accessibilité (UTM 29N — EPSG:32629)")
            spatial_year = int(st.session_state.get("geo_filter_year", default_geo_year))
            spatial_month = st.session_state.get("geo_filter_month", None)
            analytics_df, spatial_sum, buf_df, pop_meta = _cached_spatial_tab_summary(
                spatial_year,
                spatial_month,
                len(full_df),
            )

            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric("Points d'arrêt Tramway (OSM)", _fmt_int(spatial_sum.get("total_tram_stations", 0)))
            sc2.metric("Points d'arrêt Busway (OSM)", _fmt_int(spatial_sum.get("total_busway_stations", 0)))
            sc3.metric("Gares ONCF (OSM)", _fmt_int(spatial_sum.get("total_rail_stations", 0)))
            sc4.metric("Linéaire structurant OSM", f"{spatial_sum.get('total_mapped_km', 0.0):.1f} km")

            st.caption(
                "Distinction MI-023 : les décomptes OSM recensent les points d'arrêt/quais cartographiés "
                "(ex. 78 points OSM Busway incluant quais par sens contre 42 stations opérateur dans le CSV)."
            )

            st.markdown(
                f"**Tableau d'analyse spatiale territoriale (année {spatial_year} · "
                f"population RGPH fin de période {pop_meta.get('used_year', '—')})**"
            )
            display_analytics = analytics_df.drop(columns=["territory_id"], errors="ignore")
            render_dataframe(styled_table(display_analytics))

            # Comparaison des buffers 400 m / 500 m / 800 m (mis en cache, MI-063)
            st.markdown("#### Couverture des zones tampons d'accessibilité (approximation à vol d'oiseau)")
            render_dataframe(styled_table(buf_df))
            st.caption(
                "Note méthodologique obligatoire : les zones tampons (400 m, 500 m, 800 m) représentent des distances "
                "euclidiennes à vol d'oiseau calculées en UTM Zone 29N (EPSG:32629), et non des isochrones sur réseau piéton réel. "
                "Aucun score synthétique d'accessibilité non vérifié n'est fabriqué."
            )

            # Analyse complémentaire fondée sur le réseau piéton OSM (Casablanca)
            st.divider()
            st.markdown("#### Accessibilité piétonne — Réseau réel OSM (Casablanca)")
            pedestrian_graph_path = (
                Path(__file__).resolve().parents[1]
                / "data" / "geographic" / "pedestrian" / "casablanca_walk.graphml"
            )
            if not pedestrian_graph_path.exists():
                st.info(
                    "Le graphe piéton local n'est pas encore disponible. "
                    "Pour le générer une seule fois, exécutez : "
                    "`python scripts/collect_pedestrian_network.py`. "
                    "Cette extraction nécessite Internet ; l'application Streamlit "
                    "n'effectue aucun téléchargement automatique."
                )
            else:
                st.caption(accessibility_methodology())
                if st.button(
                    "Calculer l'accessibilité réseau (5 / 10 / 15 min)",
                    key="run_pedestrian_accessibility",
                    type="primary",
                ):
                    try:
                        with st.spinner("Calcul des plus courts chemins sur le réseau piéton…"):
                            pedestrian_graph = load_pedestrian_graph(pedestrian_graph_path)
                            station_layers = load_all_layers([
                                "tramway_stations", "busway_stations", "railway_stations"
                            ])
                            valid_layers = [
                                layer for layer in station_layers.values()
                                if layer is not None and not layer.empty
                            ]
                            if not valid_layers:
                                st.warning("Aucune couche locale de stations n'est disponible.")
                            else:
                                stations_network = pd.concat(valid_layers, ignore_index=True)
                                stations_network = stations_network[
                                    stations_network.geometry.notna()
                                    & ~stations_network.geometry.is_empty
                                    & (stations_network.geometry.geom_type == "Point")
                                ]
                                accessibility_df = compute_station_accessibility(
                                    pedestrian_graph, stations_network,
                                    thresholds_min=(5, 10, 15),
                                    walking_speed_kmh=4.5,
                                )
                                if accessibility_df.empty:
                                    st.warning("Aucune station ponctuelle exploitable après validation.")
                                else:
                                    st.metric("Stations analysées", len(accessibility_df))
                                    render_dataframe(styled_table(accessibility_df))
                                    st.caption(
                                        "Les comptes représentent les nœuds et arêtes du graphe atteignables "
                                        "depuis chaque station, et non des habitants couverts. "
                                        "Les résultats décrivent le réseau OSM à la date d'extraction."
                                    )
                    except Exception as exc:
                        st.error(f"Échec du calcul d'accessibilité piétonne : {exc}")

    # =========================================================================
    # ONGLET 3 : SOURCES SIG, VALIDATION & COUVERTURE
    # =========================================================================
    with tab_sources:
        st.markdown("#### Couverture des couches géographiques locales")
        avail_df = get_layer_availability()
        render_dataframe(styled_table(avail_df))

        st.markdown("#### Contrôle de validation géométrique et CRS (WGS84 EPSG:4326)")
        val_results = validate_all_layers()
        val_rows = [
            {
                "Couche": r.layer_key,
                "Statut": "Valide" if r.is_valid else ("Absente" if not r.exists else "Avertissement"),
                "Entités": r.feature_count,
                "CRS WGS84": "Oui" if r.crs_valid else "Non",
                "Géométries invalides": r.invalid_geometries,
                "Hors emprise": r.out_of_bounds_geometries,
                "Doublons ID": r.duplicate_ids,
            }
            for r in val_results.values()
        ]
        render_dataframe(styled_table(pd.DataFrame(val_rows)))

        if sources_registry:
            st.markdown("#### Registre de provenance, licences et limites")
            ps = sources_registry.get("primary_source", {})
            st.markdown(
                f"- **Source géométrique principale** : {ps.get('name', 'OpenStreetMap')} — "
                f"Licence : `{ps.get('license', 'ODbL 1.0')}` — "
                f"Date de collecte UTC : `{sources_registry.get('collected_at_utc', '—')}`\n"
                f"- **Systèmes de coordonnées** : Sortie cartographique `{sources_registry.get('crs_output', 'EPSG:4326')}` · "
                f"Calculs métriques `{sources_registry.get('crs_metric_calculations', 'EPSG:32629')}`"
            )
            lims = sources_registry.get("limitations", [])
            if lims:
                st.markdown("**Limites méthodologiques documentées :**")
                for lim in lims:
                    st.markdown(f"- {lim}")

        if not mapping_df.empty:
            with st.expander("Table canonique de correspondance CSV <-> GeoJSON (33 zones)"):
                render_dataframe(styled_table(mapping_df))

    # =========================================================================
    # ONGLET 4 : CONTRIBUTIONS DU GROUPE (PRÉSERVÉ SI AFFICHÉ EN MODE AUTONOME)
    # =========================================================================
    if tab_group is not None:
        with tab_group:
            with st.expander("Analyses complémentaires", expanded=False):
                st.info(
                    "Espace réservé aux analyses complémentaires : graphiques, "
                    "résultats statistiques, modélisations économétriques et conclusions "
                    "transmis par les autres membres."
                )

            with st.expander("Sources complémentaires et documentation du groupe", expanded=True):
                st.markdown("#### Documents du projet")
                st.markdown(
                    """
                - Rapports et analyses des membres.
                - Sources officielles et références statistiques (HCP, Casa Transports, ONCF, ADM, NARSA, MEE/DGR).
                - Documentation technique et méthodologique.
                - Présentations et livrables finaux.
                """
                )

                st.markdown("#### Ajouter des documents")
                uploaded_files = st.file_uploader(
                    "Importer des documents (PDF, Word, PowerPoint, Excel)",
                    type=["pdf", "docx", "pptx", "xlsx"],
                    accept_multiple_files=True,
                    key="group_documents",
                )

                if uploaded_files:
                    st.success(f"{len(uploaded_files)} document(s) importé(s).")
                    for idx, file in enumerate(uploaded_files):
                        st.write(f"Document : {file.name}")
                        st.download_button(
                            label=f"Télécharger {file.name}",
                            data=file.getvalue(),
                            file_name=file.name,
                            key=f"download_{idx}_{file.name}",
                        )

                st.caption(
                    "Les fichiers importés sont disponibles pendant la session en cours. "
                    "Pour les conserver durablement, un stockage externe ou serveur devra être configuré."
                )
