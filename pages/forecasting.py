"""09 — Prévisions et intelligence prédictive."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.forecasting.backtesting import run_full_forecasting_pipeline
from src.forecasting.data_preparation import (
    FORECAST_TARGET_CATALOG,
    MODEL_TIERS,
    audit_forecastable_series,
    prepare_forecast_series,
)
from src.forecasting.models import HAS_NATIVE_XGBOOST, HAS_PROPHET, MODEL_LABELS_FR
from src.forecasting.uncertainty import compute_forecast_reliability_sensitivity
from src.forecasting.visualization import (
    plot_annual_2030_bars,
    plot_backtest_trajectories,
    plot_forecast_trajectory,
    plot_model_comparison_mase,
    plot_test_residuals,
)
from src.indicator_registry import RELIABILITY_MODES
from ui.chart_theme import format_number, render_dataframe, render_plotly, styled_table
from ui.components import (
    callout_box,
    empty_state,
    export_csv_button,
    insight_card,
    kpi_row,
    methodological_note,
    page_footer,
    section_header,
    source_caption,
)
from ui.layouts import render_standard_page_shell


@st.cache_data(show_spinner=False, max_entries=6)
def _cached_audit_catalog(df: pd.DataFrame, reliability_mode: str) -> pd.DataFrame:
    return audit_forecastable_series(df, reliability_mode=reliability_mode)


@st.cache_data(show_spinner=False, max_entries=12)
def _cached_pipeline(
    df: pd.DataFrame,
    indicator_key: str,
    segment: str | None,
    zone: str | None,
    frequency: str,
    reliability_mode: str,
    horizon: int,
    allow_non_negative: bool,
    include_ml_models: bool = False,
) -> dict[str, Any]:
    prepared = prepare_forecast_series(
        df,
        indicator_key=indicator_key,
        segment=segment,
        zone=zone,
        frequency=frequency,
        reliability_mode=reliability_mode,
    )
    if not prepared.is_eligible:
        return {"success": False, "prepared": prepared, "message": prepared.ineligibility_reason}
    selected_m = None
    if not include_ml_models:
        selected_m = [m for m in prepared.eligible_models if m not in ("random_forest", "xgboost")]
    return run_full_forecasting_pipeline(
        prepared,
        horizon=horizon,
        selected_models=selected_m,
        allow_non_negative=allow_non_negative,
    )


@st.cache_data(show_spinner=False, max_entries=12)
def _cached_sensitivity(
    df: pd.DataFrame,
    indicator_key: str,
    segment: str | None,
    zone: str | None,
    model_key: str,
    horizon: int,
    frequency: str,
    hyperparams_items: tuple[tuple[str, Any], ...],
) -> tuple[pd.DataFrame, str]:
    hp = dict(hyperparams_items)
    return compute_forecast_reliability_sensitivity(
        df,
        indicator_key=indicator_key,
        segment=segment,
        zone=zone,
        model_key=model_key,
        horizon=horizon,
        frequency=frequency,
        hyperparams=hp,
    )


def render_page() -> None:
    ctx = render_standard_page_shell(
        category="DATA SCIENCE & INTELLIGENCE PRÉDICTIVE",
        title="09 — Prévisions et intelligence prédictive",
        objective=(
            "Modélisation prédictive chronologique (baselines, lissage exponentiel, Holt-Winters, ARIMA/SARIMA/SARIMAX, "
            "Random Forest, XGBoost/GBDT) avec backtesting glissant, jeu de test intact et intervalles d'incertitude 80 % / 95 %."
        ),
        show_active_filters=False,
        require_non_empty=False,
    )
    if ctx is None:
        return
    df_full, _ = ctx

    # Bandeau d'avertissement scientifique central sur la fiabilité globale du dataset
    callout_box(
        "Limitation majeure de fiabilité (93,1 % de données mixtes, interpolées ou estimées)",
        "Sur l'ensemble du dataset historique, environ 93,1 % des observations mensuelles ne sont pas des relevés "
        "mensuels directs mais des désagrégations de bilans officiels, interpolations ou estimations calibrées. "
        "Les prévisions ci-dessous constituent des projections conditionnelles exploratoires et non des garanties.",
        warning=True,
    )

    # ── Panneau de configuration interactif (formulaire explicite pour éviter les recalculs involontaires) ──
    catalog_by_id = {item["id"]: item for item in FORECAST_TARGET_CATALOG}
    with st.form("fc_config_form", border=True):
        st.markdown("##### Paramètres de prévision (cliquez sur « Lancer / Actualiser les prévisions » pour recalculer)")
        c1, c2, c3, c4 = st.columns([2.2, 1.0, 1.5, 1.0])
        with c1:
            target_id = st.selectbox(
                "Série cible à prévoir",
                options=list(catalog_by_id.keys()),
                format_func=lambda tid: catalog_by_id[tid]["label_fr"],
                index=0,
                key="fc_target_id",
            )
        with c2:
            freq = st.selectbox(
                "Fréquence",
                options=["MS", "YS"],
                format_func=lambda f: "Mensuelle" if f == "MS" else "Annuelle",
                index=0,
                key="fc_freq",
            )
        with c3:
            rel_mode = st.selectbox(
                "Mode de fiabilité",
                options=list(RELIABILITY_MODES.keys()),
                format_func=lambda k: RELIABILITY_MODES[k]["short_label"],
                index=2,
                key="fc_rel_mode",
            )
        with c4:
            horizon_opts = [3, 6, 12, 24, 60] if freq == "MS" else [1, 2, 3, 5]
            horizon = st.selectbox(
                "Horizon",
                options=horizon_opts,
                format_func=lambda h: f"{h} mois" if freq == "MS" else f"{h} an(s)",
                index=2,
                key="fc_horizon_val",
            )
        include_ml = st.checkbox(
            "Inclure les modèles Machine Learning récursifs (Random Forest & GBDT — calcul plus long)",
            value=False,
            key="fc_include_ml",
        )
        st.form_submit_button("Lancer / Actualiser les prévisions", type="primary")

    target_spec = catalog_by_id[target_id]

    with st.spinner("Exécution du pipeline chronologique (Train / Validation / Backtesting / Test intact)..."):
        pipe = _cached_pipeline(
            df_full,
            indicator_key=target_spec["indicator_key"],
            segment=target_spec["segment"],
            zone=target_spec["zone"],
            frequency=freq,
            reliability_mode=rel_mode,
            horizon=int(horizon),
            allow_non_negative=bool(target_spec["allow_non_negative"]),
            include_ml_models=bool(include_ml),
        )

    prepared = pipe["prepared"]

    # ── Les 6 onglets requis ─────────────────────────────────────────────────
    tab_synth, tab_inter, tab_comp, tab_bt, tab_unc, tab_interp = st.tabs(
        [
            "Synthèse prédictive",
            "Prévision interactive",
            "Comparaison des modèles",
            "Backtesting et performances",
            "Incertitude et fiabilité",
            "Interprétation des résultats",
        ]
    )

    if not pipe.get("success"):
        with tab_synth:
            empty_state(
                f"Série non éligible à la prévision ({target_spec['label_fr']})",
                pipe.get("message", "Historique insuffisant ou variable constante."),
            )
            section_header("Audit d'éligibilité des séries du catalogue")
            audit_tbl = _cached_audit_catalog(df_full, reliability_mode=rel_mode)
            render_dataframe(styled_table(audit_tbl))
        for t in (tab_inter, tab_comp, tab_bt, tab_unc, tab_interp):
            with t:
                empty_state(
                    "Prévision non exécutée sur cette sélection",
                    f"{pipe.get('message', '')} Changez le mode de fiabilité (ex. « Toutes observations ») ou sélectionnez une autre série.",
                )
        page_footer(int(df_full["Annee"].min()), int(df_full["Annee"].max()))
        return

    comp_df: pd.DataFrame = pipe["comparison_df"]
    best_key: str = pipe["best_model_key"]
    split_meta: dict[str, Any] = pipe["split_meta"]
    hist_df: pd.DataFrame = prepared.series_df

    # Sélecteur de modèle affiché (par défaut : meilleur modèle sélectionné sur Validation)
    model_options = list(pipe["models"].keys())
    default_idx = model_options.index(best_key) if best_key in model_options else 0

    # =========================================================================
    # ONGLET 1 : SYNTHÈSE PRÉDICTIVE
    # =========================================================================
    with tab_synth:
        best_art = pipe["models"][best_key]
        t_met = best_art["test_metrics"]
        fut_df = best_art["future_df"]
        vintage_audit = pipe.get("vintage_audit", {})
        rec_pct_series = float(vintage_audit.get("reconstructed_pct", 0.0))
        if rec_pct_series >= 50.0:
            callout_box(
                f"Projection exploratoire — série à {rec_pct_series:.1f} % reconstruite",
                f"{vintage_audit.get('evaluation_regime', '')}. Les métriques de test mesurent l'adéquation sur des "
                "valeurs mensuelles reconstruites (et non des relevés mensuels directs). La règle de parcimonie privilégie "
                "les baselines robustes lorsqu'aucun modèle complexe ne démontre de gain net sur la Validation.",
                warning=True,
            )
        last_hist_val = float(hist_df["value"].iloc[-1])
        last_hist_dt = pd.Timestamp(hist_df["date"].iloc[-1]).strftime("%Y-%m")
        end_fc_val = float(fut_df["forecast"].iloc[-1])
        end_fc_dt = pd.Timestamp(fut_df["date"].iloc[-1]).strftime("%Y-%m")
        delta_pct = ((end_fc_val - last_hist_val) / abs(last_hist_val) * 100.0) if abs(last_hist_val) > 1e-9 else None

        mase_lag_label = (
            "lag 12 (naïf saisonnier)" if prepared.frequency == "MS" and split_meta["n_train"] > 14
            else "lag 1 (naïf)"
        )
        kpi_row(
            [
                {
                    "label": "Modèle retenu (Validation)",
                    "value": best_art["model_label"],
                    "period": f"{len(model_options)} modèles comparés",
                    "reliability": f"n = {prepared.n_observed} obs.",
                    "tone": "teal",
                },
                {
                    "label": "Test MASE (intact)",
                    "value": format_number(t_met["mase"], 3),
                    "unit": f"< 1 = bat la référence {mase_lag_label}",
                    "period": f"Test : {split_meta['test_start']} → {split_meta['test_end']}",
                    "tone": "success" if (t_met["mase"] is not None and t_met["mase"] < 1.0) else "amber",
                },
                {
                    "label": "Test sMAPE",
                    "value": format_number(t_met["smape"], 1),
                    "unit": "%",
                    "period": f"MAE : {format_number(t_met['mae'], 1)}",
                    "tone": "default",
                },
                {
                    "label": "Couverture IC 95 % (Test)",
                    "value": format_number(t_met["picp_95"], 1),
                    "unit": "%",
                    "period": f"IC 80 % : {format_number(t_met['picp_80'], 1)} %",
                    "tone": "teal",
                },
                {
                    "label": f"Fin d'horizon ({end_fc_dt})",
                    "value": format_number(end_fc_val, 1),
                    "unit": prepared.unit,
                    "delta": f"{delta_pct:+.1f} % vs {last_hist_dt}" if delta_pct is not None else None,
                    "delta_tone": "pos" if (delta_pct or 0) > 0 else ("neg" if (delta_pct or 0) < 0 else "neu"),
                    "period": f"Part officielle : {prepared.reliability.get('official_pct', 0.0):.1f} %",
                    "tone": "default",
                },
            ]
        )

        st.info(pipe["selection_rationale_fr"])
        for w in prepared.warnings:
            st.warning(w)

        fig_main = plot_forecast_trajectory(
            hist_df=hist_df,
            test_df=best_art["test_df"],
            future_df=fut_df,
            split_meta=split_meta,
            title=f"Trajectoire historique et prévision ({horizon} {'mois' if freq == 'MS' else 'an(s)'}) — {target_spec['label_fr']}",
            unit=prepared.unit,
            model_label=best_art["model_label"],
            subtitle=f"Dernière observation : {last_hist_dt} | Part officielle : {prepared.reliability.get('official_pct', 0.0):.1f} % | Bandes IC 80 % et 95 %",
            val_df=best_art.get("val_df"),
        )
        render_plotly(fig_main, key=f"fc_plot_main_{target_id}_{freq}_{rel_mode}_{horizon}")

        section_header(
            "Audit d'éligibilité des séries prévisibles (catalogue complet)",
            "Séries évaluées selon la continuité temporelle, le volume d'observations et la part officielle directe.",
        )
        audit_tbl = _cached_audit_catalog(df_full, reliability_mode=rel_mode)
        render_dataframe(styled_table(audit_tbl))

    # =========================================================================
    # ONGLET 2 : PRÉVISION INTERACTIVE (MENSUELLE & PROJECTION 2030)
    # =========================================================================
    with tab_inter:
        sel_m = st.selectbox(
            "Modèle à visualiser et exporter",
            options=model_options,
            index=default_idx,
            format_func=lambda k: f"{MODEL_LABELS_FR.get(k, k)}" + (" ★ (Recommandé Validation)" if k == best_key else ""),
            key=f"fc_interactive_model_{target_id}_{freq}_{rel_mode}",
        )
        art = pipe["models"][sel_m]
        fut_sel = art["future_df"].copy()

        if freq == "MS" and horizon > prepared.n_observed * 0.5:
            callout_box(
                "Horizon long par rapport à l'historique",
                f"L'horizon demandé ({horizon} mois) dépasse 50 % de la longueur historique ({prepared.n_observed} mois) : "
                "l'incertitude s'élargit fortement et la trajectoire repose essentiellement sur l'extrapolation tendancielle.",
                warning=True,
            )

        fig_int = plot_forecast_trajectory(
            hist_df=hist_df,
            test_df=art["test_df"],
            future_df=fut_sel,
            split_meta=split_meta,
            title=f"Prévision interactive ({art['model_label']}) — {prepared.indicator_label}",
            unit=prepared.unit,
            model_label=art["model_label"],
            subtitle=f"Hyperparamètres retenus sur Validation : {art['hyperparams'] or 'Par défaut'}",
            val_df=art.get("val_df"),
        )
        render_plotly(fig_int, key=f"fc_plot_interactive_{target_id}_{sel_m}_{freq}_{rel_mode}_{horizon}")

        section_header("Tableau des prévisions futures et intervalles d'incertitude")
        disp_fut = fut_sel.copy()
        disp_fut["Date"] = disp_fut["date"].dt.strftime("%Y-%m")
        disp_fut = disp_fut[["Date", "forecast", "lower_80", "upper_80", "lower_95", "upper_95"]].rename(
            columns={
                "forecast": f"Prévision ({prepared.unit})",
                "lower_80": "IC 80 % bas",
                "upper_80": "IC 80 % haut",
                "lower_95": "IC 95 % bas",
                "upper_95": "IC 95 % haut",
            }
        )
        render_dataframe(styled_table(disp_fut.round(2)))
        export_csv_button(
            disp_fut.round(2),
            f"previsions_{target_id}_{sel_m}_{horizon}{'m' if freq == 'MS' else 'y'}.csv",
            "Exporter les prévisions futures (CSV)",
            key="fc_export_csv",
        )

        # Projection annuelle jusqu'en 2030 (uniquement si statistiquement justifiée)
        section_header(
            "Projection annuelle conditionnelle jusqu'en 2030",
            prepared.projection_2030_reason,
        )
        proj_2030 = pipe["projection_2030_df"]
        if prepared.projection_2030_justified and not proj_2030.empty:
            from src.indicator_registry import get_indicator_spec

            _sp_2030 = get_indicator_spec(prepared.indicator_key)
            if _sp_2030.stock_or_flow == "flux" and _sp_2030.valid_aggregation == "mean":
                ann_unit_lbl = f"{_sp_2030.unit} (TMJA pondéré calendaire)"
            elif _sp_2030.stock_or_flow == "flux" and _sp_2030.valid_aggregation == "sum":
                ann_unit_lbl = _sp_2030.unit.replace("/mois", "/an")
            elif _sp_2030.stock_or_flow == "stock":
                ann_unit_lbl = f"{_sp_2030.unit} (stock fin d'année)"
            else:
                ann_unit_lbl = f"{_sp_2030.unit} (moyenne annuelle)"
            fig_2030 = plot_annual_2030_bars(
                proj_2030,
                title=f"Trajectoire annuelle jusqu'en 2030 ({pipe['best_model_label']}) — {prepared.indicator_label}",
                unit=ann_unit_lbl,
            )
            render_plotly(fig_2030, key=f"fc_plot_2030_{target_id}_{freq}_{rel_mode}")
            render_dataframe(styled_table(proj_2030))
            export_csv_button(
                proj_2030,
                f"projection_annuelle_2030_{target_id}.csv",
                "Exporter la projection annuelle 2030 (CSV)",
                key="fc_export_2030",
            )
        else:
            callout_box("Projection 2030 non générée", prepared.projection_2030_reason, warning=True)

    # =========================================================================
    # ONGLET 3 : COMPARAISON DES MODÈLES
    # =========================================================================
    with tab_comp:
        section_header(
            "Benchmark multi-modèles (Validation, Backtesting & Test final intact)",
            "Tous les modèles sont comparés sur les mêmes dates de Test via les ratios MAE face au naïf persistant et au naïf saisonnier (< 1 = meilleure performance hors échantillon), en complément du MASE calculé sur l'échelle d'entraînement.",
        )
        fig_mase = plot_model_comparison_mase(comp_df, best_model_key=best_key)
        render_plotly(fig_mase, key=f"fc_plot_mase_{target_id}_{freq}_{rel_mode}")

        disp_comp = comp_df.drop(columns=["model_key"]).copy()
        render_dataframe(styled_table(disp_comp))
        export_csv_button(disp_comp, f"comparaison_modeles_{target_id}.csv", "Exporter le benchmark (CSV)", key="fc_export_comp")

        # Transparence sur les modèles exclus et dépendances optionnelles
        excl_rows = [
            {"Modèle": MODEL_TIERS[k]["label_fr"], "Raison d'exclusion scientifique": reason}
            for k, reason in prepared.excluded_models.items()
        ]
        if not HAS_PROPHET:
            excl_rows.append(
                {"Modèle": "Prophet (optionnel)", "Raison d'exclusion scientifique": "Bibliothèque optionnelle non installée dans cet environnement."}
            )
        if excl_rows:
            with st.expander("Modèles non exécutés sur cette série (garde-fous scientifiques)", expanded=False):
                render_dataframe(pd.DataFrame(excl_rows))
        st.caption(
            f"Moteurs actifs : statistiques exactes (NumPy/SciPy) · XGBoost : "
            f"{'natif' if HAS_NATIVE_XGBOOST else 'GBDT régularisé L2 (NumPy/SciPy exact)'} · "
            f"Prophet : {'disponible' if HAS_PROPHET else 'optionnel non installé'}."
        )

    # =========================================================================
    # ONGLET 4 : BACKTESTING ET PERFORMANCES
    # =========================================================================
    with tab_bt:
        section_header(
            "Protocole chronologique Train / Validation / Test intact & Rolling-Origin Backtesting",
            f"Train : {split_meta['train_start']} → {split_meta['train_end']} (n={split_meta['n_train']}) · "
            f"Validation : {split_meta['val_start']} → {split_meta['val_end']} (n={split_meta['n_val']}) · "
            f"Test intact : {split_meta['test_start']} → {split_meta['test_end']} (n={split_meta['n_test']}).",
        )
        bt_model = st.selectbox(
            "Modèle à inspecter en backtesting",
            options=model_options,
            index=default_idx,
            format_func=lambda k: MODEL_LABELS_FR.get(k, k),
            key=f"fc_bt_model_{target_id}_{freq}_{rel_mode}",
        )
        bt_art = pipe["models"][bt_model]
        bt_data = bt_art["backtest"]
        residual_diag = bt_art.get("residual_diagnostics", {})
        st.caption(
            f"Diagnostics résiduels hors échantillon (n={residual_diag.get('n', 0)}) — "
            f"Ljung–Box p={format_number(residual_diag.get('ljung_box_pvalue'), 3)} · "
            f"ARCH LM p={format_number(residual_diag.get('arch_pvalue'), 3)} · "
            f"Jarque–Bera p={format_number(residual_diag.get('jarque_bera_pvalue'), 3)}. "
            "Tests descriptifs, à interpréter prudemment sur petits échantillons."
        )
        st.caption(
            f"Nested tuning par origine : {bt_data.get('n_folds_completed', 0)} fold(s) terminé(s) · "
            f"{bt_data.get('n_folds_skipped', 0)} ignoré(s) pour historique insuffisant. "
            "Chaque fold retune uniquement sur son passé ; les folds ignorés ne sont pas remplacés par un réglage futur."
        )

        c_bt1, c_bt2 = st.columns([1.3, 1.0], gap="medium")
        with c_bt1:
            fig_bt = plot_backtest_trajectories(
                hist_df=hist_df,
                bt_preds_df=bt_data["predictions_df"],
                model_label=bt_art["model_label"],
                unit=prepared.unit,
            )
            render_plotly(fig_bt, key=f"fc_plot_bt_{target_id}_{bt_model}_{freq}_{rel_mode}")
        with c_bt2:
            fig_res = plot_test_residuals(bt_art["test_df"], bt_art["model_label"], prepared.unit)
            render_plotly(fig_res, key=f"fc_plot_res_{target_id}_{bt_model}_{freq}_{rel_mode}")

        exog_backtest_df = bt_data.get("exogenous_forecast_df", pd.DataFrame())
        if not exog_backtest_df.empty:
            section_header("Erreur des variables exogènes projetées par origine")
            st.caption(
                "Les exogènes réelles de la fenêtre future servent uniquement à mesurer l'erreur après prévision ; "
                "elles ne sont jamais fournies au modèle lors du fold."
            )
            render_dataframe(styled_table(exog_backtest_df.round(3)))

        if not bt_data["folds_df"].empty:
            section_header("Performances détaillées par origine de backtesting (fenêtre expansive)")
            render_dataframe(styled_table(bt_data["folds_df"]))
            export_csv_button(
                bt_data["folds_df"],
                f"backtesting_folds_{target_id}_{bt_model}.csv",
                "Exporter les folds de backtesting (CSV)",
                key="fc_export_bt",
            )
        else:
            st.info(
                "Aucun fold imbriqué exploitable : l'historique antérieur est trop court pour retuner "
                "sans utiliser d'information future. Le backtesting n'est pas interprété comme preuve de performance."
            )

    # =========================================================================
    # ONGLET 5 : INCERTITUDE ET FIABILITÉ
    # =========================================================================
    with tab_unc:
        section_header(
            "Sensibilité aux données reconstruites & calibration des intervalles de prévision",
            "Compare la trajectoire prévue selon les 3 niveaux de fiabilité des données sources.",
        )
        best_art = pipe["models"][best_key]
        hp_items = tuple(sorted((k, str(v) if isinstance(v, (list, dict)) else v) for k, v in best_art["hyperparams"].items()))
        sens_df, sens_summary = _cached_sensitivity(
            df_full,
            indicator_key=target_spec["indicator_key"],
            segment=target_spec["segment"],
            zone=target_spec["zone"],
            model_key=best_key,
            horizon=int(horizon),
            frequency=freq,
            hyperparams_items=hp_items,
        )
        callout_box("Diagnostic de sensibilité aux données reconstruites", sens_summary, warning=True)
        render_dataframe(styled_table(sens_df))
        export_csv_button(sens_df, f"sensibilite_prevision_{target_id}.csv", "Exporter la sensibilité (CSV)", key="fc_export_sens")

        vintage_audit = pipe.get("vintage_audit", {})
        if vintage_audit:
            callout_box(
                "Audit de fuite temporelle liée à la reconstruction (Vintage-Aware)",
                f"Régime d'évaluation : {vintage_audit.get('evaluation_regime', '—')} · "
                f"Coupures backtesting alignées sur fin d'année civile (décembre) : "
                f"{vintage_audit.get('alignment_label_fr', 'Non précisé')}. "
                "Les intervalles 80 % / 95 % sont des bandes heuristiques pré-test (σ₁ · h^γ) : "
                "pour un horizon supérieur à la fenêtre de test validée, ils servent uniquement de repère indicatif.",
                warning=bool(vintage_audit.get("reconstructed_pct", 0.0) >= 50.0 or int(horizon) > int(split_meta["n_test"])),
            )

        # Contrôle empirique de couverture d'intervalle sur Test
        t_met = best_art["test_metrics"]
        kpi_row(
            [
                {
                    "label": "Part officielle de la série",
                    "value": f"{prepared.reliability.get('official_pct', 0.0):.1f}",
                    "unit": "%",
                    "period": f"Reconstruite : {prepared.seasonality_audit.get('reconstructed_pct', 0.0):.1f} %",
                    "tone": "success" if prepared.reliability.get("official_pct", 0.0) >= 70.0 else "amber",
                },
                {
                    "label": "Couverture empirique IC 80 %",
                    "value": format_number(t_met["picp_80"], 1),
                    "unit": "%",
                    "period": "Cible théorique : 80 %",
                    "tone": "teal",
                },
                {
                    "label": "Couverture empirique IC 95 %",
                    "value": format_number(t_met["picp_95"], 1),
                    "unit": "%",
                    "period": "Cible théorique : 95 %",
                    "tone": "teal",
                },
                {
                    "label": "Échelle résiduelle σ₁",
                    "value": format_number(best_art["sigma_fut"], 2),
                    "unit": prepared.unit,
                    "period": "Calibrée hors échantillon",
                    "tone": "default",
                },
            ]
        )

        # Hypothèses exogènes documentées si SARIMAX / ML a utilisé des variables exogènes
        exog_notes = best_art.get("exog_assumptions") or {}
        if not exog_notes and "sarimax" in pipe["models"]:
            exog_notes = pipe["models"]["sarimax"].get("exog_assumptions") or {}
        if exog_notes:
            with st.expander("Hypothèses causales sur les variables exogènes futures (SARIMAX / ML)", expanded=True):
                for col_ex, desc in exog_notes.items():
                    st.markdown(f"- **`{col_ex}`** : {desc}")

    # =========================================================================
    # ONGLET 6 : INTERPRÉTATION DES RÉSULTATS
    # =========================================================================
    with tab_interp:
        best_art = pipe["models"][best_key]
        t_met = best_art["test_metrics"]
        fut_df = best_art["future_df"]
        last_val = float(hist_df["value"].iloc[-1])
        end_val = float(fut_df["forecast"].iloc[-1])
        lo95_end = float(fut_df["lower_95"].iloc[-1])
        hi95_end = float(fut_df["upper_95"].iloc[-1])
        chg = ((end_val - last_val) / abs(last_val) * 100.0) if abs(last_val) > 1e-9 else 0.0

        section_header(
            "Synthèse interprétative et limites d'aide à la décision",
            "Conclusions strictement ancrées sur les métriques hors échantillon calculées.",
        )

        direction = "haussière" if chg > 2.0 else ("baissière" if chg < -2.0 else "quasi stable")
        insight_card(
            category="Trajectoire projetée",
            title=f"Tendance {direction} ({chg:+.1f} % à horizon {horizon} {'mois' if freq == 'MS' else 'an(s)'})",
            body=(
                f"Le modèle « {best_art['model_label']} » projette un passage de {format_number(last_val, 1)} à "
                f"{format_number(end_val, 1)} {prepared.unit} en fin d'horizon, avec un intervalle d'incertitude à 95 % "
                f"compris entre {format_number(lo95_end, 1)} et {format_number(hi95_end, 1)} {prepared.unit}."
            ),
            meta=f"Série : {target_spec['label_fr']} | Période historique : {prepared.reliability.get('period_str', '—')}",
            tone="teal",
        )

        mase_te = t_met["mase"]
        best_row_cmp = comp_df[comp_df["model_key"] == best_key]
        mae_ratio = (
            float(best_row_cmp["Ratio MAE vs Naïf (Test)"].iloc[0])
            if (not best_row_cmp.empty and "Ratio MAE vs Naïf (Test)" in best_row_cmp.columns and pd.notna(best_row_cmp["Ratio MAE vs Naïf (Test)"].iloc[0]))
            else None
        )
        beats_naive_test = mae_ratio is not None and mae_ratio < 1.0
        if beats_naive_test:
            perf_body = (
                f"Sur le jeu de test final intact ({split_meta['test_start']} → {split_meta['test_end']}, n={split_meta['n_test']}), "
                f"le modèle bat directement la persistance naïve sur les mêmes dates (Ratio MAE Test vs Naïf = {mae_ratio:.3f}, "
                f"MASE = {format_number(mase_te, 3)}, sMAPE = {format_number(t_met['smape'], 1)} %)."
            )
            perf_tone = "teal"
        else:
            ratio_txt = f"Ratio MAE Test vs Naïf = {mae_ratio:.3f} (≥ 1,0)" if mae_ratio is not None else "comparaison naïve indisponible"
            perf_body = (
                f"Sur le jeu de test final intact ({split_meta['test_start']} → {split_meta['test_end']}, n={split_meta['n_test']}), "
                f"le modèle n'améliore pas la persistance naïve sur les dates de test ({ratio_txt} ; "
                f"MASE = {format_number(mase_te, 3)}, sMAPE = {format_number(t_met['smape'], 1)} %) : "
                "interpréter la projection avec prudence."
            )
            perf_tone = "amber"
        insight_card(
            category="Validité hors échantillon",
            title="Comparaison aux modèles de référence (Baselines)",
            body=perf_body,
            meta=pipe["selection_rationale_fr"],
            tone=perf_tone,
        )

        insight_card(
            category="Limites scientifiques & gouvernance",
            title="Précautions obligatoires avant toute décision opérationnelle",
            body=(
                f"Part officielle directe de cette série : {prepared.reliability.get('official_pct', 0.0):.1f} % "
                f"(part reconstruite/mixte : {prepared.seasonality_audit.get('reconstructed_pct', 0.0):.1f} %). "
                "Aucune prévision statistique n'anticipe les décisions d'investissement futures (ouverture de nouvelles lignes, "
                "changements tarifaires majeurs ou chocs macroéconomiques). Les résultats doivent être croisés avec des scénarios."
            ),
            meta="Protocole sans fuite temporelle : hyperparamètres calibrés sur Validation uniquement, test final intact.",
            tone="error" if prepared.reliability.get("official_pct", 0.0) < 30.0 else "navy",
        )

        methodological_note(
            "Détails techniques du protocole de prévision",
            (
                "- **Prévention du Data Leakage** : tous les lags (`lag_1..12`), moyennes/écarts-types glissants et indicateurs de croissance sont calculés sur les seules observations passées (`<= t - 1`) et mis à jour récursivement.\n"
                "- **Exogènes causales** : les variables macroéconomiques/démographiques futures (IPC, chômage, population) sont projetées indépendamment depuis le passé d'entraînement uniquement.\n"
                "- **Validation stricte** : séparation chronologique Train / Validation (tuning) / Test final intact + backtesting à origine glissante (4 fenêtres expansives).\n"
                "- **Intervalles 80 % / 95 %** : calibrés sur les résidus hors échantillon avec élargissement croissant selon l'horizon $h$."
            ),
        )

    source_caption(
        ", ".join(prepared.reliability.get("sources", [])[:3]) or "mobilite_casa_settat_final.csv",
        "Prévisions statistiques conditionnelles — ne constituent pas une garantie de réalisation future.",
    )
    page_footer(int(df_full["Annee"].min()), int(df_full["Annee"].max()))


render_page()
