"""
Suite de tests de non-régression pour les corrections d'audit (MI-001 à MI-080).

Vérifie empiriquement chaque défaut P0 critique, l'intégrité des données, les agrégations
géographiques et temporelles, la statistique inférentielle, la prévision, le SIG, le cache
et la persistance de session.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.correlation_analysis import (
    build_aligned_indicator_panel,
    compute_lagged_cross_correlation,
    compute_pairwise_correlation,
    compute_partial_correlation,
    compute_raw_vs_detrended_correlation,
)
from src.descriptive_statistics import compute_indicator_descriptive_profile
from src.forecasting.backtesting import (
    chronological_train_val_test_split,
    run_full_forecasting_pipeline,
    tune_model_on_validation,
)
from src.forecasting.data_preparation import prepare_exogenous_predictors, prepare_forecast_series
from src.forecasting.models import fit_and_forecast
from src.forecasting.uncertainty import compute_forecast_reliability_sensitivity
from src.geo_loader import load_all_layers, load_geojson_layer, load_territory_mapping
from src.geo_processing import compute_province_indicator_table, filter_infrastructure_by_year
from src.hypothesis_testing import compare_multiple_groups, compare_two_groups
from src.indicator_registry import extract_clean_indicator_frame
from src.reconstruction.provenance import (
    CONSOLIDATED_CSV_SHA256_CRLF,
    CONSOLIDATED_CSV_SHA256_LF,
    compute_canonical_csv_sha256,
    verify_original_dataset_immutability,
)
from src.reconstruction.validation import _build_gap_masks
from src.reconstruction.audit import _calendar_aware_step_metrics
from src.regression_analysis import _fit_ridge_cv_numpy, run_explanatory_regression
from src.seasonality_analysis import compute_seasonality_profile
from src.statistical_insights import generate_automated_statistical_insights
from src.statistical_reliability import moving_block_bootstrap_ci
from src.time_series_analysis import (
    compute_acf_pacf,
    compute_stationarity_tests,
    compute_time_series_metrics,
    prepare_regular_time_series,
)
from ui.chart_theme import compute_transport_comparison
from ui.data_context import DATA_FILE, load_mobility_dataset

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    return pd.read_csv(DATA_FILE, encoding="utf-8-sig", low_memory=False)


@pytest.fixture(scope="module")
def enriched_df() -> pd.DataFrame:
    return load_mobility_dataset(str(DATA_FILE))


def test_reconstruction_audit_january_jump_does_not_bridge_calendar_gaps() -> None:
    dates = pd.to_datetime(["2021-01-01", "2021-02-01", "2022-01-01", "2022-02-01"])
    values = [100.0, 110.0, 1000.0, 1100.0]

    result = _calendar_aware_step_metrics(dates, values)

    # Le grand saut février 2021 -> janvier 2022 n'est pas un MoM valide.
    assert result["jan_mean_pct"] is None
    assert result["other_mean_pct"] == pytest.approx(10.0)
    assert result["jan_other_ratio"] is None


def test_reconstruction_audit_year_profile_correlation_does_not_bridge_missing_year() -> None:
    dates = pd.date_range("2020-01-01", periods=12, freq="MS").append(
        pd.date_range("2022-01-01", periods=12, freq="MS")
    )
    values = np.tile(np.arange(1.0, 13.0), 2)

    result = _calendar_aware_step_metrics(dates, values)

    assert result["monthly_share_std"] is not None
    assert result["year_profile_corr"] is None


# =============================================================================
# 1. LES 5 DÉFAUTS P0 CRITIQUES (MI-001 à MI-005)
# =============================================================================


def test_mi001_regional_flows_not_double_counted(raw_df: pd.DataFrame) -> None:
    acc = extract_clean_indicator_frame(raw_df, "accidents")
    acc_ts = prepare_regular_time_series(acc, "accidents", frequency="MS")["series_df"]
    assert float(acc_ts.loc[acc_ts["date"] == "2020-01-01", "value"].iloc[0]) == 2486.0
    assert float(acc_ts.loc[acc_ts["date"] == "2016-01-01", "value"].iloc[0]) == 1983.0

    reg = extract_clean_indicator_frame(raw_df, "new_registrations")
    reg_ts = prepare_regular_time_series(reg, "new_registrations", frequency="MS")["series_df"]
    assert float(reg_ts.loc[reg_ts["date"] == "2020-01-01", "value"].iloc[0]) == 6335.0
    assert float(reg_ts.loc[reg_ts["date"] == "2014-01-01", "value"].iloc[0]) == 4704.0

    # La saisonnalité utilise également le grain unique (aucun doublement)
    seas = compute_seasonality_profile(acc, "accidents")
    assert seas["success"]
    assert float(seas["year_month_matrix"].loc[2020, "Jan"]) == 2486.0


def test_mi002_stock_aggregation_and_row_order_invariance(raw_df: pd.DataFrame) -> None:
    pop = extract_clean_indicator_frame(raw_df, "population")
    ts1 = prepare_regular_time_series(pop, "population", frequency="MS")["series_df"]
    assert float(ts1.loc[ts1["date"] == "2020-01-01", "value"].iloc[0]) == 7302928.0

    # Permutations aléatoires : résultats strictement identiques sur 100 % des dates
    for seed in (7, 42, 99):
        shuf = pop.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        ts2 = prepare_regular_time_series(shuf, "population", frequency="MS")["series_df"]
        pd.testing.assert_series_equal(ts1["value"], ts2["value"], check_exact=False, rtol=1e-12)


def test_mi003_annual_traffic_day_weighted_tmja(raw_df: pd.DataFrame) -> None:
    a3 = prepare_forecast_series(raw_df, "daily_flow", segment="Autoroute_A3_A31", zone="Casa-Berrechid-Settat", frequency="MS")
    a3_pipe = run_full_forecasting_pipeline(a3, horizon=12, selected_models=["naive", "seasonal_naive"])
    p2030 = a3_pipe["projection_2030_df"]
    val_2025 = float(p2030.loc[p2030["Année"] == 2025, "Valeur annuelle"].iloc[0])
    assert abs(val_2025 - 42269.56) < 0.05

    posts = prepare_forecast_series(raw_df, "daily_flow", segment="Trafic_Routier_Postes_Permanents", zone="Region Casablanca-Settat", frequency="MS")
    posts_pipe = run_full_forecasting_pipeline(posts, horizon=12, selected_models=["naive", "seasonal_naive"])
    val_2024 = float(posts_pipe["projection_2030_df"].loc[posts_pipe["projection_2030_df"]["Année"] == 2024, "Valeur annuelle"].iloc[0])
    # 2024 est bissextile (366 jours) -> 13 462,34 véh./jour
    assert abs(val_2024 - 13462.34) < 0.05


def test_mi004_population_forecast_both_frequencies(raw_df: pd.DataFrame) -> None:
    for freq in ("MS", "YS"):
        prep = prepare_forecast_series(
            raw_df,
            indicator_key="population",
            segment="Contexte_Demographique",
            zone="Préfecture de Casablanca",
            frequency=freq,
        )
        assert prep.is_eligible
        pipe = run_full_forecasting_pipeline(prep, horizon=12 if freq == "MS" else 5, selected_models=["naive"])
        assert pipe["success"]
        assert not pipe["projection_2030_df"].empty


def test_mi005_indicator_level_provenance_excludes_estimated_cells(raw_df: pd.DataFrame) -> None:
    # Décembre 2012 Tramway (26,67 min) est dans KPI_Estimes malgré Statut_Donnee=Reelle_Officielle
    tt_off = extract_clean_indicator_frame(raw_df, "travel_time", reliability_mode="official_only")
    assert tt_off.empty


# =============================================================================
# 2. INTÉGRITÉ, CHECKSUMS, SCHÉMA, CACHE & EXPORT (MI-006, 014, 055–060)
# =============================================================================


def test_mi006_cross_platform_lf_crlf_checksum(tmp_path: Path) -> None:
    raw_bytes = DATA_FILE.read_bytes()
    lf_file = tmp_path / "lf.csv"
    crlf_file = tmp_path / "crlf.csv"
    corrupt_file = tmp_path / "corrupt.csv"

    lf_bytes = raw_bytes.replace(b"\r\n", b"\n")
    crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")
    lf_file.write_bytes(lf_bytes)
    crlf_file.write_bytes(crlf_bytes)
    corrupt_file.write_bytes(lf_bytes[:-2] + b"9\n")

    assert compute_canonical_csv_sha256(lf_file) == CONSOLIDATED_CSV_SHA256_LF
    assert compute_canonical_csv_sha256(crlf_file) == CONSOLIDATED_CSV_SHA256_LF
    assert verify_original_dataset_immutability(lf_file, CONSOLIDATED_CSV_SHA256_LF)["immutable"] is True
    assert verify_original_dataset_immutability(crlf_file, CONSOLIDATED_CSV_SHA256_CRLF)["immutable"] is True
    assert verify_original_dataset_immutability(corrupt_file, CONSOLIDATED_CSV_SHA256_LF)["immutable"] is False


def test_mi014_isolated_random_gap_masks_strict_singletons() -> None:
    masks = _build_gap_masks(n=48, scenarios=["isolated_random"], seed=42)
    assert len(masks) == 5
    for _, gap_len, mask in masks:
        assert gap_len == 1
        # Aucune paire d'indices consécutifs ne doit être masquée simultanément
        assert not bool(np.any(mask[:-1] & mask[1:]))


def test_mi056_mi057_mi058_schema_duplicates_and_cache_invalidation(tmp_path: Path) -> None:
    sample_csv = tmp_path / "sample.csv"
    base_rows = pd.read_csv(DATA_FILE, nrows=3)
    base_rows.to_csv(sample_csv, index=False)
    df1 = load_mobility_dataset(str(sample_csv))
    assert len(df1) == 3

    # MI-058 : écrasement sur place avec 4 lignes -> cache invalidé immédiatement
    four_rows = pd.read_csv(DATA_FILE, nrows=4)
    four_rows.to_csv(sample_csv, index=False)
    df2 = load_mobility_dataset(str(sample_csv))
    assert len(df2) == 4

    # MI-056 : colonne obligatoire manquante rejetée
    bad_schema = tmp_path / "bad_schema.csv"
    four_rows.drop(columns=["Voyageurs_Mois"]).to_csv(bad_schema, index=False)
    with pytest.raises(ValueError, match="Schéma CSV invalide"):
        load_mobility_dataset(str(bad_schema))

    # MI-056 : clés composites dupliquées rejetées
    dup_csv = tmp_path / "dup.csv"
    pd.concat([four_rows, four_rows.iloc[[0]]], ignore_index=True).to_csv(dup_csv, index=False)
    with pytest.raises(ValueError, match="dupliquées"):
        load_mobility_dataset(str(dup_csv))

    # MI-057 : quarantaine des dates invalides / clés nulles / valeurs overflow
    bad_vals = four_rows.copy()
    bad_vals.loc[0, "Date"] = "not-a-date"
    bad_vals.loc[1, "Voyageurs_Mois"] = 1e18
    bad_csv = tmp_path / "bad_vals.csv"
    bad_vals.to_csv(bad_csv, index=False)
    cleaned = load_mobility_dataset(str(bad_csv))
    assert len(cleaned) == 3
    assert cleaned.attrs["validation_report"]["quarantined_invalid_date"] == 1
    assert cleaned.attrs["validation_report"]["overflow_numeric_cells"] >= 1


def test_mi060_raw_quarter_preserved(enriched_df: pd.DataFrame) -> None:
    assert "Trimestre_Raw" in enriched_df.columns
    assert set(enriched_df["Trimestre_Raw"].dropna().unique()) <= {"T1", "T2", "T3", "T4"}


# =============================================================================
# 3. BI, SIG & COMPARABILITÉ (MI-016, 018, 019, 020, 021, 026, 030, 067)
# =============================================================================


def test_mi016_incomplete_years_flagged_in_annual_series(raw_df: pd.DataFrame) -> None:
    ipc = extract_clean_indicator_frame(raw_df, "ipc_transport", zones=["Casablanca"])
    prep = prepare_regular_time_series(ipc, "ipc_transport", frequency="YS", exclude_incomplete_years=False)
    assert 2026 in prep["incomplete_years"]
    prep_ex = prepare_regular_time_series(ipc, "ipc_transport", frequency="YS", exclude_incomplete_years=True)
    assert 2026 not in set(prep_ex["series_df"]["date"].dt.year.tolist())


def test_mi018_casablanca_registration_ranking_sums_subzones(raw_df: pd.DataFrame) -> None:
    insights = generate_automated_statistical_insights(raw_df, reliability_mode="all_observations")
    disp = [ins for ins in insights if ins.category == "Disparités territoriales"]
    assert disp
    # La moyenne consolidée de Casablanca (240 mois) est ~4 514,6 et non 1 271,7/ligne
    assert "4,514.6" in disp[0].finding_fr or "4 514" in disp[0].finding_fr


def test_mi019_mi020_mi021_gis_zeros_no_future_fallback_and_opening_months(enriched_df: pd.DataFrame) -> None:
    layers = load_all_layers()
    mapping = load_territory_mapping()

    # MI-019 : Nouaceur 2016 a 1 décès sur 12 mois -> 0,0833/mois (ne pas supprimer les 11 zéros !)
    gdf_dec, _, _ = compute_province_indicator_table(
        enriched_df, layers["provinces"], "deces", mapping_df=mapping, selected_year=2016
    )
    noua_val = float(gdf_dec.loc[gdf_dec["territory_id"] == "nouaceur", "value"].iloc[0])
    assert abs(noua_val - (1.0 / 12.0)) < 1e-4

    # MI-020 : 1960 accidents ne doit JAMAIS substituer l'année future 2016
    gdf_1960, rank_1960, meta_1960 = compute_province_indicator_table(
        enriched_df, layers["provinces"], "accidents", mapping_df=mapping, selected_year=1960, allow_year_fallback=True
    )
    assert meta_1960["used_year"] is None
    assert rank_1960.empty

    # MI-020 : Population 2024 = stock fin de période (décembre 2024), pas moyenne annuelle
    gdf_pop, _, _ = compute_province_indicator_table(
        enriched_df, layers["provinces"], "population", mapping_df=mapping, selected_year=2024
    )
    casa_dec_2024 = float(
        enriched_df[
            (enriched_df["Segment"] == "Contexte_Demographique")
            & (enriched_df["Zone"] == "Préfecture de Casablanca")
            & (enriched_df["Annee"] == 2024)
        ]
        .sort_values("Date")["Population_Totale"]
        .iloc[-1]
    )
    assert abs(float(gdf_pop.loc[gdf_pop["territory_id"] == "casablanca", "value"].iloc[0]) - casa_dec_2024) < 1e-6

    # MI-021 : Janvier 2024 masque Busway (ouvre mars 2024) et T3/T4 (ouvrent sept. 2024)
    bw_jan24 = filter_infrastructure_by_year(layers["busway_stations"], selected_year=2024, selected_month=1)
    bw_apr24 = filter_infrastructure_by_year(layers["busway_stations"], selected_year=2024, selected_month=4)
    assert len(bw_jan24) == 0
    assert len(bw_apr24) > 0


def test_mi026_transport_comparison_active_exposure(enriched_df: pd.DataFrame) -> None:
    comp = compute_transport_comparison(enriched_df, include_benchmarks=False)
    bw_row = comp[comp["Mode de transport"] == "Busway de Casablanca"].iloc[0]
    assert bw_row["Période active"] == "2024–2025"
    assert int(bw_row["Mois actifs"]) == 22


def test_mi030_heterogeneous_daily_flow_units_blocked(raw_df: pd.DataFrame) -> None:
    df_all = extract_clean_indicator_frame(raw_df, "daily_flow")
    prep = prepare_regular_time_series(df_all, "daily_flow", frequency="MS")
    assert prep["unit_conflict"] is True
    assert prep["series_df"].empty


def test_mi067_corrupt_geojson_reports_error_metadata(tmp_path: Path) -> None:
    bad_dir = tmp_path / "data" / "geographic" / "boundaries"
    bad_dir.mkdir(parents=True)
    (bad_dir / "region.geojson").write_text("{corrupt json", encoding="utf-8")
    gdf = load_geojson_layer("region", base_dir=str(tmp_path))
    assert gdf.empty
    assert gdf.attrs.get("load_status") == "invalid"
    assert gdf.attrs.get("load_error")


# =============================================================================
# 4. MOTEURS STATISTIQUES & INFÉRENTIELS (MI-031 à MI-040, 077–079)
# =============================================================================


def test_mi031_diff_and_lag_stay_within_territory(raw_df: pd.DataFrame) -> None:
    panel, _ = build_aligned_indicator_panel(raw_df, ["accidents", "fatalities"])
    assert "territory_id" in panel.columns
    # Avec 9 territoires sur 36 mois (2016, 2017, 2020 avec trou 2018-2019 -> 24+12 mois),
    # chaque territoire a (23 + 11) = 34 diffs valides -> 9 * 34 = 306 diffs (jamais 323 !)
    cmp = compute_raw_vs_detrended_correlation(panel, "accidents", "fatalities")
    assert cmp["detrended"]["n"] <= 306

    lag_df = compute_lagged_cross_correlation(
        panel["accidents"],
        panel["fatalities"],
        max_lag=3,
        use_diff=True,
        dates=panel["_date"],
        territories=panel["territory_id"],
    )
    assert not lag_df.empty
    n_lag1 = int(lag_df.loc[lag_df["lag"] == 1, "n"].iloc[0])
    assert n_lag1 < 306


def test_mi032_zone_alias_resolves_canonically(raw_df: pd.DataFrame) -> None:
    # "Casablanca" doit résoudre vers "Préfecture de Casablanca" sur population sans retomber sur une autre province
    pop_casa = extract_clean_indicator_frame(raw_df, "population", zones=["Casablanca"])
    assert not pop_casa.empty
    assert set(pop_casa["territory_id"].unique()) == {"casablanca"}


def test_mi033_mi078_partial_kendall_not_silent_pearson() -> None:
    rng = np.random.default_rng(1)
    df_p = pd.DataFrame({"x": rng.normal(size=40), "y": rng.normal(size=40), "z": np.arange(40, dtype=float)})
    res = compute_partial_correlation(df_p, "x", "y", ["z"], method="kendall")
    assert res["method"] == "spearman_rank_residuals"
    assert len(res["warnings"]) >= 1

    # Tied plateaus -> p_value_valid False and Fisher CI withheld on Spearman
    tied_x = np.repeat([1.0, 2.0, 3.0], 10)
    tied_y = np.repeat([10.0, 20.0, 30.0], 10)
    c_res = compute_pairwise_correlation(tied_x, tied_y, method="spearman")
    assert c_res["heavy_ties"] is True
    assert c_res["ci_low"] is None
    assert c_res["p_value_valid"] is False


def test_mi034_mi035_regression_forward_cv_and_whole_date_panel_split() -> None:
    # Panel de 9 territoires × 20 dates = 180 lignes : le split ne doit JAMAIS couper un même mois
    dates = pd.date_range("2020-01-01", periods=20, freq="MS")
    rows = []
    rng = np.random.default_rng(7)
    for d in dates:
        for t in range(9):
            x = float(rng.normal(10, 2))
            rows.append({"_date": d, "territory_id": f"t{t}", "x": x, "y": 2.0 * x + float(rng.normal(0, 0.5))})
    panel = pd.DataFrame(rows)
    res = run_explanatory_regression(panel, target_col="y", feature_cols=["x"], model_type="ridge", train_ratio=0.8)
    assert res["success"]
    # 80 % de 20 dates = 16 dates * 9 territoires = 144 lignes exactes (aucune date coupée)
    assert res["n_train"] == 144
    assert res["n_test"] == 36

    # Ridge CV interne strictement forward-expanding
    X_tr = rng.normal(size=(30, 2))
    y_tr = 3.0 * X_tr[:, 0] + rng.normal(0, 0.1, size=30)
    beta, mu, alpha = _fit_ridge_cv_numpy(X_tr, y_tr)
    assert np.all(np.isfinite(beta)) and np.isfinite(mu) and alpha > 0


def test_mi036_mi037_hypothesis_paired_alignment_and_constant_multi_groups() -> None:
    # MI-036 : séries appariées avec NaN décalés -> alignées conjointement par index
    sa = pd.Series([10.0, np.nan, 12.0, 14.0, 16.0], index=[0, 1, 2, 3, 4])
    sb = pd.Series([9.0, 11.0, np.nan, 13.0, 15.0], index=[0, 1, 2, 3, 4])
    res_p = compare_two_groups(sa, sb, paired=True)
    assert res_p["success"]
    assert res_p["n_a"] == 3 and res_p["n_b"] == 3
    assert abs(res_p["diff_mean"] - 1.0) < 1e-9

    # MI-037 : 3 groupes constants identiques -> success=False (jamais NaN avec success=True)
    res_m = compare_multiple_groups({"A": [1, 1, 1, 1, 1], "B": [1, 1, 1, 1, 1], "C": [1, 1, 1, 1, 1]})
    assert res_m["success"] is False


def test_mi038_mi077_zero_base_growth_and_contiguous_acf_stationarity() -> None:
    # MI-038 : 2, 0, 3 -> aucune valeur infinie
    sdf = pd.DataFrame({"date": pd.date_range("2022-01-01", periods=3, freq="MS"), "value": [2.0, 0.0, 3.0]})
    met = compute_time_series_metrics(sdf, frequency="MS")
    assert met["kpis"]["mean_mom_pct"] is None or np.isfinite(met["kpis"]["mean_mom_pct"])
    assert not np.isinf(met["enriched_df"]["mom_pct"].dropna()).any()

    # MI-077 : lacune de 24 mois ne doit jamais être comprimée pour ACF/ADF
    idx_gap = pd.date_range("2016-01-01", "2020-12-01", freq="MS")
    vals = pd.Series(np.arange(len(idx_gap), dtype=float), index=idx_gap)
    vals.loc["2018-01-01":"2019-12-01"] = np.nan
    acf_res = compute_acf_pacf(vals)
    assert acf_res["success"]
    # Le plus long bloc continu est 2016-2017 (24 mois), jamais 36 mois comprimés !
    assert acf_res["n"] == 24
    assert acf_res["gap_info"]["had_gaps"] is True

    # Janvier seul sur 5 ans -> bloc continu de longueur 1 -> refus propre
    jan_only = pd.Series([10.0, 12.0, 11.0, 13.0, 15.0], index=pd.to_datetime(["2018-01-01", "2019-01-01", "2020-01-01", "2021-01-01", "2022-01-01"]))
    assert compute_acf_pacf(jan_only)["success"] is False
    assert compute_stationarity_tests(jan_only)["success"] is False


def test_mi039_mi040_mi079_descriptive_missingness_weights_and_cluster_bootstrap(raw_df: pd.DataFrame) -> None:
    # MI-039 : accidents provinciaux 2016–2020 ont une lacune 2018–2019 -> missing_pct > 0
    prof_acc = compute_indicator_descriptive_profile(raw_df, "accidents", year_range=(2016, 2020))
    assert prof_acc["summary"]["missing_pct"] > 30.0

    # MI-040 : saturation_rate ne doit PAS recevoir de pondération démographique
    prof_sat = compute_indicator_descriptive_profile(raw_df, "saturation_rate")
    assert prof_sat["summary"]["weighted_mean"] is None

    # MI-079 : block bootstrap multi-territoires utilise le mode date_cluster_block
    dates = np.repeat(pd.date_range("2020-01-01", periods=15, freq="MS"), 3)
    groups = np.tile(["casa", "settat", "mohammedia"], 15)
    vals = np.linspace(10.0, 50.0, len(dates))
    bb = moving_block_bootstrap_ci(vals, dates=dates, groups=groups, n_boot=100)
    assert bb["valid"] and bb["resampling_mode"] == "date_cluster_block"


# =============================================================================
# 5. PRÉVISION, TUNING, EXOGÈNES & SENSIBILITÉ (MI-041 à 054, 075, 076)
# =============================================================================


def test_mi041_mi042_mi076_forecast_no_bfill_recomputed_reliability_and_annual_units(raw_df: pd.DataFrame) -> None:
    # MI-041 : aucun backfill de population 2014 sur 2012-12 Tramway
    tram_dates = pd.date_range("2012-12-01", "2025-12-01", freq="MS")
    exog = prepare_exogenous_predictors(raw_df, pd.Series(tram_dates), frequency="MS", exclude_indicator="monthly_passengers")
    assert "exog_population_casa" not in exog.columns

    # MI-042 : Bus tronqué 2005–2022 -> part officielle = 72/216 = 33,3 % (et non 25 % de 1997–2022)
    bus = prepare_forecast_series(raw_df, "monthly_passengers", segment="Bus_Casa", zone="Grand Casablanca", frequency="MS")
    assert abs(bus.reliability["official_pct"] - 33.3) < 0.2

    # MI-076 : Tramway annuel porte l'unité voyageurs/an (jamais voyageurs/mois)
    tram_y = prepare_forecast_series(raw_df, "monthly_passengers", segment="Tramway_Casa", frequency="YS")
    assert tram_y.unit == "voyageurs/an"
    # MI-048 : RF/XGB exclus sur Tramway annuel (n < 24) pour éviter le repli silencieux SES
    assert "random_forest" not in tram_y.eligible_models
    assert "xgboost" not in tram_y.eligible_models


def test_mi046_sarima_tuning_roundtrip_persists_use_seasonal_diff(raw_df: pd.DataFrame) -> None:
    prep = prepare_forecast_series(raw_df, "monthly_passengers", segment="Bus_Casa", zone="Grand Casablanca", frequency="MS")
    sdf = prep.series_df.sort_values("date").reset_index(drop=True)
    tr_end, val_end = chronological_train_val_test_split(len(sdf), frequency="MS")
    best_hp, _, val_pred = tune_model_on_validation(
        "sarima",
        sdf["date"].iloc[:tr_end],
        sdf["value"].to_numpy(dtype=float)[:tr_end],
        sdf["date"].iloc[tr_end:val_end],
        sdf["value"].to_numpy(dtype=float)[tr_end:val_end],
        prep.exog_df,
        frequency="MS",
    )
    assert "use_seasonal_diff" in best_hp
    replay = fit_and_forecast(
        "sarima",
        sdf["date"].iloc[:tr_end],
        sdf["value"].to_numpy(dtype=float)[:tr_end],
        horizon=val_end - tr_end,
        frequency="MS",
        hyperparams=best_hp,
    )
    assert np.allclose(val_pred, replay.point_forecast, rtol=1e-9, atol=1e-6)


def test_mi049_short_annual_split_does_not_crash() -> None:
    for n in range(4, 15):
        tr_end, val_end = chronological_train_val_test_split(n, frequency="YS")
        assert 2 <= tr_end < val_end < n


def test_mi044_mi050_vintage_audit_busway_and_test_naive_ratio(raw_df: pd.DataFrame) -> None:
    bw = prepare_forecast_series(raw_df, "monthly_passengers", segment="Busway_Casa", frequency="MS")
    pipe = run_full_forecasting_pipeline(bw, horizon=6, selected_models=["naive", "moving_average"])
    assert pipe["success"]
    assert "Ratio MAE vs Naïf (Test)" in pipe["comparison_df"].columns
    va = pipe["vintage_audit"]
    assert va["year_end_aligned_backtest"] is False
    assert "relevés mensuels directs" not in va["alignment_label_fr"]


def test_mi075_reliability_sensitivity_aligns_common_origin(raw_df: pd.DataFrame) -> None:
    sens_df, _ = compute_forecast_reliability_sensitivity(
        raw_df,
        indicator_key="monthly_passengers",
        segment="Bus_Casa",
        zone="Grand Casablanca",
        model_key="exponential_smoothing",
        horizon=6,
        frequency="MS",
    )
    assert "Origine utilisée" in sens_df.columns
    origins = sens_df["Origine utilisée"].replace("—", np.nan).dropna().unique().tolist()
    assert len(origins) == 1, f"Origines non alignées dans la sensibilité : {origins}"


# =============================================================================
# 6. PROVENANCE RGPH & STATUTS DE VALIDATION DES LACUNES LONGUES (MI-081)
# =============================================================================


def test_rgph_2014_and_2024_provincial_anchors_match_hcp(raw_df: pd.DataFrame) -> None:
    """Les 9 ancrages provinciaux officiels doivent sommer exactement aux tableaux HCP."""
    expected = {
        "2014-09": {
            "Province de Benslimane": 233123,
            "Province de Berrechid": 484518,
            "Province d'El Jadida": 786716,
            "Province de Médiouna": 172680,
            "Province de Nouaceur": 333604,
            "Province de Settat": 634184,
            "Province de Sidi Bennour": 452448,
            "Préfecture de Casablanca": 3359818,
            "Préfecture de Mohammadia": 404648,
        },
        "2024-09": {
            "Province de Benslimane": 279517,
            "Province de Berrechid": 640657,
            "Province d'El Jadida": 914367,
            "Province de Médiouna": 345787,
            "Province de Nouaceur": 672324,
            "Province de Settat": 652292,
            "Province de Sidi Bennour": 451930,
            "Préfecture de Casablanca": 3218036,
            "Préfecture de Mohammadia": 514057,
        },
    }
    expected_totals = {"2014-09": 6861739, "2024-09": 7688967}

    for census_date, expected_by_zone in expected.items():
        census = raw_df.loc[
            (raw_df["Segment"] == "Contexte_Demographique")
            & (raw_df["Date"] == census_date)
            & (raw_df["Statut_Donnee"] == "Reelle_Officielle")
            & raw_df["Zone"].isin(expected_by_zone),
            ["Zone", "Population_Totale"],
        ]
        actual = dict(zip(census["Zone"], census["Population_Totale"].astype(int)))
        assert actual == expected_by_zone
        assert sum(actual.values()) == expected_totals[census_date]


def test_long_gap_reconstruction_metadata_is_explicitly_extrapolated() -> None:
    meta_path = ROOT / "data" / "reconstruction" / "reconstruction_metadata.csv"
    meta = pd.read_csv(meta_path, low_memory=False)

    bus = meta.loc[
        (meta["Segment"] == "Bus_Casa")
        & (meta["Zone"] == "Grand Casablanca")
        & (meta["Indicator"] == "Voyageurs_Mois")
        & meta["Date"].astype(str).str.match(r"^201[4-8]-"),
    ]
    assert len(bus) == 60
    assert set(pd.to_numeric(bus["Gap_Length"], errors="coerce")) == {60.0}
    assert set(bus["Validation_Status"]) == {"Validation extrapolée (lacune 60 mois > banc 12 mois)"}

    safety = meta.loc[
        (meta["Segment"] == "Securite_Routiere")
        & (meta["Zone"] == "Grand Casablanca")
        & (meta["Indicator"] == "Nombre_Accidents")
        & meta["Date"].astype(str).str.match(r"^200[8-9]-|^201[0-1]-"),
    ]
    assert len(safety) == 48
    assert set(pd.to_numeric(safety["Gap_Length"], errors="coerce")) == {48.0}
    assert set(safety["Validation_Status"]) == {"Validation extrapolée (lacune 48 mois > banc 6 mois)"}
