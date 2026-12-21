"""Tests automatisés pour le module de prévision et d'intelligence prédictive."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.forecasting.backtesting import (
    build_annual_2030_projection,
    chronological_train_val_test_split,
    run_full_forecasting_pipeline,
    run_rolling_origin_backtest,
)
from src.forecasting.data_preparation import (
    audit_forecastable_series,
    prepare_forecast_series,
)
from src.forecasting.evaluation import compute_forecast_metrics, compute_residual_diagnostics, select_best_model
from src.forecasting.features import build_supervised_dataset, forecast_exogenous_causally
from src.forecasting.models import fit_and_forecast
from src.forecasting.uncertainty import (
    compute_forecast_reliability_sensitivity,
    compute_interval_coverage,
    compute_interval_width_pct,
    compute_prediction_intervals,
    estimate_residual_scale,
)

DATA_PATH = Path(__file__).resolve().parents[1] / "mobilite_casa_settat_final.csv"


@pytest.fixture(scope="module")
def real_df() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def test_series_eligibility_and_complex_model_guards(real_df: pd.DataFrame) -> None:
    # Busway (22 mois) : doit bloquer les modèles complexes et la projection 2030
    bw = prepare_forecast_series(real_df, "monthly_passengers", segment="Busway_Casa")
    assert bw.is_eligible is True
    assert bw.n_observed < 24
    assert "naive" in bw.eligible_models
    assert "sarima" not in bw.eligible_models
    assert "random_forest" not in bw.eligible_models
    assert "xgboost" not in bw.eligible_models
    assert bw.projection_2030_justified is False

    # Tarif moyen Tramway (2 valeurs paliers) : rejeté comme quasi-constant
    fare = prepare_forecast_series(real_df, "average_fare", segment="Tramway_Casa")
    assert fare.is_eligible is False

    # IPC Transport Casablanca (116 mois, 100 % officiel) : éligible tous paliers + 2030
    ipc = prepare_forecast_series(real_df, "ipc_transport", segment="Contexte_Economique_IPC", zone="Casablanca")
    assert ipc.is_eligible is True
    assert ipc.reliability["official_pct"] == 100.0
    assert "sarima" in ipc.eligible_models
    assert "xgboost" in ipc.eligible_models
    assert ipc.projection_2030_justified is True

    # Même série tronquée à environ 36 mois : l'horizon jusqu'en 2030 dépasse l'historique.
    ipc_short = real_df[
        (real_df["Segment"] == "Contexte_Economique_IPC")
        & (real_df["Zone"] == "Casablanca")
        & (real_df["Date"] >= "2023-09")
    ].copy()
    short_prep = prepare_forecast_series(
        ipc_short, "ipc_transport", segment="Contexte_Economique_IPC", zone="Casablanca"
    )
    assert short_prep.n_observed < 52
    assert short_prep.projection_2030_justified is False
    assert "horizon" in short_prep.projection_2030_reason.lower()

    # Audit global du catalogue
    audit = audit_forecastable_series(real_df)
    assert len(audit) >= 10


def test_zero_temporal_data_leakage_in_features() -> None:
    dates = pd.date_range("2018-01-01", periods=60, freq="MS")
    vals_a = np.linspace(100.0, 220.0, 60) + 10.0 * np.sin(2.0 * np.pi * np.arange(60) / 12.0)
    vals_b = vals_a.copy()
    # Modifier massivement le futur à partir de l'index 40
    vals_b[40:] = vals_b[40:] * 5.0 + 9999.0

    X_a, _, _ = build_supervised_dataset(pd.Series(dates), vals_a, frequency="MS", min_warmup=12)
    X_b, _, _ = build_supervised_dataset(pd.Series(dates), vals_b, frequency="MS", min_warmup=12)

    # La ligne correspondant à t=40 (index 40 - 12 = 28) ne doit contenir AUCUNE information de vals[40:]
    row_idx_t40 = 40 - 12
    np.testing.assert_allclose(X_a.iloc[: row_idx_t40 + 1].to_numpy(), X_b.iloc[: row_idx_t40 + 1].to_numpy())

    # Projection exogène causale : longueur exacte et valeurs finies
    ex_tr = pd.DataFrame({"date": dates[:40], "exog_ipc": np.linspace(100, 120, 40)})
    ex_fut, notes = forecast_exogenous_causally(ex_tr, pd.DatetimeIndex(dates[40:52]))
    assert len(ex_fut) == 12
    assert np.isfinite(ex_fut["exog_ipc"]).all()
    assert "exog_ipc" in notes


def test_all_ten_models_on_controlled_seasonal_signal() -> None:
    n = 72
    dates = pd.Series(pd.date_range("2018-01-01", periods=n, freq="MS"))
    t = np.arange(n, dtype=float)
    y = 100.0 + 0.8 * t + 18.0 * np.sin(2.0 * np.pi * t / 12.0)
    exog = pd.DataFrame({"date": dates, "exog_driver": 50.0 + 0.4 * t})

    y_tr, y_te = y[:60], y[60:]
    d_tr = dates.iloc[:60]

    all_models = [
        "naive",
        "seasonal_naive",
        "moving_average",
        "exponential_smoothing",
        "holt_winters",
        "arima",
        "sarima",
        "sarimax",
        "random_forest",
        "xgboost",
    ]
    mases: dict[str, float] = {}
    for m_key in all_models:
        res = fit_and_forecast(m_key, d_tr, y_tr, horizon=12, frequency="MS", exog_df=exog.iloc[:60])
        assert len(res.point_forecast) == 12
        assert np.all(np.isfinite(res.point_forecast))
        assert np.all(res.point_forecast >= 0.0)
        met = compute_forecast_metrics(y_te, res.point_forecast, y_tr, season=12)
        assert met["mae"] is not None
        assert met["mase"] is not None
        mases[m_key] = float(met["mase"])

    # Les modèles saisonniers doivent nettement surpasser la référence naïve sur un signal saisonnier pur
    assert mases["holt_winters"] < mases["naive"]
    assert mases["sarima"] < mases["naive"]


def test_evaluation_metrics_and_intervals() -> None:
    y_train = np.array([10, 12, 11, 13, 12, 14, 15, 16], dtype=float)
    y_true = np.array([0.0, 20.0, 22.0])  # contient un zéro -> MAPE doit être None
    y_pred = np.array([1.0, 19.0, 23.0])

    pis = compute_prediction_intervals(y_pred, sigma_1=2.0, model_key="arima", allow_non_negative=True)
    assert np.all(pis["lower_95"] <= pis["lower_80"])
    assert np.all(pis["lower_80"] <= y_pred)
    assert np.all(y_pred <= pis["upper_80"])
    assert np.all(pis["upper_80"] <= pis["upper_95"])
    assert np.all(pis["lower_95"] >= 0.0)

    met = compute_forecast_metrics(
        y_true, y_pred, y_train, season=1,
        lower_80=pis["lower_80"], upper_80=pis["upper_80"],
        lower_95=pis["lower_95"], upper_95=pis["upper_95"],
    )
    assert met["mae"] == pytest.approx(1.0)
    assert met["mape"] is None  # garde-fou division par zéro
    assert met["smape"] is not None
    assert met["picp_95"] == 100.0
    assert compute_interval_coverage(y_true, pis["lower_95"], pis["upper_95"]) == 100.0

    # Règle de parcimonie dans select_best_model
    comp = pd.DataFrame(
        [
            {"model_key": "xgboost", "Modèle": "XGBoost", "Val MASE": 0.500, "Backtest std MASE": 0.05},
            {"model_key": "seasonal_naive", "Modèle": "Naïf saisonnier", "Val MASE": 0.505, "Backtest std MASE": 0.02},
        ]
    )
    best_k, rationale = select_best_model(comp)
    assert best_k == "seasonal_naive"
    assert "parcimonie" in rationale.lower()


def test_full_pipeline_end_to_end_on_real_csv(real_df: pd.DataFrame) -> None:
    tr_end, val_end = chronological_train_val_test_split(120, frequency="MS")
    assert tr_end < val_end < 120

    # Série 100 % officielle (IPC Transport Casablanca)
    prep_ipc = prepare_forecast_series(real_df, "ipc_transport", segment="Contexte_Economique_IPC", zone="Casablanca")
    pipe = run_full_forecasting_pipeline(
        prep_ipc,
        horizon=12,
        selected_models=["naive", "seasonal_naive", "exponential_smoothing", "holt_winters", "arima", "sarima"],
    )
    assert pipe["success"] is True
    assert pipe["best_model_key"] in pipe["models"]
    assert "Ratio MAE vs Naïf (Test)" in pipe["comparison_df"].columns
    assert "Ratio MAE vs Naïf saisonnier (Test)" in pipe["comparison_df"].columns
    assert "Test MAE Naïf saisonnier (référence)" in pipe["comparison_df"].columns
    sm = pipe["split_meta"]
    assert sm["train_end"] < sm["val_start"]
    assert sm["val_end"] < sm["test_start"]

    best_fut = pipe["models"][pipe["best_model_key"]]["future_df"]
    assert len(best_fut) == 12
    assert (best_fut["lower_95"] <= best_fut["lower_80"]).all()
    assert (best_fut["upper_80"] <= best_fut["upper_95"]).all()

    # Projection annuelle 2030 générée et terminant en 2030
    proj = pipe["projection_2030_df"]
    assert not proj.empty
    assert int(proj["Année"].max()) == 2030

    # Analyse de sensibilité sur 3 modes de fiabilité
    sens_df, sens_txt = compute_forecast_reliability_sensitivity(
        real_df, "ipc_transport", "Contexte_Economique_IPC", "Casablanca",
        model_key=pipe["best_model_key"], horizon=6, frequency="MS",
    )
    assert len(sens_df) == 3
    assert len(sens_txt) > 15


def test_interval_calibration_and_model_naming_integrity() -> None:
    """Vérifie que le nommage des modèles est transparent et que les intervalles ne fuient pas le jeu Test."""
    from src.forecasting.models import HAS_NATIVE_XGBOOST, MODEL_LABELS_FR

    if not HAS_NATIVE_XGBOOST:
        assert "GBDT" in MODEL_LABELS_FR["xgboost"]
        assert "XGBoost Regressor (natif)" not in MODEL_LABELS_FR["xgboost"]

    # Vérifie que la perturbation du jeu Test final n'altère ni les hyperparamètres ni le choix de modèle
    n = 72
    dates = pd.Series(pd.date_range("2018-01-01", periods=n, freq="MS"))
    t = np.arange(n, dtype=float)
    y_base = 100.0 + 0.5 * t + 12.0 * np.sin(2.0 * np.pi * t / 12.0)

    from src.forecasting.data_preparation import PreparedForecastSeries

    def _make_prep(vals: np.ndarray) -> PreparedForecastSeries:
        return PreparedForecastSeries(
            indicator_key="ipc_transport",
            indicator_label="Test",
            unit="u",
            stock_or_flow="indice",
            segment="Test",
            zone="Test",
            frequency="MS",
            series_df=pd.DataFrame({"date": dates, "value": vals, "event": ""}),
            exog_df=pd.DataFrame(),
            n_observed=n,
            n_raw_observed=n,
            completeness_pct=100.0,
            max_gap=0,
            is_eligible=True,
            eligible_models=["naive", "seasonal_naive", "moving_average", "exponential_smoothing", "holt_winters"],
            projection_2030_justified=False,
            reliability={"official_pct": 100.0, "period_str": "2018-01 → 2023-12"},
            seasonality_audit={"reconstructed_pct": 0.0},
        )

    y_perturbed_test = y_base.copy()
    # Modifier massivement la fenêtre Test finale (les 12 derniers mois)
    y_perturbed_test[-12:] = y_perturbed_test[-12:] * 3.0 + 500.0

    p1 = run_full_forecasting_pipeline(_make_prep(y_base), horizon=6)
    p2 = run_full_forecasting_pipeline(_make_prep(y_perturbed_test), horizon=6)

    # Le modèle gagnant et ses hyperparamètres doivent être strictement identiques (Test intact non consulté!)
    assert p1["best_model_key"] == p2["best_model_key"]
    assert p1["models"][p1["best_model_key"]]["hyperparams"] == p2["models"][p2["best_model_key"]]["hyperparams"]
    # Les prédictions sur Validation doivent être strictement identiques
    np.testing.assert_allclose(
        p1["models"][p1["best_model_key"]]["val_df"]["predicted"].to_numpy(),
        p2["models"][p2["best_model_key"]]["val_df"]["predicted"].to_numpy(),
    )


def test_rolling_origin_backtest_rejects_irregular_or_invalid_inputs() -> None:
    """Un backtest ne doit jamais traiter une lacune temporelle comme une période contiguë."""
    regular_dates = pd.Series(pd.date_range("2020-01-01", periods=36, freq="MS"))
    values = np.linspace(100.0, 135.0, 36)

    gapped_dates = regular_dates.drop(index=18).reset_index(drop=True)
    gapped_values = np.delete(values, 18)
    with pytest.raises(ValueError, match="sans lacune"):
        run_rolling_origin_backtest(
            "naive", gapped_dates, gapped_values, exog_df=None, frequency="MS"
        )

    with pytest.raises(ValueError, match="Longueurs incompatibles"):
        run_rolling_origin_backtest(
            "naive", regular_dates, values[:-1], exog_df=None, frequency="MS"
        )

    with pytest.raises(ValueError, match="strictement croissantes"):
        run_rolling_origin_backtest(
            "naive", regular_dates.iloc[::-1].reset_index(drop=True), values,
            exog_df=None, frequency="MS"
        )

    invalid_values = values.copy()
    invalid_values[10] = np.nan
    with pytest.raises(ValueError, match="doivent être finies"):
        run_rolling_origin_backtest(
            "naive", regular_dates, invalid_values, exog_df=None, frequency="MS"
        )


def test_prediction_interval_inputs_and_heuristic_label() -> None:
    """Les intervalles rejettent des entrées incohérentes et n'affirment pas une couverture garantie."""
    with pytest.raises(ValueError, match="sigma_1"):
        compute_prediction_intervals(np.array([10.0, 11.0]), sigma_1=-1.0)

    with pytest.raises(ValueError, match="sigma_1"):
        compute_prediction_intervals(np.array([10.0]), sigma_1=np.nan)

    with pytest.raises(ValueError, match="vecteur 1D"):
        compute_prediction_intervals(np.array([[10.0, 11.0]]), sigma_1=1.0)

    with pytest.raises(ValueError, match="toutes finies"):
        compute_prediction_intervals(np.array([10.0, np.inf]), sigma_1=1.0)

    pis = compute_prediction_intervals(np.array([10.0, 11.0]), sigma_1=1.0)
    assert "couverture nominale non garantie" in pis["calibration_basis"]


def test_interval_coverage_and_width_reject_mismatched_or_reversed_bounds() -> None:
    with pytest.raises(ValueError, match="même longueur"):
        compute_interval_coverage(np.array([1.0, 2.0]), np.array([0.0]), np.array([3.0]))

    with pytest.raises(ValueError, match="inférieure ou égale"):
        compute_interval_coverage(np.array([1.0]), np.array([2.0]), np.array([0.0]))

    with pytest.raises(ValueError, match="même longueur"):
        compute_interval_width_pct(np.array([10.0, 11.0]), np.array([9.0]), np.array([12.0]))


def test_residual_scale_rejects_invalid_horizon_exponent() -> None:
    with pytest.raises(ValueError, match="gamma"):
        estimate_residual_scale(
            np.array([1.0, -1.0, 0.5, 0.2]),
            validation_residuals=np.array([1.0, 2.0, 3.0]),
            gamma=0.0,
        )



def test_model_selection_ignores_non_nested_backtest_scores() -> None:
    """Le backtesting non imbriqué reste descriptif et ne doit pas modifier le choix."""
    base = pd.DataFrame([
        {"model_key": "xgboost", "Modèle": "XGBoost", "Val MASE": 0.40,
         "Backtest MASE": 0.20, "Backtest std MASE": 0.01},
        {"model_key": "seasonal_naive", "Modèle": "Naïf saisonnier", "Val MASE": 0.55,
         "Backtest MASE": 2.50, "Backtest std MASE": 1.00},
    ])
    changed_backtest = base.copy()
    changed_backtest.loc[0, ["Backtest MASE", "Backtest std MASE"]] = [9.0, 5.0]
    changed_backtest.loc[1, ["Backtest MASE", "Backtest std MASE"]] = [0.01, 0.0]

    selected_a, _ = select_best_model(base)
    selected_b, _ = select_best_model(changed_backtest)
    assert selected_a == selected_b == "xgboost"


def test_rolling_origin_backtest_retunes_inside_each_fold() -> None:
    dates = pd.Series(pd.date_range("2017-01-01", periods=72, freq="MS"))
    values = 100.0 + 0.5 * np.arange(72, dtype=float) + 8.0 * np.sin(
        2.0 * np.pi * np.arange(72, dtype=float) / 12.0
    )
    exog = pd.DataFrame({
        "date": dates,
        "exog_driver": 50.0 + 0.25 * np.arange(72, dtype=float),
    })
    result_a = run_rolling_origin_backtest(
        "moving_average", dates, values, exog_df=exog, frequency="MS",
        n_splits=4, horizon=6, hyperparams={"window": 3}, retune_each_origin=True,
    )
    result_b = run_rolling_origin_backtest(
        "moving_average", dates, values, exog_df=exog, frequency="MS",
        n_splits=4, horizon=6, hyperparams={"window": 12}, retune_each_origin=True,
    )
    assert result_a["nested_tuning"] is True
    assert result_a["n_folds_completed"] >= 1
    assert result_a["n_folds_skipped"] >= 0
    assert result_a["folds_df"]["Tuning imbriqué"].all()
    assert len(result_a["residuals"]) == len(result_a["predictions_df"])
    assert not result_a["exogenous_forecast_df"].empty
    assert result_a["exogenous_forecast_df"]["sMAPE (%)"].notna().all()
    # Les paramètres globaux fournis ne changent pas les prédictions : chaque fold les retune.
    pd.testing.assert_frame_equal(
        result_a["predictions_df"], result_b["predictions_df"]
    )


def test_fit_and_forecast_rejects_irregular_or_non_finite_inputs() -> None:
    dates = pd.Series(pd.date_range("2020-01-01", periods=24, freq="MS"))
    values = np.linspace(10.0, 30.0, 24)

    with pytest.raises(ValueError, match="horizon"):
        fit_and_forecast("naive", dates, values, horizon=0)

    with pytest.raises(ValueError, match="Longueurs incompatibles"):
        fit_and_forecast("naive", dates, values[:-1], horizon=3)

    with pytest.raises(ValueError, match="sans lacune"):
        fit_and_forecast("naive", dates.drop(index=12).reset_index(drop=True),
                         np.delete(values, 12), horizon=3)

    invalid = values.copy()
    invalid[4] = np.inf
    with pytest.raises(ValueError, match="valeurs finies"):
        fit_and_forecast("naive", dates, invalid, horizon=3)


def test_annual_2030_projection_exposes_correlation_sensitivity(real_df: pd.DataFrame) -> None:
    prepared = prepare_forecast_series(
        real_df, "monthly_passengers", segment="Bus_Casa"
    )
    assert prepared.projection_2030_justified is True
    projection = build_annual_2030_projection(
        prepared, best_model_key="naive", best_hp={}, sigma_1=1.0
    )
    future = projection[projection["Statut"] == "Projection (conditionnelle)"]
    assert not future.empty
    required = [
        "IC 95 % bas (rho=0,00)",
        "IC 95 % haut (rho=0,00)",
        "IC 95 % bas (rho=0,90)",
        "IC 95 % haut (rho=0,90)",
        "Variation largeur IC95 rho 0→0,9 (%)",
    ]
    assert set(required).issubset(projection.columns)
    assert future[required[:4]].notna().all().all()


def test_nested_backtest_reports_no_folds_when_history_is_too_short() -> None:
    dates = pd.Series(pd.date_range("2018-01-01", periods=6, freq="YS"))
    values = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    result = run_rolling_origin_backtest(
        "naive", dates, values, exog_df=None, frequency="YS",
        n_splits=4, horizon=2, retune_each_origin=True,
    )
    assert result["folds_df"].empty
    assert result["n_folds_completed"] == 0
    assert result["n_folds_skipped"] == 1
    assert result["fallback_short_history"] is True
    assert result["mean_mase"] is None


def test_out_of_sample_residual_diagnostics_handle_short_and_autocorrelated_samples() -> None:
    short = compute_residual_diagnostics(np.array([1.0, -1.0, 0.5]))
    assert short["ljung_box_pvalue"] is None
    assert short["status"].startswith("Effectif insuffisant")

    rng = np.random.default_rng(41)
    ar_residuals = np.zeros(120, dtype=float)
    eps = rng.normal(0.0, 1.0, 120)
    for i in range(1, len(ar_residuals)):
        ar_residuals[i] = 0.85 * ar_residuals[i - 1] + eps[i]
    diag = compute_residual_diagnostics(ar_residuals)
    assert diag["n"] == 120
    assert diag["ljung_box_pvalue"] is not None
    assert diag["arch_pvalue"] is not None
    assert diag["jarque_bera_pvalue"] is not None


def test_future_exogenous_observations_are_scoring_only_not_model_inputs() -> None:
    dates = pd.Series(pd.date_range("2019-01-01", periods=60, freq="MS"))
    t = np.arange(60, dtype=float)
    y = 100.0 + 0.4 * t + 5.0 * np.sin(2.0 * np.pi * t / 12.0)
    exog_a = pd.DataFrame({"date": dates, "driver": 50.0 + 0.2 * t})
    exog_b = exog_a.copy()
    exog_b.loc[30:, "driver"] += 1000.0

    result_a = run_rolling_origin_backtest(
        "random_forest", dates, y, exog_a, frequency="MS",
        n_splits=1, horizon=6, retune_each_origin=True,
    )
    result_b = run_rolling_origin_backtest(
        "random_forest", dates, y, exog_b, frequency="MS",
        n_splits=1, horizon=6, retune_each_origin=True,
    )

    # Les exogènes réelles futures changent le score exogène, jamais les prévisions du fold.
    np.testing.assert_allclose(
        result_a["predictions_df"]["predicted"].to_numpy(),
        result_b["predictions_df"]["predicted"].to_numpy(),
    )
    assert not np.isclose(
        result_a["exogenous_forecast_df"]["sMAPE (%)"].mean(),
        result_b["exogenous_forecast_df"]["sMAPE (%)"].mean(),
    )
