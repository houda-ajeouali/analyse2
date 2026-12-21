"""Tests automatisés pour les séries temporelles et l'intelligence saisonnière."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.indicator_registry import extract_clean_indicator_frame
from src.seasonality_analysis import compute_seasonality_profile
from src.time_series_analysis import (
    compute_acf_pacf,
    compute_decomposition,
    compute_stationarity_tests,
    compute_time_series_metrics,
    detect_structural_breaks,
    prepare_regular_time_series,
)

DATA_PATH = Path(__file__).resolve().parents[1] / "mobilite_casa_settat_final.csv"


def test_controlled_cagr_and_stl_decomposition() -> None:
    dates = pd.date_range("2020-01-01", periods=49, freq="MS")
    t = np.arange(49, dtype=float)
    trend = 100.0 * (1.10 ** (t / 12.0))
    seasonal = 15.0 * np.sin(2.0 * np.pi * t / 12.0)
    vals = trend + seasonal
    ts_df = pd.DataFrame({"date": dates, "value": vals, "event": ""})

    met = compute_time_series_metrics(ts_df, frequency="MS")
    assert met["kpis"]["cagr_pct"] == pytest.approx(10.0, abs=0.5)
    assert met["enriched_df"]["base_100"].iloc[0] == pytest.approx(100.0)

    dec = compute_decomposition(ts_df, method="stl", period=12)
    assert dec["success"] is True
    assert dec["seasonal_strength"] > 0.90
    assert dec["trend_strength"] > 0.90


def test_short_series_blocks_stl_busway() -> None:
    df = pd.read_csv(DATA_PATH)
    clean_bw = extract_clean_indicator_frame(df, "monthly_passengers", segments=["Busway_Casa"])
    prep = prepare_regular_time_series(clean_bw, "monthly_passengers", frequency="MS")
    assert prep["n_observed"] < 24
    dec = compute_decomposition(prep["series_df"], method="stl", period=12)
    assert dec["success"] is False
    assert "insuffisantes" in dec["message"].lower()


def test_stock_not_summed_annually() -> None:
    dates = pd.date_range("2022-01-01", periods=12, freq="MS")
    stock_df = pd.DataFrame(
        {
            "_date": dates,
            "_value": [1000.0] * 12,
            "Statut_Donnee": ["Reelle_Officielle"] * 12,
            "Methode_Estimation": ["Direct"] * 12,
            "Zone": ["Casablanca"] * 12,
            "Segment": ["Contexte_Demographique"] * 12,
            "Source_Reference": ["HCP"] * 12,
        }
    )
    prep = prepare_regular_time_series(stock_df, "population", frequency="YS")
    assert prep["agg_rule"] == "last"
    assert prep["series_df"]["value"].iloc[0] == pytest.approx(1000.0)


def test_acf_pacf_stationarity_and_breaks() -> None:
    rng = np.random.default_rng(2026)
    dates = pd.date_range("2018-01-01", periods=72, freq="MS")
    # Bruit blanc stationnaire
    wn = pd.Series(rng.normal(50.0, 2.0, size=72))
    st_wn = compute_stationarity_tests(wn)
    assert st_wn["success"] is True
    assert st_wn["level"]["adf_p"] < 0.05

    acf_res = compute_acf_pacf(wn, max_lags=12)
    assert acf_res["success"] is True
    assert len(acf_res["table"]) == 13

    # Série avec choc brutal en position 36
    shock = np.full(72, 100.0) + rng.normal(0, 0.5, size=72)
    shock[36:] = 150.0 + rng.normal(0, 0.5, size=36)
    br = detect_structural_breaks(pd.DataFrame({"date": dates, "value": shock, "event": ""}), z_threshold=3.0)
    assert not br.empty
    assert dates[36].strftime("%Y-%m") in br["Date"].values


def test_seasonality_profile_controlled() -> None:
    dates = pd.date_range("2020-01-01", periods=36, freq="MS")
    # Pic systématique en août (mois 8) et creux en février (mois 2)
    vals = [100.0 + (40.0 if d.month == 8 else (-30.0 if d.month == 2 else 0.0)) for d in dates]
    clean_df = pd.DataFrame(
        {
            "_date": dates,
            "_value": vals,
            "Statut_Donnee": ["Reelle_Officielle"] * 36,
            "Methode_Estimation": ["Observation directe"] * 36,
        }
    )
    seas = compute_seasonality_profile(clean_df, "monthly_passengers")
    assert seas["success"] is True
    assert seas["peak_month"].startswith("Août")
    assert seas["trough_month"].startswith("Fév")
    assert seas["seasonal_amplitude_pts"] > 60.0
    assert seas["n_official_direct"] == 36


def test_structural_shock_detection_never_bridges_calendar_gaps() -> None:
    rng = np.random.default_rng(17)
    dates_a = pd.date_range("2018-01-01", periods=18, freq="MS")
    dates_b = pd.date_range("2021-01-01", periods=18, freq="MS")
    vals_a = 100.0 + rng.normal(0.0, 0.5, len(dates_a))
    vals_b = 1000.0 + rng.normal(0.0, 0.5, len(dates_b))
    df = pd.DataFrame({
        "date": dates_a.append(dates_b),
        "value": np.concatenate([vals_a, vals_b]),
        "event": "",
    })

    # Le saut artificiel entre les deux blocs ne doit pas être signalé comme choc.
    breaks = detect_structural_breaks(df, z_threshold=3.0)
    assert not (breaks["Date"] == "2021-01").any()


def test_stationarity_alpha_must_be_a_probability() -> None:
    with pytest.raises(ValueError, match="alpha"):
        compute_stationarity_tests(pd.Series(np.arange(30, dtype=float)), alpha=1.0)


def test_stationarity_diagnostics_preserve_missing_annual_periods() -> None:
    rng = np.random.default_rng(29)
    years = pd.date_range("2000-12-31", periods=20, freq="YE")
    values = pd.Series(
        rng.normal(10.0, 1.0, 20),
        index=years,
    ).drop(index=years[9:11])
    result = compute_stationarity_tests(values)
    assert result["success"] is False
    assert result["gap_info"]["had_gaps"] is True
    assert result["gap_info"]["block_len"] == 9
