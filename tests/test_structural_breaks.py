"""Regression tests for calendar-safe structural-shock diagnostics."""

import numpy as np
import pandas as pd

from src.time_series_analysis import detect_structural_breaks


def test_structural_break_detector_does_not_bridge_calendar_gaps() -> None:
    first_dates = pd.date_range("2018-01-01", periods=8, freq="MS")
    second_dates = pd.date_range("2020-01-01", periods=8, freq="MS")
    dates = first_dates.append(second_dates)
    values = np.array(
        [100, 101, 100, 101, 100, 101, 100, 101,
         1000, 1001, 1000, 1001, 1000, 1001, 1000, 1001],
        dtype=float,
    )
    series = pd.DataFrame({"date": dates, "value": values, "event": ""})

    detected = detect_structural_breaks(series, z_threshold=2.5, window=3)

    # Le saut de niveau entre décembre 2018 et janvier 2020 est une lacune,
    # pas une variation mensuelle observée : il ne doit pas être signalé.
    assert "2020-01" not in detected.get("Date", pd.Series(dtype=str)).tolist()
