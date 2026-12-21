"""Tests that sensitivity diagnostics do not treat calendar gaps as adjacent months."""

from __future__ import annotations

import numpy as np
import pandas as pd

import src.reconstruction.sensitivity as sensitivity


def test_cagr_volatility_uses_only_consecutive_monthly_changes(monkeypatch) -> None:
    dates = pd.date_range("2020-01-01", periods=15, freq="MS").delete(2)
    values = np.array([10, 20, 100, 110, 121, 133.1, 146.41, 161.051, 177.1561, 194.8717, 214.3589, 235.7948, 259.3743, 285.3117])
    frame = pd.DataFrame({"_date": dates, "_value": values})
    monkeypatch.setattr(sensitivity, "extract_clean_indicator_frame", lambda *args, **kwargs: frame.copy())

    result = sensitivity._cagr_and_volatility(pd.DataFrame(), "indicator", "segment", "zone")

    serial = dates.year * 12 + dates.month
    consecutive = np.diff(serial) == 1
    previous = values[:-1][consecutive]
    current = values[1:][consecutive]
    expected = 100.0 * (current - previous) / previous

    assert result["n"] == len(values)
    assert result["mom_vol_pct"] == round(float(np.std(expected, ddof=1)), 2)


def test_differenced_correlations_exclude_nonconsecutive_month_pairs(monkeypatch) -> None:
    dates = pd.to_datetime(
        [
            "2020-01-01",
            "2020-02-01",
            "2020-05-01",
            "2020-06-01",
            "2020-07-01",
            "2020-08-01",
            "2020-09-01",
            "2020-10-01",
            "2020-11-01",
            "2020-12-01",
        ]
    )
    x = np.array([1, 2, 100, 102, 103, 107, 108, 112, 113, 120], dtype=float)
    y = np.array([2, 4, 3, 8, 7, 14, 13, 22, 21, 32], dtype=float)
    frames = {
        "x_indicator": pd.DataFrame({"_date": dates, "_value": x}),
        "y_indicator": pd.DataFrame({"_date": dates, "_value": y}),
    }

    def fake_extract(_df, indicator_key, **_kwargs):
        return frames[indicator_key].copy()

    monkeypatch.setattr(sensitivity, "extract_clean_indicator_frame", fake_extract)

    result = sensitivity._aligned_pair_correlations(
        pd.DataFrame(),
        "x_indicator",
        "segment_x",
        "zone_x",
        "y_indicator",
        "segment_y",
        "zone_y",
    )

    serial = dates.year * 12 + dates.month
    consecutive = np.diff(serial) == 1
    dx = np.diff(x)[consecutive]
    dy = np.diff(y)[consecutive]
    expected = float(np.corrcoef(dx, dy)[0, 1])

    assert result["n"] == len(dates)
    assert result["diff_pearson_r"] == round(expected, 4)
