"""Analytical unit tests for Logistic NTCP, LKB NTCP, and Schneider EAR models."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from cbct_imaging_analysis.config import get_site_config
from cbct_imaging_analysis.models import (
    compute_ear_dataframe,
    compute_ntcp_lkb,
    compute_ntcp_logistic,
    compute_schneider_ear,
)


@pytest.mark.parametrize(
    ("mean_dose", "d50", "gamma", "expected"),
    [
        (30.89, 30.89, 1.3, 0.5),
        (0.0, 30.89, 1.3, 1.0 / (1.0 + math.exp(1.3 * 30.89))),
        (50.0, 30.89, 1.3, 1.0 / (1.0 + math.exp(-1.3 * (50.0 - 30.89)))),
    ],
)
def test_logistic_ntcp_analytical_values(
    mean_dose: float, d50: float, gamma: float, expected: float
) -> None:
    val = compute_ntcp_logistic(mean_dose, d50, gamma)
    assert math.isclose(val, expected, rel_tol=1e-12, abs_tol=1e-15)
    assert 0.0 <= val <= 1.0


def test_logistic_ntcp_overflow_safety_and_validation() -> None:
    assert compute_ntcp_logistic(1e5, 30.0, 1.3) == pytest.approx(1.0)
    assert compute_ntcp_logistic(0.0, 1e4, 1.3) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        compute_ntcp_logistic(-1.0, 30.0, 1.3)
    with pytest.raises(ValueError):
        compute_ntcp_logistic(10.0, 0.0, 1.3)


def test_lkb_uniform_dose_equals_exact_normal_cdf_in_both_modes() -> None:
    """For a uniform dose D0, both LKB modes must yield Deff == D0 -> NTCP == 0.5 at D0 == D50."""
    doses = np.array([24.5, 24.5, 24.5])
    counts = np.array([10.0, 20.0, 30.0])
    for mode in ("published_2025", "standard_geud"):
        assert compute_ntcp_lkb(doses, counts, d50=24.5, m=0.35, n=0.87, mode=mode) == pytest.approx(
            0.5, abs=1e-12
        )


def test_lkb_standard_geud_serial_vs_parallel_behavior_and_overflow_safety() -> None:
    """Verify Kutcher-Burman gEUD: n->0 approaches D_max (serial); n=1 equals D_mean (parallel)."""
    doses = np.array([1.0, 5.0, 20.0])
    vols = np.array([0.5, 0.4, 0.1])

    # Parallel organ (n = 1.0): gEUD == weighted mean = 0.5*1 + 0.4*5 + 0.1*20 = 4.5 Gy
    # At d50 = 4.5 Gy, NTCP must be exactly 0.5
    assert compute_ntcp_lkb(doses, vols, d50=4.5, m=0.2, n=1.0, mode="standard_geud") == pytest.approx(
        0.5, abs=1e-12
    )

    # Serial organ (Lens, n = 0.01 -> 1/n = 100): overflow-safe at large doses (e.g., 100 Gy)
    high_doses = np.array([10.0, 50.0, 100.0])
    ntcp_serial = compute_ntcp_lkb(
        high_doses, vols, d50=97.72372209558107, m=0.1, n=0.01, mode="standard_geud"
    )
    assert math.isfinite(ntcp_serial)
    assert ntcp_serial == pytest.approx(0.5, abs=1e-6)


def test_lkb_empty_zero_and_negative_counts() -> None:
    assert compute_ntcp_lkb([1.0, 2.0], [0.0, 0.0], d50=24.5, m=0.35, n=0.87) == 0.0
    assert compute_ntcp_lkb([], [], d50=24.5, m=0.35, n=0.87) == 0.0
    with pytest.raises(ValueError, match="non-negative"):
        compute_ntcp_lkb([1.0, 2.0], [-1.0, 5.0], d50=24.5, m=0.35, n=0.87)


def test_schneider_ear_analytical_and_pelvis_alias_resolution() -> None:
    red, oed, mu, ear = compute_schneider_ear(4.0, 30.0, 9.2)
    expected_red = 4.0 * math.exp(-0.085 * 4.0)
    assert float(red) == pytest.approx(expected_red, rel=1e-12)
    assert float(oed) == pytest.approx(expected_red, rel=1e-12)
    assert float(mu) == pytest.approx(1.0, rel=1e-12)
    assert float(ear) == pytest.approx(9.2 * expected_red, rel=1e-12)

    # Pelvis alias mapping: Femur_L -> FemoralHead_L only when normalize_roi_aliases=True
    pelvis = get_site_config("pelvis")
    df = pd.DataFrame(
        {
            "PatientID": ["P1", "P1"],
            "Plan": ["5MU", "5MU"],
            "ROI": ["Bladder", "Femur_L"],
            "Mean Dose": [3.0, 2.5],
            "Age_at_Treatment": [55, 55],
        }
    )
    legacy_out = compute_ear_dataframe(df, pelvis, normalize_roi_aliases=False)
    assert pd.notna(legacy_out.loc[0, "EAR"])
    assert pd.isna(legacy_out.loc[1, "EAR"])

    fixed_out = compute_ear_dataframe(df, pelvis, normalize_roi_aliases=True)
    assert pd.notna(fixed_out.loc[1, "EAR"])
    assert fixed_out.loc[1, "ROI"] == "FemoralHead_L"
