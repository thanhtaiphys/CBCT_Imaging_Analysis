"""Before-vs-After exact numerical regression tests against original 2025 equations.

Guarantees that refactoring preserves published JACMP 2025 scientific outputs
to machine precision (< 1e-12) in `published_2025` mode.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from cbct_imaging_analysis.config import EAR_PARAMS_DEFAULT, get_site_config
from cbct_imaging_analysis.models import (
    compute_ear_dataframe,
    compute_ntcp_lkb,
    compute_ntcp_logistic,
)


def _original_compute_ntcp_logistic(mean_dose: float, d50: float, gamma: float) -> float:
    t = gamma * (mean_dose - d50)
    return float(1 / (1 + np.exp(-t)))


def _original_compute_ntcp_lkb(
    dose_bins: np.ndarray, counts: np.ndarray, d50: float, m: float, n: float
) -> float:
    total_counts = np.sum(counts)
    if total_counts == 0:
        return 0.0
    v_fraction = np.array(counts) / total_counts
    doses = np.array(dose_bins[: len(v_fraction)])
    valid = v_fraction > 0
    if not np.any(valid):
        return 0.0
    deff = np.power(np.sum(v_fraction[valid] * (doses[valid] ** n)), 1 / n)
    t = (deff - d50) / (m * d50)
    return float(norm.cdf(t))


def _original_compute_scr_row(row: pd.Series, ear0_dict: dict[str, float]) -> pd.Series:
    roi = row["ROI"]
    dose = row["Mean Dose"]
    age_exposure = row["Age_at_Treatment"]
    if roi not in ear0_dict or pd.isna(age_exposure) or pd.isna(dose):
        return pd.Series([np.nan, np.nan, np.nan, np.nan])
    red = dose * np.exp(-EAR_PARAMS_DEFAULT["alpha_prime"] * dose)
    mu = np.exp(
        EAR_PARAMS_DEFAULT["gamma_e"] * (age_exposure - 30)
        + EAR_PARAMS_DEFAULT["gamma_a"] * np.log(EAR_PARAMS_DEFAULT["age_attained"] / 70)
    )
    ear = ear0_dict[roi] * red * mu
    return pd.Series([red, red, mu, ear])


def test_ntcp_exact_parity_with_original_2025_scripts() -> None:
    rng = np.random.default_rng(42)
    for site_id in ("breast_left", "breast_right", "pelvis", "headneck"):
        cfg = get_site_config(site_id)
        for _roi, params in cfg.ntcp_params.items():
            if params["model"] == "logistic":
                for d in (0.5, 3.93, 4.65, 15.0, 30.89):
                    orig = _original_compute_ntcp_logistic(d, params["d50"], params["gamma"])
                    new = compute_ntcp_logistic(d, params["d50"], params["gamma"])
                    assert np.isclose(orig, new, rtol=1e-12, atol=1e-15)
            else:
                bins = np.linspace(0.0, 25.0, 50)
                counts = rng.uniform(0.0, 100.0, size=50)
                orig = _original_compute_ntcp_lkb(
                    bins, counts, params["d50"], params["m"], params["n"]
                )
                new = compute_ntcp_lkb(
                    bins,
                    counts,
                    params["d50"],
                    params["m"],
                    params["n"],
                    mode="published_2025",
                )
                assert np.isclose(orig, new, rtol=1e-12, atol=1e-15)


def test_ear_vectorized_exact_parity_with_original_row_apply() -> None:
    rng = np.random.default_rng(123)
    for site_id in ("breast_combined", "pelvis", "headneck"):
        cfg = get_site_config(site_id)
        rois = list(cfg.ear0_per_10k_py.keys()) + ["Unmapped_ROI"]
        n = 120
        df = pd.DataFrame(
            {
                "PatientID": [f"P{i:03d}" for i in range(n)],
                "Plan": rng.choice(["5MU", "10MU"], size=n),
                "ROI": rng.choice(rois, size=n),
                "Mean Dose": rng.uniform(0.5, 22.0, size=n),
                "Age_at_Treatment": rng.choice([35.0, 48.0, 67.0, np.nan], size=n),
            }
        )
        orig = df.copy()
        orig[["RED", "OED", "mu", "EAR"]] = orig.apply(
            lambda r, d=cfg.ear0_per_10k_py: _original_compute_scr_row(r, d), axis=1
        )
        new = compute_ear_dataframe(df, cfg, normalize_roi_aliases=False)

        for col in ("RED", "OED", "mu", "EAR"):
            np.testing.assert_allclose(
                new[col].to_numpy(),
                orig[col].to_numpy(),
                rtol=1e-12,
                atol=1e-15,
                equal_nan=True,
            )
