"""Radiobiological NTCP and Secondary Cancer Risk (EAR) models.

Implements:
- Logistic NTCP model (Eq. 1 in Duong et al., JACMP 2025, DOI: 10.1002/acm2.70414)
- Lyman-Kutcher-Burman (LKB) NTCP model with explicit, documented `lkb_mode`:
    * ``"published_2025"`` (default): reproduces the exact numerical formulation in the
      original 2025 scripts for strict retrospective reproducibility.
    * ``"standard_geud"``: Kutcher-Burman generalized EUD ``(sum v_i D_i^(1/n))^n`` with
      overflow-safe scaling by ``D_max`` for small serial ``n`` (e.g., lens ``n = 0.01``),
      cross-validated against ``vmpri_lib.radiobiology.lkb_ntcp``.
- Vectorized Schneider Secondary Cancer Risk model (RED, OED, mu, EAR).

Disclaimer:
    All NTCP and EAR outputs represent theoretical radiobiological risk estimates for
    research and educational evaluation only — not clinical treatment decisions.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.special import expit
from scipy.stats import norm

from cbct_imaging_analysis.config import EAR_PARAMS_DEFAULT, SiteConfig

LkbMode = Literal["published_2025", "standard_geud"]


def compute_ntcp_logistic(mean_dose: float, d50: float, gamma: float) -> float:
    """Calculate NTCP using the logistic dose-response model.

    .. math::
        \\mathrm{NTCP} = \\frac{1}{1 + \\exp(-\\gamma (D - D_{50}))}

    Uses ``scipy.special.expit`` for overflow-safe evaluation across all dose ranges.

    Args:
        mean_dose: Mean organ dose in Gy (must be non-negative).
        d50: Dose yielding 50% complication probability in Gy (> 0).
        gamma: Dose-response slope parameter (> 0).

    Returns:
        NTCP probability in ``[0.0, 1.0]``.
    """
    if d50 <= 0 or gamma <= 0:
        raise ValueError("d50 and gamma must be strictly positive")
    if mean_dose < 0:
        raise ValueError("mean_dose must be non-negative")
    t = gamma * (float(mean_dose) - float(d50))
    return float(expit(t))


def compute_ntcp_lkb(
    dose_bins: ArrayLike,
    counts: ArrayLike,
    d50: float,
    m: float,
    n: float,
    mode: LkbMode = "published_2025",
) -> float:
    """Calculate NTCP using the Lyman-Kutcher-Burman (LKB) model.

    Args:
        dose_bins: Dose bin values in Gy.
        counts: Volume counts (or fractional volumes) per dose bin.
        d50: Tolerance dose for 50% complication probability in Gy (> 0).
        m: Slope parameter (> 0).
        n: Volume effect parameter (> 0).
        mode:
            * ``"published_2025"`` (default): exact numerical equivalence to the
              original 2025 repository scripts ``deff = (sum(v_i * D_i^n))^(1/n)``.
            * ``"standard_geud"``: standard Kutcher-Burman generalized EUD
              ``gEUD = (sum(v_i * D_i^(1/n)))^n`` evaluated with overflow-safe
              ``D_max`` normalization (recommended for prospective studies using
              differential DVHs).

    Returns:
        NTCP probability in ``[0.0, 1.0]``.
    """
    if d50 <= 0 or m <= 0 or n <= 0:
        raise ValueError("d50, m, and n must be strictly positive")

    counts_arr = np.asarray(counts, dtype=np.float64)
    if np.any(counts_arr < 0):
        raise ValueError("counts must be non-negative")
    total_counts = float(np.sum(counts_arr))
    if counts_arr.size == 0 or total_counts <= 0.0:
        return 0.0

    dose_arr = np.asarray(dose_bins, dtype=np.float64)
    if dose_arr.size < counts_arr.size:
        raise ValueError("dose_bins length must be >= counts length")
    doses = dose_arr[: counts_arr.size]
    if np.any(doses < 0):
        raise ValueError("dose_bins must be non-negative")

    v_fraction = counts_arr / total_counts
    valid = v_fraction > 0.0
    if not np.any(valid):
        return 0.0

    v_valid = v_fraction[valid]
    d_valid = doses[valid]

    if mode == "published_2025":
        deff = float(np.power(np.sum(v_valid * (d_valid**n)), 1.0 / n))
    elif mode == "standard_geud":
        d_max = float(np.max(d_valid))
        if d_max == 0.0:
            deff = 0.0
        else:
            # Overflow-safe scaling: D_max * (sum v_i * (D_i / D_max)^(1/n))^n
            scaled = d_valid / d_max
            deff = float(d_max * np.power(np.sum(v_valid * np.power(scaled, 1.0 / n)), n))
    else:
        raise ValueError(f"Unsupported lkb mode '{mode}'. Use 'published_2025' or 'standard_geud'.")

    t = (deff - float(d50)) / (float(m) * float(d50))
    return float(norm.cdf(t))


def compute_schneider_ear(
    dose_gy: ArrayLike,
    age_exposure: ArrayLike,
    ear0: ArrayLike,
    *,
    alpha_prime: float = EAR_PARAMS_DEFAULT["alpha_prime"],
    gamma_e: float = EAR_PARAMS_DEFAULT["gamma_e"],
    gamma_a: float = EAR_PARAMS_DEFAULT["gamma_a"],
    age_attained: float = EAR_PARAMS_DEFAULT["age_attained"],
    reference_age_exposure: float = EAR_PARAMS_DEFAULT["reference_age_exposure"],
    reference_age_attained: float = EAR_PARAMS_DEFAULT["reference_age_attained"],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Schneider secondary cancer risk calculation (RED, OED, mu, EAR).

    Under mean-organ-dose evaluation (matching the published 2025 scripts),
    ``OED == RED = D * exp(-alpha' * D)``,
    ``mu = exp(gamma_e * (age_e - 30) + gamma_a * ln(age_a / 70))``, and
    ``EAR = EAR_0 * OED * mu`` (cases per 10,000 person-years).

    Returns:
        Tuple of NumPy float64 arrays ``(red, oed, mu, ear)``.
    """
    d = np.asarray(dose_gy, dtype=np.float64)
    age_e = np.asarray(age_exposure, dtype=np.float64)
    e0 = np.asarray(ear0, dtype=np.float64)

    if age_attained <= 0 or reference_age_attained <= 0:
        raise ValueError("age_attained and reference_age_attained must be positive")

    red = d * np.exp(-alpha_prime * d)
    oed = red.copy()
    age_term = gamma_a * np.log(age_attained / reference_age_attained)
    mu = np.exp(gamma_e * (age_e - reference_age_exposure) + age_term)
    ear = e0 * oed * mu
    return red, oed, mu, ear


def compute_ear_dataframe(
    df: pd.DataFrame,
    site_config: SiteConfig,
    *,
    dose_col: str = "Mean Dose",
    age_col: str = "Age_at_Treatment",
    roi_col: str = "ROI",
    normalize_roi_aliases: bool = False,
    model_params: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute RED, OED, mu, and EAR across a cohort DataFrame using vectorized NumPy.

    Args:
        df: Merged cohort DataFrame containing ROI, dose, and age columns.
        site_config: SiteConfig supplying organ-specific ``ear0_per_10k_py``.
        dose_col: Name of mean dose column in Gy.
        age_col: Name of exposure age column in years.
        roi_col: Name of ROI column.
        normalize_roi_aliases: If True, maps e.g. ``Femur_L -> FemoralHead_L`` before lookup.
        model_params: Optional override dict for Schneider parameters.

    Returns:
        Copy of ``df`` with ``RED``, ``OED``, ``mu``, and ``EAR`` columns populated
        (``NaN`` where ROI is unmapped or dose/age is missing).
    """
    params = {**EAR_PARAMS_DEFAULT, **(model_params or {})}
    out = df.copy()
    if out.empty:
        for col in ("RED", "OED", "mu", "EAR"):
            out[col] = pd.Series(dtype=float)
        return out

    roi_series = out[roi_col].astype(str)
    if normalize_roi_aliases and site_config.ear_roi_aliases:
        roi_series = roi_series.replace(site_config.ear_roi_aliases)
        out[roi_col] = roi_series

    ear0_series = roi_series.map(site_config.ear0_per_10k_py).astype(float)
    dose_series = pd.to_numeric(out[dose_col], errors="coerce").astype(float)
    age_series = pd.to_numeric(out[age_col], errors="coerce").astype(float)

    valid = ear0_series.notna() & dose_series.notna() & age_series.notna()

    red_out = np.full(len(out), np.nan, dtype=np.float64)
    oed_out = np.full(len(out), np.nan, dtype=np.float64)
    mu_out = np.full(len(out), np.nan, dtype=np.float64)
    ear_out = np.full(len(out), np.nan, dtype=np.float64)

    if np.any(valid):
        mask = valid.to_numpy()
        r, o, m, e = compute_schneider_ear(
            dose_series.to_numpy()[mask],
            age_series.to_numpy()[mask],
            ear0_series.to_numpy()[mask],
            alpha_prime=params["alpha_prime"],
            gamma_e=params["gamma_e"],
            gamma_a=params["gamma_a"],
            age_attained=params["age_attained"],
            reference_age_exposure=params["reference_age_exposure"],
            reference_age_attained=params["reference_age_attained"],
        )
        red_out[mask] = r
        oed_out[mask] = o
        mu_out[mask] = m
        ear_out[mask] = e

    out["RED"] = red_out
    out["OED"] = oed_out
    out["mu"] = mu_out
    out["EAR"] = ear_out
    return out
