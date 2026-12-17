"""Anatomical site configurations, radiobiological parameters, and ROI alias maps.

All default parameters match Duong et al., J. Appl. Clin. Med. Phys. 26:e70414 (2025)
(DOI: 10.1002/acm2.70414) for exact reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Default Schneider secondary cancer risk (EAR) parameters from Duong et al. (2025)
EAR_PARAMS_DEFAULT: dict[str, float] = {
    "alpha_prime": 0.085,
    "gamma_e": -0.3,
    "gamma_a": 1.0,
    "age_attained": 70.0,
    "reference_age_exposure": 30.0,
    "reference_age_attained": 70.0,
}


@dataclass(frozen=True)
class SiteConfig:
    """Configuration for a single radiotherapy anatomical site."""

    site_id: str
    display_name: str
    default_fractions: int
    roi_names: tuple[str, ...]
    ntcp_params: dict[str, dict[str, Any]]
    ear0_per_10k_py: dict[str, float]
    roi_aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)
    ear_roi_aliases: dict[str, str] = field(default_factory=dict)

    def resolve_dicom_roi_name(self, canonical_roi: str) -> tuple[str, ...]:
        """Return candidate DICOM structure names for a canonical ROI."""
        return self.roi_aliases.get(canonical_roi, (canonical_roi,))

    def normalize_ear_roi(self, roi_name: str, enable_aliases: bool = False) -> str:
        """Optionally map NTCP ROI names to EAR baseline table keys."""
        if enable_aliases and roi_name in self.ear_roi_aliases:
            return self.ear_roi_aliases[roi_name]
        return roi_name


BREAST_NTCP_PARAMS: dict[str, dict[str, Any]] = {
    "Breast_CNTR": {"model": "logistic", "d50": 30.89, "gamma": 1.3},
    "Lung_IPSI": {"model": "lkb", "d50": 24.5, "m": 0.35, "n": 0.87},
    "Lung_CNTR": {"model": "lkb", "d50": 24.5, "m": 0.35, "n": 0.87},
    "Heart": {"model": "lkb", "d50": 48.0, "m": 0.1, "n": 0.35},
}

BREAST_EAR0: dict[str, float] = {
    "Breast_CNTR": 9.2,
    "Lung_IPSI": 9.6,
    "Lung_CNTR": 9.6,
}

PELVIS_NTCP_PARAMS: dict[str, dict[str, Any]] = {
    "Bladder": {"model": "lkb", "d50": 80.0, "m": 0.15, "n": 0.5},
    "Bowel_Bag": {"model": "lkb", "d50": 55.0, "m": 0.18, "n": 0.15},
    "Femur_L": {"model": "lkb", "d50": 50.0, "m": 0.1, "n": 0.1},
    "Femur_R": {"model": "lkb", "d50": 50.0, "m": 0.1, "n": 0.1},
    "Rectum": {"model": "lkb", "d50": 70.0, "m": 0.12, "n": 0.25},
}

PELVIS_EAR0: dict[str, float] = {
    "Bladder": 1.0,
    "Rectum": 0.9,
    "Bowel_Bag": 0.8,
    "FemoralHead_L": 0.2,
    "FemoralHead_R": 0.2,
}

HEADNECK_NTCP_PARAMS: dict[str, dict[str, Any]] = {
    "OpticNerve_L": {"model": "lkb", "d50": 55.0, "m": 0.15, "n": 0.2},
    "OpticNerve_R": {"model": "lkb", "d50": 55.0, "m": 0.15, "n": 0.2},
    "Lens_L": {"model": "lkb", "d50": 8.0, "m": 0.1, "n": 0.01},
    "Lens_R": {"model": "lkb", "d50": 8.0, "m": 0.1, "n": 0.01},
    "Eye_L": {"model": "lkb", "d50": 50.0, "m": 0.2, "n": 0.3},
    "Eye_R": {"model": "lkb", "d50": 50.0, "m": 0.2, "n": 0.3},
    "Cochlea_L": {"model": "lkb", "d50": 45.0, "m": 0.2, "n": 0.3},
    "Cochlea_R": {"model": "lkb", "d50": 45.0, "m": 0.2, "n": 0.3},
    "Chiasm": {"model": "lkb", "d50": 60.0, "m": 0.1, "n": 0.2},
    "Brainstem": {"model": "lkb", "d50": 54.0, "m": 0.15, "n": 0.3},
    "SpinalCord+1mm": {"model": "lkb", "d50": 50.0, "m": 0.1, "n": 0.1},
    "Parotid_L": {"model": "lkb", "d50": 39.0, "m": 0.2, "n": 1.0},
    "Parotid_R": {"model": "lkb", "d50": 39.0, "m": 0.2, "n": 1.0},
}

HEADNECK_EAR0: dict[str, float] = {
    "SpinalCord+1mm": 0.5,
    "Brainstem": 0.5,
    "Parotid_L": 0.7,
    "Parotid_R": 0.7,
    "OpticNerve_L": 0.6,
    "OpticNerve_R": 0.6,
}

SITE_CONFIGS: dict[str, SiteConfig] = {
    "breast_left": SiteConfig(
        site_id="breast_left",
        display_name="Breast (Left)",
        default_fractions=25,
        roi_names=("Breast_CNTR", "Lung_IPSI", "Lung_CNTR", "Heart"),
        ntcp_params=BREAST_NTCP_PARAMS,
        ear0_per_10k_py=BREAST_EAR0,
    ),
    "breast_right": SiteConfig(
        site_id="breast_right",
        display_name="Breast (Right)",
        default_fractions=25,
        roi_names=("Breast_CNTR", "Lung_IPSI", "Lung_CNTR", "Heart"),
        ntcp_params=BREAST_NTCP_PARAMS,
        ear0_per_10k_py=BREAST_EAR0,
    ),
    "breast_combined": SiteConfig(
        site_id="breast_combined",
        display_name="Breast (Combined Left & Right)",
        default_fractions=25,
        roi_names=("Breast_CNTR", "Lung_IPSI", "Lung_CNTR", "Heart"),
        ntcp_params=BREAST_NTCP_PARAMS,
        ear0_per_10k_py=BREAST_EAR0,
    ),
    "pelvis": SiteConfig(
        site_id="pelvis",
        display_name="Pelvis",
        default_fractions=28,
        roi_names=("Bladder", "Bowel_Bag", "Femur_L", "Femur_R", "Rectum"),
        ntcp_params=PELVIS_NTCP_PARAMS,
        ear0_per_10k_py=PELVIS_EAR0,
        roi_aliases={"Rectum": ("Rectum", "Mesorectal")},
        ear_roi_aliases={"Femur_L": "FemoralHead_L", "Femur_R": "FemoralHead_R"},
    ),
    "headneck": SiteConfig(
        site_id="headneck",
        display_name="Head & Neck",
        default_fractions=35,
        roi_names=(
            "OpticNerve_L",
            "OpticNerve_R",
            "Lens_L",
            "Lens_R",
            "Eye_L",
            "Eye_R",
            "Cochlea_L",
            "Cochlea_R",
            "Chiasm",
            "Brainstem",
            "SpinalCord+1mm",
            "Parotid_L",
            "Parotid_R",
        ),
        ntcp_params=HEADNECK_NTCP_PARAMS,
        ear0_per_10k_py=HEADNECK_EAR0,
        roi_aliases={"Brainstem": ("Brainstem", "BrainStem+3mm")},
    ),
}


def get_site_config(site: str) -> SiteConfig:
    """Look up a validated SiteConfig by canonical site identifier."""
    key = site.strip().lower()
    if key not in SITE_CONFIGS:
        valid = ", ".join(sorted(SITE_CONFIGS))
        raise ValueError(f"Unknown site '{site}'. Valid sites: {valid}")
    return SITE_CONFIGS[key]
