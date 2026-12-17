"""CBCT Imaging Analysis: Stratified NTCP and Secondary Cancer Risk (EAR) Modeling.

Official companion software to:
    Duong et al., "From standard to stratified: Modeling NTCP and EAR to
    personalize daily MV-CBCT in radiotherapy", Journal of Applied Clinical
    Medical Physics, 26(12):e70414 (2025). DOI: 10.1002/acm2.70414

Author: Thanh-Tai Duong, Ph.D. (https://thanhtaiduong.com/)
License: MIT
"""

from cbct_imaging_analysis.config import (
    EAR_PARAMS_DEFAULT,
    SITE_CONFIGS,
    SiteConfig,
    get_site_config,
)
from cbct_imaging_analysis.models import (
    compute_ear_dataframe,
    compute_ntcp_lkb,
    compute_ntcp_logistic,
    compute_schneider_ear,
)
from cbct_imaging_analysis.statistics import (
    assign_age_group,
    calculate_age_group_summary,
    calculate_ear_summary,
    calculate_paired_protocol_stats,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "EAR_PARAMS_DEFAULT",
    "SITE_CONFIGS",
    "SiteConfig",
    "get_site_config",
    "compute_ntcp_logistic",
    "compute_ntcp_lkb",
    "compute_schneider_ear",
    "compute_ear_dataframe",
    "assign_age_group",
    "calculate_paired_protocol_stats",
    "calculate_ear_summary",
    "calculate_age_group_summary",
]
