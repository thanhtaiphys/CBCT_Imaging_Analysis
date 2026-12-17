"""Unit tests for statistical summaries, NaN age safety, and Seaborn >=0.13 plotting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cbct_imaging_analysis.cli import run_synthetic_demo
from cbct_imaging_analysis.config import get_site_config
from cbct_imaging_analysis.models import compute_ear_dataframe
from cbct_imaging_analysis.statistics import (
    assign_age_group,
    calculate_age_group_summary,
    calculate_ear_summary,
    calculate_paired_protocol_stats,
)


def test_age_group_preserves_nan_instead_of_silent_over_60() -> None:
    assert assign_age_group(35) == "<40"
    assert assign_age_group(40) == "40-60"
    assert assign_age_group(60) == "40-60"
    assert assign_age_group(61) == ">60"
    assert pd.isna(assign_age_group(np.nan))
    assert pd.isna(assign_age_group(None))


def test_paired_stats_and_ear_summaries() -> None:
    df = pd.DataFrame(
        {
            "PatientID": ["P1", "P2", "P3", "P1", "P2", "P3"],
            "Plan": ["5MU", "5MU", "5MU", "10MU", "10MU", "10MU"],
            "ROI": ["Lung_IPSI"] * 6,
            "Mean Dose": [18.1, 18.7, 19.2, 19.2, 19.9, 20.5],
            "NTCP": [0.0025, 0.0026, 0.0027, 0.0031, 0.0032, 0.0034],
            "Age_at_Treatment": [36, 52, np.nan, 36, 52, np.nan],
            "EAR": [12.0, 2.5, np.nan, 15.0, 3.1, np.nan],
        }
    )
    paired = calculate_paired_protocol_stats(df)
    assert len(paired) == 1
    assert paired.loc[0, "N_Paired"] == 3
    assert paired.loc[0, "Dose_10MU_Mean"] > paired.loc[0, "Dose_5MU_Mean"]
    assert paired.loc[0, "Dose_p-value"] < 0.05

    ear_sum = calculate_ear_summary(df, ["Lung_IPSI"])
    assert len(ear_sum) == 2
    assert (ear_sum["IQR"] >= 0).all()

    age_sum = calculate_age_group_summary(df, ["Lung_IPSI"])
    assert ">60" not in set(age_sum["Age_Group"].astype(str))


def test_empty_dataframe_edge_cases() -> None:
    empty = pd.DataFrame()
    cfg = get_site_config("pelvis")
    ear_empty = compute_ear_dataframe(empty, cfg)
    assert ear_empty.empty
    assert {"RED", "OED", "mu", "EAR"}.issubset(ear_empty.columns)
    assert calculate_paired_protocol_stats(empty).empty
    assert calculate_ear_summary(empty, ["Bladder"]).empty
    assert calculate_age_group_summary(empty, ["Bladder"]).empty


def test_synthetic_demo_end_to_end_outputs_and_plots(tmp_path: Path) -> None:
    artifacts = run_synthetic_demo(tmp_path, seed=2025)
    assert len(artifacts) == 7
    for name, path in artifacts.items():
        assert path.exists(), f"Missing artifact {name}: {path}"
        assert path.stat().st_size > 200, f"Empty artifact {name}: {path}"
