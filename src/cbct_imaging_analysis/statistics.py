"""Statistical summaries and paired protocol comparisons (5 MU vs 10 MU MV-CBCT)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon


def assign_age_group(age: float | int | None) -> str | float:
    """Assign patient age at exposure into standard stratified cohorts.

    Explicitly preserves ``NaN`` instead of silently assigning missing ages to ``">60"``.
    """
    if age is None or pd.isna(age):
        return np.nan
    val = float(age)
    if val < 40.0:
        return "<40"
    if val <= 60.0:
        return "40-60"
    return ">60"


def _safe_wilcoxon_p(a: pd.Series, b: pd.Series) -> float:
    """Compute two-sided Wilcoxon signed-rank p-value, returning NaN when all diffs are 0."""
    diff = (a - b).to_numpy(dtype=np.float64)
    if diff.size < 2 or np.allclose(diff, 0.0):
        return float("nan")
    try:
        _, p_val = wilcoxon(a, b, zero_method="wilcox")
        return float(p_val)
    except ValueError:
        return float("nan")


def calculate_paired_protocol_stats(
    df: pd.DataFrame,
    *,
    plan_low: str = "5MU",
    plan_high: str = "10MU",
) -> pd.DataFrame:
    """Compare paired 5 MU vs 10 MU mean dose and NTCP per ROI.

    Computes parametric paired t-test (matching Duong et al., JACMP 2025) alongside
    non-parametric Wilcoxon signed-rank p-values and sample size ``N_Paired``.
    """
    if df.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for roi in df["ROI"].dropna().unique():
        sub = df[df["ROI"] == roi]
        d_low = sub[sub["Plan"] == plan_low].drop_duplicates("PatientID").set_index("PatientID")
        d_high = sub[sub["Plan"] == plan_high].drop_duplicates("PatientID").set_index("PatientID")
        ids = d_low.index.intersection(d_high.index)
        if len(ids) < 2:
            continue

        dose_lo = pd.to_numeric(d_low.loc[ids, "Mean Dose"], errors="coerce")
        dose_hi = pd.to_numeric(d_high.loc[ids, "Mean Dose"], errors="coerce")
        ntcp_lo = pd.to_numeric(d_low.loc[ids, "NTCP"], errors="coerce")
        ntcp_hi = pd.to_numeric(d_high.loc[ids, "NTCP"], errors="coerce")

        _, dose_p = ttest_rel(dose_lo, dose_hi, nan_policy="omit")
        _, ntcp_p = ttest_rel(ntcp_lo, ntcp_hi, nan_policy="omit")
        dose_w_p = _safe_wilcoxon_p(dose_lo, dose_hi)
        ntcp_w_p = _safe_wilcoxon_p(ntcp_lo, ntcp_hi)

        rows.append(
            {
                "ROI": roi,
                "N_Paired": int(len(ids)),
                "Dose_5MU_Mean": round(float(dose_lo.mean()), 4),
                "Dose_5MU_Std": round(float(dose_lo.std()), 4),
                "Dose_10MU_Mean": round(float(dose_hi.mean()), 4),
                "Dose_10MU_Std": round(float(dose_hi.std()), 4),
                "Dose_p-value": round(float(dose_p), 6) if not np.isnan(dose_p) else np.nan,
                "Dose_Wilcoxon_p": round(dose_w_p, 6) if not np.isnan(dose_w_p) else np.nan,
                "NTCP_5MU_Mean": round(float(ntcp_lo.mean()), 6),
                "NTCP_5MU_Std": round(float(ntcp_lo.std()), 6),
                "NTCP_10MU_Mean": round(float(ntcp_hi.mean()), 6),
                "NTCP_10MU_Std": round(float(ntcp_hi.std()), 6),
                "NTCP_p-value": round(float(ntcp_p), 6) if not np.isnan(ntcp_p) else np.nan,
                "NTCP_Wilcoxon_p": round(ntcp_w_p, 6) if not np.isnan(ntcp_w_p) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def calculate_ear_summary(df: pd.DataFrame, valid_rois: list[str] | tuple[str, ...]) -> pd.DataFrame:
    """Compute Mean, SD, Count, Median, Q1, Q3, and IQR for EAR per ROI and protocol."""
    cols = ["ROI", "Plan", "mean", "std", "count", "median", "Q1", "Q3", "IQR"]
    if df.empty or "ROI" not in df.columns or "EAR" not in df.columns:
        return pd.DataFrame(columns=cols)
    filtered = df[df["ROI"].isin(valid_rois)].dropna(subset=["EAR"])
    if filtered.empty:
        return pd.DataFrame(columns=cols)

    summary = (
        filtered.groupby(["ROI", "Plan"], sort=True)["EAR"]
        .agg(
            mean="mean",
            std="std",
            count="count",
            median="median",
            Q1=lambda s: s.quantile(0.25),
            Q3=lambda s: s.quantile(0.75),
        )
        .reset_index()
    )
    summary["IQR"] = summary["Q3"] - summary["Q1"]
    return summary


def calculate_age_group_summary(
    df: pd.DataFrame, valid_rois: list[str] | tuple[str, ...]
) -> pd.DataFrame:
    """Compute age-stratified (<40, 40-60, >60) EAR statistics per ROI and protocol."""
    cols = ["Age_Group", "ROI", "Plan", "mean", "std", "median", "count"]
    if df.empty or "Age_at_Treatment" not in df.columns or "ROI" not in df.columns or "EAR" not in df.columns:
        return pd.DataFrame(columns=cols)
    work = df.copy()
    work["Age_Group"] = work["Age_at_Treatment"].apply(assign_age_group)
    filtered = work[work["ROI"].isin(valid_rois)].dropna(subset=["EAR", "Age_Group"])
    if filtered.empty:
        return pd.DataFrame(columns=cols)

    age_order = ["<40", "40-60", ">60"]
    filtered["Age_Group"] = pd.Categorical(filtered["Age_Group"], categories=age_order, ordered=True)

    summary = (
        filtered.groupby(["Age_Group", "ROI", "Plan"], observed=True)["EAR"]
        .agg(["mean", "std", "median", "count"])
        .reset_index()
    )
    return summary
