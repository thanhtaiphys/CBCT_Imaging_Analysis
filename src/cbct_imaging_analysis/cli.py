"""Unified command-line interface (`cbct-analysis`) for MV-CBCT NTCP & EAR workflows."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from cbct_imaging_analysis.config import SITE_CONFIGS, get_site_config
from cbct_imaging_analysis.dicom_io import extract_cohort_patient_info, process_site_dicom_cohort
from cbct_imaging_analysis.models import compute_ear_dataframe
from cbct_imaging_analysis.plotting import plot_age_stratified_ear, plot_protocol_boxplot
from cbct_imaging_analysis.statistics import (
    calculate_age_group_summary,
    calculate_ear_summary,
    calculate_paired_protocol_stats,
)


def run_synthetic_demo(output_dir: Path, seed: int = 2025) -> dict[str, Path]:
    """Generate a reproducible zero-PHI synthetic breast cohort and run full NTCP+EAR pipeline."""
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    site_cfg = get_site_config("breast_combined")

    # Synthetic doses calibrated to published breast cohort summary ranges (Table 1, JACMP 2025)
    roi_dose_specs = {
        "Breast_CNTR": (3.93, 1.10, 4.65, 1.15),
        "Lung_CNTR": (3.91, 0.44, 4.66, 0.50),
        "Lung_IPSI": (18.77, 0.78, 19.86, 0.78),
        "Heart": (6.89, 1.50, 7.90, 1.55),
    }

    n_patients = 30
    ages = rng.integers(32, 74, size=n_patients)
    patient_df = pd.DataFrame(
        {
            "Patient_ID": [f"SYNTH_{i + 1:03d}" for i in range(n_patients)],
            "Age_at_Treatment": ages,
            "Sex": ["F"] * n_patients,
        }
    )

    records = []
    for idx in range(n_patients):
        pid = f"SYNTH_{idx + 1:03d}"
        for roi, (m5, s5, m10, s10) in roi_dose_specs.items():
            base_shift = rng.normal(0.0, 1.0)
            d5 = max(0.2, m5 + s5 * base_shift * 0.7 + rng.normal(0, s5 * 0.3))
            d10 = max(d5 + 0.15, m10 + s10 * base_shift * 0.7 + rng.normal(0, s10 * 0.3))
            param = site_cfg.ntcp_params[roi]
            for plan, mean_d in (("5MU", d5), ("10MU", d10)):
                if param["model"] == "logistic":
                    from cbct_imaging_analysis.models import compute_ntcp_logistic

                    ntcp = compute_ntcp_logistic(mean_d, param["d50"], param["gamma"])
                else:
                    from cbct_imaging_analysis.models import compute_ntcp_lkb

                    # Synthetic uniform-centered 20-bin DVH around mean_d
                    bins = np.linspace(max(0.0, mean_d * 0.6), mean_d * 1.4, 20)
                    counts = np.exp(-0.5 * ((bins - mean_d) / max(0.25, mean_d * 0.18)) ** 2)
                    ntcp = compute_ntcp_lkb(
                        bins, counts, param["d50"], param["m"], param["n"], mode="published_2025"
                    )
                records.append(
                    {
                        "PatientID": pid,
                        "Plan": plan,
                        "ROI": roi,
                        "Min Dose": round(mean_d * 0.55, 3),
                        "Mean Dose": round(mean_d, 3),
                        "Max Dose": round(mean_d * 1.45, 3),
                        "NTCP": round(ntcp, 6),
                    }
                )

    summary_df = pd.DataFrame(records)
    merged = summary_df.merge(patient_df, left_on="PatientID", right_on="Patient_ID", how="left")
    ear_df = compute_ear_dataframe(merged, site_cfg)

    valid_rois = list(site_cfg.ear0_per_10k_py.keys())
    paired_stats = calculate_paired_protocol_stats(summary_df)
    ear_summary = calculate_ear_summary(ear_df, valid_rois)
    age_summary = calculate_age_group_summary(ear_df, valid_rois)

    artifacts: dict[str, Path] = {}
    artifacts["summary_csv"] = output_dir / "synthetic_breast_summary.csv"
    artifacts["paired_stats_csv"] = output_dir / "synthetic_breast_paired_stats.csv"
    artifacts["ear_summary_csv"] = output_dir / "synthetic_breast_ear_summary.csv"
    artifacts["age_summary_csv"] = output_dir / "synthetic_breast_ear_age_groups.csv"

    summary_df.to_csv(artifacts["summary_csv"], index=False)
    paired_stats.to_csv(artifacts["paired_stats_csv"], index=False)
    ear_summary.to_csv(artifacts["ear_summary_csv"], index=False)
    age_summary.to_csv(artifacts["age_summary_csv"], index=False)

    artifacts["dose_plot"] = plot_protocol_boxplot(
        summary_df,
        y_variable="Mean Dose",
        title="Synthetic Breast Cohort: Mean Dose Comparison (5 MU vs 10 MU MV-CBCT)",
        ylabel="Mean Organ Dose (Gy)",
        output_path=output_dir / "synthetic_breast_dose_boxplot.png",
    )
    artifacts["ear_log_plot"] = plot_protocol_boxplot(
        ear_df[ear_df["ROI"].isin(valid_rois)],
        y_variable="EAR",
        title="Synthetic Breast Cohort: Secondary Cancer Risk EAR (5 MU vs 10 MU, Log Scale)",
        ylabel="Excess Absolute Risk (cases / 10,000 person-years)",
        output_path=output_dir / "synthetic_breast_ear_log_boxplot.png",
        log_scale=True,
    )
    artifacts["ear_age_plot"] = plot_age_stratified_ear(
        age_summary,
        title="Synthetic Breast Cohort: Age-Stratified Mean EAR by OAR",
        output_path=output_dir / "synthetic_breast_ear_age_barplot.png",
    )
    return artifacts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cbct-analysis",
        description="Stratified NTCP and Secondary Cancer Risk (EAR) analysis for daily MV-CBCT.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. NTCP subcommand
    p_ntcp = sub.add_parser("ntcp", help="Compute DVH dose metrics and NTCP from DICOM folders.")
    p_ntcp.add_argument("--site", required=True, choices=sorted(SITE_CONFIGS.keys()))
    p_ntcp.add_argument("--dicom-dir", required=True, type=Path)
    p_ntcp.add_argument("--output-dir", default=Path("outputs"), type=Path)
    p_ntcp.add_argument(
        "--lkb-mode",
        default="published_2025",
        choices=("published_2025", "standard_geud"),
        help="LKB formulation (default 'published_2025' reproduces JACMP 2025 scripts).",
    )

    # 2. EAR subcommand
    p_ear = sub.add_parser("ear", help="Compute Schneider RED/OED/EAR from summary CSV(s) + patient info.")
    p_ear.add_argument("--site", required=True, choices=sorted(SITE_CONFIGS.keys()))
    p_ear.add_argument("--summary-csv", required=True, nargs="+", type=Path)
    p_ear.add_argument("--patient-info", required=True, type=Path)
    p_ear.add_argument("--output-dir", default=Path("outputs"), type=Path)
    p_ear.add_argument(
        "--normalize-roi-aliases",
        action="store_true",
        help="Map Pelvis NTCP ROI names (Femur_L/R) to EAR baseline keys (FemoralHead_L/R).",
    )

    # 3. Extract patient info subcommand
    p_ext = sub.add_parser("extract-info", help="Extract de-identified patient demographics from DICOM.")
    p_ext.add_argument("--dicom-dir", required=True, type=Path)
    p_ext.add_argument("--output-csv", default=Path("outputs/Patient_Info_Deidentified.csv"), type=Path)
    p_ext.add_argument(
        "--include-raw-dates",
        action="store_true",
        help="Include raw DICOM BirthDate/StudyDate (disabled by default for HIPAA safety).",
    )

    # 4. Synthetic demo subcommand
    p_demo = sub.add_parser("demo", help="Run zero-PHI synthetic breast cohort demo end-to-end.")
    p_demo.add_argument("--output-dir", default=Path("outputs/synthetic_demo"), type=Path)
    p_demo.add_argument("--seed", default=2025, type=int)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if args.command == "demo":
        artifacts = run_synthetic_demo(args.output_dir, seed=args.seed)
        print(f"[cbct-analysis] Synthetic demo complete ({now_utc}):")
        for k, v in artifacts.items():
            print(f"  - {k}: {v}")
        return 0

    if args.command == "extract-info":
        df = extract_cohort_patient_info(args.dicom_dir, deidentify=not args.include_raw_dates)
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output_csv, index=False)
        print(f"[cbct-analysis] Saved {len(df)} patient records -> {args.output_csv} ({now_utc})")
        return 0

    if args.command == "ntcp":
        cfg = get_site_config(args.site)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        df = process_site_dicom_cohort(args.dicom_dir, cfg, lkb_mode=args.lkb_mode)
        summary_csv = args.output_dir / f"CBCT_{cfg.site_id}_Summary.csv"
        stats_csv = args.output_dir / f"CBCT_{cfg.site_id}_Statistics.csv"
        df.to_csv(summary_csv, index=False)
        stats_df = calculate_paired_protocol_stats(df)
        stats_df.to_csv(stats_csv, index=False)
        if not df.empty:
            rot = 45 if cfg.site_id == "headneck" else 0
            plot_protocol_boxplot(
                df,
                "NTCP",
                f"NTCP Comparison (5 MU vs 10 MU) — {cfg.display_name}",
                "NTCP (Probability, 0–1)",
                args.output_dir / f"CBCT_{cfg.site_id}_NTCP_Boxplot.png",
                rotate_xticks=rot,
            )
            plot_protocol_boxplot(
                df,
                "Mean Dose",
                f"Mean MV-CBCT Dose Comparison (5 MU vs 10 MU) — {cfg.display_name}",
                "Mean Organ Dose (Gy)",
                args.output_dir / f"CBCT_{cfg.site_id}_Dose_Boxplot.png",
                rotate_xticks=rot,
            )
        print(f"[cbct-analysis] NTCP analysis complete -> {args.output_dir} ({now_utc})")
        return 0

    if args.command == "ear":
        cfg = get_site_config(args.site)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        cbct_df = pd.concat([pd.read_csv(p) for p in args.summary_csv], ignore_index=True)
        patient_df = pd.read_csv(args.patient_info)
        merged = cbct_df.merge(patient_df, left_on="PatientID", right_on="Patient_ID", how="left")
        ear_df = compute_ear_dataframe(
            merged, cfg, normalize_roi_aliases=args.normalize_roi_aliases
        )
        valid_rois = list(cfg.ear0_per_10k_py.keys())

        ear_summary = calculate_ear_summary(ear_df, valid_rois)
        age_summary = calculate_age_group_summary(ear_df, valid_rois)

        ear_df[["PatientID", "Age_at_Treatment", "Plan", "ROI", "RED", "OED", "mu", "EAR"]].dropna(
            subset=["EAR"]
        ).to_csv(args.output_dir / f"CBCT_EAR_Detail_{cfg.site_id}.csv", index=False)
        ear_summary.to_csv(args.output_dir / f"CBCT_EAR_Summary_{cfg.site_id}.csv", index=False)
        age_summary.to_csv(args.output_dir / f"CBCT_EAR_AgeGroup_{cfg.site_id}.csv", index=False)

        if not ear_df["EAR"].dropna().empty:
            plot_protocol_boxplot(
                ear_df[ear_df["ROI"].isin(valid_rois)],
                "EAR",
                f"EAR Comparison (5 MU vs 10 MU) — {cfg.display_name} (Log Scale)",
                "Excess Absolute Risk (cases / 10,000 PY)",
                args.output_dir / f"CBCT_EAR_Boxplot_{cfg.site_id}_LogScale.png",
                log_scale=True,
            )
            plot_age_stratified_ear(
                age_summary,
                f"Mean EAR by Age Group and OAR — {cfg.display_name}",
                args.output_dir / f"CBCT_EAR_Barplot_ByAgeGroup_{cfg.site_id}.png",
            )
        print(f"[cbct-analysis] EAR analysis complete -> {args.output_dir} ({now_utc})")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
