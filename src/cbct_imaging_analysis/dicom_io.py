"""Privacy-aware DICOM RTSTRUCT / RTDOSE / RTPLAN extraction and DVH->NTCP pipeline.

HIPAA / Research Integrity Defaults:
- By default (`deidentify=True`), raw `PatientBirthDate` and `StudyDate` are NEVER
  written to CSV output; only the computed integer `Age_at_Treatment` is exported.
- Standard DICOM tag (300A,0026) `TargetPrescriptionDose` is reported accurately in Gy
  (`Total_Dose_Gy`, `Fraction_Dose_Gy`).
- Supports `lkb_mode="published_2025"` (default, exact reproduction of JACMP 2025)
  and `lkb_mode="standard_geud"` (differential DVH + Kutcher-Burman gEUD).
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from cbct_imaging_analysis.config import SiteConfig
from cbct_imaging_analysis.models import LkbMode, compute_ntcp_lkb, compute_ntcp_logistic

logger = logging.getLogger(__name__)


def parse_dicom_age_years(
    birth_date_str: str | None,
    study_date_str: str | None,
    *,
    legacy_365_div: bool = False,
) -> int | None:
    """Compute patient age in whole years from DICOM DA strings (YYYYMMDD)."""
    if not birth_date_str or not study_date_str:
        return None
    try:
        birth = datetime.strptime(str(birth_date_str).strip(), "%Y%m%d")
        study = datetime.strptime(str(study_date_str).strip(), "%Y%m%d")
    except ValueError:
        logger.warning("Invalid DICOM date format encountered; returning None.")
        return None

    if study < birth:
        return None
    if legacy_365_div:
        return (study - birth).days // 365
    years = study.year - birth.year - ((study.month, study.day) < (birth.month, birth.day))
    return int(years)


def extract_rt_plan_info(plan_path: str | Path) -> tuple[float | None, int | None, float | None]:
    """Extract prescription dose (Gy), fraction count, and dose/fraction (Gy) from RTPLAN."""
    import pydicom

    try:
        plan = pydicom.dcmread(str(plan_path), stop_before_pixels=True)
        total_dose: float | None = None
        num_frac: int | None = None

        if hasattr(plan, "FractionGroupSequence") and len(plan.FractionGroupSequence) > 0:
            raw_frac = getattr(plan.FractionGroupSequence[0], "NumberOfFractionsPlanned", None)
            if raw_frac is not None:
                num_frac = int(raw_frac)

        if hasattr(plan, "DoseReferenceSequence") and len(plan.DoseReferenceSequence) > 0:
            raw_dose = getattr(plan.DoseReferenceSequence[0], "TargetPrescriptionDose", None)
            if raw_dose is not None:
                total_dose = float(raw_dose)

        frac_dose = (
            round(total_dose / num_frac, 4)
            if (total_dose is not None and num_frac is not None and num_frac > 0)
            else None
        )
        return total_dose, num_frac, frac_dose
    except Exception as exc:
        logger.warning("Failed reading RTPLAN %s: %s", plan_path, exc)
        return None, None, None


def extract_patient_record(
    patient_dir: str | Path,
    patient_id: str,
    cancer_type: str,
    *,
    deidentify: bool = True,
    legacy_365_div: bool = False,
) -> dict[str, Any] | None:
    """Extract demographics and treatment metadata from a single patient DICOM folder."""
    import pydicom

    pdir = Path(patient_dir)
    if not pdir.is_dir():
        return None

    files = sorted(f.name for f in pdir.iterdir() if f.is_file())
    struct_file = next((f for f in files if f.startswith("RS")), None)
    plan_file = next((f for f in files if f.startswith("RP")), None)
    if not struct_file:
        return None

    try:
        ds = pydicom.dcmread(str(pdir / struct_file), stop_before_pixels=True)
    except Exception as exc:
        logger.warning("Failed reading RTSTRUCT for patient %s (%s): %s", patient_id, struct_file, exc)
        return None
    birth_date_str = str(ds.get("PatientBirthDate", "") or "")
    study_date_str = str(ds.get("StudyDate", "") or "")
    sex = str(ds.get("PatientSex", "") or "")
    age = parse_dicom_age_years(birth_date_str, study_date_str, legacy_365_div=legacy_365_div)

    has_5mu = any("CBCT5" in f for f in files)
    has_10mu = any("CBCT10" in f for f in files)

    total_dose_gy, num_frac, frac_dose_gy = (None, None, None)
    if plan_file:
        total_dose_gy, num_frac, frac_dose_gy = extract_rt_plan_info(pdir / plan_file)

    record: dict[str, Any] = {
        "Cancer_Type": cancer_type,
        "Patient_ID": patient_id,
        "Sex": sex,
        "Age_at_Treatment": age,
        "Has_CBCT_5MU": has_5mu,
        "Has_CBCT_10MU": has_10mu,
        "Total_Dose_Gy": total_dose_gy,
        "Num_Fractions": num_frac,
        "Fraction_Dose_Gy": frac_dose_gy,
    }
    if not deidentify:
        record["BirthDate"] = birth_date_str
        record["StudyDate"] = study_date_str
    return record


def extract_cohort_patient_info(
    root_dir: str | Path,
    *,
    deidentify: bool = True,
    legacy_365_div: bool = False,
) -> pd.DataFrame:
    """Traverse a multi-site DICOM cohort directory and extract patient metadata."""
    root = Path(root_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"DICOM root directory does not exist: {root}")

    subfolders: list[tuple[str, Path]] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        if entry.name == "Breast_CBCT":
            for sub in ("breast_left", "breast_right"):
                sub_path = entry / sub
                if sub_path.is_dir():
                    subfolders.append((sub, sub_path))
        else:
            subfolders.append((entry.name, entry))

    records: list[dict[str, Any]] = []
    for cancer_type, site_path in subfolders:
        for pat_dir in sorted(site_path.iterdir()):
            if not pat_dir.is_dir():
                continue
            rec = extract_patient_record(
                pat_dir,
                pat_dir.name,
                cancer_type,
                deidentify=deidentify,
                legacy_365_div=legacy_365_div,
            )
            if rec is not None:
                records.append(rec)
    base_cols = [
        "Cancer_Type",
        "Patient_ID",
        "Sex",
        "Age_at_Treatment",
        "Has_CBCT_5MU",
        "Has_CBCT_10MU",
        "Total_Dose_Gy",
        "Num_Fractions",
        "Fraction_Dose_Gy",
    ]
    if not deidentify:
        base_cols.extend(["BirthDate", "StudyDate"])
    return pd.DataFrame(records, columns=base_cols) if not records else pd.DataFrame(records)


def process_site_dicom_cohort(
    root_dir: str | Path,
    site_config: SiteConfig,
    *,
    lkb_mode: LkbMode = "published_2025",
) -> pd.DataFrame:
    """Calculate DVH dose metrics and NTCP across all patient folders for a site."""
    from dicompylercore import dicomparser, dvhcalc

    root = Path(root_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Site DICOM directory does not exist: {root}")

    records: list[dict[str, Any]] = []
    for pat_dir in sorted(root.iterdir()):
        if not pat_dir.is_dir():
            continue
        patient_id = pat_dir.name
        files = sorted(f.name for f in pat_dir.iterdir() if f.is_file())
        struct_file = next((f for f in files if f.startswith("RS")), None)
        dose_5 = next((f for f in files if "CBCT5" in f), None)
        dose_10 = next((f for f in files if "CBCT10" in f), None)

        if not (struct_file and dose_5 and dose_10):
            logger.warning("Skipping %s: missing RS, CBCT5, or CBCT10 DICOM file.", patient_id)
            continue

        try:
            rtstruct = dicomparser.DicomParser(str(pat_dir / struct_file))
            structures = rtstruct.GetStructures()
            roi_name_to_id = {info["name"]: rid for rid, info in structures.items()}
        except Exception as exc:
            logger.warning("Skipping patient %s due to RTSTRUCT parse error: %s", patient_id, exc)
            continue

        for plan_type, dose_file in (("5MU", dose_5), ("10MU", dose_10)):
            try:
                rtdose = dicomparser.DicomParser(str(pat_dir / dose_file))
            except Exception as exc:
                logger.warning("Skipping %s %s due to RTDOSE parse error: %s", patient_id, plan_type, exc)
                continue

            for canonical_roi in site_config.roi_names:
                roi_id = None
                for alias in site_config.resolve_dicom_roi_name(canonical_roi):
                    if alias in roi_name_to_id:
                        roi_id = roi_name_to_id[alias]
                        break
                if roi_id is None:
                    logger.info("ROI '%s' not found in patient %s.", canonical_roi, patient_id)
                    continue

                try:
                    dvh = dvhcalc.get_dvh(rtstruct.ds, rtdose.ds, roi_id)
                except Exception as exc:
                    logger.warning("DVH computation error for %s (%s, %s): %s", patient_id, plan_type, canonical_roi, exc)
                    continue
                if dvh is None or len(dvh.bins) == 0:
                    continue

                param = site_config.ntcp_params[canonical_roi]
                if param["model"] == "logistic":
                    ntcp = compute_ntcp_logistic(dvh.mean, param["d50"], param["gamma"])
                else:
                    if lkb_mode == "standard_geud":
                        diff_dvh = dvh.differential
                        bins = diff_dvh.bins
                        counts = diff_dvh.counts
                    else:
                        bins = dvh.bins
                        counts = dvh.counts
                    ntcp = compute_ntcp_lkb(
                        bins,
                        counts,
                        param["d50"],
                        param["m"],
                        param["n"],
                        mode=lkb_mode,
                    )

                records.append(
                    {
                        "PatientID": patient_id,
                        "Plan": plan_type,
                        "ROI": canonical_roi,
                        "Min Dose": round(float(dvh.min), 4),
                        "Mean Dose": round(float(dvh.mean), 4),
                        "Max Dose": round(float(dvh.max), 4),
                        "NTCP": round(float(ntcp), 6),
                    }
                )
    ntcp_cols = ["PatientID", "Plan", "ROI", "Min Dose", "Mean Dose", "Max Dose", "NTCP"]
    return pd.DataFrame(records, columns=ntcp_cols) if not records else pd.DataFrame(records)
