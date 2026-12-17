"""HIPAA/PHI safety and DICOM metadata extraction unit tests using synthetic datasets."""

from __future__ import annotations

from pathlib import Path

import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from cbct_imaging_analysis.dicom_io import (
    extract_patient_record,
    extract_rt_plan_info,
    parse_dicom_age_years,
)


def _write_synthetic_dicom(path: Path, sop_class: str, populate_fn) -> None:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = sop_class
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    populate_fn(ds)
    ds.save_as(str(path), enforce_file_format=True)


def test_parse_dicom_age_years_exact_and_edge_cases() -> None:
    assert parse_dicom_age_years("19800515", "20250514") == 44
    assert parse_dicom_age_years("19800515", "20250515") == 45
    assert parse_dicom_age_years("20250515", "20200101") is None
    assert parse_dicom_age_years("", "20250515") is None
    assert parse_dicom_age_years("invalid", "20250515") is None


def test_dicom_extraction_deidentifies_dates_by_default_and_reports_gy(tmp_path: Path) -> None:
    pat_dir = tmp_path / "SYNTH_PAT_01"
    pat_dir.mkdir()

    def fill_rs(ds: FileDataset) -> None:
        ds.Modality = "RTSTRUCT"
        ds.PatientBirthDate = "19750610"
        ds.StudyDate = "20250615"
        ds.PatientSex = "F"

    def fill_rp(ds: FileDataset) -> None:
        ds.Modality = "RTPLAN"
        fg = Dataset()
        fg.NumberOfFractionsPlanned = 25
        ds.FractionGroupSequence = Sequence([fg])
        dr = Dataset()
        dr.TargetPrescriptionDose = 50.0  # DICOM (300A,0026) is always in Gy
        ds.DoseReferenceSequence = Sequence([dr])

    _write_synthetic_dicom(pat_dir / "RS.synth.dcm", pydicom.uid.RTStructureSetStorage, fill_rs)
    _write_synthetic_dicom(pat_dir / "RP.synth.dcm", pydicom.uid.RTPlanStorage, fill_rp)
    (pat_dir / "RD_CBCT5.dcm").write_bytes(b"placeholder")
    (pat_dir / "RD_CBCT10.dcm").write_bytes(b"placeholder")

    # Verify RTPLAN dose in Gy
    tot_gy, n_fx, fx_gy = extract_rt_plan_info(pat_dir / "RP.synth.dcm")
    assert tot_gy == 50.0
    assert n_fx == 25
    assert fx_gy == 2.0

    # Default deidentify=True MUST omit BirthDate and StudyDate
    rec_safe = extract_patient_record(pat_dir, "SYNTH_PAT_01", "breast_left", deidentify=True)
    assert rec_safe is not None
    assert rec_safe["Age_at_Treatment"] == 50
    assert rec_safe["Total_Dose_Gy"] == 50.0
    assert rec_safe["Fraction_Dose_Gy"] == 2.0
    assert rec_safe["Has_CBCT_5MU"] is True
    assert rec_safe["Has_CBCT_10MU"] is True
    assert "BirthDate" not in rec_safe
    assert "StudyDate" not in rec_safe

    # Explicit opt-in includes raw dates when required under local IRB
    rec_raw = extract_patient_record(pat_dir, "SYNTH_PAT_01", "breast_left", deidentify=False)
    assert rec_raw is not None
    assert rec_raw["BirthDate"] == "19750610"
    assert rec_raw["StudyDate"] == "20250615"
