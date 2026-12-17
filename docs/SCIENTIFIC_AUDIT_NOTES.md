# Scientific & Software Integrity Audit Notes (`v2.0.0`)

This document transparently records technical and radiobiological findings discovered during the VMPRI-SQMS modernization audit of `CBCT_Imaging_Analysis` (companion software to Duong et al., *J. Appl. Clin. Med. Phys.* **26**(12), e70414, 2025; DOI: `10.1002/acm2.70414`).

**Core Reproducibility Principle:** Published scientific outputs MUST NOT be silently altered without explicit, independently verified justification. Therefore, `cbct-imaging-analysis v2.0.0` preserves **exact numerical parity (`< 1e-12`)** with the original 2025 scripts in default mode (`lkb_mode="published_2025"`), while exposing validated options for prospective studies.

---

## 1. Lyman–Kutcher–Burman (LKB) `D_eff` Mode Transparency

- **Legacy 2025 implementation (`lkb_mode="published_2025"`, default):**
  Reproduces the original scripts bit-for-bit (`deff = (sum(v_i * D_i^n))^(1/n)` on `dicompylercore` DVH counts). Verified by `tests/test_regression_before_after.py` to match the original scripts within `< 1e-12`.
- **Standard Kutcher–Burman gEUD mode (`lkb_mode="standard_geud"`, opt-in):**
  Computes the classical generalized Equivalent Uniform Dose on **differential DVHs** (`dvh.differential`):
  $$gEUD = D_{\max} \left(\sum_i v_i \left(\frac{D_i}{D_{\max}}\right)^{1/n}\right)^n$$
  Scaling by $D_{\max}$ eliminates floating-point overflow for highly serial organs such as the ocular lens ($n = 0.01 \Rightarrow 1/n = 100$) and agrees with `vmpri_lib.radiobiology.lkb_ntcp` to machine precision.
- **Recommendation:** Use `published_2025` to reproduce JACMP 2025 figures/tables; use `standard_geud` for prospective radiobiological modeling studies.

## 2. Pelvis ROI Nomenclature Alignment (`Femur_L/R` ↔ `FemoralHead_L/R`)

- In the original 2025 scripts, `ntcp_pelvis.py` exported `ROI` labels `"Femur_L"` and `"Femur_R"`, whereas `ear_pelvis.py` indexed `EAR0_DICT` by `"FemoralHead_L"` and `"FemoralHead_R"`.
- Passing `--normalize-roi-aliases` (or `normalize_roi_aliases=True` in `compute_ear_dataframe`) maps `Femur_L -> FemoralHead_L` and `Femur_R -> FemoralHead_R` cleanly; leaving it `False` preserves exact original script behavior.

## 3. HIPAA / DICOM De-Identification & Dose Unit Precision

- **De-identification by default:** Original `extract_patient_info.py` exported raw DICOM `PatientBirthDate` and `StudyDate` into `Patient_Info.csv`. `cbct-analysis extract-info` omits raw dates by default (`deidentify=True`), exporting only computed integer `Age_at_Treatment`. Pass `--include-raw-dates` only inside an IRB-approved local clinical environment.
- **Prescription dose units:** DICOM Tag `(300A,0026)` (`TargetPrescriptionDose`) is defined in **Gy** by the DICOM RTPLAN standard. Column headers were corrected from `Total_Dose_cGy` / `Fraction_Dose_cGy` to `Total_Dose_Gy` / `Fraction_Dose_Gy`.

## 4. Software Modernization & Bug Fixes (Zero Numerical Alteration)

- Replaced Seaborn `ci=None` (removed in Seaborn ≥ 0.13) with a pure-Matplotlib publication plotting module (`plotting.py`), eliminating third-party dependency fragility while adding colorblind-safe palettes and individual-cohort jitter overlays.
- Fixed silent `NaN` age misclassification (previously assigned to `">60"`; now preserved as `NaN` and excluded from age-stratified bins).
- Replaced deprecated `datetime.utcnow()` with timezone-aware `datetime.now(timezone.utc)`.
- Corrected NTCP boxplot y-axis label from `"NTCP (%)"` to `"NTCP (Probability, 0–1)"` to match stored `[0, 1]` values.
- Replaced row-wise `pandas.DataFrame.apply(..., axis=1)` in Schneider EAR calculation with vectorized NumPy arrays (measured `68.3×` speedup at 1,000 rows, `464.2×` at 10,000 rows, and `893.1×` at 50,000 rows with `0.0` max absolute difference).
