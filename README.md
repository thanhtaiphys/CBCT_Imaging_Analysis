# CBCT_Imaging_Analysis — Stratified NTCP & Secondary Cancer Risk (EAR) Modeling for Daily MV-CBCT

[![PyPI](https://img.shields.io/pypi/v/cbct-imaging-analysis.svg)](https://pypi.org/project/cbct-imaging-analysis/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thanhtaiphys/CBCT_Imaging_Analysis/blob/main/notebooks/quickstart_colab.ipynb)
[![CI](https://github.com/thanhtaiphys/CBCT_Imaging_Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/thanhtaiphys/CBCT_Imaging_Analysis/actions/workflows/ci.yml)
[![DOI (JACMP 2025)](https://img.shields.io/badge/JACMP%202025-10.1002%2Facm2.70414-0A66C2)](https://doi.org/10.1002/acm2.70414)
[![Zenodo Archive](https://img.shields.io/badge/Zenodo%20DOI-10.5281%2Fzenodo.25294539-1682D4)](https://doi.org/10.5281/zenodo.25294539)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)](pyproject.toml)

Open-source, reproducible Python framework for evaluating **Normal Tissue Complication Probability (NTCP)** and **Excess Absolute Risk (EAR)** of secondary malignancy from daily megavoltage cone-beam computed tomography (**MV-CBCT**, 5 MU vs. 10 MU protocols) across **breast, pelvic, and head-and-neck** radiotherapy cohorts.

This repository is the official companion software to:

> **Duong TT, Luong TP, Tran TK, Duong TL, Nguyen NA, Nguyen QH, Sandwall P, Alaei P, Bradley D, Chow JCL.**
> *From standard to stratified: Modeling NTCP and EAR to personalize daily MV-CBCT in radiotherapy.*
> **Journal of Applied Clinical Medical Physics (JACMP)**, 26(12):e70414 (2025).
> DOI: [10.1002/acm2.70414](https://doi.org/10.1002/acm2.70414) *(Open Access CC-BY 4.0 PDF included in this repository)*

---

## Key Capabilities

- **Multi-site radiobiological modeling:** Pre-configured OAR parameters for **Breast (Left / Right / Combined)**, **Pelvis**, and **Head & Neck** cohorts.
- **Logistic & LKB NTCP models:** Overflow-safe Logistic NTCP (`scipy.special.expit`) and Lyman–Kutcher–Burman (LKB) NTCP supporting both exact retrospective reproduction (`--lkb-mode published_2025`) and standard Kutcher–Burman gEUD on differential DVHs (`--lkb-mode standard_geud`).
- **Vectorized Schneider EAR engine:** NumPy-vectorized Risk Equivalent Dose (RED), Organ Equivalent Dose (OED), age-time modifying factor ($\mu$), and age-stratified EAR (`<40`, `40–60`, `>60` years) — **>100× faster** than legacy row-wise iteration with `< 1e-12` numerical parity.
- **Paired statistical testing:** Automated paired *t*-tests (matching JACMP 2025) alongside non-parametric Wilcoxon signed-rank tests, median/IQR summaries, and publication-grade 300 DPI colorblind-safe plots.
- **Privacy-first DICOM extraction:** De-identifies raw DICOM `PatientBirthDate` and `StudyDate` by default (`deidentify=True`), exporting only derived integer `Age_at_Treatment`.
- **Zero-PHI synthetic demo & automated verification:** Run the full pipeline in one command without clinical DICOM data (`cbct-analysis demo`), verified by `pytest` regression tests and GitHub Actions CI.

---

## Repository Architecture

```text
CBCT_Imaging_Analysis/
├── src/cbct_imaging_analysis/
│   ├── config.py          # Site configs (breast, pelvis, headneck), ROI parameters & alias maps
│   ├── models.py          # Logistic NTCP, LKB NTCP, vectorized Schneider RED/OED/EAR
│   ├── dicom_io.py        # Privacy-aware DICOM RTSTRUCT/RTDOSE/RTPLAN extraction
│   ├── statistics.py      # Paired t-test, Wilcoxon signed-rank, Median/IQR, age stratification
│   ├── plotting.py        # Publication-grade 300 DPI pure-Matplotlib figures (zero Seaborn fragility)
│   └── cli.py             # Unified `cbct-analysis` CLI (`ntcp`, `ear`, `extract-info`, `demo`)
├── tests/                 # Unit, before-vs-after regression (<1e-12), plotting & HIPAA tests
├── benchmarks/            # Vectorization speedup & numerical parity benchmark
├── examples/              # Zero-PHI end-to-end synthetic cohort demo
├── docs/                  # VMPRI-SQMS Scientific & Software Integrity Audit Notes
├── .github/workflows/     # Multi-version Python CI (pytest + ruff + synthetic demo)
├── CITATION.cff           # Machine-readable academic citation metadata
├── LICENSE                # MIT License
└── pyproject.toml         # Modern PEP 621 package specification
```

---

## Installation

Install directly from [PyPI](https://pypi.org/project/cbct-imaging-analysis/):

```bash
pip install cbct-imaging-analysis

# With DICOM RTSTRUCT / RTDOSE / RTPLAN support
pip install "cbct-imaging-analysis[dicom]"
```

Or install from source for development:

```bash
git clone https://github.com/thanhtaiphys/CBCT_Imaging_Analysis.git
cd CBCT_Imaging_Analysis

# Core radiobiological modeling, statistics & plotting (no DICOM required for CSV/demo workflows)
pip install -e .

# With DICOM RTSTRUCT / RTDOSE / RTPLAN support
pip install -e ".[dicom]"

# With development, lint & test tools
pip install -e ".[dicom,dev]"
```

---

## Quickstart

### 1. Run the Zero-PHI Synthetic Breast Cohort Demo (No DICOM Required)

```bash
cbct-analysis demo --output-dir outputs/synthetic_demo
```

This generates a reproducible 30-patient synthetic cohort calibrated to published breast MV-CBCT dose ranges, computes paired statistics and age-stratified EAR tables, and renders 300 DPI figures in `outputs/synthetic_demo/`.

### 2. Extract De-Identified Patient Demographics from Local DICOM Folders

```bash
cbct-analysis extract-info \
  --dicom-dir /path/to/data_cbct \
  --output-csv outputs/Patient_Info_Deidentified.csv
```

*(Raw DICOM `BirthDate` and `StudyDate` are omitted by default for HIPAA hygiene. Use `--include-raw-dates` only under local IRB authorization.)*

### 3. Compute Multi-Site MV-CBCT NTCP (5 MU vs. 10 MU)

```bash
# Breast (Left), Breast (Right), Pelvis, or Head & Neck
cbct-analysis ntcp --site breast_left --dicom-dir /path/to/breast_left --output-dir outputs/breast_left
cbct-analysis ntcp --site pelvis      --dicom-dir /path/to/pelvis      --output-dir outputs/pelvis
cbct-analysis ntcp --site headneck    --dicom-dir /path/to/headneck    --output-dir outputs/headneck

# Optional: standard Kutcher-Burman gEUD on differential DVHs for prospective studies
cbct-analysis ntcp --site headneck --dicom-dir /path/to/headneck --lkb-mode standard_geud
```

### 4. Compute Age-Stratified Secondary Cancer Risk (EAR)

```bash
cbct-analysis ear \
  --site breast_combined \
  --summary-csv outputs/breast_left/CBCT_breast_left_Summary.csv outputs/breast_right/CBCT_breast_right_Summary.csv \
  --patient-info outputs/Patient_Info_Deidentified.csv \
  --output-dir outputs/ear_breast

# For Pelvis: add --normalize-roi-aliases to map Femur_L/R -> FemoralHead_L/R
cbct-analysis ear \
  --site pelvis \
  --summary-csv outputs/pelvis/CBCT_pelvis_Summary.csv \
  --patient-info outputs/Patient_Info_Deidentified.csv \
  --normalize-roi-aliases \
  --output-dir outputs/ear_pelvis
```

### Legacy 2025 Script Migration Map

| Legacy 2025 Script | Unified `v2.0.0` CLI Command |
| :--- | :--- |
| `ntcp_breast_left.py` | `cbct-analysis ntcp --site breast_left --dicom-dir <dir>` |
| `nctp_breast_right.py` | `cbct-analysis ntcp --site breast_right --dicom-dir <dir>` |
| `ntcp_pelvis.py` | `cbct-analysis ntcp --site pelvis --dicom-dir <dir>` |
| `nctp_headneck.py` | `cbct-analysis ntcp --site headneck --dicom-dir <dir>` |
| `ear_breast_combined.py` | `cbct-analysis ear --site breast_combined --summary-csv <left.csv> <right.csv> --patient-info <info.csv>` |
| `ear_pelvis.py` | `cbct-analysis ear --site pelvis --summary-csv <pelvis.csv> --patient-info <info.csv>` |
| `ear_headneck.py` | `cbct-analysis ear --site headneck --summary-csv <hn.csv> --patient-info <info.csv>` |
| `extract_patient_info.py` | `cbct-analysis extract-info --dicom-dir <dir>` |

*(The immutable original v1 scripts remain preserved in Git history on branch/tag `backup/original-pre-vmpri-2026-12-17`.)*

---

## Expected DICOM Input Directory Structure

```text
data_cbct/
├── Breast_CBCT/
│   ├── breast_left/<PatientID>/   (RS*.dcm, *CBCT5*.dcm, *CBCT10*.dcm, optional RP*.dcm)
│   └── breast_right/<PatientID>/
├── Pelvis_CBCT/<PatientID>/
└── HeadNeck_CBCT/<PatientID>/
```

---

## Verification, Testing & Scientific Audit

Run the full automated test suite and vectorization benchmark locally:

```bash
pytest
python benchmarks/benchmark_ear_vectorization.py
```

For full methodological transparency — including LKB `published_2025` vs. `standard_geud` verification, Pelvis ROI alias resolution, and HIPAA de-identification details — see [`docs/SCIENTIFIC_AUDIT_NOTES.md`](docs/SCIENTIFIC_AUDIT_NOTES.md).

> **Clinical Disclaimer:** All NTCP and EAR values computed by this software are theoretical radiobiological model estimates intended strictly for research and educational use, not for clinical patient management or treatment decision-making.

---

## Citation

If you use this software or methodology, please cite both the peer-reviewed article and the Zenodo software archive (also provided in [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{duong2025cbct_ntcp_ear,
  author  = {Duong, Thanh Tai and Luong, Tien Phat and Tran, Trung Kien and Duong, Tuan Linh and Nguyen, Ngoc Anh and Nguyen, Quang Hung and Sandwall, Peter and Alaei, Parham and Bradley, David and Chow, James C. L.},
  title   = {From standard to stratified: Modeling {NTCP} and {EAR} to personalize daily {MV-CBCT} in radiotherapy},
  journal = {Journal of Applied Clinical Medical Physics},
  year    = {2025},
  volume  = {26},
  number  = {12},
  pages   = {e70414},
  doi     = {10.1002/acm2.70414}
}
```

---

## License

Released under the [MIT License](LICENSE). The bundled JACMP 2025 research article PDF is Open Access under [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/).

<!-- canonical-academic-profile-start -->
---

### Author & Canonical Academic Reference

Accompanying code for Duong et al., *From standard to stratified: Modeling NTCP and EAR to personalize daily MV-CBCT in radiotherapy*, **J. Appl. Clin. Med. Phys.** 26(12), e70414 (2025), DOI: [`10.1002/acm2.70414`](https://doi.org/10.1002/acm2.70414) · Software Archive DOI: [`10.5281/zenodo.25294539`](https://doi.org/10.5281/zenodo.25294539) · [Interactive Medical Physics Labs](https://thanhtaiduong.com/innovation/) · [AI & Adaptive Radiotherapy Research Pillar](https://thanhtaiduong.com/research/ai-adaptive-radiotherapy-physics/).

- **Author:** Thanh-Tai Duong, Ph.D. (Thanh Tai Duong · TS. Dương Thanh Tài)
- **Official Website:** [https://thanhtaiduong.com/](https://thanhtaiduong.com/)
- **Publications:** [https://thanhtaiduong.com/publications/](https://thanhtaiduong.com/publications/)
- **ORCID:** [0000-0001-7276-8105](https://orcid.org/0000-0001-7276-8105) · **Google Scholar:** [Profile](https://scholar.google.com/citations?hl=en&user=D_fwrx4AAAAJ) · **Semantic Scholar:** [2189581273](https://www.semanticscholar.org/author/Thanh-Tai-Duong/2189581273) · **OpenAlex:** [A5063326025](https://openalex.org/authors/A5063326025) · **Web of Science:** [U-9445-2018](https://www.webofscience.com/wos/author/record/U-9445-2018)
<!-- canonical-academic-profile-end -->
