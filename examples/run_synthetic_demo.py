"""Run a zero-PHI synthetic breast cohort demonstration of the full NTCP + EAR pipeline."""

from __future__ import annotations

from pathlib import Path

from cbct_imaging_analysis.cli import run_synthetic_demo

if __name__ == "__main__":
    out_dir = Path("outputs/synthetic_demo")
    artifacts = run_synthetic_demo(out_dir, seed=2025)
    print("Synthetic zero-PHI MV-CBCT demo outputs:")
    for label, path in artifacts.items():
        print(f"  - {label}: {path}")
