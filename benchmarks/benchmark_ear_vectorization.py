"""Scientific compute benchmark: Legacy pandas row-apply vs. Vectorized NumPy EAR.

Verifies both runtime speedup and strict numerical equivalence (max abs diff < 1e-12).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cbct_imaging_analysis.config import EAR_PARAMS_DEFAULT, get_site_config
from cbct_imaging_analysis.models import compute_ear_dataframe


def legacy_row_apply(df: pd.DataFrame, ear0_dict: dict[str, float]) -> pd.DataFrame:
    """Exact original 2025 row-wise pandas.apply implementation."""
    out = df.copy()

    def _row(row: pd.Series) -> pd.Series:
        roi = row["ROI"]
        dose = row["Mean Dose"]
        age_e = row["Age_at_Treatment"]
        if roi not in ear0_dict or pd.isna(age_e) or pd.isna(dose):
            return pd.Series([np.nan, np.nan, np.nan, np.nan])
        red = dose * np.exp(-EAR_PARAMS_DEFAULT["alpha_prime"] * dose)
        mu = np.exp(
            EAR_PARAMS_DEFAULT["gamma_e"] * (age_e - 30)
            + EAR_PARAMS_DEFAULT["gamma_a"] * np.log(EAR_PARAMS_DEFAULT["age_attained"] / 70)
        )
        return pd.Series([red, red, mu, ear0_dict[roi] * red * mu])

    out[["RED", "OED", "mu", "EAR"]] = out.apply(_row, axis=1)
    return out


def run_benchmark(sizes: tuple[int, ...] = (1000, 10000, 50000)) -> list[dict[str, float | int]]:
    cfg = get_site_config("breast_combined")
    rois = list(cfg.ear0_per_10k_py.keys())
    rng = np.random.default_rng(2026)
    results: list[dict[str, float | int]] = []

    for n in sizes:
        df = pd.DataFrame(
            {
                "PatientID": [f"P{i:06d}" for i in range(n)],
                "Plan": rng.choice(["5MU", "10MU"], size=n),
                "ROI": rng.choice(rois, size=n),
                "Mean Dose": rng.uniform(0.5, 22.0, size=n),
                "Age_at_Treatment": rng.uniform(30.0, 75.0, size=n),
            }
        )

        t0 = time.perf_counter()
        old_df = legacy_row_apply(df, cfg.ear0_per_10k_py)
        t_legacy_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        new_df = compute_ear_dataframe(df, cfg)
        t_vec_ms = (time.perf_counter() - t1) * 1000.0

        max_abs_diff = float(np.nanmax(np.abs(old_df["EAR"].to_numpy() - new_df["EAR"].to_numpy())))
        assert max_abs_diff < 1e-12, f"Parity violated: max_abs_diff={max_abs_diff}"

        results.append(
            {
                "rows": n,
                "legacy_apply_ms": round(t_legacy_ms, 2),
                "vectorized_numpy_ms": round(t_vec_ms, 2),
                "speedup_x": round(t_legacy_ms / max(t_vec_ms, 1e-6), 1),
                "max_abs_diff_ear": max_abs_diff,
            }
        )
    return results


if __name__ == "__main__":
    report = run_benchmark()
    print(json.dumps(report, indent=2))
    out_path = Path("outputs/benchmark_ear_vectorization.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
