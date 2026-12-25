"""One-command end-to-end reproduction script for B4 Mini Project 2.

Usage:
    python reproduce_pipeline.py
"""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
NB_DIR = ROOT / "02_Notebooks"
OUT_DIR = ROOT / "03_Outputs_and_Dashboard"

NOTEBOOKS = [
    "01_eda_and_data_quality.ipynb",
    "02_feature_extraction.ipynb",
    "03_hypothesis_and_baseline_rul.ipynb",
    "04_uncertainty_rul_and_h4.ipynb",
    "05_manager_dashboard.ipynb",
]

EXPECTED_OUTPUTS = [
    "features_learning_set.csv",
    "features_test_set.csv",
    "h1_h2_h3_ablation_results.csv",
    "baseline_model_comparison.csv",
    "naive_and_sequence_comparison.csv",
    "hypothesis_accept_reject_table.csv",
    "rul_bin_error_breakdown.csv",
    "parameter_sensitivity_analysis.csv",
    "uncertainty_model_comparison.csv",
    "manager_fleet_action_table.csv",
    "production_manager_dashboard.html",
]


def main() -> None:
    """Execute all five notebooks in order and verify generated outputs."""
    for nb in NOTEBOOKS:
        nb_path = NB_DIR / nb
        print(f"Running {nb} ...")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "nbconvert",
                "--to",
                "notebook",
                "--execute",
                "--inplace",
                "--ExecutePreprocessor.timeout=300",
                str(nb_path),
            ],
            cwd=str(NB_DIR),
            check=True,
        )
    missing = [f for f in EXPECTED_OUTPUTS if not (OUT_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing expected outputs: {missing}")
    print("All 5 notebooks and 11 key outputs verified successfully.")


if __name__ == "__main__":
    main()
