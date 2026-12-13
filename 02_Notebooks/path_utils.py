"""Dynamic path utilities for B4 Project 2 (Bearing RUL Prediction).

Resolves project root, PRONOSTIA dataset directory, and generated outputs
directory regardless of the current working directory.
"""

from pathlib import Path
from typing import Optional, Tuple

DATASET_FOLDER = "phm-ieee-2012-data-challenge-dataset"


def get_project_root() -> Path:
    """Locate Project_2_Bearing_RUL root by walking parent directories."""
    current = Path.cwd().resolve()
    for folder in [current] + list(current.parents):
        has_new = (
            (folder / "01_Data").exists()
            and (folder / "02_Notebooks").exists()
        )
        has_old = (
            (folder / "02_Data").exists()
            and (folder / "03_Notebooks").exists()
        )
        if has_new or has_old:
            return folder
        sub = folder / "Project_2_Bearing_RUL"
        if (sub / "01_Data").exists() or (sub / "02_Data").exists():
            return sub
    return current


def get_dataset_dir(project_root: Optional[Path] = None) -> Path:
    """Locate the PRONOSTIA dataset folder inside 01_Data (or 02_Data)."""
    if project_root is None:
        project_root = get_project_root()
    candidates = [
        project_root / "01_Data" / DATASET_FOLDER,
        project_root / "02_Data" / DATASET_FOLDER,
        project_root.parent / "01_Data" / DATASET_FOLDER,
    ]
    for path in candidates:
        if path.exists() and (path / "Learning_set").exists():
            return path
    return project_root / "01_Data" / DATASET_FOLDER


def get_output_dir(project_root: Optional[Path] = None) -> Path:
    """Locate or create the 03_Outputs_and_Dashboard folder."""
    if project_root is None:
        project_root = get_project_root()
    if (project_root / "04_Outputs_and_Dashboard").exists():
        return project_root / "04_Outputs_and_Dashboard"
    out_dir = project_root / "03_Outputs_and_Dashboard"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def get_project_dirs() -> Tuple[Path, Path, Path]:
    """Return (project_root, dataset_dir, output_dir)."""
    root = get_project_root()
    data_dir = get_dataset_dir(root)
    out_dir = get_output_dir(root)
    return root, data_dir, out_dir
