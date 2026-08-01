"""Data loading utilities for the brain tumor MRI dataset.

Expects the Kaggle "masoudnickparvar/brain-tumor-mri-dataset" folder layout:

    data/raw/Training/<class_name>/*.jpg
    data/raw/Testing/<class_name>/*.jpg

with class_name in {glioma, meningioma, notumor, pituitary} (naming may vary slightly
by download source, e.g. "no_tumor" vs "notumor" — this module normalizes casing/spacing
but does not invent classes that aren't present on disk).
"""

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DatasetManifest:
    """Container for a loaded dataset manifest and derived metadata."""

    df: pd.DataFrame
    class_names: list
    has_patient_ids: bool


def _normalize_class_name(name: str) -> str:
    """Normalize folder-name variants (e.g. 'no_tumor', 'No Tumor') to a single label."""
    key = name.strip().lower().replace(" ", "").replace("_", "").replace("-", "")
    mapping = {
        "notumor": "notumor",
        "glioma": "glioma",
        "gliomatumor": "glioma",
        "meningioma": "meningioma",
        "meningiomatumor": "meningioma",
        "pituitary": "pituitary",
        "pituitarytumor": "pituitary",
    }
    return mapping.get(key, name.strip().lower())


def build_manifest(raw_dir: str) -> DatasetManifest:
    """Walk the raw data directory and build a manifest DataFrame.

    Parameters
    ----------
    raw_dir : str
        Path to the folder containing split subfolders (e.g. 'Training', 'Testing'),
        each containing one subfolder per class.

    Returns
    -------
    DatasetManifest
        df has columns: filepath, class_name, split, subject_id (NaN if none found).
    """
    records = []
    valid_ext = (".jpg", ".jpeg", ".png")

    for split in sorted(os.listdir(raw_dir)):
        split_path = os.path.join(raw_dir, split)
        if not os.path.isdir(split_path):
            continue
        for class_folder in sorted(os.listdir(split_path)):
            class_path = os.path.join(split_path, class_folder)
            if not os.path.isdir(class_path):
                continue
            class_name = _normalize_class_name(class_folder)
            for fname in sorted(os.listdir(class_path)):
                if fname.lower().endswith(valid_ext):
                    records.append({
                        "filepath": os.path.join(class_path, fname),
                        "filename": fname,
                        "class_name": class_name,
                        "split": split,
                        "subject_id": np.nan,
                    })

    df = pd.DataFrame.from_records(records)
    if df.empty:
        raise FileNotFoundError(
            f"No images found under '{raw_dir}'. Check the folder structure matches "
            "Training/<class>/*.jpg and Testing/<class>/*.jpg."
        )

    has_patient_ids = check_for_patient_ids(df)
    class_names = sorted(df["class_name"].unique().tolist())

    return DatasetManifest(df=df, class_names=class_names, has_patient_ids=has_patient_ids)


def check_for_patient_ids(df: pd.DataFrame) -> bool:
    """Check whether the dataset provides any patient/subject identifier.

    The public Kaggle brain-tumor-mri-dataset ships as flat class folders with no
    accompanying metadata CSV and no subject ID encoded in filenames, so this will
    return False for that dataset. Kept as a real check (not a stub) in case a
    different data source with an ID column or ID-bearing filenames is swapped in.
    """
    if df["subject_id"].notna().any():
        return True

    # heuristic: some MRI datasets encode a subject id as a numeric prefix, e.g. "0123_5.jpg"
    sample = df["filename"].head(200)
    prefixes = sample.str.extract(r"^(\d+)[_\-]")[0]
    if prefixes.notna().sum() > 0.8 * len(sample):
        df.loc[sample.index, "subject_id"] = prefixes
        return True

    return False


def class_distribution(df: pd.DataFrame, split: str = None) -> pd.Series:
    """Return image counts per class, optionally filtered to one split."""
    data = df if split is None else df[df["split"] == split]
    return data["class_name"].value_counts().sort_index()


def load_manifest_csv(raw_dir: str, out_csv: str) -> pd.DataFrame:
    """Build the manifest and persist it to CSV for reuse across scripts/notebooks."""
    manifest = build_manifest(raw_dir)
    manifest.df.to_csv(out_csv, index=False)
    return manifest.df
