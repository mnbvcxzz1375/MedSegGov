"""Dataset027_ACDC download, conversion, and strict patient-level 3-way split preparation."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np

CREATIS_ACDC_FOLDER_ID = "637218e573e9f0047faa00fc"
CREATIS_ACDC_DOWNLOAD_URL = (
    f"https://humanheart-project.creatis.insa-lyon.fr/database/api/v1/folder/"
    f"{CREATIS_ACDC_FOLDER_ID}/download"
)

ACDC_LABELS = {
    "background": 0,
    "RV": 1,
    "MLV": 2,
    "LVC": 3,
}


def download_acdc_zip(dest_zip: str | Path, timeout_seconds: float = 300.0) -> Path:
    """Download the official ACDC zip archive from CREATIS Girder portal."""
    dest = Path(dest_zip)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as client:
        with client.stream("GET", CREATIS_ACDC_DOWNLOAD_URL) as resp:
            resp.raise_for_status()
            with dest.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    fh.write(chunk)
    return dest


def extract_acdc_zip(zip_path: str | Path, extract_root: str | Path) -> Path:
    """Extract downloaded CREATIS ACDC archive and locate the folder containing training/testing."""
    root = Path(extract_root)
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(root)

    for candidate in [root, root / "database", root / "database" / "database"]:
        if (candidate / "training").is_dir() and (candidate / "testing").is_dir():
            return candidate
    # Fallback search
    for tr_dir in root.rglob("training"):
        parent = tr_dir.parent
        if (parent / "testing").is_dir():
            return parent
    raise FileNotFoundError(f"Could not find 'training' and 'testing' under {root}")


def create_patient_level_splits(
    train_case_ids: list[str],
    test_case_ids: list[str],
    seed: int = 1234,
    fold: int = 0,
) -> dict[str, Any]:
    """
    Create official 5-fold patient-level nnU-Net splits (80 train / 20 control_dev)
    plus an isolated 50-patient sealed_test list.
    """
    train_patients = sorted({cid.split("_", 1)[0] for cid in train_case_ids})
    test_patients = sorted({cid.split("_", 1)[0] for cid in test_case_ids})

    rng = np.random.RandomState(seed)
    shuffled = np.array(train_patients, dtype=object)
    rng.shuffle(shuffled)

    five_folds: list[dict[str, list[str]]] = []
    for f_idx in range(5):
        val_pats = set(shuffled[f_idx::5].tolist())
        tr_pats = [p for p in shuffled.tolist() if p not in val_pats]
        tr_cases = sorted([c for c in train_case_ids if c.split("_", 1)[0] in tr_pats])
        val_cases = sorted([c for c in train_case_ids if c.split("_", 1)[0] in val_pats])
        five_folds.append({"train": tr_cases, "val": val_cases})

    selected = five_folds[fold]
    manifest = {
        "seed": seed,
        "fold": fold,
        "train_patients": sorted({c.split("_", 1)[0] for c in selected["train"]}),
        "control_dev_patients": sorted({c.split("_", 1)[0] for c in selected["val"]}),
        "sealed_test_patients": test_patients,
        "train_cases": selected["train"],
        "control_dev_cases": selected["val"],
        "sealed_test_cases": sorted(test_case_ids),
        "five_folds": five_folds,
    }
    assert_patient_disjointness(manifest)
    canonical = json.dumps(
        {
            "train_cases": manifest["train_cases"],
            "control_dev_cases": manifest["control_dev_cases"],
            "sealed_test_cases": manifest["sealed_test_cases"],
        },
        sort_keys=True,
    )
    manifest["split_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return manifest


def subset_control_dev_manifest(
    split_manifest: dict[str, Any],
    n_dev_patients: int = 4,
    dev_seed: int = 1234,
) -> dict[str, Any]:
    """
    Deterministically select `n_dev_patients` from `control_dev_patients` (e.g. Tiny-Dev-4 -> 8 cases)
    while asserting zero overlap with train_patients and sealed_test_patients.
    """
    assert_patient_disjointness(split_manifest)
    dev_patients = sorted(split_manifest["control_dev_patients"])
    if n_dev_patients < 1 or n_dev_patients > len(dev_patients):
        raise ValueError(
            f"n_dev_patients={n_dev_patients} must be in [1, {len(dev_patients)}]"
        )

    rng = np.random.RandomState(int(dev_seed))
    perm = rng.permutation(len(dev_patients))
    selected_patients = sorted(dev_patients[int(i)] for i in perm[: int(n_dev_patients)])
    selected_set = set(selected_patients)
    selected_cases = sorted(
        c for c in split_manifest["control_dev_cases"] if c.split("_", 1)[0] in selected_set
    )

    sub = dict(split_manifest)
    sub["parent_split_sha256"] = split_manifest.get("split_sha256", "")
    sub["n_dev_patients"] = int(n_dev_patients)
    sub["dev_seed"] = int(dev_seed)
    sub["control_dev_patients"] = selected_patients
    sub["control_dev_cases"] = selected_cases
    assert_patient_disjointness(sub)

    tr_set = set(sub["train_patients"])
    ts_set = set(sub["sealed_test_patients"])
    if (selected_set & tr_set) or (selected_set & ts_set):
        raise ValueError("Tiny-dev patient subset leaked into train or sealed_test")

    canonical = json.dumps(
        {
            "train_cases": sub["train_cases"],
            "control_dev_cases": sub["control_dev_cases"],
            "sealed_test_cases": sub["sealed_test_cases"],
            "n_dev_patients": int(n_dev_patients),
            "dev_seed": int(dev_seed),
        },
        sort_keys=True,
    )
    sub["split_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return sub


def assert_patient_disjointness(manifest: dict[str, Any]) -> None:
    """Verify zero patient overlap across train, control_dev, and sealed_test."""
    tr = set(manifest["train_patients"])
    dev = set(manifest["control_dev_patients"])
    ts = set(manifest["sealed_test_patients"])
    if (tr & dev) or (tr & ts) or (dev & ts):
        raise ValueError(
            f"Patient leakage detected! tr&dev={tr & dev}, tr&ts={tr & ts}, dev&ts={dev & ts}"
        )


def create_semi_supervised_partition(
    split_manifest: dict[str, Any],
    label_fraction: float = 0.05,
    ssl_seed: int = 1234,
) -> dict[str, Any]:
    """
    Partition train_patients deterministically into labeled_patients and unlabeled_patients
    while guaranteeing zero patient/case overlap across labeled, unlabeled, control_dev, and sealed_test.
    """
    if not (0.0 < label_fraction <= 1.0):
        raise ValueError(f"label_fraction must be in (0.0, 1.0], got {label_fraction}")

    assert_patient_disjointness(split_manifest)
    train_patients = sorted(split_manifest["train_patients"])
    train_cases = sorted(split_manifest["train_cases"])
    dev_patients = sorted(split_manifest["control_dev_patients"])
    sealed_patients = sorted(split_manifest["sealed_test_patients"])

    n_labeled = max(1, int(round(len(train_patients) * float(label_fraction))))
    if label_fraction < 1.0 and n_labeled >= len(train_patients):
        n_labeled = max(1, len(train_patients) - 1)

    rng = np.random.RandomState(ssl_seed)
    perm = rng.permutation(len(train_patients))
    labeled_patients = sorted(train_patients[int(i)] for i in perm[:n_labeled])
    labeled_set = set(labeled_patients)
    unlabeled_patients = sorted(p for p in train_patients if p not in labeled_set)
    unlabeled_set = set(unlabeled_patients)

    labeled_cases = sorted(c for c in train_cases if c.split("_", 1)[0] in labeled_set)
    unlabeled_cases = sorted(c for c in train_cases if c.split("_", 1)[0] in unlabeled_set)

    # Strict 4-way patient & case disjointness checks
    dev_set = set(dev_patients)
    sealed_set = set(sealed_patients)
    pairs = [
        ("labeled", labeled_set, "unlabeled", unlabeled_set),
        ("labeled", labeled_set, "control_dev", dev_set),
        ("labeled", labeled_set, "sealed_test", sealed_set),
        ("unlabeled", unlabeled_set, "control_dev", dev_set),
        ("unlabeled", unlabeled_set, "sealed_test", sealed_set),
        ("control_dev", dev_set, "sealed_test", sealed_set),
    ]
    for name_a, set_a, name_b, set_b in pairs:
        overlap = set_a & set_b
        if overlap:
            raise ValueError(f"SSL patient leakage between {name_a} and {name_b}: {sorted(overlap)}")

    dev_cases_set = set(split_manifest["control_dev_cases"])
    sealed_cases_set = set(split_manifest["sealed_test_cases"])
    lc_set, uc_set = set(labeled_cases), set(unlabeled_cases)
    if (lc_set & uc_set) or (lc_set & dev_cases_set) or (lc_set & sealed_cases_set) or (uc_set & dev_cases_set) or (uc_set & sealed_cases_set):
        raise ValueError("SSL case-level overlap detected across splits")

    canonical = json.dumps(
        {
            "parent_split_sha256": split_manifest.get("split_sha256", ""),
            "label_fraction": float(label_fraction),
            "ssl_seed": int(ssl_seed),
            "labeled_patients": labeled_patients,
            "unlabeled_patients": unlabeled_patients,
            "labeled_cases": labeled_cases,
            "unlabeled_cases": unlabeled_cases,
        },
        sort_keys=True,
    )
    ssl_split_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {
        "parent_split_sha256": split_manifest.get("split_sha256", ""),
        "label_fraction": float(label_fraction),
        "ssl_seed": int(ssl_seed),
        "labeled_patients": labeled_patients,
        "unlabeled_patients": unlabeled_patients,
        "control_dev_patients": dev_patients,
        "sealed_test_patients": sealed_patients,
        "labeled_cases": labeled_cases,
        "unlabeled_cases": unlabeled_cases,
        "ssl_split_sha256": ssl_split_sha256,
    }


def convert_acdc_to_nnunet(
    src_data_folder: str | Path,
    nnunet_raw_dir: str | Path,
    nnunet_preprocessed_dir: str | Path,
    dataset_id: int = 27,
    seed: int = 1234,
    fold: int = 0,
) -> dict[str, Any]:
    """
    Convert raw ACDC training/testing folders into Dataset027_ACDC, preserving sealed labelsTs.
    Matches MIC-DKFZ/nnUNet Dataset027_ACDC.py channel/label definitions.
    """
    src = Path(src_data_folder)
    dataset_name = f"Dataset{dataset_id:03d}_ACDC"
    out_raw = Path(nnunet_raw_dir) / dataset_name
    images_tr = out_raw / "imagesTr"
    labels_tr = out_raw / "labelsTr"
    images_ts = out_raw / "imagesTs"
    labels_ts_sealed = out_raw / "labelsTs_sealed"
    for d in (images_tr, labels_tr, images_ts, labels_ts_sealed):
        d.mkdir(parents=True, exist_ok=True)

    train_case_ids: list[str] = []
    for patient_dir in sorted(p for p in (src / "training").iterdir() if p.is_dir()):
        for f in sorted(patient_dir.iterdir()):
            if f.name.endswith(".nii.gz") and "_4d" not in f.name:
                if "_gt" in f.name:
                    shutil.copy2(f, labels_tr / f.name.replace("_gt", ""))
                else:
                    case_id = f.name[: -len(".nii.gz")]
                    shutil.copy2(f, images_tr / f"{case_id}_0000.nii.gz")
                    train_case_ids.append(case_id)

    test_case_ids: list[str] = []
    for patient_dir in sorted(p for p in (src / "testing").iterdir() if p.is_dir()):
        for f in sorted(patient_dir.iterdir()):
            if f.name.endswith(".nii.gz") and "_4d" not in f.name:
                if "_gt" in f.name:
                    shutil.copy2(f, labels_ts_sealed / f.name.replace("_gt", ""))
                else:
                    case_id = f.name[: -len(".nii.gz")]
                    shutil.copy2(f, images_ts / f"{case_id}_0000.nii.gz")
                    test_case_ids.append(case_id)

    dataset_json = {
        "channel_names": {"0": "cineMRI"},
        "labels": ACDC_LABELS,
        "numTraining": len(train_case_ids),
        "file_ending": ".nii.gz",
    }
    (out_raw / "dataset.json").write_text(
        json.dumps(dataset_json, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest = create_patient_level_splits(
        train_case_ids=train_case_ids,
        test_case_ids=test_case_ids,
        seed=seed,
        fold=fold,
    )
    out_pre = Path(nnunet_preprocessed_dir) / dataset_name
    out_pre.mkdir(parents=True, exist_ok=True)
    (out_pre / "splits_final.json").write_text(
        json.dumps(manifest["five_folds"], indent=2) + "\n",
        encoding="utf-8",
    )
    (out_pre / "medagent_split_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest
