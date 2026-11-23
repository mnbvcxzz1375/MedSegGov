"""nnU-Net v2 raw dataset adapter, modality/spacing fingerprinter, and 70%/30% paradigm-aware planner."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np

from medagent.generic_dataset import (
    _assert_four_way_disjointness,
    _canonicalize_image_channels_first,
    _canonicalize_label_array,
    _parse_spacing_mm,
    _read_array_file,
    _split_multi_paths,
    load_generic_manifest,
)
from medagent.metrics import extract_patient_id

_SUPPORTED_ENDINGS: tuple[str, ...] = (
    ".nii.gz",
    ".nii",
    ".npy",
    ".npz",
    ".mha",
    ".mhd",
    ".nrrd",
    ".png",
    ".tif",
    ".tiff",
    ".jpg",
    ".jpeg",
)


def classify_backbone_paradigm(backbone: str) -> str:
    """Classify a segmentation backbone string into `cnn | vit_ssm | prompt_sam | diffusion`."""
    bb = str(backbone or "").strip().lower()
    if "diff" in bb or "medsegdiff" in bb:
        return "diffusion"
    if "prompt" in bb or "sam" in bb:
        return "prompt_sam"
    if any(
        tok in bb
        for tok in (
            "swin",
            "vit",
            "pvt",
            "unetr",
            "trans",
            "ssm",
            "dino",
            "mamba",
            "vm_unet",
            "vmunet",
            "primus",
        )
    ):
        return "vit_ssm"
    return "cnn"


def _strip_known_ending(filename: str) -> tuple[str, str]:
    low = filename.lower()
    for ext in _SUPPORTED_ENDINGS:
        if low.endswith(ext):
            return filename[: len(filename) - len(ext)], filename[len(filename) - len(ext) :]
    p = Path(filename)
    return p.stem, p.suffix


def _parse_nnunet_labels(raw_labels: dict[str, Any]) -> tuple[dict[str, str], int | None]:
    """Parse either nnU-Net v2 `{name: id}` or nnU-Net v1 `{id: name}` label definitions."""
    if not raw_labels:
        return {}, None
    keys = [str(k).strip() for k in raw_labels.keys()]
    is_v1_id_keys = all(k.lstrip("-").isdigit() for k in keys)

    id_to_name: dict[int, str] = {}
    ignore_label: int | None = None
    if is_v1_id_keys:
        for k_str, v_name in raw_labels.items():
            cid = int(k_str)
            cname = str(v_name).strip()
            if cname.lower() == "ignore":
                ignore_label = cid
            elif cid > 0:
                id_to_name[cid] = cname
    else:
        for k_name, v_id in raw_labels.items():
            cid = int(v_id)
            cname = str(k_name).strip()
            if cname.lower() == "ignore":
                ignore_label = cid
            elif cid > 0:
                id_to_name[cid] = cname

    class_names = {str(cid): id_to_name[cid] for cid in sorted(id_to_name.keys())}
    return class_names, ignore_label


def _parse_nnunet_channels(ds_json: dict[str, Any]) -> dict[str, str]:
    raw = ds_json.get("channel_names") or ds_json.get("modality") or {}
    if not isinstance(raw, dict):
        return {"0": "image"}
    parsed: list[tuple[int, str]] = []
    for k, v in raw.items():
        try:
            parsed.append((int(k), str(v).strip()))
        except (TypeError, ValueError):
            parsed.append((len(parsed), str(v).strip()))
    parsed.sort(key=lambda item: item[0])
    return {str(idx): name for idx, name in parsed} if parsed else {"0": "image"}


def _collect_image_channels_for_case(
    images_dir: Path,
    case_id: str,
    preferred_ext: str | None = None,
) -> list[Path]:
    """Find sorted channel image files `<case_id>_0000<ext>`, `<case_id>_0001<ext>` or `<case_id><ext>`."""
    ch_pat = re.compile(rf"^{re.escape(case_id)}_(\d+)$")
    matches: list[tuple[int, Path]] = []
    fallback_single: Path | None = None

    for p in sorted(images_dir.iterdir()):
        if not p.is_file():
            continue
        stem, ext = _strip_known_ending(p.name)
        if not ext:
            continue
        if preferred_ext and ext.lower() != preferred_ext.lower():
            # Still allow any supported ending if preferred_ext isn't matched elsewhere
            pass
        m = ch_pat.match(stem)
        if m:
            matches.append((int(m.group(1)), p.resolve()))
        elif stem == case_id and fallback_single is None:
            fallback_single = p.resolve()

    if matches:
        matches.sort(key=lambda item: item[0])
        return [p for _, p in matches]
    if fallback_single is not None:
        return [fallback_single]
    return []


def _scan_unlabeled_dir(
    unlabeled_dir: Path,
    excluded_cases: set[str],
    excluded_patients: set[str],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[tuple[int, Path]]] = {}
    ch_pat = re.compile(r"^(.+)_(\d{4})$")
    for p in sorted(unlabeled_dir.iterdir()):
        if not p.is_file():
            continue
        stem, ext = _strip_known_ending(p.name)
        if not ext:
            continue
        m = ch_pat.match(stem)
        if m:
            cid = m.group(1)
            ch_idx = int(m.group(2))
        else:
            cid = stem
            ch_idx = 0
        grouped.setdefault(cid, []).append((ch_idx, p.resolve()))

    records: list[dict[str, Any]] = []
    for cid in sorted(grouped.keys()):
        pid = extract_patient_id(cid)
        if cid in excluded_cases or pid in excluded_patients:
            continue
        files = [str(p) for _, p in sorted(grouped[cid], key=lambda item: item[0])]
        records.append(
            {
                "case_id": cid,
                "patient_id": pid,
                "split": "unlabeled",
                "image": files[0] if len(files) == 1 else files,
                "label": None,
                "spacing_mm": None,
            }
        )
    return records


def load_nnunet_raw_as_generic_manifest(
    dataset_dir: str | Path,
    *,
    unlabeled_dir: str | Path | None = None,
    seed: int = 1234,
    labeled_ratio: float = 1.0,
    dev_ratio: float = 0.2,
    test_ratio: float = 0.2,
) -> dict[str, Any]:
    """
    Parse a standard `nnUNet_raw/DatasetXXX_Name/` folder (`dataset.json`, `imagesTr/`, `labelsTr/`)
    into a 4-way zero-overlap `GenericVolumeDataset`-compatible manifest dict.
    """
    root = Path(dataset_dir).resolve()
    ds_json_path = root / "dataset.json"
    if not ds_json_path.is_file():
        raise FileNotFoundError(f"Missing nnU-Net dataset.json in {root}")
    ds_json = json.loads(ds_json_path.read_text(encoding="utf-8"))

    images_tr = root / "imagesTr"
    labels_tr = root / "labelsTr"
    if not images_tr.is_dir() or not labels_tr.is_dir():
        raise FileNotFoundError(f"Expected imagesTr/ and labelsTr/ directories inside {root}")

    channel_names = _parse_nnunet_channels(ds_json)
    class_names, ignore_label = _parse_nnunet_labels(ds_json.get("labels") or {})
    preferred_ext = str(ds_json.get("file_ending") or "").strip() or None

    raw_cases: list[dict[str, Any]] = []
    for lbl_path in sorted(labels_tr.iterdir()):
        if not lbl_path.is_file():
            continue
        cid, ext = _strip_known_ending(lbl_path.name)
        if not ext:
            continue
        img_paths = _collect_image_channels_for_case(images_tr, cid, preferred_ext=preferred_ext)
        if not img_paths:
            raise FileNotFoundError(
                f"No matching image file(s) in {images_tr} for label '{lbl_path.name}'"
            )
        img_strs = [str(p) for p in img_paths]
        raw_cases.append(
            {
                "case_id": cid,
                "patient_id": extract_patient_id(cid),
                "image": img_strs[0] if len(img_strs) == 1 else img_strs,
                "label": str(lbl_path.resolve()),
                "spacing_mm": None,
            }
        )

    if not raw_cases:
        raise ValueError(f"No labeled cases found in {labels_tr}")

    # Patient-grouped deterministic 4-way split
    by_patient: dict[str, list[dict[str, Any]]] = {}
    for rec in raw_cases:
        by_patient.setdefault(rec["patient_id"], []).append(rec)

    patient_ids = sorted(by_patient.keys())
    rng = np.random.RandomState(int(seed))
    perm = rng.permutation(len(patient_ids))
    shuffled_pats = [patient_ids[int(i)] for i in perm]

    n_pats = len(shuffled_pats)
    n_test = 0
    if test_ratio > 0.0 and n_pats >= 3:
        n_test = max(1, min(n_pats - 2, int(round(n_pats * float(test_ratio)))))
    n_dev = 0
    if dev_ratio > 0.0 and (n_pats - n_test) >= 2:
        n_dev = max(1, min(n_pats - n_test - 1, int(round(n_pats * float(dev_ratio)))))

    test_pats = set(shuffled_pats[:n_test])
    dev_pats = set(shuffled_pats[n_test : n_test + n_dev])
    train_pats = shuffled_pats[n_test + n_dev :]

    l_ratio = min(1.0, max(0.05, float(labeled_ratio)))
    if l_ratio < 1.0 and len(train_pats) >= 2:
        n_lab = max(1, min(len(train_pats) - 1, int(round(len(train_pats) * l_ratio))))
        lab_pats = set(train_pats[:n_lab])
        unlab_pats = set(train_pats[n_lab:])
    else:
        lab_pats = set(train_pats)
        unlab_pats = set()

    split_records: dict[str, list[dict[str, Any]]] = {
        "labeled": [],
        "unlabeled": [],
        "control_dev": [],
        "sealed_test": [],
    }
    for pid, recs in sorted(by_patient.items()):
        if pid in test_pats:
            sp = "sealed_test"
        elif pid in dev_pats:
            sp = "control_dev"
        elif pid in unlab_pats:
            sp = "unlabeled"
        else:
            sp = "labeled"
        for rec in recs:
            entry = dict(rec)
            entry["split"] = sp
            if sp == "unlabeled":
                # Strict unlabeled isolation: strip label reference completely
                entry["label"] = None
            split_records[sp].append(entry)

    if unlabeled_dir is not None:
        u_dir = Path(unlabeled_dir).resolve()
        if u_dir.is_dir():
            used_cases = {
                r["case_id"] for sp in ("labeled", "control_dev", "sealed_test", "unlabeled") for r in split_records[sp]
            }
            used_pats = {
                r["patient_id"] for sp in ("labeled", "control_dev", "sealed_test", "unlabeled") for r in split_records[sp]
            }
            split_records["unlabeled"].extend(_scan_unlabeled_dir(u_dir, used_cases, used_pats))

    _assert_four_way_disjointness(split_records)

    # Probe spatial_dims & in_channels from first labeled case ONLY (never sealed_test)
    probe_rec = split_records["labeled"][0] if split_records["labeled"] else split_records["control_dev"][0]
    probe_imgs = probe_rec["image"] if isinstance(probe_rec["image"], list) else [probe_rec["image"]]
    probe_lbl_arr, _, _ = _read_array_file(Path(probe_rec["label"]), is_label=True, mmap_npy=True)
    spatial_dims_hint = 2 if probe_lbl_arr.ndim == 2 else 3
    if len(probe_imgs) == 1:
        raw_img, _, is_2d = _read_array_file(Path(probe_imgs[0]), is_label=False, mmap_npy=True)
        canon_img, s_dims = _canonicalize_image_channels_first(
            raw_img, is_2d_file=is_2d, spatial_dims_hint=spatial_dims_hint
        )
        in_channels = int(canon_img.shape[0]) if canon_img.ndim == s_dims + 1 else 1
    else:
        s_dims = spatial_dims_hint
        in_channels = len(probe_imgs)

    canonical = json.dumps(
        {
            sp: sorted((r["case_id"], r["patient_id"]) for r in split_records[sp])
            for sp in ("labeled", "unlabeled", "control_dev", "sealed_test")
        },
        sort_keys=True,
    )
    split_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    dataset_name = str(ds_json.get("name") or root.name)
    return {
        "dataset_name": dataset_name,
        "dataset_dir": str(root),
        "channel_names": channel_names,
        "class_names": class_names,
        "ignore_label": ignore_label,
        "in_channels": int(in_channels),
        "spatial_dims": int(s_dims),
        "normalization": "auto",
        "labeled": split_records["labeled"],
        "unlabeled": split_records["unlabeled"],
        "control_dev": split_records["control_dev"],
        "sealed_test": split_records["sealed_test"],
        "labeled_cases": [r["case_id"] for r in split_records["labeled"]],
        "unlabeled_cases": [r["case_id"] for r in split_records["unlabeled"]],
        "control_dev_cases": [r["case_id"] for r in split_records["control_dev"]],
        "sealed_test_cases": [r["case_id"] for r in split_records["sealed_test"]],
        "labeled_patients": sorted({r["patient_id"] for r in split_records["labeled"]}),
        "unlabeled_patients": sorted({r["patient_id"] for r in split_records["unlabeled"]}),
        "control_dev_patients": sorted({r["patient_id"] for r in split_records["control_dev"]}),
        "sealed_test_patients": sorted({r["patient_id"] for r in split_records["sealed_test"]}),
        "split_sha256": split_sha256,
    }


def _load_record_image_and_label(
    rec: dict[str, Any],
    *,
    spatial_dims_hint: int | None = None,
    expected_in_channels: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None, tuple[float, ...], int]:
    raw_img = rec["image"]
    paths = [Path(p) for p in raw_img] if isinstance(raw_img, (list, tuple)) else [Path(p) for p in _split_multi_paths(raw_img)]
    rec_sp = _parse_spacing_mm(rec.get("spacing_mm"))

    lbl_arr: np.ndarray | None = None
    lbl_path_raw = rec.get("label")
    hint_dims = spatial_dims_hint
    if lbl_path_raw:
        raw_lbl, _, _ = _read_array_file(Path(lbl_path_raw), is_label=True, mmap_npy=False)
        if hint_dims is None and raw_lbl.ndim == 2:
            hint_dims = 2
    else:
        raw_lbl = None

    if len(paths) == 1:
        raw, hdr_sp, is_2d = _read_array_file(paths[0], is_label=False, mmap_npy=False)
        canon, s_dims = _canonicalize_image_channels_first(
            raw,
            is_2d_file=is_2d,
            spatial_dims_hint=hint_dims,
            expected_in_channels=expected_in_channels,
        )
    else:
        chans: list[np.ndarray] = []
        hdr_sp = None
        det_dims = hint_dims
        for p in paths:
            raw, sp_i, is_2d = _read_array_file(p, is_label=False, mmap_npy=False)
            if hdr_sp is None and sp_i is not None:
                hdr_sp = sp_i
            c_arr, s_d = _canonicalize_image_channels_first(
                raw,
                is_2d_file=is_2d,
                spatial_dims_hint=det_dims,
                expected_in_channels=1 if raw.ndim in (2, 3) else None,
            )
            if det_dims is None:
                det_dims = s_d
            if c_arr.ndim == s_d + 1:
                for ci in range(c_arr.shape[0]):
                    chans.append(np.asarray(c_arr[ci], dtype=np.float32))
            else:
                chans.append(np.asarray(c_arr, dtype=np.float32))
        canon = np.stack(chans, axis=0)
        s_dims = int(det_dims or 3)

    if raw_lbl is not None:
        lbl_arr = _canonicalize_label_array(raw_lbl, s_dims)

    if rec_sp is not None and len(rec_sp) >= s_dims:
        spacing = tuple(float(v) for v in rec_sp[:s_dims])
    elif hdr_sp is not None and len(hdr_sp) >= s_dims:
        spacing = tuple(float(v) for v in hdr_sp[:s_dims])
    else:
        spacing = (1.0,) * s_dims

    return np.asarray(canon, dtype=np.float32), lbl_arr, spacing, int(s_dims)


def scan_dataset_fingerprint(
    source: str | Path | dict[str, Any],
    *,
    sample_limit: int | None = None,
) -> dict[str, Any]:
    """
    Compute nnU-Net v2 static dataset fingerprint from an `nnUNet_raw` directory,
    a `GenericVolumeDataset` manifest path, or an already-loaded manifest dict.
    NEVER inspects `sealed_test` cases (uses `labeled` only, falling back to `control_dev`
    only when `labeled` is empty).
    """
    if isinstance(source, dict):
        manifest = dict(source)
    else:
        p = Path(source)
        if p.is_dir():
            manifest = load_nnunet_raw_as_generic_manifest(p)
        else:
            manifest = load_generic_manifest(p, verify_files=True)

    # Strict zero-leakage cohort selection: NEVER read sealed_test!
    cohort = list(manifest.get("labeled") or [])
    cohort_source = "labeled"
    if not cohort:
        cohort = list(manifest.get("control_dev") or [])
        cohort_source = "control_dev"
    if not cohort:
        raise ValueError("Cannot scan dataset fingerprint: both 'labeled' and 'control_dev' splits are empty")

    if sample_limit is not None and int(sample_limit) > 0 and len(cohort) > int(sample_limit):
        idxs = np.linspace(0, len(cohort) - 1, num=int(sample_limit), dtype=int)
        cohort = [cohort[int(i)] for i in idxs]

    sp_dims_hint = manifest.get("spatial_dims")

    shapes: list[tuple[int, ...]] = []
    spacings: list[tuple[float, ...]] = []
    fg_samples: list[np.ndarray] = []
    global_mins: list[float] = []
    global_maxs: list[float] = []
    class_voxel_counts: dict[int, int] = {}
    total_voxels = 0
    total_fg_voxels = 0
    detected_spatial_dims: int | None = int(sp_dims_hint) if sp_dims_hint is not None else None
    detected_in_channels: int | None = None

    for rec in cohort:
        img, lbl, sp, s_dims = _load_record_image_and_label(
            rec,
            spatial_dims_hint=detected_spatial_dims,
            expected_in_channels=detected_in_channels,
        )
        if detected_spatial_dims is None:
            detected_spatial_dims = s_dims
        c_count = int(img.shape[0]) if img.ndim == s_dims + 1 else 1
        if detected_in_channels is None:
            detected_in_channels = c_count
        spatial_shape = tuple(int(v) for v in (img.shape[1:] if img.ndim == s_dims + 1 else img.shape))
        shapes.append(spatial_shape)
        spacings.append(sp)

        global_mins.append(float(np.min(img)))
        global_maxs.append(float(np.max(img)))

        if lbl is not None:
            n_vox = int(lbl.size)
            total_voxels += n_vox
            fg_mask = lbl > 0
            fg_cnt = int(np.count_nonzero(fg_mask))
            total_fg_voxels += fg_cnt
            lbl_flat = lbl.reshape(-1)
            uniq, cnts = np.unique(lbl_flat, return_counts=True)
            for u_val, c_val in zip(uniq, cnts):
                cid = int(u_val)
                if cid > 0:
                    class_voxel_counts[cid] = class_voxel_counts.get(cid, 0) + int(c_val)

            if img.ndim == s_dims + 1:
                vals = img[:, fg_mask].reshape(-1) if fg_cnt > 0 else img.reshape(-1)
            else:
                vals = img[fg_mask] if fg_cnt > 0 else img.reshape(-1)
        else:
            total_voxels += int(np.prod(spatial_shape))
            vals = img.reshape(-1)

        if vals.size > 16384:
            step = max(1, vals.size // 16384)
            vals = vals[::step]
        if vals.size > 0:
            fg_samples.append(np.asarray(vals, dtype=np.float32))

    spatial_dims = int(detected_spatial_dims or 3)
    in_channels = int(detected_in_channels or 1)

    shape_arr = np.asarray(shapes, dtype=np.float64)
    sp_arr = np.asarray(spacings, dtype=np.float64)
    median_shape = [int(round(float(np.median(shape_arr[:, ax])))) for ax in range(spatial_dims)]
    median_spacing = [round(float(np.median(sp_arr[:, ax])), 4) for ax in range(spatial_dims)]

    min_sp = max(1e-6, min(median_spacing))
    max_sp = max(median_spacing)
    anisotropy_ratio = round(float(max_sp / min_sp), 4)
    anisotropic_axis: int | None = (
        int(np.argmax(median_spacing)) if anisotropy_ratio >= 3.0 else None
    )

    all_vals = np.concatenate(fg_samples) if fg_samples else np.array([0.0], dtype=np.float32)
    g_min = min(global_mins) if global_mins else float(np.min(all_vals))
    g_max = max(global_maxs) if global_maxs else float(np.max(all_vals))
    p005, p05, med, p95, p995 = [
        float(v) for v in np.percentile(all_vals, [0.5, 5.0, 50.0, 95.0, 99.5])
    ]
    intensity_quantiles = {
        "min": round(g_min, 4),
        "p005": round(p005, 4),
        "p05": round(p05, 4),
        "median": round(med, 4),
        "mean": round(float(np.mean(all_vals)), 4),
        "std": round(float(np.std(all_vals)), 4),
        "p95": round(p95, 4),
        "p995": round(p995, 4),
        "max": round(g_max, 4),
    }

    # Resolve class_names and per-class voxel fractions
    raw_cls_names = manifest.get("class_names") or {}
    if raw_cls_names:
        class_names = {str(int(k)): str(v) for k, v in sorted(raw_cls_names.items(), key=lambda kv: int(kv[0]))}
    else:
        class_names = {str(cid): f"Class_{cid}" for cid in sorted(class_voxel_counts.keys())}

    per_class_voxel_fractions: dict[str, float] = {}
    denom_vox = float(max(1, total_voxels))
    for cid_str, cname in class_names.items():
        cnt = class_voxel_counts.get(int(cid_str), 0)
        per_class_voxel_fractions[cname] = round(float(cnt) / denom_vox, 8)

    sorted_by_size = sorted(
        per_class_voxel_fractions.items(),
        key=lambda kv: (kv[1], kv[0]),
    )
    k_small = max(1, len(sorted_by_size) // 2) if len(sorted_by_size) > 1 else len(sorted_by_size)
    smallest_class_names = [name for name, _ in sorted_by_size[:k_small]]

    # Modality & suggested normalization heuristic (nnU-Net v2 style)
    ch_names_map = manifest.get("channel_names") or {}
    ch_text = " ".join(str(v).lower() for v in ch_names_map.values())
    ds_name = str(manifest.get("dataset_name") or "").lower()
    if "ct" in ch_text.split() or ch_text.strip() == "ct" or g_min < -200.0 or p005 < -200.0:
        modality_rule = "CT"
        suggested_norm = "ct_soft_tissue"
    elif spatial_dims == 2 and in_channels == 3 and g_min >= 0.0 and g_max <= 255.0:
        modality_rule = "RGB_2D"
        suggested_norm = "minmax"
    elif any(tok in ch_text for tok in ("mri", "flair", "t1", "t2", "adc", "dwi")) or "acdc" in ds_name:
        modality_rule = "MRI"
        suggested_norm = "zscore"
    elif spatial_dims == 3:
        modality_rule = "MRI" if g_min >= -50.0 and g_max > 10.0 else "GENERIC"
        suggested_norm = "zscore"
    else:
        modality_rule = "GENERIC"
        suggested_norm = "minmax" if (g_min >= 0.0 and g_max <= 255.0 and g_max > 1.5) else "zscore"

    return {
        "dataset_name": str(manifest.get("dataset_name", "dataset")),
        "source_cohort": cohort_source,
        "cases_scanned": len(cohort),
        "spatial_dims": spatial_dims,
        "in_channels": in_channels,
        "num_classes": 1 + len(class_names),
        "num_foreground_classes": len(class_names),
        "class_names": class_names,
        "median_shape": median_shape,
        "median_spacing_mm": median_spacing,
        "anisotropy_ratio": anisotropy_ratio,
        "anisotropic_axis": anisotropic_axis,
        "modality_rule": modality_rule,
        "normalization": suggested_norm,
        "foreground_voxel_fraction": round(float(total_fg_voxels) / denom_vox, 6),
        "per_class_voxel_fractions": per_class_voxel_fractions,
        "smallest_class_names": smallest_class_names,
        "intensity_quantiles": intensity_quantiles,
    }


def _align_patch_dim(val: int, alignment: int, max_cap: int, min_floor: int) -> int:
    clamped = max(min_floor, min(max_cap, int(val)))
    aligned = int(round(clamped / float(alignment))) * alignment
    if aligned < min_floor:
        aligned = min_floor
    if aligned > max_cap:
        aligned = (max_cap // alignment) * alignment or min_floor
    return max(alignment, aligned)


def generate_paradigm_aware_plan(
    fingerprint: dict[str, Any],
    backbone: str = "segresnet",
    *,
    gpu_vram_gb: float = 16.0,
) -> dict[str, Any]:
    """
    Generate an nnU-Net v2 70% universal base plan + 30% paradigm-aware overrides
    tailored to `backbone` and `gpu_vram_gb`.
    """
    bb = str(backbone or "segresnet").strip()
    paradigm = classify_backbone_paradigm(bb)
    spatial_dims = int(fingerprint.get("spatial_dims", 3))
    in_channels = int(fingerprint.get("in_channels", 1))
    num_classes = int(fingerprint.get("num_classes", 2))
    class_names = dict(fingerprint.get("class_names") or {})
    med_shape = [int(v) for v in (fingerprint.get("median_shape") or ([64, 64, 64] if spatial_dims == 3 else [128, 128]))]
    med_spacing = [float(v) for v in (fingerprint.get("median_spacing_mm") or ([1.0] * spatial_dims))]
    aniso_ratio = float(fingerprint.get("anisotropy_ratio", 1.0))
    aniso_axis = fingerprint.get("anisotropic_axis")
    vram = max(2.0, float(gpu_vram_gb))

    # --- 70% Universal nnU-Net v2 Base Plan ---
    is_anisotropic = aniso_ratio >= 3.0 and aniso_axis is not None
    if is_anisotropic:
        inplane_vals = [sp for idx, sp in enumerate(med_spacing) if idx != int(aniso_axis)]
        inplane_target = float(np.median(inplane_vals)) if inplane_vals else med_spacing[0]
        target_spacing = [
            med_spacing[idx] if idx == int(aniso_axis) else round(inplane_target, 4)
            for idx in range(spatial_dims)
        ]
    else:
        target_spacing = [round(float(v), 4) for v in med_spacing]

    univ_norm = str(fingerprint.get("normalization", "zscore"))

    # VRAM budget caps
    if spatial_dims == 2:
        if vram <= 6.0:
            max_caps = [192, 192]
            base_bs = 4
        elif vram <= 12.0:
            max_caps = [256, 256]
            base_bs = 8
        else:
            max_caps = [384, 384]
            base_bs = 12
    else:
        if vram <= 6.0:
            max_caps = [64, 64, 48]
            base_bs = 1
        elif vram <= 12.0:
            max_caps = [96, 96, 64]
            base_bs = 2
        elif vram <= 24.0:
            max_caps = [128, 128, 64]
            base_bs = 2
        else:
            max_caps = [128, 128, 96]
            base_bs = 3

    # --- 30% Paradigm-Aware Overrides ---
    if paradigm == "vit_ssm":
        alignment = 32
        min_dim = 32
        optimizer = "adamw"
        base_lr = 3e-4
        augmentation_profile = "strong_spatial"
        deep_supervision = False
        enable_mirror_tta = True
        allow_elastic_warp = True
        trainable_scope = "all"
        override_norm = univ_norm
        intensity_range: list[float] | None = None
        patch_caps = max_caps
        batch_size = base_bs
    elif paradigm == "prompt_sam":
        alignment = 16
        min_dim = 16
        optimizer = "adamw"
        base_lr = 3e-4
        augmentation_profile = "strong_contrast"
        deep_supervision = False
        enable_mirror_tta = True
        allow_elastic_warp = False
        trainable_scope = "adapter_and_decoder"
        override_norm = "minmax"
        intensity_range = [0.0, 1.0]
        patch_caps = max_caps
        batch_size = base_bs
    elif paradigm == "diffusion":
        alignment = 16
        min_dim = 16
        optimizer = "adamw"
        base_lr = 2e-4
        augmentation_profile = "default"
        deep_supervision = False
        enable_mirror_tta = False
        allow_elastic_warp = False
        trainable_scope = "all"
        override_norm = "minmax"
        intensity_range = [-1.0, 1.0]
        # Diffusion UNet holds noisy target + context skips: keep patch & batch VRAM-safe
        patch_caps = [max(alignment, (cap // 2 // alignment) * alignment or alignment) for cap in max_caps]
        batch_size = max(1, base_bs // 2)
    else:
        # CNN family (segresnet, nnunet_resenc, umamba_3d, att_unet_r34)
        alignment = 16
        min_dim = 16
        optimizer = "adamw"
        base_lr = 1e-3 if vram >= 12.0 else 5e-4
        augmentation_profile = "strong_spatial"
        deep_supervision = True
        enable_mirror_tta = True
        allow_elastic_warp = True
        trainable_scope = "all"
        override_norm = univ_norm
        intensity_range = None
        patch_caps = max_caps
        batch_size = base_bs

    patch_size = [
        _align_patch_dim(med_shape[ax], alignment=alignment, max_cap=patch_caps[ax], min_floor=min_dim)
        for ax in range(spatial_dims)
    ]

    universal_plan = {
        "target_spacing_mm": target_spacing,
        "normalization": univ_norm,
        "anisotropic_handling": {
            "is_anisotropic": bool(is_anisotropic),
            "anisotropy_ratio": aniso_ratio,
            "anisotropic_axis": aniso_axis,
        },
        "vram_budget_gb": vram,
        "median_shape": med_shape,
    }
    paradigm_overrides = {
        "paradigm": paradigm,
        "patch_alignment": alignment,
        "normalization_override": override_norm if override_norm != univ_norm else None,
        "intensity_target_range": intensity_range,
        "deep_supervision": deep_supervision,
        "enable_mirror_tta": enable_mirror_tta,
        "allow_elastic_warp": allow_elastic_warp,
        "trainable_scope": trainable_scope,
        "optimizer": optimizer,
        "augmentation_profile": augmentation_profile,
    }

    return {
        "dataset_name": str(fingerprint.get("dataset_name", "dataset")),
        "backbone": bb,
        "paradigm": paradigm,
        "spatial_dims": spatial_dims,
        "in_channels": in_channels,
        "num_classes": num_classes,
        "class_names": class_names,
        "patch_size": patch_size,
        "patch_alignment": alignment,
        "batch_size": int(batch_size),
        "base_lr": float(base_lr),
        "optimizer": optimizer,
        "normalization": override_norm,
        "intensity_target_range": intensity_range,
        "target_spacing_mm": target_spacing,
        "anisotropy_ratio": aniso_ratio,
        "anisotropic_axis": aniso_axis,
        "deep_supervision": deep_supervision,
        "enable_mirror_tta": enable_mirror_tta,
        "allow_elastic_warp": allow_elastic_warp,
        "trainable_scope": trainable_scope,
        "augmentation_profile": augmentation_profile,
        "gpu_vram_gb": vram,
        "universal_plan": universal_plan,
        "paradigm_overrides": paradigm_overrides,
    }


def plan_to_medagent_config(
    plan: dict[str, Any],
    manifest_path: str | Path,
    *,
    max_steps: int = 1000,
    protocol_id: str | None = None,
    seed: int = 1234,
) -> dict[str, Any]:
    """Convert a generated plan + manifest path into a ready-to-run MedAgent config dict."""
    steps = max(4, int(max_steps))
    warmup = max(1, min(steps // 3, steps - 2)) if steps >= 4 else 1
    rem = max(1, steps - warmup)
    ref_res = max(1, min(rem // 3, steps // 4)) if rem >= 3 else 0
    interval = max(1, min(max(1, rem // 3), max(1, steps // 4)))

    cls_names = {str(k): str(v) for k, v in (plan.get("class_names") or {}).items()}
    if not cls_names:
        cls_names = {str(i): f"Class_{i}" for i in range(1, int(plan.get("num_classes", 2)))}
    prot_classes = list(cls_names.values())

    return {
        "evaluation_protocol": {
            "protocol_id": protocol_id or f"{plan.get('dataset_name', 'dataset')}_v41",
            "dataset_name": str(plan.get("dataset_name", "dataset")),
            "class_names": cls_names,
            "empty_gt_rules": {"both_empty": "ignore_in_macro_with_record"},
        },
        "stage_and_budget_policy": {
            "check_interval_steps": interval,
            "warmup_steps": warmup,
            "max_optimizer_steps": steps,
            "refinement_reserved_steps": ref_res,
            "k_min_coverage_steps": interval,
            "k_min_response_steps": interval,
            "k_max_steps": max(interval * 2, interval + 1),
            "protected_classes": prot_classes[:1],
            "protection_epsilon_dice": {c: 0.25 for c in prot_classes[:1]},
            "best_selection_min_delta": 0.0,
            "enable_trust_region": True,
        },
        "data_split": {
            "manifest_path": str(manifest_path),
            "normalization": str(plan.get("normalization", "zscore")),
            "spatial_dims": int(plan.get("spatial_dims", 3)),
            "spacing_mm": list(plan.get("target_spacing_mm", [1.0, 1.0, 1.0])),
            "seed": int(seed),
        },
        "training": {
            "backbone": str(plan.get("backbone", "segresnet")),
            "in_channels": int(plan.get("in_channels", 1)),
            "patch_size": list(plan.get("patch_size", [32, 32, 32])),
            "batch_size": int(plan.get("batch_size", 2)),
            "base_lr": float(plan.get("base_lr", 3e-4)),
            "sw_batch_size": 4,
            "sw_overlap": 0.25,
            "deep_supervision": bool(plan.get("deep_supervision", False)),
            "enable_mirror_tta": bool(plan.get("enable_mirror_tta", False)),
        },
    }
