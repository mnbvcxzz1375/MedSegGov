"""Public 2D medical segmentation benchmarks (Kvasir-SEG & ISIC-2016) with strict unlabeled isolation."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import shutil
from typing import Any, Sequence
import zipfile

import httpx
import numpy as np
from PIL import Image

from medagent.generic_dataset import _assert_four_way_disjointness
from medagent.metrics import extract_patient_id

KVASIR_SEG_URLS: tuple[str, ...] = (
    "https://datasets.simula.no/downloads/kvasir-seg.zip",
    "https://datasets.simula.no/kvasir-seg/kvasir-seg.zip",
)

ISIC_2016_PART_URLS: dict[str, tuple[str, ...]] = {
    "train_data": (
        "https://isic-challenge-data.s3.amazonaws.com/2016/ISBI2016_ISIC_Part1_Training_Data.zip",
    ),
    "train_gt": (
        "https://isic-challenge-data.s3.amazonaws.com/2016/ISBI2016_ISIC_Part1_Training_GroundTruth.zip",
    ),
    "test_data": (
        "https://isic-challenge-data.s3.amazonaws.com/2016/ISBI2016_ISIC_Part1_Test_Data.zip",
    ),
    "test_gt": (
        "https://isic-challenge-data.s3.amazonaws.com/2016/ISBI2016_ISIC_Part1_Test_GroundTruth.zip",
    ),
}

_IMAGE_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".npy")


def _is_valid_image_file(path: Path) -> bool:
    if not path.is_file():
        return False
    if path.name.startswith(".") or "__MACOSX" in path.parts:
        return False
    return path.suffix.lower() in _IMAGE_EXTS


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.filename.startswith("__MACOSX"):
                continue
            target = (dest_resolved / member.filename).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise RuntimeError(f"Unsafe zip member path detected: {member.filename}")
            zf.extract(member, dest_resolved)


def _download_with_mirrors(
    urls: Sequence[str],
    dest_zip: Path,
    *,
    timeout_seconds: float = 300.0,
) -> Path:
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = dest_zip.with_name(f".tmp_{dest_zip.name}")
    errors: list[str] = []

    for url in urls:
        try:
            if tmp_zip.exists():
                tmp_zip.unlink()
            with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with tmp_zip.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            fh.write(chunk)
            if not zipfile.is_zipfile(tmp_zip):
                raise RuntimeError(f"Downloaded payload from {url} is not a valid zip archive")
            os.replace(tmp_zip, dest_zip)
            return dest_zip
        except Exception as exc:
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
            if tmp_zip.exists():
                tmp_zip.unlink()

    raise RuntimeError(
        f"Failed downloading archive from all {len(urls)} mirror(s): " + " | ".join(errors)
    )


def _strip_mask_suffix(stem: str) -> str:
    for suffix in ("_segmentation", "_Segmentation", "_mask", "_Mask", "_gt", "_GT"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _collect_image_mask_pairs(images_dir: Path, masks_dir: Path) -> list[dict[str, Any]]:
    if not images_dir.is_dir() or not masks_dir.is_dir():
        return []
    img_by_stem: dict[str, Path] = {}
    for p in sorted(images_dir.iterdir()):
        if _is_valid_image_file(p):
            img_by_stem[p.stem] = p.resolve()

    mask_by_stem: dict[str, Path] = {}
    for p in sorted(masks_dir.iterdir()):
        if _is_valid_image_file(p):
            base_stem = _strip_mask_suffix(p.stem)
            mask_by_stem[base_stem] = p.resolve()

    pairs: list[dict[str, Any]] = []
    for cid in sorted(img_by_stem.keys()):
        mpath = mask_by_stem.get(cid)
        if mpath is None:
            continue
        pairs.append(
            {
                "case_id": cid,
                "patient_id": extract_patient_id(cid),
                "image": str(img_by_stem[cid]),
                "label": str(mpath),
            }
        )
    return pairs


def _locate_kvasir_root(root: Path) -> tuple[Path, Path, Path] | None:
    candidates = [
        root,
        root / "Kvasir-SEG",
        root / "kvasir-seg",
        root / "kvasir_seg",
    ]
    for cand in candidates:
        img_d = cand / "images"
        msk_d = cand / "masks"
        if img_d.is_dir() and msk_d.is_dir():
            return cand, img_d, msk_d
    if root.is_dir():
        for img_d in sorted(root.rglob("images")):
            if "__MACOSX" in img_d.parts or not img_d.is_dir():
                continue
            msk_d = img_d.parent / "masks"
            if msk_d.is_dir():
                return img_d.parent, img_d, msk_d
    return None


def _locate_isic_part_dir(root: Path, canonical_names: Sequence[str]) -> Path | None:
    candidates = [root, root / "ISIC-2016", root / "isic_2016", root / "ISBI2016"]
    for base in candidates:
        if not base.is_dir():
            continue
        for cname in canonical_names:
            cand = base / cname
            if cand.is_dir():
                return cand
    if root.is_dir():
        for cname in canonical_names:
            for found in sorted(root.rglob(cname)):
                if found.is_dir() and "__MACOSX" not in found.parts:
                    return found
    return None


def _locate_isic_dirs(root: Path) -> tuple[Path, Path, Path, Path, Path] | None:
    tr_img = _locate_isic_part_dir(
        root, ("ISBI2016_ISIC_Part1_Training_Data", "train_images", "Training_Data")
    )
    tr_gt = _locate_isic_part_dir(
        root,
        (
            "ISBI2016_ISIC_Part1_Training_GroundTruth",
            "train_masks",
            "Training_GroundTruth",
        ),
    )
    te_img = _locate_isic_part_dir(
        root, ("ISBI2016_ISIC_Part1_Test_Data", "test_images", "Test_Data")
    )
    te_gt = _locate_isic_part_dir(
        root,
        ("ISBI2016_ISIC_Part1_Test_GroundTruth", "test_masks", "Test_GroundTruth"),
    )
    if tr_img and tr_gt and te_img and te_gt:
        return tr_img.parent, tr_img, tr_gt, te_img, te_gt
    return None


def _zip_contains_subdir_names(zip_path: Path, candidate_names: Sequence[str]) -> bool:
    cand_low = {c.lower() for c in candidate_names}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.filename.startswith("__MACOSX"):
                continue
            parts = [p.lower() for p in Path(info.filename).parts if p and p != "."]
            if any(p in cand_low for p in parts):
                return True
    return False


def _find_cached_kvasir_zip(root: Path) -> Path | None:
    if not root.is_dir():
        return None
    for name in ("kvasir-seg.zip", "Kvasir-SEG.zip", "kvasir_seg.zip"):
        cand = root / name
        if cand.is_file() and zipfile.is_zipfile(cand):
            return cand
    for cand in sorted(root.glob("*.zip")):
        if "kvasir" in cand.stem.lower() and cand.is_file() and zipfile.is_zipfile(cand):
            return cand
    return None


def _extract_cached_kvasir_zip(root: Path) -> bool:
    if _locate_kvasir_root(root) is not None:
        return True
    zp = _find_cached_kvasir_zip(root)
    if zp is None:
        return False
    has_wrapper = _zip_contains_subdir_names(zp, ("Kvasir-SEG", "kvasir-seg", "kvasir_seg"))
    dest = root if has_wrapper else (root / "Kvasir-SEG")
    _safe_extract_zip(zp, dest)
    return _locate_kvasir_root(root) is not None


def download_kvasir_seg(
    data_root: str | Path,
    *,
    urls: Sequence[str] | None = None,
    min_cases: int = 1000,
    timeout_seconds: float = 300.0,
    force: bool = False,
) -> Path:
    """
    Idempotently locate or download & extract Kvasir-SEG (`images/` + `masks/`) into `data_root`,
    enforcing minimum matched pair integrity (`min_cases=1000` by default).
    """
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)

    if not force:
        located = _locate_kvasir_root(root)
        if located is None:
            _extract_cached_kvasir_zip(root)
            located = _locate_kvasir_root(root)
        if located is not None:
            cand_dir, img_d, msk_d = located
            pairs = _collect_image_mask_pairs(img_d, msk_d)
            if len(pairs) >= int(min_cases):
                return cand_dir

    zip_path = root / "kvasir-seg.zip"
    if force or not (zip_path.is_file() and zipfile.is_zipfile(zip_path)):
        _download_with_mirrors(
            urls or KVASIR_SEG_URLS,
            zip_path,
            timeout_seconds=timeout_seconds,
        )

    has_wrapper = _zip_contains_subdir_names(zip_path, ("Kvasir-SEG", "kvasir-seg", "kvasir_seg"))
    _safe_extract_zip(zip_path, root if has_wrapper else (root / "Kvasir-SEG"))
    located = _locate_kvasir_root(root)
    if located is None:
        raise FileNotFoundError(
            f"Extracted Kvasir-SEG archive into {root} but could not find 'images/' and 'masks/'."
        )
    cand_dir, img_d, msk_d = located
    pairs = _collect_image_mask_pairs(img_d, msk_d)
    if len(pairs) < int(min_cases):
        raise RuntimeError(
            f"Kvasir-SEG integrity check failed: expected >= {min_cases} image+mask pairs, found {len(pairs)} in {cand_dir}"
        )
    return cand_dir


def download_isic_2016(
    data_root: str | Path,
    *,
    urls_by_part: dict[str, Sequence[str]] | None = None,
    min_train_cases: int = 900,
    min_test_cases: int = 379,
    timeout_seconds: float = 300.0,
    force: bool = False,
) -> Path:
    """
    Idempotently locate or download & extract ISIC-2016 Task 1 Training (900) and Test (379)
    archives into `data_root/ISIC-2016` with integrity count verification.
    """
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)

    if not force:
        located = _locate_isic_dirs(root)
        if located is not None:
            isic_dir, tr_img, tr_gt, te_img, te_gt = located
            tr_pairs = _collect_image_mask_pairs(tr_img, tr_gt)
            te_pairs = _collect_image_mask_pairs(te_img, te_gt)
            if len(tr_pairs) >= int(min_train_cases) and len(te_pairs) >= int(min_test_cases):
                return isic_dir

    isic_dir = root / "ISIC-2016"
    isic_dir.mkdir(parents=True, exist_ok=True)
    part_map = urls_by_part or ISIC_2016_PART_URLS
    part_zip_names = {
        "train_data": "ISBI2016_ISIC_Part1_Training_Data.zip",
        "train_gt": "ISBI2016_ISIC_Part1_Training_GroundTruth.zip",
        "test_data": "ISBI2016_ISIC_Part1_Test_Data.zip",
        "test_gt": "ISBI2016_ISIC_Part1_Test_GroundTruth.zip",
    }

    for part_key, zname in part_zip_names.items():
        zpath = isic_dir / zname
        part_urls = part_map.get(part_key) or ISIC_2016_PART_URLS[part_key]
        if force or not (zpath.is_file() and zipfile.is_zipfile(zpath)):
            _download_with_mirrors(part_urls, zpath, timeout_seconds=timeout_seconds)
        _safe_extract_zip(zpath, isic_dir)

    located = _locate_isic_dirs(isic_dir) or _locate_isic_dirs(root)
    if located is None:
        raise FileNotFoundError(
            f"Extracted ISIC-2016 archives into {isic_dir} but could not locate Training/Test Data & GroundTruth folders."
        )
    resolved_dir, tr_img, tr_gt, te_img, te_gt = located
    tr_pairs = _collect_image_mask_pairs(tr_img, tr_gt)
    te_pairs = _collect_image_mask_pairs(te_img, te_gt)
    if len(tr_pairs) < int(min_train_cases) or len(te_pairs) < int(min_test_cases):
        raise RuntimeError(
            f"ISIC-2016 integrity check failed: expected >= ({min_train_cases} train, {min_test_cases} test), "
            f"found ({len(tr_pairs)}, {len(te_pairs)}) in {resolved_dir}"
        )
    return resolved_dir


def _finalize_2d_manifest(
    dataset_name: str,
    class_names: dict[str, str],
    split_records: dict[str, list[dict[str, Any]]],
    *,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    # Enforce strict unlabeled isolation: never carry mask paths in unlabeled split
    for rec in split_records["unlabeled"]:
        rec["label"] = None
        rec["is_unlabeled"] = True
        rec["split"] = "unlabeled"
        rec["spacing_mm"] = [1.0, 1.0]
    for sp in ("labeled", "control_dev", "sealed_test"):
        for rec in split_records[sp]:
            rec["is_unlabeled"] = False
            rec["split"] = sp
            rec["spacing_mm"] = [1.0, 1.0]

    _assert_four_way_disjointness(split_records)
    canonical = json.dumps(
        {
            sp: sorted((r["case_id"], r["patient_id"]) for r in split_records[sp])
            for sp in ("labeled", "unlabeled", "control_dev", "sealed_test")
        },
        sort_keys=True,
    )
    split_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    manifest: dict[str, Any] = {
        "dataset_name": dataset_name,
        "class_names": dict(class_names),
        "in_channels": 3,
        "spatial_dims": 2,
        "normalization": "minmax",
        "spacing_mm": [1.0, 1.0],
        "distance_unit": "pixels",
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
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        manifest["manifest_path"] = str(out_p.resolve())
    return manifest


def prepare_kvasir_seg_manifest(
    dataset_dir: str | Path,
    *,
    seed: int = 1234,
    labeled_fraction: float = 0.10,
    dev_fraction: float = 0.15,
    test_fraction: float = 0.20,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Build a deterministic 4-way zero-overlap Kvasir-SEG manifest (`labeled`, `unlabeled`,
    `control_dev`, `sealed_test`) with strict unlabeled `label: None` isolation.
    """
    root = Path(dataset_dir)
    located = _locate_kvasir_root(root)
    if located is None:
        _extract_cached_kvasir_zip(root)
        located = _locate_kvasir_root(root)
    if located is None and root.name.lower() in ("kvasir-seg", "kvasir_seg"):
        _extract_cached_kvasir_zip(root.parent)
        located = _locate_kvasir_root(root)
    if located is None:
        raise FileNotFoundError(
            f"Could not find Kvasir-SEG 'images/' and 'masks/' inside {dataset_dir}"
        )
    _, img_dir, msk_dir = located
    pairs = _collect_image_mask_pairs(img_dir, msk_dir)
    n = len(pairs)
    if n < 4:
        raise ValueError(f"Kvasir-SEG requires >= 4 paired images for 4-way split, found {n}")

    rng = np.random.RandomState(int(seed))
    perm = [pairs[int(i)] for i in rng.permutation(n)]

    n_test = max(1, min(n - 3, int(round(n * float(test_fraction)))))
    n_dev = max(1, min(n - n_test - 2, int(round(n * float(dev_fraction)))))
    rem_train = n - n_test - n_dev
    lab_frac = float(labeled_fraction)
    if lab_frac >= 1.0:
        n_lab = rem_train
    else:
        n_lab = max(1, min(rem_train - 1, int(round(rem_train * lab_frac))))

    split_records: dict[str, list[dict[str, Any]]] = {
        "sealed_test": [dict(r) for r in perm[:n_test]],
        "control_dev": [dict(r) for r in perm[n_test : n_test + n_dev]],
        "labeled": [dict(r) for r in perm[n_test + n_dev : n_test + n_dev + n_lab]],
        "unlabeled": [dict(r) for r in perm[n_test + n_dev + n_lab :]],
    }
    for sp in split_records:
        split_records[sp].sort(key=lambda r: r["case_id"])

    return _finalize_2d_manifest(
        dataset_name="Kvasir-SEG",
        class_names={"1": "Polyp"},
        split_records=split_records,
        output_path=output_path,
    )


def prepare_isic2016_manifest(
    dataset_dir: str | Path,
    *,
    seed: int = 1234,
    labeled_fraction: float = 0.05,
    dev_fraction: float = 0.10,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Build a deterministic 4-way zero-overlap ISIC-2016 manifest keeping ALL official
    Test cases as `sealed_test` and splitting Training into `labeled`, `control_dev`, and `unlabeled`.
    """
    located = _locate_isic_dirs(Path(dataset_dir))
    if located is None:
        raise FileNotFoundError(
            f"Could not find ISIC-2016 Training & Test Data/GroundTruth inside {dataset_dir}"
        )
    _, tr_img, tr_gt, te_img, te_gt = located
    train_pairs = _collect_image_mask_pairs(tr_img, tr_gt)
    test_pairs = _collect_image_mask_pairs(te_img, te_gt)
    n_tr = len(train_pairs)
    if n_tr < 3 or len(test_pairs) < 1:
        raise ValueError(
            f"ISIC-2016 requires >= 3 train pairs and >= 1 test pair, got ({n_tr}, {len(test_pairs)})"
        )

    rng = np.random.RandomState(int(seed))
    perm = [train_pairs[int(i)] for i in rng.permutation(n_tr)]

    n_lab = max(1, min(n_tr - 2, int(round(n_tr * float(labeled_fraction)))))
    n_dev = max(1, min(n_tr - n_lab - 1, int(round(n_tr * float(dev_fraction)))))

    split_records: dict[str, list[dict[str, Any]]] = {
        "labeled": [dict(r) for r in perm[:n_lab]],
        "control_dev": [dict(r) for r in perm[n_lab : n_lab + n_dev]],
        "unlabeled": [dict(r) for r in perm[n_lab + n_dev :]],
        "sealed_test": [dict(r) for r in test_pairs],
    }
    for sp in split_records:
        split_records[sp].sort(key=lambda r: r["case_id"])

    return _finalize_2d_manifest(
        dataset_name="ISIC-2016",
        class_names={"1": "Lesion"},
        split_records=split_records,
        output_path=output_path,
    )


def _read_rgb_uint8(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(str(path), allow_pickle=False)
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        elif arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        if arr.dtype != np.uint8:
            lo, hi = float(arr.min()), float(arr.max())
            if hi <= 1.0 and lo >= 0.0:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            elif hi - lo > 1e-6:
                arr = np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.zeros(arr.shape[:2] + (3,), dtype=np.uint8)
        return arr[..., :3]

    try:
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception as pil_exc:
        try:
            import cv2

            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is not None:
                return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        except Exception:
            pass
        raise pil_exc


def _read_binary_mask_uint8(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(str(path), allow_pickle=False)
        if arr.ndim == 3:
            if arr.shape[0] == 1:
                arr = arr[0]
            else:
                arr = arr.max(axis=-1)
    else:
        try:
            with Image.open(path) as im:
                arr = np.asarray(im.convert("L"))
        except Exception as pil_exc:
            arr = None
            try:
                import cv2

                arr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            except Exception:
                arr = None
            if arr is None:
                raise pil_exc
    max_v = float(arr.max()) if arr.size else 0.0
    if max_v > 1.0:
        return (arr > 127).astype(np.uint8)
    return (arr > 0).astype(np.uint8)


def _resize_rgb_uint8(arr_hw3: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    th, tw = int(size_hw[0]), int(size_hw[1])
    if arr_hw3.shape[:2] == (th, tw):
        return arr_hw3
    im = Image.fromarray(arr_hw3, mode="RGB")
    resized = im.resize((tw, th), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def _resize_mask_uint8(mask_hw: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    th, tw = int(size_hw[0]), int(size_hw[1])
    if mask_hw.shape[:2] == (th, tw):
        return mask_hw
    im = Image.fromarray((mask_hw > 0).astype(np.uint8) * 255, mode="L")
    resized = im.resize((tw, th), resample=Image.Resampling.NEAREST)
    return (np.asarray(resized) > 127).astype(np.uint8)


class Dataset2DSegmentation:
    """
    2D RGB segmentation dataset loading `(3, H, W)` normalized float32 images and binary
    `{0, 1}` `(H, W)` uint8 masks with consistent resizing and strict `is_unlabeled=True` isolation.
    """

    def __init__(
        self,
        cases: Sequence[dict[str, Any]],
        *,
        img_size: tuple[int, int] | int = (256, 256),
        is_unlabeled: bool = False,
        normalization: str = "minmax",
        cache_in_memory: bool = True,
        spacing_mm: Sequence[float] = (1.0, 1.0),
        eval_at_original_size: bool = False,
    ) -> None:
        if isinstance(img_size, int):
            self.img_size: tuple[int, int] = (int(img_size), int(img_size))
        else:
            self.img_size = (int(img_size[-2]), int(img_size[-1]))
        self.is_unlabeled = bool(is_unlabeled)
        self.normalization = str(normalization or "minmax")
        self.cache_in_memory = bool(cache_in_memory)
        self.spacing_mm: tuple[float, float] = (float(spacing_mm[-2]), float(spacing_mm[-1]))
        self.eval_at_original_size = bool(eval_at_original_size)
        self.in_channels = 3
        self.spatial_dims = 2

        self.records: list[dict[str, Any]] = []
        self.case_ids: list[str] = []
        self._records_by_id: dict[str, dict[str, Any]] = {}
        self.image_paths: dict[str, Path] = {}
        # Strict unlabeled isolation: label_paths stays completely empty when is_unlabeled=True
        self.label_paths: dict[str, Path] = {}
        self._orig_sizes: dict[str, tuple[int, int]] = {}
        self._img_ram_u8: dict[str, np.ndarray] = {}
        self._lbl_ram_u8: dict[str, np.ndarray] = {}
        self._has_fg: dict[str, bool] = {}

        for raw in cases:
            rec = dict(raw)
            cid = str(rec["case_id"])
            pid = str(rec.get("patient_id") or extract_patient_id(cid))
            rec["case_id"] = cid
            rec["patient_id"] = pid
            img_field = rec["image"][0] if isinstance(rec["image"], (list, tuple)) else rec["image"]
            img_path = Path(str(img_field))
            self.image_paths[cid] = img_path

            if self.is_unlabeled:
                # NEVER resolve, inspect, or store label path for unlabeled records
                rec["label"] = None
                rec["is_unlabeled"] = True
            else:
                lbl_raw = rec.get("label")
                if not lbl_raw:
                    raise FileNotFoundError(f"Missing label mask path for labeled/eval 2D case '{cid}'")
                self.label_paths[cid] = Path(str(lbl_raw))
                rec["is_unlabeled"] = False

            self.records.append(rec)
            self.case_ids.append(cid)
            self._records_by_id[cid] = rec

            if self.cache_in_memory:
                rgb_orig = _read_rgb_uint8(img_path)
                self._orig_sizes[cid] = (int(rgb_orig.shape[0]), int(rgb_orig.shape[1]))
                rgb_res = _resize_rgb_uint8(rgb_orig, self.img_size)
                self._img_ram_u8[cid] = np.ascontiguousarray(np.transpose(rgb_res, (2, 0, 1)))
                if not self.is_unlabeled:
                    msk_orig = _read_binary_mask_uint8(self.label_paths[cid])
                    msk_res = _resize_mask_uint8(msk_orig, self.img_size)
                    self._lbl_ram_u8[cid] = np.ascontiguousarray(msk_res)
                    self._has_fg[cid] = bool(msk_res.any())

    @classmethod
    def from_manifest(
        cls,
        manifest_or_path: dict[str, Any] | str | Path,
        split: str = "labeled",
        *,
        img_size: tuple[int, int] | int = (256, 256),
        is_unlabeled: bool | None = None,
        **kwargs: Any,
    ) -> "Dataset2DSegmentation":
        if isinstance(manifest_or_path, dict):
            manifest = manifest_or_path
        else:
            manifest = json.loads(Path(manifest_or_path).read_text(encoding="utf-8"))
        unlabeled_flag = (split == "unlabeled") if is_unlabeled is None else bool(is_unlabeled)
        return cls(
            manifest[split],
            img_size=img_size,
            is_unlabeled=unlabeled_flag,
            normalization=str(manifest.get("normalization", "minmax")),
            spacing_mm=manifest.get("spacing_mm") or (1.0, 1.0),
            **kwargs,
        )

    def __len__(self) -> int:
        return len(self.records)

    def get_spacing_mm(self, case_id: str) -> tuple[float, float]:
        del case_id
        return self.spacing_mm

    def get_case_sizes(self, case_id: str) -> dict[str, tuple[int, int]]:
        if case_id not in self._orig_sizes:
            rgb_orig = _read_rgb_uint8(self.image_paths[case_id])
            self._orig_sizes[case_id] = (int(rgb_orig.shape[0]), int(rgb_orig.shape[1]))
        return {
            "orig_size": self._orig_sizes[case_id],
            "target_size": self.img_size,
        }

    def _normalize_chw_u8(self, chw_u8: np.ndarray) -> np.ndarray:
        arr = chw_u8.astype(np.float32)
        if self.normalization == "none":
            return arr
        if self.normalization == "zscore":
            mean = arr.mean(axis=(1, 2), keepdims=True)
            std = np.maximum(arr.std(axis=(1, 2), keepdims=True), 1e-5)
            return ((arr - mean) / std).astype(np.float32, copy=False)
        # Default "minmax" RGB [0, 1]
        return (arr / 255.0).astype(np.float32, copy=False)

    def _load_target_arrays(self, cid: str) -> tuple[np.ndarray, np.ndarray | None]:
        if cid in self._img_ram_u8:
            img_chw = self._normalize_chw_u8(self._img_ram_u8[cid])
        else:
            rgb_orig = _read_rgb_uint8(self.image_paths[cid])
            self._orig_sizes[cid] = (int(rgb_orig.shape[0]), int(rgb_orig.shape[1]))
            rgb_res = _resize_rgb_uint8(rgb_orig, self.img_size)
            img_chw = self._normalize_chw_u8(np.transpose(rgb_res, (2, 0, 1)))

        if self.is_unlabeled:
            return img_chw, None

        if cid in self._lbl_ram_u8:
            msk = np.array(self._lbl_ram_u8[cid], dtype=np.uint8, copy=True)
        else:
            msk_orig = _read_binary_mask_uint8(self.label_paths[cid])
            msk = _resize_mask_uint8(msk_orig, self.img_size)
            self._has_fg[cid] = bool(msk.any())
        return img_chw, msk

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        cid = str(rec["case_id"])
        pid = str(rec["patient_id"])
        img_chw, msk = self._load_target_arrays(cid)
        sizes = self.get_case_sizes(cid)
        return {
            "case_id": cid,
            "patient_id": pid,
            "image": img_chw,
            "mask": None if self.is_unlabeled else msk,
            "label": None if self.is_unlabeled else msk,
            "is_unlabeled": self.is_unlabeled,
            "orig_size": sizes["orig_size"],
            "target_size": sizes["target_size"],
            "spacing_mm": self.spacing_mm,
        }

    def load_full_case(
        self,
        idx: int,
        *,
        use_original_size: bool | None = None,
    ) -> tuple[str, str, np.ndarray, np.ndarray | None]:
        """Return `(case_id, patient_id, image_3hw_f32, gt_hw_u8_or_None)`."""
        rec = self.records[idx]
        cid = str(rec["case_id"])
        pid = str(rec["patient_id"])
        want_orig = self.eval_at_original_size if use_original_size is None else bool(use_original_size)

        if not want_orig:
            img_chw, msk = self._load_target_arrays(cid)
            return cid, pid, img_chw, msk

        rgb_orig = _read_rgb_uint8(self.image_paths[cid])
        self._orig_sizes[cid] = (int(rgb_orig.shape[0]), int(rgb_orig.shape[1]))
        img_chw = self._normalize_chw_u8(np.transpose(rgb_orig, (2, 0, 1)))
        if self.is_unlabeled:
            return cid, pid, img_chw, None
        msk_orig = _read_binary_mask_uint8(self.label_paths[cid])
        return cid, pid, img_chw, msk_orig

    def eligible_foreground_classes(self, case_id: str) -> list[int]:
        if self.is_unlabeled:
            return []
        if case_id not in self._has_fg:
            _, msk = self._load_target_arrays(case_id)
            self._has_fg[case_id] = bool(msk is not None and msk.any())
        return [1] if self._has_fg.get(case_id, False) else []

    def sample_patch(
        self,
        case_id: str,
        patch_size: Sequence[int] | None = None,
        rng: np.random.RandomState | None = None,
        force_fg: bool = False,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return resized/aligned `(3, H, W)` float32 image and `{0, 1}` uint8 mask (or `None` when unlabeled)."""
        del rng, force_fg, target_class
        img_chw, msk = self._load_target_arrays(case_id)
        if patch_size is not None:
            th, tw = int(patch_size[-2]), int(patch_size[-1])
            if (th, tw) != self.img_size:
                rgb_u8 = np.transpose(np.clip(img_chw * 255.0, 0, 255).astype(np.uint8), (1, 2, 0))
                rgb_res = _resize_rgb_uint8(rgb_u8, (th, tw))
                img_chw = self._normalize_chw_u8(np.transpose(rgb_res, (2, 0, 1)))
                if (not self.is_unlabeled) and msk is not None:
                    msk = _resize_mask_uint8(msk, (th, tw))
        if self.is_unlabeled:
            return img_chw, None
        return img_chw, msk


def create_synthetic_2d_benchmark(
    data_root: str | Path,
    *,
    num_kvasir: int = 12,
    num_isic_train: int = 12,
    num_isic_test: int = 4,
    img_hw: tuple[int, int] = (96, 96),
    seed: int = 1234,
) -> tuple[Path, Path]:
    """Create tiny offline synthetic Kvasir-SEG & ISIC-2016 directory trees for fast smoke tests."""
    root = Path(data_root)
    rng = np.random.RandomState(int(seed))
    h, w = int(img_hw[0]), int(img_hw[1])

    def _write_pair(img_p: Path, msk_p: Path, idx: int, warm_tone: bool) -> None:
        img_p.parent.mkdir(parents=True, exist_ok=True)
        msk_p.parent.mkdir(parents=True, exist_ok=True)
        yy, xx = np.ogrid[:h, :w]
        cy = h // 2 + int(rng.randint(-h // 6, max(1, h // 6)))
        cx = w // 2 + int(rng.randint(-w // 6, max(1, w // 6)))
        rad = max(6, min(h, w) // 4 + (idx % 3) * 2)
        mask = (((yy - cy) ** 2 + (xx - cx) ** 2) <= rad ** 2).astype(np.uint8)
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        if warm_tone:
            bg[..., 0] = 165
            bg[..., 1] = 85
            bg[..., 2] = 75
            fg_col = np.array([235, 190, 150], dtype=np.uint8)
        else:
            bg[..., 0] = 205
            bg[..., 1] = 175
            bg[..., 2] = 155
            fg_col = np.array([95, 60, 50], dtype=np.uint8)
        noise = rng.randint(-12, 13, size=(h, w, 3))
        img = np.clip(bg.astype(np.int32) + noise, 0, 255).astype(np.uint8)
        img[mask > 0] = np.clip(fg_col.astype(np.int32) + noise[mask > 0], 0, 255).astype(np.uint8)
        Image.fromarray(img, mode="RGB").save(img_p)
        Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(msk_p)

    kvasir_dir = root / "Kvasir-SEG"
    if kvasir_dir.exists():
        shutil.rmtree(kvasir_dir)
    for i in range(num_kvasir):
        cid = f"kvasir_{i:04d}"
        _write_pair(
            kvasir_dir / "images" / f"{cid}.jpg",
            kvasir_dir / "masks" / f"{cid}.png",
            i,
            warm_tone=True,
        )

    isic_dir = root / "ISIC-2016"
    if isic_dir.exists():
        shutil.rmtree(isic_dir)
    for i in range(num_isic_train):
        cid = f"ISIC_{i:07d}"
        _write_pair(
            isic_dir / "ISBI2016_ISIC_Part1_Training_Data" / f"{cid}.jpg",
            isic_dir / "ISBI2016_ISIC_Part1_Training_GroundTruth" / f"{cid}_Segmentation.png",
            i,
            warm_tone=False,
        )
    for i in range(num_isic_test):
        cid = f"ISIC_{1000 + i:07d}"
        _write_pair(
            isic_dir / "ISBI2016_ISIC_Part1_Test_Data" / f"{cid}.jpg",
            isic_dir / "ISBI2016_ISIC_Part1_Test_GroundTruth" / f"{cid}_Segmentation.png",
            i,
            warm_tone=False,
        )
    return kvasir_dir, isic_dir


POLYP_CROSS_CENTER_COHORTS: dict[str, dict[str, Any]] = {
    "cvc_clinicdb": {
        "folder": "CVC-ClinicDB",
        "aliases": ("CVC-ClinicDB", "cvc_clinicdb", "CVC_ClinicDB"),
        "min_cases": 600,
        "dataset_name": "CVC-ClinicDB",
    },
    "cvc_colondb": {
        "folder": "CVC-ColonDB",
        "aliases": ("CVC-ColonDB", "cvc_colondb", "CVC_ColonDB"),
        "min_cases": 350,
        "dataset_name": "CVC-ColonDB",
    },
    "etis_laribpolypdb": {
        "folder": "ETIS-LaribPolypDB",
        "aliases": ("ETIS-LaribPolypDB", "etis_laribpolypdb", "ETIS-LaribPolypDB_Test", "ETIS"),
        "min_cases": 190,
        "dataset_name": "ETIS-LaribPolypDB",
    },
}


def _collect_polyp_pairs(images_dir: Path, masks_dir: Path) -> list[dict[str, Any]]:
    pairs = _collect_image_mask_pairs(images_dir, masks_dir)
    if pairs:
        return pairs
    if not images_dir.is_dir() or not masks_dir.is_dir():
        return []
    img_by_stem = {p.stem: p.resolve() for p in sorted(images_dir.iterdir()) if _is_valid_image_file(p)}
    mask_by_stem = {
        _strip_mask_suffix(p.stem): p.resolve()
        for p in sorted(masks_dir.iterdir())
        if _is_valid_image_file(p)
    }
    fallback_pairs: list[dict[str, Any]] = []
    for cid in sorted(img_by_stem.keys()):
        mpath = mask_by_stem.get(cid) or mask_by_stem.get(f"p{cid}")
        if mpath is None:
            continue
        fallback_pairs.append(
            {
                "case_id": cid,
                "patient_id": extract_patient_id(cid),
                "image": str(img_by_stem[cid]),
                "label": str(mpath),
            }
        )
    return fallback_pairs


def _locate_polyp_cohort_root(root: Path, aliases: Sequence[str]) -> tuple[Path, Path, Path] | None:
    cand_dirs: list[Path] = []
    for alias in aliases:
        cand_dirs.extend(
            [
                root / alias,
                root / "TestDataset" / alias,
                root / "polyp-dataset" / alias,
                root / "polyp_cross_center" / alias,
            ]
        )
    if root.is_dir():
        for alias in aliases:
            for hit in sorted(root.rglob(alias)):
                if not hit.is_dir() or "__MACOSX" in hit.parts:
                    continue
                try:
                    rel_parts = hit.relative_to(root).parts
                except ValueError:
                    rel_parts = hit.parts
                if any(part.startswith(".") for part in rel_parts):
                    continue
                if hit not in cand_dirs:
                    cand_dirs.append(hit)

    sub_pairs = (
        ("images", "masks"),
        ("image", "mask"),
        ("Original", "Ground Truth"),
        ("images", "ground_truth"),
    )
    for cand in cand_dirs:
        if not cand.is_dir():
            continue
        for img_sub, msk_sub in sub_pairs:
            img_d = cand / img_sub
            msk_d = cand / msk_sub
            if img_d.is_dir() and msk_d.is_dir():
                return cand, img_d, msk_d
    return None


def _snapshot_download_with_mirror(
    repo_id: str,
    local_dir: Path,
    *,
    allow_patterns: Sequence[str] | None = None,
) -> Path:
    import huggingface_hub
    import huggingface_hub.constants as hf_const

    kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "local_dir": str(local_dir),
    }
    if allow_patterns is not None:
        kwargs["allow_patterns"] = list(allow_patterns)

    try:
        return Path(huggingface_hub.snapshot_download(**kwargs))
    except Exception as first_exc:
        prev_env = os.environ.get("HF_ENDPOINT")
        prev_const = getattr(hf_const, "ENDPOINT", None)
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        hf_const.ENDPOINT = "https://hf-mirror.com"
        try:
            return Path(huggingface_hub.snapshot_download(**kwargs))
        except Exception:
            raise first_exc
        finally:
            if prev_env is None:
                os.environ.pop("HF_ENDPOINT", None)
            else:
                os.environ["HF_ENDPOINT"] = prev_env
            if prev_const is not None:
                hf_const.ENDPOINT = prev_const


def _download_zenodo_polyp_fallback(root: Path, timeout_seconds: float = 300.0) -> None:
    meta_url = "https://zenodo.org/api/records/5579392"
    archive_urls: list[str] = []
    try:
        with httpx.Client(timeout=min(30.0, timeout_seconds), follow_redirects=True) as client:
            resp = client.get(meta_url)
            resp.raise_for_status()
            payload = resp.json()
            for f_item in payload.get("files") or []:
                link = (f_item.get("links") or {}).get("self") or f_item.get("key")
                if link and str(f_item.get("key", "")).lower().endswith(".zip"):
                    archive_urls.append(str(link))
    except Exception:
        archive_urls = [
            "https://zenodo.org/records/5579392/files/TestDataset.zip?download=1",
            "https://zenodo.org/record/5579392/files/TestDataset.zip?download=1",
        ]
    if archive_urls:
        zpath = root / "polyp_crosscenter_zenodo.zip"
        _download_with_mirrors(archive_urls, zpath, timeout_seconds=timeout_seconds)
        _safe_extract_zip(zpath, root)


def _extract_cached_polyp_cohort_zips(root: Path) -> bool:
    if not root.is_dir():
        return False
    missing_cohorts = [
        (ckey, meta)
        for ckey, meta in POLYP_CROSS_CENTER_COHORTS.items()
        if _locate_polyp_cohort_root(root, meta["aliases"]) is None
    ]
    if not missing_cohorts:
        return True

    zip_files = [p for p in sorted(root.glob("*.zip")) if p.is_file() and zipfile.is_zipfile(p)]
    if not zip_files:
        return False

    for zp in zip_files:
        z_low = zp.stem.lower()
        if "kvasir" in z_low:
            continue
        matched_single: tuple[str, dict[str, Any]] | None = None
        for ckey, meta in missing_cohorts:
            alias_tokens = {a.lower() for a in meta["aliases"]} | {ckey.lower()}
            if (
                any(tok in z_low for tok in alias_tokens)
                or (ckey == "cvc_clinicdb" and "clinic" in z_low)
                or (ckey == "cvc_colondb" and "colon" in z_low)
                or (ckey == "etis_laribpolypdb" and "etis" in z_low)
            ):
                matched_single = (ckey, meta)
                break
        if matched_single is not None:
            _, meta = matched_single
            has_wrapper = _zip_contains_subdir_names(zp, meta["aliases"])
            dest = root if has_wrapper else (root / meta["folder"])
            _safe_extract_zip(zp, dest)
        elif any(
            tok in z_low for tok in ("polyp", "crosscenter", "cross_center", "testdataset", "zenodo")
        ) or any(_zip_contains_subdir_names(zp, meta["aliases"]) for _, meta in missing_cohorts):
            _safe_extract_zip(zp, root)

    return all(
        _locate_polyp_cohort_root(root, meta["aliases"]) is not None
        for meta in POLYP_CROSS_CENTER_COHORTS.values()
    )


def download_polyp_cross_center(
    data_root: str | Path,
    *,
    force_download: bool = False,
    min_cases_by_cohort: dict[str, int] | None = None,
    timeout_seconds: float = 300.0,
) -> dict[str, Any]:
    """
    Idempotently locate or download cross-center unseen polyp cohorts
    (`CVC-ClinicDB`, `CVC-ColonDB`, `ETIS-LaribPolypDB`) via `kinghoon/polyp-dataset`
    (with automatic `hf-mirror.com`, `saadwazir/MedCAGD-Dataset-Collection`, and Zenodo 5579392 fallbacks).
    """
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    min_map = {
        k: int((min_cases_by_cohort or {}).get(k, meta["min_cases"]))
        for k, meta in POLYP_CROSS_CENTER_COHORTS.items()
    }

    def _scan_existing() -> tuple[bool, dict[str, dict[str, Any]]]:
        found: dict[str, dict[str, Any]] = {}
        ok = True
        for ckey, meta in POLYP_CROSS_CENTER_COHORTS.items():
            loc = _locate_polyp_cohort_root(root, meta["aliases"])
            if loc is None:
                ok = False
                continue
            cdir, img_d, msk_d = loc
            pairs = _collect_polyp_pairs(img_d, msk_d)
            if len(pairs) < min_map[ckey]:
                ok = False
            found[ckey] = {
                "dir": str(cdir.resolve()),
                "dataset_name": meta["dataset_name"],
                "num_pairs": len(pairs),
            }
        return ok and len(found) == len(POLYP_CROSS_CENTER_COHORTS), found

    if not force_download:
        all_ok, existing = _scan_existing()
        if not all_ok:
            _extract_cached_polyp_cohort_zips(root)
            all_ok, existing = _scan_existing()
        if all_ok:
            return {
                "data_root": str(root.resolve()),
                "cohorts": existing,
                "total_external_cases": sum(v["num_pairs"] for v in existing.values()),
            }

    errors: list[str] = []
    # Source 1: kinghoon/polyp-dataset
    try:
        _snapshot_download_with_mirror(
            "kinghoon/polyp-dataset",
            root,
            allow_patterns=["CVC-ClinicDB/**", "CVC-ColonDB/**", "ETIS-LaribPolypDB/**"],
        )
    except Exception as exc:
        errors.append(f"kinghoon/polyp-dataset: {type(exc).__name__}: {exc}")

    all_ok, existing = _scan_existing()
    if not all_ok:
        # Source 2 fallback: saadwazir/MedCAGD-Dataset-Collection
        try:
            _snapshot_download_with_mirror(
                "saadwazir/MedCAGD-Dataset-Collection",
                root,
                allow_patterns=["*CVC-ClinicDB/**", "*CVC-ColonDB/**", "*ETIS-LaribPolypDB/**", "CVC-*/**", "ETIS*/**"],
            )
        except Exception as exc:
            errors.append(f"saadwazir/MedCAGD-Dataset-Collection: {type(exc).__name__}: {exc}")
        all_ok, existing = _scan_existing()

    if not all_ok:
        # Source 3 fallback: Zenodo 5579392
        try:
            _download_zenodo_polyp_fallback(root, timeout_seconds=timeout_seconds)
        except Exception as exc:
            errors.append(f"zenodo_5579392: {type(exc).__name__}: {exc}")
        all_ok, existing = _scan_existing()

    if not all_ok:
        raise RuntimeError(
            f"Cross-center polyp download/integrity check failed in {root}: "
            f"found={existing}; min_required={min_map}; errors={errors}"
        )

    return {
        "data_root": str(root.resolve()),
        "cohorts": existing,
        "total_external_cases": sum(v["num_pairs"] for v in existing.values()),
    }


def prepare_polyp_cross_center_manifests(
    data_root: str | Path,
    *,
    labeled_count: int = 65,
    dev_count: int = 150,
    test_count: int = 200,
    labeled_fraction: float | None = None,
    dev_fraction: float = 0.15,
    test_fraction: float = 0.20,
    seed: int = 1234,
    download: bool = False,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Build deterministic Kvasir-SEG 4-way zero-overlap manifest (`labeled`, `unlabeled` with strict
    `label: None`, `control_dev`, `sealed_test`) PLUS external zero-shot sealed manifests for
    `cvc_clinicdb`, `cvc_colondb`, and `etis_laribpolypdb` (`spacing_mm=[1.0, 1.0]`, `pixels`).

    When `labeled_fraction` is provided (e.g., `1.0` for 100% full-supervised or `0.10` for 10%
    semi-supervised), the Kvasir-SEG split is delegated directly to `prepare_kvasir_seg_manifest`
    so `control_dev` and `sealed_test` IDs remain bit-for-bit identical across supervision fractions.
    """
    root = Path(data_root)
    if download:
        download_kvasir_seg(root)
        download_polyp_cross_center(root)

    if _locate_kvasir_root(root) is None:
        _extract_cached_kvasir_zip(root)
    if any(_locate_polyp_cohort_root(root, meta["aliases"]) is None for meta in POLYP_CROSS_CENTER_COHORTS.values()):
        _extract_cached_polyp_cohort_zips(root)

    out_base = Path(output_dir) if output_dir is not None else None
    kvasir_out_path = (out_base / "kvasir_seg_manifest.json") if out_base else None

    if labeled_fraction is not None:
        kvasir_manifest = prepare_kvasir_seg_manifest(
            root,
            seed=int(seed),
            labeled_fraction=float(labeled_fraction),
            dev_fraction=float(dev_fraction),
            test_fraction=float(test_fraction),
            output_path=kvasir_out_path,
        )
    else:
        kv_loc = _locate_kvasir_root(root)
        if kv_loc is None:
            raise FileNotFoundError(f"Could not locate Kvasir-SEG 'images/' and 'masks/' inside {root}")
        _, kv_img_d, kv_msk_d = kv_loc
        kv_pairs = _collect_image_mask_pairs(kv_img_d, kv_msk_d)
        n = len(kv_pairs)
        if n < 4:
            raise ValueError(f"Kvasir-SEG requires >= 4 paired images for 4-way split, found {n}")

        rng = np.random.RandomState(int(seed))
        perm = [kv_pairs[int(i)] for i in rng.permutation(n)]

        if (
            int(test_count) >= 1
            and int(dev_count) >= 1
            and int(labeled_count) >= 1
            and n >= int(labeled_count) + int(dev_count) + int(test_count)
        ):
            n_test = int(test_count)
            n_dev = int(dev_count)
            n_lab = int(labeled_count)
        else:
            n_test = max(1, min(int(test_count), n - 3, int(round(n * 0.20))))
            n_dev = max(1, min(int(dev_count), n - n_test - 2, int(round(n * 0.15))))
            rem_train = n - n_test - n_dev
            n_lab = max(1, min(int(labeled_count), rem_train - 1, max(1, int(round(rem_train * 0.20)))))

        split_records: dict[str, list[dict[str, Any]]] = {
            "sealed_test": [dict(r) for r in perm[:n_test]],
            "control_dev": [dict(r) for r in perm[n_test : n_test + n_dev]],
            "labeled": [dict(r) for r in perm[n_test + n_dev : n_test + n_dev + n_lab]],
            "unlabeled": [dict(r) for r in perm[n_test + n_dev + n_lab :]],
        }
        for sp in split_records:
            split_records[sp].sort(key=lambda r: r["case_id"])

        kvasir_manifest = _finalize_2d_manifest(
            dataset_name="Kvasir-SEG",
            class_names={"1": "Polyp"},
            split_records=split_records,
            output_path=kvasir_out_path,
        )

    train_case_ids = set(kvasir_manifest["labeled_cases"]) | set(kvasir_manifest["unlabeled_cases"]) | set(
        kvasir_manifest["control_dev_cases"]
    )
    train_patient_ids = (
        set(kvasir_manifest["labeled_patients"])
        | set(kvasir_manifest["unlabeled_patients"])
        | set(kvasir_manifest["control_dev_patients"])
    )
    train_img_paths = {
        str(Path(r["image"]).resolve())
        for sp in ("labeled", "unlabeled", "control_dev")
        for r in kvasir_manifest[sp]
    }

    external_manifests: dict[str, dict[str, Any]] = {}
    for ckey, meta in POLYP_CROSS_CENTER_COHORTS.items():
        loc = _locate_polyp_cohort_root(root, meta["aliases"])
        if loc is None:
            raise FileNotFoundError(
                f"Could not locate cross-center cohort '{meta['folder']}' inside {root}"
            )
        _, img_d, msk_d = loc
        pairs = _collect_polyp_pairs(img_d, msk_d)
        if not pairs:
            raise ValueError(f"Cohort '{meta['folder']}' in {root} contains 0 matched image/mask pairs")

        ext_records: list[dict[str, Any]] = []
        for raw_rec in pairs:
            raw_cid = str(raw_rec["case_id"])
            scoped_cid = f"{ckey}_{raw_cid}"
            scoped_pid = f"{ckey}_{raw_rec['patient_id']}"
            img_abs = str(Path(raw_rec["image"]).resolve())
            if (
                scoped_cid in train_case_ids
                or scoped_pid in train_patient_ids
                or img_abs in train_img_paths
            ):
                raise RuntimeError(
                    f"Data leakage detected: external cohort '{ckey}' case '{scoped_cid}' overlaps Kvasir train/dev!"
                )
            ext_records.append(
                {
                    "case_id": scoped_cid,
                    "raw_case_id": raw_cid,
                    "patient_id": scoped_pid,
                    "cohort": ckey,
                    "image": img_abs,
                    "label": str(Path(raw_rec["label"]).resolve()),
                    "is_unlabeled": False,
                    "split": "sealed_test",
                    "spacing_mm": [1.0, 1.0],
                }
            )
        ext_records.sort(key=lambda r: r["case_id"])
        ext_canon = json.dumps([(r["case_id"], r["patient_id"]) for r in ext_records], sort_keys=True)
        ext_sha = hashlib.sha256(ext_canon.encode("utf-8")).hexdigest()
        external_manifests[ckey] = {
            "dataset_name": meta["dataset_name"],
            "cohort_key": ckey,
            "class_names": {"1": "Polyp"},
            "in_channels": 3,
            "spatial_dims": 2,
            "normalization": "minmax",
            "spacing_mm": [1.0, 1.0],
            "distance_unit": "pixels",
            "sealed_test": ext_records,
            "sealed_test_cases": [r["case_id"] for r in ext_records],
            "sealed_test_patients": sorted({r["patient_id"] for r in ext_records}),
            "split_sha256": ext_sha,
        }

    combined_sha = hashlib.sha256(
        json.dumps(
            {
                "kvasir_seg": kvasir_manifest["split_sha256"],
                **{k: v["split_sha256"] for k, v in sorted(external_manifests.items())},
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    result: dict[str, Any] = {
        "benchmark_name": "PolypCrossCenter2D",
        "class_names": {"1": "Polyp"},
        "in_channels": 3,
        "spatial_dims": 2,
        "normalization": "minmax",
        "spacing_mm": [1.0, 1.0],
        "distance_unit": "pixels",
        "kvasir_seg": kvasir_manifest,
        "labeled": kvasir_manifest["labeled"],
        "unlabeled": kvasir_manifest["unlabeled"],
        "control_dev": kvasir_manifest["control_dev"],
        "sealed_test": kvasir_manifest["sealed_test"],
        "labeled_cases": kvasir_manifest["labeled_cases"],
        "unlabeled_cases": kvasir_manifest["unlabeled_cases"],
        "control_dev_cases": kvasir_manifest["control_dev_cases"],
        "sealed_test_cases": kvasir_manifest["sealed_test_cases"],
        "external_cohorts": list(POLYP_CROSS_CENTER_COHORTS.keys()),
        "split_sha256": combined_sha,
        **external_manifests,
    }
    if out_base is not None:
        out_base.mkdir(parents=True, exist_ok=True)
        m_path = out_base / "polyp_cross_center_manifest.json"
        m_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        result["manifest_path"] = str(m_path.resolve())
    return result


def create_synthetic_polyp_crosscenter_benchmark(
    data_root: str | Path,
    *,
    num_kvasir: int = 12,
    num_clinic: int = 4,
    num_colon: int = 4,
    num_etis: int = 4,
    img_hw: tuple[int, int] = (72, 72),
    seed: int = 1234,
) -> dict[str, Path]:
    """Create deterministic offline synthetic Kvasir-SEG + 3 unseen cross-center polyp cohorts."""
    root = Path(data_root)
    rng = np.random.RandomState(int(seed))
    base_h, base_w = int(img_hw[0]), int(img_hw[1])

    def _write_cohort(
        folder: Path,
        count: int,
        prefix: str,
        bg_rgb: tuple[int, int, int],
        fg_rgb: tuple[int, int, int],
        size_hw: tuple[int, int],
    ) -> Path:
        if folder.exists():
            shutil.rmtree(folder)
        h, w = size_hw
        for idx in range(count):
            cid = f"{prefix}_{idx:04d}" if prefix else str(idx + 1)
            img_p = folder / "images" / f"{cid}.png"
            msk_p = folder / "masks" / f"{cid}.png"
            img_p.parent.mkdir(parents=True, exist_ok=True)
            msk_p.parent.mkdir(parents=True, exist_ok=True)

            yy, xx = np.ogrid[:h, :w]
            cy = h // 2 + int(rng.randint(-max(1, h // 6), max(2, h // 6)))
            cx = w // 2 + int(rng.randint(-max(1, w // 6), max(2, w // 6)))
            rad = max(6, min(h, w) // 4 + (idx % 3) * 2)
            mask = (((yy - cy) ** 2 + (xx - cx) ** 2) <= rad ** 2).astype(np.uint8)

            bg = np.zeros((h, w, 3), dtype=np.uint8)
            bg[..., 0], bg[..., 1], bg[..., 2] = bg_rgb
            fg_col = np.array(fg_rgb, dtype=np.uint8)
            noise = rng.randint(-10, 11, size=(h, w, 3))
            img = np.clip(bg.astype(np.int32) + noise, 0, 255).astype(np.uint8)
            img[mask > 0] = np.clip(fg_col.astype(np.int32) + noise[mask > 0], 0, 255).astype(np.uint8)
            Image.fromarray(img, mode="RGB").save(img_p)
            Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(msk_p)
        return folder

    kvasir_dir = _write_cohort(
        root / "Kvasir-SEG", num_kvasir, "kvasir", (165, 85, 75), (235, 190, 150), (base_h, base_w)
    )
    clinic_dir = _write_cohort(
        root / "CVC-ClinicDB", num_clinic, "", (150, 95, 85), (225, 175, 145), (base_h, base_w + 8)
    )
    colon_dir = _write_cohort(
        root / "CVC-ColonDB", num_colon, "", (175, 80, 95), (240, 185, 165), (base_h + 8, base_w)
    )
    etis_dir = _write_cohort(
        root / "ETIS-LaribPolypDB", num_etis, "", (145, 100, 100), (220, 195, 175), (base_h + 4, base_w + 4)
    )
    return {
        "data_root": root,
        "kvasir_seg": kvasir_dir,
        "cvc_clinicdb": clinic_dir,
        "cvc_colondb": colon_dir,
        "etis_laribpolypdb": etis_dir,
    }


PRANET_CVC300_COHORT: dict[str, Any] = {
    "folder": "CVC-300",
    "aliases": ("CVC-300", "CVC300", "cvc_300", "CVC_300", "EndoScene-CVC300", "EndoScene"),
    "min_cases": 60,
    "dataset_name": "CVC-300",
}

PRANET_TEST_COHORT_NAMES: tuple[str, ...] = (
    "kvasir_test",
    "clinicdb_test",
    "cvc_colondb",
    "etis_laribpolypdb",
    "cvc_300",
)

CVC300_ZIP_MIRRORS: tuple[str, ...] = (
    "https://huggingface.co/datasets/TahaKoleilat/MedCLIPSeg/resolve/main/CVC300.zip",
    "https://hf-mirror.com/datasets/TahaKoleilat/MedCLIPSeg/resolve/main/CVC300.zip",
)

CVC300_FALLBACK_BUNDLE_MIRRORS: tuple[tuple[str, str], ...] = (
    ("DataSet.zip", "https://ndownloader.figshare.com/files/37636550"),
    ("PolypDataset.zip", "https://zenodo.org/api/records/5579392/files/PolypDataset.zip/content"),
)


def _natural_sort_pair_key(pair: dict[str, Any]) -> tuple[int, int, str]:
    img_p = Path(str(pair["image"]))
    stem = img_p.stem
    if stem.isdigit():
        return (0, int(stem), img_p.name)
    return (1, 0, img_p.name.lower())


def _locate_cvc300_root(root: Path, *, min_cases: int = 60) -> tuple[Path, Path] | None:
    """Locate (images_dir, masks_dir) for CVC-300 across PraNet/EndoScene/MedCLIPSeg layouts."""
    direct = _locate_polyp_cohort_root(root, PRANET_CVC300_COHORT["aliases"])
    if direct is not None:
        _, img_d, msk_d = direct
        if len(_collect_polyp_pairs(img_d, msk_d)) >= min_cases:
            return img_d, msk_d

    img_names = ("images", "image", "Original", "original", "img", "imgs")
    msk_names = ("masks", "mask", "Ground Truth", "ground_truth", "labels", "label", "gt", "GT")
    aliases_lower = {a.lower() for a in PRANET_CVC300_COHORT["aliases"]}

    candidates: list[Path] = []
    if root.exists():
        for alias in PRANET_CVC300_COHORT["aliases"]:
            cand = root / alias
            if cand.is_dir():
                candidates.append(cand)
        for p in sorted(root.rglob("*")):
            if p.is_dir() and p.name.lower() in aliases_lower and p not in candidates:
                candidates.append(p)

    for cand in candidates:
        search_bases = [cand]
        for sub in ("test", "Test", "TestDataset", "test_dataset", "CVC-300", "CVC300"):
            if (cand / sub).is_dir():
                search_bases.append(cand / sub)
        for base in search_bases:
            img_dir = next((base / n for n in img_names if (base / n).is_dir()), None)
            msk_dir = next((base / n for n in msk_names if (base / n).is_dir()), None)
            if img_dir is not None and msk_dir is not None:
                if len(_collect_polyp_pairs(img_dir, msk_dir)) >= min_cases:
                    return img_dir, msk_dir
    return None


def _extract_cvc300_zip_clean(zip_path: Path, target_root: Path) -> None:
    """Extract a CVC-300 / TestDataset zip cleanly without colliding with unrelated folders."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if n and not n.endswith("/")]
    aliases_lower = {a.lower() for a in PRANET_CVC300_COHORT["aliases"]}
    has_named_root = any(
        any(part.lower() in aliases_lower for part in Path(n).parts[:-1])
        for n in names
    )
    dest = target_root if has_named_root else (target_root / "CVC-300")
    dest.mkdir(parents=True, exist_ok=True)
    _safe_extract_zip(zip_path, dest)


def download_cvc_300(
    cache_dir: str | Path,
    *,
    allow_download: bool = True,
    allow_fallback_mirrors: bool = True,
    min_cases: int = 60,
    timeout_seconds: float = 300.0,
) -> tuple[Path, Path]:
    """Discover, extract from local/Drive zips, or download CVC-300 (60 test polyp cases).

    Never synthesizes placeholder images/masks; fails loudly if CVC-300 cannot be obtained.
    """
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)

    found = _locate_cvc300_root(root, min_cases=min_cases)
    if found is not None:
        return found

    zip_names = (
        "CVC-300.zip",
        "CVC300.zip",
        "EndoScene-CVC300.zip",
        "TestDataset.zip",
        "PolypDataset.zip",
        "DataSet.zip",
    )
    search_dirs = [root, root.parent, root / "cache_2d", root.parent / "cache_2d"]
    seen_zips: set[Path] = set()
    for sdir in search_dirs:
        if not sdir.is_dir():
            continue
        for zname in zip_names:
            zp = sdir / zname
            if zp.is_file() and zp.resolve() not in seen_zips and zp.stat().st_size > 1024:
                seen_zips.add(zp.resolve())
                try:
                    _extract_cvc300_zip_clean(zp, root)
                except Exception:
                    continue
                found = _locate_cvc300_root(root, min_cases=min_cases)
                if found is not None:
                    return found

    if not allow_download:
        raise RuntimeError(
            f"CVC-300 not found under {root} (require >= {min_cases} image/mask pairs) "
            "and allow_download=False. Place CVC-300/{images,masks} or CVC-300.zip in cache_dir "
            "(or cache_2d/CVC-300.zip) or run with allow_download=True."
        )

    errors: list[str] = []
    env_url = os.environ.get("MEDAGENT_CVC300_URL", "").strip()
    direct_urls: list[str] = []
    if env_url:
        direct_urls.append(env_url)
    direct_urls.extend(CVC300_ZIP_MIRRORS)

    target_zip = root / "CVC-300.zip"
    if direct_urls:
        try:
            _download_with_mirrors(direct_urls, target_zip, timeout_seconds=timeout_seconds)
            _extract_cvc300_zip_clean(target_zip, root)
            found = _locate_cvc300_root(root, min_cases=min_cases)
            if found is not None:
                return found
        except Exception as exc:
            errors.append(f"direct_cvc300_mirrors: {exc}")

    # HF hub fallback (respects HF_ENDPOINT / hf-mirror.com)
    try:
        staging = root / "_medclipseg_cvc300"
        _snapshot_download_with_mirror(
            "TahaKoleilat/MedCLIPSeg",
            staging,
            allow_patterns=["*CVC300*"],
        )
        for zp in sorted(staging.rglob("*.zip")):
            _extract_cvc300_zip_clean(zp, root)
        found = _locate_cvc300_root(root, min_cases=min_cases)
        if found is not None:
            return found
    except Exception as exc:
        errors.append(f"hf_medclipseg: {exc}")

    if allow_fallback_mirrors:
        for fname, url in CVC300_FALLBACK_BUNDLE_MIRRORS:
            try:
                bundle_zip = root / fname
                _download_with_mirrors([url], bundle_zip, timeout_seconds=timeout_seconds)
                _extract_cvc300_zip_clean(bundle_zip, root)
                found = _locate_cvc300_root(root, min_cases=min_cases)
                if found is not None:
                    return found
            except Exception as exc:
                errors.append(f"bundle:{fname}: {exc}")

    raise RuntimeError(
        f"Failed to download or locate valid CVC-300 dataset (>={min_cases} pairs) under {root}. "
        f"Provide CVC-300/{{images,masks}} or CVC-300.zip (or set MEDAGENT_CVC300_URL). "
        f"Errors: {' | '.join(errors)}"
    )


def download_pranet_polyp_benchmark(
    cache_dir: str | Path,
    *,
    allow_download: bool = True,
    allow_fallback_mirrors: bool = True,
    min_kvasir_cases: int = 990,
    min_clinicdb_cases: int = 600,
    min_colondb_cases: int = 350,
    min_etis_cases: int = 190,
    min_cvc300_cases: int = 60,
) -> dict[str, dict[str, Any]]:
    """Ensure all 5 PraNet benchmark datasets are available locally (never fakes missing files)."""
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)

    def _find_kvasir() -> tuple[Path, Path, int] | None:
        k_loc = _locate_kvasir_root(root)
        if k_loc is None:
            return None
        _, k_img, k_msk = k_loc
        n_k = len(_collect_image_mask_pairs(k_img, k_msk))
        return k_img, k_msk, n_k

    k_found = _find_kvasir()
    if k_found is None or k_found[2] < min_kvasir_cases:
        _extract_cached_kvasir_zip(root)
        k_found = _find_kvasir()
    if (k_found is None or k_found[2] < min_kvasir_cases) and allow_download:
        download_kvasir_seg(root, min_cases=min_kvasir_cases)
        k_found = _find_kvasir()
    if k_found is None or k_found[2] < min_kvasir_cases:
        n_got = k_found[2] if k_found is not None else 0
        raise RuntimeError(
            f"Kvasir-SEG under {root} has {n_got} pairs (< {min_kvasir_cases}) and allow_download={allow_download}."
        )
    kvasir_img, kvasir_msk, n_kvasir = k_found

    min_map = {
        "cvc_clinicdb": min_clinicdb_cases,
        "cvc_colondb": min_colondb_cases,
        "etis_laribpolypdb": min_etis_cases,
    }
    if allow_download:
        download_polyp_cross_center(root, min_cases_by_cohort=min_map)
    else:
        _extract_cached_polyp_cohort_zips(root)

    resolved: dict[str, dict[str, Any]] = {
        "kvasir_seg": {
            "images_dir": kvasir_img,
            "masks_dir": kvasir_msk,
            "n_pairs": n_kvasir,
        }
    }
    for key, min_req in min_map.items():
        meta = POLYP_CROSS_CENTER_COHORTS[key]
        loc = _locate_polyp_cohort_root(root, meta["aliases"])
        if loc is None:
            raise RuntimeError(f"Missing required PraNet cohort '{key}' under {root} (allow_download={allow_download}).")
        _, img_d, msk_d = loc
        pairs = _collect_polyp_pairs(img_d, msk_d)
        if len(pairs) < min_req:
            raise RuntimeError(f"Cohort '{key}' under {root} has {len(pairs)} pairs (< {min_req}).")
        resolved[key] = {"images_dir": img_d, "masks_dir": msk_d, "n_pairs": len(pairs)}

    cvc300_img, cvc300_msk = download_cvc_300(
        root,
        allow_download=allow_download,
        allow_fallback_mirrors=allow_fallback_mirrors,
        min_cases=min_cvc300_cases,
    )
    cvc300_pairs = _collect_polyp_pairs(cvc300_img, cvc300_msk)
    resolved["cvc_300"] = {
        "images_dir": cvc300_img,
        "masks_dir": cvc300_msk,
        "n_pairs": len(cvc300_pairs),
    }
    return resolved


def _pairs_to_pranet_records(
    pairs: list[dict[str, Any]],
    *,
    cohort: str,
    prefix: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for idx, pair in enumerate(sorted(pairs, key=_natural_sort_pair_key)):
        img_p = Path(str(pair["image"])).resolve()
        msk_p = Path(str(pair["label"])).resolve()
        stem = img_p.stem
        if prefix and not stem.lower().startswith(f"{prefix.lower()}_"):
            cid = f"{prefix}_{stem}"
        else:
            cid = str(stem)
        if cid in used_ids:
            cid = f"{cid}_{idx}"
        used_ids.add(cid)
        records.append(
            {
                "case_id": cid,
                "patient_id": cid,
                "image": str(img_p),
                "label": str(msk_p),
                "cohort": cohort,
                "spacing_mm": [1.0, 1.0],
                "distance_unit": "pixels",
            }
        )
    return records


def prepare_polyp_pranet_standard_manifests(
    data_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    kvasir_train_count: int = 900,
    clinicdb_train_count: int = 550,
    ssl_labeled_fraction: float = 0.10,
    dev_fraction: float = 0.0,
    split_seed: int = 1234,
    allow_download: bool = False,
    allow_fallback_mirrors: bool = True,
    min_kvasir_cases: int = 990,
    min_clinicdb_cases: int = 600,
    min_colondb_cases: int = 350,
    min_etis_cases: int = 190,
    min_cvc300_cases: int = 60,
) -> dict[str, Any]:
    """Build deterministic PraNet (MICCAI 2020) benchmark manifests (1,450 train -> 5 test centers).

    Standard ratios (on full datasets):
      - Kvasir-SEG (1,000): 900 train + 100 kvasir_test
      - CVC-ClinicDB (612): 550 train + 62 clinicdb_test
      - Combined train pool = 1,450:
          * 100p_fullsup: 1,450 labeled, 0 unlabeled (or optional dev_fraction holdout)
          * 10p_ssl: stratified 10% labeled (90 Kvasir + 55 ClinicDB = 145) + 1,305 unlabeled
      - 5 test centers: kvasir_test (100), clinicdb_test (62), cvc_colondb (380),
        etis_laribpolypdb (196), cvc_300 (60).
    """
    root = Path(data_root)
    if not (0.0 < float(ssl_labeled_fraction) < 1.0):
        raise ValueError(f"ssl_labeled_fraction must be in (0, 1), got {ssl_labeled_fraction}")
    if not (0.0 <= float(dev_fraction) < 0.5):
        raise ValueError(f"dev_fraction must be in [0, 0.5), got {dev_fraction}")

    sources = download_pranet_polyp_benchmark(
        root,
        allow_download=allow_download,
        allow_fallback_mirrors=allow_fallback_mirrors,
        min_kvasir_cases=min_kvasir_cases,
        min_clinicdb_cases=min_clinicdb_cases,
        min_colondb_cases=min_colondb_cases,
        min_etis_cases=min_etis_cases,
        min_cvc300_cases=min_cvc300_cases,
    )

    kvasir_pairs = _collect_image_mask_pairs(
        sources["kvasir_seg"]["images_dir"], sources["kvasir_seg"]["masks_dir"]
    )
    clinic_pairs = _collect_polyp_pairs(
        sources["cvc_clinicdb"]["images_dir"], sources["cvc_clinicdb"]["masks_dir"]
    )
    colon_pairs = _collect_polyp_pairs(
        sources["cvc_colondb"]["images_dir"], sources["cvc_colondb"]["masks_dir"]
    )
    etis_pairs = _collect_polyp_pairs(
        sources["etis_laribpolypdb"]["images_dir"], sources["etis_laribpolypdb"]["masks_dir"]
    )
    cvc300_pairs = _collect_polyp_pairs(
        sources["cvc_300"]["images_dir"], sources["cvc_300"]["masks_dir"]
    )

    kvasir_all = _pairs_to_pranet_records(kvasir_pairs, cohort="kvasir_seg", prefix="kvasir")
    clinic_all = _pairs_to_pranet_records(clinic_pairs, cohort="cvc_clinicdb", prefix="clinicdb")
    colon_test = _pairs_to_pranet_records(colon_pairs, cohort="cvc_colondb", prefix="colondb")
    etis_test = _pairs_to_pranet_records(etis_pairs, cohort="etis_laribpolypdb", prefix="etis")
    cvc300_test = _pairs_to_pranet_records(cvc300_pairs, cohort="cvc_300", prefix="cvc300")

    if len(kvasir_all) <= int(kvasir_train_count):
        raise ValueError(
            f"Need > {kvasir_train_count} Kvasir cases to leave a test split, found {len(kvasir_all)}."
        )
    if len(clinic_all) <= int(clinicdb_train_count):
        raise ValueError(
            f"Need > {clinicdb_train_count} ClinicDB cases to leave a test split, found {len(clinic_all)}."
        )

    rng = random.Random(int(split_seed))
    kvasir_shuf = list(kvasir_all)
    rng.shuffle(kvasir_shuf)
    kvasir_train_full = kvasir_shuf[: int(kvasir_train_count)]
    kvasir_test = kvasir_shuf[int(kvasir_train_count) :]

    clinic_shuf = list(clinic_all)
    rng.shuffle(clinic_shuf)
    clinic_train_full = clinic_shuf[: int(clinicdb_train_count)]
    clinicdb_test = clinic_shuf[int(clinicdb_train_count) :]

    # Optional labeled control_dev split (default dev_fraction=0.0 for zero-extra-label dev0 mode)
    if dev_fraction > 0.0:
        n_k_dev = max(1, round(len(kvasir_train_full) * float(dev_fraction)))
        n_c_dev = max(1, round(len(clinic_train_full) * float(dev_fraction)))
        control_dev_records = kvasir_train_full[-n_k_dev:] + clinic_train_full[-n_c_dev:]
        kvasir_train_pool = kvasir_train_full[:-n_k_dev]
        clinic_train_pool = clinic_train_full[:-n_c_dev]
    else:
        control_dev_records = []
        kvasir_train_pool = list(kvasir_train_full)
        clinic_train_pool = list(clinic_train_full)

    # Stratified 10p_ssl (e.g. 90 Kvasir + 55 ClinicDB = 145 labeled, 810 + 495 = 1,305 unlabeled)
    n_k_lab = min(len(kvasir_train_pool) - 1, max(1, round(len(kvasir_train_pool) * float(ssl_labeled_fraction))))
    n_c_lab = min(len(clinic_train_pool) - 1, max(1, round(len(clinic_train_pool) * float(ssl_labeled_fraction))))

    ssl_labeled = [dict(r) for r in (kvasir_train_pool[:n_k_lab] + clinic_train_pool[:n_c_lab])]
    ssl_unlabeled = [dict(r) for r in (kvasir_train_pool[n_k_lab:] + clinic_train_pool[n_c_lab:])]
    rng.shuffle(ssl_labeled)
    rng.shuffle(ssl_unlabeled)

    fullsup_labeled = [dict(r) for r in (list(kvasir_train_pool) + list(clinic_train_pool))]
    rng.shuffle(fullsup_labeled)

    test_cohorts_records: dict[str, list[dict[str, Any]]] = {
        "kvasir_test": [dict(r) for r in kvasir_test],
        "clinicdb_test": [dict(r) for r in clinicdb_test],
        "cvc_colondb": [dict(r) for r in colon_test],
        "etis_laribpolypdb": [dict(r) for r in etis_test],
        "cvc_300": [dict(r) for r in cvc300_test],
    }
    all_test_records: list[dict[str, Any]] = []
    for cname in PRANET_TEST_COHORT_NAMES:
        all_test_records.extend(dict(r) for r in test_cohorts_records[cname])

    out_base = Path(output_dir) if output_dir is not None else None
    if out_base is not None:
        out_base.mkdir(parents=True, exist_ok=True)

    manifest_10p_ssl = _finalize_2d_manifest(
        "Polyp-PraNet-Standard-10p-SSL",
        {"1": "polyp"},
        {
            "labeled": ssl_labeled,
            "unlabeled": ssl_unlabeled,
            "control_dev": [dict(r) for r in control_dev_records],
            "sealed_test": [dict(r) for r in all_test_records],
        },
        output_path=(out_base / "pranet_10p_ssl.json") if out_base is not None else None,
    )
    manifest_100p_fullsup = _finalize_2d_manifest(
        "Polyp-PraNet-Standard-100p-FullSup",
        {"1": "polyp"},
        {
            "labeled": fullsup_labeled,
            "unlabeled": [],
            "control_dev": [dict(r) for r in control_dev_records],
            "sealed_test": [dict(r) for r in all_test_records],
        },
        output_path=(out_base / "pranet_100p_fullsup.json") if out_base is not None else None,
    )

    test_cohorts_manifests: dict[str, dict[str, Any]] = {}
    for cname in PRANET_TEST_COHORT_NAMES:
        c_out = (out_base / f"test_{cname}.json") if out_base is not None else None
        test_cohorts_manifests[cname] = _finalize_2d_manifest(
            f"Polyp-PraNet-Test-{cname}",
            {"1": "polyp"},
            {
                "labeled": [],
                "unlabeled": [],
                "control_dev": [],
                "sealed_test": [dict(r) for r in test_cohorts_records[cname]],
            },
            output_path=c_out,
        )

    counts = {
        "kvasir_train": len(kvasir_train_pool),
        "clinicdb_train": len(clinic_train_pool),
        "train_total": len(fullsup_labeled),
        "control_dev": len(control_dev_records),
        "ssl_10p_labeled": len(ssl_labeled),
        "ssl_10p_labeled_kvasir": n_k_lab,
        "ssl_10p_labeled_clinicdb": n_c_lab,
        "ssl_10p_unlabeled": len(ssl_unlabeled),
        "fullsup_100p_labeled": len(fullsup_labeled),
        "fullsup_100p_unlabeled": 0,
        "kvasir_test": len(kvasir_test),
        "clinicdb_test": len(clinicdb_test),
        "cvc_colondb": len(colon_test),
        "etis_laribpolypdb": len(etis_test),
        "cvc_300": len(cvc300_test),
        "test_total": len(all_test_records),
    }
    combined_sha = hashlib.sha256(
        json.dumps(
            {
                "10p_ssl": manifest_10p_ssl["split_sha256"],
                "100p_fullsup": manifest_100p_fullsup["split_sha256"],
                "test_cohorts": {k: v["split_sha256"] for k, v in test_cohorts_manifests.items()},
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    result: dict[str, Any] = {
        "benchmark": "pranet_standard_2d_polyp",
        "in_channels": 3,
        "spatial_dims": 2,
        "normalization": "minmax",
        "spacing_mm": [1.0, 1.0],
        "distance_unit": "pixels",
        "dev_fraction": float(dev_fraction),
        "split_seed": int(split_seed),
        "counts": counts,
        "manifest_10p_ssl": manifest_10p_ssl,
        "manifest_100p_fullsup": manifest_100p_fullsup,
        "test_cohorts": test_cohorts_manifests,
        "split_sha256": combined_sha,
    }
    if out_base is not None:
        summary_path = out_base / "pranet_standard_summary.json"
        summary_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        result["summary_path"] = str(summary_path.resolve())
    return result


def create_synthetic_pranet_polyp_benchmark(
    data_root: str | Path,
    *,
    num_kvasir: int = 100,
    num_clinic: int = 62,
    num_colon: int = 16,
    num_etis: int = 12,
    num_cvc300: int = 10,
    img_hw: tuple[int, int] = (72, 72),
    seed: int = 1234,
) -> dict[str, Path]:
    """Create deterministic offline synthetic PraNet 5-center polyp benchmark (with CVC-300)."""
    base = create_synthetic_polyp_crosscenter_benchmark(
        data_root,
        num_kvasir=num_kvasir,
        num_clinic=num_clinic,
        num_colon=num_colon,
        num_etis=num_etis,
        img_hw=img_hw,
        seed=seed,
    )
    root = Path(data_root)
    rng = np.random.RandomState(int(seed) + 77)
    h, w = int(img_hw[0]) + 2, int(img_hw[1]) + 6
    cvc300_dir = root / "CVC-300"
    if cvc300_dir.exists():
        shutil.rmtree(cvc300_dir)
    for idx in range(int(num_cvc300)):
        cid = str(idx + 1)
        img_p = cvc300_dir / "images" / f"{cid}.png"
        msk_p = cvc300_dir / "masks" / f"{cid}.png"
        img_p.parent.mkdir(parents=True, exist_ok=True)
        msk_p.parent.mkdir(parents=True, exist_ok=True)
        yy, xx = np.ogrid[:h, :w]
        cy = h // 2 + int(rng.randint(-max(1, h // 6), max(2, h // 6)))
        cx = w // 2 + int(rng.randint(-max(1, w // 6), max(2, w // 6)))
        rad = max(6, min(h, w) // 4 + (idx % 3) * 2)
        mask = (((yy - cy) ** 2 + (xx - cx) ** 2) <= rad ** 2).astype(np.uint8)
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        bg[..., 0], bg[..., 1], bg[..., 2] = (160, 90, 88)
        fg_col = np.array((232, 188, 158), dtype=np.uint8)
        noise = rng.randint(-10, 11, size=(h, w, 3))
        img = np.clip(bg.astype(np.int32) + noise, 0, 255).astype(np.uint8)
        img[mask > 0] = np.clip(fg_col.astype(np.int32) + noise[mask > 0], 0, 255).astype(np.uint8)
        Image.fromarray(img, mode="RGB").save(img_p)
        Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(msk_p)
    base["cvc_300"] = cvc300_dir
    return base
