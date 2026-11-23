"""AMOS 15-organ multi-organ dataset loader, strict 4-way zero-overlap splits, and mmap patch sampling."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from medagent.metrics import extract_patient_id

AMOS_LABELS: dict[str, int] = {
    "background": 0,
    "Spleen": 1,
    "RightKidney": 2,
    "LeftKidney": 3,
    "Gallbladder": 4,
    "Esophagus": 5,
    "Liver": 6,
    "Stomach": 7,
    "Aorta": 8,
    "Postcava": 9,
    "Pancreas": 10,
    "RightAdrenal": 11,
    "LeftAdrenal": 12,
    "Duodenum": 13,
    "Bladder": 14,
    "Prostate_Uterus": 15,
}

AMOS_CLASS_NAMES: dict[str, str] = {
    str(cid): name for name, cid in AMOS_LABELS.items() if cid > 0
}
AMOS_CLASS_ID_TO_NAME: dict[int, str] = {
    cid: name for name, cid in AMOS_LABELS.items() if cid > 0
}

AMOS_SMALL6_CLASSES: tuple[str, ...] = (
    "Gallbladder",
    "Esophagus",
    "Pancreas",
    "RightAdrenal",
    "LeftAdrenal",
    "Duodenum",
)
AMOS_LARGE6_CLASSES: tuple[str, ...] = (
    "Spleen",
    "RightKidney",
    "LeftKidney",
    "Liver",
    "Stomach",
    "Aorta",
)
AMOS_SPACING_VOXELS: tuple[float, float, float] = (1.0, 1.0, 1.0)


def _normalize_case_id(raw_line: str) -> str:
    s = Path(raw_line.strip()).name
    for suffix in (".nii.gz", ".npy"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
            break
    for tag in ("_image", "_label", "_0000"):
        if s.endswith(tag):
            s = s[: -len(tag)]
            break
    return s


def _read_split_ids(split_file: Path) -> list[str]:
    if not split_file.is_file():
        raise FileNotFoundError(f"Missing AMOS split file: {split_file}")
    ids: list[str] = []
    seen: set[str] = set()
    for line in split_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        cid = _normalize_case_id(stripped)
        if cid in seen:
            raise ValueError(f"Duplicate case ID '{cid}' in split file {split_file}")
        seen.add(cid)
        ids.append(cid)
    if not ids:
        raise ValueError(f"Empty AMOS split file: {split_file}")
    return ids


def resolve_amos_image_path(data_root: str | Path, case_id: str) -> Path:
    """Resolve image .npy path for an AMOS case without ever touching label files."""
    root = Path(data_root)
    candidates = (
        root / f"{case_id}_image.npy",
        root / "images" / f"{case_id}_image.npy",
        root / "imagesTr" / f"{case_id}_image.npy",
        root / "imagesVa" / f"{case_id}_image.npy",
        root / f"{case_id}.npy",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Image file not found for AMOS case '{case_id}' under {root}")


def resolve_amos_label_path(data_root: str | Path, case_id: str) -> Path:
    """Resolve label .npy path for a labeled/dev/test AMOS case."""
    root = Path(data_root)
    candidates = (
        root / f"{case_id}_label.npy",
        root / "labels" / f"{case_id}_label.npy",
        root / "labelsTr" / f"{case_id}_label.npy",
        root / "labelsVa" / f"{case_id}_label.npy",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Label file not found for AMOS case '{case_id}' under {root}")


def assert_amos_four_way_disjointness(manifest: dict[str, Any]) -> None:
    """Strictly verify zero overlap across labeled, unlabeled, control_dev, and sealed_test splits."""
    splits = {
        "labeled": set(manifest["labeled_cases"]),
        "unlabeled": set(manifest["unlabeled_cases"]),
        "control_dev": set(manifest["control_dev_cases"]),
        "sealed_test": set(manifest["sealed_test_cases"]),
    }
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlap = splits[a] & splits[b]
            if overlap:
                raise ValueError(
                    f"AMOS split leakage detected between '{a}' and '{b}': {sorted(overlap)[:10]}"
                )


def load_amos_ssl_manifest(
    data_root: str | Path,
    splits_dir: str | Path,
    split_tag: str = "5p",
    verify_files: bool = True,
) -> dict[str, Any]:
    """
    Load AMOS split files (e.g. `5p`: labeled_5p, unlabeled_5p, eval, test;
    or `100p`/`full`/`100%`: train.txt or deduplicated union of labeled_5p + unlabeled_5p with unlabeled=[]),
    asserting strict 4-way zero overlap and computing canonical `split_sha256`.
    NEVER touches `*_label.npy` for unlabeled cases.
    """
    d_root = Path(data_root)
    s_dir = Path(splits_dir)
    tag_norm = str(split_tag or "5p").strip().lower()

    if tag_norm in ("100p", "full", "100%"):
        train_file = s_dir / "train.txt"
        l5_file = s_dir / "labeled_5p.txt"
        u5_file = s_dir / "unlabeled_5p.txt"
        if train_file.is_file():
            labeled_cases = _read_split_ids(train_file)
        elif l5_file.is_file() and u5_file.is_file():
            seen_train: set[str] = set()
            labeled_cases = []
            for cid in _read_split_ids(l5_file) + _read_split_ids(u5_file):
                if cid not in seen_train:
                    seen_train.add(cid)
                    labeled_cases.append(cid)
        elif (s_dir / f"labeled_{split_tag}.txt").is_file():
            labeled_cases = _read_split_ids(s_dir / f"labeled_{split_tag}.txt")
        else:
            labeled_cases = _read_split_ids(train_file)
        unlabeled_cases: list[str] = []
    else:
        labeled_cases = _read_split_ids(s_dir / f"labeled_{split_tag}.txt")
        unlabeled_cases = _read_split_ids(s_dir / f"unlabeled_{split_tag}.txt")

    eval_path = s_dir / "eval.txt"
    if not eval_path.is_file() and (s_dir / "val.txt").is_file():
        eval_path = s_dir / "val.txt"
    control_dev_cases = _read_split_ids(eval_path)
    sealed_test_cases = _read_split_ids(s_dir / "test.txt")

    manifest: dict[str, Any] = {
        "dataset_name": "AMOS",
        "split_tag": str(split_tag),
        "data_root": str(d_root),
        "splits_dir": str(s_dir),
        "labeled_cases": labeled_cases,
        "unlabeled_cases": unlabeled_cases,
        "control_dev_cases": control_dev_cases,
        "sealed_test_cases": sealed_test_cases,
        "labeled_patients": [extract_patient_id(c) for c in labeled_cases],
        "unlabeled_patients": [extract_patient_id(c) for c in unlabeled_cases],
        "control_dev_patients": [extract_patient_id(c) for c in control_dev_cases],
        "sealed_test_patients": [extract_patient_id(c) for c in sealed_test_cases],
        "spacing_mm": list(AMOS_SPACING_VOXELS),
        "class_names": dict(AMOS_CLASS_NAMES),
    }
    assert_amos_four_way_disjointness(manifest)

    if verify_files:
        for cid in labeled_cases + control_dev_cases + sealed_test_cases:
            resolve_amos_image_path(d_root, cid)
            resolve_amos_label_path(d_root, cid)
        for cid in unlabeled_cases:
            resolve_amos_image_path(d_root, cid)

    canonical = json.dumps(
        {
            "split_tag": str(split_tag),
            "labeled_cases": sorted(labeled_cases),
            "unlabeled_cases": sorted(unlabeled_cases),
            "control_dev_cases": sorted(control_dev_cases),
            "sealed_test_cases": sorted(sealed_test_cases),
        },
        sort_keys=True,
    )
    sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    manifest["split_sha256"] = sha
    manifest["ssl_split_sha256"] = sha
    return manifest


def _squeeze_3d(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 4 and arr.shape[0] == 1:
        return arr[0]
    if arr.ndim == 4 and arr.shape[-1] == 1:
        return arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D volume (or 1-channel 4D), got shape {arr.shape}")
    return arr


def _extract_patch_from_mmap(
    vol_mmap: np.ndarray,
    center: tuple[int, int, int],
    patch_size: tuple[int, int, int],
    dtype: Any,
    pad_value: float = 0.0,
) -> np.ndarray:
    """Slice a (pd, ph, pw) 3D patch centered near `center` directly from a memmap, padding if smaller."""
    vol = _squeeze_3d(vol_mmap)
    d, h, w = (int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2]))
    pd, ph, pw = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))

    starts = []
    stops = []
    pads = []
    for dim_sz, p_sz, ctr in zip((d, h, w), (pd, ph, pw), center):
        if dim_sz <= p_sz:
            starts.append(0)
            stops.append(dim_sz)
            pad_total = p_sz - dim_sz
            pads.append((pad_total // 2, pad_total - pad_total // 2))
        else:
            s0 = max(0, min(dim_sz - p_sz, int(ctr) - p_sz // 2))
            starts.append(s0)
            stops.append(s0 + p_sz)
            pads.append((0, 0))

    crop = np.array(
        vol[starts[0] : stops[0], starts[1] : stops[1], starts[2] : stops[2]],
        dtype=dtype,
        copy=True,
    )
    if any(p != (0, 0) for p in pads):
        crop = np.pad(crop, pads, mode="constant", constant_values=pad_value)
    return crop


class AMOSVolumeDataset:
    """
    Lazy memory-mapped (or RAM-cached) 3D `.npy` loader for AMOS volumes.
    Guarantees that `is_unlabeled=True` NEVER resolves, checks, or opens `*_label.npy`.
    """

    def __init__(
        self,
        data_root: str | Path,
        case_ids: Sequence[str],
        is_unlabeled: bool = False,
        index_foreground: bool = True,
        cache_in_memory: bool | None = None,
        max_open_mmaps: int = 32,
    ) -> None:
        self.data_root = Path(data_root)
        self.case_ids = list(case_ids)
        self.is_unlabeled = bool(is_unlabeled)
        self.max_open_mmaps = max(0, int(max_open_mmaps))
        self._cache_in_memory = (
            bool((not self.is_unlabeled) and len(self.case_ids) <= 32)
            if cache_in_memory is None
            else bool(cache_in_memory)
        )
        self.image_paths: dict[str, Path] = {
            cid: resolve_amos_image_path(self.data_root, cid) for cid in self.case_ids
        }
        self.label_paths: dict[str, Path] = {}
        self._fg_coords: dict[str, dict[int, np.ndarray]] = {}
        self._norm_params: dict[str, tuple[float, float, float, float] | None] = {}
        self._img_ram: dict[str, np.ndarray] = {}
        self._lbl_ram: dict[str, np.ndarray] = {}
        self._img_mmaps: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lbl_mmaps: OrderedDict[str, np.ndarray] = OrderedDict()

        for cid in self.case_ids:
            img_mmap = _squeeze_3d(np.load(str(self.image_paths[cid]), mmap_mode="r"))
            sub = np.asarray(img_mmap[::4, ::4, ::4], dtype=np.float32)
            if sub.size == 0:
                sub = np.asarray(img_mmap, dtype=np.float32)
            vmin = float(np.min(sub))
            vmax = float(np.max(sub))
            if vmin < -200.0:
                # CT Hounsfield Unit soft-tissue window normalization
                self._norm_params[cid] = (-175.0, 250.0, 37.5, 85.0)
            elif vmax > 20.0:
                # Raw positive MRI percentile foreground normalization
                nz = sub[sub > 0]
                if nz.size < 100:
                    nz = sub.reshape(-1)
                lo, hi = np.percentile(nz, [0.5, 99.5])
                clipped = np.clip(nz, lo, hi)
                self._norm_params[cid] = (
                    float(lo),
                    float(hi),
                    float(clipped.mean()),
                    max(float(clipped.std()), 1e-5),
                )
            else:
                self._norm_params[cid] = None
            if self._cache_in_memory:
                self._img_ram[cid] = self._normalize_array(
                    cid, np.array(img_mmap, dtype=np.float32, copy=True)
                )

        if not self.is_unlabeled:
            for cid in self.case_ids:
                lp = resolve_amos_label_path(self.data_root, cid)
                self.label_paths[cid] = lp
                if index_foreground or self._cache_in_memory:
                    lbl_mmap = _squeeze_3d(np.load(str(lp), mmap_mode="r"))
                    if self._cache_in_memory:
                        self._lbl_ram[cid] = np.array(lbl_mmap, dtype=np.int16, copy=True)
                    if index_foreground:
                        src_lbl = self._lbl_ram[cid] if self._cache_in_memory else lbl_mmap
                        # Stride-2 subsampling keeps per-case organ index fast and tiny in RAM
                        sub = np.asarray(src_lbl[::2, ::2, ::2], dtype=np.int16)
                        cls_map: dict[int, np.ndarray] = {}
                        for cid_int in range(1, 16):
                            pts = np.argwhere(sub == cid_int)
                            if len(pts) > 0:
                                if len(pts) > 512:
                                    step = max(1, len(pts) // 512)
                                    pts = pts[::step]
                                cls_map[cid_int] = (pts * 2).astype(np.int32)
                        self._fg_coords[cid] = cls_map

    def _get_img_mmap(self, case_id: str) -> np.ndarray:
        if case_id in self._img_mmaps:
            self._img_mmaps.move_to_end(case_id)
            return self._img_mmaps[case_id]
        arr = _squeeze_3d(np.load(str(self.image_paths[case_id]), mmap_mode="r"))
        if self.max_open_mmaps > 0:
            self._img_mmaps[case_id] = arr
            while len(self._img_mmaps) > self.max_open_mmaps:
                self._img_mmaps.popitem(last=False)
        return arr

    def _get_lbl_mmap(self, case_id: str) -> np.ndarray:
        if self.is_unlabeled:
            raise RuntimeError("Unlabeled AMOSVolumeDataset must never resolve or open label files")
        if case_id in self._lbl_mmaps:
            self._lbl_mmaps.move_to_end(case_id)
            return self._lbl_mmaps[case_id]
        arr = _squeeze_3d(np.load(str(self.label_paths[case_id]), mmap_mode="r"))
        if self.max_open_mmaps > 0:
            self._lbl_mmaps[case_id] = arr
            while len(self._lbl_mmaps) > self.max_open_mmaps:
                self._lbl_mmaps.popitem(last=False)
        return arr

    def _normalize_array(self, case_id: str, arr: np.ndarray) -> np.ndarray:
        params = self._norm_params.get(case_id)
        if params is None:
            return arr.astype(np.float32, copy=False)
        lo, hi, mean, std = params
        return ((np.clip(arr, lo, hi) - mean) / std).astype(np.float32)

    def __len__(self) -> int:
        return len(self.case_ids)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_img_mmaps"] = OrderedDict()
        state["_lbl_mmaps"] = OrderedDict()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._img_mmaps = OrderedDict()
        self._lbl_mmaps = OrderedDict()

    def get_image_shape(self, case_id: str) -> tuple[int, int, int]:
        if self._cache_in_memory and case_id in self._img_ram:
            arr = self._img_ram[case_id]
        else:
            arr = self._get_img_mmap(case_id)
        return (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))

    def load_full_case(self, idx: int) -> tuple[str, str, np.ndarray, np.ndarray | None]:
        """Load normalized 3D image (float32) and label (int16, or None when unlabeled)."""
        cid = self.case_ids[idx]
        pid = extract_patient_id(cid)
        if self._cache_in_memory:
            img = np.array(self._img_ram[cid], dtype=np.float32, copy=True)
        else:
            img_mmap = self._get_img_mmap(cid)
            img = self._normalize_array(cid, np.array(img_mmap, dtype=np.float32, copy=True))
        if self.is_unlabeled:
            return cid, pid, img, None
        if self._cache_in_memory:
            lbl = np.array(self._lbl_ram[cid], dtype=np.int16, copy=True)
        else:
            lbl_mmap = self._get_lbl_mmap(cid)
            lbl = np.array(lbl_mmap, dtype=np.int16, copy=True)
        return cid, pid, img, lbl

    def eligible_foreground_classes(self, case_id: str) -> list[int]:
        if self.is_unlabeled:
            return []
        return sorted(self._fg_coords.get(case_id, {}).keys())

    def sample_patch(
        self,
        case_id: str,
        patch_size: tuple[int, int, int],
        rng: np.random.RandomState,
        force_fg: bool = False,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Extract a 3D patch via RAM/mmap slicing; unlabeled cases strictly return label=None."""
        if self._cache_in_memory:
            img_src = self._img_ram[case_id]
        else:
            img_src = self._get_img_mmap(case_id)
        d, h, w = (int(img_src.shape[0]), int(img_src.shape[1]), int(img_src.shape[2]))
        pd, ph, pw = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))

        def _rand_center() -> tuple[int, int, int]:
            cz = int(rng.randint(pd // 2, max(pd // 2 + 1, d - pd // 2 + 1))) if d > pd else d // 2
            cy = int(rng.randint(ph // 2, max(ph // 2 + 1, h - ph // 2 + 1))) if h > ph else h // 2
            cx = int(rng.randint(pw // 2, max(pw // 2 + 1, w - pw // 2 + 1))) if w > pw else w // 2
            return (cz, cy, cx)

        center = _rand_center()
        if (not self.is_unlabeled) and force_fg:
            cls_map = self._fg_coords.get(case_id, {})
            chosen_cls = target_class if (target_class is not None and target_class in cls_map) else None
            if chosen_cls is None and cls_map:
                chosen_cls = int(rng.choice(sorted(cls_map.keys())))
            if chosen_cls is not None and len(cls_map[chosen_cls]) > 0:
                pts = cls_map[chosen_cls]
                pt = pts[int(rng.randint(0, len(pts)))]
                jitter = rng.randint(-8, 9, size=3)
                center = (
                    int(np.clip(pt[0] + jitter[0], 0, d - 1)),
                    int(np.clip(pt[1] + jitter[1], 0, h - 1)),
                    int(np.clip(pt[2] + jitter[2], 0, w - 1)),
                )

        if self._cache_in_memory:
            pad_val = (
                0.0
                if self._norm_params.get(case_id) is None
                else float(self._normalize_array(case_id, np.array([0.0], dtype=np.float32))[0])
            )
            img_patch = _extract_patch_from_mmap(
                img_src, center=center, patch_size=patch_size, dtype=np.float32, pad_value=pad_val
            )
        else:
            img_patch = self._normalize_array(
                case_id,
                _extract_patch_from_mmap(
                    img_src, center=center, patch_size=patch_size, dtype=np.float32, pad_value=0.0
                ),
            )
        if self.is_unlabeled:
            return img_patch, None

        lbl_src = self._lbl_ram[case_id] if self._cache_in_memory else self._get_lbl_mmap(case_id)
        lbl_patch = _extract_patch_from_mmap(
            lbl_src, center=center, patch_size=patch_size, dtype=np.int64, pad_value=0
        )
        return img_patch, lbl_patch
