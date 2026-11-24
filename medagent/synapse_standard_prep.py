"""Standard 3D SSL dataset preparation and disjoint split manifests (Synapse-30 20% & AMOS-22 Official 5%)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np

from medagent.amos_prep import (
    AMOS_CLASS_NAMES,
    AMOS_SPACING_VOXELS,
    AMOSVolumeDataset,
    _extract_patch_from_mmap,
    _squeeze_3d,
    assert_amos_four_way_disjointness,
    resolve_amos_image_path,
    resolve_amos_label_path,
)
from medagent.metrics import extract_patient_id

SYNAPSE_SPACING_VOXELS: tuple[float, float, float] = (1.0, 1.0, 1.0)

SYNAPSE_13_LABELS: dict[int, str] = {
    0: "background",
    1: "Spleen",
    2: "RightKidney",
    3: "LeftKidney",
    4: "Gallbladder",
    5: "Esophagus",
    6: "Liver",
    7: "Stomach",
    8: "Aorta",
    9: "Postcava",
    10: "PSVein",
    11: "Pancreas",
    12: "RightAdrenal",
    13: "LeftAdrenal",
}

SYNAPSE_13_CLASS_NAMES: dict[str, int] = {name: cid for cid, name in SYNAPSE_13_LABELS.items()}
SYNAPSE_13_CLASS_ID_TO_NAME: dict[int, str] = {
    cid: name for cid, name in SYNAPSE_13_LABELS.items() if cid > 0
}
SYNAPSE_8_CLASSES: tuple[str, ...] = (
    "Spleen",
    "RightKidney",
    "LeftKidney",
    "Gallbladder",
    "Liver",
    "Stomach",
    "Aorta",
    "Pancreas",
)

SUPPORTED_SYNAPSE_PROTOCOLS: tuple[str, ...] = (
    "synapse_prealign_20p_20_4_6",
    "synapse_dhc_20p_18_12",
)
SUPPORTED_SYNAPSE_NORMS: tuple[str, ...] = ("zscore", "clip_zscore", "minmax_window25", "none")


def normalize_synapse_intensity(img_np: np.ndarray, norm_mode: str = "zscore") -> np.ndarray:
    """Strictly label-free per-volume intensity normalization for raw CT `.h5` volumes."""
    mode = str(norm_mode or "zscore").strip().lower()
    if mode not in SUPPORTED_SYNAPSE_NORMS:
        raise ValueError(
            f"Unsupported intensity_norm '{norm_mode}', expected one of {SUPPORTED_SYNAPSE_NORMS}"
        )
    arr = np.ascontiguousarray(img_np, dtype=np.float32)
    if mode == "none":
        return arr
    if mode == "clip_zscore":
        # Standard abdominal CT soft-tissue clipping when raw HU values are stored
        lo = float(np.percentile(arr, 0.5))
        hi = float(np.percentile(arr, 99.5))
        if hi > lo + 1e-6:
            arr = np.clip(arr, lo, hi)
    if mode == "minmax_window25":
        vmin = float(np.min(arr))
        vmax = float(np.max(arr))
        denom = max(float(vmax - vmin), 1e-6)
        out = ((arr - np.float32(vmin)) / np.float32(denom)) * np.float32(5.0) - np.float32(2.5)
        return np.ascontiguousarray(np.clip(out, -2.5, 2.5), dtype=np.float32)
    mean = float(np.mean(arr))
    std = max(float(np.std(arr)), 1e-6)
    return np.ascontiguousarray((arr - np.float32(mean)) / np.float32(std), dtype=np.float32)


def _canonical_synapse_case_id(raw_entry: str) -> str:
    txt = str(raw_entry).strip()
    if not txt:
        return ""
    token = txt.split()[0]
    p = Path(token)
    stem = p.name
    if stem.endswith(".h5"):
        stem = stem[:-3]
    elif stem.endswith(".nii.gz"):
        stem = stem[:-7]
    elif stem.endswith(".nii"):
        stem = stem[:-4]
    elif stem.endswith(".npy"):
        stem = stem[:-4]
    return stem


def _read_split_entries(split_file: Path) -> list[str]:
    if not split_file.is_file():
        raise FileNotFoundError(f"Split file not found: {split_file}")
    items: list[str] = []
    seen: set[str] = set()
    for raw in split_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        cid = _canonical_synapse_case_id(line)
        if cid and cid not in seen:
            seen.add(cid)
            items.append(cid)
    return items


def resolve_synapse_h5_path(data_root: str | Path, case_id: str) -> Path:
    """Resolve clean raw `.h5` volume path for a Synapse case ID."""
    root = Path(data_root)
    cid = _canonical_synapse_case_id(case_id)
    candidates = [
        root / f"{cid}.h5",
        root / "Synapse" / f"{cid}.h5",
        root / "train" / f"{cid}.h5",
        root / "val" / f"{cid}.h5",
        root / "test" / f"{cid}.h5",
        root / f"{cid}.nii.gz.h5",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    matches = sorted(root.glob(f"**/{cid}.h5"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Synapse .h5 volume for '{case_id}' not found under {root}")


def _discover_synapse_h5_cases(data_root: Path) -> list[str]:
    direct = sorted(data_root.glob("*.h5"))
    if direct:
        return [_canonical_synapse_case_id(p.name) for p in direct]
    sub_syn = sorted((data_root / "Synapse").glob("*.h5")) if (data_root / "Synapse").is_dir() else []
    if sub_syn:
        return [_canonical_synapse_case_id(p.name) for p in sub_syn]
    nested = sorted(data_root.glob("**/*.h5"))
    seen: set[str] = set()
    out: list[str] = []
    for p in nested:
        cid = _canonical_synapse_case_id(p.name)
        if cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


class SynapseStandardDataset:
    """
    Picklable, worker-safe lazy reader for Synapse-30 raw `.h5` volumes (`["image", "label"]`).
    Strictly never reads `label` when `is_unlabeled=True`.
    """

    def __init__(
        self,
        data_root: str | Path,
        case_ids: Sequence[str],
        *,
        is_unlabeled: bool = False,
        index_foreground: bool = True,
        intensity_norm: str = "zscore",
        exclude_class_ids: Sequence[int] = (),
        cache_in_memory: bool | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.case_ids = [_canonical_synapse_case_id(c) for c in case_ids]
        self.is_unlabeled = bool(is_unlabeled)
        self.intensity_norm = str(intensity_norm or "zscore").strip().lower()
        self.exclude_class_ids = tuple(sorted(int(c) for c in exclude_class_ids if int(c) > 0))
        self.in_channels = 1
        self._cache_in_memory = (
            bool((not self.is_unlabeled) and len(self.case_ids) <= 8)
            if cache_in_memory is None
            else bool(cache_in_memory)
        )
        self.h5_paths: dict[str, Path] = {
            cid: resolve_synapse_h5_path(self.data_root, cid) for cid in self.case_ids
        }
        self._fg_coords: dict[str, dict[int, np.ndarray]] = {}
        self._img_ram: dict[str, np.ndarray] = {}
        self._lbl_ram: dict[str, np.ndarray] = {}

        if not self.is_unlabeled and index_foreground:
            for cid in self.case_ids:
                img_arr, lbl_arr = self._read_h5_arrays(cid, read_label=True)
                assert lbl_arr is not None
                fg_map: dict[int, np.ndarray] = {}
                for cls_id in range(1, 14):
                    if cls_id in self.exclude_class_ids:
                        continue
                    coords = np.argwhere(lbl_arr == cls_id).astype(np.int32)
                    if coords.shape[0] > 0:
                        fg_map[cls_id] = coords
                self._fg_coords[cid] = fg_map
                if self._cache_in_memory:
                    self._img_ram[cid] = img_arr
                    self._lbl_ram[cid] = lbl_arr

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        # Avoid shipping large volume RAM caches across spawned DataLoader worker pipes
        state["_img_ram"] = {}
        state["_lbl_ram"] = {}
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._img_ram = {}
        self._lbl_ram = {}

    def __len__(self) -> int:
        return len(self.case_ids)

    def get_spacing_mm(self, case_id: str) -> tuple[float, float, float]:
        _ = case_id
        return SYNAPSE_SPACING_VOXELS

    def _remap_excluded_labels(self, lbl_arr: np.ndarray) -> np.ndarray:
        arr = np.rint(lbl_arr).astype(np.int16) if np.issubdtype(lbl_arr.dtype, np.floating) else lbl_arr.astype(np.int16, copy=True)
        for ex_id in self.exclude_class_ids:
            arr[arr == ex_id] = 0
        arr[arr < 0] = 0
        arr[arr > 13] = 0
        return np.ascontiguousarray(arr, dtype=np.int16)

    def _read_h5_arrays(
        self, case_id: str, *, read_label: bool
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if read_label and self.is_unlabeled:
            raise RuntimeError("Refusing to read ground-truth label from unlabeled Synapse dataset")
        if case_id in self._img_ram and (not read_label or case_id in self._lbl_ram):
            return self._img_ram[case_id], (self._lbl_ram[case_id] if read_label else None)

        path = self.h5_paths[case_id]
        with h5py.File(str(path), "r") as hf:
            img_raw = _squeeze_3d(np.asarray(hf["image"][:]))
            img_norm = normalize_synapse_intensity(img_raw, self.intensity_norm)
            if not read_label:
                return img_norm, None
            lbl_raw = _squeeze_3d(np.asarray(hf["label"][:]))
            lbl_clean = self._remap_excluded_labels(lbl_raw)
            return img_norm, lbl_clean

    def eligible_foreground_classes(self, case_id: str) -> list[int]:
        if self.is_unlabeled:
            return []
        return sorted(self._fg_coords.get(case_id, {}).keys())

    def sample_patch(
        self,
        case_id: str,
        patch_size: tuple[int, int, int] = (96, 96, 64),
        rng: np.random.RandomState | None = None,
        force_fg: bool = True,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        rng = rng if rng is not None else np.random.RandomState(1234)
        read_lbl = not self.is_unlabeled
        img_arr, lbl_arr = self._read_h5_arrays(case_id, read_label=read_lbl)

        center_vox: np.ndarray | None = None
        if read_lbl and force_fg:
            fg_map = self._fg_coords.get(case_id, {})
            if fg_map:
                if target_class is not None and int(target_class) in fg_map:
                    chosen_cls = int(target_class)
                else:
                    chosen_cls = int(rng.choice(sorted(fg_map.keys())))
                coords = fg_map[chosen_cls]
                center_vox = coords[int(rng.randint(0, coords.shape[0]))]

        shape = img_arr.shape
        if center_vox is not None:
            center = (int(center_vox[0]), int(center_vox[1]), int(center_vox[2]))
        else:
            center = (
                int(rng.randint(0, max(1, shape[0]))),
                int(rng.randint(0, max(1, shape[1]))),
                int(rng.randint(0, max(1, shape[2]))),
            )

        img_patch = _extract_patch_from_mmap(
            img_arr,
            center,
            patch_size=patch_size,
            dtype=np.float32,
            pad_value=0.0,
        )
        if self.is_unlabeled:
            return img_patch, None
        assert lbl_arr is not None
        lbl_patch = _extract_patch_from_mmap(
            lbl_arr,
            center,
            patch_size=patch_size,
            dtype=np.int16,
            pad_value=0.0,
        )
        return img_patch, np.ascontiguousarray(lbl_patch, dtype=np.int16)

    def load_full_case(self, idx: int) -> tuple[str, str, np.ndarray, np.ndarray | None]:
        cid = self.case_ids[int(idx)]
        pid = extract_patient_id(cid)
        img_arr, lbl_arr = self._read_h5_arrays(cid, read_label=not self.is_unlabeled)
        return cid, pid, img_arr, lbl_arr


def _assert_synapse_four_way_disjoint(manifest: dict[str, Any]) -> None:
    assert_amos_four_way_disjointness(manifest)


def load_synapse_standard_manifest(
    data_root: str | Path,
    *,
    protocol: str = "synapse_prealign_20p_20_4_6",
    splits_dir: str | Path | None = None,
    split_seed: int = 1234,
    verify_files: bool = True,
    allow_nonstandard_counts: bool = False,
) -> dict[str, Any]:
    """
    Build verified 4-way disjoint manifest for standard Synapse-30 20% SSL protocols:
      - `synapse_prealign_20p_20_4_6`: 4 labeled + 16 unlabeled (=20 train), 4 control_dev, 6 sealed_test.
      - `synapse_dhc_20p_18_12`: 4 labeled + 14 unlabeled (=18 train), 0 control_dev (LFQE), 12 sealed_test.
    """
    proto = str(protocol or "synapse_prealign_20p_20_4_6").strip().lower()
    if proto not in SUPPORTED_SYNAPSE_PROTOCOLS:
        raise ValueError(
            f"Unsupported Synapse protocol '{protocol}', expected one of {SUPPORTED_SYNAPSE_PROTOCOLS}"
        )
    d_root = Path(data_root)
    s_dir = Path(splits_dir) if splits_dir is not None else None

    if s_dir is not None and s_dir.is_dir():
        l_file = s_dir / "labeled_20p.txt"
        u_file = s_dir / "unlabeled_20p.txt"
        t_file = s_dir / "train.txt"
        v_file = s_dir / "val.txt"
        if not v_file.is_file() and (s_dir / "eval.txt").is_file():
            v_file = s_dir / "eval.txt"
        test_file = s_dir / "test.txt"

        if l_file.is_file() and u_file.is_file():
            labeled_cases = _read_split_entries(l_file)
            unlabeled_cases = _read_split_entries(u_file)
            if t_file.is_file():
                train_cases = _read_split_entries(t_file)
                if set(labeled_cases) | set(unlabeled_cases) != set(train_cases):
                    raise ValueError(
                        f"labeled_20p + unlabeled_20p mismatch with train.txt in {s_dir}"
                    )
        elif t_file.is_file():
            train_cases = _read_split_entries(t_file)
            rng = np.random.RandomState(int(split_seed))
            perm = [train_cases[int(i)] for i in rng.permutation(len(train_cases))]
            n_l = 4 if len(perm) >= 4 else max(1, len(perm) // 5)
            labeled_cases = sorted(perm[:n_l])
            unlabeled_cases = [c for c in train_cases if c not in set(labeled_cases)]
        else:
            raise FileNotFoundError(
                f"Expected train.txt or labeled_20p.txt/unlabeled_20p.txt inside {s_dir}"
            )

        control_dev_cases = _read_split_entries(v_file) if v_file.is_file() else []
        sealed_test_cases = _read_split_entries(test_file) if test_file.is_file() else []
        if proto == "synapse_dhc_20p_18_12":
            control_dev_cases = []
    else:
        discovered = sorted(_discover_synapse_h5_cases(d_root))
        if not discovered:
            raise FileNotFoundError(f"No Synapse .h5 files found under {d_root}")
        rng = np.random.RandomState(int(split_seed))
        perm = [discovered[int(i)] for i in rng.permutation(len(discovered))]
        if proto == "synapse_dhc_20p_18_12":
            n_l, n_u, n_v = 4, 14, 0
        else:
            n_l, n_u, n_v = 4, 16, 4
        if len(perm) >= (n_l + n_u + n_v + 1):
            labeled_cases = sorted(perm[:n_l])
            unlabeled_cases = sorted(perm[n_l : n_l + n_u])
            control_dev_cases = sorted(perm[n_l + n_u : n_l + n_u + n_v])
            sealed_test_cases = sorted(perm[n_l + n_u + n_v :])
        else:
            raise ValueError(
                f"Expected at least {n_l + n_u + n_v + 1} Synapse cases under {d_root}, found {len(perm)}"
            )

    if not allow_nonstandard_counts:
        if proto == "synapse_prealign_20p_20_4_6":
            expected = (4, 16, 4, 6)
        else:
            expected = (4, 14, 0, 12)
        actual = (
            len(labeled_cases),
            len(unlabeled_cases),
            len(control_dev_cases),
            len(sealed_test_cases),
        )
        if actual != expected:
            raise ValueError(
                f"Synapse protocol '{proto}' expected (labeled, unlabeled, control_dev, sealed_test)={expected}, "
                f"got {actual}"
            )

    manifest: dict[str, Any] = {
        "dataset_name": "Synapse",
        "protocol": proto,
        "split_tag": "20p",
        "data_root": str(d_root),
        "splits_dir": str(s_dir) if s_dir is not None else None,
        "labeled_cases": list(labeled_cases),
        "unlabeled_cases": list(unlabeled_cases),
        "control_dev_cases": list(control_dev_cases),
        "sealed_test_cases": list(sealed_test_cases),
        "labeled_patients": [extract_patient_id(c) for c in labeled_cases],
        "unlabeled_patients": [extract_patient_id(c) for c in unlabeled_cases],
        "control_dev_patients": [extract_patient_id(c) for c in control_dev_cases],
        "sealed_test_patients": [extract_patient_id(c) for c in sealed_test_cases],
        "spacing_mm": list(SYNAPSE_SPACING_VOXELS),
        "class_names": dict(SYNAPSE_13_CLASS_NAMES),
        "synapse8_classes": list(SYNAPSE_8_CLASSES),
    }
    _assert_synapse_four_way_disjoint(manifest)

    if verify_files:
        for cid in labeled_cases + control_dev_cases + sealed_test_cases + unlabeled_cases:
            resolve_synapse_h5_path(d_root, cid)

    canonical = json.dumps(
        {
            "protocol": proto,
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


def _discover_amos_cases_from_root(data_root: Path) -> tuple[list[str], list[str]]:
    """Discover AMOS `.npy` cases under `imagesTr`/`imagesVa` or flat `*_image.npy` directories."""
    tr_dir = data_root / "imagesTr"
    va_dir = data_root / "imagesVa"
    if tr_dir.is_dir() and va_dir.is_dir():
        tr_cases = sorted(
            p.name.replace("_image.npy", "").replace(".npy", "")
            for p in tr_dir.glob("*.npy")
            if not p.name.endswith("_label.npy")
        )
        va_cases = sorted(
            p.name.replace("_image.npy", "").replace(".npy", "")
            for p in va_dir.glob("*.npy")
            if not p.name.endswith("_label.npy")
        )
        return tr_cases, va_cases

    flat_imgs = sorted(
        p.name.replace("_image.npy", "")
        for p in data_root.glob("*_image.npy")
    )
    if not flat_imgs:
        flat_imgs = sorted(
            p.name.replace("_image.npy", "").replace(".npy", "")
            for p in data_root.glob("**/*_image.npy")
        )
    dedup: list[str] = []
    seen: set[str] = set()
    for cid in flat_imgs:
        if cid and cid not in seen:
            seen.add(cid)
            dedup.append(cid)
    return dedup, []


def _is_amos_ct_case(case_id: str) -> bool:
    """Return True for AMOS-22 CT Task 1 cases (numeric ID <= 500 or no numeric suffix)."""
    match = re.search(r"(\d+)$", str(case_id).strip())
    if match is None:
        return True
    return int(match.group(1)) <= 500


def load_amos22_official_200_100_5p_manifest(
    data_root: str | Path,
    *,
    splits_dir: str | Path | None = None,
    split_seed: int = 1234,
    verify_files: bool = True,
    allow_nonstandard_counts: bool = False,
    ct_only: bool = True,
) -> dict[str, Any]:
    """
    Build verified 4-way disjoint manifest for AMOS-22 Official 200/100 5% SSL (`dev0_lfqe`):
      - `labeled_cases`: 10 (5% of 200 official train pool)
      - `unlabeled_cases`: 190 (95% of 200 official train pool)
      - `control_dev_cases`: [] (strictly zero extra labeled dev volumes)
      - `sealed_test_cases`: 100 official validation volumes
    """
    d_root = Path(data_root)
    s_dir = Path(splits_dir) if splits_dir is not None else None

    labeled_cases: list[str] = []
    unlabeled_cases: list[str] = []
    sealed_test_cases: list[str] = []

    if s_dir is not None and s_dir.is_dir():
        l_file = s_dir / "labeled_5p.txt"
        u_file = s_dir / "unlabeled_5p.txt"
        t_file = s_dir / "train.txt"
        eval_file = s_dir / "eval.txt"
        val_file = s_dir / "val.txt"
        test_file = s_dir / "test.txt"

        if l_file.is_file() and u_file.is_file():
            labeled_cases = _read_split_entries(l_file)
            unlabeled_cases = _read_split_entries(u_file)
        elif t_file.is_file():
            train_cases = _read_split_entries(t_file)
            rng = np.random.RandomState(int(split_seed))
            perm = [train_cases[int(i)] for i in rng.permutation(len(train_cases))]
            n_l = 10 if len(perm) >= 200 else max(1, int(round(0.05 * len(perm))))
            labeled_cases = sorted(perm[:n_l])
            unlabeled_cases = [c for c in train_cases if c not in set(labeled_cases)]
        else:
            raise FileNotFoundError(
                f"Expected labeled_5p.txt+unlabeled_5p.txt or train.txt inside {s_dir}"
            )

        test_list = _read_split_entries(test_file) if test_file.is_file() else []
        eval_list = _read_split_entries(eval_file) if eval_file.is_file() else []
        val_list = _read_split_entries(val_file) if val_file.is_file() else []

        if len(test_list) == 100:
            sealed_test_cases = list(test_list)
        elif len(val_list) == 100 and not test_list:
            sealed_test_cases = list(val_list)
        elif test_list and eval_list and len(set(test_list) | set(eval_list)) == 100:
            seen_t: set[str] = set()
            merged: list[str] = []
            for cid in eval_list + test_list:
                if cid not in seen_t:
                    seen_t.add(cid)
                    merged.append(cid)
            sealed_test_cases = sorted(merged)
        elif test_list:
            sealed_test_cases = list(test_list)
        elif val_list:
            sealed_test_cases = list(val_list)
        else:
            raise FileNotFoundError(f"Expected test.txt or val.txt inside {s_dir}")
    else:
        tr_cases, va_cases = _discover_amos_cases_from_root(d_root)
        if ct_only:
            tr_cases = [c for c in tr_cases if _is_amos_ct_case(c)]
            va_cases = [c for c in va_cases if _is_amos_ct_case(c)]
        if tr_cases and va_cases:
            rng = np.random.RandomState(int(split_seed))
            perm = [tr_cases[int(i)] for i in rng.permutation(len(tr_cases))]
            n_l = 10 if len(perm) >= 200 else max(1, int(round(0.05 * len(perm))))
            labeled_cases = sorted(perm[:n_l])
            unlabeled_cases = sorted(c for c in tr_cases if c not in set(labeled_cases))
            sealed_test_cases = sorted(va_cases)
        elif len(tr_cases) >= 20:
            rng = np.random.RandomState(int(split_seed))
            n_test = 100 if len(tr_cases) >= 300 else max(1, len(tr_cases) // 3)
            n_train = len(tr_cases) - n_test
            perm = [tr_cases[int(i)] for i in rng.permutation(len(tr_cases))]
            train_pool = sorted(perm[:n_train])
            sealed_test_cases = sorted(perm[n_train : n_train + n_test])
            n_l = 10 if len(train_pool) >= 200 else max(1, int(round(0.05 * len(train_pool))))
            labeled_cases = sorted(train_pool[:n_l])
            unlabeled_cases = sorted(c for c in train_pool if c not in set(labeled_cases))
        else:
            raise FileNotFoundError(
                f"Could not discover AMOS-22 200/100 .npy volumes under {d_root}"
            )

    control_dev_cases: list[str] = []
    if not allow_nonstandard_counts:
        actual = (
            len(labeled_cases),
            len(unlabeled_cases),
            len(control_dev_cases),
            len(sealed_test_cases),
        )
        expected = (10, 190, 0, 100)
        if actual != expected:
            raise ValueError(
                f"AMOS-22 official 5% protocol expected (labeled, unlabeled, control_dev, sealed_test)={expected}, "
                f"got {actual}"
            )

    manifest: dict[str, Any] = {
        "dataset_name": "AMOS",
        "protocol": "amos22_official_200_100_5p",
        "split_tag": "5p",
        "data_root": str(d_root),
        "splits_dir": str(s_dir) if s_dir is not None else None,
        "labeled_cases": list(labeled_cases),
        "unlabeled_cases": list(unlabeled_cases),
        "control_dev_cases": [],
        "sealed_test_cases": list(sealed_test_cases),
        "labeled_patients": [extract_patient_id(c) for c in labeled_cases],
        "unlabeled_patients": [extract_patient_id(c) for c in unlabeled_cases],
        "control_dev_patients": [],
        "sealed_test_patients": [extract_patient_id(c) for c in sealed_test_cases],
        "spacing_mm": list(AMOS_SPACING_VOXELS),
        "class_names": dict(AMOS_CLASS_NAMES),
    }
    assert_amos_four_way_disjointness(manifest)

    if verify_files:
        for cid in labeled_cases + sealed_test_cases:
            resolve_amos_image_path(d_root, cid)
            resolve_amos_label_path(d_root, cid)
        for cid in unlabeled_cases:
            resolve_amos_image_path(d_root, cid)

    canonical = json.dumps(
        {
            "protocol": "amos22_official_200_100_5p",
            "labeled_cases": sorted(labeled_cases),
            "unlabeled_cases": sorted(unlabeled_cases),
            "control_dev_cases": [],
            "sealed_test_cases": sorted(sealed_test_cases),
        },
        sort_keys=True,
    )
    sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    manifest["split_sha256"] = sha
    manifest["ssl_split_sha256"] = sha
    return manifest


def _paint_synthetic_organ_ellipsoids(
    shape: tuple[int, int, int],
    *,
    num_fg_classes: int,
    rng: np.random.RandomState,
) -> tuple[np.ndarray, np.ndarray]:
    d, h, w = [int(v) for v in shape]
    zz, yy, xx = np.ogrid[:d, :h, :w]
    img = (rng.randn(d, h, w).astype(np.float32) * 0.2).astype(np.float32)
    lbl = np.zeros((d, h, w), dtype=np.int16)

    for cid in range(1, num_fg_classes + 1):
        cz = int(rng.randint(max(2, d // 6), max(3, d - max(2, d // 6))))
        cy = int(rng.randint(max(3, h // 6), max(4, h - max(3, h // 6))))
        cx = int(rng.randint(max(3, w // 6), max(4, w - max(3, w // 6))))
        rz = max(2, d // 6)
        ry = max(2, h // 6)
        rx = max(2, w // 6)
        mask = (
            ((zz - cz) / float(rz)) ** 2
            + ((yy - cy) / float(ry)) ** 2
            + ((xx - cx) / float(rx)) ** 2
        ) <= 1.0
        if not bool(mask.any()):
            mask[cz, cy, cx] = True
        lbl[mask] = int(cid)
        img[mask] += 0.35 + 0.12 * float(cid)

    return np.ascontiguousarray(img, dtype=np.float32), np.ascontiguousarray(lbl, dtype=np.int16)


def create_synthetic_synapse_h5_dataset(
    out_dir: str | Path,
    *,
    num_cases: int = 30,
    volume_shape: tuple[int, int, int] = (24, 32, 32),
    seed: int = 1234,
) -> Path:
    """Create a synthetic 13-organ Synapse `.h5` dataset on disk strictly for offline smoke tests."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(int(seed))
    for i in range(1, int(num_cases) + 1):
        cid = f"img{i:04d}"
        h5_path = root / f"{cid}.h5"
        if h5_path.is_file():
            continue
        img, lbl = _paint_synthetic_organ_ellipsoids(volume_shape, num_fg_classes=13, rng=rng)
        with h5py.File(str(h5_path), "w") as hf:
            hf.create_dataset("image", data=img, dtype="float32")
            hf.create_dataset("label", data=lbl, dtype="int16")
    return root


def create_synthetic_amos_npy_dataset(
    out_dir: str | Path,
    *,
    num_cases: int = 300,
    volume_shape: tuple[int, int, int] = (24, 32, 32),
    seed: int = 1234,
) -> Path:
    """Create a synthetic 15-organ AMOS `.npy` dataset on disk strictly for offline smoke tests."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(int(seed))
    for i in range(1, int(num_cases) + 1):
        cid = f"amos_{i:04d}"
        img_p = root / f"{cid}_image.npy"
        lbl_p = root / f"{cid}_label.npy"
        if img_p.is_file() and lbl_p.is_file():
            continue
        img, lbl = _paint_synthetic_organ_ellipsoids(volume_shape, num_fg_classes=15, rng=rng)
        np.save(str(img_p), img)
        np.save(str(lbl_p), lbl)
    return root


__all__ = [
    "SUPPORTED_SYNAPSE_NORMS",
    "SUPPORTED_SYNAPSE_PROTOCOLS",
    "SYNAPSE_13_CLASS_ID_TO_NAME",
    "SYNAPSE_13_CLASS_NAMES",
    "SYNAPSE_13_LABELS",
    "SYNAPSE_8_CLASSES",
    "SYNAPSE_SPACING_VOXELS",
    "SynapseStandardDataset",
    "create_synthetic_amos_npy_dataset",
    "create_synthetic_synapse_h5_dataset",
    "load_amos22_official_200_100_5p_manifest",
    "load_synapse_standard_manifest",
    "normalize_synapse_intensity",
    "resolve_synapse_h5_path",
]
