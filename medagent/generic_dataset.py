"""Format- and modality-agnostic 2D/3D dataset & manifest loader for MedAgent v4."""

from __future__ import annotations

from collections import OrderedDict
import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np

from medagent.metrics import extract_patient_id

VALID_NORMALIZATIONS = ("auto", "zscore", "ct_soft_tissue", "minmax", "none")

_SPLIT_ALIASES: dict[str, str] = {
    "labeled": "labeled",
    "train": "labeled",
    "train_labeled": "labeled",
    "unlabeled": "unlabeled",
    "train_unlabeled": "unlabeled",
    "control_dev": "control_dev",
    "dev": "control_dev",
    "val": "control_dev",
    "validation": "control_dev",
    "eval": "control_dev",
    "sealed_test": "sealed_test",
    "test": "sealed_test",
}

_CANONICAL_SPLITS: tuple[str, ...] = ("labeled", "unlabeled", "control_dev", "sealed_test")


def _normalize_split_name(raw_split: str) -> str:
    key = str(raw_split or "").strip().lower()
    if key in _SPLIT_ALIASES:
        return _SPLIT_ALIASES[key]
    raise ValueError(
        f"Unsupported split '{raw_split}'; expected one of {_CANONICAL_SPLITS}"
    )


def _split_multi_paths(raw_image: Any) -> list[str]:
    if isinstance(raw_image, (list, tuple)):
        items = [str(x).strip() for x in raw_image if str(x).strip()]
    else:
        text = str(raw_image or "").strip()
        if not text:
            items = []
        else:
            items = [part.strip() for part in re.split(r"[;|]", text) if part.strip()]
    if not items:
        raise ValueError(f"Empty image path specification: {raw_image!r}")
    return items


def _resolve_manifest_path(raw_path: str, base_dir: Path) -> Path:
    p = Path(raw_path.strip())
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def _parse_spacing_mm(raw_spacing: Any) -> list[float] | None:
    if raw_spacing is None:
        return None
    if isinstance(raw_spacing, (list, tuple)):
        vals = [float(x) for x in raw_spacing]
        return vals if vals else None
    text = str(raw_spacing).strip()
    if not text:
        return None
    text = text.strip("[]()")
    parts = [p.strip() for p in re.split(r"[;|,\s]+", text) if p.strip()]
    if not parts:
        return None
    return [float(p) for p in parts]


def _normalize_case_record(
    raw: dict[str, Any],
    split: str,
    base_dir: Path,
) -> dict[str, Any]:
    cid = str(raw.get("case_id") or "").strip()
    if not cid:
        raise ValueError(f"Manifest record in split '{split}' is missing 'case_id': {raw!r}")
    pid = str(raw.get("patient_id") or "").strip() or extract_patient_id(cid)
    raw_img = raw.get("image") if raw.get("image") is not None else raw.get("images")
    if raw_img is None:
        raw_img = raw.get("image_path")
    img_tokens = _split_multi_paths(raw_img)
    resolved_imgs = [str(_resolve_manifest_path(tok, base_dir)) for tok in img_tokens]
    image_field: str | list[str] = resolved_imgs[0] if len(resolved_imgs) == 1 else resolved_imgs

    # Strict unlabeled isolation: NEVER resolve, inspect, or carry label paths for unlabeled split.
    if split == "unlabeled":
        label_field: str | None = None
    else:
        raw_lbl = raw.get("label") if raw.get("label") is not None else raw.get("label_path")
        lbl_str = str(raw_lbl).strip() if raw_lbl is not None else ""
        label_field = str(_resolve_manifest_path(lbl_str, base_dir)) if lbl_str else None

    spacing = _parse_spacing_mm(raw.get("spacing_mm"))
    return {
        "case_id": cid,
        "patient_id": pid,
        "split": split,
        "image": image_field,
        "label": label_field,
        "spacing_mm": spacing,
    }


def _assert_four_way_disjointness(split_records: dict[str, list[dict[str, Any]]]) -> None:
    non_empty = [sp for sp in _CANONICAL_SPLITS if split_records.get(sp)]
    case_sets: dict[str, set[str]] = {}
    patient_sets: dict[str, set[str]] = {}
    for sp in non_empty:
        seen_c: set[str] = set()
        pids: set[str] = set()
        for rec in split_records[sp]:
            cid = rec["case_id"]
            if cid in seen_c:
                raise ValueError(f"Duplicate case_id '{cid}' inside split '{sp}'")
            seen_c.add(cid)
            pids.add(rec["patient_id"])
        case_sets[sp] = seen_c
        patient_sets[sp] = pids

    for i in range(len(non_empty)):
        for j in range(i + 1, len(non_empty)):
            a, b = non_empty[i], non_empty[j]
            c_ov = case_sets[a] & case_sets[b]
            if c_ov:
                raise ValueError(
                    f"Split leakage detected on case_id between '{a}' and '{b}': {sorted(c_ov)[:10]}"
                )
            p_ov = patient_sets[a] & patient_sets[b]
            if p_ov:
                raise ValueError(
                    f"Split leakage detected on patient_id between '{a}' and '{b}': {sorted(p_ov)[:10]}"
                )


def load_generic_manifest(
    manifest_path: str | Path,
    verify_files: bool = True,
) -> dict[str, Any]:
    """
    Parse a generic JSON or CSV dataset manifest, resolve relative paths against
    `manifest_path.parent`, enforce 4-way zero overlap on `case_id` and `patient_id`,
    and compute `split_sha256`. NEVER inspects or touches `label` for unlabeled cases.
    """
    mpath = Path(manifest_path).resolve()
    if not mpath.is_file():
        raise FileNotFoundError(f"Manifest file not found: {mpath}")
    base_dir = mpath.parent

    split_records: dict[str, list[dict[str, Any]]] = {sp: [] for sp in _CANONICAL_SPLITS}
    meta: dict[str, Any] = {}

    if mpath.suffix.lower() == ".csv":
        with mpath.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if not row or not any(str(v or "").strip() for v in row.values()):
                    continue
                sp = _normalize_split_name(str(row.get("split", "")))
                rec = _normalize_case_record(dict(row), sp, base_dir)
                split_records[sp].append(rec)
    else:
        payload = json.loads(mpath.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON object in manifest {mpath}")
        meta = {
            k: v
            for k, v in payload.items()
            if k
            not in (
                "cases",
                "labeled",
                "unlabeled",
                "control_dev",
                "sealed_test",
                "labeled_cases",
                "unlabeled_cases",
                "control_dev_cases",
                "sealed_test_cases",
            )
        }
        if "cases" in payload and isinstance(payload["cases"], list):
            for item in payload["cases"]:
                sp = _normalize_split_name(str(item.get("split", "")))
                split_records[sp].append(_normalize_case_record(dict(item), sp, base_dir))
        else:
            for raw_key, canonical_sp in (
                ("labeled", "labeled"),
                ("labeled_cases", "labeled"),
                ("train", "labeled"),
                ("unlabeled", "unlabeled"),
                ("unlabeled_cases", "unlabeled"),
                ("control_dev", "control_dev"),
                ("control_dev_cases", "control_dev"),
                ("dev", "control_dev"),
                ("val", "control_dev"),
                ("sealed_test", "sealed_test"),
                ("sealed_test_cases", "sealed_test"),
                ("test", "sealed_test"),
            ):
                entries = payload.get(raw_key)
                if isinstance(entries, list):
                    for item in entries:
                        if isinstance(item, dict):
                            split_records[canonical_sp].append(
                                _normalize_case_record(dict(item), canonical_sp, base_dir)
                            )

    _assert_four_way_disjointness(split_records)

    if verify_files:
        for sp in _CANONICAL_SPLITS:
            for rec in split_records[sp]:
                imgs = rec["image"] if isinstance(rec["image"], list) else [rec["image"]]
                for img_p in imgs:
                    if not Path(img_p).is_file():
                        raise FileNotFoundError(
                            f"Missing image file for split '{sp}', case '{rec['case_id']}': {img_p}"
                        )
                if sp != "unlabeled":
                    lbl_p = rec.get("label")
                    if not lbl_p or not Path(lbl_p).is_file():
                        raise FileNotFoundError(
                            f"Missing label file for split '{sp}', case '{rec['case_id']}': {lbl_p}"
                        )

    inferred_in_ch = meta.get("in_channels")
    if inferred_in_ch is None:
        inferred_in_ch = 1
        for sp in _CANONICAL_SPLITS:
            if split_records[sp]:
                first_img = split_records[sp][0]["image"]
                if isinstance(first_img, list):
                    inferred_in_ch = len(first_img)
                break

    canonical = json.dumps(
        {
            sp: sorted((r["case_id"], r["patient_id"]) for r in split_records[sp])
            for sp in _CANONICAL_SPLITS
        },
        sort_keys=True,
    )
    split_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    out: dict[str, Any] = {
        "manifest_path": str(mpath),
        "base_dir": str(base_dir),
        "dataset_name": str(meta.get("dataset_name") or mpath.stem),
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
        "class_names": meta.get("class_names"),
        "spacing_mm": meta.get("spacing_mm"),
        "in_channels": int(inferred_in_ch),
        "normalization": meta.get("normalization", "auto"),
        "spatial_dims": meta.get("spatial_dims"),
        "split_sha256": split_sha256,
    }
    return out


def _is_nifti_path(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".nii.gz") or name.endswith(".nii")


def _is_sitk_path(path: Path) -> bool:
    return path.suffix.lower() in (".mha", ".mhd", ".nrrd")


def _is_2d_image_path(path: Path) -> bool:
    return path.suffix.lower() in (".png", ".tif", ".tiff", ".jpg", ".jpeg")


def _read_array_file(
    path: Path,
    *,
    is_label: bool = False,
    mmap_npy: bool = False,
) -> tuple[np.ndarray, tuple[float, ...] | None, bool]:
    """Read an array from .npy, .npz, .nii/.nii.gz, .mha/.mhd/.nrrd, or 2D .png/.tif/.jpg."""
    sfx = path.suffix.lower()
    if sfx == ".npy":
        arr = np.load(str(path), mmap_mode="r" if mmap_npy else None, allow_pickle=False)
        return arr, None, False
    if sfx == ".npz":
        with np.load(str(path), allow_pickle=False) as npz:
            pref = (
                ("label", "lbl", "mask", "seg", "y", "arr_0")
                if is_label
                else ("image", "img", "data", "volume", "x", "arr_0")
            )
            chosen_key = next((k for k in pref if k in npz.files), npz.files[0])
            arr = np.array(npz[chosen_key], copy=True)
        return arr, None, False
    if _is_nifti_path(path):
        try:
            import nibabel as nib
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                f"nibabel is required to load NIfTI file '{path}'. Install with `pip install nibabel`."
            ) from exc
        nii = nib.load(str(path))
        arr = np.asarray(nii.dataobj)
        zooms = tuple(float(z) for z in nii.header.get_zooms())
        return arr, zooms, False
    if _is_sitk_path(path):
        try:
            import SimpleITK as sitk
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                f"SimpleITK is required to load '{path}'. Install with `pip install SimpleITK`."
            ) from exc
        img = sitk.ReadImage(str(path))
        arr = sitk.GetArrayFromImage(img)
        sp = tuple(float(s) for s in img.GetSpacing())[::-1]
        return arr, sp, False
    if _is_2d_image_path(path):
        try:
            from PIL import Image

            with Image.open(path) as im:
                arr = np.asarray(im)
        except ImportError:
            try:
                import imageio.v3 as iio

                arr = np.asarray(iio.imread(path))
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    f"Pillow or imageio is required to load 2D image '{path}'."
                ) from exc
        return arr, None, True
    raise ValueError(f"Unsupported medical image/volume file format: {path}")


def _canonicalize_image_channels_first(
    arr: np.ndarray,
    *,
    is_2d_file: bool,
    spatial_dims_hint: int | None = None,
    expected_in_channels: int | None = None,
) -> tuple[np.ndarray, int]:
    """
    Canonicalize an image array to `(D, H, W)` / `(C, D, H, W)` (3D) or `(H, W)` / `(C, H, W)` (2D),
    returning `(canonical_array, spatial_dims)`.
    """
    if arr.ndim == 2:
        return arr, 2

    if arr.ndim == 3:
        if is_2d_file:
            # PIL / imageio loads 2D multi-channel images as (H, W, C)
            if arr.shape[-1] == 1:
                return arr[..., 0], 2
            return np.transpose(arr, (2, 0, 1)), 2
        if spatial_dims_hint == 2:
            if expected_in_channels is not None:
                if arr.shape[0] == expected_in_channels:
                    return (arr[0] if arr.shape[0] == 1 else arr), 2
                if arr.shape[-1] == expected_in_channels:
                    ch_first = np.transpose(arr, (2, 0, 1))
                    return (ch_first[0] if ch_first.shape[0] == 1 else ch_first), 2
            if arr.shape[-1] <= 16 and arr.shape[0] > 16 and arr.shape[1] > 16:
                ch_first = np.transpose(arr, (2, 0, 1))
                return (ch_first[0] if ch_first.shape[0] == 1 else ch_first), 2
            if arr.shape[0] == 1:
                return arr[0], 2
            return arr, 2
        # Default 3D single-channel volume (D, H, W)
        return arr, 3

    if arr.ndim == 4:
        if expected_in_channels is not None:
            if arr.shape[0] == expected_in_channels:
                return (arr[0] if arr.shape[0] == 1 else arr), 3
            if arr.shape[-1] == expected_in_channels:
                ch_first = np.transpose(arr, (3, 0, 1, 2))
                return (ch_first[0] if ch_first.shape[0] == 1 else ch_first), 3
        if arr.shape[0] <= 16 and arr.shape[-1] > 16:
            return (arr[0] if arr.shape[0] == 1 else arr), 3
        if arr.shape[-1] <= 16 and arr.shape[0] > 16:
            ch_first = np.transpose(arr, (3, 0, 1, 2))
            return (ch_first[0] if ch_first.shape[0] == 1 else ch_first), 3
        return (arr[0] if arr.shape[0] == 1 else arr), 3

    raise ValueError(f"Expected 2D, 3D, or 4D image array, got shape {arr.shape}")


def _canonicalize_label_array(arr: np.ndarray, spatial_dims: int) -> np.ndarray:
    if spatial_dims == 2:
        if arr.ndim == 2:
            return arr
        if arr.ndim == 3:
            if arr.shape[0] == 1:
                return arr[0]
            if arr.shape[-1] in (1, 3, 4):
                return arr[..., 0]
        raise ValueError(f"Expected 2D label mask, got shape {arr.shape}")

    if arr.ndim == 3:
        return arr
    if arr.ndim == 4:
        if arr.shape[0] == 1:
            return arr[0]
        if arr.shape[-1] == 1:
            return arr[..., 0]
    raise ValueError(f"Expected 3D label volume, got shape {arr.shape}")


def _compute_channel_norm_spec(arr_2d_or_3d: np.ndarray, mode: str) -> tuple[str, tuple[float, ...]]:
    """Compute per-channel normalization specification without copying huge memmaps."""
    if mode not in VALID_NORMALIZATIONS:
        raise ValueError(f"Unsupported normalization '{mode}'; expected one of {VALID_NORMALIZATIONS}")
    if mode == "none":
        return ("none", ())
    if mode == "ct_soft_tissue":
        return ("clip_z", (-175.0, 250.0, 37.5, 85.0))

    if arr_2d_or_3d.size <= 131072:
        sub = np.asarray(arr_2d_or_3d, dtype=np.float32)
    elif arr_2d_or_3d.ndim == 3:
        sub = np.asarray(arr_2d_or_3d[::4, ::4, ::4], dtype=np.float32)
    else:
        sub = np.asarray(arr_2d_or_3d[::2, ::2], dtype=np.float32)
    if sub.size < 16:
        sub = np.asarray(arr_2d_or_3d, dtype=np.float32)

    if mode == "minmax":
        lo = float(np.min(sub))
        hi = float(np.max(sub))
        if hi - lo <= 1e-6:
            return ("zero", ())
        return ("minmax", (lo, hi - lo))

    if mode == "zscore":
        mean = float(np.mean(sub))
        std = max(float(np.std(sub)), 1e-5)
        return ("zscore", (mean, std))

    # mode == "auto"
    vmin = float(np.min(sub))
    vmax = float(np.max(sub))
    if vmin < -200.0:
        return ("clip_z", (-175.0, 250.0, 37.5, 85.0))
    if vmax > 20.0:
        nz = sub[sub > 0]
        if nz.size < 100:
            nz = sub.reshape(-1)
        lo, hi = np.percentile(nz, [0.5, 99.5])
        clipped = np.clip(nz, lo, hi)
        return (
            "clip_z",
            (float(lo), float(hi), float(clipped.mean()), max(float(clipped.std()), 1e-5)),
        )
    return ("none", ())


def _apply_channel_norm_spec(ch: np.ndarray, spec: tuple[str, tuple[float, ...]]) -> np.ndarray:
    kind, params = spec
    arr = np.asarray(ch, dtype=np.float32)
    if kind == "none":
        return arr
    if kind == "zero":
        return np.zeros_like(arr, dtype=np.float32)
    if kind == "minmax":
        lo, span = params
        return ((arr - lo) / span).astype(np.float32, copy=False)
    if kind == "zscore":
        mean, std = params
        return ((arr - mean) / std).astype(np.float32, copy=False)
    if kind == "clip_z":
        lo, hi, mean, std = params
        return ((np.clip(arr, lo, hi) - mean) / std).astype(np.float32, copy=False)
    raise ValueError(f"Unknown norm spec kind: {kind}")


def _extract_spatial_patch(
    arr: np.ndarray,
    center: tuple[int, ...],
    patch_size: tuple[int, ...],
    has_channels: bool,
    dtype: Any,
    pad_value: float | Sequence[float] = 0.0,
) -> np.ndarray:
    """Slice a 2D or 3D spatial patch (optionally leading channel dim C) centered near `center`."""
    spatial_ndim = len(patch_size)
    spatial_shape = arr.shape[1:] if has_channels else arr.shape
    starts: list[int] = []
    stops: list[int] = []
    pads: list[tuple[int, int]] = []
    for dim_sz, p_sz, ctr in zip(spatial_shape, patch_size, center):
        if dim_sz <= p_sz:
            starts.append(0)
            stops.append(int(dim_sz))
            pad_total = int(p_sz) - int(dim_sz)
            pads.append((pad_total // 2, pad_total - pad_total // 2))
        else:
            s0 = max(0, min(int(dim_sz) - int(p_sz), int(ctr) - int(p_sz) // 2))
            starts.append(s0)
            stops.append(s0 + int(p_sz))
            pads.append((0, 0))

    spatial_slices = tuple(slice(s0, s1) for s0, s1 in zip(starts, stops))
    if has_channels:
        crop = np.array(arr[(slice(None),) + spatial_slices], dtype=dtype, copy=True)
        if any(p != (0, 0) for p in pads):
            if isinstance(pad_value, Sequence) and not isinstance(pad_value, (str, bytes)):
                out_shape = (crop.shape[0],) + tuple(int(v) for v in patch_size)
                out = np.empty(out_shape, dtype=dtype)
                for c_idx in range(crop.shape[0]):
                    pv = float(pad_value[c_idx]) if c_idx < len(pad_value) else 0.0
                    out[c_idx] = np.pad(
                        crop[c_idx], pads, mode="constant", constant_values=pv
                    )
                return out
            return np.pad(
                crop,
                [(0, 0)] + pads,
                mode="constant",
                constant_values=float(pad_value) if not isinstance(pad_value, Sequence) else 0.0,
            )
        return crop

    crop = np.array(arr[spatial_slices], dtype=dtype, copy=True)
    if any(p != (0, 0) for p in pads):
        pv = (
            float(pad_value[0])
            if isinstance(pad_value, Sequence) and not isinstance(pad_value, (str, bytes))
            else float(pad_value)
        )
        crop = np.pad(crop, pads, mode="constant", constant_values=pv)
    return crop


class GenericVolumeDataset:
    """
    Format- and modality-agnostic 2D/3D segmentation dataset supporting `.npy`, `.npz`,
    `.nii`/`.nii.gz`, `.mha`/`.mhd`/`.nrrd` (optional SimpleITK), and 2D `.png`/`.tif`/`.jpg`
    (optional PIL/imageio), multi-channel stacking, per-channel normalization, and strict
    `is_unlabeled=True` isolation (never resolves, checks, or opens label paths).
    """

    def __init__(
        self,
        cases: Sequence[dict[str, Any]],
        *,
        is_unlabeled: bool = False,
        index_foreground: bool = True,
        normalization: str = "auto",
        cache_in_memory: bool | None = None,
        default_spacing_mm: Sequence[float] | None = None,
        spatial_dims: int | None = None,
        in_channels: int | None = None,
        max_open_mmaps: int = 32,
    ) -> None:
        if normalization not in VALID_NORMALIZATIONS:
            raise ValueError(
                f"Unsupported normalization '{normalization}'; expected one of {VALID_NORMALIZATIONS}"
            )
        self.records: list[dict[str, Any]] = [dict(c) for c in cases]
        self.case_ids: list[str] = [str(r["case_id"]) for r in self.records]
        self._records_by_id: dict[str, dict[str, Any]] = {
            str(r["case_id"]): r for r in self.records
        }
        self.is_unlabeled = bool(is_unlabeled)
        self.normalization = str(normalization)
        self.max_open_mmaps = max(0, int(max_open_mmaps))
        self._cache_in_memory = (
            bool((not self.is_unlabeled) and len(self.records) <= 32)
            if cache_in_memory is None
            else bool(cache_in_memory)
        )

        self.image_paths: dict[str, list[Path]] = {}
        # Strict unlabeled guarantee: label_paths remains empty when is_unlabeled=True
        self.label_paths: dict[str, Path] = {}
        self._spacing_by_case: dict[str, tuple[float, ...]] = {}
        self._norm_specs: dict[str, list[tuple[str, tuple[float, ...]]]] = {}
        self._fg_coords: dict[str, dict[int, np.ndarray]] = {}
        self._img_ram: dict[str, np.ndarray] = {}
        self._lbl_ram: dict[str, np.ndarray] = {}
        self._raw_cache: OrderedDict[str, tuple[np.ndarray, int]] = OrderedDict()

        self._spatial_dims_hint: int | None = int(spatial_dims) if spatial_dims is not None else None
        self._in_channels_hint: int | None = int(in_channels) if in_channels is not None else None
        self._default_spacing_mm = (
            tuple(float(v) for v in default_spacing_mm)
            if default_spacing_mm is not None
            else None
        )

        inferred_spatial_dims: int | None = self._spatial_dims_hint
        inferred_in_channels: int | None = self._in_channels_hint

        for rec in self.records:
            cid = str(rec["case_id"])
            raw_img = rec["image"]
            if isinstance(raw_img, (list, tuple)):
                paths = [Path(p) for p in raw_img]
            else:
                paths = [Path(p) for p in _split_multi_paths(raw_img)]
            self.image_paths[cid] = paths

            rec_sp = _parse_spacing_mm(rec.get("spacing_mm"))
            hint_dims = inferred_spatial_dims
            if hint_dims is None and rec_sp is not None and len(rec_sp) in (2, 3):
                hint_dims = len(rec_sp)

            # Only peek at label shape if needed to disambiguate 2D vs 3D when NOT unlabeled
            if hint_dims is None and (not self.is_unlabeled) and rec.get("label"):
                lbl_arr_probe, _, _ = _read_array_file(Path(rec["label"]), is_label=True, mmap_npy=True)
                if lbl_arr_probe.ndim == 2:
                    hint_dims = 2

            img_arr, hdr_sp, s_dims = self._load_raw_image_for_case(
                cid, spatial_dims_hint=hint_dims, expected_in_channels=inferred_in_channels, mmap_npy=True
            )
            if inferred_spatial_dims is None:
                inferred_spatial_dims = s_dims
            c_count = int(img_arr.shape[0]) if img_arr.ndim == s_dims + 1 else 1
            if inferred_in_channels is None:
                inferred_in_channels = c_count

            if rec_sp is not None:
                resolved_sp = tuple(float(v) for v in rec_sp[:s_dims])
            elif hdr_sp is not None and len(hdr_sp) >= s_dims:
                resolved_sp = tuple(float(v) for v in hdr_sp[:s_dims])
            elif self._default_spacing_mm is not None and len(self._default_spacing_mm) >= s_dims:
                resolved_sp = tuple(float(v) for v in self._default_spacing_mm[-s_dims:])
            else:
                resolved_sp = (1.0,) * s_dims
            self._spacing_by_case[cid] = resolved_sp

            if img_arr.ndim == s_dims + 1:
                specs = [
                    _compute_channel_norm_spec(img_arr[c_i], self.normalization)
                    for c_i in range(img_arr.shape[0])
                ]
            else:
                specs = [_compute_channel_norm_spec(img_arr, self.normalization)]
            self._norm_specs[cid] = specs

            if self._cache_in_memory:
                self._img_ram[cid] = self._normalize_image(cid, img_arr, s_dims)

        self.spatial_dims: int = int(inferred_spatial_dims or 3)
        self.in_channels: int = int(inferred_in_channels or 1)

        if not self.is_unlabeled:
            for rec in self.records:
                cid = str(rec["case_id"])
                raw_lbl = rec.get("label")
                if not raw_lbl:
                    raise FileNotFoundError(f"Missing label path for labeled/eval case '{cid}'")
                lp = Path(raw_lbl)
                self.label_paths[cid] = lp
                if index_foreground or self._cache_in_memory:
                    lbl_raw, _, _ = _read_array_file(lp, is_label=True, mmap_npy=True)
                    lbl_canon = _canonicalize_label_array(lbl_raw, self.spatial_dims)
                    if self._cache_in_memory:
                        self._lbl_ram[cid] = np.array(lbl_canon, dtype=np.int16, copy=True)
                    if index_foreground:
                        src = self._lbl_ram[cid] if self._cache_in_memory else lbl_canon
                        stride = 2 if min(src.shape) >= 16 else 1
                        sub = (
                            np.asarray(src[::stride, ::stride, ::stride], dtype=np.int16)
                            if self.spatial_dims == 3
                            else np.asarray(src[::stride, ::stride], dtype=np.int16)
                        )
                        cls_map: dict[int, np.ndarray] = {}
                        uniq = [int(v) for v in np.unique(sub) if int(v) > 0]
                        for cid_int in uniq:
                            pts = np.argwhere(sub == cid_int)
                            if len(pts) > 0:
                                if len(pts) > 512:
                                    step = max(1, len(pts) // 512)
                                    pts = pts[::step]
                                cls_map[cid_int] = (pts * stride).astype(np.int32)
                        self._fg_coords[cid] = cls_map

    @classmethod
    def from_manifest(
        cls,
        manifest_path: str | Path,
        split: str = "labeled",
        *,
        verify_files: bool = True,
        is_unlabeled: bool | None = None,
        **kwargs: Any,
    ) -> "GenericVolumeDataset":
        manifest = load_generic_manifest(manifest_path, verify_files=verify_files)
        sp = _normalize_split_name(split)
        unlabeled_flag = (sp == "unlabeled") if is_unlabeled is None else bool(is_unlabeled)
        if "normalization" not in kwargs and manifest.get("normalization"):
            kwargs["normalization"] = str(manifest["normalization"])
        if "spatial_dims" not in kwargs and manifest.get("spatial_dims") is not None:
            kwargs["spatial_dims"] = int(manifest["spatial_dims"])
        if "default_spacing_mm" not in kwargs and manifest.get("spacing_mm") is not None:
            kwargs["default_spacing_mm"] = manifest["spacing_mm"]
        return cls(manifest[sp], is_unlabeled=unlabeled_flag, **kwargs)

    def _load_raw_image_for_case(
        self,
        case_id: str,
        *,
        spatial_dims_hint: int | None = None,
        expected_in_channels: int | None = None,
        mmap_npy: bool = True,
    ) -> tuple[np.ndarray, tuple[float, ...] | None, int]:
        paths = self.image_paths[case_id]
        if len(paths) == 1:
            raw, hdr_sp, is_2d_file = _read_array_file(paths[0], is_label=False, mmap_npy=mmap_npy)
            canon, s_dims = _canonicalize_image_channels_first(
                raw,
                is_2d_file=is_2d_file,
                spatial_dims_hint=spatial_dims_hint,
                expected_in_channels=expected_in_channels,
            )
            return canon, hdr_sp, s_dims

        # Multi-file modality stacking (e.g. [flair, t1, t1ce, t2])
        channels: list[np.ndarray] = []
        first_hdr_sp: tuple[float, ...] | None = None
        detected_s_dims: int | None = spatial_dims_hint
        for p in paths:
            raw, hdr_sp, is_2d_file = _read_array_file(p, is_label=False, mmap_npy=False)
            if first_hdr_sp is None and hdr_sp is not None:
                first_hdr_sp = hdr_sp
            canon, s_dims = _canonicalize_image_channels_first(
                raw,
                is_2d_file=is_2d_file,
                spatial_dims_hint=detected_s_dims,
                expected_in_channels=1 if raw.ndim in (2, 3) else None,
            )
            if detected_s_dims is None:
                detected_s_dims = s_dims
            if canon.ndim == s_dims + 1:
                for c_idx in range(canon.shape[0]):
                    channels.append(np.asarray(canon[c_idx], dtype=np.float32))
            else:
                channels.append(np.asarray(canon, dtype=np.float32))
        stacked = np.stack(channels, axis=0)
        assert detected_s_dims is not None
        return stacked, first_hdr_sp, detected_s_dims

    def _get_img_src(self, case_id: str) -> np.ndarray:
        if self._cache_in_memory and case_id in self._img_ram:
            return self._img_ram[case_id]
        if case_id in self._raw_cache:
            self._raw_cache.move_to_end(case_id)
            return self._raw_cache[case_id][0]
        raw_arr, _, _ = self._load_raw_image_for_case(
            case_id,
            spatial_dims_hint=self.spatial_dims,
            expected_in_channels=self.in_channels,
            mmap_npy=True,
        )
        if self.max_open_mmaps > 0:
            self._raw_cache[case_id] = (raw_arr, self.spatial_dims)
            while len(self._raw_cache) > self.max_open_mmaps:
                self._raw_cache.popitem(last=False)
        return raw_arr

    def _get_lbl_src(self, case_id: str) -> np.ndarray:
        if self.is_unlabeled:
            raise RuntimeError("Unlabeled GenericVolumeDataset must never resolve or open label files")
        if self._cache_in_memory and case_id in self._lbl_ram:
            return self._lbl_ram[case_id]
        lbl_raw, _, _ = _read_array_file(self.label_paths[case_id], is_label=True, mmap_npy=True)
        return _canonicalize_label_array(lbl_raw, self.spatial_dims)

    def _normalize_image(self, case_id: str, arr: np.ndarray, spatial_dims: int) -> np.ndarray:
        specs = self._norm_specs[case_id]
        if arr.ndim == spatial_dims + 1:
            chans = [
                _apply_channel_norm_spec(arr[c_i], specs[c_i])
                for c_i in range(arr.shape[0])
            ]
            return np.stack(chans, axis=0).astype(np.float32, copy=False)
        return _apply_channel_norm_spec(arr, specs[0])

    def __len__(self) -> int:
        return len(self.records)

    def get_spacing_mm(self, case_id: str) -> tuple[float, ...]:
        return self._spacing_by_case.get(case_id, (1.0,) * self.spatial_dims)

    def load_full_case(self, idx: int) -> tuple[str, str, np.ndarray, np.ndarray | None]:
        """Load normalized image (`float32`) and label (`int16`, or `None` when unlabeled)."""
        rec = self.records[idx]
        cid = str(rec["case_id"])
        pid = str(rec["patient_id"])
        if self._cache_in_memory and cid in self._img_ram:
            img = np.array(self._img_ram[cid], dtype=np.float32, copy=True)
        else:
            raw_img = self._get_img_src(cid)
            img = self._normalize_image(cid, np.array(raw_img, dtype=np.float32, copy=True), self.spatial_dims)
        if self.is_unlabeled:
            return cid, pid, img, None
        if self._cache_in_memory and cid in self._lbl_ram:
            lbl = np.array(self._lbl_ram[cid], dtype=np.int16, copy=True)
        else:
            lbl_src = self._get_lbl_src(cid)
            lbl = np.array(lbl_src, dtype=np.int16, copy=True)
        return cid, pid, img, lbl

    def eligible_foreground_classes(self, case_id: str) -> list[int]:
        if self.is_unlabeled:
            return []
        return sorted(self._fg_coords.get(case_id, {}).keys())

    def sample_patch(
        self,
        case_id: str,
        patch_size: Sequence[int],
        rng: np.random.RandomState,
        force_fg: bool = False,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Extract a 2D or 3D patch (supporting multi-channel `(C, ...)`). Unlabeled strictly returns `None`."""
        if self.spatial_dims == 2:
            if len(patch_size) == 3:
                p_sz = (int(patch_size[-2]), int(patch_size[-1]))
            elif len(patch_size) == 2:
                p_sz = (int(patch_size[0]), int(patch_size[1]))
            else:
                raise ValueError(f"Invalid 2D patch_size: {patch_size}")
        else:
            if len(patch_size) != 3:
                raise ValueError(f"Expected 3D patch_size for 3D dataset, got {patch_size}")
            p_sz = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))

        img_src = self._get_img_src(case_id)
        has_channels = img_src.ndim == self.spatial_dims + 1
        spatial_shape = img_src.shape[1:] if has_channels else img_src.shape

        rand_ctr = tuple(
            int(rng.randint(ps // 2, max(ps // 2 + 1, ds - ps // 2 + 1))) if ds > ps else ds // 2
            for ds, ps in zip(spatial_shape, p_sz)
        )
        center = rand_ctr
        if (not self.is_unlabeled) and force_fg:
            cls_map = self._fg_coords.get(case_id, {})
            chosen_cls = target_class if (target_class is not None and target_class in cls_map) else None
            if chosen_cls is None and cls_map:
                chosen_cls = int(rng.choice(sorted(cls_map.keys())))
            if chosen_cls is not None and len(cls_map[chosen_cls]) > 0:
                pts = cls_map[chosen_cls]
                pt = pts[int(rng.randint(0, len(pts)))]
                jitter = rng.randint(-8, 9, size=self.spatial_dims)
                center = tuple(
                    int(np.clip(int(pt[ax]) + int(jitter[ax]), 0, int(spatial_shape[ax]) - 1))
                    for ax in range(self.spatial_dims)
                )

        if self._cache_in_memory and case_id in self._img_ram:
            specs = self._norm_specs[case_id]
            pad_vals = [
                0.0 if sp[0] == "none" else float(_apply_channel_norm_spec(np.array([0.0], dtype=np.float32), sp)[0])
                for sp in specs
            ]
            img_patch = _extract_spatial_patch(
                img_src,
                center=center,
                patch_size=p_sz,
                has_channels=has_channels,
                dtype=np.float32,
                pad_value=pad_vals if has_channels else pad_vals[0],
            )
        else:
            raw_patch = _extract_spatial_patch(
                img_src,
                center=center,
                patch_size=p_sz,
                has_channels=has_channels,
                dtype=np.float32,
                pad_value=0.0,
            )
            img_patch = self._normalize_image(case_id, raw_patch, self.spatial_dims)

        if self.is_unlabeled:
            return img_patch, None

        lbl_src = self._get_lbl_src(case_id)
        lbl_patch = _extract_spatial_patch(
            lbl_src,
            center=center,
            patch_size=p_sz,
            has_channels=False,
            dtype=np.int64,
            pad_value=0,
        )
        return img_patch, lbl_patch
