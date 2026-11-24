"""Unified nnU-Net-style command-line interface for MedSegGov."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import tempfile
from typing import Any, Sequence

import numpy as np

import medseggov
from medseggov.resources import get_builtin_seed_memory_path, get_skills_dir

_MASK_EXTS = (".nii.gz", ".nii", ".npz", ".npy")


def _probe_optional_packages() -> dict[str, str | None]:
    pkgs = (
        "numpy",
        "pydantic",
        "httpx",
        "scipy",
        "torch",
        "timm",
        "monai",
        "nnunetv2",
        "nibabel",
        "h5py",
        "SimpleITK",
        "PIL",
        "imageio",
    )
    out: dict[str, str | None] = {}
    for pkg in pkgs:
        try:
            spec = importlib.util.find_spec(pkg)
        except Exception:
            spec = None
        if spec is None:
            out[pkg] = None
            continue
        if pkg in ("torch", "monai", "nnunetv2", "timm"):
            # Probe metadata quickly or import safely when available
            try:
                import importlib.metadata as importlib_metadata

                dist_name = "Pillow" if pkg == "PIL" else pkg
                out[pkg] = importlib_metadata.version(dist_name)
                continue
            except Exception:
                pass
        try:
            mod = importlib.import_module(pkg)
            out[pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            out[pkg] = "installed"
    return out


def run_doctor_lightweight(skills_dir: str | Path | None = None) -> dict[str, Any]:
    """Run an environment diagnostic report cleanly even without PyTorch installed."""
    from medagent.llm_agent import DEFAULT_BASE_URL, DEFAULT_MODEL
    from medagent.self_improve import validate_method_card_file

    packages = _probe_optional_packages()
    cuda_info: dict[str, Any] = {"available": False, "device_count": 0, "devices": []}
    builtin_backbones: list[str] = []
    registered_backbones: list[str] = []

    if packages.get("torch") is not None:
        try:
            import torch

            avail = bool(torch.cuda.is_available())
            cnt = int(torch.cuda.device_count()) if avail else 0
            devs = [str(torch.cuda.get_device_name(i)) for i in range(cnt)] if avail else []
            cuda_info = {"available": avail, "device_count": cnt, "devices": devs}
        except Exception:
            pass
        try:
            from medagent.adapters.monai_3d_adapter import SUPPORTED_BACKBONES
            from medagent.adapters.sota_registry import list_registered_backbones

            builtin_backbones = list(SUPPORTED_BACKBONES)
            registered_backbones = list_registered_backbones()
        except Exception:
            pass

    skills_root = get_skills_dir(skills_dir)
    cards_dir = skills_root / "method_cards"
    card_results: dict[str, bool] = {}
    if cards_dir.is_dir():
        for card in sorted(cards_dir.glob("*.md")):
            ok, _ = validate_method_card_file(card)
            card_results[card.name] = bool(ok)

    seed_mem = get_builtin_seed_memory_path()
    base_url = os.environ.get("MEDAGENT_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
    model = os.environ.get("MEDAGENT_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    api_key_set = bool(os.environ.get("MEDAGENT_API_KEY", "").strip())

    return {
        "medseggov_version": medseggov.__version__,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda": cuda_info,
        "packages": packages,
        "backbones": {
            "builtin_monai": builtin_backbones,
            "registered_sota": registered_backbones,
        },
        "llm": {
            "base_url": base_url,
            "model": model,
            "api_key_env": "MEDAGENT_API_KEY",
            "api_key_set": api_key_set,
        },
        "skills": {
            "skills_root": str(skills_root),
            "method_cards_count": len(card_results),
            "method_cards_valid": card_results,
        },
        "assets": {
            "seed_causal_memory_3d": str(seed_mem),
            "seed_causal_memory_exists": seed_mem.is_file(),
        },
    }


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = run_doctor_lightweight(skills_dir=args.skills_dir)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(
            f"MedSegGov v{report['medseggov_version']} | Python {report['python_version']} | {report['platform']}"
        )
        print(f"CUDA available: {report['cuda']['available']} (devices={report['cuda']['devices']})")
        print(f"Built-in backbones: {report['backbones']['builtin_monai'] or '(install medseggov[monai])'}")
        print(f"Registered SOTA backbones: {report['backbones']['registered_sota'] or '(install medseggov[torch])'}")
        print(
            f"LLM endpoint: {report['llm']['base_url']} "
            f"(model={report['llm']['model']}, api_key_set={report['llm']['api_key_set']})"
        )
        print(
            f"Skills & cards: {report['skills']['method_cards_count']} valid cards in {report['skills']['skills_root']}"
        )
        print(
            f"Bundled seed memory: {report['assets']['seed_causal_memory_3d']} "
            f"(exists={report['assets']['seed_causal_memory_exists']})"
        )
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    from medagent.recipe_auditor import audit_training_recipe

    reports: list[dict[str, Any]] = []
    all_passed = True

    if args.config:
        cfg_path = Path(args.config).resolve()
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        tr_cfg = dict(cfg.get("training") or {})
        ds_cfg = dict(cfg.get("data_split") or {})
        n_labeled = (
            args.labeled_count
            if args.labeled_count is not None
            else ds_cfg.get("labeled_count")
        )
        if n_labeled is None:
            for dval in (cfg.get("datasets") or {}).values():
                if isinstance(dval, dict) and dval.get("labeled_count") is not None:
                    n_labeled = int(dval["labeled_count"])
                    break

        bb_overrides = tr_cfg.get("backbone_overrides") or {}
        targets: list[tuple[str, dict[str, Any]]] = []
        if args.backbone:
            merged = dict(tr_cfg)
            if isinstance(bb_overrides.get(args.backbone), dict):
                merged.update(bb_overrides[args.backbone])
            targets.append((str(args.backbone), merged))
        elif isinstance(bb_overrides, dict) and bb_overrides:
            for bb_name, ov in bb_overrides.items():
                if isinstance(ov, dict):
                    merged = dict(tr_cfg)
                    merged.update(ov)
                    targets.append((str(bb_name), merged))
        else:
            bb_name = str(tr_cfg.get("backbone", "segresnet"))
            targets.append((bb_name, tr_cfg))

        for bb_name, eff_cfg in targets:
            rep = audit_training_recipe(
                bb_name,
                eff_cfg,
                num_labeled_cases=int(n_labeled) if n_labeled is not None else None,
                auto_fix=bool(args.auto_fix),
            )
            reports.append(rep.to_dict())
            if not rep.passed and not (args.auto_fix and rep.auto_fix_applied):
                all_passed = False
    else:
        if not args.backbone:
            raise ValueError("Provide either --config <config.json> or --backbone <name> for `medseggov audit`")
        eff_cfg: dict[str, Any] = {}
        if args.img_size is not None:
            eff_cfg["img_size"] = [int(args.img_size), int(args.img_size)]
        if args.freeze_encoder is not None:
            eff_cfg["freeze_encoder"] = bool(args.freeze_encoder)
        if args.encoder_lr_mult is not None:
            eff_cfg["encoder_lr_mult"] = float(args.encoder_lr_mult)
        if args.base_lr is not None:
            eff_cfg["base_lr"] = float(args.base_lr)
        if args.pretrained is not None:
            eff_cfg["pretrained"] = bool(args.pretrained)

        rep = audit_training_recipe(
            str(args.backbone),
            eff_cfg,
            num_labeled_cases=int(args.labeled_count) if args.labeled_count is not None else None,
            auto_fix=bool(args.auto_fix),
        )
        reports.append(rep.to_dict())
        all_passed = bool(rep.passed or (args.auto_fix and rep.auto_fix_applied))

    payload: dict[str, Any] = {
        "all_passed": bool(all_passed),
        "auto_fix": bool(args.auto_fix),
        "reports": reports,
    }
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        for r in reports:
            status = "PASS" if (r["passed"] or (args.auto_fix and r["auto_fix_applied"])) else "FAIL"
            print(
                f"[{status}] backbone={r['backbone']} errors={r['error_count']} "
                f"warnings={r['warning_count']} auto_fix={r['auto_fix_applied']}"
            )
            for f in r["findings"]:
                print(f"  - ({f['severity']}) {f['code']}: {f['message']}")
    return 0 if all_passed else 2


def _strip_mask_ext(name: str) -> str:
    for ext in _MASK_EXTS:
        if name.endswith(ext):
            return name[: -len(ext)]
    return Path(name).stem


def _collect_mask_files(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Mask directory not found: {directory}")
    out: dict[str, Path] = {}
    for p in sorted(directory.iterdir()):
        if p.is_file() and any(p.name.endswith(ext) for ext in _MASK_EXTS):
            out[_strip_mask_ext(p.name)] = p
    return out


def _load_mask_and_meta(path: Path) -> tuple[np.ndarray, Any | None]:
    if path.name.endswith((".nii.gz", ".nii")):
        try:
            import nibabel as nib
        except ImportError as exc:
            raise ImportError(
                "Reading NIfTI masks requires nibabel. Install with: pip install 'medseggov[monai]'"
            ) from exc
        nii = nib.load(str(path))
        arr = np.asarray(nii.dataobj, dtype=np.int16)
        return arr, nii.affine
    if path.name.endswith(".npz"):
        with np.load(str(path), allow_pickle=False) as z:
            key = "pred" if "pred" in z else ("label" if "label" in z else list(z.keys())[0])
            return np.asarray(z[key], dtype=np.int16), None
    arr = np.load(str(path), allow_pickle=False)
    return np.asarray(arr, dtype=np.int16), None


def _save_mask_like(arr: np.ndarray, src_path: Path, dst_path: Path, affine: Any | None) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    out_arr = np.asarray(arr, dtype=np.int16)
    if src_path.name.endswith((".nii.gz", ".nii")):
        import nibabel as nib

        aff = affine if affine is not None else np.eye(4, dtype=np.float32)
        nib.save(nib.Nifti1Image(out_arr, aff), str(dst_path))
    elif src_path.name.endswith(".npz"):
        np.savez_compressed(str(dst_path), pred=out_arr)
    else:
        np.save(str(dst_path), out_arr)


def _parse_class_names_arg(raw: str | None) -> dict[int, str] | None:
    if not raw:
        return None
    cand = Path(raw)
    text = cand.read_text(encoding="utf-8") if cand.is_file() else raw
    parsed = json.loads(text)
    if isinstance(parsed, dict) and "class_names" in parsed:
        parsed = parsed["class_names"]
    return {int(k): str(v) for k, v in dict(parsed).items() if int(k) > 0}


def _cmd_postproc_fit(args: argparse.Namespace) -> int:
    from medagent.postprocess import fit_3d_anatomical_postprocess_on_control_dev

    pred_files = _collect_mask_files(Path(args.pred_dir))
    gt_files = _collect_mask_files(Path(args.gt_dir))
    shared_ids = sorted(set(pred_files.keys()) & set(gt_files.keys()))
    if not shared_ids:
        raise ValueError(f"No matching case IDs found between {args.pred_dir} and {args.gt_dir}")

    cases: list[dict[str, Any]] = []
    max_cid = 0
    for cid in shared_ids:
        pred_arr, _ = _load_mask_and_meta(pred_files[cid])
        gt_arr, _ = _load_mask_and_meta(gt_files[cid])
        max_cid = max(max_cid, int(np.max(gt_arr)) if gt_arr.size else 0)
        cases.append({"case_id": cid, "pred": pred_arr, "gt": gt_arr})

    class_id_to_name = _parse_class_names_arg(args.class_names)
    if class_id_to_name is not None:
        class_ids = sorted(class_id_to_name.keys())
    else:
        class_ids = list(range(1, max(1, max_cid) + 1))
        class_id_to_name = {cid: f"Class_{cid}" for cid in class_ids}

    policy = fit_3d_anatomical_postprocess_on_control_dev(
        cases,
        class_ids=class_ids,
        class_id_to_name=class_id_to_name,
        max_workers=args.workers,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_dict = policy.to_dict()
    out_path.write_text(json.dumps(out_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = {
        "fitted_cases": len(cases),
        "output_policy": str(out_path),
        "active_classes": sum(1 for p in policy.priors.values() if p.is_active()),
        "total_classes": len(policy.priors),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_postproc_apply(args: argparse.Namespace) -> int:
    from medagent.postprocess import AnatomicalPostProcessPolicy, apply_3d_anatomical_postprocess_to_pred

    policy_data = json.loads(Path(args.policy).read_text(encoding="utf-8"))
    policy = AnatomicalPostProcessPolicy.from_dict(policy_data)
    pred_files = _collect_mask_files(Path(args.pred_dir))
    if not pred_files:
        raise ValueError(f"No prediction mask files found in {args.pred_dir}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    changed_cases = 0
    for cid, src_path in pred_files.items():
        pred_arr, affine = _load_mask_and_meta(src_path)
        pp_arr = apply_3d_anatomical_postprocess_to_pred(pred_arr, policy)
        if not np.array_equal(pred_arr, pp_arr):
            changed_cases += 1
        _save_mask_like(pp_arr, src_path, out_dir / src_path.name, affine)

    summary = {
        "processed_cases": len(pred_files),
        "modified_cases": changed_cases,
        "output_dir": str(out_dir),
        "policy": str(args.policy),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_consolidate(args: argparse.Namespace) -> int:
    from medagent.causal_memory import CausalMemoryGraph
    from medagent.self_improve import (
        consolidate_runs_into_causal_graph,
        format_method_card_proposals_markdown,
        generate_method_card_proposals,
    )

    existing = CausalMemoryGraph.load(args.existing_graph) if args.existing_graph else None
    out_path = Path(args.output)
    graph = consolidate_runs_into_causal_graph(
        args.run_dirs,
        output_path=out_path,
        existing_graph=existing,
    )
    proposals = generate_method_card_proposals(graph, min_evidence=int(args.min_evidence))
    if args.proposals_json:
        p_json = Path(args.proposals_json)
        p_json.parent.mkdir(parents=True, exist_ok=True)
        p_json.write_text(json.dumps(proposals, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.proposals_md:
        p_md = Path(args.proposals_md)
        p_md.parent.mkdir(parents=True, exist_ok=True)
        p_md.write_text(format_method_card_proposals_markdown(proposals), encoding="utf-8")

    summary = {
        "output_graph": str(out_path),
        "total_edges": len(graph.edges),
        "recommended_strategies_count": len(proposals.get("recommended_strategies", [])),
        "rollback_hazards_count": len(proposals.get("rollback_hazards", [])),
        "proposals_md": str(args.proposals_md) if args.proposals_md else None,
        "proposals_json": str(args.proposals_json) if args.proposals_json else None,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _import_medagent_cli():
    try:
        from medagent import cli as agent_cli

        return agent_cli
    except ModuleNotFoundError as exc:
        top_pkg = (exc.name or "").split(".")[0]
        if top_pkg in ("torch", "monai", "nnunetv2", "scipy", "nibabel"):
            raise ImportError(
                f"This command requires optional package {top_pkg!r}. Install with: pip install 'medseggov[all]'"
            ) from exc
        raise


def _cmd_demo(args: argparse.Namespace) -> int:
    agent_cli = _import_medagent_cli()
    out_dir = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(prefix="medseggov_demo_"))
    res = agent_cli._run_synthetic_demo(
        out_dir,
        steps=int(args.steps),
        planner_mode=str(args.planner),
        in_channels=int(args.in_channels),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    agent_cli = _import_medagent_cli()
    if getattr(args, "eval_workers", None) is not None:
        from medagent.runtime_threads import configure_multicore_runtime

        w = max(1, int(args.eval_workers))
        configure_multicore_runtime(cpu_threads=w, eval_workers=w, apply_torch=True)

    # Intercept config preparation so modern governance flags inject cleanly before execution
    if args.config:
        cfg_path = Path(args.config).resolve()
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        policy_cfg = cfg.setdefault("stage_and_budget_policy", {})
        if getattr(args, "lfqe", False):
            policy_cfg["use_label_free_dev_proxy"] = True
        if getattr(args, "shifted_dev_audit", False):
            policy_cfg["enable_shifted_dev_audit"] = True
        if getattr(args, "reasoning_effort", None):
            cfg.setdefault("llm_agent", {})["reasoning_effort"] = str(args.reasoning_effort)
        if getattr(args, "abstain", False) and (
            args.planner == "distilled" or cfg.get("planner") == "distilled"
        ):
            cfg.setdefault("llm_agent", {})["require_proven_paradigm"] = True
        if getattr(args, "pillar_g", False):
            args.postprocess = True
        ds_override = True if getattr(args, "deep_supervision", False) else None
        tta_override = True if getattr(args, "mirror_tta", False) else None
        return agent_cli._execute_training_from_config(
            cfg,
            cfg_path,
            args,
            deep_supervision_override=ds_override,
            enable_mirror_tta_override=tta_override,
        )

    return agent_cli._cmd_train(args)


def _cmd_eval(args: argparse.Namespace) -> int:
    if getattr(args, "eval_workers", None) is not None:
        from medagent.runtime_threads import configure_multicore_runtime

        w = max(1, int(args.eval_workers))
        configure_multicore_runtime(cpu_threads=w, eval_workers=w, apply_torch=True)

    agent_cli = _import_medagent_cli()
    if getattr(args, "pillar_g_policy", None) and args.pred_dir:
        from medagent.postprocess import AnatomicalPostProcessPolicy, apply_3d_anatomical_postprocess_to_pred

        policy = AnatomicalPostProcessPolicy.from_dict(
            json.loads(Path(args.pillar_g_policy).read_text(encoding="utf-8"))
        )
        tmp_dir = Path(tempfile.mkdtemp(prefix="medseggov_pg_eval_"))
        for cid, src_path in _collect_mask_files(Path(args.pred_dir)).items():
            pred_arr, affine = _load_mask_and_meta(src_path)
            _save_mask_like(
                apply_3d_anatomical_postprocess_to_pred(pred_arr, policy),
                src_path,
                tmp_dir / src_path.name,
                affine,
            )
        args.pred_dir = str(tmp_dir)
    return agent_cli._cmd_eval(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="medseggov",
        description=(
            "MedSegGov CLI: pre-flight recipe auditing, exogenous closed-loop 2D/3D training, "
            "Pillar-G v2.1 anatomical postprocessing, evaluation, and causal consolidation."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"medseggov {medseggov.__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser(
        "doctor",
        help="Check environment packages, CUDA, backbones, bundled skills/seed memory, and LLM config.",
    )
    p_doc.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_doc.add_argument("--skills-dir", default=None, help="Optional path to skills directory.")

    p_audit = sub.add_parser(
        "audit",
        help="Run static pre-flight recipe audit for 2D/3D segmentation configs or explicit flags.",
    )
    p_audit.add_argument("--config", default=None, help="Optional MedSegGov config JSON path.")
    p_audit.add_argument("--backbone", default=None, help="Target backbone name (e.g. sam2_unet, nnunet_resenc_3d).")
    p_audit.add_argument("--img-size", type=int, default=None, help="Input spatial resolution.")
    p_audit.add_argument("--labeled-count", type=int, default=None, help="Number of labeled training cases.")
    p_audit.add_argument("--freeze-encoder", dest="freeze_encoder", action="store_true", default=None)
    p_audit.add_argument("--no-freeze-encoder", dest="freeze_encoder", action="store_false")
    p_audit.add_argument("--encoder-lr-mult", type=float, default=None, help="Encoder LR multiplier.")
    p_audit.add_argument("--base-lr", type=float, default=None, help="Base optimizer learning rate.")
    p_audit.add_argument("--pretrained", dest="pretrained", action="store_true", default=None)
    p_audit.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    p_audit.add_argument("--auto-fix", action="store_true", help="Emit auto-fixed configuration when issues are found.")
    p_audit.add_argument("--output", "-o", default=None, help="Optional JSON output path.")
    p_audit.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_pp = sub.add_parser(
        "postproc",
        help="Zero-retrain Pillar-G v2.1 3D anatomical postprocessing (fit / apply).",
    )
    pp_sub = p_pp.add_subparsers(dest="postproc_cmd", required=True)

    p_pp_fit = pp_sub.add_parser("fit", help="Fit Pillar-G v2.1 anatomical policy strictly on dev masks.")
    p_pp_fit.add_argument("--pred-dir", required=True, help="Directory of predicted 3D integer masks.")
    p_pp_fit.add_argument("--gt-dir", required=True, help="Directory of ground-truth 3D integer masks.")
    p_pp_fit.add_argument("--output", "-o", required=True, help="Output Pillar-G policy JSON path.")
    p_pp_fit.add_argument("--class-names", default=None, help="Optional JSON string or file mapping ID -> class name.")
    p_pp_fit.add_argument("--workers", type=int, default=None, help="Optional worker processes.")

    p_pp_apply = pp_sub.add_parser("apply", help="Apply a saved Pillar-G v2.1 policy JSON to 3D masks.")
    p_pp_apply.add_argument("--pred-dir", required=True, help="Input predicted 3D mask directory.")
    p_pp_apply.add_argument("--policy", required=True, help="Saved Pillar-G policy JSON path.")
    p_pp_apply.add_argument("--output-dir", "-o", required=True, help="Output directory for postprocessed masks.")
    p_pp_apply.add_argument("--workers", type=int, default=None, help="Optional worker hint.")

    p_demo = sub.add_parser(
        "demo",
        help="Run a zero-download synthetic 3D multi-organ MedSegGov demonstration.",
    )
    p_demo.add_argument("--out-dir", default=None, help="Output directory (defaults to temporary dir).")
    p_demo.add_argument("--steps", type=int, default=12, help="Number of synthetic steps.")
    p_demo.add_argument("--planner", choices=["rule", "ssl_rule"], default="rule", help="Planner mode.")
    p_demo.add_argument("--in-channels", type=int, default=2, help="Synthetic input channels.")

    p_plan = sub.add_parser(
        "plan",
        help="Scan dataset fingerprint and generate a 70%%/30%% paradigm-aware 3D plan.",
    )
    p_plan.add_argument("--manifest", default=None, help="Path to generic JSON/CSV dataset manifest.")
    p_plan.add_argument("--nnunet-raw", default=None, help="Path to nnUNet_raw/DatasetXXX_Name directory.")
    p_plan.add_argument("--backbone", default="segresnet", help="Target segmentation backbone.")
    p_plan.add_argument("--gpu-vram-gb", type=float, default=16.0, help="Target GPU VRAM budget in GB.")
    p_plan.add_argument("--sample-limit", type=int, default=None, help="Optional max labeled cases to scan.")
    p_plan.add_argument("--output", "-o", default=None, help="Optional output JSON path.")

    p_run = sub.add_parser("run", help="Run a MedSegGov adaptive training experiment or synthetic demo.")
    p_run.add_argument("--synthetic-demo", action="store_true", help="Run synthetic 3D demo.")
    p_run.add_argument("--config", default=None, help="Path to MedSegGov config JSON.")
    p_run.add_argument("--out-dir", "--runs-root", "--work-dir", dest="out_dir", default=None)
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--planner", choices=["rule", "ssl_rule", "replay", "llm", "distilled", "none"], default=None)
    p_run.add_argument("--arm", default=None)
    p_run.add_argument("--replay-log", default=None)
    p_run.add_argument("--causal-memory", default=None)
    p_run.add_argument("--enable-organ-graph", action="store_true")
    p_run.add_argument("--backbone", default=None)
    p_run.add_argument("--in-channels", type=int, default=None)
    p_run.add_argument("--max-steps", type=int, default=None)
    p_run.add_argument("--device", default=None)
    p_run.add_argument("--skills-dir", default=None)
    p_run.add_argument("--postprocess", action="store_true")
    p_run.add_argument("--no-sealed-eval", action="store_true")
    p_run.add_argument("--output", "-o", default=None)

    p_train = sub.add_parser(
        "train",
        help="Auto-plan (if needed) and run MedSegGov governed training with LFQE, Pillar-G & multi-LLM flags.",
    )
    p_train.add_argument("--config", default=None)
    p_train.add_argument("--manifest", default=None)
    p_train.add_argument("--nnunet-raw", default=None)
    p_train.add_argument("--out-dir", "--runs-root", "--work-dir", dest="out_dir", default=None)
    p_train.add_argument("--run-id", default=None)
    p_train.add_argument("--planner", choices=["rule", "ssl_rule", "replay", "llm", "distilled", "none"], default=None)
    p_train.add_argument("--arm", default=None)
    p_train.add_argument("--replay-log", default=None)
    p_train.add_argument("--causal-memory", default=None)
    p_train.add_argument("--enable-organ-graph", action="store_true")
    p_train.add_argument("--backbone", default=None)
    p_train.add_argument("--in-channels", type=int, default=None)
    p_train.add_argument("--gpu-vram-gb", type=float, default=16.0)
    p_train.add_argument("--max-steps", type=int, default=None)
    p_train.add_argument("--device", default=None)
    p_train.add_argument("--skills-dir", default=None)
    p_train.add_argument("--deep-supervision", action="store_true")
    p_train.add_argument("--mirror-tta", action="store_true")
    p_train.add_argument("--postprocess", action="store_true")
    p_train.add_argument("--pillar-g", action="store_true", help="Enable Pillar-G zero-retrain postprocessing on sealed eval.")
    p_train.add_argument("--lfqe", action="store_true", help="Enable zero-validation-label LFQE quality proxy.")
    p_train.add_argument("--abstain", action="store_true", help="Require proven paradigm match before distilled replay.")
    p_train.add_argument("--shifted-dev-audit", action="store_true", help="Enable shifted-dev photometric audit guardrail.")
    p_train.add_argument("--eval-workers", type=int, default=None, help="CPU worker count for multicore evaluation.")
    p_train.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default=None)
    p_train.add_argument("--no-sealed-eval", action="store_true")
    p_train.add_argument("--output", "-o", default=None)

    p_eval = sub.add_parser("eval", help="Evaluate a finalized checkpoint or prediction directory.")
    p_eval.add_argument("--run-dir", default=None)
    p_eval.add_argument("--config", default=None)
    p_eval.add_argument("--manifest", default=None)
    p_eval.add_argument("--pred-dir", default=None)
    p_eval.add_argument("--tier", choices=["sealed_test", "control_dev", "train_monitor"], default="sealed_test")
    p_eval.add_argument("--backbone", default=None)
    p_eval.add_argument("--in-channels", type=int, default=None)
    p_eval.add_argument("--device", default=None)
    p_eval.add_argument("--postprocess", action="store_true")
    p_eval.add_argument("--pillar-g-policy", default=None, help="Optional saved Pillar-G policy JSON to apply.")
    p_eval.add_argument("--eval-workers", type=int, default=None)
    p_eval.add_argument("--output", default=None)

    p_cons = sub.add_parser(
        "consolidate",
        help="Consolidate run logs into CausalMemoryGraph & Method Card proposals.",
    )
    p_cons.add_argument("--run-dirs", nargs="+", required=True)
    p_cons.add_argument("--output", default="causal_memory.json")
    p_cons.add_argument("--existing-graph", default=None)
    p_cons.add_argument("--proposals-md", default=None)
    p_cons.add_argument("--proposals-json", default=None)
    p_cons.add_argument("--min-evidence", type=int, default=1)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "audit":
        return _cmd_audit(args)
    if args.command == "postproc":
        if args.postproc_cmd == "fit":
            return _cmd_postproc_fit(args)
        if args.postproc_cmd == "apply":
            return _cmd_postproc_apply(args)
        return 1
    if args.command == "consolidate":
        return _cmd_consolidate(args)
    if args.command == "demo":
        return _cmd_demo(args)
    if args.command == "train":
        return _cmd_train(args)
    if args.command == "eval":
        return _cmd_eval(args)
    if args.command == "plan":
        return _import_medagent_cli()._cmd_plan(args)
    if args.command == "run":
        return _import_medagent_cli()._cmd_run(args)
    return 1


__all__ = ["build_parser", "main", "run_doctor_lightweight"]

if __name__ == "__main__":
    raise SystemExit(main())
