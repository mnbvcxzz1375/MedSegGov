"""Shared multi-core CPU thread budgeting, runtime configuration, and bounded-window parallelism."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from typing import Any, Callable, Iterable, Iterator, TypeVar

T = TypeVar("T")
R = TypeVar("R")

_THREAD_ENV_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def compute_multicore_budget(
    num_gpu_workers: int = 1,
    cpu_threads: int | None = None,
    data_workers: int | None = None,
    eval_workers: int | None = None,
    total_cpus: int | None = None,
) -> dict[str, int]:
    """
    Compute per-GPU CPU thread, DataLoader worker, and parallel evaluation budgets
    without oversubscribing the host when multiple GPU subprocesses run concurrently.
    """
    resolved_total_cpus = (
        int(total_cpus)
        if (total_cpus is not None and int(total_cpus) > 0)
        else int(os.cpu_count() or 4)
    )
    host_cpus = max(1, resolved_total_cpus)
    gpu_workers = max(1, int(num_gpu_workers))
    per_worker_cpus = max(2, host_cpus // gpu_workers)

    resolved_cpu_threads = (
        max(1, int(cpu_threads))
        if cpu_threads is not None
        else max(2, min(16, per_worker_cpus))
    )
    # Keep 0 ONLY when caller explicitly passes data_workers=0 (e.g. --synthetic)
    resolved_data_workers = (
        max(0, int(data_workers))
        if data_workers is not None
        else max(2, min(8, per_worker_cpus // 2))
    )
    resolved_eval_workers = (
        max(1, int(eval_workers))
        if eval_workers is not None
        else max(2, min(12, per_worker_cpus))
    )
    resolved_interop_threads = max(1, min(4, resolved_cpu_threads // 2))

    return {
        "host_cpus": host_cpus,
        "num_gpu_workers": gpu_workers,
        "cpu_threads": resolved_cpu_threads,
        "interop_threads": resolved_interop_threads,
        "data_workers": resolved_data_workers,
        "eval_workers": resolved_eval_workers,
    }


def configure_multicore_runtime(
    *,
    cpu_threads: int,
    interop_threads: int | None = None,
    eval_workers: int | None = None,
    apply_torch: bool = True,
    env: dict[str, str] | None = None,
) -> dict[str, int]:
    """
    Apply BLAS/OpenMP/eval thread environment variables (in `os.environ` or `env`)
    and optionally configure PyTorch intra-op and inter-op thread pools.
    """
    eff_cpu = max(1, int(cpu_threads))
    eff_interop = (
        max(1, int(interop_threads))
        if interop_threads is not None
        else max(1, min(4, eff_cpu // 2))
    )
    eff_eval = (
        max(1, int(eval_workers))
        if (eval_workers is not None and int(eval_workers) > 0)
        else eff_cpu
    )

    target_env = os.environ if env is None else env
    for key in _THREAD_ENV_KEYS:
        target_env[key] = str(eff_cpu)
    target_env["MEDAGENT_EVAL_WORKERS"] = str(eff_eval)

    effective: dict[str, int] = {
        "cpu_threads": eff_cpu,
        "interop_threads": eff_interop,
        "eval_workers": eff_eval,
    }
    if apply_torch:
        try:
            import torch

            try:
                torch.set_num_threads(eff_cpu)
            except RuntimeError:
                pass
            try:
                torch.set_num_interop_threads(eff_interop)
            except RuntimeError:
                pass
            effective["torch_num_threads"] = int(torch.get_num_threads())
            effective["torch_num_interop_threads"] = int(torch.get_num_interop_threads())
        except ImportError:
            pass
    return effective


def resolve_eval_workers(
    max_workers: int | None = None,
    *,
    default_enabled: bool = True,
) -> int:
    """Resolve worker thread count from explicit arg, `MEDAGENT_EVAL_WORKERS`, or CPU count."""
    if max_workers is not None:
        return max(1, int(max_workers))
    raw_env = os.environ.get("MEDAGENT_EVAL_WORKERS", "").strip()
    if raw_env:
        try:
            parsed = int(raw_env)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    if default_enabled:
        return min(8, max(1, (os.cpu_count() or 1) // 2))
    return 1


def bounded_window_map(
    items: Iterable[T],
    fn: Callable[[T], R],
    *,
    max_workers: int,
    max_in_flight: int | None = None,
) -> Iterator[R]:
    """
    Evaluate `fn` across `items` lazily via a bounded-window `ThreadPoolExecutor`,
    yielding results in strict input order without preloading large iterables into RAM.
    """
    workers = max(1, int(max_workers))
    if workers <= 1:
        for item in items:
            yield fn(item)
        return

    window_limit = max(workers, int(max_in_flight)) if max_in_flight is not None else (workers * 2)
    it = iter(items)
    in_flight: dict[Future[R], int] = {}
    completed: dict[int, R] = {}
    next_submit_idx = 0
    next_collect_idx = 0
    exhausted = False

    def _fill_window(executor: ThreadPoolExecutor) -> None:
        nonlocal next_submit_idx, exhausted
        while not exhausted and len(in_flight) < window_limit:
            try:
                item = next(it)
            except StopIteration:
                exhausted = True
                break
            fut = executor.submit(fn, item)
            in_flight[fut] = next_submit_idx
            next_submit_idx += 1
            del item

    with ThreadPoolExecutor(max_workers=workers) as executor:
        try:
            _fill_window(executor)
            while in_flight:
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    idx = in_flight.pop(fut)
                    completed[idx] = fut.result()
                del done
                while next_collect_idx in completed:
                    yield completed.pop(next_collect_idx)
                    next_collect_idx += 1
                _fill_window(executor)
        except BaseException:
            for pending_fut in in_flight:
                pending_fut.cancel()
            raise


def resolve_suite_multicore_budget(
    cfg: dict[str, Any],
    *,
    num_gpu_workers: int,
    synthetic: bool,
    num_workers: int | None,
    eval_workers: int | None,
    cpu_threads: int | None,
    prefetch_factor: int | None,
) -> dict[str, int]:
    """Resolve DataLoader, evaluation, and CPU thread budgets from CLI flags and config."""
    if synthetic:
        budget = compute_multicore_budget(
            num_gpu_workers=num_gpu_workers,
            cpu_threads=cpu_threads,
            data_workers=(num_workers if num_workers is not None else 0),
            eval_workers=(eval_workers if eval_workers is not None else 1),
        )
    else:
        auto_budget = compute_multicore_budget(
            num_gpu_workers=num_gpu_workers,
            cpu_threads=cpu_threads,
            data_workers=num_workers,
            eval_workers=eval_workers,
        )
        eff_dw = (
            int(num_workers)
            if num_workers is not None
            else (
                min(int(cfg["num_workers"]), auto_budget["data_workers"])
                if cfg.get("num_workers") is not None
                else auto_budget["data_workers"]
            )
        )
        eff_ew = (
            int(eval_workers)
            if eval_workers is not None
            else (
                min(int(cfg["eval_workers"]), auto_budget["eval_workers"])
                if cfg.get("eval_workers") is not None
                else auto_budget["eval_workers"]
            )
        )
        budget = compute_multicore_budget(
            num_gpu_workers=num_gpu_workers,
            cpu_threads=cpu_threads,
            data_workers=eff_dw,
            eval_workers=eff_ew,
        )
    budget["prefetch_factor"] = max(
        1,
        int(prefetch_factor if prefetch_factor is not None else cfg.get("prefetch_factor", 2)),
    )
    return budget


def run_parallel_gpu_arm_workers(
    *,
    script_path: str | Path,
    argv_base: list[str],
    arm_names: list[str],
    gpus: list[str],
    cpu_threads: int,
    interop_threads: int,
    eval_workers: int,
    extra_args_fn: Callable[[str], list[str]] | None = None,
    popen_fn: Callable[..., Any] | None = None,
) -> None:
    """Dispatch per-arm subprocesses dynamically across `gpus` with isolated CPU thread env."""
    if not arm_names:
        return
    resolved_gpus = [str(g).strip() for g in gpus if str(g).strip()]
    if not resolved_gpus:
        raise ValueError("Expected at least one GPU id for parallel GPU execution")

    spawn = popen_fn or subprocess.Popen
    resolved_script = str(Path(script_path).resolve())
    n_slots = min(len(resolved_gpus), len(arm_names))

    # Pre-assign the first `n_slots` arms 1-to-1 across GPUs so every GPU starts immediately
    arm_queue: Queue[str] = Queue()
    for arm in arm_names[n_slots:]:
        arm_queue.put(arm)

    def _run_one_arm(gpu_id: str, arm: str) -> None:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        configure_multicore_runtime(
            cpu_threads=cpu_threads,
            interop_threads=interop_threads,
            eval_workers=eval_workers,
            apply_torch=False,
            env=env,
        )
        extra = (
            list(extra_args_fn(arm))
            if extra_args_fn is not None
            else ["--arms", arm, "--single-worker"]
        )
        cmd = [sys.executable, resolved_script, *argv_base, *extra]
        print(
            f"[parallel-gpu] arm={arm} gpu={gpu_id} cpu_threads={cpu_threads} "
            f"interop_threads={interop_threads} eval_workers={eval_workers}",
            flush=True,
        )
        proc = spawn(cmd, env=env)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(
                f"Parallel GPU worker failed for arm='{arm}' on CUDA_VISIBLE_DEVICES={gpu_id} (exit={rc})"
            )

    def _gpu_slot_worker(gpu_id: str, initial_arm: str) -> None:
        _run_one_arm(gpu_id, initial_arm)
        while True:
            try:
                arm = arm_queue.get_nowait()
            except Empty:
                break
            _run_one_arm(gpu_id, arm)

    with ThreadPoolExecutor(max_workers=n_slots) as pool:
        futs = [
            pool.submit(_gpu_slot_worker, gpu_id, arm_names[idx])
            for idx, gpu_id in enumerate(resolved_gpus[:n_slots])
        ]
        for fut in futs:
            fut.result()
