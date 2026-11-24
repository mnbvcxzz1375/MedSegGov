"""Package resource resolvers for wheel-installed and editable MedSegGov usage."""

from __future__ import annotations

from importlib import resources
from pathlib import Path


def get_skills_dir(explicit_dir: str | Path | None = None) -> Path:
    """
    Resolve the `skills/` directory containing stage SKILL.md files and method cards.

    Resolution order:
    1. Explicit `explicit_dir` (if provided).
    2. `./skills` in the current working directory.
    3. Repository root `skills/` when running from a source checkout.
    4. Wheel-bundled `medseggov/assets/skills/` via `importlib.resources`.
    """
    if explicit_dir is not None:
        explicit = Path(explicit_dir)
        if explicit.exists() or str(explicit_dir) != "skills":
            return explicit

    cwd_skills = Path.cwd() / "skills"
    if cwd_skills.is_dir():
        return cwd_skills

    repo_skills = Path(__file__).resolve().parent.parent / "skills"
    if repo_skills.is_dir():
        return repo_skills

    bundled = resources.files("medseggov") / "assets" / "skills"
    bundled_path = Path(str(bundled))
    if bundled_path.is_dir():
        return bundled_path
    return repo_skills


def get_builtin_seed_memory_path() -> Path:
    """Resolve the bundled 3D seed causal experience store JSON path."""
    bundled = resources.files("medseggov") / "assets" / "seed_causal_memory_3d.json"
    bundled_path = Path(str(bundled))
    if bundled_path.is_file():
        return bundled_path

    repo_seed = Path(__file__).resolve().parent.parent / "configs" / "seed_causal_memory_3d.json"
    if repo_seed.is_file():
        return repo_seed
    return bundled_path


__all__ = [
    "get_skills_dir",
    "get_builtin_seed_memory_path",
]
