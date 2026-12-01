"""Model runtime configuration loaded from YAML model config files."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from worldatlas.common.checkpoints import (
    filter_checkpoint_env_overrides,
    project_root as worldatlas_project_root,
    resolve_checkpoint_path,
    resolve_project_path,
)
from worldatlas.common.taxonomy import (
    default_artifact_types_for_suites,
    default_control_signals,
    default_task_families_for_suites,
    normalize_artifact_types,
    normalize_backend_type,
    normalize_control_signals,
    normalize_model_roles,
    normalize_task_families,
)


@dataclass(slots=True)
class ModelRuntimeConfig:
    """Resolved settings for one benchmarked world model."""

    config_path: Path
    name: str
    family: str
    python_bin: str
    repo_root: Path | None
    checkpoint_dir: Path | None
    entrypoint: str | None
    output_ext: str
    supported_suites: list[str]
    prompt_mode: str
    reference_mode: str
    backend_type: str = "local_repo"
    task_families: list[str] = field(default_factory=list)
    artifact_types: list[str] = field(default_factory=list)
    control_signals: list[str] = field(default_factory=list)
    roles: list[str] = field(default_factory=lambda: ["candidate"])
    env: dict[str, str] = field(default_factory=dict)
    metric_overrides: dict[str, list[str]] = field(default_factory=dict)
    generation: dict[str, Any] = field(default_factory=dict)
    api: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def _resolve(base_dir: Path, value: str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()


def _resolve_python_bin(project_root: Path, value: str | None) -> str:
    raw = str(value or "python")
    path = Path(raw).expanduser()
    if path.is_absolute():
        return str(path)
    if raw.startswith(".") or "/" in raw:
        return os.path.abspath(project_root / path)
    return raw


def _resolve_model_checkpoint_dir(value: str | os.PathLike[str] | None) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    if path.is_absolute():
        return resolve_project_path(path)
    return resolve_checkpoint_path(path)


def find_model_config(config_dir: Path, filename: str) -> Path:
    """Find a config by relative path or its unique legacy basename."""
    path = (Path(config_dir).expanduser() / filename).resolve()
    if path.exists() or Path(filename).parent != Path("."):
        return path
    candidates = sorted(p for p in path.parent.glob(f"*/{path.name}") if p.is_file())
    if len(candidates) > 1:
        raise ValueError(f"Ambiguous legacy model config {path}: {candidates}")
    return candidates[0] if candidates else path


def resolve_model_config_path(path: Path) -> Path:
    """Resolve a config, including legacy flat ``config/models/*.yaml`` paths.

    Existing paths take precedence so external configs and frozen job snapshots
    keep their original behavior. Only the old models directory layout gets a
    fallback; an ambiguous basename must never silently select another model.
    """
    path = Path(path).expanduser().resolve()
    if path.exists() or path.parent.name != "models" or path.parent.parent.name != "config":
        return path
    return find_model_config(path.parent, path.name)


def load_model_config(path: Path) -> ModelRuntimeConfig:
    config_path = resolve_model_config_path(path)
    project_root = worldatlas_project_root()
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    model_payload = payload.get("model") or {}
    supported_suites = [str(value) for value in (model_payload.get("supported_suites") or [])]
    prompt_mode = str(model_payload.get("prompt_mode") or "prompt_target")
    reference_mode = str(model_payload.get("reference_mode") or "first_frame")
    backend_type = normalize_backend_type(model_payload.get("backend_type") or "local_repo")
    repo_root = resolve_project_path(model_payload.get("repo_root"))
    entrypoint = model_payload.get("entrypoint")
    if entrypoint is not None:
        entrypoint = str(entrypoint)
    if backend_type in {"local_repo", "python_module"}:
        if repo_root is None:
            raise ValueError(
                f"model {model_payload.get('name', '<unknown>')} requires repo_root for backend_type={backend_type}"
            )
        if not entrypoint:
            entrypoint = "generate.py"

    default_task_families = default_task_families_for_suites(supported_suites)
    default_artifact_types = default_artifact_types_for_suites(supported_suites)
    default_controls = default_control_signals(
        prompt_mode=prompt_mode,
        reference_mode=reference_mode,
    )

    task_families_raw = model_payload.get("task_families")
    artifact_types_raw = model_payload.get("artifact_types")
    control_signals_raw = model_payload.get("control_signals")
    roles_raw = model_payload.get("roles")
    python_bin_raw = model_payload.get("python_bin")

    return ModelRuntimeConfig(
        config_path=config_path,
        name=str(model_payload["name"]),
        family=str(model_payload["family"]),
        backend_type=backend_type,
        task_families=normalize_task_families(
            default_task_families if task_families_raw is None else task_families_raw
        ),
        artifact_types=normalize_artifact_types(
            default_artifact_types if artifact_types_raw is None else artifact_types_raw
        ),
        control_signals=normalize_control_signals(
            default_controls if control_signals_raw is None else control_signals_raw
        ),
        roles=normalize_model_roles(["candidate"] if roles_raw is None else roles_raw),
        python_bin=_resolve_python_bin(
            project_root, "python" if python_bin_raw is None else python_bin_raw
        ),
        repo_root=repo_root,
        checkpoint_dir=_resolve_model_checkpoint_dir(model_payload.get("checkpoint_dir")),
        entrypoint=entrypoint,
        output_ext=str(model_payload.get("output_ext") or ".mp4"),
        supported_suites=supported_suites,
        prompt_mode=prompt_mode,
        reference_mode=reference_mode,
        env=filter_checkpoint_env_overrides(dict(model_payload.get("env") or {})),
        metric_overrides={
            str(key): [str(metric) for metric in (value or [])]
            for key, value in (model_payload.get("metric_overrides") or {}).items()
        },
        generation=dict(model_payload.get("generation") or {}),
        api=dict(model_payload.get("api") or {}),
        metadata=dict(model_payload.get("metadata") or {}),
    )
