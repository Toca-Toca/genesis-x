"""Load, validate, and register user-authored place scripts.

A place script mirrors the challenge script format: PLACE_NAME, PLACE_CONFIG,
and a Place class following the contract documented in
genesis.sandbox.place. Places are stored in their own registry so a place and
a challenge may share a name without colliding.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import random
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from genesis.sandbox.challenge import ChallengeState, Observation
from genesis.sandbox.place import MAX_PLACE_FEATURES

PLACE_REGISTRY_PATH = Path("data/registered-places.json")


@dataclass(frozen=True)
class PlaceDefinition:
    name: str
    place_class: type
    config: dict[str, Any]
    path: Path
    sha256: str


def _protocol_check(place: Any) -> None:
    position = place.position()
    if (not isinstance(position, tuple) or len(position) != 3
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in position)):
        raise ValueError("Place.position() must return a (x, y, z) tuple of finite numbers")
    region_ids = place.region_ids()
    if (not isinstance(region_ids, list) or not region_ids
            or not all(isinstance(v, str) and v for v in region_ids)
            or len(set(region_ids)) != len(region_ids)):
        raise ValueError("Place.region_ids() must return a non-empty list of unique strings")
    state = place.state_for_evaluator()
    if not isinstance(state, ChallengeState):
        raise TypeError("Place.state_for_evaluator() must return ChallengeState")
    _validate_values(place.observe(), state, region_ids)

    advance_result = place.advance()
    if advance_result is not None:
        raise TypeError("Place.advance() must return None")

    second = place.observe()
    second_state = place.state_for_evaluator()
    if place.region_id() not in region_ids:
        raise ValueError("Place.region_id() must return one of region_ids()")
    _validate_values(second, second_state, region_ids)


def _validate_values(observation: Observation, state: ChallengeState,
                     region_ids: list[str]) -> None:
    for label, value in {
        "observation.intensity": observation.intensity,
        "observation.volatility": observation.volatility,
        "observation.signal": observation.signal,
        "state.target": state.target,
        "state.intensity": state.intensity,
        "state.volatility": state.volatility,
    }.items():
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{label} must be a finite number")
    if (not isinstance(observation.features, tuple)
            or not observation.features
            or len(observation.features) > MAX_PLACE_FEATURES
            or not all(isinstance(v, (int, float)) and math.isfinite(v)
                       for v in observation.features)):
        raise ValueError(
            "observation.features must be a non-empty tuple of at most "
            f"{MAX_PLACE_FEATURES} finite numbers")
    if (observation.feedback is not None
            and (not isinstance(observation.feedback, (int, float))
                 or not math.isfinite(observation.feedback))):
        raise ValueError("observation.feedback must be a finite number or None")


def load_place_script(path: str | Path) -> PlaceDefinition:
    """Compile, import, and protocol-check one explicit local place file."""
    source_path = Path(path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"place script not found: {source_path}")
    source = source_path.read_text(encoding="utf-8-sig")
    compile(source, str(source_path), "exec")
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    module_name = f"genesis_user_place_{digest[:16]}"
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load place script: {source_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    name = getattr(module, "PLACE_NAME", None)
    place_class = getattr(module, "Place", None)
    config = getattr(module, "PLACE_CONFIG", {})
    if not isinstance(name, str) or not name.strip():
        raise ValueError("place script must define a non-empty string PLACE_NAME")
    if not isinstance(place_class, type):
        raise ValueError("place script must define a Place class")
    if not isinstance(config, dict) or not all(isinstance(key, str) for key in config):
        raise ValueError("PLACE_CONFIG must be a dictionary with string keys")
    try:
        json.dumps(config)
    except (TypeError, ValueError) as exc:
        raise ValueError("PLACE_CONFIG must contain only JSON-serializable values") from exc

    place = place_class(random.Random(731), **config)
    _protocol_check(place)
    return PlaceDefinition(name.strip(), place_class, dict(config), source_path, digest)


def _read_registry(path: str | Path) -> dict[str, Any]:
    registry_path = Path(path)
    if not registry_path.exists():
        return {"version": 1, "places": {}}
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read place registry {registry_path}: {exc}") from exc
    if (not isinstance(registry, dict) or registry.get("version") != 1
            or not isinstance(registry.get("places"), dict)):
        raise ValueError(f"invalid place registry format: {registry_path}")
    for name, entry in registry["places"].items():
        if (not isinstance(name, str) or not name
                or not isinstance(entry, dict)
                or not isinstance(entry.get("path"), str)
                or not isinstance(entry.get("sha256"), str)):
            raise ValueError(f"invalid place registry entry in {registry_path}")
    return registry


def registered_place_names(path: str | Path = PLACE_REGISTRY_PATH) -> list[str]:
    return sorted(_read_registry(path)["places"])


def register_place(definition: PlaceDefinition,
                   path: str | Path = PLACE_REGISTRY_PATH) -> Path:
    registry_path = Path(path)
    registry = _read_registry(registry_path)
    registry["places"][definition.name] = {
        "path": str(definition.path),
        "sha256": definition.sha256,
    }
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = registry_path.with_name(
        f".{registry_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary_path.write_text(
            json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary_path, registry_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return registry_path


def load_registered_place(name: str,
                          path: str | Path = PLACE_REGISTRY_PATH) -> PlaceDefinition:
    registry_path = Path(path)
    entry = _read_registry(registry_path)["places"].get(name)
    if entry is None:
        raise ValueError(f"place {name!r} is not registered in {registry_path}")
    script_path = Path(entry["path"])
    if not script_path.is_file():
        raise FileNotFoundError(
            f"registered place script is missing: {script_path}; "
            "run --check-place with its new path")
    source = script_path.read_text(encoding="utf-8-sig")
    if hashlib.sha256(source.encode("utf-8")).hexdigest() != entry["sha256"]:
        raise ValueError(
            f"registered place {name!r} changed since validation; "
            f"run --check-place again for {script_path}")
    definition = load_place_script(script_path)
    if definition.name != name:
        raise ValueError(
            f"registered place script now declares {definition.name!r}, not {name!r}; "
            f"run --check-place again for {script_path}")
    return definition


def describe_place(definition: PlaceDefinition) -> dict[str, Any]:
    return {
        "status": "valid",
        "place_name": definition.name,
        "place_class": definition.place_class.__name__,
        "place_config": definition.config,
        "script_path": str(definition.path),
        "sha256": definition.sha256,
        "registered": True,
        "checks": [
            "Python syntax compiles",
            "Place can be constructed with (rng, **PLACE_CONFIG)",
            "position() returns a finite (x, y, z) tuple",
            "region_ids() is a non-empty unique list and region_id() stays inside it",
            "observe() returns Observation with at most 6 finite features",
            "advance() returns None",
            "state_for_evaluator() returns ChallengeState",
        ],
    }
