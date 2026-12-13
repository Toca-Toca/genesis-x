"""Load and validate user-authored challenge scripts."""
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

CHALLENGE_REGISTRY_PATH = Path("data/registered-challenges.json")


@dataclass(frozen=True)
class ChallengeDefinition:
    name: str
    challenge_class: type
    config: dict[str, Any]
    path: Path
    sha256: str
    benchmark: dict[str, Any] | None = None
    commands: dict[str, dict[str, Any]] | None = None


def _validate_commands(commands: Any) -> dict[str, dict[str, Any]] | None:
    """Validate the optional CHALLENGE_COMMANDS mapping of a challenge script."""
    if commands is None:
        return None
    if not isinstance(commands, dict) or not commands:
        raise ValueError("CHALLENGE_COMMANDS must be a non-empty dictionary when defined")
    validated: dict[str, dict[str, Any]] = {}
    for name, spec in commands.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("command names must be non-empty strings")
        if not isinstance(spec, dict) or not callable(spec.get("run")):
            raise ValueError(
                f"command {name!r} must be a dictionary with a callable 'run'")
        params = spec.get("params", {})
        if not isinstance(params, dict) or not all(
                isinstance(key, str) and isinstance(value, (int, float))
                and math.isfinite(value)
                for key, value in params.items()):
            raise ValueError(
                f"command {name!r} params must map names to finite numbers")
        help_text = spec.get("help", "")
        if not isinstance(help_text, str):
            raise ValueError(f"command {name!r} help must be a string")
        unknown = set(spec) - {"run", "params", "help"}
        if unknown:
            raise ValueError(
                f"command {name!r} has unknown keys: {', '.join(sorted(unknown))}")
        validated[name.strip()] = {
            "run": spec["run"], "params": dict(params), "help": help_text,
        }
    return validated


def load_challenge_script(path: str | Path) -> ChallengeDefinition:
    """Compile, import, and protocol-check one explicit local Python file."""
    source_path = Path(path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"challenge script not found: {source_path}")
    source = source_path.read_text(encoding="utf-8-sig")
    compile(source, str(source_path), "exec")
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    module_name = f"genesis_user_challenge_{digest[:16]}"
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load challenge script: {source_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    name = getattr(module, "CHALLENGE_NAME", None)
    challenge_class = getattr(module, "Challenge", None)
    config = getattr(module, "CHALLENGE_CONFIG", {})
    benchmark = getattr(module, "CHALLENGE_BENCHMARK", None)
    commands = _validate_commands(getattr(module, "CHALLENGE_COMMANDS", None))
    if not isinstance(name, str) or not name.strip():
        raise ValueError("script must define a non-empty string CHALLENGE_NAME")
    if not isinstance(challenge_class, type):
        raise ValueError("script must define a Challenge class")
    if not isinstance(config, dict) or not all(isinstance(key, str) for key in config):
        raise ValueError("CHALLENGE_CONFIG must be a dictionary with string keys")
    try:
        json.dumps(config)
    except (TypeError, ValueError) as exc:
        raise ValueError("CHALLENGE_CONFIG must contain only JSON-serializable values") from exc
    if benchmark is not None:
        if not isinstance(benchmark, dict):
            raise ValueError("CHALLENGE_BENCHMARK must be a dictionary")
        try:
            json.dumps(benchmark)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "CHALLENGE_BENCHMARK must contain only JSON-serializable values"
            ) from exc
        from genesis.benchmark import validate_benchmark_config
        benchmark = validate_benchmark_config(benchmark)

    challenge = challenge_class(random.Random(731), 1.5, 0.2, 4, **config)
    first_observation = challenge.observe()
    if not isinstance(first_observation, Observation):
        raise TypeError("Challenge.observe() must return genesis.sandbox.challenge.Observation")
    first_state = challenge.state_for_evaluator()
    if not isinstance(first_state, ChallengeState):
        raise TypeError("Challenge.state_for_evaluator() must return ChallengeState")
    _validate_values(first_observation, first_state)
    advance_result = challenge.advance()
    if advance_result is not None:
        raise TypeError("Challenge.advance() must return None")
    second_observation = challenge.observe()
    second_state = challenge.state_for_evaluator()
    if not isinstance(second_observation, Observation):
        raise TypeError("Challenge.observe() must return Observation after advance()")
    if not isinstance(second_state, ChallengeState):
        raise TypeError("Challenge.state_for_evaluator() must return ChallengeState after advance()")
    _validate_values(second_observation, second_state)
    return ChallengeDefinition(
        name.strip(), challenge_class, dict(config), source_path, digest,
        dict(benchmark) if benchmark is not None else None,
        commands,
    )


def _read_registry(path: str | Path) -> dict[str, Any]:
    registry_path = Path(path)
    if not registry_path.exists():
        return {"version": 1, "challenges": {}}
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read challenge registry {registry_path}: {exc}") from exc
    if (not isinstance(registry, dict) or registry.get("version") != 1
            or not isinstance(registry.get("challenges"), dict)):
        raise ValueError(f"invalid challenge registry format: {registry_path}")
    for name, entry in registry["challenges"].items():
        if (not isinstance(name, str) or not name
                or not isinstance(entry, dict)
                or not isinstance(entry.get("path"), str)
                or not isinstance(entry.get("sha256"), str)):
            raise ValueError(f"invalid challenge registry entry in {registry_path}")
    return registry


def registered_challenge_names(path: str | Path = CHALLENGE_REGISTRY_PATH) -> list[str]:
    """Return names from the persistent local challenge registry."""
    return sorted(_read_registry(path)["challenges"])


def register_challenge(definition: ChallengeDefinition,
                       path: str | Path = CHALLENGE_REGISTRY_PATH) -> Path:
    """Persist a validated local script registration without rewriting source code."""
    registry_path = Path(path)
    registry = _read_registry(registry_path)
    registry["challenges"][definition.name] = {
        "path": str(definition.path),
        "sha256": definition.sha256,
    }
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = registry_path.with_name(
        f".{registry_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary_path.write_text(
            json.dumps(registry, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, registry_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return registry_path


def load_registered_challenge(name: str,
                              path: str | Path = CHALLENGE_REGISTRY_PATH) -> ChallengeDefinition:
    """Load a persisted challenge and reject scripts changed since registration."""
    registry_path = Path(path)
    entry = _read_registry(registry_path)["challenges"].get(name)
    if entry is None:
        raise ValueError(f"challenge {name!r} is not registered in {registry_path}")
    script_path = Path(entry["path"])
    if not script_path.is_file():
        raise FileNotFoundError(
            f"registered challenge script is missing: {script_path}; "
            "run --check-challenge with its new path")
    source = script_path.read_text(encoding="utf-8-sig")
    if hashlib.sha256(source.encode("utf-8")).hexdigest() != entry["sha256"]:
        raise ValueError(
            f"registered challenge {name!r} changed since validation; "
            f"run --check-challenge again for {script_path}")
    definition = load_challenge_script(script_path)
    if definition.name != name:
        raise ValueError(
            f"registered challenge script now declares {definition.name!r}, not {name!r}; "
            f"run --check-challenge again for {script_path}")
    return definition


def _validate_values(observation: Observation, state: ChallengeState) -> None:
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
    if not isinstance(observation.features, tuple) or not all(
            isinstance(value, (int, float)) and math.isfinite(value)
            for value in observation.features):
        raise ValueError("observation.features must be a tuple of finite numbers")
    if (observation.feedback is not None
            and (not isinstance(observation.feedback, (int, float))
                 or not math.isfinite(observation.feedback))):
        raise ValueError("observation.feedback must be a finite number or None")


def describe_challenge(definition: ChallengeDefinition) -> dict[str, Any]:
    return {
        "status": "valid",
        "challenge_name": definition.name,
        "challenge_class": definition.challenge_class.__name__,
        "challenge_config": definition.config,
        "script_path": str(definition.path),
        "sha256": definition.sha256,
        "challenge_benchmark": definition.benchmark,
        "commands": {name: spec.get("help") or ""
                     for name, spec in sorted((definition.commands or {}).items())},
        "registered": True,
        "checks": [
            "Python syntax compiles",
            "Challenge can be constructed with (rng, initial_intensity, initial_volatility, steps, **config)",
            "observe() returns Observation before and after advance()",
            "advance() returns None",
            "state_for_evaluator() returns ChallengeState before and after advance()",
        ],
    }
