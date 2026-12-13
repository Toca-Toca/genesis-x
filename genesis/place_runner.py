"""Continuous place runner: per-region reward windows, all regions must pass."""
from __future__ import annotations

import json
import math
import os
import random
import statistics
import time
import uuid
from pathlib import Path
from typing import Any

from genesis.core.memory import AdaptiveModelMemory, adaptive_model_key
from genesis.core.organism import Genesis
from genesis.place_loader import PlaceDefinition
from genesis.sandbox.challenge import ChallengeState, Observation
from genesis.sandbox.evaluator import evaluate
from genesis.sandbox.place import CompositePlace

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    for attempt in range(6):
        try:
            os.replace(temporary, path)
            return
        except PermissionError as exc:
            if attempt == 5:
                raise PermissionError(
                    f"could not replace {path}; previous checkpoint remains intact and "
                    f"the newer checkpoint is recoverable at {temporary}") from exc
            time.sleep(0.05 * (2 ** attempt))


def _recovery_delay(rows: list[dict], impact_step: int, window: int = 30) -> int | None:
    """Steps until the rolling post-impact reward mean returns to the
    pre-impact level; None when it never recovers within the run."""
    pre = [row["reward"] for row in rows if row["step"] <= impact_step]
    if len(pre) < window:
        return None
    baseline = statistics.fmean(pre[-window:])
    post = [(row["step"], row["reward"]) for row in rows if row["step"] > impact_step]
    if len(post) < window:
        return None
    rolling = [row[1] for row in post]
    for i in range(window, len(rolling) + 1):
        if statistics.fmean(rolling[i - window:i]) >= baseline:
            return post[i - 1][0] - impact_step
    return None


def _event_shock(rows: list[dict], event_step: int) -> tuple[float | None, int | None]:
    """Worst reward after the event step and the step it happened on."""
    post = [(row["step"], row["reward"]) for row in rows if row["step"] > event_step]
    if not post:
        return None, None
    worst_step, worst_reward = min(post, key=lambda item: item[1])
    return worst_reward, worst_step


def run_place_until_adapted(*, seed: int | None, place_definition: PlaceDefinition,
                            target_reward: float = 0.86,
                            minimum_window_improvement: float = 0.005,
                            window_size: int = 60, target_windows: int = 2,
                            max_steps: int | None = None, live_log: bool = True,
                            output_dir: str | Path | None = None,
                            model_memory_path: str | Path | None = None,
                            resume: bool = False) -> dict[str, Any]:
    """Run a place until every region meets the reward target for target_windows
    consecutive clean windows. A clean window is one spent entirely in a single
    region; windows spanning a transition update nothing."""
    if not 0.0 < target_reward <= 1.0:
        raise ValueError("target_reward must be in (0, 1]")
    if minimum_window_improvement < 0.0:
        raise ValueError("minimum_window_improvement must be non-negative")
    if window_size < 1 or target_windows < 1:
        raise ValueError("window_size and target_windows must be positive")
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive when provided")

    model_memory_path = (
        Path(model_memory_path) if model_memory_path is not None
        else PROJECT_ROOT / "data" / "adaptive-model-memory.json")
    output = Path(output_dir) if output_dir is not None else (
        PROJECT_ROOT / "data" / f"place-loop-{place_definition.name}-{seed}"
        if seed is not None else None)
    if output is None:
        raise ValueError("provide a seed or output_dir")
    checkpoint_path = output / "checkpoint.json"
    log_path = output / "steps.jsonl"
    summary_path = output / "summary.json"

    place_identity = {"name": place_definition.name, "path": str(place_definition.path),
                      "sha256": place_definition.sha256}
    settings = {"target_reward": target_reward,
                "minimum_window_improvement": minimum_window_improvement,
                "window_size": window_size, "target_windows": target_windows}

    if resume:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"no checkpoint found in {output}; cannot resume")
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("version") != 1 or checkpoint.get("kind") != "place":
            raise ValueError("unsupported place checkpoint format")
        if checkpoint.get("place") != place_identity:
            raise ValueError("resume place script differs from checkpoint")
        if checkpoint.get("settings") != settings:
            raise ValueError("resume target or window settings differ from checkpoint")
        if checkpoint.get("status") == "target_reached":
            raise ValueError("this place run already met its targets")
        seed = int(checkpoint["seed"])
        rng = random.Random(seed)
        rng.setstate(_tuplify(checkpoint["rng_state"]))
        place = place_definition.place_class(rng, **place_definition.config)
        if not hasattr(place, "load_state"):
            raise ValueError(
                "this place does not support checkpoint resume; start a new run")
        place.load_state(checkpoint["place_state"])
        initial_genome = float(checkpoint["initial_genome"])
        organism = Genesis(
            genome=float(checkpoint["organism"]["genome"]),
            signal_history=[float(v) for v in checkpoint["organism"]["signal_history"]],
        )
        organism.load_adaptive_state(checkpoint["organism"]["adaptive_state"])
        model_memory_key = checkpoint.get("model_memory_key")
        model_memory_loaded = bool(checkpoint.get("model_memory_loaded", False))
        completed_steps = int(checkpoint["completed_steps"])
        current_window = [tuple(row) for row in checkpoint["current_window"]]
        region_streaks = {str(k): int(v) for k, v in checkpoint["region_streaks"].items()}
        reward_total = float(checkpoint["reward_total"])
        delta_total = float(checkpoint["delta_total"])
        pending_observation = None
    else:
        if seed is None:
            raise ValueError("seed must be provided when starting a run")
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(
                f"loop output directory is not empty: {output}; use --resume to continue")
        output.mkdir(parents=True, exist_ok=True)
        rng = random.Random(seed)
        place = place_definition.place_class(rng, **place_definition.config)
        first_observation = place.observe()
        if not isinstance(first_observation, Observation):
            raise TypeError("Place.observe() must return Observation")
        initial_genome = first_observation.signal
        organism = Genesis(genome=initial_genome)
        schema_id = place_definition.sha256
        model_memory_key = adaptive_model_key(
            f"place:{place_definition.name}", len(first_observation.features), schema_id)
        adaptive_memory = AdaptiveModelMemory(model_memory_path)
        saved_model = adaptive_memory.load(model_memory_key)
        model_memory_loaded = False
        if saved_model is not None:
            organism.load_adaptive_state(saved_model)
            model_memory_loaded = True
        completed_steps = 0
        current_window = []
        region_streaks = {name: 0 for name in place.region_ids()}
        reward_total = 0.0
        delta_total = 0.0
        pending_observation = first_observation

    if max_steps is not None and max_steps <= completed_steps:
        raise ValueError("max_steps must be greater than the checkpoint step count")

    region_ids = place.region_ids()
    status = "running"
    adaptive_memory = AdaptiveModelMemory(model_memory_path)
    checkpoint: dict[str, Any] = {}
    flood_event: dict | None = None
    flood_model_snapshot: tuple[list[float], int] | None = None
    try:
        with log_path.open("a" if resume else "w", encoding="utf-8") as log:
            while True:
                if max_steps is not None and completed_steps >= max_steps:
                    status = "max_steps_reached"
                    break
                observation = (pending_observation
                               if pending_observation is not None else place.observe())
                pending_observation = None
                if not isinstance(observation, Observation):
                    raise TypeError("Place.observe() must return Observation")
                organism.adapt(observation)
                evaluator_state = place.state_for_evaluator()
                if not isinstance(evaluator_state, ChallengeState):
                    raise TypeError("Place.state_for_evaluator() must return ChallengeState")
                reward, distance = evaluate(organism, evaluator_state)
                baseline_reward, _ = evaluate(Genesis(genome=initial_genome), evaluator_state)
                delta = reward - baseline_reward
                region = place.region_id()
                if region not in region_ids:
                    raise ValueError(
                        f"Place.region_id() returned {region!r}, not in region_ids()")
                reward_total += reward
                delta_total += delta
                completed_steps += 1
                current_window.append((region, reward, delta))

                if flood_event is None and hasattr(place, "flood_event"):
                    detected = place.flood_event()
                    if detected is not None:
                        flood_event = detected
                        flood_model_snapshot = (
                            list(organism.feature_weights), organism.feature_updates)

                row = {"place": place_definition.name, "seed": seed,
                       "step": completed_steps,
                       "position": list(place.position()), "region": region,
                       "observation": {"intensity": observation.intensity,
                                       "volatility": observation.volatility,
                                       "signal": observation.signal,
                                       "features": observation.features,
                                       "feedback": observation.feedback},
                       "genome": organism.genome, "reward": reward,
                       "frozen_baseline_reward": baseline_reward,
                       "reward_delta_vs_frozen_baseline": delta,
                       "distance": distance}
                log.write(json.dumps(row, sort_keys=True) + "\n")
                log.flush()
                if live_log:
                    print(f"place={place_definition.name} step={completed_steps} "
                          f"region={region} reward={reward:.6f} "
                          f"target={target_reward:.6f}", flush=True)

                if len(current_window) == window_size:
                    window_regions = {entry[0] for entry in current_window}
                    if len(window_regions) == 1:
                        region_name = window_regions.pop()
                        mean_reward = statistics.fmean(entry[1] for entry in current_window)
                        mean_delta = statistics.fmean(entry[2] for entry in current_window)
                        target_met = (mean_reward >= target_reward
                                      and mean_delta >= minimum_window_improvement)
                        region_streaks[region_name] = (
                            region_streaks[region_name] + 1 if target_met else 0)
                        if live_log:
                            print(f"window_end={completed_steps} region={region_name} "
                                  f"mean_reward={mean_reward:.6f} mean_delta={mean_delta:.6f} "
                                  f"streak={region_streaks[region_name]}/{target_windows}",
                                  flush=True)
                        if all(streak >= target_windows
                               for streak in region_streaks.values()):
                            status = "target_reached"
                    current_window.clear()

                place.advance()
                checkpoint = {
                    "version": 1, "kind": "place", "status": status,
                    "place": place_identity, "settings": settings, "seed": seed,
                    "rng_state": rng.getstate(), "initial_genome": initial_genome,
                    "organism": {"genome": organism.genome,
                                 "signal_history": organism.signal_history,
                                 "adaptive_state": organism.adaptive_state()},
                    "model_memory_key": model_memory_key,
                    "model_memory_loaded": model_memory_loaded,
                    "place_state": place.export_state(),
                    "completed_steps": completed_steps,
                    "current_window": current_window,
                    "region_streaks": region_streaks,
                    "reward_total": reward_total, "delta_total": delta_total,
                }
                _atomic_json(checkpoint_path, checkpoint)
                if status == "target_reached":
                    break
    except KeyboardInterrupt:
        status = "interrupted"
        if live_log:
            print(f"place loop interrupted at step={completed_steps}; checkpoint saved",
                  flush=True)

    if organism.feature_updates:
        adaptive_memory.save(model_memory_key, organism.adaptive_state())

    impulse_event = (place.impulse_event()
                     if hasattr(place, "impulse_event") else None)
    flood_summary = None
    if flood_event is not None and flood_model_snapshot is not None:
        rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        worst_reward, worst_step = _event_shock(rows, flood_event["step"])
        snapshot_weights, snapshot_updates = flood_model_snapshot
        weight_shift = (math.dist(organism.feature_weights, snapshot_weights)
                        if snapshot_weights else None)
        flood_summary = {**flood_event,
                         "recovery_delay_steps": _recovery_delay(rows, flood_event["step"]),
                         "worst_reward": worst_reward,
                         "worst_reward_step": worst_step,
                         "model_weight_shift": weight_shift,
                         "model_updates_since_event": organism.feature_updates - snapshot_updates}
    impulse_summary = None
    if impulse_event is not None:
        if flood_summary is None:
            rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
        worst_reward, worst_step = _event_shock(rows, impulse_event["step"])
        impulse_summary = {**impulse_event,
                           "recovery_delay_steps": _recovery_delay(rows, impulse_event["step"]),
                           "worst_reward": worst_reward,
                           "worst_reward_step": worst_step}

    result = {
        "status": status, "place": place_definition.name,
        "target_reward": target_reward,
        "minimum_window_improvement": minimum_window_improvement,
        "target_windows": target_windows, "window_size": window_size, "seed": seed,
        "steps_completed": completed_steps, "initial_genome": initial_genome,
        "final_genome": organism.genome,
        "mean_reward": reward_total / completed_steps if completed_steps else 0.0,
        "mean_reward_delta_vs_frozen_baseline": (
            delta_total / completed_steps if completed_steps else 0.0),
        "region_streaks": region_streaks,
        "regions_passed": [name for name in region_ids
                           if region_streaks.get(name, 0) >= target_windows],
        "model_memory_path": str(model_memory_path),
        "adaptive_model_memory_loaded": model_memory_loaded,
        "impulse": impulse_summary,
        "flood": flood_summary,
        "log_path": str(log_path), "checkpoint_path": str(checkpoint_path),
    }
    if checkpoint:
        checkpoint["status"] = status
        _atomic_json(checkpoint_path, checkpoint)
    _atomic_json(summary_path, result)
    return result


def _tuplify(value: Any) -> Any:
    return tuple(_tuplify(item) for item in value) if isinstance(value, list) else value


# Re-exported for CLI convenience and tests.
BUILTIN_PLACE = CompositePlace
