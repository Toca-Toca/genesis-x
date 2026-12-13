"""Continuous challenge runner with an explicit reward target and resumable checkpoints."""
from __future__ import annotations

import json
import os
import random
import statistics
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from genesis.sandbox.radiation import RadiationDoseField
from genesis.sandbox.storm import STORM_FAMILIES
from genesis.challenge_loader import ChallengeDefinition
from genesis.core.memory import (AdaptiveModelMemory, ExperienceMemory,
                                 adaptive_model_key)
from genesis.core.organism import Genesis, learning_observation
from genesis.sandbox.challenge import (ChallengeState, CustomPulseField, DynamicField,
                                       NoiseShiftField, Observation, PeriodicField,
                                       RegimeShiftField)
from genesis.sandbox.evaluator import evaluate

CHALLENGE_FACTORIES = {
    "dynamic": DynamicField,
    "periodic": PeriodicField,
    "regime_shift": RegimeShiftField,
    "noise_shift": NoiseShiftField,
    "custom_pulse": CustomPulseField,
    "radiation_dose": RadiationDoseField,
    **STORM_FAMILIES,
}
CHALLENGE_DEFAULT_CONFIGS = {
    "radiation_dose": {"pulse_period": 6, "pulse_width": 2, "dose_step": 0.5},
}
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Experience-memory retrieval defaults for the continuous loop. The stored
# context is [mean_intensity, mean_volatility, intensity_change,
# volatility_change]; scales keep intensity from dominating the distance.
EXPERIENCE_MEMORY_DISTANCE = 0.5
EXPERIENCE_MEMORY_SCALES = [2.0, 1.0, 1.0, 1.0]
EXPERIENCE_MEMORY_WEIGHT = 0.5


def _default_data_path(filename: str) -> Path:
    return PROJECT_ROOT / "data" / filename


def _tuplify(value: Any) -> Any:
    return tuple(_tuplify(item) for item in value) if isinstance(value, list) else value


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp")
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


def _truncate_log_to_step(path: Path, completed_steps: int) -> None:
    if not path.exists():
        raise FileNotFoundError(f"resume log is missing: {path}")
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and int(json.loads(line)["step"]) <= completed_steps:
            kept.append(line)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _challenge_state(challenge: Any) -> dict[str, Any]:
    state = {key: value for key, value in vars(challenge).items()
             if key not in {"rng", "_rng"}}
    try:
        json.dumps(state)
    except (TypeError, ValueError) as exc:
        raise TypeError("challenge state must contain only JSON-serializable values for checkpoint resume") from exc
    return state


def run_until_adapted(*, seed: int | None, challenge_name: str = "radiation_dose",
                      target_reward: float = 0.86, max_steps: int | None = None,
                      minimum_window_improvement: float = 0.005,
                      window_size: int = 60, target_windows: int = 2,
                      live_log: bool = True, output_dir: str | Path | None = None,
                      model_memory_path: str | Path | None = None,
                      experience_memory_path: str | Path | None = None,
                      resume: bool = False,
                      challenge_definition: ChallengeDefinition | None = None) -> dict[str, Any]:
    """Run until target reward holds for consecutive windows; uncapped by default."""
    model_memory_path = (
        Path(model_memory_path) if model_memory_path is not None
        else _default_data_path("adaptive-model-memory.json"))
    experience_memory_path = (
        Path(experience_memory_path) if experience_memory_path is not None
        else _default_data_path("experience-memory.json"))
    if challenge_definition is not None:
        challenge_name = challenge_definition.name
        factory = challenge_definition.challenge_class
        challenge_config = dict(challenge_definition.config)
        script_identity = {"path": str(challenge_definition.path), "sha256": challenge_definition.sha256}
    else:
        if challenge_name not in CHALLENGE_FACTORIES:
            raise ValueError(f"unknown challenge {challenge_name!r}; choose from {', '.join(CHALLENGE_FACTORIES)}")
        factory = CHALLENGE_FACTORIES[challenge_name]
        challenge_config = dict(CHALLENGE_DEFAULT_CONFIGS.get(challenge_name, {}))
        script_identity = None
    if not 0.0 < target_reward <= 1.0:
        raise ValueError("target_reward must be in (0, 1]")
    if minimum_window_improvement < 0.0:
        raise ValueError("minimum_window_improvement must be non-negative")
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive when provided")
    if window_size < 1 or target_windows < 1:
        raise ValueError("window_size and target_windows must be positive")
    window_history_limit = max(20, target_windows)

    output = Path(output_dir) if output_dir is not None else (
        _default_data_path(f"challenge-loop-{challenge_name}-{seed}")
        if seed is not None else None)
    if output is None:
        raise ValueError("provide a seed or output_dir")
    checkpoint_path = output / "checkpoint.json"
    log_path = output / "steps.jsonl"
    summary_path = output / "summary.json"
    adaptive_memory = AdaptiveModelMemory(model_memory_path)
    model_memory_key: str | None = None
    model_memory_loaded = False
    settings = {"challenge": challenge_name, "target_reward": target_reward,
                "minimum_window_improvement": minimum_window_improvement,
                "learner": "robust_signal_tracker_v1",
                "window_size": window_size, "target_windows": target_windows,
                "challenge_config": challenge_config, "script": script_identity}

    if resume:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"no checkpoint found in {output}; cannot resume")
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if (checkpoint.get("version") == 2 and challenge_definition is None
                and "script" not in checkpoint.get("settings", {})):
            checkpoint["settings"]["script"] = None
        if checkpoint.get("version") in {1, 2, 3, 4}:
            checkpoint.setdefault("settings", {}).setdefault("minimum_window_improvement", 0.005)
            checkpoint.setdefault("settings", {}).setdefault("learner", "legacy_raw_signal_follow_v0")
        learner_upgrade = checkpoint.get("settings", {}).get("learner") != settings["learner"]
        target_window_extension = False
        if checkpoint.get("version") == 1 and challenge_name == "radiation_dose":
            legacy_settings = checkpoint.get("settings", {})
            if (legacy_settings.get("target_reward") != target_reward
                    or legacy_settings.get("window_size") != window_size
                    or legacy_settings.get("target_windows") != target_windows
                    or legacy_settings.get("challenge_config") != challenge_config):
                raise ValueError("resume challenge, target, or window settings differ from checkpoint")
            checkpoint["challenge_horizon"] = 1200
            checkpoint["challenge_state"] = {
                "_step": checkpoint["challenge_step"],
                "_target_index": checkpoint["target_index"],
                "_intensity_index": checkpoint["intensity_index"],
                "_volatility": checkpoint["volatility"],
            }
            checkpoint["version"] = 2
            checkpoint["settings"] = settings
        elif checkpoint.get("settings") != settings:
            compatible_settings = dict(checkpoint.get("settings", {}))
            saved_target_windows = int(compatible_settings.get("target_windows", 0))
            target_window_extension = target_windows > saved_target_windows
            if target_window_extension:
                compatible_settings["target_windows"] = target_windows
            if learner_upgrade:
                compatible_settings["learner"] = settings["learner"]
            if compatible_settings != settings or not (learner_upgrade or target_window_extension):
                raise ValueError("resume challenge, target, or window settings differ from checkpoint")
            checkpoint["settings"] = settings
        seed = int(checkpoint["seed"])
        rng = random.Random(seed)
        initial_intensity = float(checkpoint["initial_intensity"])
        initial_volatility = float(checkpoint["initial_volatility"])
        horizon = int(checkpoint["challenge_horizon"])
        challenge = factory(rng, initial_intensity, initial_volatility, horizon, **challenge_config)
        for key, value in checkpoint["challenge_state"].items():
            setattr(challenge, key, value)
        rng.setstate(_tuplify(checkpoint["rng_state"]))
        organism = Genesis(
            genome=float(checkpoint["genome"]),
            signal_history=[float(value) for value in checkpoint.get("organism_signal_history", [])],
        )
        organism.load_adaptive_state(
            checkpoint.get("organism_adaptive_state", {})
        )
        model_memory_key = checkpoint.get("model_memory_key")
        model_memory_loaded = bool(checkpoint.get("model_memory_loaded", False))
        initial_genome = float(checkpoint["initial_genome"])
        completed_steps = int(checkpoint["completed_steps"])
        current_window = [float(value) for value in checkpoint["current_window"]]
        current_delta_window = [float(value) for value in checkpoint.get("current_delta_window", [])]
        target_streak = int(checkpoint["target_streak"])
        reward_total = float(checkpoint["reward_total"])
        delta_total = float(checkpoint["delta_total"])
        observation_stats = checkpoint["observation_stats"]
        window_scores = [float(value) for value in checkpoint["window_scores"]][-window_history_limit:]
        _truncate_log_to_step(log_path, completed_steps)
        if len(current_delta_window) != len(current_window):
            tail_rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
                         if line.strip()][-len(current_window):] if current_window else []
            current_delta_window = [float(row["reward_delta_vs_frozen_baseline"]) for row in tail_rows]
        window_deltas = [float(value) for value in checkpoint.get("window_deltas", [])][-window_history_limit:]
        if checkpoint.get("status") == "target_reached":
            if target_window_extension:
                challenge.advance()
                checkpoint.update({
                    "version": 4, "status": "running", "settings": settings,
                    "challenge_state": _challenge_state(challenge),
                    "rng_state": rng.getstate(), "current_window": current_window,
                    "current_delta_window": current_delta_window,
                    "target_streak": target_streak, "window_scores": window_scores,
                    "window_deltas": window_deltas,
                })
                _atomic_json(checkpoint_path, checkpoint)
            elif "window_deltas" in checkpoint and not learner_upgrade:
                raise ValueError("this run already met its reward and baseline-improvement targets")
            else:
                rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
                        if line.strip()]
                complete_windows = [rows[index:index + window_size]
                                    for index in range(0, len(rows) - window_size + 1, window_size)]
                window_deltas = [statistics.fmean(float(row["reward_delta_vs_frozen_baseline"])
                                                  for row in block)
                                 for block in complete_windows]
                recent = complete_windows[-target_windows:]
                was_true_success = (len(recent) == target_windows and all(
                    statistics.fmean(float(row["reward"]) for row in block) >= target_reward
                    and statistics.fmean(float(row["reward_delta_vs_frozen_baseline"])
                                         for row in block) >= minimum_window_improvement
                    for block in recent))
                if was_true_success and not learner_upgrade:
                    raise ValueError("this run already met its reward and baseline-improvement targets")
                challenge.advance()
                current_window = []
                current_delta_window = []
                target_streak = 0
                checkpoint.update({
                    "version": 4, "status": "running", "settings": settings,
                    "challenge_horizon": horizon, "challenge_state": _challenge_state(challenge),
                    "rng_state": rng.getstate(), "current_window": current_window,
                    "current_delta_window": current_delta_window, "target_streak": target_streak,
                    "window_scores": window_scores, "window_deltas": window_deltas,
                })
                _atomic_json(checkpoint_path, checkpoint)
    else:
        if seed is None:
            raise ValueError("seed must be provided when starting a run")
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"loop output directory is not empty: {output}; use --resume to continue")
        output.mkdir(parents=True, exist_ok=True)
        rng = random.Random(seed)
        initial_intensity = rng.uniform(0.5, 5.0)
        initial_volatility = rng.uniform(0.05, 0.8)
        horizon = max_steps or 1200
        challenge = factory(rng, initial_intensity, initial_volatility, horizon, **challenge_config)
        first_observation = challenge.observe()
        if not isinstance(first_observation, Observation):
            raise TypeError("challenge observe() must return Observation")
        initial_genome = first_observation.signal
        organism = Genesis(genome=initial_genome)
        schema_id = challenge_definition.sha256 if challenge_definition else "builtin"
        model_observation = learning_observation(first_observation)
        candidate_model_key = adaptive_model_key(
            challenge_name, len(model_observation.features), schema_id)
        saved_model = adaptive_memory.load(candidate_model_key)
        if first_observation.features or saved_model is not None:
            model_memory_key = candidate_model_key
            first_observation = model_observation
            if saved_model is not None:
                organism.load_adaptive_state(saved_model)
                model_memory_loaded = True
        completed_steps = 0
        experience_used = False
        experience_records = 0
        if experience_memory_path.exists():
            experience_memory = ExperienceMemory(experience_memory_path)
            experience_records = len(experience_memory.records)
            experience_used = organism.initialize(
                experience_memory,
                [first_observation.intensity, first_observation.volatility, 0.0, 0.0],
                max_memory_distance=EXPERIENCE_MEMORY_DISTANCE,
                context_scales=EXPERIENCE_MEMORY_SCALES,
                memory_strategy="best_reward",
                memory_weight=EXPERIENCE_MEMORY_WEIGHT,
            )
        current_window = []
        current_delta_window = []
        target_streak = 0
        reward_total = 0.0
        delta_total = 0.0
        observation_stats = {"count": 0, "first_intensity": None, "last_intensity": None,
                             "first_volatility": None, "last_volatility": None,
                             "sum_intensity": 0.0, "sum_volatility": 0.0}
        window_scores = []
        window_deltas = []
        pending_observation = first_observation
        checkpoint = {}

    if resume:
        pending_observation = None
        experience_used = False
        experience_records = 0
    if max_steps is not None and max_steps <= completed_steps:
        raise ValueError("max_steps must be greater than the checkpoint step count")

    status = "running"
    try:
        with log_path.open("a" if resume else "w", encoding="utf-8") as log:
            while True:
                if max_steps is not None and completed_steps >= max_steps:
                    status = "max_steps_reached"
                    break
                observation = pending_observation if pending_observation is not None else challenge.observe()
                pending_observation = None
                if not isinstance(observation, Observation):
                    raise TypeError("challenge observe() must return Observation")
                if model_memory_key is not None:
                    observation = learning_observation(observation)
                organism.adapt(observation)
                evaluator_state = challenge.state_for_evaluator()
                if not isinstance(evaluator_state, ChallengeState):
                    raise TypeError("challenge state_for_evaluator() must return ChallengeState")
                reward, distance = evaluate(organism, evaluator_state)
                baseline_reward, _ = evaluate(Genesis(genome=initial_genome), evaluator_state)
                delta = reward - baseline_reward
                reward_total += reward
                delta_total += delta
                completed_steps += 1
                current_window.append(reward)
                current_delta_window.append(delta)

                count = int(observation_stats["count"])
                if count == 0:
                    observation_stats["first_intensity"] = observation.intensity
                    observation_stats["first_volatility"] = observation.volatility
                observation_stats["last_intensity"] = observation.intensity
                observation_stats["last_volatility"] = observation.volatility
                observation_stats["sum_intensity"] += observation.intensity
                observation_stats["sum_volatility"] += observation.volatility
                observation_stats["count"] = count + 1

                row = {"challenge": challenge_name, "seed": seed, "step": completed_steps,
                       "observation": {"intensity": observation.intensity,
                                       "volatility": observation.volatility,
                                       "signal": observation.signal,
                                       "features": observation.features,
                                       "feedback": observation.feedback},
                       "genome": organism.genome, "reward": reward,
                       "frozen_baseline_reward": baseline_reward,
                       "reward_delta_vs_frozen_baseline": delta, "distance": distance}
                log.write(json.dumps(row, sort_keys=True) + "\n")
                log.flush()
                if live_log:
                    print(f"challenge={challenge_name} step={completed_steps} "
                          f"reward={reward:.6f} target={target_reward:.6f}", flush=True)

                if len(current_window) == window_size:
                    window_score = statistics.fmean(current_window)
                    window_delta = statistics.fmean(current_delta_window)
                    window_scores.append(window_score)
                    window_deltas.append(window_delta)
                    del window_scores[:-window_history_limit]
                    del window_deltas[:-window_history_limit]
                    current_window.clear()
                    current_delta_window.clear()
                    target_met = (window_score >= target_reward
                                  and window_delta >= minimum_window_improvement)
                    target_streak = target_streak + 1 if target_met else 0
                    if live_log:
                        print(f"window_end={completed_steps} mean_reward={window_score:.6f} "
                              f"mean_delta_vs_baseline={window_delta:.6f} "
                              f"target_streak={target_streak}/{target_windows}", flush=True)
                    if target_streak >= target_windows:
                        status = "target_reached"

                if status != "target_reached":
                    challenge.advance()

                checkpoint = {
                    "version": 4, "status": status, "seed": seed, "settings": settings,
                    "initial_intensity": initial_intensity,
                    "initial_volatility": initial_volatility,
                    "challenge_horizon": horizon,
                    "challenge_state": _challenge_state(challenge),
                    "rng_state": rng.getstate(), "genome": organism.genome,
                    "organism_signal_history": organism.signal_history,
                    "organism_adaptive_state": organism.adaptive_state(),
                    "model_memory_key": model_memory_key,
                    "model_memory_loaded": model_memory_loaded,
                    "initial_genome": initial_genome, "completed_steps": completed_steps,
                    "current_window": current_window, "target_streak": target_streak,
                    "current_delta_window": current_delta_window,
                    "reward_total": reward_total, "delta_total": delta_total,
                    "observation_stats": observation_stats, "window_scores": window_scores,
                    "window_deltas": window_deltas,
                }
                _atomic_json(checkpoint_path, checkpoint)
                if status == "target_reached":
                    break
    except KeyboardInterrupt:
        status = "interrupted"
        if live_log:
            print(f"loop interrupted at step={completed_steps}; checkpoint saved", flush=True)

    mean_reward = reward_total / completed_steps if completed_steps else 0.0
    if model_memory_key is not None and organism.feature_updates:
        adaptive_memory.save(model_memory_key, organism.adaptive_state())
    if status == "target_reached":
        count = observation_stats["count"]
        context = [observation_stats["sum_intensity"] / count,
                   observation_stats["sum_volatility"] / count,
                   observation_stats["last_intensity"] - observation_stats["first_intensity"],
                   observation_stats["last_volatility"] - observation_stats["first_volatility"]]
        memory = ExperienceMemory(experience_memory_path)
        memory.add(context, organism.genome, statistics.fmean(window_scores[-target_windows:]))
        memory.save()
        experience_records = len(memory.records)

    result = {
        "status": status, "challenge": challenge_name, "target_reward": target_reward,
        "minimum_window_improvement": minimum_window_improvement,
        "target_windows": target_windows, "window_size": window_size, "seed": seed,
        "steps_completed": completed_steps, "initial_genome": initial_genome,
        "final_genome": organism.genome, "mean_reward": mean_reward,
        "mean_reward_delta_vs_frozen_baseline": delta_total / completed_steps if completed_steps else 0.0,
        "recent_window_mean_rewards": window_scores[-20:],
        "recent_window_mean_deltas_vs_frozen_baseline": window_deltas[-20:],
        "target_window_mean_reward": (statistics.fmean(window_scores[-target_windows:])
                                       if status == "target_reached" else None),
        "target_window_mean_delta_vs_frozen_baseline": (statistics.fmean(window_deltas[-target_windows:])
                                                        if status == "target_reached" else None),
        "challenge_factory": factory.__name__, "challenge_config": challenge_config,
        "log_path": str(log_path), "checkpoint_path": str(checkpoint_path),
        "memory_path": str(experience_memory_path) if status == "target_reached" else None,
        "experience_memory": {
            "path": str(experience_memory_path),
            "used": experience_used,
            "records": experience_records,
        },
        "adaptive_model_memory_path": (str(model_memory_path)
                                       if model_memory_key is not None else None),
        "adaptive_model_memory_loaded": model_memory_loaded,
    }
    if checkpoint:
        checkpoint["status"] = status
        _atomic_json(checkpoint_path, checkpoint)
    _atomic_json(summary_path, result)
    return result




