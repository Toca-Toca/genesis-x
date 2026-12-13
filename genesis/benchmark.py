"""Challenge-neutral holdout benchmark runner."""
from __future__ import annotations

import math
import random
import statistics
from pathlib import Path
from typing import Any, Callable

from genesis.core.memory import AdaptiveModelMemory, adaptive_model_key
from genesis.core.organism import Genesis, learning_observation


_DEFAULT_BENCHMARK: dict[str, Any] = {
    "version": 1,
    "steps": 240,
    "warmup_steps": 30,
    "seeds": [821, 1907, 4411],
    "sensor_noise_scale": 0.15,
    "scenarios": [
        {"name": "low-intensity", "initial_intensity": 0.8, "initial_volatility": 0.1},
        {"name": "mid-intensity", "initial_intensity": 2.5, "initial_volatility": 0.3},
        {"name": "high-intensity", "initial_intensity": 4.5, "initial_volatility": 0.7},
    ],
    "metrics": {
        "error_scale": "target_relative",
        "mean_error_limit": 0.10,
        "p95_error_limit": 0.20,
        "require_baseline_improvement": True,
        "recovery_error_limit": 0.20,
        "recovery_limit_steps": 15,
        "recovery_hold_steps": 5,
    },
}

_DEFAULT_METRICS = _DEFAULT_BENCHMARK["metrics"]


def validate_benchmark_config(specification: dict[str, Any] | None) -> dict[str, Any]:
    if specification is None:
        specification = _DEFAULT_BENCHMARK
    if not isinstance(specification, dict):
        raise ValueError("benchmark specification must be a dictionary")
    allowed = {
        "version", "steps", "warmup_steps", "seeds", "sensor_noise_scale",
        "scenarios", "metrics", "training",
    }
    unknown = set(specification) - allowed
    if unknown:
        raise ValueError(f"unknown benchmark fields: {', '.join(sorted(unknown))}")
    config = {**_DEFAULT_BENCHMARK, **specification}
    if config["version"] != 1:
        raise ValueError("only benchmark specification version 1 is supported")
    if (not isinstance(config["steps"], int) or isinstance(config["steps"], bool)
            or config["steps"] < 2):
        raise ValueError("benchmark steps must be an integer of at least 2")
    if (not isinstance(config["warmup_steps"], int)
            or isinstance(config["warmup_steps"], bool)
            or not 0 <= config["warmup_steps"] < config["steps"]):
        raise ValueError("warmup_steps must be an integer between 0 and steps - 1")
    if (not isinstance(config["seeds"], list) or not config["seeds"]
            or any(not isinstance(seed, int) or isinstance(seed, bool)
                   for seed in config["seeds"])):
        raise ValueError("benchmark seeds must be a non-empty list of integers")
    if (not isinstance(config["sensor_noise_scale"], (int, float))
            or isinstance(config["sensor_noise_scale"], bool)
            or not math.isfinite(config["sensor_noise_scale"])
            or config["sensor_noise_scale"] <= 0):
        raise ValueError("sensor_noise_scale must be positive and finite")
    scenarios = config["scenarios"]
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("benchmark scenarios must be a non-empty list")
    normalized_scenarios = []
    for index, scenario in enumerate(scenarios):
        if not isinstance(scenario, dict):
            raise ValueError(f"benchmark scenario {index} must be a dictionary")
        allowed_scenario = {
            "name", "initial_intensity", "initial_volatility", "config", "events",
        }
        unknown = set(scenario) - allowed_scenario
        if unknown:
            raise ValueError(
                f"unknown fields in benchmark scenario {index}: {', '.join(sorted(unknown))}"
            )
        name = scenario.get("name")
        intensity = scenario.get("initial_intensity")
        volatility = scenario.get("initial_volatility")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"benchmark scenario {index} needs a non-empty name")
        for field, value in (("initial_intensity", intensity),
                             ("initial_volatility", volatility)):
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or not math.isfinite(value)):
                raise ValueError(f"scenario {name!r} {field} must be finite")
        if volatility <= 0:
            raise ValueError(f"scenario {name!r} initial_volatility must be positive")
        challenge_config = scenario.get("config", {})
        if not isinstance(challenge_config, dict):
            raise ValueError(f"scenario {name!r} config must be a dictionary")
        events = scenario.get("events", [])
        if not isinstance(events, list):
            raise ValueError(f"scenario {name!r} events must be a list")
        normalized_events = []
        for event in events:
            if not isinstance(event, dict):
                raise ValueError(f"scenario {name!r} benchmark events must be dictionaries")
            step = event.get("step")
            if (not isinstance(step, int) or isinstance(step, bool)
                    or not 0 <= step < config["steps"]):
                raise ValueError(
                    f"scenario {name!r} event step must be between 0 and steps - 1"
                )
            if not isinstance(event.get("type"), str) or not event["type"]:
                raise ValueError(f"scenario {name!r} events need a non-empty type")
            normalized_events.append(dict(event))
        normalized_scenarios.append({
            "name": name.strip(),
            "initial_intensity": float(intensity),
            "initial_volatility": float(volatility),
            "config": dict(challenge_config),
            "events": sorted(normalized_events, key=lambda event: event["step"]),
        })

    metrics = config["metrics"]
    if not isinstance(metrics, dict):
        raise ValueError("benchmark metrics must be a dictionary")
    unknown_metrics = set(metrics) - set(_DEFAULT_METRICS)
    if unknown_metrics:
        raise ValueError(f"unknown benchmark metrics: {', '.join(sorted(unknown_metrics))}")
    normalized_metrics = {**_DEFAULT_METRICS, **metrics}
    if (not isinstance(normalized_metrics["error_scale"], str)
            or normalized_metrics["error_scale"] not in {"target_relative", "sensor_noise"}):
        raise ValueError("benchmark error_scale must be 'target_relative' or 'sensor_noise'")
    for key in ("mean_error_limit", "p95_error_limit", "recovery_error_limit"):
        value = normalized_metrics[key]
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f"benchmark metric {key} must be positive and finite")
    if not isinstance(normalized_metrics["require_baseline_improvement"], bool):
        raise ValueError("require_baseline_improvement must be a boolean")
    for key in ("recovery_limit_steps", "recovery_hold_steps"):
        value = normalized_metrics[key]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"benchmark metric {key} must be a positive integer")

    training = config.get("training")
    normalized_training = None
    if training is not None:
        if not isinstance(training, dict):
            raise ValueError("benchmark training must be a dictionary")
        unknown_training = set(training) - {"steps", "seeds", "scenarios"}
        if unknown_training:
            raise ValueError(
                f"unknown training fields: {', '.join(sorted(unknown_training))}"
            )
        training_suite = validate_benchmark_config({
            "version": config["version"],
            "steps": training.get("steps"),
            "warmup_steps": 0,
            "seeds": training.get("seeds"),
            "sensor_noise_scale": config["sensor_noise_scale"],
            "scenarios": training.get("scenarios"),
            "metrics": normalized_metrics,
        })
        normalized_training = {
            "steps": training_suite["steps"],
            "seeds": training_suite["seeds"],
            "scenarios": training_suite["scenarios"],
        }

    return {
        "version": config["version"],
        "steps": config["steps"],
        "warmup_steps": config["warmup_steps"],
        "seeds": list(config["seeds"]),
        "sensor_noise_scale": float(config["sensor_noise_scale"]),
        "scenarios": normalized_scenarios,
        "metrics": normalized_metrics,
        "training": normalized_training,
    }


def _percentile_95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _event_recovery_delay(
    errors: list[tuple[int, float]],
    event_step: int,
    *,
    error_limit: float,
    hold_steps: int,
    limit_steps: int,
) -> int | None:
    candidates = [sample for sample in errors if sample[0] >= event_step]
    for start in range(len(candidates) - hold_steps + 1):
        hold = candidates[start:start + hold_steps]
        delay = hold[0][0] - event_step
        if delay > limit_steps:
            return None
        if all(error <= error_limit for _, error in hold):
            return delay
    return None


def run_challenge_benchmark(
    *,
    challenge_name: str,
    challenge_factory: Callable[..., Any],
    challenge_config: dict[str, Any] | None = None,
    benchmark_config: dict[str, Any] | None = None,
    model_identity: str = "builtin",
    model_memory_path: str | Path = "data/adaptive-model-memory.json",
    frozen_model: bool = False,
) -> dict[str, Any]:
    """Run a challenge suite online or evaluate only its persisted feature model."""
    if not challenge_name:
        raise ValueError("challenge_name must not be empty")
    if not callable(challenge_factory):
        raise TypeError("challenge_factory must be callable")
    if challenge_config is not None and not isinstance(challenge_config, dict):
        raise TypeError("challenge_config must be a dictionary")
    if not model_identity:
        raise ValueError("model_identity must not be empty")

    suite = validate_benchmark_config(benchmark_config)
    metrics = suite["metrics"]
    base_challenge_config = dict(challenge_config or {})
    memory = AdaptiveModelMemory(model_memory_path)
    loaded_models: dict[str, dict[str, Any] | None] = {}
    results: list[dict[str, Any]] = []

    for scenario in suite["scenarios"]:
        for seed in suite["seeds"]:
            challenge = challenge_factory(
                random.Random(seed),
                scenario["initial_intensity"],
                scenario["initial_volatility"],
                suite["steps"],
                **{**base_challenge_config, **scenario["config"]},
            )
            events_by_step: dict[int, list[dict[str, Any]]] = {}
            for event in scenario["events"]:
                events_by_step.setdefault(event["step"], []).append(event)

            organism: Genesis | None = None
            frozen_genome = 0.0
            errors: list[float] = []
            baseline_errors: list[float] = []
            raw_errors: list[float] = []
            raw_baseline_errors: list[float] = []
            error_scales: list[float] = []
            recovery_samples: list[tuple[int, float]] = []
            for step in range(suite["steps"]):
                for event in events_by_step.get(step, []):
                    apply_event = getattr(challenge, "apply_benchmark_event", None)
                    if not callable(apply_event):
                        raise TypeError(
                            f"challenge {challenge_name!r} declares benchmark events but "
                            "does not implement apply_benchmark_event(event)"
                        )
                    apply_event(event)

                observation = learning_observation(challenge.observe())
                if organism is None:
                    organism = Genesis(genome=observation.signal)
                    frozen_genome = organism.genome
                    features = getattr(observation, "features", None)
                    if frozen_model and not features:
                        raise ValueError(
                            f"frozen evaluation for {challenge_name!r} requires "
                            "feature-bearing observations"
                        )
                    if features:
                        task_key = adaptive_model_key(
                            challenge_name, len(features), model_identity)
                        if task_key not in loaded_models:
                            loaded_models[task_key] = memory.load(task_key)
                        saved_model = loaded_models[task_key]
                        if frozen_model and saved_model is None:
                            raise ValueError(
                                f"no persisted model found for frozen evaluation of "
                                f"{challenge_name!r}; run --train-until-benchmark first"
                            )
                        if saved_model is not None:
                            organism.load_adaptive_state(saved_model)

                organism.adapt(observation, learn=not frozen_model)
                target = challenge.state_for_evaluator().target
                error = abs(organism.genome - target)
                sensor_sigma = max(
                    0.01,
                    observation.volatility * suite["sensor_noise_scale"],
                )
                error_scale = (
                    sensor_sigma
                    if metrics["error_scale"] == "sensor_noise"
                    else max(1.0, abs(target))
                )
                scaled_error = error / error_scale
                if step >= suite["warmup_steps"]:
                    errors.append(scaled_error)
                    baseline_errors.append(abs(frozen_genome - target) / error_scale)
                    raw_errors.append(error)
                    raw_baseline_errors.append(abs(frozen_genome - target))
                    error_scales.append(error_scale)
                recovery_samples.append((step, scaled_error))
                challenge.advance()

            mean_score = statistics.fmean(errors)
            baseline_mean_score = statistics.fmean(baseline_errors)
            p95_score = _percentile_95(errors)
            mean_absolute_error = statistics.fmean(raw_errors)
            baseline_mean_absolute_error = statistics.fmean(raw_baseline_errors)
            p95_absolute_error = _percentile_95(raw_errors)
            mean_error_limit = statistics.fmean(
                scale * metrics["mean_error_limit"] for scale in error_scales
            )
            p95_error_limit = _percentile_95([
                scale * metrics["p95_error_limit"] for scale in error_scales
            ])
            recovery_results = []
            for event in scenario["events"]:
                delay = _event_recovery_delay(
                    recovery_samples,
                    event["step"],
                    error_limit=metrics["recovery_error_limit"],
                    hold_steps=metrics["recovery_hold_steps"],
                    limit_steps=metrics["recovery_limit_steps"],
                )
                recovery_results.append({
                    "event": event.get("type"),
                    "event_step": event["step"],
                    "recovery_delay_steps": delay,
                    "passed": delay is not None,
                })

            passed = (
                mean_score <= metrics["mean_error_limit"]
                and p95_score <= metrics["p95_error_limit"]
                and (
                    not metrics["require_baseline_improvement"]
                    or mean_score < baseline_mean_score
                )
                and all(item["passed"] for item in recovery_results)
            )
            results.append({
                "scenario": scenario["name"],
                "seed": seed,
                "error_scale": metrics["error_scale"],
                "mean_absolute_error": mean_absolute_error,
                "mean_error_limit": mean_error_limit,
                "mean_scaled_error": mean_score,
                "mean_scaled_error_limit": metrics["mean_error_limit"],
                "frozen_baseline_mean_absolute_error": baseline_mean_absolute_error,
                "frozen_baseline_mean_scaled_error": baseline_mean_score,
                "improvement_over_frozen_baseline": (
                    (baseline_mean_score - mean_score) / baseline_mean_score
                    if baseline_mean_score > 0.0 else 0.0
                ),
                "p95_absolute_error": p95_absolute_error,
                "p95_error_limit": p95_error_limit,
                "p95_scaled_error": p95_score,
                "p95_scaled_error_limit": metrics["p95_error_limit"],
                "recovery_events": recovery_results,
                "passed": passed,
            })

    passed_cases = sum(result["passed"] for result in results)
    total_cases = len(results)
    loaded = any(model is not None for model in loaded_models.values())
    return {
        "benchmark": challenge_name,
        "suite_version": suite["version"],
        "evaluation_mode": "frozen_model" if frozen_model else "online_adaptation",
        "status": "passed" if passed_cases == total_cases else "not_passed",
        "pass_percent": 100.0 * passed_cases / total_cases,
        "passed_cases": passed_cases,
        "total_cases": total_cases,
        "model_memory_loaded": loaded,
        "model_memory_path": str(model_memory_path),
        "criteria": {
            "evaluated_steps": f"{suite['warmup_steps']}-{suite['steps'] - 1}",
            "error_scale": metrics["error_scale"],
            "mean_error": f"at most {metrics['mean_error_limit']} scaled error units",
            "p95_error": f"at most {metrics['p95_error_limit']} scaled error units",
            "baseline_comparison": (
                "mean error must be lower than the frozen initial genome"
                if metrics["require_baseline_improvement"]
                else "reported but not required for passing"
            ),
            "recovery": (
                f"each declared event must recover within "
                f"{metrics['recovery_limit_steps']} steps and remain within "
                f"{metrics['recovery_error_limit']} scaled error units for "
                f"{metrics['recovery_hold_steps']} consecutive steps"
            ),
            "all_cases_must_pass": True,
        },
        "cases": results,
    }


def train_until_benchmark(
    *,
    challenge_name: str,
    challenge_factory: Callable[..., Any],
    challenge_config: dict[str, Any] | None = None,
    benchmark_config: dict[str, Any] | None = None,
    model_identity: str = "builtin",
    model_memory_path: str | Path = "data/adaptive-model-memory.json",
    max_rounds: int | None = None,
    live_log: bool = True,
) -> dict[str, Any]:
    """Train from declared training scenarios until a frozen suite passes."""
    suite = validate_benchmark_config(benchmark_config)
    training = suite["training"]
    training_suite_source = "declared"
    if training is None:
        training_suite_source = "evaluation-scenarios-with-disjoint-seeds"
        training = {
            "steps": suite["steps"],
            "seeds": [seed + 1_000_003 for seed in suite["seeds"]],
            "scenarios": [
                {**scenario, "name": f"training-{scenario['name']}"}
                for scenario in suite["scenarios"]
            ],
        }
    if max_rounds is not None and (
        not isinstance(max_rounds, int) or isinstance(max_rounds, bool) or max_rounds < 1
    ):
        raise ValueError("max_rounds must be a positive integer when provided")
    if not callable(challenge_factory):
        raise TypeError("challenge_factory must be callable")
    if challenge_config is not None and not isinstance(challenge_config, dict):
        raise TypeError("challenge_config must be a dictionary")
    if not challenge_name or not model_identity:
        raise ValueError("challenge_name and model_identity must not be empty")

    memory = AdaptiveModelMemory(model_memory_path)
    base_challenge_config = dict(challenge_config or {})
    model_key: str | None = None
    feature_count: int | None = None
    completed_cases = 0
    rounds_completed = 0
    evaluation: dict[str, Any] | None = None
    current_organism: Genesis | None = None

    try:
        while max_rounds is None or rounds_completed < max_rounds:
            round_index = rounds_completed
            for scenario in training["scenarios"]:
                for seed in training["seeds"]:
                    training_seed = seed + round_index * 1_000_003
                    challenge = challenge_factory(
                        random.Random(training_seed),
                        scenario["initial_intensity"],
                        scenario["initial_volatility"],
                        training["steps"],
                        **{**base_challenge_config, **scenario["config"]},
                    )
                    events_by_step: dict[int, list[dict[str, Any]]] = {}
                    for event in scenario["events"]:
                        events_by_step.setdefault(event["step"], []).append(event)

                    organism: Genesis | None = None
                    for step in range(training["steps"]):
                        for event in events_by_step.get(step, []):
                            apply_event = getattr(challenge, "apply_benchmark_event", None)
                            if not callable(apply_event):
                                raise TypeError(
                                    f"challenge {challenge_name!r} declares training events "
                                    "but does not implement apply_benchmark_event(event)"
                                )
                            apply_event(event)

                        observation = learning_observation(challenge.observe())
                        if organism is None:
                            features = getattr(observation, "features", None)
                            if not features:
                                raise ValueError(
                                    f"training challenge {challenge_name!r} must provide "
                                    "feature-bearing observations and delayed feedback"
                                )
                            if feature_count is None:
                                feature_count = len(features)
                                model_key = adaptive_model_key(
                                    challenge_name, feature_count, model_identity)
                            elif len(features) != feature_count:
                                raise ValueError(
                                    "feature count changed between training scenarios"
                                )
                            organism = Genesis(genome=observation.signal)
                            saved_model = memory.load(model_key)
                            if saved_model is not None:
                                organism.load_adaptive_state(saved_model)
                            current_organism = organism
                        elif len(observation.features) != feature_count:
                            raise ValueError(
                                "feature count changed during a training scenario"
                            )

                        organism.adapt(observation)
                        challenge.advance()

                    if organism is None or organism.feature_updates < 1 or model_key is None:
                        raise ValueError(
                            f"training scenario {scenario['name']!r} produced no usable "
                            "feature-feedback updates"
                        )
                    memory.save(model_key, organism.adaptive_state())
                    completed_cases += 1
                    if live_log:
                        print(
                            f"training round={round_index + 1} "
                            f"scenario={scenario['name']} seed={training_seed} "
                            f"model_updates={organism.feature_updates} saved=true",
                            flush=True,
                        )

            rounds_completed += 1
            evaluation = run_challenge_benchmark(
                challenge_name=challenge_name,
                challenge_factory=challenge_factory,
                challenge_config=base_challenge_config,
                benchmark_config=benchmark_config,
                model_identity=model_identity,
                model_memory_path=model_memory_path,
                frozen_model=True,
            )
            if live_log:
                print(
                    f"validation round={rounds_completed} "
                    f"passed={evaluation['passed_cases']}/{evaluation['total_cases']}",
                    flush=True,
                )
            if evaluation["status"] == "passed":
                return {
                    "status": "passed",
                    "challenge": challenge_name,
                    "training_rounds": rounds_completed,
                    "training_cases_completed": completed_cases,
                    "training_suite_source": training_suite_source,
                    "model_memory_key": model_key,
                    "model_memory_path": str(model_memory_path),
                    "evaluation": evaluation,
                }
            current_organism = None

    except KeyboardInterrupt:
        if (current_organism is not None and model_key is not None
                and current_organism.feature_updates > 0):
            memory.save(model_key, current_organism.adaptive_state())
        return {
            "status": "interrupted",
            "challenge": challenge_name,
            "training_rounds": rounds_completed,
            "training_cases_completed": completed_cases,
            "training_suite_source": training_suite_source,
            "model_memory_key": model_key,
            "model_memory_path": str(model_memory_path),
            "evaluation": evaluation,
        }

    return {
        "status": "training_limit_reached",
        "challenge": challenge_name,
        "training_rounds": rounds_completed,
        "training_cases_completed": completed_cases,
        "training_suite_source": training_suite_source,
        "model_memory_key": model_key,
        "model_memory_path": str(model_memory_path),
        "evaluation": evaluation,
    }
