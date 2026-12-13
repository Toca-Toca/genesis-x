"""Reproducible multi-episode experiments and paired memory comparison."""
from __future__ import annotations

import json
import math
import random
import statistics
import tempfile
from pathlib import Path
from typing import Any, Callable

from genesis.core.memory import ExperienceMemory
from genesis.core.organism import Genesis
from genesis.sandbox.challenge import (ChallengeState, CustomPulseField, DynamicField,
                                       NoiseShiftField, Observation, PeriodicField,
                                       RegimeShiftField)
from genesis.sandbox.evaluator import evaluate


def summarize_observation_context(observations: list[Observation]) -> list[float]:
    """Runner-owned context summary derived only from organism-visible fields."""
    if not observations:
        raise ValueError("at least one Observation is required")
    mean_intensity = statistics.fmean(item.intensity for item in observations)
    mean_volatility = statistics.fmean(item.volatility for item in observations)
    return [mean_intensity, mean_volatility,
            observations[-1].intensity - observations[0].intensity,
            observations[-1].volatility - observations[0].volatility]


def run_experiment(*, episodes: int = 10, steps: int = 20, seed: int = 12345,
                   memory_path: str | Path = "data/memory.json",
                   log_path: str | Path = "data/runs.jsonl",
                   memory_enabled: bool = True,
                   max_memory_distance: float = 0.20,
                   memory_strategy: str = "nearest",
                   memory_weight: float = 1.0,
                   context_window: int | None = None,
                   volatility_profile: str = "medium",
                   challenge_family: str = "dynamic",
                   challenge_factory: Callable[..., Any] | None = None,
                   challenge_config: dict[str, Any] | None = None,
                   target_analysis_log: str | Path | None = None) -> list[dict[str, Any]]:
    if not 0.0 <= memory_weight <= 1.0:
        raise ValueError("memory_weight must be between 0 and 1")
    if episodes < 1 or steps < 1:
        raise ValueError("episodes and steps must be positive")
    if context_window is None:
        context_window = min(5, steps)
    if context_window < 1 or context_window > steps:
        raise ValueError("context_window must be between 1 and steps")
    challenge_types = {"dynamic": DynamicField, "periodic": PeriodicField,
                       "regime_shift": RegimeShiftField, "noise_shift": NoiseShiftField,
                       "custom_pulse": CustomPulseField}
    if challenge_factory is None and challenge_family not in challenge_types:
        raise ValueError(f"unknown challenge family: {challenge_family}")
    effective_config = dict(challenge_config or {})
    if challenge_factory is None:
        effective_config.setdefault("volatility_profile", volatility_profile)
    if challenge_factory is not None:
        if not callable(challenge_factory):
            raise TypeError("challenge_factory must be callable")
        challenge_name = getattr(challenge_factory, "__name__", challenge_factory.__class__.__name__)
        if challenge_config is None:
            challenge_config = {}
        try:
            json.dumps(effective_config)
        except (TypeError, ValueError) as exc:
            raise TypeError("challenge_config must contain JSON-serializable values") from exc
    else:
        challenge_name = challenge_family
        challenge_factory = challenge_types[challenge_family]

    def make_challenge(rng: random.Random, intensity: float, volatility: float) -> Any:
        try:
            challenge = challenge_factory(rng, intensity, volatility, steps, **effective_config)
        except TypeError as exc:
            raise TypeError(
                f"challenge factory {challenge_name} must accept (rng, intensity, volatility, steps, **challenge_config): {exc}"
            ) from exc
        except Exception as exc:
            raise ValueError(f"challenge factory {challenge_name} failed: {exc}") from exc
        required = ("observe", "advance", "state_for_evaluator")
        missing = [name for name in required if not callable(getattr(challenge, name, None))]
        if missing:
            raise TypeError(f"challenge factory {challenge_name} returned an invalid challenge; missing callable(s): {', '.join(missing)}")
        if not callable(getattr(challenge, "observe", None)):
            raise TypeError(f"challenge {challenge_name}.observe must be callable")
        return challenge
    rng = random.Random(seed)
    memory = ExperienceMemory(memory_path) if memory_enabled else None
    challenge_instances: list[Any] = []
    results: list[dict[str, Any]] = []
    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    analysis_file = Path(target_analysis_log) if target_analysis_log is not None else None
    if analysis_file is not None:
        analysis_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w", encoding="utf-8") as log:
        analysis_handle = analysis_file.open("w", encoding="utf-8") if analysis_file is not None else None
        try:
            for episode in range(episodes):
                intensity = rng.uniform(0.5, 5.0)
                volatility_low, volatility_high = DynamicField.VOLATILITY_PROFILES[volatility_profile]
                volatility = rng.uniform(volatility_low, volatility_high)
                challenge = make_challenge(rng, intensity, volatility)
                if challenge_factory is not None:
                    if any(previous is challenge for previous in challenge_instances):
                        raise ValueError("challenge_factory must return a fresh challenge instance for each episode")
                    challenge_instances.append(challenge)
                probe_observations = []
                probe_states = []
                for _ in range(context_window):
                    observation = challenge.observe()
                    if not isinstance(observation, Observation):
                        raise TypeError(f"challenge {challenge_name}.observe() must return Observation")
                    state = challenge.state_for_evaluator()
                    if not isinstance(state, ChallengeState):
                        raise TypeError(f"challenge {challenge_name}.state_for_evaluator() must return ChallengeState")
                    probe_observations.append(observation)
                    probe_states.append(state)
                    advance_result = challenge.advance()
                    if advance_result is not None:
                        raise TypeError(f"challenge {challenge_name}.advance() must return None")
                organism = Genesis(genome=probe_observations[0].signal)
                memory_context = summarize_observation_context(probe_observations)
                memory_used = False
                if memory is not None:
                    memory_used = organism.initialize(
                        memory, memory_context, max_memory_distance=max_memory_distance,
                        context_scales=[2.25, 0.375, 0.75, 0.25],
                        memory_strategy=memory_strategy, memory_weight=memory_weight)
                distances = []
                rewards = []
                for step in range(steps):
                    if step < context_window:
                        observation = probe_observations[step]
                    else:
                        observation = challenge.observe()
                        if not isinstance(observation, Observation):
                            raise TypeError(f"challenge {challenge_name}.observe() must return Observation")
                    organism.adapt(observation)
                    # Evaluator state is kept outside the organism-facing Observation.
                    evaluator_state = (probe_states[step] if step < context_window
                                       else challenge.state_for_evaluator())
                    if not isinstance(evaluator_state, ChallengeState):
                        raise TypeError(f"challenge {challenge_name}.state_for_evaluator() must return ChallengeState")
                    reward, distance = evaluate(organism, evaluator_state)
                    if analysis_handle is not None:
                        analysis_handle.write(json.dumps({"seed": seed, "episode": episode,
                            "step": step, "signal": observation.signal,
                            "target": evaluator_state.target,
                            "volatility_profile": volatility_profile,
                            "challenge_family": challenge_name,
                            "challenge_config": effective_config}, sort_keys=True) + "\n")
                    distances.append(distance)
                    rewards.append(reward)
                    row = {"seed": seed, "episode": episode, "step": step,
                           "challenge": {"initial_intensity": intensity,
                                         "initial_volatility": volatility,
                                         "volatility_profile": volatility_profile,
                                         "challenge_family": challenge_name,
                                         "challenge_config": effective_config},
                           "observation": {"intensity": observation.intensity,
                                           "volatility": observation.volatility,
                                           "signal": observation.signal,
                                           "features": observation.features,
                                           "feedback": observation.feedback},
                           "genome": organism.genome, "reward": reward, "distance": distance,
                           "memory_used": memory_used, "memory_context": memory_context,
                           "challenge_identity": challenge_name,
                           "challenge_config": effective_config}
                    log.write(json.dumps(row, sort_keys=True) + "\n")
                    if step >= context_window:
                        advance_result = challenge.advance()
                        if advance_result is not None:
                            raise TypeError(f"challenge {challenge_name}.advance() must return None")
                mean_reward = sum(rewards) / len(rewards)
                if memory is not None:
                    memory.add(memory_context, organism.genome, mean_reward)
                results.append({"episode": episode, "mean_reward": mean_reward,
                                "mean_distance": sum(distances) / len(distances),
                                "final_genome": organism.genome,
                                "memory_retrieved": memory_used,
                                "memory_context": memory_context,
                                "volatility_profile": volatility_profile,
                                "challenge_family": challenge_name,
                                "challenge_config": effective_config})
        finally:
            if analysis_handle is not None:
                analysis_handle.close()
    if memory is not None:
        memory.save()
    return results


def summarize_signal_target(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Calculate Pearson/Spearman/MAE on external-only (signal, target) samples."""
    signals = [float(row["signal"]) for row in pairs]
    targets = [float(row["target"]) for row in pairs]
    if len(signals) < 2:
        raise ValueError("at least two samples are required for correlation")
    mae = statistics.fmean(abs(signal - target) for signal, target in zip(signals, targets))

    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=values.__getitem__)
        result = [0.0] * len(values)
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and values[order[end]] == values[order[start]]:
                end += 1
            average_rank = (start + 1 + end) / 2.0
            for position in range(start, end):
                result[order[position]] = average_rank
            start = end
        return result

    def correlation(x: list[float], y: list[float]) -> float | None:
        mean_x = statistics.fmean(x)
        mean_y = statistics.fmean(y)
        centered_x = [value - mean_x for value in x]
        centered_y = [value - mean_y for value in y]
        denominator = math.sqrt(sum(value * value for value in centered_x) *
                                sum(value * value for value in centered_y))
        if denominator == 0.0:
            return None
        return sum(a * b for a, b in zip(centered_x, centered_y)) / denominator

    return {"sample_count": len(signals), "pearson": correlation(signals, targets),
            "spearman": correlation(ranks(signals), ranks(targets)), "mae": mae}


def analyze_signal_target(*, episodes: int, steps: int, seeds: list[int],
                          context_window: int, volatility_profile: str = "medium",
                          output_dir: str | Path,
                          challenge_family: str = "dynamic",
                          challenge_factory: Callable[..., Any] | None = None,
                          challenge_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Collect targets only into isolated analysis files; summarize per episode and seed."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    all_pairs = []
    episode_rows = []
    seed_rows = []
    for seed in seeds:
        pair_path = root / f"signal-target-seed-{seed}.jsonl"
        run_experiment(episodes=episodes, steps=steps, seed=seed,
                       memory_enabled=False, context_window=context_window,
                       volatility_profile=volatility_profile,
                       challenge_family=challenge_family,
                       challenge_factory=challenge_factory,
                       challenge_config=challenge_config,
                       log_path=root / f"signal-target-organism-seed-{seed}.jsonl",
                       target_analysis_log=pair_path)
        pairs = [json.loads(line) for line in pair_path.read_text(encoding="utf-8").splitlines()]
        all_pairs.extend(pairs)
        for episode in range(episodes):
            sample = [row for row in pairs if row["episode"] == episode]
            stats = summarize_signal_target(sample)
            episode_rows.append({"seed": seed, "episode": episode, **stats})
        seed_rows.append({"seed": seed, **summarize_signal_target(pairs)})
    return {"episodes": episodes, "steps": steps, "context_window": context_window,
            "volatility_profile": volatility_profile,
            "challenge_family": challenge_family, "seeds": seeds,
            "per_episode": episode_rows, "per_seed": seed_rows,
            "aggregate": summarize_signal_target(all_pairs),
            "target_data_file": "signal-target-*.jsonl",
            "note": "Targets are evaluator-only analysis data and are absent from organism logs and memory contexts."}


def _aggregate_paired_results(runs: list[dict[str, Any]]) -> dict[str, Any]:
    deltas = [run["mean_reward_delta"] for run in runs]
    return {"seed_count": len(runs),
            "mean_reward_delta": statistics.fmean(deltas),
            "population_stddev_seed_mean_reward_delta": statistics.pstdev(deltas),
            "positive_seeds": sum(delta > 0 for delta in deltas),
            "tied_seeds": sum(delta == 0 for delta in deltas),
            "negative_seeds": sum(delta < 0 for delta in deltas),
            "mean_retrieved_episodes_per_seed": statistics.fmean(
                run["episodes_memory_retrieved"] for run in runs)}


def run_memory_policy_study(*, episodes: int, steps: int, seeds: list[int],
                            output_dir: str | Path,
                            families: list[str] | None = None,
                            thresholds: list[float] | None = None,
                            context_window: int = 5,
                            volatility_profile: str = "medium",
                            memory_weights: list[float] | None = None,
                            challenge_factory: Callable[..., Any] | None = None,
                            challenge_config: dict[str, Any] | None = None,
                            challenge_name: str | None = None) -> dict[str, Any]:
    """Compare all retrieval policies against paired no-memory baselines."""
    if families is None:
        if challenge_factory is not None:
            families = [challenge_name or getattr(challenge_factory, "__name__", challenge_factory.__class__.__name__)]
        else:
            families = ["dynamic", "periodic", "regime_shift", "noise_shift"]
    thresholds = thresholds or [0.2, 0.4]
    if not seeds or episodes < 1 or steps < 1:
        raise ValueError("seeds, episodes, and steps must be positive")
    if context_window < 1 or context_window > steps:
        raise ValueError("context_window must be between 1 and steps")
    supported = {"dynamic", "periodic", "regime_shift", "noise_shift", "custom_pulse"}
    if challenge_factory is None and any(family not in supported for family in families):
        raise ValueError("unknown challenge family")
    if challenge_factory is not None:
        if not callable(challenge_factory):
            raise TypeError("challenge_factory must be callable")
        try:
            json.dumps(challenge_config or {})
        except (TypeError, ValueError) as exc:
            raise TypeError("challenge_config must contain JSON-serializable values") from exc
        if len(families) > 1:
            raise ValueError("custom challenge factory study accepts one family label")
        families = [challenge_name or (families[0] if families else
                    getattr(challenge_factory, "__name__", challenge_factory.__class__.__name__))]
    if any(threshold < 0 for threshold in thresholds):
        raise ValueError("thresholds must be non-negative")
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"study output directory is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    memory_weights = memory_weights or [0.25, 0.5, 1.0]
    if any(not 0.0 <= weight <= 1.0 for weight in memory_weights):
        raise ValueError("memory weights must be between 0 and 1")
    if len(set(memory_weights)) != len(memory_weights):
        raise ValueError("memory weights must be unique")
    policy_specs = [("no_memory", None, 0.0)]
    policy_specs += [("nearest", "nearest", 1.0), ("best_reward", "best_reward", 1.0)]
    policy_specs += [("blend_nearest", "blend_nearest", weight) for weight in memory_weights]
    config = {"episodes": episodes, "steps": steps, "seeds": seeds,
              "families": families, "thresholds": thresholds,
              "blend_weights": memory_weights,
              "context_window": context_window, "volatility_profile": volatility_profile,
              "policies": [{"name": name, "strategy": strategy, "memory_weight": weight}
                           for name, strategy, weight in policy_specs],
              "memory_empty_each_run": True,
              "challenge_factory_name": (getattr(challenge_factory, "__name__", challenge_factory.__class__.__name__)
                                         if challenge_factory is not None else None),
              "challenge_config": challenge_config or {},
              "challenge_factory_signature": "factory(rng, initial_intensity, initial_volatility, steps, **challenge_config)",
              "reward_formula": "1 / (1 + abs(genome - target))",
              "family_rules": {
                  "dynamic": "existing random-walk target",
                  "periodic": "sinusoidal target with period max(4, steps//2)",
                  "regime_shift": "target shifts from 0.75x to 1.25x initial intensity at half episode",
                  "noise_shift": "observation noise SD multiplied by 4 at half episode",
                  "custom_pulse": "target pulses to min(target_ceiling,initial_intensity+amplitude) for pulse_width steps per period; initial_intensity otherwise; standard DynamicField observation noise",
                  "custom_pulse_parameters": {"amplitude": 1.0, "period": 6,
                      "pulse_width": 2, "phase": 0, "target_ceiling": 10.0}}
              }
    (root / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summaries = []
    for family in families:
        for threshold in thresholds:
            seed_rows = []
            baseline_seed_rows = []
            for seed in seeds:
                baseline_dir = root / family / f"threshold-{threshold:g}" / f"seed-{seed}" / "no_memory"
                baseline = run_experiment(episodes=episodes, steps=steps, seed=seed,
                    memory_enabled=False, context_window=context_window,
                    volatility_profile=volatility_profile, challenge_family=family,
                    challenge_factory=challenge_factory, challenge_config=challenge_config,
                    log_path=baseline_dir / "organism.jsonl")
                baseline_log = [json.loads(line) for line in
                                (baseline_dir / "organism.jsonl").read_text(encoding="utf-8").splitlines()]
                baseline_mean_reward = statistics.fmean(item["mean_reward"] for item in baseline)
                baseline_seed_rows.append({"seed": seed, "mean_reward": baseline_mean_reward})
                for name, strategy, weight in policy_specs:
                    if name == "no_memory":
                        continue
                    run_dir = root / family / f"threshold-{threshold:g}" / f"seed-{seed}" / name / str(weight)
                    paired = run_experiment(episodes=episodes, steps=steps, seed=seed,
                        memory_enabled=True, max_memory_distance=threshold,
                        memory_strategy=strategy, memory_weight=weight,
                        context_window=context_window, volatility_profile=volatility_profile,
                        challenge_family=family, challenge_factory=challenge_factory,
                        challenge_config=challenge_config,
                        memory_path=run_dir / "memory.json",
                        log_path=run_dir / "organism.jsonl")
                    rows = [json.loads(line) for line in (run_dir / "organism.jsonl").read_text(encoding="utf-8").splitlines()]
                    if ([row["challenge"] for row in rows] != [row["challenge"] for row in baseline_log]
                            or [row["observation"] for row in rows] != [row["observation"] for row in baseline_log]):
                        raise AssertionError("paired policy and baseline did not receive identical challenges/observations")
                    episode_deltas = [a["mean_reward"] - b["mean_reward"]
                                      for a, b in zip(paired, baseline)]
                    retrieved = sum(item["memory_retrieved"] for item in paired)
                    trajectory_changed = sum(
                        any(policy_row["genome"] != base_row["genome"]
                            for policy_row, base_row in zip(
                                [r for r in rows if r["episode"] == episode],
                                [r for r in baseline_log if r["episode"] == episode]))
                        for episode in range(episodes) if paired[episode]["memory_retrieved"])
                    seed_rows.append({"seed": seed, "policy": name,
                        "strategy": strategy, "memory_weight": weight,
                        "retrieved_episodes": retrieved,
                        "trajectory_changed_episodes": trajectory_changed,
                        "mean_reward_baseline": baseline_mean_reward,
                        "mean_reward_policy": statistics.fmean(item["mean_reward"] for item in paired),
                        "mean_reward_delta": statistics.fmean(episode_deltas),
                        "positive_episodes": sum(delta > 0 for delta in episode_deltas),
                        "tied_episodes": sum(delta == 0 for delta in episode_deltas),
                        "negative_episodes": sum(delta < 0 for delta in episode_deltas)})
            baseline_rewards = [row["mean_reward"] for row in baseline_seed_rows]
            summaries.append({"family": family, "threshold": threshold,
                "policy": "no_memory", "strategy": None, "memory_weight": 0.0,
                "seed_count": len(seeds), "episodes_per_seed": episodes,
                "steps_per_episode": steps, "mean_reward_baseline": statistics.fmean(baseline_rewards),
                "mean_reward_policy": statistics.fmean(baseline_rewards),
                "mean_retrieved_episodes_per_seed": 0.0,
                "mean_trajectory_changed_episodes_per_seed": 0.0,
                "mean_reward_delta": 0.0, "population_stddev_seed_mean_reward_delta": 0.0,
                "positive_seeds": 0, "tied_seeds": len(seeds), "negative_seeds": 0,
                "baseline_per_seed": baseline_seed_rows})
            for name, strategy, weight in policy_specs:
                if name == "no_memory":
                    continue
                policy_runs = [row for row in seed_rows
                               if row["policy"] == name
                               and row["strategy"] == strategy
                               and row["memory_weight"] == weight]
                deltas = [row["mean_reward_delta"] for row in policy_runs]
                summaries.append({"family": family, "threshold": threshold,
                    "policy": name, "strategy": strategy, "memory_weight": weight,
                    "seed_count": len(seeds), "episodes_per_seed": episodes,
                    "steps_per_episode": steps,
                    "mean_retrieved_episodes_per_seed": statistics.fmean(row["retrieved_episodes"] for row in policy_runs),
                    "mean_reward_baseline": statistics.fmean(row["mean_reward_baseline"] for row in policy_runs),
                    "mean_reward_policy": statistics.fmean(row["mean_reward_policy"] for row in policy_runs),
                    "mean_trajectory_changed_episodes_per_seed": statistics.fmean(row["trajectory_changed_episodes"] for row in policy_runs),
                    "mean_reward_delta": statistics.fmean(deltas),
                    "population_stddev_seed_mean_reward_delta": statistics.pstdev(deltas),
                    "positive_seeds": sum(delta > 0 for delta in deltas),
                    "tied_seeds": sum(delta == 0 for delta in deltas),
                    "negative_seeds": sum(delta < 0 for delta in deltas),
                    "per_seed": policy_runs})
    result = {"config": config, "policy_summaries": summaries,
              "note": "All variants use seed-paired identical challenges/observations and per-run empty memory. SD is descriptive, not a significance test."}
    (root / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def run_controlled_study(*, episodes: int, steps: int, seeds: list[int],
                         output_dir: str | Path,
                         context_windows: list[int] | None = None,
                         profiles: list[str] | None = None,
                         challenge_families: list[str] | None = None,
                         threshold: float = 0.20,
                         memory_strategy: str = "blend_nearest",
                         memory_weight: float = 0.25,
                         analysis_window: int = 5) -> dict[str, Any]:
    """Run paired probe-window, volatility-profile, and external signal analyses."""
    windows = context_windows or [1, 3, 5, 8]
    profiles = profiles or ["low", "medium", "high"]
    challenge_families = challenge_families or ["dynamic", "periodic", "regime_shift", "noise_shift"]
    if not seeds or episodes < 1 or steps < 1:
        raise ValueError("seeds, episodes, and steps must be positive")
    if any(window < 1 or window > steps for window in windows + [analysis_window]):
        raise ValueError("context windows must be between 1 and steps")
    if any(profile not in DynamicField.VOLATILITY_PROFILES for profile in profiles):
        raise ValueError("profiles must be low, medium, and/or high")
    supported_families = {"dynamic", "periodic", "regime_shift", "noise_shift", "custom_pulse"}
    if any(family not in supported_families for family in challenge_families):
        raise ValueError("unknown challenge family requested")
    if memory_strategy not in {"nearest", "best_reward", "blend_nearest"}:
        raise ValueError("unsupported memory strategy")
    if not 0.0 <= memory_weight <= 1.0 or threshold < 0:
        raise ValueError("memory weight and threshold are invalid")

    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"study output directory is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    config = {"episodes": episodes, "steps": steps, "seeds": seeds,
              "context_windows": windows, "volatility_profiles": profiles,
              "challenge_families": challenge_families,
              "memory_strategy": memory_strategy, "memory_weight": memory_weight,
              "retrieval_threshold": threshold, "analysis_window": analysis_window,
              "volatility_ranges": DynamicField.VOLATILITY_PROFILES,
              "randomness": "one random.Random(seed) per run",
              "reward_formula": "1 / (1 + abs(genome - target))",
              "challenge_rules": {
                  "dynamic": "existing random-walk target, unchanged",
                  "periodic": "target = max(0, baseline + amplitude*sin(2*pi*step/period)); amplitude=max(0.5,0.25*initial_intensity); period=max(4,steps//2)",
                  "regime_shift": "target=0.75*initial_intensity before floor(steps/2), then 1.25*initial_intensity",
                  "noise_shift": "existing target dynamics; observation noise SD multiplier changes from 1 to 4 at floor(steps/2)",
                  "custom_pulse": "bounded target pulses: baseline outside pulse; min(target_ceiling,baseline+amplitude) during pulse"
              }}
    (root / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    window_results = []
    for window in windows:
        paired = []
        for family in challenge_families:
            for seed in seeds:
                run_dir = root / "probe-windows" / family / f"window-{window}" / f"seed-{seed}"
                paired_result = compare_memory(episodes=episodes, steps=steps, seed=seed,
                    log_dir=run_dir, max_memory_distance=threshold,
                    memory_strategy=memory_strategy, memory_weight=memory_weight,
                    context_window=window, volatility_profile="medium",
                    challenge_family=family)
                paired.append({"challenge_family": family, **paired_result})
        window_results.append({"context_window": window,
                               "per_family": [{"challenge_family": family,
                                   "aggregate": _aggregate_paired_results([run for run in paired if run["challenge_family"] == family])}
                                   for family in challenge_families],
                               "aggregate": _aggregate_paired_results(paired),
                               "per_seed": paired})

    family_results = []
    for family in challenge_families:
        paired = []
        for seed in seeds:
            run_dir = root / "challenge-families" / family / f"seed-{seed}"
            paired_result = compare_memory(episodes=episodes, steps=steps, seed=seed,
                log_dir=run_dir, max_memory_distance=threshold,
                memory_strategy=memory_strategy, memory_weight=memory_weight,
                context_window=analysis_window, volatility_profile="medium",
                challenge_family=family)
            paired.append(paired_result)
        analysis = analyze_signal_target(episodes=episodes, steps=steps, seeds=seeds,
            context_window=analysis_window, volatility_profile="medium",
            output_dir=root / "signal-analysis" / family, challenge_family=family)
        family_results.append({"challenge_family": family,
                               "aggregate": _aggregate_paired_results(paired),
                               "per_seed": paired,
                               "signal_target_analysis": analysis})

    result = {"config": config, "probe_window_comparison": window_results,
              "challenge_family_comparison": family_results,
              "notes": ["All memory comparisons are paired by seed and start with empty memory.",
                        "Target/signal pairs are written only to external analysis files.",
                        "Correlation is descriptive for this simulator and is not a universal leakage metric.",
                        "Population standard deviations are descriptive, not significance tests."]}
    (root / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def sweep_memory(*, episodes: int = 10, steps: int = 20,
                 seeds: list[int], thresholds: list[float],
                 context_window: int | None = None,
                 context_windows: list[int] | None = None,
                 volatility_profile: str = "medium",
                 profiles: list[str] | None = None,
                 strategies: list[str] | None = None,
                 memory_weights: list[float] | None = None,
                 log_dir: str | Path = "data/sweep") -> dict[str, Any]:
    """Compare memory gates over paired seeds and summarize each threshold."""
    if not seeds:
        raise ValueError("at least one seed is required")
    if not thresholds or any(value < 0 for value in thresholds):
        raise ValueError("at least one non-negative memory threshold is required")
    profiles = profiles or [volatility_profile]
    context_windows = context_windows or [context_window or min(5, steps)]
    if any(window < 1 or window > steps for window in context_windows):
        raise ValueError("all context windows must be between 1 and steps")
    if any(profile not in DynamicField.VOLATILITY_PROFILES for profile in profiles):
        raise ValueError("profiles must be low, medium, and/or high")
    strategies = strategies or ["nearest", "best_reward", "blend_nearest"]
    if not strategies or any(value not in {"nearest", "best_reward", "blend_nearest"} for value in strategies):
        raise ValueError("strategies must contain nearest, best_reward, and/or blend_nearest")
    memory_weights = memory_weights or [0.25, 0.5, 0.75, 1.0]
    if any(not 0.0 <= value <= 1.0 for value in memory_weights):
        raise ValueError("memory weights must be between 0 and 1")
    if any(value not in {"nearest", "best_reward"} for value in strategies) and len(memory_weights) < 2:
        raise ValueError("blend_nearest requires at least two memory weights to compare")
    root = Path(log_dir)
    all_runs = []
    summaries = []
    for strategy in strategies:
        weights = memory_weights if strategy == "blend_nearest" else [1.0]
        for memory_weight in weights:
            for window in context_windows:
                for profile in profiles:
                    for threshold in thresholds:
                        threshold_runs = []
                        weight_dir = root / strategy / ("weight-" + format(memory_weight, ".6g").replace(".", "_"))
                        threshold_dir = weight_dir / f"window-{window}" / profile / ("threshold-" + format(threshold, ".6g").replace(".", "_"))
                        for seed in seeds:
                            result = compare_memory(episodes=episodes, steps=steps, seed=seed,
                                                    log_dir=threshold_dir / f"seed-{seed}",
                                                    max_memory_distance=threshold, memory_strategy=strategy,
                                                    memory_weight=memory_weight,
                                                    context_window=window,
                                                    volatility_profile=profile)
                            run_summary = {
                                "strategy": strategy,
                                "memory_weight": memory_weight,
                                "context_window": window,
                                "seed": seed,
                                "memory_distance_threshold": threshold,
                                "volatility_profile": profile,
                                "mean_reward_with_memory": result["mean_reward_with_memory"],
                                "mean_reward_without_memory": result["mean_reward_without_memory"],
                                "mean_reward_delta": result["mean_reward_delta"],
                                "episodes_memory_won": result["episodes_memory_won"],
                                "episodes_tied": result["episodes_tied"],
                                "episodes_memory_lost": result["episodes_memory_lost"],
                                "episodes_memory_retrieved": result["episodes_memory_retrieved"],
                            }
                            threshold_runs.append(run_summary)
                            all_runs.append(run_summary)
                        summaries.append({
                            "strategy": strategy,
                            "memory_weight": memory_weight,
                            "context_window": window,
                            "memory_distance_threshold": threshold,
                            "volatility_profile": profile,
                            "seeds": len(seeds),
                            "mean_reward_delta": sum(run["mean_reward_delta"] for run in threshold_runs) / len(threshold_runs),
                            "mean_memory_wins_per_seed": sum(run["episodes_memory_won"] for run in threshold_runs) / len(threshold_runs),
                            "mean_memory_ties_per_seed": sum(run["episodes_tied"] for run in threshold_runs) / len(threshold_runs),
                            "mean_memory_losses_per_seed": sum(run["episodes_memory_lost"] for run in threshold_runs) / len(threshold_runs),
                            "mean_retrieved_episodes_per_seed": sum(run["episodes_memory_retrieved"] for run in threshold_runs) / len(threshold_runs),
                            "population_stddev_seed_mean_reward_delta": statistics.pstdev(run["mean_reward_delta"] for run in threshold_runs),
                        })
    return {"episodes_per_seed": episodes, "steps_per_episode": steps,
            "context_windows": context_windows,
            "volatility_profiles": profiles,
            "seed_values": seeds, "threshold_values": thresholds,
            "strategies": strategies, "memory_weights": memory_weights,
            "threshold_summaries": summaries, "runs": all_runs,
            "log_directory": str(root)}


def compare_memory(*, episodes: int = 10, steps: int = 20, seed: int = 12345,
                   log_dir: str | Path = "data",
                   max_memory_distance: float = 0.20,
                   memory_strategy: str = "nearest",
                   memory_weight: float = 1.0,
                   context_window: int | None = None,
                   volatility_profile: str = "medium",
                   challenge_family: str = "dynamic",
                   challenge_factory: Callable[..., Any] | None = None,
                   challenge_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run paired experiments with identical seeds and fresh memory state."""
    output_dir = Path(log_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # A temporary, initially empty memory prevents old runs from contaminating the comparison.
    with tempfile.TemporaryDirectory(prefix="genesis-paired-") as tmp:
        enabled = run_experiment(
            episodes=episodes, steps=steps, seed=seed,
            memory_path=Path(tmp) / "fresh-memory.json",
            log_path=output_dir / "comparison-with-memory.jsonl",
            memory_enabled=True, max_memory_distance=max_memory_distance,
            memory_strategy=memory_strategy, memory_weight=memory_weight,
            context_window=context_window,
            volatility_profile=volatility_profile,
            challenge_family=challenge_family,
            challenge_factory=challenge_factory, challenge_config=challenge_config,
        )
        disabled = run_experiment(
            episodes=episodes, steps=steps, seed=seed,
            memory_path=Path(tmp) / "unused-memory.json",
            log_path=output_dir / "comparison-without-memory.jsonl",
            memory_enabled=False, max_memory_distance=max_memory_distance,
            context_window=context_window,
            volatility_profile=volatility_profile,
            challenge_family=challenge_family,
            challenge_factory=challenge_factory, challenge_config=challenge_config,
        )

    paired = []
    for with_memory, without_memory in zip(enabled, disabled):
        paired.append({
            "episode": with_memory["episode"],
            "memory_retrieved": with_memory["memory_retrieved"],
            "reward_with_memory": with_memory["mean_reward"],
            "reward_without_memory": without_memory["mean_reward"],
            "reward_delta": with_memory["mean_reward"] - without_memory["mean_reward"],
        })
    mean_with = sum(row["mean_reward"] for row in enabled) / episodes
    mean_without = sum(row["mean_reward"] for row in disabled) / episodes
    return {
        "seed": seed,
        "episodes": episodes,
        "steps_per_episode": steps,
        "memory_distance_threshold": max_memory_distance,
        "memory_strategy": memory_strategy,
        "memory_weight": memory_weight,
        "context_window": context_window,
        "volatility_profile": volatility_profile,
        "challenge_family": challenge_family,
        "challenge_factory": (getattr(challenge_factory, "__name__", challenge_factory.__class__.__name__)
                              if challenge_factory is not None else None),
        "challenge_config": challenge_config or {},
        "mean_reward_with_memory": mean_with,
        "mean_reward_without_memory": mean_without,
        "mean_reward_delta": mean_with - mean_without,
        "episodes_memory_won": sum(item["reward_delta"] > 0 for item in paired),
        "episodes_tied": sum(item["reward_delta"] == 0 for item in paired),
        "episodes_memory_lost": sum(item["reward_delta"] < 0 for item in paired),
        "episodes_memory_retrieved": sum(item["memory_retrieved"] for item in paired),
        "paired_results": paired,
        "logs": ["comparison-with-memory.jsonl", "comparison-without-memory.jsonl"],
    }
