"""CLI: python -m genesis"""
import argparse
import json
import secrets
from pathlib import Path

from genesis.experiment import (analyze_signal_target, compare_memory,
                                run_controlled_study, run_experiment,
                                run_memory_policy_study, sweep_memory)


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _print_place_story(result: dict) -> None:
    """Human-readable summary; the JSON above stays the machine-readable record."""
    lines = ["--- run story ---",
             f"place {result['place']} finished {result['status']} after "
             f"{result['steps_completed']} steps; mean reward "
             f"{result['mean_reward']:.3f} (target {result['target_reward']:.2f}); "
             f"regions passed {len(result['regions_passed'])}/"
             f"{len(result['region_streaks'])}"]
    impulse = result.get("impulse")
    if impulse:
        wall = "stopped by the wall" if impulse.get("wall_hit") else "no wall in the way"
        lines.append(
            f"impulse at step {impulse['step']}: pushed {impulse['distance_traveled']:.1f} m "
            f"({wall}); worst reward {_fmt(impulse.get('worst_reward'))} at step "
            f"{_fmt(impulse.get('worst_reward_step'))}; recovered after "
            f"{_fmt(impulse.get('recovery_delay_steps'))} steps")
    flood = result.get("flood")
    if flood:
        lines.append(
            f"submersion at step {flood['step']}: signal damped to {flood['damping']:.0%}, "
            f"delayed {flood['lag']} steps, volatility x{flood['volatility_scale']:g}; worst reward "
            f"{_fmt(flood.get('worst_reward'))} at step {_fmt(flood.get('worst_reward_step'))}; "
            f"recovered after {_fmt(flood.get('recovery_delay_steps'))} steps")
        lines.append(
            f"its 'gills': model weights shifted {_fmt(flood.get('model_weight_shift'))} over "
            f"{_fmt(flood.get('model_updates_since_event'))} updates since submersion "
            "(the re-learned mapping through the new medium)")
    print("\n".join(lines))


def main() -> None:
    from genesis.challenge_loader import registered_challenge_names
    from genesis.continuous import CHALLENGE_DEFAULT_CONFIGS, CHALLENGE_FACTORIES

    parser = argparse.ArgumentParser(description="Run Genesis adaptation experiments")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--memory", default="data/memory.json")
    parser.add_argument("--log", default="data/runs.jsonl")
    parser.add_argument("--compare-memory", action="store_true",
                        help="compare gated-memory and memory-disabled runs with identical seeds")
    parser.add_argument("--memory-distance", type=float, default=0.20,
                        help="maximum normalized context distance for using a remembered genome")
    parser.add_argument("--log-dir", default="data",
                        help="directory for paired-comparison JSONL logs")
    parser.add_argument("--sweep-memory", action="store_true",
                        help="sweep memory thresholds over comma-separated seeds")
    parser.add_argument("--seeds", default="12345,4267,2025,8675309,314159,271828,1618033,7777777,99991,55555",
                        help="comma-separated seeds for --sweep-memory")
    parser.add_argument("--memory-distances", default="0,0.1,0.2,0.4,1.0",
                        help="comma-separated normalized context thresholds for sweep")
    parser.add_argument("--memory-strategies", default="nearest,best_reward,blend_nearest",
                        help="comma-separated retrieval strategies for sweep")
    parser.add_argument("--memory-weights", default="0.25,0.5,0.75,1.0",
                        help="comma-separated remembered-genome weights for blend_nearest")
    parser.add_argument("--volatility-profile", choices=["low", "medium", "high"], default="medium",
                        help="initial volatility range for one run")
    parser.add_argument("--context-window", type=int, default=5,
                        help="number of initial observations summarized for episode memory context")
    parser.add_argument("--context-windows", default="",
                        help="comma-separated probe windows for a controlled window sweep")
    parser.add_argument("--volatility-profiles", default="",
                        help="comma-separated low,medium,high initial-volatility profiles")
    parser.add_argument("--analyze-signal-target", action="store_true",
                        help="run external-only signal/target correlation analysis")
    parser.add_argument("--controlled-study", action="store_true",
                        help="run paired probe-window, volatility-profile, and signal analyses")
    parser.add_argument("--challenge-families", default="dynamic,periodic,regime_shift,noise_shift,custom_pulse",
                        help="comma-separated registered challenge families for controlled study")
    parser.add_argument("--memory-policy-study", action="store_true",
                        help="compare all memory policies against paired no-memory baselines")
    parser.add_argument("--radiation-dose-demo", action="store_true",
                        help="run the documented abstract RadiationDoseField factory demo")
    challenge_names = sorted(set(CHALLENGE_FACTORIES) | set(registered_challenge_names()))
    parser.add_argument("--challenge", choices=challenge_names, default=None,
                        help="challenge family for --loop-until-target")
    parser.add_argument("--challenge-script", default=None,
                        help="Python challenge script defining CHALLENGE_NAME, CHALLENGE_CONFIG, and Challenge")
    parser.add_argument("--check-challenge", default=None, metavar="FILE",
                        help="validate and permanently register a challenge script, then exit")
    parser.add_argument("--benchmark", choices=challenge_names,
                        help="run the held-out benchmark for a built-in or registered challenge")
    parser.add_argument("--frozen-model", action="store_true",
                        help="evaluate only a persisted model; requires a matching saved model")
    parser.add_argument("--train-until-benchmark", action="store_true",
                        help="train and persist a challenge model until its frozen suite passes")
    parser.add_argument("--max-training-rounds", type=int, default=None,
                        help="optional limit for --train-until-benchmark; omitted means continue until pass")
    parser.add_argument("--loop-until-target", action="store_true",
                        help="loop without a step cap until the reward target is reached")
    parser.add_argument("--random-seed", action="store_true",
                        help="generate and record a random seed for a new loop run")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="optional total-step cap; omitted means continue until target")
    parser.add_argument("--adaptation-window", type=int, default=60,
                        help="steps averaged into each reward target window")
    parser.add_argument("--target-reward", type=float, default=0.86,
                        help="minimum mean external reward per successful window; "
                             "0.86 means the genome stays within ~0.16 of the hidden target on average")
    parser.add_argument("--minimum-window-improvement", type=float, default=0.005,
                        help="minimum mean reward gain over the frozen initial genome per successful window")
    parser.add_argument("--target-windows", type=int, default=2,
                        help="consecutive windows that must meet --target-reward")
    parser.add_argument("--live-log", action=argparse.BooleanOptionalAction, default=True,
                        help="show per-step progress; use --no-live-log to hide it")
    parser.add_argument("--loop-output", default=None,
                        help="directory for continuous loop checkpoint, logs, and summary")
    parser.add_argument("--model-memory", default="data/adaptive-model-memory.json",
                        help="persistent task-keyed memory for feature-based online learners")
    parser.add_argument("--experience-memory", default="data/experience-memory.json",
                        help="shared experience memory: successful runs are recorded here and "
                             "later runs warm-start from similar recorded contexts")
    parser.add_argument("--resume", action="store_true",
                        help="resume a loop from checkpoint.json in --loop-output")
    parser.add_argument("--check-place", default=None, metavar="FILE",
                        help="validate and permanently register a place script, then exit")
    parser.add_argument("--place-run", action="store_true",
                        help="run a place loop (all regions must meet the reward target)")
    parser.add_argument("--place", default=None,
                        help="place for --place-run: a registered place name or a script path")
    parser.add_argument("--challenge-family", default="dynamic,periodic,regime_shift,noise_shift,custom_pulse",
                        help="comma-separated registered challenge family list for policy study")
    parser.add_argument("--ec", action="store_true",
                        help="open the interactive Challenge-EC lab: the world steps on your command")
    parser.add_argument("--ec-dashboard", action="store_true",
                        help="open the EC lab as a realtime TUI dashboard (sparkline reward, impact log); "
                             "falls back to line mode when stdin is not a terminal")
    parser.add_argument("--ec-challenge", action="append", default=[],
                        help="challenge to import into the EC lab (built-in family or registered name); "
                             "repeatable, comma-separated values allowed")
    parser.add_argument("--ec-challenge-script", action="append", default=[],
                        help="challenge script path to import into the EC lab; repeatable")
    parser.add_argument("--ec-log", default=None,
                        help="JSONL file recording every EC lab command and result")
    parser.add_argument("--ec-load-model", action="store_true",
                        help="start EC organisms from the last trained model "
                             "memory (read-only: the lab never writes it)")
    args = parser.parse_args()
    # Resolve relative data paths against the project root so results do not
    # depend on the working directory the CLI was invoked from.
    project_root = Path(__file__).resolve().parents[1]
    for name in ("memory", "log", "log_dir", "model_memory", "experience_memory",
                 "loop_output", "ec_log"):
        value = getattr(args, name, None)
        if value is not None and not Path(value).is_absolute():
            setattr(args, name, str(project_root / value))
    if args.ec or args.ec_dashboard:
        if (args.loop_until_target or args.challenge is not None
                or args.challenge_script is not None or args.place_run
                or args.place is not None or args.benchmark is not None
                or args.train_until_benchmark or args.resume):
            parser.error("--ec/--ec-dashboard cannot be combined with loop, place, or benchmark options")
        if not args.ec_challenge and not args.ec_challenge_script:
            parser.error(
                "--ec needs at least one challenge: use --ec-challenge (family or "
                "registered name) or --ec-challenge-script (script path)")
        if args.ec_dashboard:
            from genesis.ec_dashboard import run_ec_dashboard
            run_ec_dashboard(seed=args.seed, challenge_names=args.ec_challenge,
                             challenge_scripts=args.ec_challenge_script,
                             load_model=args.ec_load_model,
                             model_memory_path=args.model_memory)
        else:
            from genesis.ec_lab import run_ec_lab
            run_ec_lab(seed=args.seed, challenge_names=args.ec_challenge,
                       challenge_scripts=args.ec_challenge_script,
                       log_path=args.ec_log, load_model=args.ec_load_model,
                       model_memory_path=args.model_memory)
        return
    if args.check_challenge is not None:
        from genesis.challenge_loader import (describe_challenge, load_challenge_script,
                                              register_challenge)
        definition = load_challenge_script(args.check_challenge)
        if definition.name in CHALLENGE_FACTORIES:
            parser.error(
                f"challenge name {definition.name!r} is reserved for a built-in challenge")
        registry_path = register_challenge(definition)
        description = describe_challenge(definition)
        description["registry_path"] = str(registry_path)
        print(json.dumps(description, indent=2))
        return
    if args.check_place is not None:
        from genesis.place_loader import describe_place, load_place_script, register_place
        place_definition = load_place_script(args.check_place)
        registry_path = register_place(place_definition)
        description = describe_place(place_definition)
        description["registry_path"] = str(registry_path)
        print(json.dumps(description, indent=2))
        return
    if args.place_run:
        if args.challenge is not None or args.challenge_script is not None:
            parser.error("--place-run cannot be combined with challenge options")
        if args.place is None:
            parser.error("--place-run requires --place (registered name or script path)")
        from pathlib import Path as _Path
        from genesis.place_runner import run_place_until_adapted
        place_source = _Path(args.place)
        if place_source.is_file():
            from genesis.place_loader import load_place_script
            place_definition = load_place_script(place_source)
        else:
            from genesis.place_loader import load_registered_place
            place_definition = load_registered_place(args.place)
        seed = None if args.resume else (
            secrets.randbits(32) if args.random_seed else args.seed)
        result = run_place_until_adapted(
            seed=seed,
            place_definition=place_definition,
            target_reward=args.target_reward,
            minimum_window_improvement=args.minimum_window_improvement,
            window_size=args.adaptation_window,
            target_windows=args.target_windows,
            max_steps=args.max_steps,
            live_log=args.live_log,
            output_dir=args.loop_output,
            model_memory_path=args.model_memory,
            resume=args.resume,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        _print_place_story(result)
        return
    if args.place is not None:
        parser.error("--place requires --place-run")
    if args.benchmark is not None:
        if (args.loop_until_target or args.challenge is not None
                or args.challenge_script is not None or args.train_until_benchmark):
            parser.error("--benchmark cannot be combined with challenge loop options")
        from genesis.benchmark import run_challenge_benchmark
        if args.benchmark in CHALLENGE_FACTORIES:
            challenge_factory = CHALLENGE_FACTORIES[args.benchmark]
            challenge_config = dict(CHALLENGE_DEFAULT_CONFIGS.get(args.benchmark, {}))
            benchmark_config = None
            model_identity = "builtin"
        else:
            from genesis.challenge_loader import load_registered_challenge
            definition = load_registered_challenge(args.benchmark)
            challenge_factory = definition.challenge_class
            challenge_config = definition.config
            benchmark_config = definition.benchmark
            model_identity = definition.sha256
        result = run_challenge_benchmark(
            challenge_name=args.benchmark,
            challenge_factory=challenge_factory,
            challenge_config=challenge_config,
            benchmark_config=benchmark_config,
            model_identity=model_identity,
            model_memory_path=args.model_memory,
            frozen_model=args.frozen_model,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    if args.frozen_model:
        parser.error("--frozen-model requires --benchmark")
    if args.train_until_benchmark:
        if args.loop_until_target:
            parser.error("--train-until-benchmark cannot be combined with --loop-until-target")
        if (args.max_steps is not None or args.loop_output is not None
                or args.resume or args.random_seed):
            parser.error(
                "--train-until-benchmark uses CHALLENGE_BENCHMARK training steps and seeds; "
                "use --max-training-rounds instead of loop options"
            )
        if (args.challenge is None) == (args.challenge_script is None):
            parser.error(
                "--train-until-benchmark requires exactly one of --challenge or --challenge-script"
            )
        from genesis.benchmark import train_until_benchmark
        if args.challenge_script is not None:
            from genesis.challenge_loader import load_challenge_script
            definition = load_challenge_script(args.challenge_script)
            challenge_name = definition.name
            challenge_factory = definition.challenge_class
            challenge_config = definition.config
            benchmark_config = definition.benchmark
            model_identity = definition.sha256
        elif args.challenge in CHALLENGE_FACTORIES:
            challenge_name = args.challenge
            challenge_factory = CHALLENGE_FACTORIES[args.challenge]
            challenge_config = dict(CHALLENGE_DEFAULT_CONFIGS.get(args.challenge, {}))
            benchmark_config = None
            model_identity = "builtin"
        else:
            from genesis.challenge_loader import load_registered_challenge
            definition = load_registered_challenge(args.challenge)
            challenge_name = definition.name
            challenge_factory = definition.challenge_class
            challenge_config = definition.config
            benchmark_config = definition.benchmark
            model_identity = definition.sha256
        result = train_until_benchmark(
            challenge_name=challenge_name,
            challenge_factory=challenge_factory,
            challenge_config=challenge_config,
            benchmark_config=benchmark_config,
            model_identity=model_identity,
            model_memory_path=args.model_memory,
            max_rounds=args.max_training_rounds,
            live_log=args.live_log,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    if args.loop_until_target and args.challenge is None:
        if args.challenge_script is None:
            parser.error("--loop-until-target requires either --challenge or --challenge-script")
    if args.challenge is not None and args.challenge_script is not None:
        parser.error("choose either --challenge or --challenge-script")
    if not args.loop_until_target and (args.challenge is not None or args.challenge_script is not None):
        parser.error("--challenge and --challenge-script require --loop-until-target")
    if args.loop_until_target:
        from genesis.continuous import run_until_adapted
        challenge_definition = None
        if args.challenge_script is not None:
            from genesis.challenge_loader import load_challenge_script
            challenge_definition = load_challenge_script(args.challenge_script)
        elif args.challenge not in CHALLENGE_FACTORIES:
            from genesis.challenge_loader import load_registered_challenge
            challenge_definition = load_registered_challenge(args.challenge)
        seed = None if args.resume else (secrets.randbits(32) if args.random_seed else args.seed)
        result = run_until_adapted(
            seed=seed,
            challenge_name=args.challenge or "",
            target_reward=args.target_reward,
            minimum_window_improvement=args.minimum_window_improvement,
            max_steps=args.max_steps,
            window_size=args.adaptation_window,
            target_windows=args.target_windows,
            live_log=args.live_log,
            output_dir=args.loop_output,
            model_memory_path=args.model_memory,
            experience_memory_path=args.experience_memory,
            resume=args.resume,
            challenge_definition=challenge_definition,
        )
    elif args.radiation_dose_demo:
        from genesis.sandbox.radiation import RadiationDoseField
        seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
        result = run_memory_policy_study(episodes=args.episodes, steps=args.steps, seeds=seeds,
            output_dir=args.log_dir, families=["radiation_dose_demo"],
            thresholds=[args.memory_distance], context_window=args.context_window,
            volatility_profile=args.volatility_profile,
            memory_weights=[float(value.strip()) for value in args.memory_weights.split(",") if value.strip()],
            challenge_factory=RadiationDoseField,
            challenge_config={"pulse_period": 6, "pulse_width": 2, "dose_step": 0.5},
            challenge_name="RadiationDoseField")
    elif args.memory_policy_study:
        seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
        families = [value.strip() for value in args.challenge_family.split(",") if value.strip()]
        thresholds = [float(value.strip()) for value in args.memory_distances.split(",") if value.strip()]
        result = run_memory_policy_study(episodes=args.episodes, steps=args.steps, seeds=seeds,
            output_dir=args.log_dir, families=families, thresholds=thresholds,
            context_window=args.context_window, volatility_profile=args.volatility_profile,
            memory_weights=[float(value.strip()) for value in args.memory_weights.split(",") if value.strip()])
    elif args.controlled_study:
        seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
        windows = ([int(value.strip()) for value in args.context_windows.split(",") if value.strip()]
                   if args.context_windows else [1, 3, 5, 8])
        profiles = ([value.strip() for value in args.volatility_profiles.split(",") if value.strip()]
                    if args.volatility_profiles else ["low", "medium", "high"])
        families = [value.strip() for value in args.challenge_families.split(",") if value.strip()]
        result = run_controlled_study(episodes=args.episodes, steps=args.steps, seeds=seeds,
            output_dir=args.log_dir, context_windows=windows, profiles=profiles,
            challenge_families=families,
            threshold=args.memory_distance, memory_strategy="blend_nearest",
            memory_weight=float(args.memory_weights.split(",")[0]),
            analysis_window=min(args.context_window, args.steps))
    elif args.analyze_signal_target:
        seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
        result = analyze_signal_target(episodes=args.episodes, steps=args.steps, seeds=seeds,
                                      context_window=args.context_window,
                                      volatility_profile=args.volatility_profile,
                                      output_dir=args.log_dir)
    elif args.sweep_memory:
        seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
        thresholds = [float(value.strip()) for value in args.memory_distances.split(",") if value.strip()]
        strategies = [value.strip() for value in args.memory_strategies.split(",") if value.strip()]
        weights = [float(value.strip()) for value in args.memory_weights.split(",") if value.strip()]
        windows = ([int(value.strip()) for value in args.context_windows.split(",") if value.strip()]
                   if args.context_windows else [args.context_window])
        profiles = ([value.strip() for value in args.volatility_profiles.split(",") if value.strip()]
                    if args.volatility_profiles else ["medium"])
        result = sweep_memory(episodes=args.episodes, steps=args.steps, seeds=seeds,
                              thresholds=thresholds, strategies=strategies,
                              memory_weights=weights, context_windows=windows,
                              profiles=profiles, log_dir=args.log_dir)
    elif args.compare_memory:
        result = compare_memory(episodes=args.episodes, steps=args.steps, seed=args.seed,
                                max_memory_distance=args.memory_distance, log_dir=args.log_dir,
                                context_window=args.context_window,
                                volatility_profile=args.volatility_profile)
    else:
        result = run_experiment(episodes=args.episodes, steps=args.steps, seed=args.seed,
                                memory_path=args.memory, log_path=args.log,
                                max_memory_distance=args.memory_distance,
                                context_window=args.context_window,
                                volatility_profile=args.volatility_profile)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()









