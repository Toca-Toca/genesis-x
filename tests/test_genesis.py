import json
import math
import statistics
import tempfile
import unittest
from pathlib import Path

from genesis.core.memory import AdaptiveModelMemory, ExperienceMemory, adaptive_model_key
from genesis.core.organism import Genesis
from genesis.benchmark import run_challenge_benchmark, train_until_benchmark
from genesis.sandbox.challenge import (ChallengeState, CustomPulseField, DynamicField,
                                       NoiseShiftField, Observation, PeriodicField,
                                       RegimeShiftField)
from genesis.sandbox.storm import (ChaoticField, EscalatingStormField, LightningField,
                                   SquallField, TurbulenceField)
from genesis.experiment import (analyze_signal_target, compare_memory, evaluate,
                                run_controlled_study, run_memory_policy_study, run_experiment,
                                summarize_signal_target, sweep_memory)
from genesis.continuous import run_until_adapted
from genesis.sandbox.radiation import RadiationDoseField
import random
from genesis.challenge_loader import (load_challenge_script, load_registered_challenge,
                                      register_challenge, registered_challenge_names)


class LinearFeatureField:
    def __init__(self, _rng, initial_intensity, initial_volatility, _steps):
        self.value = initial_intensity
        self.volatility = initial_volatility
        self.target = 1.0 + (2.0 * self.value)
        self.feedback_ready = False

    def observe(self):
        return Observation(
            self.value,
            self.volatility,
            self.target if self.feedback_ready else 0.0,
            features=(self.value,),
            feedback=self.target if self.feedback_ready else None,
        )

    def advance(self):
        self.feedback_ready = True

    def state_for_evaluator(self):
        return ChallengeState(self.target, self.value, self.volatility)


class GenesisTests(unittest.TestCase):
    def test_memory_retrieval_prefers_nearest_context_then_reward(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = ExperienceMemory(Path(tmp) / "memory.json")
            memory.add([1.0, 0.2], 2.0, 0.4)
            memory.add([1.0, 0.2], 3.0, 0.9)
            self.assertEqual(memory.retrieve([1.0, 0.2]), 3.0)

    def test_best_reward_strategy_selects_highest_reward_within_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = ExperienceMemory(Path(tmp) / "memory.json")
            memory.add([1.0, 0.2], 2.0, 0.9)
            memory.add([1.1, 0.2], 3.0, 0.7)
            self.assertEqual(memory.retrieve([1.08, 0.2], max_distance=0.2,
                                             context_scales=[2.25, 0.375],
                                             strategy="nearest"), 3.0)
            self.assertEqual(memory.retrieve([1.08, 0.2], max_distance=0.2,
                                             context_scales=[2.25, 0.375],
                                             strategy="best_reward"), 2.0)

    def test_memory_gate_rejects_distant_context_and_accepts_nearby_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = ExperienceMemory(Path(tmp) / "memory.json")
            memory.add([1.0, 0.2], 2.0, 0.9)
            self.assertIsNone(memory.retrieve([4.0, 0.7], max_distance=0.2,
                                              context_scales=[2.25, 0.375]))
            self.assertEqual(memory.retrieve([1.1, 0.21], max_distance=0.2,
                                             context_scales=[2.25, 0.375]), 2.0)

    def test_memory_blend_weights_mix_fresh_and_retrieved_genomes(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = ExperienceMemory(Path(tmp) / "memory.json")
            memory.add([1.0, 0.2], 10.0, 0.8)
            for weight, expected in [(0.0, 2.0), (0.25, 4.0), (0.5, 6.0), (1.0, 10.0)]:
                organism = Genesis(genome=2.0)
                used = organism.initialize(memory, [1.0, 0.2], memory_weight=weight)
                self.assertEqual(used, weight > 0.0)
                self.assertEqual(organism.genome, expected)
            with self.assertRaises(ValueError):
                Genesis(genome=2.0).initialize(memory, [1.0, 0.2], memory_weight=1.1)

    def test_organism_adapts_from_observation_without_evaluator_result(self):
        from genesis.sandbox.challenge import Observation
        organism = Genesis(genome=0.0, learning_rate=0.5)
        organism.adapt(Observation(1.0, 0.1, 2.0))
        self.assertEqual(organism.genome, 0.5)  # delta is capped at max_step=1.0

    def test_feature_learner_updates_from_delayed_measurement(self):
        from genesis.sandbox.challenge import Observation
        organism = Genesis(genome=0.0)
        organism.adapt(Observation(0.2, 0.1, 0.0, features=(0.2,), feedback=None))
        self.assertEqual(organism.genome, 0.0)
        organism.adapt(Observation(0.2, 0.1, 2.0, features=(0.2,), feedback=2.0))
        self.assertGreater(organism.genome, 1.9)
        self.assertEqual(organism.feature_updates, 1)

    def test_adaptive_model_memory_persists_weights_without_old_pending_sample(self):
        from genesis.sandbox.challenge import Observation
        organism = Genesis(genome=0.0)
        organism.adapt(Observation(0.2, 0.1, 0.0, features=(0.2,), feedback=None))
        organism.adapt(Observation(0.2, 0.1, 2.0, features=(0.2,), feedback=2.0))
        with tempfile.TemporaryDirectory() as tmp:
            memory = AdaptiveModelMemory(Path(tmp) / "models.json")
            memory.save("fire_spread:feature-v1", organism.adaptive_state())
            loaded = memory.load("fire_spread:feature-v1")
        restored = Genesis()
        restored.load_adaptive_state(loaded)
        self.assertEqual(restored.feature_weights, organism.feature_weights)
        self.assertIsNone(restored.pending_features)
        self.assertEqual(restored.feature_updates, organism.feature_updates)

    def test_registered_fire_benchmark_requires_all_holdout_cases_to_pass(self):
        definition = load_challenge_script(
            Path(__file__).resolve().parents[1] / "examples" / "fire_spread_field.py"
        )
        with tempfile.TemporaryDirectory() as tmp:
            result = run_challenge_benchmark(
                challenge_name=definition.name,
                challenge_factory=definition.challenge_class,
                challenge_config=definition.config,
                benchmark_config=definition.benchmark,
                model_identity=definition.sha256,
                model_memory_path=Path(tmp) / "model-memory.json",
            )
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["pass_percent"], 100.0)
        self.assertEqual(result["passed_cases"], result["total_cases"])
        self.assertTrue(all(case["mean_absolute_error"]
                            < case["frozen_baseline_mean_absolute_error"]
                            for case in result["cases"]))

    def test_benchmark_runner_accepts_a_different_challenge_and_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_challenge_benchmark(
                challenge_name="pulse_suite",
                challenge_factory=CustomPulseField,
                challenge_config={"period": 6, "pulse_width": 2},
                benchmark_config={
                    "version": 1,
                    "steps": 24,
                    "warmup_steps": 4,
                    "seeds": [17],
                    "scenarios": [{
                        "name": "single-pulse-case",
                        "initial_intensity": 2.0,
                        "initial_volatility": 0.2,
                    }],
                },
                model_memory_path=Path(tmp) / "model-memory.json",
            )
        self.assertEqual(result["benchmark"], "pulse_suite")
        self.assertEqual(result["total_cases"], 1)
        self.assertEqual(result["cases"][0]["scenario"], "single-pulse-case")

    def test_generic_default_benchmark_runs_built_in_challenge_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_challenge_benchmark(
                challenge_name="dynamic",
                challenge_factory=DynamicField,
                model_memory_path=Path(tmp) / "model-memory.json",
            )
        self.assertEqual(result["total_cases"], 9)
        self.assertEqual(result["passed_cases"], 9)
        self.assertEqual(result["status"], "passed")

    def test_training_persists_model_then_passes_frozen_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory_path = Path(tmp) / "models.json"
            suite = {
                "version": 1,
                "steps": 8,
                "warmup_steps": 0,
                "seeds": [29],
                "scenarios": [{
                    "name": "unseen-middle-value",
                    "initial_intensity": 1.5,
                    "initial_volatility": 0.1,
                }],
                "training": {
                    "steps": 32,
                    "seeds": [13],
                    "scenarios": [
                        {"name": "training-low", "initial_intensity": 1.0,
                         "initial_volatility": 0.1},
                        {"name": "training-high", "initial_intensity": 2.0,
                         "initial_volatility": 0.1},
                    ],
                },
                "metrics": {
                    "error_scale": "target_relative",
                    "mean_error_limit": 0.02,
                    "p95_error_limit": 0.03,
                    "require_baseline_improvement": True,
                    "recovery_error_limit": 0.03,
                    "recovery_limit_steps": 2,
                    "recovery_hold_steps": 2,
                },
            }
            result = train_until_benchmark(
                challenge_name="linear-field",
                challenge_factory=LinearFeatureField,
                benchmark_config=suite,
                model_identity="linear-v1",
                model_memory_path=memory_path,
                max_rounds=2,
                live_log=False,
            )
            verification = run_challenge_benchmark(
                challenge_name="linear-field",
                challenge_factory=LinearFeatureField,
                benchmark_config=suite,
                model_identity="linear-v1",
                model_memory_path=memory_path,
                frozen_model=True,
            )
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["evaluation"]["evaluation_mode"], "frozen_model")
        self.assertTrue(result["evaluation"]["model_memory_loaded"])
        self.assertEqual(verification["status"], "passed")
        self.assertEqual(verification["passed_cases"], 1)

    def test_builtin_dynamic_can_train_without_challenge_specific_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory_path = Path(tmp) / "models.json"
            result = train_until_benchmark(
                challenge_name="dynamic",
                challenge_factory=DynamicField,
                model_memory_path=memory_path,
                max_rounds=1,
                live_log=False,
            )
            verification = run_challenge_benchmark(
                challenge_name="dynamic",
                challenge_factory=DynamicField,
                model_memory_path=memory_path,
                frozen_model=True,
            )
            loop_result = run_until_adapted(
                seed=31,
                challenge_name="dynamic",
                max_steps=3,
                window_size=3,
                target_windows=1,
                live_log=False,
                output_dir=Path(tmp) / "continuous-run",
                model_memory_path=memory_path,
                experience_memory_path=Path(tmp) / "experience.json",
            )
        self.assertEqual(result["status"], "passed")
        self.assertEqual(
            result["training_suite_source"],
            "evaluation-scenarios-with-disjoint-seeds",
        )
        self.assertTrue(result["evaluation"]["model_memory_loaded"])
        self.assertEqual(verification["status"], "passed")
        self.assertTrue(loop_result["adaptive_model_memory_loaded"])

    def test_adaptive_model_key_separates_challenge_schema(self):
        self.assertNotEqual(
            adaptive_model_key("one", 3, "schema-a"),
            adaptive_model_key("one", 3, "schema-b"),
        )

    def test_fire_challenge_delivers_features_and_delayed_measurement(self):
        definition = load_challenge_script(
            Path(__file__).resolve().parents[1] / "examples" / "fire_spread_field.py"
        )
        challenge = definition.challenge_class(
            random.Random(46), 2.0, 0.2, 24, **definition.config
        )
        initial = challenge.observe()
        self.assertEqual(len(initial.features), 5)
        self.assertIsNone(initial.feedback)
        self.assertEqual(initial.signal, 0.0)
        challenge.advance()
        next_observation = challenge.observe()
        self.assertIsNotNone(next_observation.feedback)
        self.assertNotEqual(next_observation.intensity,
                            challenge.state_for_evaluator().target)

    def test_probe_context_summarizes_multiple_observations(self):
        from genesis.sandbox.challenge import Observation
        context = DynamicField.summarize_context([
            Observation(1.0, 0.2, 1.1),
            Observation(2.0, 0.3, 2.1),
            Observation(4.0, 0.4, 3.9),
        ])
        self.assertEqual(context, [7.0 / 3.0, 0.3, 3.0, 0.2])

    def test_experiment_stores_probe_summary_not_initial_only_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_experiment(episodes=1, steps=4, seed=9,
                           memory_path=Path(tmp) / "memory.json",
                           log_path=Path(tmp) / "run.jsonl", context_window=3)
            records = json.loads((Path(tmp) / "memory.json").read_text())
            self.assertEqual(len(records[0]["context"]), 4)
            self.assertNotEqual(records[0]["context"][2:], [0.0, 0.0])
            self.assertEqual(records[0]["context"], json.loads((Path(tmp) / "run.jsonl").read_text().splitlines()[0])["memory_context"])

    def test_retrieved_genome_changes_current_episode_trajectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory_path = Path(tmp) / "seeded-memory.json"
            memory_path.write_text(json.dumps([{"context": [0.0, 0.0, 0.0, 0.0],
                                               "genome": 100.0, "reward": 0.5}]))
            run_experiment(episodes=1, steps=4, seed=44, memory_path=memory_path,
                           log_path=Path(tmp) / "with-memory.jsonl",
                           max_memory_distance=10000.0, context_window=2)
            run_experiment(episodes=1, steps=4, seed=44,
                           memory_path=Path(tmp) / "empty-memory.json",
                           log_path=Path(tmp) / "without-memory.jsonl",
                           memory_enabled=False, max_memory_distance=10000.0,
                           context_window=2)
            with_rows = [json.loads(line) for line in (Path(tmp) / "with-memory.jsonl").read_text().splitlines()]
            without_rows = [json.loads(line) for line in (Path(tmp) / "without-memory.jsonl").read_text().splitlines()]
            self.assertTrue(with_rows[0]["memory_used"])
            self.assertEqual(with_rows[0]["challenge"], without_rows[0]["challenge"])
            self.assertEqual(with_rows[0]["observation"], without_rows[0]["observation"])
            self.assertNotEqual(with_rows[0]["genome"], without_rows[0]["genome"])

    def test_new_challenge_families_have_distinct_deterministic_dynamics(self):
        makers = [PeriodicField, RegimeShiftField, NoiseShiftField]
        traces = []
        for maker in makers:
            field = maker(random.Random(19), 2.0, 0.2, 8)
            trace = []
            for _ in range(8):
                observation = field.observe()
                trace.append((observation, field.state_for_evaluator()))
                field.advance()
            traces.append(trace)
            repeated = maker(random.Random(19), 2.0, 0.2, 8)
            repeated_trace = []
            for _ in range(8):
                repeated_trace.append((repeated.observe(), repeated.state_for_evaluator()))
                repeated.advance()
            self.assertEqual(trace, repeated_trace)
        self.assertNotEqual([state.target for _, state in traces[0]],
                            [state.target for _, state in traces[1]])
        self.assertEqual(traces[1][1][1].target, 1.5)
        self.assertEqual(traces[1][4][1].target, 2.5)
        self.assertNotEqual([obs.signal for obs, _ in traces[2]],
                            [obs.signal for obs, _ in traces[0]])

    def test_direct_factory_runner_creates_fresh_reproducible_instances_and_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            def factory(rng, initial_intensity, initial_volatility, steps, **config):
                calls.append(object())
                return RadiationDoseField(rng, initial_intensity, initial_volatility,
                                          steps, **config)
            results = run_experiment(episodes=3, steps=8, seed=37,
                challenge_factory=factory,
                challenge_config={"pulse_period": 4, "pulse_width": 1, "dose_step": 0.75},
                context_window=3, memory_path=Path(tmp) / "mem.json",
                log_path=Path(tmp) / "direct.jsonl")
            self.assertEqual(len(calls), 3)
            self.assertEqual(len(results), 3)
            self.assertTrue((Path(tmp) / "mem.json").exists())
            rows = [json.loads(line) for line in (Path(tmp) / "direct.jsonl").read_text().splitlines()]
            self.assertTrue(all(row["challenge_identity"] == "factory" for row in rows))
            self.assertTrue(all(row["challenge_config"]["pulse_period"] == 4 for row in rows))
            self.assertEqual([row["challenge_identity"] for row in rows], ["factory"] * 24)
            replay_calls = []
            def replay_factory(rng, initial_intensity, initial_volatility, steps, **config):
                replay_calls.append(object())
                return RadiationDoseField(rng, initial_intensity, initial_volatility, steps, **config)
            replay = run_experiment(episodes=3, steps=8, seed=37,
                challenge_factory=replay_factory,
                challenge_config={"pulse_period": 4, "pulse_width": 1, "dose_step": 0.75},
                context_window=3, memory_enabled=False, log_path=Path(tmp) / "replay.jsonl")
            replay_rows = [json.loads(line) for line in (Path(tmp) / "replay.jsonl").read_text().splitlines()]
            self.assertEqual(len(replay_calls), 3)
            self.assertEqual([row["observation"] for row in rows], [row["observation"] for row in replay_rows])

    def test_direct_factory_pairing_and_custom_policy_study(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = {"pulse_period": 4, "pulse_width": 1, "dose_step": 0.5}
            paired = compare_memory(episodes=2, steps=8, seed=17,
                log_dir=Path(tmp) / "pair", context_window=3,
                memory_strategy="blend_nearest", memory_weight=0.25,
                challenge_factory=RadiationDoseField, challenge_config=config)
            self.assertEqual(paired["challenge_factory"], "RadiationDoseField")
            rows_mem = [json.loads(line) for line in (Path(tmp) / "pair" / "comparison-with-memory.jsonl").read_text().splitlines()]
            rows_base = [json.loads(line) for line in (Path(tmp) / "pair" / "comparison-without-memory.jsonl").read_text().splitlines()]
            self.assertEqual([r["observation"] for r in rows_mem], [r["observation"] for r in rows_base])
            self.assertTrue(all(row["challenge_config"] == config for row in rows_mem))
            study = run_memory_policy_study(episodes=1, steps=4, seeds=[5],
                output_dir=Path(tmp) / "study", families=["RadiationDoseField"],
                thresholds=[0.2], context_window=2, memory_weights=[0.25],
                challenge_factory=RadiationDoseField, challenge_config=config)
            self.assertEqual(study["config"]["challenge_factory_name"], "RadiationDoseField")
            self.assertEqual(len(study["policy_summaries"]), 4)

    def test_custom_factory_rejects_reused_instance_and_non_json_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            instance = RadiationDoseField(random.Random(1), 2.0, 0.1, 4)
            with self.assertRaisesRegex(ValueError, "fresh challenge instance"):
                run_experiment(episodes=2, steps=4,
                    challenge_factory=lambda rng, intensity, volatility, steps, **cfg: instance,
                    log_path=Path(tmp) / "reused.jsonl")
            with self.assertRaisesRegex(TypeError, "JSON-serializable"):
                run_experiment(episodes=1, steps=4, challenge_factory=RadiationDoseField,
                    challenge_config={"bad": object()}, log_path=Path(tmp) / "bad-config.jsonl")

    def test_invalid_direct_factory_reports_protocol_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            def bad_factory(rng, intensity, volatility, steps, **config):
                return object()
            with self.assertRaisesRegex(TypeError, "invalid challenge; missing callable"):
                run_experiment(episodes=1, steps=3, challenge_factory=bad_factory,
                               log_path=Path(tmp) / "bad.jsonl")

            class WrongObservation:
                def observe(self):
                    return {"signal": 1.0}
                def advance(self):
                    return None
                def state_for_evaluator(self):
                    return DynamicField(random.Random(1), 1.0, 0.1, 3).state_for_evaluator()

            with self.assertRaisesRegex(TypeError, "must return Observation"):
                run_experiment(episodes=1, steps=3,
                    challenge_factory=lambda rng, intensity, volatility, steps, **cfg: WrongObservation(),
                    log_path=Path(tmp) / "wrong-observation.jsonl")

            class WrongAdvance:
                def observe(self):
                    from genesis.sandbox.challenge import Observation
                    return Observation(1.0, 0.1, 1.0)
                def advance(self):
                    return "not-none"
                def state_for_evaluator(self):
                    from genesis.sandbox.challenge import ChallengeState
                    return ChallengeState(1.0, 1.0, 0.1)

            with self.assertRaisesRegex(TypeError, r"advance\(\) must return None"):
                run_experiment(episodes=1, steps=3,
                    challenge_factory=lambda rng, intensity, volatility, steps, **cfg: WrongAdvance(),
                    log_path=Path(tmp) / "wrong-advance.jsonl")

    def test_custom_pulse_is_reproducible_and_follows_bounded_pulse_rule(self):
        def collect():
            field = CustomPulseField(random.Random(14), intensity=2.0, volatility=0.1,
                                     steps=12, amplitude=1.5, period=4,
                                     pulse_width=2, phase=0, target_ceiling=3.0)
            states = []
            for _ in range(8):
                states.append(field.state_for_evaluator().target)
                field.advance()
            return states
        targets = collect()
        self.assertEqual(targets, collect())
        self.assertEqual(targets, [3.0, 3.0, 2.0, 2.0, 3.0, 3.0, 2.0, 2.0])

    def test_api_traffic_burst_challenge_has_valid_protocol_and_burst_targets(self):
        definition = load_challenge_script(
            Path(__file__).resolve().parents[1] / "examples" / "api_traffic_burst.py"
        )
        challenge = definition.challenge_class(
            random.Random(44), 2.0, 0.2, 24, **definition.config
        )
        normal = challenge.state_for_evaluator().target
        target_sequence = []
        for _ in range(12):
            challenge.advance()
            burst = challenge.state_for_evaluator()
            self.assertFalse(hasattr(challenge.observe(), "target"))
            target_sequence.append(burst.target)
        self.assertGreater(max(target_sequence), normal)
        self.assertIn(normal, target_sequence)
        self.assertEqual(definition.name, "api_traffic_burst")

    def test_fire_spread_challenge_has_valid_protocol_and_real_world_factors(self):
        definition = load_challenge_script(
            Path(__file__).resolve().parents[1] / "examples" / "fire_spread_field.py"
        )
        challenge = definition.challenge_class(
            random.Random(45), 2.0, 0.2, 24, **definition.config
        )
        initial = challenge.state_for_evaluator().target
        challenge.wind_kph = 80.0
        challenge.humidity = 0.10
        challenge.slope_index = 0.80
        high_pressure = challenge._calculate_spread_index()
        self.assertGreater(high_pressure, initial)

        challenge.wind_kph = 0.0
        challenge.humidity = 0.90
        challenge.slope_index = -0.30
        low_pressure = challenge._calculate_spread_index()
        self.assertLess(low_pressure, high_pressure)
        self.assertFalse(hasattr(challenge.observe(), "target"))
        self.assertEqual(definition.name, "fire_spread")

    def test_checkable_challenge_registration_persists_name_path_and_hash(self):
        source = Path(__file__).resolve().parents[1] / "examples" / "fire_spread_field.py"
        definition = load_challenge_script(source)
        with tempfile.TemporaryDirectory() as tmp:
            registry = Path(tmp) / "registered-challenges.json"
            register_challenge(definition, registry)
            self.assertEqual(registered_challenge_names(registry), ["fire_spread"])
            loaded = load_registered_challenge("fire_spread", registry)
            self.assertEqual(loaded.path, definition.path)
            self.assertEqual(loaded.sha256, definition.sha256)

    def test_custom_pulse_rejects_invalid_parameters(self):
        rng = random.Random(1)
        base = {"intensity": 2.0, "volatility": 0.1, "steps": 10}
        invalid = [
            {"amplitude": 0.0}, {"amplitude": 5.1}, {"period": 1},
            {"period": 11}, {"pulse_width": 0}, {"pulse_width": 6},
            {"phase": -1}, {"phase": 6}, {"target_ceiling": 2.0},
            {"intensity": 0.0}, {"volatility": 0.0}, {"steps": 1},
        ]
        for override in invalid:
            params = {**base, "amplitude": 1.0, "period": 6, "pulse_width": 2,
                      "phase": 0, "target_ceiling": 10.0}
            params.update(override)
            with self.assertRaises(ValueError):
                CustomPulseField(rng, **params)

    def test_custom_pulse_integration_pairs_observations_and_keeps_evaluator_state_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = compare_memory(episodes=3, steps=8, seed=22,
                log_dir=Path(tmp), max_memory_distance=100.0, context_window=3,
                memory_strategy="blend_nearest", memory_weight=0.25,
                challenge_family="custom_pulse")
            mem_rows = [json.loads(line) for line in
                        (Path(tmp) / "comparison-with-memory.jsonl").read_text().splitlines()]
            base_rows = [json.loads(line) for line in
                         (Path(tmp) / "comparison-without-memory.jsonl").read_text().splitlines()]
            self.assertEqual([row["challenge"] for row in mem_rows], [row["challenge"] for row in base_rows])
            self.assertEqual([row["observation"] for row in mem_rows], [row["observation"] for row in base_rows])
            self.assertTrue(all(row["challenge"]["challenge_family"] == "custom_pulse" for row in mem_rows))
            self.assertNotIn("target", mem_rows[0])
            self.assertNotIn("reward", mem_rows[0]["observation"])
            self.assertEqual(result["challenge_family"], "custom_pulse")

    def test_target_and_reward_are_not_in_organism_observation_for_all_families(self):
        for maker in [DynamicField, PeriodicField, RegimeShiftField, NoiseShiftField, CustomPulseField]:
            field = maker(random.Random(21), 2.0, 0.2, 6)
            observation = field.observe()
            self.assertFalse(hasattr(observation, "target"))
            self.assertFalse(hasattr(observation, "reward"))
            self.assertFalse(hasattr(observation, "distance"))
            reward, _ = evaluate(Genesis(), field.state_for_evaluator())
            self.assertIsInstance(reward, float)
            self.assertFalse(hasattr(observation, "reward"))

    def test_family_pairing_has_identical_observations_and_targets_stay_external(self):
        with tempfile.TemporaryDirectory() as tmp:
            for family in ["periodic", "regime_shift", "noise_shift"]:
                run = compare_memory(episodes=2, steps=8, seed=31, log_dir=Path(tmp) / family,
                                     max_memory_distance=100.0, context_window=3,
                                     memory_strategy="blend_nearest", memory_weight=0.25,
                                     challenge_family=family)
                root = Path(tmp) / family
                memory_rows = [json.loads(line) for line in (root / "comparison-with-memory.jsonl").read_text().splitlines()]
                baseline_rows = [json.loads(line) for line in (root / "comparison-without-memory.jsonl").read_text().splitlines()]
                self.assertEqual([row["challenge"] for row in memory_rows], [row["challenge"] for row in baseline_rows])
                self.assertEqual([row["observation"] for row in memory_rows], [row["observation"] for row in baseline_rows])
                self.assertNotIn("target", memory_rows[0])
                self.assertNotIn("target", memory_rows[0]["observation"])
                self.assertEqual(run["seed"], 31)

    def test_memory_policy_study_covers_policies_and_records_trajectory_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_memory_policy_study(episodes=3, steps=8, seeds=[2, 5],
                output_dir=Path(tmp) / "policy-study", families=["periodic"],
                thresholds=[0.2, 0.4], context_window=3, memory_weights=[0.0, 0.25, 0.5, 1.0])
            self.assertEqual(len(result["policy_summaries"]), 14)
            self.assertTrue(all(row["seed_count"] == 2 for row in result["policy_summaries"]))
            self.assertTrue(all("mean_trajectory_changed_episodes_per_seed" in row
                                for row in result["policy_summaries"]))
            for summary in result["policy_summaries"]:
                seed_rows = summary.get("per_seed", summary.get("baseline_per_seed"))
                self.assertEqual(len(seed_rows), 2)
                self.assertEqual(len({row["seed"] for row in seed_rows}), 2)
                if summary["policy"] == "no_memory":
                    self.assertTrue(all("mean_reward" in row and "mean_reward_delta" not in row
                                        for row in seed_rows))
                else:
                    self.assertTrue(all(row["memory_weight"] == summary["memory_weight"]
                                        for row in seed_rows))
                    for seed_row in seed_rows:
                        self.assertLessEqual(seed_row["retrieved_episodes"], 3)
                        self.assertLessEqual(seed_row["trajectory_changed_episodes"], seed_row["retrieved_episodes"])
            blend_summaries = [row for row in result["policy_summaries"] if row["policy"] == "blend_nearest"]
            for threshold in [0.2, 0.4]:
                weight_deltas = {row["memory_weight"]: row["mean_reward_delta"]
                                 for row in blend_summaries if row["threshold"] == threshold}
                self.assertEqual(len(weight_deltas), 4)
                self.assertEqual(weight_deltas[0.0], 0.0)
                self.assertEqual(len(set(weight_deltas.values())), 4)
            with self.assertRaises(FileExistsError):
                run_memory_policy_study(episodes=1, steps=2, seeds=[1],
                    output_dir=Path(tmp) / "policy-study", families=["periodic"],
                    thresholds=[0.2], context_window=1, memory_weights=[0.0, 0.25, 0.5, 1.0])

    def test_volatility_profiles_are_explicit_and_seeded(self):
        values = []
        for profile in ["low", "medium", "high"]:
            field = DynamicField(random.Random(5), 2.0,
                                 random.Random(5).uniform(*DynamicField.VOLATILITY_PROFILES[profile]),
                                 4, volatility_profile=profile)
            values.append(field.volatility)
        self.assertLess(values[0], values[1])
        self.assertLess(values[1], values[2])
        with self.assertRaises(ValueError):
            DynamicField(random.Random(1), 1.0, 0.2, 3, volatility_profile="unknown")

    def test_probe_window_must_fit_episode_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_experiment(episodes=1, steps=3, context_window=4,
                               memory_path=Path(tmp) / "memory.json",
                               log_path=Path(tmp) / "run.jsonl")

    def test_signal_target_statistics_known_values_and_constant_guard(self):
        pairs = [{"signal": 1.0, "target": 2.0},
                 {"signal": 2.0, "target": 4.0},
                 {"signal": 3.0, "target": 6.0}]
        stats = summarize_signal_target(pairs)
        self.assertAlmostEqual(stats["pearson"], 1.0)
        self.assertAlmostEqual(stats["spearman"], 1.0)
        self.assertAlmostEqual(stats["mae"], 2.0)
        self.assertIsNone(summarize_signal_target([
            {"signal": 1.0, "target": 2.0}, {"signal": 1.0, "target": 3.0}
        ])["pearson"])

    def test_target_analysis_is_external_and_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = analyze_signal_target(episodes=2, steps=4, seeds=[7, 9],
                                          context_window=2, output_dir=Path(tmp) / "a")
            second = analyze_signal_target(episodes=2, steps=4, seeds=[7, 9],
                                           context_window=2, output_dir=Path(tmp) / "b")
            self.assertEqual(first["aggregate"], second["aggregate"])
            for seed in [7, 9]:
                analysis_rows = [json.loads(line) for line in
                                 (Path(tmp) / "a" / f"signal-target-seed-{seed}.jsonl").read_text().splitlines()]
                organism_rows = [json.loads(line) for line in
                                 (Path(tmp) / "a" / f"signal-target-organism-seed-{seed}.jsonl").read_text().splitlines()]
                self.assertEqual(len(analysis_rows), 8)
                self.assertIn("target", analysis_rows[0])
                self.assertNotIn("target", organism_rows[0])
                self.assertNotIn("target", str(organism_rows[0]["memory_context"]))

    def test_controlled_study_pairs_variants_and_saves_machine_readable_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "study"
            result = run_controlled_study(episodes=2, steps=4, seeds=[4, 6],
                output_dir=root, context_windows=[1, 3], profiles=["low", "high"],
                threshold=0.2, memory_weight=0.25, analysis_window=2)
            self.assertEqual(len(result["probe_window_comparison"]), 2)
            self.assertEqual(len(result["challenge_family_comparison"]), 4)
            self.assertTrue((root / "config.json").exists())
            self.assertTrue((root / "summary.json").exists())
            for window in [1, 3]:
                for seed in [4, 6]:
                    run_dir = root / "probe-windows" / "dynamic" / f"window-{window}" / f"seed-{seed}"
                    a = [json.loads(line) for line in (run_dir / "comparison-with-memory.jsonl").read_text().splitlines()]
                    b = [json.loads(line) for line in (run_dir / "comparison-without-memory.jsonl").read_text().splitlines()]
                    self.assertEqual([row["observation"] for row in a], [row["observation"] for row in b])
                    self.assertEqual([row["challenge"] for row in a], [row["challenge"] for row in b])
            for seed in [4, 6]:
                run_dir = root / "challenge-families" / "dynamic" / f"seed-{seed}"
                a = [json.loads(line) for line in (run_dir / "comparison-with-memory.jsonl").read_text().splitlines()]
                b = [json.loads(line) for line in (run_dir / "comparison-without-memory.jsonl").read_text().splitlines()]
                self.assertTrue(all(row["challenge"]["volatility_profile"] == "medium" for row in a))
                self.assertEqual([row["observation"] for row in a], [row["observation"] for row in b])

    def test_observation_has_no_target_or_reward(self):
        field = DynamicField(random.Random(3), 2.0, 0.2, 2)
        obs = field.observe()
        self.assertFalse(hasattr(obs, "target"))
        self.assertFalse(hasattr(obs, "reward"))
        self.assertFalse(hasattr(obs, "distance"))

    def test_paired_comparison_uses_same_seed_and_writes_both_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = compare_memory(episodes=3, steps=4, seed=12, log_dir=tmp)
            second = compare_memory(episodes=3, steps=4, seed=12, log_dir=tmp)
            self.assertEqual(first, second)
            self.assertEqual(len(first["paired_results"]), 3)
            self.assertEqual(first["episodes_memory_won"] + first["episodes_tied"] + first["episodes_memory_lost"], 3)
            self.assertEqual(first["episodes_memory_retrieved"], sum(item["memory_retrieved"] for item in first["paired_results"]))
            for name in first["logs"]:
                rows = [json.loads(line) for line in (Path(tmp) / name).read_text().splitlines()]
                self.assertEqual(len(rows), 12)
            memory_rows = [json.loads(line) for line in (Path(tmp) / "comparison-with-memory.jsonl").read_text().splitlines()]
            baseline_rows = [json.loads(line) for line in (Path(tmp) / "comparison-without-memory.jsonl").read_text().splitlines()]
            self.assertEqual([row["challenge"] for row in memory_rows], [row["challenge"] for row in baseline_rows])
            self.assertEqual([row["observation"] for row in memory_rows], [row["observation"] for row in baseline_rows])
            first_episode_rows = [row for row in memory_rows if row["episode"] == 0]
            self.assertTrue(all(not row["memory_used"] for row in first_episode_rows))
            self.assertEqual(first["episodes_memory_retrieved"], sum(item["memory_retrieved"] for item in first["paired_results"]))

    def test_sweep_runs_each_seed_threshold_pair_and_separates_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = sweep_memory(episodes=2, steps=3, seeds=[3, 8],
                                  thresholds=[0.0, 0.2], strategies=["nearest"], log_dir=tmp)
            self.assertEqual(len(result["runs"]), 4)
            self.assertEqual(len(result["threshold_summaries"]), 2)
            self.assertEqual(len({run["seed"] for run in result["runs"]}), 2)
            self.assertEqual(len(list(Path(tmp).rglob("comparison-with-memory.jsonl"))), 4)
            self.assertIn("population_stddev_seed_mean_reward_delta", result["threshold_summaries"][0])
            self.assertIn("mean_retrieved_episodes_per_seed", result["threshold_summaries"][0])

    def test_run_is_reproducible_and_writes_structured_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = run_experiment(episodes=3, steps=4, seed=12,
                                   memory_path=Path(tmp) / "m1.json", log_path=Path(tmp) / "l1.jsonl")
            second = run_experiment(episodes=3, steps=4, seed=12,
                                    memory_path=Path(tmp) / "m2.json", log_path=Path(tmp) / "l2.jsonl")
            self.assertEqual(first, second)
            rows = [json.loads(line) for line in (Path(tmp) / "l1.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 12)
            self.assertIn("distance", rows[0])
            memory = json.loads((Path(tmp) / "m1.json").read_text())
            self.assertEqual(len(memory), 3)

    def test_radiation_dose_exposes_pulse_phase_features_and_feedback(self):
        challenge = RadiationDoseField(random.Random(3), 2.0, 0.2, 12)
        observation = challenge.observe()
        self.assertEqual(len(observation.features), 5)
        self.assertIsNone(observation.feedback)
        challenge.advance()
        follow_up = challenge.observe()
        self.assertEqual(len(follow_up.features), 5)
        self.assertIsNotNone(follow_up.feedback)

    def test_feature_basis_rejects_more_than_six_features(self):
        with self.assertRaises(ValueError):
            Genesis._feature_basis(tuple([0.1] * 7))
        self.assertEqual(len(Genesis._feature_basis(tuple([0.1] * 6))), 64)

    def test_continuous_loop_grows_and_reuses_shared_experience_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            shared = Path(tmp) / "experience.json"
            common = dict(challenge_name="dynamic", target_reward=0.05,
                          minimum_window_improvement=0.0, window_size=6,
                          target_windows=1, live_log=False)
            first = run_until_adapted(seed=41, output_dir=Path(tmp) / "one",
                                      experience_memory_path=shared, **common)
            self.assertEqual(first["status"], "target_reached")
            self.assertFalse(first["experience_memory"]["used"])
            self.assertEqual(len(json.loads(shared.read_text())), 1)

            second = run_until_adapted(seed=41, output_dir=Path(tmp) / "two",
                                       experience_memory_path=shared, **common)
            self.assertEqual(second["status"], "target_reached")
            self.assertTrue(second["experience_memory"]["used"])
            self.assertEqual(second["experience_memory"]["records"], 2)
            self.assertEqual(len(json.loads(shared.read_text())), 2)


class PlaceTests(unittest.TestCase):
    TINY_REGIONS = [
        {"name": "lowland", "center": [0.0, 0.0, 0.0], "radius": 1.0,
         "family": "dynamic", "initial_intensity": 2.0,
         "initial_volatility": 0.1, "config": {}},
        {"name": "highland", "center": [5.0, 0.0, 0.0], "radius": 1.0,
         "family": "custom_pulse", "initial_intensity": 1.5,
         "initial_volatility": 0.1,
         "config": {"period": 6, "pulse_width": 2, "amplitude": 0.8}},
    ]

    def make_definition(self, tmp, **config_overrides):
        from genesis.place_loader import PlaceDefinition
        from genesis.sandbox.place import CompositePlace
        config = {"steps": 100000, "dwell_steps": 8, "regions": self.TINY_REGIONS}
        config.update(config_overrides)
        return PlaceDefinition("tiny_place", CompositePlace, config,
                               Path(tmp) / "tiny_place.py", "inline-hash")

    def test_composite_place_protocol_and_region_tour(self):
        from genesis.sandbox.place import CompositePlace
        place = CompositePlace(random.Random(3), dwell_steps=6,
                               regions=self.TINY_REGIONS)
        self.assertEqual(place.region_ids(), ["lowland", "highland"])
        first = place.observe()
        self.assertEqual(len(first.features), 6)
        self.assertIsNone(first.feedback)
        self.assertEqual(len(place.position()), 3)
        self.assertIn(place.region_id(), place.region_ids())
        place.advance()
        second = place.observe()
        self.assertIsNotNone(second.feedback)
        self.assertLess(second.signal, 1e9)
        self.assertEqual(place.advance(), None)
        self.assertFalse(hasattr(first, "target"))

    def test_composite_place_state_round_trip(self):
        from genesis.sandbox.place import CompositePlace
        place = CompositePlace(random.Random(3), dwell_steps=6,
                               regions=self.TINY_REGIONS)
        for _ in range(13):
            place.observe()
            place.advance()
        state = place.export_state()
        restored = CompositePlace(random.Random(3), dwell_steps=6,
                                  regions=self.TINY_REGIONS)
        restored.load_state(state)
        self.assertEqual(restored.position(), place.position())
        self.assertEqual(restored.region_id(), place.region_id())

    def test_place_loader_validates_and_registers_example_script(self):
        from genesis.place_loader import (describe_place, load_place_script,
                                          load_registered_place, register_place)
        script = Path(__file__).resolve().parents[1] / "examples" / "crossing_place.py"
        definition = load_place_script(script)
        self.assertEqual(definition.name, "crossing_place")
        self.assertEqual(len(definition.config["regions"]), 3)
        with tempfile.TemporaryDirectory() as tmp:
            registry = Path(tmp) / "places.json"
            register_place(definition, registry)
            loaded = load_registered_place("crossing_place", registry)
            self.assertEqual(loaded.sha256, definition.sha256)
            self.assertIn("position() returns a finite (x, y, z) tuple",
                          describe_place(loaded)["checks"])
            tampered = Path(tmp) / "crossing_place_copy.py"
            tampered.write_text(script.read_text() + "\n# tampered\n")
            registered_copy = load_place_script(tampered)
            register_place(registered_copy, registry)
            with open(tampered, "a", encoding="utf-8") as handle:
                handle.write("\n# changed after registration\n")
            with self.assertRaises(ValueError):
                load_registered_place("crossing_place", registry)

    def test_place_runner_all_regions_must_pass(self):
        from genesis.place_runner import run_place_until_adapted
        with tempfile.TemporaryDirectory() as tmp:
            result = run_place_until_adapted(
                seed=5, place_definition=self.make_definition(tmp),
                target_reward=0.2, minimum_window_improvement=0.0,
                window_size=4, target_windows=1, max_steps=400, live_log=False,
                output_dir=Path(tmp) / "run",
                model_memory_path=Path(tmp) / "models.json")
        self.assertEqual(result["status"], "target_reached")
        self.assertEqual(sorted(result["regions_passed"]), ["highland", "lowland"])
        self.assertTrue(all(streak >= 1 for streak in result["region_streaks"].values()))

    def test_place_runner_unreachable_region_blocks_success(self):
        from genesis.place_runner import run_place_until_adapted
        with tempfile.TemporaryDirectory() as tmp:
            result = run_place_until_adapted(
                seed=5, place_definition=self.make_definition(tmp),
                target_reward=0.999999, minimum_window_improvement=0.0,
                window_size=4, target_windows=1, max_steps=60, live_log=False,
                output_dir=Path(tmp) / "run",
                model_memory_path=Path(tmp) / "models.json")
        self.assertEqual(result["status"], "max_steps_reached")
        self.assertEqual(result["regions_passed"], [])

    def test_place_runner_resume_continues_from_checkpoint(self):
        from genesis.place_runner import run_place_until_adapted
        with tempfile.TemporaryDirectory() as tmp:
            definition = self.make_definition(tmp)
            first = run_place_until_adapted(
                seed=5, place_definition=definition,
                target_reward=0.2, minimum_window_improvement=0.0,
                window_size=4, target_windows=1, max_steps=10, live_log=False,
                output_dir=Path(tmp) / "run",
                model_memory_path=Path(tmp) / "models.json")
            self.assertEqual(first["status"], "max_steps_reached")
            second = run_place_until_adapted(
                seed=5, place_definition=definition,
                target_reward=0.2, minimum_window_improvement=0.0,
                window_size=4, target_windows=1, max_steps=400, live_log=False,
                output_dir=Path(tmp) / "run",
                model_memory_path=Path(tmp) / "models.json", resume=True)
            self.assertEqual(second["status"], "target_reached")
            self.assertGreater(second["steps_completed"], 10)
            self.assertLessEqual(second["steps_completed"], 400)
            with self.assertRaises(FileNotFoundError):
                run_place_until_adapted(
                    seed=5, place_definition=definition,
                    output_dir=Path(tmp) / "missing", resume=True, live_log=False)

    def test_place_runner_persists_model_for_next_run(self):
        from genesis.place_runner import run_place_until_adapted
        with tempfile.TemporaryDirectory() as tmp:
            definition = self.make_definition(tmp)
            common = dict(seed=5, place_definition=definition,
                          target_reward=0.2, minimum_window_improvement=0.0,
                          window_size=4, target_windows=1, max_steps=400,
                          live_log=False, model_memory_path=Path(tmp) / "models.json")
            first = run_place_until_adapted(output_dir=Path(tmp) / "one", **common)
            second = run_place_until_adapted(output_dir=Path(tmp) / "two", **common)
        self.assertEqual(first["status"], "target_reached")
        self.assertEqual(second["status"], "target_reached")
        self.assertTrue(second["adaptive_model_memory_loaded"])


    def test_impulse_pushes_then_drags_the_organism_home(self):
        from genesis.sandbox.place import CompositePlace
        place = CompositePlace(random.Random(3), dwell_steps=6,
                               regions=self.TINY_REGIONS,
                               impulse={"step": 10, "distance": 5.0,
                                        "direction": [1.0, 0.0, 0.0],
                                        "return_steps": 8})
        before = place.position()
        for _ in range(10):
            place.observe()
            place.advance()
        at_impact = place.position()
        event = place.impulse_event()
        self.assertIsNotNone(event)
        self.assertFalse(event["wall_hit"])
        self.assertAlmostEqual(event["distance_traveled"], 5.0, places=6)
        self.assertAlmostEqual(math.dist(at_impact, event["to"]), 0.0, places=6)
        for _ in range(10):
            place.observe()
            place.advance()
        self.assertAlmostEqual(place.position()[0], before[0], places=6)

    def test_impulse_wall_stops_the_push_at_the_rim(self):
        from genesis.sandbox.place import CompositePlace
        place = CompositePlace(random.Random(3), dwell_steps=6,
                               regions=self.TINY_REGIONS,
                               impulse={"step": 10, "distance": 100.0,
                                        "direction": [1.0, 0.0, 0.0],
                                        "return_steps": 8,
                                        "wall_radius": 4.0})
        for _ in range(10):
            place.observe()
            place.advance()
        event = place.impulse_event()
        self.assertTrue(event["wall_hit"])
        self.assertLess(event["distance_traveled"], 100.0)
        self.assertLessEqual(math.dist(place.position(), (0.0, 0.0, 0.0)), 4.0 + 1e-9)

    def test_impulse_random_direction_is_deterministic_per_seed(self):
        from genesis.sandbox.place import CompositePlace

        def run():
            place = CompositePlace(random.Random(77), dwell_steps=6,
                                   regions=self.TINY_REGIONS,
                                   impulse={"step": 5, "distance": 3.0,
                                            "direction": "random",
                                            "return_steps": 4})
            for _ in range(6):
                place.observe()
                place.advance()
            return place.impulse_event()

        self.assertEqual(run(), run())

    def test_impulse_state_survives_round_trip(self):
        from genesis.sandbox.place import CompositePlace
        place = CompositePlace(random.Random(3), dwell_steps=6,
                               regions=self.TINY_REGIONS,
                               impulse={"step": 10, "distance": 5.0,
                                        "direction": [1.0, 0.0, 0.0],
                                        "return_steps": 8})
        for _ in range(12):
            place.observe()
            place.advance()
        state = place.export_state()
        restored = CompositePlace(random.Random(3), dwell_steps=6,
                                  regions=self.TINY_REGIONS,
                                  impulse={"step": 10, "distance": 5.0,
                                           "direction": [1.0, 0.0, 0.0],
                                           "return_steps": 8})
        restored.load_state(state)
        self.assertEqual(restored.position(), place.position())
        self.assertEqual(restored.impulse_event(), place.impulse_event())

    def test_place_runner_reports_impact_and_recovery(self):
        from genesis.place_runner import run_place_until_adapted
        with tempfile.TemporaryDirectory() as tmp:
            definition = self.make_definition(
                tmp, impulse={"step": 40, "distance": 2.0,
                              "direction": [0.0, 1.0, 0.0], "return_steps": 6})
            result = run_place_until_adapted(
                seed=5, place_definition=definition,
                target_reward=0.999999, minimum_window_improvement=0.0,
                window_size=4, target_windows=1, max_steps=120, live_log=False,
                output_dir=Path(tmp) / "run",
                model_memory_path=Path(tmp) / "models.json")
        self.assertEqual(result["status"], "max_steps_reached")
        impulse = result["impulse"]
        self.assertIsNotNone(impulse)
        self.assertEqual(impulse["step"], 40)
        self.assertFalse(impulse["wall_hit"])
        self.assertIsInstance(impulse["recovery_delay_steps"], int)

    def test_flood_damps_and_delays_observations_through_the_medium(self):
        from genesis.sandbox.place import CompositePlace
        flood_config = {"step": 6, "damping": 0.5, "lag": 2,
                        "volatility_scale": 0.5}
        flooded = CompositePlace(random.Random(3), dwell_steps=6,
                                 regions=self.TINY_REGIONS, flood=flood_config)
        plain = CompositePlace(random.Random(3), dwell_steps=6,
                               regions=self.TINY_REGIONS)
        plain_observations = []
        flooded_observations = []
        for _ in range(14):
            plain_observations.append(plain.observe())
            flooded_observations.append(flooded.observe())
            plain.advance()
            flooded.advance()
        for step in range(6):
            self.assertEqual(flooded_observations[step].signal,
                             plain_observations[step].signal)
        event = flooded.flood_event()
        self.assertIsNotNone(event)
        self.assertEqual(event["step"], 6)
        self.assertEqual(event["damping"], 0.5)
        self.assertEqual(event["lag"], 2)
        self.assertEqual(event["volatility_scale"], 0.5)
        for step in range(8, 14):
            self.assertAlmostEqual(
                flooded_observations[step].signal,
                0.5 * plain_observations[step - 2].signal, places=9)
            self.assertAlmostEqual(
                flooded_observations[step].intensity,
                0.5 * plain_observations[step].intensity, places=9)
            self.assertAlmostEqual(
                flooded_observations[step].volatility,
                0.5 * plain_observations[step].volatility, places=9)

    def test_flood_configuration_is_validated(self):
        from genesis.sandbox.place import CompositePlace
        bad_configs = [
            {"step": 0, "damping": 0.5},
            {"step": "x", "damping": 0.5},
            {"step": 5, "damping": 0.0},
            {"step": 5, "damping": 1.5},
            {"step": 5, "damping": "x"},
            {"step": 5, "damping": 0.5, "lag": -1},
            {"step": 5, "damping": 0.5, "lag": 0.5},
            {"step": 5, "damping": 0.5, "volatility_scale": 0.0},
            {"step": 5, "damping": 0.5, "volatility_scale": -1.0},
        ]
        for flood in bad_configs:
            with self.assertRaises(ValueError, msg=flood):
                CompositePlace(random.Random(3), dwell_steps=6,
                               regions=self.TINY_REGIONS, flood=flood)
        with self.assertRaises(ValueError):
            CompositePlace(random.Random(3), dwell_steps=6,
                           regions=self.TINY_REGIONS, flood="wet")

    def test_flood_state_survives_round_trip(self):
        from genesis.sandbox.place import CompositePlace
        flood_config = {"step": 6, "damping": 0.5, "lag": 2,
                        "volatility_scale": 0.5}
        rng = random.Random(3)
        place = CompositePlace(rng, dwell_steps=6,
                               regions=self.TINY_REGIONS, flood=flood_config)
        for _ in range(12):
            place.observe()
            place.advance()
        state = place.export_state()
        # The runner checkpoint carries the rng state separately from
        # export_state, so a faithful resume restores both.
        restored_rng = random.Random(3)
        restored_rng.setstate(rng.getstate())
        restored = CompositePlace(restored_rng, dwell_steps=6,
                                  regions=self.TINY_REGIONS, flood=flood_config)
        restored.load_state(state)
        self.assertEqual(restored.flood_event(), place.flood_event())
        for _ in range(4):
            live = place.observe()
            restored_observation = restored.observe()
            self.assertEqual(restored_observation.signal, live.signal)
            self.assertEqual(restored_observation.intensity, live.intensity)
            self.assertEqual(restored_observation.volatility, live.volatility)
            self.assertEqual(restored_observation.features, live.features)
            place.advance()
            restored.advance()

    def test_place_runner_reports_flood_and_model_shift(self):
        from genesis.place_runner import run_place_until_adapted
        with tempfile.TemporaryDirectory() as tmp:
            definition = self.make_definition(
                tmp, flood={"step": 40, "damping": 0.5, "lag": 2,
                            "volatility_scale": 0.5})
            result = run_place_until_adapted(
                seed=5, place_definition=definition,
                target_reward=0.999999, minimum_window_improvement=0.0,
                window_size=4, target_windows=1, max_steps=120, live_log=False,
                output_dir=Path(tmp) / "run",
                model_memory_path=Path(tmp) / "models.json")
        self.assertEqual(result["status"], "max_steps_reached")
        flood = result["flood"]
        self.assertIsNotNone(flood)
        self.assertEqual(flood["step"], 40)
        self.assertEqual(flood["damping"], 0.5)
        self.assertIsNotNone(flood["worst_reward"])
        self.assertLess(flood["worst_reward"], 1.0)
        self.assertGreater(flood["model_weight_shift"], 0.0)
        self.assertGreaterEqual(flood["model_updates_since_event"], 0)
        self.assertIsInstance(flood["recovery_delay_steps"], (int, type(None)))


class StormFamilyTests(unittest.TestCase):
    STORM_CLASSES = [TurbulenceField, SquallField, LightningField,
                     EscalatingStormField, ChaoticField]

    def test_storm_families_follow_contract_and_hide_target(self):
        for maker in self.STORM_CLASSES:
            field = maker(random.Random(11), 2.0, 0.2, 40)
            for _ in range(40):
                observation = field.observe()
                self.assertIsInstance(observation, Observation)
                self.assertFalse(hasattr(observation, "target"))
                for value in (observation.intensity, observation.volatility,
                              observation.signal):
                    self.assertTrue(math.isfinite(value))
                self.assertEqual(field.advance(), None)
            self.assertTrue(math.isfinite(field.state_for_evaluator().target))

    def test_storm_families_are_reproducible_per_seed(self):
        for maker in self.STORM_CLASSES:
            def trace():
                field = maker(random.Random(23), 2.0, 0.2, 30)
                return [round(field.observe().signal, 9) for _ in range(30)]
            self.assertEqual(trace(), trace())

    def test_lightning_stays_calm_between_rare_strikes(self):
        field = LightningField(random.Random(4), 2.0, 0.05, 400)
        targets = []
        for _ in range(400):
            targets.append(field.state_for_evaluator().target)
            field.observe()
            field.advance()
        strikes = [t for t in targets if t > 2.5]
        self.assertGreater(len(strikes), 0)
        self.assertLess(len(strikes) / len(targets), 0.15)
        calm = [t for t in targets if t <= 2.5]
        self.assertTrue(all(abs(t - 2.0) < 0.5 for t in calm))

    def test_chaotic_target_stays_bounded_in_chaotic_regime(self):
        field = ChaoticField(random.Random(6), 2.0, 0.1, 500)
        for _ in range(500):
            field.observe()
            field.advance()
            target = field.state_for_evaluator().target
            self.assertGreaterEqual(target, 0.0)
            self.assertLessEqual(target, 2.0 * 1.5 + 0.01)

    def test_escalating_storm_noise_grows_over_time(self):
        field = EscalatingStormField(random.Random(8), 2.0, 0.2, 100,
                                     final_noise_multiplier=4.0)
        early = [abs(field.observe().signal - field.state_for_evaluator().target)
                 for _ in range(10)]
        for _ in range(80):
            field.observe()
            field.advance()
        late = [abs(field.observe().signal - field.state_for_evaluator().target)
                for _ in range(10)]
        self.assertGreater(statistics.fmean(late), statistics.fmean(early))


if __name__ == "__main__":
    unittest.main()
