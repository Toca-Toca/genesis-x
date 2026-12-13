"""Tests for the Challenge-EC lab and optional challenge commands."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ELECTRIC_FENCE_SCRIPT = PROJECT_ROOT / "examples" / "electric_fence.py"
LIGHTNING_SCRIPT = PROJECT_ROOT / "examples" / "lightning_strike.py"
SKY_DROP_SCRIPT = PROJECT_ROOT / "examples" / "sky_drop.py"
LAVA_SCRIPT = PROJECT_ROOT / "examples" / "lava_pool.py"

VALID_COMMAND_SCRIPT = '''
from genesis.sandbox.challenge import DynamicField

CHALLENGE_NAME = "commanded"
CHALLENGE_CONFIG = {}

def _pulse(ctx, times: int = 2, boost: float = 0.5):
    return f"pulsed {times}x by {boost}"

CHALLENGE_COMMANDS = {
    "pulse": {"run": _pulse, "params": {"times": 2, "boost": 0.5},
              "help": "pulse the field"},
}

Challenge = DynamicField
'''


def _write_script(directory: Path, source: str) -> Path:
    path = directory / "script_challenge.py"
    path.write_text(source, encoding="utf-8")
    return path


def make_lab(seed=11, names=("dynamic",), scripts=()):
    from genesis.ec_lab import build_lab
    return build_lab(seed=seed, challenge_names=list(names),
                     challenge_scripts=list(scripts))


class ChallengeCommandLoaderTests(unittest.TestCase):
    def test_optional_commands_are_loaded_and_validated(self):
        from genesis.challenge_loader import load_challenge_script
        with tempfile.TemporaryDirectory() as tmp:
            definition = load_challenge_script(_write_script(Path(tmp), VALID_COMMAND_SCRIPT))
        self.assertEqual(set(definition.commands), {"pulse"})
        self.assertEqual(definition.commands["pulse"]["params"], {"times": 2, "boost": 0.5})

    def test_command_validation_rejects_bad_specs(self):
        from genesis.challenge_loader import load_challenge_script
        bad_sources = [
            'CHALLENGE_COMMANDS = {"p": {"run": "not callable"}}\n',
            'CHALLENGE_COMMANDS = {"p": {"run": print, "params": {"x": "wide"}}}\n',
            'CHALLENGE_COMMANDS = {"p": {"run": print, "mystery": 1}}\n',
            'CHALLENGE_COMMANDS = "zap"\n',
        ]
        for commands in bad_sources:
            with tempfile.TemporaryDirectory() as tmp:
                source = ('from genesis.sandbox.challenge import DynamicField\n'
                          'CHALLENGE_NAME = "bad"\nCHALLENGE_CONFIG = {}\n'
                          'Challenge = DynamicField\n' + commands)
                with self.assertRaises(ValueError, msg=commands):
                    load_challenge_script(_write_script(Path(tmp), source))


class ECLabTests(unittest.TestCase):
    def test_lab_imports_mixed_challenges_with_separate_organisms(self):
        from genesis.ec_lab import build_lab
        lab = build_lab(seed=11, challenge_names=["dynamic"],
                        challenge_scripts=[str(ELECTRIC_FENCE_SCRIPT)])
        self.assertEqual(lab.names, ["dynamic", "electric_fence"])
        self.assertEqual(lab.active, "dynamic")
        status = lab.execute("status")
        self.assertIn("dynamic", status)
        self.assertIn("electric_fence", status)
        self.assertIn("strike", status)
        self.assertNotIn("electric_fence: strike", status.replace(", ", " "))
        catalogue = lab.execute("commands")
        self.assertIn("electric_fence.zap", catalogue)
        self.assertNotIn("electric_fence.strike", catalogue)

    def test_strike_shocks_then_the_world_releases(self):
        lab = make_lab()
        pre = [float(line.split("mean ")[1].split()[0])
               for line in [lab.execute("step 10")]][0]
        shock = lab.execute("strike 2 5 1.5 3")
        self.assertIn("lowest reward", shock)
        self.assertLess(float(shock.split("lowest reward ")[1].split()[0]), pre)
        after = lab.execute("step 40")
        recovered = float(after.split("mean ")[1].split()[0])
        self.assertGreater(recovered, float(shock.split("lowest reward ")[1].split()[0]))

    def test_challenge_command_uses_its_own_semantics(self):
        lab = make_lab(scripts=(str(ELECTRIC_FENCE_SCRIPT),))
        lab.execute("use electric_fence")
        result = lab.execute("zap 1 0 1.0 3")
        # charge 1.0 decays 20% per step across the 3 hold steps: 1.0*0.8^3
        self.assertIn("wire charge now 0.51", result)
        self.assertIn("lowest reward", result)
        failing = lab.execute("zap abc")
        self.assertIn("error:", failing)

    def test_lightning_bolt_strikes_then_the_sky_self_heals(self):
        lab = make_lab(scripts=(str(LIGHTNING_SCRIPT),))
        lab.execute("use lightning_strike")
        base = float(lab.execute("step 20").split("mean ")[1].split()[0])
        bolt = lab.execute("bolt 3 5 3.0")
        self.assertIn("bolt x3", bolt)
        low = float(bolt.split("lowest reward ")[1].split()[0])
        self.assertLess(low, base)
        after = float(lab.execute("step 30").split("mean ")[1].split()[0])
        self.assertGreater(after, low)  # no lingering charge, unlike the fence
        self.assertIn("error:", lab.execute("bolt abc"))
        catalogue = lab.execute("commands")
        self.assertIn("lightning_strike.bolt", catalogue)
        self.assertNotIn("lightning_strike.strike", catalogue)

    def test_sky_drop_falls_faster_harder_and_reports_the_flight(self):
        lab = make_lab(scripts=(str(SKY_DROP_SCRIPT),))
        lab.execute("use sky_drop")
        base = float(lab.execute("step 20").split("mean ")[1].split()[0])
        hard = lab.execute("fly 100 120")
        self.assertIn("fly 100 m, dropped at 120 km/h", hard)
        self.assertIn("33.33 m/step", hard)  # 120 km/h at 1 s per step
        hard_low = float(hard.split("lowest reward ")[1].split()[0])
        self.assertLess(hard_low, base)
        lab.execute("step 30")
        gentle = lab.execute("fly 100 12")
        self.assertIn("3.33 m/step", gentle)
        gentle_low = float(gentle.split("lowest reward ")[1].split()[0])
        self.assertLess(gentle_low, base)
        after = float(lab.execute("step 40").split("mean ")[1].split()[0])
        self.assertGreater(after, max(hard_low, gentle_low))
        self.assertIn("error:", lab.execute("fly abc"))
        self.assertIn("error:", lab.execute("fly 0 60"))
        catalogue = lab.execute("commands")
        self.assertIn("sky_drop.fly", catalogue)

    def test_lava_pool_dunks_cool_with_volume_and_list_types(self):
        lab = make_lab(scripts=(str(LAVA_SCRIPT),))
        lab.execute("use lava_pool")
        base = float(lab.execute("step 10").split("mean ")[1].split()[0])
        white = lab.execute("dunk 1 1200 1 5")
        self.assertIn("dunk x1 at 1200C in 1 m3", white)
        self.assertIn("pool cooled to 1000C", white)  # 40C per step absorbed
        white_low = float(white.split("lowest reward ")[1].split()[0])
        self.assertLess(white_low, base)
        black = lab.execute("dunk 1 550 1 5")
        black_low = float(black.split("lowest reward ")[1].split()[0])
        self.assertLess(black_low, base)
        lab.execute("step 30")
        # a huge volume barely cools during the same bath
        giant = lab.execute("dunk 1 1200 100 5")
        self.assertIn("pool cooled to 1198C", giant)
        after = float(lab.execute("step 40").split("mean ")[1].split()[0])
        self.assertGreater(after, max(white_low, black_low))
        self.assertIn("error:", lab.execute("dunk 1 0 1 5"))
        self.assertIn("error:", lab.execute("dunk 1 1200 0 5"))
        table = lab.execute("lava")
        for lava_type in ("white", "yellow", "red", "black"):
            self.assertIn(lava_type, table)
        catalogue = lab.execute("commands")
        self.assertIn("lava_pool.dunk", catalogue)
        self.assertIn("lava_pool.lava", catalogue)
        self.assertNotIn("lava_pool.strike", catalogue)

    def test_multi_challenge_routing_and_step_isolation(self):
        lab = make_lab(names=("dynamic", "periodic"))
        self.assertEqual(lab.execute("use periodic"), "active challenge: periodic")
        lab.execute("step 7")
        status = lab.execute("status")
        self.assertIn("dynamic: steps=0", status)
        self.assertIn("periodic: steps=7", status)
        self.assertIn("error:", lab.execute("use nosuch"))
        self.assertIn("error:", lab.execute("teleport 3"))
        self.assertIn("error:", lab.execute("strike 1 2 3 4 5"))

    def test_same_seed_gives_identical_transcripts(self):
        transcript = ["step 5", "strike 2 4 1.0 2", "status"]

        def run():
            lab = make_lab(seed=99)
            return [lab.execute(line) for line in transcript]

        self.assertEqual(run(), run())

    def test_chained_commands_run_in_order_and_stop_on_error(self):
        lab = make_lab(scripts=(str(SKY_DROP_SCRIPT),))
        result = lab.execute("use sky_drop ; fly 100 120 ; step 30")
        self.assertIn("active challenge: sky_drop", result)
        self.assertIn("fly 100 m, dropped at 120 km/h", result)
        self.assertIn("sky_drop: advanced 30 step(s)", result)
        # one command per line stays untouched
        lab.execute("use dynamic")
        # an error stops the chain but earlier commands already ran
        failed = lab.execute("fly 50 60 ; nonsense 1 ; step 5")
        self.assertIn("error:", failed)
        self.assertNotIn("advanced 5", failed)
        status = lab.execute("status")
        self.assertIn("sky_drop: steps=", status)  # fly already happened

    def test_ec_session_loop_records_commands_to_log(self):
        from genesis.ec_lab import run_ec_lab
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "session.jsonl"
            outputs: list[str] = []
            lines = iter(["step 2", "status", "quit"])
            run_ec_lab(seed=5, challenge_names=["dynamic"],
                       log_path=log_path,
                       input_fn=lambda prompt="": next(lines),
                       output_fn=outputs.append)
            self.assertTrue(any("Challenge-EC lab ready" in line for line in outputs))
            records = [json.loads(line) for line in
                       log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([record["command"] for record in records],
                             ["step 2", "status"])
            self.assertIn("result", records[0])


class EcModelMemoryTests(unittest.TestCase):
    SCRIPT_SOURCE = (
        "from genesis.sandbox.challenge import DynamicField\n"
        'CHALLENGE_NAME = "trained"\n'
        "CHALLENGE_CONFIG = {}\n"
        "Challenge = DynamicField\n"
    )
    TRAINED_STATE = {"feature_weights": [0.3, -0.2, 0.9, 0.1, -0.4, 0.2, 0.5, 0.0],
                     "feature_covariance": [[0.5 if r == c else 0.0
                                             for c in range(8)]
                                            for r in range(8)],
                     "feature_updates": 7}

    def _write_trained_memory(self, tmp: Path) -> Path:
        import hashlib
        from genesis.core.memory import AdaptiveModelMemory, adaptive_model_key
        script = tmp / "trainer.py"
        script.write_text(self.SCRIPT_SOURCE, encoding="utf-8")
        digest = hashlib.sha256(self.SCRIPT_SOURCE.encode("utf-8")).hexdigest()
        memory_path = tmp / "memory.json"
        memory = AdaptiveModelMemory(memory_path)
        memory.save(adaptive_model_key("trained", 3, digest), self.TRAINED_STATE)
        return memory_path

    def test_lab_loads_trained_model_read_only(self):
        from genesis.ec_lab import build_lab
        with tempfile.TemporaryDirectory() as tmp:
            memory_path = self._write_trained_memory(Path(tmp))
            before = memory_path.read_bytes()
            lab = build_lab(seed=5, challenge_scripts=[str(Path(tmp) / "trainer.py")],
                            load_model=True, model_memory_path=memory_path)
            state = lab._entries["trained"]["organism"].adaptive_state()
            self.assertEqual(state["feature_weights"],
                             self.TRAINED_STATE["feature_weights"])
            self.assertEqual(state["feature_updates"], 7)
            # exercising the lab never writes the memory back
            lab.execute("step 5")
            lab.execute("strike 2")
            self.assertEqual(memory_path.read_bytes(), before)

    def test_lab_without_the_flag_stays_fresh(self):
        from genesis.ec_lab import build_lab
        with tempfile.TemporaryDirectory() as tmp:
            memory_path = self._write_trained_memory(Path(tmp))
            lab = build_lab(seed=5, challenge_scripts=[str(Path(tmp) / "trainer.py")],
                            load_model=False, model_memory_path=memory_path)
            state = lab._entries["trained"]["organism"].adaptive_state()
            self.assertNotEqual(state["feature_weights"],
                                self.TRAINED_STATE["feature_weights"])

    def test_missing_memory_entry_falls_back_to_fresh(self):
        from genesis.ec_lab import build_lab
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "trainer.py"
            script.write_text(self.SCRIPT_SOURCE, encoding="utf-8")
            memory_path = Path(tmp) / "empty.json"  # never created: no file
            lab = build_lab(seed=5, challenge_scripts=[str(script)],
                            load_model=True, model_memory_path=memory_path)
            self.assertFalse(memory_path.exists())  # read-only: not even created
            state = lab._entries["trained"]["organism"].adaptive_state()
            self.assertEqual(state["feature_updates"], 0)  # no training happened


if __name__ == "__main__":
    unittest.main()
