"""Tests for the Challenge-EC realtime dashboard."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ELECTRIC_FENCE_SCRIPT = PROJECT_ROOT / "examples" / "electric_fence.py"
LIGHTNING_SCRIPT = PROJECT_ROOT / "examples" / "lightning_strike.py"


def make_dashboard(seed=13, names=("dynamic",), scripts=(), tempo=20.0):
    from genesis.ec_dashboard import ECDashboard
    from genesis.ec_lab import build_lab
    lab = build_lab(seed=seed, challenge_names=list(names),
                    challenge_scripts=list(scripts))
    return ECDashboard(lab, seed=seed, tempo=tempo)


class HeartbeatTests(unittest.TestCase):
    def test_heartbeat_draws_braille_rows_and_tracks_the_signal(self):
        from genesis.ec_dashboard import heartbeat
        flat = heartbeat([0.9] * 40)
        self.assertEqual(len(flat), 3)
        self.assertTrue(all(len(line) == 78 for line in flat))
        filled = [row for row in flat if row.strip(BLANK := chr(0x2800))]
        self.assertEqual(len(filled), 1)  # a flat trace is one thin line
        varied = heartbeat([0.1, 0.9, 0.2, 0.8] * 20)
        self.assertTrue(all(chr(0x2800) <= c <= chr(0x28FF) for line in varied
                            for c in line))
        self.assertNotEqual(varied, flat)
        self.assertEqual(heartbeat([]), [chr(0x2800) * 78] * 3)

    def test_impact_detector_flags_sudden_drops_only(self):
        from genesis.ec_dashboard import detect_impacts
        records = [{"step": 1, "reward": 0.98, "spiked": False},
                   {"step": 2, "reward": 0.40, "spiked": True},
                   {"step": 3, "reward": 0.41, "spiked": True},
                   {"step": 4, "reward": 0.97, "spiked": False}]
        impacts = detect_impacts(records, previous=0.98)
        self.assertEqual(len(impacts), 1)
        self.assertIn("0.980 -> 0.400", impacts[0])
        self.assertIn("shock active", impacts[0])


class KeyHandlingTests(unittest.TestCase):
    def test_arrow_sequences_recall_history_without_leaking_symbols(self):
        from genesis.ec_dashboard import _feed_char
        dashboard = make_dashboard()
        for char in "step 5":
            _feed_char(dashboard, char)
        _feed_char(dashboard, "\r")
        for char in "status":
            _feed_char(dashboard, char)
        _feed_char(dashboard, "\r")
        self.assertEqual(dashboard.line, "")
        _feed_char(dashboard, "\x1b[A")  # Up twice -> the oldest command
        _feed_char(dashboard, "\x1b[A")
        self.assertEqual(dashboard.line, "step 5")
        _feed_char(dashboard, "\x1b[B")  # Down -> the newer one
        self.assertEqual(dashboard.line, "status")
        _feed_char(dashboard, "\x1b[B")  # Down past the end -> empty line
        self.assertEqual(dashboard.line, "")

    def test_unrecognized_and_editing_keys_never_reach_the_line(self):
        from genesis.ec_dashboard import _feed_char
        dashboard = make_dashboard()
        for char in ("s", "\x1b[D", "\x1b[C", "\x1b[H", "\x1b[3~", "\x1b[5~",
                     "t", "\x00", "a"):
            _feed_char(dashboard, char)
        self.assertEqual(dashboard.line, "sta")

    def test_history_survives_as_deterministic_recall(self):
        from genesis.ec_dashboard import _feed_char
        dashboard = make_dashboard()
        for command in ("step 3", "step 9"):
            for char in command:
                _feed_char(dashboard, char)
            _feed_char(dashboard, "\r")
        _feed_char(dashboard, "\x1b[A")
        self.assertEqual(dashboard.line, "step 9")
        _feed_char(dashboard, "\x1b[A")
        self.assertEqual(dashboard.line, "step 3")


class WelfareMonitorTests(unittest.TestCase):
    def test_out_of_scale_shock_warns_once_and_calms_on_recovery(self):
        dashboard = make_dashboard(scripts=(str(LIGHTNING_SCRIPT),))
        dashboard.execute_line("use lightning_strike")
        self.assertEqual([e for e in dashboard.events
                          if e["kind"] == "welfare"], [])  # a calm lab is silent
        dashboard.execute_line("bolt 100 1 50000")
        warnings = [e for e in dashboard.events if e["kind"] == "welfare"]
        self.assertEqual(len(warnings), 1)
        self.assertIn("genome trauma", warnings[0]["text"])
        self.assertIn("lightning_strike", warnings[0]["text"])
        rendered = dashboard.render()
        self.assertIn("\u26a0", rendered)
        # a genome thrashing between blow-up and collapse stays one warning:
        # no calmed events and no repeats while it is still pathological
        for _ in range(5):
            dashboard.execute_line("step 20")
        warnings = [e for e in dashboard.events if e["kind"] == "welfare"]
        self.assertEqual(len(warnings), 1)
        self.assertNotIn("calmed", warnings[0]["text"])

    def test_collapsed_genome_is_trauma_not_calm(self):
        dashboard = make_dashboard(scripts=(str(LIGHTNING_SCRIPT),))
        dashboard.execute_line("use lightning_strike")
        dashboard.welfare_baseline["lightning_strike"] = 2.0
        dashboard.lab._entries["lightning_strike"]["organism"].genome = 0.0001
        dashboard._check_welfare()
        events = [e for e in dashboard.events if e["kind"] == "welfare"]
        self.assertEqual(len(events), 1)
        self.assertIn("collapsed", events[0]["text"])

    def test_normal_bolts_never_trigger_the_warning(self):
        dashboard = make_dashboard(scripts=(str(LIGHTNING_SCRIPT),))
        dashboard.execute_line("use lightning_strike")
        dashboard.execute_line("bolt 3 7 3.0")
        dashboard.execute_line("step 50")
        self.assertEqual([e for e in dashboard.events
                          if e["kind"] == "welfare"], [])


class DashboardSessionTests(unittest.TestCase):
    def test_line_mode_session_steps_shocks_and_logs_impacts(self):
        from genesis.ec_dashboard import run_ec_dashboard
        frames = []
        lines = iter(["step 5", "strike 2 3 1.5 3", "status", "quit"])
        run_ec_dashboard(seed=13, challenge_names=["dynamic"],
                         line_source=lines,
                         output_fn=frames.append)
        rendered = "\n".join(frames)
        self.assertIn("Challenge-EC dashboard", rendered)
        self.assertIn("impact: reward", rendered)
        self.assertIn("strike x2", rendered)
        self.assertIn("lab closed", rendered)

    def test_dashboard_controls_pause_resume_and_tempo(self):
        dashboard = make_dashboard()
        self.assertEqual(dashboard.execute_line("pause"), "world paused")
        self.assertTrue(dashboard.paused)
        self.assertEqual(dashboard.execute_line("tempo 50"), "tempo set to 50 steps/second")
        self.assertEqual(dashboard.tempo, 50.0)
        self.assertEqual(dashboard.execute_line("resume"), "world running")
        self.assertIn("error:", dashboard.execute_line("tempo wide"))
        dashboard.execute_line("quit")
        self.assertFalse(dashboard.running)

    def test_challenge_commands_work_from_the_dashboard(self):
        dashboard = make_dashboard(scripts=(str(ELECTRIC_FENCE_SCRIPT),))
        dashboard.execute_line("use electric_fence")
        result = dashboard.execute_line("zap 1 0 1.0 3")
        self.assertIn("wire charge now 0.51", result)
        kinds = [event["kind"] for event in dashboard.events]
        self.assertIn("command", kinds)
        self.assertIn("result", kinds)

    def test_chains_mix_dashboard_and_lab_commands(self):
        dashboard = make_dashboard(scripts=(str(LIGHTNING_SCRIPT),))
        result = dashboard.execute_line(
            "tempo 60 ; use lightning_strike ; bolt 2 5 4.0 ; pause ; nonsense")
        self.assertIn("tempo set to 60 steps/second", result)
        self.assertIn("active challenge: lightning_strike", result)
        self.assertIn("bolt x2", result)
        self.assertIn("world paused", result)
        self.assertIn("error:", result)  # the failing tail is reported
        self.assertTrue(dashboard.paused)
        self.assertEqual(dashboard.tempo, 60.0)

    def test_frame_renders_panels_and_is_fixed_height(self):
        dashboard = make_dashboard()
        dashboard.execute_line("step 5")
        frame = dashboard.render()
        self.assertEqual(frame.count("\n"), 25)  # FRAME_LINES - 1
        self.assertIn("reward trace [dynamic]", frame)
        self.assertIn("dampak & log", frame)
        self.assertIn("ec> _", frame)
        self.assertTrue(any(chr(0x2800) <= c <= chr(0x28FF) for c in frame))

    def test_invalid_tempo_is_rejected_at_construction(self):
        with self.assertRaises(ValueError):
            make_dashboard(tempo=0.0)


if __name__ == "__main__":
    unittest.main()
