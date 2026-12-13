"""Realtime TUI dashboard for the Challenge-EC lab.

Two modes share one core:
  - Interactive (a real terminal): the world steps itself at the chosen
    tempo while the dashboard polls the keyboard (msvcrt on Windows,
    select on POSIX) for commands, and repaints an ANSI frame ~7x/sec.
  - Line mode (piped input or tests): each line is executed, the frame is
    re-rendered after it, and the world only moves on command - the same
    contract as the plain EC lab.

The dashboard reads only lab snapshots; the organism never learns anything
from it. Impact detection is a monitor on the reward stream: a sudden drop
is logged as an event so the "dampak" panel explains what just happened.
"""
from __future__ import annotations

import os
import statistics
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterable

from genesis.ec_lab import ECLab

TICK_SECONDS = 0.05
RENDER_SECONDS = 0.14
DEFAULT_TEMPO = 20.0
IMPACT_DROP = 0.25
FRAME_LINES = 26
# A genome far from its import-time baseline means the model's calibration
# is being torn (welfare monitor). The genome is a prediction output: it is
# pathological both when it explodes above the baseline and when it collapses
# toward zero, so the healthy window is a two-sided band.
WELFARE_GENOME_FACTOR = 10.0
WELFARE_COLLAPSE_FRACTION = 0.25
GRAPH_ROWS = 3  # braille rows; each is 4 pixel rows tall
GRAPH_WIDTH = 78
# Braille dot bit layout: left column top-to-bottom, then right column.
_BRAILLE_BITS = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))
BLANK_BRAILLE = chr(0x2800)
# Editing keys are translated to ANSI sequences so their raw key codes
# (Windows) or bare bytes (POSIX) never leak into the input line.
_ANSI_KEY = {
    "H": "\x1b[A", "P": "\x1b[B", "K": "\x1b[D", "M": "\x1b[C",
    "G": "\x1b[H", "O": "\x1b[F", "R": "\x1b[2~", "S": "\x1b[3~",
    "I": "\x1b[5~", "Q": "\x1b[6~",
}


def heartbeat(rewards: list[float], width: int = GRAPH_WIDTH,
              rows: int = GRAPH_ROWS) -> list[str]:
    """ECG-style polyline of the recent rewards, drawn with braille dots.

    Each step is one pixel column; consecutive points are connected so the
    line reads like a heart monitor trace. Auto-scaled to the window's
    min/max so even small ripples are visible.
    """
    canvas = [[0] * (2 * width) for _ in range(4 * rows)]
    window = rewards[-(2 * width):]
    if len(window) >= 2:
        lo, hi = min(window), max(window)
        span = hi - lo
        height = 4 * rows - 1
        offset = 2 * width - len(window)
        previous_y = None
        for index, value in enumerate(window):
            y = height - (int((value - lo) / span * height) if span > 0 else height // 2)
            x = offset + index
            canvas[y][x] = 1
            if previous_y is not None:
                for fill in range(min(previous_y, y) + 1, max(previous_y, y)):
                    canvas[fill][x] = 1
            previous_y = y
    lines = []
    for row in range(rows):
        chars = []
        for column in range(width):
            bits = 0
            for dy in range(4):
                if canvas[row * 4 + dy][2 * column]:
                    bits |= _BRAILLE_BITS[dy][0]
                if canvas[row * 4 + dy][2 * column + 1]:
                    bits |= _BRAILLE_BITS[dy][1]
            chars.append(chr(0x2800 + bits))
        lines.append("".join(chars))
    return lines


def _clip(text: str, width: int = 78) -> str:
    return text if len(text) <= width else text[:width - 3] + "..."


def detect_impacts(records: list[dict[str, Any]],
                   previous: float | None) -> list[str]:
    """Human-readable impact lines for sudden reward drops in `records`."""
    impacts: list[str] = []
    reference = previous
    for record in records:
        reward = record["reward"]
        if (reference is not None and previous is not None
                and reference - reward >= IMPACT_DROP):
            cause = " (shock active)" if record.get("spiked") else ""
            impacts.append(f"@{record['step']} impact: reward "
                           f"{reference:.3f} -> {reward:.3f}{cause}")
        reference = reward
    return impacts


class ECDashboard:
    """State + command surface for the lab dashboard."""

    def __init__(self, lab: ECLab, *, seed: int, tempo: float = DEFAULT_TEMPO):
        if not 0.0 < tempo <= 5000:
            raise ValueError("tempo must be in (0, 5000] steps per second")
        self.lab = lab
        self.seed = seed
        self.tempo = float(tempo)
        self.paused = False
        self.running = True
        self.events: deque[dict[str, Any]] = deque(maxlen=200)
        self.line = ""
        self.history: list[str] = []
        self.history_index: int | None = None
        self.welfare_baseline: dict[str, float] = {
            view["name"]: view["genome"] for view in lab.snapshot()["challenges"]}
        self.welfare_trauma: set[str] = set()
        self.log_event("info", f"dashboard attached (seed={seed}, "
                               f"imported: {', '.join(lab.names)})")

    # -- events ------------------------------------------------------------
    def log_event(self, kind: str, text: str, step: int | None = None) -> None:
        self.events.append({"kind": kind, "text": text, "step": step})

    # -- command handling ----------------------------------------------------
    def execute_line(self, line: str) -> str:
        stripped = line.strip()
        if not stripped:
            return ""
        if ";" in stripped:
            # Chains may mix dashboard commands (tempo/pause/quit) with lab
            # commands; each part runs in order, the first error stops it.
            results: list[str] = []
            for part in [p.strip() for p in stripped.split(";") if p.strip()]:
                result = self.execute_line(part)
                results.append(result)
                if result.startswith("error:") or not self.running:
                    break
            return "\n".join(results)
        head = stripped.split()[0]
        if head in {"quit", "exit", "q"}:
            self.running = False
            self.log_event("info", "lab closed", step=self._active_steps())
            return "lab closed"
        if head == "pause":
            self.paused = True
            return "world paused"
        if head == "resume":
            self.paused = False
            return "world running"
        if head == "tempo":
            parts = stripped.split()
            if len(parts) != 2:
                return "error: tempo <steps-per-second>"
            try:
                tempo = float(parts[1])
                if not 0.0 < tempo <= 5000:
                    raise ValueError
            except ValueError:
                return "error: tempo must be a number in (0, 5000]"
            self.tempo = tempo
            return f"tempo set to {tempo:g} steps/second"
        self.log_event("command", stripped, step=self._active_steps())
        self.history.append(stripped)
        self.history_index = None
        marks = self._snap_marks()
        result = self.lab.execute(stripped)
        self.log_event("result", result, step=self._active_steps())
        self._detect_new_impacts(marks)
        self._check_welfare()
        return result

    def _active_steps(self) -> int:
        return next(c["steps"] for c in self.lab.snapshot()["challenges"]
                    if c["name"] == self.lab.active)

    def recall_history(self, direction: int) -> None:
        """Up recalls older commands, Down walks back toward the empty line."""
        if not self.history:
            return
        if direction < 0:  # older
            if self.history_index is None:
                self.history_index = len(self.history) - 1
            else:
                self.history_index = max(0, self.history_index - 1)
        else:  # newer
            if self.history_index is None:
                return
            self.history_index += 1
            if self.history_index >= len(self.history):
                self.history_index = None
                self.line = ""
                return
        self.line = self.history[self.history_index]

    def _snap_marks(self) -> dict[str, tuple[int, int, list[float]]]:
        return {c["name"]: (c["steps"], c["steps"] - len(c["rewards"]),
                            c["rewards"])
                for c in self.lab.snapshot()["challenges"]}

    def _detect_new_impacts(self, marks: dict[str, tuple[int, int, list[float]]]) -> None:
        """Monitor every reward change since `marks`, whatever caused it."""
        for view in self.lab.snapshot()["challenges"]:
            if view["name"] not in marks:
                continue
            steps_now, history_start, old_rewards = marks[view["name"]]
            added = view["steps"] - steps_now
            if added <= 0:
                continue
            new_rewards = view["rewards"][-added:]
            previous = old_rewards[-1] if old_rewards else None
            records = [{"step": history_start + index + 1, "reward": reward}
                       for index, reward in enumerate(new_rewards)]
            for impact in detect_impacts(records, previous):
                self.log_event("impact", impact, step=None)

    # -- world stepping with impact monitoring --------------------------------
    def advance_monitored(self, n: int) -> None:
        marks = self._snap_marks()
        self.lab._advance(self.lab.active, n)
        self._detect_new_impacts(marks)
        self._check_welfare()

    def _check_welfare(self) -> None:
        """Warn once when a genome leaves its healthy band around the
        import-time baseline; only real recovery clears the warning, so a
        genome oscillating between blow-up and collapse never spams."""
        for view in self.lab.snapshot()["challenges"]:
            name, genome = view["name"], view["genome"]
            baseline = self.welfare_baseline[name]
            low = baseline * WELFARE_COLLAPSE_FRACTION
            high = baseline * WELFARE_GENOME_FACTOR
            if genome > high or genome < low:
                if name not in self.welfare_trauma:
                    self.welfare_trauma.add(name)
                    if genome > high:
                        detail = (f"{genome:.3f} = {genome / baseline:.0f}x "
                                  f"baseline {baseline:.3f}; model calibration "
                                  f"is being torn")
                    else:
                        detail = (f"collapsed to {genome:.3f} "
                                  f"(baseline {baseline:.3f}); model weights "
                                  f"are thrashing")
                    self.log_event("welfare", f"genome trauma: {name} {detail}")
            elif name in self.welfare_trauma:
                self.welfare_trauma.discard(name)
                self.log_event("welfare",
                               f"genome calmed: {name} back to {genome:.3f} "
                               f"(baseline {baseline:.3f})")

    # -- rendering -------------------------------------------------------------
    def render(self) -> str:
        snap = self.lab.snapshot()
        active_view = next(c for c in snap["challenges"]
                           if c["name"] == snap["active"])
        state = "PAUSED" if self.paused else f"{self.tempo:g} steps/s"
        lines = [
            f"Challenge-EC dashboard  active: {snap['active']}  seed {self.seed}  "
            f"[{state}]  (pause/resume/tempo <n>/quit)",
            "-" * 78,
        ]
        for view in snap["challenges"]:
            marker = "*" if view["active"] else " "
            last = f"{view['last_reward']:.3f}" if view["last_reward"] is not None else "n/a"
            mean = f"{view['mean30']:.3f}" if view["mean30"] is not None else "n/a"
            flag = "  \u26a0" if view["name"] in self.welfare_trauma else ""
            lines.append(f"{marker} {view['name']:<18} steps={view['steps']:<7} "
                         f"last={last}  mean30={mean}  genome={view['genome']:.3f}  "
                         f"commands: {', '.join(view['commands'])}{flag}")
        lines.append("-" * 78)
        lines.append(f"reward trace [{active_view['name']}] (last ~156 steps)")
        lines += heartbeat(active_view["rewards"])
        lines.append("-" * 78)
        lines.append("dampak & log")
        budget = FRAME_LINES - len(lines) - 2  # closing dash + prompt line
        panel: list[str] = []
        for event in reversed(list(self.events)):
            prefix = {"impact": "!!", "command": ">>", "result": "  ",
                      "echo": " = ", "info": "..", "welfare": "\u26a0 "}.get(
                          event["kind"], "  ")
            block = [f"{prefix} {event['text'].splitlines()[0] if event['text'] else ''}"]
            block += [f"   {extra}" for extra in event["text"].split("\n")[1:]]
            block = [_clip(line) for line in block]
            if len(panel) + len(block) > budget:
                break
            panel = block + panel  # prepend: newest events at the bottom
        lines += panel
        lines.append("-" * 78)
        lines.append(f"ec> {self.line}_")
        while len(lines) < FRAME_LINES:
            lines.append("")
        return "\x1b[H" + "\n\x1b[K".join(lines[:FRAME_LINES]) + "\x1b[K"


def _poll_factory() -> Callable[[], str | None]:
    """Return a non-blocking reader for this platform.

    Returns one printable character, a control character, or a complete ANSI
    sequence (\"\\x1b[A\" for Up, and so on) so editing keys survive intact.
    """
    if os.name == "nt":
        import msvcrt

        def poll() -> str | None:
            if not msvcrt.kbhit():
                return None
            char = msvcrt.getwch()
            if char == "\x03":  # Ctrl+C
                raise KeyboardInterrupt
            if char in ("\x00", "\xe0"):
                # Special keys arrive as a prefix + key code; translate the
                # code so it never lands in the input line as a letter.
                return _ANSI_KEY.get(msvcrt.getwch(), "\x1b[?")
            return char
        return poll

    import select

    def poll() -> str | None:
        ready, _, _ = select.select([sys.stdin], [], [], 0)
        if not ready:
            return None
        # Read the whole pending chunk: escape sequences arrive as one write,
        # so a 1-byte read would split "\x1b[A" into stray characters.
        return os.read(sys.stdin.fileno(), 16).decode("utf-8", errors="replace")
    return poll


def _feed_char(dashboard: ECDashboard, char: str) -> None:
    if char in ("\r", "\n"):
        line, dashboard.line = dashboard.line, ""
        dashboard.execute_line(line)
    elif char in ("\x08", "\x7f"):
        dashboard.line = dashboard.line[:-1]
    elif char.startswith("\x1b"):
        if char == "\x1b[A":
            dashboard.recall_history(-1)
        elif char == "\x1b[B":
            dashboard.recall_history(1)
        # Other sequences (left/right/home/delete...) are swallowed.
    elif len(char) == 1 and char >= " ":
        dashboard.line += char


def run_ec_dashboard(*, seed: int, challenge_names: list[str] | None = None,
                     challenge_scripts: list[str] | None = None,
                     tempo: float = DEFAULT_TEMPO,
                     load_model: bool = False,
                     model_memory_path=None,
                     line_source: Iterable[str] | None = None,
                     output_fn: Callable[[str], None] = print) -> None:
    """Interactive ANSI loop on a tty; line mode when input is piped or provided."""
    from genesis.ec_lab import DEFAULT_MODEL_MEMORY, build_lab
    lab = build_lab(seed=seed, challenge_names=challenge_names,
                    challenge_scripts=challenge_scripts,
                    load_model=load_model,
                    model_memory_path=model_memory_path or DEFAULT_MODEL_MEMORY)
    # Piped output on Windows defaults to cp1252, which cannot encode the
    # sparkline blocks; force UTF-8 so the frames survive redirection.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    dashboard = ECDashboard(lab, seed=seed, tempo=tempo)
    if os.name == "nt":
        os.system("")  # enable ANSI escape handling on classic consoles
    if line_source is not None or not sys.stdin.isatty():
        source = line_source if line_source is not None else sys.stdin
        output_fn(dashboard.render())
        while dashboard.running:
            try:
                line = next(source)
            except StopIteration:
                break
            dashboard.execute_line(line)
            output_fn(dashboard.render())
        output_fn(dashboard.render())
        return
    output_fn("\x1b[2J\x1b[?25l", end="")  # clear once, hide the cursor
    try:
        poll = _poll_factory()
        last_render = 0.0
        while dashboard.running:
            started = time.perf_counter()
            while True:
                char = poll()
                if char is None:
                    break
                _feed_char(dashboard, char)
            if not dashboard.paused and dashboard.running:
                budget = max(0, int(dashboard.tempo * TICK_SECONDS))
                if budget:
                    try:
                        dashboard.advance_monitored(budget)
                    except ValueError as exc:
                        dashboard.log_event("result", f"error: {exc}")
                        dashboard.paused = True
            now = time.perf_counter()
            if now - last_render >= RENDER_SECONDS:
                # One write per frame, bracketed by the synchronized-output
                # markers so the terminal paints it without flicker.
                frame = ("\x1b[?2026h" + dashboard.render() + "\x1b[?2026l")
                output_fn(frame, end="")
                last_render = now
            elapsed = time.perf_counter() - started
            if elapsed < TICK_SECONDS:
                time.sleep(TICK_SECONDS - elapsed)
    finally:
        output_fn("\x1b[?25h\nlaboratory closed")
