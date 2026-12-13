"""Challenge-EC: an interactive experience-control lab over live challenges.

The lab imports one or more challenges (built-in families, registered
scripts, or fresh script paths), gives each one its own Genesis organism,
and hands control to the user: the world only moves when a command steps
it, and every command is reproducible for the same seed.

Commands come from two places:
  - The challenge itself, via an optional CHALLENGE_COMMANDS mapping in
    its script: {"name": {"run": callable, "params": {name: default},
    "help": str}}. Each run receives a CommandContext (the challenge
    instance, the organism, and an advance() clock) plus the parameters.
  - The lab's built-in commands: step, status, use, commands, and the
    default "strike". A challenge that defines no commands of its own
    gets the generic strike (a voltage jolt to the hidden target held
    for a few steps); a challenge that defines commands is trusted to
    know how it wants to be driven.
"""
from __future__ import annotations

import json
import math
import random
import shlex
import statistics
from pathlib import Path
from typing import Any, Callable

from genesis.core.memory import AdaptiveModelMemory, adaptive_model_key
from genesis.core.organism import Genesis, learning_observation
from genesis.sandbox.evaluator import evaluate

MAX_STEP_BLOCK = 100000
REWARD_HISTORY = 240
DEFAULT_INITIAL_INTENSITY = 2.0
DEFAULT_INITIAL_VOLATILITY = 0.2
DEFAULT_MODEL_MEMORY = "data/adaptive-model-memory.json"
LAB_STEPS = 1000000


class CommandContext:
    """Everything a challenge command may touch.

    The organism is exposed because commands drive the experience, but the
    context never carries evaluator targets or rewards into it; rewards
    only exist in the records returned by advance().
    """

    def __init__(self, lab: "ECLab", entry: dict[str, Any]):
        self._lab = lab
        self._entry = entry
        self.challenge = entry["challenge"]
        self.organism = entry["organism"]
        self.name = entry["name"]

    @property
    def steps(self) -> int:
        return self._entry["steps"]

    def advance(self, n: int = 1) -> list[dict[str, Any]]:
        """Move this challenge's world forward n steps and return the records."""
        return self._lab._advance(self.name, n)


def _default_strike(ctx: CommandContext, count: int = 1, interval: int = 0,
                    voltage: float = 1.0, duration: int = 3) -> str:
    """Generic shock: raise the hidden target by `voltage` for `duration`
    steps, `count` times, `interval` steps apart. The organism only ever
    feels it through its observations."""
    if count < 1 or interval < 0 or duration < 1:
        raise ValueError("strike needs count>=1, interval>=0, duration>=1")
    if not math.isfinite(voltage):
        raise ValueError("strike voltage must be finite")
    entry = ctx._entry
    baseline = (statistics.fmean(entry["rewards"][-30:])
                if entry["rewards"] else None)
    all_records: list[dict[str, Any]] = []
    for index in range(count):
        if index and interval:
            all_records += ctx.advance(interval)
        entry["spike_voltage"] = float(voltage)
        entry["spike_remaining"] = duration
        all_records += ctx.advance(duration)
    return _shock_summary("strike", count, all_records, baseline)


def _shock_summary(label: str, count: int, records: list[dict[str, Any]],
                   baseline: float | None = None) -> str:
    shocked = [r["reward"] for r in records if r.get("spiked")]
    if not shocked:
        return f"{label}: no shocked steps recorded"
    if baseline is None:
        calm = [r["reward"] for r in records if not r.get("spiked")]
        baseline = statistics.fmean(calm) if calm else None
    reference = f"{baseline:.3f}" if baseline is not None else "n/a"
    worst = min(shocked)
    return (f"{label} x{count}: lowest reward {worst:.3f} (recent mean "
            f"{reference}); ended at step {records[-1]['step']}")


class ECLab:
    """One lab session: imported challenges, each with its own organism."""

    def __init__(self, *, seed: int,
                 sources: list[tuple[str, type, dict, dict[str, dict] | None, str]],
                 model_memory: AdaptiveModelMemory | None = None):
        if not sources:
            raise ValueError("the lab needs at least one challenge")
        if not isinstance(seed, int):
            raise TypeError("seed must be an integer")
        self._seed = seed
        self._model_memory = model_memory
        self._entries: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []
        for name, factory, config, commands, model_identity in sources:
            self._import(name, factory, config, commands, model_identity)
        self._active = self._order[0]

    def _import(self, name: str, factory: type, config: dict,
                commands: dict[str, dict] | None,
                model_identity: str = "builtin") -> None:
        if name in self._entries:
            raise ValueError(f"challenge {name!r} is already imported")
        rng = random.Random(self._seed)
        challenge = factory(rng, DEFAULT_INITIAL_INTENSITY,
                            DEFAULT_INITIAL_VOLATILITY, LAB_STEPS, **config)
        learning = learning_observation(challenge.observe())
        organism = Genesis(genome=learning.signal)
        organism.adapt(learning)
        if self._model_memory is not None and learning.features:
            # Read-only: the lab may start from the last trained model but
            # never writes back to the memory.
            task_key = adaptive_model_key(name, len(learning.features),
                                          model_identity)
            saved = self._model_memory.load(task_key)
            if saved is not None:
                organism.load_adaptive_state(saved)
        resolved = dict(commands) if commands else {}
        if not resolved:
            resolved["strike"] = {
                "run": _default_strike,
                "params": {"count": 1, "interval": 0, "voltage": 1.0,
                           "duration": 3},
                "help": "strike <count> [interval] [voltage] [duration] - "
                        "generic shock to the target",
            }
        self._entries[name] = {
            "name": name, "challenge": challenge, "organism": organism,
            "commands": resolved, "steps": 0, "last_reward": None,
            "rewards": [], "spike_voltage": 0.0, "spike_remaining": 0,
        }
        self._order.append(name)

    # -- clock ------------------------------------------------------------
    def _advance(self, name: str, n: int) -> list[dict[str, Any]]:
        entry = self._entries.get(name)
        if entry is None:
            raise ValueError(f"challenge {name!r} is not imported")
        if not isinstance(n, int) or not 1 <= n <= MAX_STEP_BLOCK:
            raise ValueError(f"step count must be between 1 and {MAX_STEP_BLOCK}")
        challenge = entry["challenge"]
        organism = entry["organism"]
        records: list[dict[str, Any]] = []
        for _ in range(n):
            spiked = entry["spike_remaining"] > 0
            if spiked:
                challenge.target = max(0.0, challenge.target + entry["spike_voltage"])
                entry["spike_remaining"] -= 1
            observation = challenge.observe()
            organism.adapt(learning_observation(observation))
            reward, distance = evaluate(organism, challenge.state_for_evaluator())
            challenge.advance()
            entry["steps"] += 1
            entry["rewards"].append(reward)
            del entry["rewards"][:-REWARD_HISTORY]
            entry["last_reward"] = reward
            records.append({"step": entry["steps"], "reward": reward,
                            "distance": distance, "spiked": spiked})
        return records

    def snapshot(self, name: str | None = None) -> dict[str, Any]:
        """Dashboard-facing view of lab state (no evaluator internals)."""
        names = [name] if name is not None else self._order
        missing = [n for n in names if n not in self._entries]
        if missing:
            raise ValueError(f"challenge(s) not imported: {', '.join(missing)}")
        challenges = []
        for entry_name in names:
            entry = self._entries[entry_name]
            rewards = entry["rewards"]
            challenges.append({
                "name": entry_name, "active": entry_name == self._active,
                "steps": entry["steps"],
                "last_reward": entry["last_reward"],
                "mean30": (statistics.fmean(rewards[-30:])
                           if rewards else None),
                "genome": entry["organism"].genome,
                "rewards": list(rewards),
                "commands": sorted(entry["commands"]),
            })
        return {"active": self._active, "challenges": challenges}

    # -- command surface ---------------------------------------------------
    @property
    def names(self) -> list[str]:
        return list(self._order)

    @property
    def active(self) -> str:
        return self._active

    def execute(self, line: str) -> str:
        """Run one lab command line and return the human-readable result.

        Multiple commands can be chained with ``;`` and run in order; the
        first error stops the chain.
        """
        parts = [part.strip() for part in line.split(";") if part.strip()]
        if len(parts) > 1:
            results: list[str] = []
            for part in parts:
                result = self.execute(part)
                results.append(result)
                if result.startswith("error:"):
                    break
            return "\n".join(results)
        try:
            tokens = shlex.split(line)
        except ValueError as exc:
            return f"error: cannot parse command: {exc}"
        if not tokens:
            return ""
        head = tokens[0]
        if head == "status":
            return self._status(tokens[1:])
        if head == "use":
            return self._use(tokens[1:])
        if head == "step":
            return self._step(tokens[1:])
        if head == "commands":
            return self._list_commands(tokens[1:])
        challenge_name, command = self._resolve(head)
        if command is None:
            known = sorted({cmd for entry in self._entries.values()
                            for cmd in entry["commands"]})
            return (f"error: unknown command {head!r}; "
                    f"available: {', '.join(['commands', 'status', 'step', 'use'] + known)}")
        entry = self._entries[challenge_name]
        spec = entry["commands"][command]
        try:
            arguments = self._bind_params(command, spec, tokens[1:])
        except ValueError as exc:
            return f"error: {exc}"
        context = CommandContext(self, entry)
        try:
            result = spec["run"](context, **arguments)
        except Exception as exc:  # command body failure stays inside the lab
            return f"error: command {command!r} failed: {exc}"
        return str(result)

    def _resolve(self, head: str) -> tuple[str | None, str | None]:
        if "." in head:
            prefix, command = head.split(".", 1)
            if prefix in self._entries and command in self._entries[prefix]["commands"]:
                return prefix, command
            return None, None
        entry = self._entries[self._active]
        if head in entry["commands"]:
            return self._active, head
        return None, None

    @staticmethod
    def _bind_params(command: str, spec: dict, tokens: list[str]) -> dict[str, Any]:
        parameters = list(spec.get("params", {}).items())
        if len(tokens) > len(parameters):
            names = [name for name, _ in parameters]
            raise ValueError(
                f"command {command!r} takes at most {len(parameters)} argument(s) "
                f"({', '.join(names) if names else 'none'}); got {len(tokens)}")
        bound: dict[str, Any] = {}
        for (name, default), token in zip(parameters, tokens):
            if isinstance(default, int) and not isinstance(default, bool):
                try:
                    bound[name] = int(token)
                except ValueError:
                    raise ValueError(f"argument {name!r} must be an integer") from None
            else:
                try:
                    bound[name] = float(token)
                except ValueError:
                    raise ValueError(f"argument {name!r} must be a number") from None
        for name, default in parameters[len(tokens):]:
            bound[name] = default
        return bound

    def _use(self, tokens: list[str]) -> str:
        if len(tokens) != 1:
            return "error: use <challenge-name>"
        if tokens[0] not in self._entries:
            return f"error: challenge {tokens[0]!r} is not imported; have: {', '.join(self._order)}"
        self._active = tokens[0]
        return f"active challenge: {self._active}"

    def _step(self, tokens: list[str]) -> str:
        if len(tokens) > 1:
            return "error: step [n]"
        try:
            n = int(tokens[0]) if tokens else 1
            records = self._advance(self._active, n)
        except ValueError as exc:
            return f"error: {exc}"
        rewards = [r["reward"] for r in records]
        return (f"{self._active}: advanced {n} step(s) to step {records[-1]['step']}; "
                f"last reward {rewards[-1]:.3f}, mean {statistics.fmean(rewards):.3f}")

    def _status(self, tokens: list[str]) -> str:
        if len(tokens) > 1:
            return "error: status [challenge-name]"
        names = tokens or self._order
        for name in names:
            if name not in self._entries:
                return f"error: challenge {name!r} is not imported"
        lines = [f"active: {self._active}"]
        for name in names:
            entry = self._entries[name]
            rewards = entry["rewards"]
            mean = (f"{statistics.fmean(rewards[-30:]):.3f}"
                    if rewards else "n/a")
            last = (f"{entry['last_reward']:.3f}"
                    if entry["last_reward"] is not None else "n/a")
            marker = "*" if name == self._active else " "
            lines.append(
                f"{marker} {name}: steps={entry['steps']} last_reward={last} "
                f"mean30={mean} genome={entry['organism'].genome:.3f} "
                f"commands: {', '.join(sorted(entry['commands']))}")
        return "\n".join(lines)

    def _list_commands(self, tokens: list[str]) -> str:
        if len(tokens) > 1:
            return "error: commands [challenge-name]"
        names = tokens or self._order
        for name in names:
            if name not in self._entries:
                return f"error: challenge {name!r} is not imported"
        lines = ["built-in: step [n] | status [name] | use <name> | commands [name]\n"
                 "chain any commands with ; (first error stops the chain)"]
        grouped: dict[tuple[str, str], list[str]] = {}
        for name in names:
            for command, spec in sorted(self._entries[name]["commands"].items()):
                grouped.setdefault((command, spec.get("help") or "(no help)"),
                                   []).append(name)
        for (command, help_text), holders in sorted(grouped.items()):
            lines.append(f"{'+'.join(holders)}.{command}: {help_text}")
        return "\n".join(lines)


def build_lab(*, seed: int, challenge_names: list[str] | None = None,
              challenge_scripts: list[str] | None = None,
              load_model: bool = False,
              model_memory_path: str | Path = DEFAULT_MODEL_MEMORY) -> ECLab:
    """Import challenges by name (built-in family or registered script) and
    by script path into one lab. With load_model=True each organism starts
    from its last trained model state (read-only)."""
    from genesis.challenge_loader import (load_challenge_script,
                                          load_registered_challenge)
    from genesis.continuous import CHALLENGE_DEFAULT_CONFIGS, CHALLENGE_FACTORIES

    sources: list[tuple[str, type, dict, dict[str, dict] | None, str]] = []
    for raw in challenge_names or []:
        for name in [part.strip() for part in raw.split(",") if part.strip()]:
            if name in CHALLENGE_FACTORIES:
                sources.append((name, CHALLENGE_FACTORIES[name],
                                dict(CHALLENGE_DEFAULT_CONFIGS.get(name, {})),
                                None, "builtin"))
            else:
                definition = load_registered_challenge(name)
                sources.append((definition.name, definition.challenge_class,
                                dict(definition.config), definition.commands,
                                definition.sha256))
    for raw in challenge_scripts or []:
        for path in [part.strip() for part in raw.split(",") if part.strip()]:
            definition = load_challenge_script(path)
            sources.append((definition.name, definition.challenge_class,
                            dict(definition.config), definition.commands,
                            definition.sha256))
    memory = AdaptiveModelMemory(model_memory_path) if load_model else None
    return ECLab(seed=seed, sources=sources, model_memory=memory)


def run_ec_lab(*, seed: int, challenge_names: list[str] | None = None,
               challenge_scripts: list[str] | None = None,
               log_path: str | Path | None = None,
               load_model: bool = False,
               model_memory_path: str | Path = DEFAULT_MODEL_MEMORY,
               input_fn: Callable[[str], str] = input,
               output_fn: Callable[[str], None] = print) -> None:
    """Interactive REPL loop; input_fn/output_fn are injectable for tests."""
    lab = build_lab(seed=seed, challenge_names=challenge_names,
                    challenge_scripts=challenge_scripts,
                    load_model=load_model, model_memory_path=model_memory_path)
    output_fn(f"Challenge-EC lab ready (seed={seed}); imported: {', '.join(lab.names)}")
    output_fn("Type 'commands' for the catalogue, 'status' for state, 'quit' to leave.")
    log = None
    if log_path is not None:
        log = Path(log_path)
        log.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            line = input_fn("ec> ")
        except EOFError:
            output_fn("")
            break
        if line.strip() in {"quit", "exit"}:
            break
        if not line.strip():
            continue
        result = lab.execute(line)
        output_fn(result)
        if log is not None and line.strip():
            record = {"command": line, "result": result,
                      "step": lab._entries[lab.active]["steps"]}
            with log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
    output_fn("lab closed")
