"""Lava pool challenge with EC commands: dunk Genesis into molten rock.

The pool holds one of the four real-world lava types (white, yellow, red,
black - hottest to coolest, as on actual basaltic flows). While submerged,
the hidden target is pushed up by the current pool temperature every step,
and Genesis absorbs heat, so the pool cools by cool_absorption / volume
per step: a large volume keeps its temperature for the whole bath, a small
one is cooled away by the guest. Command parameters are numeric, so the
`lava` command prints the type table to dial temperatures in by hand.
All levels are fictional dimensionless indices.
"""
from __future__ import annotations

from genesis.sandbox.challenge import DynamicField

CHALLENGE_NAME = "lava_pool"
CHALLENGE_CONFIG = {"heat_gain": 0.0008, "cool_absorption": 40.0}

# Training across all four lava types; the held-out exam uses combinations
# never trained on (different type/volume/step pairings).
CHALLENGE_BENCHMARK = {
    "version": 1,
    "steps": 240,
    "warmup_steps": 30,
    "seeds": [821, 1907, 4411],
    "sensor_noise_scale": 0.15,
    "metrics": {
        "error_scale": "target_relative",
        "mean_error_limit": 0.10,
        "p95_error_limit": 0.30,
        "require_baseline_improvement": True,
        "recovery_error_limit": 0.25,
        "recovery_limit_steps": 25,
        "recovery_hold_steps": 5,
    },
    "training": {
        "steps": 360,
        "seeds": [3257, 9831, 15013],
        "scenarios": [
            {"name": "training-black-wade",
             "initial_intensity": 1.5, "initial_volatility": 0.20,
             "events": [{"step": 90, "type": "dunk", "temp_c": 550.0,
                         "volume": 1.0}]},
            {"name": "training-red-bath",
             "initial_intensity": 2.5, "initial_volatility": 0.30,
             "events": [{"step": 120, "type": "dunk", "temp_c": 850.0,
                         "volume": 0.5}]},
            {"name": "training-yellow-plunge",
             "initial_intensity": 2.0, "initial_volatility": 0.25,
             "events": [{"step": 150, "type": "dunk", "temp_c": 1100.0,
                         "volume": 0.25}]},
            {"name": "training-white-flash",
             "initial_intensity": 1.8, "initial_volatility": 0.22,
             "events": [{"step": 100, "type": "dunk", "temp_c": 1200.0,
                         "volume": 0.15}]},
            {"name": "training-double-dip",
             "initial_intensity": 2.2, "initial_volatility": 0.28,
             "events": [{"step": 60, "type": "dunk", "temp_c": 550.0,
                         "volume": 0.8},
                        {"step": 150, "type": "dunk", "temp_c": 1100.0,
                         "volume": 0.2}]},
        ],
    },
    "scenarios": [
        {"name": "exam-black-splash",
         "initial_intensity": 1.5, "initial_volatility": 0.20,
         "events": [{"step": 100, "type": "dunk", "temp_c": 550.0,
                     "volume": 0.6}]},
        {"name": "exam-red-plunge",
         "initial_intensity": 2.5, "initial_volatility": 0.30,
         "events": [{"step": 120, "type": "dunk", "temp_c": 850.0,
                     "volume": 0.25}]},
        {"name": "exam-yellow-shallow",
         "initial_intensity": 2.0, "initial_volatility": 0.25,
         "events": [{"step": 80, "type": "dunk", "temp_c": 1100.0,
                     "volume": 0.2}]},
    ],
}

# Real-world reference temperatures of basaltic lava, hottest to coolest:
# fresh white-hot breakouts, yellow glow, dull red flow, black crusted skin.
LAVA_TYPES = {"white": 1200.0, "yellow": 1100.0, "red": 850.0, "black": 550.0}


class LavaPool(DynamicField):
    """A thermal bath: heat flows in while submerged, the pool cools as it is
    drained by the guest."""

    def __init__(self, rng, intensity: float, volatility: float, steps: int, *,
                 volatility_profile: str = "medium",
                 heat_gain: float = 0.0008, cool_absorption: float = 40.0):
        super().__init__(rng, intensity, volatility, steps,
                         volatility_profile=volatility_profile)
        if heat_gain < 0 or cool_absorption <= 0:
            raise ValueError("heat_gain must be >= 0 and cool_absorption > 0")
        self.heat_gain = float(heat_gain)
        self.cool_absorption = float(cool_absorption)
        self.pool_temp = 0.0  # 0 means Genesis is out of the pool
        self.volume = 1.0

    def apply_benchmark_event(self, event: dict) -> None:
        """Benchmark hook: {"type": "dunk", "temp_c": ..., "volume": ...}
        drops the guest in and leaves it there; the pool cools naturally."""
        if event.get("type") != "dunk":
            raise ValueError(f"unknown lava_pool benchmark event: {event.get('type')!r}")
        self.volume = float(event.get("volume", 1.0))
        self.pool_temp = float(event.get("temp_c", 1200.0))

    def advance(self) -> None:
        if self.pool_temp > 0:
            self.target = max(0.0, self.target + self.pool_temp * self.heat_gain)
            self.pool_temp = max(0.0, self.pool_temp
                                 - self.cool_absorption / self.volume)
        super().advance()


def _dunk(ctx, count: int = 1, temp_c: float = 1200.0, volume: float = 1.0,
          hold: int = 5) -> str:
    """dunk <count> [temp_c] [volume] [hold] - submerge Genesis `count` times
    into lava at `temp_c` in a `volume` m3 pool, `hold` steps per bath; the
    report shows the pool's temperature after the last bath and the lowest
    reward Genesis scored."""
    if count < 1 or temp_c <= 0 or volume <= 0 or hold < 1:
        raise ValueError("dunk needs count>=1, temp_c>0, volume>0, hold>=1")
    challenge = ctx.challenge
    records: list[dict] = []
    final_temp = 0.0
    for index in range(count):
        challenge.volume = float(volume)
        challenge.pool_temp = float(temp_c)
        records += ctx.advance(hold)
        final_temp = challenge.pool_temp
        challenge.pool_temp = 0.0  # hoisted out
        if index < count - 1:
            records += ctx.advance(1)  # one breath of air between baths
    worst = min(records, key=lambda record: record["reward"])
    return (f"dunk x{count} at {temp_c:g}C in {volume:g} m3: pool cooled to "
            f"{final_temp:.0f}C; lowest reward {worst['reward']:.3f} "
            f"at step {worst['step']}")


def _lava(ctx) -> str:
    """lava - list the four lava types with their real-world temperatures."""
    table = ", ".join(f"{name} ~{temp:g}C"
                      for name, temp in sorted(LAVA_TYPES.items(),
                                               key=lambda item: -item[1]))
    return f"lava types (real-world reference): {table}"


CHALLENGE_COMMANDS = {
    "dunk": {
        "run": _dunk,
        "params": {"count": 1, "temp_c": 1200.0, "volume": 1.0, "hold": 5},
        "help": "dunk <count> [temp_c] [volume] [hold] - submerge Genesis in "
                "lava; bigger volume keeps the heat longer",
    },
    "lava": {
        "run": _lava,
        "params": {},
        "help": "lava - show the four lava types and their temperatures",
    },
}

Challenge = LavaPool
