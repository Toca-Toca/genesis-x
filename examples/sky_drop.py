"""Sky drop challenge with an EC command: fly Genesis up, then drop it.

Lifting to `n` meters shifts the hidden target by `altitude * altitude_gain`
(thin-air drift); dropping at `n` km/h lowers the target back at a rate
proportional to the speed, and the touchdown jolt scales with the impact
speed. Everything is config-driven - no experiment-specific numbers here.
All levels are fictional dimensionless indices.
"""
from __future__ import annotations

from genesis.sandbox.challenge import DynamicField

CHALLENGE_NAME = "sky_drop"
CHALLENGE_CONFIG = {"altitude_gain": 0.02, "landing_gain": 0.005,
                    "step_seconds": 1.0}


class SkyDrop(DynamicField):
    """A calm ground level where altitude drags the target up and down."""

    def __init__(self, rng, intensity: float, volatility: float, steps: int, *,
                 volatility_profile: str = "medium",
                 altitude_gain: float = 0.02, landing_gain: float = 0.005,
                 step_seconds: float = 1.0):
        super().__init__(rng, intensity, volatility, steps,
                         volatility_profile=volatility_profile)
        if altitude_gain < 0 or landing_gain < 0 or step_seconds <= 0:
            raise ValueError("gains must be >= 0 and step_seconds > 0")
        self.altitude_gain = float(altitude_gain)
        self.landing_gain = float(landing_gain)
        self.step_seconds = float(step_seconds)
        self.altitude = 0.0
        self.sky_offset = 0.0
        self.pending_jolt = 0.0

    def advance(self) -> None:
        jolt = self.pending_jolt
        self.pending_jolt = 0.0
        if jolt:
            self.target = max(0.0, self.target + jolt)
        # The target tracks the altitude level: shift it by the change in
        # the altitude offset, never accumulate it per step.
        offset = self.altitude * self.altitude_gain
        self.target = max(0.0, self.target + offset - self.sky_offset)
        self.sky_offset = offset
        super().advance()


def _fly(ctx, meters: float = 50, speed_kmh: float = 60) -> str:
    """fly <meters> [speed_kmh] - lift Genesis `meters` up and drop it at
    `speed_kmh`; the fall lasts while altitude remains, and the touchdown
    jolt scales with the impact speed. Reports the lowest reward in flight."""
    if meters <= 0 or speed_kmh <= 0:
        raise ValueError("fly needs meters>0 and speed_kmh>0")
    challenge = ctx.challenge
    meters, speed_kmh = float(meters), float(speed_kmh)
    fall_per_step = speed_kmh * 1000.0 / 3600.0 * challenge.step_seconds
    records: list[dict] = []
    challenge.altitude += meters  # the lift
    records += ctx.advance(1)
    while challenge.altitude > 0:  # the drop, step by step
        challenge.altitude = max(0.0, challenge.altitude - fall_per_step)
        records += ctx.advance(1)
    challenge.pending_jolt = challenge.landing_gain * speed_kmh
    records += ctx.advance(1)  # touchdown
    worst = min(records, key=lambda record: record["reward"])
    return (f"fly {meters:g} m, dropped at {speed_kmh:g} km/h "
            f"({fall_per_step:.2f} m/step): lowest reward "
            f"{worst['reward']:.3f} at step {worst['step']}")


CHALLENGE_COMMANDS = {
    "fly": {
        "run": _fly,
        "params": {"meters": 50, "speed_kmh": 60},
        "help": "fly <meters> [speed_kmh] - lift Genesis up and drop it; "
                "the landing jolt scales with the impact speed",
    },
}

Challenge = SkyDrop
