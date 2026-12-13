"""Lightning strike challenge with an EC command: summon bolts on demand.

The sky is calm; a bolt spikes the hidden target for exactly one step and
the field pulls it straight back, so the damage is sharp but never lingers
(unlike the fence, whose charge accumulates). Natural bolts also strike on
their own with probability `flash_chance` per step. Its CHALLENGE_COMMANDS
entry is the Challenge-EC extension surface: the lab discovers `bolt`
automatically. All levels are fictional dimensionless indices.
"""
from __future__ import annotations

from genesis.sandbox.challenge import DynamicField

CHALLENGE_NAME = "lightning_strike"
CHALLENGE_CONFIG = {"flash_chance": 0.03, "flash_voltage": 2.0}


class LightningStorm(DynamicField):
    """A calm field where strikes spike the target and the sky self-heals."""

    def __init__(self, rng, intensity: float, volatility: float, steps: int, *,
                 volatility_profile: str = "medium",
                 flash_chance: float = 0.0, flash_voltage: float = 2.0):
        super().__init__(rng, intensity, volatility, steps,
                         volatility_profile=volatility_profile)
        if not 0.0 <= flash_chance <= 1.0:
            raise ValueError("flash_chance must be in [0, 1]")
        self.flash_chance = float(flash_chance)
        self.flash_voltage = float(flash_voltage)
        self.pending_flash = 0.0

    def advance(self) -> None:
        flash = self.pending_flash
        self.pending_flash = 0.0
        if self.flash_chance and self.rng.random() < self.flash_chance:
            flash += self.flash_voltage
        if flash:
            self.target = max(0.0, self.target + flash)
        super().advance()


def _bolt(ctx, count: int = 1, interval: int = 0, voltage: float = 2.5) -> str:
    """bolt <count> [interval] [voltage] - summon `count` strikes, `interval`
    steps apart; each bolt spikes the hidden target by `voltage` for one step
    and the report shows the lowest reward Genesis scored during the strikes."""
    if count < 1 or interval < 0 or voltage <= 0:
        raise ValueError("bolt needs count>=1, interval>=0, voltage>0")
    records: list[dict] = []
    for index in range(count):
        if index and interval:
            records += ctx.advance(interval)
        ctx.challenge.pending_flash += float(voltage)
        records += ctx.advance(1)
    worst = min(records, key=lambda record: record["reward"])
    return (f"bolt x{count}: {voltage:g}V per strike; "
            f"lowest reward {worst['reward']:.3f} at step {worst['step']}")


CHALLENGE_COMMANDS = {
    "bolt": {
        "run": _bolt,
        "params": {"count": 1, "interval": 0, "voltage": 2.5},
        "help": "bolt <count> [interval] [voltage] - lightning onto the hidden "
                "target; one-step flash, the sky recovers on its own",
    },
}

Challenge = LightningStorm
