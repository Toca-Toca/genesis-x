"""Electric fence challenge with an EC command: zap Genesis on demand.

The fence holds a charge that leaks into its target every step and decays
by 20% per step, so repeated zaps accumulate instead of resetting. Its
CHALLENGE_COMMANDS entry is the Challenge-EC extension surface: the lab
discovers `zap` automatically, while challenges without commands fall
back to the lab's generic strike. All levels are fictional dimensionless
indices.
"""
from __future__ import annotations

import random

from genesis.sandbox.challenge import DynamicField

CHALLENGE_NAME = "electric_fence"
CHALLENGE_CONFIG = {}


class ElectricFence(DynamicField):
    """A fence line: charge accumulates on the wire and leaks into the target."""

    def advance(self) -> None:
        self.charge = max(0.0, getattr(self, "charge", 0.0) * 0.8)
        self.target = max(0.0, self.target + self.charge)
        super().advance()


def _zap(ctx, count: int = 1, interval: int = 0, voltage: float = 1.0,
         hold: int = 3) -> str:
    """zap <count> [interval] [voltage] [hold] - charge the fence `count`
    times, `interval` steps apart; each zap adds `voltage` to the wire and
    the report shows the lowest reward Genesis scored while the current flowed."""
    if count < 1 or interval < 0 or hold < 1:
        raise ValueError("zap needs count>=1, interval>=0, hold>=1")
    records: list[dict] = []
    for index in range(count):
        if index and interval:
            records += ctx.advance(interval)
        ctx.challenge.charge = getattr(ctx.challenge, "charge", 0.0) + float(voltage)
        records += ctx.advance(hold)
    worst = min(records, key=lambda record: record["reward"])
    return (f"zap x{count}: wire charge now {ctx.challenge.charge:.2f}; "
            f"lowest reward {worst['reward']:.3f} at step {worst['step']}")


CHALLENGE_COMMANDS = {
    "zap": {
        "run": _zap,
        "params": {"count": 1, "interval": 0, "voltage": 1.0, "hold": 3},
        "help": "zap <count> [interval] [voltage] [hold] - charge the fence; "
                "repeated zaps accumulate on the wire",
    },
}

Challenge = ElectricFence

