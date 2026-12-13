"""Small template for a user-defined challenge loaded by the Genesis CLI."""
from __future__ import annotations

import math
import random

from genesis.sandbox.challenge import ChallengeState, Observation

CHALLENGE_NAME = "example_constant"
CHALLENGE_CONFIG = {}


class Challenge:
    """Factory contract: (rng, initial_intensity, initial_volatility, steps, **config)."""

    def __init__(self, rng: random.Random, initial_intensity: float,
                 initial_volatility: float, steps: int):
        self.rng = rng
        self.target = float(initial_intensity)
        self.intensity = float(initial_intensity)
        self.volatility = float(initial_volatility)
        self.steps = steps
        self.index = 0

    def observe(self) -> Observation:
        signal = self.target + self.rng.gauss(0.0, max(0.01, self.volatility * 0.15))
        return Observation(self.intensity, self.volatility, signal)

    def advance(self) -> None:
        self.index += 1
        self.intensity = max(0.0, self.intensity + self.rng.gauss(0.0, self.volatility * 0.05))
        self.target = self.intensity

    def state_for_evaluator(self) -> ChallengeState:
        return ChallengeState(self.target, self.intensity, self.volatility)
