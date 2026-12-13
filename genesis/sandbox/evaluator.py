"""External evaluator; its results are not passed to the organism."""
from __future__ import annotations

from genesis.core.organism import Genesis
from genesis.sandbox.challenge import ChallengeState


def evaluate(organism: Genesis, state: ChallengeState) -> tuple[float, float]:
    distance = abs(organism.genome - state.target)
    reward = 1.0 / (1.0 + distance)
    return reward, distance
