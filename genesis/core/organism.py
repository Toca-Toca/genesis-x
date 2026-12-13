"""Minimal numeric organism with bounded adaptation."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
import math
import statistics
from .memory import ExperienceMemory
from genesis.sandbox.challenge import Observation


def learning_observation(observation: Observation) -> Observation:
    if observation.features:
        return observation
    return Observation(
        observation.intensity,
        observation.volatility,
        observation.signal,
        features=(observation.intensity, observation.volatility, observation.signal),
        feedback=observation.signal,
    )


@dataclass
class Genesis:
    genome: float = 0.0
    learning_rate: float = 0.25
    max_step: float = 1.0
    signal_history: list[float] = field(default_factory=list)
    feature_weights: list[float] = field(default_factory=list)
    feature_covariance: list[list[float]] = field(default_factory=list)
    pending_features: list[float] | None = None
    feature_updates: int = 0

    def initialize(self, memory: ExperienceMemory, context: list[float], *,
                   max_memory_distance: float = 0.20,
                   context_scales: list[float] | None = None,
                   memory_strategy: str = "nearest",
                   memory_weight: float = 1.0) -> bool:
        if not 0.0 <= memory_weight <= 1.0:
            raise ValueError("memory_weight must be between 0 and 1")
        if memory_weight == 0.0:
            return False
        retrieval_strategy = memory_strategy
        if memory_strategy.startswith("blend_"):
            retrieval_strategy = memory_strategy.removeprefix("blend_")
        retrieved = memory.retrieve(context, max_distance=max_memory_distance,
                                   context_scales=context_scales, strategy=retrieval_strategy)
        if retrieved is not None:
            self.genome = (1.0 - memory_weight) * self.genome + memory_weight * retrieved
            return True
        return False

    def adapt(self, observation: Observation, *, learn: bool = True) -> None:
        if observation.features:
            self._adapt_from_features(observation, learn=learn)
            return
        if not learn:
            raise ValueError("frozen evaluation requires an observation with features")

        history = self.signal_history
        if not history:
            delta = max(-self.max_step, min(self.max_step, observation.signal - self.genome))
            self.genome += self.learning_rate * delta
            history.append(observation.signal)
            return

        baseline = statistics.median(history[-12:])
        noise_scale = max(0.01, observation.volatility * 0.15)
        change_threshold = max(0.15, min(0.45, noise_scale * 2.0))
        signal_change = observation.signal - baseline

        if abs(signal_change) >= change_threshold:
            target = observation.signal
            rate = min(0.85, max(self.learning_rate, 0.75))
        elif abs(self.genome - baseline) >= change_threshold:
            target = baseline
            rate = min(0.85, max(self.learning_rate, 0.75))
        else:
            target = baseline
            rate = min(0.10, max(0.02, self.learning_rate * 0.20))

        delta = max(-self.max_step, min(self.max_step, target - self.genome))
        self.genome += rate * delta
        history.append(observation.signal)
        del history[:-12]

    @staticmethod
    def _feature_basis(features: tuple[float, ...]) -> list[float]:
        if not features or not all(math.isfinite(value) for value in features):
            raise ValueError("features must contain finite values")
        if len(features) > 6:
            raise ValueError(
                "feature count is limited to 6; the polynomial basis grows as 2**n")
        basis = [1.0]
        for size in range(1, len(features) + 1):
            for indexes in combinations(range(len(features)), size):
                product = 1.0
                for index in indexes:
                    product *= features[index]
                basis.append(product)
        return basis

    def _adapt_from_features(self, observation: Observation, *, learn: bool) -> None:
        """Fit delayed outcomes, then predict the current target from visible features."""
        basis = self._feature_basis(observation.features)
        if not self.feature_weights:
            if not learn:
                raise ValueError("frozen evaluation requires a trained feature model")
            self.feature_weights = [0.0] * len(basis)
            self.feature_covariance = [
                [100.0 if row == column else 0.0 for column in range(len(basis))]
                for row in range(len(basis))
            ]
        elif len(self.feature_weights) != len(basis):
            raise ValueError("feature count changed during adaptive learning")

        if learn and observation.feedback is not None:
            if not math.isfinite(observation.feedback):
                raise ValueError("feedback must be finite")
            if self.pending_features is not None:
                pending_basis = self._feature_basis(tuple(self.pending_features))
                projected = [
                    sum(self.feature_covariance[row][column] * pending_basis[column]
                        for column in range(len(basis)))
                    for row in range(len(basis))
                ]
                denominator = 1.0 + sum(
                    pending_basis[index] * projected[index]
                    for index in range(len(basis))
                )
                prediction = sum(
                    self.feature_weights[index] * pending_basis[index]
                    for index in range(len(basis))
                )
                error = observation.feedback - prediction
                self.feature_weights = [
                    weight + projected[index] * error / denominator
                    for index, weight in enumerate(self.feature_weights)
                ]
                self.feature_covariance = [
                    [
                        self.feature_covariance[row][column]
                        - projected[row] * projected[column] / denominator
                        for column in range(len(basis))
                    ]
                    for row in range(len(basis))
                ]
                self.feature_updates += 1

        if self.feature_updates:
            self.genome = max(
                0.0,
                sum(self.feature_weights[index] * basis[index]
                    for index in range(len(basis))),
            )
        if learn:
            self.pending_features = list(observation.features)
            self.signal_history.append(observation.signal)
            del self.signal_history[:-12]

    def adaptive_state(self) -> dict[str, object]:
        return {
            "feature_weights": self.feature_weights,
            "feature_covariance": self.feature_covariance,
            "pending_features": self.pending_features,
            "signal_history": self.signal_history,
            "feature_updates": self.feature_updates,
        }

    def load_adaptive_state(self, state: dict[str, object]) -> None:
        weights = state.get("feature_weights", [])
        covariance = state.get("feature_covariance", [])
        pending = state.get("pending_features")
        history = state.get("signal_history", [])
        updates = state.get("feature_updates", 0)
        if not isinstance(weights, list) or not isinstance(covariance, list):
            raise ValueError("adaptive model state has invalid weights or covariance")
        if pending is not None and not isinstance(pending, list):
            raise ValueError("adaptive model state has invalid pending features")
        if not isinstance(history, list):
            raise ValueError("adaptive model state has invalid signal history")
        if not isinstance(updates, int) or updates < 0:
            raise ValueError("adaptive model state has invalid update count")
        parsed_weights = [float(value) for value in weights]
        parsed_covariance = [
            [float(value) for value in row] for row in covariance
        ]
        parsed_pending = (
            [float(value) for value in pending] if pending is not None else None
        )
        parsed_history = [float(value) for value in history]
        size = len(parsed_weights)
        if (not all(math.isfinite(value) for value in parsed_weights)
                or not all(math.isfinite(value) for row in parsed_covariance for value in row)
                or not all(math.isfinite(value) for value in parsed_history)
                or (parsed_pending is not None
                    and not all(math.isfinite(value) for value in parsed_pending))):
            raise ValueError("adaptive model state values must be finite")
        if size and size & (size - 1):
            raise ValueError("adaptive model weight count is not a valid feature-basis size")
        if bool(parsed_covariance) != bool(size) or (
                parsed_covariance
                and (len(parsed_covariance) != size
                     or any(len(row) != size for row in parsed_covariance))):
            raise ValueError("adaptive model covariance dimensions do not match its weights")
        if size and parsed_pending is not None and size != 2 ** len(parsed_pending):
            raise ValueError("adaptive model feature dimensions do not match pending features")
        self.feature_weights = parsed_weights
        self.feature_covariance = parsed_covariance
        self.pending_features = (
            parsed_pending
        )
        self.signal_history = parsed_history
        self.feature_updates = updates
