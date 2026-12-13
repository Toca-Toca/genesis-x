"""Synthetic API traffic-burst challenge with capacity and latency pressure."""
from __future__ import annotations

import math
import random

from genesis.sandbox.challenge import ChallengeState, Observation


CHALLENGE_NAME = "api_traffic_burst"
CHALLENGE_CONFIG = {
    "base_rps_per_index": 100.0,
    "capacity_per_replica": 30.0,
    "burst_multiplier": 2.5,
    "burst_period": 12,
    "burst_width": 3,
    "baseline_latency_ms": 50.0,
}


class Challenge:
    """Model API traffic bursts and the replica count needed for current demand."""

    def __init__(
        self,
        rng: random.Random,
        initial_intensity: float,
        initial_volatility: float,
        steps: int,
        *,
        base_rps_per_index: float = 100.0,
        capacity_per_replica: float = 30.0,
        burst_multiplier: float = 2.5,
        burst_period: int = 12,
        burst_width: int = 3,
        baseline_latency_ms: float = 50.0,
    ):
        if not isinstance(rng, random.Random):
            raise TypeError("rng must be random.Random")
        if not math.isfinite(initial_intensity) or not 0.5 <= initial_intensity <= 5.0:
            raise ValueError("initial_intensity must be in [0.5, 5.0]")
        if not math.isfinite(initial_volatility) or initial_volatility <= 0:
            raise ValueError("initial_volatility must be positive and finite")
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be positive")
        if not math.isfinite(base_rps_per_index) or base_rps_per_index <= 0:
            raise ValueError("base_rps_per_index must be positive and finite")
        if not math.isfinite(capacity_per_replica) or capacity_per_replica <= 0:
            raise ValueError("capacity_per_replica must be positive and finite")
        if not math.isfinite(burst_multiplier) or burst_multiplier < 1:
            raise ValueError("burst_multiplier must be at least 1")
        if not isinstance(burst_period, int) or burst_period < 2:
            raise ValueError("burst_period must be an integer at least 2")
        if not isinstance(burst_width, int) or not 1 <= burst_width < burst_period:
            raise ValueError("burst_width must be positive and less than burst_period")
        if not math.isfinite(baseline_latency_ms) or baseline_latency_ms <= 0:
            raise ValueError("baseline_latency_ms must be positive and finite")

        self.rng = rng
        self.initial_intensity = float(initial_intensity)
        self.initial_volatility = float(initial_volatility)
        self.steps = steps
        self.base_rps_per_index = float(base_rps_per_index)
        self.capacity_per_replica = float(capacity_per_replica)
        self.burst_multiplier = float(burst_multiplier)
        self.burst_period = burst_period
        self.burst_width = burst_width
        self.baseline_latency_ms = float(baseline_latency_ms)
        self.normal_rps = self.initial_intensity * self.base_rps_per_index
        self.index = 0
        self.rps = self.normal_rps
        self.volatility = self.initial_volatility
        self.required_replicas = self._replica_requirement(self.rps)
        self.latency_ms = self._latency_for(self.rps, self.required_replicas)
        self.error_rate = self._error_rate_for(self.rps, self.required_replicas)

    def _replica_requirement(self, rps: float) -> int:
        return max(1, math.ceil(rps / self.capacity_per_replica))

    def _latency_for(self, rps: float, replicas: int) -> float:
        utilization = rps / (replicas * self.capacity_per_replica)
        overload = max(0.0, utilization - 0.70)
        return self.baseline_latency_ms * (1.0 + 4.0 * overload * overload)

    def _error_rate_for(self, rps: float, replicas: int) -> float:
        utilization = rps / (replicas * self.capacity_per_replica)
        if utilization <= 0.90:
            return 0.0
        return min(0.25, (utilization - 0.90) * 0.25)

    def observe(self) -> Observation:
        noise_scale = max(0.05, self.volatility * 0.30)
        signal = self.required_replicas + self.rng.gauss(0.0, noise_scale)
        return Observation(self.rps, self.volatility, signal)

    def advance(self) -> None:
        self.index += 1
        burst_active = (self.index % self.burst_period) < self.burst_width
        demand_multiplier = self.burst_multiplier if burst_active else 1.0
        demand_noise = self.rng.gauss(1.0, max(0.02, self.initial_volatility * 0.08))
        self.rps = max(1.0, self.normal_rps * demand_multiplier * demand_noise)
        self.required_replicas = self._replica_requirement(self.rps)
        self.latency_ms = self._latency_for(self.rps, self.required_replicas)
        self.error_rate = self._error_rate_for(self.rps, self.required_replicas)
        demand_pressure = min(1.0, self.error_rate * 4.0)
        self.volatility = max(
            0.01,
            self.initial_volatility
            + (self.initial_volatility * demand_pressure)
            + self.rng.gauss(0.0, self.initial_volatility * 0.02),
        )

    def state_for_evaluator(self) -> ChallengeState:
        return ChallengeState(
            float(self.required_replicas),
            self.rps,
            self.volatility,
        )
