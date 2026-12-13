"""Illustrative abstract challenge; indices have no physical units or meaning."""
from __future__ import annotations

import math
import random

from genesis.sandbox.challenge import ChallengeState, Observation


class RadiationDoseField:
    """Toy periodic dose-index challenge with hidden target state.

    All levels are fictional dimensionless indices, not physical dose values.
    Factory contract: (rng, initial_intensity, initial_volatility, steps, **config).
    Observations expose cosine harmonics of the pulse-cycle phase so a feature
    learner can represent the periodic dose step; feedback reports the previous
    step's signal, so the learned model estimates the current measurement.
    """

    def __init__(self, rng: random.Random, initial_intensity: float,
                 initial_volatility: float, steps: int, *,
                 volatility_profile: str = "medium", pulse_period: int = 6,
                 pulse_width: int = 2, dose_step: float = 0.5):
        if not isinstance(rng, random.Random):
            raise TypeError("rng must be random.Random")
        if not math.isfinite(initial_intensity) or not 0.5 <= initial_intensity <= 5.0:
            raise ValueError("initial_intensity must be in [0.5, 5.0] index units")
        if not math.isfinite(initial_volatility) or initial_volatility <= 0:
            raise ValueError("initial_volatility must be positive and finite")
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        if volatility_profile not in {"low", "medium", "high"}:
            raise ValueError("volatility_profile must be low, medium, or high")
        if not isinstance(pulse_period, int) or pulse_period < 2:
            raise ValueError("pulse_period must be an integer >= 2")
        if not isinstance(pulse_width, int) or not 1 <= pulse_width < pulse_period:
            raise ValueError("pulse_width must be in [1, pulse_period)")
        if not math.isfinite(dose_step) or not 0 < dose_step <= 2.0:
            raise ValueError("dose_step must be in (0, 2.0] index units")

        self._rng = rng
        self._initial_intensity = float(initial_intensity)
        self._volatility = float(initial_volatility)
        self._steps = steps
        self._profile = volatility_profile
        self._pulse_period = pulse_period
        self._pulse_width = pulse_width
        self._dose_step = float(dose_step)
        self._step = 0
        self._target_index = self._initial_intensity
        self._intensity_index = self._initial_intensity
        self._last_signal: float | None = None

    def observe(self) -> Observation:
        noise_sd = max(0.01, self._volatility * 0.15)
        signal = self._target_index + self._rng.gauss(0.0, noise_sd)
        phase = (self._step % self._pulse_period) / self._pulse_period
        features = (
            self._intensity_index,
            signal,
            math.cos(2.0 * math.pi * phase),
            math.cos(4.0 * math.pi * phase),
            math.cos(6.0 * math.pi * phase),
        )
        feedback = self._last_signal
        self._last_signal = signal
        return Observation(
            self._intensity_index, self._volatility, signal,
            features=features, feedback=feedback,
        )

    def advance(self) -> None:
        self._step += 1
        pulse_active = (self._step % self._pulse_period) < self._pulse_width
        self._target_index = self._initial_intensity + (self._dose_step if pulse_active else 0.0)
        self._intensity_index = max(
            0.0, self._intensity_index + self._rng.gauss(0.0, self._volatility * 0.05))
        self._volatility = max(
            0.01, self._volatility + self._rng.gauss(0.0, self._volatility * 0.01))

    def state_for_evaluator(self) -> ChallengeState:
        return ChallengeState(self._target_index, self._intensity_index, self._volatility)
