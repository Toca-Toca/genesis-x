"""Storm families: hostile dynamics that stress-test bounded adaptation.

All levels are fictional dimensionless indices, not physical weather.
Every factory follows the sandbox contract
(rng, initial_intensity, initial_volatility, steps, **config), hides its
target from Observation, and keeps targets bounded and finite.
"""
from __future__ import annotations

import math
import random

from genesis.sandbox.challenge import DynamicField, Observation


def _validate_common(initial_intensity: float, initial_volatility: float,
                     steps: int) -> None:
    if not math.isfinite(initial_intensity) or initial_intensity <= 0:
        raise ValueError("initial_intensity must be finite and positive")
    if not math.isfinite(initial_volatility) or initial_volatility <= 0:
        raise ValueError("initial_volatility must be finite and positive")
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")


class TurbulenceField(DynamicField):
    """Multi-frequency wave sum: smooth but never still, like open storm water."""

    def __init__(self, rng: random.Random, initial_intensity: float,
                 initial_volatility: float, steps: int, *, components: int = 3):
        super().__init__(rng, initial_intensity, initial_volatility, steps)
        _validate_common(initial_intensity, initial_volatility, steps)
        if not isinstance(components, int) or not 2 <= components <= 4:
            raise ValueError("components must be an integer in [2, 4]")
        periods = sorted(rng.sample([17, 31, 53, 79, 101], components))
        self._waves = [
            (rng.uniform(0.15, 0.4), period, rng.uniform(0.0, 2.0 * math.pi))
            for period in periods
        ]
        self.target = self._turbulent_target()

    def _turbulent_target(self) -> float:
        swell = sum(amplitude * math.sin(2.0 * math.pi * self.index / period + phase)
                    for amplitude, period, phase in self._waves)
        return max(0.0, self.initial_intensity * (1.0 + swell))

    def advance(self) -> None:
        self.index += 1
        self.intensity = max(0.0, self.intensity + self.rng.gauss(0.0, self.volatility * 0.1))
        self.volatility = max(0.01, self.volatility + self.rng.gauss(0.0, self.volatility * 0.02))
        self.target = self._turbulent_target()


class SquallField(DynamicField):
    """Sudden gusts: the target jumps without warning, holds briefly, then ends.

    Gusts arrive after a random gap, may point up or down, and last a few
    steps. Between gusts the target rests at the initial intensity.
    """

    def __init__(self, rng: random.Random, initial_intensity: float,
                 initial_volatility: float, steps: int, *, min_gap: int = 8,
                 max_gap: int = 30, max_amplitude: float = 1.5,
                 gust_length: int = 4):
        super().__init__(rng, initial_intensity, initial_volatility, steps)
        _validate_common(initial_intensity, initial_volatility, steps)
        if not isinstance(min_gap, int) or min_gap < 1:
            raise ValueError("min_gap must be a positive integer")
        if not isinstance(max_gap, int) or max_gap < min_gap:
            raise ValueError("max_gap must be an integer >= min_gap")
        if not math.isfinite(max_amplitude) or not 0.1 <= max_amplitude <= 3.0:
            raise ValueError("max_amplitude must be in [0.1, 3.0]")
        if not isinstance(gust_length, int) or not 1 <= gust_length <= 10:
            raise ValueError("gust_length must be an integer in [1, 10]")
        self._min_gap = min_gap
        self._max_gap = max_gap
        self._max_amplitude = max_amplitude
        self._gust_length = gust_length
        self._gust_end = 0
        self._gust_target = initial_intensity
        self._next_gust = self._schedule_gust()
        self.target = initial_intensity

    def _schedule_gust(self) -> int:
        return self.index + self.rng.randint(self._min_gap, self._max_gap)

    def _squall_target(self) -> float:
        if self._gust_end <= 0:
            return self.initial_intensity
        if self.index >= self._gust_end:
            self._gust_end = 0
            self._next_gust = self._schedule_gust()
            return self.initial_intensity
        return self._gust_target

    def advance(self) -> None:
        self.index += 1
        self.intensity = max(0.0, self.intensity + self.rng.gauss(0.0, self.volatility * 0.05))
        self.volatility = max(0.01, self.volatility + self.rng.gauss(0.0, self.volatility * 0.02))
        if self._gust_end <= 0 and self.index >= self._next_gust:
            direction = 1.0 if self.rng.random() < 0.6 else -1.0
            amplitude = self.rng.uniform(0.3, self._max_amplitude)
            self._gust_target = max(0.0, self.initial_intensity + direction * amplitude)
            self._gust_end = self.index + self.rng.randint(1, self._gust_length)
        self.target = self._squall_target()


class LightningField(DynamicField):
    """A calm level broken by rare one-step extreme spikes.

    Almost every step the target equals the initial intensity; with small
    probability the target leaps far away for exactly one step. The trap for
    an adapter: overreacting to lightning is worse than ignoring drizzle.
    """

    def __init__(self, rng: random.Random, initial_intensity: float,
                 initial_volatility: float, steps: int, *,
                 strike_probability: float = 0.05,
                 strike_multiplier: float = 2.5):
        super().__init__(rng, initial_intensity, initial_volatility, steps)
        _validate_common(initial_intensity, initial_volatility, steps)
        if not math.isfinite(strike_probability) or not 0.0 < strike_probability <= 0.2:
            raise ValueError("strike_probability must be in (0, 0.2]")
        if not math.isfinite(strike_multiplier) or not 1.5 <= strike_multiplier <= 4.0:
            raise ValueError("strike_multiplier must be in [1.5, 4.0]")
        self._strike_probability = strike_probability
        self._strike_multiplier = strike_multiplier
        self.target = initial_intensity

    def advance(self) -> None:
        self.index += 1
        self.intensity = max(0.0, self.intensity + self.rng.gauss(0.0, self.volatility * 0.05))
        self.volatility = max(0.01, self.volatility + self.rng.gauss(0.0, self.volatility * 0.02))
        if self.rng.random() < self._strike_probability:
            self.target = self.initial_intensity * self._strike_multiplier
        else:
            self.target = self.initial_intensity


class EscalatingStormField(DynamicField):
    """The parent storm dynamics, but the observation noise ramps up over time.

    A slow-moving target wrapped in measurement noise that multiplies from 1x
    to final_noise_multiplier across the run: the longer Genesis survives,
    the harder it is to see.
    """

    def __init__(self, rng: random.Random, initial_intensity: float,
                 initial_volatility: float, steps: int, *,
                 final_noise_multiplier: float = 4.0):
        super().__init__(rng, initial_intensity, initial_volatility, steps)
        _validate_common(initial_intensity, initial_volatility, steps)
        if not math.isfinite(final_noise_multiplier) or not 1.0 <= final_noise_multiplier <= 6.0:
            raise ValueError("final_noise_multiplier must be in [1.0, 6.0]")
        self._final_noise = final_noise_multiplier

    def observe(self) -> Observation:
        ramp = self.index / max(1, self.steps - 1)
        multiplier = 1.0 + (self._final_noise - 1.0) * ramp
        noise_sd = max(0.01, self.volatility * 0.15) * multiplier
        signal = self.target + self.rng.gauss(0.0, noise_sd)
        return Observation(self.intensity, self.volatility, signal)


class ChaoticField(DynamicField):
    """Deterministic chaos: the logistic map scaled around the initial level.

    The target follows x <- r*x*(1-x) with r in the chaotic regime. Perfectly
    deterministic, seeded, bounded — and fundamentally unpredictable for any
    horizon: the honest ceiling for what "storm-proof" can mean.
    """

    def __init__(self, rng: random.Random, initial_intensity: float,
                 initial_volatility: float, steps: int, *,
                 growth_rate: float = 3.9):
        super().__init__(rng, initial_intensity, initial_volatility, steps)
        _validate_common(initial_intensity, initial_volatility, steps)
        if not math.isfinite(growth_rate) or not 3.57 <= growth_rate <= 4.0:
            raise ValueError("growth_rate must be in [3.57, 4.0]")
        self._growth_rate = growth_rate
        self._state = rng.uniform(0.25, 0.75)
        self.target = self._chaotic_target()

    def _chaotic_target(self) -> float:
        return max(0.0, self.initial_intensity * (0.5 + self._state))

    def advance(self) -> None:
        self.index += 1
        self._state = self._growth_rate * self._state * (1.0 - self._state)
        self.intensity = max(0.0, self.intensity + self.rng.gauss(0.0, self.volatility * 0.02))
        self.volatility = max(0.01, self.volatility + self.rng.gauss(0.0, self.volatility * 0.01))
        self.target = self._chaotic_target()


STORM_FAMILIES = {
    "turbulence": TurbulenceField,
    "squall": SquallField,
    "lightning": LightningField,
    "escalating_storm": EscalatingStormField,
    "chaotic": ChaoticField,
}
