"""Dynamic scalar challenge. Organism-facing observations never contain target or score."""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
import statistics


@dataclass(frozen=True)
class Observation:
    intensity: float
    volatility: float
    signal: float
    features: tuple[float, ...] = ()
    feedback: float | None = None


@dataclass(frozen=True)
class ChallengeState:
    target: float
    intensity: float
    volatility: float


class DynamicField:
    VOLATILITY_PROFILES = {
        "low": (0.01, 0.25),
        "medium": (0.05, 0.8),
        "high": (0.8, 1.5),
    }

    def __init__(self, rng: random.Random, intensity: float, volatility: float, steps: int,
                 *, volatility_profile: str = "medium"):
        if volatility_profile not in self.VOLATILITY_PROFILES:
            raise ValueError(f"unknown volatility profile: {volatility_profile}")
        self.rng = rng
        self.initial_intensity = intensity
        self.initial_volatility = volatility
        self.steps = steps
        self.volatility_profile = volatility_profile
        self.index = 0
        self.intensity = intensity
        self.volatility = volatility
        self.target = intensity

    @property
    def context(self) -> list[float]:
        """Legacy context from initial conditions."""
        return [self.initial_intensity, self.initial_volatility]

    @staticmethod
    def summarize_context(observations: list[Observation]) -> list[float]:
        """Summarize an observed probe window without using hidden target or evaluator data."""
        if not observations:
            raise ValueError("at least one observation is required")
        mean_intensity = statistics.fmean(item.intensity for item in observations)
        mean_volatility = statistics.fmean(item.volatility for item in observations)
        intensity_change = observations[-1].intensity - observations[0].intensity
        volatility_change = observations[-1].volatility - observations[0].volatility
        return [mean_intensity, mean_volatility, intensity_change, volatility_change]

    def observe(self) -> Observation:
        # Signal represents an imperfect environmental measurement, not the hidden target.
        signal = self.target + self.rng.gauss(0.0, max(0.01, self.volatility * 0.15))
        return Observation(self.intensity, self.volatility, signal)

    def advance(self) -> None:
        self.index += 1
        self.intensity = max(0.0, self.intensity + self.rng.gauss(0.0, self.volatility * 0.1))
        self.target += (self.intensity - self.target) * 0.25
        self.target = max(0.0, self.target + self.rng.gauss(0.0, self.volatility * 0.05))
        self.volatility = max(0.01, self.volatility + self.rng.gauss(0.0, self.volatility * 0.02))

    def state_for_evaluator(self) -> ChallengeState:
        return ChallengeState(self.target, self.intensity, self.volatility)


class PeriodicField(DynamicField):
    """Smooth periodic target: baseline + amplitude*sin(2*pi*step/period)."""

    def __init__(self, rng: random.Random, intensity: float, volatility: float, steps: int,
                 *, volatility_profile: str = "medium"):
        super().__init__(rng, intensity, volatility, steps,
                         volatility_profile=volatility_profile)
        self.baseline = intensity
        self.amplitude = max(0.5, intensity * 0.25)
        self.period = max(4, steps // 2)
        self.target = self._periodic_target()

    def _periodic_target(self) -> float:
        return max(0.0, self.baseline + self.amplitude *
                   math.sin(2.0 * math.pi * self.index / self.period))

    def advance(self) -> None:
        super().advance()
        self.target = self._periodic_target()


class RegimeShiftField(DynamicField):
    """Piecewise-constant target switching from 0.75x to 1.25x intensity halfway."""

    def __init__(self, rng: random.Random, intensity: float, volatility: float, steps: int,
                 *, volatility_profile: str = "medium"):
        super().__init__(rng, intensity, volatility, steps,
                         volatility_profile=volatility_profile)
        self.shift_step = max(1, steps // 2)
        self.target = self._regime_target()

    def _regime_target(self) -> float:
        return self.initial_intensity * (1.25 if self.index >= self.shift_step else 0.75)

    def advance(self) -> None:
        super().advance()
        self.target = self._regime_target()


class CustomPulseField(DynamicField):
    """Bounded deterministic pulse train over a constant baseline.

    Pulse j starts at phase + j*period and lasts pulse_width steps. During a
    pulse target = min(target_ceiling, initial_intensity + amplitude); otherwise
    target = initial_intensity. Observation noise and environmental features
    retain the standard DynamicField rules.
    """

    def __init__(self, rng: random.Random, intensity: float, volatility: float, steps: int,
                 *, volatility_profile: str = "medium", amplitude: float = 1.0,
                 period: int = 6, pulse_width: int = 2, phase: int = 0,
                 target_ceiling: float = 10.0):
        if not math.isfinite(intensity) or intensity <= 0.0:
            raise ValueError("initial intensity must be finite and positive")
        if not math.isfinite(volatility) or volatility <= 0.0:
            raise ValueError("initial volatility must be finite and positive")
        if not isinstance(steps, int) or steps < 2:
            raise ValueError("steps must be an integer of at least 2")
        super().__init__(rng, intensity, volatility, steps,
                         volatility_profile=volatility_profile)
        if not math.isfinite(amplitude) or not 0.0 < amplitude <= 5.0:
            raise ValueError("pulse amplitude must be finite in (0, 5]")
        if not isinstance(period, int) or not 2 <= period <= max(2, steps):
            raise ValueError("pulse period must be an integer between 2 and steps")
        if not isinstance(pulse_width, int) or not 1 <= pulse_width < period:
            raise ValueError("pulse width must be positive and less than the period")
        if not isinstance(phase, int) or not 0 <= phase < period:
            raise ValueError("pulse phase must be an integer in [0, period)")
        if not math.isfinite(target_ceiling) or target_ceiling <= intensity:
            raise ValueError("target ceiling must be finite and greater than initial intensity")
        self.amplitude = amplitude
        self.period = period
        self.pulse_width = pulse_width
        self.phase = phase
        self.target_ceiling = target_ceiling
        self.target = self._pulse_target()

    def _pulse_target(self) -> float:
        active = ((self.index - self.phase) % self.period) < self.pulse_width
        if active:
            return min(self.target_ceiling, self.initial_intensity + self.amplitude)
        return self.initial_intensity

    def advance(self) -> None:
        super().advance()
        self.target = self._pulse_target()


class NoiseShiftField(DynamicField):
    """Target follows DynamicField; observation-noise SD quadruples halfway."""

    def observe(self) -> Observation:
        multiplier = 1.0 if self.index < max(1, self.steps // 2) else 4.0
        signal = self.target + self.rng.gauss(0.0, max(0.01, self.volatility * 0.15) * multiplier)
        return Observation(self.intensity, self.volatility, signal)
