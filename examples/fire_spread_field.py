"""Synthetic fire-spread challenge with weather, fuel, and terrain indices."""
from __future__ import annotations

import math
import random

from genesis.sandbox.challenge import ChallengeState, Observation


CHALLENGE_NAME = "fire_spread"
CHALLENGE_CONFIG = {
    "wind_base_kph": 12.0,
    "humidity_base": 0.45,
    "slope_index": 0.10,
    "spotting_probability": 0.12,
    "fuel_burn_rate": 0.008,
}
CHALLENGE_BENCHMARK = {
    "version": 1,
    "steps": 240,
    "warmup_steps": 30,
    "seeds": [821, 1907, 4411],
    "sensor_noise_scale": 0.20,
    "metrics": {
        "error_scale": "sensor_noise",
        "mean_error_limit": 2.0,
        "p95_error_limit": 4.0,
        "require_baseline_improvement": True,
        "recovery_error_limit": 4.0,
        "recovery_limit_steps": 15,
        "recovery_hold_steps": 5,
    },
    "training": {
        "steps": 360,
        "seeds": [3257, 9831, 15013],
        "scenarios": [
            {
                "name": "training-mild-dry",
                "initial_intensity": 2.8,
                "initial_volatility": 0.18,
                "config": {
                    "wind_base_kph": 14.0, "humidity_base": 0.38,
                    "slope_index": 0.20, "spotting_probability": 0.10,
                    "fuel_burn_rate": 0.009,
                },
                "events": [{
                    "step": 120, "type": "weather_shift",
                    "wind_delta_kph": 12.0, "humidity_delta": -0.10,
                }],
            },
            {
                "name": "training-wet",
                "initial_intensity": 3.8,
                "initial_volatility": 0.28,
                "config": {
                    "wind_base_kph": 9.0, "humidity_base": 0.70,
                    "slope_index": -0.10, "spotting_probability": 0.08,
                    "fuel_burn_rate": 0.007,
                },
                "events": [{
                    "step": 120, "type": "weather_shift",
                    "wind_delta_kph": 18.0, "humidity_delta": -0.12,
                }],
            },
            {
                "name": "training-gusty",
                "initial_intensity": 1.8,
                "initial_volatility": 0.30,
                "config": {
                    "wind_base_kph": 27.0, "humidity_base": 0.25,
                    "slope_index": 0.50, "spotting_probability": 0.25,
                    "fuel_burn_rate": 0.012,
                },
                "events": [{
                    "step": 120, "type": "weather_shift",
                    "wind_delta_kph": 15.0, "humidity_delta": -0.10,
                }],
            },
            {
                "name": "training-extreme-dry",
                "initial_intensity": 4.0,
                "initial_volatility": 0.34,
                "config": {
                    "wind_base_kph": 30.0, "humidity_base": 0.20,
                    "slope_index": 0.70, "spotting_probability": 0.28,
                    "fuel_burn_rate": 0.0065,
                },
                "events": [{
                    "step": 120, "type": "weather_shift",
                    "wind_delta_kph": 28.0, "humidity_delta": -0.15,
                }],
            },
            {
                "name": "training-low-fuel",
                "initial_intensity": 1.0,
                "initial_volatility": 0.26,
                "config": {
                    "wind_base_kph": 23.0, "humidity_base": 0.50,
                    "slope_index": -0.20, "spotting_probability": 0.22,
                    "fuel_burn_rate": 0.013,
                },
                "events": [{
                    "step": 120, "type": "weather_shift",
                    "wind_delta_kph": 17.0, "humidity_delta": -0.17,
                }],
            },
        ],
    },
    "scenarios": [
        {
            "name": "moderate-dry-slope",
            "initial_intensity": 3.0,
            "initial_volatility": 0.20,
            "config": {
                "wind_base_kph": 18.0, "humidity_base": 0.30,
                "slope_index": 0.55, "spotting_probability": 0.18,
                "fuel_burn_rate": 0.008,
            },
            "events": [{
                "step": 120, "type": "weather_shift",
                "wind_delta_kph": 20.0, "humidity_delta": -0.15,
            }],
        },
        {
            "name": "wet-calm",
            "initial_intensity": 2.5,
            "initial_volatility": 0.12,
            "config": {
                "wind_base_kph": 5.0, "humidity_base": 0.78,
                "slope_index": -0.15, "spotting_probability": 0.06,
                "fuel_burn_rate": 0.010,
            },
            "events": [{
                "step": 120, "type": "weather_shift",
                "wind_delta_kph": 25.0, "humidity_delta": -0.20,
            }],
        },
        {
            "name": "dry-gusty",
            "initial_intensity": 4.2,
            "initial_volatility": 0.32,
            "config": {
                "wind_base_kph": 32.0, "humidity_base": 0.18,
                "slope_index": 0.75, "spotting_probability": 0.30,
                "fuel_burn_rate": 0.006,
            },
            "events": [{
                "step": 120, "type": "weather_shift",
                "wind_delta_kph": 30.0, "humidity_delta": -0.10,
            }],
        },
        {
            "name": "low-fuel-cross-slope",
            "initial_intensity": 1.2,
            "initial_volatility": 0.25,
            "config": {
                "wind_base_kph": 24.0, "humidity_base": 0.48,
                "slope_index": -0.25, "spotting_probability": 0.22,
                "fuel_burn_rate": 0.014,
            },
            "events": [{
                "step": 120, "type": "weather_shift",
                "wind_delta_kph": 18.0, "humidity_delta": -0.18,
            }],
        },
    ],
}


class Challenge:
    """Toy fire behavior field with wind, humidity, slope, fuel, and spot fire effects."""

    def __init__(
        self,
        rng: random.Random,
        initial_intensity: float,
        initial_volatility: float,
        steps: int,
        *,
        wind_base_kph: float = 12.0,
        humidity_base: float = 0.45,
        slope_index: float = 0.10,
        spotting_probability: float = 0.12,
        fuel_burn_rate: float = 0.008,
    ):
        if not isinstance(rng, random.Random):
            raise TypeError("rng must be random.Random")
        if not math.isfinite(initial_intensity) or not 0.5 <= initial_intensity <= 5.0:
            raise ValueError("initial_intensity must be in [0.5, 5.0]")
        if not math.isfinite(initial_volatility) or initial_volatility <= 0:
            raise ValueError("initial_volatility must be positive and finite")
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be positive")
        if not math.isfinite(wind_base_kph) or wind_base_kph < 0:
            raise ValueError("wind_base_kph must be non-negative and finite")
        if not math.isfinite(humidity_base) or not 0.0 < humidity_base < 1.0:
            raise ValueError("humidity_base must be between 0 and 1")
        if not math.isfinite(slope_index) or not -1.0 <= slope_index <= 1.0:
            raise ValueError("slope_index must be between -1 and 1")
        if not math.isfinite(spotting_probability) or not 0.0 <= spotting_probability <= 1.0:
            raise ValueError("spotting_probability must be between 0 and 1")
        if not math.isfinite(fuel_burn_rate) or not 0.0 < fuel_burn_rate <= 0.1:
            raise ValueError("fuel_burn_rate must be in (0, 0.1]")

        self.rng = rng
        self.initial_intensity = float(initial_intensity)
        self.initial_volatility = float(initial_volatility)
        self.steps = steps
        self.wind_base_kph = float(wind_base_kph)
        self.humidity_base = float(humidity_base)
        self.slope_index = float(slope_index)
        self.spotting_probability = float(spotting_probability)
        self.fuel_burn_rate = float(fuel_burn_rate)

        self.index = 0
        self.fuel_load = self.initial_intensity
        self.wind_kph = self.wind_base_kph
        self.humidity = self.humidity_base
        self.ember_activity = 0.0
        self.spread_index = self._calculate_spread_index()
        self.volatility = self.initial_volatility
        self._last_spread_measurement = self.spread_index
        self._feedback_ready = False

    def _calculate_spread_index(self) -> float:
        wind_factor = 1.0 + (self.wind_kph / 40.0)
        moisture_factor = max(0.15, 1.0 - self.humidity)
        slope_factor = 1.0 + max(-0.30, self.slope_index)
        ember_factor = 1.0 + (0.8 * self.ember_activity)
        spread = self.fuel_load * wind_factor * moisture_factor * slope_factor * ember_factor
        return max(0.05, spread)

    def observe(self) -> Observation:
        noise_scale = max(0.01, self.volatility * 0.20)
        signal = (
            self._last_spread_measurement + self.rng.gauss(0.0, noise_scale)
            if self._feedback_ready else 0.0
        )
        features = (
            self.fuel_load / 5.0,
            (1.0 + self.wind_kph / 40.0) / 3.25,
            1.0 - self.humidity,
            (1.0 + max(-0.30, self.slope_index)) / 2.0,
            (1.0 + 0.8 * self.ember_activity) / 1.8,
        )
        return Observation(
            self.fuel_load,
            self.volatility,
            signal,
            features=features,
            feedback=signal if self._feedback_ready else None,
        )

    def advance(self) -> None:
        self.index += 1
        self._last_spread_measurement = self.spread_index
        self._feedback_ready = True

        wind_change = self.rng.gauss(0.0, max(1.0, self.initial_volatility * 8.0))
        self.wind_kph = max(0.0, min(90.0, self.wind_kph + wind_change))

        humidity_change = self.rng.gauss(
            0.0,
            max(0.01, self.initial_volatility * 0.04),
        )
        self.humidity = max(0.05, min(0.95, self.humidity + humidity_change))

        gust_factor = max(0.0, (self.wind_kph - 20.0) / 30.0)
        self.ember_activity = (
            1.0
            if self.rng.random() < min(
                0.45,
                self.spotting_probability + (gust_factor * self.spotting_probability),
            )
            else 0.0
        )

        self.fuel_load = max(
            0.05,
            self.fuel_load * (1.0 - self.fuel_burn_rate),
        )
        previous_spread = self.spread_index
        self.spread_index = self._calculate_spread_index()

        weather_pressure = abs(self.spread_index - previous_spread)
        self.volatility = max(
            0.01,
            min(
                2.0,
                self.initial_volatility
                + (weather_pressure * 0.12)
                + (self.wind_kph / 150.0),
            ),
        )

    def apply_weather_shift(self, *, wind_delta_kph: float,
                            humidity_delta: float) -> None:
        if not math.isfinite(wind_delta_kph) or not math.isfinite(humidity_delta):
            raise ValueError("weather shifts must be finite")
        self.wind_kph = max(0.0, min(90.0, self.wind_kph + wind_delta_kph))
        self.humidity = max(0.05, min(0.95, self.humidity + humidity_delta))
        self.spread_index = self._calculate_spread_index()

    def apply_benchmark_event(self, event: dict[str, object]) -> None:
        if event.get("type") != "weather_shift":
            raise ValueError(f"unsupported benchmark event: {event.get('type')!r}")
        wind_delta = event.get("wind_delta_kph")
        humidity_delta = event.get("humidity_delta")
        if (not isinstance(wind_delta, (int, float))
                or not isinstance(humidity_delta, (int, float))):
            raise ValueError("weather_shift events need numeric wind and humidity deltas")
        self.apply_weather_shift(
            wind_delta_kph=float(wind_delta),
            humidity_delta=float(humidity_delta),
        )

    def state_for_evaluator(self) -> ChallengeState:
        return ChallengeState(
            float(self.spread_index),
            float(self.fuel_load),
            float(self.volatility),
        )
