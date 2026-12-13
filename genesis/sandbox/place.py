"""Place: a 3D digital world that hosts phenomena and moves the organism.

A place answers "where is Genesis", not "what does it face". Everything is
numeric: the world is a set of regions positioned in space, the organism has a
position, and the observation at each step describes the field at that
position. The hidden target used by the evaluator is the local target at the
organism's current position; it is never exposed through Observation.

Contract for any Place (script-defined or built-in):
    Place(rng, **config)
    .observe() -> Observation          # local phenomena; features <= 6 floats
    .advance() -> None
    .position() -> (x, y, z)           # where the organism currently is
    .region_ids() -> list[str]         # static region layout, non-empty
    .region_id() -> str                # active region, member of region_ids()
    .state_for_evaluator() -> ChallengeState
    .export_state()/.load_state(dict)  # optional; enables checkpoint resume
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import random

from genesis.sandbox.challenge import (CustomPulseField, DynamicField,
                                       NoiseShiftField, Observation,
                                       PeriodicField, RegimeShiftField)
from genesis.sandbox.radiation import RadiationDoseField
from genesis.sandbox.storm import STORM_FAMILIES

PLACE_FAMILIES = {
    "dynamic": DynamicField,
    "periodic": PeriodicField,
    "regime_shift": RegimeShiftField,
    "noise_shift": NoiseShiftField,
    "custom_pulse": CustomPulseField,
    "radiation_dose": RadiationDoseField,
    **STORM_FAMILIES,
}

MAX_PLACE_FEATURES = 6


@dataclass(frozen=True)
class RegionSpec:
    """One region of a composite place: a challenge family pinned in space."""
    name: str
    center: tuple[float, float, float]
    radius: float
    family: str
    initial_intensity: float
    initial_volatility: float
    config: dict

    @classmethod
    def from_dict(cls, spec: dict) -> "RegionSpec":
        if not isinstance(spec, dict):
            raise ValueError("each region must be a dictionary")
        name = spec.get("name")
        center = spec.get("center")
        radius = spec.get("radius")
        family = spec.get("family")
        intensity = spec.get("initial_intensity")
        volatility = spec.get("initial_volatility")
        config = spec.get("config", {})
        if not isinstance(name, str) or not name.strip():
            raise ValueError("region name must be a non-empty string")
        if (not isinstance(center, list) or len(center) != 3
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in center)):
            raise ValueError("region center must be [x, y, z] finite numbers")
        if not isinstance(radius, (int, float)) or not math.isfinite(radius) or radius <= 0:
            raise ValueError("region radius must be a positive finite number")
        if family not in PLACE_FAMILIES:
            raise ValueError(
                f"unknown region family {family!r}; choose from {', '.join(PLACE_FAMILIES)}")
        if not isinstance(intensity, (int, float)) or not math.isfinite(intensity) or intensity <= 0:
            raise ValueError("region initial_intensity must be a positive finite number")
        if not isinstance(volatility, (int, float)) or not math.isfinite(volatility) or volatility <= 0:
            raise ValueError("region initial_volatility must be a positive finite number")
        if not isinstance(config, dict):
            raise ValueError("region config must be a dictionary")
        return cls(name.strip(), (float(center[0]), float(center[1]), float(center[2])),
                   float(radius), family, float(intensity), float(volatility), dict(config))


class CompositePlace:
    """Built-in place: tours region centers, playing each region's challenge.

    Regions are visited in order and the tour cycles. During a dwell the
    organism sits at the region center and the region's challenge drives the
    local dynamics; between regions the position moves linearly and the
    nearest region center owns the observation. All regions share the place's
    rng, so one rng state captures the whole world for checkpointing.
    """

    TRANSITION_STEPS = 4

    def __init__(self, rng: random.Random, *, regions: list[dict],
                 dwell_steps: int = 120, steps: int = 100000,
                 impulse: dict | None = None, flood: dict | None = None):
        if not isinstance(rng, random.Random):
            raise TypeError("rng must be random.Random")
        if not isinstance(regions, list) or not regions:
            raise ValueError("regions must be a non-empty list")
        specs = [RegionSpec.from_dict(spec) for spec in regions]
        names = [spec.name for spec in specs]
        if len(set(names)) != len(names):
            raise ValueError("region names must be unique")
        if len(names) < 2:
            raise ValueError("a place needs at least two regions to combine cases")
        if not isinstance(dwell_steps, int) or dwell_steps < 2:
            raise ValueError("dwell_steps must be an integer of at least 2")
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        self._rng = rng
        self._specs = specs
        self._dwell = dwell_steps
        self._steps = steps
        self._instances = {
            spec.name: PLACE_FAMILIES[spec.family](
                rng, spec.initial_intensity, spec.initial_volatility, steps,
                **spec.config)
            for spec in specs
        }
        self._leg = 0
        self._leg_step = 0
        self._last_signal: float | None = None
        self._configure_impulse(impulse)
        self._configure_flood(flood)

    def _configure_flood(self, flood: dict | None) -> None:
        """Optional mid-run medium change: at a fixed step the place is
        submerged. From then on every observation passes through water:
        the signal arrives damped (weaker), delayed (viscosity) and the
        volatility is scaled (a smoother, muffled medium).

        flood: {"step": int>=1, "damping": float in (0, 1],
                "lag": int>=0 (default 1), "volatility_scale": float>0 (default 1.0)}
        The hidden evaluator target is untouched; the organism only sees the
        transformed observations, so adapting means re-learning its model of
        the world through the new medium.
        """
        self._flood_signal_buffer: list[float] = []
        self._flood_applied_step: int | None = None
        self._flood_active = False
        self._flood_event: dict | None = None
        if flood is None:
            self._flood = None
            return
        if not isinstance(flood, dict):
            raise ValueError("flood must be a dictionary or None")
        step = flood.get("step")
        damping = flood.get("damping")
        if not isinstance(step, int) or step < 1:
            raise ValueError("flood step must be a positive integer")
        if (not isinstance(damping, (int, float)) or not math.isfinite(damping)
                or not 0.0 < damping <= 1.0):
            raise ValueError("flood damping must be a finite number in (0, 1]")
        lag = flood.get("lag", 1)
        if not isinstance(lag, int) or lag < 0:
            raise ValueError("flood lag must be a non-negative integer")
        volatility_scale = flood.get("volatility_scale", 1.0)
        if (not isinstance(volatility_scale, (int, float))
                or not math.isfinite(volatility_scale) or volatility_scale <= 0):
            raise ValueError("flood volatility_scale must be a positive finite number")
        self._flood = {
            "step": step, "damping": float(damping), "lag": lag,
            "volatility_scale": float(volatility_scale),
        }

    def flood_event(self) -> dict | None:
        """Details of the applied submersion (step and medium parameters), or None."""
        return self._flood_event

    def _configure_impulse(self, impulse: dict | None) -> None:
        """Optional mid-run push: the organism is displaced at a fixed step.

        impulse: {"step": int>=1, "distance": float>0,
                  "direction": "random" | [x, y, z],
                  "return_steps": int>=1 (place carries the organism back),
                  "wall_radius": float>0 | None (sphere boundary at origin;
                  a push that would leave the sphere stops at the wall)}
        The displacement is an offset on top of the tour position and decays
        linearly to zero over return_steps: the place has no inertia, the
        push is a relocation, and the field flow drags the organism home.
        """
        self._offset = [0.0, 0.0, 0.0]
        self._impulse_applied_step: int | None = None
        self._impulse_event: dict | None = None
        if impulse is None:
            self._impulse = None
            return
        if not isinstance(impulse, dict):
            raise ValueError("impulse must be a dictionary or None")
        step = impulse.get("step")
        distance = impulse.get("distance")
        if not isinstance(step, int) or step < 1:
            raise ValueError("impulse step must be a positive integer")
        if not isinstance(distance, (int, float)) or not math.isfinite(distance) or distance <= 0:
            raise ValueError("impulse distance must be a positive finite number")
        direction = impulse.get("direction", "random")
        if direction == "random":
            self._impulse_direction: str | tuple[float, float, float] = "random"
        else:
            if (not isinstance(direction, list) or len(direction) != 3
                    or not all(isinstance(v, (int, float)) and math.isfinite(v)
                               for v in direction)
                    or math.dist(direction, (0.0, 0.0, 0.0)) == 0.0):
                raise ValueError(
                    "impulse direction must be 'random' or a non-zero [x, y, z]")
            norm = math.dist(direction, (0.0, 0.0, 0.0))
            self._impulse_direction = tuple(v / norm for v in direction)
        return_steps = impulse.get("return_steps", 60)
        if not isinstance(return_steps, int) or return_steps < 1:
            raise ValueError("impulse return_steps must be a positive integer")
        wall_radius = impulse.get("wall_radius")
        if wall_radius is not None and (
                not isinstance(wall_radius, (int, float))
                or not math.isfinite(wall_radius) or wall_radius <= 0):
            raise ValueError("impulse wall_radius must be a positive finite number or None")
        self._impulse = {
            "step": step, "distance": float(distance),
            "return_steps": return_steps,
            "wall_radius": float(wall_radius) if wall_radius is not None else None,
        }

    def impulse_event(self) -> dict | None:
        """Details of the applied push (from/to/distance/wall), or None."""
        return self._impulse_event

    # -- layout -----------------------------------------------------------
    def region_ids(self) -> list[str]:
        return [spec.name for spec in self._specs]

    def position(self) -> tuple[float, float, float]:
        legs_per_cycle = len(self._specs)
        index = self._leg % legs_per_cycle
        if self._leg_step < self._dwell:
            base = self._specs[index].center
        else:
            progress = (self._leg_step - self._dwell + 1) / self.TRANSITION_STEPS
            target = self._specs[(index + 1) % legs_per_cycle].center
            current = self._specs[index].center
            base = tuple(a + (b - a) * min(1.0, max(0.0, progress))
                         for a, b in zip(current, target))
        if self._impulse_applied_step is None:
            return base
        elapsed = self._absolute_step() - self._impulse_applied_step
        scale = max(0.0, 1.0 - elapsed / self._impulse["return_steps"])
        return tuple(base[i] + self._offset[i] * scale for i in range(3))

    def _absolute_step(self) -> int:
        return self._leg * (self._dwell + self.TRANSITION_STEPS) + self._leg_step

    def region_id(self) -> str:
        position = self.position()
        return min(self._specs,
                   key=lambda spec: math.dist(position, spec.center)).name

    def _active_instance(self):
        position = self.position()
        nearest = min(self._specs, key=lambda spec: math.dist(position, spec.center))
        return self._instances[nearest.name]

    # -- organism-facing protocol ----------------------------------------
    def observe(self) -> Observation:
        instance = self._active_instance()
        observation = instance.observe()
        if self._flood_active:
            observation = self._through_water(observation)
        x, y, z = self.position()
        features = (x, y, z, observation.intensity, observation.volatility,
                    observation.signal)
        if len(features) > MAX_PLACE_FEATURES:
            raise ValueError("composite place features exceed the organism limit")
        feedback = self._last_signal
        self._last_signal = observation.signal
        return Observation(
            observation.intensity, observation.volatility, observation.signal,
            features=features, feedback=feedback,
        )

    def _through_water(self, observation: Observation) -> Observation:
        """Damp and delay the observation; the raw signal feeds the delay
        buffer so a flooded signal is the damping of the signal from
        `lag` steps ago (the oldest buffered one until the buffer fills)."""
        self._flood_signal_buffer.append(observation.signal)
        lag = self._flood["lag"]
        if len(self._flood_signal_buffer) > lag + 1:
            del self._flood_signal_buffer[:len(self._flood_signal_buffer) - (lag + 1)]
        delayed = (self._flood_signal_buffer[0] if lag > 0 else observation.signal)
        damping = self._flood["damping"]
        return Observation(
            observation.intensity * damping,
            observation.volatility * self._flood["volatility_scale"],
            damping * delayed,
            features=observation.features,
            feedback=observation.feedback,
        )

    def advance(self) -> None:
        self._active_instance().advance()
        legs_per_cycle = len(self._specs)
        self._leg_step += 1
        leg_length = self._dwell + self.TRANSITION_STEPS
        if self._leg_step >= leg_length:
            self._leg_step = 0
            self._leg += 1
        self._apply_impulse_if_due()
        self._apply_flood_if_due()

    def _apply_flood_if_due(self) -> None:
        if self._flood is None or self._flood_applied_step is not None:
            return
        if self._absolute_step() != self._flood["step"]:
            return
        self._flood_applied_step = self._absolute_step()
        self._flood_active = True
        self._flood_event = {**self._flood, "step": self._flood_applied_step}

    def _apply_impulse_if_due(self) -> None:
        if self._impulse is None or self._impulse_applied_step is not None:
            return
        if self._absolute_step() != self._impulse["step"]:
            return
        current = list(self.position())
        if self._impulse_direction == "random":
            while True:
                direction = [self._rng.gauss(0.0, 1.0) for _ in range(3)]
                norm = math.dist(direction, (0.0, 0.0, 0.0))
                if norm > 1e-9:
                    direction = [v / norm for v in direction]
                    break
        else:
            direction = list(self._impulse_direction)
        displacement = [v * self._impulse["distance"] for v in direction]
        after = [current[i] + displacement[i] for i in range(3)]
        wall_hit = False
        wall_radius = self._impulse["wall_radius"]
        if wall_radius is not None:
            distance_from_origin = math.dist(after, (0.0, 0.0, 0.0))
            if distance_from_origin > wall_radius:
                shrink = wall_radius / distance_from_origin
                after = [v * shrink for v in after]
                wall_hit = True
        self._offset = [after[i] - current[i] for i in range(3)]
        self._impulse_applied_step = self._absolute_step()
        self._impulse_event = {
            "step": self._impulse_applied_step,
            "requested_distance": self._impulse["distance"],
            "distance_traveled": math.dist(current, after),
            "from": current, "to": list(after),
            "wall_hit": wall_hit,
        }

    def state_for_evaluator(self):
        return self._active_instance().state_for_evaluator()

    # -- checkpoint support -----------------------------------------------
    def export_state(self) -> dict:
        state = {
            "leg": self._leg,
            "leg_step": self._leg_step,
            "last_signal": self._last_signal,
            "offset": self._offset,
            "impulse_applied_step": self._impulse_applied_step,
            "impulse_event": self._impulse_event,
            "flood_applied_step": self._flood_applied_step,
            "flood_active": self._flood_active,
            "flood_signal_buffer": self._flood_signal_buffer,
            "flood_event": self._flood_event,
            "instances": {},
        }
        for name, instance in self._instances.items():
            instance_state = {key: value for key, value in vars(instance).items()
                              if key not in {"rng", "_rng"}}
            try:
                json.dumps(instance_state)
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    f"region {name!r} state is not JSON-serializable") from exc
            state["instances"][name] = instance_state
        return state

    def load_state(self, state: dict) -> None:
        if (not isinstance(state, dict)
                or not isinstance(state.get("instances"), dict)
                or not isinstance(state.get("leg"), int)
                or not isinstance(state.get("leg_step"), int)):
            raise ValueError("invalid composite place state")
        for name, instance_state in state["instances"].items():
            if name not in self._instances:
                raise ValueError(f"checkpoint region {name!r} is not in this place")
            instance = self._instances[name]
            for key, value in instance_state.items():
                setattr(instance, key, value)
        last_signal = state.get("last_signal")
        if last_signal is not None and not isinstance(last_signal, (int, float)):
            raise ValueError("invalid last_signal in place state")
        self._leg = state["leg"]
        self._leg_step = state["leg_step"]
        self._last_signal = last_signal
        offset = state.get("offset", [0.0, 0.0, 0.0])
        if (not isinstance(offset, list) or len(offset) != 3
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in offset)):
            raise ValueError("invalid offset in place state")
        self._offset = [float(v) for v in offset]
        applied = state.get("impulse_applied_step")
        if applied is not None and (not isinstance(applied, int) or applied < 0):
            raise ValueError("invalid impulse_applied_step in place state")
        self._impulse_applied_step = applied
        event = state.get("impulse_event")
        if event is not None and not isinstance(event, dict):
            raise ValueError("invalid impulse_event in place state")
        self._impulse_event = event
        applied_flood = state.get("flood_applied_step")
        if applied_flood is not None and (not isinstance(applied_flood, int) or applied_flood < 0):
            raise ValueError("invalid flood_applied_step in place state")
        self._flood_applied_step = applied_flood
        self._flood_active = bool(state.get("flood_active", False))
        buffer = state.get("flood_signal_buffer", [])
        if (not isinstance(buffer, list)
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in buffer)):
            raise ValueError("invalid flood_signal_buffer in place state")
        self._flood_signal_buffer = [float(v) for v in buffer]
        flood_event = state.get("flood_event")
        if flood_event is not None and not isinstance(flood_event, dict):
            raise ValueError("invalid flood_event in place state")
        self._flood_event = flood_event
