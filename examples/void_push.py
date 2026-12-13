"""Example place: Genesis is pushed 100 m into the void at step 300.

No wall: the push carries the organism the full distance, far outside every
region. The place's field flow drags it back over return_steps. Watch the
recovery_delay_steps in the summary: how long until its reward returns to
the pre-impact level. All levels are fictional dimensionless indices.
"""
from genesis.sandbox.place import CompositePlace

PLACE_NAME = "void_push"
PLACE_CONFIG = {
    "steps": 100000,
    "dwell_steps": 120,
    "impulse": {
        "step": 300,
        "distance": 100.0,
        "direction": "random",
        "return_steps": 120,
    },
    "regions": [
        {
            "name": "quiet_plains",
            "center": [0.0, 0.0, 0.0],
            "radius": 1.0,
            "family": "dynamic",
            "initial_intensity": 2.0,
            "initial_volatility": 0.1,
            "config": {},
        },
        {
            "name": "pulse_hills",
            "center": [6.0, 0.0, 0.0],
            "radius": 1.0,
            "family": "radiation_dose",
            "initial_intensity": 1.5,
            "initial_volatility": 0.1,
            "config": {},
        },
        {
            "name": "twin_valley",
            "center": [0.0, 6.0, 6.0],
            "radius": 1.0,
            "family": "regime_shift",
            "initial_intensity": 2.0,
            "initial_volatility": 0.1,
            "config": {},
        },
    ],
}

Place = CompositePlace
