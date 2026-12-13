"""Example place: Genesis is submerged at step 300.

From that step on, the world is underwater: every observation arrives
damped to half strength, delayed 2 steps (viscosity) and with half the
volatility (a smoother, muffled medium). The hidden targets do not change,
so the organism must re-learn its model of the world through the new
medium. Its "gills" are not a body part: they are the shift in its learned
feature weights. Watch model_weight_shift and recovery_delay_steps in the
flood summary. All levels are fictional dimensionless indices.
"""
from genesis.sandbox.place import CompositePlace

PLACE_NAME = "flood"
PLACE_CONFIG = {
    "steps": 100000,
    "dwell_steps": 120,
    "flood": {
        "step": 300,
        "damping": 0.5,
        "lag": 2,
        "volatility_scale": 0.5,
    },
    "regions": [
        {
            "name": "dry_plains",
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
