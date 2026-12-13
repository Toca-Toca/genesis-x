"""Example place: three regions in 3D space, each hosting a different dynamic.

The place tours its regions in order and moves the organism between them.
Genesis observes the local field (position included in its features) and must
adapt to every region for the run to succeed. All levels are fictional
dimensionless indices, not physical models.
"""
from genesis.sandbox.place import CompositePlace

PLACE_NAME = "crossing_place"
PLACE_CONFIG = {
    "steps": 100000,
    "dwell_steps": 120,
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
