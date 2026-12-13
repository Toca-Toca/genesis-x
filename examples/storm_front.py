"""Example place: a storm front across five regions of hostile weather.

Every region is a different storm family. The place tours them in order and
moves the organism along; to succeed, Genesis must ride out every storm,
not just the average of them. All levels are fictional dimensionless
indices, not physical weather models.
"""
from genesis.sandbox.place import CompositePlace

PLACE_NAME = "storm_front"
PLACE_CONFIG = {
    "steps": 100000,
    "dwell_steps": 120,
    "regions": [
        {
            "name": "swell_coast",
            "center": [0.0, 0.0, 0.0],
            "radius": 1.0,
            "family": "turbulence",
            "initial_intensity": 2.0,
            "initial_volatility": 0.1,
            "config": {},
        },
        {
            "name": "gust_flats",
            "center": [6.0, 0.0, 0.0],
            "radius": 1.0,
            "family": "squall",
            "initial_intensity": 2.0,
            "initial_volatility": 0.1,
            "config": {},
        },
        {
            "name": "thorn_steppe",
            "center": [0.0, 6.0, 0.0],
            "radius": 1.0,
            "family": "lightning",
            "initial_intensity": 2.0,
            "initial_volatility": 0.1,
            "config": {},
        },
        {
            "name": "deepening_eye",
            "center": [0.0, 0.0, 6.0],
            "radius": 1.0,
            "family": "escalating_storm",
            "initial_intensity": 2.0,
            "initial_volatility": 0.1,
            "config": {},
        },
        {
            "name": "maelstrom",
            "center": [6.0, 6.0, 6.0],
            "radius": 1.0,
            "family": "chaotic",
            "initial_intensity": 2.0,
            "initial_volatility": 0.1,
            "config": {},
        },
    ],
}

Place = CompositePlace
