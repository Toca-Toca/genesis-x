"""Example place: the same 100 m push, but a wall stops it at the world's rim.

The wall is a sphere of radius wall_radius around the origin; a push that
would carry the organism past it ends at the rim instead, so the organism
travels far less and lands near the world it knows. Compare its
recovery_delay_steps with void_push (the same impulse without a wall).
All levels are fictional dimensionless indices.
"""
from genesis.sandbox.place import CompositePlace

PLACE_NAME = "wall_collision"
PLACE_CONFIG = {
    "steps": 100000,
    "dwell_steps": 120,
    "impulse": {
        "step": 300,
        "distance": 100.0,
        "direction": "random",
        "return_steps": 120,
        "wall_radius": 12.0,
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
