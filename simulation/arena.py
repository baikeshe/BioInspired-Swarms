"""Enlarge the Robotarium simulator arena so that it holds 50 robots.

The physical Robotarium arena is 3.2 x 2.0 m and robots start from chargers that fit at most 22 robots. For the
50-robot study we enlarge the arena and place the robots without the chargers. The change applies to the
whole Python process, so code that imports this module cannot be submitted to the physical Robotarium.

Call apply(width, height) before rps.robotarium is imported.
"""
import sys

import numpy as np


def apply(width, height):
    """Set the arena to width x height (m) and replace the charger start poses."""
    if 'rps.robotarium' in sys.modules:
        raise RuntimeError('call arena.apply() before rps.robotarium is imported')

    # The simulator reads the arena size from this class attribute, so the new value is used everywhere.
    from rps.robotarium_abc import ARobotarium
    ARobotarium.BOUNDARIES = np.array([-width/2, width/2, -height/2, height/2])

    # The charger grid only fits 22 robots. The runner sets its own start poses, so these are placeholders.
    import rps.utilities.misc as misc

    def line_poses(N, width=3.0, height=1.0):
        return np.vstack([np.linspace(-width/2, width/2, N), np.full(N, -height/2), np.full(N, np.pi/2)])

    misc.generate_initial_poses = line_poses
    return width, height
