"""
Formation flying: the group holds a shape relative to a moving reference.

No drone leads. A virtual reference (a center point plus a heading) moves
along a planned route; each drone owns a slot in a shape expressed in that
reference's body frame (forward, left, up). Every tick each drone is sent

    center(t) + R(heading(t)) * slot(t)

so the whole shape translates and rotates together. Shapes can also morph
while moving (slots are blended between two shapes).

Route: grid sweeps east, wheels left, opens into a wedge heading north,
wheels left again, spreads into a wide line abreast heading west (a sensing
sweep), then closes back into the grid.
"""

import math
from dataclasses import dataclass

from swarm_common import Swarm, Vec, grid_offsets, lerp, rotate, run_mission, smoothstep

CRUISE_HEIGHT = 3.0
GRID_SPACING = 2.5
LINE_SPACING = 1.6
WEDGE_SPACING = 1.8


def grid_shape(count: int) -> list[Vec]:
    return grid_offsets(count, GRID_SPACING)


def line_abreast(count: int) -> list[Vec]:
    """Single rank across the direction of travel, ordered left to right."""
    return [(0.0, ((count - 1) / 2.0 - k) * LINE_SPACING, 0.0) for k in range(count)]


def wedge(count: int) -> list[Vec]:
    """Swept-back V, tip forward, ordered left to right like the line."""
    half = (count - 1) / 2.0
    depth = [-abs(k - half) * WEDGE_SPACING * 0.8 for k in range(count)]
    shift = -sum(depth) / count  # center the V on its centroid so it wheels in place
    return [(depth[k] + shift, (half - k) * WEDGE_SPACING,
             0.3 * abs(k - half) / half) for k in range(count)]


def match_left_to_right(shape: list[Vec], ref: list[Vec]) -> list[Vec]:
    """
    Reorder `shape` so the drone furthest left in `ref` takes the leftmost
    slot, and so on. Keeps morphs from sending drones across each other.
    """
    order_ref = sorted(range(len(ref)), key=lambda i: (-ref[i][1], -ref[i][0]))
    order_shape = sorted(range(len(shape)), key=lambda i: (-shape[i][1], -shape[i][0]))
    out = [None] * len(shape)
    for r, s in zip(order_ref, order_shape):
        out[r] = shape[s]
    return out


@dataclass
class Pose:
    center: Vec
    heading: float          # rad, direction the formation faces
    slots: list[Vec]        # body-frame offset per drone


@dataclass
class Leg:
    duration: float
    end: Pose


def plan(count: int) -> tuple[Pose, list[Leg]]:
    grid = grid_shape(count)
    v = match_left_to_right(wedge(count), grid)
    line = match_left_to_right(line_abreast(count), v)
    east, north, west = 0.0, math.pi / 2.0, math.pi

    start = Pose((-10.0, -8.0, CRUISE_HEIGHT), east, grid)
    legs = [
        Leg(16.0, Pose((6.0, -8.0, CRUISE_HEIGHT), east, grid)),          # sweep east
        Leg(12.0, Pose((6.0, -8.0, CRUISE_HEIGHT), north, grid)),         # wheel left
        Leg(16.0, Pose((6.0, 6.0, CRUISE_HEIGHT + 1.0), north, v)),       # open into wedge
        Leg(20.0, Pose((6.0, 6.0, CRUISE_HEIGHT + 1.0), west, v)),        # wheel left
        Leg(10.0, Pose((4.0, 6.0, CRUISE_HEIGHT), west, line)),           # spread to line
        Leg(16.0, Pose((-10.0, 6.0, CRUISE_HEIGHT), west, line)),         # sensing sweep
        Leg(12.0, Pose((-10.0, 6.0, CRUISE_HEIGHT), west, grid)),         # close up
    ]
    return start, legs


def pose_at(start: Pose, legs: list[Leg], t: float) -> Pose:
    """Where the virtual reference (and the shape) is at time t."""
    previous = start
    for leg in legs:
        if t <= leg.duration:
            s = smoothstep(t / leg.duration)
            heading = previous.heading + (leg.end.heading - previous.heading) * s
            slots = [lerp(a, b, s) for a, b in zip(previous.slots, leg.end.slots)]
            return Pose(lerp(previous.center, leg.end.center, s), heading, slots)
        t -= leg.duration
        previous = leg.end
    return previous


def targets(pose: Pose) -> list[Vec]:
    return [tuple(pose.center[k] + rotate(slot, pose.heading)[k] for k in range(3))
            for slot in pose.slots]


def formation_mission(swarm: Swarm) -> None:
    start, legs = plan(len(swarm))
    total = sum(leg.duration for leg in legs)

    swarm.transition(targets(start), "Formation / assemble")
    swarm.hold(2.0, "Formation / ready")
    swarm.stream(lambda t: targets(pose_at(start, legs, t)), total, "Formation / route")


def main():
    run_mission(formation_mission)


if __name__ == "__main__":
    main()
