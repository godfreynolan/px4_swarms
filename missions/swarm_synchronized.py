"""
Synchronized swarm: every drone flies its own pre-planned, time-stamped path.

All trajectories are computed before takeoff as functions of time. After the
swarm is staged at the trajectories' start points, one shared clock starts and
every drone is sent "its position at time t" at 20 Hz, so drones stay in step
throughout the show rather than only meeting up at waypoints.

Choreography (16 drones, times relative to the shared start):
    0-8 s    4x4 grid opens into a ring
    8-28 s   ring turns once while a wave runs through its altitudes
    28-34 s  ring splits: alternate drones step into an inner, higher ring
    34-58 s  inner ring turns one way, outer ring the other
    58-66 s  everyone collapses back into the grid
"""

import math
from typing import Callable

from swarm_common import Swarm, Vec, grid_offsets, lerp, run_mission, smoothstep

SHOW_HEIGHT = 3.0
GRID_SPACING = 2.5
RING_RADIUS = 5.0
INNER_RADIUS = 2.5
INNER_LIFT = 1.2      # inner ring flies this much higher than the outer one
WAVE_AMPLITUDE = 0.8

# (start, end) of each act on the shared clock, seconds
OPEN = (0.0, 8.0)
SPIN = (8.0, 28.0)
SPLIT = (28.0, 34.0)
COUNTER = (34.0, 58.0)
CLOSE = (58.0, 66.0)
SHOW_LENGTH = CLOSE[1]


def phase(t: float, span: tuple[float, float]) -> float:
    """Eased progress 0..1 through an act."""
    return smoothstep((t - span[0]) / (span[1] - span[0]))


def ring_point(angle: float, radius: float, z: float) -> Vec:
    return (radius * math.cos(angle), radius * math.sin(angle), z)


def build_choreography(count: int) -> list[Callable[[float], Vec]]:
    """One time-parameterized trajectory p_i(t) per drone."""
    grid = [(x, y, SHOW_HEIGHT) for x, y, _ in grid_offsets(count, GRID_SPACING)]

    # Give each grid slot a ring angle in the same angular order, so the
    # grid-to-ring opening is a radial fan-out with no crossings.
    by_angle = sorted(range(count), key=lambda i: (math.atan2(grid[i][1], grid[i][0]),
                                                   -math.hypot(grid[i][0], grid[i][1])))
    ring_angle = [0.0] * count
    ring_rank = [0] * count
    for rank, i in enumerate(by_angle):
        ring_angle[i] = math.atan2(grid[by_angle[0]][1], grid[by_angle[0]][0]) \
            + 2.0 * math.pi * rank / count
        ring_rank[i] = rank

    def trajectory(i: int) -> Callable[[float], Vec]:
        inner = ring_rank[i] % 2 == 0
        a0 = ring_angle[i]

        def position(t: float) -> Vec:
            if t < OPEN[1]:
                return lerp(grid[i], ring_point(a0, RING_RADIUS, SHOW_HEIGHT), phase(t, OPEN))
            if t < SPIN[1]:
                s = phase(t, SPIN)
                angle = a0 + 2.0 * math.pi * s
                # The wave's envelope is zero at both ends of the act.
                wave = WAVE_AMPLITUDE * math.sin(math.pi * s) * math.sin(2.0 * angle)
                return ring_point(angle, RING_RADIUS, SHOW_HEIGHT + wave)
            if t < SPLIT[1]:
                target = ring_point(a0, INNER_RADIUS, SHOW_HEIGHT + INNER_LIFT) if inner \
                    else ring_point(a0, RING_RADIUS, SHOW_HEIGHT)
                return lerp(ring_point(a0, RING_RADIUS, SHOW_HEIGHT), target, phase(t, SPLIT))
            if t < COUNTER[1]:
                s = phase(t, COUNTER)
                if inner:
                    return ring_point(a0 + 2.0 * math.pi * s, INNER_RADIUS,
                                      SHOW_HEIGHT + INNER_LIFT)
                return ring_point(a0 - 2.0 * math.pi * s, RING_RADIUS, SHOW_HEIGHT)
            # Both rings made a full turn, so each drone is back at angle a0.
            start = ring_point(a0, INNER_RADIUS, SHOW_HEIGHT + INNER_LIFT) if inner \
                else ring_point(a0, RING_RADIUS, SHOW_HEIGHT)
            return lerp(start, grid[i], phase(t, CLOSE))

        return position

    return [trajectory(i) for i in range(count)]


def synchronized_mission(swarm: Swarm) -> None:
    tracks = build_choreography(len(swarm))

    # Stage: everyone moves to their t=0 point, then holds briefly, so the
    # show begins from a known state on a common start.
    swarm.transition([track(0.0) for track in tracks], "Synchronized / stage")
    swarm.hold(2.0, "Synchronized / ready")

    swarm.stream(lambda t: [track(t) for track in tracks], SHOW_LENGTH,
                 "Synchronized / show")


def main():
    run_mission(synchronized_mission)


if __name__ == "__main__":
    main()
