"""
Leader-follower swarm: one leader plans, followers track it at an offset.

Only the leader has a plan (an elliptical loop with a climb, below). Followers
know nothing about that plan: every control tick they read the leader's
*measured* position and aim for a slot on the trail the leader has actually
flown - a set distance back along it, plus a sideways offset. That makes them
a convoy: they turn where the leader turned, instead of swinging around it
like a rigid body, and they react to whatever the leader really does.

Convoy layout: two columns behind the leader, rows TRAIL_SPACING apart,
columns COLUMN_OFFSET either side of the leader's track.
"""

import math
from typing import Optional

from swarm_common import Swarm, Vec, dist, run_mission, smoothstep

CRUISE_HEIGHT = 3.0
TRAIL_SPACING = 2.0     # m between convoy rows, measured along the trail
COLUMN_OFFSET = 1.2     # m either side of the leader's track
LOOP_A = 12.0           # ellipse semi-axes of the leader's plan, m
LOOP_B = 7.0
LOOP_CLIMB = 1.0        # m of altitude swing over the loop
LOOP_TIME = 60.0        # s for one lap
SETTLE_TIME = 8.0       # s followers keep tracking after the leader stops


def convoy_slots(followers: int) -> list[tuple[float, float]]:
    """(distance back along the trail, sideways offset) for each follower."""
    slots = []
    for k in range(followers):
        row = k // 2 + 1
        side = 1.0 if k % 2 == 0 else -1.0
        slots.append((TRAIL_SPACING * row, side * COLUMN_OFFSET))
    return slots


def leader_plan(t: float) -> Vec:
    """The leader's own plan: one lap of an ellipse, easing in and out."""
    angle = 2.0 * math.pi * smoothstep(t / LOOP_TIME)
    return (LOOP_A * math.cos(angle),
            LOOP_B * math.sin(angle),
            CRUISE_HEIGHT + LOOP_CLIMB * math.sin(angle))


class Trail:
    """Breadcrumbs of where the leader has really been, indexed by distance."""

    def __init__(self, start: Vec, heading: float, length: float):
        # Seed straight back along the initial heading so followers have
        # somewhere to be before the leader has flown that far.
        back = (-math.cos(heading), -math.sin(heading))
        self.points: list[Vec] = [
            (start[0] + back[0] * d, start[1] + back[1] * d, start[2])
            for d in reversed([i * 0.5 for i in range(int(length / 0.5) + 2)])
        ]
        self.head: Vec = start  # leader's latest measured position


    def record(self, position: Vec, min_step: float = 0.2) -> None:
        self.head = position
        if dist(position, self.points[-1]) >= min_step:
            self.points.append(position)

    def along(self, back: float) -> Vec:
        """Point `back` m behind the leader's latest position, along the trail."""
        back = max(0.0, back)
        points = self.points + [self.head]
        for j in range(len(points) - 1, 0, -1):
            a, b = points[j - 1], points[j]
            seg = dist(a, b)
            if seg >= back and seg > 1e-9:
                s = back / seg
                return tuple(b[k] + (a[k] - b[k]) * s for k in range(3))
            back -= seg
        return self.points[0]

    def slot(self, back: float, side: float, baseline: float = 0.75) -> Vec:
        """
        Point `back` m behind the leader, shifted `side` m to the left of
        the trail. The trail direction is taken over +/- `baseline` m, so
        small wiggles in individual crumbs don't swing the sideways offset.
        """
        p = self.along(back)
        ahead, behind = self.along(back - baseline), self.along(back + baseline)
        heading = math.atan2(ahead[1] - behind[1], ahead[0] - behind[0])
        return (p[0] - math.sin(heading) * side, p[1] + math.cos(heading) * side, p[2])


def leader_follower_mission(swarm: Swarm, leader_index: int = 0) -> None:
    n = len(swarm)
    followers = [i for i in range(n) if i != leader_index]
    slots = convoy_slots(len(followers))
    start = leader_plan(0.0)
    heading = math.pi / 2.0  # the ellipse starts heading +y
    trail = Trail(start, heading, length=max(back for back, _ in slots) + 2.0)

    # Stage the convoy behind the leader's start point.
    staging: list[Optional[Vec]] = [None] * n
    staging[leader_index] = start
    for i, (back, side) in zip(followers, slots):
        staging[i] = trail.slot(back, side)
    swarm.transition(staging, "Leader-follower / stage convoy")
    swarm.hold(2.0, "Leader-follower / ready")

    leader = swarm.drones[leader_index]

    def references(t: float) -> list[Optional[Vec]]:
        # Leader: its own plan. Followers: the leader's measured trail.
        trail.record(tuple(leader.position))
        refs: list[Optional[Vec]] = [None] * n
        refs[leader_index] = leader_plan(min(t, LOOP_TIME))
        for i, (back, side) in zip(followers, slots):
            refs[i] = trail.slot(back, side)
        return refs

    swarm.stream(references, LOOP_TIME + SETTLE_TIME, "Leader-follower / convoy lap")

    gaps = [dist(swarm.drones[i].position, trail.slot(back, side))
            for i, (back, side) in zip(followers, slots)]
    print(f"Leader-follower: worst follower slot error at the end {max(gaps):.2f} m")


def main():
    run_mission(leader_follower_mission)


if __name__ == "__main__":
    main()
