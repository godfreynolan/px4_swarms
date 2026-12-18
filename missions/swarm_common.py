"""
Shared pieces for the swarm missions.

Every mission here drives the drones by streaming position references
(motion_ref_handler.position) at a fixed rate from one shared clock, instead
of issuing one-shot go_to behaviors. That is what lets the missions express
"where should each drone be at time t", which synchronized choreography,
leader tracking and formation keeping all need.
"""

import math
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

import yaml

Vec = tuple[float, float, float]

WORLD_CONFIG = Path(__file__).resolve().parent / "config" / "world_swarm.yaml"

TAKEOFF_HEIGHT = 1.5      # m
RATE_HZ = 20.0            # reference streaming rate
MAX_SPEED = 4.0           # m/s speed limit sent along with each reference
LAYER_GAP = 1.0           # m between cruise altitudes in transitions
CLEARANCE = 1.5           # m: closer horizontal paths must use different altitudes
TRANSIT_SPEED = 2.5       # m/s peak speed used to size transitions

# Default time source (wall clock). run_mission switches a Swarm to the ROS
# clock under simulation time; a dry run can swap these for a virtual clock.
clock: Callable[[], float] = time.monotonic
sleep: Callable[[float], None] = time.sleep
POLL = 0.002  # s of wall time between clock checks while waiting for a tick


# --------------------------------------------------------------------------
# Small math helpers
# --------------------------------------------------------------------------

def smoothstep(s: float) -> float:
    """Minimum-jerk easing on [0, 1]: zero velocity and acceleration at both ends."""
    s = min(1.0, max(0.0, s))
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def lerp(a: Sequence[float], b: Sequence[float], s: float) -> Vec:
    return tuple(a[k] + (b[k] - a[k]) * s for k in range(3))


def dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((a[k] - b[k]) ** 2 for k in range(3)))


def rotate(offset: Sequence[float], heading: float) -> Vec:
    """Rotate a body-frame (forward, left, up) offset into the world frame."""
    c, s = math.cos(heading), math.sin(heading)
    dx, dy, dz = offset
    return (c * dx - s * dy, s * dx + c * dy, dz)


def min_jerk_duration(distance: float, peak_speed: float = TRANSIT_SPEED,
                      minimum: float = 2.0) -> float:
    """Duration so a minimum-jerk move of `distance` peaks at `peak_speed`."""
    return max(minimum, 1.875 * distance / peak_speed)


def grid_offsets(count: int, spacing: float) -> list[Vec]:
    """Square-ish grid centered on the origin, row-major order."""
    columns = math.ceil(math.sqrt(count))
    rows = math.ceil(count / columns)
    offsets = []
    for i in range(count):
        row, col = divmod(i, columns)
        offsets.append(((rows - 1) / 2.0 * spacing - row * spacing,
                        (col - (columns - 1) / 2.0) * spacing,
                        0.0))
    return offsets


def segment_distance_2d(p1, p2, q1, q2) -> float:
    """Smallest horizontal distance between segments p1-p2 and q1-q2."""
    def point_seg(p, a, b):
        ax, ay = b[0] - a[0], b[1] - a[1]
        length2 = ax * ax + ay * ay
        s = 0.0 if length2 < 1e-12 else \
            min(1.0, max(0.0, ((p[0] - a[0]) * ax + (p[1] - a[1]) * ay) / length2))
        return math.hypot(p[0] - a[0] - s * ax, p[1] - a[1] - s * ay)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    if (cross(p1, p2, q1) * cross(p1, p2, q2) < 0
            and cross(q1, q2, p1) * cross(q1, q2, p2) < 0):
        return 0.0  # proper crossing
    return min(point_seg(p1, q1, q2), point_seg(p2, q1, q2),
               point_seg(q1, p1, p2), point_seg(q2, p1, p2))


def assign_layers(starts: Sequence[Sequence[float]],
                  goals: Sequence[Sequence[float]]) -> list[int]:
    """
    Greedy coloring: drones whose horizontal paths pass within CLEARANCE of
    each other get different layers. Longest paths are placed first.
    """
    n = len(starts)
    order = sorted(range(n), key=lambda i: -math.hypot(goals[i][0] - starts[i][0],
                                                       goals[i][1] - starts[i][1]))
    layer = [0] * n
    for rank, i in enumerate(order):
        taken = {layer[j] for j in order[:rank]
                 if segment_distance_2d(starts[i], goals[i], starts[j], goals[j]) < CLEARANCE}
        layer[i] = next(k for k in range(n) if k not in taken)
    return layer


def _read_world(path: Optional[Path]) -> dict:
    with open(path or WORLD_CONFIG, "r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def is_gazebo_world(path: Optional[Path] = None) -> bool:
    """Gazebo world configs list drones under 'drones:'; the AS2 simulator's don't."""
    return "drones" in _read_world(path)


def load_namespaces(path: Optional[Path] = None) -> list[str]:
    """
    Drone namespaces from the world config, in either format:
    Gazebo ('drones:' list with model_name) or the AS2 multirotor simulator
    (one top-level key per drone, besides '/**').
    """
    config = _read_world(path)
    if "drones" in config:
        return [d.get("model_name") or d["namespace"] for d in config["drones"]]
    return [key for key in config if key != "/**"]


# --------------------------------------------------------------------------
# Reference streaming
# --------------------------------------------------------------------------

class Swarm:
    """A set of drones plus the shared bookkeeping the missions need."""

    def __init__(self, drones, now: Optional[Callable[[], float]] = None):
        self.drones = list(drones)
        # Mission time source. Under Gazebo this is simulation time, so the
        # choreography stays in step with the simulated world even when it
        # runs slower than real time.
        self.now = now
        self.home: list[Vec] = []
        self.yaw: list[float] = []
        self.last_ref: list[Vec] = []

    def __len__(self):
        return len(self.drones)

    def positions(self) -> list[Vec]:
        return [tuple(d.position) for d in self.drones]

    def capture_home(self) -> None:
        """Remember where each drone hovers after takeoff, and its yaw."""
        self.home = self.positions()
        self.yaw = [float(d.orientation[2]) for d in self.drones]
        self.last_ref = list(self.home)

    def send(self, index: int, point: Sequence[float]) -> bool:
        drone = self.drones[index]
        frame = drone.earth_frame_id
        point = [float(v) for v in point]
        ok = drone.motion_ref_handler.position.send_position_command_with_yaw_angle(
            point, MAX_SPEED, frame, frame, self.yaw[index])
        self.last_ref[index] = tuple(point)
        return ok

    def prime(self) -> None:
        """
        Switch every drone's controller into position mode before a timed run.

        The first reference triggers a control-mode service call, which can
        take a moment; doing it up front keeps that latency out of the shared
        clock.
        """
        for i, point in enumerate(self.positions()):
            if not self.send(i, point):
                raise RuntimeError(f"{self.drones[i].drone_id} rejected position reference")

    def stream(self, reference: Callable[[float], Sequence[Optional[Sequence[float]]]],
               duration: float, label: str, rate: float = RATE_HZ) -> float:
        """
        Send reference(t) to every drone at `rate` Hz for `duration` seconds.

        t runs from 0 on one shared clock for all drones. reference(t) returns
        one point per drone, or None to leave that drone's last reference in
        place. Returns the largest distance seen between a drone and its
        current reference (tracking error, including controller lag).
        """
        period = 1.0 / rate
        now = self.now or clock
        start = now()
        tick = 0
        worst = 0.0
        while True:
            t = min(now() - start, duration)
            targets = reference(t)
            for i, target in enumerate(targets):
                if target is not None:
                    self.send(i, target)
            for drone, ref in zip(self.drones, self.last_ref):
                worst = max(worst, dist(drone.position, ref))
            if t >= duration:
                break
            tick += 1
            while now() < start + tick * period:
                sleep(POLL)
        print(f"[{label}] done in {duration:.1f} s, max tracking error {worst:.2f} m")
        return worst

    def move(self, goals: Sequence[Sequence[float]], label: str,
             duration: Optional[float] = None) -> float:
        """Straight-line minimum-jerk move of every drone from its last reference."""
        starts = list(self.last_ref)
        if duration is None:
            duration = min_jerk_duration(max(dist(a, b) for a, b in zip(starts, goals)))
        return self.stream(
            lambda t: [lerp(a, b, smoothstep(t / duration)) for a, b in zip(starts, goals)],
            duration, label)

    def transition(self, goals: Sequence[Sequence[float]], label: str) -> None:
        """
        Collision-free reshuffle into a new set of positions.

        1. every drone climbs (or descends) vertically to its cruise layer,
        2. all move horizontally; any two whose paths pass within CLEARANCE
           of each other are in different layers, LAYER_GAP apart,
        3. every drone settles vertically onto its goal.
        Start and goal positions must be horizontally distinct, which every
        shape used here satisfies.
        """
        starts = list(self.last_ref)
        base = max(max(p[2] for p in starts), max(g[2] for g in goals))
        layers = [base + 1.0 + LAYER_GAP * k for k in assign_layers(starts, goals)]
        climbed = [(p[0], p[1], z) for p, z in zip(starts, layers)]
        cruised = [(g[0], g[1], z) for g, z in zip(goals, layers)]
        self.move(climbed, f"{label} / climb to layers")
        self.move(cruised, f"{label} / cruise")
        self.move(goals, f"{label} / settle")

    def hold(self, seconds: float, label: str) -> float:
        hold_at = list(self.last_ref)
        return self.stream(lambda t: hold_at, seconds, label)


# --------------------------------------------------------------------------
# Lifecycle
# --------------------------------------------------------------------------

def wait_all(behaviors) -> bool:
    """Wait until every behavior ends. True if all of them succeeded."""
    return all([behavior.wait_to_result() for behavior in behaviors])


def run_mission(mission: Callable[[Swarm], None], namespaces: Optional[list[str]] = None,
                use_sim_time: Optional[bool] = None) -> None:
    """
    Connect, take off, run `mission`, fly home, land, and clean up.

    use_sim_time defaults to True for a Gazebo world config, False otherwise.
    """
    import rclpy
    from as2_python_api.drone_interface_teleop import DroneInterfaceTeleop

    namespaces = namespaces or load_namespaces()
    if use_sim_time is None:
        use_sim_time = is_gazebo_world()
    print(f"Swarm of {len(namespaces)}: {', '.join(namespaces)} "
          f"({'simulation' if use_sim_time else 'wall'} time)")
    rclpy.init()
    drones = [DroneInterfaceTeleop(drone_id=ns, use_sim_time=use_sim_time)
              for ns in namespaces]
    now = None
    if use_sim_time:
        ros_clock = drones[0].get_clock()
        now = lambda: ros_clock.now().nanoseconds * 1e-9  # noqa: E731
    swarm = Swarm(drones, now=now)
    flying = False
    try:
        for drone in drones:
            if not drone.arm() or not drone.offboard():
                raise RuntimeError(f"Could not arm/offboard {drone.drone_id}")
        for drone in drones:
            drone.takeoff(height=TAKEOFF_HEIGHT, speed=0.5, wait=False)
        flying = True
        if not wait_all([drone.takeoff for drone in drones]):
            raise RuntimeError("At least one drone failed to take off")
        swarm.capture_home()
        swarm.prime()

        mission(swarm)

        swarm.transition(swarm.home, "Return home")
        swarm.hold(1.0, "Settle before landing")
    finally:
        try:
            if flying:
                for drone in drones:
                    drone.land(speed=0.5, wait=False)
                print("Land:", wait_all([drone.land for drone in drones]))
        finally:
            for drone in drones:
                try:
                    drone.manual()
                    drone.shutdown()
                except Exception as exc:  # keep releasing the rest
                    print(f"Cleanup warning for {drone.drone_id}: {exc}")
            rclpy.shutdown()
