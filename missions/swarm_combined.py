"""
Combined swarm mission: synchronized show, then formation flight, then a
leader-follower convoy, in one flight.

Each part stages the swarm from wherever the previous part left it (with the
collision-free layered transition in swarm_common), so they chain directly.
"""

from swarm_common import Swarm, run_mission
from swarm_formation import formation_mission
from swarm_leader_follower import leader_follower_mission
from swarm_synchronized import synchronized_mission


def combined_mission(swarm: Swarm) -> None:
    print("\n=== Part 1: synchronized choreography ===")
    synchronized_mission(swarm)
    print("\n=== Part 2: formation flying ===")
    formation_mission(swarm)
    print("\n=== Part 3: leader-follower convoy ===")
    leader_follower_mission(swarm)


def main():
    run_mission(combined_mission)


if __name__ == "__main__":
    main()
