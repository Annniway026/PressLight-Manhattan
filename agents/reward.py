# reward.py
"""
Max-Pressure reward function based on Varaiya (2013) / PressLight (Wei et al. 2019).

Interface contract with agent:
    - Input:  lane_vehicle_count dict, returned directly by CityFlow
              eng.get_lane_vehicle_count() -> {"lane_id": int, ...}
    - Output: float (negative total pressure, higher is better)

The agent needs to call:
    reward = compute_intersection_reward(lane_counts, in_lanes, out_lanes)
or for the whole network:
    rewards = compute_network_reward(lane_counts, intersection_configs)

Key notes:
    - PressLight paper formula (1):  w(l,m) = x(l)/xmax(l) - x(m)/xmax(m)
    - PressLight paper formula (2):  P_i = | Σ_{(l,m)∈i} w(l,m) |
    - reward = -P_i

Movement pairing:
    A movement is an ordered pair (in_lane, out_lane).
    Real movements are parsed directly from roadnet.json via parse_roadnet(),
    which walks intersection -> roadLinks -> laneLinks and builds
    lane IDs as "{roadId}_{laneIndex}" to match CityFlow's naming convention.
"""
import json
from typing import Dict, List, Tuple


# ── type aliases ─────────────────────────────────────────────────────────
LaneCounts = Dict[str, int]     # raw output from eng.get_lane_vehicle_count()
Movement = Tuple[str, str]         # (in_lane_id, out_lane_id)
IntersectionConfig = Dict[str, object]
RoadNetwork = Dict[str, IntersectionConfig]

# ── parse roadnetwork ─────────────────────────────────────────────────────────
def parse_roadnet(roadnet_path: str, lane_capacity: int = 25) -> RoadNetwork:
    """
    Parse the road network file to extract intersection configurations.

    Args:
        roadnet_path:  path to the road network JSON file
        lane_capacity: maximum vehicle capacity per lane (applied uniformly)

    Returns:
        RoadNetwork: dict mapping intersection_id -> IntersectionConfig, where each
        config contains:
            {
              "in_lanes":      List[str],      # deduplicated incoming lane IDs
              "out_lanes":     List[str],      # deduplicated outgoing lane IDs
              "movements":     List[Movement], # real (in_lane, out_lane) pairs from roadnet
              "lane_capacity": int
            }

    Raises:
        FileNotFoundError: if roadnet_path does not exist
        KeyError:          if roadnet JSON does not match the expected CityFlow format
    """
    with open(roadnet_path, 'r') as f:
        roadnet = json.load(f)

    network: RoadNetwork = {}
    for intersection in roadnet["intersections"]:
        # skip virtual intersections (road endpoint nodes, not signal-controlled)
        if intersection.get("virtual", False):
            continue

        inter_id = intersection["id"]
        in_lanes:  List[str]      = []
        out_lanes: List[str]      = []
        movements: List[Movement] = []

        for road_link in intersection.get("roadLinks", []):
            start_road = road_link["startRoad"]
            end_road   = road_link["endRoad"]

            for lane_link in road_link.get("laneLinks", []):
                # CityFlow lane id = "{roadId}_{laneIndex}"
                in_lane  = f"{start_road}_{lane_link['startLaneIndex']}"
                out_lane = f"{end_road}_{lane_link['endLaneIndex']}"

                in_lanes.append(in_lane)
                out_lanes.append(out_lane)
                movements.append((in_lane, out_lane))

        network[inter_id] = {
            "in_lanes":      list(dict.fromkeys(in_lanes)),   # deduplicate while preserving order
            "out_lanes":     list(dict.fromkeys(out_lanes)),
            "movements":     movements,                       # keep all, duplicates don't affect pressure calculation
            "lane_capacity": lane_capacity,
        }

    return network


# ── basic computation units ──────────────────────────────────────────
def compute_lane_density(vehicle_count: int, lane_capacity: int) -> float:
    """
    Normalize vehicle count to a density value in [0, 1].
    Corresponds to x(l)/xmax(l) in paper formula (1).

    Args:
        vehicle_count: number of vehicles currently on the lane
        lane_capacity: maximum vehicle capacity of the lane

    Returns:
        float: density, capped at 1.0 when queue overflows lane capacity
    """
    if lane_capacity <= 0:
        return 0.0
    return min(vehicle_count / lane_capacity, 1.0)


def compute_movement_pressure(in_density: float, out_density: float) -> float:
    """
    Signed pressure for a single movement, corresponding to paper formula (1):
        w(l, m) = density(l) - density(m)

    Positive: incoming lane is more congested than outgoing → need to discharge.
    Negative: outgoing lane is more congested → sending more vehicles would worsen downstream.

    Note: the absolute value is NOT taken here; it is applied at the intersection
    level after summing all movements (see compute_intersection_pressure).

    Args:
        in_density:  density of the incoming lane
        out_density: density of the outgoing lane

    Returns:
        float: signed pressure value
    """
    return in_density - out_density


# ── single intersection computation ────────────────────────────────────
def compute_intersection_pressure(
    lane_counts: LaneCounts,
    intersection_cfg: IntersectionConfig,
) -> float:
    """
    Compute total pressure for a single intersection, following paper formula (2):
        P_i = | Σ_{(l,m)∈i} w(l,m) |

    Note: the absolute value is applied to the SUM of all signed movement pressures,
          not to each individual movement. These two are numerically different.

    Args:
        lane_counts:      raw output from CityFlow eng.get_lane_vehicle_count()
        intersection_cfg: config dict produced by parse_roadnet() for this intersection,
                          must contain "movements" and "lane_capacity"

    Returns:
        float: total intersection pressure (>= 0)
    """
    movements     = intersection_cfg["movements"]
    lane_capacity = intersection_cfg["lane_capacity"]

    total_signed_pressure = 0.0
    for in_lane, out_lane in movements:
        in_d  = compute_lane_density(lane_counts.get(in_lane, 0),  lane_capacity)
        out_d = compute_lane_density(lane_counts.get(out_lane, 0), lane_capacity)
        total_signed_pressure += compute_movement_pressure(in_d, out_d)

    return abs(total_signed_pressure)


def compute_intersection_reward(
    lane_counts: LaneCounts,
    intersection_cfg: IntersectionConfig,
) -> float:
    """
    Intersection reward = negative intersection pressure.
    Minimizing pressure is equivalent to maximizing reward.

    Args:
        lane_counts:      raw output from CityFlow eng.get_lane_vehicle_count()
        intersection_cfg: config dict produced by parse_roadnet() for this intersection

    Returns:
        float: reward value (<= 0, closer to 0 when pressure is lower)
    """
    return -compute_intersection_pressure(lane_counts, intersection_cfg)


# ── multi-intersection reward computation ────────────────────────
def compute_network_reward(
    lane_counts: LaneCounts,
    network: RoadNetwork,
) -> Dict[str, float]:
    """
    Compute reward for every intersection in the network in one call.

    Args:
        lane_counts: raw output from eng.get_lane_vehicle_count()
        network:     RoadNetwork dict returned by parse_roadnet(),
                     mapping intersection_id -> IntersectionConfig

    Returns:
        Dict[str, float]: {intersection_id: reward}
    """
    return {
        inter_id: compute_intersection_reward(lane_counts, cfg)
        for inter_id, cfg in network.items()
    }


# ── ablation baseline: queue length reward (LIT from the paper) ───────
def compute_queue_length_reward(
    lane_counts: LaneCounts,
    intersection_cfg: IntersectionConfig,
) -> float:
    """
    Use the negative of total queue length (sum of vehicles on incoming lanes) as reward.
    This is the reward used by the LIT baseline in the ablation study of the paper.

    Args:
        lane_counts:      raw output from eng.get_lane_vehicle_count()
        intersection_cfg: config dict produced by parse_roadnet() for this intersection

    Returns:
        float: reward value (<= 0)
    """
    total_queue = sum(lane_counts.get(lane, 0) for lane in intersection_cfg["in_lanes"])
    return -float(total_queue)


# ── debugging helper (for visualisation during training) ──────────────
def get_pressure_breakdown(
    lane_counts: LaneCounts,
    intersection_cfg: IntersectionConfig,
) -> List[Dict]:
    """
    Return detailed pressure per movement for debugging/visualisation.
    Not intended to be called by the agent.

    Args:
        lane_counts:      raw output from eng.get_lane_vehicle_count()
        intersection_cfg: config dict produced by parse_roadnet() for this intersection

    Returns:
        List of dicts, each containing:
        {
          "in_lane":     str,
          "out_lane":    str,
          "in_count":    int,
          "out_count":   int,
          "in_density":  float,
          "out_density": float,
          "pressure":    float   # signed, absolute value NOT taken
        }
    """
    movements     = intersection_cfg["movements"]
    lane_capacity = intersection_cfg["lane_capacity"]

    breakdown = []
    for in_lane, out_lane in movements:
        in_count  = lane_counts.get(in_lane, 0)
        out_count = lane_counts.get(out_lane, 0)
        in_d  = compute_lane_density(in_count,  lane_capacity)
        out_d = compute_lane_density(out_count, lane_capacity)
        breakdown.append({
            "in_lane":     in_lane,
            "out_lane":    out_lane,
            "in_count":    in_count,
            "out_count":   out_count,
            "in_density":  in_d,
            "out_density": out_d,
            "pressure":    compute_movement_pressure(in_d, out_d),
        })
    return breakdown