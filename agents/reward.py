"""PressLight pressure and queue rewards for CityFlow lane observations."""
from typing import Dict, List, Tuple

from environment.roadnet import load_json, parse_network

LaneCounts = Dict[str, int]
Movement = Tuple[str, str]
IntersectionConfig = Dict[str, object]
RoadNetwork = Dict[str, IntersectionConfig]


def parse_roadnet(roadnet_path: str, lane_capacity: int = 25,
                  vehicle_length: float = 5.0, min_gap: float = 2.5) -> RoadNetwork:
    """Parse movements and estimate capacity; lane_capacity is a geometry fallback."""
    return parse_network(load_json(roadnet_path), lane_capacity, vehicle_length, min_gap)


def compute_lane_density(vehicle_count: int, lane_capacity: int) -> float:
    """Normalize occupancy by positive lane capacity and bound it to [0, 1]."""
    if lane_capacity <= 0:
        raise ValueError("Lane capacity must be positive")
    return max(0.0, min(vehicle_count / lane_capacity, 1.0))


def compute_movement_pressure(in_density: float, out_density: float) -> float:
    return in_density - out_density


def get_pressure_breakdown(lane_counts: LaneCounts,
                           intersection_cfg: IntersectionConfig) -> List[Dict]:
    """Compute signed movement pressures, counting each physical pair once."""
    capacities = intersection_cfg.get("lane_capacities", {})
    fallback = intersection_cfg["lane_capacity"]
    breakdown = []
    for in_lane, out_lane in dict.fromkeys(intersection_cfg["movements"]):
        in_count = lane_counts.get(in_lane, 0)
        out_count = lane_counts.get(out_lane, 0)
        in_density = compute_lane_density(in_count, capacities.get(in_lane, fallback))
        out_density = compute_lane_density(out_count, capacities.get(out_lane, fallback))
        breakdown.append({
            "in_lane": in_lane,
            "out_lane": out_lane,
            "in_count": in_count,
            "out_count": out_count,
            "in_density": in_density,
            "out_density": out_density,
            "pressure": compute_movement_pressure(in_density, out_density),
        })
    return breakdown


def compute_intersection_pressure(lane_counts: LaneCounts,
                                  intersection_cfg: IntersectionConfig,
                                  absolute_movements: bool = False) -> float:
    """Published PressLight Eq. 2: abs(sum(w)); optionally use sum(abs(w))."""
    capacities = intersection_cfg.get("lane_capacities", {})
    fallback = intersection_cfg["lane_capacity"]
    movements = dict.fromkeys(intersection_cfg["movements"])
    lanes = {lane for movement in movements for lane in movement}
    densities = {
        lane: compute_lane_density(lane_counts.get(lane, 0), capacities.get(lane, fallback))
        for lane in lanes
    }
    pressures = [
        compute_movement_pressure(densities[in_lane], densities[out_lane])
        for in_lane, out_lane in movements
    ]
    if absolute_movements:
        return sum(abs(pressure) for pressure in pressures)
    return abs(sum(pressures))


def compute_intersection_reward(lane_counts: LaneCounts,
                                intersection_cfg: IntersectionConfig,
                                absolute_movements: bool = False) -> float:
    return -compute_intersection_pressure(lane_counts, intersection_cfg, absolute_movements)


def compute_network_reward(lane_counts: LaneCounts, network: RoadNetwork,
                           absolute_movements: bool = False) -> Dict[str, float]:
    return {
        inter_id: compute_intersection_reward(lane_counts, cfg, absolute_movements)
        for inter_id, cfg in network.items()
    }


def compute_queue_length_reward(waiting_counts: LaneCounts,
                                intersection_cfg: IntersectionConfig) -> float:
    """Negative stopped-vehicle count using get_lane_waiting_vehicle_count()."""
    return -float(sum(waiting_counts.get(lane, 0) for lane in intersection_cfg["in_lanes"]))
