"""Rule-based controllers. FixedTime/GreenWave return zero-based green indices;
MaxPressure returns actual CityFlow phase IDs, as in the original interface.
"""
import math
import random
from collections import defaultdict
from typing import Dict, List, Tuple

from agents.reward import compute_lane_density
from environment.roadnet import load_json, parse_network, road_length

Movement = Tuple[str, str]
PhaseMovements = Dict[int, List[Movement]]


class BaselineAgent:
    def choose_action(self, obs=None, current_time=None):
        raise NotImplementedError


class FixedTimeAgent(BaselineAgent):
    """Fixed green durations with a seeded random initial green phase."""

    def __init__(self, intersection_id, num_phases=4, phase_duration=15,
                 yellow_duration=5, rng=None):
        if num_phases < 1 or phase_duration <= 0 or yellow_duration < 0:
            raise ValueError("Invalid FixedTime timing")
        self.intersection_id = intersection_id
        self.num_phases = num_phases
        self.phase_duration = phase_duration
        self.yellow_duration = yellow_duration
        self.current_phase = (rng or random).randrange(num_phases)
        self.time_since_last_change = 0

    def choose_action(self, obs=None, current_time=None):
        if obs is not None:
            # The environment owns the actual elapsed green time.
            phase = obs["current_phase"]
            if phase == 0:
                pending = obs["pending_phase"]
                return pending - 1 if pending is not None else self.current_phase
            self.current_phase = phase - 1
            if obs["phase_elapsed"] + 1e-9 >= self.phase_duration:
                return (self.current_phase + 1) % self.num_phases
            return self.current_phase
        if self.time_since_last_change >= self.phase_duration:
            self.current_phase = (self.current_phase + 1) % self.num_phases
            self.time_since_last_change = 0
        self.time_since_last_change += 1
        return self.current_phase


class GreenWaveAgent(BaselineAgent):
    """Periodic green and clearance intervals, with a time offset in seconds."""

    def __init__(self, intersection_id, position_index, cycle_length, phase_splits,
                 offset_per_hop, yellow_duration=5, offset=None):
        self.intersection_id = intersection_id
        self.cycle_length = cycle_length
        self.phase_splits = phase_splits
        self.yellow_duration = yellow_duration
        self.num_phases = len(phase_splits)
        self.offset = position_index * offset_per_hop if offset is None else offset
        if (not phase_splits or any(split <= 0 for split in phase_splits)
                or yellow_duration < 0 or cycle_length <= 0
                or not math.isclose(
                    sum(phase_splits) + self.num_phases * yellow_duration,
                    cycle_length, abs_tol=1e-6)):
            raise ValueError("GreenWave cycle must equal green plus clearance durations")

    def signal_at(self, current_time):
        """Return (green index, elapsed seconds, optional pending green index)."""
        t = (current_time - self.offset) % self.cycle_length
        if self.num_phases == 1:
            return 0, t, None
        if math.isclose(t, self.cycle_length, abs_tol=1e-8):
            t = 0
        for index, split in enumerate(self.phase_splits):
            if t < split - 1e-8:
                return index, max(0.0, t), None
            t -= split
            if t < self.yellow_duration - 1e-8:
                return None, max(0.0, t), (index + 1) % self.num_phases
            t -= self.yellow_duration
        return 0, 0.0, None

    def choose_action(self, obs=None, current_time=0):
        phase, _, pending = self.signal_at(current_time or 0)
        return phase if pending is None else pending


def _flow_rates(flow_data, horizon):
    """Yield route and demand rate (vehicles/hour), averaged over the run."""
    if horizon <= 0:
        raise ValueError("Demand horizon must be positive")
    flows = flow_data if isinstance(flow_data, list) else flow_data.get("vehicles", [])
    for flow in flows:
        start = float(flow.get("startTime", 0))
        end = float(flow.get("endTime", start))
        interval = float(flow.get("interval", 1))
        if interval <= 0:
            raise ValueError("Flow interval must be positive")
        # CityFlow accepts endTime=-1 for an ongoing flow.
        stop = min(horizon, end) if end >= 0 else horizon
        if start > stop or start >= horizon:
            continue
        last = min(stop, horizon - 1e-9)
        first_index = max(0, int(math.ceil(-start / interval)))
        last_index = int(math.floor((last - start) / interval))
        count = max(0, last_index - first_index + 1)
        yield flow.get("route", []), 3600.0 * count / horizon


def _extract_intersection_demands(flow_data, roadnet_data, horizon=3600):
    """Allocate route turning demand across green phases that serve the turn."""
    by_turn = defaultdict(list)
    demands = {}
    for inter in roadnet_data["intersections"]:
        if inter.get("virtual", False):
            continue
        iid = inter["id"]
        phases = inter.get("trafficLight", {}).get("lightphases", [])
        demands[iid] = [0.0] * (len(phases) - 1)
        links = inter.get("roadLinks", [])
        for index, phase in enumerate(phases[1:]):
            turns = {
                (links[link]["startRoad"], links[link]["endRoad"])
                for link in phase.get("availableRoadLinks", [])
            }
            for turn in turns:
                by_turn[turn].append((iid, index))
    for route, rate in _flow_rates(flow_data, horizon):
        for turn in zip(route, route[1:]):
            matches = by_turn.get(turn, [])
            for iid, index in matches:
                demands[iid][index] += rate / len(matches)
    return demands


def _extract_phase_demands(flow_data, roadnet_data, num_phases=8, horizon=3600):
    demands = _extract_intersection_demands(flow_data, roadnet_data, horizon)
    matching = [values for values in demands.values() if len(values) == num_phases]
    if not matching:
        return [0.0] * num_phases
    return [sum(values) / len(matching) for values in zip(*matching)]


def _cycle_length(demands, lost_time, min_green, saturation_flow):
    if not demands or saturation_flow <= 0 or lost_time < 0 or min_green <= 0:
        raise ValueError("Invalid GreenWave parameters")
    total_lost = len(demands) * lost_time
    ratio = min(sum(demands) / saturation_flow, 0.9)
    return max(int(math.ceil((1.5 * total_lost + 5) / (1 - ratio))),
               len(demands) * (min_green + lost_time))


def allocate_green_splits(demands, cycle_length, yellow_duration, min_green):
    """Allocate the full green budget with integer seconds and a minimum split."""
    budget = cycle_length - len(demands) * yellow_duration
    remaining = budget - len(demands) * min_green
    if remaining < 0 or not demands:
        raise ValueError("Cycle is too short for the required greens")
    weights = demands if sum(demands) > 0 else [1.0] * len(demands)
    shares = [remaining * weight / sum(weights) for weight in weights]
    extras = [int(share) for share in shares]
    remainder = int(remaining - sum(extras))
    order = sorted(range(len(shares)), key=lambda i: shares[i] - extras[i], reverse=True)
    for index in order[:remainder]:
        extras[index] += 1
    return [min_green + extra for extra in extras]


def _extract_block_length(roadnet_data):
    lengths = [road_length(road) for road in roadnet_data.get("roads", [])]
    lengths = [length for length in lengths if length > 0]
    return sum(lengths) / len(lengths) if lengths else 300.0


def compute_greenwave_params(flow_data, roadnet_data, num_green_phases=8,
                             free_flow_speed=40 / 3.6, saturation_flow=1800,
                             lost_time_per_phase=5, min_green=10, horizon=3600):
    """Return representative cycle/splits and mean block traversal time."""
    demands = _extract_phase_demands(flow_data, roadnet_data, num_green_phases, horizon)
    cycle = _cycle_length(demands, lost_time_per_phase, min_green, saturation_flow)
    splits = allocate_green_splits(demands, cycle, lost_time_per_phase, min_green)
    return cycle, splits, _extract_block_length(roadnet_data) / free_flow_speed


def build_greenwave_plans(flow_data, roadnet_data, yellow_duration=5,
                          min_green=10, horizon=3600, free_flow_speed=40 / 3.6,
                          tick_seconds=1.0):
    """Use a common cycle, local turn-demand splits and directional travel offsets.

    All timing is planned in whole simulator ticks before converting to seconds.
    """
    demands = _extract_intersection_demands(flow_data, roadnet_data, horizon)
    network = parse_network(roadnet_data)
    yellow_ticks = int(math.ceil(yellow_duration / tick_seconds - 1e-9))
    min_ticks = int(math.ceil(min_green / tick_seconds - 1e-9))
    # Capacity is approximated from the number of incoming lanes served by a phase.
    cycle_ticks = 0
    for iid, values in demands.items():
        lane_counts = [max(1, len({pair[0] for pair in movements}))
                       for movements in network[iid]["phase_movements"].values()]
        per_lane = [demand / lanes for demand, lanes in zip(values, lane_counts)]
        cycle = _cycle_length(per_lane, yellow_duration, min_green, 1800)
        cycle_ticks = max(cycle_ticks, int(math.ceil(cycle / tick_seconds - 1e-9)),
                          len(values) * (min_ticks + yellow_ticks))
    intersections = {inter["id"]: inter.get("point", {"x": 0, "y": 0})
                     for inter in roadnet_data["intersections"]
                     if inter["id"] in demands}
    roads = {road["id"]: road for road in roadnet_data.get("roads", [])}
    volume = defaultdict(float)
    for route, rate in _flow_rates(flow_data, horizon):
        for road_id in route:
            volume[road_id] += rate
    internal = [road for road in roads.values()
                if road.get("startIntersection") in intersections
                and road.get("endIntersection") in intersections]
    # Identify the dominant travel axis from actual used links.
    axis_weights = [0.0, 0.0]
    signed_weights = [0.0, 0.0]
    for road in internal:
        start = intersections[road["startIntersection"]]
        end = intersections[road["endIntersection"]]
        dx, dy = end["x"] - start["x"], end["y"] - start["y"]
        axis = 0 if abs(dx) >= abs(dy) else 1
        weight = volume[road["id"]]
        axis_weights[axis] += weight
        signed_weights[axis] += weight if (dx if axis == 0 else dy) >= 0 else -weight
    axis = max(range(2), key=lambda index: axis_weights[index])
    direction = 1 if signed_weights[axis] >= 0 else -1
    coord = {iid: direction * point["xy"[axis]] for iid, point in intersections.items()}
    origin = min(coord.values())
    distance = {iid: value - origin for iid, value in coord.items()}
    incoming = defaultdict(list)
    for road in internal:
        start, end = road["startIntersection"], road["endIntersection"]
        other_axis = "yx"[axis]
        cross = abs(intersections[end][other_axis] - intersections[start][other_axis])
        along = coord[end] - coord[start]
        if along > 0 and along >= cross:
            incoming[end].append((start, road_length(road), volume[road["id"]]))
    for iid in sorted(coord, key=coord.get):
        if incoming[iid]:
            start, length, _ = max(incoming[iid], key=lambda item: item[2])
            distance[iid] = distance[start] + (length or coord[iid] - coord[start])
    plans = {}
    for iid, values in demands.items():
        split_ticks = allocate_green_splits(values, cycle_ticks, yellow_ticks, min_ticks)
        splits = [ticks * tick_seconds for ticks in split_ticks]
        cycle = cycle_ticks * tick_seconds
        dominant_phase = max(range(len(values)), key=values.__getitem__)
        phase_start = sum(splits[:dominant_phase]) + dominant_phase * yellow_duration
        offset = round((distance[iid] / free_flow_speed - phase_start) / tick_seconds) * tick_seconds
        plans[iid] = (cycle, splits, offset)
    return plans


class MaxPressureAgent(BaselineAgent):
    """Greedy normalized movement pressure; timing is owned by the environment."""

    def __init__(self, intersection_id: str, phase_to_movements: PhaseMovements,
                 lane_capacity: int = 25):
        if not phase_to_movements or lane_capacity <= 0:
            raise ValueError("MaxPressure requires valid green phases and capacity")
        self.intersection_id = intersection_id
        self.phase_to_movements = phase_to_movements
        self.lane_capacity = lane_capacity

    def choose_action(self, obs, current_time=None):
        counts = obs["lane_vehicle_counts"]
        capacities = obs.get("lane_max_capacity", {})
        current = obs.get("current_phase")
        pressures = {}
        for phase, movements in self.phase_to_movements.items():
            pressures[phase] = sum(
                compute_lane_density(counts.get(in_lane, 0), capacities.get(in_lane, self.lane_capacity))
                - compute_lane_density(counts.get(out_lane, 0), capacities.get(out_lane, self.lane_capacity))
                for in_lane, out_lane in dict.fromkeys(movements)
            )
        best = max(pressures, key=pressures.get)
        if current in pressures and math.isclose(pressures[current], pressures[best], abs_tol=1e-9):
            return current
        return best


def parse_phase_movements(roadnet_path: str) -> Dict[str, PhaseMovements]:
    return {iid: cfg["phase_movements"]
            for iid, cfg in parse_network(load_json(roadnet_path)).items()}
