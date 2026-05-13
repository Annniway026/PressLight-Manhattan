# baselines.py
"""
rule-based traffic signal control baselines for comparison

3 baselines:
    FixedTimeAgent   — FixedTime
    GreenWaveAgent   — GreenWave
    MaxPressureAgent — MaxPressure (no RL)

all agents use the same BaselineAgent interface:
    choose_action(obs, current_time=None) -> int (phase index)

phase index convention (manhattan roadnet):
    phase 0   — transition phase (yellow + all-red, right-turns only), time=5s
    phase 1-8 — green phases, time=30s each
    agents return only green phase indices (1..N).
    the transition phase is handled externally by run_baselines.py.
"""

import json
import math
import random
from typing import Dict, List, Tuple, Optional


# ── type aliases ──────────────────────────────────────────────────────────────
LaneCounts     = Dict[str, int]
Movement       = Tuple[str, str]           # (in_lane_id, out_lane_id)
PhaseMovements = Dict[int, List[Movement]] # phase_idx -> list of movements


# ── base interface ────────────────────────────────────────────────────────────
class BaselineAgent:
    """common interface for all rule-based baselines."""
    def choose_action(self, obs, current_time=None):
        raise NotImplementedError


# ── fixedtime ─────────────────────────────────────────────────────────────────
class FixedTimeAgent(BaselineAgent):
    """
    FixedTime:
    - each phase runs for a fixed duration regardless of traffic state.
    - random offset at init gives each intersection a different cycle start point.

    paper setting:
    - phase_duration = 15s (green time per phase, excluding yellow)
    - 2 phases (WE-straight, SN-straight) for uni-directional traffic,
    - 4 phases for traffic with turning vehicles.
    - num_phases should match the number of green phases in the roadnet (e.g. 8 for manhattan).
    - agent returns values 0..num_phases-1; run_baselines adds +1 to map to cityflow phase 1..N.
    """
    def __init__(self, intersection_id, num_phases=4,
                 phase_duration=15, yellow_duration=5):
        self.intersection_id        = intersection_id
        self.num_phases             = num_phases
        self.phase_duration         = phase_duration   # 15s green time per phase
        self.yellow_duration        = yellow_duration  # 5s, enforced by run_baselines.py
        # random offset: each intersection starts at a different point in the cycle
        self.current_phase          = random.randint(0, num_phases - 1)
        # use phase_duration - 1 to avoid triggering an immediate switch on the first step
        self.time_since_last_change = random.randint(0, phase_duration - 1)

    def choose_action(self, obs=None, current_time=None):
        """
        returns an internal phase index (0..num_phases-1).
        obs and current_time are ignored; timing is purely internal.
        note: this is called only during green periods; the timer does not
        advance during yellow transitions (run_baselines skips the agent then).
        """
        self.time_since_last_change += 1
        if self.time_since_last_change >= self.phase_duration:
            self.time_since_last_change = 0
            self.current_phase = (self.current_phase + 1) % self.num_phases
        return self.current_phase


# ── greenwave ─────────────────────────────────────────────────────────────────
class GreenWaveAgent(BaselineAgent):
    """
    GreenWave:
    - all intersections share the same cycle length; offsets stagger green waves
      so a vehicle travelling at free-flow speed hits consecutive green lights.
    - phase split is proportional to directional demand.

    use compute_greenwave_params() to derive cycle_length, phase_splits,
    and offset_per_hop from the roadnet and flow data files.

    agent returns values 0..num_phases-1; run_baselines adds +1 to map to cityflow phase 1..N.
    position_index should reflect the intersection's sequential position along the arterial
    (sorted by geographic coordinate), not its index in an arbitrary list.
    """
    def __init__(self, intersection_id, position_index,
                 cycle_length, phase_splits, offset_per_hop,
                 yellow_duration=5):
        self.intersection_id = intersection_id
        self.cycle_length    = cycle_length
        self.phase_splits    = phase_splits   # green duration per phase (seconds)
        self.yellow_duration = yellow_duration  # 5s, enforced by run_baselines.py
        self.num_phases      = len(phase_splits)
        # offset shifts the green wave start for this intersection's position along arterial
        self.offset          = position_index * offset_per_hop
        # validate that phase splits fit within cycle length
        if sum(phase_splits) > cycle_length:
            raise ValueError(
                f"sum(phase_splits)={sum(phase_splits)} exceeds cycle_length={cycle_length}. "
                f"reduce splits or increase cycle_length."
            )

    def choose_action(self, obs=None, current_time=0):
        """
        returns an internal phase index (0..num_phases-1).
        obs is ignored; decision is based on simulation time and offset.
        """
        if current_time is None:
            current_time = 0
        t = (current_time - self.offset) % self.cycle_length
        cumulative = 0
        for phase_idx, split in enumerate(self.phase_splits):
            cumulative += split
            if t < cumulative:
                return phase_idx
        return self.num_phases - 1


def compute_greenwave_params(flow_data: dict, roadnet_data: dict,
                              num_green_phases: int    = 8,
                              free_flow_speed: float  = 40 / 3.6,
                              saturation_flow: int    = 1800,
                              lost_time_per_phase: int = 4):
    """
    compute shared cycle length, phase splits, and per-hop offset from data.

    args:
        flow_data:            parsed flow.json dict
        roadnet_data:         parsed roadnet.json dict
        num_green_phases:     number of actionable green phases per intersection.
                              must match the roadnet (manhattan = 8, excludes phase 0).
                              used for L (total lost time) and demand split.
        free_flow_speed:      m/s, default 40 km/h (paper experimental setting)
        saturation_flow:      veh/h/lane, default 1800
        lost_time_per_phase:  seconds of lost time per phase transition

    returns:
        (cycle_length: int, phase_splits: list[int], offset_per_hop: float)
        phase_splits has num_green_phases entries, one per green phase.
    """
    # fix: use num_green_phases (e.g. 8 for manhattan) instead of hardcoded 4
    demands      = _extract_phase_demands(flow_data, roadnet_data, num_green_phases)
    total_demand = sum(demands)

    # guard against zero demand to prevent division by zero
    if total_demand == 0:
        demands      = [1.0] * num_green_phases
        total_demand = float(num_green_phases)

    # fix: L accounts for all green phases, not just 4
    # webster's optimal cycle formula: C = (1.5L + 5) / (1 - Y)
    L            = num_green_phases * lost_time_per_phase
    Y            = sum(d / saturation_flow for d in demands)
    Y            = min(Y, 0.9)  # cap to prevent division explosion under high demand
    cycle_length = max(int((1.5 * L + 5) / (1 - Y)), num_green_phases * 10)

    # phase splits proportional to demand; enforce minimum 5s green per phase
    effective_green = cycle_length - L
    phase_splits    = [max(int(effective_green * d / total_demand), 5)
                       for d in demands]

    # offset = time to travel one block at free-flow speed
    block_length   = _extract_block_length(roadnet_data)
    offset_per_hop = block_length / free_flow_speed

    return cycle_length, phase_splits, offset_per_hop


def _extract_phase_demands(flow_data: dict, roadnet_data: dict,
                            num_phases: int = 8) -> List[float]:
    """
    estimate demand per phase from flow.json.
    uses a uniform split across all green phases as a safe default, because
    mapping individual vehicle routes to specific signal phases requires full
    turning-movement counts not directly available in flow.json.

    args:
        flow_data:   parsed flow.json dict
        roadnet_data: parsed roadnet.json dict (unused; reserved for future direction-based split)
        num_phases:  number of green phases to split demand across.
                     must match num_green_phases in compute_greenwave_params (e.g. 8 for manhattan).

    returns:
        list of num_phases equal demand values.
    """
    # flow.json is a top-level list in cityflow; handle both list and dict formats
    total_vehicles = len(flow_data) if isinstance(flow_data, list) else len(flow_data.get("vehicles", []))
    base_demand    = total_vehicles / num_phases if total_vehicles > 0 else 100.0
    return [base_demand] * num_phases


def _extract_block_length(roadnet_data: dict) -> float:
    """
    compute average road segment length from roadnet.json coordinate points.
    falls back to 300m if coordinate data is unavailable (paper's approx. block length).
    """
    lengths = []
    for road in roadnet_data.get("roads", []):
        points = road.get("points", [])
        if len(points) >= 2:
            seg_len = 0.0
            for i in range(len(points) - 1):
                dx = points[i + 1]["x"] - points[i]["x"]
                dy = points[i + 1]["y"] - points[i]["y"]
                seg_len += math.sqrt(dx * dx + dy * dy)
            lengths.append(seg_len)
    return sum(lengths) / len(lengths) if lengths else 300.0  # 300m paper default


# ── maxpressure ───────────────────────────────────────────────────────────────
class MaxPressureAgent(BaselineAgent):
    """
    max-pressure:
    - greedily selects the phase that maximizes total movement pressure:
        theta(phase) = sum of w(l,m) for all active movements in phase
        w(l,m) = x(l)/xmax(l) - x(m)/xmax(m)   (paper eq. 1)
    - no learning — purely reactive rule-based control.
    - use parse_phase_movements() to build phase_to_movements from roadnet.json.
      phase 0 (transition) is excluded by parse_phase_movements; agent returns 1..N directly.
    """
    def __init__(self, intersection_id: str,
                 phase_to_movements: PhaseMovements,
                 lane_capacity: int = 25):
        self.intersection_id    = intersection_id
        self.phase_to_movements = phase_to_movements  # {phase_idx: [(in_lane, out_lane), ...]}
        self.lane_capacity      = lane_capacity        # uniform fallback when per-lane cap unavailable

    def choose_action(self, obs: dict, current_time=None):
        """
        select the green phase with the highest total movement pressure.

        args:
            obs: dict with keys:
                'lane_vehicle_counts': {lane_id: num_vehicles}
                'lane_max_capacity':   {lane_id: max_vehicles}  (optional)
            current_time: ignored (maxpressure is reactive, not time-based)

        returns:
            int: phase index (1..N, never 0) with maximum pressure.
                 returns min available phase if phase_to_movements is empty.
        """
        lane_vehicle_counts = obs.get("lane_vehicle_counts", {})
        lane_max_capacity   = obs.get("lane_max_capacity",   {})

        # fix: initialise best_phase from actual available keys instead of 0 (transition phase).
        # if phase_to_movements is empty, fall back to phase 1 with a logged warning.
        if not self.phase_to_movements:
            return 1
        best_phase    = min(self.phase_to_movements.keys())
        best_pressure = -float('inf')

        for phase_id, movements in self.phase_to_movements.items():
            phase_pressure = 0.0
            for (in_lane, out_lane) in movements:
                x_in    = lane_vehicle_counts.get(in_lane,  0)
                x_out   = lane_vehicle_counts.get(out_lane, 0)
                cap_in  = lane_max_capacity.get(in_lane,  self.lane_capacity)
                cap_out = lane_max_capacity.get(out_lane, self.lane_capacity)
                # pressure per paper eq.1: w(l,m) = x(l)/xmax(l) - x(m)/xmax(m)
                phase_pressure += x_in / cap_in - x_out / cap_out

            if phase_pressure > best_pressure:
                best_pressure = phase_pressure
                best_phase    = phase_id

        return best_phase


# ── roadnet parser for maxpressure ────────────────────────────────────────────
def parse_phase_movements(roadnet_path: str) -> Dict[str, PhaseMovements]:
    """
    parse roadnet.json to build phase_to_movements for every intersection.
    uses cityflow's trafficLight.lightphases.availableRoadLinks to map
    each green phase index to its allowed (in_lane, out_lane) movement pairs.
    phase 0 (transition / yellow+all-red) is excluded from all intersections.

    args:
        roadnet_path: path to roadnet.json

    returns:
        dict: {intersection_id: {phase_idx: [(in_lane, out_lane), ...]}}
              phase_idx ranges over green phases only (1..N, never 0).

    example:
        all_phase_movements = parse_phase_movements("data/Manhattan/roadnet.json")
        agent = MaxPressureAgent("intersection_1_1", all_phase_movements["intersection_1_1"])
    """
    with open(roadnet_path, 'r') as f:
        roadnet = json.load(f)

    result: Dict[str, PhaseMovements] = {}

    for intersection in roadnet["intersections"]:
        if intersection.get("virtual", False):
            continue

        inter_id     = intersection["id"]
        road_links   = intersection.get("roadLinks", [])
        light_phases = intersection.get("trafficLight", {}).get("lightphases", [])

        # step 1: build (in_lane, out_lane) pairs for each roadLink index
        roadlink_movements: Dict[int, List[Movement]] = {}
        for rl_idx, road_link in enumerate(road_links):
            start_road = road_link["startRoad"]
            end_road   = road_link["endRoad"]
            pairs: List[Movement] = []
            for lane_link in road_link.get("laneLinks", []):
                in_lane  = f"{start_road}_{lane_link['startLaneIndex']}"
                out_lane = f"{end_road}_{lane_link['endLaneIndex']}"
                pairs.append((in_lane, out_lane))
            roadlink_movements[rl_idx] = pairs

        # step 2: map each green phase to its movements via availableRoadLinks.
        # phase 0 is the transition phase (yellow/all-red) — excluded so that
        # maxpressure only selects from real green phases (1..N).
        phase_to_movements: PhaseMovements = {}
        for phase_idx, phase in enumerate(light_phases):
            if phase_idx == 0:
                continue  # skip transition phase
            allowed_links   = phase.get("availableRoadLinks", [])
            phase_movements: List[Movement] = []
            for rl_idx in allowed_links:
                phase_movements.extend(roadlink_movements.get(rl_idx, []))
            phase_to_movements[phase_idx] = phase_movements

        result[inter_id] = phase_to_movements

    return result