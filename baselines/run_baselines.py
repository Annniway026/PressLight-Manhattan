# run_baselines.py
"""
run a single baseline agent on a cityflow scenario and report metrics.

usage:
    python run_baselines.py --baseline fixedtime --data data/Manhattan
    python run_baselines.py --baseline greenwave --data data/Manhattan
    python run_baselines.py --baseline maxpressure --data data/Manhattan

args:
    --baseline   which agent to run: fixedtime | greenwave | maxpressure
    --data       path to scenario folder containing config.json, roadnetFile.json, flow.json
    --steps      total simulation steps (default: 3600)
    --yellow     yellow + all-red duration in seconds between phase switches (default: 5 second)

outputs:
    prints average travel time and throughput to stdout.
    appends one row to logs/baseline_results.csv for comparison.
"""

import argparse
import csv
import json
import os
import sys

# ── cityflow import (inside docker container) ─────────────────────────────────
try:
    import cityflow
except ImportError:
    print("[error] cityflow not found. run this script inside the docker container.")
    sys.exit(1)

from baselines import (
    FixedTimeAgent,
    GreenWaveAgent,
    MaxPressureAgent,
    compute_greenwave_params,
    parse_phase_movements,
)

# ── constants ─────────────────────────────────────────────────────────────────
LANE_CAPACITY    = 25  # uniform fallback capacity per lane
TRANSITION_PHASE = 0 # yellow and all-red


# ── helpers ───────────────────────────────────────────────────────────────────
def load_json(path):
    with open(path) as f:
        return json.load(f)


def get_intersection_ids(roadnetFile):
    """return ids of all non-virtual (signal-controlled) intersections."""
    return [
        i["id"] for i in roadnetFile["intersections"]
        if not i.get("virtual", False)
    ]


def sort_by_arterial_position(intersection_ids, roadnetFile):
    """
    sort intersection ids by geographic position along the arterial.
    uses the intersection's point coordinates from roadnetFile.json.
    """
    # build lookup: id -> (x, y)
    coord = {}
    for inter in roadnetFile["intersections"]:
        if not inter.get("virtual", False):
            p = inter.get("point", {})
            coord[inter["id"]] = (p.get("x", 0), p.get("y", 0))
    return sorted(intersection_ids, key=lambda iid: (coord[iid][0], coord[iid][1]))


def get_num_phases(roadnetFile, inter_id):
    """
    return number of green (actionable) phases for a given intersection.
    phase 0 is the transition phase (yellow/all-red) and is excluded.
    green phases are indices 1..N, so the count is total_phases - 1.
    """
    for i in roadnetFile["intersections"]:
        if i["id"] == inter_id:
            total = len(i.get("trafficLight", {}).get("lightphases", []))
            return max(total - 1, 1)  # subtract phase 0; at least 1
    return 4  # fallback


def collect_metrics(eng):
    """
    return average travel time and remaining vehicle count.
    avg travel time covers only vehicles that completed their trip.
    remaining vehicles approximates those still in the network.
    """
    avg_travel_time = eng.get_average_travel_time()
    vehicle_count   = eng.get_vehicle_count()
    return avg_travel_time, vehicle_count


def save_results(log_path, baseline_name, data_dir, steps,
                 avg_travel_time, remaining_vehicles):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    write_header = not os.path.exists(log_path)
    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["baseline", "scenario", "steps",
                             "avg_travel_time", "remaining_vehicles"])
        writer.writerow([baseline_name, os.path.basename(data_dir),
                         steps, f"{avg_travel_time:.2f}", remaining_vehicles])


# ── agent factory ─────────────────────────────────────────────────────────────
def build_agents(baseline_name, intersection_ids, roadnetFile, roadnetFile_path,
                 flow_data, roadnetFile_data):
    """
    instantiate one agent per intersection for the chosen baseline.
    returns: dict {inter_id: agent}
    """
    agents = {}

    if baseline_name == "fixedtime":
        for inter_id in intersection_ids:
            # get_num_phases returns count of green phases only (phase 0 excluded)
            num_phases = get_num_phases(roadnetFile, inter_id)
            agents[inter_id] = FixedTimeAgent(
                intersection_id=inter_id,
                num_phases=num_phases,
                phase_duration=15,
            )

    elif baseline_name == "greenwave":
        # fix: sort intersections by geographic position so that position_index
        # reflects actual arterial order (y-axis = NS avenue direction for manhattan)
        ordered_ids = sort_by_arterial_position(intersection_ids, roadnetFile)
        # fix: pass num_green_phases from the actual roadnetFile (8 for manhattan)
        # so that L and phase_splits are computed with the correct phase count
        sample_id      = intersection_ids[0]
        num_green      = get_num_phases(roadnetFile, sample_id)
        cycle_length, phase_splits, offset_per_hop = compute_greenwave_params(
            flow_data, roadnetFile_data, num_green_phases=num_green
        )
        print(f"[greenwave] green_phases={num_green}  cycle={cycle_length}s  "
              f"splits={phase_splits}  offset_per_hop={offset_per_hop:.1f}s")
        # build position index from geographically sorted order
        position_map = {iid: pos for pos, iid in enumerate(ordered_ids)}
        for inter_id in intersection_ids:
            agents[inter_id] = GreenWaveAgent(
                intersection_id=inter_id,
                position_index=position_map[inter_id],
                cycle_length=cycle_length,
                phase_splits=phase_splits,
                offset_per_hop=offset_per_hop,
            )

    elif baseline_name == "maxpressure":
        # parse_phase_movements already excludes phase 0 (transition phase)
        all_phase_movements = parse_phase_movements(roadnetFile_path)
        for inter_id in intersection_ids:
            phase_to_movements = all_phase_movements.get(inter_id, {})
            if not phase_to_movements:
                print(f"[warning] no phase movements found for {inter_id}, "
                      f"agent will always return phase 1")
            agents[inter_id] = MaxPressureAgent(
                intersection_id=inter_id,
                phase_to_movements=phase_to_movements,
                lane_capacity=LANE_CAPACITY,
            )

    else:
        raise ValueError(f"unknown baseline: {baseline_name}. "
                         f"choose from fixedtime | greenwave | maxpressure")

    return agents


# ── agent query ───────────────────────────────────────────────────────────────
def _query_agent(agent, baseline_name, lane_counts, step):
    """
    query the agent for its desired green phase index in cityflow.

    fixedtime / greenwave: agents cycle internally from 0 to num_phases-1.
    +1 maps their output to real cityflow green phases (1..N),
    skipping phase 0 which is the yellow/all-red transition phase.

    maxpressure: selects directly from phase indices parsed from roadnetFile
    (phase 0 already excluded in parse_phase_movements), no offset needed.
    """
    if baseline_name == "maxpressure":
        obs = {"lane_vehicle_counts": lane_counts, "lane_max_capacity": {}}
        return agent.choose_action(obs)
    elif baseline_name == "greenwave":
        return agent.choose_action(current_time=step) + 1  # +1 to skip phase 0
    else:
        return agent.choose_action() + 1  # fixedtime: +1 to skip phase 0


# ── simulation loop ───────────────────────────────────────────────────────────
def run(eng, agents, intersection_ids, baseline_name, total_steps, yellow_duration):
    """
    main simulation loop with correct yellow + all-red transition logic.

    phase lifecycle per intersection:
        [TRANSITION_PHASE active — initial cleared state]
        → agent decides first green phase
        [green phase active]
        → agent requests switch
        → set TRANSITION_PHASE immediately (yellow + all-red in cityflow)
        [yellow_duration steps, agent not queried]
        → yellow expires → agent decides next green phase
        [new green phase active]
        → ...
    """
    # initialise all intersections to transition phase
    for iid in intersection_ids:
        eng.set_tl_phase(iid, TRANSITION_PHASE)

    current_phases = {iid: TRANSITION_PHASE for iid in intersection_ids}
    yellow_timer   = {iid: 0               for iid in intersection_ids}
    in_yellow      = {iid: False           for iid in intersection_ids}

    for step in range(total_steps):
        lane_counts = eng.get_lane_vehicle_count()

        for inter_id in intersection_ids:
            agent = agents[inter_id]

            if in_yellow[inter_id]:
                # yellow + all-red period: cityflow already shows TRANSITION_PHASE,
                # agent is not queried until the countdown finishes
                yellow_timer[inter_id] -= 1
                if yellow_timer[inter_id] == 0:
                    # yellow over: agent now decides the next green phase
                    next_phase = _query_agent(agent, baseline_name, lane_counts, step)
                    eng.set_tl_phase(inter_id, next_phase)
                    current_phases[inter_id] = next_phase
                    in_yellow[inter_id]      = False
                continue

            # green phase active: query agent for desired phase
            desired_phase = _query_agent(agent, baseline_name, lane_counts, step)

            if desired_phase != current_phases[inter_id]:
                # phase change: set transition phase immediately (yellow + all-red),
                # then wait yellow_duration steps before committing new green phase
                eng.set_tl_phase(inter_id, TRANSITION_PHASE)
                in_yellow[inter_id]    = True
                yellow_timer[inter_id] = yellow_duration

        eng.next_step()

        if (step + 1) % 500 == 0:
            att = eng.get_average_travel_time()
            print(f"  step {step + 1}/{total_steps}  avg_travel_time={att:.1f}s")

    return collect_metrics(eng)


# ── entry point ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="run a baseline agent on cityflow")
    parser.add_argument("--baseline", required=True,
                        choices=["fixedtime", "greenwave", "maxpressure"],
                        help="which baseline to run")
    parser.add_argument("--data", default="data/Manhattan",
                        help="path to scenario folder with config.json")
    parser.add_argument("--steps", type=int, default=3600,
                        help="total simulation steps (default: 3600)")
    parser.add_argument("--yellow", type=int, default=5,
                        help="yellow + all-red duration in steps (default: 5)")
    args = parser.parse_args()

    config_path = os.path.join(args.data, "config.json")
    log_path    = "logs/baseline_results.csv"

    if not os.path.exists(config_path):
        print(f"[error] file not found: {config_path}")
        sys.exit(1)

    # derive roadnet and flow paths from config fields (dir + roadnetFile / flowFile)
    config_data  = load_json(config_path)
    data_dir     = config_data.get("dir", args.data)
    roadnet_path = os.path.join(data_dir, config_data["roadnetFile"])
    flow_path    = os.path.join(data_dir, config_data["flowFile"])

    for p in [roadnet_path, flow_path]:
        if not os.path.exists(p):
            print(f"[error] file not found: {p}")
            sys.exit(1)

    roadnet_data = load_json(roadnet_path)
    flow_data    = load_json(flow_path)
    roadnet      = roadnet_data

    intersection_ids = get_intersection_ids(roadnet)
    print(f"[info] scenario     : {args.data}")
    print(f"[info] baseline     : {args.baseline}")
    print(f"[info] intersections: {len(intersection_ids)}")
    print(f"[info] steps        : {args.steps}")

    eng = cityflow.Engine(config_path, thread_num=4)

    agents = build_agents(
        args.baseline, intersection_ids, roadnet,
        roadnet_path, flow_data, roadnet_data
    )

    print(f"\n[running {args.baseline}...]")
    avg_travel_time, remaining_vehicles = run(
        eng, agents, intersection_ids,
        args.baseline, args.steps, args.yellow
    )

    print(f"\n{'='*45}")
    print(f"  baseline        : {args.baseline}")
    print(f"  avg travel time : {avg_travel_time:.2f} s")
    print(f"  remaining cars  : {remaining_vehicles}")
    print(f"{'='*45}")

    save_results(log_path, args.baseline, args.data,
                 args.steps, avg_travel_time, remaining_vehicles)
    print(f"[saved] results appended to {log_path}")


if __name__ == "__main__":
    main()