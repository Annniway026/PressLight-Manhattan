"""Run a rule-based baseline using the same environment as PressLight."""
import argparse
import csv
import os
import random
import sys
from pathlib import Path

# Support both python -m baselines.run_baselines and the original direct command.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines.baselines import (
    FixedTimeAgent, GreenWaveAgent, MaxPressureAgent, build_greenwave_plans,
)
from environment.cityflow_env import CityFlowEnv


def build_agents(baseline_name, env, phase_duration=15):
    rng = random.Random(env.seed)
    agents = {}
    yellow = env.yellow_ticks * env.interval
    min_green = env.min_green_ticks * env.interval
    if baseline_name == "greenwave":
        plans = build_greenwave_plans(env.flow_data, env.roadnet,
                                      yellow_duration=yellow, min_green=min_green,
                                      horizon=env.total_steps * env.interval,
                                      tick_seconds=env.interval)
    for iid, phases in env.action_space.items():
        if baseline_name == "fixedtime":
            agents[iid] = FixedTimeAgent(iid, num_phases=len(phases),
                                         phase_duration=phase_duration,
                                         yellow_duration=yellow, rng=rng)
        elif baseline_name == "greenwave":
            cycle, splits, offset = plans[iid]
            agents[iid] = GreenWaveAgent(iid, 0, cycle, splits, 0,
                                          yellow_duration=yellow, offset=offset)
            print("[greenwave] {} cycle={}s splits={} offset={:.1f}s".format(
                iid, cycle, splits, offset))
        elif baseline_name == "maxpressure":
            agents[iid] = MaxPressureAgent(iid, env.network[iid]["phase_movements"])
        else:
            raise ValueError("Unknown baseline: {}".format(baseline_name))
    return agents


def run(env, agents, baseline_name):
    initial_signals = {}
    rng = random.Random(env.seed)
    for iid, agent in agents.items():
        phases = env.action_space[iid]
        if baseline_name == "fixedtime":
            # Start at a seeded random point in the repeating fixed-time cycle.
            green_ticks = env._ticks(agent.phase_duration)
            slot = green_ticks + env.yellow_ticks if len(phases) > 1 else green_ticks
            phase_index, offset = divmod(rng.randrange(len(phases) * slot), slot)
            if offset < green_ticks:
                initial_signals[iid] = (phases[phase_index], offset, None)
            else:
                next_phase = phases[(phase_index + 1) % len(phases)]
                initial_signals[iid] = (0, offset - green_ticks, next_phase)
        elif baseline_name == "greenwave":
            phase, elapsed, pending = agent.signal_at(0)
            initial_signals[iid] = (phases[phase] if phase is not None else 0,
                                    int(round(elapsed / env.interval)),
                                    phases[pending] if pending is not None else None)
    observations = env.reset(initial_signals)
    done = False
    next_report = 500
    while not done:
        actions = {}
        for iid, agent in agents.items():
            phase = agent.choose_action(observations[iid], current_time=env.current_time)
            if baseline_name in ("fixedtime", "greenwave"):
                phase = env.action_space[iid][phase]
            actions[iid] = phase
        # Schedules need tick-level timing. MaxPressure uses the same decision
        # frequency as the RL environment and observes the same green constraints.
        steps = 1 if baseline_name in ("fixedtime", "greenwave") else None
        observations, _, done, metrics = env.step(actions, steps=steps)
        if env.ticks >= next_report:
            print("  step {}/{}  avg_travel_time={:.1f}s".format(
                env.ticks, env.total_steps, metrics["avg_travel_time"]))
            next_report += 500
    return metrics


def save_results(log_path, baseline_name, data_dir, seed, metrics):
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(baseline=baseline_name, scenario=os.path.basename(os.path.normpath(data_dir)),
               seed=seed, **metrics)
    write_header = not path.exists() or path.stat().st_size == 0
    if not write_header:
        with path.open(newline="", encoding="utf-8") as handle:
            previous_header = next(csv.reader(handle), [])
        if previous_header != list(row):
            raise ValueError("CSV header is from an older format. Choose a new --log path.")
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Run a baseline on CityFlow")
    parser.add_argument("--baseline", required=True,
                        choices=["fixedtime", "greenwave", "maxpressure"])
    parser.add_argument("--data", default="data/Manhattan",
                        help="scenario directory containing config.json")
    parser.add_argument("--steps", type=int, default=3600, help="simulator ticks")
    parser.add_argument("--yellow", type=int, default=5, help="clearance duration in seconds")
    parser.add_argument("--min-green", type=int, default=10, help="minimum green in seconds")
    parser.add_argument("--phase-duration", type=int, default=15, help="FixedTime green seconds")
    parser.add_argument("--decision-interval", type=int, default=15,
                        help="MaxPressure/RL decision interval in seconds")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--log", default="logs/baseline_results_v2.csv")
    args = parser.parse_args()
    if args.baseline == "fixedtime" and args.phase_duration < args.min_green:
        parser.error("--phase-duration must be at least --min-green")
    try:
        env = CityFlowEnv(Path(args.data) / "config.json", total_steps=args.steps,
                          min_green=args.min_green, yellow_duration=args.yellow,
                          decision_interval=args.decision_interval, seed=args.seed,
                          thread_num=args.threads)
        agents = build_agents(args.baseline, env, args.phase_duration)
        print("[info] {}: {} intersections, {} ticks, seed={}".format(
            args.baseline, len(env.intersection_ids), env.total_steps, env.seed))
        metrics = run(env, agents, args.baseline)
        save_results(args.log, args.baseline, args.data, env.seed, metrics)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, "[error] {}\n".format(error))
    print("\n" + "=" * 45)
    for key, value in metrics.items():
        print("  {:28} {}".format(key, value))
    print("[saved] {}".format(args.log))


if __name__ == "__main__":
    main()
