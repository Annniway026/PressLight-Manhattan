import itertools
import json
import tempfile
import unittest
from pathlib import Path

from agents.reward import compute_intersection_reward, compute_queue_length_reward
from baselines.baselines import MaxPressureAgent, _extract_intersection_demands, build_greenwave_plans
from baselines.run_baselines import build_agents, run
from environment.cityflow_env import CityFlowEnv
from environment.roadnet import parse_network


def road(road_id, start, end, length):
    return {
        "id": road_id, "startIntersection": start, "endIntersection": end,
        "points": [{"x": 0, "y": 0}, {"x": length, "y": 0}],
        "lanes": [{"maxSpeed": 11}],
    }


def link(start, end):
    return {"startRoad": start, "endRoad": end,
            "laneLinks": [{"startLaneIndex": 0, "endLaneIndex": 0}]}


ROADNET = {
    "roads": [road("a", "v1", "i", 75), road("b", "i", "j", 150),
              road("c", "v2", "i", 75), road("d", "i", "v3", 75),
              road("e", "j", "v4", 75), road("f", "v5", "j", 75),
              road("g", "j", "v6", 75)],
    "intersections": [
        {"id": "i", "point": {"x": 0, "y": 0},
         "roadLinks": [link("a", "b"), link("c", "d"), link("a", "b")],
         "trafficLight": {"lightphases": [{"availableRoadLinks": []},
                                         {"availableRoadLinks": [0, 2]},
                                         {"availableRoadLinks": [1]}]}},
        {"id": "j", "point": {"x": 150, "y": 0},
         "roadLinks": [link("b", "e"), link("f", "g")],
         "trafficLight": {"lightphases": [{"availableRoadLinks": []},
                                         {"availableRoadLinks": [0]},
                                         {"availableRoadLinks": [1]}]}},
        {"id": "v1", "virtual": True},
    ],
}
FLOW = [
    {"route": ["a", "b", "e"], "interval": 4, "startTime": 0, "endTime": 3599},
    {"route": ["c", "d"], "interval": 20, "startTime": 0, "endTime": 3599},
]


class FakeEngine:
    def reset(self, reset_rng):
        self.phases = {}
        self.history = {"i": [], "j": []}
        self.ticks = 0

    def set_tl_phase(self, iid, phase):
        self.phases[iid] = phase

    def next_step(self):
        for iid, phase in self.phases.items():
            self.history[iid].append(phase)
        self.ticks += 1

    def get_lane_vehicle_count(self):
        return {"a_0": 5, "b_0": 5, "c_0": 7, "d_0": 0}

    def get_lane_waiting_vehicle_count(self):
        return {"a_0": 1, "c_0": 2}

    def get_lane_vehicles(self):
        return {"a_0": ["v"]}

    def get_vehicle_distance(self):
        return {"v": 70.0}

    def get_vehicles(self, include_waiting=False):
        return ["v"] if self.ticks < 2 else []

    def get_average_travel_time(self):
        return 20

    def get_vehicle_count(self):
        return len(self.get_vehicles())


class TrafficControlTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.scenario = Path(self.directory.name)
        for name, value in (("roadnet.json", ROADNET), ("flow.json", FLOW)):
            (self.scenario / name).write_text(json.dumps(value), encoding="utf-8")
        self.engine = FakeEngine()

    def tearDown(self):
        self.directory.cleanup()

    def environment(self, interval=1, **kwargs):
        config_path = self.scenario / "config.json"
        config_path.write_text(json.dumps({
            "dir": str(self.scenario), "roadnetFile": "roadnet.json",
            "flowFile": "flow.json", "interval": interval,
            "seed": 42, "rlTrafficLight": True,
        }), encoding="utf-8")
        return CityFlowEnv(config_path, engine=self.engine, **kwargs)

    def test_capacity_movement_deduplication_and_reward(self):
        config = parse_network(ROADNET)["i"]
        self.assertEqual(config["lane_capacities"]["a_0"], 10)
        self.assertEqual(config["lane_capacities"]["b_0"], 20)
        self.assertEqual(len(config["movements"]), 2)
        self.assertEqual(len(config["phase_movements"][1]), 1)
        counts = {"a_0": 5, "b_0": 5, "c_0": 0, "d_0": 2}
        self.assertAlmostEqual(compute_intersection_reward(counts, config), -0.05)
        self.assertAlmostEqual(compute_intersection_reward(counts, config, True), -0.45)
        self.assertEqual(compute_queue_length_reward({"a_0": 1, "c_0": 2}, config), -3)
        agent = MaxPressureAgent("i", config["phase_movements"])
        self.assertEqual(agent.choose_action({"lane_vehicle_counts": counts,
            "lane_max_capacity": config["lane_capacities"]}), 1)

    def test_flow_interval_and_turn_direction_change_demand(self):
        demand = _extract_intersection_demands(FLOW, ROADNET)
        self.assertEqual(demand["i"], [900, 180])
        self.assertEqual(demand["j"], [900, 0])
        faster = [dict(FLOW[0], interval=2), FLOW[1]]
        self.assertEqual(_extract_intersection_demands(faster, ROADNET)["i"], [1800, 180])
        plans = build_greenwave_plans(FLOW, ROADNET, tick_seconds=0.5)
        self.assertEqual(plans["i"][0], plans["j"][0])
        cycle, splits, offset = plans["i"]
        self.assertAlmostEqual(sum(splits) + 10, cycle)
        self.assertGreater(splits[0], splits[1])
        self.assertAlmostEqual(plans["j"][2] - offset, 13.5)

    def test_signal_timing_pending_action_and_episode_reset(self):
        env = self.environment(interval=0.5, total_steps=40, min_green=2,
                               yellow_duration=1, decision_interval=1)
        obs = env.reset()
        self.assertEqual(obs["i"]["incoming_segments"]["a_0"], [1, 0, 0])
        with self.assertRaises(ValueError):
            env.step({"i": 1, "j": 0})
        self.assertEqual(env.ticks, 0)
        env.step({"i": 1, "j": 1}, steps=3)
        env.step({"i": 2, "j": 1}, steps=1)  # minimum green not yet reached
        obs, _, _, _ = env.step({"i": 2, "j": 1}, steps=1)
        self.assertEqual(obs["i"]["current_phase"], 0)
        self.assertEqual(obs["i"]["pending_phase"], 2)
        obs, _, _, _ = env.step({"i": 1, "j": 1}, steps=1)
        self.assertEqual(obs["i"]["current_phase"], 2)
        env.step({"i": 2, "j": 1}, steps=4)
        self.assertEqual(self.engine.history["i"], [1]*4 + [0]*2 + [2]*4)
        self.assertEqual(env.metrics()["completed_vehicles"], 1)
        self.assertEqual(env.metrics()["phase_switch_count"], 1)
        env.reset()
        self.assertEqual(env.metrics()["completed_vehicles"], 0)
        self.assertEqual(env.metrics()["phase_switch_count"], 0)
        _, _, done, info = env.step({"i": 1, "j": 1}, steps=100)
        self.assertTrue(done)
        self.assertEqual(info["steps"], 40)

    def test_zero_yellow_and_queue_reward(self):
        env = self.environment(total_steps=10, min_green=2, yellow_duration=0,
                               reward_mode="queue_length")
        env.reset()
        env.step({"i": 1, "j": 1}, steps=2)
        _, rewards, _, _ = env.step({"i": 2, "j": 1}, steps=2)
        self.assertEqual(self.engine.history["i"], [1, 1, 2, 2])
        self.assertEqual(rewards["i"], -3)

    def test_fixedtime_full_green_and_yellow_durations(self):
        env = self.environment(total_steps=150)
        agents = build_agents("fixedtime", env)
        run(env, agents, "fixedtime")
        blocks = [(phase, len(list(values))) for phase, values in
                  itertools.groupby(self.engine.history["i"])]
        for phase, duration in blocks[1:-1]:
            self.assertEqual(duration, 5 if phase == 0 else 15)
        self.assertEqual(set(phase for phase, _ in blocks), {0, 1, 2})

    def test_greenwave_schedule_matches_executed_phases(self):
        env = self.environment(interval=0.5, total_steps=400)
        agents = build_agents("greenwave", env)
        run(env, agents, "greenwave")
        for iid, agent in agents.items():
            expected = []
            for tick in range(env.total_steps):
                phase, _, _ = agent.signal_at(tick * env.interval)
                expected.append(0 if phase is None else phase + 1)
            self.assertEqual(self.engine.history[iid], expected)

    def test_maxpressure_decision_interval_and_metrics(self):
        env = self.environment(total_steps=37)
        agents = build_agents("maxpressure", env)
        metrics = run(env, agents, "maxpressure")
        self.assertEqual(metrics["steps"], 37)
        self.assertEqual(metrics["avg_queue_length"], 3)
        self.assertEqual(self.engine.history["i"], [2] * 37)


if __name__ == "__main__":
    unittest.main()
