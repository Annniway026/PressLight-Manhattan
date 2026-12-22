"""Multi-intersection CityFlow environment for rule-based and RL policies."""
import json
import math
import os
import tempfile
from pathlib import Path

from agents.reward import compute_lane_density, compute_network_reward, compute_queue_length_reward
from environment.roadnet import load_json, parse_network
from environment.signal_controller import SignalController


class CityFlowEnv:
    """Action IDs are CityFlow green phase IDs (phase 0 is the clearance phase).

    reset() -> observations
    step({intersection_id: phase_id}, steps=None) -> observations, rewards, done, info

    steps is a count of simulator ticks. By default step advances decision_interval
    seconds, rounded up to a tick. Every intersection must receive a valid action.
    Requests during clearance or minimum green are ignored; available_actions in
    each observation exposes the current legal choices. One action is requested
    at the beginning of the step. Rewards are means over the executed ticks.
    """

    def __init__(self, config_path, total_steps=3600, decision_interval=15,
                 min_green=10, yellow_duration=5, seed=None, thread_num=4,
                 reward_mode="pressure", lane_capacity=25, vehicle_length=5.0,
                 min_gap=2.5, segment_count=3, engine=None):
        self.config_path = Path(config_path).resolve()
        self.config = load_json(self.config_path)
        if not self.config.get("rlTrafficLight", False):
            raise ValueError("CityFlow config must enable rlTrafficLight")
        self.interval = float(self.config.get("interval", 1.0))
        if (not isinstance(total_steps, int) or total_steps <= 0
                or not isinstance(segment_count, int) or segment_count <= 0
                or self.interval <= 0 or decision_interval <= 0
                or min_green <= 0 or yellow_duration < 0):
            raise ValueError("Invalid simulation duration, interval or segment count")
        if reward_mode not in ("pressure", "movement_pressure", "queue_length"):
            raise ValueError("Unknown reward mode: {}".format(reward_mode))
        self.total_steps = int(total_steps)
        self.decision_ticks = max(1, self._ticks(decision_interval))
        self.min_green_ticks = max(1, self._ticks(min_green))
        self.yellow_ticks = self._ticks(yellow_duration)
        self.segment_count = segment_count
        self.reward_mode = reward_mode
        self.seed = self.config.get("seed", 0) if seed is None else seed
        directory = Path(self.config.get("dir", "."))
        candidates = [directory] if directory.is_absolute() else [
            Path.cwd() / directory, self.config_path.parent / directory,
        ]
        self.data_dir = next((path.resolve() for path in candidates if
                             (path / self.config["roadnetFile"]).is_file() and
                             (path / self.config["flowFile"]).is_file()), None)
        if self.data_dir is None:
            raise FileNotFoundError("Roadnet or flow file not found for {}".format(config_path))
        self.roadnet = load_json(self.data_dir / self.config["roadnetFile"])
        self.flow_data = load_json(self.data_dir / self.config["flowFile"])
        self.network = parse_network(self.roadnet, lane_capacity, vehicle_length, min_gap)
        self.intersection_ids = tuple(self.network)
        self.action_space = {iid: tuple(cfg["phase_movements"]) for iid, cfg in self.network.items()}
        if not self.action_space or any(not phases for phases in self.action_space.values()):
            raise ValueError("Every controlled intersection needs phase 0 and at least one green phase")
        if engine is None:
            import cityflow
            config = dict(self.config, dir=str(self.data_dir) + os.sep, seed=self.seed)
            # CityFlow concatenates dir and filenames and resolves dir against cwd.
            # Supply an absolute directory so both config path conventions work.
            with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False,
                                             encoding="utf-8") as handle:
                json.dump(config, handle)
                engine_config_path = handle.name
            try:
                engine = cityflow.Engine(engine_config_path, thread_num=thread_num)
            finally:
                os.unlink(engine_config_path)
        self.engine = engine
        self.controllers = {}
        self.ticks = 0
        self._started = False

    def _ticks(self, seconds):
        return int(math.ceil(seconds / self.interval - 1e-9))

    @property
    def current_time(self):
        return self.ticks * self.interval

    def reset(self, initial_signals=None):
        """Reset episode state; scheduled controllers may supply a phase/age/target tuple.

        Signal ages are in simulator ticks. The initial age represents the portion
        of a repeating schedule that elapsed before the simulation began.
        """
        self.engine.reset(True)
        self.ticks = 0
        initial_signals = initial_signals or {}
        self.controllers = {
            iid: SignalController(self.engine, iid, phases, self.min_green_ticks, self.yellow_ticks,
                                  initial_signals.get(iid))
            for iid, phases in self.action_space.items()
        }
        self._active_ids = set(self.engine.get_vehicles(include_waiting=True))
        self._completed = 0
        self._queue_sum = 0
        self._started = True
        return self.observe()

    def _snapshot(self):
        return self.engine.get_lane_vehicle_count(), self.engine.get_lane_waiting_vehicle_count()

    def observe(self, counts=None, waiting=None):
        """Local observations with consistent lane order and upstream segment counts."""
        if counts is None or waiting is None:
            counts, waiting = self._snapshot()
        lane_vehicles = self.engine.get_lane_vehicles()
        distances = self.engine.get_vehicle_distance()
        observations = {}
        for iid, cfg in self.network.items():
            controller = self.controllers[iid]
            capacities = cfg["lane_capacities"]
            lanes = cfg["in_lanes"] + cfg["out_lanes"]
            local_counts = {lane: counts.get(lane, 0) for lane in lanes}
            segments = {}
            for lane in cfg["in_lanes"]:
                bins = [0] * self.segment_count
                length = cfg["lane_lengths"][lane]
                if length:
                    for vehicle in lane_vehicles.get(lane, []):
                        if vehicle in distances:
                            progress = max(0.0, min(1.0, distances[vehicle] / length))
                            index = min(self.segment_count - 1,
                                        int((1.0 - progress) * self.segment_count))
                            bins[index] += 1
                segments[lane] = bins
            observations[iid] = {
                "current_phase": controller.phase,
                "pending_phase": controller.pending_phase,
                "phase_elapsed": controller.elapsed_ticks * self.interval,
                "available_actions": controller.available_actions,
                "lane_vehicle_counts": local_counts,
                "lane_waiting_counts": {lane: waiting.get(lane, 0) for lane in lanes},
                "lane_max_capacity": dict(capacities),
                "lane_density": {lane: compute_lane_density(count, capacities[lane])
                                 for lane, count in local_counts.items()},
                "incoming_lanes": tuple(cfg["in_lanes"]),
                "outgoing_lanes": tuple(cfg["out_lanes"]),
                "incoming_segments": segments,  # index 0 is closest to stop line
            }
        return observations

    def _rewards(self, counts, waiting):
        if self.reward_mode == "queue_length":
            return {iid: compute_queue_length_reward(waiting, cfg)
                    for iid, cfg in self.network.items()}
        return compute_network_reward(counts, self.network, self.reward_mode == "movement_pressure")

    def step(self, actions, steps=None):
        if not self._started:
            raise RuntimeError("Call reset() before step()")
        if self.ticks >= self.total_steps:
            raise RuntimeError("Episode finished; call reset()")
        if set(actions) != set(self.intersection_ids):
            raise ValueError("Supply one action for every controlled intersection")
        for iid, phase in actions.items():
            if phase not in self.action_space[iid]:
                raise ValueError("Invalid phase {} for {}".format(phase, iid))
        steps = self.decision_ticks if steps is None else steps
        if not isinstance(steps, int) or steps <= 0:
            raise ValueError("steps must be a positive integer")
        executed = min(steps, self.total_steps - self.ticks)
        for iid, phase in actions.items():
            self.controllers[iid].request(phase)
        rewards = dict.fromkeys(self.intersection_ids, 0.0)
        for _ in range(executed):
            self.engine.next_step()
            self.ticks += 1
            for controller in self.controllers.values():
                controller.after_tick()
            counts, waiting = self._snapshot()
            for iid, reward in self._rewards(counts, waiting).items():
                rewards[iid] += reward
            self._queue_sum += sum(waiting.values())
            active = set(self.engine.get_vehicles(include_waiting=True))
            self._completed += len(self._active_ids - active)
            self._active_ids = active
        rewards = {iid: value / executed for iid, value in rewards.items()}
        done = self.ticks >= self.total_steps
        return self.observe(counts, waiting), rewards, done, self.metrics()

    def metrics(self):
        """Return episode statistics; throughput counts observed vehicle departures."""
        return {
            "steps": self.ticks,
            "simulation_seconds": self.current_time,
            "avg_travel_time": self.engine.get_average_travel_time(),
            "remaining_vehicles": self.engine.get_vehicle_count(),
            "remaining_including_waiting": len(self._active_ids),
            "completed_vehicles": self._completed,
            "throughput_veh_per_hour": 3600 * self._completed / self.current_time if self.ticks else 0,
            "avg_queue_length": self._queue_sum / self.ticks if self.ticks else 0,
            "phase_switch_count": sum(controller.switch_count for controller in self.controllers.values()),
        }
