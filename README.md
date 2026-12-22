# PressLight Manhattan

**Traffic signal control and reinforcement-learning environment for Manhattan traffic simulation**

A graduate reinforcement learning course project (Columbia University, Spring 2026) exploring adaptive traffic signals with the CityFlow simulator and a Manhattan road network.

## Implementation and evaluation

- Shared CityFlow environment with intersection-level observations, legal phases, clearance timing, lane occupancy, and queue measurements.
- PressLight-inspired pressure and queue-length rewards for reinforcement learning experiments.
- Fixed-time, GreenWave, and MaxPressure baseline policies using common signal timing constraints.
- Seeded comparisons with average travel time, throughput, queue length, completed trips, and phase-switch counts.
- Synthetic-network logic tests for the environment, road network, rewards, and policies.

This public repository contains the environment, reward functions, baselines, and test infrastructure. The learned-agent entry points are placeholders in this repository. Full Manhattan scenario data and trained-policy results are not included.

## Environment Setup

This project uses Docker to manage the CityFlow simulation environment.

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed

### Steps

**1. Build the Docker image** (only needed once)

Navigate to the project root directory (where the dockerfile is located), then run:
```powershell
docker build -f dockerfile -t presslight-env .
```

**2. Start the container**

Replace the path with your own project directory:
```powershell
docker run -it -v C:\path\to\your\project:/workspace presslight-env /bin/bash
```

**3. Verify the environment** (inside the container)
```bash
cd /workspace
python -c "import cityflow; import tensorflow; import keras; print('all good')"
```

Expected output:
Using TensorFlow backend
all good

### Notes
- The local project directory and `/workspace` inside the container are synced in real time. Any changes made in VS Code will be immediately reflected inside the container.
- The Docker image only needs to be built once. For subsequent sessions, start from Step 2.
- The container does not persist between sessions. Always start a new container with the `docker run` command above when resuming work.

## Running the baselines

Run the following from the project root in the Docker container. Place the
CityFlow scenario files under `data/Manhattan/`. The config must set
`rlTrafficLight` to `true`; its roadnet and flow filenames and directory must
point to your scenario.

```bash
python -m baselines.run_baselines --baseline fixedtime --data data/Manhattan --seed 42
python -m baselines.run_baselines --baseline greenwave --data data/Manhattan --seed 42
python -m baselines.run_baselines --baseline maxpressure --data data/Manhattan --seed 42
```

All three policies use the same clearance and minimum-green logic. By default,
FixedTime uses 15-second greens, GreenWave uses route-based demand splits, and
MaxPressure makes a decision every 15 seconds. The minimum green is 10 seconds
and clearance is 5 seconds. Change these with `--phase-duration`, `--min-green`,
`--yellow`, and `--decision-interval`. `--steps` is measured in simulator ticks;
timing arguments are measured in seconds.

Results are appended to `logs/baseline_results_v2.csv` with the seed, average
travel time, remaining vehicles, average number of queued vehicles, observed
completed trips, throughput (vehicles/hour), and phase switches. Observed
completed trips are counted from vehicle IDs disappearing between ticks;
vehicles waiting to enter are included in this tracking.

### Shared CityFlow environment

```python
from environment.cityflow_env import CityFlowEnv

env = CityFlowEnv("data/Manhattan/config.json", seed=42)
observations = env.reset()
done = False

while not done:
    # Replace this example policy with your PressLight agent.
    actions = {
        iid: observation["available_actions"][0]
        for iid, observation in observations.items()
    }
    observations, rewards, done, info = env.step(actions)
```

The environment uses actual green phase IDs from the roadnet (1..N for the
Manhattan scenario). Phase 0 is the configured clearance phase. Observations
include real phase state, pending phase, elapsed duration, legal actions,
local lane counts, stopped-vehicle counts, estimated lane capacities/densities,
and three upstream lane segments, starting with the segment nearest the stop
line. The road centerline length approximates storage capacity using a nominal
5 m vehicle and 2.5 m gap by default. Supply `vehicle_length` and `min_gap` if
different assumptions are appropriate for your scenario.

Rewards average over the executed simulation ticks. Choose
`reward_mode="pressure"` (published PressLight formula),
`reward_mode="movement_pressure"` (sum of absolute movement pressures), or
`reward_mode="queue_length"` (stopped vehicles on incoming lanes).

GreenWave estimates directional demand from scheduled flow generation and route
turns. It shares a cycle across intersections while allocating local phase
splits and estimating offsets from the dominant travel direction and
interconnecting road lengths. This is a heuristic arterial plan; routes with
implicit intermediate roads and multi-directional traffic make its estimates
less precise. The current MaxPressure baseline uses normalized lane-density
differences, consistent with the project's pressure computation.

### Logic tests

```bash
python -m unittest discover -s tests -v
```

These tests use a small synthetic roadnet and a simulated CityFlow interface,
so they can run without Docker or the Manhattan dataset. A full CityFlow
scenario is still required to evaluate real traffic performance.
