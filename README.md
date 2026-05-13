# Presslight-traffic-control
Spring26_EECS6892_RL_final_project


1. setting up CityFlow
## Environment Setup

This project uses Docker to manage the CityFlow simulation environment.

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed

### Steps

**1. Build the Docker image** (only needed once)

Navigate to the project root directory (where the Dockerfile is located), then run:
```powershell
docker build -t presslight-env .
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
