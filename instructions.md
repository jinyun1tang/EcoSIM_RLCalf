# EcoSIM RL Calibration Framework – Usage Instructions

## Overview
This repository provides a framework for calibrating scientific models (including non‑Python executables) using reinforcement learning (PPO).  The workflow is fully containerised with Docker, making it portable across Linux environments.

## Prerequisites
1. **Docker** (desktop or server) installed and running on your host machine.
2. **Git** (optional, for cloning the repository).
3. Basic familiarity with JSON and NetCDF files.

## Quick Start
```bash
# 1. Clone the repository (if you haven't already)
git clone https://github.com/your‑org/EcoSIM_RLCalf.git
cd EcoSIM_RLCalf

# 2. Build the Docker image
docker build -t ecosim-rlcalf .
```
The Dockerfile uses Ubuntu 22.04, installs Python 3, `pip`, and the Python dependencies listed in `requirements.txt` (stable‑baselines3, netcdf4, numpy, pandas, gymnasium, torch, …).

## Configuring the Calibration
Edit `config/parameters.json` to specify:
- **`model_executable_path`** – path to the model binary *inside* the container (e.g. `./dummy_model` for the provided dummy model, or your own executable).  The path must be relative to the container working directory `/app`.
- **Calibration parameters** – a list of dictionaries with:
  ```json
  {
    "name": "par1",
    "initial": 0.0,
    "min": -1.0,
    "max": 1.0,
    "type": "continuous"
  }
  ```
  The framework will clamp values to `[min, max]` when writing the ASCII transfer file.
- **Evaluation criteria** – each criterion provides a short Python snippet that defines a function `evaluate(vars)` and returns a numeric score.  `vars` is a dict of NetCDF variables (e.g. `vars["temp"]`).

## Running the Calibration
```bash
# From the repository root
docker run --rm -v $(pwd):/app ecosim-rlcalf
```
What happens inside the container:
1. `calibrate.py` reads `config/parameters.json`.
2. It writes `params.txt` (ASCII format `par1,0.0,par2,10.0, …`).
3. The model executable is invoked; it must read `params.txt` and produce `output.nc`.
4. The script loads `output.nc`, runs the user‑provided criteria, and computes a reward.
5. A custom Gym environment (`CalibrationEnv`) wraps this loop.
6. A PPO agent (`stable‑baselines3`) is trained (`total_timesteps=5000` by default).
7. After training finishes, the script prints:
   * `PPO training completed.`
   * `Best reward achieved: <value>`
   * `Best parameter set:` followed by a JSON‑like dict of the best parameters.

### Example Output
```
PPO training completed.
Best reward achieved: 5890.12
Best parameter set:
{'par1': 0.42, 'par2': 12.7}
```
You can capture these values from the container logs or redirect them to a file for further analysis.

## Using Your Own Model
1. Replace the placeholder `dummy_model` with your compiled binary (e.g. Fortran, C++, etc.).
2. Ensure the binary is executable (`chmod +x my_model`) and update `model_executable_path` accordingly.
3. The binary must read `params.txt` from the current working directory and write a NetCDF file named `output.nc`.

## Customising the RL Training
- **Hyper‑parameters** – modify the `PPO` constructor in `calibrate.py` (e.g. `learning_rate`, `n_steps`, `batch_size`).
- **Number of timesteps** – change `model.learn(total_timesteps=5000)` to suit your problem size.
- **Reward aggregation** – currently a simple sum of criterion scores; replace the logic in `step()` if you need Pareto‑based or weighted‑sum aggregation.

## Debugging Tips
- Verify that `params.txt` is correctly written by inspecting the container file system (`docker run -it --rm -v $(pwd):/app ecosim-rlcalf /bin/bash`).
- Confirm that `output.nc` contains the expected variables (use `ncdump -h output.nc`).
- If the PPO training fails, check the container logs for stack traces; common issues are mismatched action/observation spaces or NaNs in rewards.

## Cleaning Up
```bash
# Remove the Docker image when you are done
docker rmi ecosim-rlcalf
```

---
**Enjoy calibrating your models!**