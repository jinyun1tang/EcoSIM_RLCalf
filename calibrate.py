# calibrate.py - Skeleton for RL-based model calibration

"""Calibration script

This script performs the following steps:
1. Load the configuration JSON (config/parameters.json).
2. Write an ASCII parameter file (params.txt) in the format:
   ``par1_name,par1_val,par2_name,par2_val,...``
3. Execute the model executable (path provided in the config) via ``subprocess``.
   The model is expected to read ``params.txt`` and write a NetCDF output file
   (default ``output.nc``) in the current working directory.
4. Load the NetCDF file using ``netCDF4`` and expose its variables as a dict.
5. Evaluate each user‑provided criterion (Python snippet) against the variables.
   Each snippet defines a function ``evaluate(vars)`` that returns a numeric score.
6. Aggregate the per‑criterion scores using a Pareto‑based approach (placeholder).
7. Set up a simple OpenAI Gym‑style environment to interact with the RL agent.
   (Implementation left as an exercise for the user.)
8. Train a PPO agent from ``stable‑baselines3``.

The script is intentionally minimal – it provides the data‑flow skeleton and
places hooks where the user can fill in environment details, reward aggregation,
and model execution specifics.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

# Third‑party imports (installed via requirements.txt)
import netCDF4
import numpy as np
from stable_baselines3 import PPO
import gymnasium as gym

CONFIG_PATH = Path(__file__).parent / "config" / "parameters.json"
PARAMS_TXT = Path(__file__).parent / "params.txt"
OUTPUT_NC = Path(__file__).parent / "output.nc"

def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def write_params_file(parameters):
    # Build ``name,value`` pairs list
    parts = []
    for p in parameters:
        name = p["name"]
        value = p.get("initial", 0.0)
        # Enforce bounds if present
        if "min" in p:
            value = max(value, p["min"])  # clamp lower bound
        if "max" in p:
            value = min(value, p["max"])  # clamp upper bound
        parts.append(f"{name},{value}")
    # Join with commas and ensure trailing comma as per spec
    content = ",".join(parts) + ","
    PARAMS_TXT.write_text(content, encoding="utf-8")
    print(f"Wrote parameter file to {PARAMS_TXT}")

def run_model(executable_path: str):
    # The model executable is expected to read ``params.txt`` from the working dir
    # and produce ``output.nc``. Adjust the command as needed for your model.
    try:
        result = subprocess.run(
            [executable_path],
            check=True,
            capture_output=True,
            text=True,
        )
        print("Model stdout:\n", result.stdout)
        print("Model stderr:\n", result.stderr)
    except FileNotFoundError:
        print(f"Error: Model executable not found at {executable_path}")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"Model execution failed (return code {e.returncode}):\n{e.stderr}")
        sys.exit(1)

def load_netcdf_vars(nc_path: Path):
    ds = netCDF4.Dataset(str(nc_path), mode="r")
    # Convert variables to numpy arrays for easy handling
    vars_dict = {var: ds.variables[var][:] for var in ds.variables}
    ds.close()
    return vars_dict

def evaluate_criteria(criteria, vars_dict):
    scores = {}
    for crit in criteria:
        name = crit["name"]
        snippet = crit["snippet"]
        # Prepare a namespace for exec; it will define ``evaluate``
        local_ns = {}
        try:
            exec(snippet, {}, local_ns)
            if "evaluate" not in local_ns:
                raise RuntimeError("Snippet does not define 'evaluate' function")
            score = local_ns["evaluate"](vars_dict)
            scores[name] = float(score)
        except Exception as e:
            print(f"Error evaluating criterion '{name}': {e}")
            scores[name] = np.nan
    return scores

def main():
    config = load_config()
    model_path = config.get("model_executable_path")
    if not model_path:
        print("`model_executable_path` not set in parameters.json")
        sys.exit(1)
    # Step 1: write the ASCII params file
    write_params_file(config.get("parameters", []))
    # Step 2: run the model executable
    run_model(model_path)
    # Step 3: load NetCDF results
    if not OUTPUT_NC.is_file():
        print(f"Expected NetCDF output not found at {OUTPUT_NC}")
        sys.exit(1)
    vars_dict = load_netcdf_vars(OUTPUT_NC)
    # Step 4: evaluate criteria
    crit_scores = evaluate_criteria(config.get("criteria", []), vars_dict)
    print("Criterion scores:")
    for name, score in crit_scores.items():
        print(f"  {name}: {score}")
    # Step 5: reward aggregation (Pareto placeholder)
    #   In a real implementation you would compute a Pareto front, hypervolume, etc.
    #   For now we simply print the scores.
    # Step 6: RL training placeholder
    #   The user should define a Gym environment that uses the above scores as rewards.
    #   Example (pseudo‑code):
    #   class CalibrationEnv(gym.Env):
    #       ...
    #   env = CalibrationEnv()
    #   model = PPO("MlpPolicy", env, verbose=1)
    #   model.learn(total_timesteps=10000)
    # Step 6: RL training
# Define a custom Gym environment for calibration
class CalibrationEnv(gym.Env):
    """Gym environment that wraps the calibration process."""
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.config = load_config()
        self.parameters = self.config["parameters"]
        # Action space: continuous parameters within bounds
        low = np.array([p.get("min", -np.inf) for p in self.parameters], dtype=np.float32)
        high = np.array([p.get("max", np.inf) for p in self.parameters], dtype=np.float32)
        self.action_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)
        # Observation space: criterion scores
        self.obs_len = len(self.config.get("criteria", []))
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_len,), dtype=np.float32)
        self.model_path = self.config["model_executable_path"]
        self.current_step = 0
        self.max_steps = 20  # steps per episode
        self.last_scores = np.zeros(self.obs_len, dtype=np.float32)
        self.best_reward = -np.inf
        self.best_params = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.last_scores = np.zeros(self.obs_len, dtype=np.float32)
        self.best_reward = -np.inf
        self.best_params = None
        return self.last_scores, {}

    def step(self, action):
        # Write parameters based on action vector
        param_parts = []
        for p, val in zip(self.parameters, action):
            param_parts.append(f"{p['name']},{float(val)}")
        content = ",".join(param_parts) + ","
        Path("params.txt").write_text(content, encoding="utf-8")
        # Run the model executable
        try:
            subprocess.run([self.model_path], check=True, capture_output=True, text=True)
        except Exception as e:
            reward = -1e6
            done = True
            self.last_scores = np.full(self.obs_len, np.nan, dtype=np.float32)
            return self.last_scores, reward, done, False, {}
        # Load NetCDF output
        if not Path("output.nc").is_file():
            reward = -1e6
            done = True
            self.last_scores = np.full(self.obs_len, np.nan, dtype=np.float32)
            return self.last_scores, reward, done, False, {}
        vars_dict = load_netcdf_vars(Path("output.nc"))
        # Evaluate criteria
        scores = evaluate_criteria(self.config.get("criteria", []), vars_dict)
        score_vals = np.array([scores[crit["name"]] for crit in self.config.get("criteria", [])], dtype=np.float32)
        self.last_scores = score_vals
        # Simple reward aggregation (sum of scores)
        reward = float(np.sum(score_vals))
        # Track best performing parameters
        if reward > self.best_reward:
            self.best_reward = reward
            self.best_params = {p['name']: float(val) for p, val in zip(self.parameters, action)}
        self.current_step += 1
        done = self.current_step >= self.max_steps
        return self.last_scores, reward, done, False, {}

# Train PPO agent
env = CalibrationEnv()
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=5000)
print("PPO training completed.")
print(f"Best reward achieved: {env.best_reward}")
print("Best parameter set:")
print(env.best_params)

if __name__ == "__main__":
    main()
