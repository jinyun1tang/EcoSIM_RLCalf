# EcoSIM RL Calibration Framework

This repository provides a calibration framework for scientific models using reinforcement learning (RL). The framework is containerized with Docker and is language‑agnostic: the model to be calibrated can be any executable (e.g., a compiled Fortran or C++ binary).

## Overview

- **RL algorithm**: Proximal Policy Optimization (PPO) from `stable‑baselines3`.
- **Multi‑objective reward**: Pareto‑based aggregation of multiple evaluation criteria.
- **Parameter specification**: JSON file (`config/parameters.json`) defines calibration parameters, their bounds, and the path to the model executable.
- **Data exchange**:
  - Parameters are transferred to the model via an ASCII file (`params.txt`) with the format `par1_name,par1_val,par2_name,par2_val,…`.
  - The model writes its output to a NetCDF file, which the framework reads to evaluate criteria.
- **Docker**: Uses `ubuntu:22.04` as the base image, installs Python 3, and runs the calibration script.

## Quickstart

1. **Build the Docker image**
   ```bash
   docker build -t ecosim-rlcalf .
   ```

2. **Prepare the configuration**
   - Edit `config/parameters.json` to set the path to your model executable and to list the parameters you want to calibrate.
   - Each parameter entry contains:
     ```json
     {
       "name": "parameter_name",
       "initial": 0.0,
       "min": -1.0,
       "max": 1.0,
       "type": "continuous"
     }
     ```
   - Example (see the template file for the full structure).

3. **Run the calibration**
   ```bash
   docker run --rm -v $(pwd):/app ecosim-rlcalf
   ```
   The container will:
   - Read the JSON spec.
   - Write `params.txt`.
   - Execute the model binary with the parameter file.
   - Load the generated NetCDF output.
   - Evaluate each criterion using the Python snippets you provide.
   - Compute a Pareto‑based reward and train the PPO agent.

4. **Inspect results**
   - The calibration script logs training progress and final parameter values.
   - NetCDF output files are saved in the `output/` directory.

## Directory Structure

```
.
├── Dockerfile               # Docker image definition
├── requirements.txt         # Python dependencies
├── calibrate.py            # Main calibration script (skeleton)
├── README.md               # This document
└── config
    └── parameters.json     # Parameter and model configuration
```

## Extending the Framework

- **Evaluation criteria**: Add Python snippets in `config/parameters.json` under the `criteria` key. Each snippet receives a dictionary of NetCDF variables and must return a numeric score.
- **Custom RL algorithms**: Modify `calibrate.py` to import a different algorithm from `stable‑baselines3` or another library.
- **Alternative reward aggregation**: Replace the Pareto aggregation with a weighted sum or custom function.

## License

This project is released under the MIT License. See the `LICENSE` file for details.
