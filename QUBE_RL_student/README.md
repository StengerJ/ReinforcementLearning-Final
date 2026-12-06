# QUBE-Servo 3 reinforcement-learning project

This folder contains a simulation environment for the QUBE-Servo 3 balance
task. It supplies the plant, sampled measurements, actuator saturation, reward,
episode limits, and data recording. It does not contain an RL algorithm or a
trained policy.

The simulator is a classroom model. It is not a hardware driver or an
identified digital twin of a particular laboratory unit.

## Environment interface

The observation is

```text
[theta, theta_dot_hat, alpha, alpha_dot_hat]
```

Angles are in radians and angular velocities are in radians per second.
`alpha = 0` represents the upright pendulum.

The action is one normalized scalar in `[-1, 1]`. The environment maps it to
motor voltage using

```text
voltage = 15 * action
```

The controller period is 0.002 simulated seconds.

## Installation

Create and activate a Python virtual environment, then install either the core
requirements or the optional Gymnasium adapter.

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\python.exe -m pip install -r requirements.txt

# Linux or macOS
.venv/bin/python -m pip install -r requirements.txt
```

For Gymnasium support:

```bash
python -m pip install -r requirements-optional.txt
```

## Verify the installation

```bash
python test_sim.py
```

## Supplied baselines

Run a zero-voltage rollout:

```bash
python run_sim.py --policy zero --seed 1
```

Run the reference LQR baseline:

```bash
python run_sim.py --policy lqr --seed 1
```

Each run creates a unique directory under `simulated_runs` containing:

- `configuration.json`
- `trajectory.csv`
- `summary.json`

These files contain simulated data, not hardware measurements.

## Student implementation

Implement the learned policy in `student_policy.py` and place the training
algorithm in a separate file of your own design. Then evaluate a saved policy
with

```bash
python run_sim.py --policy student --seed 1
```

Your work should include:

- actor and critic networks
- replay memory
- exploration during training
- critic and actor updates
- target-network updates
- model saving and loading
- deterministic evaluation on multiple seeds
- plots and quantitative comparisons with the supplied baselines

The instructor's lecture slides describe the equations and expected analysis.
This package intentionally does not provide the corresponding implementation.

## Important rules

1. Do not use `info['state_true']` as input to the policy. It is available only
   for simulator diagnostics and has no hardware equivalent.
2. Keep the observation order, physical units, and action scaling unchanged.
3. Distinguish physical termination from time-limit truncation when building a
   temporal-difference target.
4. Remove exploration noise during final evaluation.
5. Do not connect this package directly to laboratory hardware. Hardware tests
   use an instructor-controlled integration and safety procedure.

## Balance-task boundary

Episodes begin close to the upright equilibrium. The project first addresses
balance after capture. Swing-up is a separate control problem and is not
implemented in this student package.

## Student solution (DDPG and SAC)

Two learned balance controllers, chosen with a flag: `--algo ddpg` or `--algo sac`.

| File | Purpose |
|---|---|
| `rl/` | Agents (`ddpg.py`, `sac.py`), replay buffer, catch-box training resets, actor export, stdlib policy, swing-up/balance mode logic |
| `train.py` | Train one agent: `python train.py --algo sac --seed 0 --steps 300000 --action-repeat 10 --out runs/sac_s0` |
| `launch_training.sh` | The 9 main runs in the report (DDPG, SAC, SAC with theta weight 0.5; seeds 0-2) |
| `launch_wide.sh` | Design revision 2: the 6 wide catch-box runs |
| `evaluate.py` | Deterministic fixed-seed evaluation against zero / random / LQR (`--seeds 100-129`, `--clip10`, `--catch 30`) |
| `swingup_sim.py` | Simulation-only end-to-end run: energy swing-up, hand-over, learned balance |
| `compare_hardware.py` | Overlay a hardware CSV from `student_client.py` on a simulated replay |
| `make_figures.py` | Report figures (`../report/figures`) and `../report/tables/metrics.tex`, from committed `results/` |
| `results/` | Evaluation metrics per condition, selection data, and `results/training/` (eval logs and configs of every run) |
| `models/` | The deployed actors: DDPG seed 1 and SAC seed 1 |
| `export_client.py` | Copy the stdlib policy, mode logic and actor JSON next to the root `student_client.py` |

Training needs `pip install -r requirements-train.txt`. The deployed policy
(`student_policy.py`, `rl/pure_policy.py`) uses only the Python standard
library: the actor is exported to `models/<algo>_actor.json` and evaluated with
plain `math`. Run the tests with `python -m pytest tests`.

Hardware (instructor procedure only): from the repository root,
`python student_client.py --algo sac` swings the pendulum up with the energy
controller, hands over to the learned policy within 20 degrees of upright, and
sends 0 V if it falls past 45 degrees (`--reswing` swings up again instead).
Every sample is logged to `student_run_<algo>_<timestamp>.csv`.
