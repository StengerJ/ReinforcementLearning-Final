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
