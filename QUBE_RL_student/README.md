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

## Student solution: SAC swing-up and balance under network delay

**Question.** Does a SAC policy trained with a random loop delay keep swinging up
and balancing the QUBE at delays where a SAC policy trained without delay, and the
energy swing-up + LQR baseline, fail?

One SAC policy does the whole task, from hanging down to balanced. The loop delay
(measurement to applied voltage) is modelled as a FIFO of commands in 2 ms steps,
the same for every controller. The report is `../report/main.tex`.

| File | Purpose |
|---|---|
| `rl/rig.py` | The simulated rig: the supplied `QubeEnv` plus the hardware helper's velocity estimate, the server's 15 V -> 10 V limit and the command delay |
| `rl/swingup_env.py` | The SAC training environment (observation, 20 ms decisions, reward, random delay per episode) |
| `rl/controllers.py` | Stdlib controllers shared by simulation and hardware: `SacController`, `BaselineController` (energy swing-up + supplied LQR) |
| `rl/sac.py`, `rl/export.py`, `rl/pure_policy.py` | SAC agent, actor export to JSON, stdlib actor inference |
| `rl/episode.py` | One evaluation episode and its metrics (success, time to upright, ...) |
| `train.py` | Train one SAC run |
| `launch_training.sh` | The six report runs: delay 0 and 0-40 ms, seeds 0-2 |
| `tune_baseline.py` | Retune the energy swing-up gains -> `results/baseline_tuning.csv` |
| `evaluate.py` | Frozen-controller delay sweep on fixed seeds |
| `make_figures.py` | Report figures, the data behind each, and the metrics table |
| `compare_hardware.py` | Replay a hardware log in simulation and estimate the real loop delay |
| `export_client.py` | Copy the stdlib controllers, policy and deployed actor next to the root `student_client.py` |

### Reproduce

Training needs `pip install -r requirements-train.txt`; everything else needs
`requirements.txt`. Commands run from this folder.

```bash
python -m pytest -q                       # the test suite
python tune_baseline.py                   # baseline gains -> results/baseline_tuning.csv
STEPS=300000 bash launch_training.sh      # six runs, about 1 h in parallel -> runs/<name>/
# copy runs/<name>/{config.json,eval_log.csv,train_log.csv} to results/training/<name>/

C="baseline"; for n in sac_nodelay_s0 sac_nodelay_s1 sac_nodelay_s2 sac_delay_s0 sac_delay_s1 sac_delay_s2; do
  C="$C $n=runs/$n/best_actor.json"; done
python evaluate.py --controllers $C --delays-ms 0 10 20 30 40 --seeds 2000-2029 --out results/selection
python evaluate.py --controllers $C --delays-ms 0 10 20 30 40 50 60 --seeds 100-129 --out results/sweep
python evaluate.py --controllers baseline --delays-ms 0 2 4 6 8 10 --seeds 100-129 --out results/baseline_fine
python make_figures.py --results results --out ../report
```

`evaluate.select_actor` applied to `results/selection/summary_per_seed.csv` picks the
deployed actor (`results/selection/chosen.txt`): `sac_delay_s0`. Copy its
`best_actor.json` to `models/sac_actor.json` and `best_checkpoint.pt` to
`models/sac_checkpoint.pt`, then run `python export_client.py`.

### Checkpoint and data

- `models/sac_actor.json`: the deployed actor (stdlib JSON, used by the client);
  `models/sac_checkpoint.pt`: its full torch checkpoint (actor, critics, temperature).
- `results/training/<run>/`: config, evaluation log and per-episode training log of every run;
  `results/training/pilots.md`: the reward pilots.
- `results/selection/`, `results/sweep/`, `results/baseline_fine/`: per-episode `metrics.csv`,
  `summary.csv` (per group), `summary_per_seed.csv`; the sweep also keeps one trajectory per
  controller and delay (`traj_<label>_<d>ms.csv`).
- `../report/figures/data/<figure>.csv`: the exact data behind each report figure.

### Hardware (instructor procedure only)

From the repository root, `python student_client.py` runs the deployed SAC policy for
the whole task; `python student_client.py --baseline` runs the energy swing-up + LQR.
The client needs only the Python standard library. It sends 0 V and stops if the arm
passes +-180 degrees. Every sample is logged to `student_run_<sac|baseline>_<timestamp>.csv`.
`python compare_hardware.py --csv <log> --model models/sac_actor.json` replays the run in
simulation and estimates the loop delay from the log.
