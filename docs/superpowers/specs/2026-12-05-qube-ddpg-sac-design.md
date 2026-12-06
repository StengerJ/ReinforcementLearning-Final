# QUBE-Servo 3 Balance Controller: DDPG and SAC — Design

Date: 2026-12-05
Source assignment: `Lecture_10_QUBE_Final_Project.pdf` (COSC 527 final project)

## Intent

Complete the COSC 527 final project. Use the supplied QUBE simulator to train
learned controllers that keep the rotary inverted pendulum upright, after the
instructor has caught it near the top. Two algorithms are built side by side:
**DDPG**, which is the algorithm the lecture slides describe, and **SAC**,
which is the user's choice. A command-line flag `--algo ddpg|sac` chooses
which one trains, evaluates, or drives the hardware client. The hand-in is the
full project (every milestone on slide 28) plus a **5-page report in LaTeX**.

## Goals

1. A training script separate from the plant (slide 10). It includes:
   actor and critic networks, replay memory, exploration, critic TD-target
   update, actor update, soft target-network updates, checkpoint saving, and
   a deterministic evaluation mode. This is built for both DDPG and SAC.
2. `student_policy.py` implements `Policy` for either algorithm, so the
   supplied `run_sim.py --policy student` works unchanged.
3. Baseline evaluation (slide 23): zero voltage, uniform random action, and
   the supplied LQR. All baselines and both learned policies run on the
   **same fixed seed set** and the same duration.
4. The metrics from slide 22 for every controller: success rate, survival
   time, RMS α, RMS θ, RMS voltage, and max |α|, |θ|, |V|. Each is reported
   as mean ± std across seeds. Representative trajectory plots go with them.
5. At least one reward revision or ablation (slide 15), with trajectory-level
   evidence. It is listed under "Design revision" below.
6. A hardware-ready client for the instructor-controlled hardware session.
   `student_client.py --algo ddpg|sac` runs the exported actor in **pure
   Python with only the standard library**, as the README requires. It keeps
   the existing connection, receive loop, and exception handling, and it logs
   a CSV like `carter_example.py` does.
7. A sim-vs-hardware comparison script. Given a hardware CSV, it replays the
   same policy in simulation from a matching initial condition and plots the
   two together (slide 27, step 6).
8. The 5-page LaTeX report covers: problem and MDP, algorithms (DDPG and
   SAC equations), implementation, experiments (training curves, fixed-seed
   evaluation table, trajectories), reward analysis or ablation, sim-to-hardware
   transfer, and conclusion.

## Non-goals

- *Learning* swing-up. The user decided that the hardware client must swing the pendulum up.
  The swing-up is the supplied energy-based controller from `carter_example.py`, and it is
  credited as such. The learned policy is presented only as the balance (catch)
  controller (slide 11).
- Changing the plant equations, the observation definition, or the action
  scaling (slide 7, README rule 2).
- Training on hardware (slide 26).
- Tuning to beat LQR. LQR is a benchmark, not a target (slide 23).

## Anti-goals

- Feeding `info['state_true']` to any policy. It may appear only in
  diagnostic plots, and those plots are labelled "simulator-only".
- Using `terminated or truncated` as the bootstrap mask. The mask is
  `terminated` only (slide 12).
- Reporting noisy training episodes as final performance (slide 21).
- A hardware client that needs numpy or torch, or that changes
  `qube_connection.py`.

## Constraints and findings

- Python 3.14.3 on Windows with an RTX 5070. numpy 2.4, matplotlib and
  pandas are installed. Torch is not installed yet. A
  `torch-2.11.0+cu128-cp314` wheel is available and has been downloaded.
- Ts = 2 ms, and a 10 s episode is 5,000 steps. γ = 0.99 would only look
  about 0.2 s ahead, so the plan uses **γ = 0.999** (about a 2 s horizon).
  The per-step reward `-Ts·c` is around 1e-4, while the failure penalty is
  −10, so termination dominates the return.
- The simulator is pure-Python numpy RK4. Each step solves a 2×2 system four
  times, which costs about 0.1–0.2 ms. Environment stepping, not the GPU,
  sets the pace. A budget of roughly 300k–1M environment steps per algorithm
  is realistic on this machine.
- The hardware voltage limit is ±15 V before upright is seen and ±10 V
  afterwards. The simulator allows ±15 V. Note that `Config(voltage_limit=10)`
  would *rescale* the action to 10·a, which breaks the fixed 15·a mapping, so it is **not** used.
  Instead a training/eval wrapper keeps `voltage_limit=15` and clips the
  normalized action to ±2/3, which equals ±10 V. That mirrors exactly what
  the server does (builder call).
- Hardware velocities come from the helper's filter (rate 100) with
  different initialization from the simulator. This is a known gap and gets
  discussed in the report.
- No LaTeX distribution is installed. The report ships as `.tex` + `.bib` +
  figures. It is compiled on Overleaf, or locally after installing MiKTeX.
- No hardware data exists yet. The report's hardware section is written as a
  procedure plus results placeholders. The comparison script is ready to run
  once a hardware CSV exists.

## Approaches considered

| | Approach | Trade-off | Decision |
|-|-|-|-|
| A | PyTorch training. The actor is exported to JSON and run in pure Python on hardware. | Needs a torch install. Fast and reliable, with GPU optional. | **Chosen by user** |
| B | Pure numpy, with hand-written backprop and Adam | No install, but about 3× the code, slow, and gradient bugs are easy to miss | Rejected |
| C | stable-baselines3 | Fastest, but breaks the "students build the learner" rule (slide 10) | Rejected |

## Design

### File layout (all under `QUBE_RL_student/`)

```text
rl/
  common.py        MLP builder, ReplayBuffer (numpy ring buffer), soft_update,
                   observation normalization constants, seeding, device pick
  ddpg.py          DDPGAgent: deterministic tanh actor (4→1), critic (5→1),
                   target actor + target critic, Gaussian exploration noise
  sac.py           SACAgent: squashed-Gaussian actor, twin critics + twin
                   targets, automatic entropy temperature α_ent
  export.py        torch actor → JSON (weights, normalization, algo, activations)
  pure_policy.py   stdlib-only MLP forward pass from the JSON file; shared by
                   student_policy.py (optional) and the hardware client
train.py           --algo ddpg|sac --seed N --steps N --out runs/... ; logs
                   training CSV, periodic deterministic eval, saves checkpoints
                   and best/final actor JSON
evaluate.py        --algo ddpg|sac|lqr|zero|random --seeds 100..129
                   [--voltage-limit 10]; writes metrics JSON/CSV + trajectories
make_figures.py    training curves, metric table (LaTeX), trajectory plots,
                   ablation plots → report/figures/
compare_hardware.py  hardware CSV vs simulated replay
student_policy.py  Policy(algo=None) → reads QUBE_ALGO env var, default 'sac';
                   loads models/<algo>_actor.json; deterministic act()
models/            committed final exported actors: ddpg_actor.json, sac_actor.json
report/            main.tex, refs.bib, figures/
```

The hardware client sits at the repo root, next to `qube_connection.py`.
`student_client.py` gains `--algo` and a copy of the actor JSON files and
`pure_policy.py`, so the laptop folder needs only stdlib files.

### Observation normalization (identical in training, sim policy and hardware)

`s_norm = obs / scale`, with the fixed `scale = [1.0, 10.0, 0.3, 10.0]` for
[θ, θ̇, α, α̇]. These are not running statistics, so the identical values are
written into the JSON. Action output is in [-1, 1]. Voltage is 15·a, and the hardware client
then clips to the server's `voltage_limit`.

### DDPG (matches slides 17–21)

- Actor: 4→64→64→1, ReLU, tanh output. Critic: 5→256→256→1. The actor is
  kept small so pure-Python inference fits the 2 ms hardware loop (about 4.5k MACs).
  The critic is never deployed, so it can be large.
- Target: `Y = r + γ(1−d)Q⁻(s', μ⁻(s'))`, with critic MSE loss, and actor
  loss `−mean Q(s, μ(s))`.
- Exploration: `clip(μ(s)+ε, −1, 1)` with Gaussian ε, σ = 0.1. Uniform
  random actions for the first 10k steps.
- Soft target updates with τ = 0.005. Adam, lr 3e-4 / 3e-4, batch 256, buffer 1M.

### SAC

- Actor outputs the mean and log-std. The action is `tanh(u)`, with the
  tanh log-probability correction. Deterministic evaluation uses `tanh(mean)`.
- Actor 4→64→64→2 (mean, log-std clamped to [−20, 2]). Twin critics 5→256→256→1.
- Twin critics, with the target
  `Y = r + γ(1−d)(min Q⁻ᵢ(s',a') − α_ent log π(a'|s'))`.
- Automatic temperature with target entropy −1 (= −dim A). Same τ, lr, batch,
  and buffer as DDPG.

### Training loop (shared)

- Training variation (slide 25: "additional training variation"). The initial-state mix is:
  - 40%: the supplied reset distribution.
  - 60%: **swing-up hand-over snapshots.** `rl/handover.py` runs the supplied
    energy swing-up (Carter's constants) inside `QubeEnv`, using a config with
    `pendulum_limit_deg=180`, so the simulated sensors and velocity filter
    are realistic. It starts from hanging states with random small
    perturbations. It records a snapshot at the moment |α̂| first drops below
    the catch angle (30°). Each snapshot holds the true state, the
    estimator memory and the observation. The bank holds about 2,000
    snapshots and is saved to `.npz`. During training a snapshot restores into a standard-config
    env, which sets `x`, the estimator memory and the observation; time starts at 0.
    This is training-time initial-condition injection only. The plant and
    reward code are untouched.
  - Half of all episodes run under the ±10 V clip wrapper, because hardware is
    limited to 10 V after upright.
  - **The main evaluation uses the supplied reset distribution.** A second
    evaluation uses 30 held-out hand-over snapshots, because that is the
    situation the hardware client actually faces.
- Hyperparameters are fixed and identical for both algorithms unless a
  difference is required. γ = 0.999. One gradient update per environment
  step, starting once the buffer holds 10k transitions.
- The bootstrap mask is `terminated` only. On truncation the episode resets
  but `d=0` is stored.
- Every 25k steps there is a deterministic evaluation on 5 held-out seeds.
  The best checkpoint by mean eval return is kept, and so is the final one.
- Training seeds 0, 1, 2 for each algorithm give variability across seeds.
  The report figures use the best of those runs, and the curves show all three.
- Each run directory stores the config, seed, hyperparameters, git SHA,
  training CSV, and checkpoints (slide 28: "keep configurations, seeds,
  checkpoints").

### Evaluation

- Fixed evaluation seeds 100–129 (30 episodes), 10 s duration, the
  supplied `config.json`. This applies to all five controllers.
- A second pass runs with the ±10 V clip wrapper for both learned policies and LQR.
- "Success" means completing the 10 s horizon without termination (slide 22).
  Checkpoint selection uses the mean deterministic eval return, with success
  rate as the tie-breaker.
- The random baseline uses uniform actions in [-1, 1] with a fixed RNG seed.
- Trajectory plots show α, θ and voltage for one representative seed for
  each controller.

### Design revision / ablation (slide 15)

Primary plan: one reward ablation using SAC, the better candidate given the
time budget. Training uses a wrapper that recomputes the reward from
the observation. Evaluation always reports the physical metrics, not the
modified reward. The variant is **increased θ weight (0.05 → 0.5)**, to test
whether the supplied reward lets the arm drift. There's a fallback if
training is already well behaved: a γ ablation (0.99 vs 0.999), which
keeps the reward fixed and explains the effect of the horizon.

### Hardware client (swing-up + learned balance)

- `student_client.py --algo ddpg|sac [--authority 1.0] [--catch-deg 30]
  [--reswing]` loads the JSON actor with `pure_policy.py`.
- Policy input: the helper's `state['theta']`, `state['theta_dot']`,
  `state['alpha']`, `state['alpha_dot']` in training order. The helper's
  velocity filter is warm-started on the unwrapped pendulum angle, so it does
  not spike at hand-over.
- Modes:
  - **SWING:** Carter's energy law with its constants, clipped to the server's
    `voltage_limit`.
  - **BALANCE:** entered when |α| ≤ catch angle (30°). Voltage is
    `clip(authority·15·a, ±voltage_limit)`. Authority < 1 is for the first short
    tests (slide 27, step 5).
  - **FALLEN:** entered from BALANCE when |α| > 45°, matching the simulator's
    termination. The client sends 0 V, because the policy was never trained out
    there. With `--reswing` it returns to SWING instead. That is off by
    default for safety.
- The pure-Python inference time is measured at start-up and printed.
- `swingup_sim.py --algo ...` runs the same mode logic fully in simulation,
  starting from hanging. This gives the report an end-to-end demonstration and
  checks the client logic before hardware.
- It logs a CSV of time, the four states, the action, the voltage sent and
  the applied voltage. The 64×64 actor forward pass is timed during the build
  and must take under 0.5 ms in pure Python.

## Left to the builder

- Exact learning rates, the noise σ and the warm-up length. Start from the
  values above and adjust only with recorded evidence.
- Plot styling, and the report's section prose.

## Open items

- Inference speed: the forward pass is timed under CPython. If it takes over 0.5 ms,
  the fallback is a 32×32 actor, retrained for both algorithms (builder call).
  The laptop runs Python 3.11, so `pure_policy.py` uses only 3.8+ syntax.
