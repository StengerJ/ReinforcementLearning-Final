# QUBE-Servo 3: SAC Swing-Up and Balance Under Network Delay — Design

Date: 2026-12-06
Source assignment: `COSC527_Final_Project.pdf` (replaces `Lecture_10_QUBE_Final_Project.pdf`)
Supersedes: `2026-12-05-qube-ddpg-sac-design.md` (DDPG + SAC, balance only)

## Intent

The updated brief asks for one clear question about continuous-control RL on the
QUBE. It also asks for a controller that swings the pendulum up from near hanging
down and then balances it upright. The controller is compared with a swing-up
baseline under a realistic operating condition. SAC is the only algorithm.

The user chose:
- **SAC learns the whole task.** One policy, from hanging down to balanced. It does
  not use the energy controller and does not hand over.
- **Network delay is the realistic condition.** The laptop runs the controller and
  talks to the lab computer over campus Wi-Fi. A measurement travels to the laptop
  and the command travels back, so every command is applied late.
- **Two SAC variants.** One is trained with random delay and one without. Both are
  tested against the baseline across a range of delays.

**Research question:** *Does a SAC policy trained with randomized loop delay keep
swinging up and balancing the QUBE at delays where a SAC policy trained without delay
and the energy swing-up + LQR baseline fail?*

Simulation is the main study. A simulation-only project can earn 100/100. A
supervised hardware trial is optional extra evidence (see Hardware).

## Goals

1. **A swing-up training environment** built on the supplied simulator. Episodes
   start near hanging down. They use the supplied physics, encoder quantization,
   the hardware helper's velocity estimate and the server's 15 V → 10 V voltage limit.
2. **A delay model** shared by training, evaluation, the baseline and the simulated
   replay of hardware.
3. **SAC trained in two variants**, 3 seeds each:
   - `sac_nodelay`: delay always 0.
   - `sac_delay`: a random delay each episode, uniform over 0–40 ms in 2 ms steps.
   Both variants use the same observation, including the action history (see
   Observation), so the only difference is the delay during training.
4. **The baseline**: an energy swing-up handing over to the supplied LQR (see
   Baseline). It runs through the same delayed loop and the same voltage limit.
5. **A frozen-policy evaluation over a delay sweep**: delays of 0, 10, 20, 30 and
   40 ms (the training range) and 50 and 60 ms (beyond it). Fixed start seeds and
   all three controllers. Each SAC variant is evaluated for all 3 seeds.
6. **Metrics**: success rate and time to upright are the two headline metrics. RMS α
   while balanced, RMS voltage and max |θ| support them.
7. **Required plots**:
   - pendulum angle and applied voltage against time, for each controller at
     several delays;
   - success rate and time to upright against delay;
   - training return against steps for both variants and all seeds.
   Each plot also saves the CSV behind it.
8. **One main result or failure case and one limitation**, explained in the report.
   One candidate limitation is that the real delay was not measured.
9. **Deliverables**: a short PDF report (LaTeX source, compiled on Overleaf), the
   code and configuration, the trained checkpoint (the deployed actor JSON and the
   torch checkpoint), the saved evidence, and reproduction instructions in the
   README.
10. **A hardware client** that runs the deployed SAC policy for the full task in
    pure-stdlib Python. Its CSV log can be replayed in simulation for comparison.

## Non-goals

- DDPG. It is removed from the code, models, results, tests, README and report.
  Git history keeps it.
- The earlier balance-only study, its results and its catch-box and hand-over
  machinery. All of it is removed as superseded (git history keeps it). The
  supplied energy swing-up code stays as the baseline.
- Changing the supplied plant equations, the sensor model or `qube_connection.py`.
- Training on hardware.
- Tuning to beat the baseline at zero delay. LQR is a benchmark, not a target.
- Network jitter, packet loss and reordering. They are out of scope for training
  and named in the report as a limitation. A single jitter test row is optional
  (builder's call).

## Anti-goals

- Feeding `info['state_true']` or the delay value to the policy. The policy sees
  only what the hardware client would have.
- Giving the baseline and SAC different delays, voltage limits or start states.
  The comparison has to be fair.
- Reporting training-time (stochastic) episodes as results. Only the frozen,
  deterministic policy on fixed seeds counts.
- A hardware client that needs numpy or torch.

## Constraints and findings

- **The supplied `QubeEnv` already works for swing-up.** With `task='balance'` and
  `pendulum_limit_deg = 180` (`Config` rejects larger values), the pendulum-angle
  termination can never trigger. The
  old `rl/handover.py` used the same trick. Episodes start from
  `reset(options={'state': ...})`. The arm limit (±π) and the speed guard still
  terminate an episode. α = 0 is upright and α = ±π is hanging down.
- **The supplied reward** is a quadratic cost on wrapped α. It is designed for
  balancing and gives a weak signal near the bottom. Training uses its own reward
  (below), computed in a wrapper. The supplied plant is unchanged.
- **The loop rate**: Ts = 2 ms. The previous SAC used action repeat 10 (a 20 ms
  control period) and trained 300k steps in about 10 minutes on this machine
  (`results/training/sac_s1/eval_log.csv`). Swing-up will need more steps.
  Budget up to about 1M per run. That is 6 runs, about 1–2 hours each, run in
  parallel, at most about half a day.
- **The voltage limit**: the server allows ±15 V until the pendulum first comes
  near upright, then ±10 V for the rest of the run (`qube_connection.py` reports
  `voltage_limit` from the server's UPRIGHT flag; README.txt). A latched clip
  wrapper copies this: `voltage_limit` stays 15, and once |α| first falls within
  45° of upright, the action is clipped to ±2/3 (10 V). Every controller uses it,
  in training and in evaluation. *(Builder check: the first draft wrongly said a
  flat 10 V.)*
- **The velocity estimate**: the supplied simulator differentiates the *wrapped*
  α from zero memory. During swing-up that gives 280–570 rad/s spikes at each
  ±π crossing and at reset. The hardware helper differentiates the *continuous*
  raw pendulum angle and warm-starts its filter, so it has no spikes. Call: the
  SAC observation wrapper computes θ̇ and α̇ the way the helper does (the same
  rate-100 filter on the unwrapped angle, warm-started), from the simulator's
  quantized angles. This keeps sim and hardware identical for the policy and does
  not touch the plant or the encoder model. The baseline keeps its own filter,
  exactly as `carter_example.py` runs it on hardware.
- **The hardware log** already records `server_time_s`, `client_elapsed_s` and
  `applied_voltage` per sample. These may allow a rough estimate of the real loop
  delay from a hardware trial.
- No LaTeX is installed locally. The report compiles on Overleaf.

## Approaches considered

| | Approach | Trade-off | Decision |
|-|-|-|-|
| 1 | Two SAC variants (trained with and without random delay), both tested against the baseline across a delay sweep | Two sets of training runs, but it can show that the delay training is what helps | **Chosen by user** |
| 2 | Only the delay-trained SAC against the baseline | Half the training, but it cannot attribute robustness to the delay training | Rejected |
| 3 | One SAC per delay level | Shows the best achievable at each delay, but needs the delay known in advance to pick a policy, which fits the hardware poorly. Most training. | Rejected |

Earlier decisions:
- **SAC learns the full task**, not a hybrid of energy swing-up and SAC balance.
  The hybrid would mostly test balancing against the swing-up baseline and answer
  the brief less directly.
- **Network delay was chosen** over the voltage limit and over physics mismatch.
  The voltage limit is kept as a fixed realistic condition everywhere.

## Design

### Delay model (`rl/delay.py`)

Each control period, the controller reads the current observation and computes a
command. The command reaches the motor `d` simulator steps (2 ms each) later. Until
then the motor keeps the last command that arrived. This is a FIFO of pending
commands, timestamped in simulator steps. The delay is the total loop latency, from
the measurement to the applied voltage, `delay_ms = 2·d`.

- The policy acts every `k` simulator steps (action repeat; builder default 10).
  The delay is counted in simulator steps, so delays shorter than the control
  period still have an effect.
- The baseline acts every simulator step (2 ms, its native rate) and goes through
  the same FIFO with the same `d`.
- The delay is fixed within an episode. `sac_delay` samples `d` uniformly from
  {0, 1, …, 20} at each reset.
- Unit tests: delay 0 must reproduce the undelayed environment exactly, and a known
  `d` must shift the applied-voltage trace by exactly `d` steps.

### Environment (`rl/envs.py`, swing-up wrapper)

- **Start state**: θ, θ̇ and α̇ near 0, and α = π + U(−0.1, 0.1) rad. The arm
  angle is uniform in ±0.1 rad and the velocities are uniform in ±0.1 rad/s. The
  estimator resets the way the supplied env does (`hardware_zero`).
- **Episode**: 10 s (5,000 simulator steps). It terminates on the arm limit or the
  speed guard (with a failure penalty). There is no pendulum-angle termination.
- **Observation** (what the policy sees, all of it available on hardware):
  `[θ, θ̇, sin α, cos α, α̇, a_{t−1}, a_{t−2}]`. The angles come from the supplied
  quantized observation. The velocities are the helper-style estimates (see
  Constraints). `a` is the
  policy's own previous normalized commands, which tell it what is still on its way
  to the motor. At a 20 ms period, two past actions cover 40 ms of delay. The
  builder may use more if testing shows it is needed. Scaling is fixed and written
  into the actor JSON, as before.
- **Reward** (builder tunes it, and must document the final form): an uprightness
  term (for example `cos α`), minus an arm-angle penalty, a voltage penalty and an
  arm-velocity penalty, plus a bonus or tighter shaping near upright so the policy
  settles instead of circling. Each step's reward is scaled by its duration. There
  is a failure penalty on termination. The bootstrap mask is `terminated` only.
- γ: 0.99 per 20 ms control step (about a 2 s horizon) is the starting point. The
  builder may change it, recording the value used.

### SAC (`rl/sac.py`, kept)

- The existing agent: twin critics, a squashed-Gaussian actor and automatic
  temperature. The input dimension changes to 7.
- The actor stays small (two hidden layers of 64) so pure-Python inference fits the
  hardware loop.
- `train.py`: SAC only. It adds `--delay-max-ms` (0 for `sac_nodelay`, 40 for
  `sac_delay`) and the swing-up environment. It keeps the periodic deterministic
  evaluation, the checkpoints, the config and git SHA in the run folder, and
  `eval_log.csv` for the training curves.
- **Selection rule**: the deployed actor is the `sac_delay` seed with the highest
  success rate across delays 0–40 ms in a *selection* evaluation. That evaluation
  uses its own start seeds, separate from the final test seeds.

### Baseline (`rl/modes.py`, kept and trimmed)

The energy swing-up from `carter_example.py` switches to the supplied
`legacy_lqr` when |α| ≤ 20°. It switches back to swing-up if the pendulum falls
past 45°. It runs at 2 ms through the delay FIFO and the latched 15 V → 10 V
clip, under the same ±π arm limit as SAC.

**Retuned (user decision).** With Carter's constants, every test episode fails at
0 ms delay. The 0.03 J energy target brings the pendulum up at 8–13 rad/s, LQR
cannot catch it, and the arm passes ±π within 0.4–0.8 s (builder check; the old
report's hand-over result says the same). So the swing-up constants are retuned:
the energy target first, then the gain and the swing voltage cap if needed. The
pendulum should arrive slowly enough for LQR to catch it inside the arm limit.
- **Acceptance**: at least 90% success on the *selection* start seeds at 0 ms
  delay. The tuning must not use the test seeds 100–129.
- **Gate**: this is confirmed before any SAC training starts. If no tuning reaches
  it, stop and report to the user.
- The report credits the baseline as Carter's controller, retuned. It gives the
  original and the new constants and the reason for the change. The filter and
  the switching logic stay as supplied.

### Evaluation (`evaluate.py`)

- **Test start seeds**: 100–129 (30 episodes), using the start-state distribution
  above.
- **Conditions**: delays {0, 10, 20, 30, 40, 50, 60} ms ×
  {baseline, `sac_nodelay` s0–s2, `sac_delay` s0–s2}.
- **Success**: within the 10 s episode the pendulum reaches |α| ≤ 10° and then
  stays within |α| ≤ 20° until the end, for at least the last 2 s, with the episode
  not terminated. *(Added during execution: without the 2 s minimum, a pendulum
  swinging through upright in the last fraction of a second counted as a success.)*
- **Time to upright**: the first time after which the pendulum stays within
  |α| ≤ 20° until the end. It is undefined (excluded and counted) for failed
  episodes.
- **Also reported**: RMS α during the last 5 s, RMS voltage, max |θ|.
- **Output**: per-episode `metrics.csv`, a `summary.csv` per controller and delay
  (mean ± std, with SAC pooled across seeds and also per seed), and trajectory
  CSVs of the first test seed for every controller and delay.

### Figures and report

- `make_figures.py` builds every figure and the LaTeX metrics table from the
  committed `results/` only, as before.
- **Report**: rewritten around the question. It covers the setup (the observation
  and its preprocessing, the action units and the 15 V → 10 V limit, sample timing and the
  20 ms control period, the reward, the starting conditions, the success and
  stopping rules, and the delay model), the SAC formulation, the comparison, the
  delay-sweep results, one main result or failure case, and the limitations.
  - Limitations include: the delay is assumed, not measured, and is justified by
    the round trip over Wi-Fi; there is no jitter or packet loss; the real
    hardware is untested unless a trial happens.
  - Training return appears as supporting evidence.

### Hardware (optional, instructor-supervised)

- `student_client.py` runs the deployed `sac_delay` actor from rest, hanging
  down. It sends 0 V and stops when the arm passes ±π at any time, *including
  during swing-up* (the current client has no guard in the swing phase), and when
  the run ends. Voltage is clipped to the server's limit. It logs every sample.
  The ±π limit is used unless the instructor gives a different one for the real
  QUBE.
  - The `--algo` flag goes away.
  - The policy computes on the same 20 ms period as in training and holds the
    command in between.
- `compare_hardware.py` replays a hardware CSV in simulation from the logged start
  and overlays the two. If the log allows it, it estimates the loop delay from the
  timestamps, which turns the limitation into evidence.
- `export_client.py` keeps `client_models/sac_actor.json` and `pure_policy.py` in
  step with `QUBE_RL_student/`.

## Left to the builder

- Reward weights and shaping, γ, the training step budget, and the
  action-repeat value. Each must be recorded in the run config, and the
  reasoning for the final choices goes in the report.
- How many past actions go in the observation (default 2).
- Whether to add one jitter test row.
- Test updates, so the suite covers SAC, the delay FIFO, the swing-up
  environment, the baseline under delay, evaluation and the client. The DDPG
  tests are removed.

## Decisions to revisit if training fails

- If SAC does not learn swing-up within budget at delay 0, first fix the reward
  and the episode setup. Report this to the user before changing the question.
- If `sac_delay` cannot learn the full 0–40 ms range, narrow the training range
  (for example to 0–20 ms) and say so in the report. This is a finding, not a
  failure.
