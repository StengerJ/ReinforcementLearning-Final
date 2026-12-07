# SAC Swing-Up and Balance Under Network Delay — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the DDPG/SAC balance-only project with one SAC policy that swings the QUBE
up from hanging down and balances it. Train it with and without random loop delay, and
compare both against a retuned energy swing-up + LQR baseline across a 0–60 ms delay sweep.

**Architecture:** A stdlib-only controller layer (`rl/controllers.py`) is shared verbatim by
simulation and the hardware client. Each controller takes the same measurement dict the
hardware helper produces and returns a voltage. A simulated rig (`rl/rig.py`) wraps the
supplied `QubeEnv` and adds three things around it: the hardware helper's velocity estimate,
the server's latched 15 V → 10 V limit, and a FIFO command delay. Training uses a gym-style
`SwingUpEnv` built on the rig. Evaluation runs frozen controllers through the rig.

**Tech Stack:** Python 3.14, numpy, torch 2.11 (training only), pandas and matplotlib
(evaluation and figures), pytest. The hardware client uses the stdlib only.

**Spec:** `docs/superpowers/specs/2026-12-06-qube-sac-swingup-delay-design.md`

## Global Constraints

- SAC is the only algorithm. DDPG is removed everywhere.
- The supplied `qube_sim.py`, `qube_connection.py` and the plant equations are not modified.
- Simulator: `task='balance'`, `pendulum_limit_deg=180` (never 181+; `Config` rejects it),
  `duration=10.0`, `ts=0.002`. The arm limit ±π and the speed guard stay as supplied.
- α = 0 is upright and α = ±π is hanging down. Start state: α = π + U(−0.1, 0.1);
  θ ∈ U(−0.1, 0.1); θ̇, α̇ ∈ U(−0.1, 0.1).
- Voltage limit: ±15 V until |α| ≤ 45° is first seen, then ±10 V, latched for the rest of the
  episode. This applies to every controller.
- Delay: `d` simulator steps (2 ms each). The command computed from the measurement at step
  `k` reaches the motor at step `k+d`. Until then the motor holds the last arrived command.
  The delay is fixed within an episode.
- Training delays: `sac_nodelay` d = 0. `sac_delay` d ~ U{0, …, 20} per episode (0–40 ms).
- Test delays (ms): 0, 10, 20, 30, 40, 50, 60.
- Seeds: test starts 100–129. Selection starts 2000–2029. Training-time evaluation starts
  1000–1004. Baseline tuning uses selection starts only, never the test starts.
- Policy input: `[θ, θ̇, sin α, cos α, α̇, a₋₁, a₋₂]`, scale `[1, 10, 1, 1, 10, 1, 1]`.
  Velocities are helper-style estimates. Never `state_true`, never the delay value.
- The SAC control period is 10 simulator steps (20 ms) and the command is held in between.
  The baseline acts every step.
- Success: |α| ≤ 10° reached, then |α| ≤ 20° held until the episode ends, with no
  termination. Time to upright: the start of that final within-20° stretch.
- Hardware client: stdlib only. 0 V and stop when |θ| > π at any time.
- Every commit message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Run tests from `QUBE_RL_student/`: `python -m pytest -q`.

## Review Focus

1. **The wrapped α crossing ±π while hanging.** The helper estimate must stay continuous: no
   spike of more than 50 rad/s when α wraps from +π to −π. Pinned in Task 3
   (`test_helper_estimate_has_no_spike_at_wrap`).
2. **Repeated hardware samples (`new_sample=False`).** The SAC controller must not advance its
   period counter or action history on a repeat. Pinned in Task 2
   (`test_sac_controller_ignores_repeated_samples`).
3. **A delay longer than the control period** (d = 25 > 10). Several commands are in flight,
   and the motor must apply the newest one that has arrived, never one out of order. Pinned in
   Task 3 (`test_delay_longer_than_period_applies_newest_arrived`).
4. **The voltage latch after the pendulum falls back past 45°.** The limit must stay at 10 V.
   Pinned in Task 3 (`test_voltage_latch_persists_after_fall`).
5. **State carrying over between episodes.** `reset()` must clear the FIFO, the estimator, the
   latch and the controller history. Pinned in Task 3 (`test_reset_clears_rig_state`) and
   Task 2 (`test_controllers_reset_clears_history`).

---

### Task 1: Remove DDPG

**Files:**
- Delete: `QUBE_RL_student/rl/ddpg.py`, `QUBE_RL_student/models/ddpg_actor.json`,
  `client_models/ddpg_actor.json`, `QUBE_RL_student/launch_wide.sh`
- Modify: `QUBE_RL_student/train.py` (drop `AGENTS['ddpg']`, `--noise-std`; keep `--algo` choices `('sac',)` for now),
  `QUBE_RL_student/evaluate.py`, `QUBE_RL_student/student_policy.py` (`ALGOS = ('sac',)`),
  `QUBE_RL_student/tests/test_agents.py`, `tests/test_export.py`, `tests/test_client.py`
  (drop DDPG parametrizations and DDPG-only tests)

**Interfaces:**
- Produces: a suite with no reference to `ddpg`.

- [ ] **Step 1:** Delete the files and the DDPG branches listed above.
- [ ] **Step 2:** Check that nothing refers to DDPG any more.
  Run: `git grep -n -i ddpg -- QUBE_RL_student student_client.py qube_modes.py`.
  Expected: no hits in code or tests. Hits in `README.md` and `report/` are fixed in Task 11.
- [ ] **Step 3:** Run `python -m pytest -q`. Expected: all pass.
- [ ] **Step 4:** Commit: `refactor: remove DDPG (SAC is the only algorithm)`.

### Task 2: Stdlib controllers shared by simulation and hardware

**Files:**
- Create: `QUBE_RL_student/rl/controllers.py` (stdlib only)
- Modify: `QUBE_RL_student/rl/common.py`, `rl/sac.py`, `rl/export.py`
- Test: `QUBE_RL_student/tests/test_controllers.py`, `tests/test_agents.py`, `tests/test_export.py`

**Interfaces:**
- **Measurement dict** (identical to the hardware helper's keys):
  `{'theta','theta_dot','alpha','alpha_dot','voltage_limit','new_sample'}`.
  - `alpha` is wrapped to [−π, π).
  - `theta` is continuous.
  - The velocities are helper-style.
- `features(m, prev_actions) -> list[float]`: returns
  `[θ, θ̇, sin α, cos α, α̇, *prev_actions]`.
- `FEATURE_SCALE = [1.0, 10.0, 1.0, 1.0, 10.0, 1.0, 1.0]`, `FEATURE_ORDER` (names).
- `class SacController(policy, period=10, history=2)`:
  - `.reset()`.
  - `.step(m) -> float` (volts, before the server clip).
  - `.last_action`.
  - The policy is any object with `.act(list) -> float in [-1, 1]`.
  - On a new sample with `counter % period == 0` it computes `a = policy.act(features(m, hist))`
    and returns `15 * a` until the next decision. The history is the previous decisions, newest
    first, zero-filled.
- `class BaselineController(target_energy, mu, swing_limit, catch_deg=20.0, fall_deg=45.0)`:
  - `.reset()`, `.step(m) -> float`, `.mode in {'swing','balance'}`.
  - Uses Carter's own filter (rate 100, zero initial memory, wrapped α, `NOMINAL_DT` on the
    first sample) for its α̇ and θ̇. That is the same as `carter_example.py`.
  - LQR: `-(K·[θ − offset, θ̇, α, α̇])`, where `K = (0.99, 0.63, -18.0, -1.35)` and
    `offset = θ − wrap(θ)` at capture.
  - It enters balance at |α| ≤ catch_deg and returns to swing at |α| > fall_deg.
- `CARTER = dict(target_energy=0.03, mu=38.0, swing_limit=37.5)`.
  `BASELINE = dict(...)` is filled in by Task 4 and starts equal to `CARTER`.
- `wrap(angle)` and `ddt_filter(value, memory, rate, dt)` are kept from `rl/modes.py`.
- `SACAgent(device, obs_dim=7, obs_scale=FEATURE_SCALE, ...)` replaces the hard-coded 4/`OBS_SCALE`.
- `export_actor(agent, path, extra=None)` writes `obs_order=FEATURE_ORDER`, `obs_scale=agent.obs_scale`, `algo='sac'`,
  and the controller period and history in `meta`.

- [ ] **Step 1: Write the failing tests** in `tests/test_controllers.py`:
  - `test_features_values`: for `m` with α=π/2, check `features(m,[0.1,-0.2]) == [θ, θ̇, 1.0, ~0.0, α̇, 0.1, -0.2]`.
  - `test_sac_controller_holds_for_period`: a counting stub policy. After 25 new samples,
    `policy.calls == 3` (samples 0, 10, 20) and the returned voltage equals `15*a` of the last call.
  - `test_sac_controller_history_newest_first`: the stub records its inputs. The third call's
    features end with `[a2, a1]` (newest first).
  - `test_sac_controller_ignores_repeated_samples`: 10 new samples interleaved with 10 repeats
    give `policy.calls == 1`, and repeats return the held voltage.
  - `test_controllers_reset_clears_history`: after `reset()` the next call sees zeros in the
    history and is a decision sample.
  - `test_baseline_swing_matches_carter_formula`: with `CARTER` constants, `mode=='swing'` and
    the voltage equals Carter's energy law for a given (α, filtered α̇). Port the existing
    `test_swing_voltage_matches_carter_example`.
  - `test_baseline_captures_and_uses_lqr`: at |α| = 15° the mode is `'balance'` and the voltage
    equals `-(K·x)`.
  - `test_baseline_returns_to_swing_past_fall`.
  - `test_lqr_gain_matches_simulator`: `controllers.K == tuple(qube_sim.K)`.
  - `test_controllers_module_is_stdlib_only`: `ast` import scan allows only `math`.
  In `test_agents.py`/`test_export.py`: switch to `obs_dim=7`, and make
  `test_pure_policy_matches_torch` run on 7-dim inputs.
- [ ] **Step 2:** Run `python -m pytest tests/test_controllers.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement `rl/controllers.py`. Generalize `SACAgent` (actor `obs_dim→2`, critics
  `obs_dim+1→1`) and `export_actor`. `PurePolicy` is already dimension-generic; leave it.
- [ ] **Step 4:** Run `python -m pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit: `feat: stdlib SAC and baseline controllers on the hardware measurement interface`.

### Task 3: Simulated rig — helper estimate, voltage latch, delay FIFO

**Files:**
- Create: `QUBE_RL_student/rl/rig.py`
- Test: `QUBE_RL_student/tests/test_rig.py`

**Interfaces:**
- Consumes: `make_env(**overrides)` from `rl/envs.py`. `env.raw_angles` is
  `[motor_raw, pendulum_raw]`, continuous and quantized.
- Produces:
  - `swingup_start(rng) -> np.ndarray(4)`, using the Global Constraints distribution.
  - `class Rig(delay_steps=0, config_overrides=None)`:
    - `.reset(seed) -> m`, or `.reset(state=x) -> m`.
    - `.step(voltage) -> (m, info)`.
    - `info` adds `'applied_voltage'`, `'voltage_limit'`, `'reason'`, `'terminated'` and `'truncated'`
      to the env's info.
    - `.t`, `.delay_steps`, `.upright_seen`.
  - The rig builds its env with `pendulum_limit_deg=180, duration=10.0`.
- **Helper estimate:** `theta = -motor_raw`, `alpha = pendulum_raw % 2π − π`. θ̇ and α̇ come from
  `ddt_filter` (rate 100, dt = ts) applied to `theta` and the *continuous* `pendulum_raw`. The
  filter is warm-started: on the first sample memory = [value, 0].
- **Step order** within `.step(v)`:
  1. Push `(k + d, v)` into the FIFO.
  2. The motor command is the newest entry with arrival ≤ k (0 V before any arrives).
  3. Clip it to the current limit.
  4. `env.step(applied / 15)`.
  5. Update the latch from the new |α| ≤ 45°.
  6. Build the next `m`.

- [ ] **Step 1: Write the failing tests** in `tests/test_rig.py`:
  - `test_zero_delay_matches_direct_env`: the same seed and state, and a fixed voltage sequence
    under 10 V. The rig at d=0 gives `info['state_true']` equal to a plain `QubeEnv` (same
    config) stepped with `v/15`, at every step.
  - `test_delay_shifts_applied_voltage`: d=7 and a step input of 5 V at k=3. `applied_voltage`
    is 0 for k < 10 and 5 V from k=10.
  - `test_delay_longer_than_period_applies_newest_arrived`: d=25, commands 1, 2, 3, … V each
    step. At step k ≥ 25, applied == k−25+1.
  - `test_voltage_latch_persists_after_fall`: start at α=0.3 rad (within 45°) and get
    `voltage_limit == 10`. Push the pendulum past 45° and it stays 10. From a hanging start it
    is 15.
  - `test_clip_uses_latched_limit`: a 14 V command applies 14 V before the latch and 10 V after.
  - `test_helper_estimate_has_no_spike_at_wrap`: hanging start, a small oscillation forced by
    ±2 V. |α̇| stays < 50 rad/s while `alpha` changes sign across ±π.
  - `test_helper_estimate_matches_qube_connection_filter`: same inputs into
    `qube_connection.ddt_filter`, same output.
  - `test_reset_clears_rig_state`: after an episode with d=20 and the latch set, `reset()` gives
    an empty FIFO, `upright_seen=False`, a warm estimator (θ̇ = α̇ = 0 on the first `m`) and t=0.
  - `test_swingup_start_distribution`: 1000 samples within the stated bounds, and |wrap(α)| ≥ π−0.1.
  - `test_rig_runs_to_time_limit_without_pendulum_termination`: zero voltage from hanging runs
    5000 steps and `reason=='time_limit'`.
- [ ] **Step 2:** Run `python -m pytest tests/test_rig.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement `rl/rig.py`. The FIFO is a `collections.deque` of `(arrival_k, volts)`;
  drop arrived entries older than the newest arrived one.
- [ ] **Step 4:** Run `python -m pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit: `feat: simulated rig with helper velocity estimate, latched voltage limit and loop delay`.

### Task 4: Retune the baseline and pass the 0 ms gate

**Files:**
- Create: `QUBE_RL_student/rl/episode.py`, `QUBE_RL_student/tune_baseline.py`
- Modify: `QUBE_RL_student/rl/controllers.py` (`BASELINE` constants)
- Test: `QUBE_RL_student/tests/test_episode.py`
- Output: `QUBE_RL_student/results/baseline_tuning.csv`

**Interfaces:**
- Produces:
  - `run_episode(controller, seed, delay_steps) -> dict` with numpy arrays
    `t, theta, theta_dot, alpha, alpha_dot, voltage_cmd, voltage_applied, voltage_limit`, plus
    `reason` and `upright_seen`. `alpha` is the measured wrapped value. Both `rig.reset(seed)`
    and `swingup_start(np.random.default_rng(seed))` are used, so every controller sees the
    same start for a given seed.
  - `episode_metrics(traj) -> dict` with keys `success, time_to_upright_s, rms_alpha_last5_deg,
    rms_voltage, max_theta_deg, reason`. These use the Global Constraints definitions, and
    `time_to_upright_s` is `nan` when the episode fails.
  - `tune_baseline.py --seeds 2000-2029 --out results/baseline_tuning.csv`: a grid over
    `target_energy ∈ {0.005, 0.0075, 0.01, 0.015, 0.02, 0.03}`, `mu ∈ {10, 20, 38}` and
    `swing_limit ∈ {5, 10, 37.5}`, at d=0. Writes the success rate and mean time to upright per
    combination, and prints the best (highest success, then fastest).

- [ ] **Step 1: Write the failing tests** in `tests/test_episode.py`:
  - `test_metrics_success_and_time_to_upright`: a constructed trace that hangs for 2 s, reaches
    5° at 2.5 s and stays within 15° gives `success=True` and `time_to_upright_s=2.5`.
  - `test_metrics_failure_when_leaving_band`: within 20° but leaves to 30° at 9 s gives
    `success=False` and `nan`.
  - `test_metrics_failure_on_termination`: `reason='arm_limit'` gives `success=False`.
  - `test_same_seed_same_start_for_all_controllers`: the first `m` is identical for two
    controllers.
  - `test_rms_alpha_uses_last_5s`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement `rl/episode.py` and `tune_baseline.py`.
- [ ] **Step 4:** Run `python -m pytest -q`. Expected: all pass.
- [ ] **Step 5:** Run `python tune_baseline.py --seeds 2000-2029 --out results/baseline_tuning.csv`.
  Expected: the Carter row (0.03, 38, 37.5) shows about 0% success, confirming the builder
  check. Some row has ≥ 90%.
- [ ] **Step 6: GATE.** If no row reaches 90%, stop and report the table to the user. Do not
  continue to Task 5. Otherwise, set `BASELINE` to the best row.
- [ ] **Step 7:** Add `test_baseline_gate_selection_seeds` to `tests/test_episode.py`. With
  `BASELINE` at d=0, at least 9 of the 10 selection seeds 2000–2009 succeed. Mark it
  `@pytest.mark.slow` only if it takes > 30 s. Run it. Expected: PASS.
- [ ] **Step 8:** Commit: `feat: retuned energy swing-up baseline (passes 0 ms gate) and episode metrics`.

### Task 5: Swing-up training environment

**Files:**
- Create: `QUBE_RL_student/rl/swingup_env.py`
- Modify: `QUBE_RL_student/rl/envs.py` (remove `VoltageClip`; the rig replaces it)
- Test: `QUBE_RL_student/tests/test_swingup_env.py`

**Interfaces:**
- Consumes: `Rig`, `swingup_start`, `features`, `FEATURE_SCALE`.
- Produces:
  - `class SwingUpEnv(delay_max_steps=0, period=10, history=2, reward_cfg=None, rng=None)`.
  - `.reset(seed=None, delay_steps=None) -> obs(7)`. The delay is sampled from
    U{0..delay_max_steps} unless given.
  - `.step(a) -> (obs, reward, terminated, truncated, info)`. It holds `15*a` through the rig for
    `period` steps, stopping early on termination.
    - The reward is the sum of per-step `step_reward(m, applied, ts, cfg)`, minus `cfg['failure_penalty']` on termination.
    - `info` carries `delay_steps`, `reason`, `t`.
- `step_reward(m, applied_v, ts, cfg)` gives
  `ts * (cos α − w_theta θ² − w_theta_dot θ̇² − w_u (V/15)² + bonus·[|α| < 10°])`.
- `DEFAULT_REWARD = dict(w_theta=0.1, w_theta_dot=0.001, w_u=0.05, bonus=1.0, failure_penalty=10.0)`.
  The builder may retune these in Task 7 and must record the final values.

- [ ] **Step 1: Write the failing tests:**
  - `test_env_matches_rig_with_sac_controller`: a deterministic stub policy, same seed, d=6.
    The `SwingUpEnv` rollout (feeding the stub's action each step) and
    `run_episode(SacController(stub), seed, 6)` give the same `voltage_applied` sequence and
    final state. This pins training/evaluation equivalence.
  - `test_obs_includes_action_history`: after actions 0.3 and −0.5, `obs[5:] == [-0.5, 0.3]`.
  - `test_reward_formula`: `step_reward` on a known `m` equals a hand-computed value.
  - `test_delay_sampling_range`: 500 resets with `delay_max_steps=20` cover {0..20} only,
    including both ends.
  - `test_termination_reports_penalty`: a forced arm-limit episode returns `terminated=True`
    and a reward that includes −10.
  - `test_truncation_is_not_termination`: a 10 s zero-action episode ends `truncated=True,
    terminated=False` after exactly 500 decisions.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement `rl/swingup_env.py`. Delete `VoltageClip` and its test.
- [ ] **Step 4:** Run `python -m pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit: `feat: swing-up training environment with delay randomization and action history`.

### Task 6: Training script for the swing-up task

**Files:**
- Modify: `QUBE_RL_student/train.py` (rewrite), `QUBE_RL_student/launch_training.sh` (rewrite)
- Delete: `QUBE_RL_student/rl/handover.py`, `QUBE_RL_student/swingup_sim.py` and their tests
- Test: `QUBE_RL_student/tests/test_train_smoke.py` (rewrite)

**Interfaces:**
- CLI: `python train.py --seed N --steps N --delay-max-ms {0|40} --out DIR`. The other flags
  are `--gamma 0.99` (per decision), `--tau --lr --batch --buffer --warmup 10000` (decisions),
  `--period 10`, `--history 2`, `--reward KEY=VAL ...`, `--eval-every 25000` (decisions),
  `--device`, `--threads`. `--delay-max-ms` must be a multiple of 2.
- `--steps` counts **decisions** (20 ms each).
- Training-time evaluation: deterministic, starts 1000–1004, at d=0 and at d = max delay.
  `eval_log.csv` has columns `step, delay_ms, mean_return, success_rate, wall_s`. The best actor
  is chosen by mean return over both delays.
- Outputs in DIR: `config.json` (all args, the reward dict, git SHA, versions),
  `train_log.csv` (`step, episode, return, length, reason, delay_ms, critic_loss, actor_loss,
  alpha_ent, wall_s`), `eval_log.csv`, `best_actor.json`, `final_actor.json`, `checkpoint.pt`.
- `launch_training.sh`: 6 runs, `sac_nodelay_s{0,1,2}` and `sac_delay_s{0,1,2}`, with
  `--steps` set by the Task 7 pilot. One thread each, logs to `runs/<name>.log`.

- [ ] **Step 1: Write the failing tests:**
  - `test_train_smoke_writes_all_outputs`: 600 decisions, warmup 200, eval-every 300. All files
    exist, and `config.json` has `delay_max_ms` and `reward`.
  - `test_delay_flag_reaches_env`: with `--delay-max-ms 40`, `train_log.csv` `delay_ms` values
    are in [0, 40] and not all 0.
  - `test_delay_ms_must_be_even`: `--delay-max-ms 5` exits with an error.
  - `test_exported_actor_has_feature_order`: `best_actor.json` has `obs_order == FEATURE_ORDER`
    and `meta.period == 10`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Rewrite `train.py`. Store `d = terminated` in the buffer. Remove
  `rl/handover.py` and `swingup_sim.py` with their tests.
- [ ] **Step 4:** Run `python -m pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit: `feat: SAC swing-up training with --delay-max-ms`.

### Task 7: Pilot, then train the six runs

**Files:**
- Output: `QUBE_RL_student/results/training/sac_{nodelay,delay}_s{0,1,2}/{config.json,eval_log.csv,train_log.csv}`
  (copied from `runs/`, which is git-ignored)

- [ ] **Step 1: Pilot.** Run `python train.py --seed 0 --steps 100000 --delay-max-ms 0 --out runs/pilot_nodelay`.
  This is 100k decisions, about 33 min of simulated time.
  Expected: by the end, `eval_log.csv` shows `success_rate ≥ 0.6` at d=0.
- [ ] **Step 2: If the pilot fails**, tune `--reward`, `--gamma` or the step budget. Change one
  thing per pilot and keep a log of the pilots in `results/training/pilots.md`. After 4 failed
  pilots, **stop and report to the user**. That gate is in the spec.
- [ ] **Step 3:** Pilot the delay variant with the same settings and `--delay-max-ms 40`.
  Expected: success ≥ 0.6 at both evaluation delays. If it only succeeds at d=0, retry with 20,
  the spec's fallback, and record it.
- [ ] **Step 4:** Set `--steps` in `launch_training.sh` (the pilot budget, at most 1M) and run it.
  Expected: `ALL_DONE`, with 6 `final_actor.json` files.
- [ ] **Step 5:** Copy each run's `config.json`, `eval_log.csv` and `train_log.csv` to
  `results/training/<name>/`. Update `results/training/README.md`.
- [ ] **Step 6:** Commit: `results: SAC swing-up training runs (no delay / random delay, 3 seeds each)`.

### Task 8: Evaluation — selection, then the test sweep

**Files:**
- Modify: `QUBE_RL_student/evaluate.py` (rewrite)
- Test: `QUBE_RL_student/tests/test_evaluate.py` (rewrite)
- Output: `results/selection/`, `results/sweep/`, `models/sac_actor.json`, `models/sac_checkpoint.pt`

**Interfaces:**
- CLI: `python evaluate.py --controllers baseline sac_nodelay_s0=PATH ... --delays-ms 0 10 20 30 40 50 60 --seeds 100-129 --out DIR`.
  A label with `=PATH` loads an actor JSON into `SacController`. The plain `baseline` uses `BASELINE`.
- Outputs:
  - `metrics.csv`: one row per controller, delay and seed, with the `episode_metrics` keys.
  - `summary.csv`, grouped by `(group, delay_ms)`. `group` is the label minus `_s<N>`, so seeds
    are pooled. It reports the mean and std of each metric, plus `n_success` and `n`.
  - `summary_per_seed.csv`, grouped by `(controller, delay_ms)`.
  - `traj_<label>_<delay>ms.csv` for the first seed.
- `select_actor(summary_per_seed, group='sac_delay', delays=(0..40)) -> label`. It picks the
  highest mean success over the delays, breaking ties by the lower mean time to upright.

- [ ] **Step 1: Write the failing tests:**
  - `test_group_label_pools_seeds` (`'sac_delay_s2' → 'sac_delay'`).
  - `test_select_actor_prefers_success_then_speed` on a constructed frame.
  - `test_evaluate_cli_writes_outputs`: baseline only, 2 seeds, delays 0 and 20, `--duration`
    override 1 s. Files exist, with the expected rows and columns.
  - `test_all_controllers_see_same_starts`: the first-sample `m` is equal across controllers
    for the same seed.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement. Use `multiprocessing` over (controller, delay) pairs if a full sweep
  takes more than 30 min.
- [ ] **Step 4:** Run `python -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Selection.** Run on all 6 actors and the baseline, seeds 2000–2029, delays 0–40,
  `--out results/selection`. Then:
  - copy the chosen actor to `models/sac_actor.json` and its checkpoint to `models/sac_checkpoint.pt`;
  - write the choice and its reason to `results/selection/chosen.txt`.
- [ ] **Step 6: Test sweep.** Run on all 6 actors and the baseline, seeds 100–129, delays
  0–60, `--out results/sweep`. Expected: the baseline has ≥ 80% success at 0 ms. If it
  doesn't, report it, because the gate used other seeds.
- [ ] **Step 7:** Commit: `results: actor selection and 0-60 ms delay sweep; deploy chosen sac_delay actor`.

### Task 9: Figures and metrics table

**Files:**
- Modify: `QUBE_RL_student/make_figures.py` (rewrite)
- Test: `QUBE_RL_student/tests/test_figures.py` (rewrite)
- Output: `report/figures/*.pdf`, `report/tables/metrics.tex`, `report/figures/data/*.csv`

**Interfaces:**
- `python make_figures.py --results results --out ../report` reads only committed `results/`.
- Figures:
  - `trajectories.pdf`: α (deg) and applied V against t, one column per delay (0, 20, 40, 60 ms)
    and one line per group: the baseline, `sac_nodelay` with the seed the selection rule would
    pick, and the deployed `sac_delay`.
  - `delay_sweep.pdf`: two panels against delay — success rate (mean ± std over seeds, with the
    baseline as a single line), and time to upright (mean ± std).
  - `training_curves.pdf`: eval return against decisions, both groups with seed bands, and a
    success-rate inset.
- `metrics_table(summary) -> str`: a LaTeX table with rows for the groups and columns for
  delays 0/20/40/60, cells `success% / t_up`.
- Every figure also writes its plotted data to `report/figures/data/<figure>.csv`.

- [ ] **Step 1: Write the failing tests:**
  - `test_make_figures_writes_pdfs_tables_and_data`: on a small synthetic `results/` tree, the
    3 PDFs, the `.tex` and the 3 CSVs exist.
  - `test_metrics_table_formats_cells`: the cell `"97 / 1.42"` comes from a constructed summary.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement and remove the old figure functions.
- [ ] **Step 4:** Run `python -m pytest -q`, then `python make_figures.py`. Expected: pass, and
  the files are written.
- [ ] **Step 5:** Commit: `feat: delay-sweep figures, trajectories, training curves and data behind every plot`.

### Task 10: Hardware client, replay comparison and student policy

**Files:**
- Modify: `student_client.py`, `QUBE_RL_student/export_client.py`, `QUBE_RL_student/compare_hardware.py`,
  `QUBE_RL_student/student_policy.py`
- Create (by export): `qube_controllers.py`, `pure_policy.py`, `client_models/sac_actor.json`
- Delete: `qube_modes.py`, `QUBE_RL_student/rl/modes.py`
- Test: `QUBE_RL_student/tests/test_client.py`, `tests/test_compare.py` (rewrite)

**Interfaces:**
- `student_client.py [--model PATH] [--duration S] [--server-ip] [--port] [--baseline]`:
  - runs `SacController` (or `BaselineController` with `--baseline`) on the helper's `state`;
  - clips to `state['voltage_limit']`;
  - sends 0 V and ends the loop once `|state['theta']| > π`, printing `arm guard`.
  - Log columns: `client_elapsed_s, sample_id, server_time_s, theta, theta_dot, alpha,
    alpha_dot, action, voltage_sent, applied_voltage, voltage_limit, command_age_s, new_sample`.
  - The `--algo` flag is removed.
- `export_client.py` copies `rl/controllers.py → ../qube_controllers.py`,
  `rl/pure_policy.py → ../pure_policy.py` and `models/sac_actor.json → ../client_models/`.
- `compare_hardware.py --csv RUN.csv [--delay-ms D]`:
  - The default `D` is the rounded median of `command_age_s` × 1000 over new samples, or 0 if
    the column is empty. Print it.
  - Replay the same controller in the rig from the run's first-sample angles, at that delay.
  - Overlay α and V against t into `<csv stem>_compare.pdf` and `_compare.csv`.
- `student_policy.Policy.act(obs)` (for the supplied `run_sim.py`) maps the 4-dim sim obs to
  `m` (wrapping α) and calls `SacController`. Its output is `controller.step(m)/15`.

- [ ] **Step 1: Write the failing tests:**
  - `test_client_runs_with_fake_connection`: port the existing fake-connection test. The CSV has
    the new columns, and voltages respect the limit.
  - `test_client_arm_guard_stops_with_zero_volts`: the fake connection reports θ = 3.2 at
    sample 5. The last voltage sent is 0.0 and the loop ends.
  - `test_root_client_files_match_sources`: byte-identical copies.
  - `test_compare_estimates_delay_from_command_age`: command ages of 0.012 s give D = 12.
  - `test_compare_writes_figure`: a synthetic CSV gives a PDF and a CSV.
  - `test_student_policy_runs_in_run_sim`: `run_sim.main(['--policy','student','--seed','1','--duration','0.2', ...])` exits cleanly.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement, then run `python export_client.py`.
- [ ] **Step 4:** Run `python -m pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit: `feat: hardware client runs SAC swing-up with arm guard; replay comparison estimates delay`.

### Task 11: Report, README and cleanup

**Files:**
- Modify: `report/main.tex` (rewrite), `report/refs.bib`, `QUBE_RL_student/README.md` (the
  student-solution section), `.gitignore`
- Delete: the old `QUBE_RL_student/results/{ablation,catch,clip10,handover,main,selection_*,swingup,selection_wide}`,
  `*_handover_selection.txt`, old `results/training/{ddpg_*,sac_s*,sac_theta0.5_*,wide,k1_baseline,diag}`,
  and old report figures not produced by Task 9.

- [ ] **Step 1:** Delete the superseded results and figures. `git grep -n -i "ddpg\|handover\|catch.box"`
  should show no hits outside `docs/superpowers/` (the history of the old design).
- [ ] **Step 2: Rewrite `report/main.tex`.** It should run to about 5 pages and follow the
  spec's "Figures and report" list:
  - the question;
  - the setup: observation and preprocessing, action units and limits, timing, reward, starts,
    success and stopping rules, the delay model;
  - the SAC formulation;
  - the baseline and its retuning, with the original and new constants;
  - the results: the sweep figure and table, trajectories, and training curves as supporting
    evidence;
  - one main result or failure case;
  - limitations: the assumed delay range, no jitter, no hardware unless a trial happened.
  Every number is quoted from `results/`.
- [ ] **Step 3: Rewrite the README.** Cover reproduction (train → select → sweep → figures, with
  exact commands), the deployed checkpoint, the hardware procedure, and where the data behind
  each plot lives.
- [ ] **Step 4: Verify.** Run `python -m pytest -q` and `python test_sim.py`. Then rerun
  `evaluate.py` for `baseline` and `models/sac_actor.json` at delays 0 and 40 on seeds 100–129,
  into the scratchpad. Expected: all pass, and the summaries match `results/sweep/summary_per_seed.csv` exactly.
- [ ] **Step 5:** Commit: `docs: report and README for SAC swing-up under network delay; remove superseded results`.
