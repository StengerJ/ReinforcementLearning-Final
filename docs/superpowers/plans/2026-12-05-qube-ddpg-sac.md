# QUBE DDPG/SAC Balance Controller Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train DDPG and SAC balance policies in the supplied QUBE simulator,
evaluate them against zero/random/LQR baselines, and deploy them in a
stdlib-only hardware client. The client swings the pendulum up with
Carter's energy law. A 5-page LaTeX report goes with it.

**Architecture:** The PyTorch learners live in `QUBE_RL_student/rl/`. Every
trained actor is exported to JSON and run by a stdlib forward pass
(`rl/pure_policy.py`). That forward pass is shared by `student_policy.py`,
`swingup_sim.py` and the root `student_client.py`. Scripts select the
algorithm with `--algo ddpg|sac`.

**Tech Stack:** Python 3.14 (the laptop client uses Python 3.11 and stdlib
only), torch 2.11 cu128, numpy, matplotlib, pandas, and pytest.

**Spec:** `docs/superpowers/specs/2026-12-05-qube-ddpg-sac-design.md`

## Global Constraints

- Observation order `[theta, theta_dot_hat, alpha, alpha_dot_hat]`, action in [-1, 1], voltage = 15·a. Never feed `info['state_true']` to a policy.
- Fixed normalization `scale = [1.0, 10.0, 0.3, 10.0]`, stored in every actor JSON.
- Bootstrap mask = `terminated` only. γ = 0.999, τ = 0.005, lr 3e-4, batch 256, buffer 1M, warm-up 10k random steps, 1 update/step.
- Actor 64×64 ReLU (DDPG out 1 + tanh; SAC out 2 = mean, log-std clamped [−20, 2]); critics 256×256.
- Do not modify `qube_sim.py`, `config.json`, `run_sim.py`, `test_sim.py`, `qube_connection.py`.
- ±10 V test = wrapper that clips the normalized action to ±2/3 with `voltage_limit` kept at 15. Never use `Config(voltage_limit=10)`.
- `rl/pure_policy.py` and `student_client.py`: stdlib only, Python ≥3.8 syntax.
- Eval seeds 100–129, 10 s, supplied config; training seeds 0, 1, 2.

## Review Focus

1. Hand-over states with large α̇ (from swing-up): policy must still be called with the helper/sim velocity, and BALANCE→FALLEN must trigger at |α|>45°. Test in Task 7.
2. Truncated episodes stored with `d=0`; terminated with `d=1`. Test in Task 2.
3. JSON actor and torch actor disagree (normalization or SAC mean head misuse). Test in Task 4: max abs diff < 1e-5 over 1000 random obs.
4. Hardware `voltage_limit` drop 15→10 mid-run: client clip must read it every cycle. Test in Task 7 using a fake connection.
5. Snapshot restore leaves stale `k`/`elapsed`/`done`, so the episode would truncate early. Test in Task 3: after restore, an episode under the zero policy runs until termination or 5,000 steps, not fewer.

---

### Task 1: Shared RL core

**Files:** Create `QUBE_RL_student/rl/__init__.py`, `QUBE_RL_student/rl/common.py`; Test `QUBE_RL_student/tests/test_common.py`

**Interfaces — Produces:**
- `OBS_SCALE: np.ndarray` = `[1.0, 10.0, 0.3, 10.0]`
- `mlp(in_dim:int, out_dim:int, hidden:tuple[int,...]) -> nn.Sequential` (ReLU hidden, linear out)
- `ReplayBuffer(capacity:int, obs_dim=4, act_dim=1)`, with `.add(o,a,r,o2,d)` and `.sample(batch:int, device) -> dict[str, Tensor]` (keys `obs, act, rew, obs2, done`, each float32 of shape (B,·)), plus `len()`
- `soft_update(target, source, tau:float) -> None`
- `set_seed(seed:int) -> None`, `get_device() -> torch.device`

- [ ] Step 1: Write tests: the buffer wraps at capacity (`len == capacity` after capacity+5 adds; the oldest entry is overwritten), sample shapes are `(B,4),(B,1),(B,1),(B,4),(B,1)`, and `soft_update` with tau=1 copies its source exactly while tau=0 leaves the target unchanged.
- [ ] Step 2: Run `python -m pytest QUBE_RL_student/tests/test_common.py -v` and expect it to FAIL (import error).
- [ ] Step 3: Implement. The buffer uses preallocated numpy arrays.
- [ ] Step 4: Run the tests again and expect PASS.
- [ ] Step 5: Commit `feat: shared RL core`.

### Task 2: DDPG and SAC agents

**Files:** Create `rl/ddpg.py`, `rl/sac.py`; Test `tests/test_agents.py`

**Interfaces — Consumes:** Task 1. **Produces** (same for both classes `DDPGAgent`, `SACAgent`):
- `__init__(device, gamma=0.999, tau=0.005, lr=3e-4, actor_hidden=(64,64), critic_hidden=(256,256), **algo_kw)` (DDPG: `noise_std=0.1`)
- `act(obs: np.ndarray, explore: bool) -> float` (normalizes by OBS_SCALE internally, returns a value in [-1,1])
- `update(batch: dict) -> dict[str,float]` (losses; SAC also `alpha_ent`)
- `actor` attribute (torch module). `state_dict()` / `load_state_dict(d)` cover every net, optimizer and log-alpha.
- The TD target uses `(1 - done)`.

- [ ] Step 1: Write tests:
  - `act(explore=False)` is deterministic and lies in [-1,1] for both classes.
  - On a hand-built batch with `done=1`, the critic target equals `rew` exactly. Expose `_td_target(batch)` for this, and check that the SAC target with `done=1` equals `rew`.
  - With `done=0` the target differs from `rew`.
  - 200 updates on a toy batch run without NaN.
- [ ] Step 2: Run and expect FAIL.
- [ ] Step 3: Implement both agents.
  - DDPG follows slides 18–19.
  - SAC uses a squashed Gaussian with the log-prob correction `log π −= Σ log(1 − tanh(u)² + 1e-6)`, twin critics, and an auto-temperature with target entropy −1.
  - SAC deterministic action = `tanh(mean)`.
- [ ] Step 4: Run and expect PASS.
- [ ] Step 5: Commit `feat: DDPG and SAC agents`.

### Task 3: Training environment wrappers and hand-over bank

**Files:** Create `rl/envs.py`, `rl/handover.py`; Test `tests/test_envs.py`

**Interfaces — Produces:**
- `make_env(config_path=None) -> QubeEnv` (built from the supplied config.json)
- `VoltageClip(env, max_volts=10.0)`: same `reset/step` API, clips the action to ±max_volts/15 before `env.step`
- `swingup_voltage(alpha, alpha_dot) -> float`, the Carter energy law (MU=38, TARGET_ENERGY=0.03, SWING_LIMIT=37.5, m=0.024, l=0.129, g=9.81), *unclipped*
- `generate_bank(n:int, seed:int, catch_deg=30.0) -> dict` of arrays `x (n,4)`, `memory (n,2,2)`, `obs (n,4)`. It runs `QubeEnv(Config(pendulum_limit_deg=180, arm_limit_rad=50.0))` from hanging `[0,0,π+δ,0]`, δ~U(±0.05), and steps with `swingup_voltage(obs[2], obs[3])/15` clipped to [-1,1] until `|obs[2]| < radians(catch_deg)`. Failed swing-ups after 20 s are discarded. The bank is saved with `np.savez`.
- `restore_snapshot(env, snap_x, snap_memory, snap_obs) -> np.ndarray obs`: calls `env.reset(options={'state': snap_x})`, then sets `env.memory`, `env.obs`, `env.first_read=False`, and returns `snap_obs.copy()`.
- `TrainingResetSampler(bank, rng, p_handover=0.6, p_clip=0.5)` with `.reset(env) -> (obs, use_clip: bool)`

- [ ] Step 1: Write tests:
  - `VoltageClip` with action 1.0 gives `info['voltage_applied'] == 10.0`.
  - `generate_bank(5, seed=0)` returns 5 entries, all with |alpha| < 30° and finite values.
  - After `restore_snapshot`, `env.k == 0` and the env is not done. Stepping the zero policy runs until termination or 5,000 steps, not fewer (Review Focus 5).
  - The snapshot `obs` equals the next restored observation.
- [ ] Step 2: Run and expect FAIL.
- [ ] Step 3: Implement.
- [ ] Step 4: Run and expect PASS. Then generate the banks: run `python -m rl.handover --n 2000 --seed 7 --out data/handover_train.npz` and `--n 30 --seed 99 --out data/handover_eval.npz`. Expected output: the count of successful snapshots and the α̇ range at catch.
- [ ] Step 5: Commit `feat: training env wrappers and swing-up hand-over bank` (include the npz files).

### Task 4: Actor export and stdlib forward pass; student_policy

**Files:** Create `rl/export.py`, `rl/pure_policy.py`; Modify `QUBE_RL_student/student_policy.py`; Test `tests/test_export.py`

**Interfaces — Produces:**
- `export_actor(agent, algo:str, path) -> None`. The JSON holds `{algo, obs_scale, layers:[{W:list[list], b:list}], hidden_activation:'relu', output:'tanh_mean'}`. For SAC, only the mean rows of the last layer are exported.
- `PurePolicy(path)` with `.act(obs: sequence of 4 floats) -> float` in [-1,1]
- `student_policy.Policy(algo=None)`. The algo comes from the argument, else env `QUBE_ALGO`, else `'sac'`, and loads `models/<algo>_actor.json`.

- [ ] Step 1: Write tests:
  - For both algos with fresh random agents, the PurePolicy output and `agent.act(obs, explore=False)` differ by at most 1e-5 over 1000 random observations (Review Focus 3).
  - `pure_policy.py` imports only `json`, `math` (check by parsing its imports with `ast`).
  - `Policy(algo='ddpg')` loads a temp-exported model.
- [ ] Step 2: Run and expect FAIL.
- [ ] Step 3: Implement.
- [ ] Step 4: Run and expect PASS. Time `PurePolicy.act` over 10,000 calls and print the mean in µs. If it exceeds 500 µs, stop and switch `actor_hidden` to (32,32) (spec fallback).
- [ ] Step 5: Commit `feat: actor export and stdlib policy`.

### Task 5: Training script and runs

**Files:** Create `QUBE_RL_student/train.py`; Test `tests/test_train_smoke.py`

**Interfaces — Produces:** CLI `python train.py --algo ddpg|sac --seed N --steps N --out runs/<algo>_s<seed> [--theta-weight 0.05] [--gamma 0.999] [--eval-every 25000]`. The run directory gets:
- `config.json` (all hyperparameters, seed, git SHA, torch version)
- `train_log.csv` (step, episode, ep_return, ep_len, reason, losses)
- `eval_log.csv` (step, mean_return, success_rate, mean_survival)
- `best_actor.json`, `final_actor.json`, `checkpoint.pt`
- `--theta-weight` ≠ 0.05 recomputes the reward from obs and the action as `-(dt)*(α²+w·θ²+.002θ̇²+.002α̇²+.01u²) − 10·terminated` (ablation). The env reward is otherwise used unchanged.
- Periodic eval: deterministic, 5 seeds 1000–1004, supplied reset, no clip.

- [ ] Step 1: Write a smoke test that runs `train.py --steps 3000 --eval-every 1500` with warm-up lowered via `--warmup 500` for both algos. It asserts every output file exists and that eval_log has 2 rows.
- [ ] Step 2: Run and expect FAIL.
- [ ] Step 3: Implement. On truncation, reset the env and store `d=0`.
- [ ] Step 4: Run and expect PASS. Commit `feat: training script`.
- [ ] Step 5: Launch the full runs in the background with `--steps 1000000`: ddpg s0–2, sac s0–2, and the ablation sac with `--theta-weight 0.5` on s0–2. Monitor `eval_log.csv`. If either algorithm's success rate at 300k is 0 on every seed, debug before spending the rest of the budget (systematic-debugging). Copy the best seed's `best_actor.json` to `models/<algo>_actor.json` and commit it.

### Task 6: Evaluation and figures

**Files:** Create `QUBE_RL_student/evaluate.py`, `QUBE_RL_student/make_figures.py`; Test `tests/test_evaluate.py`

**Interfaces — Produces:**
- `rollout(controller, seed:int, clip10:bool=False, snapshot=None) -> dict`, which holds arrays `t, theta, theta_dot, alpha, alpha_dot, action, voltage, reward`, plus `reason` and `survival_s`.
- `metrics(traj) -> dict` with `success, survival_s, return, rms_alpha, rms_theta, rms_voltage, max_alpha, max_theta, max_voltage` (angles in degrees).
- CLI `evaluate.py --controllers zero random lqr ddpg sac --seeds 100-129 [--clip10] [--handover data/handover_eval.npz] --out results/<name>`, writing `metrics.csv` (per episode) and `summary.csv` (mean ± std).
- `make_figures.py` writes to `report/figures/`: `training_curves.pdf` (eval return vs step, 3 seeds, both algos), `trajectories.pdf` (α, θ, V for seed 100, all controllers), `ablation.pdf`, `swingup_sim.pdf`, and `report/tables/metrics.tex`.

- [ ] Step 1: Write tests:
  - The zero controller on seed 100 produces `success == False` (slide 23 asks whether active stabilization is needed. If the plant happens to survive, assert only that the metrics are finite and note it).
  - The LQR controller on seed 100 has `success == True`.
  - `metrics` on a hand-built trajectory gives the expected RMS.
- [ ] Step 2: Run and expect FAIL.
- [ ] Step 3: Implement. The random controller uses `np.random.default_rng(seed + 10_000)`.
- [ ] Step 4: Run and expect PASS. Then run the evaluations: `results/main`, `results/clip10`, `results/handover`, and `results/ablation` (sac vs sac_theta0.5). Then run `make_figures.py`.
- [ ] Step 5: Commit `feat: evaluation, results and figures`.

### Task 7: Swing-up hardware client and simulated end-to-end run

**Files:** Create `QUBE_RL_student/rl/modes.py` (stdlib), `QUBE_RL_student/swingup_sim.py`; Modify root `student_client.py`; Copy `rl/pure_policy.py`, `rl/modes.py` and `models/*.json` to root `client_models/` + root; Test `tests/test_client.py`

**Interfaces — Produces:**
- `ModeController(policy, catch_deg=30.0, fall_deg=45.0, authority=1.0, reswing=False)` with `.step(theta, theta_dot, alpha, alpha_dot, voltage_limit) -> (voltage: float, mode: str)`. The modes are `'swing'|'balance'|'fallen'`. Swing uses `swingup_voltage`, a stdlib copy duplicated in modes.py. All outputs are clipped to ±voltage_limit.
- `student_client.py --algo ddpg|sac [--authority A] [--catch-deg D] [--reswing] [--duration S]`. It keeps the existing `QubeConnection` loop and exception handling, prints the measured inference time at start-up, and writes `student_run_<algo>_<timestamp>.csv` with columns `client_elapsed_s, sample_id, server_time_s, theta, theta_dot, alpha, alpha_dot, mode, action, voltage_sent, applied_voltage, voltage_limit, new_sample`.
- `swingup_sim.py --algo X --seed N` runs `ModeController` in `QubeEnv(Config(pendulum_limit_deg=180, arm_limit_rad=50.0))` from hanging for 20 s and saves the trajectory to `results/swingup/<algo>_s<N>.csv`.

- [ ] Step 1: Write tests:
  - |α|=170° → mode 'swing'. |α|=20° → 'balance'. Then |α|=50° → 'fallen' with voltage 0. With `reswing=True` it goes back to 'swing' (Review Focus 1).
  - The voltage never exceeds `voltage_limit` when the limit changes from 15 to 10 between calls (Review Focus 4).
  - A fake `QubeConnection` (monkeypatched) with 50 canned states makes `student_client.main(['--algo','sac','--duration','0.2'])` send finite voltages and write a CSV.
- [ ] Step 2: Run and expect FAIL.
- [ ] Step 3: Implement. In `student_client.py` the policy input is `state['theta'], state['theta_dot'], state['alpha'], state['alpha_dot']`.
- [ ] Step 4: Run and expect PASS. Then run `swingup_sim.py` for both algos on seeds 0–4. Expect the balance mode to hold to the end of 20 s in most runs; report the actual count.
- [ ] Step 5: Commit `feat: swing-up hardware client and simulated end-to-end run`.

### Task 8: Hardware comparison script

**Files:** Create `QUBE_RL_student/compare_hardware.py`; Test `tests/test_compare.py`

**Interfaces — Produces:** `compare_hardware.py --csv student_run_*.csv --algo X --out report/figures/hw_vs_sim.pdf`. It finds the first BALANCE row and builds a sim snapshot from that row's `(theta, theta_dot, alpha, alpha_dot)` as the state, with warm estimator memory. It replays the policy for the same duration and plots α, θ and V overlaid.

- [ ] Step 1: Write the test. Feed it a CSV produced by `swingup_sim.py` (in the same column format as the client CSV) and assert that the output PDF is created.
- [ ] Step 2: Run and expect FAIL.
- [ ] Step 3: Implement it. `swingup_sim.py` must write the same columns as the client.
- [ ] Step 4: Run and expect PASS.
- [ ] Step 5: Commit.

### Task 9: LaTeX report and README

**Files:** Create `report/main.tex`, `report/refs.bib`; Modify `QUBE_RL_student/README.md` (append a "Student solution" section); Create `QUBE_RL_student/requirements-train.txt` (`torch>=2.11`, `matplotlib`, `pandas`, `pytest`)

- [ ] Step 1: Write `main.tex`: article, 11pt, 1-inch margins, 5 pages max including figures, two-column not required. Sections:
  1. Problem & MDP (state, action, Ts, reward, termination vs truncation)
  2. Algorithms (DDPG and SAC equations, TD targets with the `(1−d)` mask)
  3. Implementation (networks, normalization, replay, training variation, export, stdlib deployment)
  4. Experiments (training curves, `metrics.tex` table, trajectories, 10 V and hand-over evals)
  5. Reward ablation (θ weight)
  6. Swing-up integration & sim-to-hardware (checklist from slide 26, procedure, `hw_vs_sim` placeholder figure if no hardware data)
  7. Conclusion

  Every number comes from `results/*/summary.csv`. None are hand-typed beyond what the table generator writes.
- [ ] Step 2: Verify it by reporting the page estimate (no local LaTeX). If `tectonic` can be pip/choco-installed without admin, compile and check that it is ≤5 pages. Otherwise state that it is uncompiled.
- [ ] Step 3: Commit `docs: final report and README`.
