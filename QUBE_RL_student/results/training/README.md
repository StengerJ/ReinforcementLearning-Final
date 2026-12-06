# Training logs (archive of `runs/`)

`eval_log.csv` (deterministic evaluation every 25k environment steps: step, mean return,
success rate, mean survival, wall-clock seconds) and `config.json` (all hyper-parameters,
seed, git SHA) for every training run in the report. Checkpoints and per-episode logs stay
in the git-ignored `runs/`.

| Folder | Runs |
|---|---|
| `ddpg_s*`, `sac_s*` | final runs: action repeat 10, catch box, 300k steps |
| `sac_theta0.5_s*` | reward ablation (theta weight 0.5) |
| `wide/` | design revision 2: wide catch box, 400k steps |
| `k1_baseline/`, `diag/` | first-round runs (action repeat 1 vs 5 vs 10), trained **before** the catch-box velocity-filter fix |
