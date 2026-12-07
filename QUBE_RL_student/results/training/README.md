# Training logs (archive of `runs/`)

For each report run: `config.json` (all hyper-parameters, reward weights, seed),
`eval_log.csv` (deterministic evaluation on seeds 1000-1004 every 25k decisions:
step, delay_ms, mean return, success rate, wall-clock seconds) and `train_log.csv`
(one row per training episode). Checkpoints stay in the git-ignored `runs/`; the
deployed one is copied to `models/`.

| Folder | Runs |
|---|---|
| `sac_nodelay_s{0,1,2}` | SAC trained with no loop delay, 300k decisions (20 ms each) |
| `sac_delay_s{0,1,2}` | SAC trained with a random 0-40 ms loop delay per episode, 300k decisions |

`pilots.md` records the short reward pilots that fixed the reward before these runs.
