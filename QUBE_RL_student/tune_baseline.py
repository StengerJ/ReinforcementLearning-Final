"""Retune the energy swing-up of the baseline so LQR can catch the pendulum.

    python tune_baseline.py --seeds 2000-2029 --out results/baseline_tuning.csv

Grid over (target_energy, mu, swing_limit) on the selection start seeds only
(never the test seeds 100-129). Each combination is scored at 0, 2 and 4 ms of
loop delay. Ranking: success at 0 ms, then the worst success over those three
delays (so the pick is not a knife edge that only works at exactly 0 ms), then
the mean time to upright at 0 ms. Writes every combination, best first.
"""
import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from rl.controllers import CARTER, BaselineController
from rl.episode import episode_metrics, run_episode

GRID = dict(target_energy=[0.005, 0.0075, 0.01, 0.015, 0.02, 0.03], mu=[10.0, 20.0, 38.0],
            swing_limit=[5.0, 10.0, 37.5])


def parse_seeds(text):
    lo, _, hi = text.partition('-')
    return list(range(int(lo), int(hi or lo) + 1))


ROBUST_DELAYS_MS = (0, 2, 4)


def score(args):
    params, seeds = args
    out = dict(params, carter=params == CARTER, n=len(seeds))
    for ms in ROBUST_DELAYS_MS:
        rows = [episode_metrics(run_episode(BaselineController(**params), s, ms // 2)) for s in seeds]
        out[f'success_{ms}ms'] = float(np.mean([r['success'] for r in rows]))
        if ms == 0:
            t_up = [r['time_to_upright_s'] for r in rows if r['success']]
            out['mean_time_to_upright_s'] = float(np.mean(t_up)) if t_up else float('nan')
    out['robust_success'] = min(out[f'success_{ms}ms'] for ms in ROBUST_DELAYS_MS)
    return out


def rank_rows(df):
    return df.sort_values(['success_0ms', 'robust_success', 'mean_time_to_upright_s'],
                          ascending=[False, False, True], na_position='last')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', default='2000-2029')
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    seeds = parse_seeds(args.seeds)
    combos = [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]
    jobs = [(c, seeds) for c in combos]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(score, jobs))
    df = rank_rows(pd.DataFrame(rows))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.head(10).to_string(index=False))
    print('Carter (supplied):')
    print(df[df.carter].to_string(index=False))


if __name__ == '__main__':
    main()
