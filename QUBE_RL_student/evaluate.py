"""Frozen-controller evaluation across loop delays (deterministic, fixed starts).

    python evaluate.py --controllers baseline sac_delay_s0=runs/sac_delay_s0/best_actor.json ... \\
        --delays-ms 0 10 20 30 40 50 60 --seeds 100-129 --out results/sweep

Each controller runs through the simulated rig (rl/rig.py: helper velocity
estimate, latched 15 V -> 10 V limit, loop delay) from the same swing-up start
for a given seed. `baseline` is the retuned energy swing-up + LQR; LABEL=PATH
loads an exported SAC actor. Labels ending in _s<N> are training seeds of one
group and are pooled in summary.csv.

Writes metrics.csv (one row per controller, delay and seed), summary.csv (per
group and delay), summary_per_seed.csv (per controller and delay) and
traj_<label>_<delay>ms.csv for the first seed.
"""
import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from rl.controllers import BASELINE, BaselineController, SacController
from rl.episode import episode_metrics, run_episode
from rl.pure_policy import PurePolicy

METRICS = ['success', 'time_to_upright_s', 'rms_alpha_last5_deg', 'rms_voltage', 'max_theta_deg']


def group_label(label):
    return re.sub(r'_s\d+$', '', label)


def parse_seeds(text):
    lo, _, hi = text.partition('-')
    return list(range(int(lo), int(hi or lo) + 1))


def parse_controllers(items):
    specs = []
    for item in items:
        label, sep, path = item.partition('=')
        if not sep and label != 'baseline':
            raise ValueError(f'{item!r}: use baseline or LABEL=path/to/actor.json')
        specs.append((label, path or None))
    return specs


def make_controller(spec):
    label, path = spec
    if path is None:
        return BaselineController(**BASELINE)
    meta = json.loads(Path(path).read_text()).get('meta', {})
    return SacController(PurePolicy(path), period=meta.get('period', 10), history=meta.get('history', 2))


def _run(job):
    spec, delay_ms, seeds, duration = job
    ctrl = make_controller(spec)
    records, first = [], None
    for seed in seeds:
        traj = run_episode(ctrl, seed, delay_ms // 2, duration)
        records.append(dict(controller=spec[0], group=group_label(spec[0]), seed=seed, delay_ms=delay_ms,
                            **episode_metrics(traj)))
        if first is None:
            first = pd.DataFrame({k: v for k, v in traj.items() if hasattr(v, 'shape')})
    return spec[0], delay_ms, records, first


def summarize(df, by):
    g = df.assign(success=df.success.astype(float)).groupby(by, sort=False)
    out = g[METRICS].mean()
    std = g[METRICS].std(ddof=0).add_suffix('_std')
    counts = g.agg(n_success=('success', 'sum'), n=('success', 'size'))
    return pd.concat([out, std, counts], axis=1).reset_index()


def select_actor(per_seed, group='sac_delay', max_delay_ms=40):
    df = per_seed[(per_seed.controller.map(group_label) == group) & (per_seed.delay_ms <= max_delay_ms)]
    score = df.groupby('controller').agg(success=('success', 'mean'), t_up=('time_to_upright_s', 'mean'))
    return score.sort_values(['success', 't_up'], ascending=[False, True]).index[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--controllers', nargs='+', required=True)
    ap.add_argument('--delays-ms', nargs='+', type=int, default=[0, 10, 20, 30, 40, 50, 60])
    ap.add_argument('--seeds', default='100-129')
    ap.add_argument('--duration', type=float, default=None)
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    if any(d < 0 or d % 2 for d in args.delays_ms):
        ap.error('--delays-ms must be non-negative multiples of 2 (the rig step is 2 ms)')
    try:
        specs = parse_controllers(args.controllers)
    except ValueError as error:
        ap.error(str(error))
    seeds = parse_seeds(args.seeds)
    jobs = [(spec, d, seeds, args.duration) for spec in specs for d in args.delays_ms]
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(_run, jobs))
    else:
        results = [_run(job) for job in jobs]

    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for label, delay_ms, recs, first in results:
        records += recs
        first.to_csv(args.out / f'traj_{label}_{delay_ms}ms.csv', index=False)
    df = pd.DataFrame(records)
    df.to_csv(args.out / 'metrics.csv', index=False)
    summary = summarize(df, ['group', 'delay_ms'])
    summary.to_csv(args.out / 'summary.csv', index=False)
    summarize(df, ['controller', 'delay_ms']).to_csv(args.out / 'summary_per_seed.csv', index=False)
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(summary[['group', 'delay_ms', 'success', 'n_success', 'n', 'time_to_upright_s']].round(3)
              .to_string(index=False))


if __name__ == '__main__':
    main()
