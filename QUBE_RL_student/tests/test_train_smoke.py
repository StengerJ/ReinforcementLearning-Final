import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('algo', ['ddpg', 'sac'])
def test_train_smoke_writes_all_outputs(algo, tmp_path):
    out = tmp_path / f'{algo}_s0'
    cmd = [sys.executable, str(ROOT / 'train.py'), '--algo', algo, '--seed', '0', '--steps', '3000',
           '--eval-every', '1500', '--warmup', '500', '--eval-episodes', '1', '--eval-duration', '0.5',
           '--out', str(out), '--device', 'cpu']
    subprocess.run(cmd, check=True, cwd=ROOT, timeout=600)
    for name in ('config.json', 'train_log.csv', 'eval_log.csv', 'best_actor.json',
                 'final_actor.json', 'checkpoint.pt'):
        assert (out / name).exists(), name
    with open(out / 'eval_log.csv') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    cfg = json.loads((out / 'config.json').read_text())
    assert cfg['algo'] == algo and cfg['gamma'] == 0.999 and cfg['seed'] == 0


def test_ablation_reward_matches_supplied_when_weight_default():
    sys.path.insert(0, str(ROOT))
    from train import shaped_reward
    from rl.envs import make_env
    env = make_env()
    obs, info = env.reset(seed=3)
    prev_t = info['time_s']
    for _ in range(50):
        obs, r, term, trunc, info = env.step(0.3)
        r2 = shaped_reward(obs, info, term, prev_t, theta_weight=0.05)
        prev_t = info['time_s']
        assert r2 == pytest.approx(r, rel=1e-9, abs=1e-12)
    obs, r, term, trunc, info = env.step(0.3)
    assert shaped_reward(obs, info, term, prev_t, theta_weight=0.5) <= r
