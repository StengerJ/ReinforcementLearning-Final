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


def test_repeat_step_accumulates_discounted_reward():
    sys.path.insert(0, str(ROOT))
    from train import repeat_step
    from rl.envs import make_env
    e1, e2 = make_env(), make_env()
    e1.reset(seed=5)
    e2.reset(seed=5)
    obs, R, term, trunc, info, n, t_prev = repeat_step(e1, 0.2, k=4, gamma=0.9, prev_time=0.0, theta_weight=0.05)
    rs = [e2.step(0.2)[1] for _ in range(4)]
    assert n == 4 and not term
    assert R == pytest.approx(sum(r * 0.9 ** i for i, r in enumerate(rs)))
    assert np.array_equal(obs, e2.obs)


def test_repeat_step_stops_at_termination():
    sys.path.insert(0, str(ROOT))
    from train import repeat_step
    from rl.envs import make_env
    env = make_env()
    env.reset(seed=5)
    obs, R, term, trunc, info, n, _ = repeat_step(env, 1.0, k=100000, gamma=0.999, prev_time=0.0, theta_weight=0.05)
    assert term and n < 100000 and R < -9.0


def test_catch_box_flag_reaches_config_and_sampler(tmp_path, monkeypatch):
    import train
    seen = {}
    real = train.TrainingResetSampler

    def spy(rng, **kw):
        seen.update(kw)
        return real(rng, **kw)

    monkeypatch.setattr(train, 'TrainingResetSampler', spy)
    out = tmp_path / 'wide'
    train.main(['--algo', 'ddpg', '--steps', '200', '--warmup', '100', '--eval-every', '100000',
                '--catch-box', '2.5', '4', '0.35', '12', '--device', 'cpu', '--out', str(out)])
    assert list(seen['box']) == [2.5, 4.0, 0.35, 12.0]
    assert json.loads((out / 'config.json').read_text())['catch_box'] == [2.5, 4.0, 0.35, 12.0]


def test_action_repeat_must_divide_episode_length(tmp_path, capsys):
    import train
    with pytest.raises(SystemExit):
        train.main(['--algo', 'ddpg', '--steps', '100', '--action-repeat', '3', '--device', 'cpu',
                    '--out', str(tmp_path / 'x')])
    assert '--action-repeat must divide' in capsys.readouterr().err
    assert not (tmp_path / 'x').exists()
