import csv
import json

import pytest

import train
from rl.controllers import FEATURE_ORDER

FAST = ['--warmup', '200', '--eval-every', '300', '--eval-episodes', '1', '--eval-duration', '0.2',
        '--episode-duration', '0.6', '--batch', '32', '--device', 'cpu', '--threads', '1']


def rows(path):
    with open(path) as handle:
        return list(csv.DictReader(handle))


def test_train_smoke_writes_all_outputs(tmp_path):
    out = tmp_path / 'run'
    train.main(['--seed', '0', '--steps', '600', '--delay-max-ms', '0', '--out', str(out)] + FAST)
    for name in ('config.json', 'train_log.csv', 'eval_log.csv', 'best_actor.json',
                 'final_actor.json', 'checkpoint.pt'):
        assert (out / name).exists(), name
    cfg = json.loads((out / 'config.json').read_text())
    assert cfg['delay_max_ms'] == 0 and cfg['reward']['bonus'] == 1.0 and cfg['gamma'] == 0.99
    ev = rows(out / 'eval_log.csv')
    assert [r['step'] for r in ev] == ['300', '300', '600', '600']      # d=0 and d=max (both 0 here)
    assert set(ev[0]) == {'step', 'delay_ms', 'mean_return', 'success_rate', 'wall_s'}


def test_delay_flag_reaches_env(tmp_path):
    out = tmp_path / 'run'
    train.main(['--seed', '1', '--steps', '900', '--delay-max-ms', '40', '--out', str(out)] + FAST)
    delays = {int(r['delay_ms']) for r in rows(out / 'train_log.csv')}
    assert delays <= set(range(0, 41, 2)) and delays != {0}
    assert {int(r['delay_ms']) for r in rows(out / 'eval_log.csv')} == {0, 40}


def test_delay_ms_must_be_even(tmp_path, capsys):
    with pytest.raises(SystemExit):
        train.main(['--steps', '10', '--delay-max-ms', '5', '--out', str(tmp_path / 'x')])
    assert 'multiple of 2' in capsys.readouterr().err
    assert not (tmp_path / 'x').exists()


def test_reward_override_is_recorded(tmp_path):
    out = tmp_path / 'run'
    train.main(['--steps', '300', '--delay-max-ms', '0', '--reward', 'bonus=0.5', 'w_u=0.1',
                '--out', str(out)] + FAST)
    cfg = json.loads((out / 'config.json').read_text())
    assert cfg['reward']['bonus'] == 0.5 and cfg['reward']['w_u'] == 0.1


def test_exported_actor_has_feature_order(tmp_path):
    out = tmp_path / 'run'
    train.main(['--steps', '300', '--delay-max-ms', '0', '--out', str(out)] + FAST)
    doc = json.loads((out / 'best_actor.json').read_text())
    assert doc['obs_order'] == FEATURE_ORDER
    assert doc['meta']['period'] == 10 and doc['meta']['history'] == 2
