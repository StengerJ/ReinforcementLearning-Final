import numpy as np
import torch

from rl.common import OBS_SCALE, ReplayBuffer, mlp, soft_update


def test_obs_scale_values():
    assert np.allclose(OBS_SCALE, [1.0, 10.0, 0.3, 10.0])


def test_buffer_wraps_and_overwrites_oldest():
    buf = ReplayBuffer(capacity=10)
    for i in range(15):
        buf.add(np.full(4, i), [0.0], float(i), np.zeros(4), False)
    assert len(buf) == 10
    # entries 0..4 overwritten by 10..14
    assert set(buf.rew[:, 0].astype(int)) == set(range(5, 15))


def test_sample_shapes_and_keys():
    buf = ReplayBuffer(capacity=100)
    for i in range(50):
        buf.add(np.random.randn(4), [0.5], -1.0, np.random.randn(4), i % 7 == 0)
    b = buf.sample(32, torch.device('cpu'))
    assert b['obs'].shape == (32, 4)
    assert b['act'].shape == (32, 1)
    assert b['rew'].shape == (32, 1)
    assert b['obs2'].shape == (32, 4)
    assert b['done'].shape == (32, 1)
    assert all(t.dtype == torch.float32 for t in b.values())


def test_soft_update_extremes():
    src, tgt = mlp(4, 1, (8,)), mlp(4, 1, (8,))
    before = [p.clone() for p in tgt.parameters()]
    soft_update(tgt, src, 0.0)
    assert all(torch.equal(a, b) for a, b in zip(before, tgt.parameters()))
    soft_update(tgt, src, 1.0)
    assert all(torch.allclose(a, b) for a, b in zip(src.parameters(), tgt.parameters()))


def test_mlp_shape():
    net = mlp(5, 1, (16, 16))
    assert net(torch.zeros(3, 5)).shape == (3, 1)
