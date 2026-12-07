"""Train SAC to swing up and balance the QUBE, with or without random loop delay.

    python train.py --seed 0 --steps 300000 --delay-max-ms 0  --out runs/sac_nodelay_s0
    python train.py --seed 0 --steps 300000 --delay-max-ms 40 --out runs/sac_delay_s0

--steps counts decisions (one every --period rig steps of 2 ms, so 20 ms by
default). Each episode starts near hanging down and draws its delay uniformly
from {0, 2, ..., delay-max-ms} ms (rl/swingup_env.py). The bootstrap mask uses
`terminated` only; time-limit truncation bootstraps.

Every --eval-every decisions the deterministic policy runs on held-out starts
1000.. at delay 0 and at delay-max-ms; the actor with the best mean success (then mean
return) over both is kept as best_actor.json, with best_checkpoint.pt.
"""
import argparse
import csv
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from rl.common import ReplayBuffer, get_device, set_seed
from rl.controllers import FEATURE_SCALE
from rl.episode import episode_metrics
from rl.export import export_actor
from rl.sac import SACAgent
from rl.swingup_env import DEFAULT_REWARD, SwingUpEnv

EVAL_SEEDS_START = 1000   # held out from selection (2000-) and test (100-129) starts


def parse_reward(items):
    out = {}
    for item in items or []:
        key, sep, value = item.partition('=')
        if not sep or key not in DEFAULT_REWARD:
            raise argparse.ArgumentTypeError(f'bad --reward item {item!r}; keys: {sorted(DEFAULT_REWARD)}')
        out[key] = float(value)
    return out


def feature_spec(history):
    order = ['theta', 'theta_dot', 'sin_alpha', 'cos_alpha', 'alpha_dot'] + [f'action_{i + 1}' for i in range(history)]
    return order, FEATURE_SCALE[:5] + [1.0] * history


def evaluate(agent, env, episodes, delay_steps):
    """Deterministic rollouts; returns (mean return, success rate)."""
    returns, wins = [], []
    for i in range(episodes):
        obs = env.reset(seed=EVAL_SEEDS_START + i, delay_steps=delay_steps)
        total, t, alphas, thetas, volts = 0.0, [], [], [], []
        while True:
            obs, r, term, trunc, info = env.step(agent.act(obs, explore=False))
            total += r
            alphas += info['alphas']
            thetas += info['thetas']
            volts += info['applied_voltages']
            if term or trunc:
                break
        n = len(alphas)
        trace = dict(t=np.arange(n) * env.rig.ts, alpha=np.array(alphas), theta=np.array(thetas),
                     voltage_applied=np.array(volts), reason=info['reason'])
        returns.append(total)
        wins.append(episode_metrics(trace)['success'])
    return float(np.mean(returns)), float(np.mean(wins))


def selection_key(scores):
    """(mean success, mean return) over the eval delays: a spinner that collects
    reward without ever holding the pendulum upright never beats a balancer."""
    returns, successes = zip(*scores)
    return float(np.mean(successes)), float(np.mean(returns))


def git_sha():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=300_000, help='decisions')
    ap.add_argument('--delay-max-ms', type=int, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--gamma', type=float, default=0.99, help='per decision')
    ap.add_argument('--tau', type=float, default=0.005)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--buffer', type=int, default=1_000_000)
    ap.add_argument('--warmup', type=int, default=10_000, help='decisions of uniform random actions')
    ap.add_argument('--period', type=int, default=10, help='rig steps (2 ms) per decision')
    ap.add_argument('--history', type=int, default=2, help='previous actions in the observation')
    ap.add_argument('--reward', nargs='*', default=[], metavar='KEY=VAL')
    ap.add_argument('--eval-every', type=int, default=25_000)
    ap.add_argument('--eval-episodes', type=int, default=5)
    ap.add_argument('--eval-duration', type=float, default=10.0)
    ap.add_argument('--episode-duration', type=float, default=10.0)
    ap.add_argument('--device', default=None)
    ap.add_argument('--threads', type=int, default=None, help='torch CPU threads (1 for parallel runs)')
    args = ap.parse_args(argv)
    if args.delay_max_ms < 0 or args.delay_max_ms % 2:
        ap.error('--delay-max-ms must be a non-negative multiple of 2 (the rig step is 2 ms)')
    if args.history != 2:
        ap.error('--history other than 2 needs a matching SacController/FEATURE_ORDER')
    try:
        reward = dict(DEFAULT_REWARD, **parse_reward(args.reward))
    except argparse.ArgumentTypeError as error:
        ap.error(str(error))

    if args.threads:
        torch.set_num_threads(args.threads)
    set_seed(args.seed)
    device = torch.device(args.device) if args.device else get_device()
    d_max = args.delay_max_ms // 2
    order, scale = feature_spec(args.history)
    agent = SACAgent(device, gamma=args.gamma, tau=args.tau, lr=args.lr, obs_dim=len(order),
                     obs_scale=scale, obs_order=order)
    env = SwingUpEnv(d_max, args.period, args.history, reward, np.random.default_rng(args.seed),
                     duration=args.episode_duration)
    eval_env = SwingUpEnv(d_max, args.period, args.history, reward, duration=args.eval_duration)
    eval_delays = sorted({0, d_max})

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    meta_base = dict(seed=args.seed, period=args.period, history=args.history, delay_max_ms=args.delay_max_ms)
    config = dict(vars(args), out=str(out), reward=reward, device=str(device), torch=torch.__version__,
                  numpy=np.__version__, git_sha=git_sha(), actor_hidden=[64, 64], critic_hidden=[256, 256],
                  eval_seeds=[EVAL_SEEDS_START + i for i in range(args.eval_episodes)],
                  eval_delays_ms=[2 * d for d in eval_delays])
    (out / 'config.json').write_text(json.dumps(config, indent=2))

    buffer = ReplayBuffer(args.buffer, obs_dim=len(order))
    train_f, eval_f = open(out / 'train_log.csv', 'w', newline=''), open(out / 'eval_log.csv', 'w', newline='')
    train_w, eval_w = csv.writer(train_f), csv.writer(eval_f)
    train_w.writerow(['step', 'episode', 'return', 'length', 'reason', 'delay_ms', 'critic_loss', 'actor_loss',
                      'alpha_ent', 'wall_s'])
    eval_w.writerow(['step', 'delay_ms', 'mean_return', 'success_rate', 'wall_s'])

    obs = env.reset()
    ep, ep_ret, ep_len, best, losses = 0, 0.0, 0, (-math.inf, -math.inf), {}
    t0, next_eval = time.time(), args.eval_every
    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            action = float(np.random.uniform(-1.0, 1.0))
        else:
            action = agent.act(obs, explore=True)
        obs2, r, terminated, truncated, info = env.step(action)
        buffer.add(obs, [action], r, obs2, terminated)        # d = terminated only
        ep_ret += r
        ep_len += 1
        obs = obs2
        if step > args.warmup and len(buffer) >= args.batch:
            losses = agent.update(buffer.sample(args.batch, device))
        if terminated or truncated:
            train_w.writerow([step, ep, ep_ret, ep_len, info['reason'], 2 * env.delay_steps,
                              losses.get('critic_loss', ''), losses.get('actor_loss', ''),
                              losses.get('alpha_ent', ''), round(time.time() - t0, 1)])
            ep, ep_ret, ep_len = ep + 1, 0.0, 0
            obs = env.reset()
        if step >= next_eval:
            next_eval += args.eval_every
            scores = []
            for d in eval_delays:
                mean_ret, success = evaluate(agent, eval_env, args.eval_episodes, d)
                scores.append((mean_ret, success))
                eval_w.writerow([step, 2 * d, mean_ret, success, round(time.time() - t0, 1)])
                print(f'[s{args.seed} dmax {args.delay_max_ms} ms] step {step} delay {2 * d} ms: '
                      f'return {mean_ret:.3f} success {success:.2f} ({time.time() - t0:.0f}s)', flush=True)
            eval_f.flush()
            train_f.flush()
            key = selection_key(scores)
            if key > best:
                best = key
                export_actor(agent, out / 'best_actor.json',
                             dict(meta_base, step=step, eval_success=key[0], eval_return=key[1]))
                torch.save(dict(agent=agent.state_dict(), step=step), out / 'best_checkpoint.pt')
            torch.save(dict(agent=agent.state_dict(), step=step), out / 'checkpoint.pt')

    export_actor(agent, out / 'final_actor.json', dict(meta_base, step=args.steps))
    torch.save(dict(agent=agent.state_dict(), step=args.steps), out / 'checkpoint.pt')
    if not (out / 'best_actor.json').exists():
        export_actor(agent, out / 'best_actor.json', dict(meta_base, step=args.steps))
        torch.save(dict(agent=agent.state_dict(), step=args.steps), out / 'best_checkpoint.pt')
    train_f.close()
    eval_f.close()


if __name__ == '__main__':
    main()
