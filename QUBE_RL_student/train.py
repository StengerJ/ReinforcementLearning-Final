"""Train a DDPG or SAC balance policy in the supplied QUBE simulator.

    python train.py --algo sac  --seed 0 --steps 1000000 --out runs/sac_s0
    python train.py --algo ddpg --seed 0 --steps 1000000 --out runs/ddpg_s0

The plant, observation and action scaling are the supplied ones. Training-only
choices (documented in the report): a mix of supplied resets and catch-box
starts, and half the episodes under the hardware's +/-10 V clip. The bootstrap
mask uses `terminated` only; time-limit truncation bootstraps.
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

from qube_sim import wrap
from rl.common import ReplayBuffer, get_device, set_seed
from rl.ddpg import DDPGAgent
from rl.envs import VoltageClip, make_env
from rl.export import export_actor
from rl.handover import CATCH_BOX, TrainingResetSampler
from rl.sac import SACAgent

AGENTS = {'ddpg': DDPGAgent, 'sac': SACAgent}
EVAL_SEEDS_START = 1000  # held out from the final evaluation seeds 100-129


def shaped_reward(obs, info, terminated, prev_time, theta_weight=0.05, failure_penalty=10.0):
    """Supplied reward with an adjustable theta weight (reward ablation).

    With theta_weight=0.05 this reproduces the environment reward exactly.
    """
    dt = info['time_s'] - prev_time
    u = info['voltage_applied'] / 15.0
    alpha = wrap(obs[2])
    cost = alpha ** 2 + theta_weight * obs[0] ** 2 + .002 * obs[1] ** 2 + .002 * obs[3] ** 2 + .01 * u * u
    return -dt * float(cost) - (failure_penalty if terminated else 0.0)


def repeat_step(env, action, k, gamma, prev_time, theta_weight):
    """Hold `action` for up to k control periods (2 ms each).

    Returns the k-step discounted training reward sum_i gamma^i r_i, stopping
    early on termination/truncation. info['env_reward_sum'] is the undiscounted
    supplied reward over the same steps (for logging).
    """
    shaped = not math.isclose(theta_weight, 0.05)
    R, env_sum, n = 0.0, 0.0, 0
    while True:
        obs, reward, terminated, truncated, info = env.step(action)
        r = shaped_reward(obs, info, terminated, prev_time, theta_weight) if shaped else reward
        prev_time = info['time_s']
        R += (gamma ** n) * r
        env_sum += reward
        n += 1
        if terminated or truncated or n >= k:
            break
    info['env_reward_sum'] = env_sum
    return obs, R, terminated, truncated, info, n, prev_time


def evaluate(agent, episodes, duration):
    """Deterministic policy on fixed held-out seeds, supplied reset, no clip."""
    returns, successes, survival = [], [], []
    for i in range(episodes):
        env = make_env(duration=duration)
        obs, _ = env.reset(seed=EVAL_SEEDS_START + i)
        total = 0.0
        while True:
            obs, r, term, trunc, info = env.step(agent.act(obs, explore=False))
            total += r
            if term or trunc:
                break
        returns.append(total)
        successes.append(float(trunc))
        survival.append(env.elapsed)
    return float(np.mean(returns)), float(np.mean(successes)), float(np.mean(survival))


def git_sha():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--algo', choices=sorted(AGENTS), required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=1_000_000)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--gamma', type=float, default=0.999)
    ap.add_argument('--tau', type=float, default=0.005)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--buffer', type=int, default=1_000_000)
    ap.add_argument('--warmup', type=int, default=10_000)
    ap.add_argument('--noise-std', type=float, default=0.1, help='DDPG Gaussian exploration std')
    ap.add_argument('--action-repeat', type=int, default=1,
                    help='hold each agent action for k control periods during training (gamma per period)')
    ap.add_argument('--theta-weight', type=float, default=0.05, help='reward ablation; 0.05 = supplied')
    ap.add_argument('--p-catch', type=float, default=0.5)
    ap.add_argument('--p-clip', type=float, default=0.5)
    ap.add_argument('--catch-box', type=float, nargs=4, default=[float(v) for v in CATCH_BOX],
                    metavar=('TH', 'THD', 'AL', 'ALD'),
                    help='half-widths of catch-box starts [theta, theta_dot, alpha, alpha_dot]')
    ap.add_argument('--eval-every', type=int, default=25_000)
    ap.add_argument('--eval-episodes', type=int, default=5)
    ap.add_argument('--eval-duration', type=float, default=10.0)
    ap.add_argument('--device', default=None)
    ap.add_argument('--threads', type=int, default=None, help='torch CPU threads (1 for parallel runs)')
    args = ap.parse_args(argv)
    episode_steps = round(make_env().config.duration / make_env().config.ts)
    if args.action_repeat < 1 or episode_steps % args.action_repeat:
        # A chunk cut short by truncation would bootstrap with gamma**k instead of gamma**n.
        ap.error(f'--action-repeat must divide the episode length ({episode_steps} steps)')

    if args.threads:
        torch.set_num_threads(args.threads)
    set_seed(args.seed)
    device = torch.device(args.device) if args.device else get_device()
    k = args.action_repeat
    # The agent's discount is per decision: gamma_step ** k keeps the same horizon in seconds.
    kw = dict(gamma=args.gamma ** k, tau=args.tau, lr=args.lr)
    if args.algo == 'ddpg':
        kw['noise_std'] = args.noise_std
    agent = AGENTS[args.algo](device, **kw)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    config = dict(vars(args), out=str(out), device=str(device), torch=torch.__version__,
                  numpy=np.__version__, git_sha=git_sha(), actor_hidden=[64, 64],
                  critic_hidden=[256, 256], eval_seeds=[EVAL_SEEDS_START + i for i in range(args.eval_episodes)])
    (out / 'config.json').write_text(json.dumps(config, indent=2))

    base_env = make_env()
    clipped_env = VoltageClip(base_env, 10.0)
    sampler = TrainingResetSampler(np.random.default_rng(args.seed), p_catch=args.p_catch, p_clip=args.p_clip,
                                   box=np.array(args.catch_box))
    buffer = ReplayBuffer(args.buffer)

    train_f = open(out / 'train_log.csv', 'w', newline='')
    eval_f = open(out / 'eval_log.csv', 'w', newline='')
    train_w = csv.writer(train_f)
    eval_w = csv.writer(eval_f)
    train_w.writerow(['step', 'episode', 'env_return', 'train_return', 'length', 'reason', 'clip10',
                      'critic_loss', 'actor_loss', 'alpha_ent', 'wall_s'])
    eval_w.writerow(['step', 'mean_return', 'success_rate', 'mean_survival_s', 'wall_s'])

    obs, use_clip = sampler.reset(base_env)
    env = clipped_env if use_clip else base_env
    prev_t, ep, ep_ret, ep_train_ret, ep_len = 0.0, 0, 0.0, 0.0, 0
    best = -math.inf
    losses = {}
    t0 = time.time()
    step, next_eval = 0, args.eval_every
    while step < args.steps:
        if step < args.warmup:
            action = float(np.random.uniform(-1.0, 1.0))
        else:
            action = agent.act(obs, explore=True)
        obs2, train_r, terminated, truncated, info, n, prev_t = repeat_step(
            env, action, k, args.gamma, prev_t, args.theta_weight)
        buffer.add(obs, [action], train_r, obs2, terminated)   # d = terminated only
        step += n
        ep_ret += info['env_reward_sum']
        ep_train_ret += train_r
        ep_len += n
        obs = obs2

        if step > args.warmup and len(buffer) >= args.batch:
            losses = agent.update(buffer.sample(args.batch, device))

        if terminated or truncated:
            train_w.writerow([step, ep, ep_ret, ep_train_ret, ep_len, info['reason'], int(use_clip),
                              losses.get('critic_loss', ''), losses.get('actor_loss', ''),
                              losses.get('alpha_ent', ''), round(time.time() - t0, 1)])
            ep += 1
            obs, use_clip = sampler.reset(base_env)
            env = clipped_env if use_clip else base_env
            prev_t, ep_ret, ep_train_ret, ep_len = 0.0, 0.0, 0.0, 0

        if step >= next_eval:
            next_eval += args.eval_every
            mean_ret, success, surv = evaluate(agent, args.eval_episodes, args.eval_duration)
            eval_w.writerow([step, mean_ret, success, surv, round(time.time() - t0, 1)])
            eval_f.flush()
            train_f.flush()
            meta = dict(step=step, eval_return=mean_ret, eval_success=success, seed=args.seed)
            if mean_ret > best:
                best = mean_ret
                export_actor(agent, args.algo, out / 'best_actor.json', meta)
            torch.save(dict(agent=agent.state_dict(), step=step), out / 'checkpoint.pt')
            print(f'[{args.algo} s{args.seed}] step {step}: eval return {mean_ret:.3f} '
                  f'success {success:.2f} survival {surv:.2f}s ({time.time() - t0:.0f}s)', flush=True)

    export_actor(agent, args.algo, out / 'final_actor.json', dict(step=args.steps, seed=args.seed))
    torch.save(dict(agent=agent.state_dict(), step=args.steps), out / 'checkpoint.pt')
    if not (out / 'best_actor.json').exists():
        export_actor(agent, args.algo, out / 'best_actor.json', dict(step=args.steps, seed=args.seed))
    train_f.close()
    eval_f.close()


if __name__ == '__main__':
    main()
