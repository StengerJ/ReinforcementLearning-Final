"""QUBE controllers on the hardware measurement interface (stdlib only, Python 3.8+).

Shared verbatim by the simulated rig and the hardware client (copied to the
repository root as qube_controllers.py by export_client.py). Every controller
takes the measurement dict the hardware helper produces,

    {'theta', 'theta_dot', 'alpha', 'alpha_dot', 'voltage_limit', 'new_sample'}

(alpha wrapped to [-pi, pi), 0 = upright; theta continuous; helper velocity
estimates) and returns a motor voltage before the server's clip.

SacController      : learned swing-up + balance; one decision every `period`
                     samples, command held in between.
BaselineController : energy swing-up from carter_example.py (own derivative
                     filter, zero initial memory, wrapped alpha), handing over
                     to the supplied LQR near upright.
"""
import math

FEATURE_ORDER = ['theta', 'theta_dot', 'sin_alpha', 'cos_alpha', 'alpha_dot', 'action_1', 'action_2']
FEATURE_SCALE = [1.0, 10.0, 1.0, 1.0, 10.0, 1.0, 1.0]
ACTION_TO_VOLTAGE = 15.0

# carter_example.py
K = (0.99, 0.63, -18.0, -1.35)  # theta, theta_dot, alpha, alpha_dot
PENDULUM_MASS = 0.024
PENDULUM_LENGTH = 0.129
GRAVITY = 9.81
FILTER_RATE = 100.0
NOMINAL_DT = 1.0 / 500
CARTER = dict(target_energy=0.03, mu=38.0, swing_limit=37.5)
# Retuned so the pendulum arrives slowly enough for LQR to catch it inside the arm
# limit: with CARTER every selection start fails at 0 ms (results/baseline_tuning.csv;
# top row of the robust ranking on selection seeds 2000-2029: 30/30 caught at 0, 2 and
# 4 ms of delay, 1.76 s mean time to upright at 0 ms).

BASELINE = dict(target_energy=0.0075, mu=10.0, swing_limit=10.0)


def wrap(angle):
    # Stdlib copy of qube_sim.wrap: the hardware client cannot import numpy code.
    return (angle + math.pi) % (2 * math.pi) - math.pi


def ddt_filter(value, memory, rate, dt):
    """PAL-equivalent derivative; memory is [previous input, previous output]."""
    a_dt = rate * dt
    velocity = (2 * rate * (value - memory[0]) + (2 - a_dt) * memory[1]) / (2 + a_dt)
    return velocity, [value, velocity]


def features(m, prev_actions):
    """Policy input [theta, theta_dot, sin a, cos a, alpha_dot, *previous actions]."""
    alpha = float(m['alpha'])
    return [float(m['theta']), float(m['theta_dot']), math.sin(alpha), math.cos(alpha),
            float(m['alpha_dot'])] + [float(a) for a in prev_actions]


class SacController:
    def __init__(self, policy, period=10, history=2):
        if period < 1 or history < 0:
            raise ValueError('period must be >= 1 and history >= 0')
        self.policy, self.period, self.history = policy, int(period), int(history)
        self.reset()

    def reset(self):
        self.counter = 0              # samples seen (used when the measurement has no server sample_id)
        self.next_decision = None     # sample index of the next decision
        self.actions = [0.0] * self.history   # newest first
        self.last_action = 0.0

    def step(self, m):
        """Decide every `period` *server* samples (20 ms), as in training. On hardware, Wi-Fi can bunch
        packets and the client keeps only the newest, so time is counted by the server's sample_id,
        not by how many packets arrived. The simulator has no sample_id: one call is one sample."""
        if m.get('new_sample', True):
            index = m.get('sample_id', self.counter)
            if self.next_decision is None or index >= self.next_decision:
                a = float(self.policy.act(features(m, self.actions)))
                if not math.isfinite(a):
                    raise ValueError('Policy produced a nonfinite action.')
                self.last_action = max(-1.0, min(1.0, a))
                if self.history:
                    self.actions = [self.last_action] + self.actions[:-1]
                self.next_decision = index + self.period
            self.counter += 1
        return ACTION_TO_VOLTAGE * self.last_action


def swingup_voltage(alpha, alpha_dot, target_energy, mu, swing_limit):
    energy = (0.5 * PENDULUM_MASS * PENDULUM_LENGTH ** 2 * alpha_dot ** 2
              + PENDULUM_MASS * GRAVITY * PENDULUM_LENGTH * (math.cos(alpha) - 1))
    phase = alpha_dot * math.cos(alpha)
    direction = (phase > 0) - (phase < 0)
    voltage = mu * (energy - target_energy) * direction
    return max(-swing_limit, min(swing_limit, voltage))


class BaselineController:
    def __init__(self, target_energy, mu, swing_limit, catch_deg=20.0, fall_deg=45.0):
        self.target_energy, self.mu, self.swing_limit = target_energy, mu, swing_limit
        self.catch, self.fall = math.radians(catch_deg), math.radians(fall_deg)
        self.reset()

    def reset(self):
        self.mode = 'swing'
        self.first_sample = True
        self.theta_memory = [0.0, 0.0]
        self.alpha_memory = [0.0, 0.0]
        self.arm_offset = 0.0
        self.last_action = 0.0

    def step(self, m):
        theta, alpha = float(m['theta']), float(m['alpha'])
        if m.get('new_sample', True):
            # carter_example.py: the time between encoder samples, not the loop period 'dt'
            dt = NOMINAL_DT if self.first_sample else float(m.get('measurement_dt', m.get('dt', NOMINAL_DT)))
            self.first_sample = False
            _, self.theta_memory = ddt_filter(theta, self.theta_memory, FILTER_RATE, dt)
            _, self.alpha_memory = ddt_filter(alpha, self.alpha_memory, FILTER_RATE, dt)
        theta_dot, alpha_dot = self.theta_memory[1], self.alpha_memory[1]

        if self.mode == 'swing' and abs(alpha) <= self.catch:
            self.mode = 'balance'
            self.arm_offset = theta - wrap(theta)
        elif self.mode == 'balance' and abs(alpha) > self.fall:
            self.mode = 'swing'

        if self.mode == 'swing':
            voltage = swingup_voltage(alpha, alpha_dot, self.target_energy, self.mu, self.swing_limit)
        else:
            x = (theta - self.arm_offset, theta_dot, alpha, alpha_dot)
            voltage = -sum(k * v for k, v in zip(K, x))
        if not math.isfinite(voltage):
            raise ValueError('Controller produced a nonfinite voltage.')
        self.last_action = voltage / ACTION_TO_VOLTAGE   # logging only: pre-clip, may exceed [-1, 1]
        return voltage
