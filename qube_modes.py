"""Swing-up + learned-balance mode logic for the QUBE (stdlib only, Python 3.8+).

SWING   : supplied energy-based swing-up from carter_example.py, unchanged
          constants, using Carter's own derivative filter (zero initial memory,
          wrapped alpha, rate 100) for the energy estimate.
BALANCE : learned actor (DDPG or SAC), entered when |alpha| <= catch angle.
          Input [theta - offset, theta_dot, alpha, alpha_dot] with the helper's
          velocity estimates, where offset is the multiple of 2*pi removed at
          hand-over (so the input equals wrap(theta) then and stays continuous);
          voltage = authority * 15 * action.
FALLEN  : |alpha| > fall angle, or the arm input beyond +/-pi, after balancing
          (the simulator's terminations; fall_reason says which).
          Sends 0 V, or returns to SWING when reswing is enabled.
All voltages are clipped to the server's current voltage limit.
"""
import math

MU = 38.0
TARGET_ENERGY = 0.03
SWING_LIMIT = 37.5
PENDULUM_MASS = 0.024
PENDULUM_LENGTH = 0.129
GRAVITY = 9.81
FILTER_RATE = 100.0
NOMINAL_DT = 1.0 / 500


def wrap(angle):
    # Stdlib copy of qube_sim.wrap: the hardware client cannot import numpy code.
    # tests/test_client.py::test_stdlib_wrap_matches_simulator_wrap keeps them identical.
    return (angle + math.pi) % (2 * math.pi) - math.pi


def ddt_filter(value, memory, rate, dt):
    a_dt = rate * dt
    velocity = (2 * rate * (value - memory[0]) + (2 - a_dt) * memory[1]) / (2 + a_dt)
    return velocity, [value, velocity]


def swingup_voltage(alpha, alpha_dot):
    energy = (0.5 * PENDULUM_MASS * PENDULUM_LENGTH ** 2 * alpha_dot ** 2
              + PENDULUM_MASS * GRAVITY * PENDULUM_LENGTH * (math.cos(alpha) - 1))
    phase = alpha_dot * math.cos(alpha)
    direction = (phase > 0) - (phase < 0)
    voltage = MU * (energy - TARGET_ENERGY) * direction
    return max(-SWING_LIMIT, min(SWING_LIMIT, voltage))


class ModeController:
    def __init__(self, policy, catch_deg=20.0, fall_deg=45.0, authority=1.0, reswing=False):
        if not 0.0 < authority <= 1.0:
            raise ValueError('authority must be in (0, 1]')
        self.policy = policy
        self.catch = math.radians(catch_deg)
        self.fall = math.radians(fall_deg)
        self.authority = authority
        self.reswing = reswing
        self.mode = 'swing'
        self.first_sample = True
        self.alpha_memory = [0.0, 0.0]   # Carter's filter: zero initial memory
        self.last_action = 0.0
        self.arm_offset = 0.0
        self.fall_reason = None

    def step(self, theta, theta_dot, alpha, alpha_dot, voltage_limit, dt=NOMINAL_DT, new_sample=True):
        theta, theta_dot, alpha, alpha_dot = float(theta), float(theta_dot), float(alpha), float(alpha_dot)
        voltage_limit, dt = float(voltage_limit), float(dt)
        if new_sample:
            filter_dt = NOMINAL_DT if self.first_sample else dt
            self.first_sample = False
            _, self.alpha_memory = ddt_filter(alpha, self.alpha_memory, FILTER_RATE, filter_dt)
        swing_alpha_dot = self.alpha_memory[1]

        if self.mode == 'swing' and abs(alpha) <= self.catch:
            self.mode = 'balance'
            self.arm_offset = theta - wrap(theta)
            self.fall_reason = None
        elif self.mode == 'balance':
            if abs(alpha) > self.fall:
                self.fall_reason = 'pendulum_limit'
            elif abs(theta - self.arm_offset) > math.pi:
                self.fall_reason = 'arm_limit'
            if self.fall_reason:
                self.mode = 'swing' if self.reswing else 'fallen'

        self.last_action = 0.0
        if self.mode == 'swing':
            voltage = swingup_voltage(alpha, swing_alpha_dot)
        elif self.mode == 'balance':
            arm = theta - self.arm_offset
            self.last_action = float(self.policy.act([arm, theta_dot, alpha, alpha_dot]))
            voltage = self.authority * 15.0 * self.last_action
        else:
            voltage = 0.0
        if not math.isfinite(voltage):
            raise ValueError('Controller produced a nonfinite voltage.')
        return max(-voltage_limit, min(voltage_limit, voltage)), self.mode
