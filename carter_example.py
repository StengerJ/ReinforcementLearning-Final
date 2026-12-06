#!/usr/bin/env python3
import csv
import math
import time
from qube_connection import QubeConnection, ddt_filter

SERVER_IP = '10.50.3.114'
PORT = 5005
DURATION_S = 120
NOMINAL_DT = 1.0 / 500
K = (0.99, 0.63, -18.0, -1.35)  # theta, theta_dot, alpha, alpha_dot
CATCH_ANGLE_DEG = 45.0
MU = 38.0
TARGET_ENERGY = 0.03
SWING_LIMIT = 37.5
PENDULUM_MASS = 0.024
PENDULUM_LENGTH = 0.129
GRAVITY = 9.81


def main():
    rows = []
    log_name = time.strftime('carter_run_%Y%m%d_%H%M%S.csv')
    print('Starting swing-up. Ctrl+C stops the client.', flush=True)
    try:
        with QubeConnection(SERVER_IP, PORT) as qube:
            start = time.perf_counter()
            captured = False
            first_sample = True
            state_theta_dot = [0.0, 0.0]
            state_alpha_dot = [0.0, 0.0]
            while time.perf_counter() - start < DURATION_S:
                state = qube.receive()
                theta = state['theta']
                alpha = state['alpha']
                sample_time = state['time_s']
                dt = state['dt']
                applied_voltage = state['applied_voltage']
                voltage_limit = state['voltage_limit']

                new_sample = state.get('new_sample', True)
                filter_dt = 0.0
                if new_sample:
                    filter_dt = (NOMINAL_DT if first_sample
                                 else state.get('measurement_dt', dt))
                    first_sample = False
                    theta_dot, state_theta_dot = ddt_filter(theta, state_theta_dot, 100, filter_dt)
                    alpha_dot, state_alpha_dot = ddt_filter(alpha, state_alpha_dot, 100, filter_dt)
                else:
                    theta_dot, alpha_dot = state_theta_dot[1], state_alpha_dot[1]

                angle_deg = abs(math.degrees(alpha))
                if state['upright_seen'] or angle_deg <= CATCH_ANGLE_DEG:
                    captured = True

                energy = (
                    0.5 * PENDULUM_MASS * PENDULUM_LENGTH**2 * alpha_dot**2
                    + PENDULUM_MASS * GRAVITY * PENDULUM_LENGTH * (math.cos(alpha) - 1)
                )
                if not captured:
                    phase = alpha_dot * math.cos(alpha)
                    direction = (phase > 0) - (phase < 0)
                    voltage = MU * (energy - TARGET_ENERGY) * direction
                    voltage = max(-SWING_LIMIT, min(SWING_LIMIT, voltage))
                else:
                    states = (theta, theta_dot, alpha, alpha_dot)
                    voltage = -sum(gain * value for gain, value in zip(K, states))

                if not math.isfinite(voltage):
                    raise ValueError('Controller produced a nonfinite voltage.')
                voltage = max(-voltage_limit, min(voltage_limit, voltage))
                qube.send_voltage(voltage)
                rows.append((time.perf_counter() - start, state['sample_id'], sample_time,
                             state.get('measurement_dt', dt), filter_dt, theta, theta_dot, alpha, alpha_dot,
                             state['theta_dot'], state['alpha_dot'], energy,
                             'balance' if captured else 'swing', voltage, applied_voltage,
                             state.get('command_sample_id', ''), state.get('command_age_s', ''),
                             voltage_limit, dt, int(new_sample), getattr(qube, 'command_id', ''),
                             state.get('applied_command_id', '')))
    finally:
        if rows:
            with open(log_name, 'w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(('client_elapsed_s', 'sample_id', 'server_time_s',
                                 'sample_gap_s', 'filter_dt_s', 'theta', 'theta_dot',
                                 'alpha', 'alpha_dot', 'continuous_theta_dot', 'continuous_alpha_dot',
                                 'energy', 'mode', 'voltage_sent', 'applied_voltage',
                                 'applied_source_sample_id', 'command_age_s', 'voltage_limit',
                                 'control_dt_s', 'new_sample', 'command_id_sent', 'applied_command_id'))
                writer.writerows(rows)
            print(f'Saved {len(rows)} rows to {log_name}.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nClient stopped.')
    except (OSError, RuntimeError, ValueError) as error:
        print(f'Client ended: {error}')
