#!/usr/bin/env python3
"""QUBE-Servo 3 client: supplied energy swing-up, then a learned balance policy.

    py -3 -B .\student_client.py --algo sac
    py -3 -B .\student_client.py --algo ddpg --authority 0.5 --duration 20

Standard library only. Keep beside qube_connection.py, qube_modes.py,
pure_policy.py and client_models/. Hardware runs only with instructor approval.
Modes: swing (carter_example.py energy law) -> balance (learned actor, entered at
|alpha| <= --catch-deg) -> fallen (0 V at |alpha| > 45 deg; --reswing swings again).
Writes student_run_<algo>_<timestamp>.csv after stopping.
"""
import argparse
import csv
import os
import time

from qube_connection import QubeConnection
from qube_modes import ModeController
from pure_policy import PurePolicy

SERVER_IP = '10.50.3.114'
PORT = 5005
DURATION_S = 120
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'client_models')
COLUMNS = ('client_elapsed_s', 'sample_id', 'server_time_s', 'theta', 'theta_dot', 'alpha', 'alpha_dot',
           'mode', 'action', 'voltage_sent', 'applied_voltage', 'voltage_limit', 'new_sample')


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--algo', choices=('ddpg', 'sac'), required=True)
    ap.add_argument('--model', default=None, help='actor JSON (default client_models/<algo>_actor.json)')
    ap.add_argument('--authority', type=float, default=1.0, help='scale on the learned voltage, (0, 1]')
    ap.add_argument('--catch-deg', type=float, default=20.0)
    ap.add_argument('--reswing', action='store_true', help='swing up again after a fall (default: 0 V)')
    ap.add_argument('--duration', type=float, default=DURATION_S)
    ap.add_argument('--server-ip', default=SERVER_IP)
    ap.add_argument('--port', type=int, default=PORT)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    policy = PurePolicy(args.model or os.path.join(MODEL_DIR, args.algo + '_actor.json'))
    if policy.algo != args.algo:
        raise ValueError('Model file is for %s, not %s.' % (policy.algo, args.algo))
    t0 = time.perf_counter()
    for _ in range(200):
        policy.act([0.0, 0.0, 0.05, 0.0])
    print('Policy %s loaded; inference %.0f us/call.' % (args.algo, (time.perf_counter() - t0) / 200 * 1e6), flush=True)
    controller = ModeController(policy, catch_deg=args.catch_deg, authority=args.authority, reswing=args.reswing)
    rows = []
    log_name = time.strftime('student_run_%s_%%Y%%m%%d_%%H%%M%%S.csv' % args.algo)
    print('Starting swing-up. Ctrl+C stops the client.', flush=True)
    try:
        with QubeConnection(args.server_ip, args.port) as qube:
            start = time.perf_counter()
            while time.perf_counter() - start < args.duration:
                state = qube.receive()
                theta = state['theta']
                theta_dot = state['theta_dot']
                alpha = state['alpha']
                alpha_dot = state['alpha_dot']
                voltage_limit = state['voltage_limit']
                new_sample = state.get('new_sample', True)

                voltage, mode = controller.step(theta, theta_dot, alpha, alpha_dot, voltage_limit,
                                                dt=state.get('measurement_dt', state['dt']),
                                                new_sample=new_sample)
                qube.send_voltage(voltage)
                rows.append((time.perf_counter() - start, state['sample_id'], state['time_s'], theta, theta_dot,
                             alpha, alpha_dot, mode, controller.last_action, voltage,
                             state['applied_voltage'], voltage_limit, int(new_sample)))
    finally:
        if rows:
            with open(log_name, 'w', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(COLUMNS)
                writer.writerows(rows)
            print('Saved %d rows to %s.' % (len(rows), log_name), flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nClient stopped.')
    except (OSError, RuntimeError, ValueError) as error:
        print(f'Client ended: {error}')
