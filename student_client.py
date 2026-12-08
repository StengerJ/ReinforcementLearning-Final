#!/usr/bin/env python3
"""QUBE-Servo 3 client: SAC swing-up and balance from hanging down (or the baseline).

    py -3 -B student_client.py                 # deployed SAC actor, client_models/sac_actor.json
    py -3 -B student_client.py --baseline      # retuned energy swing-up + LQR, for comparison
    py -3 -B student_client.py --duration 20

Standard library only. Keep beside qube_connection.py, qube_controllers.py,
pure_policy.py and client_models/. Hardware runs only with instructor approval.

The SAC policy decides every 10 server samples (20 ms, counted by sample_id) and holds its command in
between, exactly as in training. ARM GUARD: if the arm angle leaves +/-pi at any
time (swing-up included) the client sends 0 V and stops. Voltages are clipped to
the server's current limit (15 V, then 10 V once upright has been seen).
Writes student_run_<controller>_<timestamp>.csv after stopping; its
command_age_s column lets compare_hardware.py estimate the real loop delay.
"""
import argparse
import csv
import json
import math
import os
import time

from qube_connection import QubeConnection
from qube_controllers import BASELINE, FEATURE_ORDER, BaselineController, SacController
from pure_policy import PurePolicy

SERVER_IP = '10.55.14.67'
PORT = 5005
DURATION_S = 30
ARM_LIMIT = math.pi
PERIOD_S = 0.002          # one packet per 2 ms; the server samples the encoders when a packet arrives
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'client_models', 'sac_actor.json')
COLUMNS = ('client_elapsed_s', 'sample_id', 'server_time_s', 'theta', 'theta_dot', 'alpha', 'alpha_dot',
           'action', 'voltage_sent', 'applied_voltage', 'voltage_limit', 'command_age_s', 'new_sample')


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default=MODEL, help='exported SAC actor JSON')
    ap.add_argument('--baseline', action='store_true', help='run the energy swing-up + LQR baseline instead')
    ap.add_argument('--duration', type=float, default=DURATION_S)
    ap.add_argument('--server-ip', default=SERVER_IP)
    ap.add_argument('--port', type=int, default=PORT)
    return ap.parse_args(argv)


def make_controller(args):
    if args.baseline:
        return 'baseline', BaselineController(**BASELINE)
    with open(args.model) as handle:
        doc = json.load(handle)
    if doc.get('obs_order') != FEATURE_ORDER:
        raise ValueError('Model inputs %s do not match the controller features %s.'
                         % (doc.get('obs_order'), FEATURE_ORDER))
    meta = doc.get('meta', {})
    policy = PurePolicy(args.model)
    t0 = time.perf_counter()
    for _ in range(200):
        policy.act([0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0])
    print('SAC actor loaded; inference %.0f us/call.' % ((time.perf_counter() - t0) / 200 * 1e6), flush=True)
    return 'sac', SacController(policy, period=meta.get('period', 10), history=meta.get('history', 2))


def main(argv=None):
    args = parse_args(argv)
    name, controller = make_controller(args)
    rows = []
    log_name = time.strftime('student_run_%s_%%Y%%m%%d_%%H%%M%%S.csv' % name)
    print('Starting %s from hanging down. Ctrl+C stops the client.' % name, flush=True)
    try:
        with QubeConnection(args.server_ip, args.port) as qube:
            start = tick = time.perf_counter()
            while time.perf_counter() - start < args.duration:
                # Busy-wait, so the helper never has to sleep: Windows Python < 3.11 turns a 2 ms sleep into ~16 ms.
                while time.perf_counter() < tick:
                    pass
                tick = time.perf_counter() + PERIOD_S
                state = qube.receive()
                m = dict(theta=state['theta'], theta_dot=state['theta_dot'], alpha=state['alpha'],
                         alpha_dot=state['alpha_dot'], voltage_limit=state['voltage_limit'],
                         new_sample=state.get('new_sample', True),
                         measurement_dt=state.get('measurement_dt', state['dt']))
                guard = abs(m['theta']) > ARM_LIMIT
                if guard:
                    voltage = 0.0
                else:
                    voltage = controller.step(m)
                    voltage = max(-m['voltage_limit'], min(m['voltage_limit'], voltage))

                    if time.perf_counter() - start < 3.0:
                        voltage = 0.0
                qube.send_voltage(voltage)
                rows.append((time.perf_counter() - start, state['sample_id'], state['time_s'], m['theta'],
                             m['theta_dot'], m['alpha'], m['alpha_dot'], controller.last_action, voltage,
                             state['applied_voltage'], m['voltage_limit'], state.get('command_age_s', ''),
                             int(m['new_sample'])))
                if guard:
                    print('ARM GUARD: |theta| > pi; sent 0 V and stopping.', flush=True)
                    break
    finally:
        if rows:
            with open(log_name, 'w', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(COLUMNS)
                writer.writerows(rows)
            print('Saved %d rows to %s.' % (len(rows), log_name), flush=True)
        if len(rows) > 1:
            gaps = sorted(b[0] - a[0] for a, b in zip(rows, rows[1:]))
            print('Loop period: median %.2f ms, 99th percentile %.2f ms (target %.0f ms).'
                  % (1e3 * gaps[len(gaps) // 2], 1e3 * gaps[int(0.99 * len(gaps))], 1e3 * PERIOD_S), flush=True)
        fresh = [r for r in rows if r[-1]]     # new_sample rows: what the server actually measured
        if len(fresh) > 1:
            gaps = sorted(b[2] - a[2] for a, b in zip(fresh, fresh[1:]))
            steps = sorted(b[1] - a[1] for a, b in zip(fresh, fresh[1:]))
            print('Server samples: median %.2f ms apart, 99th percentile %.2f ms, median sample_id step %d.'
                  % (1e3 * gaps[len(gaps) // 2], 1e3 * gaps[int(0.99 * len(gaps))], steps[len(steps) // 2]),
                  flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nClient stopped.')
    except (OSError, RuntimeError, ValueError) as error:
        print(f'Client ended: {error}')
