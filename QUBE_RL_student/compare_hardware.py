"""Overlay a hardware run from student_client.py on a simulated replay.

    python compare_hardware.py --csv ../student_run_sac_YYYYMMDD_HHMMSS.csv
    python compare_hardware.py --csv ../student_run_baseline_....csv --baseline --delay-ms 10

The replay runs the same controller in the simulated rig from the run's first
measured angles and velocities, for the run's duration. The loop delay defaults
to the median command age the server reported (command_age_s), rounded to the
2 ms rig step, which turns the report's assumed delay into a measurement.
Writes <csv stem>_compare.pdf and <csv stem>_compare.csv (the plotted data).
"""
import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluate import make_controller  # noqa: E402
from rl.episode import run_episode  # noqa: E402

MODEL = Path(__file__).resolve().parent / 'models' / 'sac_actor.json'


def estimate_delay_ms(run):
    ages = pd.to_numeric(run.loc[run.new_sample == 1, 'command_age_s'], errors='coerce').dropna()
    if ages.empty:
        return 0
    return int(2 * round(float(np.median(ages)) * 1000 / 2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--csv', type=Path, required=True)
    ap.add_argument('--model', type=Path, default=MODEL)
    ap.add_argument('--baseline', action='store_true')
    ap.add_argument('--delay-ms', type=int, default=None)
    args = ap.parse_args(argv)
    run = pd.read_csv(args.csv)
    run = run[run.new_sample == 1].reset_index(drop=True)
    delay_ms = estimate_delay_ms(run) if args.delay_ms is None else args.delay_ms
    print(f'loop delay used for the replay: {delay_ms} ms')
    first = run.iloc[0]
    state = [first.theta, first.theta_dot, first.alpha, first.alpha_dot]
    duration = max(0.02, float(run.server_time_s.iloc[-1] - run.server_time_s.iloc[0]))
    spec = ('baseline', None) if args.baseline else ('sac', str(args.model))
    sim = run_episode(make_controller(spec), 0, delay_ms // 2, duration, state=state)

    hw = pd.DataFrame(dict(t=run.server_time_s - run.server_time_s.iloc[0], alpha=run.alpha,
                           voltage=run.applied_voltage, source='hardware'))
    sm = pd.DataFrame(dict(t=sim['t'], alpha=sim['alpha'], voltage=sim['voltage_applied'], source='simulation'))
    data = pd.concat([hw, sm], ignore_index=True).assign(delay_ms=delay_ms)
    stem = args.csv.with_suffix('')
    data.to_csv(f'{stem}_compare.csv', index=False)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 3.6), sharex=True)
    for source, color, ls in (('hardware', '#257de0', '-'), ('simulation', '#f47230', '--')):
        d = data[data.source == source]
        ax1.plot(d.t, np.degrees(d.alpha), color=color, ls=ls, lw=1.2, label=source)
        ax2.plot(d.t, d.voltage, color=color, ls=ls, lw=0.9, label=source)
    ax1.set_ylabel(r'$\alpha$ [deg]')
    ax2.set_ylabel('applied voltage [V]')
    ax2.set_xlabel('time [s]')
    ax1.set_title(f'{spec[0]}: hardware vs simulated replay ({delay_ms} ms loop delay)', fontsize=9)
    ax1.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{stem}_compare.pdf')
    plt.close(fig)
    return delay_ms


if __name__ == '__main__':
    main()
