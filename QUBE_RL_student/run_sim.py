"""Offline rollout + complete simulated trajectory, not hardware execution."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4
import numpy as np
from qube_sim import Config, Parameters, QubeEnv, K, P, legacy_lqr


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('config.json'))
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--duration',type=float)
    parser.add_argument('--policy',choices=['lqr','zero','student'],default='lqr')
    parser.add_argument('--output',type=Path,default=Path(__file__).with_name('simulated_runs'))
    args=parser.parse_args()
    settings=json.loads(args.config.read_text())
    settings['parameters']=Parameters(**settings.get('parameters',{}))
    if args.duration is not None:settings['duration']=args.duration
    cfg=Config(**settings)
    run_id='SIM_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_'+uuid4().hex[:8]
    out=args.output/run_id
    out.mkdir(parents=True,exist_ok=False)
    metadata=dict(run_id=run_id,simulated=True,seed=args.seed,policy=args.policy,
                  configuration=asdict(cfg),K=K.tolist(),P=P.tolist(),
                  start_utc=datetime.now(timezone.utc).isoformat(),
                  source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in Path(__file__).parent.glob('*.py')},numpy_version=np.__version__)
    (out/'configuration.json').write_text(json.dumps(metadata,indent=2))
    policy=None
    if args.policy=='student':
        from student_policy import Policy
        policy=Policy();policy.reset()
    env=QubeEnv(cfg)
    obs,info=env.reset(seed=args.seed)
    columns=['run_id','simulated','sample','time_s','nominal_time_s',
        'theta_hat','theta_dot_hat','alpha_hat','alpha_dot_hat',
        'theta_true','theta_dot_true','alpha_true','alpha_dot_true',
        'motor_position_raw','pendulum_position_raw','V_estimate',
        'action_normalized','voltage_requested','voltage_applied',
        'reward','terminated','truncated','reason']
    reason='exception';captured=False;total=0.;max_angle=0.;max_voltage=0.
    print(f'SIMULATION ONLY\nrun_id: {run_id}\noutput: {out.resolve()}')
    try:
        with (out/'trajectory.csv').open('x',newline='',encoding='utf-8') as handle:
            writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader()
            def log(obs,info,action,reward,terminated,truncated):
                writer.writerow(dict(run_id=run_id,simulated=True,
                    **{k:info[k] for k in ['sample','time_s','nominal_time_s','V_estimate',
                        'voltage_requested','voltage_applied','reason']},
                    **dict(zip(columns[5:9],obs)),**dict(zip(columns[9:13],info['state_true'])),
                    motor_position_raw=info['raw_angles'][0],pendulum_position_raw=info['raw_angles'][1],
                    action_normalized=action,reward=reward,terminated=terminated,truncated=truncated))
            log(obs,info,'',0.,False,False)
            while True:
                if args.policy=='student':action=policy.act(obs.copy())
                elif args.policy=='zero':action=0.
                elif args.policy=='lqr':action=legacy_lqr(obs)/cfg.voltage_limit
                obs,reward,terminated,truncated,info=env.step(action)
                log(obs,info,float(np.asarray(action).reshape(-1)[0]),reward,terminated,truncated)
                total+=reward;max_angle=max(max_angle,abs(obs[2]))
                max_voltage=max(max_voltage,abs(info['voltage_applied']))
                if info['sample']%500==0:handle.flush()
                if terminated or truncated:
                    reason=info['reason'];break
    except KeyboardInterrupt:
        reason='operator_interrupt'
    finally:
        env.close()
        (out/'summary.json').write_text(json.dumps(dict(simulated=True,reason=reason,
            completed_steps=env.k,duration_s=env.elapsed,total_reward=total,
            max_abs_estimated_alpha_deg=float(np.rad2deg(max_angle)),
            max_abs_applied_voltage=max_voltage,end_utc=datetime.now(timezone.utc).isoformat()),indent=2))
    print(f'End: {reason}; steps={env.k}; simulated seconds={env.elapsed:.6f}')


if __name__=='__main__':main()
