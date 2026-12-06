#!/usr/bin/env bash
# Launch all training runs in parallel (1 CPU thread each).
cd "$(dirname "$0")"; mkdir -p runs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in 0 1 2; do
  python train.py --algo ddpg --seed $s --steps 300000 --action-repeat 10 --device cpu --threads 1 --out runs/ddpg_s$s > runs/ddpg_s$s.log 2>&1 &
  python train.py --algo sac  --seed $s --steps 300000 --action-repeat 10 --device cpu --threads 1 --out runs/sac_s$s  > runs/sac_s$s.log 2>&1 &
  python train.py --algo sac  --seed $s --steps 300000 --action-repeat 10 --device cpu --threads 1 --theta-weight 0.5 --out runs/sac_theta0.5_s$s > runs/sac_theta0.5_s$s.log 2>&1 &
done
wait
echo ALL_DONE
