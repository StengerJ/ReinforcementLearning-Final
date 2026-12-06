#!/usr/bin/env bash
# Design revision 2: wider catch-box starts covering swing-up hand-over states.
cd "$(dirname "$0")"; mkdir -p runs/wide
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in 0 1 2; do
  for a in ddpg sac; do
    python train.py --algo $a --seed $s --steps 400000 --action-repeat 10 --catch-box 2.5 4 0.35 12 \
      --device cpu --threads 1 --out runs/wide/${a}_s$s > runs/wide/${a}_s$s.log 2>&1 &
  done
done
wait
echo ALL_DONE
