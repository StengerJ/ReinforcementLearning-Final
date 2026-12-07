#!/usr/bin/env bash
# The six report runs, in parallel (1 CPU thread each): SAC trained without delay
# and with random 0-40 ms loop delay, seeds 0-2. STEPS = decisions (20 ms each).
cd "$(dirname "$0")"; mkdir -p runs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
STEPS=${STEPS:-300000}
for s in 0 1 2; do
  python train.py --seed $s --steps $STEPS --delay-max-ms 0  --device cpu --threads 1 --out runs/sac_nodelay_s$s > runs/sac_nodelay_s$s.log 2>&1 &
  python train.py --seed $s --steps $STEPS --delay-max-ms 40 --device cpu --threads 1 --out runs/sac_delay_s$s   > runs/sac_delay_s$s.log 2>&1 &
done
wait
echo ALL_DONE
