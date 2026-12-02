#!/bin/bash
# Ca2+ input traces from the author's Ca2+ model (CSF paper kernel, Jacobi H-noise, HEK293 reference geometry).
# Output: results/ca_traces/sigH<value>_seed<n>.csv  (t,C,P,H in Ca model units; 1 unit = 0.527 s), length 1 h.
# sigH = 0 is the deterministic (periodic) train; 0.02 / 0.05 / 0.09 give ISI CV ~ 0.16 / 0.36 / 0.54.
set -e
cd "$(dirname "$0")/.."
# kernel: external/m1_noiseform_sde.c (copy from the repository KMOU-Calcium-experiment, doi:10.5281/zenodo.24272657)
KERNEL=external/m1_noiseform_sde
[ -x "$KERNEL" ] || ${CC:-cc} -O2 -o "$KERNEL" external/m1_noiseform_sde.c -lm
REF="mech=2 rho=0.024 gH=30 dH=10000 epsH=1000 nA=2 kA=0.4 Jin=0.02 kS=0.25 beta=4 alpha=20 qoff=0 rC=300 kR=1 S=1"
TSPAN=6835        # 3600 s / 0.527 s + margin
NSEED=${NSEED:-8}
mkdir -p results/ca_traces
"$KERNEL" $REF sigH=0 seed=1 trace=1 tspan=$TSPAN > results/ca_traces/sigH0_seed1.csv
for s in 0.02 0.05 0.09; do
  for seed in $(seq 1 "$NSEED"); do
    "$KERNEL" $REF sigH=$s seed=$seed trace=1 tspan=$TSPAN > results/ca_traces/sigH${s}_seed${seed}.csv
  done
done
echo "traces in results/ca_traces/"
