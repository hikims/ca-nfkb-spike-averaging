#!/bin/bash
# Simulations for the (mean cycle length, cycle CV) map of the first-order correction (Makefile target c14).
# For every mean cycle length m the off-interval has mean mu = m - w (w = 5 s) and coefficient of variation CV * m/mu, so
# that the cycle CV takes the values 0.25, 0.5, 0.75, 1. Gamma off-intervals, tau = 60 s, the seed is m (independent trains).
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
for m in 30 45 60 90 120 180 240; do
  cvs=$(awk -v m=$m 'BEGIN{mu=m-5; printf "%.10g,%.10g,%.10g,%.10g", 0.25*m/mu, 0.5*m/mu, 0.75*m/mu, 1.0*m/mu}')
  ./c03_downstream tau=60 fam=gamma cv=$cvs mu=$((m-5)) seed=$m out=results/c14_sim_m$m > logs/c14_sim_m$m.log 2>&1
  echo "m=$m done $(date +%T)"
done
