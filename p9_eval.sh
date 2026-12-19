#!/bin/bash
# Usage: p9_eval.sh <control|past>
ARM=$1
if [ $ARM = control ]; then S42=p7_tau_condition_taumax0_seed42; N=tau_condition_taumax0
else S42=p6_tau_condition_pastonly_taumax0.1_seed42; N=tau_condition_pastonly_taumax0.1; fi
run() { echo "== $2 $(date)"; ../.venv/bin/python perturb_eval.py -c $1 -o data/eval/p9/$2 --n_test 300 --obs_sigma 0 --act_sigma 20 --act_sigma 40 2>&1 | grep -E "mean_score|Error"; }
run $(ls data/outputs/$S42/checkpoints/epoch=0150-*.ckpt) ${ARM}_seed42_e0150
for S in 43 44; do for E in 0150 0200; do
  run $(ls data/outputs/p8_${N}_seed$S/checkpoints/epoch=$E-*.ckpt) ${ARM}_seed${S}_e$E
done; done
echo "== done $(date)"
