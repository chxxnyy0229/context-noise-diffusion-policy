#!/bin/bash
# Usage: p13_corrupt.sh <run_name> <eval_name>
set -u
RUN=data/outputs/$1; PY=../.venv/bin/python
for E in 0150 0200; do
  CK=$(ls $RUN/checkpoints/epoch=$E-*.ckpt | head -1)
  for PN in 0.1 0.3; do
    echo "== $CK past_noise=$PN $(date)"
    $PY perturb_eval.py -c $CK -o data/eval/$2_e$E --n_test 300 --obs_sigma 0 --act_sigma 0 --occ_rate 0.085 \
      --eval_obs_noise $PN --past_only --tag _pn$PN 2>&1 | grep -E "mean_score|Error|Traceback"
  done
done
echo "== done $(date)"
