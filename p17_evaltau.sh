#!/bin/bash
# Usage: p17_evaltau.sh <seed>:<epoch> ...
set -u
PY=../.venv/bin/python
for JOB in "$@"; do
  SEED=${JOB%%:*}; E=${JOB##*:}
  if [ $SEED = 42 ]; then RUN=data/outputs/p14_occ_pastonly_tau0.3_to8_h24_seed42; OUT=data/eval/p14/pastonly_tau0.3_to8_h24_e$E
  else RUN=data/outputs/p15_occ_pastonly0.3_to8_h24_seed$SEED; OUT=data/eval/p15/pastonly0.3_seed${SEED}_e$E; fi
  CK=$(ls $RUN/checkpoints/epoch=$E-*.ckpt | head -1)
  echo "== eval $CK $(date)"
  for PN in 0.1 0.3; do
    $PY perturb_eval.py -c $CK -o $OUT --n_test 300 --obs_sigma 0 --act_sigma 0 --occ_rate 0.085 \
      --eval_obs_noise $PN --past_only --eval_tau $PN --tag _pn${PN}_tau$PN 2>&1 | grep -E "mean_score|Error|Traceback"
  done
done
echo "== done $(date)"
