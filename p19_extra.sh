#!/bin/bash
# Usage: p19_extra.sh <arm>:<seed> ...
set -u
PY=../.venv/bin/python
for JOB in "$@"; do
  ARM=${JOB%%:*}; SEED=${JOB##*:}
  if [ $ARM = control ] && [ $SEED = 42 ]; then RUN=data/outputs/p12_occ_control_to8_h24_ep200_seed42; OUT=data/eval/p12/control_to8_h24_ep200_e0200
  else RUN=data/outputs/p15_occ_${ARM}$([ $ARM = blind ] && echo 0.3)_to8_h24_seed$SEED; OUT=data/eval/p15/${ARM}$([ $ARM = blind ] && echo 0.3)_seed${SEED}_e0200; fi
  CK=$(ls $RUN/checkpoints/epoch=0200-*.ckpt | head -1)
  echo "== $ARM $SEED $CK -> $OUT $(date)"
  $PY perturb_eval.py -c $CK -o $OUT --n_test 300 --obs_sigma 0 --act_sigma 0 --occ_rate 0 \
    --eval_obs_noise 0.3 --past_only --tag _pn0.3 2>&1 | grep -E "mean_score|Error|Traceback"
  $PY perturb_eval.py -c $CK -o $OUT --n_test 300 --obs_sigma 0 --act_sigma 0 --occ_rate 0.085 --test_start_seed 200000 \
    --eval_obs_noise 0.3 --past_only --tag _pn0.3_s200k 2>&1 | grep -E "mean_score|Error|Traceback"
done
echo "== done $(date)"
