#!/bin/bash
# Usage: p21_qual_rollout.sh <arm> <seed>
set -u
PY=../.venv/bin/python
ARM=$1; SEED=$2
if [ $ARM = control ] && [ $SEED = 42 ]; then RUN=data/outputs/p12_occ_control_to8_h24_ep200_seed42
elif [ $ARM = control ]; then RUN=data/outputs/p15_occ_control_to8_h24_seed$SEED
else RUN=data/outputs/p15_occ_blind0.3_to8_h24_seed$SEED; fi
CK=$(ls $RUN/checkpoints/epoch=0200-*.ckpt | head -1)
OUT=data/eval/qual/${ARM}_seed${SEED}_e0200
echo "== $ARM $SEED $CK -> $OUT $(date)"
$PY perturb_eval.py -c $CK -o $OUT --n_test 300 --n_test_vis 150 --obs_sigma 0 --act_sigma 0 --occ_rate 0.085 \
  --eval_obs_noise 0.3 --past_only --tag _pn0.3 2>&1 | grep -E "mean_score|Error|Traceback"
echo "== done $(date)"
