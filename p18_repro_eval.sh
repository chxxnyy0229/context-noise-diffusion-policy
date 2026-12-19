#!/bin/bash
PY=../.venv/bin/python
for r in "train_0/checkpoints/epoch=0550-test_mean_score=0.969.ckpt" \
         "train_1/checkpoints/epoch=1400-test_mean_score=0.948.ckpt" \
         "train_2/checkpoints/epoch=3000-test_mean_score=0.903.ckpt"; do
  RUN=${r%%/*}; echo "== eval $r $(date)"
  [ -f "data/exp/$r" ] || { echo "missing data/exp/$r (run ../p18_download.sh)"; exit 1; }
  [ -f data/eval/repro/$RUN/eval_log.json ] || $PY eval.py -c "data/exp/$r" -o data/eval/repro/$RUN 2>&1 | grep -E "Error|Traceback"
  grep '"test/mean_score"' data/eval/repro/$RUN/eval_log.json
done
echo "== done $(date)"
