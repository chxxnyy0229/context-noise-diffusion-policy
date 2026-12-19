#!/bin/bash
cd "$(dirname "$0")/diffusion_policy" || exit 1
mkdir -p data/exp/metrics data/exp/train_{0,1,2}/checkpoints
[ -d data/pusht ] || { curl -s --fail --retry 5 -C - -o data/pusht.zip https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip && unzip -q data/pusht.zip -d data; }
cd data/exp
B=https://diffusion-policy.cs.columbia.edu/data/experiments/low_dim/pusht/diffusion_policy_cnn
get() { curl -s --fail --retry 5 -C - -o "$1" "$B/$(echo $1 | sed 's/=/%3D/g')" && echo "ok $1 $(stat -c %s "$1")"; }
get config.yaml & get metrics/logs.json.txt &
get train_0/logs.json.txt & get train_1/logs.json.txt & get train_2/logs.json.txt &
get "train_0/checkpoints/epoch=0550-test_mean_score=0.969.ckpt" &
get "train_1/checkpoints/epoch=1400-test_mean_score=0.948.ckpt" &
get "train_2/checkpoints/epoch=3000-test_mean_score=0.903.ckpt" &
wait; echo "== done $(date)"
