#!/bin/bash
case $1 in A) G=GPU-a9079872-d7ef-27eb-1a44-cbdf31801f69;; B) G=GPU-f5cd10f2-f6fc-1403-5e17-5fbd7acedc77;; esac
D=$(cd "$(dirname "$0")" && pwd)/diffusion_policy
ssh -o BatchMode=yes SSU-04 "cd $D && export CUDA_VISIBLE_DEVICES=$G SDL_VIDEODRIVER=dummy WANDB_MODE=offline OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 && nohup setsid bash -c '/usr/bin/time -v $2' > $3 2>&1 < /dev/null & echo started"
