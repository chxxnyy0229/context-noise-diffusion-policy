#!/bin/bash
# Usage: p8_queue.sh <control|past>
set -u
ARM=$1
PY=../.venv/bin/python
TRAIN="$PY train.py --config-dir=../configs --config-name=config training.num_epochs=201 checkpoint.topk.k=2 checkpoint.save_last_ckpt=false logging.mode=offline task.env_runner.n_test_vis=0 task.env_runner.n_train_vis=0 policy._target_=diffusion_policy.policy.diffusion_unet_lowdim_context_noise_policy.DiffusionUnetLowdimContextNoisePolicy policy.model.global_cond_dim=1 +policy.condition_on_tau=true"
if [ $ARM = control ]; then EXTRA="+policy.tau_max=0.0"; NAME=tau_condition_taumax0; S42=p7_tau_condition_taumax0_seed42
else EXTRA="+policy.tau_max=0.1 +policy.noise_latest_obs=false"; NAME=tau_condition_pastonly_taumax0.1; S42=p6_tau_condition_pastonly_taumax0.1_seed42; fi
ev() {
  $PY perturb_eval.py -c $1 -o $2 --n_test 100 --obs_sigma 0 --obs_sigma 20 --act_sigma 0 "${@:3}"
  $PY perturb_eval.py -c $1 -o $2 --n_test 100 --obs_sigma 0 --act_sigma 20 --act_sigma 40 "${@:3}"
}
for SEED in 43 44; do
  RUN=data/outputs/p8_${NAME}_seed$SEED
  echo "== train $RUN $(date)"
  $TRAIN $EXTRA training.seed=$SEED hydra.run.dir=$RUN 2>&1 | grep -vE 'it/s|it\]' | tail -3
  for E in 0150 0200; do
    CK=$(ls $RUN/checkpoints/epoch=$E-*.ckpt | head -1)
    echo "== eval $CK $(date)"; ev $CK data/eval/p8/${ARM}_seed${SEED}_e$E 2>&1 | grep -E "mean_score|Error"
  done
done
CK=$(ls data/outputs/$S42/checkpoints/epoch=0150-*.ckpt | head -1)
for SIG in 0.05 0.1; do
  echo "== hint $CK sigma=$SIG tau=sigma $(date)"
  ev $CK data/eval/p8/hint_${ARM}_seed42 --eval_obs_noise $SIG --past_only --eval_tau $SIG --tag _n${SIG}_tau${SIG} 2>&1 | grep -E "mean_score|Error"
  if [ $ARM = past ]; then
    echo "== hint $CK sigma=$SIG tau=0 $(date)"
    ev $CK data/eval/p8/hint_${ARM}_seed42 --eval_obs_noise $SIG --past_only --eval_tau 0 --tag _n${SIG}_tau0 2>&1 | grep -E "mean_score|Error"
  fi
done
echo "== done $(date)"
