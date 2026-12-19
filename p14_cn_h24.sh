#!/bin/bash
# Usage: p14_cn_h24.sh <tau_max>
set -u
TAU=$1; TO=8; H=24; SEED=42
PY=../.venv/bin/python
RUN=data/outputs/p14_occ_pastonly_tau${TAU}_to${TO}_h${H}_seed$SEED
echo "== train $RUN $(date)"
$PY train.py --config-dir=../configs --config-name=config training.num_epochs=201 training.seed=$SEED \
  horizon=$H policy.horizon=$H task.dataset.horizon=$H \
  checkpoint.topk.k=2 checkpoint.topk.monitor_key=epoch checkpoint.save_last_ckpt=false \
  logging.mode=offline task.env_runner.n_test_vis=0 task.env_runner.n_train_vis=0 \
  policy._target_=diffusion_policy.policy.diffusion_unet_lowdim_occlusion_policy.DiffusionUnetLowdimOcclusionPolicy \
  policy.model.input_dim=23 policy.model.global_cond_dim=1 +policy.condition_on_tau=true +policy.tau_max=$TAU +policy.noise_latest_obs=false \
  +policy.occ_rate=0.085 +policy.occ_len_min=3 +policy.occ_len_max=7 \
  n_obs_steps=$TO policy.n_obs_steps=$TO task.env_runner.n_obs_steps=$TO task.dataset.pad_before=$((TO-1)) \
  hydra.run.dir=$RUN 2>&1 | grep -vE 'it/s|it\]' | tail -3
for E in 0150 0200; do
  CK=$(ls $RUN/checkpoints/epoch=$E-*.ckpt | head -1); OUT=data/eval/p14/pastonly_tau${TAU}_to${TO}_h${H}_e$E
  echo "== eval $CK $(date)"
  for OCC in 0 0.085; do
    $PY perturb_eval.py -c $CK -o $OUT --n_test 300 --obs_sigma 0 --act_sigma 0 --occ_rate $OCC 2>&1 | grep -E "mean_score|Error|Traceback"
  done
  for PN in 0.1 0.3; do
    $PY perturb_eval.py -c $CK -o $OUT --n_test 300 --obs_sigma 0 --act_sigma 0 --occ_rate 0.085 \
      --eval_obs_noise $PN --past_only --tag _pn$PN 2>&1 | grep -E "mean_score|Error|Traceback"
  done
done
echo "== done $(date)"
