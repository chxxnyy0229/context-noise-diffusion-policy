#!/bin/bash
# Usage: p12_diag.sh <horizon> <num_epochs> <eval epochs...>
set -u
H=$1; NEP=$2; shift 2; EPOCHS="$@"; TO=8; SEED=42
PY=../.venv/bin/python
RUN=data/outputs/p12_occ_control_to${TO}_h${H}_ep${NEP}_seed$SEED
echo "== train $RUN $(date)"
$PY train.py --config-dir=../configs --config-name=config training.num_epochs=$((NEP+1)) horizon=$H policy.horizon=$H task.dataset.horizon=$H training.seed=$SEED \
  checkpoint.topk.k=2 checkpoint.topk.monitor_key=epoch checkpoint.save_last_ckpt=false \
  logging.mode=offline task.env_runner.n_test_vis=0 task.env_runner.n_train_vis=0 \
  policy._target_=diffusion_policy.policy.diffusion_unet_lowdim_occlusion_policy.DiffusionUnetLowdimOcclusionPolicy \
  policy.model.input_dim=23 policy.model.global_cond_dim=1 +policy.condition_on_tau=true +policy.tau_max=0.0 \
  +policy.occ_rate=0.085 +policy.occ_len_min=3 +policy.occ_len_max=7 \
  n_obs_steps=$TO policy.n_obs_steps=$TO task.env_runner.n_obs_steps=$TO task.dataset.pad_before=$((TO-1)) \
  hydra.run.dir=$RUN 2>&1 | grep -vE 'it/s|it\]' | tail -3
for E in $EPOCHS; do
  CK=$(ls $RUN/checkpoints/epoch=$E-*.ckpt | head -1)
  echo "== eval $CK $(date)"
  for OCC in 0 0.085; do
    $PY perturb_eval.py -c $CK -o data/eval/p12/control_to${TO}_h${H}_ep${NEP}_e$E --n_test 300 --obs_sigma 0 --act_sigma 0 --occ_rate $OCC 2>&1 | grep -E "mean_score|Error|Traceback"
  done
done
echo "== done $(date)"
