#!/bin/bash
# Usage: p15_seeds.sh <arm>:<seed> [<arm>:<seed> ...]
set -u
TO=8; H=24; PY=../.venv/bin/python
for JOB in "$@"; do
  ARM=${JOB%%:*}; SEED=${JOB##*:}
  case $ARM in
    control)     EXTRA="+policy.tau_max=0.0" ;;
    pastonly0.3) EXTRA="+policy.tau_max=0.3 +policy.noise_latest_obs=false" ;;
    blind0.3)    EXTRA="+policy.tau_max=0.3 +policy.noise_latest_obs=false +policy.blind_tau=true" ;;
    *) echo "unknown arm $ARM"; exit 1 ;;
  esac
  RUN=data/outputs/p15_occ_${ARM}_to${TO}_h${H}_seed$SEED
  echo "== train $RUN $(date)"
  $PY train.py --config-dir=../configs --config-name=config training.num_epochs=201 training.seed=$SEED \
    horizon=$H policy.horizon=$H task.dataset.horizon=$H \
    checkpoint.topk.k=2 checkpoint.topk.monitor_key=epoch checkpoint.save_last_ckpt=false \
    logging.mode=offline task.env_runner.n_test_vis=0 task.env_runner.n_train_vis=0 \
    policy._target_=diffusion_policy.policy.diffusion_unet_lowdim_occlusion_policy.DiffusionUnetLowdimOcclusionPolicy \
    policy.model.input_dim=23 policy.model.global_cond_dim=1 +policy.condition_on_tau=true $EXTRA \
    +policy.occ_rate=0.085 +policy.occ_len_min=3 +policy.occ_len_max=7 \
    n_obs_steps=$TO policy.n_obs_steps=$TO task.env_runner.n_obs_steps=$TO task.dataset.pad_before=$((TO-1)) \
    hydra.run.dir=$RUN 2>&1 | grep -vE 'it/s|it\]' | tail -3
  for E in 0150 0200; do
    CK=$(ls $RUN/checkpoints/epoch=$E-*.ckpt | head -1); OUT=data/eval/p15/${ARM}_seed${SEED}_e$E
    echo "== eval $CK $(date)"
    for OCC in 0 0.085; do
      $PY perturb_eval.py -c $CK -o $OUT --n_test 300 --obs_sigma 0 --act_sigma 0 --occ_rate $OCC 2>&1 | grep -E "mean_score|Error|Traceback"
    done
    for PN in 0.1 0.3; do
      $PY perturb_eval.py -c $CK -o $OUT --n_test 300 --obs_sigma 0 --act_sigma 0 --occ_rate 0.085 \
        --eval_obs_noise $PN --past_only --tag _pn$PN 2>&1 | grep -E "mean_score|Error|Traceback"
    done
  done
done
echo "== done $(date)"
