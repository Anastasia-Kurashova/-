#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
export MUJOCO_GL=${MUJOCO_GL:-egl}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
run() {
  local name=$1; shift
  mkdir -p "logs/$name"
  "$PYTHON" -u train.py --exp_name "$name" "$@" 2>&1 | tee "logs/$name/train.log"
  local ckpt
  ckpt=$(find "logs/$name" -name 'model_*.pt' | sort -V | tail -1)
  test -n "$ckpt"
  "$PYTHON" -u inference.py --checkpoint "$ckpt" --episodes 10 --seed 42 --record "logs/$name/inference.mp4" 2>&1 | tee "logs/$name/inference.log"
}
run baseline
run max_iters_500 --max_iters 500
run box_target_strong --reward_key box_target --reward_value 40
run qpos_strong --reward_key robot_target_qpos --reward_value 30
run lr_3e_4 --learning_rate 0.0003
