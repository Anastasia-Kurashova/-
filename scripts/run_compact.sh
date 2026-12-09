#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_COMPILATION_CACHE_DIR="$PWD/.jax_cache"
run() {
  local name=$1 iters=$2; shift 2
  mkdir -p "logs/$name"
  local target=$((iters-1))
  if [[ ! -f "logs/$name/model_$target.pt" ]]; then
    local last=$(find "logs/$name" -name 'model_*.pt' | sort -V | tail -1)
    if [[ -n "$last" ]]; then
      local prev=${last##*model_}; prev=${prev%.pt}
      "$PYTHON" -u train.py --exp_name "$name" --num_envs 64 --max_iters "$((iters-prev))" --save_interval 10 --resume "$last" "$@" 2>&1 | tee -a "logs/$name/train.log"
    else
      "$PYTHON" -u train.py --exp_name "$name" --num_envs 64 --max_iters "$iters" --save_interval 10 "$@" 2>&1 | tee "logs/$name/train.log"
    fi
  fi
}
run max_iters_50 51
run box_target_strong 101 --reward_key box_target --reward_value 40
run qpos_strong 101 --reward_key robot_target_qpos --reward_value 30
run lr_3e_4 101 --learning_rate 0.0003
for name in baseline max_iters_50 box_target_strong qpos_strong lr_3e_4; do
  step=100; [[ "$name" == max_iters_50 ]] && step=50
  if ! grep -q 'success rate =' "logs/$name/inference.log" 2>/dev/null; then
    "$PYTHON" -u inference.py --checkpoint "logs/$name/model_$step.pt" --episodes 10 --seed 42 --headless 2>&1 | tee "logs/$name/inference.log"
  fi
done
