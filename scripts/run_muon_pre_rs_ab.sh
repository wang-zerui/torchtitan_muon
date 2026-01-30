#!/usr/bin/env bash
set -euo pipefail

# One-stop A/B runner and analyzer for Muon pre-RS momentum.
# Usage: NGPU=8 ./scripts/run_muon_pre_rs_ab.sh

NGPU=${NGPU:-8}
CONFIG=${CONFIG:-"torchtitan/models/qwen3/train_configs/qwen3_8b_muon_rs_ab.toml"}
TRAIN_FILE=${TRAIN_FILE:-"torchtitan.train"}
OUT_DIR=${OUT_DIR:-"./outputs/qwen3_muon_pre_rs_ab"}

mkdir -p "${OUT_DIR}"

run_once() {
  local tag=$1
  local pre_rs_flag=$2
  local log_file="${OUT_DIR}/${tag}.log"

  echo "=== Running ${tag} (TORCHTITAN_PRE_RS_MOMENTUM=${pre_rs_flag}) ==="
  (
    TORCHTITAN_PRE_RS_MOMENTUM=${pre_rs_flag} \
    TORCHTITAN_LOG_FSDP_MOMENTUM=0 \
    LOG_RANK=0 \
    PYTORCH_NO_CUDA_MEMORY_CACHING=1 \
    torchrun --nproc_per_node=${NGPU} --rdzv_backend c10d --rdzv_endpoint="localhost:0" \
      --local-ranks-filter 0 --role rank --tee 3 \
      -m ${TRAIN_FILE} --job.config_file ${CONFIG} \
      --metrics.log_freq=1 \
      --profiling.profiler_trace=
  ) 2>&1 | tee "${log_file}"
  test ${PIPESTATUS[0]} -eq 0
}

run_once "baseline" 0
run_once "pre_rs" 1