#!/usr/bin/env bash
set -euo pipefail

CONFIG_FILE=${CONFIG_FILE:-"./torchtitan/models/qwen3/train_configs/qwen3_8b_40k_fsdp2_epfsdp4.toml"}
NGPU=${NGPU:-"8"}
LOG_RANK=${LOG_RANK:-0}

CONFIG_FILE="$CONFIG_FILE" NGPU="$NGPU" LOG_RANK="$LOG_RANK" ./run_train.sh "$@"
