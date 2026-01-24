#!/usr/bin/env bash
set -euo pipefail

CONFIG_FILE=${CONFIG_FILE:-"./torchtitan/models/qwen3/train_configs/qwen3_232b_a22b_muon.toml"}
TRAIN_FILE=${TRAIN_FILE:-"torchtitan.train"}

NNODES=${NNODES:-1}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-"29500"}
RDZV_ID=${RDZV_ID:-"qwen3-muon"}
LOG_RANK=${LOG_RANK:-0}

WORLD_SIZE=$((NNODES * NPROC_PER_NODE))
export CONFIG_FILE WORLD_SIZE

# # Validate parallel degrees vs world size and Muon constraints.
# python3 - <<'PY'
# import os
# import sys

# try:
#     import tomllib  # type: ignore[attr-defined]
# except ModuleNotFoundError:
#     import tomli as tomllib  # type: ignore[no-redef]

# config_path = os.environ["CONFIG_FILE"]
# world_size = int(os.environ["WORLD_SIZE"])

# cfg = tomllib.load(open(config_path, "rb"))
# p = cfg.get("parallelism", {})
# dp_rep = int(p.get("data_parallel_replicate_degree", 1))
# dp_shard = p.get("data_parallel_shard_degree", 1)
# cp = int(p.get("context_parallel_degree", 1))
# tp = int(p.get("tensor_parallel_degree", 1))
# pp = int(p.get("pipeline_parallel_degree", 1))
# ep = int(p.get("expert_parallel_degree", 1))
# etp = int(p.get("expert_tensor_parallel_degree", 1))

# if dp_shard == -1:
#     denom = dp_rep * cp * tp * pp
#     if world_size % denom != 0:
#         raise SystemExit(
#             f"World size {world_size} not divisible by dp_rep*cp*tp*pp={denom}."
#         )
#     dp_shard = world_size // denom

# expected_world = dp_rep * dp_shard * cp * tp * pp
# if expected_world != world_size:
#     raise SystemExit(
#         f"Config expects world size {expected_world}, but NNODES*NPROC_PER_NODE={world_size}."
#     )

# if dp_shard % ep != 0:
#     sys.stderr.write(
#         f"Warning: dp_shard ({dp_shard}) not divisible by expert_parallel_degree ({ep}); "
#         "MoE FSDP may be imbalanced.\n"
#     )

# # Muon limitation: FSDP + TP together are unsupported.
# fsdp_enabled = dp_shard * cp > 1
# tp_enabled = tp > 1
# if fsdp_enabled and tp_enabled:
#     raise SystemExit(
#         "Muon does not support FSDP+TP; set tensor_parallel_degree=1 or disable FSDP."
#     )

# print(
#     f"[check] world_size={world_size}, dp_rep={dp_rep}, dp_shard={dp_shard}, "
#     f"cp={cp}, tp={tp}, pp={pp}, ep={ep}, etp={etp}"
# )
# PY

PYTORCH_ALLOC_CONF="expandable_segments:True" \
/cpfs/user/wangzerui/my_envs/miniconda3/envs/torchtitan/bin/python -m torch.distributed.run --nnodes="${NNODES}" --nproc_per_node="${NPROC_PER_NODE}" \
    --node_rank="${NODE_RANK}" --rdzv_backend=c10d \
    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" --rdzv_id="${RDZV_ID}" \
    --local-ranks-filter "${LOG_RANK}" --role rank --tee 3 \
    -m "${TRAIN_FILE}" --job.config_file "${CONFIG_FILE}" "$@"
