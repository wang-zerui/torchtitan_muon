"""Validate pre-reduce-scatter momentum injection for Muon/FSDP.

Run with: `torchrun --standalone --nproc_per_node=8 scripts/test_muon_pre_rs_momentum.py`

This uses CPU + gloo; no GPUs required. It compares two pathways:
1) Baseline: reduce-scatter(avg) gradients, then M <- mu*M + grad_shard.
2) Proposed: add scaled momentum into the local shard before reduce-scatter,
   take the RS output as the updated momentum.

The script prints max absolute difference and exits with nonzero if mismatch.
"""

import os
import sys
import torch
import torch.distributed as dist


def init_dist():
    dist.init_process_group("gloo")


def build_full_grad(shape, rank):
    torch.manual_seed(1234 + rank)
    return torch.randn(shape, dtype=torch.float32)


def main():
    init_dist()
    world_size = dist.get_world_size()
    rank = dist.get_rank()

    # 2D tensor so we can shard dim0 cleanly across ranks
    rows = 32
    cols = 16
    assert rows % world_size == 0, "rows must be divisible by world size"
    shard_rows = rows // world_size

    mu = 0.9

    full_grad = build_full_grad((rows, cols), rank)

    # Momentum shard for this rank
    torch.manual_seed(2024 + rank)
    m_shard_prev = torch.randn((shard_rows, cols))

    # ----- Path A: baseline (post-RS momentum update) -----
    input_a = full_grad.chunk(world_size, dim=0)
    input_a = torch.cat(input_a, dim=0).contiguous()
    out_a = torch.empty_like(input_a[: shard_rows])
    dist.reduce_scatter_tensor(out_a, input_a, op=dist.ReduceOp.AVG)
    m_a = mu * m_shard_prev + out_a

    # ----- Path B: pre-RS momentum injection -----
    # add world_size * mu * m_shard_prev into this rank's slice before RS (AVG)
    full_grad_b = full_grad.clone()
    start = rank * shard_rows
    end = start + shard_rows
    full_grad_b[start:end] += world_size * mu * m_shard_prev

    input_b = full_grad_b.chunk(world_size, dim=0)
    input_b = torch.cat(input_b, dim=0).contiguous()
    out_b = torch.empty_like(out_a)
    dist.reduce_scatter_tensor(out_b, input_b, op=dist.ReduceOp.AVG)
    m_b = out_b  # already includes the momentum contribution

    diff = (m_a - m_b).abs().max()
    if rank == 0:
        print(f"world_size={world_size} mu={mu} max_diff={diff.item():.3e}")
    dist.barrier()
    if diff > 1e-6:
        sys.exit(1)


if __name__ == "__main__":
    main()
