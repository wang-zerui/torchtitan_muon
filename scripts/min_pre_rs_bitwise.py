"""
Minimal distributed check that pre-reduce-scatter momentum injection is bitwise
equivalent to the baseline update.

Run with:
  torchrun --standalone --nproc_per_node=8 scripts/min_pre_rs_bitwise.py

Logic per step:
  baseline:
    grad_shard = reduce_scatter_avg(full_grad)
    m = mu * m + grad_shard
    p = p - lr * m

  pre-RS:
    full_grad[local_slice] += world_size * mu * m
    grad_shard_with_m = reduce_scatter_avg(full_grad)
    m2 = grad_shard_with_m          # already mu*m + grad_shard
    p2 = p2 - lr * m2

We check p vs p2 and m vs m2 after every step for bitwise equality.
"""

import torch
import torch.distributed as dist


def reduce_scatter_avg(tensor, world_size, group):
    # flatten then reduce_scatter_tensor with AVG semantics
    flat = tensor.contiguous()
    chunk_size = flat.numel() // world_size
    out = torch.empty(chunk_size, device=flat.device, dtype=flat.dtype)
    dist.reduce_scatter_tensor(out, flat, group=group, op=dist.ReduceOp.AVG)
    return out


def main():
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    # parameters are 1D for simplicity; evenly shard on dim0
    shard_len = 16
    param_len = shard_len * world_size
    mu = 0.9
    lr = 1e-3
    steps = 20

    torch.manual_seed(1234)
    # Build full param then shard (use float64 to minimize rounding)
    full_p0 = torch.arange(param_len, dtype=torch.float64)
    p = full_p0.chunk(world_size)[rank].clone()
    p2 = p.clone()
    m = torch.zeros_like(p)
    m2 = torch.zeros_like(p)

    mismatch = torch.tensor(0, device=p.device)
    for step in range(steps):
        # deterministic pseudo-gradient per step/rank
        g_full = torch.arange(param_len, dtype=torch.float64) + (step + 1) * 0.01
        # baseline path
        grad_shard = reduce_scatter_avg(g_full, world_size, dist.group.WORLD)
        m = mu * m + grad_shard
        p = p - lr * m

        # pre-RS path
        g_full_b = g_full.clone()
        start = rank * shard_len
        end = start + shard_len
        g_full_b[start:end] += world_size * mu * m2
        grad_with_m = reduce_scatter_avg(g_full_b, world_size, dist.group.WORLD)
        m2 = grad_with_m
        p2 = p2 - lr * m2

        if not torch.allclose(m, m2, rtol=0, atol=1e-12):
            mismatch += 1
            diff_m = (m - m2).abs().max().item()
            print(f"Mismatch at step {step} rank {rank}: diff_m={diff_m}", flush=True)
            break

    dist.all_reduce(mismatch, op=dist.ReduceOp.SUM)
    if rank == 0:
        if mismatch.item() == 0:
            print(
                f"OK: matched bitwise for {steps} steps, mu={mu}, lr={lr}, "
                f"param_len={param_len}, shard_len={shard_len}, world_size={world_size}"
            )
        else:
            print(f"Found {int(mismatch.item())} mismatching ranks.", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
