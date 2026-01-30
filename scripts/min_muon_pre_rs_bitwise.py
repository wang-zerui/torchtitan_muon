"""
Minimal distributed check for Muon momentum update:
- Baseline: RS(avg) -> muon_update_pre_orthogonalize (casts grad to momentum dtype).
- Pre-RS: inject mu*m before RS, then use Muon pre_rs_momentum path logic.

This isolates the momentum update (no Newton-Schulz) to see if pre-RS injection
is bitwise aligned with the baseline under bfloat16 momentum and float32 grads.

Run:
  torchrun --standalone --nproc_per_node=8 scripts/min_muon_pre_rs_bitwise.py
"""

import torch
import torch.distributed as dist

from torchtitan.components.optimizers.muon import muon_update_pre_orthogonalize


def reduce_scatter_avg(tensor, world_size, group):
    flat = tensor.contiguous()
    chunk_size = flat.numel() // world_size
    out = torch.empty(chunk_size, device=flat.device, dtype=flat.dtype)
    dist.reduce_scatter_tensor(out, flat, group=group, op=dist.ReduceOp.AVG)
    return out


def baseline_step(m, g_full, mu, group):
    ws = dist.get_world_size(group)
    g_shard = reduce_scatter_avg(g_full, ws, group)
    G = [g_shard]
    M = [m]
    # muon_update_pre_orthogonalize casts grad to momentum dtype inside
    U = muon_update_pre_orthogonalize(
        G=G,
        M=M,
        momentum=torch.tensor(mu, dtype=torch.float32),
        nesterov=False,
    )
    return M[0], U[0]


def pre_rs_step(m, g_full, mu, group):
    ws = dist.get_world_size(group)
    rank = dist.get_rank(group)
    shard_len = g_full.numel() // ws
    start = rank * shard_len
    end = start + shard_len

    g_b = g_full.clone()
    g_b[start:end] += ws * mu * m.float()  # inject in float32 like FSDP path

    g_with_m = reduce_scatter_avg(g_b, ws, group)  # float32

    m_prev = m
    g = g_with_m  # float32
    grad_rec = g - mu * m_prev  # m_prev bf16 -> upcast
    m_prev.copy_(g)  # copies float32 into bf16 (rounding)
    u = g
    u = u.float()
    return m_prev, u


def main():
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    ws = dist.get_world_size()

    shard_len = 16
    param_len = shard_len * ws
    mu = 0.9
    steps = 5

    torch.manual_seed(1234)
    m = torch.zeros(shard_len, dtype=torch.float32)   # momentum in fp32
    m2 = torch.zeros_like(m)

    mismatch = torch.tensor(0, device="cpu")

    for step in range(steps):
        g_full = torch.arange(param_len, dtype=torch.float32) + (step + 1) * 0.01
        g_full = g_full.to(torch.bfloat16)

        m, u = baseline_step(m, g_full.float(), mu, dist.group.WORLD)
        m2, u2 = pre_rs_step(m2, g_full.float(), mu, dist.group.WORLD)

        if not torch.equal(m, m2) or not torch.equal(u, u2):
            diff_m = (m.float() - m2.float()).abs().max().item()
            diff_u = (u.float() - u2.float()).abs().max().item()
            print(
                f"Mismatch at step {step} rank {rank}: diff_m={diff_m}, diff_u={diff_u}",
                flush=True,
            )
            mismatch += 1
            break

    dist.all_reduce(mismatch, op=dist.ReduceOp.SUM)
    if rank == 0:
        if mismatch.item() == 0:
            print(
                f"OK: momentum path bitwise matched for {steps} steps "
                f"(mu={mu}, shard_len={shard_len}, ws={ws})"
            )
        else:
            print(f"Found {int(mismatch.item())} mismatching ranks.")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
