# mypy: allow-untyped-defs
"""
Lightweight debugging utilities for FSDP.

This module keeps a weak registry of optimizers so that FSDP can peek at
optimizer state (e.g., momentum) when requested, without introducing tight
coupling between the FSDP implementation and optimizer code.

To avoid polluting training logs and adding overhead, momentum logging is
disabled by default and can be enabled with the environment variable
``TORCHTITAN_LOG_FSDP_MOMENTUM=1``. Set
``TORCHTITAN_LOG_FSDP_MOMENTUM_ALL_RANKS=1`` to log on every rank instead of
only rank 0.
"""

from __future__ import annotations

import os
import weakref
from collections.abc import Iterable
from typing import Any, TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.optim import Optimizer

if TYPE_CHECKING:  # Avoid import cycle at runtime
    from ._fsdp_param import FSDPParam


_optimizer_registry: list[weakref.ReferenceType[Optimizer]] = []
# Maps param id -> (mu, nesterov) for Muon
_muon_hparams: dict[int, tuple[float, bool]] = {}


def _flatten_optimizers(optimizers: Optimizer | Iterable[Optimizer]):
    """Yield optimizers from containers or nested iterables."""

    if isinstance(optimizers, Optimizer):
        yield optimizers
        # OptimizersContainer exposes the inner optimizers via the `optimizers`
        # attribute; include them so we can look up param state directly.
        inner_opts = getattr(optimizers, "optimizers", None)
        if inner_opts is not None:
            for inner_opt in inner_opts:
                if isinstance(inner_opt, Optimizer):
                    yield inner_opt
    elif isinstance(optimizers, Iterable):
        for opt in optimizers:
            yield from _flatten_optimizers(opt)


def register_optimizers_for_momentum_logging(
    optimizers: Optimizer | Iterable[Optimizer],
) -> None:
    """
    Save weak references to active optimizers for momentum logging.

    Safe to call multiple times; the registry will be refreshed with the most
    recent optimizers passed in.
    """

    _optimizer_registry.clear()
    seen: set[int] = set()
    for opt in _flatten_optimizers(optimizers):
        opt_id = id(opt)
        if opt_id in seen:
            continue
        seen.add(opt_id)
        _optimizer_registry.append(weakref.ref(opt))


def register_muon_param_hparams(param: torch.nn.Parameter, mu: float, nesterov: bool):
    _muon_hparams[id(param)] = (mu, nesterov)


def register_muon_optimizer(optimizer: Optimizer) -> None:
    """Record Muon hyperparameters per-param for pre-RS momentum injection."""

    for group in optimizer.param_groups:
        mu = group.get("mu")
        nesterov = group.get("nesterov", False)
        if mu is None:
            continue
        for p in group.get("params", []):
            if isinstance(p, torch.nn.Parameter):
                register_muon_param_hparams(p, float(mu), bool(nesterov))


def _iter_registered_optimizers():
    """Yield live optimizers and prune dead weak references."""

    alive_refs: list[weakref.ReferenceType[Optimizer]] = []
    for opt_ref in _optimizer_registry:
        opt = opt_ref()
        if opt is None:
            continue
        alive_refs.append(opt_ref)
        yield opt
    _optimizer_registry[:] = alive_refs


def _find_state_for_param(param: torch.nn.Parameter) -> dict[str, Any] | None:
    """Return the optimizer state dict for ``param`` if registered."""

    for opt in _iter_registered_optimizers():
        if param in opt.state:
            return opt.state[param]
    return None


def _get_momentum_from_state(state: dict[str, Any]) -> tuple[str, torch.Tensor] | None:
    """Pick a momentum-like tensor from a state dict if present."""

    # Cover common keys across SGD/Lion/Adam-style optimizers and custom ones
    # in this repo (Dion, Muon).
    for key in ("momentum", "momentum_buffer", "exp_avg", "m"):
        tensor = state.get(key)
        if torch.is_tensor(tensor) or isinstance(tensor, DTensor):
            return key, tensor
    return None


def add_momentum_pre_reduce_scatter(
    fsdp_param: "FSDPParam",
    unsharded_grad: torch.Tensor,
    reduce_scatter_group: dist.ProcessGroup | None,
) -> None:
    """
    Optionally inject momentum into the local shard of ``unsharded_grad`` before
    reduce-scatter so that the RS output equals ``mu*M + grad_avg``.

    Conditions:
    - Enabled only when TORCHTITAN_PRE_RS_MOMENTUM=1.
    - Only applies to Muon parameters registered via register_muon_optimizer.
    """

    if os.getenv("TORCHTITAN_PRE_RS_MOMENTUM", "0") != "1":
        return
    if reduce_scatter_group is None:
        return
    world_size = reduce_scatter_group.size()
    rank = reduce_scatter_group.rank()

    state = _find_state_for_param(fsdp_param.sharded_param)
    if not state:
        return
    momentum_entry = _get_momentum_from_state(state)
    if momentum_entry is None:
        return
    _, momentum_tensor = momentum_entry

    mu_pair = _muon_hparams.get(id(fsdp_param.sharded_param))
    if mu_pair is None:
        return
    mu, _ = mu_pair

    try:
        m_local = (
            momentum_tensor.to_local()
            if isinstance(momentum_tensor, DTensor)
            else momentum_tensor
        )
    except Exception:
        return

    shard_dim = fsdp_param.fsdp_placement.dim
    dim_size = unsharded_grad.size(shard_dim)
    if dim_size % world_size != 0:
        return
    shard_len = dim_size // world_size
    start = rank * shard_len
    end = start + shard_len

    # Build slice
    slc = [slice(None)] * unsharded_grad.dim()
    slc[shard_dim] = slice(start, end)

    unsharded_grad[tuple(slc)] += mu * world_size * m_local


def log_momentum_before_reduce_scatter(fsdp_params: list["FSDPParam"], tag: str = "") -> None:
    """
    Print momentum shard statistics before the post-bwd reduce-scatter.

    The print includes global shape (for DTensor this is the global shape),
    local shard shape, sum, and mean of the local shard. Logging is gated by
    ``TORCHTITAN_LOG_FSDP_MOMENTUM`` to avoid overhead in normal runs.
    """

    if os.getenv("TORCHTITAN_LOG_FSDP_MOMENTUM", "0") != "1":
        return

    log_all_ranks = os.getenv("TORCHTITAN_LOG_FSDP_MOMENTUM_ALL_RANKS", "0") == "1"
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    if not log_all_ranks and rank != 0:
        return

    for fsdp_param in fsdp_params:
        param = fsdp_param.sharded_param
        state = _find_state_for_param(param)
        if not state:
            continue

        momentum_entry = _get_momentum_from_state(state)
        if momentum_entry is None:
            continue
        momentum_key, momentum_tensor = momentum_entry

        try:
            local_tensor = (
                momentum_tensor.to_local()
                if isinstance(momentum_tensor, DTensor)
                else momentum_tensor
            )
        except Exception:
            # If redistribution fails, skip logging for this parameter.
            continue

        with torch.no_grad():
            # Compute shard stats; avoid global reductions to keep this cheap.
            shard_sum = local_tensor.sum().item()
            shard_mean = local_tensor.mean().item()

        global_shape = tuple(momentum_tensor.shape)
        shard_shape = tuple(local_tensor.shape)
        fqn = fsdp_param._param_fqn or "<unknown>"
        prefix = "[FSDP momentum debug]"
        location = f"rank={rank}"
        extra_tag = f" {tag}" if tag else ""
        print(
            f"{prefix}{extra_tag} {location} param={fqn} key={momentum_key} "
            f"global_shape={global_shape} shard_shape={shard_shape} "
            f"sum={shard_sum:.6e} mean={shard_mean:.6e}",
            flush=True,
        )
