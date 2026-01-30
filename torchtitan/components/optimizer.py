# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import functools
import os
from typing import Any, Callable, Generic, Iterator, TypeVar

import torch
import torch.distributed.tensor
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl
from torch.distributed.checkpoint.state_dict import (
    get_optimizer_state_dict,
    set_optimizer_state_dict,
    StateDictOptions,
)
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.tensor import Replicate
from torch.optim import Optimizer

from torchtitan.components.ft import FTManager, has_torchft
from torchtitan.config import Optimizer as OptimizerConfig, TORCH_DTYPE_MAP
from torchtitan.distributed import ParallelDims
from torchtitan.tools.logging import logger
from torchtitan.distributed.fsdp._fully_shard._fsdp_debug import (
    register_optimizers_for_momentum_logging,
    register_muon_optimizer,
)

__all__ = [
    "OptimizersContainer",
    "build_optimizers",
    "build_optimizers_with_moe_load_balancing",
]


if has_torchft:
    import torchft as ft


T = TypeVar("T", bound=Optimizer)


def _maybe_register_fsdp_momentum_logging(optimizers) -> None:
    """Register optimizers for FSDP momentum logging (env-gated)."""

    if os.getenv("TORCHTITAN_LOG_FSDP_MOMENTUM", "0") != "1":
        return
    # Best-effort: if debug helper is present, register; otherwise silently skip.
    try:
        register_optimizers_for_momentum_logging(optimizers)
    except Exception:
        return


def _maybe_register_muon_hparams(optimizers) -> None:
    """Record Muon hyperparams for pre-RS momentum injection (env-gated)."""

    if os.getenv("TORCHTITAN_PRE_RS_MOMENTUM", "0") != "1":
        return
    try:
        for opt in optimizers if isinstance(optimizers, list) else [optimizers]:
            register_muon_optimizer(opt)
    except Exception:
        return


class OptimizersContainer(Optimizer, Stateful, Generic[T]):
    """A container for multiple optimizers.

    This class is used to wrap multiple optimizers into a single object that can be
    used to reduce the complexity of the training loop. This mimics the behavior of
    ``torch.optim.Optimizer``. This class currently only supports ``Adam`` and ``AdamW``.

    **Note**
    Users who want to customize the optimizer behavior can inherit from this class and
    extend the functionality as needed. The following methods must follow the same signature
    as ``torch.optim.Optimizer`` class: ``step()``, ``zero_grad()``, ``state_dict()``,
    ``load_state_dict()``.

    **Limitations**
    This class assumes that all the optimizers are the same type and have the same
    configurations. With this assumption, TorchTitan can support lr scheduler resharding
    (e.g., loading a checkpoint with a different number of GPUs and/or different
    parallelization strategy). Note that ``get_optimizer_state_dict`` already enables the
    resharding for the optimizer state but not for the lr scheduler state, hence the limitation.

    Args:
        model_parts (List[nn.Module]): List of model parts to be optimized.
        optimizer_kwargs (Dict[str, Any]): Keyword arguments for the optimizers.
        name (str): Name of the optimizers.
    """

    optimizers: list[T]
    model_parts: list[nn.Module]

    def __init__(
        self,
        model_parts: list[nn.Module],
        optimizer_cls: type[T],
        optimizer_kwargs: dict[str, Any],
    ) -> None:
        all_params = []
        self.optimizers = []
        self.model_parts = model_parts
        for model in self.model_parts:
            params = [p for p in model.parameters() if p.requires_grad]
            self.optimizers.append(optimizer_cls(params, **optimizer_kwargs))
            all_params.extend(params)
        self._validate_length(len(self.model_parts))
        self._post_init(all_params, optimizer_kwargs)
        _maybe_register_fsdp_momentum_logging(self.optimizers)
        _maybe_register_muon_hparams(self.optimizers)

    def __iter__(self) -> Iterator[T]:
        return iter(self.optimizers)

    def __len__(self) -> int:
        return len(self.optimizers)

    # pyrefly: ignore [bad-override]
    def step(self, *args, **kwargs) -> None:
        for optimizer in self.optimizers:
            optimizer.step(*args, **kwargs)

    def zero_grad(self, *args, **kwargs) -> None:
        for optimizer in self.optimizers:
            optimizer.zero_grad(*args, **kwargs)

    def _maybe_synchronize_for_checkpoint(self) -> None:
        for optimizer in self.optimizers:
            sync_fn = getattr(optimizer, "synchronize_for_checkpoint", None)
            if callable(sync_fn):
                sync_fn()

    def state_dict(self) -> dict[str, Any]:
        self._maybe_synchronize_for_checkpoint()
        func = functools.partial(
            get_optimizer_state_dict,
            options=StateDictOptions(flatten_optimizer_state_dict=True),
        )
        return {
            k: v
            for sd in map(func, self.model_parts, self.optimizers)
            for k, v in sd.items()
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        func = functools.partial(
            set_optimizer_state_dict,
            optim_state_dict=state_dict,
            options=StateDictOptions(flatten_optimizer_state_dict=True),
        )
        list(map(func, self.model_parts, self.optimizers))

    def _validate_length(self, expected_length: int) -> None:
        assert expected_length == len(self.optimizers), (
            "Must pass one optimizer per model part or per param if "
            "using OptimizersInBackwardContainer."
        )

    def _post_init(
        self, all_params: list[nn.Parameter], optimizer_kwargs: dict[str, Any]
    ) -> None:
        # We need to call Optimizer.__init__() to initialize some necessary optimizer
        # functionality such as hooks.
        Optimizer.__init__(self, all_params, optimizer_kwargs)


class GroupedOptimizersContainer(OptimizersContainer):
    def __init__(
        self,
        model_parts: list[nn.Module],
        optimizer_cls: type[T],
        optimizer_kwargs: dict[str, Any],
        param_group_fn: Callable[[nn.Module], list[dict[str, Any]]],
    ) -> None:
        all_params: list[nn.Parameter] = []
        self.optimizers = []
        self.model_parts = model_parts
        for model in self.model_parts:
            param_groups = param_group_fn(model)
            self.optimizers.append(optimizer_cls(param_groups, **optimizer_kwargs))
            for group in param_groups:
                all_params.extend(group["params"])
        self._validate_length(len(self.model_parts))
        self._post_init(all_params, optimizer_kwargs)
        _maybe_register_fsdp_momentum_logging(self.optimizers)
        _maybe_register_muon_hparams(self.optimizers)


class OptimizersInBackwardContainer(OptimizersContainer):
    """OptimizersContainer for executing ``optim.step()`` in backward pass.

    This class extend ``OptimizersContainer`` to support optimizer step in
    backward pass. ``step()`` and ``zero_grad()`` are no-op in this class.
    Instead, ``register_post_accumulate_grad_hook`` is used to register a hook to
    execute these methods when the gradient is accumulated.
    """

    def __init__(
        self,
        model_parts: list[nn.Module],
        optimizer_cls: type[T],
        optimizer_kwargs: dict[str, Any],
    ) -> None:
        all_params = []
        self.model_parts = model_parts

        optim_dict = {}
        for model in self.model_parts:
            for p in model.parameters():
                if p.requires_grad:
                    optim_dict[p] = optimizer_cls([p], **optimizer_kwargs)
                all_params.append(p)

        def optim_hook(param) -> None:
            optim_dict[param].step()
            optim_dict[param].zero_grad()

        for model in self.model_parts:
            for param in model.parameters():
                if param.requires_grad:
                    param.register_post_accumulate_grad_hook(optim_hook)

        self.optimizers = list(optim_dict.values())

        self._validate_length(
            sum(len(list(model.parameters())) for model in self.model_parts)
        )
        self._post_init(all_params, optimizer_kwargs)

    # pyrefly: ignore [bad-override]
    def step(self) -> None:
        pass

    # pyrefly: ignore [bad-override]
    def zero_grad(self) -> None:
        pass


class FTOptimizersContainer(OptimizersContainer):
    def __init__(
        self,
        model_parts: list[nn.Module],
        optimizer_cls: type[T],
        optimizer_kwargs: dict[str, Any],
        ft_manager: "ft.Manager",
        use_ft_optimizer: bool = True,
    ) -> None:
        super().__init__(model_parts, optimizer_cls, optimizer_kwargs)

        # Force to initialize the optimizer state so that `optim.step()`
        # won't be called by state_dict() and load_state_dict().
        _ = {
            k: v
            for sd in map(get_optimizer_state_dict, model_parts, self.optimizers)
            for k, v in sd.items()
        }
        self.cache_state_dict: dict[str, Any] = {}
        self._ft_optimizer = ft.Optimizer(ft_manager, self)
        # Whether to determine quorum using FT.optimizer,
        # in semi-sync training we use the synchronization step to start quorum
        self._use_ft_optimizer: bool = use_ft_optimizer
        _maybe_register_fsdp_momentum_logging(self.optimizers)
        _maybe_register_muon_hparams(self.optimizers)

    def init_cache_state_dict(self) -> None:
        self.cache_state_dict = super().state_dict()

    def state_dict(self) -> dict[str, Any]:
        return self.cache_state_dict

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # We have to invalidate the `cache_state_dict` because optimizer uses
        # assign instead of copy when doing `load_state_dict()`. Without
        # invalidating the `cache_state_dict`, there will be memory leakage.
        self.cache_state_dict = {}
        super().load_state_dict(state_dict)
        self.init_cache_state_dict()

    def step(self, *args, **kwargs) -> None:
        """Calling the correct step() depending on the caller.

        TorchFT's OptimizerWrapper.step() is designed to be called only once
        per train step per ft.Manager regardless how many optimizers are used.
        Hence we will need to appropriately dispatch the call.
        """
        if self._use_ft_optimizer:
            self._use_ft_optimizer = False
            self._ft_optimizer.step(*args, **kwargs)
            self._use_ft_optimizer = True
        else:
            super().step(*args, **kwargs)

    def zero_grad(self, *args, **kwargs) -> None:
        """Calling the correct zero_grad() depending on the caller.

        Check the comment in ``step()``.
        """
        if self._use_ft_optimizer:
            self._use_ft_optimizer = False
            self._ft_optimizer.zero_grad(*args, **kwargs)
            self._use_ft_optimizer = True
        else:
            super().zero_grad(*args, **kwargs)


def _map_dtype(dtype_name: str | None, field_name: str) -> torch.dtype | None:
    if dtype_name is None:
        return None
    if dtype_name not in TORCH_DTYPE_MAP:
        raise ValueError(
            f"Unsupported {field_name} value '{dtype_name}'. "
            f"Supported values: {list(TORCH_DTYPE_MAP.keys())}."
        )
    return TORCH_DTYPE_MAP[dtype_name]


def _build_matrix_scalar_param_groups(
    model: nn.Module,
    *,
    matrix_algorithm: str,
    scalar_algorithm: str,
    is_matrix_param: Callable[[nn.Parameter], bool],
) -> list[dict[str, Any]]:
    matrix_params: list[nn.Parameter] = []
    scalar_params: list[nn.Parameter] = []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if is_matrix_param(param):
            matrix_params.append(param)
        else:
            scalar_params.append(param)

    param_groups: list[dict[str, Any]] = []
    if matrix_params:
        param_groups.append({"params": matrix_params, "algorithm": matrix_algorithm})
    if scalar_params:
        param_groups.append({"params": scalar_params, "algorithm": scalar_algorithm})
    return param_groups


def _has_dtensor_params(model_parts: list[nn.Module]) -> bool:
    for model in model_parts:
        for param in model.parameters():
            if isinstance(param, torch.distributed.tensor.DTensor):
                return True
    return False


def build_optimizers(
    model_parts: list[nn.Module],
    optimizer_config: OptimizerConfig,
    parallel_dims: ParallelDims,
    ft_manager: FTManager | None = None,
) -> OptimizersContainer:
    """Create a OptimizersContainer for the given model parts and job config.

    This function creates a ``OptimizersContainer`` for the given model parts.
    ``optimizer_config`` should define the correct optimizer name and parameters.
    This function currently supports creating ``OptimizersContainer`` and
    ``OptimizersInBackwardContainer``.

    **Note**
    Users who want to customize the optimizer behavior can create their own
    ``OptimizersContainer`` subclass and ``build_optimizers``. Passing the
    customized ``build_optimizers`` to ``TrainSpec`` will create the customized
    ``OptimizersContainer``.

    Args:
        model_parts (List[nn.Module]): List of model parts to be optimized.
        optimizer_config (OptimizerConfig): Optimizer config containing the optimizer name and parameters.
        parallel_dims (ParallelDims): Parallel dimensions for the model.
    """
    optim_in_bwd = optimizer_config.early_step_in_backward
    if optim_in_bwd:
        if parallel_dims.ep_enabled:
            raise NotImplementedError(
                "Optimizers in backward is not supported with Expert Parallel."
            )
        if parallel_dims.pp_enabled:
            raise NotImplementedError(
                "Optimizers in backward is not supported with Pipeline Parallel."
            )
        if ft_manager and ft_manager.enabled:
            raise NotImplementedError(
                "TorchFT is not supported with optimizers in backward."
            )

    name = optimizer_config.name
    name_lower = name.lower()
    lr = optimizer_config.lr
    mu = optimizer_config.mu
    beta1 = optimizer_config.beta1
    beta2 = optimizer_config.beta2
    eps = optimizer_config.eps
    weight_decay = optimizer_config.weight_decay

    if name_lower in {"dion", "muon"}:
        if optim_in_bwd:
            raise NotImplementedError(
                f"Optimizer in backward is not supported for {name}."
            )
        if ft_manager and ft_manager.enabled:
            raise NotImplementedError(f"TorchFT is not supported with {name}.")
        if optimizer_config.implementation != "for-loop":
            logger.warning(
                "Optimizer implementation '%s' is ignored for %s.",
                optimizer_config.implementation,
                name,
            )

        scalar_algorithm = optimizer_config.scalar_opt.lower()
        if scalar_algorithm not in {"lion", "adamw"}:
            raise ValueError(
                f"Unsupported scalar_opt '{optimizer_config.scalar_opt}' for {name}."
            )

        if name_lower == "dion":
            from torchtitan.components.optimizers import Dion, DionMixedPrecisionConfig

            replicate_mesh_grad_sync = optimizer_config.dion_replicate_mesh_grad_sync
            if replicate_mesh_grad_sync and parallel_dims.dp_replicate_enabled:
                logger.warning(
                    "Dion compressed DP sync is not compatible with TorchTitan's "
                    "default DDP/FSDP gradient sync. Overriding "
                    "dion_replicate_mesh_grad_sync to False."
                )
                replicate_mesh_grad_sync = False

            has_dtensor_params = _has_dtensor_params(model_parts)
            replicate_mesh = parallel_dims.get_optional_mesh("dp_replicate")
            if replicate_mesh is not None and not has_dtensor_params:
                replicate_mesh = replicate_mesh.get_group()

            mixed_precision_config = None
            momentum_dtype = _map_dtype(
                optimizer_config.dion_momentum_dtype, "dion_momentum_dtype"
            )
            variance_dtype = _map_dtype(
                optimizer_config.dion_variance_dtype, "dion_variance_dtype"
            )
            q_dtype = _map_dtype(optimizer_config.dion_q_dtype, "dion_q_dtype")
            if any(
                dtype is not None
                for dtype in (momentum_dtype, variance_dtype, q_dtype)
            ):
                mixed_precision_config = DionMixedPrecisionConfig(
                    momentum_dtype=momentum_dtype,
                    variance_dtype=variance_dtype,
                    Q_dtype=q_dtype,
                )

            optimizer_kwargs = {
                "replicate_mesh": replicate_mesh,
                "outer_shard_mesh": parallel_dims.get_optional_mesh("fsdp"),
                "inner_shard_mesh": parallel_dims.get_optional_mesh("tp"),
                "replicate_mesh_grad_sync": replicate_mesh_grad_sync,
                "rank_fraction": optimizer_config.dion_rank_fraction,
                "rank_multiple_of": optimizer_config.dion_rank_multiple_of,
                "lr": lr,
                "mu": mu,
                "betas": (beta1, beta2),
                "weight_decay": weight_decay,
                "epsilon": eps,
                "rcqr_oversample": optimizer_config.dion_oversample,
                "mixed_precision_config": mixed_precision_config,
            }

            param_group_fn = functools.partial(
                _build_matrix_scalar_param_groups,
                matrix_algorithm="dion",
                scalar_algorithm=scalar_algorithm,
                is_matrix_param=lambda p: p.ndim == 2,
            )
            return GroupedOptimizersContainer(
                model_parts, Dion, optimizer_kwargs, param_group_fn
            )

        if parallel_dims.fsdp_enabled and parallel_dims.tp_enabled:
            raise NotImplementedError(
                "Muon does not support FSDP+TP sharding; use Dion or disable one."
            )

        from torchtitan.components.optimizers import Muon

        distributed_mesh = (
            parallel_dims.get_optional_mesh("fsdp")
            or parallel_dims.get_optional_mesh("tp")
            or parallel_dims.get_optional_mesh("dp_replicate")
        )
        adjust_lr = optimizer_config.muon_adjust_lr
        if adjust_lr == "none":
            adjust_lr = None

        optimizer_kwargs = {
            "distributed_mesh": distributed_mesh,
            "lr": lr,
            "mu": mu,
            "betas": (beta1, beta2),
            "weight_decay": weight_decay,
            "cautious_wd": optimizer_config.muon_cautious_wd,
            "epsilon": eps,
            "nesterov": optimizer_config.muon_nesterov,
            "adjust_lr": adjust_lr,
            "flatten": optimizer_config.muon_flatten,
            "use_triton": optimizer_config.muon_use_triton,
        }
        param_group_fn = functools.partial(
            _build_matrix_scalar_param_groups,
            matrix_algorithm="muon",
            scalar_algorithm=scalar_algorithm,
            is_matrix_param=lambda p: p.ndim >= 2,
        )
        return GroupedOptimizersContainer(
            model_parts, Muon, optimizer_kwargs, param_group_fn
        )

    optim_implementation = optimizer_config.implementation
    assert optim_implementation in ["fused", "foreach", "for-loop"]

    fused = optim_implementation == "fused"
    foreach = optim_implementation == "foreach"

    optimizer_kwargs = {
        "lr": lr,
        "betas": (beta1, beta2),
        "eps": eps,
        "weight_decay": weight_decay,
        "fused": fused,
        "foreach": foreach,
    }

    optimizer_classes = {
        "adam": torch.optim.Adam,
        "adamw": torch.optim.AdamW,
    }
    if name_lower not in optimizer_classes:
        raise NotImplementedError(f"Optimizer {name} not added.")
    optimizer_cls = optimizer_classes[name_lower]

    if optim_in_bwd:
        return OptimizersInBackwardContainer(
            model_parts, optimizer_cls, optimizer_kwargs
        )

    if ft_manager and ft_manager.enabled:
        return FTOptimizersContainer(
            model_parts,
            optimizer_cls,
            optimizer_kwargs,
            ft_manager.manager,
            use_ft_optimizer=ft_manager.use_async_quorum,
        )

    return OptimizersContainer(model_parts, optimizer_cls, optimizer_kwargs)


def build_optimizers_with_moe_load_balancing(
    model_parts: list[nn.Module],
    optimizer_config: OptimizerConfig,
    parallel_dims: ParallelDims,
    ft_manager: FTManager | None = None,
) -> OptimizersContainer:
    optimizers = build_optimizers(
        model_parts=model_parts,
        optimizer_config=optimizer_config,
        parallel_dims=parallel_dims,
        ft_manager=ft_manager,
    )

    def _should_register_moe_balancing_hook(model_parts: list[nn.Module]) -> bool:
        for model_part in model_parts:
            # pyrefly: ignore [not-callable]
            for transformer_block in model_part.layers.values():
                # pyrefly: ignore [missing-attribute]
                if transformer_block.moe_enabled:
                    # Assumption: load_balance_coeff is set universally on all moe blocks.
                    # pyrefly: ignore [missing-attribute]
                    return bool(transformer_block.moe.load_balance_coeff)
        return False

    # for MoE auxiliary-loss-free load balancing
    def _is_recomputation_enabled(module):
        return getattr(module, "checkpoint_impl", None) is CheckpointImpl.NO_REENTRANT

    def _update_expert_bias(
        model_parts: list[nn.Module],
        parallel_dims: ParallelDims,
    ):
        loss_mesh = parallel_dims.get_optional_mesh("loss")
        # TODO: Currently this sync is blocking (thus exposed) and happens on the
        # default compute stream. Need to assess if this is OK performance-wise.
        tokens_per_expert_list = []
        for model_part in model_parts:
            # pyrefly: ignore [not-callable]
            for transformer_block in model_part.layers.values():
                # pyrefly: ignore [missing-attribute]
                if not transformer_block.moe_enabled:
                    continue
                # pyrefly: ignore [missing-attribute]
                if transformer_block.moe.load_balance_coeff is None:
                    return
                # pyrefly: ignore [missing-attribute]
                tokens_per_expert = transformer_block.moe.tokens_per_expert
                if _is_recomputation_enabled(transformer_block):
                    # TODO: This is a hack, we assume with full AC, the tokens_per_expert is counted twice.
                    # This does not affect to expert choice, but affects the experts usage metrics.
                    # We divide by 2 to correct for this double-counting due to recomputation
                    # TODO: new API to help determine if AC is enabled https://github.com/pytorch/pytorch/pull/160888
                    tokens_per_expert = tokens_per_expert // 2
                tokens_per_expert_list.append(tokens_per_expert)

        tokens_per_expert_by_layer = torch.vstack(tokens_per_expert_list)

        if loss_mesh is not None:
            if isinstance(tokens_per_expert_by_layer, torch.distributed.tensor.DTensor):
                tokens_per_expert_by_layer = tokens_per_expert_by_layer.redistribute(
                    placements=[Replicate()]
                    * tokens_per_expert_by_layer.device_mesh.ndim
                )
            else:
                # Perform single all-reduce to get global statistics across all processes
                pg = loss_mesh.get_group()
                torch.distributed.all_reduce(
                    tokens_per_expert_by_layer,
                    group=pg,
                    op=torch.distributed.ReduceOp.SUM,
                )

        moe_layer_idx = 0
        with torch.no_grad():
            for model_part in model_parts:
                # pyrefly: ignore [not-callable]
                for transformer_block in model_part.layers.values():
                    # pyrefly: ignore [missing-attribute]
                    if not transformer_block.moe_enabled:
                        continue
                    # pyrefly: ignore [missing-attribute]
                    moe = transformer_block.moe

                    tokens_per_expert = tokens_per_expert_by_layer[
                        moe_layer_idx
                    ].float()
                    moe_layer_idx += 1

                    # update the expert bias
                    # this is not exactly the same as https://arxiv.org/pdf/2408.15664 proposed
                    expert_bias_delta = moe.load_balance_coeff * torch.sign(
                        tokens_per_expert.mean() - tokens_per_expert
                    )
                    expert_bias_delta = expert_bias_delta - expert_bias_delta.mean()
                    moe.expert_bias.add_(expert_bias_delta)
                    moe.tokens_per_expert.zero_()

    if _should_register_moe_balancing_hook(model_parts):
        optimizers.register_step_pre_hook(
            lambda *args, **kwargs: _update_expert_bias(
                model_parts, parallel_dims=parallel_dims
            )
        )

    return optimizers
