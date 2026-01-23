# Vendored PyTorch FSDP2 (fully_shard) entrypoint for local customization.
# Export the same symbols used throughout TorchTitan.

from ._fully_shard import (
    CPUOffloadPolicy,
    FSDPModule,
    fully_shard,
    MixedPrecisionPolicy,
    OffloadPolicy,
    register_fsdp_forward_method,
    share_comm_ctx,
    UnshardHandle,
)

__all__ = [
    "CPUOffloadPolicy",
    "FSDPModule",
    "fully_shard",
    "MixedPrecisionPolicy",
    "OffloadPolicy",
    "register_fsdp_forward_method",
    "UnshardHandle",
    "share_comm_ctx",
]

# Present symbols as belonging to this package for clearer introspection.
for _name in __all__:
    try:
        globals()[_name].__module__ = __name__
    except Exception:
        # Defensive: some objects may not allow reassignment.
        pass
