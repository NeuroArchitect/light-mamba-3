from __future__ import annotations

from typing import Optional

import torch


SUPPORTED_QK_DIMS = (16, 32, 64, 128, 256)
SUPPORTED_V_DIMS = (32, 64, 128)
SUPPORTED_MIMO_RANKS = (1, 2, 4, 8)
SUPPORTED_ROTARY_DIVISORS = (2, 4)
SUPPORTED_DEVICE_CAPABILITY = (9, 0)


def ensure_h100_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("light-mamba-3 requires CUDA and an H100 (SM90) GPU.")
    capability = torch.cuda.get_device_capability()
    if capability != SUPPORTED_DEVICE_CAPABILITY:
        raise RuntimeError(
            "light-mamba-3 only supports H100 / SM90. "
            f"Found compute capability {capability[0]}.{capability[1]}."
        )


def validate_siso_config(
    *,
    headdim_qk: int,
    headdim_v: int,
    chunk_size: int,
) -> None:
    if headdim_qk not in SUPPORTED_QK_DIMS:
        raise NotImplementedError(
            f"Unsupported headdim_qk={headdim_qk}. Supported values: {SUPPORTED_QK_DIMS}."
        )
    if headdim_v not in SUPPORTED_V_DIMS:
        raise NotImplementedError(
            f"Unsupported headdim_v={headdim_v}. Supported values: {SUPPORTED_V_DIMS}."
        )
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")


def validate_mimo_config(
    *,
    headdim_qk: int,
    headdim_v: int,
    mimo_rank: int,
    chunk_size: int,
    rotary_dim_divisor: int,
) -> None:
    validate_siso_config(
        headdim_qk=headdim_qk,
        headdim_v=headdim_v,
        chunk_size=chunk_size,
    )
    if mimo_rank not in SUPPORTED_MIMO_RANKS:
        raise NotImplementedError(
            f"Unsupported mimo_rank={mimo_rank}. Supported values: {SUPPORTED_MIMO_RANKS}."
        )
    if chunk_size * mimo_rank != 64:
        raise NotImplementedError(
            "Unsupported MIMO configuration: chunk_size * mimo_rank must equal 64 "
            f"for the supported H100 configurations, got {chunk_size} * {mimo_rank}."
        )
    if rotary_dim_divisor not in SUPPORTED_ROTARY_DIVISORS:
        raise NotImplementedError(
            "Unsupported rotary_dim_divisor="
            f"{rotary_dim_divisor}. Supported values: {SUPPORTED_ROTARY_DIVISORS}."
        )


def check_shape(actual: torch.Size, expected: Optional[torch.Size], name: str) -> None:
    if expected is None:
        return
    if actual != expected:
        raise ValueError(f"{name} shape mismatch: expected {tuple(expected)}, got {tuple(actual)}.")
