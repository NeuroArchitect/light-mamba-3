from __future__ import annotations

import math
from typing import Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


TWO_PI = 2.0 * math.pi


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def mod_2pi(x: torch.Tensor) -> torch.Tensor:
    return torch.remainder(x, TWO_PI)


def expand_gqa_heads(x: torch.Tensor, target_heads: int) -> torch.Tensor:
    source_heads = x.shape[-2]
    if source_heads == target_heads:
        return x
    if target_heads % source_heads != 0:
        raise ValueError(
            f"target_heads ({target_heads}) must be divisible by source_heads ({source_heads})."
        )
    repeats = target_heads // source_heads
    return torch.repeat_interleave(x, repeats, dim=-2)


def _pad_rotary_components(
    cos: torch.Tensor,
    sin: torch.Tensor,
    halfdim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if cos.shape[-1] < halfdim:
        pad = halfdim - cos.shape[-1]
        cos = F.pad(cos, (0, pad), value=1.0)
        sin = F.pad(sin, (0, pad), value=0.0)
    return cos, sin


def apply_rotary_pairwise(
    tensor: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    if tensor.shape[-1] % 2 != 0:
        raise ValueError(f"Expected an even last dimension, got {tensor.shape[-1]}.")
    halfdim = tensor.shape[-1] // 2
    cos, sin = _pad_rotary_components(cos, sin, halfdim)
    reshaped = tensor.reshape(*tensor.shape[:-1], halfdim, 2)
    x0 = reshaped[..., 0]
    x1 = reshaped[..., 1]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.stack([y0, y1], dim=-1).reshape_as(tensor)


def apply_rotary_half_sections(
    tensor: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    if tensor.shape[-1] % 4 != 0:
        raise ValueError(
            f"Expected a last dimension divisible by 4, got {tensor.shape[-1]}."
        )
    quarter = tensor.shape[-1] // 4
    cos, sin = _pad_rotary_components(cos, sin, quarter)
    reshaped = tensor.reshape(*tensor.shape[:-1], 4, quarter)
    x0 = reshaped[..., 0, :]
    x1 = reshaped[..., 2, :]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    out = torch.stack(
        [y0, reshaped[..., 1, :], y1, reshaped[..., 3, :]],
        dim=-2,
    )
    return out.reshape_as(tensor)


def sequence_slices(
    batch: int,
    seqlen: int,
    cu_seqlens: Optional[torch.Tensor],
) -> List[Tuple[int, int, int]]:
    if cu_seqlens is None:
        return [(batch_idx, 0, seqlen) for batch_idx in range(batch)]
    if batch != 1:
        raise ValueError("Variable-length mode requires batch == 1.")
    if cu_seqlens.ndim != 1:
        raise ValueError("cu_seqlens must be a 1D tensor.")
    starts_ends = cu_seqlens.tolist()
    return [(0, starts_ends[i], starts_ends[i + 1]) for i in range(len(starts_ends) - 1)]


def segsum(x: torch.Tensor) -> torch.Tensor:
    time = x.size(-1)
    expanded = x.unsqueeze(-1).expand(*x.shape, time)
    mask_lower = torch.tril(
        torch.ones(time, time, device=x.device, dtype=torch.bool),
        diagonal=-1,
    )
    expanded = expanded.masked_fill(~mask_lower, 0)
    x_segsum = torch.cumsum(expanded, dim=-2)
    mask_causal = torch.tril(
        torch.ones(time, time, device=x.device, dtype=torch.bool),
        diagonal=0,
    )
    return x_segsum.masked_fill(~mask_causal, -torch.inf)


def segsum_unstable(x: torch.Tensor) -> torch.Tensor:
    time = x.size(-1)
    diff = x[..., :, None] - x[..., None, :]
    mask = torch.tril(
        torch.ones(time, time, device=x.device, dtype=torch.bool),
        diagonal=0,
    )
    return diff.masked_fill(~mask, -torch.inf)


def angle_dt_update(angle: torch.Tensor, dt: torch.Tensor, angle_state: torch.Tensor) -> torch.Tensor:
    delta = torch.tanh(angle.to(torch.float32)) * dt.to(torch.float32).unsqueeze(-1) * math.pi
    return mod_2pi(angle_state.to(torch.float32) + delta)
