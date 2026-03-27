from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from ._guards import check_shape, ensure_h100_cuda, validate_mimo_config
from ._math import (
    TWO_PI,
    apply_rotary_half_sections,
    apply_rotary_pairwise,
    expand_gqa_heads,
    segsum_unstable,
    silu,
)


def _compute_dacs(ADT: torch.Tensor, chunk_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    batch, nheads, seqlen = ADT.shape
    if seqlen % chunk_size != 0:
        raise NotImplementedError(
            f"seqlen ({seqlen}) must be divisible by chunk_size ({chunk_size}) for MIMO."
        )
    nchunks = seqlen // chunk_size
    dacs = torch.cumsum(ADT.reshape(batch, nheads, nchunks, chunk_size), dim=-1)
    dacs_rev = dacs[..., -1:] - dacs
    return dacs, dacs_rev


def mamba3_mimo(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    ADT: torch.Tensor,
    DT: torch.Tensor,
    Trap: torch.Tensor,
    Q_bias: torch.Tensor,
    K_bias: torch.Tensor,
    MIMO_V: torch.Tensor,
    MIMO_Z: Optional[torch.Tensor],
    MIMO_Out: Optional[torch.Tensor],
    Angles: torch.Tensor,
    D: Optional[torch.Tensor],
    Z: Optional[torch.Tensor],
    chunk_size: int,
    rotary_dim_divisor: int,
    dtype: torch.dtype,
    return_state: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ensure_h100_cuda()
    batch, seqlen, mimo_rank, nheads_qk, headdim_qk = Q.shape
    _, _, nheads, headdim_v = V.shape
    validate_mimo_config(
        headdim_qk=headdim_qk,
        headdim_v=headdim_v,
        mimo_rank=mimo_rank,
        chunk_size=chunk_size,
        rotary_dim_divisor=rotary_dim_divisor,
    )
    check_shape(K.shape, Q.shape, "K")
    check_shape(ADT.shape, torch.Size((batch, nheads, seqlen)), "ADT")
    check_shape(DT.shape, torch.Size((batch, nheads, seqlen)), "DT")
    check_shape(Trap.shape, torch.Size((batch, nheads, seqlen)), "Trap")
    check_shape(Q_bias.shape, torch.Size((nheads, mimo_rank, headdim_qk)), "Q_bias")
    check_shape(K_bias.shape, torch.Size((nheads, mimo_rank, headdim_qk)), "K_bias")
    check_shape(MIMO_V.shape, torch.Size((nheads, mimo_rank, headdim_v)), "MIMO_V")
    if MIMO_Z is not None:
        check_shape(MIMO_Z.shape, torch.Size((nheads, mimo_rank, headdim_v)), "MIMO_Z")
    if MIMO_Out is not None:
        check_shape(MIMO_Out.shape, torch.Size((nheads, mimo_rank, headdim_v)), "MIMO_Out")
    if D is not None:
        check_shape(D.shape, torch.Size((nheads,)), "D")
    if Z is not None:
        check_shape(Z.shape, torch.Size((batch, seqlen, nheads, headdim_v)), "Z")
        if MIMO_Z is None:
            raise ValueError("MIMO_Z must be provided when Z is provided.")

    if nheads % nheads_qk != 0:
        raise ValueError(f"nheads ({nheads}) must be divisible by nheads_qk ({nheads_qk}).")

    dA_cs, dA_cs_rev = _compute_dacs(ADT.to(torch.float32), chunk_size)
    nchunks = seqlen // chunk_size

    Q = Q.to(dtype)
    K = K.to(dtype)
    V = V.to(dtype)
    Trap = Trap.to(dtype)
    Angles = Angles.to(dtype)
    if Z is not None:
        Z = Z.to(dtype)

    Q = expand_gqa_heads(Q, nheads)
    K = expand_gqa_heads(K, nheads)

    q_bias = Q_bias.permute(1, 0, 2).to(dtype)
    k_bias = K_bias.permute(1, 0, 2).to(dtype)
    q = Q + q_bias.unsqueeze(0).unsqueeze(0)
    k = K + k_bias.unsqueeze(0).unsqueeze(0)
    qk_dot = torch.einsum("bsRhd,bsrhd->bsRrh", q, k)

    angles = Angles.unsqueeze(2)
    cos_angles = torch.cos(angles)
    sin_angles = torch.sin(angles)
    if rotary_dim_divisor == 4:
        q = apply_rotary_half_sections(q, cos_angles, sin_angles)
        k = apply_rotary_half_sections(k, cos_angles, sin_angles)
    else:
        q = apply_rotary_pairwise(q, cos_angles, sin_angles)
        k = apply_rotary_pairwise(k, cos_angles, sin_angles)

    final_k = k[:, -1].contiguous().clone() if return_state else None
    final_angle = torch.remainder(Angles[:, -1].to(torch.float32), TWO_PI) if return_state else None
    final_v = V[:, -1].contiguous().clone() if return_state else None

    trap = torch.sigmoid(Trap.to(torch.float32))
    gamma = DT.to(torch.float32) * trap
    dt_shifted = F.pad(DT.to(torch.float32)[:, :, 1:], (0, 1), value=0.0)
    trap_shifted = F.pad(trap[:, :, 1:], (0, 1), value=0.0)
    shifted_gamma = dt_shifted * (1.0 - trap_shifted)
    factor = gamma + shifted_gamma

    k = torch.einsum("bsrhd,bhs->bsrhd", k, factor.to(k.dtype))
    qk_dot = torch.einsum("bsRrh,bhs->bsRrh", qk_dot, shifted_gamma.to(qk_dot.dtype))
    v_proj = torch.einsum("bshp,hrp->bsrhp", V, MIMO_V.to(dtype))

    outer_mask = segsum_unstable(dA_cs)
    mimo_mask = outer_mask.repeat_interleave(mimo_rank, dim=-2).repeat_interleave(mimo_rank, dim=-1)

    q_chunk = q.reshape(batch, nchunks, chunk_size, mimo_rank, nheads, headdim_qk)
    q_chunk = q_chunk.permute(0, 4, 1, 2, 3, 5).reshape(batch, nheads, nchunks, chunk_size * mimo_rank, headdim_qk)

    k_chunk = k.reshape(batch, nchunks, chunk_size, mimo_rank, nheads, headdim_qk)
    k_chunk = k_chunk.permute(0, 4, 1, 2, 3, 5)
    k_scaled = k_chunk * torch.exp(dA_cs_rev).unsqueeze(-1).unsqueeze(-1).to(k_chunk.dtype)
    k_flat = k_chunk.reshape(batch, nheads, nchunks, chunk_size * mimo_rank, headdim_qk)
    k_scaled_flat = k_scaled.reshape(batch, nheads, nchunks, chunk_size * mimo_rank, headdim_qk)

    v_chunk = v_proj.reshape(batch, nchunks, chunk_size, mimo_rank, nheads, headdim_v)
    v_chunk = v_chunk.permute(0, 4, 1, 2, 3, 5)
    v_flat = v_chunk.reshape(batch, nheads, nchunks, chunk_size * mimo_rank, headdim_v)

    kv = torch.matmul(k_scaled_flat.transpose(-1, -2).to(torch.float32), v_flat.to(torch.float32))
    curr_state = torch.zeros_like(kv[:, :, 0])
    state_history = []
    next_state = curr_state
    for chunk_idx in range(nchunks):
        state_history.append(curr_state)
        decay = torch.exp(dA_cs[:, :, chunk_idx, -1]).unsqueeze(-1).unsqueeze(-1)
        next_state = decay * curr_state + kv[:, :, chunk_idx]
        curr_state = next_state
    state_history_tensor = torch.stack(state_history, dim=2)
    final_state = next_state if return_state else None

    q_inter = q_chunk * torch.exp(dA_cs).repeat_interleave(mimo_rank, dim=-1).unsqueeze(-1).to(q_chunk.dtype)
    inter = torch.matmul(q_inter.to(torch.float32), state_history_tensor)
    intra_logits = torch.matmul(q_chunk.to(torch.float32), k_flat.transpose(-1, -2).to(torch.float32))
    intra = torch.matmul((intra_logits * torch.exp(mimo_mask).to(intra_logits.dtype)), v_flat.to(torch.float32))

    out = inter + intra
    out = out.reshape(batch, nheads, nchunks, chunk_size, mimo_rank, headdim_v)

    v_for_qkv = v_proj.permute(0, 3, 1, 2, 4)
    qk_dot = qk_dot.permute(0, 4, 1, 2, 3)
    qkv = torch.einsum("bhtRr,bhtrp->bhtRp", qk_dot.to(torch.float32), v_for_qkv.to(torch.float32))
    qkv = qkv.reshape(batch, nheads, nchunks, chunk_size, mimo_rank, headdim_v)
    out = out - qkv

    if D is not None:
        vd = v_for_qkv.to(torch.float32) * D.to(torch.float32)[None, :, None, None, None]
        out = out + vd.reshape(batch, nheads, nchunks, chunk_size, mimo_rank, headdim_v)

    if Z is not None:
        z_proj = torch.einsum("bshp,hrp->bsrhp", Z, MIMO_Z.to(dtype))
        z_proj = z_proj.reshape(batch, nchunks, chunk_size, mimo_rank, nheads, headdim_v)
        z_proj = z_proj.permute(0, 4, 1, 2, 3, 5)
        out = out * silu(z_proj.to(out.dtype))

    if MIMO_Out is not None:
        out_contract = torch.einsum("bhncrp,hrp->bhncp", out.to(dtype), MIMO_Out.to(dtype))
        out_contract = out_contract.permute(0, 2, 3, 1, 4).reshape(batch, seqlen, nheads, headdim_v)
        if not return_state:
            return out_contract
        return (
            out_contract,
            final_angle,
            final_state,
            final_k,
            final_v,
        )

    out_uncontracted = out.permute(0, 2, 3, 4, 1, 5).reshape(
        batch,
        seqlen,
        mimo_rank,
        nheads,
        headdim_v,
    )
    if not return_state:
        return out_uncontracted
    return (
        out_uncontracted,
        final_angle,
        final_state,
        final_k,
        final_v,
    )
