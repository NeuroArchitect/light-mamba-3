from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from ._guards import check_shape, ensure_h100_cuda, validate_siso_config
from ._math import angle_dt_update, apply_rotary_pairwise, expand_gqa_heads, segsum, silu, sequence_slices
from .angle_dt import angle_dt_cumsum


def _validate_siso_inputs(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    ADT: torch.Tensor,
    DT: torch.Tensor,
    Trap: torch.Tensor,
    Q_bias: torch.Tensor,
    K_bias: torch.Tensor,
    *,
    Angles: torch.Tensor,
    D: Optional[torch.Tensor],
    Z: Optional[torch.Tensor],
    Input_States: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    cu_seqlens: Optional[torch.Tensor],
) -> Tuple[int, int, int, int, int]:
    batch, seqlen, nheads_qk, headdim_qk = Q.shape
    check_shape(K.shape, Q.shape, "K")
    _, _, nheads, headdim_v = V.shape
    if nheads % nheads_qk != 0:
        raise ValueError(f"nheads ({nheads}) must be divisible by nheads_qk ({nheads_qk}).")
    check_shape(ADT.shape, torch.Size((batch, nheads, seqlen)), "ADT")
    check_shape(DT.shape, torch.Size((batch, nheads, seqlen)), "DT")
    check_shape(Trap.shape, torch.Size((batch, nheads, seqlen)), "Trap")
    check_shape(Q_bias.shape, torch.Size((nheads, headdim_qk)), "Q_bias")
    check_shape(K_bias.shape, torch.Size((nheads, headdim_qk)), "K_bias")
    headdim_angles = Angles.shape[-1]
    check_shape(Angles.shape, torch.Size((batch, seqlen, nheads, headdim_angles)), "Angles")
    if headdim_qk % 2 != 0:
        raise ValueError(f"headdim_qk must be even for rotary embeddings, got {headdim_qk}.")
    if headdim_angles > headdim_qk // 2 or headdim_angles % 2 != 0:
        raise ValueError(
            "headdim_angles must be even and <= headdim_qk // 2, "
            f"got {headdim_angles} for headdim_qk={headdim_qk}."
        )
    if D is not None:
        check_shape(D.shape, torch.Size((nheads,)), "D")
    if Z is not None:
        check_shape(Z.shape, torch.Size((batch, seqlen, nheads, headdim_v)), "Z")
    if cu_seqlens is not None and batch != 1:
        raise ValueError("Variable-length mode requires batch == 1.")
    if Input_States is not None:
        num_sequences = len(sequence_slices(batch, seqlen, cu_seqlens))
        Input_Angle_State, Input_SSM_State, Input_K_State, Input_V_State = Input_States
        check_shape(
            Input_Angle_State.shape,
            torch.Size((num_sequences, nheads, headdim_angles)),
            "Input_Angle_State",
        )
        check_shape(
            Input_SSM_State.shape,
            torch.Size((num_sequences, nheads, headdim_v, headdim_qk)),
            "Input_SSM_State",
        )
        check_shape(
            Input_K_State.shape,
            torch.Size((num_sequences, nheads, headdim_qk)),
            "Input_K_State",
        )
        check_shape(
            Input_V_State.shape,
            torch.Size((num_sequences, nheads, headdim_v)),
            "Input_V_State",
        )
    return batch, seqlen, nheads, nheads_qk, headdim_qk


def mamba3_siso_step(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    ADT: torch.Tensor,
    DT: torch.Tensor,
    Trap: torch.Tensor,
    Q_bias: torch.Tensor,
    K_bias: torch.Tensor,
    Angles: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    Z: Optional[torch.Tensor] = None,
    Input_States: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    ensure_h100_cuda()
    batch, nheads_qk, headdim_qk = Q.shape
    _, nheads, headdim_v = V.shape
    validate_siso_config(headdim_qk=headdim_qk, headdim_v=headdim_v, chunk_size=1)
    check_shape(K.shape, Q.shape, "K")
    check_shape(ADT.shape, torch.Size((batch, nheads)), "ADT")
    check_shape(DT.shape, torch.Size((batch, nheads)), "DT")
    check_shape(Trap.shape, torch.Size((batch, nheads)), "Trap")
    check_shape(Q_bias.shape, torch.Size((nheads, headdim_qk)), "Q_bias")
    check_shape(K_bias.shape, torch.Size((nheads, headdim_qk)), "K_bias")
    headdim_angles = Angles.shape[-1]
    check_shape(Angles.shape, torch.Size((batch, nheads, headdim_angles)), "Angles")
    if Input_States is None:
        angle_state = torch.zeros((batch, nheads, headdim_angles), device=Q.device, dtype=torch.float32)
        ssm_state = torch.zeros((batch, nheads, headdim_v, headdim_qk), device=Q.device, dtype=torch.float32)
        k_state = torch.zeros((batch, nheads, headdim_qk), device=Q.device, dtype=Q.dtype)
        v_state = torch.zeros((batch, nheads, headdim_v), device=Q.device, dtype=V.dtype)
    else:
        angle_state, ssm_state, k_state, v_state = Input_States
        check_shape(angle_state.shape, torch.Size((batch, nheads, headdim_angles)), "Input_Angle_State")
        check_shape(ssm_state.shape, torch.Size((batch, nheads, headdim_v, headdim_qk)), "Input_SSM_State")
        check_shape(k_state.shape, torch.Size((batch, nheads, headdim_qk)), "Input_K_State")
        check_shape(v_state.shape, torch.Size((batch, nheads, headdim_v)), "Input_V_State")

    q = expand_gqa_heads(Q, nheads) + Q_bias.unsqueeze(0)
    k = expand_gqa_heads(K, nheads) + K_bias.unsqueeze(0)
    next_angle_state = angle_dt_update(Angles, DT, angle_state)
    cos_angles = torch.cos(next_angle_state).to(q.dtype)
    sin_angles = torch.sin(next_angle_state).to(q.dtype)
    q_rot = apply_rotary_pairwise(q, cos_angles, sin_angles)
    k_rot = apply_rotary_pairwise(k, cos_angles, sin_angles)

    trap = torch.sigmoid(Trap.to(torch.float32))
    alpha = torch.exp(ADT.to(torch.float32))
    beta = (1.0 - trap) * DT.to(torch.float32) * alpha
    gamma = trap * DT.to(torch.float32)

    prev_outer = k_state.to(torch.float32).unsqueeze(-2) * v_state.to(torch.float32).unsqueeze(-1)
    curr_outer = k_rot.to(torch.float32).unsqueeze(-2) * V.to(torch.float32).unsqueeze(-1)
    next_ssm_state = alpha[:, :, None, None] * ssm_state.to(torch.float32)
    next_ssm_state = next_ssm_state + beta[:, :, None, None] * prev_outer
    next_ssm_state = next_ssm_state + gamma[:, :, None, None] * curr_outer

    out = torch.matmul(next_ssm_state, q_rot.to(torch.float32).unsqueeze(-1)).squeeze(-1)
    if D is not None:
        out = out + D.to(torch.float32)[None, :, None] * V.to(torch.float32)
    if Z is not None:
        out = out * silu(Z.to(torch.float32))
    out = out.to(V.dtype)

    output_states = (
        next_angle_state,
        next_ssm_state,
        k_rot,
        V,
    )
    return out, output_states


def mamba3_siso_combined(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    ADT: torch.Tensor,
    DT: torch.Tensor,
    Trap: torch.Tensor,
    Q_bias: torch.Tensor,
    K_bias: torch.Tensor,
    Angles: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    Z: Optional[torch.Tensor] = None,
    Input_States: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    chunk_size: int = 64,
    return_final_states: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ensure_h100_cuda()
    batch, seqlen, nheads, _, headdim_qk = _validate_siso_inputs(
        Q,
        K,
        V,
        ADT,
        DT,
        Trap,
        Q_bias,
        K_bias,
        Angles=Angles,
        D=D,
        Z=Z,
        Input_States=Input_States,
        cu_seqlens=cu_seqlens,
    )
    _, _, nheads_v, headdim_v = V.shape
    validate_siso_config(headdim_qk=headdim_qk, headdim_v=headdim_v, chunk_size=chunk_size)

    Q = expand_gqa_heads(Q, nheads_v)
    K = expand_gqa_heads(K, nheads_v)
    angle_init, ssm_init, k_init, v_init = (
        Input_States if Input_States is not None else (None, None, None, None)
    )
    angles_cumsum, final_angle_states = angle_dt_cumsum(
        Angles,
        DT,
        init_state=angle_init,
        cu_seqlens=cu_seqlens,
    )

    outputs = []
    final_ssm_states = []
    final_k_states = []
    final_v_states = []

    for seq_idx, (batch_idx, start, end) in enumerate(sequence_slices(batch, seqlen, cu_seqlens)):
        q_curr = Q[batch_idx, start:end].to(V.dtype)
        k_curr = K[batch_idx, start:end].to(V.dtype)
        v_curr = V[batch_idx, start:end]
        adt_curr = ADT[batch_idx].to(torch.float32)[:, start:end]
        dt_curr = DT[batch_idx].to(torch.float32)[:, start:end]
        trap_curr = torch.sigmoid(Trap[batch_idx].to(torch.float32)[:, start:end])
        z_curr = Z[batch_idx, start:end] if Z is not None else None

        q_curr = q_curr + Q_bias.unsqueeze(0).to(q_curr.dtype)
        k_curr = k_curr + K_bias.unsqueeze(0).to(k_curr.dtype)
        qk_dot = torch.sum(k_curr * q_curr, dim=-1)

        cos_angles = torch.cos(angles_cumsum[batch_idx, start:end]).to(q_curr.dtype)
        sin_angles = torch.sin(angles_cumsum[batch_idx, start:end]).to(q_curr.dtype)
        q_rot = apply_rotary_pairwise(q_curr, cos_angles, sin_angles)
        k_rot = apply_rotary_pairwise(k_curr, cos_angles, sin_angles)

        if ssm_init is not None:
            scalar = dt_curr[:, 0] * (1.0 - trap_curr[:, 0])
            acc_states = ssm_init[seq_idx].to(torch.float32)
            acc_states = acc_states + (
                v_init[seq_idx].to(torch.float32)[:, :, None]
                * k_init[seq_idx].to(torch.float32)[:, None, :]
                * scalar[:, None, None]
            )
        else:
            acc_states = torch.zeros(
                (nheads_v, headdim_v, headdim_qk),
                device=Q.device,
                dtype=torch.float32,
            )

        dt_shifted = F.pad(dt_curr[:, 1:], (0, 1))
        trap_shifted = F.pad(trap_curr[:, 1:], (0, 1))
        shifted_gamma = dt_shifted * (1.0 - trap_shifted)
        scale = dt_curr * trap_curr + shifted_gamma

        qk_dot = qk_dot * shifted_gamma.transpose(0, 1).to(qk_dot.dtype)
        k_scaled = k_rot * scale.transpose(0, 1).unsqueeze(-1).to(k_rot.dtype)
        qk = torch.einsum("thd,shd->hts", q_rot, k_scaled)
        qk_causal = torch.tril(qk)
        qk_causal = qk_causal * torch.exp(segsum(adt_curr))
        out = torch.einsum("hts,shd->thd", qk_causal, v_curr.to(qk_causal.dtype))

        if ssm_init is not None:
            da_cs = torch.cumsum(adt_curr, dim=-1)
            exp_da_cs = torch.exp(da_cs).transpose(0, 1).to(q_rot.dtype)
            out = out + torch.einsum(
                "hvd,thd,th->thv",
                acc_states.to(q_rot.dtype),
                q_rot,
                exp_da_cs,
            )

        if D is not None:
            out = out + D.to(torch.float32)[None, :, None] * v_curr.to(torch.float32)

        out = out - v_curr.to(out.dtype) * qk_dot.unsqueeze(-1).to(out.dtype)
        if z_curr is not None:
            out = out * silu(z_curr.to(out.dtype))

        da_cs_last = torch.exp(torch.sum(adt_curr, dim=-1))
        da_cs_rev = torch.exp(
            torch.sum(adt_curr, dim=-1, keepdim=True) - torch.cumsum(adt_curr, dim=-1)
        )
        v_scaled = v_curr.to(torch.float32) * da_cs_rev.transpose(0, 1).unsqueeze(-1)
        final_acc_states = acc_states * da_cs_last[:, None, None] + torch.einsum(
            "thd,thv->hvd",
            k_scaled.to(torch.float32),
            v_scaled,
        )

        outputs.append(out.to(V.dtype))
        final_ssm_states.append(final_acc_states)
        final_k_states.append(k_rot[-1])
        final_v_states.append(v_curr[-1])

    if cu_seqlens is None:
        out_tensor = torch.stack(outputs, dim=0)
    else:
        out_tensor = torch.cat(outputs, dim=0).unsqueeze(0)

    if not return_final_states:
        return out_tensor

    return (
        out_tensor,
        final_angle_states,
        torch.stack(final_ssm_states, dim=0),
        torch.stack(final_k_states, dim=0),
        torch.stack(final_v_states, dim=0),
    )
