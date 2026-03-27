from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch
import torch.nn.functional as F

from light_mamba_3 import mamba3_siso_combined, mamba3_siso_step


def _runtime_ready() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _segsum(x: torch.Tensor) -> torch.Tensor:
    time = x.size(-1)
    expanded = x.unsqueeze(-1).expand(*x.shape, time)
    mask = torch.tril(torch.ones(time, time, device=x.device, dtype=torch.bool), diagonal=-1)
    expanded = expanded.masked_fill(~mask, 0)
    x_segsum = torch.cumsum(expanded, dim=-2)
    mask = torch.tril(torch.ones(time, time, device=x.device, dtype=torch.bool), diagonal=0)
    return x_segsum.masked_fill(~mask, -torch.inf)


def _rotary(tensor: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    reshaped = tensor.view(*tensor.shape[:-1], -1, 2)
    x0 = reshaped[..., 0]
    x1 = reshaped[..., 1]
    if cos.shape[-1] < x0.shape[-1]:
        pad = x0.shape[-1] - cos.shape[-1]
        cos = F.pad(cos, (0, pad), value=1.0)
        sin = F.pad(sin, (0, pad), value=0.0)
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.stack([y0, y1], dim=-1).view_as(tensor)


def mamba3_siso_step_ref(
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
    batch, seqlen, nheads_qk, headdim_qk = Q.shape
    _, _, nheads, headdim_v = V.shape
    headdim_angles = Angles.shape[-1]
    if nheads_qk != nheads:
        Q = torch.repeat_interleave(Q, nheads // nheads_qk, dim=2)
        K = torch.repeat_interleave(K, nheads // nheads_qk, dim=2)

    if Input_States is not None:
        angle_state, ssm_state, k_state, v_state = Input_States
        angle_state = angle_state.clone()
        ssm_state = ssm_state.clone().to(torch.float32)
        k_state = k_state.clone()
        v_state = v_state.clone()
    else:
        angle_state = torch.zeros((batch, nheads, headdim_angles), dtype=torch.float32, device=Q.device)
        ssm_state = torch.zeros((batch, nheads, headdim_v, headdim_qk), dtype=torch.float32, device=Q.device)
        k_state = torch.zeros((batch, nheads, headdim_qk), dtype=Q.dtype, device=Q.device)
        v_state = torch.zeros((batch, nheads, headdim_v), dtype=V.dtype, device=Q.device)

    outputs = []
    for idx in range(seqlen):
        q = Q[:, idx] + Q_bias.unsqueeze(0)
        k = K[:, idx] + K_bias.unsqueeze(0)
        v = V[:, idx]
        adt = ADT[:, :, idx]
        dt = DT[:, :, idx]
        trap = torch.sigmoid(Trap[:, :, idx])
        z = Z[:, idx] if Z is not None else None
        angles = torch.tanh(Angles[:, idx]).to(torch.float32) * math.pi

        angle_state = angle_state + angles * dt.unsqueeze(-1)
        angle_state = torch.remainder(angle_state, 2 * math.pi)

        cos_angles = torch.cos(angle_state).to(q.dtype)
        sin_angles = torch.sin(angle_state).to(q.dtype)
        q_rot = _rotary(q, cos_angles, sin_angles)
        k_rot = _rotary(k, cos_angles, sin_angles)

        alpha = torch.exp(adt)
        beta = (1.0 - trap) * dt * alpha
        gamma = trap * dt
        ssm_state = alpha[:, :, None, None] * ssm_state
        ssm_state = ssm_state + beta[:, :, None, None] * (
            k_state.unsqueeze(-2).to(torch.float32) * v_state.unsqueeze(-1).to(torch.float32)
        )
        ssm_state = ssm_state + gamma[:, :, None, None] * (
            k_rot.unsqueeze(-2).to(torch.float32) * v.unsqueeze(-1).to(torch.float32)
        )

        out = torch.einsum("bhpq,bhq->bhp", ssm_state, q_rot.to(torch.float32))
        if D is not None:
            out = out + D[None, :, None] * v
        if Z is not None:
            out = out * z * torch.sigmoid(z)
        outputs.append(out)

        k_state = k_rot
        v_state = v

    return torch.stack(outputs, dim=1), (angle_state, ssm_state, k_state, v_state)


def mamba3_siso_fwd_ref(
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
    Initial_States: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    batch, total_seqlen, nheads_qk, headdim_qk = Q.shape
    _, _, nheads, headdim_v = V.shape
    headdim_angles = Angles.shape[-1]
    if nheads_qk != nheads:
        Q = torch.repeat_interleave(Q, nheads // nheads_qk, dim=2)
        K = torch.repeat_interleave(K, nheads // nheads_qk, dim=2)

    outputs = []
    final_angles = []
    final_ssm = []
    final_k = []
    final_v = []
    if cu_seqlens is None:
        sequence_ranges = [(batch_idx, 0, total_seqlen) for batch_idx in range(batch)]
    else:
        sequence_ranges = [(0, int(cu_seqlens[i]), int(cu_seqlens[i + 1])) for i in range(cu_seqlens.numel() - 1)]

    for seq_idx, (batch_idx, start, end) in enumerate(sequence_ranges):
        q_curr = Q[batch_idx, start:end]
        k_curr = K[batch_idx, start:end]
        v_curr = V[batch_idx, start:end]
        adt_curr = ADT[batch_idx, :, start:end]
        dt_curr = DT[batch_idx, :, start:end]
        trap_curr = torch.sigmoid(Trap[batch_idx, :, start:end])
        z_curr = Z[batch_idx, start:end] if Z is not None else None
        angles_curr = torch.tanh(Angles[batch_idx, start:end]).to(torch.float32) * math.pi

        angles_scaled = angles_curr * dt_curr.transpose(0, 1).unsqueeze(-1)
        angles_cumsum = torch.cumsum(angles_scaled, dim=0)
        if Initial_States is not None:
            init_angle, init_ssm, init_k, init_v = Initial_States
            angles_cumsum = angles_cumsum + init_angle[seq_idx].unsqueeze(0)
        angles_cumsum = torch.remainder(angles_cumsum, 2 * math.pi)
        final_angles.append(angles_cumsum[-1])

        if Initial_States is not None:
            scalar = dt_curr[:, 0] * (1.0 - trap_curr[:, 0])
            acc_states = init_ssm[seq_idx] + (
                init_v[seq_idx][:, :, None] * init_k[seq_idx][:, None, :] * scalar[:, None, None]
            )
        else:
            acc_states = torch.zeros((nheads, headdim_v, headdim_qk), device=Q.device, dtype=torch.float32)

        dt_shifted = F.pad(dt_curr[:, 1:], (0, 1))
        trap_shifted = F.pad(trap_curr[:, 1:], (0, 1))
        shifted_gamma = dt_shifted * (1.0 - trap_shifted)
        scale = dt_curr * trap_curr + shifted_gamma

        q_curr = q_curr + Q_bias.unsqueeze(0)
        k_curr = k_curr + K_bias.unsqueeze(0)
        qk_dot = torch.sum(k_curr * q_curr, dim=-1) * shifted_gamma.transpose(0, 1)
        q_rot = _rotary(q_curr, torch.cos(angles_cumsum).to(q_curr.dtype), torch.sin(angles_cumsum).to(q_curr.dtype))
        k_rot = _rotary(k_curr, torch.cos(angles_cumsum).to(k_curr.dtype), torch.sin(angles_cumsum).to(k_curr.dtype))
        final_k.append(k_rot[-1])
        final_v.append(v_curr[-1])

        k_scaled = k_rot * scale.transpose(0, 1).unsqueeze(-1).to(k_rot.dtype)
        qk = torch.einsum("thd,shd->hts", q_rot, k_scaled)
        attn = (torch.tril(qk).to(torch.float32) * torch.exp(_segsum(adt_curr))).to(torch.float32)
        out = torch.einsum(
            "hts,shd->thd",
            attn,
            v_curr.to(torch.float32),
        )
        if Initial_States is not None:
            da_cs = torch.cumsum(adt_curr, dim=-1)
            out = out + torch.einsum(
                "hvd,thd,th->thv",
                acc_states.to(q_rot.dtype),
                q_rot,
                torch.exp(da_cs).transpose(0, 1).to(q_rot.dtype),
            )
        if D is not None:
            out = out + D[None, :, None].to(out.dtype) * v_curr.to(out.dtype)
        out = out - v_curr.to(out.dtype) * qk_dot.unsqueeze(-1).to(out.dtype)
        if z_curr is not None:
            out = out * z_curr.to(out.dtype) * torch.sigmoid(z_curr.to(out.dtype))
        outputs.append(out)

        da_cs_last = torch.exp(torch.sum(adt_curr, dim=-1))
        da_cs_rev = torch.exp(torch.sum(adt_curr, dim=-1, keepdim=True) - torch.cumsum(adt_curr, dim=-1))
        v_scaled = v_curr * da_cs_rev.transpose(0, 1).unsqueeze(-1)
        final_ssm.append(
            acc_states * da_cs_last[:, None, None]
            + torch.einsum(
                "thd,thv->hvd",
                k_scaled.to(torch.float32),
                v_scaled.to(torch.float32),
            )
        )

    if cu_seqlens is None:
        out_tensor = torch.stack(outputs, dim=0)
    else:
        out_tensor = torch.cat(outputs, dim=0).unsqueeze(0)
    return (
        out_tensor,
        (
            torch.stack(final_angles, dim=0),
            torch.stack(final_ssm, dim=0),
            torch.stack(final_k, dim=0),
            torch.stack(final_v, dim=0),
        ),
    )


def create_inputs(
    *,
    batch: int,
    seqlen: int,
    nheads: int,
    nheads_qk: int,
    headdim_qk: int,
    headdim_v: int,
    dtype: torch.dtype,
    device: str,
    has_D: bool,
    has_Z: bool,
    has_input_states: bool,
    cu_seqlens: Optional[torch.Tensor] = None,
) -> dict:
    num_sequences = (cu_seqlens.numel() - 1) if cu_seqlens is not None else batch
    q = F.rms_norm(torch.randn(batch, seqlen, nheads_qk, headdim_qk, device=device, dtype=dtype), (headdim_qk,))
    k = F.rms_norm(torch.randn(batch, seqlen, nheads_qk, headdim_qk, device=device, dtype=dtype), (headdim_qk,))
    v = torch.randn(batch, seqlen, nheads, headdim_v, device=device, dtype=dtype)
    dt = torch.exp(
        torch.rand(batch, nheads, seqlen, device=device, dtype=torch.float32)
        * (math.log(0.1) - math.log(0.001))
        + math.log(0.001)
    )
    a = -torch.empty(batch, nheads, seqlen, device=device, dtype=torch.float32).uniform_(1.0, 8.0)
    adt = a * dt
    trap = torch.rand(batch, nheads, seqlen, device=device, dtype=dtype)
    q_bias = torch.randn(nheads, headdim_qk, device=device, dtype=dtype)
    k_bias = torch.randn(nheads, headdim_qk, device=device, dtype=dtype)
    angles = torch.randn(batch, seqlen, nheads, headdim_qk // 4, device=device, dtype=torch.float32)
    D = torch.ones((nheads,), device=device, dtype=torch.float32) if has_D else None
    z = torch.randn(batch, seqlen, nheads, headdim_v, device=device, dtype=dtype) if has_Z else None
    if has_input_states:
        input_states = (
            torch.randn(num_sequences, nheads, headdim_qk // 4, device=device, dtype=torch.float32),
            torch.randn(num_sequences, nheads, headdim_v, headdim_qk, device=device, dtype=torch.float32),
            torch.randn(num_sequences, nheads, headdim_qk, device=device, dtype=torch.float32),
            torch.randn(num_sequences, nheads, headdim_v, device=device, dtype=dtype),
        )
    else:
        input_states = None
    return {
        "Q": q,
        "K": k,
        "V": v,
        "ADT": adt,
        "DT": dt,
        "Trap": trap,
        "Q_bias": q_bias,
        "K_bias": k_bias,
        "Angles": angles,
        "D": D,
        "Z": z,
        "Input_States": input_states,
    }


def _forward_ref_kwargs(inputs: dict) -> dict:
    kwargs = dict(inputs)
    kwargs["Initial_States"] = kwargs.pop("Input_States")
    return kwargs


class SisoKernelTests(unittest.TestCase):
    @unittest.skipUnless(_runtime_ready(), "requires torch + CUDA H100")
    def test_step_matches_reference(self) -> None:
        inputs = create_inputs(
            batch=2,
            seqlen=32,
            nheads=8,
            nheads_qk=2,
            headdim_qk=64,
            headdim_v=32,
            dtype=torch.bfloat16,
            device="cuda",
            has_D=True,
            has_Z=True,
            has_input_states=True,
        )
        states = inputs["Input_States"]
        assert states is not None
        angle_state, ssm_state, k_state, v_state = [state.clone() for state in states]
        outputs = []
        for step in range(inputs["Q"].shape[1]):
            out, (angle_state, ssm_state, k_state, v_state) = mamba3_siso_step(
                inputs["Q"][:, step],
                inputs["K"][:, step],
                inputs["V"][:, step],
                inputs["ADT"][:, :, step],
                inputs["DT"][:, :, step],
                inputs["Trap"][:, :, step],
                inputs["Q_bias"],
                inputs["K_bias"],
                inputs["Angles"][:, step],
                D=inputs["D"],
                Z=inputs["Z"][:, step],
                Input_States=(angle_state, ssm_state, k_state, v_state),
            )
            outputs.append(out)
        out_kernel = torch.stack(outputs, dim=1)
        out_ref, final_ref = mamba3_siso_step_ref(
            **inputs,
        )
        torch.testing.assert_close(out_kernel.float(), out_ref.float(), rtol=7e-2, atol=7e-2)
        torch.testing.assert_close(angle_state.float(), final_ref[0].float(), rtol=7e-2, atol=7e-2)
        torch.testing.assert_close(ssm_state.float(), final_ref[1].float(), rtol=7e-2, atol=7e-2)

    @unittest.skipUnless(_runtime_ready(), "requires torch + CUDA H100")
    def test_combined_matches_reference(self) -> None:
        inputs = create_inputs(
            batch=2,
            seqlen=32,
            nheads=8,
            nheads_qk=2,
            headdim_qk=64,
            headdim_v=32,
            dtype=torch.bfloat16,
            device="cuda",
            has_D=True,
            has_Z=True,
            has_input_states=True,
        )
        out_kernel, angle_state, ssm_state, k_state, v_state = mamba3_siso_combined(
            **inputs,
            chunk_size=16,
            return_final_states=True,
        )
        out_ref, (angle_ref, ssm_ref, k_ref, v_ref) = mamba3_siso_fwd_ref(
            **_forward_ref_kwargs(inputs),
        )
        torch.testing.assert_close(out_kernel.float(), out_ref.float(), rtol=7e-2, atol=7e-2)
        torch.testing.assert_close(angle_state.float(), angle_ref.float(), rtol=7e-2, atol=7e-2)
        torch.testing.assert_close(ssm_state.float(), ssm_ref.float(), rtol=7e-2, atol=7e-2)
        torch.testing.assert_close(k_state.float(), k_ref.float(), rtol=7e-2, atol=7e-2)
        torch.testing.assert_close(v_state.float(), v_ref.float(), rtol=7e-2, atol=7e-2)

    @unittest.skipUnless(_runtime_ready(), "requires torch + CUDA H100")
    def test_combined_varlen_matches_reference(self) -> None:
        cu_seqlens = torch.tensor([0, 11, 32], dtype=torch.int32, device="cuda")
        inputs = create_inputs(
            batch=1,
            seqlen=32,
            nheads=8,
            nheads_qk=2,
            headdim_qk=64,
            headdim_v=32,
            dtype=torch.bfloat16,
            device="cuda",
            has_D=True,
            has_Z=True,
            has_input_states=True,
            cu_seqlens=cu_seqlens,
        )
        out_kernel = mamba3_siso_combined(
            **inputs,
            chunk_size=16,
            return_final_states=False,
            cu_seqlens=cu_seqlens,
        )
        out_ref, _ = mamba3_siso_fwd_ref(
            **_forward_ref_kwargs(inputs),
            cu_seqlens=cu_seqlens,
        )
        torch.testing.assert_close(out_kernel.float(), out_ref.float(), rtol=7e-2, atol=7e-2)

    def test_step_ref_matches_forward_ref(self) -> None:
        device = "cpu"
        inputs = create_inputs(
            batch=1,
            seqlen=16,
            nheads=4,
            nheads_qk=2,
            headdim_qk=32,
            headdim_v=32,
            dtype=torch.float32,
            device=device,
            has_D=True,
            has_Z=True,
            has_input_states=True,
        )
        out_step, final_step = mamba3_siso_step_ref(**inputs)
        out_fwd, final_fwd = mamba3_siso_fwd_ref(**_forward_ref_kwargs(inputs))
        torch.testing.assert_close(out_step, out_fwd, rtol=5e-4, atol=5e-4)
        for lhs, rhs in zip(final_step, final_fwd):
            torch.testing.assert_close(lhs, rhs, rtol=5e-4, atol=5e-4)


if __name__ == "__main__":
    unittest.main()
