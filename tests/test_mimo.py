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

from light_mamba_3 import mamba3_mimo


def _runtime_ready() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _rotary_pairwise(tensor: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    reshaped = tensor.view(*tensor.shape[:-1], -1, 2)
    x0 = reshaped[..., 0]
    x1 = reshaped[..., 1]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.stack([y0, y1], dim=-1).view_as(tensor)


def _rotary_half(tensor: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    reshaped = tensor.view(*tensor.shape[:-1], 4, -1)
    x0 = reshaped[..., 0, :]
    x1 = reshaped[..., 2, :]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.stack([y0, reshaped[..., 1, :], y1, reshaped[..., 3, :]], dim=-2).view_as(tensor)


def apply_angle_dt_reference(angle: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    return torch.cumsum(torch.tanh(angle.to(torch.float32)) * dt[..., None].to(torch.float32) * math.pi, dim=1)


def mamba3_mimo_step_ref(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    ADT: torch.Tensor,
    DT: torch.Tensor,
    Trap: torch.Tensor,
    Q_bias: torch.Tensor,
    K_bias: torch.Tensor,
    Angles: torch.Tensor,
    MIMO_V: torch.Tensor,
    MIMO_O: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    Z: Optional[torch.Tensor] = None,
    MIMO_Z: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    batch, seqlen, mimo_rank, nheads_qk, headdim_qk = Q.shape
    _, _, nheads, headdim_v = V.shape
    if nheads_qk != nheads:
        Q = torch.repeat_interleave(Q, nheads // nheads_qk, dim=3)
        K = torch.repeat_interleave(K, nheads // nheads_qk, dim=3)

    q_bias = Q_bias.permute(1, 0, 2)
    k_bias = K_bias.permute(1, 0, 2)
    angle_state = torch.zeros((batch, nheads, Angles.shape[-1]), dtype=torch.float32, device=Q.device)
    ssm_state = torch.zeros((batch, nheads, headdim_v, headdim_qk), dtype=torch.float32, device=Q.device)
    k_state = torch.zeros((batch, nheads, mimo_rank, headdim_qk), dtype=Q.dtype, device=Q.device)
    v_state = torch.zeros((batch, nheads, mimo_rank, headdim_v), dtype=V.dtype, device=Q.device)
    v_proj = torch.einsum("bshp,hrp->bsrhp", V, MIMO_V)
    z_proj = torch.einsum("bshp,hrp->bsrhp", Z, MIMO_Z) if Z is not None else None

    outputs = []
    for idx in range(seqlen):
        q = Q[:, idx] + q_bias.unsqueeze(0)
        k = K[:, idx] + k_bias.unsqueeze(0)
        v = v_proj[:, idx]
        if z_proj is not None:
            z = z_proj[:, idx]
        else:
            z = None

        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        if z is not None:
            z = z.permute(0, 2, 1, 3)

        angle_state = angle_state + torch.tanh(Angles[:, idx]).to(torch.float32) * DT[:, :, idx].unsqueeze(-1) * math.pi
        cos_angles = torch.cos(angle_state).unsqueeze(2)
        sin_angles = torch.sin(angle_state).unsqueeze(2)
        q_rot = _rotary_pairwise(q, cos_angles, sin_angles)
        k_rot = _rotary_pairwise(k, cos_angles, sin_angles)

        trap = torch.sigmoid(Trap[:, :, idx])
        alpha = torch.exp(ADT[:, :, idx])
        beta = (1.0 - trap) * DT[:, :, idx] * alpha
        gamma = trap * DT[:, :, idx]

        prev_kv = torch.einsum("bhrd,bhrp->bhpd", k_state, v_state)
        curr_kv = torch.einsum("bhrd,bhrp->bhpd", k_rot, v)
        ssm_state = alpha[:, :, None, None] * ssm_state
        ssm_state = ssm_state + beta[:, :, None, None] * prev_kv
        ssm_state = ssm_state + gamma[:, :, None, None] * curr_kv

        out = torch.einsum("bhpd,bhrd->bhrp", ssm_state, q_rot.to(torch.float32))
        if D is not None:
            out = out + D[None, :, None, None] * v
        if z is not None:
            out = out * z * torch.sigmoid(z)
        out = torch.einsum("bhrp,hrp->bhp", out, MIMO_O)
        outputs.append(out)

        k_state = k_rot
        v_state = v

    return torch.stack(outputs, dim=1), (angle_state, ssm_state, k_state, v_state)


def mamba3_mimo_chunk_ref(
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
    *,
    chunk_size: int,
    rotary_dim_divisor: int,
    dtype: torch.dtype,
    return_state: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    batch, seqlen, mimo_rank, nheads_qk, headdim_qk = Q.shape
    _, _, nheads, headdim_v = V.shape
    if nheads_qk != nheads:
        Q = torch.repeat_interleave(Q, nheads // nheads_qk, dim=3)
        K = torch.repeat_interleave(K, nheads // nheads_qk, dim=3)

    q = (Q.to(dtype) + Q_bias.permute(1, 0, 2).to(dtype).unsqueeze(0).unsqueeze(0))
    k = (K.to(dtype) + K_bias.permute(1, 0, 2).to(dtype).unsqueeze(0).unsqueeze(0))
    v = V.to(dtype)
    qk_dot = torch.einsum("bsRhd,bsrhd->bsRrh", q, k)

    angles = Angles.to(dtype).unsqueeze(2)
    cos_angles = torch.cos(angles)
    sin_angles = torch.sin(angles)
    if rotary_dim_divisor == 4:
        q = _rotary_half(q, cos_angles, sin_angles)
        k = _rotary_half(k, cos_angles, sin_angles)
    else:
        q = _rotary_pairwise(q, cos_angles, sin_angles)
        k = _rotary_pairwise(k, cos_angles, sin_angles)

    final_k = k[:, -1].contiguous().clone() if return_state else None
    final_angle = torch.remainder(Angles[:, -1].to(torch.float32), 2 * math.pi) if return_state else None

    nchunks = seqlen // chunk_size
    dA_cs = torch.cumsum(ADT.reshape(batch, nheads, nchunks, chunk_size), dim=-1)
    dA_cs_rev = dA_cs[..., -1:] - dA_cs
    trap = torch.sigmoid(Trap.to(torch.float32))
    gamma = DT.to(torch.float32) * trap
    dt_shifted = F.pad(DT.to(torch.float32)[:, :, 1:], (0, 1), value=0.0)
    trap_shifted = F.pad(trap[:, :, 1:], (0, 1), value=0.0)
    shifted_gamma = dt_shifted * (1.0 - trap_shifted)
    factor = gamma + shifted_gamma
    k = torch.einsum("bsrhd,bhs->bsrhd", k, factor.to(k.dtype))
    qk_dot = torch.einsum("bsRrh,bhs->bsRrh", qk_dot, shifted_gamma.to(qk_dot.dtype))
    v_proj = torch.einsum("bshp,hrp->bsrhp", v, MIMO_V.to(dtype))

    outer_mask = (dA_cs[..., :, None] - dA_cs[..., None, :]).masked_fill(
        ~torch.tril(torch.ones(chunk_size, chunk_size, device=Q.device, dtype=torch.bool)),
        -torch.inf,
    )
    mimo_mask = outer_mask.repeat_interleave(mimo_rank, dim=-2).repeat_interleave(mimo_rank, dim=-1)

    q_chunk = q.reshape(batch, nchunks, chunk_size, mimo_rank, nheads, headdim_qk)
    q_chunk = q_chunk.permute(0, 4, 1, 2, 3, 5).reshape(batch, nheads, nchunks, chunk_size * mimo_rank, headdim_qk)
    k_chunk = k.reshape(batch, nchunks, chunk_size, mimo_rank, nheads, headdim_qk).permute(0, 4, 1, 2, 3, 5)
    v_chunk = v_proj.reshape(batch, nchunks, chunk_size, mimo_rank, nheads, headdim_v).permute(0, 4, 1, 2, 3, 5)
    k_scaled = k_chunk * torch.exp(dA_cs_rev).unsqueeze(-1).unsqueeze(-1).to(k.dtype)
    k_flat = k_chunk.reshape(batch, nheads, nchunks, chunk_size * mimo_rank, headdim_qk)
    k_scaled_flat = k_scaled.reshape(batch, nheads, nchunks, chunk_size * mimo_rank, headdim_qk)
    v_flat = v_chunk.reshape(batch, nheads, nchunks, chunk_size * mimo_rank, headdim_v)

    kv = torch.matmul(k_scaled_flat.transpose(-1, -2).to(torch.float32), v_flat.to(torch.float32))
    curr_state = torch.zeros_like(kv[:, :, 0])
    state_history = []
    next_state = curr_state
    for idx in range(nchunks):
        state_history.append(curr_state)
        decay = torch.exp(dA_cs[:, :, idx, -1]).unsqueeze(-1).unsqueeze(-1)
        next_state = decay * curr_state + kv[:, :, idx]
        curr_state = next_state
    state_history = torch.stack(state_history, dim=2)

    q_inter = q_chunk * torch.exp(dA_cs).repeat_interleave(mimo_rank, dim=-1).unsqueeze(-1).to(q_chunk.dtype)
    inter = torch.matmul(q_inter.to(torch.float32), state_history)
    intra = torch.matmul(
        (torch.matmul(q_chunk.to(torch.float32), k_flat.transpose(-1, -2).to(torch.float32)) * torch.exp(mimo_mask)),
        v_flat.to(torch.float32),
    )
    out = (inter + intra).reshape(batch, nheads, nchunks, chunk_size, mimo_rank, headdim_v)

    v_for_qkv = v_proj.permute(0, 3, 1, 2, 4)
    qk_term = qk_dot.permute(0, 4, 1, 2, 3)
    qkv = torch.einsum("bhtRr,bhtrp->bhtRp", qk_term.to(torch.float32), v_for_qkv.to(torch.float32))
    out = out - qkv.reshape(batch, nheads, nchunks, chunk_size, mimo_rank, headdim_v)
    if D is not None:
        out = out + (
            v_for_qkv.to(torch.float32) * D.to(torch.float32)[None, :, None, None, None]
        ).reshape(batch, nheads, nchunks, chunk_size, mimo_rank, headdim_v)
    if Z is not None:
        z_proj = torch.einsum("bshp,hrp->bsrhp", Z.to(dtype), MIMO_Z.to(dtype))
        z_proj = z_proj.reshape(batch, nchunks, chunk_size, mimo_rank, nheads, headdim_v).permute(0, 4, 1, 2, 3, 5)
        out = out * (z_proj * torch.sigmoid(z_proj))

    if MIMO_Out is not None:
        out_contract = torch.einsum("bhncrp,hrp->bhncp", out.to(dtype), MIMO_Out.to(dtype))
        out_contract = out_contract.permute(0, 2, 3, 1, 4).reshape(batch, seqlen, nheads, headdim_v)
    else:
        out_contract = out.permute(0, 2, 3, 4, 1, 5).reshape(batch, seqlen, mimo_rank, nheads, headdim_v)
    return out_contract, final_angle, next_state if return_state else None, final_k


def build_inputs(device: str, dtype: torch.dtype) -> dict:
    torch.manual_seed(0)
    if device == "cuda":
        torch.cuda.manual_seed_all(0)
    batch, seqlen, mimo_rank, nheads_qk, nheads = 2, 32, 4, 2, 8
    headdim_qk, headdim_v = 64, 32
    q = torch.randn(batch, seqlen, mimo_rank, nheads_qk, headdim_qk, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn(batch, seqlen, nheads, headdim_v, device=device, dtype=dtype, requires_grad=True)
    dt = F.softplus(torch.randn(batch, nheads, seqlen, device=device, dtype=torch.float32)).requires_grad_(True)
    adt = (-dt.detach() * 0.5).clone().requires_grad_(True)
    trap = torch.rand(batch, nheads, seqlen, device=device, dtype=dtype, requires_grad=True)
    q_bias = torch.randn(nheads, mimo_rank, headdim_qk, device=device, dtype=torch.float32, requires_grad=True)
    k_bias = torch.randn_like(q_bias, requires_grad=True)
    mimo_v = (torch.randn(nheads, mimo_rank, headdim_v, device=device, dtype=torch.float32) / mimo_rank).requires_grad_(True)
    mimo_z = (torch.randn(nheads, mimo_rank, headdim_v, device=device, dtype=torch.float32) / mimo_rank).requires_grad_(True)
    mimo_o = (torch.randn(nheads, mimo_rank, headdim_v, device=device, dtype=torch.float32) / mimo_rank).requires_grad_(True)
    d = torch.randn(nheads, device=device, dtype=torch.float32, requires_grad=True)
    z = torch.randn(batch, seqlen, nheads, headdim_v, device=device, dtype=dtype, requires_grad=True)
    raw_angles = torch.rand(batch, seqlen, nheads, headdim_qk // 4, device=device, dtype=torch.float32)
    angles = apply_angle_dt_reference(raw_angles, dt.permute(0, 2, 1)).detach()
    return {
        "Q": q,
        "K": k,
        "V": v,
        "ADT": adt,
        "DT": dt,
        "Trap": trap,
        "Q_bias": q_bias,
        "K_bias": k_bias,
        "MIMO_V": mimo_v,
        "MIMO_Z": mimo_z,
        "MIMO_Out": mimo_o,
        "Angles": angles,
        "D": d,
        "Z": z,
    }


class MimoKernelTests(unittest.TestCase):
    def test_chunk_ref_matches_step_ref(self) -> None:
        device = "cpu"
        dtype = torch.float32
        batch, seqlen, mimo_rank, nheads_qk, nheads = 1, 32, 4, 1, 4
        headdim_qk, headdim_v = 32, 32
        q = torch.randn(batch, seqlen, mimo_rank, nheads_qk, headdim_qk, device=device, dtype=dtype)
        k = torch.randn_like(q)
        v = torch.randn(batch, seqlen, nheads, headdim_v, device=device, dtype=dtype)
        q_bias = torch.randn(nheads, mimo_rank, headdim_qk, device=device, dtype=dtype)
        k_bias = torch.randn_like(q_bias)
        mimo_v = torch.randn(nheads, mimo_rank, headdim_v, device=device, dtype=dtype)
        mimo_o = torch.randn(nheads, mimo_rank, headdim_v, device=device, dtype=dtype)
        mimo_z = torch.randn_like(mimo_v)
        z = torch.randn_like(v)
        d = torch.randn(nheads, device=device, dtype=dtype)
        dt = F.softplus(torch.randn(batch, nheads, seqlen, device=device, dtype=torch.float32))
        adt = -0.5 * dt
        trap = torch.rand(batch, nheads, seqlen, device=device, dtype=dtype)
        raw_angles = torch.rand(batch, seqlen, nheads, headdim_qk // 2, device=device, dtype=torch.float32)
        angles = apply_angle_dt_reference(raw_angles, dt.permute(0, 2, 1))

        out_chunk, _, _, _ = mamba3_mimo_chunk_ref(
            q,
            k,
            v,
            adt,
            dt,
            trap,
            q_bias,
            k_bias,
            mimo_v,
            mimo_z,
            mimo_o,
            angles,
            d,
            z,
            chunk_size=16,
            rotary_dim_divisor=2,
            dtype=dtype,
            return_state=True,
        )
        out_step, _ = mamba3_mimo_step_ref(
            q,
            k,
            v,
            adt,
            dt,
            trap,
            q_bias,
            k_bias,
            raw_angles,
            mimo_v,
            mimo_o,
            D=d,
            Z=z,
            MIMO_Z=mimo_z,
        )
        torch.testing.assert_close(out_chunk, out_step, rtol=2e-2, atol=2e-2)

    @unittest.skipUnless(_runtime_ready(), "requires torch + CUDA H100")
    def test_forward_relative_error_lt_10pct(self) -> None:
        inputs = build_inputs("cuda", torch.bfloat16)
        out_kernel = mamba3_mimo(
            **inputs,
            chunk_size=16,
            rotary_dim_divisor=4,
            dtype=torch.bfloat16,
            return_state=False,
        )
        out_ref, _, _, _ = mamba3_mimo_chunk_ref(
            **inputs,
            chunk_size=16,
            rotary_dim_divisor=4,
            dtype=torch.float32,
            return_state=False,
        )
        diff = (out_kernel.float() - out_ref.float()).abs().max()
        denom = out_ref.float().abs().max().clamp_min(1e-5)
        self.assertLess(float((diff / denom).detach().cpu()), 0.10)

    @unittest.skipUnless(_runtime_ready(), "requires torch + CUDA H100")
    def test_backward_relative_error_lt_10pct(self) -> None:
        inputs = build_inputs("cuda", torch.bfloat16)
        out_kernel = mamba3_mimo(
            **inputs,
            chunk_size=16,
            rotary_dim_divisor=4,
            dtype=torch.bfloat16,
            return_state=False,
        )
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        grad = torch.randn_like(out_kernel)
        grads_kernel = torch.autograd.grad(
            out_kernel,
            [
                inputs["Q"],
                inputs["K"],
                inputs["V"],
                inputs["ADT"],
                inputs["DT"],
                inputs["Trap"],
                inputs["Q_bias"],
                inputs["K_bias"],
                inputs["MIMO_V"],
                inputs["MIMO_Z"],
                inputs["MIMO_Out"],
                inputs["D"],
                inputs["Z"],
            ],
            grad_outputs=grad,
            allow_unused=True,
        )

        ref_inputs = {key: value.detach().clone().to(torch.float32).requires_grad_(value.requires_grad) for key, value in inputs.items()}
        out_ref, _, _, _ = mamba3_mimo_chunk_ref(
            **ref_inputs,
            chunk_size=16,
            rotary_dim_divisor=4,
            dtype=torch.float32,
            return_state=False,
        )
        grads_ref = torch.autograd.grad(
            out_ref,
            [
                ref_inputs["Q"],
                ref_inputs["K"],
                ref_inputs["V"],
                ref_inputs["ADT"],
                ref_inputs["DT"],
                ref_inputs["Trap"],
                ref_inputs["Q_bias"],
                ref_inputs["K_bias"],
                ref_inputs["MIMO_V"],
                ref_inputs["MIMO_Z"],
                ref_inputs["MIMO_Out"],
                ref_inputs["D"],
                ref_inputs["Z"],
            ],
            grad_outputs=grad.float(),
            allow_unused=True,
        )

        for grad_kernel, grad_ref in zip(grads_kernel, grads_ref):
            if grad_kernel is None or grad_ref is None:
                continue
            diff = (grad_kernel.float() - grad_ref.float()).abs().max()
            denom = grad_ref.float().abs().max().clamp_min(1e-5)
            self.assertLess(float((diff / denom).detach().cpu()), 0.10)


if __name__ == "__main__":
    unittest.main()
