from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

try:
    import helion
    import helion.language as hl
except ImportError:  # pragma: no cover - runtime dependency
    helion = None
    hl = None

from ._math import mod_2pi, sequence_slices


if helion is not None:

    @helion.kernel(static_shapes=False)
    def _angle_dt_scan(angle_seq: torch.Tensor, dt_seq: torch.Tensor) -> torch.Tensor:
        seqlen, dim = angle_seq.shape
        out = torch.empty((seqlen, dim), dtype=torch.float32, device=angle_seq.device)
        scaled = torch.tanh(angle_seq.to(torch.float32)) * dt_seq[:, None].to(torch.float32) * math.pi
        running = torch.zeros((dim,), dtype=torch.float32, device=angle_seq.device)
        for tile_s in hl.tile(seqlen):
            prefix = torch.cumsum(scaled[tile_s], dim=0)
            out[tile_s] = prefix + running[None, :]
            running = out[tile_s][-1]
        return out


def angle_dt_cumsum(
    angle: torch.Tensor,
    dt: torch.Tensor,
    *,
    init_state: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    batch, seqlen, nheads, dim = angle.shape
    out = torch.empty((batch, seqlen, nheads, dim), device=angle.device, dtype=torch.float32)
    sequence_ranges = sequence_slices(batch, seqlen, cu_seqlens)
    final_state = torch.empty((len(sequence_ranges), nheads, dim), device=angle.device, dtype=torch.float32)

    for seq_idx, (batch_idx, start, end) in enumerate(sequence_ranges):
        if end <= start:
            base = (
                init_state[seq_idx]
                if init_state is not None
                else torch.zeros((nheads, dim), device=angle.device, dtype=torch.float32)
            )
            final_state[seq_idx] = mod_2pi(base)
            continue
        for head_idx in range(nheads):
            angle_seq = angle[batch_idx, start:end, head_idx, :]
            dt_seq = dt[batch_idx, head_idx, start:end]
            if helion is not None:
                seq_out = _angle_dt_scan(angle_seq, dt_seq)
            else:
                seq_out = torch.cumsum(
                    torch.tanh(angle_seq.to(torch.float32))
                    * dt_seq[:, None].to(torch.float32)
                    * math.pi,
                    dim=0,
                )
            if init_state is not None:
                seq_out = seq_out + init_state[seq_idx, head_idx].to(torch.float32)
            seq_out = mod_2pi(seq_out)
            out[batch_idx, start:end, head_idx, :] = seq_out
            final_state[seq_idx, head_idx] = seq_out[-1]
    return out, final_state
