#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from light_mamba_3 import mamba3_mimo


DEFAULT_DATASET_DIR = Path("/home/fabrizio/workspace/parameter-golf/data/datasets/fineweb10B_sp1024")
DEFAULT_TOKENIZER_PATH = Path("/home/fabrizio/workspace/parameter-golf/data/tokenizers/fineweb_1024_bpe.model")


def require_h100() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires CUDA and an H100 (SM90) GPU.")
    capability = torch.cuda.get_device_capability()
    if capability != (9, 0):
        raise RuntimeError(
            "This example is hard-gated to H100 / SM90. "
            f"Found compute capability {capability[0]}.{capability[1]}."
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.mean(x.float() * x.float(), dim=-1, keepdim=True)
        x_norm = x.float() * torch.rsqrt(rms + self.eps)
        return (x_norm * self.weight.float()).to(x.dtype)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, expansion: int = 4) -> None:
        super().__init__()
        hidden = expansion * d_model
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


@dataclass
class ModelConfig:
    vocab_size: int = 1024
    d_model: int = 256
    n_layers: int = 4
    nheads: int = 4
    nheads_qk: int = 1
    headdim: int = 64
    mimo_rank: int = 4
    chunk_size: int = 16
    rotary_dim_divisor: int = 4
    mlp_ratio: int = 4
    dropout: float = 0.0

    def validate(self, seq_len: int) -> None:
        if self.d_model != self.nheads * self.headdim:
            raise ValueError(
                f"d_model must equal nheads * headdim, got {self.d_model} != "
                f"{self.nheads} * {self.headdim}"
            )
        if self.nheads % self.nheads_qk != 0:
            raise ValueError(
                f"nheads ({self.nheads}) must be divisible by nheads_qk ({self.nheads_qk})."
            )
        if self.chunk_size * self.mimo_rank != 64:
            raise ValueError(
                "light_mamba_3.mamba3_mimo currently supports chunk_size * mimo_rank == 64 "
                f"for the H100 path, got {self.chunk_size} * {self.mimo_rank}."
            )
        if seq_len % self.chunk_size != 0:
            raise ValueError(
                f"seq_len must be divisible by chunk_size, got {seq_len} and {self.chunk_size}."
            )
        if self.headdim % self.rotary_dim_divisor != 0:
            raise ValueError(
                f"headdim must be divisible by rotary_dim_divisor, got {self.headdim} and "
                f"{self.rotary_dim_divisor}."
            )


class Mamba3MimoMixer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        angle_dim = config.headdim // config.rotary_dim_divisor
        self.angle_dim = angle_dim

        qk_dim = config.mimo_rank * config.nheads_qk * config.headdim
        v_dim = config.nheads * config.headdim
        angle_proj_dim = config.nheads * angle_dim

        self.q_proj = nn.Linear(config.d_model, qk_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, qk_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, v_dim, bias=False)
        self.z_proj = nn.Linear(config.d_model, v_dim, bias=False)
        self.dt_proj = nn.Linear(config.d_model, config.nheads, bias=False)
        self.a_proj = nn.Linear(config.d_model, config.nheads, bias=False)
        self.trap_proj = nn.Linear(config.d_model, config.nheads, bias=False)
        self.angle_proj = nn.Linear(config.d_model, angle_proj_dim, bias=False)
        self.out_proj = nn.Linear(v_dim, config.d_model, bias=False)

        self.dt_bias = nn.Parameter(torch.full((config.nheads,), -3.0, dtype=torch.float32))
        self.q_bias = nn.Parameter(
            torch.zeros(config.nheads, config.mimo_rank, config.headdim, dtype=torch.float32)
        )
        self.k_bias = nn.Parameter(
            torch.zeros(config.nheads, config.mimo_rank, config.headdim, dtype=torch.float32)
        )
        self.mimo_v = nn.Parameter(
            torch.ones(config.nheads, config.mimo_rank, config.headdim, dtype=torch.float32)
            / config.mimo_rank
        )
        self.mimo_z = nn.Parameter(
            torch.ones(config.nheads, config.mimo_rank, config.headdim, dtype=torch.float32)
        )
        self.mimo_out = nn.Parameter(
            torch.ones(config.nheads, config.mimo_rank, config.headdim, dtype=torch.float32)
            / config.mimo_rank
        )
        self.d_skip = nn.Parameter(torch.ones(config.nheads, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seqlen, _ = x.shape
        cfg = self.config

        q = self.q_proj(x).view(batch, seqlen, cfg.mimo_rank, cfg.nheads_qk, cfg.headdim)
        k = self.k_proj(x).view(batch, seqlen, cfg.mimo_rank, cfg.nheads_qk, cfg.headdim)
        v = self.v_proj(x).view(batch, seqlen, cfg.nheads, cfg.headdim)
        z = self.z_proj(x).view(batch, seqlen, cfg.nheads, cfg.headdim)

        dt_seq = F.softplus(self.dt_proj(x).float() + self.dt_bias.float())
        a_seq = -F.softplus(self.a_proj(x).float())
        adt = (a_seq * dt_seq).transpose(1, 2).contiguous()
        dt = dt_seq.transpose(1, 2).contiguous()
        trap = self.trap_proj(x).transpose(1, 2).contiguous().to(x.dtype)

        raw_angles = self.angle_proj(x).view(batch, seqlen, cfg.nheads, self.angle_dim)
        angles = torch.cumsum(
            torch.tanh(raw_angles.float()) * dt_seq.unsqueeze(-1) * math.pi,
            dim=1,
        )

        y = mamba3_mimo(
            Q=q,
            K=k,
            V=v,
            ADT=adt,
            DT=dt,
            Trap=trap,
            Q_bias=self.q_bias,
            K_bias=self.k_bias,
            MIMO_V=self.mimo_v,
            MIMO_Z=self.mimo_z,
            MIMO_Out=self.mimo_out,
            Angles=angles,
            D=self.d_skip,
            Z=z,
            chunk_size=cfg.chunk_size,
            rotary_dim_divisor=cfg.rotary_dim_divisor,
            dtype=x.dtype,
            return_state=False,
        )
        y = y.reshape(batch, seqlen, cfg.d_model)
        return self.out_proj(y)


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.norm2 = RMSNorm(config.d_model)
        self.mixer = Mamba3MimoMixer(config)
        self.mlp = FeedForward(config.d_model, expansion=config.mlp_ratio)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.mixer(self.norm1(x)))
        x = x + self.dropout(self.mlp(self.norm2(x)))
        return x


class GPTMamba3Mimo(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([DecoderBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embedding_dropout(self.token_embedding(tokens))
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        return self.lm_head(x)


def load_data_shard(file: Path) -> torch.Tensor:
    header_bytes = 256 * np.dtype("<i4").itemsize
    token_bytes = np.dtype("<u2").itemsize
    header = np.fromfile(file, dtype="<i4", count=256)
    if header.size != 256 or int(header[0]) != 20240520 or int(header[1]) != 1:
        raise ValueError(f"Unexpected shard header for {file}")
    num_tokens = int(header[2])
    expected_size = header_bytes + num_tokens * token_bytes
    if file.stat().st_size != expected_size:
        raise ValueError(f"Shard size mismatch for {file}: expected {expected_size} bytes")
    tokens_np = np.fromfile(file, dtype="<u2", count=num_tokens, offset=header_bytes)
    if tokens_np.size != num_tokens:
        raise ValueError(f"Short read for {file}")
    return torch.from_numpy(tokens_np.astype(np.uint16, copy=False))


def load_validation_tokens(pattern: str, seq_len: int) -> torch.Tensor:
    files = [Path(p) for p in sorted(glob.glob(pattern))]
    if not files:
        raise FileNotFoundError(f"No files found for pattern: {pattern}")
    tokens = torch.cat([load_data_shard(file) for file in files]).contiguous()
    usable = ((tokens.numel() - 1) // seq_len) * seq_len
    if usable <= 0:
        raise ValueError(f"Validation split is too short for seq_len={seq_len}")
    return tokens[: usable + 1]


class TokenStream:
    def __init__(self, pattern: str) -> None:
        self.files = [Path(p) for p in sorted(glob.glob(pattern))]
        if not self.files:
            raise FileNotFoundError(f"No files found for pattern: {pattern}")
        self.file_idx = 0
        self.tokens = load_data_shard(self.files[0])
        self.pos = 0

    def _advance_file(self) -> None:
        self.file_idx = (self.file_idx + 1) % len(self.files)
        self.tokens = load_data_shard(self.files[self.file_idx])
        self.pos = 0

    def take(self, n: int) -> torch.Tensor:
        chunks: list[torch.Tensor] = []
        remaining = n
        while remaining > 0:
            avail = self.tokens.numel() - self.pos
            if avail <= 0:
                self._advance_file()
                continue
            k = min(remaining, avail)
            chunks.append(self.tokens[self.pos : self.pos + k])
            self.pos += k
            remaining -= k
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks)


class TokenLoader:
    def __init__(self, pattern: str, device: torch.device, pin_memory: bool = True) -> None:
        self.device = device
        self.pin_memory = pin_memory
        self.stream = TokenStream(pattern)

    def next_batch(self, tokens_per_batch: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        if tokens_per_batch < seq_len:
            raise ValueError(
                f"tokens_per_batch must be at least seq_len, got {tokens_per_batch} and {seq_len}."
            )
        if tokens_per_batch % seq_len != 0:
            raise ValueError(
                f"tokens_per_batch must be divisible by seq_len, got {tokens_per_batch} and {seq_len}."
            )
        local = self.stream.take(tokens_per_batch + 1).to(dtype=torch.int64)
        if self.pin_memory:
            local = local.pin_memory()
        x = local[:-1].reshape(-1, seq_len)
        y = local[1:].reshape(-1, seq_len)
        x = x.to(self.device, non_blocking=self.pin_memory)
        y = y.to(self.device, non_blocking=self.pin_memory)
        return x, y


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    *,
    val_tokens: torch.Tensor,
    seq_len: int,
    eval_batch_tokens: int,
    eval_batches: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> float:
    if eval_batch_tokens < seq_len:
        raise ValueError(
            f"eval_batch_tokens must be at least seq_len, got {eval_batch_tokens} and {seq_len}."
        )
    if eval_batch_tokens % seq_len != 0:
        raise ValueError(
            f"eval_batch_tokens must be divisible by seq_len, got {eval_batch_tokens} and {seq_len}."
        )
    model.eval()
    seqs_per_batch = eval_batch_tokens // seq_len
    total_seqs = (val_tokens.numel() - 1) // seq_len
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    token_count = torch.zeros((), dtype=torch.float64, device=device)
    batches_run = 0
    for batch_seq_start in range(0, total_seqs, seqs_per_batch):
        if batches_run >= eval_batches:
            break
        batch_seq_end = min(batch_seq_start + seqs_per_batch, total_seqs)
        raw_start = batch_seq_start * seq_len
        raw_end = batch_seq_end * seq_len + 1
        local = val_tokens[raw_start:raw_end].to(device=device, dtype=torch.int64, non_blocking=True)
        x = local[:-1].reshape(-1, seq_len)
        y = local[1:].reshape(-1, seq_len)
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        batch_tokens = y.numel()
        loss_sum += loss.detach().to(torch.float64) * batch_tokens
        token_count += batch_tokens
        batches_run += 1
    model.train()
    return float((loss_sum / token_count).item())


@torch.no_grad()
def generate_sample(
    model: nn.Module,
    *,
    prompt: torch.Tensor,
    num_new_tokens: int,
    seq_len: int,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    model.eval()
    tokens = prompt.clone()
    chunk_size = model.config.chunk_size
    for _ in range(num_new_tokens):
        ctx = tokens[:, -seq_len:]
        if ctx.size(1) < chunk_size:
            ctx = F.pad(ctx, (chunk_size - ctx.size(1), 0), value=0)
        elif ctx.size(1) % chunk_size != 0:
            pad = chunk_size - (ctx.size(1) % chunk_size)
            ctx = F.pad(ctx, (pad, 0), value=0)
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            logits = model(ctx)
        next_token = torch.argmax(logits[:, -1], dim=-1, keepdim=True)
        tokens = torch.cat([tokens, next_token], dim=1)
    model.train()
    return tokens


def decode_text(sp: spm.SentencePieceProcessor, tokens: torch.Tensor) -> str:
    ids = [int(token) for token in tokens.detach().cpu().tolist()]
    return sp.decode(ids).replace("\n", "\\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a GPT-style decoder LM built from light_mamba_3.mamba3_mimo on FineWeb SentencePiece shards."
    )
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--tokens-per-batch", type=int, default=4096)
    parser.add_argument("--eval-batch-tokens", type=int, default=4096)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--train-files", type=str, default=None)
    parser.add_argument("--val-files", type=str, default=None)
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--sample-prompt-tokens", type=int, default=32)
    parser.add_argument("--sample-tokens", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--nheads", type=int, default=4)
    parser.add_argument("--nheads-qk", type=int, default=1)
    parser.add_argument("--headdim", type=int, default=64)
    parser.add_argument("--mimo-rank", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--rotary-dim-divisor", type=int, default=4, choices=[2, 4])
    parser.add_argument("--mlp-ratio", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--sample-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_h100()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")

    dataset_dir = Path(args.data_dir).resolve()
    train_files = args.train_files or str(dataset_dir / "fineweb_train_*.bin")
    val_files = args.val_files or str(dataset_dir / "fineweb_val_*.bin")
    tokenizer_path = Path(args.tokenizer_path).resolve()
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer model not found: {tokenizer_path}")
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    vocab_size = int(sp.vocab_size())
    if args.vocab_size is not None and args.vocab_size != vocab_size:
        raise ValueError(
            f"--vocab-size={args.vocab_size} does not match tokenizer vocab_size={vocab_size}."
        )

    config = ModelConfig(
        vocab_size=vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        nheads=args.nheads,
        nheads_qk=args.nheads_qk,
        headdim=args.headdim,
        mimo_rank=args.mimo_rank,
        chunk_size=args.chunk_size,
        rotary_dim_divisor=args.rotary_dim_divisor,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
    )
    config.validate(args.seq_len)

    device = torch.device("cuda")
    amp_dtype = torch.bfloat16
    model = GPTMamba3Mimo(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )

    train_loader = TokenLoader(train_files, device=device, pin_memory=args.pin_memory)
    val_tokens = load_validation_tokens(val_files, args.seq_len)
    train_shards = len(sorted(glob.glob(train_files)))
    val_shards = len(sorted(glob.glob(val_files)))

    print("Training GPT-style Mamba3 MIMO LM")
    print(
        f"device={torch.cuda.get_device_name(0)} dataset={dataset_dir.name} "
        f"train_shards={train_shards} val_shards={val_shards} vocab_size={vocab_size}"
    )
    print(
        f"layers={config.n_layers} d_model={config.d_model} nheads={config.nheads} "
        f"nheads_qk={config.nheads_qk} headdim={config.headdim} "
        f"mimo_rank={config.mimo_rank} chunk_size={config.chunk_size}"
    )
    print(f"tokenizer={tokenizer_path}")

    running_tokens = 0
    tick = time.time()
    for step in range(1, args.steps + 1):
        x, y = train_loader.next_batch(args.tokens_per_batch, args.seq_len)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        running_tokens += x.numel()
        if step % args.log_every == 0 or step == 1:
            now = time.time()
            toks_per_sec = running_tokens / max(now - tick, 1e-6)
            print(
                f"step={step:04d} loss={loss.detach().float().item():.4f} "
                f"grad_norm={float(grad_norm):.3f} tok/s={toks_per_sec:,.0f}"
            )
            tick = now
            running_tokens = 0

        if step % args.eval_every == 0 or step == args.steps:
            val_loss = evaluate_loss(
                model,
                val_tokens=val_tokens,
                seq_len=args.seq_len,
                eval_batch_tokens=args.eval_batch_tokens,
                eval_batches=args.eval_batches,
                device=device,
                amp_dtype=amp_dtype,
            )
            print(f"eval_step={step:04d} val_loss={val_loss:.4f}")

        if step % args.sample_every == 0 or step == args.steps:
            prompt_len = max(1, min(args.sample_prompt_tokens, args.seq_len, val_tokens.numel() - 1))
            prompt = val_tokens[:prompt_len].to(device=device, dtype=torch.int64).unsqueeze(0)
            sample = generate_sample(
                model,
                prompt=prompt,
                num_new_tokens=args.sample_tokens,
                seq_len=args.seq_len,
                amp_dtype=amp_dtype,
            )
            prompt_text = decode_text(sp, sample[0, :prompt_len])
            sample_text = decode_text(sp, sample[0])
            print(f"prompt_text={prompt_text}")
            print(f"sample_text={sample_text}")
            print(f"sample_tokens={sample[0].detach().cpu().tolist()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
