"""Experimental GENESIS Neural Core 2 architecture.

This is an isolated research branch. It does not replace GenesisTransformer and
is not checkpoint-compatible with it. Components: RMSNorm, RoPE, GQA, SwiGLU,
PyTorch scaled-dot-product attention and an optional autoregressive KV cache.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    """Root-mean-square normalization with a learned scale."""

    def __init__(self, dimension: int, eps: float = 1e-6) -> None:
        super().__init__()
        if type(dimension) is not int or dimension < 1:
            raise ValueError("dimension must be a positive integer")
        if not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        self.weight = nn.Parameter(torch.ones(dimension))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normalized.to(dtype=x.dtype) * self.weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    even = x[..., ::2]
    odd = x[..., 1::2]
    return torch.stack((-odd, even), dim=-1).flatten(-2)


def _apply_rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to [B,H,T,D] tensors."""
    head_dim = x.shape[-1]
    if head_dim % 2:
        raise ValueError("RoPE requires an even attention head dimension")
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device=x.device,
                                                 dtype=torch.float32) / head_dim))
    angles = torch.outer(positions.to(torch.float32), inv_freq)
    angles = torch.repeat_interleave(angles, 2, dim=-1)
    cos = angles.cos().to(dtype=x.dtype)[None, None, :, :]
    sin = angles.sin().to(dtype=x.dtype)[None, None, :, :]
    return x * cos + _rotate_half(x) * sin


class GroupedQueryAttention(nn.Module):
    """Causal grouped-query attention with optional per-layer KV caching."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int,
                 dropout: float = 0.0) -> None:
        super().__init__()
        if type(n_heads) is not int or type(n_kv_heads) is not int or n_heads < 1 or n_kv_heads < 1:
            raise ValueError("head counts must be positive integers")
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if n_heads % n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        if self.head_dim % 2:
            raise ValueError("head dimension must be even for RoPE")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.dropout = float(dropout)
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        batch, query_length, _ = x.shape
        q = self.q_proj(x).view(batch, query_length, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, query_length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, query_length, self.n_kv_heads, self.head_dim).transpose(1, 2)

        past_length = 0
        if past_key_value is not None:
            past_k, past_v = past_key_value
            if past_k.shape[:2] != (batch, self.n_kv_heads) or past_v.shape != past_k.shape:
                raise ValueError("KV cache has an incompatible shape")
            past_length = past_k.shape[2]

        positions = torch.arange(past_length, past_length + query_length, device=x.device)
        q = _apply_rope(q, positions)
        k = _apply_rope(k, positions)
        if past_key_value is not None:
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)
            if query_length != 1:
                raise ValueError("cached decoding currently accepts exactly one new token")
            is_causal = False  # All keys are past/current; there are no future keys.
        else:
            is_causal = True

        # PyTorch SDPA natively supports GQA on supported builds. Repeat fallback
        # keeps the semantics portable and is still useful for the small research model.
        try:
            attended = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0,
                is_causal=is_causal,
                enable_gqa=(self.n_heads != self.n_kv_heads),
            )
        except TypeError:  # Older PyTorch without enable_gqa keyword.
            if self.n_heads != self.n_kv_heads:
                repeat = self.n_heads // self.n_kv_heads
                k_attn = k.repeat_interleave(repeat, dim=1)
                v_attn = v.repeat_interleave(repeat, dim=1)
            else:
                k_attn, v_attn = k, v
            attended = F.scaled_dot_product_attention(
                q, k_attn, v_attn, dropout_p=self.dropout if self.training else 0.0,
                is_causal=is_causal,
            )
        attended = attended.transpose(1, 2).contiguous().view(batch, query_length, self.d_model)
        present = (k, v) if use_cache else None
        return self.o_proj(attended), present


class SwiGLU(nn.Module):
    """SwiGLU feed-forward layer."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GenesisV2Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int,
                 dropout: float = 0.0, mlp_multiplier: float = 8 / 3) -> None:
        super().__init__()
        head_dim = d_model // n_heads
        hidden_dim = max(8, int((mlp_multiplier * d_model) // 8 * 8))
        self.attn_norm = RMSNorm(d_model)
        self.attn = GroupedQueryAttention(d_model, n_heads, n_kv_heads, dropout)
        self.mlp_norm = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor,
                past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
                use_cache: bool = False):
        attn, present = self.attn(self.attn_norm(x), past_key_value, use_cache)
        x = x + self.dropout(attn)
        x = x + self.dropout(self.mlp(self.mlp_norm(x)))
        return x, present


class GenesisTransformerV2(nn.Module):
    """Experimental RoPE/GQA/RMSNorm/SwiGLU decoder-only Transformer."""

    def __init__(self, vocab_size: int, block_size: int = 128,
                 d_model: int = 128, n_heads: int = 4, n_kv_heads: int = 2,
                 n_layers: int = 4, dropout: float = 0.0,
                 mlp_multiplier: float = 8 / 3) -> None:
        super().__init__()
        if type(vocab_size) is not int or vocab_size < 2:
            raise ValueError("vocab_size must be an integer >= 2")
        if type(block_size) is not int or block_size < 2:
            raise ValueError("block_size must be an integer >= 2")
        if type(n_heads) is not int or type(n_kv_heads) is not int or type(n_layers) is not int:
            raise TypeError("head and layer counts must be integers")
        if n_heads < 1 or n_kv_heads < 1 or n_heads % n_kv_heads or n_layers < 1:
            raise ValueError("invalid attention head or layer count")
        if type(d_model) is not int or d_model < 8 or d_model % n_heads:
            raise ValueError("d_model must be >= 8 and divisible by n_heads")
        if (d_model // n_heads) % 2:
            raise ValueError("d_model / n_heads must be even for RoPE")
        if not isinstance(dropout, (int, float)) or not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not isinstance(mlp_multiplier, (int, float)) or not math.isfinite(mlp_multiplier) or mlp_multiplier <= 0:
            raise ValueError("mlp_multiplier must be finite and positive")
        self.vocab_size, self.block_size = vocab_size, block_size
        self.d_model, self.n_heads, self.n_kv_heads, self.n_layers = d_model, n_heads, n_kv_heads, n_layers
        self.dropout_rate = float(dropout)
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            GenesisV2Block(d_model, n_heads, n_kv_heads, float(dropout), float(mlp_multiplier))
            for _ in range(n_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None,
                past_key_values: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
                use_cache: bool = False):
        if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must be a rank-2 integer tensor [batch, sequence]")
        batch, seq_len = input_ids.shape
        if not 1 <= seq_len <= self.block_size:
            raise ValueError(f"Sequence length must be between 1 and {self.block_size}")
        if input_ids.numel() and (input_ids.min() < 0 or input_ids.max() >= self.vocab_size):
            raise ValueError("input_ids contain token IDs outside vocabulary")
        if past_key_values is not None and len(past_key_values) != self.n_layers:
            raise ValueError("past_key_values must contain one cache per layer")
        hidden = self.token_embedding(input_ids)
        presents = []
        for index, block in enumerate(self.blocks):
            past = None if past_key_values is None else past_key_values[index]
            hidden, present = block(hidden, past, use_cache)
            if use_cache:
                presents.append(present)
        logits = self.lm_head(self.final_norm(hidden))
        loss = None
        if targets is not None:
            if targets.shape != input_ids.shape or targets.dtype not in (torch.int32, torch.int64):
                raise ValueError("targets must be integer tensor with same shape as input_ids")
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size),
                                   targets.reshape(-1).long(), ignore_index=-100)
        if use_cache:
            return logits, loss, tuple(presents)
        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int,
                 temperature: float = 1.0, use_cache: bool = True,
                 greedy: bool = False) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("input_ids must contain a non-empty prompt")
        if type(max_new_tokens) is not int or not 0 <= max_new_tokens <= 4096:
            raise ValueError("max_new_tokens must be an integer between 0 and 4096")
        if not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        was_training = self.training
        self.eval()
        result = input_ids
        cache = None
        try:
            for _ in range(max_new_tokens):
                context = result[:, -self.block_size:]
                if use_cache and cache is not None and context.shape[1] == cache[0][0].shape[2] + 1:
                    # Feed only the newly generated token to the KV cache.
                    logits, _, cache = self(result[:, -1:], past_key_values=cache, use_cache=True)
                elif use_cache:
                    logits, _, cache = self(context, use_cache=True)
                else:
                    logits, _ = self(context)
                    cache = None
                next_logits = logits[:, -1, :] / float(temperature)
                if greedy:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    next_token = torch.multinomial(F.softmax(next_logits, dim=-1), num_samples=1)
                result = torch.cat((result, next_token), dim=1)
                if not use_cache:
                    cache = None
        finally:
            self.train(was_training)
        return result
