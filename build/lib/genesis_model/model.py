"""Small decoder-only causal Transformer used by GENESIS research experiments.

This is a newly reconstructed implementation matching the active training,
inference and SFT interfaces in this checkout. It is not claimed to reproduce
an unavailable historical implementation or to load unknown old checkpoints.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class GenesisTransformer(nn.Module):
    """Decoder-only Transformer with learned positions and causal self-attention."""

    def __init__(self, vocab_size: int, block_size: int = 128,
                 d_model: int = 128, n_heads: int = 4, n_layers: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        values = (vocab_size, block_size, d_model, n_heads, n_layers)
        if any(type(value) is not int for value in values):
            raise TypeError("Model dimensions must be integers")
        if vocab_size < 2 or block_size < 2 or d_model < 4 or n_heads < 1 or n_layers < 1:
            raise ValueError("Invalid Transformer dimensions")
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if not isinstance(dropout, (int, float)) or not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")

        self.vocab_size = vocab_size
        self.block_size = block_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout_rate = float(dropout)

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(block_size, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers,
                                            norm=nn.LayerNorm(d_model),
                                            enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Weight tying reduces parameters and follows common decoder-only practice.
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids: torch.Tensor,
                targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must be a rank-2 integer tensor [batch, sequence]")
        batch_size, sequence_length = input_ids.shape
        if sequence_length < 1 or sequence_length > self.block_size:
            raise ValueError(f"Sequence length must be between 1 and {self.block_size}")
        if input_ids.numel() and (input_ids.min() < 0 or input_ids.max() >= self.vocab_size):
            raise ValueError("input_ids contain token IDs outside the vocabulary")

        positions = torch.arange(sequence_length, device=input_ids.device)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)[None, :, :]
        # True entries are masked by PyTorch: no position can attend to its future.
        causal_mask = torch.triu(torch.ones(sequence_length, sequence_length,
                                             dtype=torch.bool, device=input_ids.device), diagonal=1)
        hidden = self.blocks(hidden, mask=causal_mask)
        logits = self.lm_head(self.final_norm(hidden))

        loss = None
        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError("targets must have the same shape as input_ids")
            if targets.dtype not in (torch.int32, torch.int64):
                raise ValueError("targets must be an integer tensor")
            # -100 is the standard ignored label used by the SFT pipeline.
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size),
                                   targets.reshape(-1).long(), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int,
                 temperature: float = 1.0) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("input_ids must contain a non-empty prompt")
        if type(max_new_tokens) is not int or not 0 <= max_new_tokens <= 4096:
            raise ValueError("max_new_tokens must be an integer between 0 and 4096")
        if not isinstance(temperature, (int, float)) or temperature <= 0:
            raise ValueError("temperature must be positive")
        if input_ids.numel() and (input_ids.min() < 0 or input_ids.max() >= self.vocab_size):
            raise ValueError("input_ids contain token IDs outside the vocabulary")
        was_training = self.training
        self.eval()
        result = input_ids
        try:
            for _ in range(max_new_tokens):
                context = result[:, -self.block_size:]
                logits, _ = self(context)
                next_logits = logits[:, -1, :] / float(temperature)
                probabilities = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
                result = torch.cat((result, next_token), dim=1)
        finally:
            self.train(was_training)
        return result
