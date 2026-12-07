"""Clean, modular PyTorch implementation of TabTransformer (Huang et al., 2020)
with the exact hyperparameter presets from Hartomo et al. (IEEE Access 2025).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TabTransformerConfig:
    """Hyperparameter configuration for TabTransformer."""

    dim: int
    dim_out: int
    depth: int
    heads: int
    attn_dropout: float = 0.1
    ff_dropout: float = 0.1
    mlp_dropout: float = 0.35
    batch_size: int = 64
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 1e-4


PAPER_HYPERPARAMS: Dict[str, TabTransformerConfig] = {
    "german": TabTransformerConfig(
        dim=64,
        dim_out=2,
        depth=2,
        heads=2,
        attn_dropout=0.1,
        ff_dropout=0.1,
        mlp_dropout=0.35,
        batch_size=64,
        epochs=100,
        lr=1e-3,
        weight_decay=1e-4,
    ),
    "bisaid": TabTransformerConfig(
        dim=128,
        dim_out=4,
        depth=1,
        heads=2,
        attn_dropout=0.1,
        ff_dropout=0.1,
        mlp_dropout=0.35,
        batch_size=64,
        epochs=100,
        lr=1e-3,
        weight_decay=1e-4,
    ),
}


class GEGLU(nn.Module):
    """Gated GELU activation for position-wise Transformer feed-forward layers."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_proj, gate = x.chunk(2, dim=-1)
        return x_proj * F.gelu(gate)


class TransformerEncoderBlock(nn.Module):
    """Single TabTransformer encoder block: MHSA -> Add & Norm -> GEGLU FFN -> Add & Norm."""

    def __init__(
        self,
        dim: int,
        heads: int,
        attn_dropout: float = 0.1,
        ff_dropout: float = 0.1,
        ff_mult: int = 4,
    ) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=attn_dropout,
            batch_first=True,
        )
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.norm1 = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ff_mult * 2),
            GEGLU(),
            nn.Dropout(ff_dropout),
            nn.Linear(dim * ff_mult, dim),
        )
        self.ff_dropout = nn.Dropout(ff_dropout)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + self.attn_dropout(attn_out))
        ff_out = self.ffn(x)
        x = self.norm2(x + self.ff_dropout(ff_out))
        return x


class TabTransformer(nn.Module):
    """TabTransformer architecture for mixed categorical and numerical tabular data.

    1. Categorical branch: Column-specific Embeddings + learnable column-ID embeddings
       processed through `depth` Transformer encoder blocks and flattened.
    2. Continuous branch: `nn.LayerNorm(num_continuous)`.
    3. Fusion & MLP head: Concatenation -> Linear/LayerNorm/GELU/Dropout -> raw logits.
    """

    def __init__(
        self,
        cat_cardinalities: List[int],
        num_continuous: int,
        dim: int = 64,
        dim_out: int = 2,
        depth: int = 2,
        heads: int = 2,
        attn_dropout: float = 0.1,
        ff_dropout: float = 0.1,
        mlp_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_categories = len(cat_cardinalities)
        self.num_continuous = num_continuous
        self.dim = dim
        self.dim_out = dim_out

        # Dedicated embedding table per categorical column
        self.cat_embeddings = nn.ModuleList(
            [nn.Embedding(num_classes, dim) for num_classes in cat_cardinalities]
        )
        # Learnable column-identifier embedding added to each column token
        self.col_id_embedding = nn.Parameter(
            torch.zeros(1, self.num_categories, dim)
        )
        nn.init.normal_(self.col_id_embedding, mean=0.0, std=0.02)

        self.transformer_blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    dim=dim,
                    heads=heads,
                    attn_dropout=attn_dropout,
                    ff_dropout=ff_dropout,
                )
                for _ in range(depth)
            ]
        )

        self.cont_norm = nn.LayerNorm(num_continuous) if num_continuous > 0 else nn.Identity()

        fusion_dim = self.num_categories * dim + num_continuous
        hidden_dim = 128

        self.mlp_head = nn.Sequential(
            nn.Dropout(mlp_dropout),
            nn.Linear(fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(mlp_dropout),
            nn.Linear(hidden_dim, dim_out),
        )

    def forward(self, x_cat: torch.Tensor, x_cont: torch.Tensor) -> torch.Tensor:
        """Forward pass returning unnormalized class logits of shape `(batch, dim_out)`."""
        if self.num_categories > 0:
            embedded = torch.stack(
                [emb(x_cat[:, idx]) for idx, emb in enumerate(self.cat_embeddings)],
                dim=1,
            )
            tokens = embedded + self.col_id_embedding
            for block in self.transformer_blocks:
                tokens = block(tokens)
            cat_flat = tokens.reshape(tokens.size(0), -1)
        else:
            cat_flat = torch.empty((x_cont.size(0), 0), device=x_cont.device, dtype=x_cont.dtype)

        if self.num_continuous > 0:
            cont_normed = self.cont_norm(x_cont)
            fused = torch.cat([cat_flat, cont_normed], dim=-1)
        else:
            fused = cat_flat

        return self.mlp_head(fused)


def build_tabtransformer(
    cat_cardinalities: List[int],
    num_continuous: int,
    config: TabTransformerConfig,
) -> TabTransformer:
    """Instantiate a `TabTransformer` from a `TabTransformerConfig`."""
    return TabTransformer(
        cat_cardinalities=cat_cardinalities,
        num_continuous=num_continuous,
        dim=config.dim,
        dim_out=config.dim_out,
        depth=config.depth,
        heads=config.heads,
        attn_dropout=config.attn_dropout,
        ff_dropout=config.ff_dropout,
        mlp_dropout=config.mlp_dropout,
    )


ENHANCED_HYPERPARAMS: Dict[str, TabTransformerConfig] = {
    "german": TabTransformerConfig(
        dim=32,
        dim_out=2,
        depth=1,
        heads=4,
        attn_dropout=0.25,
        ff_dropout=0.35,
        mlp_dropout=0.35,
        batch_size=64,
        epochs=80,
        lr=1.5e-3,
        weight_decay=3e-2,
    ),
    "bisaid": TabTransformerConfig(
        dim=64,
        dim_out=4,
        depth=2,
        heads=4,
        attn_dropout=0.15,
        ff_dropout=0.15,
        mlp_dropout=0.15,
        batch_size=64,
        epochs=80,
        lr=1.5e-3,
        weight_decay=5e-3,
    ),
}


class PLRTokenizer(nn.Module):
    """Periodic + Linear numerical feature tokenizer (Gorishniy et al., NeurIPS 2022).

    Maps each scalar continuous feature into a `dim`-dimensional token so numerical
    features participate equally in Transformer self-attention alongside categoricals.
    """

    def __init__(self, num_continuous: int, dim: int, n_bins: int = 16, sigma: float = 0.5) -> None:
        super().__init__()
        self.num_continuous = num_continuous
        self.freqs = nn.Parameter(torch.randn(num_continuous, n_bins) * sigma)
        self.periodic_proj = nn.Linear(n_bins * 2, dim)
        self.linear_weight = nn.Parameter(torch.randn(num_continuous, dim) * 0.05)
        self.linear_bias = nn.Parameter(torch.zeros(num_continuous, dim))

    def forward(self, x_cont: torch.Tensor) -> torch.Tensor:
        v = 2.0 * math.pi * x_cont.unsqueeze(-1) * self.freqs.unsqueeze(0)
        pe = torch.cat([torch.sin(v), torch.cos(v)], dim=-1)
        return (
            self.periodic_proj(pe)
            + x_cont.unsqueeze(-1) * self.linear_weight.unsqueeze(0)
            + self.linear_bias.unsqueeze(0)
        )


class PreNormTransformerBlock(nn.Module):
    """Pre-Norm Transformer block (LN -> MHSA -> Residual -> LN -> GEGLU FFN -> Residual)."""

    def __init__(
        self,
        dim: int,
        heads: int,
        attn_dropout: float = 0.15,
        ff_dropout: float = 0.25,
        ff_mult: int = 2,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=attn_dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(attn_dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ff_mult * 2),
            GEGLU(),
            nn.Dropout(ff_dropout),
            nn.Linear(dim * ff_mult, dim),
        )
        self.drop2 = nn.Dropout(ff_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x


class FTWeightedTabTransformer(nn.Module):
    """Upgraded Feature-Tokenized TabTransformer with Wide Residual Skip.

    Fixes two bottlenecks in the vanilla TabTransformer:
    1. Numerical features are tokenized via `PLRTokenizer` into `dim`-D tokens
       (instead of row-wise `LayerNorm(num_continuous)` concatenated as a tiny vector).
    2. Combines `[CLS]` + mean token pooling with a Wide & Deep linear skip connection
       for stronger generalization on small imbalanced tabular credit datasets.
    """

    def __init__(
        self,
        cat_cardinalities: List[int],
        num_continuous: int,
        dim: int = 32,
        dim_out: int = 2,
        depth: int = 1,
        heads: int = 4,
        attn_dropout: float = 0.25,
        ff_dropout: float = 0.35,
        mlp_dropout: float = 0.35,
        wide_scale: float = 0.35,
    ) -> None:
        super().__init__()
        self.num_categories = len(cat_cardinalities)
        self.num_continuous = num_continuous
        self.dim = dim
        self.dim_out = dim_out
        self.wide_scale = wide_scale

        self.cat_embeddings = nn.ModuleList(
            [nn.Embedding(num_classes, dim) for num_classes in cat_cardinalities]
        )
        self.num_tokenizer = PLRTokenizer(num_continuous, dim) if num_continuous > 0 else None

        total_tokens = 1 + self.num_categories + num_continuous
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.col_id_embedding = nn.Parameter(torch.randn(1, total_tokens, dim) * 0.02)

        self.blocks = nn.ModuleList(
            [
                PreNormTransformerBlock(
                    dim=dim,
                    heads=heads,
                    attn_dropout=attn_dropout,
                    ff_dropout=ff_dropout,
                )
                for _ in range(depth)
            ]
        )
        self.final_norm = nn.LayerNorm(dim)

        # Wide residual branch for strong linear calibration on small tabular N
        self.wide_cat = nn.ModuleList(
            [nn.Embedding(num_classes, dim_out) for num_classes in cat_cardinalities]
        )
        self.wide_num = nn.Linear(num_continuous, dim_out) if num_continuous > 0 else None

        self.mlp_head = nn.Sequential(
            nn.Dropout(mlp_dropout),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(mlp_dropout),
            nn.Linear(dim, dim_out),
        )

    def forward(self, x_cat: torch.Tensor, x_cont: torch.Tensor) -> torch.Tensor:
        batch_size = x_cat.size(0)
        tokens = [self.cls_token.expand(batch_size, -1, -1)]
        wide_logits = torch.zeros(
            batch_size,
            self.dim_out,
            device=x_cat.device,
            dtype=torch.float32,
        )

        if self.num_categories > 0:
            cat_toks = torch.stack(
                [emb(x_cat[:, idx]) for idx, emb in enumerate(self.cat_embeddings)],
                dim=1,
            )
            tokens.append(cat_toks)
            for idx, wide_emb in enumerate(self.wide_cat):
                wide_logits = wide_logits + wide_emb(x_cat[:, idx])

        if self.num_tokenizer is not None and self.num_continuous > 0:
            tokens.append(self.num_tokenizer(x_cont))
            wide_logits = wide_logits + self.wide_num(x_cont)

        z = torch.cat(tokens, dim=1) + self.col_id_embedding
        for block in self.blocks:
            z = block(z)
        z = self.final_norm(z)

        cls_repr = z[:, 0]
        mean_repr = z[:, 1:].mean(dim=1)
        deep_logits = self.mlp_head(torch.cat([cls_repr, mean_repr], dim=-1))
        return deep_logits + self.wide_scale * wide_logits


def build_ft_tabtransformer(
    cat_cardinalities: List[int],
    num_continuous: int,
    config: TabTransformerConfig,
) -> FTWeightedTabTransformer:
    """Instantiate an upgraded `FTWeightedTabTransformer`."""
    return FTWeightedTabTransformer(
        cat_cardinalities=cat_cardinalities,
        num_continuous=num_continuous,
        dim=config.dim,
        dim_out=config.dim_out,
        depth=config.depth,
        heads=config.heads,
        attn_dropout=config.attn_dropout,
        ff_dropout=config.ff_dropout,
        mlp_dropout=config.mlp_dropout,
    )
