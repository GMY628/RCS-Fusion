from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F


class PairRelation(NamedTuple):
    z_a: torch.Tensor
    z_b: torch.Tensor
    m: torch.Tensor
    d: torch.Tensor
    r: torch.Tensor


class ConvProjector(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.GroupNorm(8, out_channels),
        )

    def forward(self, x, size):
        x = self.proj(x)
        if x.shape[-2:] != size:
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return x.flatten(2).transpose(1, 2)


def mlp(in_dim, hidden_dim, out_dim):
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim), nn.GELU(),
        nn.Linear(hidden_dim, out_dim), nn.LayerNorm(out_dim),
    )


class FeatureAdaptor(nn.Module):
    """Feature alignment and relation reasoning, Eqs. (1)-(4)."""

    def __init__(self, dino_dim=768, clip_dim=768, embed_dim=256, token_grid=(16, 16)):
        super().__init__()
        self.embed_dim = embed_dim
        self.token_grid = token_grid
        self.projectors = nn.ModuleList(
            ConvProjector(channels, 256) for channels in (dino_dim, dino_dim, clip_dim)
        )
        self.aligner = mlp(3 * 256, 512, embed_dim)
        self.pair_encoder = mlp(4 * embed_dim, embed_dim, embed_dim)
        self.source_a = nn.Sequential(nn.Linear(2 * embed_dim, embed_dim), nn.LayerNorm(embed_dim))
        self.source_b = nn.Sequential(nn.Linear(2 * embed_dim, embed_dim), nn.LayerNorm(embed_dim))
        self.sharedness = self._relation_head(embed_dim)
        self.dominance = self._relation_head(embed_dim)
        self.radius = self._relation_head(embed_dim)

    @staticmethod
    def _relation_head(dim):
        return nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.LayerNorm(dim), nn.Linear(dim, 1))

    def align(self, maps):
        tokens = [projector(x.float(), self.token_grid) for projector, x in zip(self.projectors, maps)]
        return self.aligner(torch.cat(tokens, dim=-1))

    def _source_tokens(self, y_a, y_b):
        q = self.pair_encoder(torch.cat((y_a, y_b, (y_a - y_b).abs(), y_a * y_b), dim=-1))
        z_a = self.source_a(torch.cat((q, y_a), dim=-1))
        z_b = self.source_b(torch.cat((q, y_b), dim=-1))
        return z_a, z_b, q

    def encode_pair(self, y_a, y_b):
        z_a, z_b, q = self._source_tokens(y_a, y_b)
        return PairRelation(
            z_a, z_b, self.sharedness(q).squeeze(-1).sigmoid(),
            self.dominance(q).squeeze(-1).sigmoid(), F.softplus(self.radius(q).squeeze(-1)),
        )

    def encode_fused(self, y_f):
        z_a, z_b, _ = self._source_tokens(y_f, y_f)
        return 0.5 * (z_a + z_b)

    def forward(self, maps_a, maps_b):
        return self.encode_pair(self.align(maps_a), self.align(maps_b))
