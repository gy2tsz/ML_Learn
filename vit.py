import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, embed_dim):
        super().__init__()

        assert embed_dim % num_heads == 0, f"embed dim should be divisible by num_heads"

        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.head_dim = embed_dim // num_heads

        self.query_proj = nn.Linear(
            embed_dim, embed_dim, bias=False
        )  # bias is redundant with the normalizations
        self.key_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.value_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ):
        N = q.size(0)

        Q = self.query_proj(q).view(N, -1, self.num_heads, self.head_dim).moveaxis(1, 2)
        K = self.key_proj(k).view(N, -1, self.num_heads, self.head_dim).moveaxis(1, 2)
        V = self.value_proj(v).view(N, -1, self.num_heads, self.head_dim).moveaxis(1, 2)

        Y = torch.matmul(Q, K.transpose(-1, -2)) / self.head_dim**0.5

        if mask:
            Y += mask

        Y = F.softmax(Y, dim=-1) @ V
        Y = Y.moveaxis(2, 1).contiguous().view(*q.size())

        return self.out_proj(Y)


class EncoderBlock(nn.Module):
    def __init__(self, num_heads, embed_dim):
        super().__init__()

        self.attn = MultiHeadAttention(num_heads, embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.layer_norm1 = nn.LayerNorm(embed_dim)
        self.layer_norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.attn(x, x, x) + x
        x = self.layer_norm1(x)
        x = self.mlp(x) + x
        x = self.layer_norm2(x)
        return x


class DecoderBlock(nn.Module):
    def __init__(self, num_heads, embed_dim):
        super().__init__()

        self.self_attn = MultiHeadAttention(embed_dim, embed_dim)
        self.cross_attn = MultiHeadAttention(embed_dim, embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.layer_norms = [nn.LayerNorm(embed_dim) for _ in range(3)]

    def forward(self, x, y, mask):
        x = self.self_attn(x, x, x, mask) + x
        x = self.layer_norms[0](x)
        x = self.cross_attn(x, y, y, mask) + x
        x = self.layer_norms[1](x)
        x = self.mlp(x) + x
        x = self.layer_norms[2](x)
        return x


class ViT(nn.Module):
    def __init__(self, num_heads, embed_dim, num_blocks, out_dim):
        super().__init__()

        self.attn_blocks = nn.Sequential(
            *[MultiHeadAttention(num_heads, embed_dim) for _ in range(num_blocks)]
        )
        self.head = nn.Sequential(
            nn.Linear(embed_dim, 256), nn.GELU(), nn.Linear(256, out_dim)
        )

    def forward(self, x):
        return self.head(self.attn_blocks(x))
