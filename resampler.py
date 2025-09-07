
import torch
import torch.nn as nn

class Resampler(nn.Module):
    """
    Minimal cross-attention resampler.
    Turns a variable-length sequence of vision tokens [B, T, C_kv]
    into a fixed-length sequence of queries [B, Q, C], where Q = num_queries.
    """
    def __init__(self, num_queries=64, embed_dim=4096, num_heads=8, kv_dim=768, adaptive=True):
        super().__init__()
        self.num_queries = int(num_queries)
        self.k_proj = nn.Linear(kv_dim, embed_dim)
        self.v_proj = nn.Linear(kv_dim, embed_dim)
        self.query = nn.Parameter(torch.randn(self.num_queries, embed_dim) / (embed_dim ** 0.5))
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.ln = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )

    def forward(self, image_embeds: torch.Tensor, tgt_sizes=None) -> torch.Tensor:
        """
        image_embeds: [B, T, C_kv] or [B, C_kv, T]
        returns: [B, Q, C]
        """
        assert image_embeds.ndim == 3, f"expected [B, T, C] or [B, C, T], got {tuple(image_embeds.shape)}"
        B = image_embeds.shape[0]
        kv_dim = self.k_proj.in_features

        # Ensure [B, T, C_kv]
        if image_embeds.shape[-1] != kv_dim and image_embeds.shape[1] == kv_dim:
            image_embeds = image_embeds.transpose(1, 2)  # [B, C, T] -> [B, T, C]

        k = self.k_proj(image_embeds)  # [B, T, C]
        v = self.v_proj(image_embeds)  # [B, T, C]

        # Broadcast learnable queries to batch
        q = self.query.unsqueeze(0).expand(B, -1, -1)  # [B, Q, C]

        # Cross-attend: queries attend to all vision tokens
        out, _ = self.attn(q, k, v, need_weights=False)  # [B, Q, C]

        # Lightweight post layers
        h = self.ln(out)
        h = h + self.mlp(h)
        return h
