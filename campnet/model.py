"""CaMPNet: multimodal transformer with early cross-attention fusion.

Architecture as described in Yang et al. (2026):
  1. 12-lead waveform (12 x 5000) -> 100 non-overlapping patches of 50 samples,
     each mapped to a d-dim token by a small 1D CNN.
  2. Nine structured features (+ validity masks) -> FFN -> structured token;
     age/sex -> separate FFN -> metadata token.
  3. Early cross-attention fusion: structured token = query, patch tokens =
     keys/values; LayerNorm + FFN residual (paper Eq. 1-3) -> fusion token.
  4. Sequence [CLS, fusion, patch_1..patch_100, meta] + positional encodings.
  5. 6-layer transformer encoder, 8 heads, global self-attention; linear head
     on the CLS token -> 13 multilabel logits.
Flags use_struct / use_meta implement the paper's ablations.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def ffn(d_in: int, d: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))


class PatchTokenizer(nn.Module):
    """1D CNN applied to each 50-sample, 12-lead patch."""

    def __init__(self, n_leads: int, patch_len: int, d: int):
        super().__init__()
        self.patch_len = patch_len
        self.cnn = nn.Sequential(
            nn.Conv1d(n_leads, 64, 7, padding=3), nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 128, 5, padding=2, stride=2), nn.BatchNorm1d(128), nn.GELU(),
            nn.Conv1d(128, 128, 3, padding=1), nn.BatchNorm1d(128), nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Linear(128, d)

    def forward(self, x):                       # x: (B, 12, 5000)
        B, C, L = x.shape
        P = L // self.patch_len
        p = x[:, :, :P * self.patch_len].reshape(B, C, P, self.patch_len)
        p = p.permute(0, 2, 1, 3).reshape(B * P, C, self.patch_len)
        tok = self.cnn(p).squeeze(-1)           # (B*P, 128)
        return self.proj(tok).reshape(B, P, -1)  # (B, P, d)


class CrossAttentionFusion(nn.Module):
    """Eq. 1-3: H = LN(q + MHA(q, K, V)); F = LN(H + FFN(H))."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))

    def forward(self, q, kv):                   # q: (B,1,d) kv: (B,P,d)
        a, w = self.attn(q, kv, kv, need_weights=True)
        h = self.ln1(q + a)
        return self.ln2(h + self.ff(h)), w      # w: (B,1,P)


class EncoderBlock(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, need_weights: bool = False):
        h = self.ln1(x)
        a, w = self.attn(h, h, h, need_weights=need_weights)
        x = x + self.drop(a)
        x = x + self.drop(self.ff(self.ln2(x)))
        return x, w


class CaMPNet(nn.Module):
    def __init__(self, n_classes: int = 13, n_leads: int = 12, signal_len: int = 5000,
                 patch_len: int = 50, n_features: int = 9, d_model: int = 768,
                 n_layers: int = 6, n_heads: int = 8, dropout: float = 0.1,
                 use_struct: bool = True, use_meta: bool = True):
        super().__init__()
        self.use_struct, self.use_meta = use_struct, use_meta
        self.n_patches = signal_len // patch_len
        self.tokenizer = PatchTokenizer(n_leads, patch_len, d_model)
        self.struct_enc = ffn(2 * n_features, d_model, dropout)    # values + validity mask
        self.meta_enc = ffn(2, d_model, dropout)                   # age, sex
        self.fusion = CrossAttentionFusion(d_model, n_heads, dropout)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        # fixed positions per token type: 0=CLS, 1=fusion, 2..P+1=patches, P+2=meta
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches + 3, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList(EncoderBlock(d_model, n_heads, dropout) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x, feats=None, mask=None, demo=None, return_attn: bool = False):
        B = x.shape[0]
        P = self.n_patches
        patches = self.tokenizer(x) + self.pos[:, 2:P + 2]
        tokens = [self.cls.expand(B, -1, -1) + self.pos[:, :1]]
        fusion_w = None
        if self.use_struct:
            s = self.struct_enc(torch.cat([feats, mask], dim=-1)).unsqueeze(1)
            fused, fusion_w = self.fusion(s, patches)
            tokens.append(fused + self.pos[:, 1:2])
        tokens.append(patches)
        if self.use_meta:
            tokens.append(self.meta_enc(demo).unsqueeze(1) + self.pos[:, P + 2:P + 3])
        h = torch.cat(tokens, dim=1)

        last_w = None
        for i, blk in enumerate(self.blocks):
            h, w = blk(h, need_weights=return_attn and i == len(self.blocks) - 1)
            if w is not None:
                last_w = w
        logits = self.head(self.norm(h[:, 0]))
        if not return_attn:
            return logits
        off = 2 if self.use_struct else 1
        cls_to_patch = last_w[:, 0, off:off + P]                  # (B, P)
        return logits, {"cls_to_patch": cls_to_patch,
                        "fusion_to_patch": None if fusion_w is None else fusion_w[:, 0]}
