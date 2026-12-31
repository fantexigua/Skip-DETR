# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""DINOv2-compatible Vision Transformer used as a single-scale backbone.

The layout mirrors the official DINOv2 checkpoints so that a file such as
``dinov2_vitb14_pretrain.pth`` loads without key remapping.  Only the patch
tokens are returned; the class token is kept in the module (so the checkpoint
loads strictly) but dropped in ``forward``.
"""
import math
from functools import partial

import torch
from torch import Tensor, nn
from torch.nn import functional as F

__all__ = ["VisionTransformer", "VIT_CONFIGS"]

LayerNorm = partial(nn.LayerNorm, eps=1e-6)

VIT_CONFIGS = {
    "vit_s_14": {"embed_dim": 384, "depth": 12, "num_heads": 6, "patch_size": 14},
    "vit_b_14": {"embed_dim": 768, "depth": 12, "num_heads": 12, "patch_size": 14},
    "vit_l_14": {"embed_dim": 1024, "depth": 24, "num_heads": 16, "patch_size": 14},
}


class PatchEmbed(nn.Module):
    def __init__(self, patch_size=14, in_chans=3, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: Tensor) -> Tensor:
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, dim // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0
        )
        x = x.transpose(1, 2).reshape(batch, tokens, dim)
        return self.proj_drop(self.proj(x))


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features, out_features=None, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gamma


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=True,
                 drop=0.0, attn_drop=0.0, init_values=1e-5):
        super().__init__()
        self.norm1 = LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                              attn_drop=attn_drop, proj_drop=drop)
        self.ls1 = LayerScale(dim, init_values=init_values)
        self.norm2 = LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop=drop)
        self.ls2 = LayerScale(dim, init_values=init_values)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class VisionTransformer(nn.Module):
    """ViT with DINOv2 parameter names; ``forward`` returns patch tokens."""

    def __init__(self, img_size=518, patch_size=14, in_chans=3, embed_dim=768,
                 depth=12, num_heads=12, mlp_ratio=4.0, qkv_bias=True,
                 drop_rate=0.0, attn_drop_rate=0.0, init_values=1e-5):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_patches = (img_size // patch_size) ** 2

        self.patch_embed = PatchEmbed(patch_size, in_chans, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias, drop_rate,
                  attn_drop_rate, init_values)
            for _ in range(depth)
        ])
        self.norm = LayerNorm(embed_dim)

    def interpolate_pos_encoding(self, x: Tensor, height: int, width: int) -> Tensor:
        num_patches = x.shape[1] - 1
        base_patches = self.pos_embed.shape[1] - 1
        if num_patches == base_patches and width == self.img_size and height == self.img_size:
            return self.pos_embed

        dtype = x.dtype
        pos_embed = self.pos_embed.float()
        class_pos_embed = pos_embed[:, 0].unsqueeze(0)
        patch_pos_embed = pos_embed[:, 1:]
        dim = x.shape[-1]

        grid_w, grid_h = width // self.patch_size, height // self.patch_size
        base = int(math.sqrt(base_patches))
        patch_pos_embed = patch_pos_embed.reshape(1, base, base, dim).permute(0, 3, 1, 2)
        patch_pos_embed = F.interpolate(
            patch_pos_embed, size=(grid_h, grid_w), mode="bicubic", align_corners=False
        )
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).reshape(1, grid_h * grid_w, dim)
        return torch.cat((class_pos_embed, patch_pos_embed), dim=1).to(dtype)

    def forward_features(self, x: Tensor) -> Tensor:
        batch, _, height, width = x.shape
        tokens = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(batch, -1, -1)
        x = torch.cat((cls_tokens, tokens), dim=1)
        x = x + self.interpolate_pos_encoding(x, height, width)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, x: Tensor) -> Tensor:
        # Drop the class token: only the spatial patch tokens are used by DETR.
        return self.forward_features(x)[:, 1:]
