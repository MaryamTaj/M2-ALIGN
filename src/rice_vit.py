"""RICE-ViT, the vision tower of LLaVA-OneVision-1.5, ported from its Hugging Face remote code.

Why a port: the remote code (modeling_llavaonevision1_5.py, written for
transformers 4.53) no longer imports under transformers 5, and transformers
5 would not rename its weights on load. The language model is a plain
Qwen3, so backbones.py loads it with transformers' own Qwen3ForCausalLM.
Only the vision tower lives here.

Module and parameter names match the checkpoint's "visual.*" weights, so
load_state_dict works with strict=True. This keeps only the inference path
of the remote code's SDPA attention: no flash-attention or window variants.

How it reads an image: the Qwen2-VL image processor cuts the image into
14x14 patches, already ordered so that every 2x2 block of neighbours sits
together. Each image gets a learned class token in front. The patches pass
through 24 transformer blocks with 2D rotary positions. Then the class
tokens are dropped, and the merger turns each 2x2 block into one token for
the language model.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

PATCH_SIZE = 14
MERGE_SIZE = 2
LAYER_NORM_EPS = 1e-5
ROPE_THETA = 10000.0


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate x ([seq, heads, head_dim]) by its positions, in fp32 as the original does."""
    dtype = x.dtype
    x, cos, sin = x.float(), cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    return (x * cos + rotate_half(x) * sin).to(dtype)


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, same_image: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """x holds every image's tokens end to end. same_image lets a token attend only within its own image."""
        seq = x.size(0)
        q, k, v = self.qkv(x).reshape(seq, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        # [seq, heads, head_dim] -> [1, heads, seq, head_dim] for SDPA.
        q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=same_image)
        return self.proj(out.squeeze(0).transpose(0, 1).reshape(seq, -1))


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=LAYER_NORM_EPS)
        self.norm2 = nn.LayerNorm(dim, eps=LAYER_NORM_EPS)
        self.attn = Attention(dim, num_heads)
        self.mlp = Mlp(dim, mlp_dim)

    def forward(self, x, same_image, cos, sin):
        x = x + self.attn(self.norm1(x), same_image, cos, sin)
        return x + self.mlp(self.norm2(x))


class PatchMerger(nn.Module):
    """Join each 2x2 block of patches into one token of the language model's width."""

    def __init__(self, dim: int, out_dim: int) -> None:
        super().__init__()
        self.merged_dim = dim * MERGE_SIZE**2
        self.ln_q = nn.LayerNorm(dim, eps=LAYER_NORM_EPS)
        self.mlp = nn.Sequential(nn.Linear(self.merged_dim, self.merged_dim), nn.GELU(), nn.Linear(self.merged_dim, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.ln_q(x).view(-1, self.merged_dim))


class PatchEmbed(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.proj = nn.Conv2d(3, dim, kernel_size=PATCH_SIZE, stride=PATCH_SIZE, bias=False)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        patches = pixel_values.view(-1, 3, PATCH_SIZE, PATCH_SIZE).to(self.proj.weight.dtype)
        return self.proj(patches).view(-1, self.dim)


class RiceViT(nn.Module):
    """Built from the checkpoint's vision_config: hidden_size, num_heads, intermediate_size, depth, text_hidden_size."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        dim, heads = config["hidden_size"], config["num_heads"]
        head_dim = dim // heads
        self.patch_embed = PatchEmbed(dim)
        self.class_embedding = nn.Parameter(torch.zeros(dim))
        self.class_pos_emb = nn.Parameter(torch.zeros(1, head_dim // 2))
        self.pre_layernorm = nn.LayerNorm(dim, eps=LAYER_NORM_EPS)
        self.blocks = nn.ModuleList(Block(dim, heads, config["intermediate_size"]) for _ in range(config["depth"]))
        self.merger = PatchMerger(dim, config["text_hidden_size"])
        # Each of the two position axes (row, column) uses a quarter of head_dim.
        rotary_dim = head_dim // 2
        inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def patch_angles(self, grid_thw: torch.Tensor) -> torch.Tensor:
        """The rotary angle of every patch, from its (row, column), in the processor's 2x2-block order."""
        positions = []
        for t, h, w in grid_thw.tolist():
            rows = torch.arange(h).unsqueeze(1).expand(-1, w)
            cols = torch.arange(w).unsqueeze(0).expand(h, -1)
            row_col = torch.stack([self._block_order(rows), self._block_order(cols)], dim=-1)
            positions.append(row_col.repeat(t, 1))
        positions = torch.cat(positions).to(self.inv_freq.device)
        angles_by_index = torch.outer(torch.arange(int(grid_thw[:, 1:].max()), device=self.inv_freq.device), self.inv_freq)
        return angles_by_index[positions].flatten(1)

    @staticmethod
    def _block_order(grid: torch.Tensor) -> torch.Tensor:
        """Flatten an [h, w] grid so each 2x2 block's four entries come one after another."""
        h, w = grid.shape
        blocks = grid.reshape(h // MERGE_SIZE, MERGE_SIZE, w // MERGE_SIZE, MERGE_SIZE)
        return blocks.permute(0, 2, 1, 3).flatten()

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """Return the image tokens of all images end to end: [total tokens, text_hidden_size]."""
        patches = self.patch_embed(pixel_values)
        angles = self.patch_angles(grid_thw)
        n_patches = (grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).tolist()

        # Put a class token in front of each image's patches.
        x_parts, angle_parts = [], []
        for image_patches, image_angles in zip(patches.split(n_patches), angles.split(n_patches)):
            x_parts += [self.class_embedding.to(patches.dtype).unsqueeze(0), image_patches]
            angle_parts += [self.class_pos_emb.to(angles.dtype), image_angles]
        x = self.pre_layernorm(torch.cat(x_parts))
        angles = torch.cat(angle_parts)
        emb = torch.cat([angles, angles], dim=-1)
        cos, sin = emb.cos(), emb.sin()

        lengths = torch.tensor([n + 1 for n in n_patches], device=x.device)
        image_of_token = torch.repeat_interleave(torch.arange(len(n_patches), device=x.device), lengths)
        same_image = image_of_token[:, None] == image_of_token[None, :]
        for block in self.blocks:
            x = block(x, same_image, cos, sin)

        # Drop the class tokens, then merge.
        is_patch = torch.ones(len(x), dtype=torch.bool, device=x.device)
        is_patch[torch.cumsum(lengths, 0) - lengths] = False
        return self.merger(x[is_patch])
