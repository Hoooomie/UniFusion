import sys
from pathlib import Path

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F

from models.network_dinov3 import DinoV3_UNet, FeedForward, LayerNorm, Reconstruction, TransformerBlock


def load_dino_backbone(weights=None, *, backbone="vits16"):
    # Import the vendored backbone directly so optional detection and segmentation heads are not loaded.
    repo_dir = str(Path(__file__).resolve().parents[1] / "dinov3")
    sys.path.insert(0, repo_dir)
    try:
        from dinov3.hub.backbones import dinov3_vitb16, dinov3_vits16

        constructor = {"vits16": dinov3_vits16, "vitb16": dinov3_vitb16}[backbone]
        extractor = constructor(pretrained=False)
    finally:
        sys.path.remove(repo_dir)
    if weights is not None:
        weights = Path(weights).expanduser()
        extractor.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return extractor


class JointAttentionBlock(nn.Module):
    """Update both feature maps from a single attention over their spatial tokens."""

    def __init__(self, dim, num_heads, window_size):
        super().__init__()
        if num_heads < 1 or dim % num_heads:
            raise ValueError("embed_dim must be divisible by joint_num_heads.")
        if window_size < 0:
            raise ValueError("joint_window_size must be nonnegative (0 means global attention).")

        self.num_heads = num_heads
        self.window_size = window_size
        self.norm_a = nn.LayerNorm(dim)
        self.norm_b = nn.LayerNorm(dim)
        self.qkv_a = nn.Linear(dim, 3 * dim, bias=False)
        self.qkv_b = nn.Linear(dim, 3 * dim, bias=False)
        self.proj_a = nn.Linear(dim, dim, bias=False)
        self.proj_b = nn.Linear(dim, dim, bias=False)
        self.ffn_norm_a = LayerNorm(dim, "WithBias")
        self.ffn_norm_b = LayerNorm(dim, "WithBias")
        self.ffn_a = FeedForward(dim, ffn_expansion_factor=2, bias=False)
        self.ffn_b = FeedForward(dim, ffn_expansion_factor=2, bias=False)

    def forward(self, a, b):
        batch, _, height, width = a.shape
        window_h = min(height, self.window_size) if self.window_size else height
        window_w = min(width, self.window_size) if self.window_size else width
        pad_h = -height % window_h
        pad_w = -width % window_w
        rows = (height + pad_h) // window_h
        cols = (width + pad_w) // window_w
        padding = (0, pad_w, 0, pad_h)

        def partition(features):
            return rearrange(
                features, "b c (r h) (s w) -> (b r s) (h w) c", h=window_h, w=window_w
            )

        tokens_a = partition(F.pad(a, padding))
        tokens_b = partition(F.pad(b, padding))
        qkv_a = self.qkv_a(self.norm_a(tokens_a))
        qkv_b = self.qkv_b(self.norm_b(tokens_b))
        q, k, v = rearrange(
            torch.cat((qkv_a, qkv_b), dim=1),
            "b n (qkv heads d) -> qkv b heads n d",
            qkv=3,
            heads=self.num_heads,
        ).unbind(0)

        mask = None
        if pad_h or pad_w:
            valid = a.new_ones((1, 1, height, width), dtype=torch.bool)
            valid = partition(F.pad(valid, padding, value=False)).squeeze(-1)
            mask = torch.cat((valid, valid), dim=-1).repeat(batch, 1)[:, None, None, :]

        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        attended = rearrange(attended, "b heads n d -> b n (heads d)")
        attended_a, attended_b = attended.chunk(2, dim=1)

        def unpartition(tokens):
            features = rearrange(
                tokens,
                "(b r s) (h w) c -> b c (r h) (s w)",
                r=rows,
                s=cols,
                h=window_h,
                w=window_w,
            )
            return features[:, :, :height, :width]

        a = a + unpartition(self.proj_a(attended_a))
        b = b + unpartition(self.proj_b(attended_b))
        return a + self.ffn_a(self.ffn_norm_a(a)), b + self.ffn_b(self.ffn_norm_b(b))


class DinoJointFusion(nn.Module):
    """UniFusion with MM-DiT-style joint attention in the fusion stages."""

    def __init__(
        self, extractor, in_chans, embed_dim, img_range, joint_depth, joint_num_heads, joint_window_size,
        rec_depth=2,
    ):
        super().__init__()
        if embed_dim < 8 or embed_dim % 8:
            raise ValueError("embed_dim must be a positive multiple of 8 for reconstruction.")
        if joint_depth < 1:
            raise ValueError("joint_depth must be positive.")
        self.img_range = img_range
        self.extractor = extractor.requires_grad_(False).eval()
        self.extract_a = DinoV3_UNet(self.extractor, embed_dim)
        self.extract_b = DinoV3_UNet(self.extractor, embed_dim)
        self.rec_a = Reconstruction(embed_dim, depth=rec_depth)
        self.rec_b = Reconstruction(embed_dim, depth=rec_depth)
        self.fusion = nn.ModuleList(
            JointAttentionBlock(embed_dim, joint_num_heads, joint_window_size) for _ in range(joint_depth)
        )
        self.conv_last1 = nn.Conv2d(2 * embed_dim, embed_dim, 3, padding=1)
        self.former_last = TransformerBlock(
            embed_dim, num_heads=8, ffn_expansion_factor=2, bias=False, LayerNorm_type="WithBias"
        )
        self.conv_last2 = nn.Conv2d(embed_dim, embed_dim // 2, 3, padding=1)
        self.conv_last3 = nn.Conv2d(embed_dim // 2, in_chans, 3, padding=1)
        mean = (0.4488, 0.4371, 0.4040) if in_chans == 3 else (0.0,)
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1), persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.extractor.eval()
        return self

    def representation_modules(self):
        return self.extract_a, self.extract_b, self.rec_a, self.rec_b

    def encode(self, a, b):
        if a.shape[0] != b.shape[0] or a.shape[-2:] != b.shape[-2:]:
            raise ValueError("The two source images must have matching batch and spatial dimensions.")
        height, width = a.shape[-2:]
        patch_size = self.extractor.patch_size
        pad_h, pad_w = -height % patch_size, -width % patch_size
        mode = "reflect" if pad_h < height and pad_w < width else "replicate"

        def prepare(image):
            if image.shape[1] == 1:
                image = image.expand(-1, 3, -1, -1)
            image = F.pad(image, (0, pad_w, 0, pad_h), mode=mode)
            return (image - self.mean.to(image.dtype)) * self.img_range

        return self.extract_a(prepare(a)), self.extract_b(prepare(b))

    def fuse(self, a, b):
        for block in self.fusion:
            a, b = block(a, b)

        fused = self.conv_last1(torch.cat((a, b), dim=1))
        fused = self.conv_last3(self.conv_last2(self.former_last(fused)))
        return fused / self.img_range + self.mean.to(fused.dtype)

    def forward(self, a, b, *, stage="full"):
        if stage == "fusion":
            return self.fuse(a, b)
        h, w = a.shape[-2:]
        x, y = self.encode(a, b)
        rec = (self.rec_a(x)[:, :, :h, :w], self.rec_b(y)[:, :, :h, :w])
        if stage == "reconstruction":
            return rec
        return (self.fuse(x, y)[:, :, :h, :w], *rec)
