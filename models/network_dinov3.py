# -----------------------------------------------------------------------------------
# SwinIR: Image Restoration Using Swin Transformer, https://arxiv.org/abs/2108.10257
# Originally Written by Ze Liu, Modified by Jingyun Liang.
# -----------------------------------------------------------------------------------

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import trunc_normal_
from einops import rearrange
from torch.utils.checkpoint import checkpoint
import numbers

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

##########################################################################
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias

class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)
    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)

class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim*ffn_expansion_factor)

        self.project_in = nn.Conv2d(
            dim, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3,
                                stride=1, padding=1, groups=hidden_features*2, bias=bias)

        self.project_out = nn.Conv2d(
            hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x

class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                        head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out

class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(CrossAttention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        self.kv = nn.Conv2d(dim, dim*2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim*2, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x, y, *, value_delta=None, head_gain=None):
        b, c, h, w = x.shape
        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(y))
        k, v = kv.chunk(2, dim=1)

        # Inject after both pre-norm and the KV depthwise convolution. Scale
        # the semantic residual by the ORIGINAL donor RMS, independent of C.
        if value_delta is not None:
            rms = v.detach().float().square().mean((-2, -1), keepdim=True).sqrt()
            delta = F.interpolate(value_delta, (h, w), mode="bilinear", align_corners=False)
            delta = (rms * delta.float().tanh()).to(v.dtype)
        if head_gain is not None:
            adjusted = v.unflatten(1, (self.num_heads, -1)) * head_gain[:, :, None]
            v = adjusted.flatten(1, 2).to(v.dtype)
        if value_delta is not None:
            v = v + delta

        q = rearrange(q, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                        head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out

class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

class CrossTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(CrossTransformerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.norm1_ = LayerNorm(dim, LayerNorm_type)
        self.attn = CrossAttention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x, y, *, value_delta=None, head_gain=None):
        x = x + self.attn(self.norm1(x), self.norm1_(y), value_delta=value_delta, head_gain=head_gain)
        x = x + self.ffn(self.norm2(x))
        return x

class Conv_BN_ReLU(nn.Module):
    def __init__(self, dim):
        super(Conv_BN_ReLU, self).__init__()
        self.conv = nn.Conv2d(dim, dim, kernel_size=1,padding=0,stride=1)
        self.bn = nn.BatchNorm2d(dim)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, feature):
        feature = self.conv(feature)
        feature = self.bn(feature)
        feature = self.relu(feature)
        return feature


class ConvBlock(nn.Module):
    """A basic convolutional block with Conv -> BN -> ReLU."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))

class UpConv(nn.Module):
    """An upsampling module with Upsample -> ConvBlock."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = ConvBlock(in_channels, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.up(x))

class DinoV3_UNet(nn.Module):
    """
    A U-Net-like decoder architecture using a DINOv3 Vision Transformer as the encoder.
    """
    def __init__(self, backbone, dim):
        super().__init__()

        # --- Encoder ---
        self.backbone = backbone
        self.backbone_embed_dim = self.backbone.embed_dim
        self.skip_connection_layers = [2,5,8,11]

        print(f"Extracting features from layers: {self.skip_connection_layers}")

        # --- Decoder ---
        embed_dim = self.backbone_embed_dim
        self.upconv1 = UpConv(embed_dim, embed_dim // 2)
        self.upconv2 = UpConv(embed_dim, embed_dim // 2)
        self.upconv3 = UpConv(embed_dim, embed_dim // 2)

        self.upconv4 = UpConv(embed_dim // 2, embed_dim // 4)
        self.upconv5 = UpConv(embed_dim // 2, embed_dim // 4)

        self.upconv6 = UpConv(embed_dim // 4, embed_dim // 8)
        self.upconv7 = UpConv(embed_dim // 8, embed_dim // 16)

        # Skip connection from input
        self.input_skip_conv = ConvBlock(3, embed_dim // 16, kernel_size=3, stride=1, padding=1)
        self.final_conv = nn.Conv2d(embed_dim // 16 * 2, dim, kernel_size=1, stride=1, padding=0)

    @torch.no_grad()
    def remove_input_skip(self):
        if self.input_skip_conv is None:
            return
        conv = self.final_conv
        channels = conv.in_channels - self.input_skip_conv.conv.out_channels
        projection = nn.Conv2d(channels, conv.out_channels, kernel_size=1,
                               device=conv.weight.device, dtype=conv.weight.dtype)
        projection.weight.copy_(conv.weight[:, :channels])
        projection.bias.copy_(conv.bias)
        self.final_conv = projection
        self.input_skip_conv = None

    def forward(self, x: torch.Tensor, *, mix_logit=None) -> torch.Tensor:
        img_h, img_w = x.shape[-2:]
        
        # --- Encoder Forward Pass ---
        # Get intermediate features from the backbone
        intermediate_outputs = self.backbone.get_intermediate_layers(
            x, 
            n=self.skip_connection_layers, 
            reshape=False, # Keep as (B, N, C) for the head
            return_class_token=False,
        )

        # Reshape features to [B, C, H, W]
        reshaped_features = []
        patch_h, patch_w = img_h // self.backbone.patch_size, img_w // self.backbone.patch_size
        for feat in intermediate_outputs:
            reshaped_features.append(feat.permute(0, 2, 1).reshape(x.shape[0], -1, patch_h, patch_w))
    
        f2, f5, f8, f11 = reshaped_features

        # --- Decoder ---
        # First level fusion
        deep = f8 + f11
        if mix_logit is not None:
            shift = (mix_logit / 2).tanh()
            deep = (deep.float() + shift * (f8.float() - f11.float())).to(deep.dtype)
        f8_11 = self.upconv1(deep)
        f5_up = self.upconv2(f5)
        f2_up = self.upconv3(f2)

        # Second level fusion
        f5_8_11 = self.upconv4(f8_11 + f5_up)
        f2_up = self.upconv5(f2_up)

        # Third level fusion
        f2_5_8_11 = self.upconv6(f5_8_11 + f2_up)

        # Final upsampling
        out = self.upconv7(f2_5_8_11)
        
        if self.input_skip_conv is not None:
            out = torch.cat([out, self.input_skip_conv(x)], dim=1)
        
        # Final prediction
        out = self.final_conv(out)
        # out = F.interpolate(out, size=(img_h, img_w), mode='bilinear', align_corners=False)

        return out

class DetailAdapter(nn.Module):
    """Keep the input half of a ViT-S adapter, including its projection bias."""

    def __init__(self, adapter):
        super().__init__()
        self.input_skip_conv = adapter.input_skip_conv
        n = self.input_skip_conv.conv.out_channels
        source = adapter.final_conv
        self.final_conv = nn.Conv2d(n, source.out_channels, 1, device=source.weight.device,
                                    dtype=source.weight.dtype)
        with torch.no_grad():
            self.final_conv.weight.copy_(source.weight[:, -n:])
            self.final_conv.bias.copy_(source.bias)

    def forward(self, x):
        return self.final_conv(self.input_skip_conv(x))


class SpatialGate(nn.Module):
    """Local gain and optional first-round, donor-specific value conditioning."""

    def __init__(self, semantic, *, semantic_route="gate", conflict_route="gate"):
        super().__init__()
        self.local = nn.ModuleList(nn.Conv2d(64, 16, 1) for _ in range(2))
        self.head = nn.Sequential(nn.Conv2d(67, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.semantic = nn.ModuleList(nn.Conv2d(384, 16, 1) for _ in range(2)) if semantic else None
        self.gate_semantic = semantic_route in ("gate", "both")
        self.gate_conflict = conflict_route in ("gate", "both")
        self.value_semantic = self.value_conflict = None
        if semantic_route in ("value", "both"):
            self.value_semantic = nn.ModuleList(nn.Conv2d(16, 64, 1, bias=False) for _ in range(2))
            for proj in self.value_semantic:
                nn.init.zeros_(proj.weight)
        if conflict_route in ("value", "both"):
            self.value_conflict = nn.Conv2d(3, 8, 1, bias=False)
            nn.init.zeros_(self.value_conflict.weight)

    def forward(self, details, tokens, conflict=None, *, return_values=False):
        local = [proj(F.avg_pool2d(x, 8)) for proj, x in zip(self.local, details)]
        b, _, h, w = local[0].shape
        context = local[0].new_zeros(b, 32, h, w)
        deltas = (None, None)
        if self.semantic is not None:
            projected = [proj(t) for proj, t in zip(self.semantic, tokens)]
            if self.gate_semantic:
                context = torch.cat([F.interpolate(t, (h, w), mode="bilinear", align_corners=False)
                                     for t in projected], dim=1)
            if self.value_semantic is not None:
                deltas = tuple(proj(t) for proj, t in zip(self.value_semantic, projected))
        if conflict is None:
            conflict = local[0].new_zeros(b, 3, h, w)
        else:
            # The source map covers real pixels only. Do not invent conflicts
            # in the right/bottom cells introduced by the ViT reflection pad.
            dh, dw = h - conflict.size(-2), w - conflict.size(-1)
            if dh not in (0, 1) or dw not in (0, 1):
                raise ValueError("Expected a stride-8 conflict map on the unpadded inputs")
            conflict = F.pad(conflict.to(local[0].dtype), (0, dw, 0, dh))
        gain = None
        if self.value_conflict is not None:
            raw = self.value_conflict(conflict)
            if hasattr(self, "r3_gain"):
                h = F.interpolate(0.5 * raw.float().tanh(), details[0].shape[-2:],
                                  mode="bilinear", align_corners=False)
                gain = (1+h, 1-h if self.r3_gain == "opposed" else 1+h)
            else:
                gamma = F.interpolate(raw, details[0].shape[-2:], mode="bilinear", align_corners=False)
                gain = 1.0 + 0.5 * gamma.float().tanh()
        inputs = torch.cat([*local, context, conflict if self.gate_conflict else torch.zeros_like(conflict)], dim=1)
        def upsample(t):
            return F.interpolate(t.float(), details[0].shape[-2:], mode="bilinear", align_corners=False)

        if return_values and hasattr(self, "reference"):
            hidden = self.head[1](self.head[0](inputs))
            return upsample(self.head[2](hidden)).sigmoid(), deltas, gain, upsample(self.reference(hidden))
        gate = upsample(self.head(inputs)).sigmoid()
        return (gate, deltas, gain) if return_values else gate


class Reconstruction(nn.Module):
    def __init__(self, embed_dim, depth=2):
        super(Reconstruction, self).__init__()
        if depth not in (2, 4):
            raise ValueError("Reconstruction depth must be 2 or 4.")
        self.checkpoint_activations = False
        self.restormer1 = TransformerBlock(dim=embed_dim, num_heads=8, ffn_expansion_factor=2, bias=False, LayerNorm_type='WithBias')
        self.restormer2 = TransformerBlock(dim=embed_dim, num_heads=8, ffn_expansion_factor=2, bias=False, LayerNorm_type='WithBias')
        self.conv = nn.Conv2d(embed_dim, 3, 1, 1, 0)
        # Preserve the initialization of surrounding layers in the depth ablation.
        with torch.random.fork_rng(devices=[]):
            self.extra_blocks = nn.ModuleList(
                TransformerBlock(embed_dim, 8, 2, False, 'WithBias') for _ in range(depth - 2)
            )

    def forward(self, x):
        if self.checkpoint_activations and self.training:
            return checkpoint(self.decode, x, use_reentrant=False)
        return self.decode(x)

    def decode(self, x):
        out = self.restormer1(x)
        out = self.restormer2(out)
        for block in self.extra_blocks:
            out = block(out)
        out = self.conv(out)
        return out

class DinoFusion(nn.Module):
    def __init__(self, img_size=64, patch_size=1, in_chans=1,
                 embed_dim=96, Ex_depths=[4], Fusion_depths=[2, 2], Re_depths=[4], 
                 Ex_num_heads=[6], Fusion_num_heads=[6, 6], Re_num_heads=[6],
                 window_size=7, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True,
                 use_checkpoint=False, upscale=2, img_range=1., upsampler='', extractor=None, resi_connection='1conv',
                 rec_depth=2, **kwargs):
        super(DinoFusion, self).__init__()
        num_out_ch = in_chans
        num_feat = 64
        self.img_range = img_range
        embed_dim_temp = int(embed_dim / 2)
        self.window_size = 16
        print('in_chans: ', in_chans)
        if in_chans == 3 or in_chans == 6:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            rgbrgb_mean = (0.4488, 0.4371, 0.4040, 0.4488, 0.4371, 0.4040)
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
            self.mean_in = torch.Tensor(rgbrgb_mean).view(1, 6, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)

        ################################### 1, shallow feature extraction ###################################
        self.extractor = extractor
        self.dino_proessor_A = DinoV3_UNet(extractor, embed_dim)
        self.dino_proessor_B = DinoV3_UNet(extractor, embed_dim)
        # self.head_A = Dino_head(dim=384)
        # self.head_B = Dino_head(dim=384)
        ################################### 2, deep feature extraction ######################################
        # self.conv_A = nn.Conv2d(384, embed_dim, 1,1,0)
        # self.conv_B = nn.Conv2d(384, embed_dim, 1,1,0)
        self.crossformer_A0 = CrossTransformerBlock(dim=embed_dim, num_heads=8, ffn_expansion_factor=2, bias=False, LayerNorm_type='WithBias')
        self.crossformer_A1 = CrossTransformerBlock(dim=embed_dim, num_heads=8, ffn_expansion_factor=2, bias=False, LayerNorm_type='WithBias')
        self.crossformer_A2 = CrossTransformerBlock(dim=embed_dim, num_heads=8, ffn_expansion_factor=2, bias=False, LayerNorm_type='WithBias')
        self.crossformer_A3 = CrossTransformerBlock(dim=embed_dim, num_heads=8, ffn_expansion_factor=2, bias=False, LayerNorm_type='WithBias')
        self.crossformer_B0 = CrossTransformerBlock(dim=embed_dim, num_heads=8, ffn_expansion_factor=2, bias=False, LayerNorm_type='WithBias')
        self.crossformer_B1 = CrossTransformerBlock(dim=embed_dim, num_heads=8, ffn_expansion_factor=2, bias=False, LayerNorm_type='WithBias')
        self.crossformer_B2 = CrossTransformerBlock(dim=embed_dim, num_heads=8, ffn_expansion_factor=2, bias=False, LayerNorm_type='WithBias')
        self.crossformer_B3 = CrossTransformerBlock(dim=embed_dim, num_heads=8, ffn_expansion_factor=2, bias=False, LayerNorm_type='WithBias')

        self.recA = Reconstruction(embed_dim, depth=rec_depth)
        self.recB = Reconstruction(embed_dim, depth=rec_depth)

        ################################ 3, high quality image reconstruction ################################
        self.conv_last1 = nn.Conv2d(embed_dim*2, embed_dim, 3, 1, 1)
        self.former_last = TransformerBlock(dim=embed_dim, num_heads=8, ffn_expansion_factor=2, bias=False, LayerNorm_type='WithBias')
        self.conv_last2 = nn.Conv2d(embed_dim, int(embed_dim//2), 3, 1, 1)
        self.conv_last3 = nn.Conv2d(int(embed_dim/2), num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)
        self.lock_backbone()
        self.register_parameter("layer_mix_logits", None)

    def keep_input_only(self):
        self.dino_proessor_A = DetailAdapter(self.dino_proessor_A)
        self.dino_proessor_B = DetailAdapter(self.dino_proessor_B)
        self.extractor = None

    def start_gate_tuning(self, backbone, *, gated=True, conflict_fn=None,
                          semantic_route="gate", conflict_route="gate"):
        self.tuning = True
        for module in self.representation_modules():
            module.requires_grad_(False).eval()
        if backbone is not None:
            self.extractor = backbone.requires_grad_(False).eval()
        if gated:
            self.gate = SpatialGate(backbone is not None, semantic_route=semantic_route,
                                    conflict_route=conflict_route)
            self.conflict_fn = conflict_fn

    def train(self, mode=True):
        super().train(mode)
        if self.extractor is not None:
            self.extractor.eval()
        if getattr(self, "tuning", False):
            for module in self.representation_modules():
                module.eval()
        return self

    def remove_input_skip(self):
        self.dino_proessor_A.remove_input_skip()
        self.dino_proessor_B.remove_input_skip()

    def enable_layer_mix(self):
        if self.layer_mix_logits is None:
            self.layer_mix_logits = nn.Parameter(self.conv_last1.weight.new_zeros(2))

    def layer_mix_ratios(self):
        if self.layer_mix_logits is None:
            return [[1.0, 1.0], [1.0, 1.0]]
        shift = (self.layer_mix_logits.detach() / 2).tanh()
        return torch.stack((1 + shift, 1 - shift), dim=1).tolist()

    def lock_backbone(self):
        for p in self.extractor.parameters():
            p.requires_grad = False

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def dino_ectractor(self, x):
        features = self.extractor.get_intermediate_layers(
            x, n = [2, 5, 8, 11]
        )
        return features
    
    def process(self, input):
        if input.shape[1] == 1:
            input = torch.concat([input,input,input], 1)
        return input
    def representation_modules(self):
        return self.dino_proessor_A, self.dino_proessor_B, self.recA, self.recB

    def prepare_pair(self, A, B):
        A = self.process(A)
        B = self.process(B)
        # print("Initializing the model")
        x = A
        y = B
        x = self.check_image_size(x)
        y = self.check_image_size(y)

        self.mean_A = self.mean.type_as(x)
        self.mean_B = self.mean.type_as(y)
        self.mean = (self.mean_A + self.mean_B) / 2

        x = (x - self.mean_A) * self.img_range
        y = (y - self.mean_B) * self.img_range

        return x, y

    def encode(self, A, B, *, train_layer_mix=False):
        x, y = self.prepare_pair(A, B)
        logits = self.layer_mix_logits
        if logits is None:
            return self.dino_proessor_A(x), self.dino_proessor_B(y)
        if not train_layer_mix:
            logits = logits.detach()
        return self.dino_proessor_A(x, mix_logit=logits[0]), self.dino_proessor_B(y, mix_logit=logits[1])

    def fuse(self, x, y, *, deltas=(None, None), head_gain=None):
        # Q comes from the receiver. K and V come from the other modality.
        a_gain, b_gain = head_gain if isinstance(head_gain, tuple) else (head_gain, head_gain)
        for index in range(getattr(self, "fusion_rounds", 4)):
            update_a = getattr(self, f"crossformer_A{index}")
            update_b = getattr(self, f"crossformer_B{index}")
            if index == 0:
                x = update_a(x, y, value_delta=deltas[1], head_gain=a_gain)
                y = update_b(y, x, value_delta=deltas[0], head_gain=b_gain)
            else:
                x = update_a(x, y)
                y = update_b(y, x)

        x = self.conv_last1(torch.concat([x,y],1))
        x = self.former_last(x)
        x = self.conv_last2(x)
        if hasattr(self, "fusion_activation"):
            x = self.fusion_activation(x)
        x = self.conv_last3(x)
        
        x = x / self.img_range + self.mean
        return x

    def predict(self, a, b, *, control="normal", return_gate=False, return_parts=False, scale=1.):
        correction = getattr(self, "contrast_fn", None)
        intervention = control
        if correction is not None and control in ("no_flip", "fixed_ir", "fixed_vis", "off"):
            control = "normal"
        if return_parts and correction is None:
            raise ValueError("Contrast diagnostics require a round-two model")
        h, w = a.shape[-2:]
        if not hasattr(self, "gate"):
            if control != "normal" or return_gate:
                raise ValueError("Gate diagnostics require a gated model")
            fused = self.fuse(*self.encode(a, b))[..., :h, :w]
            if return_parts:
                return correction(a, b, fused, None, None)
            return fused
        if control == "shuffle" and self.extractor is None:
            raise ValueError("Token shuffling requires a ViT")
        if control == "roll" and self.conflict_fn is None:
            raise ValueError("Conflict rolling requires a conflict map")
        if control == "no_semantic_value" and self.gate.value_semantic is None:
            raise ValueError("No semantic V injection in this model")
        if control == "no_conflict_value" and self.gate.value_conflict is None:
            raise ValueError("No conflict V modulation in this model")
        if control not in ("normal", "identity", "shuffle", "roll", "no_semantic_value", "no_conflict_value", "gate_mean", "gate_shuffle"):
            raise ValueError(f"Unsupported gate control: {control}")
        with torch.no_grad():
            # Compute after geometric augmentation but before mean subtraction or padding.
            conflict = self.conflict_fn(a, b) if self.conflict_fn is not None else None
            if control == "roll":
                ch, cw = conflict.shape[-2:]
                conflict = conflict.roll((ch // 2, cw // 2), dims=(-2, -1))
            sources = self.prepare_pair(a, b)
            details = (self.dino_proessor_A(sources[0]), self.dino_proessor_B(sources[1]))
            tokens = None
            if self.extractor is not None:
                token_inputs = sources
                if getattr(self, "r3_token_mode", "native") == "imagenet":
                    mean = a.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
                    std = a.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
                    token_inputs = [(self.check_image_size(self.process(z)) - mean) / std for z in (a, b)]
                tokens = [self.extractor.get_intermediate_layers(x, n=1, norm=True, reshape=True)[0]
                          for x in token_inputs]
                if hasattr(self, "ir_adapter"):
                    tokens[0] = self.ir_adapter(tokens[0].movedim(1, -1)).movedim(-1, 1)
                if control == "shuffle":
                    # Keep IR and VIS aligned with each other but break location correspondence.
                    rng = torch.Generator().manual_seed(0)
                    order = torch.randperm(tokens[0].flatten(2).size(-1), generator=rng).to(a.device)
                    tokens = [x.flatten(2).index_select(2, order).reshape_as(x) for x in tokens]
        g, deltas, gain, *reference = self.gate(details, tokens, conflict, return_values=True)
        if control == "gate_mean":
            g = g[..., :h, :w].mean((-2, -1), keepdim=True).expand_as(g)
        if control == "gate_shuffle":
            valid = g[..., :h, :w]
            order = torch.randperm(h*w, generator=torch.Generator().manual_seed(0)).to(g.device)
            shuffled = valid.flatten(2).index_select(2, order).reshape_as(valid)
            g = F.pad(shuffled, (0, g.size(-1)-w, 0, g.size(-2)-h), "reflect")
        if control == "identity":
            g = torch.full_like(g, 0.5)
        if control == "no_semantic_value":
            deltas = (None, None)
        if control == "no_conflict_value":
            gain = None
        x, y = details
        fused = self.fuse((2*g*x).to(x.dtype), (2*(1-g)*y).to(y.dtype),
                          deltas=deltas, head_gain=gain)[..., :h, :w]
        g = g[..., :h, :w]
        if correction is not None:
            logits = reference[0][..., :h, :w] if reference else None
            with torch.autocast(device_type=a.device.type, enabled=False):
                parts = correction(a, b, fused, g, logits, scale=scale, control=intervention)
            if return_parts:
                return parts
            fused = parts.fused
        return (fused, g) if return_gate else fused

    def forward(self, a, b, *, stage="full", scale=1.):
        if stage == "contrast":
            return self.predict(a, b, return_parts=True, scale=scale)
        if stage == "predict":
            return self.predict(a, b)
        if stage == "fusion":
            return self.fuse(a, b)
        if stage == "layer_mix_fusion":
            return self.fuse(*self.encode(a, b, train_layer_mix=True))
        h, w = a.shape[-2:]
        x, y = self.encode(a, b)
        rec = (self.recA(x)[:, :, :h, :w], self.recB(y)[:, :, :h, :w])
        if stage == "reconstruction":
            return rec
        fused = self.predict(a, b) if hasattr(self, "gate") else self.fuse(x, y)[..., :h, :w]
        return (fused, *rec)


if __name__ == '__main__':
    upscale = 4
    window_size = 8
    height = 512
    width = 512
    
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from models.backbones import load_dino_backbone
    from utils.paths import DINO_WEIGHTS

    dinov3_block = load_dino_backbone(DINO_WEIGHTS["vits16"]).cuda()

    
    model = DinoFusion(upscale=2, img_size=(height, width), in_chans=3,
                   window_size=window_size, img_range=1., depths=[6, 6, 6, 6],
                   embed_dim=64, num_heads=[6, 6, 6, 6], mlp_ratio=2, upsampler='', extractor=dinov3_block).cuda()
    # print(model)
    # print(height, width, model.flops() / 1e9)

    x = torch.randn((1, 3, height, width)).cuda()
    y = torch.randn((1, 3, height, width)).cuda()
    _,_,x,_,_ = model(x,y)
    print('Parameters number of model is ', sum(param.numel() for param in model.parameters()))
    print(y.shape)
    print(x.shape)

