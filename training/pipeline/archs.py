"""Unified 4x Super-Resolution architectures for Texelume Plus & Texelume Pro.

Includes exact weight-compatible implementations of:
  - SRVGGNetCompact (Texelume Plus, 1.21M)
  - SPAN (Texelume Pro-Lite, Swift Parameter-free Attention Network, hongyuanyu/SPAN)
  - RRDBNet (Texelume Pro v1, exact RealESRGAN_x4plus 23-block 16.7M & anime_6B 6-block 4.5M)
"""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from nafnet_mini import NAFNetMini


class SRVGGNetCompact(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4):
        super().__init__()
        self.upscale = upscale
        layers = [nn.Conv2d(num_in_ch, num_feat, 3, 1, 1), nn.PReLU(num_feat)]
        for _ in range(num_conv):
            layers.extend((nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_feat)))
        layers.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        out = F.pixel_shuffle(self.body(x), self.upscale)
        return out + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


class ResidualDenseBlock(nn.Module):
    """Exact BasicSR/Real-ESRGAN Residual Dense Block (RDB)."""
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """Exact RealESRGAN_x4plus (num_block=23, 16.7M) and RealESRGAN_x4plus_anime_6B (num_block=6, 4.5M)."""
    def __init__(self, num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat=num_feat, num_grow_ch=num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


class Conv3XC(nn.Module):
    """SPAN re-parameterizable 3x3 conv block (matches hongyuanyu/SPAN)."""
    def __init__(self, c_in, c_out, gain=1, s=1, bias=True):
        super().__init__()
        self.bias = bias
        self.stride = s
        self.gain = gain
        self.eval_conv = nn.Conv2d(c_in, c_out, 3, padding=1, stride=s, bias=bias)
        self.sk = nn.Conv2d(c_in, c_out, 1, padding=0, stride=s, bias=bias)
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, c_in * gain, 1, padding=0, bias=bias),
            nn.Conv2d(c_in * gain, c_out * gain, 3, stride=s, padding=0, bias=bias),
            nn.Conv2d(c_out * gain, c_out, 1, padding=0, bias=bias),
        )
        self.has_been_reparam = False

    def forward(self, x):
        if self.has_been_reparam:
            return self.eval_conv(x)
        y = self.conv[0](x)
        y = F.pad(y, (1, 1, 1, 1))
        y = self.conv[2](self.conv[1](y))
        return y + self.sk(x)


class SPAB(nn.Module):
    """Swift Parameter-free Attention Block (SPAN)."""
    def __init__(self, in_channels, mid_channels=None, out_channels=None, bias=False):
        super().__init__()
        mid_channels = mid_channels or in_channels
        out_channels = out_channels or in_channels
        self.c1_r = Conv3XC(in_channels, mid_channels, gain=2, s=1, bias=bias)
        self.c2_r = Conv3XC(mid_channels, mid_channels, gain=2, s=1, bias=bias)
        self.c3_r = Conv3XC(mid_channels, out_channels, gain=2, s=1, bias=bias)
        self.act1 = nn.SiLU(inplace=True)
        self.act2 = nn.SiLU(inplace=True)

    def forward(self, x):
        out1 = self.c1_r(x)
        out1_act = self.act1(out1)
        out2 = self.c2_r(out1_act)
        out2_act = self.act2(out2)
        out3 = self.c3_r(out2_act)
        sim_att = torch.sigmoid(out3) - 0.5
        out = (out3 + x) * sim_att
        return out, out1, sim_att


class SPAN(nn.Module):
    """Swift Parameter-free Attention Network (Texelume Pro-Lite, ~420K-1.6M params)."""
    def __init__(self, num_in_ch=3, num_out_ch=3, feature_channels=48, upscale=4, bias=True):
        super().__init__()
        self.upscale = upscale
        self.conv_1 = Conv3XC(num_in_ch, feature_channels, gain=2, s=1, bias=bias)
        self.block_1 = SPAB(feature_channels, bias=bias)
        self.block_2 = SPAB(feature_channels, bias=bias)
        self.block_3 = SPAB(feature_channels, bias=bias)
        self.block_4 = SPAB(feature_channels, bias=bias)
        self.block_5 = SPAB(feature_channels, bias=bias)
        self.block_6 = SPAB(feature_channels, bias=bias)
        self.conv_cat = nn.Conv2d(feature_channels * 4, feature_channels, 1, 1, 0, bias=True)
        self.conv_2 = Conv3XC(feature_channels, feature_channels, gain=2, s=1, bias=bias)
        self.upsampler = nn.Sequential(
            nn.Conv2d(feature_channels, num_out_ch * (upscale ** 2), 3, 1, 1, bias=True),
            nn.PixelShuffle(upscale),
        )

    def forward(self, x):
        out_f = self.conv_1(x)
        out_b1, _, _ = self.block_1(out_f)
        out_b2, _, _ = self.block_2(out_b1)
        out_b3, _, _ = self.block_3(out_b2)
        out_b4, _, _ = self.block_4(out_b3)
        out_b5, _, _ = self.block_5(out_b4)
        out_b6, out_b5_2, _ = self.block_6(out_b5)
        out_b6 = self.conv_2(out_b6)
        out = self.conv_cat(torch.cat([out_f, out_b6, out_b1, out_b5_2], dim=1))
        return self.upsampler(out)


def build_arch(name: str) -> nn.Module:
    name = name.lower()
    if name == "nafnet_mini":
        return NAFNetMini(width=24, middle_blk_num=2, enc_blk_nums=(1, 1, 2, 2), dec_blk_nums=(1, 1, 1, 1))
    if name == "nafnet_mini_l":
        return NAFNetMini(width=32, middle_blk_num=4, enc_blk_nums=(1, 1, 2, 4), dec_blk_nums=(1, 1, 1, 1))
    if name == "srvgg32":
        return SRVGGNetCompact(num_conv=32)
    if name == "srvgg16":
        return SRVGGNetCompact(num_conv=16)
    if name == "span48":
        return SPAN(feature_channels=48)
    if name == "span64":
        return SPAN(feature_channels=64)
    if name == "rrdb23":
        return RRDBNet(num_block=23)
    if name == "rrdb6":
        return RRDBNet(num_block=6)
    raise ValueError(f"Unknown architecture: {name}")


def safe_torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_weights_any(model: nn.Module, path: Path, strict: bool = True):
    w = safe_torch_load(path)
    sd = w.get("params_ema", w.get("params", w))
    model.load_state_dict(sd, strict=strict)
    return model
