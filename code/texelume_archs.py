"""Unified inference architectures for Texelume Mini (1x), Plus (4x), and Pro (4x).

Supports automatic checkpoint detection across:
  - Texelume Mini : NAFNetMini (1x native resolution restoration, 3.9M params)
  - Texelume Plus : SPAN-48 / SPAN-64 (4x lightweight attention) & SRVGGNetCompact (32/16-layer)
  - Texelume Pro  : RRDBNet-23 (Photo flagship, 16.7M) & RRDBNet-6B (Anime flagship, 4.5M)
"""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from restore import image_tensor, tensor_image


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=1, keepdim=True)
        var = (x - mu).square().mean(dim=1, keepdim=True)
        y = (x - mu) / (var + self.eps).sqrt()
        return y * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2):
        super().__init__()
        dw_c = c * dw_expand
        self.norm1 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw_c, 1, 1, 0, bias=True)
        self.conv2 = nn.Conv2d(dw_c, dw_c, 3, 1, 1, groups=dw_c, bias=True)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw_c // 2, dw_c // 2, 1, 1, 0, bias=True))
        self.conv3 = nn.Conv2d(dw_c // 2, c, 1, 1, 0, bias=True)
        ffn_c = c * ffn_expand
        self.norm2 = LayerNorm2d(c)
        self.conv4 = nn.Conv2d(c, ffn_c, 1, 1, 0, bias=True)
        self.conv5 = nn.Conv2d(ffn_c // 2, c, 1, 1, 0, bias=True)
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)))
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.sg(self.conv2(self.conv1(x)))
        x = self.conv3(x * self.sca(x))
        y = inp + x * self.beta
        z = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + z * self.gamma


class NAFNetMini(nn.Module):
    def __init__(self, img_channel=3, width=24, middle_blk_num=2, enc_blk_nums=(1, 1, 2, 2), dec_blk_nums=(1, 1, 1, 1)):
        super().__init__()
        self.scale = 1
        self.intro = nn.Conv2d(img_channel, width, 3, 1, 1, bias=True)
        self.ending = nn.Conv2d(width, img_channel, 3, 1, 1, bias=True)
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        chan = width
        for num in enc_blk_nums:
            self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, chan * 2, 2, 2))
            chan *= 2
        self.middle_blks = nn.Sequential(*[NAFBlock(chan) for _ in range(middle_blk_num)])
        for num in dec_blk_nums:
            self.ups.append(nn.Sequential(nn.Conv2d(chan, chan * 2, 1, bias=False), nn.PixelShuffle(2)))
            chan //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
        self.padder_size = 2 ** len(self.encoders)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        _, _, h, w = inp.shape
        ph = (self.padder_size - h % self.padder_size) % self.padder_size
        pw = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(inp, (0, pw, 0, ph), mode="reflect") if (ph or pw) else inp
        feat = self.intro(x)
        encs = []
        for enc, down in zip(self.encoders, self.downs):
            feat = enc(feat)
            encs.append(feat)
            feat = down(feat)
        feat = self.middle_blks(feat)
        for dec, up, skip in zip(self.decoders, self.ups, encs[::-1]):
            feat = dec(up(feat) + skip)
        out = (self.ending(feat) + x).clamp(0.0, 1.0)
        return out[:, :, :h, :w]


class SRVGGNetCompact(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4):
        super().__init__()
        self.scale = upscale
        self.upscale = upscale
        layers = [nn.Conv2d(num_in_ch, num_feat, 3, 1, 1), nn.PReLU(num_feat)]
        for _ in range(num_conv):
            layers.extend((nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_feat)))
        layers.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return F.pixel_shuffle(self.body(x), self.upscale) + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


class Conv3XC(nn.Module):
    def __init__(self, c_in, c_out, gain=1, s=1, bias=True):
        super().__init__()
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
        y = F.pad(self.conv[0](x), (1, 1, 1, 1))
        return self.conv[2](self.conv[1](y)) + self.sk(x)


class SPAB(nn.Module):
    def __init__(self, c, bias=False):
        super().__init__()
        self.c1_r = Conv3XC(c, c, gain=2, s=1, bias=bias)
        self.c2_r = Conv3XC(c, c, gain=2, s=1, bias=bias)
        self.c3_r = Conv3XC(c, c, gain=2, s=1, bias=bias)
        self.act1 = nn.SiLU(inplace=True)
        self.act2 = nn.SiLU(inplace=True)

    def forward(self, x):
        o1 = self.c1_r(x)
        o2 = self.c2_r(self.act1(o1))
        o3 = self.c3_r(self.act2(o2))
        sim_att = torch.sigmoid(o3) - 0.5
        return (o3 + x) * sim_att, o1, sim_att


class SPAN(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, feature_channels=48, upscale=4, bias=True):
        super().__init__()
        self.scale = upscale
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
        of = self.conv_1(x)
        b1, _, _ = self.block_1(of)
        b2, _, _ = self.block_2(b1)
        b3, _, _ = self.block_3(b2)
        b4, _, _ = self.block_4(b3)
        b5, _, _ = self.block_5(b4)
        b6, b5_2, _ = self.block_6(b5)
        b6 = self.conv_2(b6)
        out = self.conv_cat(torch.cat([of, b6, b1, b5_2], dim=1))
        return self.upsampler(out)


class ResidualDenseBlock(nn.Module):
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
        return self.conv5(torch.cat((x, x1, x2, x3, x4), 1)) * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def _safe_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def infer_arch_from_state(sd: dict, meta_arch: str | None = None) -> tuple[nn.Module, str, int]:
    if meta_arch:
        a = meta_arch.lower()
        if a == "nafnet_mini":
            return NAFNetMini(width=24, middle_blk_num=2, enc_blk_nums=(1, 1, 2, 2), dec_blk_nums=(1, 1, 1, 1)), a, 1
        if a == "nafnet_mini_l":
            return NAFNetMini(width=32, middle_blk_num=4, enc_blk_nums=(1, 1, 2, 4), dec_blk_nums=(1, 1, 1, 1)), a, 1
        if a == "span48":
            return SPAN(feature_channels=48), a, 4
        if a == "span64":
            return SPAN(feature_channels=64), a, 4
        if a == "rrdb23":
            return RRDBNet(num_block=23), a, 4
        if a == "rrdb6":
            return RRDBNet(num_block=6), a, 4
        if a == "srvgg32":
            return SRVGGNetCompact(num_conv=32), a, 4
        if a == "srvgg16":
            return SRVGGNetCompact(num_conv=16), a, 4

    keys = set(sd.keys())
    if "intro.weight" in keys and "middle_blks.0.norm1.weight" in keys:
        w = sd["intro.weight"].shape[0]
        return (NAFNetMini(width=32, middle_blk_num=4, enc_blk_nums=(1, 1, 2, 4), dec_blk_nums=(1, 1, 1, 1)) if w == 32 else NAFNetMini()), f"nafnet_mini({w})", 1
    if "block_1.c1_r.sk.weight" in keys:
        c = sd["block_1.c1_r.sk.weight"].shape[0]
        return SPAN(feature_channels=c), f"span{c}", 4
    if "conv_first.weight" in keys and "body.0.rdb1.conv1.weight" in keys:
        blocks = max(int(k.split(".")[1]) for k in keys if k.startswith("body.")) + 1
        return RRDBNet(num_block=blocks), f"rrdb{blocks}", 4
    if "body.0.weight" in keys:
        max_idx = max(int(k.split(".")[1]) for k in keys if k.startswith("body."))
        num_conv = (max_idx - 2) // 2
        return SRVGGNetCompact(num_conv=num_conv), f"srvgg{num_conv}", 4
    raise ValueError("Unrecognized Texelume checkpoint architecture.")


def load_texelume_model(path: Path, device, anchor_path: Path | None = None, dni: float | None = None):
    raw = _safe_load(path)
    sd = raw.get("params_ema", raw.get("params", raw))
    net, arch_name, scale = infer_arch_from_state(sd, raw.get("arch") if isinstance(raw, dict) else None)
    if anchor_path is not None and dni is not None and anchor_path.is_file():
        w = max(0.0, min(1.0, float(dni)))
        raw_a = _safe_load(anchor_path)
        sd_a = raw_a.get("params_ema", raw_a.get("params", raw_a))
        sd = {k: (w * sd[k].float() + (1.0 - w) * sd_a[k].float()).to(sd[k].dtype) for k in sd}
    net.load_state_dict(sd, strict=True)
    return net.eval().to(device), arch_name, scale


@torch.inference_mode()
def run_tiled(model: nn.Module, image: Image.Image, scale: int = 4, tile: int = 256, overlap: int = 32) -> Image.Image:
    source = image_tensor(image)
    height, width = source.shape[-2:]
    dev = next(model.parameters()).device
    out_img = Image.new("RGB", (width * scale, height * scale))
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            right, bottom = min(x + tile, width), min(y + tile, height)
            left, top = max(0, x - overlap), max(0, y - overlap)
            crop = source[:, :, top : min(height, bottom + overlap), left : min(width, right + overlap)].to(dev)
            pred = model(crop).clamp(0.0, 1.0)
            y0, y1 = (y - top) * scale, (bottom - top) * scale
            x0, x1 = (x - left) * scale, (right - left) * scale
            out_img.paste(tensor_image(pred[:, :, y0:y1, x0:x1].cpu()), (x * scale, y * scale))
    return out_img
