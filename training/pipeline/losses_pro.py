"""Production perceptual & texture losses for Texelume Plus/Pro multi-domain training.

Includes:
  - VGG19 multi-layer perceptual loss (stride-1 conv1_2 through conv5_4, matching Real-ESRGAN)
  - DISTS-style Structure & Texture Similarity loss (eliminates oil-paint & black-dot artifacts)
  - Morphological Thin-Line Preservation loss (protects 1px twigs & thin Chinese strokes!)
  - Full UNet-SN Discriminator (nf=64) + LDL artifact suppression
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm
from torchvision.models import vgg19, VGG19_Weights


class VGG19PerceptualDISTS(nn.Module):
    """Real-ESRGAN VGG19 perceptual + DISTS structure/texture similarity loss.

    Taps conv1_2 (idx 2, full 1:1 resolution!), conv2_2 (7), conv3_4 (16), conv4_4 (25), conv5_4 (34).
    """
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = VGG19_Weights.IMAGENET1K_V1 if pretrained else None
        feats = vgg19(weights=weights).features[:35].eval().requires_grad_(False)
        self.features = feats
        self.taps = (2, 7, 16, 25, 34)
        self.perc_weights = (0.1, 0.1, 1.0, 1.0, 1.0)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def _extract(self, x: torch.Tensor):
        y = (x - self.mean) / self.std
        out = []
        for i, layer in enumerate(self.features):
            y = layer(y)
            if i in self.taps:
                out.append(y)
        return out

    def forward(self, pred: torch.Tensor, target: torch.Tensor, dists_weight: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            f_gt = self._extract(target)
        f_pr = self._extract(pred)
        l_perc = pred.new_tensor(0.0)
        l_dists = pred.new_tensor(0.0)
        c1, c2 = 1e-6, 1e-6
        for w, a, b in zip(self.perc_weights, f_pr, f_gt):
            l_perc = l_perc + w * (a - b).abs().mean()
            if dists_weight > 0.0:
                # DISTS structure (spatial correlation) + texture (channel mean/var) similarity
                ma = a.mean(dim=(-2, -1), keepdim=True)
                mb = b.mean(dim=(-2, -1), keepdim=True)
                va = ((a - ma).square()).mean(dim=(-2, -1), keepdim=True)
                vb = ((b - mb).square()).mean(dim=(-2, -1), keepdim=True)
                cov = ((a - ma) * (b - mb)).mean(dim=(-2, -1), keepdim=True)
                s_tex = (2 * ma * mb + c1) / (ma.square() + mb.square() + c1)
                s_str = (2 * cov + c2) / (va + vb + c2)
                l_dists = l_dists + (1.0 - 0.5 * (s_tex.mean() + s_str.mean())) / len(self.taps)
        return l_perc, dists_weight * l_dists


def morphological_thin_line_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Black-Hat + Top-Hat morphological loss protecting 1-2px twigs and thin Chinese strokes."""
    w = pred.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]
    yp = (pred * w).sum(1, keepdim=True)
    yt = (gt * w).sum(1, keepdim=True)
    # Black-hat = closing(y) - y (captures thin dark lines like twigs & black text on bright bg!)
    close_p = -F.max_pool2d(-F.max_pool2d(yp, 3, 1, 1), 3, 1, 1)
    close_t = -F.max_pool2d(-F.max_pool2d(yt, 3, 1, 1), 3, 1, 1)
    bh_p, bh_t = close_p - yp, close_t - yt
    # Top-hat = y - opening(y) (captures thin bright lines like highlights & bright text on dark bg!)
    open_p = F.max_pool2d(-F.max_pool2d(-yp, 3, 1, 1), 3, 1, 1)
    open_t = F.max_pool2d(-F.max_pool2d(-yt, 3, 1, 1), 3, 1, 1)
    th_p, th_t = yp - open_p, yt - open_t
    return (bh_p - bh_t).abs().mean() + (th_p - th_t).abs().mean()


def weak_edge_preservation_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    low_thresh: float = 0.015,
    high_thresh: float = 0.15,
    eps: float = 0.02,
) -> torch.Tensor:
    """Band-pass relative Sobel gradient loss preserving faint low-contrast lines (pencil sketches, dark UI wires).

    Strictly ZERO weight on:
      - flat regions (g_gt <= low_thresh) -> never amplifies background noise or adds grain;
      - high-contrast bold contours (g_gt >= high_thresh) -> never carves double/ghost lines on Black Cat!
    Normalizes by (g_gt + eps) so erasing a faint Delta=15 grey line receives full penalty matching bold lines.
    """
    p = pred.float()
    g = gt.float()
    luma_w = p.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]
    yp = (p * luma_w).sum(1, keepdim=True)
    yt = (g * luma_w).sum(1, keepdim=True)

    kx = p.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])[None, None] / 4.0
    ky = p.new_tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])[None, None] / 4.0

    gx_p = F.conv2d(F.pad(yp, (1, 1, 1, 1), mode="reflect"), kx)
    gy_p = F.conv2d(F.pad(yp, (1, 1, 1, 1), mode="reflect"), ky)
    gx_t = F.conv2d(F.pad(yt, (1, 1, 1, 1), mode="reflect"), kx)
    gy_t = F.conv2d(F.pad(yt, (1, 1, 1, 1), mode="reflect"), ky)

    mag_p = (gx_p.square() + gy_p.square() + 1e-8).sqrt()
    mag_t = (gx_t.square() + gy_t.square() + 1e-8).sqrt()

    # Band-pass mask strictly on true weak lines (0.015 < g_gt < 0.15)
    mask = ((mag_t > low_thresh) & (mag_t < high_thresh)).float()
    denom = mask.sum().clamp_min(1.0)
    # Match both magnitude and directional gradient (prevents hallucinating wrong-angle edges!)
    rel_err = ((mag_p - mag_t).abs() + 0.5 * ((gx_p - gx_t).abs() + (gy_p - gy_t).abs())) / (mag_t + eps)
    # Cap per-pixel relative error at 2.0 for numerical stability
    return (mask * rel_err.clamp(max=2.0)).sum() / denom


def ldl_artifact_loss(pred: torch.Tensor, ema_pred: torch.Tensor, gt: torch.Tensor, k: int = 7) -> torch.Tensor:
    pad = k // 2
    res_g = (pred - gt).abs().mean(1, keepdim=True)
    res_e = (ema_pred.detach() - gt).abs().mean(1, keepdim=True)
    mu_g = F.avg_pool2d(res_g, k, 1, pad)
    var_g = (F.avg_pool2d(res_g.square(), k, 1, pad) - mu_g.square()).clamp_min(1e-8)
    mu_e = F.avg_pool2d(res_e, k, 1, pad)
    var_e = (F.avg_pool2d(res_e.square(), k, 1, pad) - mu_e.square()).clamp_min(1e-8)
    aw = (var_g.sqrt() - var_e.sqrt()).relu().detach()
    aw = (aw / (aw.mean(dim=(1, 2, 3), keepdim=True) + 1e-4)).clamp(max=4.0)
    return (aw * (pred - gt).abs()).mean()


class UNetDiscriminatorSN64(nn.Module):
    """Full Real-ESRGAN UNetDiscriminatorSN (nf=64) for large-scale multi-domain training."""
    def __init__(self, in_ch=3, nf=64):
        super().__init__()
        self.conv0 = nn.Conv2d(in_ch, nf, 3, 1, 1)
        self.conv1 = spectral_norm(nn.Conv2d(nf, nf * 2, 4, 2, 1, bias=False))
        self.conv2 = spectral_norm(nn.Conv2d(nf * 2, nf * 4, 4, 2, 1, bias=False))
        self.conv3 = spectral_norm(nn.Conv2d(nf * 4, nf * 8, 4, 2, 1, bias=False))
        self.conv4 = spectral_norm(nn.Conv2d(nf * 8, nf * 4, 3, 1, 1, bias=False))
        self.conv5 = spectral_norm(nn.Conv2d(nf * 4, nf * 2, 3, 1, 1, bias=False))
        self.conv6 = spectral_norm(nn.Conv2d(nf * 2, nf, 3, 1, 1, bias=False))
        self.conv7 = spectral_norm(nn.Conv2d(nf, nf, 3, 1, 1, bias=False))
        self.conv8 = spectral_norm(nn.Conv2d(nf, nf, 3, 1, 1, bias=False))
        self.conv9 = nn.Conv2d(nf, 1, 3, 1, 1)

    def forward(self, x):
        x0 = F.leaky_relu(self.conv0(x), 0.2, inplace=True)
        x1 = F.leaky_relu(self.conv1(x0), 0.2, inplace=True)
        x2 = F.leaky_relu(self.conv2(x1), 0.2, inplace=True)
        x3 = F.leaky_relu(self.conv3(x2), 0.2, inplace=True)
        x3 = F.interpolate(x3, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        x4 = F.leaky_relu(self.conv4(x3), 0.2, inplace=True) + x2
        x4 = F.interpolate(x4, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        x5 = F.leaky_relu(self.conv5(x4), 0.2, inplace=True) + x1
        x5 = F.interpolate(x5, size=x0.shape[-2:], mode="bilinear", align_corners=False)
        x6 = F.leaky_relu(self.conv6(x5), 0.2, inplace=True) + x0
        out = F.leaky_relu(self.conv7(x6), 0.2, inplace=True)
        out = F.leaky_relu(self.conv8(out), 0.2, inplace=True)
        return self.conv9(out)
