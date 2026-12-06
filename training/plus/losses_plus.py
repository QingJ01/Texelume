"""Texelume Plus v2 losses: UNet-SN, gentler FFT, Gram perceptual, LDL, Halo, Flat-TV, Edge Coherence, Subpixel-Reg, EMA."""
import copy
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm
from torchvision.models import mobilenet_v2


def _gram(feat: torch.Tensor) -> torch.Tensor:
    b, c, h, w = feat.shape
    f = feat.reshape(b, c, h * w)
    return torch.bmm(f, f.transpose(1, 2)) / (c * h * w)


def _luma(x: torch.Tensor) -> torch.Tensor:
    return (x * x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, keepdim=True)


class MultiScalePerceptual(nn.Module):
    """Frozen ImageNet MobileNetV2 multi-scale perceptual + optional Gram texture loss."""
    def __init__(self, weights_path: Path):
        super().__init__()
        net = mobilenet_v2()
        net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        self.blocks = net.features[:11].eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        self.taps = (0, 1, 3, 6, 10)
        self.tap_weights = (0.25, 0.25, 0.22, 0.16, 0.12)
        self.gram_taps = {0, 1, 3}

    def extract(self, x: torch.Tensor):
        y = (x - self.mean) / self.std
        feats = {}
        for i, block in enumerate(self.blocks):
            y = block(y)
            if i in self.taps:
                feats[i] = y
        return feats

    def forward(self, pred: torch.Tensor, target: torch.Tensor, gram_weight: float = 0.0) -> torch.Tensor:
        with torch.no_grad():
            f_gt = self.extract(target)
        f_pr = self.extract(pred)
        loss = pred.new_tensor(0.0)
        for i, w in zip(self.taps, self.tap_weights):
            a, b = f_pr[i], f_gt[i]
            an = F.normalize(a, dim=1, eps=1e-6)
            bn = F.normalize(b, dim=1, eps=1e-6)
            cos_l = (an - bn).square().sum(1).mean()
            l1_l = (a - b).abs().mean()
            loss = loss + w * (0.65 * cos_l + 0.35 * l1_l)
            if gram_weight > 0.0 and i in self.gram_taps:
                loss = loss + gram_weight * w * (_gram(a) - _gram(b)).abs().mean()
        return loss


class FrequencyLoss(nn.Module):
    """Gentler radial FFT amplitude + local high-frequency envelope loss (anti-speckle)."""
    def __init__(self):
        super().__init__()
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
        self.register_buffer("lap", lap)
        self._weight_cache = {}

    def _radial_weight(self, h: int, w_full: int, device, dtype):
        key = (h, w_full, device, dtype)
        if key not in self._weight_cache:
            fy = torch.fft.fftfreq(h, device=device, dtype=dtype).abs() * 2.0
            fx = torch.fft.rfftfreq(w_full, device=device, dtype=dtype).abs() * 2.0
            rr = torch.sqrt(fy[:, None].square() + fx[None, :].square()).clamp(0.0, 1.0)
            # Gentler radial ramp (0.5 + 1.2*r instead of 2.6*r) to avoid high-freq speckle overshoot
            wt = (0.5 + 1.2 * rr)[None, None, :, :]
            self._weight_cache[key] = wt
        return self._weight_cache[key]

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        fp = torch.fft.rfft2(pred, norm="ortho")
        ft = torch.fft.rfft2(target, norm="ortho")
        wt = self._radial_weight(pred.shape[-2], pred.shape[-1], pred.device, pred.dtype)
        amp_loss = (((fp.abs() + 1e-4).log() - (ft.abs() + 1e-4).log()).abs() * wt).mean()
        yp, yt = _luma(pred), _luma(target)
        lp = F.conv2d(yp, self.lap, padding=1)
        lt = F.conv2d(yt, self.lap, padding=1)
        hf_env = (F.avg_pool2d(lp.abs(), 8, 4) - F.avg_pool2d(lt.abs(), 8, 4)).abs().mean()
        return 0.16 * amp_loss + 0.9 * hf_env


def ldl_artifact_loss(pred: torch.Tensor, ema_pred: torch.Tensor, gt: torch.Tensor, k: int = 7) -> torch.Tensor:
    """Locally Discriminative Learning (LDL) artifact suppression loss."""
    pad = k // 2
    res_g = (pred - gt).abs().mean(1, keepdim=True)
    res_e = (ema_pred.detach() - gt).abs().mean(1, keepdim=True)
    mu_g = F.avg_pool2d(res_g, k, 1, pad)
    var_g = (F.avg_pool2d(res_g.square(), k, 1, pad) - mu_g.square()).clamp_min(1e-8)
    mu_e = F.avg_pool2d(res_e, k, 1, pad)
    var_e = (F.avg_pool2d(res_e.square(), k, 1, pad) - mu_e.square()).clamp_min(1e-8)
    artifact_weight = (var_g.sqrt() - var_e.sqrt()).relu().detach()
    artifact_weight = (artifact_weight / (artifact_weight.mean(dim=(1, 2, 3), keepdim=True) + 1e-4)).clamp(max=4.0)
    return (artifact_weight * (pred - gt).abs()).mean()


def halo_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Anti-overshoot halo penalty: prevents harsh black/white ringing around text & anime lines."""
    upper = F.max_pool2d(gt, 3, 1, 1)
    lower = -F.max_pool2d(-gt, 3, 1, 1)
    return (F.relu(pred - upper) + F.relu(lower - pred)).mean()


def flat_tv_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Edge-aware flat-region TV: suppresses speckles in flat sky, paper, metal sheen, and anime cel areas."""
    gy_gt = (gt[:, :, 1:, :] - gt[:, :, :-1, :]).abs().mean(1, keepdim=True)
    gx_gt = (gt[:, :, :, 1:] - gt[:, :, :, :-1]).abs().mean(1, keepdim=True)
    wy = torch.exp(-18.0 * gy_gt).detach()
    wx = torch.exp(-18.0 * gx_gt).detach()
    dy_p = (pred[:, :, 1:, :] - pred[:, :, :-1, :]).abs()
    dx_p = (pred[:, :, :, 1:] - pred[:, :, :, :-1]).abs()
    return 0.5 * ((dy_p * wy).mean() + (dx_p * wx).mean())


def edge_coherence_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Structure-tensor contour smoothness loss for animation line art (eliminates jagged broken ink)."""
    yp, yt = _luma(pred), _luma(gt)
    sx = pred.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
    sy = sx.transpose(-1, -2)

    def coh(y):
        gx = F.conv2d(y, sx, padding=1)
        gy = F.conv2d(y, sy, padding=1)
        jxx = F.avg_pool2d(gx * gx, 5, 1, 2)
        jyy = F.avg_pool2d(gy * gy, 5, 1, 2)
        jxy = F.avg_pool2d(gx * gy, 5, 1, 2)
        tr = jxx + jyy + 1e-6
        diff = ((jxx - jyy).square() + 4.0 * jxy.square() + 1e-10).sqrt()
        return diff / tr, (gx.square() + gy.square() + 1e-8).sqrt()

    cp, _ = coh(yp)
    with torch.no_grad():
        ct, gmag = coh(yt)
        mask = (gmag > 0.08).float()
    # Penalize whenever predicted lines are LESS coherent (more jagged) than GT lines!
    return ((ct - cp).relu() * mask).sum() / mask.sum().clamp_min(1.0)


def subpixel_phase_reg(model: nn.Module) -> torch.Tensor:
    """Regularize 4x4 PixelShuffle adjacent subpixel weight jumps in the final conv to curb speckles/jaggedness."""
    last_w = model.body[-1].weight  # (48, 64, 3, 3)
    wp = last_w.view(3, 4, 4, 64, 3, 3)
    dx = (wp[:, :, 1:] - wp[:, :, :-1]).square().mean()
    dy = (wp[:, 1:, :] - wp[:, :-1, :]).square().mean()
    return 0.5 * (dx + dy)


def charbonnier(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return ((pred - target).square() + eps).sqrt().mean()


def low_freq_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 0.5 * (F.avg_pool2d(pred, 4) - F.avg_pool2d(target, 4)).abs().mean() + \
           0.5 * (F.avg_pool2d(pred, 2) - F.avg_pool2d(target, 2)).abs().mean()


def ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    a, b = _luma(pred), _luma(target)
    ma = F.avg_pool2d(a, 7, 1)
    mb = F.avg_pool2d(b, 7, 1)
    va = (F.avg_pool2d(a * a, 7, 1) - ma.square()).clamp_min(0)
    vb = (F.avg_pool2d(b * b, 7, 1) - mb.square()).clamp_min(0)
    cov = F.avg_pool2d(a * b, 7, 1) - ma * mb
    ssim = ((2 * ma * mb + 1e-4) / (ma.square() + mb.square() + 1e-4)) * (
        (2 * cov + 9e-4) / (va + vb + 9e-4)
    )
    return (1.0 - ssim).mean()


class UNetDiscriminatorSN(nn.Module):
    """Real-ESRGAN style compact 3-level UNet Discriminator with Spectral Norm."""
    def __init__(self, in_ch: int = 3, nf: int = 40):
        super().__init__()
        self.conv0 = nn.Conv2d(in_ch, nf, 3, 1, 1)
        self.conv1 = spectral_norm(nn.Conv2d(nf, nf * 2, 4, 2, 1, bias=False))
        self.conv2 = spectral_norm(nn.Conv2d(nf * 2, nf * 4, 4, 2, 1, bias=False))
        self.conv3 = spectral_norm(nn.Conv2d(nf * 4, nf * 4, 4, 2, 1, bias=False))
        self.conv4 = spectral_norm(nn.Conv2d(nf * 4, nf * 4, 3, 1, 1, bias=False))
        self.conv5 = spectral_norm(nn.Conv2d(nf * 4, nf * 2, 3, 1, 1, bias=False))
        self.conv6 = spectral_norm(nn.Conv2d(nf * 2, nf, 3, 1, 1, bias=False))
        self.conv7 = spectral_norm(nn.Conv2d(nf, nf, 3, 1, 1, bias=False))
        self.conv8 = spectral_norm(nn.Conv2d(nf, nf, 3, 1, 1, bias=False))
        self.conv9 = nn.Conv2d(nf, 1, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for p_ema, p in zip(self.ema.parameters(), model.parameters()):
            p_ema.mul_(d).add_(p.detach(), alpha=1.0 - d)
