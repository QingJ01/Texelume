"""Real-ESRGAN's general-x4v3 SRVGG architecture (BSD-3-Clause)."""

import torch
from torch import nn
from torch.nn import functional as F


class SRVGGNetCompact(nn.Module):
    def __init__(self, num_conv=32):
        super().__init__()
        layers = [nn.Conv2d(3, 64, 3, padding=1), nn.PReLU(64)]
        for _ in range(num_conv):
            layers.extend((nn.Conv2d(64, 64, 3, padding=1), nn.PReLU(64)))
        layers.append(nn.Conv2d(64, 3 * 4 * 4, 3, padding=1))
        self.body = nn.Sequential(*layers)

    def forward(self, image):
        return reconstruct(self.body(image), image)


def load_checkpoint(path, num_conv=32):
    weights = torch.load(path, map_location='cpu', weights_only=True)
    model = SRVGGNetCompact(num_conv)
    model.load_state_dict(weights.get('params_ema', weights.get('params')), strict=True)
    return model.eval()


def reconstruct(features, source):
    return F.pixel_shuffle(features, 4) + F.interpolate(source, scale_factor=4, mode='nearest')


def lanczos4_kernel():
    offsets = torch.arange(-3.5, 4, 1)
    weights = torch.sinc(offsets) * torch.sinc(offsets / 4)
    weights /= weights.sum()
    return torch.outer(weights, weights).reshape(1, 1, 8, 8).repeat(3, 1, 1, 1)


def to_native(image, kernel):
    image = F.pad(image.clamp(0, 1), (2, 2, 2, 2), mode='replicate')
    return F.conv2d(image, kernel, stride=4, groups=3).clamp(0, 1)
