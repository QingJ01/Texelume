"""Run a stock-compatible 4× checkpoint and export at 1× within a byte budget."""


import numpy as np
import torch
from PIL import Image

from model import lanczos4_kernel, to_native


def image_tensor(image):
    return torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1).unsqueeze(0).float().div_(255)


def tensor_image(tensor):
    pixels = tensor[0].clamp(0, 1).permute(1, 2, 0).mul(255).round().to(torch.uint8)
    return Image.fromarray(pixels.numpy())


@torch.inference_mode()
def restore(model, image, tile=256):
    source = image_tensor(image)
    parameter = next(model.parameters())
    device, dtype = parameter.device, parameter.dtype
    height, width = source.shape[-2:]
    kernel = lanczos4_kernel().to(device, dtype)
    if tile is None or max(height, width) <= tile:
        return tensor_image(to_native(model(source.to(device, dtype)), kernel).float().cpu())

    overlap = 35  # 34 convolutions plus the Lanczos filter's subpixel context
    output = torch.empty_like(source)
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            right, bottom = min(x + tile, width), min(y + tile, height)
            left_pad, top_pad = max(0, x - overlap), max(0, y - overlap)
            crop = source[:, :, top_pad:bottom + overlap, left_pad:right + overlap]
            result = to_native(model(crop.to(device, dtype)), kernel).float().cpu()
            output[:, :, y:bottom, x:right] = result[:, :, y - top_pad:bottom - top_pad,
                                                    x - left_pad:right - left_pad]
    return tensor_image(output)
