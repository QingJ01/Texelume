"""Run a stock-compatible 4× checkpoint and export at 1× within a byte budget."""

import argparse
import io
import math
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from runtime import select_device
from model import lanczos4_kernel, load_checkpoint, to_native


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


def encode_within_budget(image, max_bytes, output_format='jpeg', search='fast'):
    if output_format == 'webp':
        format_name, options = 'WebP', {'method': 4}
    else:
        format_name, options = 'JPEG', {'optimize': True, 'subsampling': 2}
    def encode(quality):
        buffer = io.BytesIO()
        image.save(buffer, format_name, quality=quality, **options)
        return buffer.getvalue()

    high = encode(95)
    if len(high) <= max_bytes:
        return high, 95
    if search == 'fast':
        left, right = 1, 94
        best = None
        while left <= right:
            quality = (left + right) // 2
            data = encode(quality)
            if len(data) <= max_bytes:
                best = data, quality
                left = quality + 1
            else:
                right = quality - 1
        if best is not None:
            return best
    # Non-monotone codec sizes are possible, including at very low qualities.
    for quality in range(94, 0, -1):
        data = encode(quality)
        if len(data) <= max_bytes:
            return data, quality
    if format_name == 'JPEG':
        # A shared quantization table saves header bytes on tiny RGB images.
        # Get the encoder's standard luminance table before applying quality scaling.
        with Image.open(io.BytesIO(encode(50))) as reference:
            options['qtables'] = [reference.quantization[0]]
        for quality in range(95, 0, -1):
            data = encode(quality)
            if len(data) <= max_bytes:
                return data, quality
    raise ValueError(f'{format_name} cannot be encoded within {max_bytes:,} bytes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--max-ratio', type=float, default=1.0)
    parser.add_argument('--search', choices=['fast', 'exhaustive'], default='fast')
    parser.add_argument('--device', choices=['accelerator', 'cpu'], default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--strength', type=float, default=0.5)
    args = parser.parse_args()
    suffix = args.output.suffix.lower()
    if suffix not in {'.jpg', '.jpeg', '.webp'} or args.output.exists():
        parser.error('output must be a new .jpg, .jpeg, or .webp file')
    if not math.isfinite(args.max_ratio) or args.max_ratio <= 0 or args.threads < 1:
        parser.error('--max-ratio and --threads must be positive')
    if not 0 <= args.strength <= 1:
        parser.error('--strength must be between 0 and 1')

    torch.set_num_threads(args.threads)
    with Image.open(args.input) as source:
        if source.format not in ('JPEG', 'PNG', 'WEBP') or getattr(source, 'is_animated', False):
            parser.error('input must be a single JPEG, PNG or WebP image')
        if 'A' in source.getbands() or 'transparency' in source.info:
            parser.error('input must be opaque RGB or grayscale')
        original_format = source.format
        image = ImageOps.exif_transpose(source).convert('RGB')
    budget = math.floor(args.input.stat().st_size * args.max_ratio)
    output_format = 'webp' if suffix == '.webp' else 'jpeg'
    if args.strength == 0 and original_format.lower() == output_format and args.input.stat().st_size <= budget:
        with args.input.open('rb') as inp, args.output.open('xb') as out:
            shutil.copyfileobj(inp, out)
        print(f'Preserved original {original_format} bytes at strength 0.')
        return
    result = image
    if args.strength > 0:
        model = load_checkpoint(args.checkpoint).to(select_device(args.device))
        result = Image.blend(image, restore(model, image), args.strength)
    data, quality = encode_within_budget(result, budget, output_format, args.search)
    with args.output.open('xb') as output:
        output.write(data)
    print(f'{result.width}x{result.height}  {len(data):,}/{budget:,} bytes  {output_format.upper()} quality {quality}')


if __name__ == '__main__':
    main()
