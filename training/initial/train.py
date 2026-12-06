"""Fine-tune the original general-x4v3 tail and keep its 4× checkpoint layout."""

import argparse
import copy
import fcntl
import json
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from runtime import save_atomic, select_device, sha256
from model import lanczos4_kernel, load_checkpoint, reconstruct, to_native


def load_rgb(path):
    with Image.open(path) as image:
        array = np.array(image.convert('RGB'), dtype=np.uint8)
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(255)


@torch.no_grad()
def cache_features(prefix, dataset, domain, device):
    records = json.loads((dataset / 'records.json').read_text())
    records = [r for r in records if domain == 'mixed' or r['domain'] == domain]
    cached = []
    batch_size = 8 if device.type == 'cuda' else 1
    for start in range(0, len(records), batch_size):
        group = records[start:start + batch_size]
        images = [load_rgb(dataset / 'lq' / (r['id'] + '.' + r.get('lq_ext', 'jpg'))) for r in group]
        features = prefix(torch.stack(images).to(device)).to(device='cpu', dtype=torch.float16)
        for feature, source, record in zip(features, images, group):
            stem = record['id']
            target = load_rgb(dataset / 'gt' / f'{stem}.png')
            cached.append((feature, source, target, record['domain'], 'ctr-' in stem))
    return cached


def edge_loss(error):
    horizontal = error[:, :, :, 1:] - error[:, :, :, :-1]
    vertical = error[:, :, 1:, :] - error[:, :, :-1, :]
    return (horizontal.abs().mean((1, 2, 3)) + vertical.abs().mean((1, 2, 3))) * 0.5


def sample_batch(cached, rng, batch_size, patch, text_edge):
    samples = []
    for features, source, target, domain, word_crop in rng.sample(cached, batch_size):
        height, width = source.shape[-2:]
        y, x = rng.randint(0, height - patch), rng.randint(0, width - patch)
        if word_crop:
            # Real word crops are centered on the padded canvas; sample across the word.
            y = max(0, min(height - patch, (height - patch) // 2 + rng.randint(-5, 5)))
            x = max(0, min(width - patch, (width - patch) // 2 + rng.randint(-patch // 2, patch // 2)))
        crop = (..., slice(y, y + patch), slice(x, x + patch))
        samples.append((features[crop], source[crop], target[crop], text_edge if domain == 'text' else 0.15))
    features, source, target, weight = map(list, zip(*samples))
    return torch.stack(features).float(), torch.stack(source), torch.stack(target), torch.tensor(weight)


@torch.no_grad()
def validate(tail, cached, text_edge, kernel):
    losses = {}
    device = kernel.device
    chunk = 8 if device.type == 'cuda' else 1
    for start in range(0, len(cached), chunk):
        features, sources, targets, domains, _ = zip(*cached[start:start + chunk])
        raw = tail(torch.stack(features).to(device, torch.float32))
        prediction = to_native(reconstruct(raw, torch.stack(sources).to(device)), kernel)
        error = prediction - torch.stack(targets).to(device)
        weights = error.new_tensor([text_edge if domain == 'text' else 0.15 for domain in domains])
        per_sample = (error.abs().mean((1, 2, 3)) + weights * edge_loss(error)).tolist()
        for domain, loss in zip(domains, per_sample):
            losses.setdefault(domain, []).append(loss)
    means = [sum(group) / len(group) for group in losses.values() if group]
    if set(losses) == {'text', 'face', 'general'}:
        return sum(sum(losses[k]) / len(losses[k]) * w for k, w in [('text', .25), ('face', .25), ('general', .5)])
    return sum(means) / len(means)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('upstream', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=1050)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=7320)
    parser.add_argument('--domain', choices=('mixed', 'text', 'face', 'general'), default='mixed')
    parser.add_argument('--text-edge', type=float, default=0.35)
    parser.add_argument('--teacher-weight', type=float, default=0.15)
    parser.add_argument('--device', choices=['accelerator', 'cpu'], default='accelerator')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--benchmark', action='store_true',
                        help='Time one validation interval and estimate the requested run without saving weights.')
    parser.add_argument('--check-every', type=int, default=35)
    args = parser.parse_args()
    if min(args.check_every, args.steps, args.threads) < 1:
        parser.error('steps, threads and check-every must be positive')
    if not all(math.isfinite(v) and v >= 0 for v in (args.teacher_weight, args.text_edge)):
        parser.error('loss weights must be finite and nonnegative')

    started = perf_counter()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = select_device(args.device)
    print(f'training device={device}', flush=True)
    state_file = args.output.with_suffix('.resume.pt')
    if args.benchmark and args.resume:
        parser.error('benchmark and resume are separate modes')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # The OS releases this advisory lock if the job is interrupted.
    run_lock = args.output.with_suffix('.lock').open('a')
    try:
        fcntl.flock(run_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('Another process is using this output path')
    if not args.benchmark and not args.resume and (state_file.exists() or args.output.exists()):
        parser.error('Run already exists. Use --resume or choose a fresh output path.')
    if args.resume and not state_file.is_file():
        parser.error('Resume checkpoint missing')
    model = load_checkpoint(args.upstream).to(device)
    kernel = lanczos4_kernel().to(device)
    with torch.no_grad():
        sample = torch.rand(1, 3, 24, 24, device=device)
        assert model(sample).shape == (1, 3, 96, 96)
        torch.testing.assert_close(to_native(torch.ones((1, 3, 96, 96), device=device), kernel), torch.ones_like(sample))
    model.requires_grad_(False)
    prefix = model.body[:-3]
    tail = model.body[-3:].requires_grad_(True)
    teacher = copy.deepcopy(tail).eval().requires_grad_(False)
    print(f'trainable={sum(p.numel() for p in tail.parameters()):,} '
          f'total={sum(p.numel() for p in model.parameters()):,}', flush=True)

    train = cache_features(prefix, args.dataset / 'train', args.domain, device)
    val = cache_features(prefix, args.dataset / 'val', args.domain, device)
    if len(train) < 4 or not val:
        raise ValueError('Need at least four training pairs and one validation pair for the chosen domain')
    if args.domain == 'mixed':
        counts = [('text', 1), ('face', 1), ('general', 2)]
        batches = [([sample for sample in train if sample[3] == domain], n) for domain, n in counts]
        if any(len(group) < n for group, n in batches):
            raise ValueError('Mixed training needs text, face and general scenes in the training split')
    else:
        batches = [(train, 4)]
    print(f'cached {len(train)} training and {len(val)} validation pairs '
          f'in {perf_counter() - started:.1f}s', flush=True)
    optimizer = torch.optim.AdamW(tail.parameters(), lr=0.00023, weight_decay=0.0001)
    # Keep the teacher and prefix anchored to the original checkpoint on resume.
    signature = {'base': sha256(args.upstream), 'train': sha256(args.dataset / 'train' / 'records.json'),
                 'val': sha256(args.dataset / 'val' / 'records.json'), 'seed': args.seed,
                 'domain': args.domain, 'text_edge': args.text_edge, 'teacher_weight': args.teacher_weight,
                 'interval': args.check_every}
    manifest = args.dataset.resolve().parent / 'SHA256SUMS'
    if manifest.is_file():
        signature['manifest'] = sha256(manifest)
    if args.resume:
        state = torch.load(state_file, map_location='cpu', weights_only=True)
        if state['signature'] != signature:
            parser.error('Checkpoint and current training configuration differ')
        tail.load_state_dict(state['tail'])
        optimizer.load_state_dict(state['optimizer'])
        rng.setstate(state['rng'])
        first_step = state['step']
        best_step, best_loss, best_tail = state['best_step'], state['best_loss'], state['best_tail']
    else:
        first_step = best_step = 0
        best_loss = validate(tail, val, args.text_edge, kernel)
        if not math.isfinite(best_loss):
            raise FloatingPointError('Non-finite initial validation loss')
        best_tail = {k: v.detach().cpu().clone() for k, v in tail.state_dict().items()}
    print(f'start_step={first_step} best_val_loss={best_loss:.6f}', flush=True)
    if args.steps < first_step:
        parser.error('Requested total step count precedes the resume checkpoint')
    timed_start = perf_counter()
    timed_step = first_step
    for step in range(first_step + 1, args.steps + 1):
        selected = [sample_batch(group, rng, count, 40, args.text_edge) for group, count in batches]
        features, source, target, weight = (torch.cat(parts, dim=0).to(device) for parts in zip(*selected))
        upscaled = reconstruct(tail(features), source)
        prediction = to_native(upscaled, kernel)
        # Two trainable convolutions and Lanczos read beyond each sampled patch.
        error = (prediction - target)[:, :, 3:-3, 3:-3]
        with torch.no_grad():
            teacher_x4 = reconstruct(teacher(features), source)
        preservation = F.l1_loss(upscaled[:, :, 8:-8, 8:-8], teacher_x4[:, :, 8:-8, 8:-8])
        loss = error.abs().mean() + (weight * edge_loss(error)).mean() + args.teacher_weight * preservation
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % args.check_every == 0 or step == args.steps:
            val_loss = validate(tail, val, args.text_edge, kernel)
            now = perf_counter()
            seconds_per_step = (now - timed_start) / (step - timed_step)
            remaining = (args.steps - step) * seconds_per_step
            print(f'step={step} train_loss={loss.item():.6f} val_loss={val_loss:.6f} '
                  f'interval_s={now - timed_start:.2f} remaining_minutes={remaining / 60:.2f}', flush=True)
            if not math.isfinite(val_loss):
                raise FloatingPointError('Non-finite validation loss')
            if args.benchmark:
                print(f'BW_RECIPE_ESTIMATE minutes={(now - started + remaining) / 60:.2f} '
                      f'device={device} steps={args.steps} (cache and periodic validation included)', flush=True)
                return
            if step % 350 == 0 or step == args.steps:
                snapshot = args.output.with_name(f'{args.output.stem}-step-{step}.pth')
                save_atomic({'params': {k: v.detach().cpu() for k,v in model.state_dict().items()},
                             'step': step, 'initialization': signature['base']}, snapshot)
            if val_loss < best_loss:
                best_loss, best_step = val_loss, step
                best_tail = {k: v.detach().cpu().clone() for k, v in tail.state_dict().items()}
            save_atomic({'tail': tail.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': rng.getstate(),
                         'best_tail': best_tail, 'best_loss': best_loss, 'best_step': best_step, 'step': step,
                         'signature': signature}, state_file)
            timed_start, timed_step = perf_counter(), step
    tail.load_state_dict(best_tail)
    save_atomic({'params': {k: v.cpu() for k, v in model.state_dict().items()}, 'scale': 4,
                 'step': best_step, 'val_loss': best_loss, 'initialization': signature['base']}, args.output)
    print(f'best_step={best_step} best_val_loss={best_loss:.6f} elapsed_seconds={perf_counter() - started:.1f}', flush=True)


if __name__ == '__main__':
    main()
