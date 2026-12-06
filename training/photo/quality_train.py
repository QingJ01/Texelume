"""Continue an original SRVGG checkpoint at its deployed 1x strength and byte budget."""
import argparse
import fcntl
import io
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from model import lanczos4_kernel, load_checkpoint, to_native
from restore import encode_within_budget
from runtime import device_for, save_atomic, sha256

STRENGTH = 0.5
SEED = 20261204
CHECKPOINTS = (240, 640)


def load_train(root):
    groups = {}
    for record in json.loads((root / "records.json").read_text()):
        stem = record["id"]
        src = root / "lq" / (stem + "." + record.get("lq_ext", "jpg"))
        with Image.open(src) as low, Image.open(root / "gt" / (stem + ".png")) as ref:
            if low.size != ref.size: raise ValueError(f"Unaligned pair {stem}")
            pair = (np.array(low.convert("RGB")), np.array(ref.convert("RGB")), src.stat().st_size)
        key = record["domain"], record.get("severity", "degraded")
        groups.setdefault(key, []).append(pair)
    return groups


def stack_rgb(arrays, device):
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).to(device, torch.float32).div_(255)


def deployed_prediction(net, source, kernel):
    native = to_native(net(source), kernel)
    rounded = native + (torch.round(native * 255) / 255 - native).detach()
    mixed = torch.lerp(source, rounded, STRENGTH)
    return mixed + (torch.floor(mixed * 255 + 0.00001) / 255 - mixed).detach()


def decoded_forward(prediction, sizes, codecs, counters):
    # The forward value comes from actual Pillow files. The backward pass treats the codec as identity.
    arrays = prediction.detach().permute(0, 2, 3, 1).mul(255).round().to("cpu", torch.uint8).numpy()
    decoded = []
    for rgb, budget, fmt in zip(arrays, sizes, codecs):
        image = Image.fromarray(rgb)
        try:
            blob, _ = encode_within_budget(image, budget, fmt)
        except ValueError:
            other = "webp" if fmt == "jpeg" else "jpeg"
            blob, _ = encode_within_budget(image, budget, other)
            counters["alternate_encoder"] += 1
        with Image.open(io.BytesIO(blob)) as output:
            assert output.size == (rgb.shape[1], rgb.shape[0]) and len(blob) <= budget
            decoded.append(np.array(output.convert("RGB")))
    actual = stack_rgb(decoded, prediction.device)
    return prediction + (actual - prediction).detach()


def distortion(output, target):
    error = output - target
    l1 = error.abs().mean()
    rms = (error.square().mean(dim=(1, 2, 3)) + (1/255)**2).sqrt().mean()
    edge = (error[:, :, 1:] - error[:, :, :-1]).abs().mean() + (error[:, :, :, 1:] - error[:, :, :, :-1]).abs().mean()
    return 0.55 * l1 + 0.45 * rms + 0.10 * edge


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path, help="v2 data directory")
    ap.add_argument("start", type=Path, help="113 step-980 checkpoint")
    ap.add_argument("out", type=Path)
    ap.add_argument("--objective", choices=("raw", "encoded", "anchored"), required=True)
    ap.add_argument("--device", choices=("mps", "cuda", "cpu"), default="cpu")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--extra", type=Path, help="Optional training-only additional natural degradations")
    a = ap.parse_args()
    device = device_for(a.device)
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    a.out.mkdir(exist_ok=True, parents=True)
    lock = (a.out / "train.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    current = a.out / "state.pt"
    if current.exists() != a.resume:
        ap.error("Use a fresh output directory, or use --resume with an existing state.pt")
    net = load_checkpoint(a.start).to(device)
    teacher = load_checkpoint(a.start).to(device).requires_grad_(False) if a.objective == "anchored" else None
    net.requires_grad_(False)
    tail = net.body[-9:].requires_grad_(True)
    optimizer = torch.optim.AdamW(tail.parameters(), lr=0.00006, weight_decay=0.0001)
    first = 0
    signature = dict(initialization=sha256(a.start), records=sha256(a.dataset / "train/records.json"),
                     seed=SEED, objective=a.objective, strength=STRENGTH)
    if a.extra:
        signature["extra_records"] = sha256(a.extra / "records.json")
    counters = {"alternate_encoder": 0}
    if a.resume:
        state = torch.load(current, map_location="cpu", weights_only=True)
        if state["signature"] != signature: raise ValueError("Checkpoint recipe mismatch")
        tail.load_state_dict(state["tail"])
        optimizer.load_state_dict(state["optimizer"])
        rng.setstate(state["rng"])
        first = state["step"]
        counters.update(state.get("counters", {}))
    groups = load_train(a.dataset / "train")
    extra = load_train(a.extra) if a.extra else None
    kernel = lanczos4_kernel().to(device)
    start = perf_counter()
    print(f"{a.objective} {device}, trainable={sum(x.numel() for x in tail.parameters())}, start={first}", flush=True)
    for step in range(first+1, CHECKPOINTS[-1]+1):
        batch = rng.sample(groups["general","degraded"], 2) + rng.sample(groups["general","clear"], 1)
        if extra:
            batch[1] = rng.choice(extra["general","degraded"])
            if rng.random() < .5:
                batch[2] = rng.choice(extra["general","clear"])
        for domain in ("text", "face"):
            severity = "clear" if rng.random() < 0.20 else "degraded"
            batch.append(rng.choice(groups[domain, severity]))
        low, gt, sizes = zip(*batch)
        codecs = [rng.choice(("jpeg", "webp")) for _ in batch]
        x, target = stack_rgb(low, device), stack_rgb(gt, device)
        p = deployed_prediction(net, x, kernel)
        raw = distortion(p, target)
        loss = raw
        if a.objective == "encoded":
            loss = 0.40 * raw + 0.60 * distortion(decoded_forward(p, sizes, codecs, counters), target)
        if teacher is not None:
            # The last example is always text, the third is always a clean general image.
            with torch.no_grad():
                text_anchor = deployed_prediction(teacher, x[-1:], kernel)
            loss = raw + 0.9 * distortion(p[-1:], text_anchor) + 0.9 * distortion(p[2:3], x[2:3])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tail.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step % 80 == 0:
            print(f"step={step} loss={loss.item():.6f} elapsed={perf_counter()-start:.1f}s alternate_encoder={counters['alternate_encoder']}", flush=True)
        if step in CHECKPOINTS:
            dest = a.out / f"{a.objective}-{step}.pth"
            save_atomic({"params":{k:v.detach().cpu() for k,v in net.state_dict().items()},
                         "step":step, **signature}, dest)
        if step % 80 == 0:
            save_atomic(dict(tail=tail.state_dict(), optimizer=optimizer.state_dict(), step=step,
                             rng=rng.getstate(), signature=signature, counters=counters), current)


if __name__ == "__main__":
    main()
