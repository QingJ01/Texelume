import hashlib
from pathlib import Path

import torch


def device_for(name):
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is unavailable")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA/HIP accelerator is visible")
    return torch.device(name)


def select_device(name):
    if name == 'cpu':
        return torch.device('cpu')
    if not torch.cuda.is_available():
        raise RuntimeError('PyTorch 未发现可用加速设备。请检查作业是否分配了 BW 卡，'
                           '并选用平台为 BW 提供的 DTK PyTorch 镜像（商品标注 DTK 26.04）。')
    return torch.device('cuda', 0)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_atomic(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)
