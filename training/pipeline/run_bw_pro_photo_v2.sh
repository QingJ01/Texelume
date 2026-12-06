#!/bin/bash
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${TEXELUME_ROOT:-$SCRIPT_DIR}"
CODE="${TEXELUME_CODE:-$ROOT/pipeline}"
BASE="${TEXELUME_BASELINES:-$ROOT/baselines}"
DATA="${TEXELUME_DATA:-/mnt/data/texelume_dataset}"
RUNS="$ROOT/runs_posttrain"
EXP="$ROOT/exported_weights"
export TORCH_HOME="$ROOT/torch_cache"
mkdir -p "$RUNS" "$EXP"

echo "=== TEXELUME PRO-PHOTO V2 TARGETED FINE-TUNE (BW 64GB DTK 26.04) ==="
date
hy-smi 2>/dev/null || rocm-smi 2>/dev/null || true
python3 -c "import torch; print('PyTorch:', torch.__version__, 'Dev:', torch.cuda.get_device_name(0), 'bf16:', torch.cuda.is_bf16_supported())"

# Build verified v1 Pareto blend (0.55 S2 + 0.45 RealESRGAN_x4plus) as exact starting point!
INIT_BLEND="$RUNS/pro_photo_v2/init_pro_photo_v1_blend55.pth"
mkdir -p "$RUNS/pro_photo_v2"
if [ ! -s "$INIT_BLEND" ]; then
  python3 - "$EXP/Texelume-Pro-Photo-200x.pth" "$BASE/RealESRGAN_x4plus.pth" "$INIT_BLEND" <<'PY'
import sys, torch
from pathlib import Path
s2 = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
s2 = s2.get("params_ema", s2.get("params", s2))
xp = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
xp = xp.get("params_ema", xp.get("params", xp))
sd = {k: (0.55 * s2[k].float() + 0.45 * xp[k].float()).to(xp[k].dtype) for k in xp}
torch.save({"params": sd, "arch": "rrdb23", "scale": 4, "stage": 2}, sys.argv[3])
print("[INIT] Built Pro-Photo v1 Blend55 init ->", sys.argv[3], flush=True)
PY
fi

export_ckpt() {
  local name="$1" src="$2"
  if [ ! -s "$src" ]; then return 0; fi
  python3 - "$src" "$EXP/$name" <<'PY'
import hashlib, sys, torch
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
ck = torch.load(src, map_location="cpu", weights_only=False)
clean = {"params": ck.get("params_ema", ck.get("params")), "arch": ck["arch"], "scale": ck["scale"], "stage": ck["stage"]}
torch.save(clean, dst)
h = hashlib.sha256(dst.read_bytes()).hexdigest()
print(f"[EXPORT] {dst.name} ({dst.stat().st_size/1e6:.2f} MB) sha256={h[:16]}", flush=True)
PY
  (cd "$EXP" && sha256sum *.pth > SHA256SUMS)
}

if [ ! -s "$EXP/Texelume-Pro-Photo-v2-10k.pth" ]; then
  echo ">>> [START] pro_photo_v2 (10k steps) at $(date)"
  python3 "$CODE/train_pro.py" \
    --task sr4x --arch rrdb23 --stage 2 --photo-v2 \
    --init-weights "$INIT_BLEND" \
    --data-dir "$DATA" --domains photo face text camera_pair \
    --out-dir "$RUNS/pro_photo_v2" --steps 10000 --batch-size 24 --hr-size 256 \
    --lr 2e-5 --d-lr 1e-5 --ema-decay 0.9995 \
    --w-pix 0.75 --w-thin 0.25 --w-perc 1.0 --w-dists 0.50 --w-gan 0.075 --w-ldl 0.35 \
    --workers 10 --amp --amp-dtype bf16 --resume --log-every 200 --save-every 5000
  export_ckpt "Texelume-Pro-Photo-v2-5k.pth"  "$RUNS/pro_photo_v2/texelume-sr4x-rrdb23-stage2-step5000.pth"
  export_ckpt "Texelume-Pro-Photo-v2-10k.pth" "$RUNS/pro_photo_v2/texelume-sr4x-rrdb23-stage2-step10000.pth"
  rm -f "$RUNS/pro_photo_v2/latest.pth"
  echo ">>> [DONE] pro_photo_v2 at $(date)"
fi

echo "=== PRO_PHOTO_V2_COMPLETED at $(date) ==="
ls -lh "$EXP"/*Pro-Photo*
