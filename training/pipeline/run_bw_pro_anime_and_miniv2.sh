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

echo "=== TEXELUME PRO-ANIME-V2 + MINI-1x-V2 (BW 64GB DTK 26.04) ==="
date
hy-smi 2>/dev/null || rocm-smi 2>/dev/null || true
python3 -c "import torch; print('PyTorch:', torch.__version__, 'Dev:', torch.cuda.get_device_name(0), 'bf16:', torch.cuda.is_bf16_supported())"

export_one() {
  local name="$1" src="$2"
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

run_stage() {
  local tag="$1" expected="$2" export_name="$3"
  shift 3
  if [ -s "$expected" ]; then
    echo ">>> [SKIP] $tag already done: $expected"
    export_one "$export_name" "$expected"
    return 0
  fi
  echo ">>> [START] $tag at $(date)"
  python3 "$CODE/train_pro.py" "$@" --workers 10 --amp --amp-dtype bf16 --resume --log-every 200 --save-every 5000
  export_one "$export_name" "$expected"
  local out_dir
  out_dir="$(dirname "$expected")"
  rm -f "$out_dir/latest.pth"
  find "$out_dir" -name "texelume-*.pth" ! -name "$(basename "$expected")" -delete
  echo ">>> [DONE] $tag at $(date)"
}

# ==============================================================================
# 1. Texelume Pro-Anime v2 (RRDBNet-6B, smooth contour & faint-line safe!)
#    - w_thin=0.0 eliminates 1px double/ghost lines on smooth anime contours (0014.jpg)
#    - --anime-v2: 25% clean/light downscale (protects hero-1077 & caminandes faint lines)
#                  15% heavy vintage cartoon Q14-30 + ringing (Black Cat smoothness)
#                  60% standard 2nd-order Real-ESRGAN degradation
#    - Clean balanced losses: w_pix=1.2, w_perc=0.85, w_dists=0.35, w_gan=0.03, w_ldl=0.80
# ==============================================================================
run_stage "pro_anime_200x_v2" "$RUNS/pro_anime_v2/texelume-sr4x-rrdb6-stage2-step20000.pth" "Texelume-Pro-Anime-200x.pth" \
  --task sr4x --arch rrdb6 --stage 2 --anime-v2 \
  --init-weights "$BASE/RealESRGAN_x4plus_anime_6B.pth" \
  --data-dir "$DATA" --domains anime \
  --out-dir "$RUNS/pro_anime_v2" --steps 20000 --batch-size 24 --hr-size 256 --lr 4e-5 \
  --w-pix 1.2 --w-thin 0.0 --w-weak-edge 0.25 --w-perc 0.85 --w-dists 0.35 --w-gan 0.03 --w-ldl 0.80

run_stage "pro_anime_200x_v2_s1" "$RUNS/pro_anime_v2_s1/texelume-sr4x-rrdb6-stage1-step3000.pth" "Texelume-Pro-Anime-200x-S1.pth" \
  --task sr4x --arch rrdb6 --stage 1 --anime-v2 \
  --init-weights "$BASE/RealESRGAN_x4plus_anime_6B.pth" \
  --data-dir "$DATA" --domains anime \
  --out-dir "$RUNS/pro_anime_v2_s1" --steps 3000 --batch-size 24 --hr-size 256 --lr 4e-5 --w-thin 0.0 --w-weak-edge 0.15

# ==============================================================================
# 2. Texelume Mini 1x v2 (Zero-Regression 70/30 Fine-Tune from Verified Mini v1)
#    Exports 5k / 10k / 15k candidates without touching verified Texelume-Mini-1x.pth!
# ==============================================================================
if [ ! -s "$EXP/Texelume-Mini-1x-v2-15k.pth" ]; then
  echo ">>> [START] mini_1x_v2 at $(date)"
  python3 "$CODE/train_mini_v2.py" \
    --init-weights "$EXP/Texelume-Mini-1x.pth" \
    --data-dir "$DATA" \
    --out-dir "$RUNS/mini_v2" \
    --export-dir "$EXP" \
    --steps 15000 --batch-size 24 --hr-size 256 --workers 10 \
    --lr 3e-5 --d-lr 1.5e-5 --w-gan 0.025 --w-color 0.25 --w-flat 0.20 --w-ldl 1.0 \
    --ema-decay 0.9995 --resume --log-every 200 --save-every 5000
  (cd "$EXP" && sha256sum *.pth > SHA256SUMS)
  echo ">>> [DONE] mini_1x_v2 at $(date)"
fi

echo "=== PRO_ANIME_V2_AND_MINIV2_COMPLETED at $(date) ==="
ls -lh "$EXP"
