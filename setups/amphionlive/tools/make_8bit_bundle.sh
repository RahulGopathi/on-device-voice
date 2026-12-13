#!/bin/bash
# Build the 8-bit bundle the phone uses (what run.sh downloads): AmphionTeam's 4-bit MLX bundle with the Thinker
# re-quantized to 8-bit (affine, group 64) from the full-precision AmphionLive-1.0-1.7B by their own convert_thinker,
# and the ear quantized to 8-bit. Env: AMPHION_SRC (AmphionLive clone at ccd990a0, its mac/ requirements installed),
# BUNDLE_4BIT (AmphionLive-1.0-1.7B-MLX-4bit), FULL_1_7B (AmphionLive-1.0-1.7B). Usage: tools/make_8bit_bundle.sh <out>
set -euo pipefail
OUT=$(mkdir -p "${1:?usage: make_8bit_bundle.sh <out dir>}" && cd "$1" && pwd)
cd "$(dirname "$0")"
for f in "${BUNDLE_4BIT:?}"/*; do
  case $(basename "$f") in thinker_mlx|talker|talker_mlx|voices|encoder) ;; *) cp -RL "$f" "$OUT/" ;; esac
done
mkdir -p "$OUT/encoder"
for f in config.json processor_config.json mel_filters.npy; do cp -L "$BUNDLE_4BIT/encoder/$f" "$OUT/encoder/"; done
python - "${FULL_1_7B:?}" "$OUT" <<'PY'
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(os.environ["AMPHION_SRC"]) / "mac"))
from convert import convert_thinker
convert_thinker(Path(sys.argv[1]), Path(sys.argv[2]), bits=8, group_size=64)
PY
(cd QuantizeEar && xcodebuild -scheme QuantizeEar -destination 'platform=macOS' -derivedDataPath .build/dd -configuration Release build \
  | grep -E "error:|BUILD (SUCCEEDED|FAILED)")
QuantizeEar/.build/dd/Build/Products/Release/QuantizeEar "$BUNDLE_4BIT" "$OUT/encoder/ear_q8.safetensors"
