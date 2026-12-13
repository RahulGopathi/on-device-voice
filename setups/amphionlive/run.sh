#!/bin/bash
# Download the models, build and install the app, copy the models to the iPhone and open it.
# Env: TEAM (Apple Developer team ID; default: from your Apple Development certificate), DEVICE (default: the one paired iPhone), BUNDLE_ID,
# MODELS (a folder with bundle/ and voice/ to use instead of downloading).
set -euo pipefail
cd "$(dirname "$0")"
BRAIN_REPO=RahulGopathi09/AmphionLive-1.0-1.7B-MLX-8bit
VOICE_REPO=mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit
VOICE_REV=08c72cad5e2fd0f41730c8bd1f28149585e46361

if [ -z "${TEAM:-}" ]; then
  TEAM=$(security find-certificate -c "Apple Development" -p 2>/dev/null | openssl x509 -noout -subject 2>/dev/null \
    | grep -oE "OU ?= ?[A-Z0-9]{10}" | grep -oE "[A-Z0-9]{10}$" || true)
  [ -n "$TEAM" ] || { echo "no Apple Development certificate found: sign in to Xcode (Settings > Accounts) or set TEAM"; exit 1; }
fi
BUNDLE_ID=${BUNDLE_ID:-dev.$(echo "$TEAM" | tr 'A-Z' 'a-z').amphionlive}
for t in xcodegen xcodebuild xcrun; do command -v $t >/dev/null || { echo "missing $t (see README)"; exit 1; }; done

if [ -z "${DEVICE:-}" ]; then
  j=$(mktemp); xcrun devicectl list devices --json-output "$j" >/dev/null 2>&1
  DEVICE=$(python3 - "$j" <<'PY'
import json, sys
d = [x["identifier"] for x in json.load(open(sys.argv[1]))["result"]["devices"]
     if x.get("hardwareProperties", {}).get("platform") == "iOS"
     and x.get("connectionProperties", {}).get("pairingState") == "paired"]
print(d[0] if len(d) == 1 else "")
PY
)
  rm -f "$j"
  [ -n "$DEVICE" ] || { echo "found no single paired iPhone: set DEVICE (xcrun devicectl list devices)"; exit 1; }
fi

MODELS=${MODELS:-models}
if [ "$MODELS" = models ]; then
  command -v hf >/dev/null || { echo "missing hf (pip install -U huggingface_hub)"; exit 1; }
  echo "1/4 Downloading the models (about 4.5 GB, only the first time)"
  hf download "$BRAIN_REPO" --local-dir models/bundle --quiet >/dev/null
  hf download "$VOICE_REPO" --revision "$VOICE_REV" --local-dir models/voice --quiet >/dev/null
fi
for f in bundle/thinker_mlx/model.safetensors bundle/encoder/ear_q8.safetensors voice/model.safetensors; do
  [ -f "$MODELS/$f" ] || { echo "missing $MODELS/$f"; exit 1; }
done

echo "2/4 Building the app"
xcodegen generate >/dev/null
xcodebuild -project AmphionLive.xcodeproj -scheme AmphionLive -configuration Release -destination "generic/platform=iOS" \
  -derivedDataPath build MTL_FAST_MATH=NO -allowProvisioningUpdates DEVELOPMENT_TEAM="$TEAM" APP_BUNDLE_ID="$BUNDLE_ID" \
  build 2>&1 | grep -E "error:|BUILD (SUCCEEDED|FAILED)"

echo "3/4 Installing it on the iPhone"
xcrun devicectl device install app --device "$DEVICE" build/Build/Products/Release-iphoneos/AmphionLive.app >/dev/null

echo "4/4 Copying the models to the iPhone (files already there are skipped)"
xcrun devicectl device copy to --device "$DEVICE" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
  --source "$MODELS" --destination Documents/ >/dev/null

xcrun devicectl device process launch --terminate-existing --device "$DEVICE" "$BUNDLE_ID" >/dev/null
echo "AmphionLive is open on the iPhone: allow the microphone, wait for \"Listening\", then talk."
