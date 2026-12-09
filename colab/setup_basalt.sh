#!/usr/bin/env bash
# ==============================================================================
# Q4ENGINE — Google Colab G4 (RTX PRO 6000 Blackwell 96 GB) + Basalt Setup
# Sets up jesdga95/basalt with AtomicChat/Qwen4-35B-A3B-Uncensored (NVFP4 or MXFP8),
# full 1M (1,048,576) native context, dynamic max_tokens clamping, and optional
# secure permanent Cloudflare Named Tunnel (custom domain + mandatory Bearer auth).
# ==============================================================================
set -euo pipefail

PACK_FORMAT="${PACK_FORMAT:-nvfp4}"              # nvfp4 (~34.4 GB, fast) | mxfp8 (~61.9 GB, near-BF16)
PLE_QUANT="${PLE_QUANT:-iq4_nl}"                 # iq4_nl | q8_0 (used for nvfp4; mxfp8 always uses q8_0)
MODEL_ALIAS="${MODEL_ALIAS:-AtomicChat/Qwen4-35B-A3B-Uncensored}"
MAX_CONTEXT="${MAX_CONTEXT:-1048576}"            # full 1M (1,048,576) native context window
KV_CACHE="${KV_CACHE:-int8}"                     # int8 (recommended: ~12 GB KV at 1M ctx) | fp16
PLE_IO="${PLE_IO:-ram}"                          # ram (fast on Colab high RAM) | direct (SSD)
VISION_MODE="${VISION_MODE:-dynamic}"            # dynamic | off
DRAFTER_MODE="${DRAFTER_MODE:-dflash2}"          # dflash2 | mtp
SPEC_TOKENS="${SPEC_TOKENS:-8}"                  # 0 disables speculation
MAX_RUNNING="${MAX_RUNNING:-4}"                  # parallel slots for OpenCode / Pi
BASALT_HOST="${BASALT_HOST:-127.0.0.1}"          # always loopback; expose via SSH or Cloudflare Tunnel
BASALT_PORT="${BASALT_PORT:-8080}"
BASALT_API_KEY="${BASALT_API_KEY:-}"             # written to chmod 600 --api-key-file (never in ps aux)
CUSTOM_DOMAIN="${CUSTOM_DOMAIN:-}"               # e.g. q4.yourdomain.com (added to Basalt allowed-host)
CLOUDFLARE_TUNNEL_TOKEN="${CLOUDFLARE_TUNNEL_TOKEN:-}" # optional permanent Cloudflare Named Tunnel token
WORK_DIR="${WORK_DIR:-/content/q4engine-basalt}"
HF_REPO="${HF_REPO:-AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF}"
DRAFTER_REPO="${DRAFTER_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}"
BUILD_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pack)          PACK_FORMAT="$2"; shift 2 ;;
    --ple-q)         PLE_QUANT="$2"; shift 2 ;;
    --alias)         MODEL_ALIAS="$2"; shift 2 ;;
    --max-context)   MAX_CONTEXT="$2"; shift 2 ;;
    --kv)            KV_CACHE="$2"; shift 2 ;;
    --ple-io)        PLE_IO="$2"; shift 2 ;;
    --vision)        VISION_MODE="$2"; shift 2 ;;
    --max-running)   MAX_RUNNING="$2"; shift 2 ;;
    --host)          BASALT_HOST="$2"; shift 2 ;;
    --port)          BASALT_PORT="$2"; shift 2 ;;
    --api-key)       BASALT_API_KEY="$2"; shift 2 ;;
    --domain)        CUSTOM_DOMAIN="$2"; shift 2 ;;
    --cf-token)      CLOUDFLARE_TUNNEL_TOKEN="$2"; shift 2 ;;
    --cache-dir)     PACK_CACHE_DIR="$2"; shift 2 ;;
    --build-only)    BUILD_ONLY=1; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: setup_basalt.sh [options]
  --pack nvfp4|mxfp8     Pack format (default: nvfp4 ~34.4 GB; mxfp8 ~61.9 GB)
  --ple-q iq4_nl|q8_0    PLE n-gram table quant for nvfp4 (default: iq4_nl)
  --alias NAME           Served API model ID (default: AtomicChat/Qwen4-35B-A3B-Uncensored)
  --max-context N        Context window up to 1048576 (default: 1048576 / 1M)
  --kv int8|fp16         KV cache precision (default: int8)
  --ple-io ram|direct    PLE table storage (default: ram)
  --vision dynamic|off   Vision encoder mode (default: dynamic)
  --max-running N        Concurrent request slots (default: 4)
  --host IP              Bind host (default: 127.0.0.1)
  --port N               Bind port (default: 8080)
  --api-key KEY          Bearer API key (MANDATORY >=24 chars if using Cloudflare Tunnel)
  --domain HOSTNAME      Permanent Cloudflare domain (e.g. q4.example.com) for Host-header allowlist
  --cf-token TOKEN       Cloudflare Named Tunnel token (prefer env CLOUDFLARE_TUNNEL_TOKEN)
  --cache-dir DIR        Directory to read/save built .basalt pack
  --build-only           Install Basalt & build/cache .basalt pack without starting server
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

# Strip scheme/path if user passed https://q4.example.com/
if [[ -n "$CUSTOM_DOMAIN" ]]; then
  CUSTOM_DOMAIN="${CUSTOM_DOMAIN#https://}"
  CUSTOM_DOMAIN="${CUSTOM_DOMAIN#http://}"
  CUSTOM_DOMAIN="${CUSTOM_DOMAIN%%/*}"
fi

# Security guardrail: refuse to expose a permanent Cloudflare Tunnel without a strong API key
if [[ -n "$CLOUDFLARE_TUNNEL_TOKEN" ]]; then
  if [[ ${#BASALT_API_KEY} -lt 24 ]]; then
    echo "Security error: CLOUDFLARE_TUNNEL_TOKEN is set, so BASALT_API_KEY (>= 24 chars) is REQUIRED." >&2
    echo "                Generate one with: python3 -c \"import secrets; print('q4-' + secrets.token_urlsafe(32))\"" >&2
    exit 1
  fi
fi

case "$PACK_FORMAT" in
  nvfp4) PACK_FILENAME="Qwen4-35B-A3B-Uncensored-NVFP4.basalt" ;;
  mxfp8) PACK_FILENAME="Qwen4-35B-A3B-Uncensored-MXFP8.basalt" ;;
  *)
    echo "Error: --pack must be 'nvfp4' or 'mxfp8' (got '$PACK_FORMAT')" >&2
    exit 2
    ;;
esac

if [[ -z "${PACK_CACHE_DIR:-}" ]]; then
  if [[ -d "/content/drive/MyDrive" ]]; then
    PACK_CACHE_DIR="/content/drive/MyDrive/q4engine-basalt"
  else
    PACK_CACHE_DIR="/content/basalt-packs"
  fi
fi

mkdir -p "$WORK_DIR" "$PACK_CACHE_DIR"

echo "==> [1/5] Checking NVIDIA GPU & Blackwell (sm_120) compatibility..."
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "Error: nvidia-smi not found. Provision a Google Colab G4 (RTX PRO 6000) runtime." >&2
  exit 1
fi

GPU_INFO="$(nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader | head -n 1)"
GPU_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '[:space:]')"
echo "    Detected GPU: $GPU_INFO"

if [[ "$GPU_CC" != 12.* ]]; then
  echo "Error: Basalt requires an NVIDIA Blackwell GPU (compute capability 12.0 / sm_120)." >&2
  echo "       Detected compute capability: $GPU_CC ($GPU_INFO)" >&2
  echo "       On Google Colab, select the G4 (NVIDIA RTX PRO 6000 Blackwell 96 GB) runtime." >&2
  exit 1
fi

echo "==> [2/5] Installing or building jesdga95/basalt..."
BASALT_DIR="$WORK_DIR/basalt"
BASALT_SRC="$WORK_DIR/basalt-src"

GLIBC_VER="$(ldd --version 2>&1 | head -n 1 | grep -oE '[0-9]+\.[0-9]+$' || echo "2.35")"
GLIBC_OK="$(python3 -c "v=tuple(map(int,'${GLIBC_VER}'.split('.'))); print(1 if v >= (2,38) else 0)")"
echo "    Host glibc: $GLIBC_VER (prebuilt archive compatible: $GLIBC_OK)"

if [[ ! -x "$BASALT_DIR/bin/basalt" ]]; then
  if [[ "$GLIBC_OK" == "1" ]]; then
    echo "    Fetching latest Basalt Linux x64 release archive..."
    ARCHIVE_URL="$(python3 - <<'PY'
import json, urllib.request
req = urllib.request.Request(
    "https://api.github.com/repos/jesdga95/basalt/releases/latest",
    headers={"User-Agent": "q4engine-colab-setup"},
)
with urllib.request.urlopen(req, timeout=30) as r:
    rel = json.load(r)
for asset in rel.get("assets", []):
    if asset["name"].endswith("-linux-x64.tar.gz"):
        print(asset["browser_download_url"])
        break
PY
)"
    if [[ -n "$ARCHIVE_URL" ]]; then
      mkdir -p "$BASALT_DIR"
      curl -fL "$ARCHIVE_URL" -o "$WORK_DIR/basalt-linux-x64.tar.gz"
      tar -xzf "$WORK_DIR/basalt-linux-x64.tar.gz" -C "$BASALT_DIR" --strip-components=1
      rm -f "$WORK_DIR/basalt-linux-x64.tar.gz"
    fi
  fi

  if [[ ! -x "$BASALT_DIR/bin/basalt" ]]; then
    echo "    Building Basalt from source (-DBASALT_MODELS=qwen4exp)..."
    if [[ ! -d "$BASALT_SRC/.git" ]]; then
      git clone --depth 1 https://github.com/jesdga95/basalt.git "$BASALT_SRC"
    fi
    if ! command -v ninja >/dev/null 2>&1; then
      apt-get update -qq && apt-get install -y -qq ninja-build cmake >/dev/null
    fi
    CXX_COMP="$(command -v g++-13 || command -v g++-14 || command -v g++)"
    C_COMP="$(command -v gcc-13 || command -v gcc-14 || command -v gcc)"
    cmake -S "$BASALT_SRC" -B "$BASALT_SRC/build" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER="$C_COMP" \
      -DCMAKE_CXX_COMPILER="$CXX_COMP" \
      -DBASALT_MODELS=qwen4exp
    cmake --build "$BASALT_SRC/build"
    ln -sfn "$BASALT_SRC" "$BASALT_DIR"
  fi
fi

echo "==> [3/5] Setting up Python environment for Basalt server & converter..."
PY_BIN="$(command -v python3.12 || command -v python3)"
if [[ ! -x "$BASALT_DIR/.venv/bin/python" ]]; then
  "$PY_BIN" -m venv "$BASALT_DIR/.venv"
fi
"$BASALT_DIR/.venv/bin/pip" install -q --upgrade pip
if [[ -f "$BASALT_DIR/requirements.txt" ]]; then
  "$BASALT_DIR/.venv/bin/pip" install -q -r "$BASALT_DIR/requirements.txt"
fi
"$BASALT_DIR/.venv/bin/pip" install -q huggingface_hub safetensors numpy

echo "==> [4/5] Preparing $PACK_FILENAME ($MODEL_ALIAS)..."
LOCAL_PACK="$WORK_DIR/$PACK_FILENAME"
CACHED_PACK="$PACK_CACHE_DIR/$PACK_FILENAME"

if [[ -f "$CACHED_PACK" ]]; then
  echo "    Found cached pack at $CACHED_PACK (skipping download & conversion!)"
  ACTIVE_PACK="$CACHED_PACK"
elif [[ -f "$LOCAL_PACK" ]]; then
  echo "    Found local pack at $LOCAL_PACK"
  ACTIVE_PACK="$LOCAL_PACK"
else
  CONVERT_PY="$BASALT_DIR/tools/convert/convert.py"
  if [[ ! -f "$CONVERT_PY" ]]; then
    if [[ ! -d "$BASALT_SRC/.git" ]]; then
      git clone --depth 1 https://github.com/jesdga95/basalt.git "$BASALT_SRC"
    fi
    CONVERT_PY="$BASALT_SRC/tools/convert/convert.py"
  fi

  HF_BIN="$BASALT_DIR/.venv/bin/hf"
  if [[ ! -x "$HF_BIN" ]]; then
    HF_BIN="$BASALT_DIR/.venv/bin/huggingface-cli"
  fi

  CKPT_ROOT="$WORK_DIR/hf-atomicchat"
  DRAFTER_DIR="$WORK_DIR/hf-dflash2"
  mkdir -p "$CKPT_ROOT" "$DRAFTER_DIR"

  echo "    Downloading DFlash 2 drafter ($DRAFTER_REPO)..."
  "$HF_BIN" download "$DRAFTER_REPO" --local-dir "$DRAFTER_DIR"

  if [[ "$PACK_FORMAT" == "nvfp4" ]]; then
    echo "    Downloading AtomicChat NVFP4 checkpoint (~46.9 GB from $HF_REPO/nvfp4)..."
    "$HF_BIN" download "$HF_REPO" --include "nvfp4/*" --local-dir "$CKPT_ROOT"
    CKPT_DIR="$CKPT_ROOT/nvfp4"

    echo "    [Convert 1/4] Packing calibrated NVFP4 routed experts + PLE ($PLE_QUANT) + vision + MTP..."
    "$BASALT_DIR/.venv/bin/python" "$CONVERT_PY" \
      --checkpoint "$CKPT_DIR" \
      --ple-q "$PLE_QUANT" \
      --out "$WORK_DIR/BASE.basalt"

    echo "    [Convert 2/4] Splicing int8 dense projections..."
    "$BASALT_DIR/.venv/bin/python" "$CONVERT_PY" \
      --checkpoint "$CKPT_DIR" \
      --dense-i8 only \
      --splice "$WORK_DIR/BASE.basalt" \
      --out "$WORK_DIR/I8.basalt"
    rm -f "$WORK_DIR/BASE.basalt"

    echo "    [Convert 3/4] Splicing int8 output head, FP8 hyper-connections, and DFlash 2 drafter..."
    "$BASALT_DIR/.venv/bin/python" "$CONVERT_PY" \
      --checkpoint "$CKPT_DIR" \
      --splice "$WORK_DIR/I8.basalt" \
      --head-i8 --hc-fp8 \
      --drafter "$DRAFTER_DIR" \
      --out "$WORK_DIR/HEAD.basalt"
    rm -f "$WORK_DIR/I8.basalt"

    echo "    [Convert 4/4] Finalizing single-copy pack -> $LOCAL_PACK..."
    "$BASALT_DIR/.venv/bin/python" "$CONVERT_PY" \
      --one-copy \
      --splice "$WORK_DIR/HEAD.basalt" \
      --out "$LOCAL_PACK"
    rm -f "$WORK_DIR/HEAD.basalt"
  else
    echo "    Downloading AtomicChat BF16 checkpoint (~113.7 GB from $HF_REPO/bf16)..."
    "$HF_BIN" download "$HF_REPO" --include "bf16/*" --local-dir "$CKPT_ROOT"
    CKPT_DIR="$CKPT_ROOT/bf16"

    echo "    [Convert 1/1] Building MXFP8 8-bit pack (MXFP8 experts + Q8_0 dense/PLE + DFlash 2) -> $LOCAL_PACK..."
    "$BASALT_DIR/.venv/bin/python" "$CONVERT_PY" \
      --checkpoint "$CKPT_DIR" \
      --experts-mxfp8 0-39 \
      --dense-q8-0 \
      --ple-q q8_0 \
      --head-i8 \
      --drafter "$DRAFTER_DIR" \
      --out "$LOCAL_PACK"
  fi

  rm -rf "$CKPT_ROOT" "$DRAFTER_DIR"

  if [[ "$PACK_CACHE_DIR" != "$WORK_DIR" ]]; then
    echo "    Caching pack to $CACHED_PACK for fast future startups..."
    cp -f "$LOCAL_PACK" "$CACHED_PACK"
    rm -f "$LOCAL_PACK"
    ACTIVE_PACK="$CACHED_PACK"
  else
    ACTIVE_PACK="$LOCAL_PACK"
  fi
fi

echo "==> [5/5] Writing Basalt v2 config ($WORK_DIR/basalt_config.json)..."
ALLOWED_HOST_JSON=""
if [[ -n "$CUSTOM_DOMAIN" ]]; then
  ALLOWED_HOST_JSON=",\n    \"allowed-host\": [\"${CUSTOM_DOMAIN}\"]"
fi

python3 - <<PY
import json
cfg = {
    "version": 2,
    "models": [
        {
            "alias": "${MODEL_ALIAS}",
            "model": "${ACTIVE_PACK}",
            "gpu": "0",
            "kv": "${KV_CACHE}",
            "max-context": int("${MAX_CONTEXT}"),
            "ple-io": "${PLE_IO}",
            "vision": "${VISION_MODE}",
            "drafter": "${DRAFTER_MODE}",
            "spec": int("${SPEC_TOKENS}"),
            "max-running": int("${MAX_RUNNING}"),
            "fit-max-tokens": True,
            "grammar": True,
            "answer-room": "auto",
            "thinking-loop-tokens": 256,
        }
    ],
    "engine": {
        "resident-experts": True,
        "vram-reserve-mib": 1024,
    },
    "server": {
        "host": "${BASALT_HOST}",
        "port": int("${BASALT_PORT}"),
    },
}
domain = "${CUSTOM_DOMAIN}".strip()
if domain:
    cfg["server"]["allowed-host"] = [domain]
with open("${WORK_DIR}/basalt_config.json", "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
PY

if [[ "$BUILD_ONLY" == "1" ]]; then
  echo "Build complete! Pack ready at: $ACTIVE_PACK"
  echo "Config written to: $WORK_DIR/basalt_config.json"
  exit 0
fi

# Start optional Cloudflare Named Tunnel (permanent custom domain, token via env only — never in argv)
CF_PID=""
cleanup() {
  if [[ -n "$CF_PID" ]]; then
    kill "$CF_PID" 2>/dev/null || true
  fi
  rm -f "$WORK_DIR/.api_key"
}
trap cleanup EXIT INT TERM

if [[ -n "$CLOUDFLARE_TUNNEL_TOKEN" ]]; then
  if ! command -v cloudflared >/dev/null 2>&1; then
    echo "    Installing cloudflared for permanent Cloudflare Named Tunnel..."
    curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
      -o /usr/local/bin/cloudflared
    chmod +x /usr/local/bin/cloudflared
  fi
  echo "    Starting Cloudflare Named Tunnel (outbound-only -> http://${BASALT_HOST}:${BASALT_PORT})..."
  TUNNEL_TOKEN="$CLOUDFLARE_TUNNEL_TOKEN" nohup cloudflared tunnel --no-autoupdate run \
    > "$WORK_DIR/cloudflared.log" 2>&1 < /dev/null &
  CF_PID=$!
fi

SERVE_ARGS=(serve --config "$WORK_DIR/basalt_config.json")
if [[ -n "$BASALT_API_KEY" ]]; then
  # Keep the API key out of `ps aux` via chmod 600 --api-key-file
  umask 077
  printf '%s\n' "$BASALT_API_KEY" > "$WORK_DIR/.api_key"
  chmod 600 "$WORK_DIR/.api_key"
  SERVE_ARGS+=(--api-key-file "$WORK_DIR/.api_key")
fi

echo "==> Starting Basalt server for ${MODEL_ALIAS} (max-context=${MAX_CONTEXT}, kv=${KV_CACHE}, fit-max-tokens=true)"
echo "    Local Origin  : http://${BASALT_HOST}:${BASALT_PORT}"
if [[ -n "$CUSTOM_DOMAIN" ]]; then
  echo "    Custom Domain : https://${CUSTOM_DOMAIN} (Host-header allowlist + Bearer auth enabled)"
  echo "    OpenAI API    : https://${CUSTOM_DOMAIN}/v1/chat/completions"
  echo "    Anthropic API : https://${CUSTOM_DOMAIN}/v1/messages"
else
  echo "    OpenAI API    : http://${BASALT_HOST}:${BASALT_PORT}/v1/chat/completions"
  echo "    Anthropic API : http://${BASALT_HOST}:${BASALT_PORT}/v1/messages"
fi

"$BASALT_DIR/bin/basalt" "${SERVE_ARGS[@]}"
