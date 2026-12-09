#!/usr/bin/env bash
# ==============================================================================
# Q4ENGINE — Google Colab Auto-Engine Launcher (Basalt on G4 | llama.cpp on H100/A100/L4)
# Runs AtomicChat/Qwen4-35B-A3B-Uncensored at full 1M (1,048,576) native context:
#   - Blackwell sm_120 (Colab G4 RTX PRO 6000 96 GB) -> jesdga95/basalt (NVFP4 / MXFP8 + DFlash 2)
#   - Hopper/Ampere/Ada (Colab H100 80 GB, A100 40/80 GB, L4 24 GB) -> llama.cpp CUDA 12.8 (Q8_0 / AD-Q4_K_M / AD-IQ3_S)
# Serves OpenAI (/v1/chat/completions) & Anthropic (/v1/messages) APIs over loopback
# with optional hardened permanent Cloudflare Named Tunnel + mandatory Bearer API key.
# ==============================================================================
set -euo pipefail

ENGINE_MODE="${ENGINE_MODE:-auto}"               # auto | basalt | llama
PACK_FORMAT="${PACK_FORMAT:-nvfp4}"              # Basalt (G4): nvfp4 (~34.4 GB) | mxfp8 (~61.9 GB)
PLE_QUANT="${PLE_QUANT:-iq4_nl}"                 # Basalt (G4): iq4_nl | q8_0
GGUF_QUANT="${GGUF_QUANT:-auto}"                 # llama.cpp (H100/A100/L4): auto | Q8_0 | AD-Q6_K | AD-Q5_K_M | AD-Q4_K_M | AD-IQ4_XS | AD-IQ3_S
MODEL_ALIAS="${MODEL_ALIAS:-AtomicChat/Qwen4-35B-A3B-Uncensored}"
MAX_CONTEXT="${MAX_CONTEXT:-1048576}"            # full 1M (1,048,576) native context window
KV_CACHE="${KV_CACHE:-int8}"                     # Basalt: int8 | fp16 (mapped to q8_0 | f16 for llama.cpp)
PLE_IO="${PLE_IO:-ram}"                          # Basalt: ram | direct
VISION_MODE="${VISION_MODE:-dynamic}"            # dynamic | off
DRAFTER_MODE="${DRAFTER_MODE:-dflash2}"          # Basalt: dflash2 | mtp
SPEC_TOKENS="${SPEC_TOKENS:-8}"                  # Basalt: 0 disables speculation
MAX_RUNNING="${MAX_RUNNING:-4}"                  # Basalt concurrent slots
LLAMA_PARALLEL="${LLAMA_PARALLEL:-1}"            # llama-server slots (1 => full MAX_CONTEXT per session)
BASALT_HOST="${BASALT_HOST:-127.0.0.1}"          # always loopback; expose via SSH or Cloudflare Tunnel
BASALT_PORT="${BASALT_PORT:-8080}"
BASALT_API_KEY="${BASALT_API_KEY:-}"             # written to chmod 600 --api-key-file (never in ps aux)
CUSTOM_DOMAIN="${CUSTOM_DOMAIN:-}"               # e.g. q4.yourdomain.com (Basalt allowed-host)
CLOUDFLARE_TUNNEL_TOKEN="${CLOUDFLARE_TUNNEL_TOKEN:-}" # optional permanent Cloudflare Named Tunnel token
WORK_DIR="${WORK_DIR:-/content/q4engine-basalt}"
HF_REPO="${HF_REPO:-AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF}"
DRAFTER_REPO="${DRAFTER_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}"
BUILD_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --engine)      ENGINE_MODE="$2"; shift 2 ;;
    --pack)        PACK_FORMAT="$2"; shift 2 ;;
    --ple-q)       PLE_QUANT="$2"; shift 2 ;;
    --gguf-quant)  GGUF_QUANT="$2"; shift 2 ;;
    --alias)       MODEL_ALIAS="$2"; shift 2 ;;
    --max-context) MAX_CONTEXT="$2"; shift 2 ;;
    --kv)          KV_CACHE="$2"; shift 2 ;;
    --ple-io)      PLE_IO="$2"; shift 2 ;;
    --vision)      VISION_MODE="$2"; shift 2 ;;
    --max-running) MAX_RUNNING="$2"; shift 2 ;;
    --host)        BASALT_HOST="$2"; shift 2 ;;
    --port)        BASALT_PORT="$2"; shift 2 ;;
    --api-key)     BASALT_API_KEY="$2"; shift 2 ;;
    --domain)      CUSTOM_DOMAIN="$2"; shift 2 ;;
    --cf-token)    CLOUDFLARE_TUNNEL_TOKEN="$2"; shift 2 ;;
    --cache-dir)   PACK_CACHE_DIR="$2"; shift 2 ;;
    --build-only)  BUILD_ONLY=1; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: setup_basalt.sh [options]
  --engine auto|basalt|llama  Engine selection (default: auto -> basalt on G4 sm_120, llama.cpp on H100/A100/L4)
  --pack nvfp4|mxfp8          Basalt pack format on G4 (default: nvfp4 ~34.4 GB)
  --gguf-quant QUANT          GGUF quant for H100/A100/L4 (default: auto -> Q8_0 on 80GB, AD-Q4_K_M on 40GB, AD-IQ3_S on 24GB)
  --alias NAME                Served API model ID (default: AtomicChat/Qwen4-35B-A3B-Uncensored)
  --max-context N             Context window up to 1048576 (default: 1048576 / 1M)
  --kv int8|fp16              KV cache precision (default: int8 / q8_0)
  --vision dynamic|off        Enable vision projector / dynamic encoder (default: dynamic)
  --host IP                   Bind host (default: 127.0.0.1)
  --port N                    Bind port (default: 8080)
  --api-key KEY               Bearer API key (MANDATORY >=24 chars if using Cloudflare Tunnel)
  --domain HOSTNAME           Permanent Cloudflare domain (e.g. q4.example.com)
  --cf-token TOKEN            Cloudflare Named Tunnel token (prefer env CLOUDFLARE_TUNNEL_TOKEN)
  --build-only                Prepare engine & model cache without starting server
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

mkdir -p "$WORK_DIR"

echo "==> [1/5] Detecting NVIDIA GPU architecture & VRAM..."
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "Error: nvidia-smi not found. Select a GPU runtime (G4, H100, A100, or L4)." >&2
  exit 1
fi

GPU_INFO="$(nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader | head -n 1)"
GPU_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '[:space:]')"
GPU_VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
echo "    Detected GPU: $GPU_INFO (compute_cap=$GPU_CC, VRAM=${GPU_VRAM_MIB} MiB)"

if [[ "$ENGINE_MODE" == "auto" ]]; then
  if [[ "$GPU_CC" == 12.* ]]; then
    ENGINE_MODE="basalt"
    echo "    Selected engine: Basalt (native Blackwell sm_120)"
  else
    ENGINE_MODE="llama"
    echo "    Selected engine: llama.cpp CUDA 12.8 (Hopper/Ampere/Ada sm_${GPU_CC//./}; auto-switches to Basalt when on G4 sm_120)"
  fi
elif [[ "$ENGINE_MODE" == "basalt" && "$GPU_CC" != 12.* ]]; then
  echo "Error: --engine basalt requires Blackwell sm_120 (Colab G4), got compute_cap=$GPU_CC." >&2
  echo "       Use --engine auto (or --engine llama) for H100/A100/L4." >&2
  exit 1
fi

# Shared cleanup & optional permanent Cloudflare Named Tunnel helper
CF_PID=""
cleanup() {
  if [[ -n "$CF_PID" ]]; then
    kill "$CF_PID" 2>/dev/null || true
  fi
  rm -f "$WORK_DIR/.api_key"
}
trap cleanup EXIT INT TERM

start_cloudflare_named_tunnel() {
  if [[ -z "$CLOUDFLARE_TUNNEL_TOKEN" ]]; then
    return 0
  fi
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
}

write_api_key_file() {
  if [[ -n "$BASALT_API_KEY" ]]; then
    umask 077
    printf '%s\n' "$BASALT_API_KEY" > "$WORK_DIR/.api_key"
    chmod 600 "$WORK_DIR/.api_key"
  fi
}

# ==============================================================================
# ENGINE PATH A: llama.cpp CUDA 12.8 (Colab H100 80 GB, A100 40/80 GB, L4 24 GB)
# ==============================================================================
if [[ "$ENGINE_MODE" == "llama" ]]; then
  if [[ -z "${PACK_CACHE_DIR:-}" ]]; then
    if [[ -d "/content/drive/MyDrive" ]]; then
      PACK_CACHE_DIR="/content/drive/MyDrive/q4engine-gguf"
    else
      PACK_CACHE_DIR="/content/gguf-models"
    fi
  fi
  mkdir -p "$PACK_CACHE_DIR"

  # Auto-pick best quant & safe context cap for available VRAM
  if [[ "$GGUF_QUANT" == "auto" ]]; then
    if (( GPU_VRAM_MIB >= 70000 )); then
      GGUF_QUANT="Q8_0"       # 38.23 GB weights 100% in H100/A100-80GB VRAM + 21.76 GB PLE in RAM -> ~40 GB left for 1M ctx
    elif (( GPU_VRAM_MIB >= 35000 )); then
      GGUF_QUANT="AD-IQ4_XS"  # 22.63 GB (21.1 GiB) weights 100% in A100-40GB VRAM + 12.80 GB PLE in RAM -> ~18.9 GiB left for full 1M q8_0 KV + Vision (0/20 refusals)
    else
      GGUF_QUANT="AD-IQ3_S"   # 19.57 GB weights in L4-24GB VRAM + 11.52 GB PLE in RAM
      if (( MAX_CONTEXT > 262144 )); then
        MAX_CONTEXT=262144
      fi
    fi
  fi

  SHARD1="Qwen4-35B-A3B-Uncensored-${GGUF_QUANT}-00001-of-00002.gguf"
  SHARD2="Qwen4-35B-A3B-Uncensored-${GGUF_QUANT}-00002-of-00002.gguf"
  MMPROJ_FILE="mmproj-Qwen4-35B-A3B-BF16.gguf"

  echo "==> [2/5] Installing prebuilt llama.cpp (Ubuntu CUDA 12.8 x64)..."
  LLAMA_DIR="$WORK_DIR/llama-cpp"
  if [[ ! -x "$LLAMA_DIR/llama-server" ]]; then
    mkdir -p "$LLAMA_DIR"
    read -r LLAMA_URL CUDART_URL < <(python3 - <<'PY'
import json, urllib.request
req = urllib.request.Request(
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
    headers={"User-Agent": "q4engine-colab-setup"},
)
with urllib.request.urlopen(req, timeout=30) as r:
    rels = json.load(r)
for rel in rels:
    llama_u = cudart_u = ""
    for a in rel.get("assets", []):
        n = a["name"]
        if n.startswith("llama-") and n.endswith("-bin-ubuntu-cuda-12.8-x64.tar.gz"):
            llama_u = a["browser_download_url"]
        elif n.startswith("cudart-llama-") and n.endswith("-bin-ubuntu-cuda-12.8-x64.tar.gz"):
            cudart_u = a["browser_download_url"]
    if llama_u and cudart_u:
        print(llama_u, cudart_u)
        break
PY
)
    if [[ -z "${LLAMA_URL:-}" || -z "${CUDART_URL:-}" ]]; then
      echo "Error: could not locate prebuilt llama.cpp Ubuntu CUDA 12.8 release archive." >&2
      exit 1
    fi
    echo "    Downloading: $LLAMA_URL"
    curl -fL "$LLAMA_URL" -o "$WORK_DIR/llama-cuda.tar.gz"
    echo "    Downloading: $CUDART_URL"
    curl -fL "$CUDART_URL" -o "$WORK_DIR/cudart-cuda.tar.gz"
    tar -xzf "$WORK_DIR/llama-cuda.tar.gz" -C "$LLAMA_DIR"
    tar -xzf "$WORK_DIR/cudart-cuda.tar.gz" -C "$LLAMA_DIR"
    rm -f "$WORK_DIR/llama-cuda.tar.gz" "$WORK_DIR/cudart-cuda.tar.gz"
    # Normalize nested bin folder if tarball extracts into a subdirectory (e.g. llama-bXXXX/)
    FOUND_SRV="$(find "$LLAMA_DIR" -maxdepth 3 -type f -name llama-server | head -n 1)"
    if [[ -n "$FOUND_SRV" && "$(dirname "$FOUND_SRV")" != "$LLAMA_DIR" ]]; then
      BIN_SUBDIR="$(dirname "$FOUND_SRV")"
      mv -f "$BIN_SUBDIR"/* "$LLAMA_DIR"/
    fi
    chmod +x "$LLAMA_DIR/llama-server"
  fi

  echo "==> [3/5] Ensuring huggingface_hub CLI is installed..."
  python3 -m pip install -q --upgrade huggingface_hub
  HF_BIN="$(command -v hf || command -v huggingface-cli)"

  echo "==> [4/5] Preparing AtomicChat GGUF ($GGUF_QUANT) in $PACK_CACHE_DIR..."
  if [[ ! -f "$PACK_CACHE_DIR/$SHARD1" || ! -f "$PACK_CACHE_DIR/$SHARD2" ]]; then
    echo "    Downloading $SHARD1 + $SHARD2 from $HF_REPO..."
    "$HF_BIN" download "$HF_REPO" "$SHARD1" "$SHARD2" --local-dir "$PACK_CACHE_DIR"
  else
    echo "    Found cached GGUF shards in $PACK_CACHE_DIR (skipping download!)"
  fi

  MMPROJ_ARGS=()
  if [[ "$VISION_MODE" != "off" ]]; then
    if [[ ! -f "$PACK_CACHE_DIR/$MMPROJ_FILE" ]]; then
      echo "    Downloading vision projector $MMPROJ_FILE (0.90 GB)..."
      "$HF_BIN" download "$HF_REPO" "$MMPROJ_FILE" --local-dir "$PACK_CACHE_DIR"
    fi
    MMPROJ_ARGS=(--mmproj "$PACK_CACHE_DIR/$MMPROJ_FILE")
  fi

  if [[ "$BUILD_ONLY" == "1" ]]; then
    echo "Build complete! GGUF ready at: $PACK_CACHE_DIR/$SHARD1"
    exit 0
  fi

  echo "==> [5/5] Launching llama-server (CUDA 12.8) for $MODEL_ALIAS..."
  start_cloudflare_named_tunnel

  KV_TYPE="q8_0"
  if [[ "$KV_CACHE" == "fp16" || "$KV_CACHE" == "f16" ]]; then
    KV_TYPE="f16"
  fi

  LLAMA_ARGS=(
    -m "$PACK_CACHE_DIR/$SHARD1"
    --alias "$MODEL_ALIAS"
    --host "$BASALT_HOST"
    --port "$BASALT_PORT"
    -ngl 999
    -ot "per_layer_token_embd\.weight=CPU"
    -c "$MAX_CONTEXT"
    -np "$LLAMA_PARALLEL"
    -fa on
    -ctk "$KV_TYPE"
    -ctv "$KV_TYPE"
    --jinja
    --reasoning auto
    --reasoning-effort high
    --temp 0.6
    --top-p 0.95
    --top-k 20
    --no-warmup
  )
  if [[ ${#MMPROJ_ARGS[@]} -gt 0 ]]; then
    LLAMA_ARGS+=("${MMPROJ_ARGS[@]}")
  fi
  if [[ -n "$BASALT_API_KEY" ]]; then
    write_api_key_file
    LLAMA_ARGS+=(--api-key-file "$WORK_DIR/.api_key")
  fi

  echo "    Engine        : llama-server (CUDA 12.8, quant=${GGUF_QUANT}, PLE=CPU RAM, all experts=GPU VRAM)"
  echo "    Context       : ${MAX_CONTEXT} tokens (KV=${KV_TYPE}, slots=${LLAMA_PARALLEL})"
  echo "    Local Origin  : http://${BASALT_HOST}:${BASALT_PORT}"
  if [[ -n "$CUSTOM_DOMAIN" ]]; then
    echo "    Custom Domain : https://${CUSTOM_DOMAIN} (Bearer auth enabled)"
    echo "    OpenAI API    : https://${CUSTOM_DOMAIN}/v1/chat/completions"
    echo "    Anthropic API : https://${CUSTOM_DOMAIN}/v1/messages"
  else
    echo "    OpenAI API    : http://${BASALT_HOST}:${BASALT_PORT}/v1/chat/completions"
    echo "    Anthropic API : http://${BASALT_HOST}:${BASALT_PORT}/v1/messages"
  fi

  export LD_LIBRARY_PATH="${LLAMA_DIR}:${LD_LIBRARY_PATH:-}"
  "$LLAMA_DIR/llama-server" "${LLAMA_ARGS[@]}"
  exit $?
fi

# ==============================================================================
# ENGINE PATH B: jesdga95/basalt (Colab G4 RTX PRO 6000 Blackwell 96 GB, sm_120)
# ==============================================================================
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
mkdir -p "$PACK_CACHE_DIR"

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

start_cloudflare_named_tunnel

SERVE_ARGS=(serve --config "$WORK_DIR/basalt_config.json")
if [[ -n "$BASALT_API_KEY" ]]; then
  write_api_key_file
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
