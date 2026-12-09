#!/usr/bin/env bash
# ==============================================================================
# Q4ENGINE — Local Colab CLI Launcher & Encrypted SSH Port Forwarder
# Uses official google-colab-cli (Linux / macOS / Windows WSL2) to:
#   1. Provision a Google Colab G4 (RTX PRO 6000 Blackwell 96 GB) runtime
#   2. Upload and start colab/setup_basalt.sh with AtomicChat Qwen4-35B-A3B-Uncensored
#   3. Forward Colab's 127.0.0.1:8080 -> local 127.0.0.1:8080 over Colab WebSocket-SSH
#      (zero public tunnel required; directly usable by OpenCode, Pi, and q4 --url)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="q4-basalt"
PACK_FORMAT="nvfp4"
MAX_CONTEXT="1048576"
PORT="8080"
MOUNT_DRIVE=0
TUNNEL_ONLY=0
STOP_SESSION=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    -s|--session)   SESSION="$2"; shift 2 ;;
    --pack)         PACK_FORMAT="$2"; shift 2 ;;
    --max-context)  MAX_CONTEXT="$2"; shift 2 ;;
    --port)         PORT="$2"; shift 2 ;;
    --drive)        MOUNT_DRIVE=1; shift ;;
    --tunnel-only)  TUNNEL_ONLY=1; shift ;;
    --stop)         STOP_SESSION=1; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: ./colab/connect_colab.sh [options]
  -s, --session NAME     Colab CLI session name (default: q4-basalt)
  --pack nvfp4|mxfp8     Basalt pack precision (default: nvfp4)
  --max-context N        Context length up to 1048576 (default: 524288)
  --port N               Local & remote HTTP port (default: 8080)
  --drive                Mount Google Drive (/content/drive) to cache built .basalt packs
  --tunnel-only          Only open SSH port forwarding to an already-running Basalt server
  --stop                 Stop the Colab G4 session immediately to stop CCU consumption
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

COLAB_BIN="$(command -v colab || true)"
if [[ -z "$COLAB_BIN" ]]; then
  echo "Error: 'colab' CLI not found on PATH." >&2
  echo "Install google-colab-cli first (Linux, macOS, or Windows WSL2):" >&2
  echo "  uv tool install google-colab-cli" >&2
  echo "  # or: pip install google-colab-cli" >&2
  exit 1
fi

if [[ "$STOP_SESSION" == "1" ]]; then
  echo "==> Stopping Colab session '$SESSION'..."
  "$COLAB_BIN" stop -s "$SESSION"
  exit 0
fi

if [[ "$TUNNEL_ONLY" == "0" ]]; then
  echo "==> Ensuring Colab G4 (RTX PRO 6000 Blackwell 96 GB) session '$SESSION'..."
  if ! "$COLAB_BIN" status -s "$SESSION" >/dev/null 2>&1; then
    "$COLAB_BIN" new -s "$SESSION" --gpu G4
  else
    echo "    Reusing active session '$SESSION'."
  fi

  if [[ "$MOUNT_DRIVE" == "1" ]]; then
    echo "==> Mounting Google Drive at /content/drive for persistent .basalt pack cache..."
    "$COLAB_BIN" drivemount -s "$SESSION"
  fi

  echo "==> Uploading setup_basalt.sh to /content/setup_basalt.sh..."
  "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/setup_basalt.sh" /content/setup_basalt.sh

  echo "==> Launching Basalt setup & server on Colab G4 (logs: /content/basalt.log)..."
  REMOTE_CMD="chmod +x /content/setup_basalt.sh && pkill -f '[b]asalt serve' 2>/dev/null || true; nohup env PACK_FORMAT=${PACK_FORMAT} MAX_CONTEXT=${MAX_CONTEXT} BASALT_PORT=${PORT} /content/setup_basalt.sh > /content/basalt.log 2>&1 < /dev/null &"
  "$COLAB_BIN" ssh -s "$SESSION" -- "$REMOTE_CMD"

  echo "==> Waiting for Basalt to load AtomicChat/Qwen4-35B-A3B-Uncensored..."
  echo "    (First-time pack build downloads & converts AtomicChat checkpoint; cached runs boot in <60s.)"
  echo "    Tail live remote logs anytime with: colab ssh -s ${SESSION} -- 'tail -f /content/basalt.log'"
  while true; do
    if "$COLAB_BIN" ssh -s "$SESSION" -- "curl -sf http://127.0.0.1:${PORT}/v1/models >/dev/null" 2>/dev/null; then
      break
    fi
    "$COLAB_BIN" ssh -s "$SESSION" -- "tail -n 3 /content/basalt.log 2>/dev/null || true" 2>/dev/null || true
    sleep 8
  done
  echo "==> Basalt is READY on Colab!"
fi

echo "==> Opening encrypted SSH local port forward: http://127.0.0.1:${PORT} -> Colab:${PORT}"
echo "    OpenCode / Pi baseURL : http://127.0.0.1:${PORT}/v1"
echo "    q4 Charm TUI          : q4 --url http://127.0.0.1:${PORT}"
echo "    Press Ctrl+C to close tunnel (run './colab/connect_colab.sh --stop -s ${SESSION}' when done to save CCUs)."

exec ssh -N \
  -L "127.0.0.1:${PORT}:127.0.0.1:${PORT}" \
  -o StrictHostKeyChecking=no \
  -o UserKnownHostsFile=/dev/null \
  -o ControlMaster=no \
  -o ControlPath=none \
  -o ServerAliveInterval=30 \
  -o "ProxyCommand=${COLAB_BIN} ssh --proxy-mode -s ${SESSION}" \
  root@colab
