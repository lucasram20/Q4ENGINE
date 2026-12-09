# Q4ENGINE × Basalt on Google Colab (Ultra / G4 RTX PRO 6000)

Run **[AtomicChat/Qwen4-35B-A3B-Uncensored](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)** at full speed and long context on **Google Colab** using the **[Basalt](https://github.com/jesdga95/basalt)** inference engine, managed directly from your terminal via the official **[Google Colab CLI](https://github.com/googlecolab/google-colab-cli)** and connected to **OpenCode**, **Pi**, and the **`q4` Charm TUI**.

> **Zero engine reimplementation:** On Colab we run upstream `jesdga95/basalt` unmodified with a `.basalt` pack built directly from AtomicChat's uncensored Qwen4-35B-A3B safetensors (`nvfp4/` or `bf16/`) + RadixArk's DFlash 2 drafter.

---

## 1. Max Input & Output Tokens (`AtomicChat/Qwen4-35B-A3B-Uncensored`)

Verified directly from `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (`config.json` & `generation_config.json`):

| Specification | Value | Notes |
| --- | --- | --- |
| **Native Max Context Window (Input + Output)** | **`1,048,576` tokens (1M)** | `max_position_embeddings = 1048576` (30 Gated DeltaNet + 10 QSA Sparse Attention layers, `indexer_budget = 2048`) |
| **Max Output Tokens (Model Config)** | **Uncapped** (`max_context - prompt_tokens`) | `generation_config.json` sets no hard output ceiling (`eos_token_id: [248046, 248044]`, `temp=1.0`, `top_k=20`, `top_p=0.95`) |
| **Recommended Colab G4 (96 GB) Setting** | **`524,288` context / `65,536` max output** | Configurable up to full `1,048,576` context via `MAX_CONTEXT=1048576` with `--kv int8` |
| **Vision Input Budget (Basalt `--vision dynamic`)** | Up to **`16,384`** image tokens / **`262,144`** video tokens | Borrows expert cache slots only while encoding; zero idle VRAM overhead |
| **Local 4 GB VRAM (`q4engine`) Setting** | `8,192` (`fast-2bit`) / `16,384` (`quality-3bit`) | Bounded by 4 GB VRAM + 16 GB RAM budget |

---

## 2. Google Colab GPUs & 2,000 CCU Ultra Budget

**Critical Basalt hardware requirement:** `jesdga95/basalt` is built specifically for **NVIDIA Blackwell (`sm_120` / `sm_121`)**. On Google Colab, **G4 (NVIDIA RTX PRO 6000 Blackwell, 96 GB VRAM)** is the exact GPU built for Basalt:

| Colab GPU | Architecture | VRAM | Basalt Compatible? | Approx. Burn Rate | ~Hours on 2,000 CCUs | Recommended Pack |
| --- | --- | --- | --- | --- | --- | --- |
| **G4 — RTX PRO 6000** *(Best)* | **Blackwell (`sm_120`)** | **96 GB GDDR7** | **Yes (Native)** | ~6.4–10.0 CCU/hr | **~200–310 hrs** | `NVFP4` (~34.4 GB) or `MXFP8` (~61.9 GB) — **100% in VRAM!** |
| **H100** | Hopper (`sm_90`) | 80 GB HBM3 | No (not Blackwell) | ~14.0–18.0 CCU/hr | ~110–140 hrs | Requires vLLM/SGLang instead of Basalt |
| **A100** | Ampere (`sm_80`) | 80 GB HBM2e | No (not Blackwell) | ~6.8–8.9 CCU/hr | ~225–290 hrs | Requires vLLM/SGLang instead of Basalt |
| **L4** | Ada (`sm_89`) | 24 GB GDDR6 | No (not Blackwell) | ~1.5–2.1 CCU/hr | ~950–1,300 hrs | Budget fallback with llama.cpp |
| **T4** | Turing (`sm_75`) | 16 GB GDDR6 | No (not Blackwell) | ~1.0–1.6 CCU/hr | ~1,250–2,000 hrs | Too small for full Qwen4-35B |

### NVFP4 vs. MXFP8 Pack Choices on G4 (96 GB)

| Pack (`--pack`) | Source Checkpoint | Final `.basalt` Size | Free VRAM Headroom on G4 | Best For |
| --- | --- | --- | --- | --- |
| **`nvfp4`** *(Default)* | `AtomicChat/.../nvfp4/` (46.9 GB) | **~34.4 GB** | **~60 GB** (fits 512K–1M KV + 4 parallel slots + Vision) | Fastest first-time build (keeps AtomicChat's calibrated NVFP4 scales), highest tok/s, OpenCode/Pi daily coding |
| **`mxfp8`** | `AtomicChat/.../bf16/` (113.7 GB) | **~61.9 GB** | **~32 GB** (fits 262K–512K KV) | Maximum near-BF16 precision (MXFP8 experts + Q8_0 dense & PLE) |

> **Tip (One-Time Build + Google Drive Cache):** Pass `--drive` to cache the `.basalt` pack in `/content/drive/MyDrive/q4engine-basalt/`. Every future Colab G4 session skips conversion and boots in under 60 seconds!

---

## 3. Quick Start via Official Google Colab CLI (Recommended)

The official **[`google-colab-cli`](https://github.com/googlecolab/google-colab-cli)** logs into your Google Colab Ultra account via OAuth2, spins up a **G4** runtime from your terminal, and tunnels `127.0.0.1:8080` directly over encrypted Colab WebSocket-SSH — **no ngrok or public Cloudflare tunnel required**.

> **Windows PowerShell supported:** `google-colab-cli` v0.8.1+ runs natively in Windows PowerShell with Windows OpenSSH (`ssh.exe`), or in WSL2 / Linux / macOS.

### Step 1 — Install / Upgrade `google-colab-cli` and Login (Ultra Account)

```powershell
# Install (or upgrade from <=0.7.5 to 0.8.1+ for `colab logout` and Colab SSH fixes):
uv tool install google-colab-cli
uv tool upgrade google-colab-cli

# Switch accounts (if logged into another Google account):
colab logout

# Opens your browser for OAuth2 login to your Google Colab Ultra account and starts a G4 GPU:
colab new -s q4-basalt --gpu G4
colab status -s q4-basalt
colab usage
```

### Step 2 — Launch Basalt + AtomicChat Uncensored & Open Local Port Forward

From the root of your `Q4ENGINE` clone:

**Windows PowerShell:**
```powershell
# Default: NVFP4 (~34.4 GB pack), 512K context, Google Drive pack cache:
.\colab\connect_colab.ps1 -Drive

# Or for 1M full context:
.\colab\connect_colab.ps1 -Drive -MaxContext 1048576

# Or for maximum near-BF16 MXFP8 (~61.9 GB pack):
.\colab\connect_colab.ps1 -Drive -Pack mxfp8 -MaxContext 262144
```

**Linux / macOS / WSL2:**
```bash
./colab/connect_colab.sh --drive
```

What the launcher does automatically:
1. Reuses or creates Colab session `q4-basalt` on `--gpu G4`.
2. Mounts Google Drive (`-Drive` / `--drive`) so built `.basalt` packs persist across sessions.
3. Uploads and executes `colab/setup_basalt.sh` on the G4 VM (installs/builds `jesdga95/basalt`, packs `AtomicChat/Qwen4-35B-A3B-Uncensored` + DFlash 2 if not cached, and starts `bin/basalt serve`).
4. Opens encrypted SSH local port forwarding (`127.0.0.1:8080 -> Colab:8080`).

### Step 3 — Stop the Runtime When Done (Save CCUs!)

```powershell
.\colab\connect_colab.ps1 -Stop
# or directly:
colab stop -s q4-basalt
```

---

## 4. Alternative: Browser Colab Notebook (No WSL / CLI Needed)

If you prefer launching from the Colab web UI:
1. Upload or open [`colab/qwen4_basalt_colab.ipynb`](qwen4_basalt_colab.ipynb) in Google Colab.
2. Select **Runtime → Change runtime type → G4 (RTX PRO 6000)**.
3. Run cells 1–4. Cell 4 prints your temporary `https://....trycloudflare.com` URL and generated `BASALT_API_KEY` Bearer token.

---

## 5. Connecting OpenCode, Pi, and `q4` TUI

Basalt exposes both **OpenAI** (`/v1/chat/completions`, `/v1/models`, `/v1/responses`) and **Anthropic** (`/v1/messages`) APIs under the model ID **`AtomicChat/Qwen4-35B-A3B-Uncensored`**.

### OpenCode (`opencode.json`)

Copy [`colab/clients/opencode.json`](clients/opencode.json) to your project root (or `~/.config/opencode/opencode.json`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "q4engine-colab": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Q4ENGINE Colab (Basalt G4)",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "{env:BASALT_API_KEY}"
      },
      "models": {
        "AtomicChat/Qwen4-35B-A3B-Uncensored": {
          "name": "Qwen4-35B-A3B-Uncensored (Basalt NVFP4)",
          "tool_call": true,
          "reasoning": true,
          "limit": {
            "context": 524288,
            "output": 65536
          }
        }
      }
    }
  },
  "model": "q4engine-colab/AtomicChat/Qwen4-35B-A3B-Uncensored"
}
```

> Using the browser Cloudflare tunnel? Replace `http://127.0.0.1:8080/v1` with `https://<your-tunnel>.trycloudflare.com/v1` and set `BASALT_API_KEY` in your shell. For SSH local forwarding (`connect_colab.sh`), set `BASALT_API_KEY=local-colab-ssh`.

### Pi Coding Agent (`~/.pi/agent/models.json`)

Copy or merge [`colab/clients/pi-models.json`](clients/pi-models.json) into `~/.pi/agent/models.json` (on Windows: `%USERPROFILE%\.pi\agent\models.json`):

```json
{
  "providers": {
    "q4engine-colab": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "local-colab-ssh",
      "models": [
        {
          "id": "AtomicChat/Qwen4-35B-A3B-Uncensored",
          "name": "Qwen4-35B-A3B-Uncensored (Basalt G4)",
          "api": "openai-completions",
          "provider": "q4engine-colab",
          "reasoning": true,
          "input": ["text", "image"],
          "contextWindow": 524288,
          "maxTokens": 65536
        }
      ]
    }
  }
}
```

Then select the model in Pi with `/model` → `q4engine-colab / AtomicChat/Qwen4-35B-A3B-Uncensored`.

### `q4` Charm TUI (`q4 --url`)

Attach the `Q4ENGINE` Charm Bracelet TUI directly to your Colab Basalt server (automatically detects and displays `AtomicChat/Qwen4-35B-A3B-Uncensored` from `GET /v1/models`):

```powershell
# Over Colab CLI SSH tunnel (no API key required):
q4 --url http://127.0.0.1:8080

# Over Cloudflare Quick Tunnel (with Bearer API key):
q4 --url https://<your-tunnel>.trycloudflare.com --api-key <BASALT_API_KEY>
```

---

## 6. Files on `feat/colab-basalt`

| File | Purpose |
| --- | --- |
| [`colab/setup_basalt.sh`](setup_basalt.sh) | Installs/builds `jesdga95/basalt` on Colab G4, packs `AtomicChat/Qwen4-35B-A3B-Uncensored` (`nvfp4` or `mxfp8`) + DFlash 2, caches to Drive, and launches `basalt serve` |
| [`colab/connect_colab.ps1`](connect_colab.ps1) | Native Windows PowerShell `google-colab-cli` launcher + encrypted OpenSSH `-L 8080:127.0.0.1:8080` tunnel |
| [`colab/connect_colab.sh`](connect_colab.sh) | Linux/macOS/WSL2 `google-colab-cli` launcher + encrypted OpenSSH `-L 8080:127.0.0.1:8080` tunnel |
| [`colab/qwen4_basalt_colab.ipynb`](qwen4_basalt_colab.ipynb) | Browser-ready Google Colab G4 notebook with Drive caching + optional `cloudflared` quick tunnel |
| [`colab/basalt_config.template.json`](basalt_config.template.json) | Reference Basalt v2 server config tuned for G4 96 GB |
| [`colab/clients/opencode.json`](clients/opencode.json) | Ready-to-use OpenCode provider config |
| [`colab/clients/pi-models.json`](clients/pi-models.json) | Ready-to-use Pi Coding Agent provider config |
