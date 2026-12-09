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
| **Recommended Colab G4 (96 GB) Setting** | **`1,048,576` (1M) context / dynamic max output** | `int8` KV (~12 GB at 1M ctx) + `fit-max-tokens: true` (output dynamically fills remaining context; client templates default to `131,072`) |
| **Vision Input Budget (Basalt `--vision dynamic`)** | Up to **`16,384`** image tokens / **`262,144`** video tokens | Borrows expert cache slots only while encoding; zero idle VRAM overhead |
| **Local 4 GB VRAM (`q4engine`) Setting** | `8,192` (`fast-2bit`) / `16,384` (`quality-3bit`) | Bounded by 4 GB VRAM + 16 GB RAM budget |

---

## 2. Google Colab GPUs & 2,000 CCU Ultra Budget

**Critical Basalt hardware requirement:** `jesdga95/basalt` is built specifically for **NVIDIA Blackwell (`sm_120` / `sm_121`)**. On Google Colab, **G4 (NVIDIA RTX PRO 6000 Blackwell, 96 GB VRAM)** is the exact GPU built for Basalt:

| Colab GPU | Architecture | VRAM | Auto-Selected Engine | Approx. Burn Rate | ~Hours on 2,500 CCUs | Auto-Selected Quant & Context |
| --- | --- | --- | --- | --- | --- | --- |
| **G4 — RTX PRO 6000** *(Best)* | **Blackwell (`sm_120`)** | **96 GB GDDR7** | **Basalt** (native) | ~6.4–10.0 CCU/hr | **~250–390 hrs** | `NVFP4` (~34.4 GB) or `MXFP8` (~61.9 GB) + DFlash 2 + **1M ctx** |
| **H100** | Hopper (`sm_90`) | 80 GB HBM3 | **`llama-server` (CUDA 12.8)** | ~14.0–20.0 CCU/hr | ~125–175 hrs | **`Q8_0`** (38.2 GB in VRAM + 21.8 GB PLE in RAM) + Vision + **1M ctx** |
| **A100 (40 GB)** *(Widely Available)* | Ampere (`sm_80`) | 40 GB HBM2e | **`llama-server` (CUDA 12.8)** | ~9.6 CCU/hr | **~260 hrs** | **`AD-IQ4_XS`** (21.1 GiB in VRAM + 12.8 GB PLE in RAM, 0/20 refusals) + Vision + **full 1M ctx** |
| **L4** *(Budget)* | Ada (`sm_89`) | 24 GB GDDR6 | **`llama-server` (CUDA 12.8)** | ~2.0–4.8 CCU/hr | ~520–1,250 hrs | **`AD-IQ3_S`** (19.6 GB in VRAM + 11.5 GB PLE in RAM) + **262K ctx** |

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

## 4. Permanent Custom Domain with Cloudflare Named Tunnel (Hardened Security)

Instead of getting a new temporary `trycloudflare.com` URL on every Colab session, you can bind a **permanent subdomain** (e.g. `https://q4.yourdomain.com`) via a free **Cloudflare Named Tunnel** with defense-in-depth security:

### Security Architecture (4 Layers)
1. **Loopback-only origin:** Basalt binds strictly to `127.0.0.1:8080` on Colab (zero public/inbound ports opened).
2. **Mandatory Bearer API Key (`--api-key-file`):** `setup_basalt.sh` **refuses to start** a Cloudflare Tunnel unless `BASALT_API_KEY` is at least 24 characters long, stores it in a `chmod 600` file (hidden from `ps aux`), and Basalt enforces constant-time key verification on every `/v1/*` request (`Authorization: Bearer` or `x-api-key`).
3. **Strict `Host` Header Allowlist (`allowed-host`):** Basalt only accepts requests matching your exact `CUSTOM_DOMAIN` (blocking Host-header spoofing and DNS rebinding).
4. **Cloudflare Zero Trust Edge Protection (Recommended):** Add a Cloudflare **WAF Rate Limit** or **Zero Trust Access Policy / Service Token** on `q4.yourdomain.com` so unauthenticated scanners are blocked at Cloudflare's edge before ever reaching Colab.

### One-Time Cloudflare Setup (2 Minutes)
1. In the **Cloudflare Zero Trust Dashboard** → **Networks → Tunnels → Create a tunnel → Cloudflared**, name it `q4engine-colab`, and copy the tunnel token (`eyJ...`).
2. Under the tunnel's **Public Hostname** tab, add:
   - **Subdomain / Domain:** `q4.yourdomain.com`
   - **Service Type:** `HTTP`
   - **URL:** `127.0.0.1:8080`
3. Generate a strong Bearer API key locally:
   ```powershell
   python -c "import secrets; print('q4-' + secrets.token_urlsafe(32))"
   ```
4. Store these three values in **Google Colab Secrets** (left sidebar key icon, toggle **Notebook access** ON) — **never commit them to git**:
   - `BASALT_API_KEY` = your generated key (`q4-...`)
   - `CLOUDFLARE_TUNNEL_TOKEN` = your tunnel token (`eyJ...`)
   - `CUSTOM_DOMAIN` = `q4.yourdomain.com`

### Launch (Browser Colab Notebook or CLI)
- **Browser Colab Notebook:** Upload or open [`colab/qwen4_basalt_colab.ipynb`](qwen4_basalt_colab.ipynb) with **Runtime → G4 (RTX PRO 6000)** and run cells 1–4.
- **PowerShell CLI (with Colab G4):**
  ```powershell
  $env:CUSTOM_DOMAIN = "q4.yourdomain.com"
  $env:BASALT_API_KEY = "q4-..."
  $env:CLOUDFLARE_TUNNEL_TOKEN = "eyJ..."
  .\colab\connect_colab.ps1 -Drive
  ```

---

## 5. Connecting OpenCode, Pi, and `q4` TUI

Basalt exposes both **OpenAI** (`/v1/chat/completions`, `/v1/models`, `/v1/responses`) and **Anthropic** (`/v1/messages`) APIs under the model ID **`AtomicChat/Qwen4-35B-A3B-Uncensored`** with native `x-opencode-session-id` / `x-session-id` prefix-cache slot routing.

### OpenCode (`opencode.json`)

Copy [`colab/clients/opencode.json`](clients/opencode.json) to your project root (or `%USERPROFILE%\.config\opencode\opencode.json`), replace `q4.example.com` with your permanent domain (or `http://127.0.0.1:8080` if using SSH forwarding), set `$env:BASALT_API_KEY`, and launch `opencode`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "q4engine-colab": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Q4ENGINE Colab (Basalt G4 1M)",
      "options": {
        "baseURL": "https://q4.example.com/v1",
        "apiKey": "{env:BASALT_API_KEY}"
      },
      "models": {
        "AtomicChat/Qwen4-35B-A3B-Uncensored": {
          "name": "Qwen4-35B-A3B-Uncensored (Basalt NVFP4 · 1M ctx)",
          "tool_call": true,
          "reasoning": true,
          "limit": {
            "context": 1048576,
            "output": 131072
          }
        }
      }
    }
  },
  "model": "q4engine-colab/AtomicChat/Qwen4-35B-A3B-Uncensored"
}
```

### Pi Coding Agent (`~/.pi/agent/models.json`)

Copy or merge [`colab/clients/pi-models.json`](clients/pi-models.json) into `%USERPROFILE%\.pi\agent\models.json` (or `~/.pi/agent/models.json`), replace `q4.example.com` with your domain, set `$env:BASALT_API_KEY`, and pick `/model` → `q4engine-colab / AtomicChat/Qwen4-35B-A3B-Uncensored`.

### `q4` Charm TUI (`q4 --url`)

```powershell
# Over your permanent Cloudflare domain (reads Q4_API_KEY or --api-key):
q4 --url https://q4.yourdomain.com --api-key $env:BASALT_API_KEY

# Or over Colab CLI SSH local port forwarding:
q4 --url http://127.0.0.1:8080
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
