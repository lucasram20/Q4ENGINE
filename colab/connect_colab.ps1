<#
.SYNOPSIS
    Q4ENGINE — Native Windows PowerShell Colab CLI Launcher & Encrypted SSH Port Forwarder.
.DESCRIPTION
    Uses official google-colab-cli (v0.8.1+) and Windows OpenSSH (ssh.exe) to:
      1. Provision/reuse a Google Colab G4 (RTX PRO 6000 Blackwell 96 GB) runtime
      2. Optionally mount Google Drive (/content/drive) to cache built .basalt packs
      3. Upload and run colab/setup_basalt.sh with AtomicChat/Qwen4-35B-A3B-Uncensored
      4. Forward Colab's 127.0.0.1:<Port> -> local 127.0.0.1:<Port> over Colab WebSocket-SSH
         (zero public tunnel required; directly usable by OpenCode, Pi, and q4 --url)
#>
[CmdletBinding()]
param(
    [string]$Session = "q4-basalt",
    [ValidateSet("G4", "H100", "A100", "L4")]
    [string]$Gpu = "G4",
    [ValidateSet("nvfp4", "mxfp8")]
    [string]$Pack = "nvfp4",
    [string]$GgufQuant = "auto",
    [int]$MaxContext = 1048576,
    [int]$Port = 8080,
    [string]$Domain = "",
    [string]$ApiKey = "",
    [string]$CfToken = "",
    [switch]$Drive,
    [switch]$TunnelOnly,
    [switch]$Stop
)

$ErrorActionPreference = "Stop"

$colabCmd = Get-Command colab -ErrorAction SilentlyContinue
if (-not $colabCmd) {
    Write-Error "colab CLI not found on PATH. Install with: uv tool install google-colab-cli"
    exit 1
}
$colabBin = $colabCmd.Source

if ($Stop) {
    Write-Host "==> Stopping Colab session '$Session'..." -ForegroundColor Cyan
    & $colabBin stop -s $Session
    exit $LASTEXITCODE
}

$sshCmd = Get-Command ssh -ErrorAction SilentlyContinue
if (-not $sshCmd) {
    Write-Error "OpenSSH client (ssh.exe) not found on PATH. Enable Windows OpenSSH Client optional feature."
    exit 1
}
$sshBin = $sshCmd.Source

# Ensure an SSH keypair exists for colab ssh (id_ed25519 default)
$sshDir = Join-Path $HOME ".ssh"
$edKey = Join-Path $sshDir "id_ed25519"
$ecdsaKey = Join-Path $sshDir "id_ecdsa"
if (-not (Test-Path "$edKey.pub") -and -not (Test-Path "$ecdsaKey.pub")) {
    Write-Host "==> No ~/.ssh/id_ed25519 key found; generating one for colab ssh..." -ForegroundColor Yellow
    if (-not (Test-Path $sshDir)) {
        New-Item -ItemType Directory -Path $sshDir -Force | Out-Null
    }
    $sshKeygen = (Get-Command ssh-keygen -ErrorAction SilentlyContinue).Source
    if (-not $sshKeygen) {
        Write-Error "ssh-keygen not found; create an SSH key (~/.ssh/id_ed25519) before connecting."
        exit 1
    }
    & $sshKeygen -t ed25519 -f $edKey -N '""' -q
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$setupScript = Join-Path $scriptDir "setup_basalt.sh"

if (-not $TunnelOnly) {
    Write-Host "==> Ensuring Colab $Gpu session '$Session'..." -ForegroundColor Cyan
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $colabBin status -s $Session *> $null
    $statusCode = $LASTEXITCODE
    $ErrorActionPreference = $prevEap

    if ($statusCode -ne 0) {
        & $colabBin new -s $Session --gpu $Gpu
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    } else {
        Write-Host "    Reusing active session '$Session'." -ForegroundColor Green
    }

    if ($Drive) {
        Write-Host "==> Mounting Google Drive at /content/drive for persistent .basalt pack cache..." -ForegroundColor Cyan
        & $colabBin drivemount -s $Session
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    }

    Write-Host "==> Uploading setup_basalt.sh to /content/setup_basalt.sh..." -ForegroundColor Cyan
    & $colabBin upload -s $Session $setupScript /content/setup_basalt.sh
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }

    if (-not $Domain)  { $Domain  = $env:CUSTOM_DOMAIN }
    if (-not $ApiKey)  { $ApiKey  = $env:BASALT_API_KEY }
    if (-not $CfToken) { $CfToken = $env:CLOUDFLARE_TUNNEL_TOKEN }

    if ($CfToken) {
        if (-not $ApiKey -or $ApiKey.Length -lt 24) {
            Write-Error "Security guardrail: -CfToken / CLOUDFLARE_TUNNEL_TOKEN requires -ApiKey / BASALT_API_KEY (>= 24 chars)."
            exit 1
        }
        if (-not $Domain) {
            Write-Error "Set -Domain / CUSTOM_DOMAIN (e.g. q4.yourdomain.com) so Basalt allows its Host header."
            exit 1
        }
        # Upload secrets in a chmod 600 env file so tokens never appear in remote shell argv/ps aux
        $tmpEnv = Join-Path $env:TEMP ("q4_basalt_env_" + [Guid]::NewGuid().ToString("N") + ".env")
        try {
            $envContent = @(
                "ENGINE_MODE=auto"
                "PACK_FORMAT=$Pack"
                "GGUF_QUANT=$GgufQuant"
                "MAX_CONTEXT=$MaxContext"
                "BASALT_PORT=$Port"
                "CUSTOM_DOMAIN=$Domain"
                "BASALT_API_KEY=$ApiKey"
                "CLOUDFLARE_TUNNEL_TOKEN=$CfToken"
            ) -join "`n"
            [System.IO.File]::WriteAllText($tmpEnv, $envContent + "`n", (New-Object System.Text.UTF8Encoding($false)))
            & $colabBin upload -s $Session $tmpEnv /content/.basalt.env
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        } finally {
            Remove-Item -Force -ErrorAction SilentlyContinue $tmpEnv
        }
        Write-Host "==> Launching Basalt + permanent Cloudflare Named Tunnel on Colab G4 (logs: /content/basalt.log)..." -ForegroundColor Cyan
        $remoteCmd = "chmod 600 /content/.basalt.env && sed -i 's/\r$//' /content/setup_basalt.sh && chmod +x /content/setup_basalt.sh && pkill -f '[b]asalt serve' 2>/dev/null || true; pkill -f '[l]lama-server' 2>/dev/null || true; pkill -f '[c]loudflared tunnel' 2>/dev/null || true; nohup bash -c 'set -a; source /content/.basalt.env; rm -f /content/.basalt.env; set +a; exec /content/setup_basalt.sh' > /content/basalt.log 2>&1 < /dev/null &"
    } else {
        Write-Host "==> Launching Q4ENGINE auto-engine setup & server on Colab $Gpu (logs: /content/basalt.log)..." -ForegroundColor Cyan
        $remoteCmd = "sed -i 's/\r$//' /content/setup_basalt.sh && chmod +x /content/setup_basalt.sh && pkill -f '[b]asalt serve' 2>/dev/null || true; pkill -f '[l]lama-server' 2>/dev/null || true; nohup env ENGINE_MODE=auto PACK_FORMAT=$Pack GGUF_QUANT=$GgufQuant MAX_CONTEXT=$MaxContext BASALT_PORT=$Port /content/setup_basalt.sh > /content/basalt.log 2>&1 < /dev/null &"
    }
    & $colabBin ssh -s $Session -- $remoteCmd
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }

    Write-Host "==> Waiting for Basalt to load AtomicChat/Qwen4-35B-A3B-Uncensored (1M context)..." -ForegroundColor Cyan
    Write-Host "    (First-time pack build downloads & converts AtomicChat checkpoint; cached runs boot in <60s.)"
    Write-Host "    Tail live remote logs in another terminal: colab ssh -s $Session -- 'tail -f /content/basalt.log'"
    while ($true) {
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        if ($ApiKey) {
            $probeCmd = "curl -sf -H ""Authorization: Bearer `$(cat /content/q4engine-basalt/.api_key 2>/dev/null)"" http://127.0.0.1:$Port/v1/models >/dev/null"
        } else {
            $probeCmd = "curl -sf http://127.0.0.1:$Port/v1/models >/dev/null"
        }
        & $colabBin ssh -s $Session -- $probeCmd *> $null
        $readyCode = $LASTEXITCODE
        $ErrorActionPreference = $prevEap

        if ($readyCode -eq 0) {
            break
        }
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        & $colabBin ssh -s $Session -- "tail -n 3 /content/basalt.log 2>/dev/null || true"
        $ErrorActionPreference = $prevEap
        Start-Sleep -Seconds 8
    }
    Write-Host "==> Basalt is READY on Colab!" -ForegroundColor Green

    if ($CfToken) {
        Write-Host ""
        Write-Host "==> Permanent Cloudflare Named Tunnel is ACTIVE!" -ForegroundColor Green
        Write-Host "    OpenAI Base URL     : https://$Domain/v1"
        Write-Host "    Anthropic Endpoint  : https://$Domain/v1/messages"
        Write-Host "    q4 Charm TUI        : q4 --url https://$Domain --api-key `$env:BASALT_API_KEY"
        Write-Host "    Stop VM when done   : .\colab\connect_colab.ps1 -Stop -Session $Session"
        exit 0
    }
}

Write-Host ""
Write-Host "==> Opening encrypted SSH local port forward: http://127.0.0.1:$Port -> Colab:$Port" -ForegroundColor Green
Write-Host "    OpenCode / Pi baseURL : http://127.0.0.1:$Port/v1"
Write-Host "    q4 Charm TUI          : q4 --url http://127.0.0.1:$Port"
Write-Host "    Press Ctrl+C to close tunnel (run '.\colab\connect_colab.ps1 -Stop -Session $Session' when done to save CCUs)."
Write-Host ""

$colabForward = $colabBin -replace '\\', '/'
$proxyArg = "ProxyCommand=`"$colabForward`" ssh --proxy-mode -s $Session"
$knownHosts = if ($sshBin -match "System32\\OpenSSH") { "NUL" } else { "/dev/null" }

& $sshBin -N `
    -L "127.0.0.1:${Port}:127.0.0.1:${Port}" `
    -o "StrictHostKeyChecking=no" `
    -o "UserKnownHostsFile=$knownHosts" `
    -o "ControlMaster=no" `
    -o "ControlPath=none" `
    -o "ServerAliveInterval=30" `
    -o $proxyArg `
    root@colab
