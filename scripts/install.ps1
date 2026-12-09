<#
.SYNOPSIS
    Installs q4engine.exe and q4.exe (Charm TUI) into <repo>\bin, sets Q4ENGINE_HOME,
    and idempotently adds <repo>\bin to the User PATH.

.PARAMETER SkipBuild
    Skip C++ and Go builds; copy existing build\Release\q4engine.exe (if present)
    and update environment variables.

.PARAMETER Rebuild
    Force rebuilding build\Release\q4engine.exe and bin\q4.exe even if already built.

.PARAMETER NoPath
    Skip modifying User PATH (still installs binaries into bin\ and sets Q4ENGINE_HOME).

.PARAMETER CudaArch
    CUDA compute capability passed to CMake when configuring a fresh build\ directory
    (default: 86 for RTX 30-series; use 75, 86, 89, or 120).
#>
[CmdletBinding()]
param(
    [switch]$SkipBuild,
    [switch]$Rebuild,
    [switch]$NoPath,
    [string]$CudaArch = '86'
)

$ErrorActionPreference = 'Stop'

function Add-DirToPathString {
    param(
        [string]$PathValue,
        [string]$Directory
    )

    $normalizedTarget = $Directory.Trim().TrimEnd('\')
    $entries = New-Object 'System.Collections.Generic.List[string]'
    $alreadyPresent = $false

    if (-not [string]::IsNullOrWhiteSpace($PathValue)) {
        foreach ($segment in ($PathValue -split ';')) {
            if ([string]::IsNullOrWhiteSpace($segment)) {
                continue
            }
            $entries.Add($segment)
            if ([string]::Equals($segment.Trim().TrimEnd('\'), $normalizedTarget, [System.StringComparison]::OrdinalIgnoreCase)) {
                $alreadyPresent = $true
            }
        }
    }

    if (-not $alreadyPresent) {
        $entries.Add($normalizedTarget)
    }

    return [PSCustomObject]@{
        AlreadyPresent = $alreadyPresent
        UpdatedPath    = ($entries.ToArray() -join ';')
    }
}

$RepoRoot = (Resolve-Path -LiteralPath (Split-Path -Parent $PSScriptRoot)).Path.TrimEnd('\')
$BuildDir = Join-Path $RepoRoot 'build'
$EngineBuildExe = Join-Path $BuildDir 'Release\q4engine.exe'
$TuiDir = Join-Path $RepoRoot 'tui'
$BinDir = Join-Path $RepoRoot 'bin'
$InstalledEngineExe = Join-Path $BinDir 'q4engine.exe'
$InstalledTuiExe = Join-Path $BinDir 'q4.exe'

New-Item -ItemType Directory -Path $BinDir -Force | Out-Null

Write-Host "==> q4engine installer (RepoRoot: $RepoRoot)" -ForegroundColor Cyan

if (-not $SkipBuild) {
    $cmakeCache = Join-Path $BuildDir 'CMakeCache.txt'
    $needsEngineBuild = $Rebuild -or (-not (Test-Path -LiteralPath $EngineBuildExe -PathType Leaf))

    if ($needsEngineBuild) {
        if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
            throw "cmake not found on PATH. Install CMake 3.24+ or run with -SkipBuild if build\Release\q4engine.exe already exists."
        }

        if ((-not (Test-Path -LiteralPath $cmakeCache -PathType Leaf)) -or $PSBoundParameters.ContainsKey('CudaArch')) {
            Write-Host "==> Configuring CMake (MSVC 2022 + CUDA sm_$CudaArch)..." -ForegroundColor Yellow
            & cmake -B $BuildDir -S $RepoRoot -G "Visual Studio 17 2022" -A x64 "-DCMAKE_CUDA_ARCHITECTURES=$CudaArch"
            if ($LASTEXITCODE -ne 0) {
                throw "CMake configure failed with exit code $LASTEXITCODE"
            }
        }

        Write-Host "==> Building q4engine.exe (Release)..." -ForegroundColor Yellow
        & cmake --build $BuildDir --config Release --target q4engine --parallel
        if ($LASTEXITCODE -ne 0) {
            throw "CMake build failed with exit code $LASTEXITCODE"
        }
    }
    else {
        Write-Host "==> Using existing $EngineBuildExe (pass -Rebuild to recompile C++ engine)." -ForegroundColor DarkGray
    }

    if (-not (Test-Path -LiteralPath (Join-Path $TuiDir 'go.mod') -PathType Leaf)) {
        throw "Go TUI module not found at $TuiDir\go.mod."
    }
    if (-not (Get-Command go -ErrorAction SilentlyContinue)) {
        throw "Go toolchain not found on PATH. Install Go 1.24+ (https://go.dev/dl/) or run with -SkipBuild."
    }

    Write-Host "==> Building Charm TUI -> $InstalledTuiExe" -ForegroundColor Yellow
    Push-Location $TuiDir
    try {
        & go build -o $InstalledTuiExe .
        if ($LASTEXITCODE -ne 0) {
            throw "go build failed with exit code $LASTEXITCODE"
        }
    }
    finally {
        Pop-Location
    }
}
else {
    Write-Host "==> -SkipBuild specified: skipping C++ and Go compilation." -ForegroundColor DarkGray
}

if (-not (Test-Path -LiteralPath $EngineBuildExe -PathType Leaf)) {
    throw "Missing $EngineBuildExe. Run without -SkipBuild to compile q4engine.exe."
}

Write-Host "==> Copying q4engine.exe -> $InstalledEngineExe" -ForegroundColor Yellow
Copy-Item -LiteralPath $EngineBuildExe -Destination $InstalledEngineExe -Force

if (-not (Test-Path -LiteralPath $InstalledTuiExe -PathType Leaf)) {
    Write-Warning "bin\q4.exe is not present. Run without -SkipBuild to build the Charm TUI."
}

Write-Host "==> Setting User environment variable Q4ENGINE_HOME=$RepoRoot" -ForegroundColor Yellow
[Environment]::SetEnvironmentVariable('Q4ENGINE_HOME', $RepoRoot, 'User')
$env:Q4ENGINE_HOME = $RepoRoot

$pathStatus = 'Skipped (-NoPath)'
if (-not $NoPath) {
    $currentUserPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    $userPathResult = Add-DirToPathString -PathValue $currentUserPath -Directory $BinDir
    if (-not $userPathResult.AlreadyPresent) {
        [Environment]::SetEnvironmentVariable('Path', $userPathResult.UpdatedPath, 'User')
        $pathStatus = "Added $BinDir to User PATH"
    }
    else {
        $pathStatus = "$BinDir already in User PATH"
    }

    $procPathResult = Add-DirToPathString -PathValue $env:Path -Directory $BinDir
    if (-not $procPathResult.AlreadyPresent) {
        $env:Path = $procPathResult.UpdatedPath
    }
}

Write-Host ""
Write-Host "Installation complete!" -ForegroundColor Green
Write-Host "  q4engine.exe : $InstalledEngineExe"
if (Test-Path -LiteralPath $InstalledTuiExe -PathType Leaf) {
    Write-Host "  q4.exe       : $InstalledTuiExe"
}
Write-Host "  Q4ENGINE_HOME: $RepoRoot"
Write-Host "  User PATH    : $pathStatus"
Write-Host ""
Write-Host "Open a new terminal (or reload PATH in PowerShell with:" -ForegroundColor Cyan
Write-Host '  $env:Q4ENGINE_HOME = [Environment]::GetEnvironmentVariable("Q4ENGINE_HOME", "User")' -ForegroundColor Gray
Write-Host '  $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")' -ForegroundColor Gray
Write-Host ") and run from ANY directory:" -ForegroundColor Cyan
Write-Host "  q4" -ForegroundColor White
Write-Host "  q4 --profile fast-2bit" -ForegroundColor White
Write-Host "  q4engine --profile fast-2bit -i" -ForegroundColor White
