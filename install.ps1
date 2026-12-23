# install.ps1 - Full setup for PRE (Personal Reasoning Engine) on Windows
#
# This script handles everything from a fresh machine to ready-to-run:
#   0.  Checks the system (Windows 10/11, NVIDIA GPU, RAM)
#   0a. Checks/installs Node.js (every later step needs it)
#   0b. Asks where the model runs:
#         1) Ollama     - PRE downloads and manages Gemma 4 on this machine
#         2) llama.cpp  - Gemma 4 on this machine, served by llama-server
#         3) LM Studio  - a model already loaded in LM Studio on this machine
#         4) An API endpoint - OpenAI-compatible, Azure, or Anthropic
#       For 1 and 2 the quantization and context window are sized here:
#         VRAM >= 28GB: q8_0 (~28GB, near-lossless); otherwise q4_K_M (~15GB)
#   1.  Installs/verifies Ollama (the model for 1; embeddings for the others)
#   1b. Configures Ollama environment variables (Ollama backend only)
#   1c. Installs llama.cpp server (llama.cpp backend only)
#   2.  Pulls the base model and the embedding model (nomic-embed-text)
#   3.  Creates the optimized custom model (pre-gemma4) from the Modelfile
#   5.  Installs Web GUI dependencies (npm install)
#   5b. MCP integration (Claude Desktop / Claude Code / Codex / Antigravity)
#   6.  Sets up ~/.pre/ and saves the model choice
#   7.  Optional: Whisper + FFmpeg for voice interface
#   8.  Optional: auto-start at login
#   8b. Optional: tinygrad (NVIDIA GPU inference + LoRA training)
#   9.  Pre-warms the model into GPU memory (Ollama backend only)
#   10. Creates the pre.cmd launcher
#
# Run time: a few minutes with LM Studio or an endpoint; 5-20 minutes when a
# model is downloaded. Disk: ~15-28GB for a downloaded model, ~1GB otherwise.
#
# Usage (any of these work):
#   Double-click install.cmd
#   powershell -ExecutionPolicy Bypass -File install.ps1
#   powershell -File install.ps1 -Yes        # Non-interactive: accept all defaults
#   powershell -File install.ps1 -LlamaCpp   # llama.cpp server as the backend
#   powershell -File install.ps1 -LMStudio   # the model served by LM Studio on this machine
#   powershell -File install.ps1 -Endpoint https://api.openai.com/v1 -EndpointModel gpt-4o
#       An API endpoint. -EndpointType openai|azure|anthropic (guessed from the
#       address when omitted), -EndpointApiVersion (Azure), -EndpointContext <tokens>.
#       The API key is read from the PRE_PROVIDER_API_KEY environment variable,
#       never from the command line.
#
# This file must stay plain ASCII and Windows PowerShell 5.1 compatible. 5.1
# reads a script without a byte-order mark as ANSI, where a UTF-8 dash or arrow
# inside a string turns into a quote character and the script stops parsing.
# test/installers.test.js checks both.

param(
    [switch]$Yes,
    [switch]$LlamaCpp,
    [switch]$LMStudio,
    [string]$Endpoint = "",
    [string]$EndpointType = "",
    [string]$EndpointModel = "",
    [string]$EndpointApiVersion = "",
    [string]$EndpointContext = ""
)

# Windows PowerShell started from a PowerShell 7 window (a .cmd launcher run
# there) inherits PowerShell 7's module folders. It then loads PowerShell 7's
# copies of its own modules: Expand-Archive fails and Get-FileHash is missing.
# Leave those folders out, for this process and the ones it starts.
if ($PSVersionTable.PSVersion.Major -le 5 -and $env:PSModulePath) {
    try {
        $ownModules = "$PSHOME\Modules"
        $kept = @($env:PSModulePath -split ";" | Where-Object {
            $_ -and (($_.TrimEnd("\") -eq $ownModules) -or (
                ($_ -notmatch '\\PowerShell\\Modules\\?$') -and
                -not (Test-Path -LiteralPath ($_.TrimEnd("\") + "\Microsoft.PowerShell.Utility"))))
        })
        if (-not ($kept | Where-Object { $_.TrimEnd("\") -eq $ownModules })) { $kept += $ownModules }
        $env:PSModulePath = ($kept -join ";")
    } catch { }
}

$ErrorActionPreference = "Stop"

# GitHub and npm need TLS 1.2; older Windows 10 builds do not offer it by default
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch {}

# Trap unexpected termination so the window stays open for the user to read
trap {
    Write-Host ""
    Write-Host "  ERROR: $_" -ForegroundColor Red
    Write-Host "  At: $($_.InvocationInfo.ScriptName):$($_.InvocationInfo.ScriptLineNumber)" -ForegroundColor Red
    Write-Host ""
    if (-not $Yes) {
        Write-Host "  Press Enter to exit..." -ForegroundColor Yellow
        $null = Read-Host
    }
    exit 1
}

# -- Helpers ------------------------------------------------------------------

function Step($msg) { Write-Host "`n=== $msg ===`n" -ForegroundColor Cyan }
function Ok($msg) { Write-Host "  $msg" -ForegroundColor Green }
function Warn($msg) { Write-Host "  $msg" -ForegroundColor Yellow }
function Fail($msg) {
    Write-Host "`n  $msg" -ForegroundColor Red
    if (-not $Yes) {
        Write-Host "`n  Press Enter to exit..." -ForegroundColor Yellow
        $null = Read-Host
    }
    exit 1
}

function Ask-YN {
    param([string]$Prompt, [string]$Default = "Y")
    if ($Yes) {
        return ($Default -eq "Y")
    }
    $reply = Read-Host "$Prompt"
    if ($Default -eq "Y") {
        return ($reply -notmatch '^[Nn]')
    }
    return ($reply -match '^[Yy]')
}

# Run a native program and return its output (stdout and stderr) as text lines;
# check $LASTEXITCODE afterwards. Under $ErrorActionPreference = "Stop", Windows
# PowerShell 5.1 turns any stderr line of a redirected native command into a
# terminating error, and npm, pip, git and ollama all write notices to stderr.
# Use this whenever output is captured or hidden. Run long, chatty commands
# (ollama pull, winget) plainly instead, so their progress shows.
function Invoke-Native {
    param(
        [Parameter(Mandatory = $true, Position = 0)][string]$File,
        [Parameter(Position = 1)][string[]]$Arguments = @()
    )
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $lines = @()
    try {
        $lines = @(& $File @Arguments 2>&1 | ForEach-Object { "$_" })
    } catch {
        # the program is missing or could not be started
        $global:LASTEXITCODE = 127
        $lines = @("$($_.Exception.Message)")
    } finally {
        $ErrorActionPreference = $previous
    }
    return $lines
}

# Pick up PATH changes made by an installer that just ran, without ever
# dropping what this session already has.
function Refresh-Path {
    $machine = [System.Environment]::GetEnvironmentVariable("Path", "Machine")
    $user = [System.Environment]::GetEnvironmentVariable("Path", "User")
    $have = @("$env:Path" -split ";" | Where-Object { $_ })
    $add = @(("$machine;$user") -split ";" | Where-Object { $_ -and ($have -notcontains $_) })
    if ($add.Count -gt 0) { $env:Path = (@($have) + $add) -join ";" }
}

# Write a text file as UTF-8 without a byte-order mark. Set-Content in Windows
# PowerShell 5.1 writes ANSI (or UTF-8 with a mark that JSON readers reject).
function Write-TextFile {
    param([string]$Path, [string]$Text)
    $dir = Split-Path -Parent $Path
    if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    [System.IO.File]::WriteAllText($Path, $Text, (New-Object System.Text.UTF8Encoding($false)))
}

function Read-TextFile {
    param([string]$Path)
    return [System.IO.File]::ReadAllText($Path, [System.Text.Encoding]::UTF8)
}

# Read a JSON settings file. $null when it is missing or empty; throws when it
# is there but is not JSON, so the caller can leave it alone.
function Read-JsonFile {
    param([string]$Path)
    if (-not (Test-Path $Path)) { return $null }
    $text = Read-TextFile $Path
    if (-not "$text".Trim()) { return $null }
    return ($text | ConvertFrom-Json)
}

# Add PRE to the "mcpServers" object of another tool's JSON settings, keeping
# everything else in the file. Returns "added", "present" or "unreadable".
function Add-McpServerEntry {
    param([string]$Path, [string]$ScriptPath)
    $cfg = $null
    try { $cfg = Read-JsonFile $Path } catch { return "unreadable" }
    if ($null -eq $cfg) { $cfg = New-Object PSObject }
    if (-not ($cfg -is [System.Management.Automation.PSCustomObject])) { return "unreadable" }
    if (-not $cfg.PSObject.Properties["mcpServers"] -or $null -eq $cfg.mcpServers) {
        $cfg | Add-Member -NotePropertyName mcpServers -NotePropertyValue (New-Object PSObject) -Force
    }
    if ($cfg.mcpServers.PSObject.Properties["pre"]) { return "present" }
    $entry = New-Object PSObject
    $entry | Add-Member -NotePropertyName command -NotePropertyValue "node"
    $entry | Add-Member -NotePropertyName args -NotePropertyValue @($ScriptPath)
    $cfg.mcpServers | Add-Member -NotePropertyName pre -NotePropertyValue $entry
    Write-TextFile $Path (($cfg | ConvertTo-Json -Depth 32) + "`n")
    return "added"
}

# Node.js as PRE needs it. State: "none", "old" (cannot run PRE), "partial"
# (PRE runs, the web page reader does not), "ok".
#   PRE itself:   20.16+ on the 20 line, 22.3+ on the 22 line     (pdf-parse 2)
#   page reader:  20.19+, 22.13+ or 24+   (jsdom 29, used by stealth-siphon)
function Get-NodeStatus {
    if (-not (Get-Command node -ErrorAction SilentlyContinue)) { return @{ State = "none"; Version = "" } }
    $v = "$(Invoke-Native node @('--version') | Select-Object -First 1)".Trim()
    if ($v -notmatch '^v?(\d+)\.(\d+)\.(\d+)') { return @{ State = "none"; Version = $v } }
    $major = [int]$Matches[1]
    $minor = [int]$Matches[2]
    $runs = (($major -eq 20) -and ($minor -ge 16)) -or (($major -eq 22) -and ($minor -ge 3)) -or ($major -ge 23)
    $full = (($major -eq 20) -and ($minor -ge 19)) -or (($major -eq 22) -and ($minor -ge 13)) -or ($major -ge 24)
    $state = "old"
    if ($full) { $state = "ok" } elseif ($runs) { $state = "partial" }
    return @{ State = $state; Version = $v }
}

# Install a package with winget, always from the source named "winget".
# Without --source winget searches the Microsoft Store source as well, and one
# failing source stops the whole command ("Please specify one of them using the
# --source option"). The Store source fails wherever TLS is inspected, as on
# many company networks: "0x8a15005e : The server certificate did not match any
# of the expected values". It returns nothing, so that winget writes straight
# to the window and its progress shows: call it as a statement, never inside
# an assignment or a condition, and look for the installed program afterwards.
function Install-WingetPackage {
    param([string]$Id)
    & winget install --id $Id -e --source winget --accept-package-agreements --accept-source-agreements
}

# After an installer ran: pick up the PATH it set, and look in the folder the
# Node.js installer uses in case this session's PATH still lacks it.
function Find-InstalledNode {
    Refresh-Path
    $nodeDir = Join-Path $env:ProgramFiles "nodejs"
    if (-not (Get-Command node -ErrorAction SilentlyContinue) -and (Test-Path (Join-Path $nodeDir "node.exe"))) {
        # PATH in capitals: the same variable on Windows, and the real one where
        # this script is exercised under PowerShell 7 on macOS or Linux
        $env:PATH = "$nodeDir$([System.IO.Path]::PathSeparator)$env:PATH"
    }
    return (Get-NodeStatus)
}

# SHA-256 of a file as lower-case hex, computed through .NET, so that it does
# not depend on which modules this PowerShell can load (Get-FileHash is one of
# the commands that can be missing). -Path must be a full path.
function Get-Sha256Hex {
    param([string]$Path)
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $stream = [System.IO.File]::OpenRead($Path)
    try {
        return (-join ($sha.ComputeHash($stream) | ForEach-Object { $_.ToString("x2") }))
    } finally {
        $stream.Dispose()
        $sha.Dispose()
    }
}

# Node.js straight from nodejs.org: used when winget is missing or could not
# install it. Takes the newest LTS release, checks the download against the
# SHA-256 that nodejs.org publishes, and runs the standard installer (.msi),
# for which Windows asks permission. PRE_NODE_DIST_URL names a mirror.
function Install-NodeFromNodejsOrg {
    $arch = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "arm64" } else { "x64" }
    $dist = "https://nodejs.org/dist"
    if ($env:PRE_NODE_DIST_URL) { $dist = "$($env:PRE_NODE_DIST_URL)".TrimEnd("/") }

    # The newest LTS release with Windows files for this processor. (The list
    # names the .zip but not always the .msi, so the .msi is looked up in the
    # release's checksum list below.)
    $release = $null
    try {
        # Windows PowerShell 5.1 hands a JSON list over as one object: unroll it
        $index = Invoke-RestMethod -Uri "$dist/index.json" -TimeoutSec 30
        foreach ($r in @($index | ForEach-Object { $_ })) {   # newest first
            if ($r.lts -and (@($r.files) -contains "win-$arch-zip")) { $release = $r; break }
        }
    } catch {
        Warn "Could not read the Node.js release list ($dist): $($_.Exception.Message)"
        return $false
    }
    if (-not $release) {
        Warn "The Node.js release list has no LTS release for Windows $arch."
        return $false
    }
    $version = "$($release.version)"
    $name = "node-$version-$arch.msi"

    # The checksum nodejs.org publishes for the installer. Without it nothing
    # is downloaded: a file that cannot be checked is not run.
    $expected = ""
    try {
        $sums = (Invoke-WebRequest -Uri "$dist/$version/SHASUMS256.txt" -UseBasicParsing -TimeoutSec 30).Content
        if ($sums -is [byte[]]) { $sums = [System.Text.Encoding]::ASCII.GetString($sums) }
        foreach ($line in ($sums -split "`n")) {
            $parts = @("$line".Trim() -split "\s+")
            if ($parts.Count -ge 2 -and $parts[1] -eq $name -and $parts[0] -match '^[0-9a-fA-F]{64}$') { $expected = $parts[0].ToLower(); break }
        }
    } catch {
        Warn "Could not read the checksum list for Node.js ${version}: $($_.Exception.Message)"
        return $false
    }
    if (-not $expected) {
        Warn "Node.js $version has no published installer named $name."
        return $false
    }

    $msi = Join-Path $env:TEMP $name
    Write-Host "  Downloading Node.js $version (LTS) from $dist ..."
    Remove-Item $msi -Force -ErrorAction SilentlyContinue
    if (-not (Get-RemoteFile "$dist/$version/$name" $msi)) {
        Warn "The Node.js download did not finish."
        return $false
    }
    $actual = ""
    try {
        $actual = Get-Sha256Hex $msi
    } catch {
        Warn "The Node.js download could not be checked ($($_.Exception.Message)). It was not run."
    }
    if ($expected -ne $actual) {
        Remove-Item $msi -Force -ErrorAction SilentlyContinue
        if ($actual) { Warn "The Node.js download does not match the checksum nodejs.org publishes. It was not run." }
        return $false
    }

    Write-Host "  Running the Node.js installer. Windows asks for permission - choose Yes."
    $code = -1
    try {
        $proc = Start-Process -FilePath "msiexec.exe" -ArgumentList @("/i", "`"$msi`"", "/passive", "/norestart") -Wait -PassThru
        $code = $proc.ExitCode
    } catch {
        Warn "The Node.js installer could not be started: $($_.Exception.Message)"
    }
    Remove-Item $msi -Force -ErrorAction SilentlyContinue
    # 3010 = installed, restart wanted later
    if ($code -ne 0 -and $code -ne 3010) {
        if ($code -eq 1602) { Warn "The Node.js installer was cancelled." }
        elseif ($code -ne -1) { Warn "The Node.js installer ended with code $code." }
        return $false
    }
    return $true
}

# Download a file with a visible progress line. curl.exe ships with Windows 10
# 1803 and later; the PowerShell fallback hides its progress bar, which
# otherwise slows a large download several times over. A dropped connection is
# picked up where it stopped, up to three times.
function Get-RemoteFile {
    param([string]$Url, [string]$OutFile)
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        foreach ($attempt in 1..3) {
            & curl.exe -L --fail -C - -o $OutFile $Url
            if ($LASTEXITCODE -eq 0 -and (Test-Path $OutFile)) { return $true }
            if ($attempt -lt 3) {
                Write-Host "  Download interrupted - trying again..." -ForegroundColor Yellow
                Start-Sleep -Seconds 2
            }
        }
        Remove-Item $OutFile -Force -ErrorAction SilentlyContinue
    }
    $previous = $ProgressPreference
    $ProgressPreference = "SilentlyContinue"
    try {
        Invoke-WebRequest -Uri $Url -OutFile $OutFile -UseBasicParsing
    } catch {
        return $false
    } finally {
        $ProgressPreference = $previous
    }
    return (Test-Path $OutFile)
}

function Expand-Zip {
    param([string]$ZipFile, [string]$Destination)
    if (Test-Path $Destination) { Remove-Item $Destination -Recurse -Force }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::ExtractToDirectory($ZipFile, $Destination)
}

$REPO_DIR = Split-Path -Parent $MyInvocation.MyCommand.Path
$ENGINE_DIR = Join-Path $REPO_DIR "engine"
$WEB_DIR = Join-Path $REPO_DIR "web"
$PRE_DIR = Join-Path $env:USERPROFILE ".pre"
$PROVIDER_HELPER = Join-Path $WEB_DIR "setup-provider.js"
$CUSTOM_MODEL = "pre-gemma4"
$PORT = if ($env:PRE_PORT) { $env:PRE_PORT } else { "11434" }

# ============================================================================
# Step 0: System requirements
# ============================================================================
Step "Checking system requirements"

# Windows version
$osInfo = Get-CimInstance Win32_OperatingSystem
$winVer = [System.Environment]::OSVersion.Version
if ($winVer.Major -lt 10) {
    Fail "PRE requires Windows 10 or later. Detected: $($osInfo.Caption)"
}
Ok "OS: $($osInfo.Caption) (Build $($winVer.Build))"

# NVIDIA GPU + VRAM. With several cards, the one with the most memory decides
# what fits: a model is placed on one card first.
$gpuName = ""
$vramGB = 0
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $nvLines = Invoke-Native nvidia-smi @("--query-gpu=name,memory.total", "--format=csv,noheader,nounits")
    if ($LASTEXITCODE -eq 0) {
        foreach ($line in $nvLines) {
            if ($line -match '^\s*(.+?)\s*,\s*(\d+)\s*$') {
                # Cards report a little under their nominal size (16376 MiB for 16GB)
                $thisGB = [int][math]::Round([int]$Matches[2] / 1024)
                if (-not $gpuName -or $thisGB -gt $vramGB) {
                    $gpuName = $Matches[1]
                    $vramGB = $thisGB
                }
            }
        }
    }
}
$gpuDriver = ""
if ($gpuName) {
    $drvLine = "$(Invoke-Native nvidia-smi @('--query-gpu=driver_version', '--format=csv,noheader') | Select-Object -First 1)".Trim()
    if ($LASTEXITCODE -eq 0 -and $drvLine -match '^\d+(\.\d+)+$') { $gpuDriver = $drvLine }
    $driverText = if ($gpuDriver) { ", driver $gpuDriver" } else { "" }
    Ok "GPU: $gpuName (NVIDIA CUDA), ${vramGB}GB VRAM$driverText"
} else {
    Ok "GPU: no NVIDIA GPU detected"
}

# RAM. Windows reports a little under the installed size (15.9 for 16GB).
$ramBytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
$ramGB = [int][math]::Round($ramBytes / 1GB)
Ok "RAM: ${ramGB}GB"

# What a model on this machine would look like. Nothing is said about it yet:
# it only matters if Ollama or llama.cpp is chosen below.
#   On NVIDIA systems the model must fit in VRAM for full GPU acceleration.
#   q8_0 (~28GB) needs 28GB+ VRAM; q4_K_M (~15GB) fits in 16GB VRAM.
#   Overflow to system RAM costs most of the speed (6 tok/s instead of 30+).
$localNotes = New-Object System.Collections.ArrayList
function Note-Local {
    param([string]$Level, [string]$Message)
    [void]$localNotes.Add(@($Level, $Message))
}

if ($vramGB -ge 28) {
    $BASE_MODEL = "gemma4:26b-a4b-it-q8_0"
    $QUANT = "q8_0"
    $MODEL_SIZE_GB = 28
    $MODEL_SIZE_LABEL = "~28GB"
    Note-Local "ok" "Quant: q8_0 (near-lossless, ${MODEL_SIZE_LABEL}) - fits in ${vramGB}GB VRAM"
} elseif ($vramGB -gt 0) {
    $BASE_MODEL = "gemma4:26b-a4b-it-q4_K_M"
    $QUANT = "q4_K_M"
    $MODEL_SIZE_GB = 15
    $MODEL_SIZE_LABEL = "~15GB"
    Note-Local "ok" "Quant: q4_K_M (${MODEL_SIZE_LABEL}) - fits in ${vramGB}GB VRAM for full GPU acceleration"
    if ($vramGB -lt 16) {
        Note-Local "warn" "VRAM is low (${vramGB}GB). The model will partly run on the CPU."
    }
} elseif ($ramGB -ge 48 -or ($ramGB -ge 32 -and (Test-Path (Join-Path $(if ($env:OLLAMA_MODELS) { $env:OLLAMA_MODELS } else { Join-Path $env:USERPROFILE ".ollama\models" }) "manifests\registry.ollama.ai\library\gemma4\26b-a4b-it-q8_0")))) {
    # Below 48GB q8_0 leaves too little for Windows and a usable context window;
    # a q8_0 already downloaded by an earlier run is kept.
    $BASE_MODEL = "gemma4:26b-a4b-it-q8_0"
    $QUANT = "q8_0"
    $MODEL_SIZE_GB = 28
    $MODEL_SIZE_LABEL = "~28GB"
    Note-Local "ok" "Quant: q8_0 (near-lossless, ${MODEL_SIZE_LABEL}) - CPU mode, ${ramGB}GB RAM"
} else {
    $BASE_MODEL = "gemma4:26b-a4b-it-q4_K_M"
    $QUANT = "q4_K_M"
    $MODEL_SIZE_GB = 15
    $MODEL_SIZE_LABEL = "~15GB"
    Note-Local "warn" "Quant: q4_K_M (${MODEL_SIZE_LABEL}, good quality) - CPU mode, ${ramGB}GB RAM"
    Note-Local "warn" "Add an NVIDIA GPU or upgrade to 48GB+ RAM for q8_0 quantization."
}

# Context window from the memory left after the model weights. On NVIDIA
# systems the KV cache lives in VRAM beside the model, so the headroom is VRAM;
# without a GPU it is system RAM.
#   headroom 68GB+ = 128K, 36GB+ = 64K, 20GB+ = 32K, 8GB+ = 16K, 4GB+ = 8K
if ($vramGB -gt 0) {
    $headroom = $vramGB - $MODEL_SIZE_GB
    $headroomSource = "VRAM (${vramGB}GB total)"
} else {
    $headroom = $ramGB - $MODEL_SIZE_GB
    $headroomSource = "RAM (${ramGB}GB total)"
}
if ($headroom -ge 68) {
    $OPTIMAL_CTX = 131072   # 128K
} elseif ($headroom -ge 36) {
    $OPTIMAL_CTX = 65536    # 64K
} elseif ($headroom -ge 20) {
    $OPTIMAL_CTX = 32768    # 32K
} elseif ($headroom -ge 8) {
    $OPTIMAL_CTX = 16384    # 16K
} elseif ($headroom -ge 4) {
    $OPTIMAL_CTX = 8192     # 8K
} else {
    $OPTIMAL_CTX = 4096     # 4K
}
$CTX_HUMAN = "$([math]::Floor($OPTIMAL_CTX / 1024))K"
Note-Local "ok" "Context window: $CTX_HUMAN ($OPTIMAL_CTX tokens, ${headroom}GB headroom from $headroomSource after the ${QUANT} model)"
if ($OPTIMAL_CTX -lt 16384) {
    Note-Local "warn" "That window is small for PRE: its own instructions and tools take about 11,000 tokens."
    Note-Local "warn" "LM Studio or an API endpoint may serve this machine better (run the installer again to switch)."
}
# Parallel-slot headroom: 4GB less, for the GPU driver and the OS, so the
# value matches what pre-server.ps1 computes when PRE starts.
$parallelHeadroom = $headroom - 4

# Why a downloaded model cannot run here, if it cannot
$localBlocker = ""
if ($ramGB -lt 16) {
    $localBlocker = "the Gemma 4 model PRE downloads needs 16GB of RAM or more, and this machine has ${ramGB}GB"
}

# ============================================================================
# Step 0a: Node.js (the model choice below and everything after it need it)
# ============================================================================
Step "Checking Node.js"

$nodeStatus = Get-NodeStatus
if ($nodeStatus.State -ne "ok") {
    if ($nodeStatus.State -eq "none") {
        Write-Host "  Node.js was not found."
    } elseif ($nodeStatus.State -eq "old") {
        Warn "Node.js $($nodeStatus.Version) is too old. PRE needs 20.19 or later (22.13+ and 24+ also work)."
    } else {
        Warn "Node.js $($nodeStatus.Version) runs PRE, but its web page reader needs 20.19+, 22.13+ or 24+."
    }

    $before = $nodeStatus.State
    $declined = $false
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        $question = "  Install Node.js LTS with winget? [Y/n]"
        if ($before -eq "partial") { $question = "  Update Node.js to the current LTS with winget? [Y/n]" }
        if (Ask-YN $question "Y") {
            Install-WingetPackage "OpenJS.NodeJS.LTS"
            $nodeStatus = Find-InstalledNode
            if ($nodeStatus.State -ne "ok") { Warn "winget did not install a usable Node.js (its messages are above)." }
        } else {
            $declined = $true
        }
    } else {
        Write-Host "  winget is not available on this machine."
    }
    # winget missing or failed: the installer from nodejs.org itself
    if ($nodeStatus.State -ne "ok" -and -not $declined) {
        $question = "  Download Node.js LTS from nodejs.org and install it? [Y/n]"
        if ($before -eq "partial") { $question = "  Download the current Node.js LTS from nodejs.org and install it? [Y/n]" }
        if (Ask-YN $question "Y") {
            if (Install-NodeFromNodejsOrg) {
                $nodeStatus = Find-InstalledNode
                if ($nodeStatus.State -ne "ok") { Warn "The Node.js installer finished, but node was not found afterwards. A new terminal window may be needed." }
            }
        }
    }
    if ($nodeStatus.State -eq "none" -or $nodeStatus.State -eq "old") {
        Write-Host ""
        Write-Host "  To install it yourself, either of these works:" -ForegroundColor Yellow
        Write-Host "    winget install --id OpenJS.NodeJS.LTS -e --source winget" -ForegroundColor Yellow
        Write-Host "    or download the LTS installer from https://nodejs.org/" -ForegroundColor Yellow
        Fail "Node.js 20.19 or later is required (22.13+ and 24+ also work). Install it, open a new terminal window and run this installer again."
    }
}
if ($nodeStatus.State -eq "ok") {
    Ok "Node.js: $($nodeStatus.Version)"
} else {
    Warn "Node.js: $($nodeStatus.Version) - PRE will run; web pages are read with the simpler built-in reader until Node.js is updated."
}

# npm ships with Node.js. Call npm.cmd by name: plain "npm" can resolve to
# npm.ps1, which the default execution policy refuses to run.
$NPM = "npm"
if (Get-Command npm.cmd -ErrorAction SilentlyContinue) { $NPM = "npm.cmd" }

# ============================================================================
# Step 0b: Where the model runs
# ============================================================================
Step "Where PRE's model runs"

if (-not (Test-Path $PROVIDER_HELPER)) {
    Fail "web\setup-provider.js is missing. Download PRE again: the copy in $REPO_DIR is incomplete."
}

# What PRE is set to use now. Running the installer again must not undo a
# working LM Studio or endpoint setup.
$current = $null
$curLines = Invoke-Native node @($PROVIDER_HELPER, "--current")
if ($LASTEXITCODE -eq 0) {
    try { $current = ("$($curLines | Select-Object -Last 1)" | ConvertFrom-Json) } catch { $current = $null }
}
$hasExternal = ($null -ne $current) -and (-not $current.builtin)
$currentText = ""
if ($hasExternal) {
    $currentText = "$($current.label)"
    if ($current.model) { $currentText += ", model $($current.model)" }
    if ($current.base_url) { $currentText += " at $($current.base_url)" }
}

# The recommendation among the models PRE downloads itself
if ($gpuName) {
    $smartDefault = "llamacpp"
    $smartReason = "NVIDIA GPU detected - llama.cpp gives Flash Attention and grammar-constrained output."
} else {
    $smartDefault = "ollama"
    $smartReason = "No NVIDIA GPU detected - Ollama is the simpler setup."
}

# $BACKEND: "ollama", "llamacpp", or "external" (LM Studio, an endpoint, or the
# setting that was already there)
$BACKEND = ""
$helperArgs = $null      # arguments for setup-provider.js when it must run without questions

if ($Endpoint) {
    $helperArgs = @("--kind", "endpoint", "--base-url", $Endpoint)
    if ($EndpointType) { $helperArgs += @("--type", $EndpointType) }
    if ($EndpointModel) { $helperArgs += @("--model", $EndpointModel) }
    if ($EndpointApiVersion) { $helperArgs += @("--api-version", $EndpointApiVersion) }
    if ($EndpointContext) { $helperArgs += @("--context", $EndpointContext) }
    # Everything given, or nobody to ask: no questions
    if ($Yes -or $EndpointModel) { $helperArgs += "--yes" }
} elseif ($LMStudio) {
    $helperArgs = @("--kind", "lmstudio")
    if ($EndpointModel) { $helperArgs += @("--model", $EndpointModel) }
    if ($EndpointContext) { $helperArgs += @("--context", $EndpointContext) }
    if ($Yes -or $EndpointModel) { $helperArgs += "--yes" }
}

if ($helperArgs) {
    # The helper talks to the console directly (it asks for the API key without
    # showing it), so its output must not be captured here.
    & node $PROVIDER_HELPER @helperArgs
    if ($LASTEXITCODE -ne 0) {
        Fail "The model endpoint was not set up (see above). Nothing else was changed."
    }
    $BACKEND = "external"
} elseif ($LlamaCpp) {
    $BACKEND = "llamacpp"
    Ok "Backend: llama.cpp (-LlamaCpp flag)"
} elseif ($Yes) {
    if ($hasExternal) {
        $BACKEND = "external"
        Ok "Keeping the current model setting: $currentText"
    } else {
        $BACKEND = $smartDefault
        $label = if ($smartDefault -eq "llamacpp") { "llama.cpp" } else { "Ollama" }
        Ok "Backend: $label (auto - $smartReason)"
    }
} else {
    $recommended = if ($smartDefault -eq "llamacpp") { "2" } else { "1" }
    $defaultChoice = $recommended
    if ($localBlocker) { $defaultChoice = "4" }
    if ($hasExternal) { $defaultChoice = "5" }

    while (-not $BACKEND) {
        Write-Host ""
        Write-Host "  PRE can download and run its own model, or use one you already have:" -ForegroundColor White
        Write-Host ""
        $mark1 = if ($recommended -eq "1" -and -not $localBlocker) { " (recommended)" } else { "" }
        $mark2 = if ($recommended -eq "2" -and -not $localBlocker) { " (recommended)" } else { "" }
        Write-Host "  1) Ollama$mark1" -ForegroundColor Cyan
        Write-Host "     Gemma 4 on this machine ($MODEL_SIZE_LABEL download). Easiest to live with."
        Write-Host ""
        Write-Host "  2) llama.cpp$mark2" -ForegroundColor Cyan
        Write-Host "     Gemma 4 on this machine ($MODEL_SIZE_LABEL download), served by llama-server:"
        Write-Host "     Flash Attention and grammar-constrained output on NVIDIA GPUs."
        Write-Host ""
        Write-Host "  3) LM Studio" -ForegroundColor Cyan
        Write-Host "     A model you have loaded in LM Studio on this machine. Nothing is downloaded."
        Write-Host ""
        Write-Host "  4) An API endpoint" -ForegroundColor Cyan
        Write-Host "     OpenAI-compatible, Azure, or Anthropic. You give the address, key and model."
        if ($hasExternal) {
            Write-Host ""
            Write-Host "  5) Keep the current setting" -ForegroundColor Cyan
            Write-Host "     $currentText"
        }
        Write-Host ""
        if ($localBlocker) {
            Warn "1 and 2 are not available here: $localBlocker."
        } else {
            Write-Host "  $smartReason" -ForegroundColor DarkGray
        }
        $lastChoice = if ($hasExternal) { "5" } else { "4" }
        $reply = "$(Read-Host "  Choice [1-$lastChoice, Enter = $defaultChoice]")".Trim()
        if (-not $reply) { $reply = $defaultChoice }

        if ($reply -eq "1" -or $reply -eq "2") {
            if ($localBlocker) {
                Warn "Not on this machine: $localBlocker."
                continue
            }
            if ($reply -eq "1") { $BACKEND = "ollama" } else { $BACKEND = "llamacpp" }
        } elseif ($reply -eq "3" -or $reply -eq "4") {
            $kind = if ($reply -eq "3") { "lmstudio" } else { "endpoint" }
            Write-Host ""
            # Not captured: the helper asks its questions on this console
            & node $PROVIDER_HELPER --kind $kind
            $helperExit = $LASTEXITCODE
            if ($helperExit -eq 0) {
                $BACKEND = "external"
            } elseif ($helperExit -ne 3) {
                Warn "That did not work. Choose again, or another option."
            }
        } elseif ($reply -eq "5" -and $hasExternal) {
            $BACKEND = "external"
            Ok "Keeping the current model setting: $currentText"
        } else {
            Warn "Enter a number from 1 to $lastChoice."
        }
    }
    if ($BACKEND -eq "ollama") { Ok "Backend: Ollama" }
    if ($BACKEND -eq "llamacpp") { Ok "Backend: llama.cpp" }
}

$LOCAL_MODEL = ($BACKEND -eq "ollama" -or $BACKEND -eq "llamacpp")

# What the chosen external model is, for the messages further down
$EXTERNAL_LABEL = ""
$EXTERNAL_MODEL = ""
$EXTERNAL_URL = ""
$EXTERNAL_ON_THIS_MACHINE = $false
if ($BACKEND -eq "external") {
    $curLines = Invoke-Native node @($PROVIDER_HELPER, "--current")
    try {
        $current = ("$($curLines | Select-Object -Last 1)" | ConvertFrom-Json)
        $EXTERNAL_LABEL = "$($current.label)"
        $EXTERNAL_MODEL = "$($current.model)"
        $EXTERNAL_URL = "$($current.base_url)"
    } catch {}
    if (-not $EXTERNAL_LABEL) { $EXTERNAL_LABEL = "the configured endpoint" }
    $EXTERNAL_ON_THIS_MACHINE = ($EXTERNAL_URL -match '^https?://(localhost|127\.0\.0\.1|\[::1\])(:|/|$)')
}

# ---- A model on this machine: can it run, and is there room for it? ----------
if ($LOCAL_MODEL) {
    if ($localBlocker) {
        Fail "A downloaded model cannot run here: $localBlocker. Run the installer again and choose LM Studio or an API endpoint (-LMStudio, or -Endpoint <address>)."
    }
    Write-Host ""
    foreach ($note in $localNotes) {
        if ($note[0] -eq "warn") { Warn $note[1] } else { Ok $note[1] }
    }
    if ($ramGB -ge 32 -and $ramGB -lt 64) {
        Warn "RAM: ${ramGB}GB - functional, but 64GB+ is recommended for large context windows."
    }
    if (-not $gpuName) {
        Warn "No NVIDIA GPU: the model will run on the CPU, which is slow."
        Warn "NVIDIA drivers: https://www.nvidia.com/drivers"
        if (-not (Ask-YN "  Continue without a GPU? [Y/n]" "Y")) { exit 1 }
    }

    # Disk space, on the drive Ollama keeps its models on
    $modelsDir = $env:OLLAMA_MODELS
    if (-not $modelsDir) { $modelsDir = Join-Path $env:USERPROFILE ".ollama\models" }
    $driveName = ""
    if ($modelsDir -match '^([A-Za-z]):') { $driveName = $Matches[1] }
    $availGB = -1
    if ($driveName) {
        $psDrive = Get-PSDrive -Name $driveName -ErrorAction SilentlyContinue
        if ($psDrive) { $availGB = [math]::Floor($psDrive.Free / 1GB) }
    }
    $diskNeeded = $MODEL_SIZE_GB + 5
    if ($availGB -ge 0 -and $availGB -lt $diskNeeded) {
        Warn "Disk: ${availGB}GB free on ${driveName}: - the $QUANT model needs about ${MODEL_SIZE_GB}GB."
        if (-not (Ask-YN "  Continue anyway? (fine if the model is already downloaded) [y/N]" "N")) { exit 1 }
    } elseif ($availGB -ge 0) {
        Ok "Disk: ${availGB}GB free on ${driveName}:"
    }
}

# ============================================================================
# Step 1: Ollama (the model for the Ollama backend; embeddings for the others)
# ============================================================================
$wantOllama = $true
if ($BACKEND -eq "ollama") {
    Step "Checking Ollama"
} elseif ($BACKEND -eq "llamacpp") {
    Step "Checking Ollama (model download and embeddings)"
    Write-Host "  llama.cpp serves the model; Ollama downloads it and provides the embedding model." -ForegroundColor DarkGray
} else {
    Step "Ollama (optional: embeddings)"
    Write-Host "  PRE's model runs elsewhere ($EXTERNAL_LABEL), so Ollama is only used for" -ForegroundColor DarkGray
    Write-Host "  embeddings: meaning-based search of PRE's memory and of indexed folders." -ForegroundColor DarkGray
    Write-Host "  Without it, those searches match keywords instead." -ForegroundColor DarkGray
    if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
        $wantOllama = Ask-YN "  Install Ollama for embeddings (~300MB download in all)? [y/N]" "N"
        if (-not $wantOllama) { Write-Host "  Skipped. Install Ollama later and PRE will use it." }
    }
}

$ollamaRequired = ($BACKEND -eq "ollama")
$ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
if ($ollamaCmd) {
    $ollamaVer = ""
    if (((Invoke-Native ollama @("--version")) -join " ") -match '(\d+\.\d+(?:\.\d+)?)') { $ollamaVer = " ($($Matches[1]))" }
    Ok "Ollama is installed$ollamaVer."
} elseif ($wantOllama) {
    Write-Host "  Ollama is not installed."
    $installedNow = $false
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        if (Ask-YN "  Install Ollama via winget? [Y/n]" "Y") {
            Write-Host "  Installing Ollama..."
            Install-WingetPackage "Ollama.Ollama"
            Refresh-Path
            $ollamaDir = Join-Path $env:LOCALAPPDATA "Programs\Ollama"
            if (-not (Get-Command ollama -ErrorAction SilentlyContinue) -and (Test-Path (Join-Path $ollamaDir "ollama.exe"))) {
                $env:Path = "$ollamaDir;$env:Path"
            }
            $installedNow = [bool](Get-Command ollama -ErrorAction SilentlyContinue)
            if ($installedNow) { Ok "Ollama installed." }
        }
    }
    if (-not $installedNow) {
        if ($ollamaRequired) {
            Fail "Ollama is needed for this choice. Install it from https://ollama.com/download (or: winget install --id Ollama.Ollama -e --source winget), then run this installer again."
        } elseif ($BACKEND -eq "llamacpp") {
            Fail "Ollama is needed to download the model for llama.cpp. Install it from https://ollama.com/download, then run this installer again."
        } else {
            Warn "Ollama was not installed - memory and document search will match keywords."
        }
    }
}

# Make sure Ollama is running (if installed)
$ollamaRunning = $false
$ollamaWasRunning = $false
$ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
if ($ollamaCmd) {
    try {
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:${PORT}/api/tags" -TimeoutSec 3
        $ollamaRunning = $true
        $ollamaWasRunning = $true
    } catch {}

    if (-not $ollamaRunning) {
        Write-Host "  Starting Ollama..."
        Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden
        $retries = 0
        while ($retries -lt 30) {
            Start-Sleep -Seconds 1
            try {
                $null = Invoke-RestMethod -Uri "http://127.0.0.1:${PORT}/api/tags" -TimeoutSec 2
                $ollamaRunning = $true
                break
            } catch {}
            $retries++
        }
        if (-not $ollamaRunning) {
            if ($LOCAL_MODEL) {
                Fail "Could not start Ollama. Start it from the Start menu (or run 'ollama serve' in another terminal), then run this installer again."
            } else {
                Warn "Could not start Ollama - the embedding model was not downloaded."
            }
        }
    }
    if ($ollamaRunning) { Ok "Ollama running on port $PORT." }
}

# ============================================================================
# Step 1c: llama.cpp server (llama.cpp backend only)
# Before the Ollama settings below, because this step can fall back to Ollama.
# ============================================================================
if ($BACKEND -eq "llamacpp") {
    Step "Installing llama.cpp"

    $llamaInstallDir = Join-Path $env:LOCALAPPDATA "llama.cpp"
    $llamaExe = Join-Path $llamaInstallDir "llama-server.exe"
    $haveLlama = [bool](Get-Command llama-server -ErrorAction SilentlyContinue)
    if (-not $haveLlama -and (Test-Path $llamaExe)) {
        # A copy from an earlier run: use it only if it still starts
        $null = Invoke-Native $llamaExe @("--version")
        if ($LASTEXITCODE -eq 0) {
            $env:Path = "$llamaInstallDir;$env:Path"
            $haveLlama = $true
        }
    }

    $llamaProblem = ""
    if ($haveLlama) {
        Ok "llama-server already installed."
    } else {
        $arch = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "arm64" } else { "x64" }
        try {
            # Which files: the server build and, with an NVIDIA GPU, the CUDA
            # libraries it needs (the driver does not include them)
            Write-Host "  Looking up the current llama.cpp build..."
            $relArgs = @((Join-Path $WEB_DIR "llamacpp-release.js"), "--os", "win", "--arch", $arch)
            if ($gpuName) {
                $relArgs += @("--gpu", "cuda")
                if ($gpuDriver) { $relArgs += @("--driver", $gpuDriver) }
            }
            $relLines = Invoke-Native node $relArgs
            $rel = ("$($relLines | Select-Object -Last 1)" | ConvertFrom-Json)
            $files = @($rel.files)

            if ($files.Count -eq 0) {
                $llamaProblem = if ($rel.note) { "$($rel.note)" } else { "No Windows build of llama.cpp was found." }
            } else {
                $totalMB = 0
                foreach ($f in $files) { $totalMB += [int]$f.sizeMB }
                Write-Host "  llama.cpp $($rel.tag): $(@($files | ForEach-Object { $_.name }) -join ' + ') (${totalMB}MB)"
                if ($rel.note) { Warn "$($rel.note)" }

                $stage = Join-Path $env:TEMP "pre-llama-cpp"
                if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
                New-Item -ItemType Directory -Path $stage -Force | Out-Null
                if (Test-Path $llamaInstallDir) { Remove-Item $llamaInstallDir -Recurse -Force }
                New-Item -ItemType Directory -Path $llamaInstallDir -Force | Out-Null

                $index = 0
                foreach ($f in $files) {
                    $index++
                    $zip = Join-Path $stage "part$index.zip"
                    $out = Join-Path $stage "part$index"
                    if (-not (Get-RemoteFile $f.url $zip)) { throw "the download of $($f.name) failed" }
                    Expand-Zip $zip $out
                    Remove-Item $zip -Force -ErrorAction SilentlyContinue
                    # The server build keeps its files beside llama-server.exe;
                    # the CUDA package is a set of DLLs that belong beside it too.
                    $exe = Get-ChildItem -Path $out -Filter "llama-server.exe" -Recurse | Select-Object -First 1
                    if ($exe) {
                        Copy-Item -Path (Join-Path $exe.DirectoryName "*") -Destination $llamaInstallDir -Force -Recurse
                    } else {
                        Get-ChildItem -Path $out -Filter "*.dll" -Recurse | ForEach-Object {
                            Copy-Item -Path $_.FullName -Destination $llamaInstallDir -Force
                        }
                    }
                }
                Remove-Item $stage -Recurse -Force -ErrorAction SilentlyContinue

                if (-not (Test-Path $llamaExe)) {
                    $llamaProblem = "The download did not contain llama-server.exe."
                } else {
                    # Does it run here, and does it see the GPU?
                    $verOut = Invoke-Native $llamaExe @("--version")
                    if ($LASTEXITCODE -ne 0) {
                        $llamaProblem = "llama-server does not start on this machine (exit code $LASTEXITCODE)."
                    } elseif ($gpuName) {
                        $devOut = (Invoke-Native $llamaExe @("--list-devices")) -join "`n"
                        if ($LASTEXITCODE -eq 0 -and $devOut -notmatch "CUDA") {
                            $llamaProblem = "llama-server runs but does not see the NVIDIA GPU (updating the NVIDIA driver usually fixes this)."
                        }
                    }
                }

                if (-not $llamaProblem) {
                    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
                    if (@("$userPath" -split ";") -notcontains $llamaInstallDir) {
                        $newUserPath = if ($userPath) { "$llamaInstallDir;$userPath" } else { $llamaInstallDir }
                        [Environment]::SetEnvironmentVariable("Path", $newUserPath, "User")
                    }
                    $env:Path = "$llamaInstallDir;$env:Path"
                    Ok "llama-server installed to $llamaInstallDir"
                }
            }
        } catch {
            $llamaProblem = "llama.cpp could not be downloaded: $($_.Exception.Message)"
        }
    }

    if ($llamaProblem) {
        # Nothing half-installed is left for PRE, or the next run, to pick up
        if (-not $haveLlama -and (Test-Path $llamaInstallDir)) {
            Remove-Item $llamaInstallDir -Recurse -Force -ErrorAction SilentlyContinue
        }
        Warn $llamaProblem
        Warn "Using Ollama as the backend instead. It runs the same model."
        Write-Host "  To switch to llama.cpp later, run this installer again with -LlamaCpp." -ForegroundColor DarkGray
        $BACKEND = "ollama"
    } else {
        $LLAMACPP_PORT = 8080
    }
}

# ============================================================================
# Step 1b: Ollama environment variables (Ollama backend only)
# ============================================================================
if ($BACKEND -eq "ollama") {
    Step "Configuring Ollama environment"

    # Match OLLAMA_NUM_PARALLEL to the inference-queue slot count, from the same
    # headroom pre-server.ps1 computes when PRE starts.
    $numParallel = "1"
    if ($parallelHeadroom -ge 16) { $numParallel = "2" }

    $envVars = @{
        "OLLAMA_KEEP_ALIVE" = "24h"
        "OLLAMA_NUM_PARALLEL" = $numParallel
        "OLLAMA_MAX_LOADED_MODELS" = "2"
    }

    if ($gpuName) {
        # KV cache quantization matched to the model: q8_0 with q8_0 (lossless,
        # about half the VRAM of fp16), q4_0 with q4_K_M (most VRAM saved).
        $kvCacheType = if ($QUANT -match '^q4') { "q4_0" } else { "q8_0" }
        $envVars["OLLAMA_FLASH_ATTENTION"] = "1"         # CUDA Flash Attention: faster, smaller KV cache
        $envVars["OLLAMA_KV_CACHE_TYPE"] = $kvCacheType
        $envVars["OLLAMA_GPU_OVERHEAD"] = "256000000"    # 256MB instead of 512MB: room for more layers
    } else {
        # Reset, so a "1" left by an earlier install with a GPU does not stay
        $envVars["OLLAMA_FLASH_ATTENTION"] = "0"
    }

    $envChanged = $false
    foreach ($key in $envVars.Keys) {
        $existing = [Environment]::GetEnvironmentVariable($key, "User")
        if ($existing -ne $envVars[$key]) {
            [Environment]::SetEnvironmentVariable($key, $envVars[$key], "User")
            [Environment]::SetEnvironmentVariable($key, $envVars[$key], "Process")
            $envChanged = $true
        }
    }
    if ($gpuName) {
        Ok "Ollama environment set (KEEP_ALIVE=24h, FLASH_ATTENTION=1, KV_CACHE=$kvCacheType, NUM_PARALLEL=$numParallel)"
    } else {
        Ok "Ollama environment set (KEEP_ALIVE=24h, FLASH_ATTENTION=0, NUM_PARALLEL=$numParallel, MAX_LOADED=2)"
    }
    if ($envChanged -and $ollamaWasRunning) {
        Warn "Ollama was already running: quit it (tray icon > Quit Ollama) and start it again for these settings to apply."
    }
}

# ============================================================================
# Step 2: Pull the base model (Ollama downloads it for both local backends)
# ============================================================================
if ($LOCAL_MODEL -and $ollamaRunning) {
    Step "Pulling base model ($BASE_MODEL)"

    $modelList = (Invoke-Native ollama @("list")) -join "`n"
    $modelTag = $BASE_MODEL -replace '.*:', ''
    if ($modelList -match "gemma4.*$([regex]::Escape($modelTag))") {
        Ok "Base model already available."
    } else {
        Write-Host "  Downloading the $MODEL_SIZE_LABEL model ($QUANT). This may take a while..."
        Write-Host "  (The download resumes where it stopped if you interrupt it and run the installer again.)"
        & ollama pull $BASE_MODEL
        if ($LASTEXITCODE -ne 0) { Fail "The download of $BASE_MODEL did not finish. Run the installer again to resume it." }
        Ok "Base model downloaded."
    }
}

# ============================================================================
# Step 2b: Pull the embedding model
# ============================================================================
if ($ollamaRunning) {
    Step "Pulling embedding model (nomic-embed-text)"

    $modelList = (Invoke-Native ollama @("list")) -join "`n"
    if ($modelList -match "nomic-embed-text") {
        Ok "Embedding model already available."
    } else {
        Write-Host "  Downloading nomic-embed-text (~274MB)..."
        & ollama pull nomic-embed-text
        if ($LASTEXITCODE -ne 0) {
            Warn "nomic-embed-text was not downloaded - memory and document search will match keywords."
        } else {
            Ok "Embedding model downloaded."
        }
    }
}

# ============================================================================
# Step 3: Create the custom model from the Modelfile (Ollama backend only)
# ============================================================================
if ($BACKEND -eq "ollama" -and $ollamaRunning) {
    Step "Creating optimized model ($CUSTOM_MODEL)"

    $modelfile = Join-Path $ENGINE_DIR "Modelfile"
    if (-not (Test-Path $modelfile)) {
        Fail "Modelfile not found at $modelfile"
    }

    $effectiveModelfile = $modelfile
    if ($QUANT -ne "q8_0") {
        $tempModelfile = Join-Path $env:TEMP "pre-Modelfile-$QUANT"
        $content = Read-TextFile $modelfile
        $content = $content -replace 'FROM gemma4:26b-a4b-it-q8_0', "FROM $BASE_MODEL"
        Write-TextFile $tempModelfile $content
        $effectiveModelfile = $tempModelfile
        Ok "Using the Modelfile with the $QUANT base"
    }

    $modelList = (Invoke-Native ollama @("list")) -join "`n"
    $createIt = $true
    if ($modelList -match "(?m)^$([regex]::Escape($CUSTOM_MODEL))(:|\s)") {
        Ok "Custom model already exists."
        $createIt = Ask-YN "  Recreate it from the Modelfile? [y/N]" "N"
    }
    if ($createIt) {
        & ollama create $CUSTOM_MODEL -f $effectiveModelfile
        if ($LASTEXITCODE -ne 0) { Fail "Failed to create $CUSTOM_MODEL" }
        Ok "Custom model created ($QUANT, dynamic context, optimized batch size)."
    }
}

# -- Fast tier model (Gemma 4 E2B): quick replies to simple messages ----------
# Optional: a failure here must not stop the install.
$FAST_MODEL = "pre-gemma4-fast"
$fastModelfile = Join-Path $ENGINE_DIR "Modelfile.fast"
if ($LOCAL_MODEL -and $ollamaRunning -and (Test-Path $fastModelfile)) {
    $modelList = (Invoke-Native ollama @("list")) -join "`n"
    if ($modelList -match "(?m)^$([regex]::Escape($FAST_MODEL))(:|\s)") {
        Ok "Fast tier model already exists ($FAST_MODEL)"
    } else {
        Write-Host ""
        Write-Host "  PRE can answer simple messages with a small, fast model (gemma4:e2b, ~6GB download)."
        if (Ask-YN "  Add the fast tier model? [Y/n]" "Y") {
            if ($modelList -notmatch "gemma4:e2b") {
                & ollama pull gemma4:e2b
            }
            $modelList = (Invoke-Native ollama @("list")) -join "`n"
            if ($modelList -match "gemma4:e2b") {
                $null = Invoke-Native ollama @("create", $FAST_MODEL, "-f", $fastModelfile)
                if ($LASTEXITCODE -eq 0) {
                    Ok "Fast tier model created ($FAST_MODEL - Gemma 4 E2B)"
                } else {
                    Warn "$FAST_MODEL could not be created - simple messages use the main model."
                }
            } else {
                Warn "gemma4:e2b was not downloaded - simple messages use the main model."
            }
        } else {
            Write-Host "  Skipped. To add it later: ollama pull gemma4:e2b, then"
            Write-Host "    ollama create $FAST_MODEL -f engine\Modelfile.fast"
        }
    }
}

# ============================================================================
# Step 5: Web GUI dependencies
# ============================================================================
Step "Setting up Web GUI"

$PAGE_READER = ""
if (-not (Test-Path (Join-Path $WEB_DIR "package.json"))) {
    Fail "web\package.json is missing. Download PRE again: the copy in $REPO_DIR is incomplete."
}

Write-Host "  Installing web dependencies (a minute or two the first time)..."
Push-Location $WEB_DIR
try {
    $npmOut = Invoke-Native $NPM @("install", "--no-audit", "--no-fund", "--loglevel=error")
    $npmExit = $LASTEXITCODE
    if ($npmExit -ne 0) {
        # Once more: most failures here are a dropped connection
        Warn "npm install did not finish (exit code $npmExit). Trying once more..."
        $npmOut = Invoke-Native $NPM @("install", "--no-audit", "--no-fund", "--loglevel=error")
        $npmExit = $LASTEXITCODE
    }
} finally {
    Pop-Location
}
if ($npmExit -ne 0) {
    $npmOut | Select-Object -Last 25 | ForEach-Object { Write-Host "    $_" }
    Fail "npm install failed (exit code $npmExit). Fix what it reports above, then run the installer again - or run it by hand: cd `"$WEB_DIR`"; npm install"
}
if (-not (Test-Path (Join-Path $WEB_DIR "node_modules\express"))) {
    Fail "npm install reported success but web\node_modules is incomplete. Run it by hand: cd `"$WEB_DIR`"; npm install"
}
Ok "Web GUI dependencies installed"

# The page reader is an optional dependency: npm carries on when it cannot be
# fetched, so say which reader PRE ended up with.
Push-Location $WEB_DIR
try {
    $readerLines = Invoke-Native node @("-e", "console.log(JSON.stringify(require('./src/tools/web-reader').summary()))")
} finally {
    Pop-Location
}
try {
    $reader = ("$($readerLines | Select-Object -Last 1)" | ConvertFrom-Json)
    if ($reader.engine -eq "stealth-siphon") {
        $PAGE_READER = "stealth-siphon"
        if ($reader.render) {
            Ok "Web page reader: stealth-siphon (pages built with JavaScript are rendered in your browser engine)"
        } else {
            Ok "Web page reader: stealth-siphon"
            Warn "No Chrome, Edge or Brave was found, so pages built entirely with JavaScript cannot be rendered."
        }
    } else {
        $PAGE_READER = "built-in"
        Warn "Web page reader: built-in ($($reader.reason)). PRE works; pages built with JavaScript read poorly."
        if ($nodeStatus.State -eq "ok") {
            Warn "To add the full reader later: cd `"$WEB_DIR`"; npm install"
        }
    }
} catch {
    Warn "Could not check the web page reader: $($_.Exception.Message)"
}

# ============================================================================
# Step 5b: MCP Integration (Claude Desktop / Claude Code / Codex / Antigravity)
# ============================================================================
Step "MCP Integration (use PRE from Claude, Codex, Antigravity, or other AI tools)"

$MCP_STDIO_PATH = Join-Path $WEB_DIR "mcp-stdio.js"
$MCP_STDIO_PATH_FWD = $MCP_STDIO_PATH -replace '\\', '/'
$MCP_TOOLS_CONFIGURED = 0

# How PRE's model is described to the other tools
if ($LOCAL_MODEL) {
    $MODEL_BLURB = "Gemma 4 on this machine, $CTX_HUMAN context"
    $COST_BLURB = "at zero API token cost"
} elseif ($EXTERNAL_ON_THIS_MACHINE) {
    $MODEL_BLURB = "$EXTERNAL_LABEL on this machine"
    $COST_BLURB = "at zero API token cost"
} else {
    $MODEL_BLURB = "model served by $EXTERNAL_LABEL"
    $COST_BLURB = "on PRE's own model endpoint"
}

$PRE_DELEGATION_BLOCK = @"
## PRE -- Local AI Agent (MCP)

PRE is an AI agent running on this machine ($MODEL_BLURB).
It is available as an MCP tool to offload execution-heavy tasks $COST_BLURB.

### When to delegate to PRE (``pre_agent`` or ``pre_chat``):
- System info, disk, network, process checks
- File search, reading, and directory listing
- Git operations and status checks
- Shell command execution
- Summarization, translation, data formatting
- Simple factual questions
- Memory search (``pre_memory_search``)

### When to handle directly (do NOT delegate):
- Complex code generation and software architecture
- Security reviews and vulnerability analysis
- Nuanced multi-factor analysis and bug reasoning
- Any task where frontier reasoning quality is critical

### MCP tools:
- ``pre_agent`` -- Full agentic task with 70+ tools (file I/O, shell, web, desktop control, RAG, etc.)
- ``pre_chat`` -- Quick Q&A without tools (fastest)
- ``pre_memory_search`` -- Search PRE's persistent memory store
- ``pre_sessions`` -- List recent PRE sessions
"@

function Write-DelegationInstructions {
    param([string]$TargetFile, [string]$ToolName)
    if ((Test-Path $TargetFile) -and (Select-String -Path $TargetFile -Pattern "## PRE -- Local AI Agent" -Quiet)) {
        Ok "PRE delegation instructions already in $ToolName instructions."
    } else {
        $targetDir = Split-Path -Parent $TargetFile
        if ($targetDir -and -not (Test-Path $targetDir)) { New-Item -ItemType Directory -Force -Path $targetDir | Out-Null }
        # Appended as UTF-8 without a byte-order mark, whatever the file holds already
        $existing = ""
        if (Test-Path $TargetFile) { $existing = Read-TextFile $TargetFile }
        if ("$existing".Trim()) {
            Write-TextFile $TargetFile ($existing.TrimEnd() + "`n`n" + $PRE_DELEGATION_BLOCK + "`n")
        } else {
            Write-TextFile $TargetFile ($PRE_DELEGATION_BLOCK + "`n")
        }
        Ok "Wrote PRE delegation guidelines to $ToolName instructions."
    }
}

# -- Claude -------------------------------------------------------------------

$CLAUDE_DESKTOP_CONFIG = Join-Path $env:APPDATA "Claude\claude_desktop_config.json"
$CLAUDE_DETECTED = $false

# Claude Desktop (Windows)
if (Test-Path (Join-Path $env:APPDATA "Claude")) {
    $CLAUDE_DETECTED = $true
    Write-Host "  Claude Desktop detected."
    Write-Host ""
    Write-Host "  PRE can serve as an MCP tool for Claude, letting Claude hand"
    Write-Host "  execution-heavy tasks to PRE $COST_BLURB."
    Write-Host ""
    if (Ask-YN "  Add PRE to Claude Desktop? [Y/n]" "Y") {
        $result = Add-McpServerEntry $CLAUDE_DESKTOP_CONFIG $MCP_STDIO_PATH
        if ($result -eq "added") {
            Ok "PRE added to the Claude Desktop config."
            Warn "Restart Claude Desktop to activate."
            $MCP_TOOLS_CONFIGURED++
        } elseif ($result -eq "present") {
            Ok "PRE already configured in Claude Desktop."
            $MCP_TOOLS_CONFIGURED++
        } else {
            Warn "$CLAUDE_DESKTOP_CONFIG could not be read as JSON, so it was left unchanged."
            Warn "Add PRE by hand - see the README."
        }
    } else {
        Write-Host "  Skipped. You can add it later -- see the README."
    }
}

# Claude Code
if (Test-Path (Join-Path $env:USERPROFILE ".claude")) {
    $CLAUDE_DETECTED = $true
    Ok "Claude Code detected."
    Write-Host ""
    Write-Host "  To use PRE from Claude Code, add to your project .mcp.json or global settings:"
    Write-Host ""
    Write-Host "    {`"mcpServers`":{`"pre`":{`"command`":`"node`",`"args`":[`"$MCP_STDIO_PATH_FWD`"]}}}"
    Write-Host ""
}

# Delegation instructions for Claude (CLAUDE.md in the home folder)
if ($CLAUDE_DETECTED) {
    $CLAUDE_MD = Join-Path $env:USERPROFILE "CLAUDE.md"
    Write-DelegationInstructions $CLAUDE_MD "CLAUDE.md"
}

# -- Codex (OpenAI) -----------------------------------------------------------

$CODEX_CONFIG = Join-Path $env:USERPROFILE ".codex\config.toml"
if ((Test-Path (Join-Path $env:USERPROFILE ".codex")) -or (Get-Command codex -ErrorAction SilentlyContinue)) {
    Write-Host ""
    Write-Host "  Codex detected."
    Write-Host ""
    if (Ask-YN "  Add PRE as an MCP server for Codex? [Y/n]" "Y") {
        if ((Test-Path $CODEX_CONFIG) -and (Select-String -Path $CODEX_CONFIG -Pattern '\[mcp_servers\.pre\]' -Quiet)) {
            Ok "PRE already configured in Codex."
        } else {
            $tomlBlock = "`n[mcp_servers.pre]`ncommand = `"node`"`nargs = [`"$MCP_STDIO_PATH_FWD`"]`n"
            $existingToml = ""
            if (Test-Path $CODEX_CONFIG) { $existingToml = Read-TextFile $CODEX_CONFIG }
            Write-TextFile $CODEX_CONFIG ($existingToml.TrimEnd() + "`n" + $tomlBlock)
            Ok "PRE added to Codex config ($CODEX_CONFIG)."
            $MCP_TOOLS_CONFIGURED++
        }
        $CODEX_INSTRUCTIONS = Join-Path $env:USERPROFILE ".codex\instructions.md"
        Write-DelegationInstructions $CODEX_INSTRUCTIONS "Codex (instructions.md)"
    } else {
        Write-Host "  Skipped. Add manually to ~/.codex/config.toml -- see the README."
    }
}

# -- Antigravity (Google) -----------------------------------------------------

$ANTIGRAVITY_SETTINGS = Join-Path $env:USERPROFILE ".gemini\settings.json"
if ((Test-Path (Join-Path $env:USERPROFILE ".gemini")) -or (Test-Path (Join-Path $env:USERPROFILE ".antigravity")) -or (Get-Command agy -ErrorAction SilentlyContinue)) {
    Write-Host ""
    Write-Host "  Antigravity detected."
    Write-Host ""
    if (Ask-YN "  Add PRE as an MCP server for Antigravity? [Y/n]" "Y") {
        $result = Add-McpServerEntry $ANTIGRAVITY_SETTINGS $MCP_STDIO_PATH
        if ($result -eq "added") {
            Ok "PRE added to Antigravity settings ($ANTIGRAVITY_SETTINGS)."
            $MCP_TOOLS_CONFIGURED++
        } elseif ($result -eq "present") {
            Ok "PRE already configured in Antigravity."
        } else {
            Warn "$ANTIGRAVITY_SETTINGS could not be read as JSON, so it was left unchanged."
            Warn "Add PRE by hand - see the README."
        }
        if ($result -ne "unreadable") {
            $GEMINI_MD = Join-Path $env:USERPROFILE ".gemini\GEMINI.md"
            Write-DelegationInstructions $GEMINI_MD "Antigravity (GEMINI.md)"
        }
    } else {
        Write-Host "  Skipped. Add manually to ~/.gemini/settings.json -- see the README."
    }
}

# -- Summary ------------------------------------------------------------------

Write-Host ""
if ($MCP_TOOLS_CONFIGURED -gt 0) {
    Ok "Configured PRE as MCP tool for $MCP_TOOLS_CONFIGURED AI tool(s)."
}
Write-Host "  The MCP server starts PRE by itself -- no manual launch needed."
Write-Host "  See web\README.md for delegation guidelines."

# ============================================================================
# Step 6: ~/.pre/ and the model choice
# ============================================================================
Step "Setting up PRE data directories"

$dirs = @(
    "sessions", "memory", "memory\experience", "checkpoints",
    "artifacts", "rag", "workflows", "custom_tools",
    "training\exports", "agent-checkpoints"
)

$createdDirs = 0
foreach ($d in $dirs) {
    $fullPath = Join-Path $PRE_DIR $d
    if (-not (Test-Path $fullPath)) {
        New-Item -ItemType Directory -Path $fullPath -Force | Out-Null
        $createdDirs++
    }
}
Ok "Data directory: $PRE_DIR ($createdDirs folders created)"

# Context window. For a model PRE runs itself this file sets the size. With LM
# Studio or an endpoint, PRE asks the model server instead, and the file is
# left as it is.
$contextFile = Join-Path $PRE_DIR "context"
if ($LOCAL_MODEL) {
    Write-TextFile $contextFile "$OPTIMAL_CTX"
    Ok "Context window: $CTX_HUMAN -> ~/.pre/context"
} else {
    Ok "Context window: read from the model server when PRE starts ($EXTERNAL_LABEL)"
}

# The provider. LM Studio and endpoint settings were saved when they were entered.
if ($BACKEND -eq "llamacpp") {
    $llamaPort = if ($LLAMACPP_PORT) { $LLAMACPP_PORT } else { 8080 }
    $out = Invoke-Native node @($PROVIDER_HELPER, "--kind", "llamacpp", "--model", $BASE_MODEL, "--port", "$llamaPort", "--context", "$OPTIMAL_CTX")
    if ($LASTEXITCODE -eq 0) {
        Ok "Provider: llama.cpp -> ~/.pre/connections.json (PRE starts llama-server itself)"
    } else {
        $out | ForEach-Object { Write-Host "    $_" }
        Warn "The llama.cpp setting was not saved - choose llama.cpp in PRE's Settings > Model."
    }
} elseif ($BACKEND -eq "ollama") {
    # Back to Ollama if another provider was active (a fallback from llama.cpp,
    # or a switch away from an endpoint); saved endpoint settings are kept.
    $out = Invoke-Native node @($PROVIDER_HELPER, "--use", "ollama")
    if ($LASTEXITCODE -ne 0) {
        $out | ForEach-Object { Write-Host "    $_" }
        Warn "Could not switch PRE to Ollama - choose it in PRE's Settings > Model."
    } else {
        $out | Where-Object { "$_".Trim() } | ForEach-Object { Ok ("$_".Trim()) }
    }
}

# Default config files, only where there is none
$defaultConfigs = @{
    "hooks.json"    = '{"hooks":[]}'
    "mcp.json"      = '{"servers":{}}'
    "cron.json"     = '[]'
    "triggers.json" = '[]'
}

foreach ($file in $defaultConfigs.Keys) {
    $filePath = Join-Path $PRE_DIR $file
    if (-not (Test-Path $filePath)) {
        Write-TextFile $filePath ($defaultConfigs[$file] + "`n")
        Ok "Created $filePath"
    }
}

# ============================================================================
# Step 7: Optional - Whisper + FFmpeg for voice interface
# ============================================================================
Step "Voice Interface Setup (optional)"

$hasWhisper = Get-Command whisper -ErrorAction SilentlyContinue
$hasFfmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue

if ($hasWhisper -and $hasFfmpeg) {
    Ok "Whisper and FFmpeg already installed."
} else {
    Write-Host "  Voice input needs Whisper (speech to text) and FFmpeg (audio conversion)."
    if (-not $hasWhisper) { Write-Host "  - Whisper: not installed (pip install openai-whisper)" }
    if (-not $hasFfmpeg) { Write-Host "  - FFmpeg: not installed" }
    Write-Host ""

    if ((Get-Command winget -ErrorAction SilentlyContinue) -and -not $hasFfmpeg) {
        if (Ask-YN "  Install FFmpeg via winget? [y/N]" "N") {
            Install-WingetPackage "Gyan.FFmpeg"
            Refresh-Path
            if (Get-Command ffmpeg -ErrorAction SilentlyContinue) {
                Ok "FFmpeg installed."
            } else {
                Warn "FFmpeg will be found after you open a new terminal (or it did not install - see above)."
            }
        }
    }

    if (-not $hasWhisper) {
        Write-Host "  To install Whisper later: pip install openai-whisper"
    }
}

# ============================================================================
# Step 8: Optional - Auto-start at login
# ============================================================================
Step "Auto-start Setup (optional)"

$startupDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Startup"
$vbsPath = Join-Path $startupDir "PRE-Server.vbs"
$trayScript = Join-Path $WEB_DIR "pre-tray.ps1"
$serverScript = Join-Path $WEB_DIR "pre-server.ps1"

if (Test-Path $vbsPath) {
    Ok "Auto-start already configured."
} else {
    Write-Host "  PRE can start automatically when you log in."
    Write-Host "  Option 1: System tray icon (recommended) - status indicator, start/stop controls"
    Write-Host "  Option 2: Headless server only - no UI, just the server in background"
    Write-Host ""
    if (Ask-YN "  Enable auto-start? [y/N]" "N") {
        $useTray = Ask-YN "  Use system tray icon? (recommended) [Y/n]" "Y"
        $webDirWin = $WEB_DIR -replace '/', '\'
        $startScript = if ($useTray) { $trayScript } else { $serverScript }
        $startScriptWin = $startScript -replace '/', '\'
        $hidden = if ($useTray) { "-WindowStyle Hidden " } else { "" }
        # -quiet: the headless start runs in a hidden window, where nobody could
        # answer "Press Enter to exit" after an error
        $quietArg = if ($useTray) { "" } else { " -quiet" }

        $vbs = "Set WshShell = CreateObject(`"WScript.Shell`")`r`n"
        $vbs += "WshShell.CurrentDirectory = `"$webDirWin`"`r`n"
        $vbs += "WshShell.Run `"powershell.exe -NoProfile -ExecutionPolicy Bypass ${hidden}-File `"`"$startScriptWin`"`"$quietArg`", 0, False`r`n"
        # UTF-16: the one encoding Windows Script Host reads correctly whatever
        # characters the folder names contain
        if (-not (Test-Path $startupDir)) { New-Item -ItemType Directory -Path $startupDir -Force | Out-Null }
        [System.IO.File]::WriteAllText($vbsPath, $vbs, [System.Text.Encoding]::Unicode)
        if ($useTray) {
            Ok "Auto-start enabled with system tray: $vbsPath"
        } else {
            Ok "Auto-start enabled (headless): $vbsPath"
        }
    } else {
        Write-Host "  Skipped. Run the installer again to enable it."
    }
}

# ============================================================================
# Step 8b: Optional - tinygrad (NVIDIA GPU inference + LoRA training)
# ============================================================================
if ($gpuName) {
    Step "tinygrad Setup (optional: extra GPU models + LoRA training)"

    # Find Python 3.11+
    $tinygradPython = $null
    $pyVerText = ""
    foreach ($pyCmd in @("python3", "python", "py")) {
        if (-not (Get-Command $pyCmd -ErrorAction SilentlyContinue)) { continue }
        $pyVer = "$(Invoke-Native $pyCmd @('--version') | Select-Object -First 1)"
        if ($LASTEXITCODE -eq 0 -and $pyVer -match "(\d+)\.(\d+)") {
            if ([int]$Matches[1] -eq 3 -and [int]$Matches[2] -ge 11) {
                $tinygradPython = $pyCmd
                $pyVerText = $pyVer.Trim()
                break
            }
        }
    }

    if (-not $tinygradPython) {
        Write-Host "  Python 3.11+ was not found, so tinygrad is skipped."
        Write-Host "  To add it later: install Python from https://www.python.org/downloads/ and run the installer again."
    } else {
        $null = Invoke-Native $tinygradPython @("-c", "import tinygrad")
        $tgInstalled = ($LASTEXITCODE -eq 0)

        if ($tgInstalled) {
            $tgVer = (Invoke-Native $tinygradPython @("-c", "import tinygrad; print(tinygrad.__version__)")) -join ""
            Ok "tinygrad already installed (v$tgVer, $pyVerText)"
        } else {
            Write-Host "  tinygrad lets PRE run additional GGUF models on the GPU and fine-tune LoRA adapters."
            Write-Host "  It installs four Python packages with pip into $pyVerText :"
            Write-Host "  tinygrad, transformers, bottle and jinja2."
            Write-Host ""
            $tgDefault = if ($LOCAL_MODEL) { "Y" } else { "N" }
            $tgPrompt = if ($LOCAL_MODEL) { "  Install tinygrad? [Y/n]" } else { "  Install tinygrad? [y/N]" }
            if (Ask-YN $tgPrompt $tgDefault) {
                Write-Host "  Installing tinygrad..."
                $pipOut = Invoke-Native $tinygradPython @("-m", "pip", "install", "tinygrad", "--quiet")
                $null = Invoke-Native $tinygradPython @("-c", "import tinygrad")
                if ($LASTEXITCODE -eq 0) {
                    $tgVer = (Invoke-Native $tinygradPython @("-c", "import tinygrad; print(tinygrad.__version__)")) -join ""
                    Ok "tinygrad installed (v$tgVer)"
                    $tgInstalled = $true
                } else {
                    $pipOut | Select-Object -Last 5 | ForEach-Object { Write-Host "    $_" }
                    Warn "tinygrad was not installed. To try by hand: $tinygradPython -m pip install tinygrad"
                }
            } else {
                Write-Host "  Skipped."
            }
        }

        if ($tgInstalled) {
            # Server dependencies: transformers (tokenizer), bottle (HTTP), jinja2 (chat templates)
            $null = Invoke-Native $tinygradPython @("-c", "import transformers, bottle, jinja2")
            if ($LASTEXITCODE -ne 0) {
                Write-Host "  Installing tinygrad server dependencies..."
                $pipOut = Invoke-Native $tinygradPython @("-m", "pip", "install", "transformers", "bottle", "jinja2", "--quiet")
                $null = Invoke-Native $tinygradPython @("-c", "import transformers, bottle, jinja2")
            }
            if ($LASTEXITCODE -eq 0) {
                Ok "Server dependencies present (transformers, bottle, jinja2)"
            } else {
                Warn "Some dependencies are missing. To try by hand: $tinygradPython -m pip install transformers bottle jinja2"
            }

            # Verify GPU access
            $env:DEV = "NV"
            $tgDev = (Invoke-Native $tinygradPython @("-c", "from tinygrad import Device; print(Device.DEFAULT)") | Select-Object -Last 1)
            $tgDevOk = ($LASTEXITCODE -eq 0)
            Remove-Item Env:\DEV -ErrorAction SilentlyContinue
            if ($tgDevOk -and "$tgDev" -match "NV|CUDA") {
                Ok "GPU access verified via tinygrad (device: $tgDev)"
                $statusJson = @{ tinygrad = $true; python = $tinygradPython; device = "$tgDev"; verified = (Get-Date -Format "yyyy-MM-ddTHH:mm:ssZ") } | ConvertTo-Json -Compress
                Write-TextFile (Join-Path $PRE_DIR "tinygrad-status.json") ($statusJson + "`n")
            } else {
                Warn "tinygrad is installed but could not reach the GPU with DEV=NV."
            }
        }
    }
}

# ============================================================================
# Step 9: Pre-warm the model (Ollama backend only)
# ============================================================================
if ($BACKEND -eq "ollama" -and $ollamaRunning) {
    Step "Pre-warming model"

    Write-Host "  Loading the model into memory (this may take 30-60 seconds)..."
    try {
        $body = '{"model":"pre-gemma4","messages":[{"role":"user","content":"hi"}],"stream":false,"keep_alive":"24h","options":{"num_predict":1,"num_ctx":' + $OPTIMAL_CTX + '}}'
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:${PORT}/api/chat" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 300
        Ok "Model loaded and ready."
    } catch {
        Warn "Pre-warm failed (the model will load on the first message): $($_.Exception.Message)"
    }
}

# ============================================================================
# Step 10: The pre.cmd launcher
# ============================================================================
Step "Creating PRE launcher"

$preCmdPath = Join-Path $env:USERPROFILE ".local\bin\pre.cmd"
$preCmdDir = Split-Path $preCmdPath
if (-not (Test-Path $preCmdDir)) { New-Item -ItemType Directory -Path $preCmdDir -Force | Out-Null }

$serverPs1 = (Join-Path $WEB_DIR "pre-server.ps1") -replace '/', '\'
$preCmdLines = @("@echo off")
if ($serverPs1 -match '[^\x00-\x7F]') {
    # A folder name outside ASCII: have cmd.exe read the rest of this file as UTF-8
    $preCmdLines += "chcp 65001 >nul"
}
$preCmdLines += @(
    ":: PRE launcher: starts the model backend and the web server, then opens the browser.",
    "::   pre            start PRE and open it",
    "::   pre -status    is it running?",
    "::   pre -stop      stop it",
    "if `"%~1`"==`"`" (",
    "    powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$serverPs1`" -open",
    ") else (",
    "    powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$serverPs1`" %*",
    ")"
)
Write-TextFile $preCmdPath (($preCmdLines -join "`r`n") + "`r`n")
Ok "Created $preCmdPath"

# Add to PATH if needed
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (@("$userPath" -split ";") -notcontains $preCmdDir) {
    $newUserPath = if ($userPath) { "$preCmdDir;$userPath" } else { $preCmdDir }
    [Environment]::SetEnvironmentVariable("Path", $newUserPath, "User")
    $env:Path = "$preCmdDir;$env:Path"
    Ok "Added $preCmdDir to PATH"
    Warn "Open a new terminal for the PATH change to take effect."
}

# ============================================================================
# Step 11: Start menu and desktop icons
# ============================================================================
Step "App icons"

# PRE and PRE Terminal in the Start menu, and PRE on the desktop if wanted.
# Opening PRE from its icon starts it if needed and switches to its window if
# it is already open (web\launchers\pre-app.ps1).
$launcherScript = (Join-Path $WEB_DIR "launchers\install-launchers.ps1") -replace '/', '\'
$iconsInstalled = $false
if (Test-Path $launcherScript) {
    $launcherArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $launcherScript, "-Quiet")
    if (-not (Ask-YN "  Put a PRE icon on the desktop as well as in the Start menu? [Y/n]" "Y")) {
        $launcherArgs += "-NoDesktop"
    }
    $launcherOut = Invoke-Native "powershell.exe" $launcherArgs
    if ($LASTEXITCODE -eq 0) {
        $iconsInstalled = $true
        Ok "PRE and PRE Terminal are in the Start menu."
    } else {
        $launcherOut | Select-Object -Last 5 | ForEach-Object { Write-Host "    $_" }
        Warn "The Start menu icons could not be created. PRE still starts with Launch PRE.cmd."
    }
} else {
    Warn "web\launchers\install-launchers.ps1 not found - no Start menu icons."
}

# ============================================================================
# Done!
# ============================================================================
Step "Installation Complete!"

Write-Host ""
Ok "PRE is ready to use!"
Write-Host ""
Write-Host "  Start it:" -ForegroundColor Cyan
if ($iconsInstalled) {
    Write-Host "    Start menu > PRE   (right-click it to pin it to the taskbar)"
    Write-Host "    - or -"
}
Write-Host "    Double-click `"Launch PRE.cmd`" in $REPO_DIR"
Write-Host "    - or, in a new terminal -"
Write-Host "    pre"
Write-Host "  Then PRE opens at http://localhost:7749"
Write-Host ""
Write-Host "  Chat in a terminal instead: Start menu > PRE Terminal, or double-click `"PRE CLI.cmd`"" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Configuration:" -ForegroundColor Cyan
if ($BACKEND -eq "ollama") {
    Write-Host "    Model:          Gemma 4 26B $QUANT, run by Ollama"
    Write-Host "    Context window: $CTX_HUMAN ($OPTIMAL_CTX tokens)"
} elseif ($BACKEND -eq "llamacpp") {
    Write-Host "    Model:          Gemma 4 26B $QUANT, run by llama.cpp (started by PRE)"
    Write-Host "    Context window: $CTX_HUMAN ($OPTIMAL_CTX tokens)"
} else {
    $modelLine = $EXTERNAL_LABEL
    if ($EXTERNAL_MODEL) { $modelLine += ": $EXTERNAL_MODEL" }
    Write-Host "    Model:          $modelLine"
    if ($EXTERNAL_URL) { Write-Host "    Endpoint:       $EXTERNAL_URL" }
    Write-Host "    Context window: read from the model server; PRE shows it under the chat box"
}
if ($LOCAL_MODEL -and $OPTIMAL_CTX -lt 16384) {
    Warn "                    Smaller than PRE's own instructions and tools (about 11,000 tokens):"
    Warn "                    expect cut-off or confused answers. LM Studio or an API endpoint"
    Warn "                    will work better on this machine - run the installer again to switch."
}
if ($gpuName) {
    Write-Host "    GPU:            $gpuName"
}
if ($PAGE_READER) {
    Write-Host "    Web pages:      $PAGE_READER reader"
}
Write-Host "    Data directory: $PRE_DIR"
Write-Host ""
Write-Host "  To change the model later: Settings > Model in PRE, or run this installer again." -ForegroundColor DarkGray
Write-Host ""
if (-not $Yes) {
    Write-Host "  Press Enter to exit..." -ForegroundColor Gray
    $null = Read-Host
}
