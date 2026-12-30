# PRE Web GUI - Windows Server Launcher
# PowerShell equivalent of pre-server.sh. "Launch PRE.cmd", the pre.cmd
# launcher, the tray app's auto-start and the headless auto-start all run this.
#
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File pre-server.ps1
#        powershell -File pre-server.ps1 -open      start, then open the browser
#        powershell -File pre-server.ps1 -status    is it running?
#        powershell -File pre-server.ps1 -stop      stop it
#        powershell -File pre-server.ps1 -quiet     never wait for a key (login auto-start)
#        (--open, --status, --stop and --quiet are accepted too)
#
# Keep this file plain ASCII and Windows PowerShell 5.1 compatible (see the
# note at the top of install.ps1).

param(
    [switch]$status,
    [switch]$stop,
    [switch]$open,
    [switch]$quiet
)
if ($args -contains "--status") { $status = $true }
if ($args -contains "--stop") { $stop = $true }
if ($args -contains "--open") { $open = $true }
if ($args -contains "--quiet") { $quiet = $true }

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

$WEB_PORT = if ($env:PRE_WEB_PORT) { [int]$env:PRE_WEB_PORT } else { 7749 }
$OLLAMA_PORT = if ($env:PRE_PORT) { $env:PRE_PORT } else { 11434 }
$PRE_URL = "http://localhost:$WEB_PORT"
$SCRIPT_DIR = Split-Path -Parent $MyInvocation.MyCommand.Path
$CONTEXT_FILE = Join-Path $env:USERPROFILE ".pre\context"

# Context window for the Ollama model (the installer writes this file)
$NUM_CTX = 131072
if (Test-Path $CONTEXT_FILE) {
    $ctx = "$(Get-Content $CONTEXT_FILE -Raw)".Trim()
    if ($ctx -match '^\d+$' -and [long]$ctx -ge 2048 -and [long]$ctx -le 16777216) { $NUM_CTX = [int]$ctx }
}

function Test-PortOpen {
    param([int]$Port)
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $client.Connect("localhost", $Port)
        return $true
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

# Run a short script in a hidden PowerShell that outlives nothing: it ends by
# itself. Used for the two things that should not hold up the server start.
function Start-Hidden {
    param([string]$Script)
    $encoded = [Convert]::ToBase64String([System.Text.Encoding]::Unicode.GetBytes($Script))
    Start-Process -FilePath "powershell.exe" -WindowStyle Hidden -ArgumentList @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-EncodedCommand", $encoded
    ) | Out-Null
}

# A fatal error keeps the window open so it can be read. The login auto-start
# runs this script in a hidden window (-quiet): nobody could press Enter there
# and PowerShell would stay behind for good, so the reason goes to a log file.
function Exit-Fatal {
    param([string]$Message)
    if ($quiet) {
        try {
            $logDir = Join-Path $env:USERPROFILE ".pre\logs"
            if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir -Force | Out-Null }
            $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
            Add-Content -Path (Join-Path $logDir "server-start.log") -Value "$stamp  $Message"
        } catch {}
    } else {
        $null = Read-Host "  Press Enter to exit"
    }
    exit 1
}

# -- Status --
if ($status) {
    try {
        $statusData = Invoke-RestMethod -Uri "$PRE_URL/api/status" -TimeoutSec 5
        $provider = if ($statusData.provider) { $statusData.provider } else { "ollama" }
        Write-Host "PRE server is running on port $WEB_PORT (provider: $provider)"
        if ($statusData.model) { Write-Host "Model: $($statusData.model)" }
        if ($statusData.model_ctx) {
            Write-Host "Context window: $($statusData.model_ctx) tokens"
        } else {
            Write-Host "Context window: $NUM_CTX tokens"
        }
        exit 0
    } catch {
        if (Test-PortOpen $WEB_PORT) {
            Write-Host "Something is listening on port $WEB_PORT, but it did not answer as PRE"
        } else {
            Write-Host "PRE server is not running"
        }
        exit 1
    }
}

# -- Stop --
if ($stop) {
    $conns = Get-NetTCPConnection -LocalPort $WEB_PORT -State Listen -ErrorAction SilentlyContinue
    if ($conns) {
        # Not $pid: that name is PowerShell's own, read-only
        $procIds = @($conns | ForEach-Object { $_.OwningProcess } | Select-Object -Unique)
        foreach ($procId in $procIds) {
            Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
            Write-Host "Stopped process $procId"
        }
    } else {
        Write-Host "No PRE server process found on port $WEB_PORT"
    }
    exit 0
}

# -- Already running? --
if (Test-PortOpen $WEB_PORT) {
    Write-Host "PRE is already running on port $WEB_PORT."
    if ($open) {
        Write-Host "Opening $PRE_URL ..."
        Start-Process $PRE_URL
    }
    exit 0
}

# -- Which model backend is configured --
$PROVIDER = "ollama"
$connFile = Join-Path $env:USERPROFILE ".pre\connections.json"
if (Test-Path $connFile) {
    try {
        $connData = [System.IO.File]::ReadAllText($connFile, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
        if ($connData._provider -and $connData._provider.active) {
            $PROVIDER = "$($connData._provider.active)"
        } elseif ($connData._provider -and $connData._provider.type) {
            $PROVIDER = "$($connData._provider.type)"
        }
    } catch {}
}

# -- NVIDIA GPU (decides the Ollama settings below) --
# With several cards, the one with the most memory counts.
$hasNvidia = $false
$detectedVramGB = 0
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    try {
        $nvOut = @(& nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>$null)
        foreach ($line in $nvOut) {
            if ("$line".Trim() -match '^\d+$') {
                $hasNvidia = $true
                $gb = [int][math]::Round([int]"$line".Trim() / 1024)
                if ($gb -gt $detectedVramGB) { $detectedVramGB = $gb }
            }
        }
    } catch {}
}

# -- Ollama environment (read by "ollama serve" if this script starts it) --
$env:OLLAMA_KEEP_ALIVE = "24h"
$env:OLLAMA_MAX_LOADED_MODELS = "2"   # the model + nomic-embed-text

# OLLAMA_NUM_PARALLEL: 2 slots when the memory left after the model is 16GB or
# more. With a discrete GPU the model lives in VRAM, so that is what counts.
$totalMemGB = 0
if ($hasNvidia -and $detectedVramGB -gt 0) {
    $totalMemGB = $detectedVramGB
} else {
    $totalMemGB = [int][math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
}
$modelEstGB = if ($totalMemGB -ge 48) { 28 } else { 15 }
$headroomGB = $totalMemGB - $modelEstGB - 4   # 4GB for the GPU driver and the OS
$env:OLLAMA_NUM_PARALLEL = if ($headroomGB -ge 16) { "2" } else { "1" }

if ($hasNvidia) {
    # KV cache matched to the model: q8_0 is only installed when VRAM >= 28GB
    $kvType = if ($detectedVramGB -ge 28) { "q8_0" } else { "q4_0" }
    $env:OLLAMA_FLASH_ATTENTION = "1"
    $env:OLLAMA_KV_CACHE_TYPE = $kvType
    $env:OLLAMA_GPU_OVERHEAD = "256000000"
} else {
    # Off, so a "1" left by an earlier install with a GPU is not inherited
    $env:OLLAMA_FLASH_ATTENTION = "0"
}

Write-Host "PRE Server starting..."
Write-Host "  Model backend: $PROVIDER"
if ($PROVIDER -eq "ollama") { Write-Host "  Context window: $NUM_CTX tokens" }
if ($hasNvidia) { Write-Host "  NVIDIA GPU: ${detectedVramGB}GB VRAM" }

# -- Ollama: the model when it is the backend, embeddings otherwise --
# Needed for "ollama"; with any other backend it is started only if it is
# installed, and nothing is said when it is not.
$ollamaNeeded = ($PROVIDER -eq "ollama")
$ollamaExe = Get-Command ollama -ErrorAction SilentlyContinue
$ollamaRunning = $false
try {
    Invoke-RestMethod -Uri "http://127.0.0.1:$OLLAMA_PORT/api/tags" -TimeoutSec 2 | Out-Null
    $ollamaRunning = $true
    Write-Host "  Ollama: already running"
} catch {}

if (-not $ollamaRunning) {
    if ($ollamaExe) {
        Write-Host "  Starting Ollama..."
        Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden
        $retries = 0
        while ($retries -lt 30) {
            Start-Sleep -Seconds 1
            try {
                Invoke-RestMethod -Uri "http://127.0.0.1:$OLLAMA_PORT/api/tags" -TimeoutSec 2 | Out-Null
                $ollamaRunning = $true
                break
            } catch {}
            $retries++
        }
        if ($ollamaRunning) {
            Write-Host "  Ollama: started"
        } else {
            Write-Host "  WARNING: Ollama did not start within 30 seconds"
        }
    } elseif ($ollamaNeeded) {
        Write-Host "  WARNING: Ollama is PRE's model backend but was not found." -ForegroundColor Yellow
        Write-Host "           Install it from https://ollama.com, or run install.cmd to pick another backend." -ForegroundColor Yellow
    }
}

# -- Load the Ollama model in the background (the server does not wait for it) --
if ($ollamaRunning -and $PROVIDER -eq "ollama") {
    Write-Host "  Loading the model in the background..."
    # /api/chat, not /api/generate: the chat endpoint makes Ollama allocate the
    # full KV cache at the requested num_ctx.
    Start-Hidden @"
try {
    `$body = '{"model":"pre-gemma4","messages":[{"role":"user","content":"hi"}],"stream":false,"keep_alive":"24h","options":{"num_predict":1,"num_ctx":$NUM_CTX}}'
    Invoke-RestMethod -Uri 'http://127.0.0.1:$OLLAMA_PORT/api/chat' -Method Post -Body `$body -ContentType 'application/json' -TimeoutSec 600 | Out-Null
} catch {}
"@
}

# -- The Node.js web server --
Set-Location $SCRIPT_DIR

$nodeExe = Get-Command node -ErrorAction SilentlyContinue
if (-not $nodeExe) {
    Write-Host "  FATAL: Node.js was not found. Run install.cmd, or install Node.js 20.19+ from https://nodejs.org" -ForegroundColor Red
    Exit-Fatal "Node.js was not found. Run install.cmd, or install Node.js 20.19+ from https://nodejs.org"
}

if (-not (Test-Path (Join-Path $SCRIPT_DIR "node_modules\express"))) {
    Write-Host "  PRE's dependencies are not installed. Running npm install..." -ForegroundColor Yellow
    $npm = if (Get-Command npm.cmd -ErrorAction SilentlyContinue) { "npm.cmd" } else { "npm" }
    & $npm install --no-audit --no-fund
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path (Join-Path $SCRIPT_DIR "node_modules\express"))) {
        Write-Host "  FATAL: npm install failed. Cannot start the server." -ForegroundColor Red
        Write-Host "  Run install.cmd again, or by hand: cd `"$SCRIPT_DIR`"; npm install" -ForegroundColor Yellow
        Exit-Fatal "npm install failed, so the server could not start. Run install.cmd again."
    }
}

$env:PRE_PORT = $OLLAMA_PORT

Write-Host "  Starting web server on port $WEB_PORT..."
if ($open) {
    Write-Host "  Your browser opens at $PRE_URL once it is up. Close this window to stop PRE."
    Start-Hidden @"
for (`$i = 0; `$i -lt 180; `$i++) {
    `$c = New-Object System.Net.Sockets.TcpClient
    try {
        `$c.Connect('localhost', $WEB_PORT)
        `$c.Close()
        Start-Process '$PRE_URL'
        break
    } catch {
        `$c.Close()
        Start-Sleep -Milliseconds 500
    }
}
"@
}

# Node.js in the foreground: PowerShell waits until it exits, and everything it
# prints goes to this window.
$proc = Start-Process -FilePath "node" -ArgumentList "server.js" `
    -WorkingDirectory $SCRIPT_DIR -NoNewWindow -Wait -PassThru

if ($proc.ExitCode -ne 0) {
    Write-Host ""
    Write-Host "  Server exited with code $($proc.ExitCode)" -ForegroundColor Red
    Write-Host "  To see why, run it by hand: cd `"$SCRIPT_DIR`"; node server.js" -ForegroundColor Yellow
    Write-Host ""
    Exit-Fatal "The server exited with code $($proc.ExitCode). To see why, run it by hand: cd `"$SCRIPT_DIR`"; node server.js"
}
