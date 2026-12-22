# pre-app.ps1 - what PRE's Start menu and desktop icons run.
#
#   pre-app.ps1             open PRE, or switch to its window (starts PRE if needed)
#   pre-app.ps1 -Terminal   open the terminal chat in a new console window
#   pre-app.ps1 -Browser    open PRE in the default browser instead of its own window
#
# The shortcuts start this in a hidden PowerShell window, so anything that goes
# wrong is said in a message box. The work is done by web\pre-open.js.
#
# Windows PowerShell 5.1 compatible, ASCII only.

param(
    [switch]$Terminal,
    [switch]$Browser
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

$ErrorActionPreference = 'Stop'

function Show-Problem {
    param([string]$Text)
    try {
        Add-Type -AssemblyName System.Windows.Forms
        [void][System.Windows.Forms.MessageBox]::Show($Text, 'PRE')
    } catch {
        Write-Host $Text
    }
}

$webDir = Split-Path -Parent $PSScriptRoot
$open = Join-Path $webDir 'pre-open.js'

if (-not (Test-Path $open)) {
    Show-Problem "PRE was not found where this shortcut expects it ($webDir). Run install.cmd again from PRE's folder."
    exit 1
}

$node = Get-Command node -ErrorAction SilentlyContinue
if (-not $node) {
    Show-Problem "Node.js was not found. Run install.cmd again from PRE's folder."
    exit 1
}

$mode = 'gui'
if ($Terminal) { $mode = 'terminal' }
$nodeArgs = @($open, $mode)
if ($Browser) { $nodeArgs += '--browser' }

# pre-open.js shows its own message box when PRE cannot be started
& $node.Source @nodeArgs
exit $LASTEXITCODE
