# install-launchers.ps1 - put PRE's icons in the Start menu and on the desktop.
#
#   Start menu > PRE > PRE            open PRE, or switch to its window
#   Start menu > PRE > PRE Terminal   the terminal chat
#   Desktop > PRE                     (leave out with -NoDesktop)
#
# Opening PRE from its icon starts it if it is not running, and switches to its
# window if it is (web\pre-open.js, through pre-app.ps1). Pin "PRE" to the
# taskbar or to Start from its right-click menu. macOS and Linux have
# install-launchers.sh.
#
#   install-launchers.ps1               install or refresh
#   install-launchers.ps1 -Uninstall    remove the shortcuts
#   install-launchers.ps1 -NoDesktop    Start menu only
#   install-launchers.ps1 -Quiet        print nothing but errors
#   -StartMenuDir, -DesktopDir          other folders (tests)
#
# Windows PowerShell 5.1 compatible, ASCII only.

param(
    [switch]$Uninstall,
    [switch]$NoDesktop,
    [switch]$Quiet,
    [string]$StartMenuDir = '',
    [string]$DesktopDir = ''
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

$launchersDir = $PSScriptRoot
$webDir = Split-Path -Parent $launchersDir
$rootDir = Split-Path -Parent $webDir
$iconDir = Join-Path $webDir 'public\icons'

if (-not $StartMenuDir) { $StartMenuDir = Join-Path ([Environment]::GetFolderPath('Programs')) 'PRE' }
if (-not $DesktopDir) { $DesktopDir = [Environment]::GetFolderPath('DesktopDirectory') }

function Say {
    param([string]$Text)
    if (-not $Quiet) { Write-Host $Text }
}

$guiLink = Join-Path $StartMenuDir 'PRE.lnk'
$terminalLink = Join-Path $StartMenuDir 'PRE Terminal.lnk'
$desktopLink = Join-Path $DesktopDir 'PRE.lnk'

if ($Uninstall) {
    foreach ($link in @($guiLink, $terminalLink, $desktopLink)) {
        if (Test-Path $link) { Remove-Item -Force $link }
    }
    if ((Test-Path $StartMenuDir) -and -not (Get-ChildItem -Force $StartMenuDir)) { Remove-Item -Force $StartMenuDir }
    Say "  Removed PRE's shortcuts."
    exit 0
}

$appScript = Join-Path $launchersDir 'pre-app.ps1'
$cliScript = Join-Path $rootDir 'PRE CLI.cmd'
$guiIcon = Join-Path $iconDir 'pre.ico'
$terminalIcon = Join-Path $iconDir 'pre-terminal.ico'
foreach ($needed in @($appScript, $cliScript, $guiIcon, $terminalIcon)) {
    if (-not (Test-Path $needed)) {
        Write-Error "install-launchers: $needed is missing."
        exit 1
    }
}

$powershellExe = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
if (-not (Test-Path $powershellExe)) { $powershellExe = 'powershell.exe' }
$cmdExe = $env:ComSpec
if (-not $cmdExe) { $cmdExe = 'cmd.exe' }

$shell = New-Object -ComObject WScript.Shell

function New-PreShortcut {
    param(
        [string]$Path,
        [string]$Target,
        [string]$Arguments,
        [string]$Icon,
        [string]$Description,
        [int]$WindowStyle
    )
    $dir = Split-Path -Parent $Path
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $lnk = $shell.CreateShortcut($Path)
    $lnk.TargetPath = $Target
    $lnk.Arguments = $Arguments
    $lnk.WorkingDirectory = $rootDir
    $lnk.IconLocation = "$Icon,0"
    $lnk.Description = $Description
    $lnk.WindowStyle = $WindowStyle
    $lnk.Save()
}

# The GUI shortcut starts a hidden PowerShell (window style 7: minimized, so
# not even a flash), which runs pre-app.ps1.
$guiArgs = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$appScript`""
# cmd /c ""path with spaces"": the outer pair of quotes is cmd's own
$terminalArgs = "/c `"`"$cliScript`"`""

New-PreShortcut -Path $guiLink -Target $powershellExe -Arguments $guiArgs -Icon $guiIcon `
    -Description 'PRE - open PRE, or switch to its window' -WindowStyle 7
New-PreShortcut -Path $terminalLink -Target $cmdExe -Arguments $terminalArgs -Icon $terminalIcon `
    -Description 'PRE - chat in a terminal' -WindowStyle 1
Say "  PRE and PRE Terminal -> Start menu ($StartMenuDir)"

if (-not $NoDesktop) {
    New-PreShortcut -Path $desktopLink -Target $powershellExe -Arguments $guiArgs -Icon $guiIcon `
        -Description 'PRE - open PRE, or switch to its window' -WindowStyle 7
    Say "  PRE -> Desktop ($DesktopDir)"
}
Say "  Right-click PRE in the Start menu to pin it to the taskbar."
exit 0
