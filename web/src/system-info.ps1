# Read-only inventory and fixed playback keys on the interactive host.
param([Parameter(Mandatory=$true)][ValidateSet('audio','power','workspace','storage','peripherals','apps','network','toggle','next','previous')][string]$Area)
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=New-Object System.Text.UTF8Encoding($false)
if ($Area -in @('toggle','next','previous')) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class MediaKeys {
  [DllImport("user32.dll")]
  public static extern void keybd_event(byte key, byte scan, uint flags, UIntPtr extra);
}
'@
    $key = @{toggle=179;next=176;previous=177}[$Area]
    [MediaKeys]::keybd_event($key,0,0,[UIntPtr]::Zero)
    [MediaKeys]::keybd_event($key,0,2,[UIntPtr]::Zero)
    exit 0
}
$result = switch ($Area) {
    'network' {
        @(Get-NetConnectionProfile | Select-Object -First 12 InterfaceAlias,IPv4Connectivity,IPv6Connectivity)
    }
    'audio' { @(Get-CimInstance Win32_SoundDevice | Select-Object -First 16 Name,Status) }
    'power' {
        Add-Type -AssemblyName System.Windows.Forms
        $s = [System.Windows.Forms.SystemInformation]::PowerStatus
        @{line=$s.PowerLineStatus.ToString(); battery=$s.BatteryChargeStatus.ToString()
          remainingFraction=$s.BatteryLifePercent; plan=(& "$env:SystemRoot\System32\powercfg.exe" /getactivescheme)}
    }
    'workspace' {
        Add-Type -AssemblyName System.Windows.Forms
        @{apps=@(Get-Process | Where-Object {$_.MainWindowHandle -ne 0 -and $_.ProcessName -notmatch 'holon'} | Select-Object -First 48 @{n='name';e={$_.ProcessName}},@{n='pid';e={$_.Id}})
          displays=@([System.Windows.Forms.Screen]::AllScreens | ForEach-Object {
          @{width=$_.Bounds.Width;height=$_.Bounds.Height;primary=$_.Primary;x=$_.Bounds.X;y=$_.Bounds.Y}
        })}
    }
    'storage' { @(Get-CimInstance Win32_LogicalDisk -Filter 'DriveType=3' | Select-Object -First 16 DeviceID,Size,FreeSpace) }
    'peripherals' {
        @{printers=@(Get-CimInstance Win32_Printer | Select-Object -First 12 Name,PrinterStatus,WorkOffline)
          devices=@(Get-CimInstance Win32_PnPEntity -Filter "Present=TRUE AND (PNPClass='USB' OR PNPClass='Bluetooth')" | Select-Object -First 24 Name,Status)}
    }
    'apps' { @(Get-Process | Where-Object {$_.MainWindowHandle -ne 0} | Select-Object -First 32 ProcessName,Responding,WorkingSet64) }
}
ConvertTo-Json -InputObject $result -Depth 4 -Compress
