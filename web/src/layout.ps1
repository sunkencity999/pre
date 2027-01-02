param([int]$ProcessId, [string]$From, [string]$To)
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=New-Object System.Text.UTF8Encoding($false)
Add-Type -AssemblyName System.Windows.Forms
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class Layout {
  [StructLayout(LayoutKind.Sequential)] public struct Rect {public int Left,Top,Right,Bottom;}
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr w,out Rect r);
  [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr w);
  [DllImport("user32.dll")] public static extern bool IsZoomed(IntPtr w);
  [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr w,IntPtr after,int x,int y,int cx,int cy,uint flags);
}
'@
$p=Get-Process -Id $ProcessId
$h=$p.MainWindowHandle
if($h -eq 0 -or [Layout]::IsIconic($h) -or [Layout]::IsZoomed($h)){throw 'Choose a normal window'}
$area=[System.Windows.Forms.Screen]::FromHandle($h).WorkingArea
function Read-Bounds {
    $r=New-Object Layout+Rect
    if(-not [Layout]::GetWindowRect($h,[ref]$r)){throw 'Window unavailable'}
    return @($r.Left,$r.Top,($r.Right-$r.Left),($r.Bottom-$r.Top))
}
if ($To) {
    if ($From -ne ((Read-Bounds) -join ',') -or $To -notmatch '^-?\d+,-?\d+,\d+,\d+$') {throw 'Window moved'}
    $a=[int[]]($To -split ',')
    if (-not [Layout]::SetWindowPos($h,[IntPtr]::Zero,$a[0],$a[1],$a[2],$a[3],20)){throw 'Window refused'}
    Start-Sleep -Milliseconds 180
}
@{pid=$ProcessId;handle=$h.ToInt64();name=$p.ProcessName;bounds=@(Read-Bounds)
  desktop=@{x=$area.X;y=$area.Y;w=$area.Width;h=$area.Height}} | ConvertTo-Json -Depth 3 -Compress
