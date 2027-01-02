# A WMI brightness level is a supported hardware step, not necessarily every percentage.
param(
    [ValidateRange(-1,100)][int]$Percent = -1,
    [ValidateRange(-1,100)][int]$Previous = -1,
    [string]$Panel = ''
)
$ErrorActionPreference = 'Stop'
$monitors = @(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness | Where-Object { $_.Active })
if ($monitors.Count -ne 1) { throw 'No single active brightness controller' }
$monitor = $monitors[0]
$methods = @(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods |
    Where-Object { $_.Active -and $_.InstanceName -eq $monitor.InstanceName })
$hash = [System.Security.Cryptography.SHA256]::Create()
try {
    $id = [BitConverter]::ToString($hash.ComputeHash([Text.Encoding]::UTF8.GetBytes($monitor.InstanceName))).Replace('-', '')
} finally { $hash.Dispose() }
$levels = @($monitor.Level | ForEach-Object { [int]$_ } | Where-Object { $_ -gt 0 -and $_ -le 100 } | Sort-Object -Unique)
if ($Percent -ge 0) {
    if ($methods.Count -ne 1 -or $Panel -ne $id -or $Previous -ne $monitor.CurrentBrightness -or $Percent -notin $levels) {
        throw 'Display changed or step unavailable'
    }
    $result = Invoke-CimMethod -InputObject $methods[0] -MethodName WmiSetBrightness -Arguments @{Timeout=[uint32]0; Brightness=[byte]$Percent}
    if ($result.ReturnValue -ne 0) { throw 'Brightness change refused' }
}
@{id=$id;raw=[int]$monitor.CurrentBrightness;levels=$levels;writable=($methods.Count -eq 1 -and $levels.Count -gt 0)} | ConvertTo-Json -Compress
