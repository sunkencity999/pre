# Test harness: preload the UI Automation stubs, then run the real helper.
param([string]$RequestB64 = '')
Add-Type -TypeDefinition (Get-Content -Raw (Join-Path $PSScriptRoot 'uia-stub.cs'))
& (Join-Path $PSScriptRoot '..' '..' 'src' 'tools' 'native' 'pre-uia.ps1') $RequestB64
