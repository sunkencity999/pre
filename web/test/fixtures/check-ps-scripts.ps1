# Test helper: checks PowerShell scripts without running them.
#   - each script must parse
#   - each C# block passed to Add-Type as a here-string must compile
# Input: a JSON file { name: script, ... }. Output: one JSON object per line.
param([Parameter(Mandatory = $true)][string]$Path)

$scripts = Get-Content -Raw -Path $Path | ConvertFrom-Json
foreach ($p in $scripts.PSObject.Properties) {
  $result = [ordered]@{ name = $p.Name; parses = $true; parseError = ''; compiled = 0; compileError = '' }

  $tokens = $null; $errors = $null
  [void][System.Management.Automation.Language.Parser]::ParseInput([string]$p.Value, [ref]$tokens, [ref]$errors)
  if ($errors.Count -gt 0) {
    $result.parses = $false
    $result.parseError = $errors[0].Message
  }

  $blocks = [regex]::Matches([string]$p.Value, "(?s)Add-Type @'\r?\n(.*?)\r?\n'@")
  foreach ($b in $blocks) {
    # Give each compilation its own type name so repeated definitions do not clash.
    $code = $b.Groups[1].Value
    $m = [regex]::Match($code, 'public class (\w+)')
    if ($m.Success) { $code = $code -replace ('\b' + $m.Groups[1].Value + '\b'), ($m.Groups[1].Value + '_' + [guid]::NewGuid().ToString('N')) }
    try {
      Add-Type -TypeDefinition $code -ErrorAction Stop
      $result.compiled++
    } catch {
      $result.compileError = ($_.Exception.Message -split "`n")[0]
    }
  }
  [pscustomobject]$result | ConvertTo-Json -Compress
}
