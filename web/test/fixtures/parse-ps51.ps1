# Parse each script the way Windows PowerShell 5.1 reads a file without a byte-order mark: as Windows-1252.
$Files = $args
[System.Text.Encoding]::RegisterProvider([System.Text.CodePagesEncodingProvider]::Instance)
$ansi = [System.Text.Encoding]::GetEncoding(1252)
foreach ($f in $Files) {
    $bytes = [System.IO.File]::ReadAllBytes($f)
    $text = if ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF) { [System.Text.Encoding]::UTF8.GetString($bytes, 3, $bytes.Length - 3) } else { $ansi.GetString($bytes) }
    $tokens = $null; $errors = $null
    $null = [System.Management.Automation.Language.Parser]::ParseInput($text, [ref]$tokens, [ref]$errors)
    if ($errors.Count) {
        Write-Output "FAIL $f : $($errors.Count) parse error(s) when read as Windows-1252"
        $errors | Select-Object -First 3 | ForEach-Object { Write-Output "     line $($_.Extent.StartLineNumber): $($_.Message)" }
    } else { Write-Output "ok   $f" }
}
