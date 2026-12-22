# pre-uia.ps1 - PRE's Windows UI-automation helper (Microsoft UI Automation via .NET).
#
# Protocol (shared with pre-ax.swift on macOS and pre-atspi.py on Linux):
#   one JSON request in  ->  one JSON response on stdout, exit 0.
#   The request is passed as a base64(UTF-8 JSON) argument, or on stdin.
#   Every response carries "ok": true|false; failures add "code" and "error".
#
# Commands:
#   probe      {}                                      -> { trusted }
#   apps       {}                                      -> { apps: [{name,pid,active,windows}], front }
#   snapshot   { app?|pid?, window?, max?, deadlineMs? }
#                                                      -> { app, window, windows, menus, elements, truncated }
#   act        { app|pid, path, role, name, action, value?, window? }
#                                                      -> { did, frame, value? }
#   fill       { app|pid, path, role, name, text, clear?, submit? }
#                                                      -> { did, value, submitted }
#   menu       { app?|pid?, path: [..] }               -> { did } | available items on a miss
#
# Element records match the other platforms: p (path), k (kind), r (native
# control type), n (name), v (value), f (frame [x,y,w,h]), e (enabled),
# c (checked), s (selected), x (expanded), fo (focused).
#
# Written for Windows PowerShell 5.1 (ships with Windows 10/11). Keep this file
# pure ASCII: 5.1 reads BOM-less scripts in the ANSI code page.

param([string]$RequestB64 = '')

$ErrorActionPreference = 'Stop'

function Out-Json($obj) {
  $json = $obj | ConvertTo-Json -Depth 8 -Compress
  # ASCII-only output, so the console code page can never corrupt it.
  $json = [regex]::Replace($json, '[^\x00-\x7F]', { param($m) '\u{0:x4}' -f [int][char]$m.Value })
  [Console]::Out.Write($json)
  exit 0
}

function Fail($code, $message, $extra) {
  $o = @{ ok = $false; code = $code; error = $message }
  if ($extra) { foreach ($k in $extra.Keys) { $o[$k] = $extra[$k] } }
  Out-Json $o
}

$req = $null
try {
  if ($RequestB64) {
    $raw = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String($RequestB64))
  } else {
    $raw = [Console]::In.ReadToEnd()
  }
  $req = $raw | ConvertFrom-Json
} catch {
  Fail 'bad_request' 'expected one JSON object (base64 argument or stdin)' $null
}
if ($null -eq $req) { Fail 'bad_request' 'empty request' $null }

function Req($name, $default) {
  $p = $req.PSObject.Properties[$name]
  if ($null -ne $p -and $null -ne $p.Value -and "$($p.Value)" -ne '') { return $p.Value }
  return $default
}

# Longest value text returned for one element (snapshots trim further).
$script:ValueMax = 400
try { $script:ValueMax = [Math]::Max(40, [Math]::Min(20000, [int](Req 'maxValue' 400))) } catch { $script:ValueMax = 400 }

$cmd = Req 'cmd' ''

try {
  # Skipped when the types are already present (the test suite preloads stubs).
  if (-not ('System.Windows.Automation.AutomationElement' -as [type])) {
    Add-Type -AssemblyName UIAutomationClient
    Add-Type -AssemblyName UIAutomationTypes
    Add-Type -AssemblyName WindowsBase
  }
} catch {
  Fail 'unsupported' 'UI Automation is not available on this system (.NET UIAutomationClient could not be loaded).' @{ detail = "$_" }
}

$AE = [System.Windows.Automation.AutomationElement]
$AU = [System.Windows.Automation.Automation]
$TW = [System.Windows.Automation.TreeWalker]::ControlViewWalker
$VP = [System.Windows.Automation.ValuePattern]
$RVP = [System.Windows.Automation.RangeValuePattern]
$TP = [System.Windows.Automation.TogglePattern]
$SIP = [System.Windows.Automation.SelectionItemPattern]
$ECP = [System.Windows.Automation.ExpandCollapsePattern]
$IP = [System.Windows.Automation.InvokePattern]
$SCP = [System.Windows.Automation.ScrollItemPattern]

# One cross-process round-trip per element instead of one per property.
$script:Cache = New-Object System.Windows.Automation.CacheRequest
foreach ($prop in @($AE::NameProperty, $AE::ControlTypeProperty, $AE::IsEnabledProperty, $AE::IsOffscreenProperty,
    $AE::BoundingRectangleProperty, $AE::HasKeyboardFocusProperty, $AE::IsPasswordProperty,
    $AE::AutomationIdProperty, $AE::ClassNameProperty, $AE::HelpTextProperty, $AE::ProcessIdProperty)) {
  $script:Cache.Add($prop)
}

$Ellipsis = [string][char]0x2026
$ZeroWidth = '[' + [char]0x200B + [char]0x200C + [char]0x200D + [char]0xFEFF + [char]0xFFFC + ']'

function Clean($text, $limit) {
  if ($null -eq $text) { return '' }
  $t = [regex]::Replace("$text", $ZeroWidth, '')
  $t = ([regex]::Replace($t, '\s+', ' ')).Trim()
  if ($t.Length -gt $limit) { $t = $t.Substring(0, $limit - 1) + $Ellipsis }
  return $t
}

# Cached property when available, live property otherwise.
function P($el, $name) {
  try { return $el.Cached.$name } catch {}
  try { return $el.Current.$name } catch {}
  return $null
}

function RoleOf($el) {
  $ct = P $el 'ControlType'
  if ($null -eq $ct) { return '' }
  return ($ct.ProgrammaticName -replace '^ControlType\.', '')
}

function FrameOf($el) {
  $r = P $el 'BoundingRectangle'
  if ($null -eq $r) { return ,@() }
  try {
    if ($r.IsEmpty -or [double]::IsInfinity($r.Width) -or [double]::IsNaN($r.X)) { return ,@() }
    return ,@([int]$r.X, [int]$r.Y, [int]$r.Width, [int]$r.Height)
  } catch { return ,@() }
}

function Intersects($a, $b) {
  return ($a[0] -lt ($b[0] + $b[2])) -and ($b[0] -lt ($a[0] + $a[2])) -and ($a[1] -lt ($b[1] + $b[3])) -and ($b[1] -lt ($a[1] + $a[3]))
}

function Get-Children($el) {
  $kids = New-Object 'System.Collections.Generic.List[object]'
  try {
    $c = $TW.GetFirstChild($el, $script:Cache)
    while ($null -ne $c -and $kids.Count -lt 1500) {
      $kids.Add($c)
      $c = $TW.GetNextSibling($c, $script:Cache)
    }
  } catch {}
  return ,$kids.ToArray()
}

function Get-Pattern($el, $patternType) {
  $p = $null
  try { if ($el.TryGetCurrentPattern($patternType::Pattern, [ref]$p)) { return $p } } catch {}
  return $null
}

$script:ProcNames = @{}
function Proc-Name($procId) {
  if (-not $script:ProcNames.ContainsKey($procId)) {
    $n = ''
    try { $n = (Get-Process -Id $procId -ErrorAction Stop).ProcessName } catch {}
    $script:ProcNames[$procId] = $n
  }
  return $script:ProcNames[$procId]
}

# -- Role -> kind, labels ------------------------------------------------------

$SkipRoles = @('ScrollBar', 'TitleBar', 'Thumb', 'ToolTip', 'Separator', 'ProgressBar')
$LeafKinds = @('text', 'field', 'secure', 'slider', 'stepper', 'checkbox', 'radio', 'link', 'button')
$Captioned = @('row', 'button', 'link', 'menuitem', 'tab', 'checkbox', 'radio', 'menu')

function Get-Kind($role, $el, $parentRole) {
  switch ($role) {
    'Button' { return 'button' }
    'SplitButton' { return 'button' }
    'HeaderItem' { return 'button' }
    'Hyperlink' { return 'link' }
    'Edit' { if (P $el 'IsPassword') { return 'secure' } else { return 'field' } }
    'Document' {
      # An editor (Notepad, Word) is a field; a read-only page is a container.
      $vp = Get-Pattern $el $VP
      if ($null -ne $vp) { try { if (-not $vp.Current.IsReadOnly) { return 'field' } } catch {} }
      return ''
    }
    'CheckBox' { return 'checkbox' }
    'RadioButton' { return 'radio' }
    'ComboBox' { return 'combo' }
    'MenuItem' { if ($parentRole -eq 'MenuBar') { return 'menu' } else { return 'menuitem' } }
    'Slider' { return 'slider' }
    'Spinner' { return 'stepper' }
    'TabItem' { return 'tab' }
    'ListItem' { return 'row' }
    'TreeItem' { return 'row' }
    'DataItem' { return 'row' }
    'Text' { return 'text' }
    default { return '' }
  }
}

function Get-Label($el, $kind) {
  $limit = 120
  if ($kind -eq 'text') { $limit = 200 }
  $name = Clean (P $el 'Name') $limit
  if ($name) { return $name }
  try {
    $lb = $el.Current.LabeledBy
    if ($null -ne $lb) {
      $n = Clean $lb.Current.Name 120
      if ($n) { return $n }
    }
  } catch {}
  if ($kind -ne 'field' -and $kind -ne 'secure' -and $kind -ne 'text') {
    $seen = 0
    foreach ($k in (Get-Children $el)) {
      $seen++
      if ($seen -gt 6) { break }
      if ((RoleOf $k) -eq 'Text') {
        $n = Clean (P $k 'Name') 80
        if ($n) { return $n }
      }
    }
  }
  $help = Clean (P $el 'HelpText') 80
  if ($help) { return $help }
  $aid = P $el 'AutomationId'
  if ($aid -and "$aid".Length -lt 40 -and "$aid" -notmatch '^\d+$') { return (Clean $aid 40) }
  return ''
}

function Get-Value($el, $kind) {
  if ($kind -eq 'secure') { return $null }
  if ($kind -eq 'slider' -or $kind -eq 'stepper') {
    $rv = Get-Pattern $el $RVP
    if ($null -ne $rv) { try { return "$($rv.Current.Value)" } catch {} }
  }
  $vp = Get-Pattern $el $VP
  if ($null -ne $vp) { try { return (Clean $vp.Current.Value $script:ValueMax) } catch {} }
  return $null
}

function Get-Checked($el) {
  $tp = Get-Pattern $el $TP
  if ($null -ne $tp) { try { return ("$($tp.Current.ToggleState)" -eq 'On') } catch {} }
  $sp = Get-Pattern $el $SIP
  if ($null -ne $sp) { try { return [bool]$sp.Current.IsSelected } catch {} }
  return $null
}

# -- Apps and windows ----------------------------------------------------------

$ShellClasses = @('Progman', 'WorkerW', 'Shell_TrayWnd', 'Shell_SecondaryTrayWnd')

function Get-TopWindows {
  return ,(Get-Children $AE::RootElement)
}

function Get-ForegroundTop {
  $el = $null
  try { $el = $AE::FocusedElement } catch {}
  $hops = 0
  while ($null -ne $el -and $hops -lt 60) {
    $parent = $null
    try { $parent = $TW.GetParent($el) } catch {}
    if ($null -eq $parent -or $AU::Compare($parent, $AE::RootElement)) { return $el }
    $el = $parent
    $hops++
  }
  return $null
}

# Returns @{ procId; name; wins } for the requested (or foreground) app, or $null.
function Find-App($name, $procId) {
  $tops = Get-TopWindows
  $targetPid = 0
  if ($procId) {
    $targetPid = [int]$procId
  } elseif ($name) {
    $q = ("$name".ToLower() -replace '\.exe$', '').Trim()
    $cands = @()
    foreach ($w in $tops) {
      $wp = [int](P $w 'ProcessId')
      $cands += ,@{ pid = $wp; proc = (Proc-Name $wp).ToLower(); title = (Clean (P $w 'Name') 200).ToLower() }
    }
    $tests = @(
      { param($c) $c.proc -eq $q },
      { param($c) $c.proc -and $c.proc.Contains($q.Replace(' ', '')) },
      { param($c) $c.title -and $c.title.Contains($q) },
      { param($c) $c.proc.Length -ge 3 -and $q.Replace(' ', '').Contains($c.proc) }
    )
    foreach ($test in $tests) {
      foreach ($c in $cands) {
        if (& $test $c) { $targetPid = $c.pid; break }
      }
      if ($targetPid) { break }
    }
  } else {
    $top = Get-ForegroundTop
    if ($null -ne $top) { $targetPid = [int](P $top 'ProcessId') }
    if (-not $targetPid) {
      foreach ($w in $tops) {
        if ($ShellClasses -notcontains (P $w 'ClassName') -and (Clean (P $w 'Name') 80)) { $targetPid = [int](P $w 'ProcessId'); break }
      }
    }
  }
  if (-not $targetPid) { return $null }
  $wins = New-Object 'System.Collections.Generic.List[object]'
  foreach ($w in $tops) {
    if ([int](P $w 'ProcessId') -eq $targetPid -and -not (P $w 'IsOffscreen')) { $wins.Add($w) }
  }
  if ($wins.Count -eq 0) {
    foreach ($w in $tops) { if ([int](P $w 'ProcessId') -eq $targetPid) { $wins.Add($w) } }
  }
  return @{ procId = $targetPid; name = (Proc-Name $targetPid); wins = $wins.ToArray() }
}

# The element to operate on: an open menu or popup first (top of the z-order),
# then a named window, then the frontmost window - descending into a modal
# dialog when the window owns one.
function Pick-Root($app, $title) {
  $wins = $app.wins
  if ($null -eq $wins -or $wins.Count -eq 0) { return $null }
  $root = $null
  $index = 0
  if ($title) {
    $t = "$title".ToLower()
    for ($i = 0; $i -lt $wins.Count; $i++) {
      if ((Clean (P $wins[$i] 'Name') 200).ToLower() -eq $t) { $root = $wins[$i]; $index = $i; break }
    }
    if ($null -eq $root) {
      for ($i = 0; $i -lt $wins.Count; $i++) {
        if ((Clean (P $wins[$i] 'Name') 200).ToLower().Contains($t)) { $root = $wins[$i]; $index = $i; break }
      }
    }
  }
  if ($null -eq $root) { $root = $wins[0]; $index = 0 }
  $isMenu = ((RoleOf $root) -eq 'Menu')
  $hops = 0
  while ($hops -lt 4) {
    $dialog = $null
    foreach ($k in (Get-Children $root)) {
      if ((RoleOf $k) -eq 'Window' -and -not (P $k 'IsOffscreen')) { $dialog = $k; break }
    }
    if ($null -eq $dialog) { break }
    $root = $dialog
    $hops++
  }
  return @{ el = $root; index = $index; menu = $isMenu }
}

function Target-App {
  $name = Req 'app' $null
  $app = Find-App $name (Req 'pid' $null)
  if ($null -eq $app) {
    $running = @()
    foreach ($w in (Get-TopWindows)) {
      $n = Proc-Name ([int](P $w 'ProcessId'))
      if ($n -and $running -notcontains $n -and (Clean (P $w 'Name') 80)) { $running += $n }
    }
    $msg = 'No active app.'
    if ($name) { $msg = "No running app matches `"$name`"." }
    Fail 'no_app' $msg @{ running = @($running | Sort-Object) }
  }
  return $app
}

# -- Snapshot traversal --------------------------------------------------------

$script:Elements = New-Object 'System.Collections.Generic.List[object]'
$script:Visited = 0
$script:Truncated = $false
$script:Texts = 0
$script:MaxElements = [int](Req 'max' 220)
$script:MaxNodes = [int](Req 'maxNodes' 3000)
$script:MaxTexts = [Math]::Max(20, [int]($script:MaxElements / 2))
$script:Deadline = [DateTime]::UtcNow.AddMilliseconds([int](Req 'deadlineMs' 4500))

function Exhausted {
  return ($script:Elements.Count -ge $script:MaxElements) -or ($script:Visited -ge $script:MaxNodes) -or ([DateTime]::UtcNow -gt $script:Deadline)
}

function Add-Record($el, $kind, $role, $label, $path, $frame) {
  $rec = [ordered]@{ p = $path; k = $kind; r = $role; n = $label; f = $frame; e = [bool](P $el 'IsEnabled') }
  if ($kind -eq 'field' -or $kind -eq 'combo' -or $kind -eq 'slider' -or $kind -eq 'stepper') {
    $v = Get-Value $el $kind
    if ($null -ne $v) {
      if ($kind -eq 'field') { $rec['v'] = Clean $v 160 } elseif ("$v" -ne '' -and "$v" -ne $label) { $rec['v'] = Clean $v 80 }
    }
  }
  if ($kind -eq 'checkbox' -or $kind -eq 'radio' -or $kind -eq 'menuitem') {
    $c = Get-Checked $el
    if ($null -ne $c -and ($kind -ne 'menuitem' -or $c)) { $rec['c'] = $c }
  }
  if ($kind -eq 'row' -or $kind -eq 'tab') {
    $sp = Get-Pattern $el $SIP
    if ($null -ne $sp) { try { if ($sp.Current.IsSelected) { $rec['s'] = $true } } catch {} }
  }
  if ($kind -eq 'row' -or $kind -eq 'combo' -or $kind -eq 'menuitem' -or $kind -eq 'menu') {
    $ep = Get-Pattern $el $ECP
    if ($null -ne $ep) {
      try {
        $state = "$($ep.Current.ExpandCollapseState)"
        if ($state -ne 'LeafNode') { $rec['x'] = ($state -eq 'Expanded' -or $state -eq 'PartiallyExpanded') }
      } catch {}
    }
  }
  if (P $el 'HasKeyboardFocus') { $rec['fo'] = $true }
  $script:Elements.Add($rec)
}

function Walk($el, $path, $depth, $clip, $suppressText, $parentRole) {
  if (Exhausted) { $script:Truncated = $true; return }
  $script:Visited++
  $role = RoleOf $el
  if ($SkipRoles -contains $role) { return }
  if ($depth -gt 0 -and (P $el 'IsOffscreen')) { return }
  $frame = FrameOf $el
  $hasArea = ($frame.Count -eq 4 -and $frame[2] -gt 0 -and $frame[3] -gt 0)
  if ($hasArea -and $null -ne $clip -and $clip.Count -eq 4 -and -not (Intersects $frame $clip)) { return }

  $kind = Get-Kind $role $el $parentRole
  $childSuppress = $suppressText
  if ($kind) {
    $label = Get-Label $el $kind
    $emit = $false
    if ($kind -eq 'text') {
      if (-not $suppressText -and $hasArea -and $label -and $script:Texts -lt $script:MaxTexts) { $script:Texts++; $emit = $true }
    } elseif (@('field', 'secure', 'combo', 'slider', 'stepper') -contains $kind) {
      $emit = $hasArea
    } else {
      $emit = ($hasArea -and [bool]$label)
    }
    if ($emit) {
      Add-Record $el $kind $role $label $path $frame
      if ($Captioned -contains $kind) { $childSuppress = $true }
    }
  }
  if ($LeafKinds -contains $kind -or $depth -ge 60) { return }

  $i = 0
  foreach ($child in (Get-Children $el)) {
    Walk $child ($path + '.' + $i) ($depth + 1) $clip $childSuppress $role
    $i++
    if (Exhausted) { $script:Truncated = $true; return }
  }
}

# -- Resolving a path back to a live element -----------------------------------

function Resolve-Element($app, $path, $role, $name) {
  $picked = Pick-Root $app (Req 'window' $null)
  if ($null -eq $picked) { return $null }
  $root = $picked.el
  $tail = ''
  if ("$path".Contains('/')) { $tail = "$path".Substring("$path".IndexOf('/') + 1) }
  $cur = $root
  foreach ($part in ($tail -split '\.')) {
    if ($part -eq '') { continue }
    $kids = Get-Children $cur
    $idx = [int]$part
    if ($idx -ge 0 -and $idx -lt $kids.Count) { $cur = $kids[$idx] } else { $cur = $null; break }
  }
  if ($null -ne $cur -and (RoleOf $cur) -eq $role) {
    if (-not $name -or (Get-Label $cur (Get-Kind $role $cur '')) -eq $name) { return @{ el = $cur; exact = $true } }
  }
  if (-not $name) { return $null }
  # The UI shifted: look for the same control type + name under the root.
  try {
    $ctField = [System.Windows.Automation.ControlType].GetField($role)
    if ($null -ne $ctField) {
      $cond = New-Object System.Windows.Automation.AndCondition(
        (New-Object System.Windows.Automation.PropertyCondition($AE::NameProperty, "$name")),
        (New-Object System.Windows.Automation.PropertyCondition($AE::ControlTypeProperty, $ctField.GetValue($null))))
      $hit = $root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $cond)
      if ($null -ne $hit) { return @{ el = $hit; exact = $false } }
    }
  } catch {}
  return $null
}

function Press-Element($el, $kind) {
  $ip = Get-Pattern $el $IP
  if ($null -ne $ip) { $ip.Invoke(); return 'invoke' }
  $sp = Get-Pattern $el $SIP
  if ($null -ne $sp) { $sp.Select(); return 'select' }
  $tp = Get-Pattern $el $TP
  if ($null -ne $tp) { $tp.Toggle(); return 'toggle' }
  $ep = Get-Pattern $el $ECP
  if ($null -ne $ep) {
    if ("$($ep.Current.ExpandCollapseState)" -eq 'Expanded') { $ep.Collapse(); return 'collapse' }
    $ep.Expand(); return 'expand'
  }
  return ''
}

function Norm-Menu($s) {
  return ("$s".ToLower().Replace($Ellipsis, '').Replace('...', '').Replace('&', '') -replace '\t.*$', '').Trim()
}

function Menu-Items($scope) {
  $items = New-Object 'System.Collections.Generic.List[object]'
  try {
    $cond = New-Object System.Windows.Automation.PropertyCondition($AE::ControlTypeProperty, [System.Windows.Automation.ControlType]::MenuItem)
    foreach ($it in $scope.FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond)) {
      if (Clean $it.Current.Name 80) { $items.Add($it) }
    }
  } catch {}
  return ,$items.ToArray()
}

function Menu-Titles($items) {
  $out = @()
  foreach ($it in $items) {
    $t = Clean $it.Current.Name 80
    if (-not $it.Current.IsEnabled) { $t = $t + ' (disabled)' }
    if ($out.Count -lt 80) { $out += $t }
  }
  return ,$out
}

# -- Commands ------------------------------------------------------------------

try {
  switch ($cmd) {

    'probe' {
      $count = (Get-TopWindows).Count
      Out-Json @{ ok = $true; trusted = $true; windows = $count }
    }

    'apps' {
      $front = ''
      $ft = Get-ForegroundTop
      $frontPid = 0
      if ($null -ne $ft) { $frontPid = [int](P $ft 'ProcessId'); $front = Proc-Name $frontPid }
      $byPid = [ordered]@{}
      foreach ($w in (Get-TopWindows)) {
        $title = Clean (P $w 'Name') 80
        if (-not $title -or $ShellClasses -contains (P $w 'ClassName')) { continue }
        $wp = [int](P $w 'ProcessId')
        if (-not $byPid.Contains("$wp")) { $byPid["$wp"] = @{ name = (Proc-Name $wp); pid = $wp; active = ($wp -eq $frontPid); windows = @() } }
        if ($byPid["$wp"].windows.Count -lt 6) { $byPid["$wp"].windows += $title }
      }
      Out-Json @{ ok = $true; apps = @($byPid.Values); front = $front }
    }

    'snapshot' {
      $started = [DateTime]::UtcNow
      $app = Target-App
      $response = [ordered]@{ ok = $true; app = @{ name = $app.name; pid = $app.procId } }
      $titles = @()
      foreach ($w in $app.wins) { $t = Clean (P $w 'Name') 80; if ($titles.Count -lt 12) { $titles += $t } }
      $response['windows'] = $titles
      $picked = Pick-Root $app (Req 'window' $null)
      if ($null -eq $picked) {
        $response['root'] = 'none'; $response['elements'] = @(); $response['truncated'] = $false
        Out-Json $response
      }
      $root = $picked.el
      $rootFrame = FrameOf $root
      $clip = $null
      if ($rootFrame.Count -eq 4 -and $rootFrame[2] -gt 0) { $clip = $rootFrame }
      Walk $root 'w/' 0 $clip $false ''
      foreach ($rec in $script:Elements) { $rec['p'] = $rec['p'].Replace('/.', '/') }
      if ($picked.menu) { $response['root'] = 'menu' } else { $response['root'] = 'window' }
      $response['window'] = @{ title = (Clean (P $root 'Name') 80); index = $picked.index; frame = $rootFrame }
      $menus = @()
      foreach ($rec in $script:Elements) { if ($rec['k'] -eq 'menu' -and $rec['n'] -ne 'System') { $menus += $rec['n'] } }
      if ($menus.Count -gt 0) { $response['menus'] = $menus }
      $response['elements'] = $script:Elements.ToArray()
      $response['truncated'] = $script:Truncated
      $response['ms'] = [int]([DateTime]::UtcNow - $started).TotalMilliseconds
      Out-Json $response
    }

    { $_ -eq 'act' -or $_ -eq 'fill' } {
      $app = Target-App
      $role = Req 'role' ''
      $found = Resolve-Element $app (Req 'path' 'w/') $role (Req 'name' '')
      if ($null -eq $found) { Fail 'stale' 'That element is no longer on screen. Look again and use the new element numbers.' $null }
      $el = $found.el
      $frame = FrameOf $el
      $kind = Get-Kind $role $el ''
      $enabled = $true
      try { $enabled = [bool]$el.Current.IsEnabled } catch {}
      $did = ''

      if ($cmd -eq 'fill') {
        if (-not $enabled) { Fail 'disabled' 'That field is disabled.' @{ frame = $frame } }
        $text = "$(Req 'text' '')"
        try { $el.SetFocus() } catch {}
        $vp = Get-Pattern $el $VP
        if ($null -eq $vp) { Fail 'no_action' 'This field cannot be filled directly - click its position, then type.' @{ frame = $frame } }
        $readOnly = $false
        try { $readOnly = [bool]$vp.Current.IsReadOnly } catch {}
        if ($readOnly) { Fail 'no_action' 'This field is read-only.' @{ frame = $frame } }
        $newValue = $text
        if (-not (Req 'clear' $true)) { try { $newValue = "$($vp.Current.Value)" + $text } catch {} }
        try { $vp.SetValue($newValue) } catch { Fail 'no_action' 'Filling the field failed - click its position, then type.' @{ frame = $frame; detail = "$_" } }
        Start-Sleep -Milliseconds 80
        $response = [ordered]@{ ok = $true; did = 'set_value'; frame = $frame; exact = $found.exact; submitted = $false }
        if ($kind -ne 'secure') {
          $v = Get-Value $el $kind
          if ($null -ne $v) { $response['value'] = $v }
        }
        Out-Json $response
      }

      $action = Req 'action' 'press'
      switch ($action) {
        'press' {
          if (-not $enabled) { Fail 'disabled' 'That control is disabled.' @{ frame = $frame } }
          $did = Press-Element $el $kind
          if (-not $did) { Fail 'no_action' 'This element has no press action - click its position instead.' @{ frame = $frame } }
        }
        'focus' {
          try { $el.SetFocus(); $did = 'focus' } catch { Fail 'no_action' 'Could not focus the element - click its position instead.' @{ frame = $frame } }
        }
        'set_value' {
          $value = Req 'value' ''
          if ($kind -eq 'slider' -or $kind -eq 'stepper') {
            $rv = Get-Pattern $el $RVP
            if ($null -ne $rv) { $rv.SetValue([double]$value); $did = 'set_value' }
          } else {
            $vp = Get-Pattern $el $VP
            if ($null -ne $vp) { $vp.SetValue("$value"); $did = 'set_value' }
          }
          if (-not $did) { Fail 'no_action' 'This element''s value cannot be set directly.' @{ frame = $frame } }
        }
        'toggle' {
          $current = Get-Checked $el
          $wantRaw = $req.PSObject.Properties['value']
          $want = (-not $current)
          if ($null -ne $wantRaw -and $null -ne $wantRaw.Value) { $want = [bool]$wantRaw.Value }
          if ($null -ne $current -and $current -eq $want) { $did = 'already' }
          else {
            $did = Press-Element $el $kind
            if (-not $did) { Fail 'no_action' 'This control cannot be toggled directly - click its position instead.' @{ frame = $frame } }
          }
        }
        { $_ -eq 'expand' -or $_ -eq 'collapse' } {
          $ep = Get-Pattern $el $ECP
          if ($null -eq $ep) { Fail 'no_action' 'This element cannot be expanded directly.' @{ frame = $frame } }
          if ($action -eq 'expand') { $ep.Expand() } else { $ep.Collapse() }
          $did = $action
        }
        'scroll_to' {
          $sc = Get-Pattern $el $SCP
          if ($null -eq $sc) { Fail 'no_action' 'This element cannot be scrolled into view directly.' @{ frame = $frame } }
          $sc.ScrollIntoView(); $did = 'scroll_to'
        }
        'show_menu' { Fail 'no_action' 'No context menu action - right-click its position instead.' @{ frame = $frame } }
        'info' { $did = 'info' }
        default { Fail 'bad_request' "Unknown act action `"$action`"." $null }
      }

      $response = [ordered]@{ ok = $true; did = $did; frame = $frame; exact = $found.exact }
      if ($action -ne 'press') {
        Start-Sleep -Milliseconds 60
        $v = Get-Value $el $kind
        if ($null -ne $v) { $response['value'] = $v }
        try { $response['focused'] = [bool]$el.Current.HasKeyboardFocus } catch {}
      }
      Out-Json $response
    }

    'menu' {
      $app = Target-App
      $picked = Pick-Root $app (Req 'window' $null)
      if ($null -eq $picked) { Fail 'no_window' 'The app has no open window.' $null }
      $bar = $null
      try {
        $cond = New-Object System.Windows.Automation.PropertyCondition($AE::ControlTypeProperty, [System.Windows.Automation.ControlType]::MenuBar)
        foreach ($b in $picked.el.FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond)) {
          if ("$($b.Current.Name)" -ne 'System') { $bar = $b; break }
        }
      } catch {}
      if ($null -eq $bar) { Fail 'no_menu' 'This app has no classic menu bar. Use see, then click its menu or ribbon button and pick the item.' $null }

      $path = @(Req 'path' @())
      $level = Get-Children $bar
      $level = @($level | Where-Object { (RoleOf $_) -eq 'MenuItem' })
      if ($path.Count -eq 0) { Out-Json @{ ok = $true; menus = (Menu-Titles $level) } }

      $current = $null
      $opened = $null
      for ($i = 0; $i -lt $path.Count; $i++) {
        $want = Norm-Menu $path[$i]
        $current = $null
        foreach ($it in $level) { if ((Norm-Menu $it.Current.Name) -eq $want) { $current = $it; break } }
        if ($null -eq $current) { foreach ($it in $level) { if ((Norm-Menu $it.Current.Name).StartsWith($want)) { $current = $it; break } } }
        if ($null -eq $current) {
          $avail = Menu-Titles $level
          if ($null -ne $opened) { try { (Get-Pattern $opened $ECP).Collapse() } catch {} }
          $where = ' in the menu bar'
          if ($i -gt 0) { $where = ' in ' + (($path[0..($i - 1)]) -join ' > ') }
          Fail 'no_item' ("No menu item `"" + $path[$i] + "`"" + $where + '.') @{ available = $avail }
        }
        $last = ($i -eq $path.Count - 1)
        if (-not $last -or $path.Count -eq 1 -or (Req 'list' $false)) {
          # Open this level so its items exist, then read them.
          $ep = Get-Pattern $current $ECP
          if ($null -ne $ep) { try { $ep.Expand() } catch {} } else { $ipx = Get-Pattern $current $IP; if ($null -ne $ipx) { try { $ipx.Invoke() } catch {} } }
          if ($null -eq $opened) { $opened = $current }
          Start-Sleep -Milliseconds 280
          $next = Menu-Items $current
          if ($next.Count -eq 0) {
            # Classic Win32 menus pop up as a separate top-level window.
            $mcond = New-Object System.Windows.Automation.AndCondition(
              (New-Object System.Windows.Automation.PropertyCondition($AE::ControlTypeProperty, [System.Windows.Automation.ControlType]::Menu)),
              (New-Object System.Windows.Automation.PropertyCondition($AE::ProcessIdProperty, [int]$app.procId)))
            # Search the desktop's direct children only (a Descendants search
            # from the root is very slow), then the window's own subtree.
            $searches = @(
              @{ scope = $AE::RootElement; depth = [System.Windows.Automation.TreeScope]::Children },
              @{ scope = $picked.el; depth = [System.Windows.Automation.TreeScope]::Descendants }
            )
            foreach ($search in $searches) {
              $popup = $null
              try { $popup = $search.scope.FindFirst($search.depth, $mcond) } catch {}
              if ($null -ne $popup) { $next = Menu-Items $popup; if ($next.Count -gt 0) { break } }
            }
          }
          if ($last) {
            $items = Menu-Titles $next
            try { (Get-Pattern $opened $ECP).Collapse() } catch {}
            if ($items.Count -gt 0) { Out-Json @{ ok = $true; did = 'list'; items = $items } }
            break
          }
          if ($next.Count -eq 0) {
            try { (Get-Pattern $opened $ECP).Collapse() } catch {}
            Fail 'no_item' ("`"" + $path[$i] + "`" has no submenu.") $null
          }
          $level = $next
        }
      }
      if (-not $current.Current.IsEnabled) {
        if ($null -ne $opened) { try { (Get-Pattern $opened $ECP).Collapse() } catch {} }
        Fail 'disabled' ("The menu item `"" + ($path -join ' > ') + "`" is disabled right now.") $null
      }
      $did = Press-Element $current 'menuitem'
      if (-not $did) { Fail 'no_action' 'The menu item could not be chosen.' $null }
      Out-Json @{ ok = $true; did = $did; item = (Clean $current.Current.Name 80) }
    }

    default { Fail 'bad_request' "Unknown command `"$cmd`"." $null }
  }
} catch {
  Fail 'error' "$($_.Exception.Message)" @{ at = "$($_.InvocationInfo.ScriptLineNumber)" }
}
