# Headless Lamplight AMD bench for the Legion Go: no Claude needed while it runs.
# Runs go-bench.ps1 one config at a time, waits for the chip to cool below -CoolC between configs,
# logs temperature / GPU load / tok/s every 5 s (watch-heat.ps1) and stops a config at -MaxC.
# Then merges every config's json into one summary.txt. Cleans up every llama-server it started.
# Usage: run-go-bench.ps1 -Bin <build dir> -Model <gguf> [-Mtp embedded|<mtp gguf>] -Out <folder> [-CoolC 60] [-MaxC 95]
param([Parameter(Mandatory)][string]$Bin, [Parameter(Mandatory)][string]$Model, [string]$Mtp = '',
      [Parameter(Mandatory)][string]$Out, [double]$CoolC = 60, [double]$MaxC = 95, [string[]]$Only = @())
$here = $PSScriptRoot
New-Item -ItemType Directory -Force $Out | Out-Null
$all = 'vk-plain','vk-plain-exact','vk-mtp3','vk-mtp3-exact','vk-mtp7','vk-mtp7-rows16','vk-mtp7-exact','vk-best'
if (-not $Mtp) { $all = $all | ? { $_ -like 'vk-plain*' } }
if ($Only.Count) { $all = $all | ? { $Only -contains $_ } }
function Temp { try { [math]::Round(((Get-Counter '\Thermal Zone Information(*)\Temperature' -ErrorAction Stop).CounterSamples[0].CookedValue - 273.15), 1) } catch { $null } }
$log = Join-Path $Out 'run-go-bench.log'
foreach ($c in $all) {
  $t0 = Get-Date
  while (($t = Temp) -and $t -gt $CoolC -and ((Get-Date) - $t0).TotalMinutes -lt 20) { Start-Sleep 10 }
  "$(Get-Date -Format HH:mm:ss) $c start at $(Temp) C" | Tee-Object $log -Append
  $d = Join-Path $Out $c
  $al = @('-NoProfile','-ExecutionPolicy','Bypass','-File',"`"$here\go-bench.ps1`"",'-Bin',"`"$Bin`"",'-Model',"`"$Model`"",'-Out',"`"$d`"",'-Only',$c)
  if ($Mtp) { $al += @('-Mtp', "`"$Mtp`"") }
  $p = Start-Process powershell -ArgumentList $al -WindowStyle Hidden -PassThru
  $w = Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',"`"$here\watch-heat.ps1`"",'-Out',"`"$d`"",'-BenchPid',$p.Id,'-Bin',"`"$Bin`"",'-MaxC',$MaxC -WindowStyle Hidden -PassThru
  $p.WaitForExit(); $w.WaitForExit(15000) | Out-Null
  Get-Process llama-server -ErrorAction SilentlyContinue | ? { $_.Path -like "$Bin*" } | Stop-Process -Force
  $stop = Get-Content (Join-Path $d 'heat-stop.txt') -ErrorAction SilentlyContinue
  "$(Get-Date -Format HH:mm:ss) $c done$(if ($stop) { " - $stop" })" | Tee-Object $log -Append
}
# one summary over all configs, with the same-words check against vk-plain / vk-plain-exact
function Load($c) { $f = Join-Path $Out "$c\$c.json"; if (Test-Path $f) { (Get-Content -Raw -Encoding UTF8 $f | ConvertFrom-Json).prompts } }
function Timed($p, $k) { @($p.$k | ? { -not $_.warmup }) }
function Med($v) { $v = @($v | Sort-Object); $n = $v.Count; if ($n) { ($v[[int][math]::Floor(($n - 1) / 2)] + $v[[int][math]::Floor($n / 2)]) / 2 } }
$ref = @{ 'vk-plain' = (Load 'vk-plain'); 'vk-plain-exact' = (Load 'vk-plain-exact') }
$lines = @('{0,-16} {1,7} {2,8} {3,8}   {4,-26} {5}' -f 'run','code','explain','summary','kept/drafted a,b,c','same words as plain / plain-exact (a,b,c)')
foreach ($c in $all) {
  $p = Load $c; $cells = @(); $acc = @(); $same = @()
  foreach ($k in 'a','b','c') {
    $t = if ($p) { Timed $p $k } else { @() }
    $m = Med ($t | ? { $_.gen } | % { [double]$_.gen }); $cells += $(if ($m) { '{0:N1}' -f $m } else { '-' })
    $acc += $(if ($t.Count -and $t[0].draft_n) { "$($t[0].draft_acc)/$($t[0].draft_n)" } else { '-' })
    if ($c -like 'vk-plain*') { $same += 'ref' }
    elseif (-not $t.Count) { $same += '-' }
    else { $same += (@('vk-plain','vk-plain-exact') | % { $r = if ($ref[$_]) { Timed $ref[$_] $k } else { @() }; if ($r.Count) { if ($t[0].content -eq $r[0].content) { 'yes' } else { 'no' } } else { '?' } }) -join '/' }
  }
  $stop = Get-Content (Join-Path $Out "$c\heat-stop.txt") -ErrorAction SilentlyContinue
  $lines += ('{0,-16} {1,7} {2,8} {3,8}   {4,-26} {5}' -f $c, $cells[0], $cells[1], $cells[2], ($acc -join ', '), ($same -join ', ')) + $(if ($stop) { "   [$stop]" } else { '' })
}
$lines | Tee-Object (Join-Path $Out 'summary.txt')
Get-Process llama-server -ErrorAction SilentlyContinue | ? { $_.Path -like "$Bin*" } | Stop-Process -Force
