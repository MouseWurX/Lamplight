# Logs temperature, GPU load and live tok/s every 5 s while go-bench runs; stops the bench on heat or a speed collapse.
# Stops only the llama-server under -Bin (never another program's engine); without -Bin it stops only the bench (0668).
param([Parameter(Mandatory)][string]$Out, [Parameter(Mandatory)][int]$BenchPid, [string]$Bin = '', [double]$MaxC = 95)
$csv = Join-Path $Out 'heat-log.csv'
'time,temp_c,passive_limit_pct,gpu3d_pct,config,tg_3s' | Out-File $csv -Encoding utf8
$first = @{}; $lowSince = $null
while (Get-Process -Id $BenchPid -ErrorAction SilentlyContinue) {
  $t = $null; $pl = $null; $g = $null
  try {
    $c = (Get-Counter '\Thermal Zone Information(*)\Temperature','\Thermal Zone Information(*)\% Passive Limit' -ErrorAction Stop).CounterSamples
    $t = [math]::Round(($c | ? Path -like '*temperature')[0].CookedValue - 273.15, 1)
    $pl = ($c | ? Path -like '*passive limit')[0].CookedValue
  } catch {}
  try { $g = [math]::Round((((Get-Counter '\GPU Engine(*engtype_3D)\Utilization Percentage' -ErrorAction Stop).CounterSamples | Measure-Object CookedValue -Sum).Sum), 0) } catch {}
  $err = Get-ChildItem $Out -Filter '*.err.txt' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
  $cfg = ''; $tg = $null
  if ($err) {
    $cfg = $err.Name -replace '\.err\.txt$', ''
    $line = Get-Content $err.FullName -Tail 40 -ErrorAction SilentlyContinue | ? { $_ -match 'tg_3s =\s+([\d.]+)' } | Select-Object -Last 1
    if ($line -and $line -match 'tg_3s =\s+([\d.]+)') { $tg = [double]$Matches[1] }
  }
  "{0},{1},{2},{3},{4},{5}" -f (Get-Date -Format 'HH:mm:ss'), $t, $pl, $g, $cfg, $tg | Out-File $csv -Append -Encoding utf8
  $stop = $null
  if ($t -and $t -ge $MaxC) { $stop = "temperature $t C" }
  if ($tg -and $cfg) {
    if (-not $first[$cfg]) { $first[$cfg] = @{ start = Get-Date; vals = @() }; $lowSince = $null }
    $f = $first[$cfg]
    if (((Get-Date) - $f.start).TotalSeconds -le 60) { $f.vals += $tg }
    elseif ($f.vals.Count) {
      $ref = ($f.vals | Measure-Object -Maximum).Maximum
      if ($tg -lt $ref / 2) { if (-not $lowSince) { $lowSince = Get-Date } elseif (((Get-Date) - $lowSince).TotalSeconds -gt 60) { $stop = "speed $tg t/s under half of first-minute $ref t/s for 60 s ($cfg)" } }
      else { $lowSince = $null }
    }
  }
  if ($stop) {
    "STOPPED: $stop" | Tee-Object (Join-Path $Out 'heat-stop.txt')
    Stop-Process -Id $BenchPid -Force -ErrorAction SilentlyContinue
    if ($Bin) { Get-Process llama-server -ErrorAction SilentlyContinue | ? { $_.Path -like "$Bin*" } | Stop-Process -Force }   # 0668: without -Bin, stop no server (never by name alone)
    break
  }
  Start-Sleep 5
}
