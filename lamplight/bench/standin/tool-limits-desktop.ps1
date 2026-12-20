# Lamplight 0297 tool-limits on the owner's 16 GB desktop, as one job of its job queue.
# The queue runner owns the GPU lock; this script only runs the test and cleans up its own processes.
# Qwen 4 35B-A3B UD-Q4_K_XL, GUPPI on (LLAMA_GUPPI=1), Turbo off, nothing hand-set. tool-limits.py: tool results 2K..256K,
# replies 1K..16K + one forced 16K. Results: <TL_ROOT>\Bob\results\tool-limits\<date>\ (tl-summary.txt first).
# Env: TL_ROOT (folder searched for the engine and brain; default: the current folder), TL_SERVER (llama-server.exe), TL_PYTHON (python.exe), TL_BRAIN (.gguf), TL_OUT (results folder), TL_MAX_MIN (75).
$ErrorActionPreference = 'Continue'
$root = if ($env:TL_ROOT) { $env:TL_ROOT } else { (Get-Location).Path }
$out = if ($env:TL_OUT) { $env:TL_OUT } else { Join-Path $root ("Bob\results\tool-limits\" + (Get-Date -Format 'yyyy-MM-dd')) }
New-Item -ItemType Directory -Force -Path $out | Out-Null
$log = Join-Path $out 'run.log'
function Say($m) { $l = (Get-Date -Format 'HH:mm:ss') + ' ' + $m; $l | Tee-Object -FilePath $log -Append }
function Beat { if ($env:NPC_QUEUE_HEARTBEAT) { (Get-Date).ToString('o') | Set-Content $env:NPC_QUEUE_HEARTBEAT } }
Beat

# engine: the newest CUDA llama-server.exe under TL_ROOT (or TL_SERVER)
$server = $env:TL_SERVER
if (-not $server) {
  $c = Get-ChildItem -Path $root -Recurse -Filter 'llama-server.exe' -ErrorAction SilentlyContinue |
       Where-Object { (Test-Path (Join-Path $_.DirectoryName 'ggml-cuda.dll')) -or ($_.Length -gt 100MB) } |
       Sort-Object LastWriteTime -Descending | Select-Object -First 1
  if ($c) { $server = $c.FullName }
}
if (-not $server) { Say 'FAIL no CUDA llama-server.exe found (set TL_SERVER)'; exit 2 }
Say "server: $server"
& $server --version 2>&1 | Out-File (Join-Path $out 'version.txt')
Get-Content (Join-Path $out 'version.txt') | ForEach-Object { Say "  $_" }

# brain: Qwen 4 35B-A3B UD-Q4_K_XL (or TL_BRAIN)
$brain = $env:TL_BRAIN
if (-not $brain) {
  $dirs = @($root, (Join-Path $env:USERPROFILE '.cache'), (Join-Path $env:LOCALAPPDATA 'llama.cpp'), (Join-Path $env:USERPROFILE 'models')) | Where-Object { Test-Path $_ }
  $b = foreach ($d in $dirs) { Get-ChildItem -Path $d -Recurse -Filter '*.gguf' -ErrorAction SilentlyContinue |
         Where-Object { $_.Name -match 'Qwen4.*35B.*UD-Q4_K_XL' -and $_.Name -notmatch 'mmproj|mtp' } }
  $b = $b | Sort-Object Length -Descending | Select-Object -First 1
  if ($b) { $brain = $b.FullName }
}
if (-not $brain) { Say 'FAIL no Qwen 4 35B UD-Q4_K_XL .gguf found (set TL_BRAIN)'; exit 3 }
$bi = Get-Item $brain
Say ("brain: {0} ({1:N0} bytes)" -f $bi.FullName, $bi.Length)
if ($bi.Name -match '-00001-of-') { Say 'note: split brain; the server loads the other parts itself' }

# warm the file cache (a cold file made an earlier desktop run's reads void)
Say 'pre-reading the brain'
Get-ChildItem -Path $bi.DirectoryName -Filter ($bi.Name -replace '-00001-of-\d+','*') | ForEach-Object {
  $fs = [System.IO.File]::OpenRead($_.FullName); $buf = New-Object byte[] (16MB)
  while ($fs.Read($buf, 0, $buf.Length) -gt 0) { }; $fs.Close() }
Beat

# script
$tl = Join-Path $out 'tool-limits.py'
# a real Python: skip the WindowsApps store stubs (they open the Store instead of running), check it runs
$py = $env:TL_PYTHON
if (-not $py) {
  foreach ($n in 'python', 'python3', 'py') {
    foreach ($c in @(Get-Command $n -All -ErrorAction SilentlyContinue)) {
      if ($c.Source -match '\\WindowsApps\\') { continue }
      $v = & $c.Source -c "import sys; print(sys.version_info[0])" 2>$null
      if ($v -eq '3') { $py = $c.Source; break }
    }
    if ($py) { break }
  }
}
if (-not $py) { Say 'FAIL no real Python 3 (only WindowsApps stubs?); set TL_PYTHON'; exit 4 }
Say "python: $py"
Invoke-WebRequest -UseBasicParsing 'https://raw.githubusercontent.com/MouseWurX/Lamplight/lamplight-next/lamplight/bench/standin/tool-limits.py' -OutFile $tl

$port = 8097
$env:LLAMA_GUPPI = '1'
$sp = Start-Process -FilePath $server -ArgumentList @('-m', "`"$brain`"", '--host', '127.0.0.1', '--port', $port, '--no-webui') `
      -RedirectStandardOutput (Join-Path $out 'server.out.txt') -RedirectStandardError (Join-Path $out 'server.err.txt') -PassThru -WindowStyle Hidden
Say "server pid $($sp.Id)"
$smi = Start-Job -ScriptBlock { param($o) while ($true) { (Get-Date -Format 'HH:mm:ss') + ',' + (nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader) | Add-Content (Join-Path $o 'smi.csv'); Start-Sleep 5 } } -ArgumentList $out
try {
  $up = $false
  for ($i = 0; $i -lt 300; $i++) { try { Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:$port/health" -TimeoutSec 5 | Out-Null; $up = $true; break } catch { if ($sp.HasExited) { break }; Start-Sleep 2 } }
  if (-not $up) { Say 'FAIL server did not start'; Get-Content (Join-Path $out 'server.err.txt') -Tail 30 | ForEach-Object { Say "  $_" }; exit 5 }
  Beat
  try { Invoke-WebRequest -UseBasicParsing -Method Post "http://127.0.0.1:$port/context" -ContentType 'application/json' -Body '{"guppi":true}' -OutFile (Join-Path $out 'guppi.json') } catch { Say "guppi plan: $_" }
  $max = if ($env:TL_MAX_MIN) { [int]$env:TL_MAX_MIN } else { 75 }
  $cp = Start-Process -FilePath $py -ArgumentList @('-I', "`"$tl`"", 'tl-35b', $port, "`"$(Join-Path $out 'tl-35b.tl')`"") `
        -RedirectStandardOutput (Join-Path $out 'client.txt') -RedirectStandardError (Join-Path $out 'client.err.txt') -PassThru -WindowStyle Hidden
  $t0 = Get-Date
  while (-not $cp.HasExited) { Start-Sleep 30; Beat; if (((Get-Date) - $t0).TotalMinutes -gt $max) { Say "time limit $max min: stopping the client"; Stop-Process -Id $cp.Id -Force; break } }
  Say ("client done after {0:N1} min" -f ((Get-Date) - $t0).TotalMinutes)
} finally {
  if (-not $sp.HasExited) { Stop-Process -Id $sp.Id -Force -ErrorAction SilentlyContinue }
  Stop-Job $smi -ErrorAction SilentlyContinue; Remove-Job $smi -Force -ErrorAction SilentlyContinue
  Start-Sleep 3
  Select-String -Path (Join-Path $out 'server.err.txt') -Pattern 'guppi|spill|over the card|out of memory' | Select-Object -First 60 | ForEach-Object { $_.Line } | Set-Content (Join-Path $out 'guppi-log.txt')
  $peak = (Get-Content (Join-Path $out 'smi.csv') -ErrorAction SilentlyContinue | ForEach-Object { ($_ -split ',')[1] -replace '[^0-9]','' } | Where-Object { $_ } | ForEach-Object { [int]$_ } | Measure-Object -Maximum).Maximum
  Say "peak card memory used: $peak MiB"
  if (Test-Path (Join-Path $out 'tl-summary.txt')) { Get-Content (Join-Path $out 'tl-summary.txt') | ForEach-Object { Say $_ } } else { Say 'no tl-summary.txt (see client.txt)' }
  Say 'cleanup done'
}
if (-not (Test-Path (Join-Path $out 'tl-summary.txt'))) { Say 'FAIL no tl-summary.txt'; exit 6 }
exit 0
