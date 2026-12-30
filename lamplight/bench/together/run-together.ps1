# run-together.ps1 (Lamplight 0645): builds one commit once, then tests several changes in one set of runs with run.mjs (README.md beside it).
#   powershell -NoProfile -ExecutionPolicy Bypass -File run-together.ps1 -Spec <spec.json> -Head <full commit> -Branch <branch> -Out <results folder>
# For a PC with a job queue; -Src is a Lamplight checkout this script may switch to -Head, -Build the script that builds it ("<Build> cuda" or
# "<Build> vk" prints "BUILD-OK cuda"). Downloads nothing but the commit, deletes nothing, stops only what it started.
# Exit 0 ok, 1 build or crash, 2 a row failed.
param([Parameter(Mandatory)][string]$Spec, [Parameter(Mandatory)][string]$Head, [string]$Branch = 'lamplight', [Parameter(Mandatory)][string]$Out,
  [string]$Src = '', [string]$Build = '', [double]$KeepFreeGB = 114)
# not as defaults above: Windows PowerShell 5.1 leaves $PSScriptRoot empty there when started with -File
if (-not $Src) { $Src = "$PSScriptRoot\..\src" }; if (-not $Build) { $Build = "$PSScriptRoot\..\build.cmd" }
$ErrorActionPreference = 'Stop'; $code = 0; New-Item -ItemType Directory -Force $Out | Out-Null
$Src = (Resolve-Path -LiteralPath $Src).Path; $Build = (Resolve-Path -LiteralPath $Build).Path; $Spec = (Resolve-Path -LiteralPath $Spec).Path; $Out = (Resolve-Path -LiteralPath $Out).Path
function Say($t) { $l = "$(Get-Date -Format 'HH:mm:ss') $t"; Write-Host $l; Add-Content -LiteralPath "$Out\run.log" -Value $l -Encoding utf8 }
function Beat { if ($env:NPC_QUEUE_HEARTBEAT) { try { Set-Content -LiteralPath $env:NPC_QUEUE_HEARTBEAT -Value (Get-Date -Format o) } catch { } } }
function Run-Wait($file, $argLine, $logFile, $mins) {
  $p = Start-Process $file -ArgumentList $argLine -NoNewWindow -PassThru -RedirectStandardOutput $logFile -RedirectStandardError "$logFile.err"
  $null = $p.Handle; $t0 = Get-Date
  while (-not $p.HasExited) { Beat; Start-Sleep 2; if (((Get-Date) - $t0).TotalMinutes -gt $mins) { & taskkill.exe /PID $p.Id /T /F | Out-Null; return 'timeout' } }
  $p.WaitForExit(); return $p.ExitCode
}
try {
  if ($Head -notmatch '^[0-9a-f]{40}$') { throw '-Head must be the full 40-letter commit' }
  $free = [math]::Round((Get-Item -LiteralPath $Out).PSDrive.Free / 1GB, 1); Say "free on the drive: $free GB"; if ($free -lt $KeepFreeGB + 8) { throw "the drive would go under $KeepFreeGB GB free, nothing started" }
  & node "$PSScriptRoot\run.mjs" plan $Spec; if ($LASTEXITCODE -ne 0) { throw 'the spec is not right' }
  $null = & git -C $Src rev-parse -q --verify "$Head^{commit}"
  if ($LASTEXITCODE -ne 0) { & git -C $Src fetch -q origin $Branch; $null = & git -C $Src rev-parse -q --verify "$Head^{commit}"; if ($LASTEXITCODE -ne 0) { throw "commit $Head is not on $Branch" } }
  & git -C $Src checkout -q --detach $Head; if ($LASTEXITCODE -ne 0) { throw "git checkout $Head failed" }
  $env:TEST_SOURCE = (& git -C $Src log -1 --format='%h %s'); Say "source: $env:TEST_SOURCE"
  $exe = @()
  foreach ($b in @((Get-Content -LiteralPath $Spec -Raw | ConvertFrom-Json).backends)) {
    $e = "$Src\build-$b\bin\llama-server.exe"; $mark = "$Src\build-$b\built-from.txt"
    if (-not ((Test-Path -LiteralPath $e) -and (Test-Path -LiteralPath $mark) -and ((Get-Content -LiteralPath $mark -Raw).Trim() -eq $Head))) {
      Say "build $b"; Set-Content -LiteralPath $mark -Value 'being built' -ErrorAction SilentlyContinue
      $c = Run-Wait 'cmd.exe' "/d /s /c `"`"$Build`" $b`"" "$Out\build-$b.log" 60
      if (-not ((Select-String -LiteralPath "$Out\build-$b.log" -Pattern "^BUILD-OK $b" -Quiet) -and (Test-Path -LiteralPath $e))) { throw "build $b failed (exit $c), see build-$b.log" }
      Set-Content -LiteralPath $mark -Value $Head
    }
    $exe += "`"$b=$e`""
  }
  # node's own time zone list can be older than Windows': some zones changed in 2026
  $utc = [TimeZoneInfo]::Local.GetUtcOffset((Get-Date)).TotalHours; if ($utc -eq [math]::Floor($utc)) { $env:TZ = 'Etc/GMT' + $(if ($utc -gt 0) { "-$utc" } elseif ($utc -lt 0) { "+$(-$utc)" }) }
  # run.mjs writes the heartbeat itself and stops its own servers
  $p = Start-Process 'node.exe' -ArgumentList "`"$PSScriptRoot\run.mjs`" run `"$Spec`" `"$Out`" $($exe -join ' ')" -NoNewWindow -PassThru
  $null = $p.Handle; $p.WaitForExit(); $code = $p.ExitCode
  if (Test-Path -LiteralPath "$Out\summary.md") { Get-Content -LiteralPath "$Out\summary.md" -Encoding utf8 | ForEach-Object { Write-Host $_ } }
} catch { Say "CRASH: $($_.Exception.Message)"; $code = 1 }
Say "done, exit $code"; exit $code
