# Lamplight AMD bench for a Windows PC with AMD graphics (first target: the Legion Go's Radeon 780M), Vulkan.
# Same tests as npc and the pod kit: prompts a/b/c (code / explain / summary), ctx 4096, greedy, 512 tokens, thinking off,
# 1 warm-up + 2 timed runs, median; plain, MTP n3 / n7, FLYX's Vulkan ports (GGML_VK_EXACT_ROUNDS, GGML_VK_ROUND_ROWS),
# the npc best mix; every drafted answer compared word for word with plain. No Python or Node needed.
# Usage: go-bench.ps1 -Bin <folder with llama-server.exe> -Model <gguf> -Mtp <mtp gguf | embedded> -Out <folder> [-Only name,name] [-CapSec 900]
param([Parameter(Mandatory)][string]$Bin, [Parameter(Mandatory)][string]$Model, [string]$Mtp = '',
      [Parameter(Mandatory)][string]$Out, [string[]]$Only = @(), [int]$CapSec = 900, [int]$Runs = 2, [int]$Port = 8094)
$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force $Out | Out-Null
$readme = Get-Content -Raw -Encoding UTF8 (Join-Path $PSScriptRoot 'readme-excerpt.txt')
$prompts = [ordered]@{
  a = 'Write a Python function that parses an ISO 8601 date string without using datetime, with tests.'
  b = 'Explain how a refrigerator works to a 12 year old, in about 300 words.'
  c = $readme + "`n`nSummarize this in 10 bullet points." }
$md = if ($Mtp -eq 'embedded') { '' } else { "-md `"$Mtp`"" }   # -Mtp embedded: the MTP layer is inside the model file
$mtp3 = "$md --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.3"
$mtp7 = "$md --spec-type draft-mtp --spec-draft-n-max 7 --spec-draft-p-min 0.3"
$best = "$md --spec-type ngram-mod,draft-mtp --spec-draft-n-max 7 --spec-draft-p-min 0.3 --backend-sampling"
$cfgs = @(
  @{n='vk-plain'; e=''; a=''}, @{n='vk-plain-exact'; e='GGML_VK_EXACT_ROUNDS=1'; a=''},
  @{n='vk-mtp3'; e=''; a=$mtp3}, @{n='vk-mtp3-exact'; e='GGML_VK_EXACT_ROUNDS=1'; a=$mtp3},
  @{n='vk-mtp7'; e=''; a=$mtp7}, @{n='vk-mtp7-rows16'; e='GGML_VK_ROUND_ROWS=16'; a=$mtp7},
  @{n='vk-mtp7-exact'; e='GGML_VK_EXACT_ROUNDS=1'; a=$mtp7}, @{n='vk-best'; e='LLAMA_RS_REPLAY=1'; a=$best})
if (-not $Mtp) { $cfgs = $cfgs | ? { $_.a -eq '' } }
if ($Only.Count) { $cfgs = $cfgs | ? { $Only -contains $_.n } }
$keys = 'GGML_VK_EXACT_ROUNDS','GGML_VK_ROUND_ROWS','LLAMA_RS_REPLAY'

function Ask($text) {
  $body = @{ model='m'; messages=@(@{role='user'; content=$text}); temperature=0; top_k=1; max_tokens=512; stream=$false
             chat_template_kwargs=@{enable_thinking=$false}; cache_prompt=$false; presence_penalty=0; frequency_penalty=0 } | ConvertTo-Json -Depth 6
  $r = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -ContentType 'application/json; charset=utf-8' `
       -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 900
  [pscustomobject]@{ ct=$r.usage.completion_tokens; pt=$r.usage.prompt_tokens; gen=$r.timings.predicted_per_second
    pp=$r.timings.prompt_per_second; draft_n=$r.timings.draft_n; draft_acc=$r.timings.draft_n_accepted; content=$r.choices[0].message.content }
}

$results = @{}
foreach ($c in $cfgs) {
  $name = $c.n; $log = Join-Path $Out $name
  foreach ($k in $keys) { Remove-Item "env:$k" -ErrorAction SilentlyContinue }
  foreach ($kv in ($c.e -split ';' | ? { $_ })) { $k, $v = $kv -split '=', 2; Set-Item "env:$k" $v }
  $al = "-m `"$Model`" -ngl 99 -fa on --host 127.0.0.1 --port $Port --no-webui -c 4096 -np 1 -dev Vulkan0 $($c.a)"
  "env: $($c.e)`nargs: $al" | Out-File "$log.meta.txt" -Encoding utf8
  $t0 = Get-Date
  $p = Start-Process -FilePath (Join-Path $Bin 'llama-server.exe') -ArgumentList $al -WorkingDirectory $Bin -WindowStyle Hidden -PassThru `
       -RedirectStandardOutput "$log.out.txt" -RedirectStandardError "$log.err.txt"
  $ready = $false
  while (((Get-Date) - $t0).TotalSeconds -lt 400 -and -not $p.HasExited) {
    try { if ((Invoke-WebRequest "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200) { $ready = $true; break } } catch {}
    Start-Sleep -Milliseconds 700 }
  "[$name] ready=$ready load_s=$([math]::Round(((Get-Date) - $t0).TotalSeconds,1))" | Tee-Object "$log.meta.txt" -Append
  $res = [ordered]@{}
  if ($ready) {
    foreach ($k in $prompts.Keys) {
      $runs = @()
      for ($r = 0; $r -le $Runs; $r++) {
        if (((Get-Date) - $t0).TotalSeconds -gt $CapSec) { "[$name] CAP HIT" | Tee-Object "$log.meta.txt" -Append; break }
        try { $x = Ask $prompts[$k]; $x | Add-Member warmup ($r -eq 0); $runs += $x
              "[$name] $k run$r ct=$($x.ct) gen=$([math]::Round($x.gen,1)) acc=$($x.draft_acc)/$($x.draft_n)" | Tee-Object "$log.client.txt" -Append }
        catch { "[$name] $k run$r FAILED: $_" | Tee-Object "$log.client.txt" -Append; break }
      }
      $res[$k] = $runs
    }
  } else { Get-Content "$log.err.txt" -Tail 15 }
  if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force }
  Get-Process llama-server -ErrorAction SilentlyContinue | ? { $_.Path -like "$Bin*" } | Stop-Process -Force
  @{ label=$name; prompts=$res } | ConvertTo-Json -Depth 6 | Out-File "$log.json" -Encoding utf8
  $results[$name] = $res
  Start-Sleep 5
}
foreach ($k in $keys) { Remove-Item "env:$k" -ErrorAction SilentlyContinue }

# summary: median timed tok/s per prompt, kept/drafted, same words as plain (and as plain with exact rounds)
function Med($runs) { $v = @($runs | ? { -not $_.warmup -and $_.gen } | % { [double]$_.gen } | Sort-Object); $n = $v.Count; if ($n) { ($v[[int][math]::Floor(($n - 1) / 2)] + $v[[int][math]::Floor($n / 2)]) / 2 } }
function Words($res, $k) { if ($res -and $res[$k]) { ($res[$k] | ? { -not $_.warmup } | Select-Object -First 1).content } }
$lines = @("{0,-16} {1,7} {2,8} {3,8}   {4,-26} {5}" -f 'run','code','explain','summary','kept/drafted a,b,c','same words as plain / plain-exact (a,b,c)')
foreach ($name in $results.Keys | Sort-Object) {
  $res = $results[$name]; $cells = @(); $acc = @(); $same = @()
  foreach ($k in 'a','b','c') {
    $m = Med $res[$k]; $cells += $(if ($m) { '{0:N1}' -f $m } else { '-' })
    $t = $res[$k] | ? { -not $_.warmup } | Select-Object -First 1
    $acc += $(if ($t -and $t.draft_n) { "$($t.draft_acc)/$($t.draft_n)" } else { '-' })
    $w = Words $res $k
    if ($name -like '*plain*') { $same += 'ref' }
    else { $same += (@('vk-plain','vk-plain-exact') | % { if ($results[$_]) { if ($w -eq (Words $results[$_] $k)) { 'yes' } else { 'no' } } }) -join '/' }
  }
  $lines += "{0,-16} {1,7} {2,8} {3,8}   {4,-26} {5}" -f $name, $cells[0], $cells[1], $cells[2], ($acc -join ', '), ($same -join ', ')
}
$lines | Tee-Object (Join-Path $Out 'summary.txt')
