# together-windows.ps1 (Lamplight 0645): runs bench/together/run-together.ps1 from start to end on Windows PowerShell 5.1, the way a PC's job
# queue starts it (no -Src or -Build, spaces in the folder names), with a stand-in for the build and the server. No card, no brain, no download.
#   powershell -NoProfile -ExecutionPolicy Bypass -File lamplight\tests\together-windows.ps1     exit 0 all right, 1 not
param([string]$Work = '')
$ErrorActionPreference = 'Stop'
if (-not $Work) { $Work = Join-Path $env:TEMP "together test $PID" }
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path; $kit = "$Work\kit folder"; $out = "$Work\results folder"
New-Item -ItemType Directory -Force "$kit\together" | Out-Null
Copy-Item "$repo\lamplight\bench\together\*" "$kit\together"
& git clone -q --no-checkout $repo "$kit\src"; if ($LASTEXITCODE -ne 0) { throw 'git clone failed' }
$head = (& git -C $repo rev-parse HEAD).Trim()

Set-Content "$kit\server.cs" -Encoding ascii -Value @'
using System; using System.Net; using System.Text;
class P { static int Main(string[] a) {
  Console.Error.WriteLine("kept 6500 MiB");
  if (Environment.GetEnvironmentVariable("LLAMA_BAD") == "1") { Console.Error.WriteLine("LLAMA_BAD: boom"); return 3; }
  double v = Environment.GetEnvironmentVariable("LLAMA_FAST") == "1" ? 60 : 50;
  var l = new HttpListener(); l.Prefixes.Add("http://127.0.0.1:" + a[Array.IndexOf(a, "--port") + 1] + "/"); l.Start();
  while (true) { var c = l.GetContext(); string u = c.Request.Url.AbsolutePath, r = "{}";
    if (u == "/apply-template") r = "{\"prompt\":\"x\"}";
    if (u == "/completion") r = "{\"content\":\"words\",\"timings\":{\"prompt_n\":40,\"prompt_per_second\":100,\"predicted_n\":512,\"predicted_per_second\":" + v.ToString(System.Globalization.CultureInfo.InvariantCulture) + "}}";
    var b = Encoding.UTF8.GetBytes(r); c.Response.ContentType = "application/json"; c.Response.OutputStream.Write(b, 0, b.Length); c.Response.Close(); } } }
'@
Set-Content "$kit\build.ps1" -Encoding ascii -Value @'
param([string]$b)
$d = "$PSScriptRoot\src\build-$b\bin"; New-Item -ItemType Directory -Force $d | Out-Null
Add-Type -TypeDefinition (Get-Content "$PSScriptRoot\server.cs" -Raw) -OutputAssembly "$d\llama-server.exe" -OutputType ConsoleApplication
Write-Output "BUILD-OK $b"
'@
Set-Content "$kit\build.cmd" -Encoding ascii -Value '@powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build.ps1" %1'
Set-Content "$kit\brain.gguf" -Encoding ascii -NoNewline -Value 'x'
$spec = @{ name = 'windows check'; tasks = @('code', 'summary'); backends = @('cuda', 'vk'); ram_stop_mib = 1; show = @(@{ name = 'kept'; find = 'kept (\d+) MiB' })
  brains = @{ t = @{ path = "$kit\brain.gguf"; bytes = 1 } }
  changes = @(@{ id = 'fast'; what = 'faster'; touches = @('card'); words = 'same'; on = @{ env = @{ LLAMA_FAST = '1' } } },
    @{ id = 'bad'; what = 'crashes'; touches = @('ram'); words = 'same'; owner = 'its thread'; on = @{ env = @{ LLAMA_BAD = '1' } } }) }
[IO.File]::WriteAllText("$kit\together\check.json", (ConvertTo-Json $spec -Depth 9))

function Go { & powershell -NoProfile -ExecutionPolicy Bypass -File "$kit\together\run-together.ps1" -Spec "$kit\together\check.json" -Head $head -Out $out -KeepFreeGB 0 | Out-Host; return $LASTEXITCODE }
$bad = @(); function Check($what, $ok) { if ($ok) { Write-Host "PASS $what" } else { Write-Host "FAIL $what"; $script:bad += $what } }
$code = Go; $sum = if (Test-Path "$out\summary.md") { Get-Content "$out\summary.md" -Raw } else { '' }
Check 'a change that crashes gives exit 2' ($code -eq 2)
Check 'the crash is traced to its change on both backends' ((Test-Path "$out\fix\cuda-t-bad.md") -and (Test-Path "$out\fix\vk-t-bad.md"))
Check 'the other change is measured' ($sum -match '\| code, writes \| [\d.]+ \| \+20\.0%')
Check 'the log value is in the table of rows' ($sum -match '\| 6500 \|')
Check 'no server is left running' (-not (Get-Process llama-server -ErrorAction SilentlyContinue))
$rows = @(Get-ChildItem "$out\*.json").Count; $code = Go
Check 'started again, it runs nothing twice' (($code -eq 2) -and (@(Get-ChildItem "$out\*.json").Count -eq $rows))
if ($bad.Count) { Get-Content "$out\run.log" -ErrorAction SilentlyContinue; exit 1 }
Remove-Item $Work -Recurse -Force; Write-Host 'ALL PASS'; exit 0
