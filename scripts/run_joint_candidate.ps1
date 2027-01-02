param(
    [switch]$CheckOnly,
    [switch]$NoOpen,
    [switch]$Residual,
    [switch]$IndependentWorkers,
    [ValidateRange(1, 65535)][int]$Port = 8766,
    [ValidateRange(1, 256)][int]$Threads = 1,
    [string]$EnginePath,
    [string]$NetworkPath
)

$ErrorActionPreference = "Stop"
function Get-ForkliftFileDigest([string]$Path) {
    $Provider = [Security.Cryptography.SHA256]::Create()
    $Stream = [IO.File]::OpenRead($Path)
    try {
        return [BitConverter]::ToString($Provider.ComputeHash($Stream)).Replace("-", "").ToLowerInvariant()
    } finally {
        $Stream.Dispose()
        $Provider.Dispose()
    }
}
$Root = Split-Path -Parent $PSScriptRoot
if ($IndependentWorkers -and ($Threads -lt 2 -or $Threads -gt 64)) {
    throw "Independent workers require -Threads between 2 and 64."
}
if (-not $EnginePath) {
    $Build = if ($IndependentWorkers) { 'build-workers' } else { 'build-study' }
    $EnginePath = Join-Path $Root "$Build\Release\chess-engine-uci.exe"
}
if (-not $NetworkPath) {
    $Model = if ($Residual) { "joint-r8" } else { "joint-direct" }
    $NetworkPath = Join-Path $Root "networks\$Model-202610161\$Model.nnue"
}
$EnginePath = (Resolve-Path -LiteralPath $EnginePath).Path
$NetworkPath = (Resolve-Path -LiteralPath $NetworkPath).Path
$Expected = "6d520c5b936b4494dea6136efaf97ec98a62e80c6402ed5348f6ccd7a62e37a9"
if ($Residual) { $Expected = "00ddd7cc60a4190bf52940c5430354fc5d71fc19b02e588b8de6215b1b798daf" }
if ((Get-ForkliftFileDigest $NetworkPath) -ne $Expected) {
    throw "Model checksum does not match the requested joint model for seed 202610161."
}
$Stem = [IO.Path]::GetFileNameWithoutExtension($NetworkPath)
if ($Stem -notmatch '^[a-zA-Z0-9]+(-[a-zA-Z0-9]+)*$') {
    throw "Use a simple file name such as joint-direct.nnue for the development profile."
}
$Profile = "nnue-" + $Stem.ToLowerInvariant()
$ServerArguments = @("--nnue", $NetworkPath, "--default-profile", $Profile,
                     "--port", "$Port", "--threads", "$Threads", "--host", "127.0.0.1")
if ($NoOpen) { $ServerArguments += "--no-open" }
if ($IndependentWorkers) { $ServerArguments += "--independent-workers" }
if ($CheckOnly) {
    $Commands = @("uci", "setoption name EvalFile value $NetworkPath",
        "setoption name NNUE Weight value 100", "setoption name Use NNUE value true")
    if ($IndependentWorkers) {
        $Commands += "setoption name Threads value $Threads"
        $Commands += "setoption name Independent Workers value true"
    }
    $Response = ($Commands + @("isready", "quit")) | & $EnginePath --uci
    if ($LASTEXITCODE -ne 0 -or $Response -notcontains "info string NNUE loaded: $NetworkPath" -or
        $Response -notcontains "readyok" -or ($Response -match "NNUE load failed|Use NNUE requires")) {
        throw "The engine did not confirm the joint NNUE."
    }
    if ($IndependentWorkers) {
        $ThreadOption = $Response -match '^option name Threads type spin .* max [0-9]+$'
        if ($Response -notcontains 'option name Independent Workers type check default false' -or
            -not $ThreadOption -or [int](($ThreadOption[0] -split ' ')[-1]) -lt $Threads) {
            throw "This build cannot use the requested independent workers."
        }
    }
    [PSCustomObject]@{ Profile = $Profile; NetworkSha256 = $Expected
        EngineSha256 = Get-ForkliftFileDigest $EnginePath
        ServerArguments = $ServerArguments } | ConvertTo-Json
    return
}
Write-Host "Starting experimental Forklift profile $Profile. The default build-study binary requires AVX2."
$Previous = $env:ENGINE_BIN
$PreviousWebVenv = $env:WEB_VENV
try {
    # A linked checkout can reuse the existing web environment from the main checkout.
    if (-not $PreviousWebVenv -and (Get-Command git -ErrorAction SilentlyContinue)) {
        $Common = git -C $Root rev-parse --path-format=absolute --git-common-dir
        if ($LASTEXITCODE -eq 0 -and $Common) {
            $Shared = Join-Path (Split-Path -Parent $Common) ".venv-web"
            if (Test-Path -LiteralPath (Join-Path $Shared "Scripts\python.exe") -PathType Leaf) {
                $env:WEB_VENV = $Shared
            }
        }
    }
    $env:ENGINE_BIN = $EnginePath
    & (Join-Path $PSScriptRoot "run_web_gui.ps1") @ServerArguments
    if ($LASTEXITCODE -ne 0) { throw "Forklift server failed to start or exited with an error." }
} finally {
    $env:ENGINE_BIN = $Previous
    $env:WEB_VENV = $PreviousWebVenv
}
