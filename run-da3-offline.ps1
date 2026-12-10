param(
    [Parameter(Mandatory=$true)][string]$Scene,
    [Parameter(Mandatory=$true)][string]$Images,
    [string]$Config,
    [string]$Da3Python,
    [ValidateSet('prepare','cameras','templates','raw','scale','crossview','handoff','mesh','complete')]
    [string]$StopAfter = 'complete',
    [switch]$Resume,
    [switch]$Execute
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$PathsFile = Join-Path $Root 'configs\paths.local.json'
$Paths = Get-Content -LiteralPath $PathsFile -Raw | ConvertFrom-Json
$ToolPython = if ($env:RE3D_MAP_PYTHON) { $env:RE3D_MAP_PYTHON } else { $Paths.mapanything_python }
if (-not [System.IO.Path]::IsPathRooted($ToolPython)) { $ToolPython = Join-Path $Root $ToolPython }
$Arguments = @((Join-Path $Root 'scripts\run_da3_offline.py'), '--scene', $Scene,
               '--images', $Images, '--paths', $PathsFile, '--stop-after', $StopAfter)
if ($Config) { $Arguments += @('--config', $Config) }
if ($Da3Python) { $Arguments += @('--da3-python', $Da3Python) }
if ($Resume) { $Arguments += '--resume' }
if ($Execute) { $Arguments += '--execute' } else { $Arguments += '--dry-run' }
& $ToolPython @Arguments
exit $LASTEXITCODE
