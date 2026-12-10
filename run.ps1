param(
    [string]$Scene,
    [string]$Images,
    [string]$WorkDir,
    [string]$OutputDir,
    [string]$LogDir,
    [ValidateSet('all','a','b','c','a,b','a,c','b,c','a,b,c')]
    [string]$Branches = 'all',
    [switch]$DryRun,
    [switch]$Doctor
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Paths = Get-Content -LiteralPath (Join-Path $Root 'configs\paths.local.json') -Raw | ConvertFrom-Json
$Python = if ($env:RE3D_MAP_PYTHON) { $env:RE3D_MAP_PYTHON } else { $Paths.mapanything_python }
if ($Doctor) {
    $Arguments = @((Join-Path $Root 'scripts\run_pipeline.py'), '--doctor')
} else {
    if (-not $Scene) {
        throw 'Scene is required unless -Doctor is specified.'
    }
    $Arguments = @((Join-Path $Root 'scripts\run_local_pipeline.py'), '--scene', $Scene, '--branches', $Branches)
    if ($Images) { $Arguments += @('--images', $Images) }
    if ($WorkDir) { $Arguments += @('--work-dir', $WorkDir) }
    if ($OutputDir) { $Arguments += @('--output-dir', $OutputDir) }
    if ($LogDir) { $Arguments += @('--log-dir', $LogDir) }
    if ($DryRun) { $Arguments += '--dry-run' }
}
& $Python @Arguments
exit $LASTEXITCODE
