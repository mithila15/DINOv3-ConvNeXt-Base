# Transfer the research branch and start the selected single-seed plan on Ubuntu.
[CmdletBinding()]
param(
    [string]$Repo = (Join-Path $PSScriptRoot '../../../..'),
    [string]$Server = 'master@192.168.1.200',
    [switch]$BranchAblation,
    [switch]$FixedBilinear,
    [switch]$DoubleUp,
    [switch]$SpatialFusion,
    [switch]$ZoomDistill
)

$ErrorActionPreference = 'Stop'
$Repo = (Resolve-Path -LiteralPath $Repo).Path
if (@($BranchAblation, $FixedBilinear, $DoubleUp, $SpatialFusion, $ZoomDistill).Where({ $_.IsPresent }).Count -gt 1) {
    throw 'Choose only one of -BranchAblation, -FixedBilinear, -DoubleUp, -SpatialFusion and -ZoomDistill.'
}
$PlanName = if ($ZoomDistill) {
    'zoom-distill'
} elseif ($SpatialFusion) {
    'dysample-spatial-fusion'
} elseif ($DoubleUp) {
    'dysample-double-up'
} elseif ($FixedBilinear) {
    'dysample-bilinear'
} elseif ($BranchAblation) {
    'dysample-ablation'
} else {
    'dysample5'
}
& (Join-Path $PSScriptRoot 'send_study.ps1') -Repo $Repo -Server $Server -Branch 'research/convnext-dysample-sk'

$Revision = git -C $Repo rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $Revision -notmatch '^[0-9a-f]{40}$') {
    throw 'Could not identify the transferred revision.'
}
$Archive = 'ins-cod-study-' + $Revision.Substring(0, 12) + '.zip'
$Study = 'Experiments/shMin_2026-10-28/FSA-Pseudo-Scale-Study'
$Manifest = "$Study/results/priority8-full4040-fixed-20261101_200834/manifest.json"
# Pass the archive member names as arguments so the remote shell only quotes Python once.
$Extract = 'from sys import argv; from zipfile import ZipFile; z=ZipFile(argv[1]); z.extractall(argv[2], (p for p in z.namelist() if argv[3] not in p or p == argv[4]))'
$RemoteCommand = @(
    'cd /home/master'
    "sha256sum -c $Archive.sha256"
    'mkdir -p mithila'
    ('work=$(mktemp -d /home/master/mithila/INS_COD-' + $PlanName + '.XXXXXX)')
    ("python3 -c '$Extract' $Archive " + '$work ' + "/results/ $Manifest")
    ('bash $work/' + "$Study/deploy/start_dysample5_ubuntu.sh " + '$work ' + "$PlanName $Revision")
) -join ' && '

$Ssh = (Get-Command ssh.exe -ErrorAction SilentlyContinue).Source
if (-not $Ssh) { $Ssh = Join-Path $env:WINDIR 'System32/OpenSSH/ssh.exe' }
Write-Host "Verifying $Archive on $Server and preparing $PlanName with seed 3407..."
& $Ssh -T -o ConnectTimeout=15 $Server $RemoteCommand
if ($LASTEXITCODE -ne 0) { throw "Ubuntu setup failed (exit $LASTEXITCODE). See the error above." }
