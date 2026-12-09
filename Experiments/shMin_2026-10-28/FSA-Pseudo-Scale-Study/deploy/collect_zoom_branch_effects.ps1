# Collect ConvNeXt branch experiments or paired transfer studies.
[CmdletBinding()]
param(
    [switch]$StatusOnly,
    [switch]$DownloadOnly,
    [string]$Server = 'master@192.168.1.200',
    [string]$Destination,
    [string]$RunDir,
    [switch]$Compensation,
    [switch]$DepthSAM,
    [switch]$ESCNet
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'result_release.ps1')
$phase = 'zoom-branch-effects'
$mode = if ($StatusOnly) { 'status' } else { 'collect' }
$title = 'Frozen ConvNeXt zoom branch diagnostic'
$notes = 'Evaluation of three frozen pckPOC checkpoints at four branch settings on 6,473 test images. Paired per-image scores and pixel-change counts are included. Standard COD10K includes seven acknowledged training overlaps.'
if ((@($Compensation, $DepthSAM, $ESCNet) | Where-Object { $_ }).Count -gt 1) { throw 'Select one experiment switch.' }
if ($Compensation) {
    $phase = 'zoom-compensation'
    $mode = "compensation-$mode"
    $title = 'Post-decoder ConvNeXt zoom compensation'
    $notes = 'Frozen native-scale student and two matched RGB correction heads. Includes paired metrics on 6,473 images and a sensitivity analysis excluding seven known COD10K training overlaps.'
} elseif ($DepthSAM) {
    $phase = 'depthsam-transfer'
    $mode = "depthsam-$mode"
    $title = 'Paired pseudo-scale transfer to DepthSAM-L'
    $notes = 'Official frozen DepthSAM-L and matched same-grid and pseudo-scale adapters with RGB compensation. Includes adapter weights, paired metrics on 6,473 images, and scores excluding seven known COD10K training overlaps.'
} elseif ($ESCNet) {
    $phase = 'escnet-transfer'
    $mode = "escnet-$mode"
    $title = 'Three-grid selective fusion on ESCNet'
    $notes = 'Three mask-decoder fine-tunes starting from the official ESCNet COD checkpoint: native, same-grid SK, and pseudo-scale SK. Includes the unchanged checkpoint readout, parameter counts, paired test metrics, and results excluding seven known COD10K training overlaps.'
}
if ($RunDir -and $RunDir -cnotmatch "^/home/master/mithila/INS_COD-$phase\.[A-Za-z0-9]{6}\z") {
    throw "RunDir must be the absolute INS_COD-$phase.XXXXXX run directory."
}
$ssh = Find-Executable 'ssh.exe' "$env:WINDIR\System32\OpenSSH\ssh.exe"
$remote = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'collect_zoom_branch_effects_remote.py')
$raw = $remote | & $ssh -T -o ConnectTimeout=15 $Server "python3 - $mode $RunDir"
if ($LASTEXITCODE -ne 0) { throw 'Ubuntu evaluation status check failed. See the error above.' }
$state = ($raw -join "`n") | ConvertFrom-Json
Write-Host "Run: $($state.root)"
Write-Host "Stage: $($state.stage)  Images: $($state.completed_images)/$($state.total_images)  Ready: $($state.ready)"
Write-Host "Log: $($state.log)"
if ($ESCNet -and $state.progress) { Write-Host ($state.progress | ConvertTo-Json -Depth 5 -Compress) }
if ($ESCNet -and $state.log_tail) { $state.log_tail | ForEach-Object { Write-Host $_ } }
if ($StatusOnly) { return }
if (!$state.ready) { throw "The $phase run is incomplete. Check the stage and run log before collecting." }
if ($state.commit -cnotmatch '^[a-f0-9]{40}\z') { throw 'Unexpected run revision.' }
Receive-StudyResult -State $state -Phase $phase -Commit $state.commit -Server $Server -Ssh $ssh -Repo 'sh-min/INS_COD' `
    -Destination $Destination -DownloadOnly:$DownloadOnly -ReleaseTitle $title -ReleaseNotes $notes
