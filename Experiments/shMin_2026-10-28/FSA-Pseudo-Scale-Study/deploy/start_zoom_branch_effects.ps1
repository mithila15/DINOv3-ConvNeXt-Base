# Transfer the research branch and start the selected experiment on the archived pckPOC run.
[CmdletBinding()]
param(
    [string]$Repo = (Join-Path $PSScriptRoot '../../../..'),
    [string]$Server = 'master@192.168.1.200',
    [switch]$Compensation
)
$ErrorActionPreference = 'Stop'
$Repo = (Resolve-Path -LiteralPath $Repo).Path
& (Join-Path $PSScriptRoot 'send_study.ps1') -Repo $Repo -Server $Server -Branch 'research/convnext-dysample-sk'
$revision = git -C $Repo rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -cnotmatch '^[a-f0-9]{40}\z') { throw 'Cannot identify the transferred revision.' }
$archive = 'ins-cod-study-' + $revision.Substring(0, 12) + '.zip'
$launcher = 'Experiments/shMin_2026-10-28/FSA-Pseudo-Scale-Study/deploy/start_zoom_branch_effects_ubuntu.sh'
# Read the launcher from the verified git archive. It takes the GPU lock before allocating a work directory.
$mode = if ($Compensation) { 'compensation' } else { 'branch-effects' }
$bootstrap = 'import subprocess,sys,zipfile; archive,rev,launcher,mode=sys.argv[1:5]; z=zipfile.ZipFile(archive); sys.exit(2) if z.comment!=rev.encode() else None; sys.exit(subprocess.run(sys.argv[5:]+[archive,rev,mode],input=z.read(launcher)).returncode)'
$remote = "cd /home/master && sha256sum -c $archive.sha256 && python3 -c '$bootstrap' /home/master/$archive $revision $launcher $mode bash -s --"
. (Join-Path $PSScriptRoot 'result_release.ps1')
$ssh = Find-Executable 'ssh.exe' "$env:WINDIR\System32\OpenSSH\ssh.exe"
Write-Host "Starting zoom-$mode on $Server..."
& $ssh -T -o ConnectTimeout=15 $Server $remote
if ($LASTEXITCODE -ne 0) { throw "Ubuntu zoom-$mode setup failed (exit $LASTEXITCODE). See the server message above." }
