# Start or inspect the paired DepthSAM transfer run from Windows PowerShell.
[CmdletBinding()]
param(
    [string]$Repo = (Join-Path $PSScriptRoot '../../../..'),
    [string]$Server = 'master@192.168.1.200',
    [switch]$StatusOnly
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'result_release.ps1')
$ssh = Find-Executable 'ssh.exe' "$env:WINDIR\System32\OpenSSH\ssh.exe"
if ($StatusOnly) {
    $remoteStatus = 'set -eu; work=$(cat /home/master/mithila/.cod-dysample5/latest-depthsam-transfer); cd "$work"; pwd; tail -n 8 run.log; if test -s results/progress.json; then cat results/progress.json; fi; if test -s runner.exit; then echo "Runner exit $(cat runner.exit)"; fi'
    & $ssh -T -o ConnectTimeout=15 $Server $remoteStatus
    if ($LASTEXITCODE -ne 0) { throw 'Cannot read the latest DepthSAM run on the server.' }
    return
}
$Repo = (Resolve-Path -LiteralPath $Repo).Path
& (Join-Path $PSScriptRoot 'send_study.ps1') -Repo $Repo -Server $Server -Branch 'research/convnext-dysample-sk'
$revision = git -C $Repo rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -cnotmatch '^[a-f0-9]{40}\z') { throw 'Cannot identify the research revision.' }
$archive = 'ins-cod-study-' + $revision.Substring(0, 12) + '.zip'
$launcher = 'Experiments/shMin_2026-10-28/FSA-Pseudo-Scale-Study/deploy/start_depthsam_transfer_ubuntu.sh'
$bootstrap = 'import subprocess,sys,zipfile; archive,rev,script=sys.argv[1:4]; z=zipfile.ZipFile(archive); sys.exit(2) if z.comment!=rev.encode() else None; sys.exit(subprocess.run(sys.argv[4:]+[archive,rev],input=z.read(script)).returncode)'
$remote = "cd /home/master && sha256sum -c $archive.sha256 && python3 -c '$bootstrap' /home/master/$archive $revision $launcher bash -s --"
& $ssh -T -o ConnectTimeout=15 $Server $remote
if ($LASTEXITCODE -ne 0) { throw "Ubuntu DepthSAM setup failed (exit $LASTEXITCODE)." }
