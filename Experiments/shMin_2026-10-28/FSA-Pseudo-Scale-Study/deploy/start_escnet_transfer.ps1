# Transfer and start the single-seed ESCNet experiment from Windows PowerShell.
[CmdletBinding(DefaultParameterSetName='Start')]
param(
    [string]$Repo = (Join-Path $PSScriptRoot '../../../..'),
    [string]$Server = 'master@192.168.1.200',
    [Parameter(ParameterSetName='Status')][switch]$StatusOnly,
    [Parameter(ParameterSetName='Resume')][switch]$Resume
)
$ErrorActionPreference = 'Stop'
if ($StatusOnly) {
    & (Join-Path $PSScriptRoot 'collect_zoom_branch_effects.ps1') -ESCNet -StatusOnly -Server $Server
    return
}
. (Join-Path $PSScriptRoot 'result_release.ps1')
$ssh = Find-Executable 'ssh.exe' "$env:WINDIR\System32\OpenSSH\ssh.exe"
$launcher = 'Experiments/shMin_2026-10-28/FSA-Pseudo-Scale-Study/deploy/start_escnet_transfer_ubuntu.sh'
if ($Resume) {
    # Apply current setup fixes while running the training code from the original checkout.
    Get-Content -Raw -LiteralPath (Join-Path $Repo $launcher) |
        & $ssh -T -o ConnectTimeout=15 $Server "tr -d '\r' | bash -s -- --resume-latest"
    if ($LASTEXITCODE -ne 0) { throw 'Ubuntu ESCNet resume failed.' }
    return
}
$Repo = (Resolve-Path -LiteralPath $Repo).Path
& (Join-Path $PSScriptRoot 'send_study.ps1') -Repo $Repo -Server $Server -Branch 'research/convnext-dysample-sk'
$revision = git -C $Repo rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -cnotmatch '^[a-f0-9]{40}\z') { throw 'Cannot identify the research revision.' }
$archive = 'ins-cod-study-' + $revision.Substring(0, 12) + '.zip'
$bootstrap = 'import subprocess,sys,zipfile; archive,rev,script=sys.argv[1:4]; z=zipfile.ZipFile(archive); sys.exit(2) if z.comment!=rev.encode() else None; sys.exit(subprocess.run(sys.argv[4:]+[archive,rev],input=z.read(script)).returncode)'
$remote = "cd /home/master && sha256sum -c $archive.sha256 && python3 -c '$bootstrap' /home/master/$archive $revision $launcher bash -s --"
& $ssh -T -o ConnectTimeout=15 $Server $remote
if ($LASTEXITCODE -ne 0) { throw "Ubuntu ESCNet setup failed (exit $LASTEXITCODE)." }
