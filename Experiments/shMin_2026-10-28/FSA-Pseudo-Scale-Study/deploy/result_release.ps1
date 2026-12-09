# Shared Windows download, checksum and draft release handling.
function Get-StudyResultDestination {
    $known = "$env:USERPROFILE\OneDrive\Desktop\shMin"
    if (Test-Path -LiteralPath $known -PathType Container) { $known } else {
        Join-Path ([Environment]::GetFolderPath('DesktopDirectory')) 'shMin'
    }
}

function Find-Executable($Name, $Fallback) {
    $cmd = Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) { return $cmd.Source }
    if ($Fallback -and (Test-Path -LiteralPath $Fallback -PathType Leaf)) { return $Fallback }
    throw "Cannot find $Name."
}
function Invoke-Checked($Exe, [array]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed (exit $LASTEXITCODE)." }
}
function File-Hash($File) { (Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash.ToLowerInvariant() }
function Save-Once($From, $To) {
    if (Test-Path -LiteralPath $To) {
        if ((File-Hash $From) -ne (File-Hash $To)) { throw "Existing local file differs: $To" }
    } else {
        [IO.File]::Move($From, $To)
    }
}

function Receive-StudyResult {
    param($State, $Phase, $Commit, $Server, $Ssh, $Repo, $Destination, [switch]$DownloadOnly, $ReleaseTitle, $ReleaseNotes)
    if (!$Destination) { $Destination = Get-StudyResultDestination }
    $tag = $state.tag
    if ($tag -cnotmatch "^cod-$Phase-seed3407-[A-Za-z0-9]{6}\z" -or
        $state.sha256 -cnotmatch '^[a-f0-9]{64}\z') { throw 'Unexpected archive identity from server.' }
    $file = "$tag.tar.gz"
    $out = (New-Item -ItemType Directory -Force -Path (Join-Path $Destination $tag)).FullName
    $temp = (New-Item -ItemType Directory -Path (Join-Path $out ([Guid]::NewGuid().ToString('N')))).FullName
    try {
        $scp = Find-Executable 'scp.exe' (Join-Path (Split-Path $ssh) 'scp.exe')
        Invoke-Checked $scp @('-o','ConnectTimeout=15',"${Server}:$($state.root)/$file","${Server}:$($state.root)/$file.sha256",$temp)
        $bundle = Join-Path $temp $file
        if ((File-Hash $bundle) -ne $state.sha256 -or
            [IO.File]::ReadAllText("$bundle.sha256").TrimEnd() -cne "$($state.sha256)  $file") {
            throw 'Downloaded archive or checksum failed SHA-256 verification.'
        }
        $local = Join-Path $out $file
        Save-Once $bundle $local
        Save-Once "$bundle.sha256" "$local.sha256"
        Write-Host "SHA-256 verified: $local"
        if ($DownloadOnly) { return }

        $gh = Find-Executable 'gh.exe' "$env:ProgramFiles\GitHub CLI\gh.exe"
        Invoke-Checked $gh @('auth','status','--hostname','github.com') | Out-Host
        $refs = (Invoke-Checked $gh @('api',"repos/$Repo/git/matching-refs/tags/$tag")) -join "`n" | ConvertFrom-Json
        if ($refs | Where-Object { $_.ref -ceq "refs/tags/$tag" }) {
            $sha = Invoke-Checked $gh @('api',"repos/$Repo/commits/$tag",'--jq','.sha')
            if ($sha -cne $Commit) { throw 'Existing Git tag points to another commit.' }
        }
        $tags = @(Invoke-Checked $gh @('api','--paginate',"repos/$Repo/releases?per_page=100",'--jq','.[].tag_name'))
        if ($tags -cnotcontains $tag) {
            Invoke-Checked $gh @('release','create',$tag,'--repo',$Repo,'--draft','--target',$Commit,
                '--title',"$ReleaseTitle - seed 3407 ($tag)",
                '--notes',$ReleaseNotes) | Out-Host
        }
        function Get-Draft {
            $json = Invoke-Checked $gh @('release','view',$tag,'--repo',$Repo,'--json','tagName,targetCommitish,isDraft,url,assets')
            $release = ($json -join "`n") | ConvertFrom-Json
            if (!$release.isDraft -or $release.tagName -cne $tag -or $release.targetCommitish -cne $Commit) {
                throw 'Existing release is published or points to a different revision.'
            }
            return $release
        }
        $draft = Get-Draft
        $verify = (New-Item -ItemType Directory -Path (Join-Path $temp 'release')).FullName
        $missing = @()
        foreach ($name in @($file, "$file.sha256")) {
            $path = Join-Path $out $name
            if ($draft.assets.name -ccontains $name) {
                Invoke-Checked $gh @('release','download',$tag,'--repo',$Repo,'--pattern',$name,'--dir',$verify) | Out-Host
                if ((File-Hash (Join-Path $verify $name)) -ne (File-Hash $path)) { throw "Existing release asset differs: $name" }
            } else { $missing += $path }
        }
        if ($missing.Count) {
            Invoke-Checked $gh (@('release','upload',$tag,'--repo',$Repo) + $missing) | Out-Host
        }
        $draft = Get-Draft
        foreach ($name in @($file,"$file.sha256")) {
            if ($draft.assets.name -cnotcontains $name) { throw "Release asset missing: $name" }
        }
        Write-Host "GitHub draft release: $($draft.url)"
    } finally {
        Remove-Item -LiteralPath $temp -Recurse -Force
    }
}
