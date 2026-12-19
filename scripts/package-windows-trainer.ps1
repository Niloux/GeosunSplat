[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string]$BuildDir,
    [Parameter(Mandatory)] [string]$Output,
    [switch]$AllowDirty
)

$ErrorActionPreference = 'Stop'

function Get-Sha256([string]$Path) {
    $sha256 = [Security.Cryptography.SHA256]::Create()
    try {
        $stream = [IO.File]::OpenRead($Path)
        try {
            return [BitConverter]::ToString($sha256.ComputeHash($stream)).Replace('-', '').ToLowerInvariant()
        } finally {
            $stream.Dispose()
        }
    } finally {
        $sha256.Dispose()
    }
}

$build = (Resolve-Path -LiteralPath $BuildDir).ProviderPath
$destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
$destination = $destination.TrimEnd([char[]]'\/')
$stage = "$destination.pending"
$archive = "$destination.zip"
$stagedArchive = "$archive.pending"
$checksum = "$archive.sha256"
$stagedChecksum = "$checksum.pending"
foreach ($path in @($destination, $stage, $archive, $stagedArchive, $checksum, $stagedChecksum)) {
    if (Test-Path -LiteralPath $path) { throw "Choose a new output path. Already exists: $path" }
}

$cache = Get-Content -Raw -LiteralPath (Join-Path $build 'CMakeCache.txt')
if ($cache -notmatch '(?m)^GSPLAT_ENABLE_GUI:BOOL=OFF\r?$' -or
    $cache -notmatch '(?m)^GSPLAT_DELIVERY_MODE:BOOL=ON\r?$' -or
    $cache -notmatch '(?m)^CMAKE_BUILD_TYPE:STRING=Release\r?$' -or
    $cache -notmatch '(?m)^CMAKE_CUDA_ARCHITECTURES:STRING=(80-virtual(;[0-9]+-real)*)\r?$') {
    throw 'Build the windows-delivery preset first (GSPLAT_DELIVERY_MODE=ON, GSPLAT_ENABLE_GUI=OFF, Release, SM 80+ PTX).'
}

$header = Get-Content -Raw -LiteralPath (Join-Path $build 'include/git_version.h')
if ($header -notmatch 'GIT_COMMIT_HASH_SHORT "([0-9a-f]+)"') { throw 'Missing trainer build revision.' }
$revision = $Matches[1]
if (-not $AllowDirty) {
    $dirty = (& git -C $PSScriptRoot status --porcelain --untracked-files=no) -ne $null
    if ($LASTEXITCODE -ne 0) { throw 'Cannot read git status.' }
    # A delivery must be reproducible from a commit: clean tree, built from HEAD.
    if ($dirty) { throw 'Working tree has uncommitted changes. Commit, rebuild, then package.' }
    $head = & git -C $PSScriptRoot rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or -not $head.StartsWith($revision)) {
        throw "Trainer was built from $revision, not HEAD $head. Rebuild, then package."
    }
}

New-Item -ItemType Directory -Path $stage | Out-Null
& cmake --install $build --config Release --component runtime --prefix $stage
if ($LASTEXITCODE -ne 0) { throw "Trainer install failed. Staged files are in $stage" }

$trainerExe = Join-Path $stage 'bin/gs_train.exe'
if (-not (Test-Path -LiteralPath $trainerExe -PathType Leaf)) {
    throw 'Delivery trainer install did not produce bin/gs_train.exe.'
}

Get-ChildItem -LiteralPath $stage -Recurse -File -Filter '*.pdb' | ForEach-Object { Remove-Item -LiteralPath $_.FullName -Force }
foreach ($forbidden in @('LICENSE', 'LICENSE-EXCEPTION.txt', 'THIRD_PARTY_LICENSES.md', 'README.md', 'package.json', 'share')) {
    $target = Join-Path $stage $forbidden
    if (Test-Path -LiteralPath $target) {
        Remove-Item -LiteralPath $target -Recurse -Force
    }
}

Add-Type -AssemblyName System.IO.Compression.FileSystem
[IO.Compression.ZipFile]::CreateFromDirectory($stage, $stagedArchive)
$digest = Get-Sha256 $stagedArchive
"$digest  $(Split-Path $archive -Leaf)" | Set-Content -LiteralPath $stagedChecksum -Encoding Ascii
[IO.Directory]::Move($stage, $destination)
[IO.File]::Move($stagedArchive, $archive)
[IO.File]::Move($stagedChecksum, $checksum)
Write-Host "Package: $archive"
