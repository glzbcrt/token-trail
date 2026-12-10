[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9._-]*$')]
    [string] $Version,
    [Parameter(Mandatory)]
    [string] $VisualStudioPath,
    [Parameter(Mandatory)]
    [string] $CudaPath,
    [string] $NativeDirectory = "$PSScriptRoot\..\out\x64\Release",
    [string] $MonitorDirectory = "$PSScriptRoot\..\out\publish\monitor",
    [string] $OutputDirectory = "$PSScriptRoot\..\out\packages"
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$root = Split-Path $PSScriptRoot -Parent
$server = Join-Path $NativeDirectory 'token-trail.exe'
$monitor = Join-Path $MonitorDirectory 'TokenTrail.ModelMonitor.exe'
foreach ($file in @($server, $monitor)) {
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing release executable: $file" }
}
$looseAssemblies = @(Get-ChildItem -LiteralPath $MonitorDirectory -File -Recurse |
    Where-Object { $_.Extension -eq '.dll' -or $_.Name -match '\.(deps|runtimeconfig)\.json$' })
if ($looseAssemblies.Count) { throw 'Model Monitor must be published as a self-contained single executable.' }

$redistRoot = Join-Path $VisualStudioPath 'VC\Redist\MSVC'
$redist = Get-ChildItem -LiteralPath $redistRoot -Directory |
    Where-Object Name -Match '^\d+\.\d+\.\d+$' |
    Sort-Object { [version]$_.Name } -Descending |
    ForEach-Object { Get-ChildItem -Path (Join-Path $_.FullName 'x64\Microsoft.VC*.CRT') -Directory } |
    Select-Object -First 1
if (!$redist) { throw 'Cannot locate the x64 MSVC redistributable CRT.' }

$temporary = [System.IO.Directory]::CreateTempSubdirectory('token-trail-package-')
try {
    $name = "token-trail-$Version-win-x64"
    $stage = New-Item -ItemType Directory -Path (Join-Path $temporary.FullName $name)
    Copy-Item -LiteralPath $server, $monitor -Destination $stage.FullName
    Get-ChildItem -LiteralPath $redist.FullName -Filter '*.dll' -File |
        Copy-Item -Destination $stage.FullName
    foreach ($file in @('README.md', 'LICENSE', 'THIRD_PARTY_NOTICES.md', 'etw.html', 'nvtx.html')) {
        Copy-Item -LiteralPath (Join-Path $root $file) -Destination $stage.FullName
    }
    foreach ($directory in @('assets', 'docs', 'screenshots')) {
        Copy-Item -LiteralPath (Join-Path $root $directory) -Destination $stage.FullName -Recurse
    }
    $licenses = New-Item -ItemType Directory -Path (Join-Path $stage.FullName 'licenses')
    $vendorLicenses = @{
        'cjson-LICENSE.txt' = 'src\vendor\cjson\LICENSE'
        'utf8proc-LICENSE.txt' = 'src\vendor\utf8proc\LICENSE.md'
        'oniguruma-COPYING.txt' = 'src\vendor\oniguruma\COPYING'
        'civetweb-LICENSE.txt' = 'src\vendor\civetweb\LICENSE.md'
    }
    foreach ($entry in $vendorLicenses.GetEnumerator()) {
        Copy-Item -LiteralPath (Join-Path $root $entry.Value) -Destination (Join-Path $licenses.FullName $entry.Key)
    }
    foreach ($file in @('EULA.txt', 'LICENSE')) {
        Copy-Item -LiteralPath (Join-Path $CudaPath $file) -Destination (Join-Path $licenses.FullName "CUDA-$file")
    }
    Copy-Item -LiteralPath (Join-Path $CudaPath 'include\nvtx3\nvToolsExt.h') `
        -Destination (Join-Path $licenses.FullName 'NVTX-nvToolsExt.h')
    $dotnet = Split-Path (Get-Command dotnet -CommandType Application).Source -Parent
    foreach ($file in @('LICENSE.txt', 'ThirdPartyNotices.txt')) {
        Copy-Item -LiteralPath (Join-Path $dotnet $file) -Destination (Join-Path $licenses.FullName "dotnet-$file")
    }
    $assets = Get-Content -LiteralPath (Join-Path $root 'src\monitor\obj\project.assets.json') -Raw |
        ConvertFrom-Json -AsHashtable
    foreach ($library in $assets.libraries.Values | Where-Object type -eq 'package') {
        $package = $assets.packageFolders.Keys | ForEach-Object { Join-Path $_ $library.path } |
            Where-Object { Test-Path -LiteralPath $_ -PathType Container } | Select-Object -First 1
        if (!$package) { throw "Missing restored package: $($library.path)" }
        $destination = New-Item -ItemType Directory -Path (Join-Path $licenses.FullName "nuget\$($library.path)") -Force
        Get-ChildItem -LiteralPath $package -File |
            Where-Object { $_.Extension -eq '.nuspec' -or $_.Name -match 'license|notice' } |
            Copy-Item -Destination $destination.FullName
    }
    $output = New-Item -ItemType Directory -Path $OutputDirectory -Force
    $archive = Join-Path $output.FullName "$name.zip"
    Compress-Archive -LiteralPath $stage.FullName -DestinationPath $archive -CompressionLevel Optimal -Force
    $zip = [System.IO.Compression.ZipFile]::OpenRead($archive)
    try {
        foreach ($file in @('token-trail.exe', 'TokenTrail.ModelMonitor.exe', 'vcruntime140.dll',
                'README.md', 'LICENSE', 'docs/README.md', 'screenshots/token-trail01.jpg')) {
            if (!$zip.GetEntry("$name/$file")) { throw "Release ZIP is missing $file." }
        }
        $executables = @($zip.Entries | Where-Object FullName -Like '*.exe')
        if ($executables.Count -ne 2) { throw 'Release ZIP must contain exactly the server and monitor executables.' }
    } finally {
        $zip.Dispose()
    }
    Write-Output $archive
} finally {
    $temporary.Delete($true)
}
