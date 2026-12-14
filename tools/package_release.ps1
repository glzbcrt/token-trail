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
    [string] $ModelDirectory = "$PSScriptRoot\..\models\Qwen3-0.6B",
    [switch] $IncludeModel,
    [string] $OutputDirectory = "$PSScriptRoot\..\out\packages"
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$root = Split-Path $PSScriptRoot -Parent
$modelFiles = @('config.json', 'generation_config.json', 'tokenizer_config.json',
    'tokenizer.json', 'vocab.json', 'merges.txt', 'model.safetensors', 'LICENSE', 'README.md')
if ($IncludeModel) {
    $manifestPath = Join-Path $ModelDirectory 'asset-manifest.json'
    if (!(Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
        throw 'Missing model asset manifest. Run tools\prepare_assets.py with --model-dir first.'
    }
    $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json -AsHashtable
    $constants = Get-Content -LiteralPath (Join-Path $root 'src\inference\constants.h') -Raw
    $modelId = [regex]::Match($constants, '(?m)^#define MODEL_ID "([^"]+)"').Groups[1].Value
    $revision = [regex]::Match($constants, '(?m)^#define MODEL_REVISION "([^"]+)"').Groups[1].Value
    if (!$modelId -or !$revision -or $manifest.model -ne $modelId -or $manifest.revision -ne $revision) {
        throw 'Model asset manifest does not match the model/revision pinned by the inference server.'
    }
    foreach ($file in $modelFiles) {
        $path = Join-Path $ModelDirectory $file
        $description = $manifest.files[$file]
        if (!$description -or !(Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "Missing required model asset or manifest entry: $file"
        }
        if ((Get-Item -LiteralPath $path).Length -ne $description.size -or
            (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $description.sha256) {
            throw "Model asset failed size/SHA-256 verification: $file"
        }
    }
}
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
    $variant = if ($IncludeModel) { 'with-model' } else { 'without-model' }
    $name = "token-trail-$Version-win-x64-$variant"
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
    if ($IncludeModel) {
        $model = New-Item -ItemType Directory -Path (Join-Path $stage.FullName 'models\Qwen3-0.6B') -Force
        foreach ($file in $modelFiles + @('asset-manifest.json')) {
            Copy-Item -LiteralPath (Join-Path $ModelDirectory $file) -Destination $model.FullName
        }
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
        if ($IncludeModel) {
            foreach ($file in $modelFiles + @('asset-manifest.json')) {
                $entry = $zip.GetEntry("$name/models/Qwen3-0.6B/$file")
                if (!$entry) { throw "Release ZIP is missing model asset $file." }
                if ($file -ne 'asset-manifest.json' -and $entry.Length -ne $manifest.files[$file].size) {
                    throw "Release ZIP contains a truncated model asset: $file"
                }
            }
        } elseif (@($zip.Entries | Where-Object FullName -Like "$name/models/*").Count) {
            throw 'The without-model ZIP must not contain model assets.'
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
