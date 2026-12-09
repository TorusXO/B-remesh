param(
    [Parameter(Mandatory)][string]$QtDir,
    [Parameter(Mandatory)][string]$MinGWDir,
    [string]$BuildDir = 'build',
    [string]$OutputDir = 'dist',
    [string]$NoticesDir = 'build/release-notices'
)

$ErrorActionPreference = 'Stop'
$source = Split-Path $PSScriptRoot -Parent
$build = (Resolve-Path -LiteralPath $BuildDir).Path
$qt = (Resolve-Path -LiteralPath $QtDir).Path
$mingw = (Resolve-Path -LiteralPath $MinGWDir).Path
$notices = (Resolve-Path -LiteralPath $NoticesDir).Path
$dist = (New-Item -ItemType Directory -Force -Path $OutputDir).FullName
$addon = Join-Path $source 'blender/feature_remesh'
$versionInfo = Select-String -Path (Join-Path $addon '__init__.py') -Pattern '"version": \((\d+), (\d+), (\d+)\)'
$version = ($versionInfo.Matches[0].Groups | Select-Object -Skip 1 | ForEach-Object Value) -join '.'
$staging = Join-Path ([IO.Path]::GetTempPath()) ("bremesh-release-" + [guid]::NewGuid().ToString('N'))
$engineStage = Join-Path $staging 'engine'
$addonStage = Join-Path $staging 'feature_remesh'
try {
    New-Item -ItemType Directory -Path $engineStage,$addonStage | Out-Null
    foreach ($filename in 'B-remesh.exe','BRemeshField.dll','BRemeshGuided.exe','beveled-housing.obj','beveled-housing.mtl') {
        Copy-Item -LiteralPath (Join-Path $build $filename) -Destination $engineStage
    }
    foreach ($filename in 'Qt6Core.dll','Qt6Gui.dll','Qt6Widgets.dll') {
        Copy-Item -LiteralPath (Join-Path $qt ('bin/' + $filename)) -Destination $engineStage
    }
    foreach ($filename in 'libgcc_s_seh-1.dll','libstdc++-6.dll','libwinpthread-1.dll') {
        Copy-Item -LiteralPath (Join-Path $mingw ('bin/' + $filename)) -Destination $engineStage
    }
    $platforms = (New-Item -ItemType Directory -Path "$engineStage/platforms").FullName
    Copy-Item -LiteralPath "$qt/plugins/platforms/qwindows.dll" -Destination $platforms
    "[Paths]`nPrefix=.`nPlugins=." | Set-Content -LiteralPath "$engineStage/qt.conf" -Encoding ascii
    Copy-Item -LiteralPath "$PSScriptRoot/THIRD-PARTY.md" -Destination $engineStage
    Copy-Item -LiteralPath $notices -Destination "$engineStage/notices" -Recurse
    Copy-Item -LiteralPath "$source/LICENSE" -Destination $engineStage

    $payload = Join-Path $staging 'engine.zip'
    Compress-Archive -Path "$engineStage/*" -DestinationPath $payload
    $setup = Join-Path $dist "B-remesh-$version-Windows-x64-Setup.exe"
    $compiler = "$env:SystemRoot/Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    & $compiler /nologo /target:winexe /platform:x64 /optimize+ "/out:$setup" "/resource:$payload,engine.zip" '/reference:System.IO.Compression.dll' '/reference:System.IO.Compression.FileSystem.dll' (Join-Path $PSScriptRoot 'EngineSetup.cs')
    if ($LASTEXITCODE) {
        throw "Engine setup compilation failed with code $LASTEXITCODE."
    }

    Copy-Item -Path "$addon/*.py" -Destination $addonStage
    Copy-Item -LiteralPath "$source/blender/COPYING" -Destination "$addonStage/COPYING"
    Copy-Item -LiteralPath "$source/README.txt" -Destination $addonStage
    $addonZip = Join-Path $dist "B-remesh-$version-Blender.zip"
    Compress-Archive -LiteralPath $addonStage -DestinationPath $addonZip -Force
    Get-Item -LiteralPath $setup,$addonZip
}
finally {
    # This path is generated for this invocation under the system temp directory.
    if ((Test-Path -LiteralPath $staging) -and ((Resolve-Path -LiteralPath $staging).Path -eq $staging)) {
        Remove-Item -LiteralPath $staging -Recurse -Force
    }
}
