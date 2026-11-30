$ErrorActionPreference = 'Stop'
$directory = Join-Path ([IO.Path]::GetTempPath()) "sceneworks-nsis-fixture-$([Guid]::NewGuid())"
New-Item -ItemType Directory -Path $directory | Out-Null
try {
    . "$PSScriptRoot/install-nsis-for-cpu-smoke.ps1" $directory $directory $directory
    $shell = Join-Path $directory 'SceneWorks.exe'
    $entry = @{
        DisplayName = 'SceneWorks'
        DisplayVersion = '0.11.1'
        MainBinaryName = 'SceneWorks.exe'
        InstallLocation = '"' + $directory + '"'
    }
    foreach ($file in @('SceneWorks.exe', 'sceneworks-api.exe', 'uninstall.exe')) {
        New-Item -ItemType File -Path (Join-Path $directory $file) | Out-Null
    }
    if (Find-RegisteredSceneWorksShell $entry '0.11.1' @($directory)) {
        throw 'A package without the GPU sidecar was accepted'
    }
    New-Item -ItemType File -Path (Join-Path $directory 'sceneworks-api-candle.exe') | Out-Null
    if ((Find-RegisteredSceneWorksShell $entry '0.11.1' @($directory)) -ne $shell) {
        throw 'The fresh Tauri registry entry with quoted InstallLocation was not resolved'
    }
    if (Find-RegisteredSceneWorksShell $entry '0.11.0' @($directory)) {
        throw 'An unrelated version was accepted'
    }
    if (Find-RegisteredSceneWorksShell $entry '0.11.1' @((Join-Path $directory 'other'))) {
        throw 'A registry entry outside the owned or default directories was accepted'
    }
    if ((Find-SceneWorksShell $directory $shellNames) -ne $shell) {
        throw 'The fresh requested directory was not resolved'
    }
} finally {
    Remove-Item -LiteralPath $directory -Recurse
}
