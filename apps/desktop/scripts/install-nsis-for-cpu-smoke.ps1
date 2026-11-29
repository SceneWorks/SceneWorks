param(
    [Parameter(Mandatory)][string]$InstallerDirectory,
    [Parameter(Mandatory)][string]$RequestedInstallDirectory,
    [Parameter(Mandatory)][string]$EvidenceDirectory
)

$ErrorActionPreference = 'Stop'
$shellNames = @('SceneWorks.exe', 'sceneworks-desktop.exe')

function Find-SceneWorksShell($directory, $allowedShells) {
    $required = @('sceneworks-api.exe', 'sceneworks-api-candle.exe', 'uninstall.exe')
    foreach ($name in $required) {
        if (-not (Test-Path -LiteralPath (Join-Path $directory $name) -PathType Leaf)) { return }
    }
    $shells = @($allowedShells | Where-Object {
        Test-Path -LiteralPath (Join-Path $directory $_) -PathType Leaf
    })
    if ($shells.Count -eq 1) { Join-Path $directory $shells[0] }
}

function Find-RegisteredSceneWorksShell($entry, $expectedVersion, $allowedDirectories) {
    if ($entry.DisplayName -ne 'SceneWorks' -or $entry.DisplayVersion -ne $expectedVersion -or
        $entry.MainBinaryName -notin $shellNames -or -not $entry.InstallLocation) { return }
    $directory = ([string]$entry.InstallLocation).Trim('"')
    if ($directory -in $allowedDirectories) {
        Find-SceneWorksShell $directory @($entry.MainBinaryName)
    }
}

if ($MyInvocation.InvocationName -eq '.') { return }

$installers = @(Get-ChildItem -LiteralPath $InstallerDirectory -Filter '*.exe' -File)
if ($installers.Count -ne 1) { throw "Expected one NSIS installer, found $($installers.Count)" }
$installer = $installers[0]
if ($installer.Name -notmatch '^SceneWorks_(\d[\w.+-]*)_x64-setup\.exe$') {
    throw "Unexpected SceneWorks x64 NSIS installer name: $($installer.Name)"
}
$version = $Matches[1]

$uninstallKey = 'Microsoft\Windows\CurrentVersion\Uninstall\SceneWorks'
$registrationKeys = @(
    "HKCU:\Software\$uninstallKey"
    "HKLM:\Software\$uninstallKey"
    "HKLM:\Software\WOW6432Node\$uninstallKey"
)
$defaultDirectories = @(
    (Join-Path $env:LOCALAPPDATA 'Programs\SceneWorks')
    (Join-Path $env:LOCALAPPDATA 'SceneWorks')
    foreach ($programFiles in @($env:ProgramW6432, $env:ProgramFiles, ${env:ProgramFiles(x86)})) {
        if ($programFiles) { Join-Path $programFiles 'SceneWorks' }
    }
)
$allowedDirectories = @($RequestedInstallDirectory) + $defaultDirectories
foreach ($path in ($registrationKeys + $allowedDirectories)) {
    if (Test-Path -LiteralPath $path) {
        throw "CPU smoke requires a fresh host; SceneWorks path already exists: $path"
    }
}

$receipt = @{
    installerName = $installer.Name
    installerSha256 = (Get-FileHash -LiteralPath $installer.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    requestedInstallDirectory = $RequestedInstallDirectory
    knownDefaultDirectories = $defaultDirectories
    expectedVersion = $version
}
try {
    # Tauri's MultiUser setup may replace /D with the default path for this
    # user or the machine. Put the unquoted /D argument last per NSIS.
    $process = Start-Process -FilePath $installer.FullName `
        -ArgumentList "/S /CurrentUser /D=$RequestedInstallDirectory" -PassThru
    if (-not $process.WaitForExit(180000)) {
        Stop-Process -Id $process.Id -ErrorAction SilentlyContinue
        throw "NSIS did not exit within three minutes"
    }
    $receipt.exitCode = $process.ExitCode
    if ($process.ExitCode -ne 0) { throw "NSIS exited with $($process.ExitCode)" }

    $wait = [Diagnostics.Stopwatch]::StartNew()
    do {
        $entries = @(foreach ($key in $registrationKeys) {
            if (Test-Path -LiteralPath $key) {
                Get-ItemProperty -LiteralPath $key
            }
        })
        $receipt.registrations = @($entries | Select-Object PSPath, DisplayName, DisplayVersion, InstallLocation, MainBinaryName)
        $registered = @($entries | ForEach-Object {
            Find-RegisteredSceneWorksShell $_ $version $allowedDirectories
        } | Select-Object -Unique)
        if ($registered.Count -gt 1) { throw "NSIS registered more than one new SceneWorks installation" }
        $app = if ($registered.Count -eq 1) {
            $registered[0]
        } else {
            Find-SceneWorksShell $RequestedInstallDirectory $shellNames
        }
        if ($app) {
            $receipt.installedExecutable = $app
            $receipt.detection = if ($registered.Count -eq 1) { 'fresh-uninstall-registration' } else { 'fresh-requested-directory' }
            $app
            return
        }
        Start-Sleep -Seconds 1
    } while ($wait.Elapsed.TotalSeconds -lt 45)
    throw "NSIS exited 0 but no new SceneWorks $version install with both API sidecars appeared within 45 seconds. See install.json."
} catch {
    $receipt.error = $_.Exception.Message
    throw
} finally {
    $receipt | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $EvidenceDirectory 'install.json')
}
