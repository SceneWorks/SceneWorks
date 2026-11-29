param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Evidence,
    [Parameter(Mandatory)][string]$Fixture,
    [Parameter(Mandatory)][string]$TauriDriver,
    [Parameter(Mandatory)][string]$EdgeDriver,
    [Parameter(Mandatory)][string]$WebView2,
    [ValidateSet('--qualified', '--missing-detector')][string]$Mode = '--qualified'
)

$ErrorActionPreference = 'Stop'
if ($env:RUNNER_ENVIRONMENT -ne 'github-hosted' -or $env:RUNNER_OS -ne 'Windows') {
    throw 'Program firewall rules are permitted only in an ephemeral GitHub-hosted Windows job'
}

$appFile = Get-Item -LiteralPath $App
$driverFile = Get-Item -LiteralPath $TauriDriver
$edgeFile = Get-Item -LiteralPath $EdgeDriver
$webViewFile = Get-Item -LiteralPath $WebView2
$signature = Get-AuthenticodeSignature -LiteralPath $edgeFile.FullName
if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'Microsoft Corporation') {
    throw 'Microsoft Edge Driver must carry a valid Microsoft signature'
}
if ($webViewFile.Name -ne 'msedgewebview2.exe') { throw 'Specify the exact installed WebView2 runtime executable' }
$edgeVersion = (& $edgeFile.FullName --version) -replace '^.*?(\d+\.\d+\.\d+\.\d+).*$', '$1'
if ($LASTEXITCODE -ne 0 -or $edgeVersion -ne $webViewFile.VersionInfo.ProductVersion) {
    throw "Edge Driver $edgeVersion differs from runtime $($webViewFile.VersionInfo.ProductVersion)"
}

$programs = @(
    (Get-ChildItem -LiteralPath $appFile.DirectoryName -Recurse -Filter '*.exe' -File).FullName
    $driverFile.FullName
    $edgeFile.FullName
    $webViewFile.FullName
    (Get-Command node -CommandType Application).Source
) | Sort-Object -Unique
# All usable IPv4 and IPv6 destination addresses except IPv4 and IPv6 loopback.
$remote = @('0.0.0.1-126.255.255.255', '128.0.0.0-255.255.255.255', '::2-ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff')
$runId = [Guid]::NewGuid().ToString()
$group = "SceneWorks image analysis witness $runId"
$proof = @{
    runId = $runId
    scope = 'Installed executable and driver process egress only; system services remain online'
    app = $appFile.FullName
    webView = $webViewFile.FullName
    webViewVersion = $edgeVersion
    programs = $programs
    deniedAddresses = $remote
}
New-Item -ItemType Directory -Path $Evidence -Force | Out-Null
$proofFile = Join-Path $Evidence 'firewall.json'
$pendingFile = Join-Path $Evidence 'image-analysis.pending.json'
$finalFile = Join-Path $Evidence 'image-analysis.json'
foreach ($file in @($proofFile, $pendingFile, $finalFile)) {
    if (Test-Path -LiteralPath $file) { throw "An acceptance receipt already exists: $file" }
}

function Test-ActiveEgressRules {
    $disabled = @(Get-NetFirewallProfile -PolicyStore ActiveStore | Where-Object Enabled -ne True)
    if ($disabled.Count) { throw 'Windows Firewall is not active for every profile' }
    $rules = @(Get-NetFirewallRule -PolicyStore ActiveStore -Group $group)
    if ($rules.Count -ne $programs.Count) { throw 'One or more witness rules are absent from active policy' }
    foreach ($rule in $rules) {
        $application = $rule | Get-NetFirewallApplicationFilter
        $addresses = $rule | Get-NetFirewallAddressFilter
        if ($rule.Enabled -ne 'True' -or $rule.Action -ne 'Block' -or $rule.Direction -ne 'Outbound' -or
            $application.Program -notin $programs -or (Compare-Object $remote $addresses.RemoteAddress)) {
            throw "Active firewall rule differs from the requested per-program deny: $($rule.DisplayName)"
        }
    }
}

$checkedAfter = $false
$oldEnvironment = @{}
foreach ($name in @('SW_IMAGE_ANALYSIS_FIREWALL_EVIDENCE', 'TAURI_DRIVER', 'TAURI_NATIVE_DRIVER')) {
    $oldEnvironment[$name] = [Environment]::GetEnvironmentVariable($name)
}
try {
    foreach ($program in $programs) {
        New-NetFirewallRule -DisplayName "$group $([IO.Path]::GetFileName($program))" -Group $group `
            -Direction Outbound -Action Block -Profile Any -Program $program -RemoteAddress $remote | Out-Null
    }
    Test-ActiveEgressRules
    $proof.verifiedBefore = [DateTime]::UtcNow.ToString('o')
    $proof | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $proofFile
    $env:SW_IMAGE_ANALYSIS_FIREWALL_EVIDENCE = $proofFile
    $env:TAURI_DRIVER = $driverFile.FullName
    $env:TAURI_NATIVE_DRIVER = $edgeFile.FullName
    & node "$PSScriptRoot/check-installed-image-analysis.mjs" $appFile.FullName $Evidence $Fixture $Mode
    if ($LASTEXITCODE -ne 0) { throw "The installed hierarchy or Image Analysis WebView witness failed with exit code $LASTEXITCODE" }
    Test-ActiveEgressRules
    $pending = Get-Content -Raw -LiteralPath $pendingFile | ConvertFrom-Json
    if ($pending.firewallRunId -ne $runId) { throw 'The WebView witness was produced by a different firewall run' }
    $proof.verifiedAfter = [DateTime]::UtcNow.ToString('o')
    $checkedAfter = $true
} finally {
    foreach ($name in $oldEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $oldEnvironment[$name])
    }
    Remove-NetFirewallRule -Group $group -ErrorAction SilentlyContinue
    if (Get-NetFirewallRule -Group $group -ErrorAction SilentlyContinue) {
        throw "Could not remove task-owned firewall rules: $group"
    }
    $proof.rulesRemoved = [DateTime]::UtcNow.ToString('o')
    $proof | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $proofFile
    if ($checkedAfter) { Move-Item -LiteralPath $pendingFile -Destination $finalFile }
}
