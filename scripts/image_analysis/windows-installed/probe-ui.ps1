param(
    [Parameter(Mandatory)][int]$DesktopPid,
    [Parameter(Mandatory)][string]$WebViewData,
    [Parameter(Mandatory)][string]$Evidence
)

$ErrorActionPreference = 'Stop'
$report = @{ phase = 'entered'; appPid = $DesktopPid; powershellVersion = $PSVersionTable.PSVersion.ToString() }
function Save-Probe {
    $report | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $Evidence
}
function Set-Phase([string]$phase) {
    $report.phase = $phase
    Save-Probe
}
Save-Probe
function Wait-For([string]$description, [scriptblock]$action) {
    $clock = [Diagnostics.Stopwatch]::StartNew()
    do {
        try {
            $result = & $action
            if ($result) { return $result }
        } catch [System.Windows.Automation.ElementNotAvailableException] {
            # React can replace a provider between discovery and reading it.
        }
        Start-Sleep -Milliseconds 250
    } while ($clock.Elapsed.TotalSeconds -lt 18)
    throw "Timed out waiting for $description in the installed application"
}
function Find-Control([string]$name, [string]$controlType, [switch]$prefix) {
    $type = [System.Windows.Automation.ControlType]::$controlType
    $condition = [System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty, $type)
    foreach ($candidate in $window.FindAll([System.Windows.Automation.TreeScope]::Descendants, $condition)) {
        $candidateName = $candidate.Current.Name
        if (-not $candidate.Current.IsOffscreen -and ($candidateName -eq $name -or
                ($prefix -and $candidateName.StartsWith($name, [StringComparison]::Ordinal)))) {
            return $candidate
        }
    }
}
function Invoke-Control($element) {
    $element.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
}

try {
    Set-Phase 'checking-session'
    $report.userInteractive = [Environment]::UserInteractive
    $report.probeSessionId = (Get-Process -Id $PID).SessionId
    $report.apartment = [string][Threading.Thread]::CurrentThread.GetApartmentState()
    $app = Get-Process -Id $DesktopPid
    $report.appSessionId = $app.SessionId
    if (-not $report.userInteractive -or $report.probeSessionId -eq 0 -or
        $report.probeSessionId -ne $report.appSessionId) {
        throw 'No interactive Windows desktop session shared by UI Automation and SceneWorks'
    }
    Set-Phase 'reading-runtime-registration'
    $runtimeKey = 'Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}'
    $report.registeredRuntime = @(foreach ($key in "HKLM:\SOFTWARE\WOW6432Node\$runtimeKey", "HKCU:\Software\$runtimeKey") {
        if (Test-Path -LiteralPath $key) {
            @{ key = $key; version = (Get-ItemProperty -LiteralPath $key -Name pv -ErrorAction SilentlyContinue).pv }
        }
    })
    Set-Phase 'loading-uia-assemblies'
    Add-Type -AssemblyName UIAutomationClient
    Add-Type -AssemblyName UIAutomationTypes
    Set-Phase 'waiting-for-window'
    $handle = Wait-For 'a top-level SceneWorks window' {
        $app.Refresh()
        if ($app.HasExited) { throw 'SceneWorks exited before exposing its window' }
        if ($app.MainWindowHandle -ne [IntPtr]::Zero) { $app.MainWindowHandle }
    }
    $report.windowHandle = $handle.ToInt64()
    Set-Phase 'binding-uia-window'
    $window = [System.Windows.Automation.AutomationElement]::FromHandle($handle)
    $report.window = @{ name = $window.Current.Name; pid = $window.Current.ProcessId }
    if ($report.window.pid -ne $DesktopPid) { throw 'The HWND does not belong to the installed launch' }

    Set-Phase 'observing-webview-process'
    [void](Wait-For 'a descendant WebView2 browser using the task-owned profile' {
        $rows = @(Get-CimInstance Win32_Process)
        $knownPids = [Collections.Generic.HashSet[int]]::new()
        [void]$knownPids.Add($DesktopPid)
        do {
            $count = $knownPids.Count
            foreach ($row in $rows) {
                if ($knownPids.Contains([int]$row.ParentProcessId)) {
                    [void]$knownPids.Add([int]$row.ProcessId)
                }
            }
        } while ($knownPids.Count -ne $count)
        $report.webView = @(foreach ($row in $rows) {
            if ($knownPids.Contains([int]$row.ProcessId) -and $row.Name -eq 'msedgewebview2.exe' -and $row.ExecutablePath) {
                @{
                    pid = $row.ProcessId
                    parentPid = $row.ParentProcessId
                    path = $row.ExecutablePath
                    version = (Get-Item -LiteralPath $row.ExecutablePath).VersionInfo.ProductVersion
                    ownProfile = ([string]$row.CommandLine).IndexOf($WebViewData, [StringComparison]::OrdinalIgnoreCase) -ge 0
                }
            }
        })
        Save-Probe
        [bool]($report.webView | Where-Object ownProfile)
    })

    Set-Phase 'finding-workspace-input'
    $input = Wait-For 'the WebView workspace name edit' { Find-Control 'Workspace name' 'Edit' }
    $report.workspaceInput = @{ name = $input.Current.Name; provider = $input.Current.FrameworkId }
    Set-Phase 'setting-workspace-input'
    $input.GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern).SetValue('Installed Windows UI probe')
    $create = Wait-For 'enabled Create workspace' {
        $button = Find-Control 'Create workspace' 'Button'
        if ($button -and $button.Current.IsEnabled) { $button }
    }
    Set-Phase 'creating-workspace'
    Invoke-Control $create
    $report.workspaceInvoked = $true
    Save-Probe
    [void](Wait-For 'the workspace gate to close' { -not (Find-Control 'Workspace name' 'Edit') })

    Set-Phase 'opening-models'
    $models = Wait-For 'the Models button' { Find-Control 'Models' 'Button' }
    Invoke-Control $models
    $utility = Wait-For 'the rendered Utility Models tab' { Find-Control 'Utility Models' 'TabItem' -Prefix }
    $report.utilityModelsTab = @{ name = $utility.Current.Name; provider = $utility.Current.FrameworkId }
    $report.webViewAccessibilityObserved = $true
    Set-Phase 'complete'
} catch {
    $report.error = $_.Exception.Message
    throw
} finally {
    Save-Probe
}
