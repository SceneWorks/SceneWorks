param([Parameter(Mandatory)][int]$DesktopPid)

$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class BrowserWindow {
    [DllImport("user32.dll")] public static extern IntPtr GetAncestor(IntPtr hwnd, uint flags);
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
    [DllImport("user32.dll")] public static extern void mouse_event(uint flags, uint dx, uint dy, uint data, UIntPtr extra);
}
'@

function Find-Elements($root, $query) {
    # Use the same raw WebView descendants for snapshots and targeted lookups.
    foreach ($element in $root.FindAll([System.Windows.Automation.TreeScope]::Descendants,
            [System.Windows.Automation.Condition]::TrueCondition)) {
        try {
            $state = $element.Current
            $name = $state.Name
            $role = $state.ControlType.ProgrammaticName
            if ((-not $query.type -or $role -eq "ControlType.$($query.type)") -and
                (-not $query.named -or $name) -and
                ($query.includeOffscreen -or $query.reveal -or -not $state.IsOffscreen) -and
                ($query.scope -ne 'dialog' -or $role -in @('ControlType.Window','ControlType.Pane','ControlType.Group','ControlType.Custom')) -and
                (-not $query.id -or $state.AutomationId -eq $query.id) -and
                (-not $query.name -or $name -eq $query.name -or
                    ($query.prefix -and $name -and $name.StartsWith($query.name, [StringComparison]::Ordinal)))) {
                $element
            }
        } catch [System.Windows.Automation.ElementNotAvailableException] {
            if ($query.retryOnStale) { throw }
            # A stale React descendant does not invalidate its live siblings.
        }
    }
}
function Element-Snapshot($element) {
    $state = $element.Current
    $rect = $state.BoundingRectangle
    $toggle = $null
    $selection = $null
    $pattern = $null
    if ($element.TryGetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern, [ref]$pattern)) {
        $toggle = [string]$pattern.Current.ToggleState
    }
    if ($element.TryGetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern, [ref]$pattern)) {
        $selection = $pattern.Current.IsSelected
    }
    @{
        name = $state.Name; role = $state.ControlType.ProgrammaticName; enabled = $state.IsEnabled
        selected = $selection; toggle = $toggle; focus = $state.HasKeyboardFocus
        offscreen = $state.IsOffscreen
        rect = if (-not $rect.IsEmpty) { @($rect.X, $rect.Y, $rect.Width, $rect.Height) } else { @() }
    }
}
function Invoke-Element($element) {
    $pattern = $null
    if ($element.TryGetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern, [ref]$pattern)) {
        $pattern.Invoke()
    } elseif ($element.TryGetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern, [ref]$pattern)) {
        $pattern.Select()
    } elseif ($element.TryGetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern, [ref]$pattern)) {
        $pattern.Toggle()
    } else {
        throw 'The visible control does not expose an invokable automation pattern'
    }
}
function App-Root {
    $app = Get-Process -Id $DesktopPid
    if ((Get-Process -Id $PID).SessionId -ne $app.SessionId -or $app.SessionId -eq 0) {
        throw 'UI Automation and the installed desktop must share an interactive Windows session'
    }
    if ($app.MainWindowHandle -eq [IntPtr]::Zero) { return }
    $root = [System.Windows.Automation.AutomationElement]::FromHandle($app.MainWindowHandle)
    if ($root.Current.ProcessId -ne $DesktopPid) { throw 'The automation window is not the installed desktop' }
    $root
}
function Native-FileDialog($root) {
    $desktop = [System.Windows.Automation.AutomationElement]::RootElement
    $owner = [IntPtr]$root.Current.NativeWindowHandle
    $condition = [System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
        [System.Windows.Automation.ControlType]::Window)
    # Check native ownership before reading a top-level window's title.
    $matches = @(foreach ($candidate in $desktop.FindAll([System.Windows.Automation.TreeScope]::Children, $condition)) {
        $handle = [IntPtr]$candidate.Current.NativeWindowHandle
        if ($handle -eq [IntPtr]::Zero -or $handle -eq $owner -or
            [BrowserWindow]::GetAncestor($handle, 3) -ne $owner) {
            continue
        }
        if ($candidate.Current.Name -eq 'Open' -and -not $candidate.Current.IsOffscreen) { $candidate }
    })
    if ($matches.Count -eq 1) { $matches[0] }
}
function Select-Control($root, $query) {
    $matches = @(Find-Elements $root $query)
    if ($matches.Count -eq 1) { return $matches[0] }
    if ($query.prefer -eq 'smallest' -and $matches.Count -gt 1) {
        return $matches | Sort-Object { $_.Current.BoundingRectangle.Width * $_.Current.BoundingRectangle.Height } |
            Select-Object -First 1
    }
}
function Run-Command($request) {
    $completeRead = $request.action -in @('panel', 'snapshot')
    $root = App-Root
    if (-not $root) {
        if ($completeRead) { throw [System.Windows.Automation.ElementNotAvailableException]::new() }
        return
    }
    $window = $root
    if ($request.panel -eq 'native-file') {
        $window = Native-FileDialog $root
    } elseif ($request.panel -in @('Analyze for AI', 'Open image')) {
        $matches = @(Find-Elements $root @{ name = $request.panel; type = 'Window'; retryOnStale = $completeRead })
        if ($matches.Count -gt 1) { throw "More than one visible $($request.panel) Window in the owned application" }
        $window = $matches[0]
    } elseif ($request.panel) {
        $window = Select-Control $root @{ name = $request.panel; scope = 'dialog'; retryOnStale = $completeRead }
    }
    if (-not $window) { return }
    if ($request.action -eq 'snapshot') {
        $count = 0
        foreach ($control in (Find-Elements $window @{ named = $true; includeOffscreen = $request.includeOffscreen; retryOnStale = $true })) {
            $row = Element-Snapshot $control
            if ($row -isnot [hashtable] -or $row.name -isnot [string] -or -not $row.name -or
                $row.role -isnot [string] -or $row.role -notlike 'ControlType.*' -or
                (-not $request.includeOffscreen -and $row.offscreen)) {
                throw [System.Windows.Automation.ElementNotAvailableException]::new()
            }
            $row
            $count++
            if ($request.limit -and $count -ge $request.limit) { break }
        }
        return
    }
    if ($request.action -eq 'panel') { return Element-Snapshot $window }
    $target = Select-Control $window $request
    if (-not $target -and $request.panel -eq 'native-file' -and
        $request.action -eq 'set' -and $request.name -eq 'File name') {
        $target = Select-Control $window @{ type = 'Edit'; id = '1148' }
    }
    if (-not $target) { return }
    if ($request.action -eq 'find') { return Element-Snapshot $target }
    if (-not $target.Current.IsEnabled) { return }
    if ($request.reveal -and $target.Current.IsOffscreen) {
        $scroll = $null
        if ($target.TryGetCurrentPattern([System.Windows.Automation.ScrollItemPattern]::Pattern, [ref]$scroll)) {
            $scroll.ScrollIntoView()
        } else {
            $target.SetFocus()
        }
        if ($target.Current.IsOffscreen) { return }
    }
    switch ($request.action) {
        'invoke' { Invoke-Element $target }
        'set' { $target.GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern).SetValue([string]$request.value) }
        'focus' {
            $target.SetFocus()
            if (-not $target.Current.HasKeyboardFocus) { return }
        }
        'double-click' {
            $target.SetFocus()
            $rootOwner = [IntPtr]$root.Current.NativeWindowHandle
            if ([BrowserWindow]::GetAncestor([BrowserWindow]::GetForegroundWindow(), 3) -ne $rootOwner) {
                throw 'Refusing mouse input outside the owned foreground window'
            }
            $point = $target.GetClickablePoint()
            if (-not [BrowserWindow]::SetCursorPos([int]$point.X, [int]$point.Y)) { throw 'Could not place the cursor' }
            1..2 | ForEach-Object {
                [BrowserWindow]::mouse_event(2, 0, 0, 0, [UIntPtr]::Zero)
                [BrowserWindow]::mouse_event(4, 0, 0, 0, [UIntPtr]::Zero)
                Start-Sleep -Milliseconds 35
            }
        }
        default { throw "Unknown native automation action: $($request.action)" }
    }
    return $true
}

function New-AutomationResponse([string]$action, [object[]]$values) {
    if ($action -eq 'snapshot') { return @{ value = @($values) } }
    if ($values.Count -eq 0) { return @{ value = $null } }
    if ($values.Count -ne 1) { throw "UI Automation $action returned more than one value" }
    return @{ value = $values[0] }
}

while ($null -ne ($line = [Console]::ReadLine())) {
    try {
        $request = $line | ConvertFrom-Json
        $response = New-AutomationResponse $request.action @(Run-Command $request)
    } catch [System.Windows.Automation.ElementNotAvailableException] {
        # Discard any rows captured before the provider changed.
        $response = if ($request.action -in @('panel', 'snapshot')) { @{ value = 'pending' } }
            else { New-AutomationResponse $request.action @() }
    } catch {
        $response = @{ error = $_.Exception.Message }
    }
    [Console]::WriteLine((ConvertTo-Json -InputObject $response -Depth 5 -Compress))
}
