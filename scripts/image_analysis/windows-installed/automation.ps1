param([Parameter(Mandatory)][int]$DesktopPid)

$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Text;
public static class BrowserWindow {
    [DllImport("user32.dll")] public static extern IntPtr GetAncestor(IntPtr hwnd, uint flags);
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
    [DllImport("user32.dll")] public static extern void mouse_event(uint flags, uint dx, uint dy, uint data, UIntPtr extra);
    [DllImport("user32.dll")] public static extern bool IsChild(IntPtr parent, IntPtr child);
    [DllImport("user32.dll")] public static extern IntPtr GetDlgItem(IntPtr hwnd, int id);
    [DllImport("user32.dll")] public static extern int GetDlgCtrlID(IntPtr hwnd);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetClassName(IntPtr hwnd, StringBuilder name, int length);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern IntPtr FindWindowEx(IntPtr parent, IntPtr child, string name, string title);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern IntPtr SendMessageTimeout(IntPtr hwnd, uint message, UIntPtr wParam, string text, uint flags, uint timeout, out UIntPtr result);
    [DllImport("user32.dll")] public static extern bool PostMessage(IntPtr hwnd, uint message, UIntPtr wParam, IntPtr lParam);

    public static string WindowClass(IntPtr hwnd) {
        var name = new StringBuilder(128);
        GetClassName(hwnd, name, name.Capacity);
        return name.ToString();
    }

    public static IntPtr FileNameEdit(IntPtr field) {
        if (WindowClass(field) == "Edit") return field;
        var edit = FindWindowEx(field, IntPtr.Zero, "Edit", null);
        if (edit != IntPtr.Zero) return edit;
        var combo = FindWindowEx(field, IntPtr.Zero, "ComboBox", null);
        return combo == IntPtr.Zero ? IntPtr.Zero : FindWindowEx(combo, IntPtr.Zero, "Edit", null);
    }

    public static bool SetFileName(IntPtr edit, string path) {
        UIntPtr result;
        // WM_SETTEXT, abort if the native dialog stops responding.
        return SendMessageTimeout(edit, 0x000C, UIntPtr.Zero, path, 2, 2000, out result) != IntPtr.Zero && result != UIntPtr.Zero;
    }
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
    $owner = [IntPtr]$root.Current.NativeWindowHandle
    # WebView2 puts the Win32 chooser inside the verified desktop's UIA tree.
    $matches = @(foreach ($candidate in (Find-Elements $root @{ name = 'Open'; type = 'Window'; retryOnStale = $true })) {
        $handle = [IntPtr]$candidate.Current.NativeWindowHandle
        if ($handle -ne [IntPtr]::Zero -and $handle -ne $owner) {
            $candidate
        }
    })
    if ($matches.Count -gt 1) { throw 'More than one native Open dialog in the installed desktop' }
    if ($matches.Count -eq 1) { $matches[0] }
}
function Native-FileDialogControl($window, [IntPtr]$dialog, [int]$id, [string]$name) {
    $control = [BrowserWindow]::GetDlgItem($dialog, $id)
    if ($control -ne [IntPtr]::Zero -and [BrowserWindow]::IsChild($dialog, $control)) { return $control }
    $matches = @(foreach ($item in (Find-Elements $window @{ name = $name; retryOnStale = $true })) {
        $handle = [IntPtr]$item.Current.NativeWindowHandle
        if ($handle -ne [IntPtr]::Zero -and [BrowserWindow]::IsChild($dialog, $handle) -and
            [BrowserWindow]::GetDlgCtrlID($handle) -eq $id) { $handle }
    })
    if ($matches.Count -eq 1) { return $matches[0] }
    return [IntPtr]::Zero
}
function Run-NativeFileCommand($root, $window, $request) {
    $dialog = [IntPtr]$window.Current.NativeWindowHandle
    $class = [BrowserWindow]::WindowClass($dialog)
    $field = Native-FileDialogControl $window $dialog 1148 'File name:'
    $edit = if ($field -ne [IntPtr]::Zero) { [BrowserWindow]::FileNameEdit($field) } else { [IntPtr]::Zero }
    $open = Native-FileDialogControl $window $dialog 1 'Open'
    if ($request.action -eq 'panel') {
        $owner = [IntPtr]$root.Current.NativeWindowHandle
        $proof = Element-Snapshot $window
        $proof.native = @{
            desktopHwnd = $owner.ToInt64(); dialogHwnd = $dialog.ToInt64(); dialogPid = $window.Current.ProcessId
            dialogClass = $class
            rootOwnerHwnd = [BrowserWindow]::GetAncestor($dialog, 3).ToInt64()
            foregroundHwnd = [BrowserWindow]::GetForegroundWindow().ToInt64()
            fileNameFieldHwnd = $field.ToInt64(); fileNameHwnd = $edit.ToInt64(); openHwnd = $open.ToInt64()
        }
        return $proof
    }
    if ($class -ne '#32770') { throw 'The owned Open window is not a native Win32 dialog' }
    if ($request.action -eq 'set' -and $request.name -eq 'File name') {
        if ($edit -eq [IntPtr]::Zero -or -not [BrowserWindow]::IsChild($dialog, $edit)) { return }
        return [BrowserWindow]::SetFileName($edit, [string]$request.value)
    }
    if ($request.action -eq 'invoke' -and $request.name -eq 'Open') {
        if ($open -eq [IntPtr]::Zero -or [BrowserWindow]::WindowClass($open) -ne 'Button') { return }
        # BM_CLICK on the owned dialog's IDOK stock button.
        return [BrowserWindow]::PostMessage($open, 0x00F5, [UIntPtr]::Zero, [IntPtr]::Zero)
    }
    throw 'Unsupported native file chooser command'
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
        if ($window) { return Run-NativeFileCommand $root $window $request }
        return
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
