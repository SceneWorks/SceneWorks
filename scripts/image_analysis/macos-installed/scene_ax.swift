import AppKit
import ApplicationServices
import Foundation

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

func attribute(_ element: AXUIElement, _ name: String) -> CFTypeRef? {
    var value: CFTypeRef?
    guard AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success else { return nil }
    return value
}

struct Entry {
    let element: AXUIElement
    let depth: Int
    let role: String
    let names: [String]

    init(_ element: AXUIElement, depth: Int) {
        self.element = element
        self.depth = depth
        role = attribute(element, kAXRoleAttribute) as? String ?? ""
        let ownNames = [kAXTitleAttribute, kAXDescriptionAttribute, kAXValueAttribute, kAXIdentifierAttribute]
            .compactMap { attribute(element, $0) as? String }
            .filter { !$0.isEmpty }
        // WKWebView sometimes exports an input's wrapping HTML label as a sibling static text.
        if ownNames.isEmpty, role == kAXButtonRole, let parent = attribute(element, kAXParentAttribute),
           CFGetTypeID(parent) == AXUIElementGetTypeID(),
           let siblings = attribute(parent as! AXUIElement, kAXChildrenAttribute) as? [AXUIElement],
           siblings.count == 2,
           let label = siblings.first(where: { (attribute($0, kAXRoleAttribute) as? String) == kAXStaticTextRole }),
           let labelText = attribute(label, kAXValueAttribute) as? String, !labelText.isEmpty {
            names = [labelText]
        } else {
            names = ownNames
        }
    }
}

let args = Array(CommandLine.arguments.dropFirst())
if args == ["--preflight"] {
    guard let session = CGSessionCopyCurrentDictionary() as? [String: Any],
          session["kCGSSessionOnConsoleKey"] as? Bool == true,
          session["kCGSessionLoginDoneKey"] as? Bool == true,
          AXIsProcessTrusted() else {
        fail("Native macOS acceptance requires the logged-in console and working Accessibility trust")
    }
    print("Native console and Accessibility trust are available")
    exit(0)
}
guard args.count >= 3, let pid = Int32(args[0]) else {
    fail("Usage: scene_ax PID /absolute/Task.app dump|dump-web|wait|press|set|front [arguments]")
}
guard AXIsProcessTrusted() else { fail("Accessibility permission is unavailable to this process") }
let expected = URL(fileURLWithPath: args[1]).resolvingSymlinksInPath().standardizedFileURL.path
guard let app = NSRunningApplication(processIdentifier: pid),
      app.bundleURL?.resolvingSymlinksInPath().standardizedFileURL.path == expected else {
    fail("Target process is not the designated packaged copy")
}
if args[2] == "front" {
    guard app.activate() else { fail("The task-owned app could not be activated") }
    exit(0)
}
let root = AXUIElementCreateApplication(pid)
_ = AXUIElementSetMessagingTimeout(root, 0.5)

func entries(webOnly: Bool = false) -> [Entry] {
    let windows = attribute(root, kAXWindowsAttribute) as? [AXUIElement] ?? []
    var stack = windows.reversed().map { ($0, 0, false) }
    var output: [Entry] = []
    while let (element, depth, parentIsWeb) = stack.popLast(), output.count < 1600 {
        let role = attribute(element, kAXRoleAttribute) as? String ?? ""
        let isWeb = parentIsWeb || role == "AXWebArea"
        if !webOnly || isWeb {
            output.append(Entry(element, depth: depth))
        }
        // The trusted broker exports only WebKit content. Do not walk the native file panel.
        if depth < 26 && (!webOnly || isWeb || ["AXWindow", "AXGroup", "AXScrollArea", "AXSplitGroup"].contains(role)) {
            let children = attribute(element, kAXChildrenAttribute) as? [AXUIElement] ?? []
            stack.append(contentsOf: children.reversed().map { ($0, depth + 1, isWeb) })
        }
    }
    return output
}

switch args[2] {
case "dump", "dump-web":
    for entry in entries(webOnly: args[2] == "dump-web") {
        // WebKit exposes ARIA pressed buttons as check boxes in the native tree.
        let toggleRoles = [kAXCheckBoxRole, kAXRadioButtonRole, "AXToggleButton"]
        let value = toggleRoles.contains(entry.role)
            ? (attribute(entry.element, kAXValueAttribute) as? NSNumber
               ?? attribute(entry.element, kAXSelectedAttribute) as? NSNumber)
            : nil
        let names = entry.names + (value.map { ["state=\($0.intValue)"] } ?? [])
        print(String(repeating: "  ", count: entry.depth) + entry.role
              + (names.isEmpty ? "" : " | " + names.joined(separator: " | ")))
    }
case "wait", "press", "set":
    guard (args[2] == "set" && args.count == 6) || (args[2] != "set" && args.count == 5) else {
        fail("wait/press/set need an AX role and exact name. set also needs a value.")
    }
    let deadline = Date().addingTimeInterval(12)
    repeat {
        let matches = entries().filter {
            $0.role == args[3] && ($0.names.contains(args[4]) || (args[2] == "wait" && args[4] == "*"))
        }
        if args[2] != "wait" && matches.count > 1 { fail("More than one matching accessibility element") }
        if let entry = matches.first {
            if args[2] == "press", AXUIElementPerformAction(entry.element, kAXPressAction as CFString) != .success {
                fail("The selected element did not accept AXPress")
            }
            if args[2] == "set", AXUIElementSetAttributeValue(entry.element, kAXValueAttribute as CFString, args[5] as CFString) != .success {
                fail("The named target did not accept an AX value")
            }
            print("\(entry.role) \(entry.names.joined(separator: " | "))")
            exit(0)
        }
        Thread.sleep(forTimeInterval: 0.2)
    } while Date() < deadline
    fail("No matching accessibility element appeared")
default:
    fail("Unknown action")
}
