import AppKit
import Carbon
import Foundation

// SohSetup: Native macOS Easy Setup Wizard & CLI activation helper for Soh.
// Zero network calls, zero telemetry, zero screen-capture/Accessibility APIs,
// and zero logging or persistence of any text typed into the live test field.

struct TargetBundleInfo {
    let bundleURL: URL
    let bundleID: String
    let version: String
    var japaneseModeID: String { "\(bundleID).Japanese" }
    var romanModeID: String { "\(bundleID).Roman" }
}

struct InputSourceSnapshot: Equatable {
    let parentRegistered: Bool
    let japaneseRegistered: Bool
    let romanRegistered: Bool
    let japaneseEnabled: Bool
    let romanEnabled: Bool
    let japaneseSelected: Bool

    var bothModesEnabled: Bool { japaneseEnabled && romanEnabled }
    var readyToType: Bool { japaneseEnabled && japaneseSelected }
}

enum TISController {
    private static func stringProperty(_ source: TISInputSource, _ key: CFString) -> String? {
        guard let raw = TISGetInputSourceProperty(source, key) else { return nil }
        return Unmanaged<CFString>.fromOpaque(raw).takeUnretainedValue() as String
    }

    private static func boolProperty(_ source: TISInputSource, _ key: CFString) -> Bool {
        guard let raw = TISGetInputSourceProperty(source, key) else { return false }
        return CFBooleanGetValue(Unmanaged<CFBoolean>.fromOpaque(raw).takeUnretainedValue())
    }

    private static func keyboardSources(includeAllInstalled: Bool) -> [TISInputSource] {
        let filter = [
            kTISPropertyInputSourceCategory as String: kTISCategoryKeyboardInputSource as String
        ]
        guard
            let list = TISCreateInputSourceList(filter as CFDictionary, includeAllInstalled)?
                .takeRetainedValue() as? [TISInputSource]
        else { return [] }
        return list
    }

    private static func find(_ id: String, includeAllInstalled: Bool = true) -> TISInputSource? {
        keyboardSources(includeAllInstalled: includeAllInstalled).first {
            stringProperty($0, kTISPropertyInputSourceID) == id
        }
    }

    static func snapshot(for target: TargetBundleInfo) -> InputSourceSnapshot {
        let all = keyboardSources(includeAllInstalled: true)
        let enabled = keyboardSources(includeAllInstalled: false)

        func hasID(_ list: [TISInputSource], _ id: String) -> Bool {
            list.contains { stringProperty($0, kTISPropertyInputSourceID) == id }
        }

        let currentID: String? = {
            guard let cur = TISCopyCurrentKeyboardInputSource()?.takeRetainedValue() else {
                return nil
            }
            return stringProperty(cur, kTISPropertyInputSourceID)
        }()

        return InputSourceSnapshot(
            parentRegistered: hasID(all, target.bundleID),
            japaneseRegistered: hasID(all, target.japaneseModeID),
            romanRegistered: hasID(all, target.romanModeID),
            japaneseEnabled: hasID(enabled, target.japaneseModeID),
            romanEnabled: hasID(enabled, target.romanModeID),
            japaneseSelected: currentID == target.japaneseModeID
        )
    }

    static func registerAndAttemptEnable(_ target: TargetBundleInfo) {
        if FileManager.default.fileExists(atPath: target.bundleURL.path) {
            _ = TISRegisterInputSource(target.bundleURL as CFURL)
        }
        // Request parent bundle first, then both selectable input modes.
        for id in [target.bundleID, target.japaneseModeID, target.romanModeID] {
            if let src = find(id, includeAllInstalled: true) {
                if !boolProperty(src, kTISPropertyInputSourceIsEnabled) {
                    _ = TISEnableInputSource(src)
                }
            }
        }
        if let parent = find(target.bundleID, includeAllInstalled: true),
            !boolProperty(parent, kTISPropertyInputSourceIsEnabled)
        {
            _ = TISEnableInputSource(parent)
        }
    }

    @discardableResult
    static func selectJapanese(_ target: TargetBundleInfo) -> Bool {
        guard let src = find(target.japaneseModeID, includeAllInstalled: false)
            ?? find(target.japaneseModeID, includeAllInstalled: true)
        else {
            return false
        }
        return TISSelectInputSource(src) == noErr
    }

    static func warmBackgroundIMProcess(_ target: TargetBundleInfo) {
        guard FileManager.default.fileExists(atPath: target.bundleURL.path) else { return }
        let config = NSWorkspace.OpenConfiguration()
        config.activates = false
        config.hides = true
        config.addsToRecentItems = false
        NSWorkspace.shared.openApplication(
            at: target.bundleURL,
            configuration: config,
            completionHandler: nil
        )
    }

    static func openKeyboardInputSourcesSettings() {
        let candidates = [
            "x-apple.systempreferences:com.apple.Keyboard-Settings.extension?InputSources",
            "x-apple.systempreferences:com.apple.Keyboard-Settings.extension",
            "x-apple.systempreferences:com.apple.preference.keyboard?InputSources",
        ]
        for raw in candidates {
            if let url = URL(string: raw), NSWorkspace.shared.open(url) {
                return
            }
        }
        let prefPane = URL(fileURLWithPath: "/System/Library/PreferencePanes/Keyboard.prefPane")
        _ = NSWorkspace.shared.open(prefPane)
    }
}

func resolveTargetBundle(explicitPath: String?) -> TargetBundleInfo {
    var candidateURLs: [URL] = []
    if let explicitPath, !explicitPath.isEmpty {
        candidateURLs.append(URL(fileURLWithPath: explicitPath).standardizedFileURL)
    }
    // If running inside `<Soh>.app/Contents/Helpers/Soh Setup.app/Contents/MacOS/SohSetup`,
    // `Bundle.main.bundleURL` is `<Soh>.app/Contents/Helpers/Soh Setup.app`, so 3 levels up is `<Soh>.app`.
    let mainBundle = Bundle.main.bundleURL.standardizedFileURL
    let parentCandidate = mainBundle
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
    if parentCandidate.pathExtension == "app" {
        candidateURLs.append(parentCandidate)
    }
    candidateURLs.append(URL(fileURLWithPath: "/Library/Input Methods/Soh.app"))
    candidateURLs.append(
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Input Methods/SohDev.app")
    )

    for url in candidateURLs {
        let plistURL = url.appendingPathComponent("Contents/Info.plist")
        if let dict = NSDictionary(contentsOf: plistURL),
            let id = dict["CFBundleIdentifier"] as? String
        {
            let ver = (dict["CFBundleShortVersionString"] as? String) ?? "0.8.3"
            return TargetBundleInfo(bundleURL: url, bundleID: id, version: ver)
        }
    }
    return TargetBundleInfo(
        bundleURL: URL(fileURLWithPath: "/Library/Input Methods/Soh.app"),
        bundleID: "com.elsoullabo.inputmethod.Soh",
        version: "0.8.3"
    )
}

func parseArgs() -> (mode: String, bundlePath: String?) {
    let args = Array(CommandLine.arguments.dropFirst())
    var mode = "gui"
    var bundlePath: String?
    var i = 0
    while i < args.count {
        switch args[i] {
        case "--status":
            mode = "status"
        case "--activate":
            mode = "activate"
        case "--test-ui-headless":
            mode = "test-ui-headless"
        case "--bundle":
            if i + 1 < args.count {
                bundlePath = args[i + 1]
                i += 1
            }
        case "-h", "--help":
            mode = "help"
        default:
            break
        }
        i += 1
    }
    return (mode, bundlePath)
}

let parsed = parseArgs()
let target = resolveTargetBundle(explicitPath: parsed.bundlePath)

switch parsed.mode {
case "help":
    print(
        """
        usage: SohSetup [--status | --activate | --test-ui-headless] [--bundle <Soh.app>]
          (no flags)          Open the interactive Soh Easy Setup Wizard window.
          --status            Print registration/enable/selection state (exit 0 when enabled).
          --activate          Register, attempt enable + select; open guided UI if OS confirmation is needed.
          --test-ui-headless  Verify wizard UI state transitions offscreen and exit 0.
        """
    )
    exit(0)

case "status":
    let snap = TISController.snapshot(for: target)
    print("bundle=\(target.bundleURL.path)")
    print("id=\(target.bundleID)")
    print("version=\(target.version)")
    print("registered=\(snap.japaneseRegistered && snap.romanRegistered)")
    print("japanese_enabled=\(snap.japaneseEnabled)")
    print("roman_enabled=\(snap.romanEnabled)")
    print("japanese_selected=\(snap.japaneseSelected)")
    exit(snap.japaneseEnabled ? 0 : 1)

case "activate":
    TISController.warmBackgroundIMProcess(target)
    TISController.registerAndAttemptEnable(target)
    // Poll briefly in case TIS registration settles asynchronously.
    for _ in 0..<6 {
        if TISController.snapshot(for: target).japaneseEnabled { break }
        Thread.sleep(forTimeInterval: 0.25)
        TISController.registerAndAttemptEnable(target)
    }
    if TISController.snapshot(for: target).japaneseEnabled {
        _ = TISController.selectJapanese(target)
        let finalSnap = TISController.snapshot(for: target)
        print("activated: japanese_enabled=\(finalSnap.japaneseEnabled) japanese_selected=\(finalSnap.japaneseSelected)")
        exit(0)
    }
    // macOS requires a one-time user click in System Settings -> launch guided wizard
    // detached via `/usr/bin/open` + Keyboard Input Sources Settings and return immediately
    // so CLI callers and AI agents never block on an interactive GUI event loop.
    TISController.openKeyboardInputSourcesSettings()
    let mainAppURL = Bundle.main.bundleURL.standardizedFileURL
    let wizardAppURL: URL = {
        if mainAppURL.pathExtension == "app" {
            return mainAppURL
        }
        return target.bundleURL.appendingPathComponent("Contents/Helpers/Soh Setup.app")
    }()
    if FileManager.default.fileExists(atPath: wizardAppURL.path) {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/open")
        var openArgs = [wizardAppURL.path]
        if let explicit = parsed.bundlePath, !explicit.isEmpty {
            openArgs += ["--args", "--bundle", explicit]
        }
        proc.arguments = openArgs
        try? proc.run()
        proc.waitUntilExit()
    }
    print("activated: japanese_enabled=false guided_setup_opened=true")
    exit(0)

case "test-ui-headless":
    let ok = MainActor.assumeIsolated { () -> Bool in
        _ = NSApplication.shared
        let controller = SetupWizardController(target: target)
        return controller.buildHeadlessForVerification()
    }
    if ok {
        print("SohSetup headless UI check: PASS")
        exit(0)
    } else {
        fputs("SohSetup headless UI check: FAIL\n", stderr)
        exit(1)
    }

default:
    MainActor.assumeIsolated {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        let controller = SetupWizardController(target: target)
        app.delegate = controller
        app.run()
    }
}
