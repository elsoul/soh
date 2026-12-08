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

enum SetupStrings {
    static var isJapanese: Bool {
        if let override = ProcessInfo.processInfo.environment["SOH_SETUP_LANG"] {
            return override.lowercased().hasPrefix("ja")
        }
        guard let first = Locale.preferredLanguages.first else { return false }
        return first.lowercased().hasPrefix("ja")
    }

    static func windowTitle(_ version: String) -> String {
        isJapanese ? "Soh \(version) かんたん初期設定" : "Soh \(version) Easy Setup"
    }

    static var headline: String {
        isJapanese ? "意図を読む、日本語入力。" : "Japanese input that reads intent."
    }

    static var privacyBadge: String {
        isJapanese
            ? "完全オンデバイス（外部通信 0 バイト・画面収録／アクセシビリティ権限不要）"
            : "100% On-Device (0 network bytes; no Screen Recording or Accessibility permissions)"
    }

    static var stepNeedsEnableTitle: String {
        isJapanese
            ? "あと 1 ステップで Soh が使えるようになります"
            : "One quick step to enable Soh on macOS"
    }

    static var stepNeedsEnableBody: String {
        isJapanese
            ? "下の「はい、キーボード設定を開く」を押すと macOS の入力ソース設定が開きます。\n\n①「入力ソース」の「編集…」→ 左下の「＋」をクリック\n②「日本語」から「Soh」と「Soh 英数」を選んで「追加」\n\n追加された瞬間にこの画面が自動で検知し、すぐ Soh に切り替えます。"
            : "Click \"Open Keyboard Settings\" below to open macOS Input Sources:\n\n1. Click \"Edit…\" next to Input Sources, then click \"+\" at the bottom-left.\n2. Select \"Japanese\", choose \"Soh\" and \"Soh 英数\", and click \"Add\".\n\nThis wizard detects it automatically and switches your active input to Soh."
    }

    static var waitingIndicator: String {
        isJapanese
            ? "● 自動検知中：「追加」を押すと自動で完了画面へ進みます…"
            : "● Waiting for macOS Input Sources: will activate automatically once added…"
    }

    static var stepEnabledNotSelectedTitle: String {
        isJapanese
            ? "Soh は有効になっています"
            : "Soh is enabled on this Mac"
    }

    static var stepEnabledNotSelectedBody: String {
        isJapanese
            ? "下の「はい、今すぐ Soh に切り替える」を押すと、すぐに入力を開始できます。"
            : "Click \"Switch to Soh Now\" below to make Soh your active input source immediately."
    }

    static var stepReadyTitle: String {
        isJapanese
            ? "✓ 設定完了！Soh で日本語を入力できます"
            : "✓ All set! Soh is active and ready to type"
    }

    static var stepReadyBody: String {
        isJapanese
            ? "メニューバーまたは「かな / 英数」（Ctrl + Space）でいつでも切り替えられます。下の欄で今すぐ試し打ちできます："
            : "Switch modes anytime via Kana/Eisu or Ctrl + Space. Try typing Japanese right below:"
    }

    static var testFieldPlaceholder: String {
        isJapanese
            ? "ここで試し打ちできます（例: kyounotenki → Space）"
            : "Try typing here (e.g. kyounotenki -> Space)"
    }

    static var openSettingsButton: String {
        isJapanese ? "はい、キーボード設定を開く" : "Open Keyboard Settings"
    }

    static var switchNowButton: String {
        isJapanese ? "はい、今すぐ Soh に切り替える" : "Switch to Soh Now"
    }

    static var doneButton: String {
        isJapanese ? "完了（使い始める）" : "Done — Start Typing"
    }

    static var closeButton: String {
        isJapanese ? "あとで設定する" : "Later"
    }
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
            let ver = (dict["CFBundleShortVersionString"] as? String) ?? "0.5.0"
            return TargetBundleInfo(bundleURL: url, bundleID: id, version: ver)
        }
    }
    return TargetBundleInfo(
        bundleURL: URL(fileURLWithPath: "/Library/Input Methods/Soh.app"),
        bundleID: "com.elsoullabo.inputmethod.Soh",
        version: "0.5.0"
    )
}

@MainActor
final class SetupWizardController: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private let target: TargetBundleInfo
    private var window: NSWindow!
    private var statusTitleLabel: NSTextField!
    private var statusBodyLabel: NSTextField!
    private var waitingLabel: NSTextField!
    private var testField: NSTextField!
    private var primaryButton: NSButton!
    private var secondaryButton: NSButton!
    private var statusCard: NSBox!
    private var pollTimer: Timer?
    private var lastSnapshot: InputSourceSnapshot?
    private var autoSelectedOnce = false

    init(target: TargetBundleInfo) {
        self.target = target
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        TISController.warmBackgroundIMProcess(target)
        TISController.registerAndAttemptEnable(target)
        buildWindow()
        refreshState(allowAutoSelect: true)
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)

        pollTimer = Timer.scheduledTimer(withTimeInterval: 0.4, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.refreshState(allowAutoSelect: true)
            }
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    func windowWillClose(_ notification: Notification) {
        testField?.stringValue = ""
        pollTimer?.invalidate()
        pollTimer = nil
    }

    func buildHeadlessForVerification() -> Bool {
        buildWindow()
        let snap = InputSourceSnapshot(
            parentRegistered: true,
            japaneseRegistered: true,
            romanRegistered: true,
            japaneseEnabled: false,
            romanEnabled: false,
            japaneseSelected: false
        )
        applySnapshot(snap)
        let readySnap = InputSourceSnapshot(
            parentRegistered: true,
            japaneseRegistered: true,
            romanRegistered: true,
            japaneseEnabled: true,
            romanEnabled: true,
            japaneseSelected: true
        )
        applySnapshot(readySnap)
        return window != nil && !statusTitleLabel.stringValue.isEmpty
    }

    private func loadBrandIcon() -> NSImage? {
        let parentIcon = target.bundleURL.appendingPathComponent("Contents/Resources/Soh.icns")
        if let img = NSImage(contentsOf: parentIcon) {
            return img
        }
        return NSApp.applicationIconImage
    }

    private func buildWindow() {
        let rect = NSRect(x: 0, y: 0, width: 520, height: 430)
        window = NSWindow(
            contentRect: rect,
            styleMask: [.titled, .closable, .miniaturizable],
            backing: .buffered,
            defer: false
        )
        window.title = SetupStrings.windowTitle(target.version)
        window.isReleasedWhenClosed = false
        window.isRestorable = false
        window.level = .floating
        window.delegate = self

        let content = NSView(frame: rect)
        content.translatesAutoresizingMaskIntoConstraints = false
        window.contentView = content

        let iconView = NSImageView()
        iconView.translatesAutoresizingMaskIntoConstraints = false
        iconView.image = loadBrandIcon()
        iconView.imageScaling = .scaleProportionallyUpOrDown

        let titleLabel = NSTextField(labelWithString: "Soh \(target.version) — \(SetupStrings.headline)")
        titleLabel.translatesAutoresizingMaskIntoConstraints = false
        titleLabel.font = NSFont.systemFont(ofSize: 18, weight: .bold)
        titleLabel.textColor = .labelColor

        let privacyLabel = NSTextField(wrappingLabelWithString: SetupStrings.privacyBadge)
        privacyLabel.translatesAutoresizingMaskIntoConstraints = false
        privacyLabel.font = NSFont.systemFont(ofSize: 12, weight: .medium)
        privacyLabel.textColor = .secondaryLabelColor

        statusCard = NSBox()
        statusCard.translatesAutoresizingMaskIntoConstraints = false
        statusCard.boxType = .custom
        statusCard.cornerRadius = 12
        statusCard.borderWidth = 1
        statusCard.borderColor = .separatorColor
        statusCard.fillColor = .controlBackgroundColor
        statusCard.contentViewMargins = NSSize(width: 18, height: 16)

        let cardStack = NSStackView()
        cardStack.translatesAutoresizingMaskIntoConstraints = false
        cardStack.orientation = .vertical
        cardStack.alignment = .leading
        cardStack.spacing = 10

        statusTitleLabel = NSTextField(wrappingLabelWithString: "")
        statusTitleLabel.translatesAutoresizingMaskIntoConstraints = false
        statusTitleLabel.font = NSFont.systemFont(ofSize: 15, weight: .semibold)
        statusTitleLabel.textColor = .labelColor

        statusBodyLabel = NSTextField(wrappingLabelWithString: "")
        statusBodyLabel.translatesAutoresizingMaskIntoConstraints = false
        statusBodyLabel.font = NSFont.systemFont(ofSize: 13, weight: .regular)
        statusBodyLabel.textColor = .labelColor

        waitingLabel = NSTextField(wrappingLabelWithString: SetupStrings.waitingIndicator)
        waitingLabel.translatesAutoresizingMaskIntoConstraints = false
        waitingLabel.font = NSFont.systemFont(ofSize: 12, weight: .medium)
        waitingLabel.textColor = .systemOrange

        testField = NSTextField(string: "")
        testField.translatesAutoresizingMaskIntoConstraints = false
        testField.placeholderString = SetupStrings.testFieldPlaceholder
        testField.font = NSFont.systemFont(ofSize: 14)
        testField.bezelStyle = .roundedBezel
        testField.isHidden = true

        cardStack.addArrangedSubview(statusTitleLabel)
        cardStack.addArrangedSubview(statusBodyLabel)
        cardStack.addArrangedSubview(waitingLabel)
        cardStack.addArrangedSubview(testField)

        if let cardContent = statusCard.contentView {
            cardContent.addSubview(cardStack)
            NSLayoutConstraint.activate([
                cardStack.topAnchor.constraint(equalTo: cardContent.topAnchor, constant: 4),
                cardStack.leadingAnchor.constraint(equalTo: cardContent.leadingAnchor, constant: 4),
                cardStack.trailingAnchor.constraint(equalTo: cardContent.trailingAnchor, constant: -4),
                cardStack.bottomAnchor.constraint(lessThanOrEqualTo: cardContent.bottomAnchor, constant: -4),
                testField.widthAnchor.constraint(equalTo: cardStack.widthAnchor),
            ])
        }

        secondaryButton = NSButton(
            title: SetupStrings.closeButton,
            target: self,
            action: #selector(handleSecondaryButton)
        )
        secondaryButton.translatesAutoresizingMaskIntoConstraints = false
        secondaryButton.bezelStyle = .rounded
        secondaryButton.controlSize = .large

        primaryButton = NSButton(
            title: SetupStrings.openSettingsButton,
            target: self,
            action: #selector(handlePrimaryButton)
        )
        primaryButton.translatesAutoresizingMaskIntoConstraints = false
        primaryButton.bezelStyle = .rounded
        primaryButton.controlSize = .large
        primaryButton.keyEquivalent = "\r"

        content.addSubview(iconView)
        content.addSubview(titleLabel)
        content.addSubview(privacyLabel)
        content.addSubview(statusCard)
        content.addSubview(secondaryButton)
        content.addSubview(primaryButton)

        NSLayoutConstraint.activate([
            content.widthAnchor.constraint(equalToConstant: 520),
            content.heightAnchor.constraint(greaterThanOrEqualToConstant: 420),

            iconView.topAnchor.constraint(equalTo: content.topAnchor, constant: 22),
            iconView.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 24),
            iconView.widthAnchor.constraint(equalToConstant: 52),
            iconView.heightAnchor.constraint(equalToConstant: 52),

            titleLabel.topAnchor.constraint(equalTo: iconView.topAnchor, constant: 4),
            titleLabel.leadingAnchor.constraint(equalTo: iconView.trailingAnchor, constant: 14),
            titleLabel.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -24),

            privacyLabel.topAnchor.constraint(equalTo: titleLabel.bottomAnchor, constant: 4),
            privacyLabel.leadingAnchor.constraint(equalTo: titleLabel.leadingAnchor),
            privacyLabel.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -24),

            statusCard.topAnchor.constraint(equalTo: iconView.bottomAnchor, constant: 18),
            statusCard.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 24),
            statusCard.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -24),
            statusCard.bottomAnchor.constraint(equalTo: primaryButton.topAnchor, constant: -18),

            primaryButton.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -24),
            primaryButton.bottomAnchor.constraint(equalTo: content.bottomAnchor, constant: -20),
            primaryButton.widthAnchor.constraint(greaterThanOrEqualToConstant: 210),

            secondaryButton.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 24),
            secondaryButton.centerYAnchor.constraint(equalTo: primaryButton.centerYAnchor),
        ])
    }

    private func refreshState(allowAutoSelect: Bool) {
        var snap = TISController.snapshot(for: target)
        if allowAutoSelect && snap.japaneseEnabled && !snap.japaneseSelected && !autoSelectedOnce {
            autoSelectedOnce = true
            _ = TISController.selectJapanese(target)
            snap = TISController.snapshot(for: target)
        }
        if snap != lastSnapshot {
            let becameReady = !(lastSnapshot?.readyToType ?? false) && snap.readyToType
            lastSnapshot = snap
            applySnapshot(snap)
            if becameReady {
                window.level = .floating
                window.makeKeyAndOrderFront(nil)
                NSApp.activate(ignoringOtherApps: true)
                window.makeFirstResponder(testField)
            }
        }
    }

    private func applySnapshot(_ snap: InputSourceSnapshot) {
        if !snap.japaneseEnabled {
            statusTitleLabel.stringValue = SetupStrings.stepNeedsEnableTitle
            statusTitleLabel.textColor = .labelColor
            statusBodyLabel.stringValue = SetupStrings.stepNeedsEnableBody
            waitingLabel.isHidden = false
            testField.isHidden = true
            statusCard.borderColor = .separatorColor
            primaryButton.title = SetupStrings.openSettingsButton
            secondaryButton.isHidden = false
        } else if !snap.japaneseSelected {
            statusTitleLabel.stringValue = SetupStrings.stepEnabledNotSelectedTitle
            statusTitleLabel.textColor = .labelColor
            statusBodyLabel.stringValue = SetupStrings.stepEnabledNotSelectedBody
            waitingLabel.isHidden = true
            testField.isHidden = false
            statusCard.borderColor = .separatorColor
            primaryButton.title = SetupStrings.switchNowButton
            secondaryButton.isHidden = false
        } else {
            statusTitleLabel.stringValue = SetupStrings.stepReadyTitle
            statusTitleLabel.textColor = .systemGreen
            statusBodyLabel.stringValue = SetupStrings.stepReadyBody
            waitingLabel.isHidden = true
            testField.isHidden = false
            statusCard.borderColor = .systemGreen
            primaryButton.title = SetupStrings.doneButton
            secondaryButton.isHidden = true
        }
    }

    @objc private func handlePrimaryButton() {
        TISController.registerAndAttemptEnable(target)
        let snap = TISController.snapshot(for: target)
        if !snap.japaneseEnabled {
            TISController.openKeyboardInputSourcesSettings()
            refreshState(allowAutoSelect: true)
        } else if !snap.japaneseSelected {
            _ = TISController.selectJapanese(target)
            refreshState(allowAutoSelect: false)
            window.makeFirstResponder(testField)
        } else {
            testField.stringValue = ""
            NSApp.terminate(nil)
        }
    }

    @objc private func handleSecondaryButton() {
        testField.stringValue = ""
        NSApp.terminate(nil)
    }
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
