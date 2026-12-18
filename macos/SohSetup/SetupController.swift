import AppKit
import Foundation

// Localized strings and AppKit UI controller for the Soh Easy Setup Wizard.
// Zero network calls, zero telemetry, zero screen-capture/Accessibility APIs,
// and zero logging or persistence of any text typed into the live test field.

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
        isJapanese ? "あと 1 ステップで Soh が使えるようになります" : "One quick step to enable Soh on macOS"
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
        isJapanese ? "Soh は有効になっています" : "Soh is enabled on this Mac"
    }

    static var stepEnabledNotSelectedBody: String {
        isJapanese
            ? "下の「はい、今すぐ Soh に切り替える」を押すと、すぐに入力を開始できます。"
            : "Click \"Switch to Soh Now\" below to make Soh your active input source immediately."
    }

    static var stepReadyTitle: String {
        isJapanese ? "✓ 設定完了！Soh で日本語を入力できます" : "✓ All set! Soh is active and ready to type"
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

    static var openSettingsButton: String { isJapanese ? "はい、キーボード設定を開く" : "Open Keyboard Settings" }
    static var switchNowButton: String { isJapanese ? "はい、今すぐ Soh に切り替える" : "Switch to Soh Now" }
    static var doneButton: String { isJapanese ? "完了（使い始める）" : "Done — Start Typing" }
    static var closeButton: String { isJapanese ? "あとで設定する" : "Later" }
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
            parentRegistered: true, japaneseRegistered: true, romanRegistered: true,
            japaneseEnabled: false, romanEnabled: false, japaneseSelected: false)
        applySnapshot(snap)
        let readySnap = InputSourceSnapshot(
            parentRegistered: true, japaneseRegistered: true, romanRegistered: true,
            japaneseEnabled: true, romanEnabled: true, japaneseSelected: true)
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
            title: SetupStrings.closeButton, target: self, action: #selector(handleSecondaryButton))
        secondaryButton.translatesAutoresizingMaskIntoConstraints = false
        secondaryButton.bezelStyle = .rounded
        secondaryButton.controlSize = .large

        primaryButton = NSButton(
            title: SetupStrings.openSettingsButton, target: self, action: #selector(handlePrimaryButton))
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
