import Carbon.HIToolbox
import Cocoa
import InputMethodKit
import OSLog

// Host harness: drives the real SohInputController and the real core with
// synthetic key events and a fake text client, without InputMethodKit's
// server, without a window and without touching the system's input sources.
//
// It checks the host's side of docs/architecture/core-boundary.md (ABI 6):
// the order in which a response is applied, UTF-16 ranges and the underline
// of each segment, when the candidate list is shown, choosing a candidate by
// its number, how keys are handed to the core, input modes, requests that
// re-enter from inside a client call and what is done for them afterwards,
// an input source change from outside, a composition the client ended by
// itself, the start of a reconversion, the engine's fallback when there is
// no dictionary file, and the line the app logs about its engine. Every text
// in here is one of the artificial examples of section 4.4.
//
// The contexts run on the dictionary built into the core. When the script
// that starts this program has a compiled system dictionary, it passes the
// path in SOH_TEST_DICTIONARY, and a few more scenarios run on that one;
// what they expect does not depend on the dictionary's content.
//
// This is not a native input check. A real client, the real candidate panel
// and the system's event delivery are outside it.

// MARK: Fake client

/// A minimal text client with the insert / marked-text behavior of a Cocoa
/// text view: inserting or marking replaces the current marked text, or the
/// selection when there is none.
final class FakeClient: NSObject, IMKTextInput {
    enum Call: Equatable {
        case insert(String)
        case mark(String)
    }

    private static let none = NSRange(location: NSNotFound, length: 0)

    let document = NSMutableString()
    private(set) var marked = FakeClient.none
    /// The selection; its location is the caret when the length is 0.
    private(set) var selection = NSRange(location: 0, length: 0)
    private(set) var calls: [Call] = []
    private(set) var lastMarkedText: NSAttributedString?
    private(set) var lastSelection = FakeClient.none
    private(set) var lastAttributesIndex: Int?
    /// Input sources the input method asked the client to select.
    private(set) var selectedModes: [String] = []
    /// How often the input method read text out of the document.
    private(set) var textReads = 0
    /// How often the input method queried surrounding text via `attributedSubstring(from:)`.
    private(set) var contextReads = 0
    /// Last range passed to `attributedSubstring(from:)`.
    private(set) var lastContextRange: NSRange?
    /// When true, `attributedSubstring(from:)` returns `nil` (simulating a
    /// client that declines surrounding-text queries).
    var returnNilForAttributedSubstring = false
    /// Optional explicit text returned by `attributedSubstring(from:)` instead
    /// of slicing `document`.
    var surroundingOverride: String?

    /// Run once from inside the next `insertText`, `setMarkedText`,
    /// position query, or surrounding-text query, the way a real client can
    /// call back into the input method while it handles a call from it.
    var duringInsert: (() -> Void)?
    var duringMark: (() -> Void)?
    var duringPositionQuery: (() -> Void)?
    var duringContextRead: (() -> Void)?

    var markedString: String {
        marked.location == NSNotFound ? "" : document.substring(with: marked)
    }

    func resetCalls() { calls = [] }
    func resetContextReads() {
        contextReads = 0
        lastContextRange = nil
    }

    /// Puts text into the document as if it had been there, selected.
    func setDocument(_ text: String, selected: NSRange) {
        document.setString(text)
        marked = FakeClient.none
        selection = selected
    }

    /// The client ends its marked text on its own and tells nobody: the text
    /// stays in the document as ordinary text.
    func endMarkedTextWithoutNotice() {
        guard marked.location != NSNotFound else { return }
        selection = NSRange(location: NSMaxRange(marked), length: 0)
        marked = FakeClient.none
    }

    /// Takes the hook out before running it, so that a call that comes back
    /// into this client finds it gone.
    private func runOnce(_ hook: ReferenceWritableKeyPath<FakeClient, (() -> Void)?>) {
        let call = self[keyPath: hook]
        self[keyPath: hook] = nil
        call?()
    }

    private func plain(_ value: Any?) -> String {
        if let attributed = value as? NSAttributedString { return attributed.string }
        return value as? String ?? ""
    }

    private func target() -> NSRange {
        marked.location == NSNotFound ? selection : marked
    }

    func insertText(_ string: Any!, replacementRange: NSRange) {
        let text = plain(string)
        let range = target()
        document.replaceCharacters(in: range, with: text)
        selection = NSRange(location: range.location + (text as NSString).length, length: 0)
        marked = FakeClient.none
        calls.append(.insert(text))
        runOnce(\.duringInsert)
    }

    func setMarkedText(_ string: Any!, selectionRange: NSRange, replacementRange: NSRange) {
        let text = plain(string)
        let range = target()
        document.replaceCharacters(in: range, with: text)
        let length = (text as NSString).length
        if length == 0 {
            marked = FakeClient.none
            selection = NSRange(location: range.location, length: 0)
        } else {
            marked = NSRange(location: range.location, length: length)
            selection = NSRange(location: range.location + selectionRange.location, length: 0)
        }
        lastMarkedText = string as? NSAttributedString
        lastSelection = selectionRange
        calls.append(.mark(text))
        runOnce(\.duringMark)
    }

    func selectedRange() -> NSRange { selection }
    func markedRange() -> NSRange { marked }
    func attributedSubstring(from range: NSRange) -> NSAttributedString! {
        contextReads += 1
        lastContextRange = range
        runOnce(\.duringContextRead)
        if returnNilForAttributedSubstring { return nil }
        if let override = surroundingOverride {
            return NSAttributedString(string: override)
        }
        guard range.location != NSNotFound, range.location >= 0, range.length > 0,
            range.location < document.length
        else { return nil }
        let safeLength = min(range.length, document.length - range.location)
        return NSAttributedString(
            string: document.substring(with: NSRange(location: range.location, length: safeLength)))
    }
    func length() -> Int { document.length }
    func characterIndex(
        for point: NSPoint, tracking mappingMode: IMKLocationToOffsetMappingMode,
        inMarkedRange: UnsafeMutablePointer<ObjCBool>!
    ) -> Int { NSNotFound }
    func attributes(
        forCharacterIndex index: Int, lineHeightRectangle lineRect: UnsafeMutablePointer<NSRect>!
    ) -> [AnyHashable: Any]! {
        lastAttributesIndex = index
        lineRect?.pointee = NSRect(x: 100, y: 200, width: 1, height: 18)
        runOnce(\.duringPositionQuery)
        return [:]
    }
    func validAttributesForMarkedText() -> [Any]! { [] }
    func overrideKeyboard(withKeyboardNamed keyboardUniqueName: String!) {}
    /// The "system" follows: the source the input method asks for becomes
    /// the selected one.
    func selectMode(_ modeIdentifier: String!) {
        let identifier = modeIdentifier ?? ""
        selectedModes.append(identifier)
        SystemDouble.selection = .soh(
            inputMode: SystemInputMode.coreMode(forIdentifier: identifier))
    }
    func supportsUnicode() -> Bool { true }
    func bundleIdentifier() -> String! { "test.fake-client" }
    func windowLevel() -> CGWindowLevel { 0 }
    func supportsProperty(_ property: TSMDocumentPropertyTag) -> Bool { false }
    func uniqueClientIdentifierString() -> String! { "fake" }
    func string(from range: NSRange, actualRange: NSRangePointer!) -> String! {
        textReads += 1
        actualRange?.pointee = range
        return document.substring(with: range)
    }
    func firstRect(forCharacterRange range: NSRange, actualRange: NSRangePointer!) -> NSRect {
        NSRect(x: 100, y: 200, width: 1, height: 18)
    }
}

/// The real controller, with `client()` supplied by the harness. In the
/// running input method InputMethodKit provides it; here there is no server,
/// so it stays `nil` unless a scenario sets it.
final class HarnessController: SohInputController {
    var ownClient: FakeClient?

    override func client() -> (any IMKTextInput & NSObjectProtocol)! { ownClient }
}

// MARK: Synthetic events

/// A key-down event with the character fields a real one carries.
/// `ignoringModifiers` is what the key gives with Control, Option and Command
/// taken away and Shift kept; it defaults to `characters`.
func keyDown(
    _ characters: String, ignoringModifiers: String? = nil, keyCode: Int,
    flags: NSEvent.ModifierFlags = []
) -> NSEvent {
    NSEvent.keyEvent(
        with: .keyDown, location: .zero, modifierFlags: flags, timestamp: 0, windowNumber: 0,
        context: nil, characters: characters,
        charactersIgnoringModifiers: ignoringModifiers ?? characters, isARepeat: false,
        keyCode: UInt16(keyCode))!
}

@MainActor
enum Key {
    static let space = keyDown(" ", keyCode: kVK_Space)
    static let shiftSpace = keyDown(" ", keyCode: kVK_Space, flags: .shift)
    static let enter = keyDown("\r", keyCode: kVK_Return)
    static let escape = keyDown("\u{1B}", keyCode: kVK_Escape)
    static let backspace = keyDown("\u{7F}", keyCode: kVK_Delete)
    static let down = keyDown("\u{F701}", keyCode: kVK_DownArrow)
    static let up = keyDown("\u{F700}", keyCode: kVK_UpArrow)
    static let left = keyDown("\u{F702}", keyCode: kVK_LeftArrow)
    static let right = keyDown("\u{F703}", keyCode: kVK_RightArrow)
    static let shiftLeft = keyDown("\u{F702}", keyCode: kVK_LeftArrow, flags: .shift)
    static let shiftRight = keyDown("\u{F703}", keyCode: kVK_RightArrow, flags: .shift)
    static let home = keyDown("\u{F729}", keyCode: kVK_Home, flags: .function)
    static let end = keyDown("\u{F72B}", keyCode: kVK_End, flags: .function)
    static let f5 = keyDown("\u{F708}", keyCode: kVK_F5, flags: .function)
    static let commandV = keyDown("v", keyCode: kVK_ANSI_V, flags: .command)
    static let command1 = keyDown("1", keyCode: kVK_ANSI_1, flags: .command)
    static let keypad2 = keyDown("2", keyCode: kVK_ANSI_Keypad2, flags: .numericPad)
    static let optionLeft = keyDown("\u{F702}", keyCode: kVK_LeftArrow, flags: .option)
    /// The 英数 and かな keys of a JIS keyboard.
    static let eisu = keyDown("\u{10}", keyCode: kVK_JIS_Eisu)
    static let kana = keyDown("\u{10}", keyCode: kVK_JIS_Kana)

    // Control with a character key, with the fields macOS 27.2 reports:
    // `characters` is the control character where there is one and loses
    // Shift; `charactersIgnoringModifiers` keeps the letter and Shift.
    static func control(_ letter: Character, shift: Bool = false) -> NSEvent {
        let code = letter.asciiValue.map { String(UnicodeScalar($0 & 0x1F)) } ?? String(letter)
        let ignoring = shift ? String(letter).uppercased() : String(letter)
        return keyDown(
            code, ignoringModifiers: ignoring, keyCode: kVK_ANSI_A,
            flags: shift ? [.control, .shift] : .control)
    }
    /// Control+; on either keyboard.
    static let controlSemicolon = keyDown(
        ";", ignoringModifiers: ";", keyCode: kVK_ANSI_Semicolon, flags: .control)
    /// Control+Shift+; on a US keyboard, where Shift+; is the colon.
    static let controlColonUS = keyDown(
        ";", ignoringModifiers: ":", keyCode: kVK_ANSI_Semicolon, flags: [.control, .shift])
    /// Control+: on a JIS keyboard, where the colon has a key of its own.
    static let controlColonJIS = keyDown(
        ":", ignoringModifiers: ":", keyCode: kVK_ANSI_Quote, flags: .control)
    static let controlShiftR = control("r", shift: true)

    /// A printable key. Only the character matters to the translation; the
    /// key code just has to be none of the named keys.
    static func character(_ character: Character) -> NSEvent {
        keyDown(String(character), keyCode: kVK_ANSI_A)
    }

    /// A key that types the whole string at once.
    static func typing(_ text: String) -> NSEvent {
        keyDown(text, keyCode: kVK_ANSI_A)
    }
}

// MARK: Checks

@MainActor
enum Tally {
    static var failures = 0
    static var checks = 0
}

@MainActor
func expect<T: Equatable>(_ actual: T, _ expected: T, _ what: String, line: Int = #line) {
    Tally.checks += 1
    if actual != expected {
        Tally.failures += 1
        print("FAIL line \(line): \(what): got \(actual), expected \(expected)")
    }
}

/// One underlined run of marked text: where it is, how it is underlined and
/// which clause it is.
struct Run: Equatable, CustomStringConvertible {
    let location: Int
    let length: Int
    /// Raw value of the `NSUnderlineStyle` on the run.
    let style: Int
    let clause: Int

    var thick: Bool { style == NSUnderlineStyle.thick.rawValue }

    /// What a scenario expects: a thin underline unless `thick` is given.
    init(_ location: Int, _ length: Int, thick: Bool = false, clause: Int) {
        self.init(
            location, length,
            style: (thick ? NSUnderlineStyle.thick : NSUnderlineStyle.single).rawValue,
            clause: clause)
    }

    /// What the marked text carries.
    init(_ location: Int, _ length: Int, style: Int, clause: Int) {
        self.location = location
        self.length = length
        self.style = style
        self.clause = clause
    }

    var description: String {
        let name: String
        switch style {
        case NSUnderlineStyle.single.rawValue: name = "thin"
        case NSUnderlineStyle.thick.rawValue: name = "thick"
        default: name = "style \(style)"
        }
        return "(\(location),\(length) \(name) #\(clause))"
    }
}

/// One controller with its own core session and its own fake client.
@MainActor
struct Context {
    let controller: HarnessController
    let client = FakeClient()

    /// A context on the engine the app would use, or on the one given.
    init(engine: CoreEngine? = nil) {
        let usual = SohInputController.engine
        if let engine { SohInputController.engine = engine }
        defer { SohInputController.engine = usual }
        // Created the way IMKServer does it, minus the server, so that the
        // superclass has its private state.
        controller = HarnessController(server: nil, delegate: nil, client: nil)
    }

    @discardableResult
    func press(_ event: NSEvent) -> Bool {
        controller.handle(event, client: client)
    }

    func type(_ text: String) {
        for character in text {
            expect(press(Key.character(character)), true, "'\(character)' is handled")
        }
    }

    /// The underline of the marked text that was sent last.
    var runs: [Run] {
        guard let text = client.lastMarkedText else { return [] }
        var runs: [Run] = []
        text.enumerateAttributes(in: NSRange(location: 0, length: text.length)) {
            attributes, range, _ in
            let style = attributes[.underlineStyle] as? Int ?? 0
            let clause = attributes[.markedClauseSegment] as? Int ?? -1
            runs.append(Run(range.location, range.length, style: style, clause: clause))
        }
        return runs
    }

    /// True when the underlines are what any conversion must look like,
    /// whatever the dictionary made of the reading: runs side by side from
    /// the start to the end of the marked text, every one thin or thick,
    /// exactly one thick, clauses numbered from 0.
    var underlinesFormSegments: Bool {
        let runs = self.runs
        guard let length = client.lastMarkedText?.length, !runs.isEmpty else { return false }
        var next = 0
        for (index, run) in runs.enumerated() {
            let known =
                run.style == NSUnderlineStyle.single.rawValue
                || run.style == NSUnderlineStyle.thick.rawValue
            guard run.location == next, run.length > 0, run.clause == index, known else {
                return false
            }
            next += run.length
        }
        return next == length && runs.filter(\.thick).count == 1
    }

    /// The input mode of the session, seen from outside: in the alphanumeric
    /// mode a letter is left to the client.
    /// Only asked between compositions: the probe types a letter and takes
    /// it back.
    var isDirect: Bool {
        let handled = press(Key.character("a"))
        if handled { press(Key.escape) }
        return !handled
    }

    /// Selects the system's input mode and tells the context, as the system
    /// does for a change in the input menu.
    func systemSelects(_ mode: UInt32, as identifier: String) {
        SystemDouble.select(mode)
        controller.setValue(
            identifier, forTag: Int(kTextServiceInputModePropertyTag), client: client)
    }
}

/// Renders a view into a fresh, fully transparent bitmap without a window
/// and counts the pixels it touched.
@MainActor
func drawnPixels(_ view: NSView) -> Int {
    let width = max(1, Int(view.bounds.width)), height = max(1, Int(view.bounds.height))
    guard
        let bitmap = NSBitmapImageRep(
            bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: height, bitsPerSample: 8,
            samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
            bytesPerRow: 0, bitsPerPixel: 0), let data = bitmap.bitmapData
    else { return -1 }
    view.cacheDisplay(in: view.bounds, to: bitmap)
    var touched = 0
    for row in 0..<height {
        for column in 0..<width where data[row * bitmap.bytesPerRow + column * 4 + 3] != 0 {
            touched += 1
        }
    }
    return touched
}

extension NSView {
    /// Pixels of the bitmap `drawnPixels` renders into.
    var pixelCount: Int { max(1, Int(bounds.width)) * max(1, Int(bounds.height)) }
}

/// One off-screen rendering of a view at one pixel per point, kept so that
/// single pixels and regions can be looked at. The views drawn here are
/// flipped, so a point in the view is the same pixel in the bitmap.
@MainActor
struct Rendering {
    private let bitmap: NSBitmapImageRep
    private let width: Int
    private let height: Int

    init?(_ view: NSView) {
        width = max(1, Int(view.bounds.width))
        height = max(1, Int(view.bounds.height))
        guard
            let bitmap = NSBitmapImageRep(
                bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: height, bitsPerSample: 8,
                samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                bytesPerRow: 0, bitsPerPixel: 0)
        else { return nil }
        view.cacheDisplay(in: view.bounds, to: bitmap)
        self.bitmap = bitmap
    }

    /// Red, green, blue, alpha of one pixel; all zero outside the bitmap.
    func pixel(_ point: NSPoint) -> [UInt8] {
        let x = Int(point.x), y = Int(point.y)
        guard let data = bitmap.bitmapData, x >= 0, y >= 0, x < width, y < height else {
            return [0, 0, 0, 0]
        }
        let offset = y * bitmap.bytesPerRow + x * 4
        return [data[offset], data[offset + 1], data[offset + 2], data[offset + 3]]
    }

    func alpha(_ point: NSPoint) -> Int { Int(pixel(point)[3]) }

    /// How many pixels of a region were drawn on at all.
    func touched(in rect: NSRect) -> Int {
        var count = 0
        for y in Int(rect.minY.rounded(.down))..<Int(rect.maxY.rounded(.up)) {
            for x in Int(rect.minX.rounded(.down))..<Int(rect.maxX.rounded(.up))
            where alpha(NSPoint(x: x, y: y)) != 0 {
                count += 1
            }
        }
        return count
    }
}

/// Isolated UserDefaults suite that never touches the user's real preferences.
private let harnessDefaultsSuite = "com.elsoullabo.inputmethod.SohDev.HostHarness.\(ProcessInfo.processInfo.processIdentifier)"
private func makeEphemeralLearnerStore(
    storagePath: String? = nil, debounceSeconds: TimeInterval = 1.5
) -> CoreLearnerStore {
    let suite = "\(harnessDefaultsSuite).\(UUID().uuidString)"
    let defaults = UserDefaults(suiteName: suite) ?? .standard
    defaults.removePersistentDomain(forName: suite)
    return CoreLearnerStore(
        storagePath: storagePath, userDefaults: defaults, debounceSeconds: debounceSeconds)
}

@MainActor
func scenario(_ name: String, engine: CoreEngine? = nil, _ body: (Context) -> Void) {
    let before = Tally.failures
    // Every scenario starts with the system in Soh's hiragana mode, default
    // ABI 6 features, an isolated in-memory learner (never touching user disk
    // or UserDefaults.standard), no background LM unless injected, and Secure
    // Event Input disabled (never reading live Mac state).
    SystemDouble.select(SOH_INPUT_MODE_HIRAGANA)
    SohInputController.defaultFeatures =
        SOH_FEATURE_WORK_CONTEXT | SOH_FEATURE_SESSION_ADAPTATION | SOH_FEATURE_LM_RERANK
        | SOH_FEATURE_PERSONAL_LEARNING
    SohInputController.isSecureEventInputEnabled = { false }
    SohInputController.defaultLmProvider = { nil }
    SohInputController.defaultLearnerStoreProvider = { makeEphemeralLearnerStore() }
    defer {
        SohInputController.defaultFeatures =
            SOH_FEATURE_WORK_CONTEXT | SOH_FEATURE_SESSION_ADAPTATION | SOH_FEATURE_LM_RERANK
            | SOH_FEATURE_PERSONAL_LEARNING
        SohInputController.isSecureEventInputEnabled = { false }
        SohInputController.defaultLmProvider = { nil }
        SohInputController.defaultLearnerStoreProvider = { makeEphemeralLearnerStore() }
    }
    body(Context(engine: engine))
    print("\(Tally.failures == before ? "ok  " : "FAIL") \(name)")
}

/// The time the harness started, used to read back this process's own log
/// lines cleanly without picking up unrelated timestamps.
private let harnessLogStart = Date().addingTimeInterval(-1)

/// All raw log messages emitted by this process to the host subsystem since `start`.
func allHostLogMessages(since start: Date) -> [String]? {
    guard let store = try? OSLogStore(scope: .currentProcessIdentifier),
        let entries = try? store.getEntries(at: store.position(date: start))
    else { return nil }
    return entries.compactMap { $0 as? OSLogEntryLog }
        .filter { $0.subsystem == "com.elsoullabo.inputmethod.SohDev" }
        .map(\.composedMessage)
}

/// Lines with `prefix` that this process wrote to the host log since `start`,
/// each parsed into its `key=value` fields. The harness reads back its own
/// log entries; it cannot see those of any other process.
func hostLogLines(prefix: String, since start: Date = harnessLogStart) -> [[String: String]]? {
    guard let store = try? OSLogStore(scope: .currentProcessIdentifier),
        let entries = try? store.getEntries(at: store.position(date: start))
    else { return nil }
    return entries.compactMap { $0 as? OSLogEntryLog }
        .filter {
            $0.subsystem == "com.elsoullabo.inputmethod.SohDev"
                && $0.composedMessage.hasPrefix(prefix)
        }
        .map { entry in
            var fields: [String: String] = [:]
            for word in entry.composedMessage.split(separator: " ") {
                let pair = word.split(separator: "=", maxSplits: 1)
                if pair.count == 2 { fields[String(pair[0])] = String(pair[1]) }
            }
            return fields
        }
}

/// The `engine` lines this process wrote to the log since `start`, each as
/// its `key=value` fields.
func engineLogLines(since start: Date) -> [[String: String]]? {
    hostLogLines(prefix: "engine ", since: start)
}

/// Converts `reading`, steps to the second page of the focused segment's
/// list and chooses its first row by number. Returns false, having checked
/// nothing, when that list fits on one page.
@MainActor
func chooseOnSecondPage(_ c: Context, reading: String) -> Bool {
    c.type(reading)
    c.press(Key.space)
    c.press(Key.space)
    let total = CandidatePanel.shown?.total ?? 0
    let pageSize = Int(CandidateListModel.pageSize)
    guard total > pageSize else {
        c.press(Key.escape)
        c.press(Key.escape)
        return false
    }
    let firstPage = CandidatePanel.shown?.rows ?? []
    expect(firstPage.count, pageSize, "a full first page")
    // Step to the first candidate of the second page.
    for _ in 1..<pageSize { c.press(Key.space) }
    expect(CandidatePanel.shown?.selectedIndex, pageSize, "selection on the second page")
    expect(CandidatePanel.shown?.firstIndex, pageSize, "which is the page shown")
    let secondPage = CandidatePanel.shown?.rows ?? []
    expect(secondPage.count, min(pageSize, total - pageSize), "rows of the second page")
    expect(secondPage.first, c.client.markedString, "its first row is the marked text")
    expect(firstPage.contains(secondPage.first ?? ""), false, "not a row of the first page")
    // One segment, so choosing commits it.
    expect(c.runs.count, 1, "the reading is one segment")
    c.client.resetCalls()
    expect(c.press(Key.character("1")), true, "1 is handled")
    expect(c.client.calls, [.insert(secondPage.first ?? "")], "row 1 of the second page")
    expect(CandidatePanel.shown == nil, true, "panel hidden")
    return true
}

/// What `KeyTranslation` makes of an event, in a form that can be compared.
func translated(_ event: NSEvent) -> [[UInt32]] {
    KeyTranslation.keyEvents(from: event).map { [$0.kind, $0.codepoint, $0.modifiers] }
}

private let hiraganaSource = "com.elsoullabo.inputmethod.SohDev.Japanese"
private let romanSource = "com.elsoullabo.inputmethod.SohDev.Roman"

// MARK: Scenarios

@MainActor
func runBasics() {
    scenario("idle keys that start nothing go to the client untouched") { c in
        expect(c.press(Key.enter), false, "Enter in IDLE is not handled")
        expect(c.press(Key.space), false, "Space in IDLE is not handled")
        expect(c.press(Key.backspace), false, "Backspace in IDLE is not handled")
        expect(c.press(Key.home), false, "Home in IDLE is not handled")
        expect(c.press(Key.character("@")), false, "a symbol outside the table is not handled")
        expect(c.press(Key.control("h")), false, "Control-H in IDLE is not handled")
        expect(c.client.calls, [], "client was not called")
    }

    scenario("composing shows marked text with the caret, Enter commits it") { c in
        c.type("ka")
        expect(c.client.markedString, "か", "marked text")
        expect(c.client.lastSelection, NSRange(location: 1, length: 0), "caret at end")
        expect(c.runs, [Run(0, 1, clause: 0)], "one thin underline while composing")
        expect(CandidatePanel.shown == nil, true, "no candidates while composing")
        c.client.resetCalls()
        expect(c.press(Key.enter), true, "Enter is handled")
        expect(c.client.calls, [.insert("か")], "exactly one insert, no extra marked text")
        expect(c.client.document as String, "か", "document")
        expect(c.client.markedString, "", "no marked text left")

        // A digit starts a composition under ABI 3.
        expect(c.press(Key.character("3")), true, "a digit in IDLE is handled")
        c.type("nin")
        expect(c.client.markedString, "3にn", "digits stay half-width in the preedit")
        c.press(Key.escape)
    }

    scenario("composing: the caret follows caret_utf16") { c in
        c.type("kanji")
        expect(c.client.lastSelection, NSRange(location: 3, length: 0), "caret at the end")
        expect(c.press(Key.left), true, "Left is handled")
        expect(c.client.markedString, "かんじ", "text unchanged")
        expect(c.client.lastSelection, NSRange(location: 2, length: 0), "caret moved left")
        expect(c.runs, [Run(0, 3, clause: 0)], "still one thin underline")
        expect(c.press(Key.home), true, "Home is handled")
        expect(c.client.lastSelection, NSRange(location: 0, length: 0), "caret at the start")
        expect(c.press(Key.end), true, "End is handled")
        expect(c.client.lastSelection, NSRange(location: 3, length: 0), "caret at the end again")
        c.press(Key.left)
        c.type("a")
        expect(c.client.markedString, "かんあじ", "the character goes in at the caret")
        expect(c.client.lastSelection, NSRange(location: 3, length: 0), "caret after it")
        c.press(Key.enter)
        expect(c.client.document as String, "かんあじ", "document")
    }

    scenario("Escape and Backspace clear marked text without committing") { c in
        c.type("ka")
        expect(c.press(Key.escape), true, "Escape is handled")
        expect(c.client.document as String, "", "nothing committed after Escape")
        expect(c.client.markedString, "", "marked text cleared")
        c.type("k")
        expect(c.press(Key.backspace), true, "Backspace is handled")
        expect(c.client.document as String, "", "nothing left after Backspace")
        expect(c.client.markedString, "", "marked text cleared")
        c.client.resetCalls()
        expect(c.press(Key.backspace), false, "Backspace in IDLE is not handled")
        expect(c.client.calls, [], "no empty marked text sent while idle")
    }

    scenario("modified key: idle passes it on, a composition is committed first") { c in
        expect(c.press(Key.commandV), false, "Command-V in IDLE is not handled")
        expect(c.client.calls, [], "nothing to apply in IDLE")

        c.type("kanji")
        c.client.resetCalls()
        expect(c.press(Key.commandV), false, "Command-V while composing is not handled")
        expect(c.client.calls, [.insert("かんじ")], "displayed text is committed first")
        expect(c.client.markedString, "", "no marked text left for the client to drop")

        c.type("kanji")
        c.press(Key.space)
        c.client.resetCalls()
        expect(c.press(Key.commandV), false, "Command-V while converting is not handled")
        expect(c.client.calls, [.insert("漢字")], "selected candidate is committed first")
        expect(CandidatePanel.shown == nil, true, "panel hidden")

        c.type("ka")
        c.client.resetCalls()
        expect(c.press(Key.optionLeft), false, "Option-Left while composing is not handled")
        expect(c.client.calls, [.insert("か")], "committed first")

        // Control with a letter the core has no meaning for.
        c.type("ka")
        c.client.resetCalls()
        expect(c.press(Key.control("x")), false, "Control-X while composing is not handled")
        expect(c.client.calls, [.insert("か")], "committed first")

        c.client.resetCalls()
        c.controller.commitComposition(c.client)
        expect(c.client.calls, [], "a later commit request adds nothing")
        expect(c.client.document as String, "かんじ漢字かか", "document")
    }

    scenario("conversion: the list opens on the second Space and follows the core") { c in
        c.type("kanji")
        expect(c.press(Key.space), true, "Space is handled")
        let first = c.client.markedString
        expect(first, "漢字", "first candidate is shown as marked text")
        expect(c.runs, [Run(0, 2, thick: true, clause: 0)], "one segment, in focus")
        expect(c.client.lastSelection, NSRange(location: 2, length: 0), "caret at the end")
        expect(CandidatePanel.shown == nil, true, "no list right after the conversion starts")

        expect(c.press(Key.space), true, "Space moves on")
        expect(CandidatePanel.shown?.selectedIndex, 1, "the list opens on the next candidate")
        expect(CandidatePanel.shown?.rows.first, first, "row 0 is the first candidate")
        expect(CandidatePanel.anchor, NSRect(x: 100, y: 200, width: 1, height: 18), "anchor")
        expect(c.client.lastAttributesIndex, 0, "anchor asked at the focus start")
        let rows = CandidatePanel.shown?.rows ?? []
        let total = CandidatePanel.shown?.total ?? 0
        expect(total >= 8, true, "three words and five script forms at least")
        expect(c.client.markedString, rows.count > 1 ? rows[1] : "", "marked text follows")

        expect(c.press(Key.down), true, "Down moves on")
        expect(CandidatePanel.shown?.selectedIndex, 2, "selection 2")
        expect(CandidatePanel.shown?.rows, rows, "order unchanged while selecting")
        expect(c.press(Key.up), true, "Up moves back")
        expect(CandidatePanel.shown?.selectedIndex, 1, "selection 1 again")

        // Once around the whole list, whatever its length: every candidate
        // is the marked text in turn, and the page follows the selection.
        var seen = [c.client.markedString]
        var alwaysOnThePage = true
        for _ in 1..<max(total, 1) {
            c.press(Key.space)
            seen.append(c.client.markedString)
            if let shown = CandidatePanel.shown,
                (shown.firstIndex..<shown.firstIndex + shown.rows.count).contains(
                    shown.selectedIndex)
            {
                continue
            }
            alwaysOnThePage = false
        }
        expect(alwaysOnThePage, true, "the selected candidate is always on the page shown")
        expect(CandidatePanel.shown?.selectedIndex, 0, "after the last comes the first")
        expect(c.client.markedString, first, "which is the marked text again")
        expect(CandidatePanel.shown?.rows, rows, "and the first page is as it was")
        for candidate in ["漢字", "感じ", "幹事", "かんじ", "カンジ", "ｶﾝｼﾞ", "ｋａｎｊｉ", "kanji"] {
            expect(seen.contains(candidate), true, "list has \(candidate)")
        }
        expect(Set(seen).count, total, "every candidate was shown once")

        expect(c.press(Key.shiftSpace), true, "Shift-Space wraps")
        expect(CandidatePanel.shown?.selectedIndex, total - 1, "wrapped to the last")
        let chosen = c.client.markedString
        expect(chosen, CandidatePanel.shown?.rows.last ?? "", "marked text is the last candidate")

        c.client.resetCalls()
        expect(c.press(Key.enter), true, "Enter is handled")
        expect(c.client.calls, [.insert(chosen)], "exactly one insert")
        expect(c.client.document as String, chosen, "document")
        expect(CandidatePanel.shown == nil, true, "panel hidden after commit")
    }

    scenario("Escape in conversion returns to kana, typing commits and continues") { c in
        c.type("kanji")
        c.press(Key.space)
        c.press(Key.space)
        expect(CandidatePanel.shown != nil, true, "list is open")
        expect(c.press(Key.escape), true, "Escape is handled")
        expect(c.client.markedString, "かんじ", "kana marked text is back")
        expect(c.runs, [Run(0, 3, clause: 0)], "thin underline again")
        expect(CandidatePanel.shown == nil, true, "panel hidden")
        expect(c.client.document as String, "かんじ", "nothing committed")

        c.press(Key.space)
        c.client.resetCalls()
        expect(c.press(Key.character("k")), true, "a character in conversion is handled")
        expect(c.client.calls, [.insert("漢字"), .mark("k")], "commit first, then new preedit")
        expect(c.client.document as String, "漢字k", "document")
        expect(c.client.markedString, "k", "new marked text")
        expect(CandidatePanel.shown == nil, true, "panel hidden")
    }

    scenario("surrogate pairs: ranges are UTF-16 code units") { c in
        c.type("yoshinoya")
        c.press(Key.space)
        expect(c.client.markedString, "𠮷野家", "first candidate")
        expect(c.client.lastMarkedText?.length, 4, "three scalars, four UTF-16 units")
        expect(c.runs, [Run(0, 4, thick: true, clause: 0)], "focus covers 4 units")
        expect(c.client.lastSelection, NSRange(location: 4, length: 0), "caret after 4 units")
        c.press(Key.enter)
        expect(c.client.document as String, "𠮷野家", "document")

        c.type("sushi")
        c.press(Key.space)
        c.press(Key.space)
        expect(CandidatePanel.shown?.rows.contains("🍣"), true, "list has the emoji")
        while c.client.markedString != "🍣", (CandidatePanel.shown?.selectedIndex ?? 0) + 1
            < (CandidatePanel.shown?.total ?? 0)
        {
            c.press(Key.space)
        }
        expect(c.client.markedString, "🍣", "emoji selected")
        expect(c.client.lastMarkedText?.length, 2, "one scalar, two UTF-16 units")
        expect(c.runs, [Run(0, 2, thick: true, clause: 0)], "focus covers 2 units")
        c.press(Key.enter)
        expect(c.client.document as String, "𠮷野家🍣", "document")
    }
}

@MainActor
func runSegments() {
    scenario("segments: one underline each, the focused one thick") { c in
        c.type("kousuruhitsuyougaaru")
        expect(c.press(Key.space), true, "Space is handled")
        expect(c.client.markedString, "こうする必要がある", "converted text")
        expect(
            c.runs,
            [
                Run(0, 2, thick: true, clause: 0), Run(2, 2, clause: 1), Run(4, 3, clause: 2),
                Run(7, 2, clause: 3),
            ], "four segments, the first in focus")
        expect(c.client.lastSelection, NSRange(location: 9, length: 0), "caret at the end")
        expect(CandidatePanel.shown == nil, true, "no list yet")

        expect(c.press(Key.right), true, "Right is handled")
        expect(
            c.runs,
            [
                Run(0, 2, clause: 0), Run(2, 2, thick: true, clause: 1), Run(4, 3, clause: 2),
                Run(7, 2, clause: 3),
            ], "focus on the second segment")
        expect(CandidatePanel.shown == nil, true, "moving the focus opens no list")

        expect(c.press(Key.space), true, "Space steps through the focused segment")
        expect(CandidatePanel.shown != nil, true, "the list of the focused segment opens")
        expect(c.client.lastAttributesIndex, 2, "anchored at the start of the focused segment")
        expect(CandidatePanel.shown?.rows.first, "する", "its first candidate")
        expect(CandidatePanel.shown?.rows.contains("刷る"), true, "list has 刷る")
        expect(CandidatePanel.shown?.rows.contains("スル"), true, "list has スル")
        expect(c.client.markedString.hasPrefix("こう"), true, "the first segment is untouched")
        expect(c.client.markedString.hasSuffix("必要がある"), true, "the later ones too")

        expect(c.press(Key.left), true, "Left is handled")
        expect(CandidatePanel.shown == nil, true, "moving the focus hides the list")
        expect(c.runs.first, Run(0, 2, thick: true, clause: 0), "focus back on the first")
        expect(c.press(Key.end), true, "End is handled")
        expect(c.runs.last?.thick, true, "focus on the last segment")
        expect(c.runs.filter(\.thick).count, 1, "exactly one segment is in focus")
        expect(c.press(Key.home), true, "Home is handled")
        expect(c.runs.first?.thick, true, "focus on the first segment")

        c.client.resetCalls()
        let displayed = c.client.markedString
        expect(c.press(Key.enter), true, "Enter is handled")
        expect(c.client.calls, [.insert(displayed)], "every segment is committed, once")
    }

    scenario("segments: resizing redraws the underlines") { c in
        c.type("kyouhaishaniiku")
        c.press(Key.space)
        expect(c.client.markedString, "今日は医者に行く", "converted text")
        expect(
            c.runs, [Run(0, 3, thick: true, clause: 0), Run(3, 3, clause: 1), Run(6, 2, clause: 2)],
            "three segments")
        expect(c.press(Key.shiftLeft), true, "Shift-Left is handled")
        expect(c.client.markedString, "今日歯医者に行く", "the first segment is one unit shorter")
        expect(
            c.runs, [Run(0, 2, thick: true, clause: 0), Run(2, 4, clause: 1), Run(6, 2, clause: 2)],
            "underlines follow the new segments")
        expect(CandidatePanel.shown == nil, true, "resizing opens no list")
        expect(c.press(Key.shiftRight), true, "Shift-Right is handled")
        expect(c.client.markedString, "今日は医者に行く", "and back")

        // Control+I and Control+O are the same two operations.
        expect(c.press(Key.control("i")), true, "Control-I is handled")
        expect(c.client.markedString, "今日歯医者に行く", "Control-I shrinks")
        expect(c.press(Key.control("o")), true, "Control-O is handled")
        expect(c.client.markedString, "今日は医者に行く", "Control-O grows")
        c.press(Key.enter)
        expect(c.client.document as String, "今日は医者に行く", "document")
    }
}

@MainActor
func runCandidateNumbers() {
    scenario("number key: chooses the row with that number; the last segment commits") { c in
        c.type("kanji")
        c.press(Key.space)
        c.press(Key.space)
        let rows = CandidatePanel.shown?.rows ?? []
        expect(rows.count >= 5, true, "a list is shown")
        c.client.resetCalls()
        expect(c.press(Key.character("3")), true, "3 is handled")
        expect(c.client.calls, [.insert(rows.count > 2 ? rows[2] : "")], "row 3 is committed, once")
        expect(c.client.markedString, "", "no marked text left")
        expect(CandidatePanel.shown == nil, true, "panel hidden")
        c.type("a")
        expect(c.client.markedString, "あ", "the next composition starts empty")
        c.press(Key.enter)

        // The number means the row, wherever the selection is.
        // With session adaptation enabled, the earlier choice of row 3 is now
        // promoted to row 1; compare against the currently displayed rows.
        c.type("kanji")
        c.press(Key.space)
        c.press(Key.space)
        c.press(Key.space)
        let rows2 = CandidatePanel.shown?.rows ?? []
        expect(rows2.first, rows.count > 2 ? rows[2] : "", "earlier explicit choice promoted to row 1")
        expect(CandidatePanel.shown?.selectedIndex, 2, "selection moved to the third row")
        c.client.resetCalls()
        expect(c.press(Key.character("1")), true, "1 is handled")
        expect(c.client.calls, [.insert(rows2.first ?? "")], "row 1 is committed")

        // The numeric keypad counts as well.
        c.type("kanji")
        c.press(Key.space)
        c.press(Key.space)
        let rows3 = CandidatePanel.shown?.rows ?? []
        c.client.resetCalls()
        expect(c.press(Key.keypad2), true, "keypad 2 is handled")
        expect(c.client.calls, [.insert(rows3.count > 1 ? rows3[1] : "")], "row 2 is committed")
    }

    scenario("number key: choosing moves on to the next segment") { c in
        c.type("posuta-wosuru")
        c.press(Key.space)
        expect(c.client.markedString, "ポスターをする", "converted text")
        expect(c.runs, [Run(0, 5, thick: true, clause: 0), Run(5, 2, clause: 1)], "two segments")
        c.press(Key.space)
        expect(CandidatePanel.shown?.rows.first, "ポスターを", "list of the first segment")
        c.client.resetCalls()
        expect(c.press(Key.character("1")), true, "1 is handled")
        expect(c.client.calls.contains { if case .insert = $0 { true } else { false } }, false,
            "nothing is committed yet")
        expect(c.client.markedString, "ポスターをする", "row 1 of the first segment is selected")
        expect(c.runs, [Run(0, 5, clause: 0), Run(5, 2, thick: true, clause: 1)],
            "the focus moved to the next segment")

        // Whether the list of the next segment is up is the core's call;
        // step through it once if it is not.
        if CandidatePanel.shown == nil { c.press(Key.space) }
        expect(CandidatePanel.shown?.rows.first, "する", "list of the second segment")
        expect(CandidatePanel.shown?.rows.contains("刷る"), true, "which has 刷る")
        expect(c.client.lastAttributesIndex, 5, "anchored at the second segment")
        c.client.resetCalls()
        expect(c.press(Key.character("1")), true, "1 is handled")
        expect(c.client.calls.last, .insert("ポスターをする"), "the last segment commits it all")
        expect(c.client.document as String, "ポスターをする", "document, once")
        expect(c.client.markedString, "", "no marked text left")
        expect(CandidatePanel.shown == nil, true, "panel hidden")
    }

    scenario("number key: without a list or a row the key goes to the core") { c in
        c.type("ka")
        expect(c.press(Key.character("1")), true, "a digit while composing is handled by the core")
        expect(c.client.markedString, "か1", "it joins the composition")
        c.press(Key.escape)

        // Converting, but the list is not on screen: the digit is typed.
        c.type("kanji")
        c.press(Key.space)
        expect(CandidatePanel.shown == nil, true, "no list after the first Space")
        c.client.resetCalls()
        expect(c.press(Key.character("2")), true, "2 is handled by the core")
        expect(
            c.client.calls, [.insert("漢字"), .mark("2")],
            "the conversion is committed and 2 starts a composition")
        c.press(Key.escape)

        // The list is up, but has no row with that number. A reading no
        // word has gives a short list: its script forms only.
        c.type("henyo")
        c.press(Key.space)
        c.press(Key.space)
        let rows = CandidatePanel.shown?.rows ?? []
        expect(rows.count < 9, true, "fewer than nine candidates")
        let selected = c.client.markedString
        c.client.resetCalls()
        expect(c.press(Key.character("9")), true, "9 is handled by the core")
        expect(
            c.client.calls, [.insert(selected), .mark("9")],
            "the selected candidate is committed and 9 starts a composition")
        c.press(Key.escape)

        c.type("kanji")
        c.press(Key.space)
        c.press(Key.space)
        let shown = c.client.markedString
        c.client.resetCalls()
        expect(c.press(Key.command1), false, "Command-1 is not a choice")
        expect(c.client.calls, [.insert(shown)], "it commits what is displayed, like any modified key")
    }

    scenario("number key: a choice the core refuses changes nothing") { c in
        c.type("kanji")
        c.press(Key.space)
        c.press(Key.space)
        let rows = CandidatePanel.shown?.rows ?? []
        let shown = c.client.markedString
        c.client.resetCalls()
        // A list that is not the current one: the core answers STALE.
        expect(
            c.controller.chooseCandidate(
                listID: 987_654, candidateID: 1, number: 1, client: c.client) == .notApplicable,
            true, "an outdated list is refused")
        expect(
            c.controller.chooseCandidate(listID: 0, candidateID: 1, number: 1, client: c.client)
                == .notApplicable, true, "list 0 is refused")
        expect(c.client.calls, [], "nothing is sent to the client")
        expect(c.client.markedString, shown, "the composition is unchanged")
        expect(CandidatePanel.shown?.selectedIndex, 1, "the list is still shown, unchanged")
        expect(c.press(Key.character("3")), true, "choosing still works afterwards")
        expect(c.client.calls, [.insert(rows.count > 2 ? rows[2] : "")], "row 3 is committed")
    }

    scenario("number key: on a later page the number means the row of that page") { c in
        // The built-in dictionary may or may not have a list that long; the
        // system dictionary has (see runSystemDictionary).
        if !chooseOnSecondPage(c, reading: "nihongo") {
            print("     (not run on the built-in dictionary: its lists fit on one page)")
        }
    }

    // Past what the built-in dictionary happens to give, the pages are
    // checked on the functions the controller uses.
    scenario("number key: the number maps to the row of the visible page") { _ in
        func index(_ number: UInt32, _ selected: UInt32, _ count: UInt32) -> UInt32? {
            CandidateListModel.displayIndex(
                forNumber: number, selectedIndex: selected, count: count)
        }
        expect(index(1, 0, 5), 0, "first row of a short list")
        expect(index(5, 0, 5), 4, "last row of a short list")
        expect(index(7, 0, 5), nil, "no seventh row among five")
        expect(index(1, 9, 20), 9, "first row of the second page")
        expect(index(9, 12, 20), 17, "last row of the second page")
        expect(index(2, 19, 20), 19, "second row of the last, partial page")
        expect(index(3, 19, 20), nil, "no third row on the last page")
        expect(index(0, 0, 5), nil, "0 is not a row")
        expect(index(10, 0, 20), nil, "there is no tenth row")
        expect(index(1, 0, 0), nil, "no list")

        func page(_ selected: UInt32, _ count: UInt32) -> [UInt32] {
            Array(CandidateListModel.page(selectedIndex: selected, count: count).indices)
        }
        expect(page(0, 5), [0, 1, 2, 3, 4], "short list is one page")
        expect(page(8, 20), Array(0...8), "first page")
        expect(page(9, 20), Array(9...17), "second page")
        expect(page(19, 20), [18, 19], "last, partial page")
        let corrected = CandidateListModel.page(selectedIndex: 25, count: 20)
        expect(corrected.selectedIndex, 19, "a selection outside the list is brought back")
        expect(corrected.indices.contains(corrected.selectedIndex), true, "highlight is on the page")
        expect(CandidateListModel.page(selectedIndex: 0, count: 0).indices.isEmpty, true, "no list")
    }
}

@MainActor
func runKeys() {
    scenario("key translation: what each key becomes for the core") { _ in
        let control = SOH_MOD_CONTROL, shift = SOH_MOD_SHIFT
        expect(translated(Key.home), [[SOH_KEY_HOME, 0, 0]], "Home")
        expect(translated(Key.end), [[SOH_KEY_END, 0, 0]], "End")
        expect(translated(Key.left), [[SOH_KEY_LEFT, 0, 0]], "Left")
        expect(translated(Key.shiftRight), [[SOH_KEY_RIGHT, 0, shift]], "Shift-Right")
        expect(translated(Key.f5), [[SOH_KEY_OTHER, 0, 0]], "a function key is not a character")
        expect(translated(Key.eisu), [[SOH_KEY_OTHER, 0, 0]], "英数 is not a character")

        // Control: the letter without Control, and the Control bit.
        expect(translated(Key.control("h")), [[SOH_KEY_CHAR, 0x68, control]], "Control-H is h")
        expect(translated(Key.control("j")), [[SOH_KEY_CHAR, 0x6A, control]], "Control-J is j")
        expect(translated(Key.control("k")), [[SOH_KEY_CHAR, 0x6B, control]], "Control-K is k")
        expect(translated(Key.control("l")), [[SOH_KEY_CHAR, 0x6C, control]], "Control-L is l")
        expect(translated(Key.control("m")), [[SOH_KEY_CHAR, 0x6D, control]], "Control-M is m")
        expect(
            translated(Key.controlSemicolon), [[SOH_KEY_CHAR, 0x3B, control]], "Control-; is ;")
        expect(
            translated(Key.controlColonUS), [[SOH_KEY_CHAR, 0x3A, control | shift]],
            "Control-Shift-; on a US keyboard is the colon, with Shift reported")
        expect(
            translated(Key.controlColonJIS), [[SOH_KEY_CHAR, 0x3A, control]],
            "Control-: on a JIS keyboard is the colon")
        expect(
            translated(Key.controlShiftR), [[SOH_KEY_CHAR, 0x52, control | shift]],
            "Control-Shift-R is R")

        // Option and Command: the key's own character.
        expect(
            translated(keyDown("", ignoringModifiers: "e", keyCode: kVK_ANSI_E, flags: .option)),
            [[SOH_KEY_CHAR, 0x65, SOH_MOD_OPTION]], "Option-E, a dead key, is e with Option")
        expect(translated(Key.commandV), [[SOH_KEY_CHAR, 0x76, SOH_MOD_COMMAND]], "Command-V")

        // Caps Lock: the letter as the system types it.
        expect(
            translated(keyDown("H", ignoringModifiers: "h", keyCode: kVK_ANSI_H, flags: .capsLock)),
            [[SOH_KEY_CHAR, 0x48, SOH_MOD_CAPS_LOCK]], "Caps Lock h arrives as H")
        expect(
            translated(keyDown("H", keyCode: kVK_ANSI_H, flags: .shift)),
            [[SOH_KEY_CHAR, 0x48, shift]], "Shift-h is H")

        // A key that types more than one character gives one event each.
        expect(
            translated(Key.typing("ab")), [[SOH_KEY_CHAR, 0x61, 0], [SOH_KEY_CHAR, 0x62, 0]],
            "two characters, two events")
        expect(
            translated(Key.typing("e\u{301}")),
            [[SOH_KEY_CHAR, 0x65, 0], [SOH_KEY_CHAR, 0x301, 0]], "a combining mark is kept")
        expect(translated(Key.typing("")), [[SOH_KEY_OTHER, 0, 0]], "a key that types nothing")

        // The three things the host decides from a key.
        expect(KeyTranslation.inputMode(forKeyCode: UInt16(kVK_JIS_Eisu)), SOH_INPUT_MODE_DIRECT, "英数")
        expect(
            KeyTranslation.inputMode(forKeyCode: UInt16(kVK_JIS_Kana)), SOH_INPUT_MODE_HIRAGANA,
            "かな")
        expect(KeyTranslation.inputMode(forKeyCode: UInt16(kVK_ANSI_A)), nil, "any other key")
        func reconversion(_ event: NSEvent) -> Bool {
            KeyTranslation.isReconversionKey(KeyTranslation.keyEvents(from: event)[0])
        }
        expect(reconversion(Key.controlShiftR), true, "Control-Shift-R starts a reconversion")
        expect(reconversion(Key.control("r")), false, "Control-R does not")
        expect(
            reconversion(
                keyDown(
                    "\u{12}", ignoringModifiers: "R", keyCode: kVK_ANSI_R,
                    flags: [.control, .shift, .option])), false, "nor with Option added")
        func number(_ event: NSEvent) -> UInt32? {
            KeyTranslation.candidateNumber(of: KeyTranslation.keyEvents(from: event)[0])
        }
        expect(number(Key.character("1")), 1, "1 is a candidate number")
        expect(number(Key.keypad2), 2, "so is the keypad's 2")
        expect(number(Key.character("0")), nil, "0 is not")
        expect(number(Key.command1), nil, "Command-1 is not")
        func conversionTrigger(_ event: NSEvent) -> Bool {
            KeyTranslation.isConversionTrigger(KeyTranslation.keyEvents(from: event)[0])
        }
        expect(conversionTrigger(Key.space), true, "Space triggers conversion")
        expect(conversionTrigger(Key.shiftSpace), true, "Shift-Space triggers conversion")
        expect(conversionTrigger(Key.control("j")), true, "Control-J triggers conversion")
        expect(conversionTrigger(Key.control("k")), true, "Control-K triggers conversion")
        expect(conversionTrigger(Key.control("l")), true, "Control-L triggers conversion")
        expect(conversionTrigger(Key.controlSemicolon), true, "Control-; triggers conversion")
        expect(conversionTrigger(Key.controlColonUS), true, "Control-: (US) triggers conversion")
        expect(conversionTrigger(Key.controlColonJIS), true, "Control-: (JIS) triggers conversion")
        expect(conversionTrigger(Key.character("a")), false, "plain letter does not")
        expect(conversionTrigger(Key.enter), false, "Enter does not")
        expect(conversionTrigger(Key.control("h")), false, "Control-H does not")
        expect(conversionTrigger(Key.control("k", shift: true)), false, "Control-Shift-K does not")
        expect(
            conversionTrigger(keyDown(" ", keyCode: kVK_Space, flags: .command)), false,
            "Command-Space does not")
    }

    // The assumption behind the translation, asked of the system itself: an
    // event is built from a key code and modifier flags (never posted), and
    // the system fills in the characters from the keyboard layout in use.
    scenario("key translation: what this system reports for Control with Shift") { _ in
        let layoutSource = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue()
        let layout =
            layoutSource.flatMap { TISGetInputSourceProperty($0, kTISPropertyInputSourceID) }
            .map { Unmanaged<CFString>.fromOpaque($0).takeUnretainedValue() as String } ?? ""
        let ansi = KBGetLayoutType(Int16(LMGetKbdType())) == kKeyboardANSI
        guard ["com.apple.keylayout.ABC", "com.apple.keylayout.US"].contains(layout), ansi else {
            print("     (skipped: needs the ABC or U.S. layout on an ANSI keyboard)")
            return
        }
        func system(_ keyCode: Int, _ flags: CGEventFlags) -> NSEvent? {
            guard
                let event = CGEvent(
                    keyboardEventSource: nil, virtualKey: CGKeyCode(keyCode), keyDown: true)
            else { return nil }
            event.flags = flags
            return NSEvent(cgEvent: event)
        }
        guard let controlH = system(kVK_ANSI_H, .maskControl),
            let controlShiftSemicolon = system(kVK_ANSI_Semicolon, [.maskControl, .maskShift]),
            let capsH = system(kVK_ANSI_H, .maskAlphaShift)
        else {
            expect(false, true, "the system builds key events")
            return
        }
        expect(controlH.characters, "\u{08}", "Control-H: characters is the control character")
        expect(controlH.charactersIgnoringModifiers, "h", "and ignoring modifiers gives h")
        expect(
            controlShiftSemicolon.charactersIgnoringModifiers, ":",
            "Control-Shift-;: ignoring modifiers keeps Shift")
        expect(controlShiftSemicolon.characters, ";", "while characters loses it")
        expect(capsH.characters, "H", "Caps Lock: characters is the capital")
        expect(capsH.charactersIgnoringModifiers, "h", "and ignoring modifiers is not")
        expect(
            translated(controlShiftSemicolon),
            [[SOH_KEY_CHAR, 0x3A, SOH_MOD_CONTROL | SOH_MOD_SHIFT]],
            "so the core gets the colon for Control-Shift-;")
        expect(
            translated(controlH), [[SOH_KEY_CHAR, 0x68, SOH_MOD_CONTROL]],
            "and h for Control-H")
    }

    scenario("Control keys edit the composition instead of reaching the client") { c in
        c.type("kan")
        expect(c.client.markedString, "かn", "preedit")
        expect(c.press(Key.control("h")), true, "Control-H is handled")
        expect(c.client.markedString, "か", "it deleted one unit, like Backspace")
        c.type("nji")
        expect(c.press(Key.control("a")), true, "Control-A is handled")
        expect(c.client.lastSelection, NSRange(location: 0, length: 0), "caret at the start")
        expect(c.press(Key.control("e")), true, "Control-E is handled")
        expect(c.client.lastSelection, NSRange(location: 3, length: 0), "caret at the end")
        expect(c.press(Key.control("b")), true, "Control-B is handled")
        expect(c.client.lastSelection, NSRange(location: 2, length: 0), "caret one to the left")
        expect(c.press(Key.control("f")), true, "Control-F is handled")
        expect(c.press(Key.control("d")), true, "Control-D is handled")
        expect(c.client.markedString, "かんじ", "nothing after the caret to delete")
        c.client.resetCalls()
        expect(c.press(Key.control("m")), true, "Control-M is handled")
        expect(c.client.calls, [.insert("かんじ")], "it commits, like Enter")
    }

    scenario("Control+J K L ; : change the script of the composition") { c in
        @MainActor func script(_ event: NSEvent, _ expected: String, _ what: String) {
            c.type("kanji")
            expect(c.press(event), true, "\(what) is handled")
            expect(c.client.markedString, expected, "\(what) shows \(expected)")
            expect(
                c.runs,
                [Run(0, (expected as NSString).length, thick: true, clause: 0)],
                "\(what): one segment, converting")
            c.client.resetCalls()
            c.press(Key.enter)
            expect(c.client.calls, [.insert(expected)], "\(what): Enter commits it")
        }
        script(Key.control("k"), "カンジ", "Control-K")
        script(Key.control("l"), "ｋａｎｊｉ", "Control-L")
        script(Key.controlSemicolon, "ｶﾝｼﾞ", "Control-;")
        script(Key.controlColonUS, "kanji", "Control-Shift-; (US)")
        script(Key.controlColonJIS, "kanji", "Control-: (JIS)")
        script(Key.control("j"), "かんじ", "Control-J")

        // In a conversion they act on the focused segment only.
        c.type("kousuruhitsuyougaaru")
        c.press(Key.space)
        c.press(Key.right)
        expect(c.press(Key.control("k")), true, "Control-K in a conversion is handled")
        expect(c.client.markedString, "こうスル必要がある", "only the focused segment changed")
        expect(c.runs.count, 4, "the segments are the same")
        c.press(Key.enter)
    }

    scenario("capital letters reach the core as capitals, by Shift or by Caps Lock") { c in
        // Shift: the system reports the capital in both character fields.
        expect(c.press(keyDown("M", keyCode: kVK_ANSI_M, flags: .shift)), true, "Shift-m is handled")
        c.type("ac")
        expect(c.client.markedString, "Mac", "letters after a capital stay as typed")
        c.press(Key.enter)

        // Caps Lock: only `characters` carries the capital.
        for letter in ["M", "A", "C"] {
            let event = keyDown(
                letter, ignoringModifiers: letter.lowercased(), keyCode: kVK_ANSI_A,
                flags: .capsLock)
            expect(c.press(event), true, "Caps Lock \(letter) is handled")
        }
        expect(c.client.markedString, "MAC", "Caps Lock letters arrive as capitals")
        c.press(Key.enter)
        expect(c.client.document as String, "MacMAC", "document")
    }

    scenario("a key that types several characters loses none of them") { c in
        expect(c.press(Key.typing("ab")), true, "handled")
        expect(c.client.markedString, "あb", "both characters reached the composition")
        c.press(Key.escape)

        // Not handled on its first character: the client takes the event.
        c.client.resetCalls()
        expect(c.press(Key.typing("……")), false, "left to the client in IDLE")
        expect(c.client.calls, [], "nothing was sent")

        c.type("ka")
        expect(c.press(Key.typing("……")), true, "handled while composing")
        expect(c.client.markedString, "か……", "both characters joined the composition")
        c.press(Key.escape)

        c.type("kanji")
        c.press(Key.space)
        c.client.resetCalls()
        expect(c.press(Key.typing("……")), false, "while converting the client takes the event")
        expect(c.client.calls, [.insert("漢字")], "after the conversion was committed")
    }
}

@MainActor
func runInputModes() {
    scenario("input mode: 英数 commits and leaves every key to the client; かな returns") { c in
        c.type("hon")
        expect(c.client.markedString, "ほn", "composing")
        c.client.resetCalls()
        expect(c.press(Key.eisu), true, "英数 is handled")
        expect(c.client.calls, [.insert("ほん")], "the composition is committed before the switch")
        expect(c.client.selectedModes, [romanSource], "the system is asked to show the mode")
        c.client.resetCalls()
        for event in [
            Key.character("a"), Key.character("A"), Key.character("1"), Key.space, Key.enter,
            Key.control("h"), Key.controlShiftR, Key.commandV,
        ] {
            expect(c.press(event), false, "left to the client in the alphanumeric mode")
        }
        expect(c.client.calls, [], "nothing is composed")
        expect(c.client.textReads, 0, "and no text is read for a reconversion")

        expect(c.press(Key.eisu), true, "英数 again is handled")
        expect(c.client.selectedModes, [romanSource], "the system is already there")
        expect(c.press(Key.kana), true, "かな is handled")
        expect(c.client.selectedModes, [romanSource, hiraganaSource], "the system is asked again")
        c.type("a")
        expect(c.client.markedString, "あ", "hiragana again")
        c.press(Key.enter)
        expect(c.client.document as String, "ほんあ", "document")
    }

    scenario("input mode: 英数 while converting commits the conversion") { c in
        c.type("kousuruhitsuyougaaru")
        c.press(Key.space)
        c.press(Key.space)
        expect(CandidatePanel.shown != nil, true, "list is open")
        let displayed = c.client.markedString
        c.client.resetCalls()
        expect(c.press(Key.eisu), true, "英数 is handled")
        expect(c.client.calls, [.insert(displayed)], "every segment is committed, once")
        expect(c.client.markedString, "", "no marked text left")
        expect(CandidatePanel.shown == nil, true, "panel hidden")
        expect(c.isDirect, true, "alphanumeric mode")
    }

    scenario("input mode: the key does not ask the system when it switched already") { c in
        // Some clients get the system's own switch before the key arrives.
        c.systemSelects(SOH_INPUT_MODE_DIRECT, as: SystemInputMode.romanModeKey)
        expect(c.press(Key.eisu), true, "英数 is handled")
        expect(c.client.selectedModes, [], "nothing to ask")
        expect(c.isDirect, true, "alphanumeric mode")
    }

    scenario("input mode: the system's mode is handed to the session") { c in
        c.type("kanji")
        c.client.resetCalls()
        // The mode the session is in: nothing happens to the composition.
        c.systemSelects(SOH_INPUT_MODE_HIRAGANA, as: SystemInputMode.japaneseModeKey)
        expect(c.client.calls, [], "the same mode sends nothing")
        expect(c.client.markedString, "かんじ", "and the composition goes on")

        c.systemSelects(SOH_INPUT_MODE_DIRECT, as: SystemInputMode.romanModeKey)
        expect(c.client.calls, [.insert("かんじ")], "another mode commits first")
        expect(c.isDirect, true, "alphanumeric mode")
        c.client.resetCalls()
        c.systemSelects(SOH_INPUT_MODE_DIRECT, as: SystemInputMode.romanModeKey)
        c.controller.commitComposition(c.client)
        expect(c.client.calls, [], "nothing more is sent")

        // The input source identifiers are understood as well.
        c.systemSelects(SOH_INPUT_MODE_HIRAGANA, as: hiraganaSource)
        expect(c.isDirect, false, "hiragana mode, by input source identifier")
        c.systemSelects(SOH_INPUT_MODE_DIRECT, as: romanSource)
        expect(c.isDirect, true, "alphanumeric mode, by input source identifier")

        // Anything else is ignored.
        c.controller.setValue(
            "com.apple.inputmethod.Japanese.Katakana",
            forTag: Int(kTextServiceInputModePropertyTag), client: c.client)
        c.controller.setValue(
            SystemInputMode.japaneseModeKey, forTag: Int(kTextServiceJaTypingMethodPropertyTag),
            client: c.client)
        c.controller.setValue(
            nil, forTag: Int(kTextServiceInputModePropertyTag), client: c.client)
        expect(c.isDirect, true, "an unknown mode or another tag changes nothing")
    }

    scenario("input mode: a new context and an activated one take the system's mode") { c in
        expect(c.isDirect, false, "created while the system is in hiragana")

        SystemDouble.select(SOH_INPUT_MODE_DIRECT)
        let second = Context()
        expect(second.isDirect, true, "created while the system is in the alphanumeric mode")
        expect(c.isDirect, false, "the first context is not touched by that")

        c.type("ka")
        c.client.resetCalls()
        c.controller.activateServer(c.client)
        expect(c.client.calls, [.insert("か")], "activation commits before it switches")
        expect(c.isDirect, true, "and takes the system's mode")

        SystemDouble.select(SOH_INPUT_MODE_HIRAGANA)
        c.controller.activateServer(c.client)
        expect(c.isDirect, false, "back in hiragana on the next activation")

        // Something that is not Soh's, or not a mode: the session keeps its own.
        SystemDouble.selection = .other
        c.controller.activateServer(c.client)
        expect(c.isDirect, false, "another input source changes nothing")
        SystemDouble.selection = .soh(inputMode: nil)
        c.controller.activateServer(c.client)
        expect(c.isDirect, false, "nor does a source of Soh's that is no mode")
        c.controller.deactivateServer(c.client)
        second.controller.deactivateServer(second.client)
    }

    scenario("input mode: a change of the selected source reaches the active context") { c in
        let monitor = InputSourceMonitor.shared
        c.controller.ownClient = c.client
        c.controller.activateServer(c.client)
        c.type("kanji")
        c.client.resetCalls()

        // Another process selected Soh's other mode; the context was told
        // nothing.
        SystemDouble.select(SOH_INPUT_MODE_DIRECT)
        monitor.selectedSourceDidChange()
        expect(c.client.calls, [.insert("かんじ")], "the composition is committed")
        expect(c.isDirect, true, "and the session is in the alphanumeric mode")
        c.client.resetCalls()
        monitor.selectedSourceDidChange()
        expect(c.client.calls, [], "a second notification adds nothing")

        SystemDouble.select(SOH_INPUT_MODE_HIRAGANA)
        monitor.selectedSourceDidChange()
        expect(c.isDirect, false, "and back")
        c.controller.deactivateServer(c.client)
    }

    scenario("input mode: it survives commits, cancels and deactivation") { c in
        c.press(Key.eisu)
        c.controller.commitComposition(c.client)
        c.controller.deactivateServer(c.client)
        // No activation, so nothing re-reads the system's mode here.
        expect(c.isDirect, true, "still the alphanumeric mode")
        c.controller.recover(after: .handleKey, status: SOH_STATUS_PANIC, client: c.client)
        expect(c.isDirect, true, "and after a recovery")
        c.press(Key.kana)
        expect(c.isDirect, false, "until it is switched back")
    }
}

@MainActor
func runEndings() {
    scenario("commitComposition twice commits once") { c in
        c.type("kanji")
        c.press(Key.space)
        c.client.resetCalls()
        c.controller.commitComposition(c.client)
        c.controller.commitComposition(c.client)
        expect(c.client.calls, [.insert("漢字")], "one insert for two requests")
        expect(c.client.document as String, "漢字", "document")
        expect(CandidatePanel.shown == nil, true, "panel hidden")
    }

    scenario("deactivate commits, with a trailing n as ん; later requests add nothing") { c in
        c.type("nihon")
        expect(c.client.markedString, "にほn", "pending n is displayed as typed")
        c.client.resetCalls()
        c.controller.deactivateServer(c.client)
        expect(c.client.calls, [.insert("にほん")], "one insert on deactivate")
        expect(c.client.markedString, "", "no marked text left")
        c.controller.commitComposition(c.client)
        c.controller.deactivateServer(c.client)
        expect(c.client.document as String, "にほん", "nothing added by repeated requests")
        c.type("a")
        expect(c.client.markedString, "あ", "next composition starts empty")
    }

    scenario("no client: composition is discarded, not carried over") { c in
        c.type("kanji")
        c.press(Key.space)
        c.press(Key.space)
        c.client.resetCalls()
        c.controller.commitComposition(nil)
        expect(c.client.calls, [], "nothing sent anywhere")
        expect(CandidatePanel.shown == nil, true, "panel hidden")
        // The fake client still shows the old marked text; a real one is gone.
        c.type("a")
        expect(c.client.calls.last, .mark("あ"), "new composition holds only the new key")
        c.controller.inputControllerWillClose()
        c.client.resetCalls()
        c.controller.commitComposition(c.client)
        expect(c.client.calls, [], "nothing to commit after close")
    }

    // The core cannot be made to fail on request, so the recovery routine is
    // entered directly. A really poisoned session is not reproduced here.
    scenario("recovery commits what was displayed and starts over") { c in
        c.type("kanji")
        c.press(Key.space)
        c.press(Key.space)
        let displayed = c.client.markedString
        c.client.resetCalls()
        c.controller.recover(after: .handleKey, status: SOH_STATUS_PANIC, client: c.client)
        expect(c.client.calls, [.insert(displayed)], "displayed text committed once")
        expect(CandidatePanel.shown == nil, true, "panel hidden")
        c.controller.commitComposition(c.client)
        expect(c.client.document as String, displayed, "no second commit")
        c.type("a")
        expect(c.client.markedString, "あ", "input continues from an empty session")

        c.controller.commitComposition(c.client)
        c.client.resetCalls()
        c.controller.recover(after: .handleKey, status: SOH_STATUS_POISONED, client: c.client)
        expect(c.client.calls, [], "nothing to commit when nothing was displayed")
    }

    scenario("sessions are separate per controller") { first in
        let second = Context()
        first.type("ka")
        second.type("ni")
        expect(first.client.markedString, "か", "first context")
        expect(second.client.markedString, "に", "second context")
        first.press(Key.space)
        first.press(Key.space)
        expect(CandidatePanel.shown != nil, true, "first shows candidates")
        // Hiding from a controller that does not own the panel is ignored,
        // and its digits choose nothing from the other's list.
        second.controller.hidePalettes()
        expect(CandidatePanel.shown != nil, true, "panel of the first is still up")
        expect(second.press(Key.character("1")), true, "a digit in the second context")
        expect(second.client.markedString, "に1", "is typed there")
        first.controller.deactivateServer(first.client)
        expect(CandidatePanel.shown == nil, true, "panel hidden by its owner")
        expect(second.client.markedString, "に1", "second context untouched")
    }

    // Contract 3.1, activation. Seen on a Mac: a composition left in the core
    // was drawn again after the input source came back.
    scenario("activation: a composition the client ended by itself is dropped") { c in
        c.controller.activateServer(c.client)
        c.type("nihon")
        c.client.endMarkedTextWithoutNotice()
        c.client.resetCalls()
        c.controller.activateServer(c.client)
        expect(c.client.calls, [], "nothing is sent on activation")
        c.type("a")
        expect(c.client.markedString, "あ", "the old reading is not drawn again")
        expect(c.client.document as String, "にほnあ", "document")

        c.press(Key.enter)
        c.type("kanji")
        c.press(Key.space)
        c.press(Key.space)
        expect(CandidatePanel.shown != nil, true, "converting")
        c.client.endMarkedTextWithoutNotice()
        c.controller.activateServer(c.client)
        expect(CandidatePanel.shown == nil, true, "the list is hidden with the dropped composition")
        c.controller.deactivateServer(c.client)
    }

    scenario("activation: a composition the client still shows is kept") { c in
        c.type("nihon")
        c.client.resetCalls()
        c.controller.activateServer(c.client)
        expect(c.client.calls, [], "nothing is sent on activation")
        c.type("a")
        expect(c.client.markedString, "にほな", "the composition continues")
        c.controller.deactivateServer(c.client)
    }

    // Contract 3.1, input source changed by another process: no commit
    // request and no deactivation arrive. What the notification leads to is
    // run directly; the system notification itself is outside this harness.
    scenario("input source changed from outside: committed at once, and only once") { c in
        let monitor = InputSourceMonitor.shared

        // The notification names no client; the context commits to its own.
        c.controller.ownClient = c.client
        c.controller.activateServer(c.client)
        c.type("nihon")
        c.client.resetCalls()
        monitor.selectedSourceDidChange()
        expect(c.client.calls, [], "nothing while Soh is still selected")

        SystemDouble.selection = .other
        monitor.selectedSourceDidChange()
        expect(c.client.calls, [.insert("にほん")], "committed in the same call, no waiting")
        monitor.selectedSourceDidChange()
        expect(c.client.calls, [.insert("にほん")], "a second notification adds nothing")
        // The regular path of a switch by shortcut may still follow.
        c.controller.commitComposition(c.client)
        c.controller.deactivateServer(c.client)
        expect(c.client.calls, [.insert("にほん")], "the commit request and the deactivation add nothing")
        expect(c.client.document as String, "にほん", "document, once")

        // The other order: the regular path first, the notification after it.
        SystemDouble.select(SOH_INPUT_MODE_HIRAGANA)
        c.controller.activateServer(c.client)
        c.type("kanji")
        c.press(Key.space)
        c.client.resetCalls()
        SystemDouble.selection = .other
        c.controller.commitComposition(c.client)
        monitor.selectedSourceDidChange()
        c.controller.deactivateServer(c.client)
        monitor.selectedSourceDidChange()
        expect(c.client.calls, [.insert("漢字")], "one insert whatever the order")

        // Soh comes back without an activation: nothing is drawn again.
        SystemDouble.select(SOH_INPUT_MODE_HIRAGANA)
        c.type("a")
        expect(c.client.markedString, "あ", "nothing is left in the core to draw again")
        c.client.resetCalls()
        monitor.selectedSourceDidChange()
        expect(c.client.calls, [], "a deactivated context is left alone")
        c.press(Key.enter)
    }

    scenario("processWillTerminate: commits composing text once and returns to idle") { c in
        let monitor = InputSourceMonitor.shared
        c.controller.ownClient = c.client
        c.controller.activateServer(c.client)
        c.type("nihon")
        expect(c.client.markedString, "にほn", "pending n is shown before termination")
        c.client.resetCalls()
        let beforeFlush = hostLogLines(prefix: "flush ")?.count ?? 0

        monitor.processWillTerminate()
        expect(c.client.calls, [.insert("にほん")], "composing text is committed once, trailing n as ん")
        expect(c.client.markedString, "", "no marked text left")
        expect(c.client.document as String, "にほん", "document")
        let flushed = Array((hostLogLines(prefix: "flush ") ?? []).dropFirst(beforeFlush))
        expect(flushed.count, 1, "one flush line logged")
        expect(flushed.last?["event"], "will-terminate", "flush event is will-terminate")
        expect(flushed.last?["committed"], "true", "composition was committed")
        expect(flushed.last?["len"], "3", "committed length is 3 UTF-16 units")

        // A second termination signal once idle inserts nothing.
        monitor.processWillTerminate()
        expect(c.client.calls, [.insert("にほん")], "no second commit once idle")

        c.type("a")
        expect(c.client.markedString, "あ", "next composition starts empty")
        c.press(Key.escape)
        c.controller.deactivateServer(c.client)
    }

    scenario("processWillTerminate: commits converting text and hides candidates") { c in
        let monitor = InputSourceMonitor.shared
        c.controller.ownClient = c.client
        c.controller.activateServer(c.client)
        c.type("kousuruhitsuyougaaru")
        c.press(Key.space)
        c.press(Key.space)
        expect(CandidatePanel.shown != nil, true, "candidate list is open")
        let displayed = c.client.markedString
        c.client.resetCalls()

        monitor.processWillTerminate()
        expect(c.client.calls, [.insert(displayed)], "displayed conversion is committed once")
        expect(c.client.markedString, "", "no marked text left")
        expect(c.client.document as String, displayed, "document")
        expect(CandidatePanel.shown == nil, true, "candidate panel hidden")

        c.type("a")
        expect(c.client.markedString, "あ", "next composition starts empty")
        c.press(Key.escape)
        c.controller.deactivateServer(c.client)
    }

    scenario("processWillTerminate: no-op while idle or without an active context") { c in
        let monitor = InputSourceMonitor.shared
        c.controller.ownClient = c.client
        c.controller.activateServer(c.client)
        c.client.resetCalls()
        let beforeIdle = hostLogLines(prefix: "flush ")?.count ?? 0

        var idleFinished = 0
        monitor.processWillTerminate { idleFinished += 1 }
        expect(idleFinished, 1, "finish runs immediately when idle")
        expect(c.client.calls, [], "nothing sent to the client while idle")
        expect(c.client.document as String, "", "document untouched")
        expect(CandidatePanel.shown == nil, true, "panel stays hidden")
        let idleFlushed = Array((hostLogLines(prefix: "flush ") ?? []).dropFirst(beforeIdle))
        expect(idleFlushed.count, 1, "one idle flush line logged")
        expect(idleFlushed.last?["event"], "will-terminate", "idle flush event is will-terminate")
        expect(idleFlushed.last?["committed"], "false", "nothing committed while idle")
        expect(idleFlushed.last?["len"], "0", "committed length 0 while idle")

        c.controller.deactivateServer(c.client)
        let beforeInactive = hostLogLines(prefix: "flush ")?.count ?? 0
        var inactiveFinished = 0
        monitor.processWillTerminate { inactiveFinished += 1 }
        expect(inactiveFinished, 1, "finish runs immediately when no context is active")
        expect(c.client.calls, [], "nothing sent when no context is active")
        let inactiveFlushed = Array(
            (hostLogLines(prefix: "flush ") ?? []).dropFirst(beforeInactive))
        expect(inactiveFlushed.count, 0, "no flush when no context is active")
    }

    // Finding R33: SIGTERM arriving on the main queue while a synchronous
    // setMarkedText / insertText call is in flight must not exit before
    // settle() commits the active composition and logs/cleans up.
    scenario("processWillTerminate: deferred until after settle when a client call is in flight") {
        c in
        let monitor = InputSourceMonitor.shared
        c.controller.ownClient = c.client
        c.controller.activateServer(c.client)

        // 1. During setMarkedText: finish runs only after settle commits.
        c.type("ka")
        c.client.resetCalls()
        let beforeMarkFlush = hostLogLines(prefix: "flush ")?.count ?? 0
        var markFinishCount = 0
        var markFinishRanDuringCallback = false
        var markCallsAtFinish: [FakeClient.Call] = []
        var markMarkedAtFinish = "unset"
        var markFlushedAtFinish: [[String: String]] = []
        c.client.duringMark = {
            monitor.processWillTerminate {
                markFinishCount += 1
                markCallsAtFinish = c.client.calls
                markMarkedAtFinish = c.client.markedString
                markFlushedAtFinish = Array(
                    (hostLogLines(prefix: "flush ") ?? []).dropFirst(beforeMarkFlush))
            }
            markFinishRanDuringCallback = (markFinishCount != 0)
        }
        expect(c.press(Key.character("n")), true, "key handled while termination arrives in mark")
        expect(c.client.duringMark == nil, true, "duringMark callback ran")
        expect(markFinishRanDuringCallback, false, "finish was not called before settle")
        expect(markFinishCount, 1, "finish ran once after settle")
        expect(markCallsAtFinish, [.mark("かn"), .insert("かん")], "committed before finish ran")
        expect(markMarkedAtFinish, "", "marked text cleared before finish ran")
        expect(markFlushedAtFinish.count, 1, "will-terminate flush logged before finish ran")
        expect(markFlushedAtFinish.last?["event"], "will-terminate", "mark flush event")
        expect(markFlushedAtFinish.last?["committed"], "true", "mark flush committed")
        expect(markFlushedAtFinish.last?["len"], "2", "mark flush len")
        expect(c.client.document as String, "かん", "document committed once")
        expect(CandidatePanel.shown == nil, true, "panel hidden after mark termination")
        c.type("a")
        expect(c.client.markedString, "あ", "idle after deferred mark termination")
        c.press(Key.escape)

        // 2. During insertText of a key that commits and starts a new composition.
        c.type("kanji")
        c.press(Key.space)
        c.client.resetCalls()
        let beforeInsertFlush = hostLogLines(prefix: "flush ")?.count ?? 0
        var insertFinishCount = 0
        var insertFinishRanDuringCallback = false
        var insertCallsAtFinish: [FakeClient.Call] = []
        var insertMarkedAtFinish = "unset"
        var insertFlushedAtFinish: [[String: String]] = []
        c.client.duringInsert = {
            monitor.processWillTerminate {
                insertFinishCount += 1
                insertCallsAtFinish = c.client.calls
                insertMarkedAtFinish = c.client.markedString
                insertFlushedAtFinish = Array(
                    (hostLogLines(prefix: "flush ") ?? []).dropFirst(beforeInsertFlush))
            }
            insertFinishRanDuringCallback = (insertFinishCount != 0)
        }
        expect(c.press(Key.character("k")), true, "key handled while termination arrives in insert")
        expect(c.client.duringInsert == nil, true, "duringInsert callback ran")
        expect(insertFinishRanDuringCallback, false, "finish was not called inside insertText")
        expect(insertFinishCount, 1, "finish ran once after insert settle")
        expect(
            insertCallsAtFinish, [.insert("漢字"), .insert("k")],
            "both old and new composition committed cleanly before finish")
        expect(insertMarkedAtFinish, "", "no marked text left before finish")
        expect(insertFlushedAtFinish.count, 1, "insert will-terminate flush logged before finish")
        expect(insertFlushedAtFinish.last?["event"], "will-terminate", "insert flush event")
        expect(insertFlushedAtFinish.last?["committed"], "true", "insert flush committed")
        expect(insertFlushedAtFinish.last?["len"], "1", "insert flush len")
        expect(c.client.document as String, "かん漢字k", "document has no loss or duplication")
        c.type("a")
        expect(c.client.markedString, "あ", "idle after deferred insert termination")
        c.press(Key.escape)

        // 3. Chained terminations during the same setMarkedText run in order once settled.
        c.type("ka")
        c.client.resetCalls()
        let beforeChainedSettled = hostLogLines(prefix: "re-entrant request settled ")?.count ?? 0
        var order: [Int] = []
        var ranDuringChainedMark = false
        c.client.duringMark = {
            monitor.processWillTerminate { order.append(1) }
            monitor.processWillTerminate { order.append(2) }
            ranDuringChainedMark = !order.isEmpty
        }
        expect(c.press(Key.character("n")), true, "key handled with chained terminations")
        expect(ranDuringChainedMark, false, "neither chained finish ran before settle")
        expect(order, [1, 2], "chained finish closures ran in order after settle")
        expect(c.client.calls, [.mark("かn"), .insert("かん")], "committed only once")
        let chainedSettled = Array(
            (hostLogLines(prefix: "re-entrant request settled ") ?? [])
                .dropFirst(beforeChainedSettled))
        expect(chainedSettled.count, 1, "one settled log for two chained terminations")
        expect(chainedSettled.last?["deferred"], "2", "deferred count is 2 for chained terminations")

        // 4. Termination arriving inside deactivateServer's insertText waits for the outer flush.
        c.type("nihon")
        c.client.resetCalls()
        let beforeDeactFlush = hostLogLines(prefix: "flush ")?.count ?? 0
        var deactFinishCount = 0
        var deactFlushedAtFinish: [[String: String]] = []
        c.client.duringInsert = {
            monitor.processWillTerminate {
                deactFinishCount += 1
                deactFlushedAtFinish = Array(
                    (hostLogLines(prefix: "flush ") ?? []).dropFirst(beforeDeactFlush))
            }
        }
        c.controller.deactivateServer(c.client)
        expect(deactFinishCount, 1, "finish ran once after outer deactivate flush completed")
        expect(c.client.calls, [.insert("にほん")], "committed once during deactivate+terminate")
        expect(
            deactFlushedAtFinish.map { $0["event"] ?? "" }, ["will-terminate", "deactivate"],
            "both inner settle flush and outer deactivate flush finished before finish ran")
    }
}

@MainActor
func runReentry() {
    // Contract 3.1, re-entry. Seen on a Mac: while the host's insertText
    // ran, the client asked the same context to commit, and the text went in
    // twice.
    scenario("re-entry: a commit request from inside insertText is answered by the insert") { c in
        c.type("kanji")
        c.client.resetCalls()
        c.client.duringInsert = { c.controller.commitComposition(c.client) }
        c.controller.deactivateServer(c.client)
        expect(c.client.calls, [.insert("かんじ")], "one insert for the deactivation")
        expect(c.client.duringInsert == nil, true, "the client did call back")

        c.type("kanji")
        c.client.resetCalls()
        c.client.duringInsert = { c.controller.deactivateServer(c.client) }
        c.controller.commitComposition(c.client)
        expect(c.client.calls, [.insert("かんじ")], "one insert for the commit request")
        expect(c.client.document as String, "かんじかんじ", "each composition once")
    }

    scenario("re-entry: a commit request during the insert of a key that continues") { c in
        c.type("kanji")
        c.press(Key.space)
        c.client.resetCalls()
        c.client.duringInsert = { c.controller.commitComposition(c.client) }
        expect(c.press(Key.character("k")), true, "the key is handled")
        expect(
            c.client.calls, [.insert("漢字"), .mark("k")],
            "commit once, then the new preedit of the same response")
        expect(c.client.markedString, "k", "the new composition is alive")
        c.type("a")
        expect(c.client.markedString, "か", "and continues")
        c.press(Key.enter)
        expect(c.client.document as String, "漢字か", "document")
    }

    scenario("re-entry: a deactivation during an insert is processed after it") { c in
        c.type("kanji")
        c.press(Key.space)
        c.client.resetCalls()
        c.client.duringInsert = { c.controller.deactivateServer(c.client) }
        expect(c.press(Key.character("k")), true, "the key is handled")
        expect(
            c.client.calls, [.insert("漢字"), .insert("k")],
            "the new composition is committed for the deactivation, never shown as marked text")
        expect(c.client.markedString, "", "no marked text left")
        expect(c.client.document as String, "漢字k", "document")
        c.type("a")
        expect(c.client.markedString, "あ", "the next composition starts empty")
        c.press(Key.enter)
    }

    scenario("re-entry: a request during setMarkedText, the marked text still there") { c in
        c.type("ka")
        c.client.resetCalls()
        c.client.duringMark = { c.controller.commitComposition(c.client) }
        expect(c.press(Key.character("n")), true, "the key is handled")
        expect(c.client.duringMark == nil, true, "the client did call back")
        expect(
            c.client.calls, [.mark("かn"), .insert("かん")],
            "after the call returned, the request is honored as a commit request")
        expect(c.client.document as String, "かん", "document, once")
        expect(c.client.markedString, "", "no marked text left")
        c.type("a")
        expect(c.client.markedString, "あ", "the next composition starts empty")
        c.press(Key.enter)

        c.type("ka")
        c.client.resetCalls()
        c.client.duringMark = { c.controller.deactivateServer(c.client) }
        c.type("n")
        expect(c.client.calls, [.mark("かn"), .insert("かん")], "a deactivation likewise")
        expect(c.client.document as String, "かんあかん", "document")
    }

    // The case of review finding R13: the client ends the marked text itself
    // (keeping the characters) and asks for a commit from inside the call.
    scenario("re-entry: a request during setMarkedText, the client ended it itself") { c in
        c.type("k")
        c.client.resetCalls()
        c.client.duringMark = {
            c.client.endMarkedTextWithoutNotice()
            c.controller.commitComposition(c.client)
        }
        expect(c.press(Key.character("a")), true, "the key is handled")
        expect(c.client.calls, [.mark("か")], "nothing is inserted")
        expect(c.client.document as String, "か", "the client's own text stays, once")
        c.type("n")
        expect(c.client.markedString, "n", "the next key starts a new composition")
        expect(c.client.document as String, "かn", "and the old text is not drawn again")
        c.press(Key.escape)

        c.type("k")
        c.client.resetCalls()
        c.client.duringMark = {
            c.client.endMarkedTextWithoutNotice()
            c.controller.deactivateServer(c.client)
        }
        c.type("a")
        expect(c.client.calls, [.mark("か")], "a deactivation likewise inserts nothing")
        c.controller.commitComposition(c.client)
        expect(c.client.document as String, "かか", "nothing was carried over")
    }

    scenario("re-entry: a request while marked text is being cleared") { c in
        c.type("ka")
        c.client.resetCalls()
        c.client.duringMark = { c.controller.commitComposition(c.client) }
        expect(c.press(Key.escape), true, "Escape is handled")
        expect(c.client.calls, [.mark("")], "nothing is inserted for a cancelled composition")
        expect(c.client.document as String, "", "document")
        c.type("a")
        expect(c.client.markedString, "あ", "the next composition starts empty")
    }

    scenario("re-entry: an input mode from inside a client call is settled after it") { c in
        c.type("ka")
        c.client.resetCalls()
        c.client.duringMark = {
            c.systemSelects(SOH_INPUT_MODE_DIRECT, as: SystemInputMode.romanModeKey)
        }
        c.type("n")
        expect(
            c.client.calls, [.mark("かn"), .insert("かん")],
            "the composition is committed after the call, then the mode switches")
        expect(c.isDirect, true, "alphanumeric mode")

        // The mode the session is already in asks for nothing.
        c.press(Key.kana)
        c.type("ka")
        c.client.resetCalls()
        c.client.duringMark = {
            c.systemSelects(SOH_INPUT_MODE_HIRAGANA, as: SystemInputMode.japaneseModeKey)
        }
        c.type("n")
        expect(c.client.calls, [.mark("かn")], "the composition is left alone")
        c.press(Key.enter)
    }

    scenario("re-entry: a commit request while the client reports the position") { c in
        c.type("kanji")
        c.press(Key.space)
        c.client.resetCalls()
        c.client.duringPositionQuery = { c.controller.commitComposition(c.client) }
        expect(c.press(Key.space), true, "Space is handled")
        let shown = c.client.document as String
        expect(c.client.calls, [.mark(shown), .insert(shown)], "the request is honored once")
        expect(CandidatePanel.shown == nil, true, "no list is shown for the ended composition")
        c.type("a")
        expect(c.client.markedString, "あ", "next composition starts empty")
    }

    scenario("re-entry: a commit request from inside the insert of a chosen candidate") { c in
        c.type("kanji")
        c.press(Key.space)
        c.press(Key.space)
        let rows = CandidatePanel.shown?.rows ?? []
        c.client.resetCalls()
        c.client.duringInsert = { c.controller.commitComposition(c.client) }
        expect(c.press(Key.character("2")), true, "2 is handled")
        expect(c.client.calls, [.insert(rows.count > 1 ? rows[1] : "")], "one insert")
        expect(c.client.duringInsert == nil, true, "the client did call back")
    }

    scenario("re-entry: multiple deferred requests during one insertText settle together") { c in
        // Two deactivateServer calls arriving during one insertText.
        c.type("kanji")
        c.client.resetCalls()
        let beforeDeferred1 = hostLogLines(prefix: "re-entrant request deferred ")?.count ?? 0
        let beforeSettled1 = hostLogLines(prefix: "re-entrant request settled ")?.count ?? 0
        c.client.duringInsert = {
            c.controller.deactivateServer(c.client)
            c.controller.deactivateServer(c.client)
        }
        c.controller.commitComposition(c.client)
        expect(c.client.calls, [.insert("かんじ")], "single commit for two deferred deactivations")
        expect(c.client.markedString, "", "no marked text left")
        expect(c.client.document as String, "かんじ", "document, once")
        let deferred1 = Array(
            (hostLogLines(prefix: "re-entrant request deferred ") ?? []).dropFirst(beforeDeferred1))
        let settled1 = Array(
            (hostLogLines(prefix: "re-entrant request settled ") ?? []).dropFirst(beforeSettled1))
        expect(deferred1.count, 2, "two deferred requests logged")
        expect(settled1.count, 1, "settled in one log line")
        expect(settled1.last?["event"], "deactivate", "settled event")
        expect(settled1.last?["during"], "insert", "settled during insert")
        expect(settled1.last?["outcome"], "processed-after-insert", "settled outcome")
        expect(settled1.last?["deferred"], "2", "settled log reports deferred=2")
        c.type("a")
        expect(c.client.markedString, "あ", "next composition starts empty")
        c.press(Key.escape)

        // Commit request plus two deactivations during an insert of a key that continues.
        c.type("kanji")
        c.press(Key.space)
        c.client.resetCalls()
        let beforeDeferred2 = hostLogLines(prefix: "re-entrant request deferred ")?.count ?? 0
        let beforeSettled2 = hostLogLines(prefix: "re-entrant request settled ")?.count ?? 0
        c.client.duringInsert = {
            c.controller.commitComposition(c.client)
            c.controller.deactivateServer(c.client)
            c.controller.deactivateServer(c.client)
        }
        expect(c.press(Key.character("k")), true, "the key is handled")
        expect(
            c.client.calls, [.insert("漢字"), .insert("k")],
            "all three deferred requests settle with a single commit of the new preedit")
        expect(c.client.markedString, "", "no marked text left")
        let deferred2 = Array(
            (hostLogLines(prefix: "re-entrant request deferred ") ?? []).dropFirst(beforeDeferred2))
        let settled2 = Array(
            (hostLogLines(prefix: "re-entrant request settled ") ?? []).dropFirst(beforeSettled2))
        expect(deferred2.count, 3, "three deferred requests logged")
        expect(settled2.count, 1, "settled in one log line")
        expect(settled2.last?["event"], "deactivate", "strongest event wins over commit-request")
        expect(settled2.last?["deferred"], "3", "settled log reports deferred=3")
        c.type("a")
        expect(c.client.markedString, "あ", "next composition starts empty")
        c.press(Key.escape)
    }
}

@MainActor
func runReconversion() {
    scenario("reconversion: nothing is read unless it can start") { c in
        // No selection.
        c.client.setDocument("かんじ", selected: NSRange(location: 3, length: 0))
        expect(c.press(Key.controlShiftR), false, "without a selection the key is passed on")
        expect(c.client.textReads, 0, "and no text is read")

        // A selection longer than a reconversion can take.
        let long = String(repeating: "あ", count: 200)
        c.client.setDocument(long, selected: NSRange(location: 0, length: 200))
        expect(c.press(Key.controlShiftR), false, "a long selection is passed on")
        expect(c.client.textReads, 0, "and not read")

        // Not idle: the key is an ordinary modified key.
        c.client.setDocument("", selected: NSRange(location: 0, length: 0))
        c.type("ka")
        c.client.resetCalls()
        expect(c.press(Key.controlShiftR), false, "while composing it is passed on")
        expect(c.client.calls, [.insert("か")], "after the composition was committed")
        expect(c.client.textReads, 0, "and no text is read")
        expect(c.client.document as String, "か", "document")
    }

    scenario("reconversion: the selection is handed to the core once") { c in
        c.client.setDocument("かんじ", selected: NSRange(location: 0, length: 3))
        c.client.resetCalls()
        let started = c.press(Key.controlShiftR)
        expect(c.client.textReads, 1, "the selection is read once")
        if started {
            // The first marked text takes the place of the selection.
            expect(c.client.calls.count, 1, "one marked text is set")
            expect(c.client.document as String, c.client.markedString, "it replaced the selection")
            expect(c.runs.filter(\.thick).count, 1, "a conversion with a focused segment")
            expect(c.press(Key.escape), true, "Escape is handled")
            expect(c.client.document as String, "かんじ", "Escape puts the original text back")
            expect(c.client.markedString, "", "as committed text")
            c.type("a")
            expect(c.client.markedString, "あ", "and the session is idle again")
        } else {
            print("     (the core does not reconvert this text: the host passes the key on)")
            expect(c.client.calls, [], "nothing is sent to the client")
            expect(c.client.document as String, "かんじ", "the document is unchanged")
            expect(c.client.selectedRange(), NSRange(location: 0, length: 3), "so is the selection")
            c.type("a")
            expect(c.client.markedString, "あ", "the session is idle and usable")
        }
    }
}

@MainActor
func runEngine() {
    scenario("engine: without a usable dictionary file the built-in one is used") { c in
        expect(CoreEngine.shared.dictionary == .builtIn, true, "the harness has no bundle resource")
        expect(CoreEngine.shared.isUsable, true, "and still an engine")

        let none = CoreEngine(dictionaryPath: nil)
        expect(none.dictionary == .builtIn, true, "no file: built-in dictionary")
        expect(none.dictionaryStatus == nil, true, "no file was tried")
        expect(none.status, SOH_STATUS_OK, "engine created")

        let missing = CoreEngine(dictionaryPath: "/nonexistent/soh/system.sohdict")
        expect(missing.dictionary == .builtIn, true, "missing file: built-in dictionary")
        expect(missing.dictionaryStatus, SOH_STATUS_DICTIONARY, "the core refused the file")
        expect(missing.status, SOH_STATUS_OK, "engine created all the same")
        expect(missing.isUsable, true, "and usable")
        expect(!missing.label.text.isEmpty, true, "it names its dictionary")
        expect(missing.label.text.unicodeScalars.allSatisfy(\.isASCII), true, "in plain ASCII")
        expect(missing.label.text, none.label.text, "the same dictionary either way")

        // A file that is no dictionary.
        let junk = FileManager.default.temporaryDirectory.appendingPathComponent(
            "soh-harness-\(ProcessInfo.processInfo.processIdentifier).sohdict")
        try? Data("this is not a dictionary".utf8).write(to: junk)
        defer { try? FileManager.default.removeItem(at: junk) }
        let broken = CoreEngine(dictionaryPath: junk.path)
        expect(broken.dictionary == .builtIn, true, "unreadable file: built-in dictionary")
        expect(broken.dictionaryStatus, SOH_STATUS_DICTIONARY, "the core refused the file")

        // Input works on the fallback engine.
        let session = CoreSession(engine: missing)
        for scalar in "kanji".unicodeScalars {
            _ = session.handleKey(
                SohKeyEvent(kind: SOH_KEY_CHAR, codepoint: scalar.value, modifiers: 0))
        }
        let converted = session.handleKey(
            SohKeyEvent(kind: SOH_KEY_SPACE, codepoint: 0, modifiers: 0))
        expect((try? converted.get())?.preedit, "漢字", "the fallback engine converts")

        _ = c
    }

    // What the app logs at startup about its engine: main.swift hands the
    // engine to the same function. The process itself is not started here;
    // the line is read back from this process's own log entries.
    scenario("engine: the log line names the dictionary and the time it took") { _ in
        let none = CoreEngine(dictionaryPath: nil)
        let missing = CoreEngine(dictionaryPath: "/nonexistent/soh/system.sohdict")
        let start = Date().addingTimeInterval(-1)
        Diagnostics.engineCreated(none)
        Diagnostics.engineCreated(missing)
        guard let lines = engineLogLines(since: start) else {
            expect(false, true, "this process can read its own log entries")
            return
        }
        expect(lines.count, 2, "one line per engine")
        guard lines.count == 2 else { return }
        expect(lines[0]["dictionary"], "built-in", "no file: the built-in dictionary")
        expect(lines[0]["dictionaryStatus"], "-1", "no file was tried")
        expect(lines[0]["label"], none.label.text, "the dictionary's name as the core gives it")
        expect(lines[0]["label"]?.hasPrefix("soh-builtin-"), true, "the built-in one")
        expect(
            lines[0]["createMs"], String(none.creationMilliseconds),
            "the time it took to create the engine")
        expect(
            lines[1]["dictionaryStatus"], String(SOH_STATUS_DICTIONARY),
            "a file the core refused is visible in the line")
        expect(lines[1]["dictionary"], "built-in", "and so is the fallback")
        expect(lines[0].count, 4, "nothing else is in the line")
    }
}

@MainActor
func runContextAndAdaptationBuiltIn() {
    scenario("abi: header and linked core report ABI version 6") { _ in
        expect(SOH_ABI_VERSION, 6, "header ABI version is 6")
        expect(soh_abi_version(), 6, "linked core ABI version is 6")
    }

    scenario("core bridge: ABI v6 feature, context, adaptation, lm, and learner calls") { _ in
        let session = CoreSession(engine: CoreEngine.shared)
        if case .failure(let f) = session.setFeatures(
            SOH_FEATURE_WORK_CONTEXT | SOH_FEATURE_SESSION_ADAPTATION | SOH_FEATURE_LM_RERANK
                | SOH_FEATURE_PERSONAL_LEARNING)
        {
            expect(f.status, SOH_STATUS_OK, "setFeatures valid ABI 6 flags (15)")
        } else {
            expect(true, true, "setFeatures valid ABI 6 flags (15)")
        }
        if case .failure(let f) = session.setFeatures(0x8000_0000) {
            expect(f.status, SOH_STATUS_INVALID_ARGUMENT, "unknown feature bit rejected")
        } else {
            expect(false, true, "unknown feature bit must fail")
        }
        if case .failure(let f) = session.setContext(scopeID: 42, text: "文脈テスト") {
            expect(f.status, SOH_STATUS_OK, "setContext succeeds")
        } else {
            expect(true, true, "setContext succeeds")
        }
        if case .failure(let f) = session.clearContext() {
            expect(f.status, SOH_STATUS_OK, "clearContext succeeds")
        } else {
            expect(true, true, "clearContext succeeds")
        }
        if case .failure(let f) = session.clearAdaptation() {
            expect(f.status, SOH_STATUS_OK, "clearAdaptation succeeds")
        } else {
            expect(true, true, "clearAdaptation succeeds")
        }
        if case .failure(let f) = session.setLm(nil) {
            expect(f.status, SOH_STATUS_OK, "setLm(nil) detaches cleanly")
        } else {
            expect(true, true, "setLm(nil) detaches cleanly")
        }
        if case .failure(let f) = session.setLearner(nil) {
            expect(f.status, SOH_STATUS_OK, "setLearner(nil) detaches cleanly")
        } else {
            expect(true, true, "setLearner(nil) detaches cleanly")
        }

        // CoreLearner: empty creation, stats, forgetLast, forgetReading, clear, corrupt fallback, absent delete.
        let emptyLearner = CoreLearner(storagePath: nil)
        expect(emptyLearner.isUsable, true, "empty CoreLearner is usable")
        expect(emptyLearner.source == .empty, true, "nil path starts empty")
        expect(emptyLearner.fileStatus == nil, true, "no file was tried")
        expect(try? emptyLearner.stats().get(), CoreLearnerStats.empty, "empty learner stats")
        expect(try? emptyLearner.forgetLast().get(), false, "forgetLast on empty returns false")
        expect(try? emptyLearner.forgetReading("かんじ").get(), 0, "forgetReading on empty removes 0")
        if case .failure(let f) = emptyLearner.clear() {
            expect(f.status, SOH_STATUS_OK, "clear on empty succeeds")
        } else {
            expect(true, true, "clear on empty succeeds")
        }
        if case .failure(let f) = session.setLearner(emptyLearner) {
            expect(f.status, SOH_STATUS_OK, "setLearner attaches cleanly")
        } else {
            expect(true, true, "setLearner attaches cleanly")
        }

        let junkLearn = FileManager.default.temporaryDirectory.appendingPathComponent(
            "soh-harness-learn-corrupt-\(ProcessInfo.processInfo.processIdentifier).sohlearn")
        try? Data("not a valid sohlearn file".utf8).write(to: junkLearn)
        defer { try? FileManager.default.removeItem(at: junkLearn) }
        let recoveredLearner = CoreLearner(storagePath: junkLearn.path)
        expect(recoveredLearner.isUsable, true, "corrupt file falls back to usable empty learner")
        expect(recoveredLearner.source == .empty, true, "corrupt file fallback source is empty")
        expect(recoveredLearner.fileStatus, SOH_STATUS_STORAGE, "corrupt file status is SOH_STATUS_STORAGE")
        if case .failure(let f) = CoreLearner.deleteFile(at: "/tmp/soh-nonexistent-\(UUID().uuidString).sohlearn") {
            expect(f.status, SOH_STATUS_OK, "deleteFile on absent path succeeds")
        } else {
            expect(true, true, "deleteFile on absent path succeeds")
        }

        // CoreLm error handling: nil path, missing file, corrupt file.
        let noneLm = CoreLm(modelPath: nil)
        expect(noneLm.isUsable, false, "nil path yields unusable CoreLm")
        expect(noneLm.status, SOH_STATUS_MODEL, "nil path reports SOH_STATUS_MODEL")
        expect(noneLm.label.text, "unavailable", "nil path label is unavailable")

        let missingLm = CoreLm(modelPath: "/nonexistent/soh/system.sohlm")
        expect(missingLm.isUsable, false, "missing file yields unusable CoreLm")
        expect(missingLm.status, SOH_STATUS_MODEL, "missing file reports SOH_STATUS_MODEL")

        let junk = FileManager.default.temporaryDirectory.appendingPathComponent(
            "soh-harness-lm-\(ProcessInfo.processInfo.processIdentifier).sohlm")
        try? Data("not a valid sohlm model file".utf8).write(to: junk)
        defer { try? FileManager.default.removeItem(at: junk) }
        let brokenLm = CoreLm(modelPath: junk.path)
        expect(brokenLm.isUsable, false, "corrupt file yields unusable CoreLm")
        expect(brokenLm.status, SOH_STATUS_MODEL, "corrupt file reports SOH_STATUS_MODEL")

        // CoreLmStore with no bundled model stays nil immediately without blocking.
        let emptyStore = CoreLmStore()
        emptyStore.startBackgroundLoad(modelPath: nil)
        expect(emptyStore.current == nil, true, "store without modelPath keeps current nil")
    }

    scenario("surrounding context: zero reads while typing, bounded to 256 UTF-16, never during converting") {
        c in
        // 400 UTF-16 code units before the insertion point.
        let prefix = String(repeating: "あ", count: 400)
        c.client.setDocument(prefix, selected: NSRange(location: 400, length: 0))
        c.client.resetContextReads()

        // Regular typing must not trigger attributedSubstring IPC.
        c.type("kanji")
        expect(c.client.contextReads, 0, "zero surrounding-text reads while typing characters")

        // First Space triggers conversion -> reads at most 256 UTF-16 units before markedRange.
        expect(c.press(Key.space), true, "Space converts")
        expect(c.client.contextReads, 1, "one surrounding-text read when conversion starts")
        expect(
            c.client.lastContextRange, NSRange(location: 400 - 256, length: 256),
            "bounded to 256 UTF-16 code units immediately before marked text")
        expect(c.client.markedString, "漢字", "conversion succeeds")

        // Stepping candidates while CONVERTING must never read surrounding text.
        expect(c.press(Key.space), true, "second Space opens candidates")
        expect(c.press(Key.down), true, "Down moves candidate")
        expect(c.client.contextReads, 1, "no surrounding-text reads during CONVERTING")
        c.press(Key.escape)
        c.press(Key.escape)
    }

    scenario("surrounding context: nil from attributedSubstring works cleanly without error") { c in
        c.client.setDocument("テスト文脈", selected: NSRange(location: 5, length: 0))
        c.client.returnNilForAttributedSubstring = true
        c.client.resetContextReads()
        c.type("kanji")
        expect(c.client.contextReads, 0, "zero reads while typing")
        expect(c.press(Key.space), true, "Space succeeds even when attributedSubstring returns nil")
        expect(c.client.contextReads, 1, "attributedSubstring was attempted once")
        expect(c.client.markedString, "漢字", "baseline conversion succeeds")
        c.press(Key.enter)
        expect(c.client.document as String, "テスト文脈漢字", "committed cleanly")
    }

    scenario("secure event input: skips surrounding-text reads at init, activation, and conversion") {
        _ in
        SohInputController.isSecureEventInputEnabled = { true }
        let c = Context()
        c.controller.ownClient = c.client
        c.client.setDocument("秘密の前後文", selected: NSRange(location: 6, length: 0))
        c.client.resetContextReads()
        c.controller.activateServer(c.client)
        expect(c.client.contextReads, 0, "no context read on activateServer during secure input")
        c.type("kanji")
        expect(c.press(Key.space), true, "conversion still works during secure input")
        expect(c.client.contextReads, 0, "no attributedSubstring read during secure input")
        expect(c.client.markedString, "漢字", "baseline conversion returned")
        c.press(Key.escape)
        c.controller.deactivateServer(c.client)
    }
}

/// Navigates converted segments and steps candidates until `markedString == targetMarked`.
/// Returns true if found, leaving the session in CONVERTING with `targetMarked` displayed.
@MainActor
func selectConvertedSurface(_ c: Context, targetMarked: String, maxSteps: Int = 30) -> Bool {
    if c.client.markedString == targetMarked { return true }
    let segmentCount = max(1, c.runs.count)
    // If multi-segment and the prefix already matches targetMarked, jump directly
    // to the trailing segment so earlier segments stay intact.
    var startSegment = 0
    if segmentCount >= 2 {
        let firstLen = c.runs[0].length
        let currentNS = c.client.markedString as NSString
        if firstLen > 0, firstLen <= currentNS.length {
            let firstText = currentNS.substring(to: firstLen)
            if targetMarked.hasPrefix(firstText) {
                startSegment = 1
                c.press(Key.right)
            }
        }
    }
    for seg in startSegment..<segmentCount {
        if seg > startSegment { c.press(Key.right) }
        for _ in 0..<maxSteps {
            c.press(Key.space)
            if c.client.markedString == targetMarked { return true }
            if CandidatePanel.shown?.selectedIndex == 0 { break }
        }
    }
    return c.client.markedString == targetMarked
}

/// Scenarios on the compiled system dictionary, when there is one. They
/// check what must hold for any dictionary, not what this one converts to.
@MainActor
func runSystemDictionary() {
    guard let path = ProcessInfo.processInfo.environment["SOH_TEST_DICTIONARY"] else {
        print("     (no system dictionary was given; its scenarios were not run)")
        return
    }
    let system = CoreEngine(dictionaryPath: path)
    print(
        "     (system dictionary: \(system.label.text), engine created in \(system.creationMilliseconds) ms; not a measurement)"
    )

    scenario("system dictionary: the core accepts the file, and the log line says so") { _ in
        expect(system.dictionary == .system, true, "the system dictionary is accepted")
        expect(system.dictionaryStatus, SOH_STATUS_OK, "status of opening it")
        expect(system.isUsable, true, "an engine")
        expect(system.label.text.contains("?"), false, "its name is logged as it is")
        expect(system.label.text == CoreEngine.shared.label.text, false, "not the built-in one")

        let start = Date().addingTimeInterval(-1)
        Diagnostics.engineCreated(system)
        let line = engineLogLines(since: start)?.last ?? [:]
        expect(line["dictionary"], "system", "the line says which dictionary")
        expect(line["dictionaryStatus"], String(SOH_STATUS_OK), "and that the file was opened")
        expect(line["label"], system.label.text, "its name")
        expect(line["createMs"], String(system.creationMilliseconds), "and the time")
    }
    guard system.dictionary == .system else { return }

    scenario("system dictionary: a conversion through the controller", engine: system) { c in
        c.type("kousuruhitsuyougaaru")
        expect(c.press(Key.space), true, "Space is handled")
        expect(c.client.markedString.isEmpty, false, "a conversion is shown")
        expect(c.underlinesFormSegments, true, "underlines: one per segment, one in focus")
        expect(c.runs.first?.thick, true, "the first segment is in focus")
        expect(
            c.client.lastSelection,
            NSRange(location: c.client.lastMarkedText?.length ?? -1, length: 0), "caret at the end")
        expect(CandidatePanel.shown == nil, true, "no list right after the conversion starts")

        expect(c.press(Key.space), true, "Space steps through the focused segment")
        let shown = CandidatePanel.shown
        expect(shown?.selectedIndex, 1, "the list opens on the next candidate")
        expect((shown?.rows.count ?? 0) <= Int(CandidateListModel.pageSize), true, "one page of rows")
        expect(shown.map { $0.rows.count > $0.selectedIndex - $0.firstIndex }, true, "with the selection")
        expect(c.underlinesFormSegments, true, "underlines still form the segments")

        if c.runs.count > 1 {
            expect(c.press(Key.right), true, "Right is handled")
            expect(CandidatePanel.shown == nil, true, "moving the focus hides the list")
            expect(c.underlinesFormSegments, true, "underlines after the focus moved")
            expect(c.runs.count > 1 && c.runs[1].thick, true, "the second segment is in focus")
        } else {
            print("     (this dictionary keeps the example in one segment)")
        }

        let displayed = c.client.markedString
        c.client.resetCalls()
        expect(c.press(Key.enter), true, "Enter is handled")
        expect(c.client.calls, [.insert(displayed)], "everything shown is committed, once")
        c.type("a")
        expect(c.client.markedString, "あ", "and the next composition starts empty")
    }

    scenario("system dictionary: a number chooses the row of a later page", engine: system) { c in
        expect(chooseOnSecondPage(c, reading: "kanji"), true, "this list has more than one page")
    }

    let privacyStart = Date()

    scenario("system dictionary: surrounding text context disambiguates utteiru", engine: system) {
        c in
        // Relevant context: "キーボードで文字を打つ練習" -> 打っている at #1.
        let relevant = "キーボードで文字を打つ練習"
        c.client.setDocument(relevant, selected: NSRange(location: (relevant as NSString).length, length: 0))
        c.client.resetContextReads()
        c.type("utteiru")
        expect(c.client.contextReads, 0, "zero attributedSubstring calls during character typing")
        expect(c.press(Key.space), true, "Space converts utteiru")
        expect(c.client.contextReads, 1, "context read once right before Space conversion")
        expect(c.client.markedString, "打っている", "work context promotes 打っている to #1")
        // Stepping while converting does not re-read context.
        expect(c.press(Key.space), true, "second Space opens candidate list")
        expect(c.client.contextReads, 1, "no context read while CONVERTING")
        c.press(Key.escape)
        c.press(Key.escape)

        // When attributedSubstring subsequently returns nil, prior context is cleared cleanly.
        c.client.returnNilForAttributedSubstring = true
        c.client.resetContextReads()
        c.type("utteiru")
        expect(c.press(Key.space), true, "Space converts when attributedSubstring returns nil")
        expect(c.client.contextReads, 1, "attributedSubstring attempted once")
        expect(c.client.markedString, "売っている", "nil clears prior context and returns baseline 売っている")
        c.press(Key.escape)
        c.press(Key.escape)

        // Unrelated context in a fresh controller stays baseline 売っている.
        let other = Context(engine: system)
        let unrelated = "昨日は晴れて気持ちよかった"
        other.client.setDocument(
            unrelated, selected: NSRange(location: (unrelated as NSString).length, length: 0))
        other.type("utteiru")
        expect(other.press(Key.space), true, "Space converts utteiru with unrelated context")
        expect(other.client.markedString, "売っている", "unrelated context keeps baseline 売っている")
        other.press(Key.escape)
        other.press(Key.escape)
    }

    // Finding M3A-2: recover() must clear core work context in sync with
    // lastContextDigest = nil so a later conversion at end == 0 does not
    // retain pre-recovery context.
    scenario("system dictionary: recover clears core work context before subsequent end==0 conversion", engine: system) {
        c in
        let relevant = "キーボードで文字を打つ練習"
        c.client.setDocument(
            relevant, selected: NSRange(location: (relevant as NSString).length, length: 0))
        c.type("utteiru")
        expect(c.press(Key.space), true, "Space converts utteiru with work context")
        expect(c.client.markedString, "打っている", "work context active before recovery")

        // Simulate a core failure requiring recovery.
        c.controller.recover(after: .handleKey, status: SOH_STATUS_PANIC, client: c.client)
        expect(c.client.markedString, "", "marked text cleared by recovery")

        // Move to end == 0 so readSurroundingContext returns nil without reading.
        c.client.setDocument("", selected: NSRange(location: 0, length: 0))
        c.client.resetContextReads()
        c.type("utteiru")
        expect(c.press(Key.space), true, "Space converts utteiru at end==0 after recovery")
        expect(c.client.contextReads, 0, "no attributedSubstring call at end==0")
        expect(
            c.client.markedString, "売っている",
            "pre-recovery work context was cleared and baseline 売っている is returned")
        c.press(Key.escape)
        c.press(Key.escape)
    }

    scenario("system dictionary: explicit selection adapts uchisokone; forced commit does not", engine: system) {
        c in
        // 1. Explicit selection + Enter adapts within the session.
        c.type("uchisokone")
        expect(c.press(Key.space), true, "Space converts uchisokone")
        expect(c.client.markedString != "うち損ね", true, "baseline is not うち損ね before adaptation")
        expect(selectConvertedSurface(c, targetMarked: "うち損ね"), true, "found 損ね / うち損ね candidate")
        expect(c.client.markedString, "うち損ね", "selected うち損ね")
        expect(c.press(Key.enter), true, "Enter commits explicit choice")
        expect(c.client.document as String, "うち損ね", "committed うち損ね")

        // Clear document so work context does not confound session adaptation.
        c.client.setDocument("", selected: NSRange(location: 0, length: 0))
        c.client.resetContextReads()
        c.type("uchisokone")
        expect(c.press(Key.space), true, "second Space converts uchisokone")
        expect(c.client.contextReads, 0, "empty document needs no attributedSubstring call")
        expect(c.client.markedString, "うち損ね", "session adaptation promotes うち損ね to #1")
        c.press(Key.escape)
        c.press(Key.escape)

        // 2. Forced commitComposition does NOT adapt in a fresh session.
        let forced = Context(engine: system)
        forced.type("uchisokone")
        expect(forced.press(Key.space), true, "Space converts uchisokone in forced-commit session")
        expect(
            selectConvertedSurface(forced, targetMarked: "うち損ね"), true,
            "found うち損ね before forced commit")
        forced.controller.commitComposition(forced.client)
        expect(forced.client.document as String, "うち損ね", "forced commit inserts displayed text")
        forced.client.setDocument("", selected: NSRange(location: 0, length: 0))
        forced.type("uchisokone")
        expect(forced.press(Key.space), true, "re-converting after forced commit")
        expect(
            forced.client.markedString != "うち損ね", true,
            "forced commitComposition did not adapt uchisokone")
        forced.press(Key.escape)
        forced.press(Key.escape)
    }

    scenario("system dictionary: Secure Event Input blocks reads, clears context and adaptation, and restores cleanly", engine: system) {
        _ in
        // Exercise ephemeral M3-A work context + session adaptation specifically
        // (M4 persistent personal learning has its own dedicated Secure Event Input test below).
        SohInputController.defaultFeatures =
            SOH_FEATURE_WORK_CONTEXT | SOH_FEATURE_SESSION_ADAPTATION
        let c = Context(engine: system)
        // Prime both work context and explicit-selection adaptation while non-secure.
        c.type("uchisokone")
        expect(c.press(Key.space), true, "prime uchisokone")
        expect(selectConvertedSurface(c, targetMarked: "うち損ね"), true, "select うち損ね")
        expect(c.press(Key.enter), true, "commit explicit adaptation")

        let relevant = "キーボードで文字を打つ練習"
        c.client.setDocument(
            relevant, selected: NSRange(location: (relevant as NSString).length, length: 0))
        c.type("utteiru")
        expect(c.press(Key.space), true, "prime work context")
        expect(c.client.markedString, "打っている", "work context active before secure input")
        c.press(Key.escape)
        c.press(Key.escape)

        // Enable Secure Event Input: attributedSubstring must NOT be called,
        // context & adaptation must be cleared, baseline returned.
        SohInputController.isSecureEventInputEnabled = { true }
        c.client.resetContextReads()
        c.type("utteiru")
        expect(c.press(Key.space), true, "Space converts utteiru during secure input")
        expect(c.client.contextReads, 0, "attributedSubstring NOT called during secure input")
        expect(c.client.markedString, "売っている", "baseline 売っている returned during secure input")
        c.press(Key.escape)
        c.press(Key.escape)

        c.type("uchisokone")
        expect(c.press(Key.space), true, "Space converts uchisokone during secure input")
        expect(c.client.contextReads, 0, "still zero attributedSubstring calls")
        expect(c.client.markedString != "うち損ね", true, "adaptation cleared during secure input")
        c.press(Key.escape)
        c.press(Key.escape)

        // Restore Secure Event Input to false: features re-enable cleanly,
        // while previously cleared adaptation stays cleared.
        SohInputController.isSecureEventInputEnabled = { false }
        c.client.resetContextReads()
        c.type("utteiru")
        expect(c.press(Key.space), true, "Space converts utteiru after leaving secure input")
        expect(c.client.contextReads, 1, "context read resumes after leaving secure input")
        expect(c.client.markedString, "打っている", "work context active again after restoring false")
        c.press(Key.escape)
        c.press(Key.escape)

        c.client.setDocument("", selected: NSRange(location: 0, length: 0))
        c.type("uchisokone")
        expect(c.press(Key.space), true, "check cleared adaptation stays cleared")
        expect(
            c.client.markedString != "うち損ね", true,
            "adaptation cleared during secure input does not reappear")
        c.press(Key.escape)
        c.press(Key.escape)
    }

    var ranLocalLm = false
    var loadedLmForM4: CoreLm? = nil
    if let lmPath = ProcessInfo.processInfo.environment["SOH_TEST_LM"] {
        ranLocalLm = true
        let loadedLm = CoreLm(modelPath: lmPath)
        if loadedLm.isUsable { loadedLmForM4 = loadedLm }
        print(
            "     (local LM: \(loadedLm.label.text), opened in \(loadedLm.loadMilliseconds) ms; not a measurement)"
        )

        scenario("local LM: CoreLm opens, exposes ASCII label, frees cleanly, and CoreLmStore loads asynchronously") {
            _ in
            expect(loadedLm.status, SOH_STATUS_OK, "soh_lm_open succeeds on system.sohlm")
            expect(loadedLm.isUsable, true, "CoreLm is usable")
            expect(!loadedLm.label.text.isEmpty, true, "LmLabel is non-empty")
            expect(loadedLm.label.text.unicodeScalars.allSatisfy(\.isASCII), true, "LmLabel is ASCII")
            expect(loadedLm.label.text.contains("?"), false, "LmLabel has no sanitized characters")

            // Test CoreLmStore background load (non-blocking) and repeat call idempotency.
            let store = CoreLmStore()
            store.startBackgroundLoad(modelPath: lmPath)
            store.startBackgroundLoad(modelPath: "/nonexistent/ignored.sohlm")
            let deadline = Date().addingTimeInterval(10)
            while store.current == nil && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.005)
            }
            expect(store.current?.isUsable, true, "CoreLmStore published usable CoreLm in background")
            expect(store.current?.label.text, loadedLm.label.text, "store model label matches")

            // Dropping the host's CoreLm reference while a session holds it stays valid (soh_lm_free).
            let session = CoreSession(engine: system)
            _ = session.setFeatures(SOH_FEATURE_LM_RERANK)
            do {
                let transient = CoreLm(modelPath: lmPath)
                expect(transient.isUsable, true, "transient CoreLm opened")
                if case .failure(let f) = session.setLm(transient) {
                    expect(f.status, SOH_STATUS_OK, "attach transient CoreLm")
                } else {
                    expect(true, true, "attach transient CoreLm")
                }
            }
            // transient is freed here; session must still convert cleanly.
            for scalar in "koukadeta".unicodeScalars {
                _ = session.handleKey(
                    SohKeyEvent(kind: SOH_KEY_CHAR, codepoint: scalar.value, modifiers: 0))
            }
            let converted = session.handleKey(
                SohKeyEvent(kind: SOH_KEY_SPACE, codepoint: 0, modifiers: 0))
            expect(
                (try? converted.get())?.preedit, "効果出た",
                "session keeps LM alive after host releases its CoreLm handle")
        }

        if loadedLm.isUsable {
            scenario("local LM: nil fallback, then reranking koukadeta and hayakuikanakya via controller", engine: system) {
                c in
                // 1. Before LM finishes loading (nil): immediate fallback, no blocking.
                c.controller.lmProvider = { nil }
                c.type("koukadeta")
                expect(c.press(Key.space), true, "Space converts koukadeta with nil LM")
                let baselineKoukadeta = c.client.markedString
                expect(!baselineKoukadeta.isEmpty, true, "nil LM produces immediate fallback conversion")
                c.press(Key.escape)
                c.press(Key.escape)

                c.type("hayakuikanakya")
                expect(c.press(Key.space), true, "Space converts hayakuikanakya with nil LM")
                let baselineHayaku = c.client.markedString
                expect(!baselineHayaku.isEmpty, true, "nil LM produces immediate fallback for hayakuikanakya")
                c.press(Key.escape)
                c.press(Key.escape)

                // 2. Once LM is ready, controller attaches it on next conversion trigger.
                c.controller.lmProvider = { loadedLm }
                c.type("koukadeta")
                expect(c.press(Key.space), true, "Space converts koukadeta with LM attached")
                expect(c.client.markedString, "効果出た", "LM reranks koukadeta to 効果出た")
                c.press(Key.escape)
                c.press(Key.escape)

                c.type("hayakuikanakya")
                expect(c.press(Key.space), true, "Space converts hayakuikanakya with LM attached")
                expect(c.client.markedString, "早く行かなきゃ", "LM reranks hayakuikanakya to 早く行かなきゃ")
                c.press(Key.escape)
                c.press(Key.escape)

                // 3. New controller created when LM is already ready attaches it in init!.
                SohInputController.defaultLmProvider = { loadedLm }
                let eager = Context(engine: system)
                eager.type("koukadeta")
                expect(eager.press(Key.space), true, "eagerly attached LM converts koukadeta")
                expect(eager.client.markedString, "効果出た", "init! attached ready LM")
                eager.press(Key.escape)
                eager.press(Key.escape)
                _ = baselineHayaku
            }

            scenario("local LM: late arrival during CONVERTING leaves open candidate list and order frozen", engine: system) {
                c in
                var available: CoreLm? = nil
                c.controller.lmProvider = { available }

                c.type("koukadeta")
                expect(c.press(Key.space), true, "start conversion before LM arrives")
                expect(c.press(Key.space), true, "open candidate list while LM is still nil")
                let openMarked = c.client.markedString
                let openRows = CandidatePanel.shown?.rows ?? []
                let openTotal = CandidatePanel.shown?.total ?? 0
                let openSelected = CandidatePanel.shown?.selectedIndex ?? -1
                expect(!openRows.isEmpty, true, "candidate list is open")

                // Simulate background LM finishing while the user is choosing a candidate.
                available = loadedLm
                expect(c.press(Key.down), true, "Down moves candidate after late LM arrival")
                expect(c.press(Key.up), true, "Up returns to prior candidate")
                expect(CandidatePanel.shown?.rows ?? [], openRows, "open candidate rows unchanged")
                expect(CandidatePanel.shown?.total ?? -1, openTotal, "open candidate total unchanged")
                expect(
                    CandidatePanel.shown?.selectedIndex ?? -2, openSelected,
                    "open candidate selection index unchanged")
                expect(c.client.markedString, openMarked, "displayed conversion unchanged while converting")

                // End conversion, then start a new one: the newly arrived LM takes effect now.
                c.press(Key.escape)
                c.press(Key.escape)
                c.type("koukadeta")
                expect(c.press(Key.space), true, "next conversion picks up newly loaded LM")
                expect(c.client.markedString, "効果出た", "subsequent conversion uses LM")
                c.press(Key.escape)
                c.press(Key.escape)
            }

            scenario("local LM: Secure Event Input detaches LM and restores it cleanly afterwards", engine: system) {
                c in
                // Measure baseline without LM first.
                c.controller.lmProvider = { nil }
                c.type("koukadeta")
                expect(c.press(Key.space), true, "baseline koukadeta")
                let baselineKoukadeta = c.client.markedString
                c.press(Key.escape)
                c.press(Key.escape)

                c.type("hayakuikanakya")
                expect(c.press(Key.space), true, "baseline hayakuikanakya")
                let baselineHayaku = c.client.markedString
                c.press(Key.escape)
                c.press(Key.escape)

                // Attach LM in normal mode.
                c.controller.lmProvider = { loadedLm }
                c.type("koukadeta")
                expect(c.press(Key.space), true, "LM active before secure input")
                expect(c.client.markedString, "効果出た", "LM produces 効果出た before secure input")
                c.press(Key.escape)
                c.press(Key.escape)

                // Enter Secure Event Input: LM must be disabled & detached.
                SohInputController.isSecureEventInputEnabled = { true }
                c.client.resetContextReads()
                c.type("koukadeta")
                expect(c.press(Key.space), true, "koukadeta converts under secure input")
                expect(c.client.contextReads, 0, "no context read under secure input")
                expect(
                    c.client.markedString, baselineKoukadeta,
                    "secure input disables and detaches LM for koukadeta")
                c.press(Key.escape)
                c.press(Key.escape)

                c.type("hayakuikanakya")
                expect(c.press(Key.space), true, "hayakuikanakya converts under secure input")
                expect(
                    c.client.markedString, baselineHayaku,
                    "secure input disables and detaches LM for hayakuikanakya")
                c.press(Key.escape)
                c.press(Key.escape)

                // Leave Secure Event Input: features & LM re-attach on next conversion.
                SohInputController.isSecureEventInputEnabled = { false }
                c.type("koukadeta")
                expect(c.press(Key.space), true, "koukadeta converts after leaving secure input")
                expect(c.client.markedString, "効果出た", "LM re-attached for koukadeta")
                c.press(Key.escape)
                c.press(Key.escape)

                c.type("hayakuikanakya")
                expect(c.press(Key.space), true, "hayakuikanakya converts after leaving secure input")
                expect(c.client.markedString, "早く行かなきゃ", "LM re-attached for hayakuikanakya")
                c.press(Key.escape)
                c.press(Key.escape)
            }
        }
    } else {
        print("     (no local LM was given; its scenarios were not run)")
    }

    scenario("personal learning: cross-controller miraikouseki persists to 0600 file while preserving kousekiwonokosu", engine: system) {
        _ in
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent(
            "soh-harness-m4-\(ProcessInfo.processInfo.processIdentifier)-\(UUID().uuidString)")
        let filePath = tempDir.appendingPathComponent("learning.sohlearn").path
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let store1 = makeEphemeralLearnerStore(storagePath: filePath, debounceSeconds: 60)
        Diagnostics.learnerLoaded(store1.learner, enabled: store1.isEnabled)
        SohInputController.defaultLearnerStoreProvider = { store1 }
        SohInputController.defaultLmProvider = { loadedLmForM4 }

        // Controller A: baseline kousekiwonokosu is 功績を残す; learn 未来｜鉱石 via explicit choice + Enter.
        let controllerA = Context(engine: system)
        controllerA.type("kousekiwonokosu")
        expect(controllerA.press(Key.space), true, "baseline kousekiwonokosu converts")
        expect(controllerA.client.markedString, "功績を残す", "baseline kousekiwonokosu is 功績を残す")
        controllerA.press(Key.escape)
        controllerA.press(Key.escape)

        controllerA.type("miraikouseki")
        expect(controllerA.press(Key.space), true, "baseline miraikouseki converts")
        expect(
            selectConvertedSurface(controllerA, targetMarked: "未来鉱石"), true,
            "found 鉱石 candidate for 未来｜鉱石")
        expect(controllerA.client.markedString, "未来鉱石", "selected 未来鉱石")
        expect(controllerA.press(Key.enter), true, "Enter commits explicit choice 未来鉱石")
        expect(controllerA.client.document as String, "未来鉱石", "committed 未来鉱石")

        let statsAfterLearn = (try? store1.learner.stats().get()) ?? .empty
        expect(
            statsAfterLearn.unigramCount, 0,
            "second-segment pair choice does not pollute unigram table")
        expect(statsAfterLearn.pairCount >= 1, true, "learned context pair recorded")
        expect(statsAfterLearn.revision > 0, true, "learner revision incremented")

        // New Controller B (simulating ABC <-> Soh switch recreating IMKInputController):
        let controllerB = Context(engine: system)
        controllerB.type("miraikouseki")
        expect(controllerB.press(Key.space), true, "Controller B converts miraikouseki")
        expect(
            controllerB.client.markedString, "未来鉱石",
            "new controller promotes 未来鉱石 to #1 across controllers (even with real dict + LM)")
        controllerB.press(Key.escape)
        controllerB.press(Key.escape)

        controllerB.type("kousekiwonokosu")
        expect(controllerB.press(Key.space), true, "Controller B converts kousekiwonokosu")
        expect(
            controllerB.client.markedString, "功績を残す",
            "kousekiwonokosu preserves 功績を残す at #1 without regression")
        controllerB.press(Key.escape)
        controllerB.press(Key.escape)

        // Disk persistence round-trip: flush -> check 0700 dir / 0600 file -> reload into new CoreLearnerStore.
        store1.flushPendingSaveSync()
        expect(FileManager.default.fileExists(atPath: filePath), true, "learning.sohlearn written to disk")
        let fileAttrs = try? FileManager.default.attributesOfItem(atPath: filePath)
        let fileMode = (fileAttrs?[.posixPermissions] as? Int).map { $0 & 0o777 }
        expect(fileMode, 0o600, "learning.sohlearn permissions are 0600")
        let dirAttrs = try? FileManager.default.attributesOfItem(atPath: tempDir.path)
        let dirMode = (dirAttrs?[.posixPermissions] as? Int).map { $0 & 0o777 }
        expect(dirMode, 0o700, "parent directory permissions are 0700")

        let store2 = makeEphemeralLearnerStore(storagePath: filePath, debounceSeconds: 60)
        Diagnostics.learnerLoaded(store2.learner, enabled: store2.isEnabled)
        expect(store2.learner.source == .file, true, "reloaded store opened from disk file")
        expect(store2.learner.fileStatus, SOH_STATUS_OK, "reloaded store fileStatus is OK")
        let reloadedStats = (try? store2.learner.stats().get()) ?? .empty
        expect(reloadedStats.pairCount >= 1, true, "reloaded store contains learned pair")

        SohInputController.defaultLearnerStoreProvider = { store2 }
        let controllerC = Context(engine: system)
        controllerC.type("miraikouseki")
        expect(controllerC.press(Key.space), true, "Controller C converts miraikouseki after reload")
        expect(controllerC.client.markedString, "未来鉱石", "未来鉱石 restored from persisted .sohlearn")
        controllerC.press(Key.escape)
        controllerC.press(Key.escape)

        controllerC.type("kousekiwonokosu")
        expect(controllerC.press(Key.space), true, "Controller C converts kousekiwonokosu after reload")
        expect(controllerC.client.markedString, "功績を残す", "功績を残す preserved after reload")
        controllerC.press(Key.escape)
        controllerC.press(Key.escape)

        // resetAll() clears both memory and disk file.
        store2.resetAll()
        store2.flushPendingSaveSync()
        let resetStats = (try? store2.learner.stats().get()) ?? .empty
        expect(resetStats.unigramCount, 0, "resetAll cleared unigrams")
        expect(resetStats.pairCount, 0, "resetAll cleared pairs")
        expect(
            FileManager.default.fileExists(atPath: filePath), false,
            "resetAll deleted learning.sohlearn from disk")

        let controllerD = Context(engine: system)
        controllerD.type("miraikouseki")
        expect(controllerD.press(Key.space), true, "miraikouseki after resetAll")
        expect(
            controllerD.client.markedString != "未来鉱石", true,
            "resetAll returned miraikouseki to baseline")
        controllerD.press(Key.escape)
        controllerD.press(Key.escape)
    }

    scenario("personal learning: IMKit menu controls toggle, forget-last, reset-all, and stay frozen during CONVERTING", engine: system) {
        _ in
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent(
            "soh-harness-m4-menu-\(ProcessInfo.processInfo.processIdentifier)-\(UUID().uuidString)")
        let filePath = tempDir.appendingPathComponent("learning.sohlearn").path
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let store = makeEphemeralLearnerStore(storagePath: filePath, debounceSeconds: 60)
        SohInputController.defaultLearnerStoreProvider = { store }
        SohInputController.defaultLmProvider = { loadedLmForM4 }

        // Learn 未来鉱石 in Controller A.
        let a = Context(engine: system)
        let initialMenu = a.controller.menu()!
        expect(initialMenu.items.count, 3, "menu exposes 3 personal learning items")
        expect(initialMenu.items[0].title, "個人学習を有効にする", "menu item 0 title")
        expect(initialMenu.items[0].state, NSControl.StateValue.on, "menu toggle starts ON")
        expect(initialMenu.items[1].title, "直前の学習を取り消す", "menu item 1 title")
        expect(initialMenu.items[2].title, "個人学習をすべてリセット", "menu item 2 title")

        a.type("miraikouseki")
        expect(a.press(Key.space), true, "convert miraikouseki")
        expect(selectConvertedSurface(a, targetMarked: "未来鉱石"), true, "select 未来鉱石")
        expect(a.press(Key.enter), true, "commit 未来鉱石")

        @MainActor
        func invokeMenuItem(_ controller: SohInputController, at index: Int) {
            let item = controller.menu().items[index]
            expect(item.target === controller, true, "menu item \(index) targets controller")
            guard let action = item.action else {
                expect(false, true, "menu item \(index) has action")
                return
            }
            expect(
                controller.responds(to: action), true,
                "controller responds to menu item \(index) action")
            controller.doCommand(by: action, command: [kIMKCommandMenuItemName: item])
        }

        // Controller B: toggle OFF via menu -> next conversion ignores personal learning.
        let b = Context(engine: system)
        invokeMenuItem(b.controller, at: 0)
        expect(store.isEnabled, false, "menu toggle turned personal learning OFF")
        expect(b.controller.menu().items[0].state, NSControl.StateValue.off, "menu item reflects OFF")
        b.type("miraikouseki")
        expect(b.press(Key.space), true, "convert with personal learning OFF")
        expect(b.client.markedString != "未来鉱石", true, "OFF suppresses personal learning")
        b.press(Key.escape)
        b.press(Key.escape)

        // Toggle back ON via menu -> 未来鉱石 returns.
        invokeMenuItem(b.controller, at: 0)
        expect(store.isEnabled, true, "menu toggle turned personal learning ON")
        expect(b.controller.menu().items[0].state, NSControl.StateValue.on, "menu item reflects ON")
        b.type("miraikouseki")
        expect(b.press(Key.space), true, "convert with personal learning back ON")
        expect(b.client.markedString, "未来鉱石", "ON restores learned 未来鉱石")

        // While CONVERTING with candidate list open, menu actions must NOT mutate open list.
        expect(b.press(Key.space), true, "open candidate list")
        let openMarked = b.client.markedString
        let openRows = CandidatePanel.shown?.rows ?? []
        let openTotal = CandidatePanel.shown?.total ?? 0
        let openSelected = CandidatePanel.shown?.selectedIndex ?? -1
        expect(!openRows.isEmpty, true, "candidate list open")

        invokeMenuItem(b.controller, at: 0)
        invokeMenuItem(b.controller, at: 1)
        invokeMenuItem(b.controller, at: 0)
        expect(b.press(Key.down), true, "Down works after menu actions during CONVERTING")
        expect(b.press(Key.up), true, "Up returns to prior row")
        expect(CandidatePanel.shown?.rows ?? [], openRows, "open candidate rows frozen during CONVERTING")
        expect(CandidatePanel.shown?.total ?? -1, openTotal, "open candidate total frozen")
        expect(CandidatePanel.shown?.selectedIndex ?? -2, openSelected, "selection index frozen")
        expect(b.client.markedString, openMarked, "displayed preedit frozen during CONVERTING")

        // After ending conversion, forgetLastLearning took effect on subsequent conversion.
        b.press(Key.escape)
        b.press(Key.escape)
        let cAfterForget = Context(engine: system)
        cAfterForget.type("miraikouseki")
        expect(cAfterForget.press(Key.space), true, "convert after forgetLastLearning")
        expect(
            cAfterForget.client.markedString != "未来鉱石", true,
            "forgetLastLearning undid 未来鉱石 for next conversion")
        cAfterForget.press(Key.escape)
        cAfterForget.press(Key.escape)

        // Re-learn, flush to disk, then invoke resetAllLearning via menu.
        cAfterForget.type("miraikouseki")
        expect(cAfterForget.press(Key.space), true, "re-convert miraikouseki")
        expect(selectConvertedSurface(cAfterForget, targetMarked: "未来鉱石"), true, "re-select 未来鉱石")
        expect(cAfterForget.press(Key.enter), true, "re-commit 未来鉱石")
        store.flushPendingSaveSync()
        expect(FileManager.default.fileExists(atPath: filePath), true, "file exists before menu reset")

        invokeMenuItem(cAfterForget.controller, at: 2)
        store.flushPendingSaveSync()
        let postMenuReset = (try? store.learner.stats().get()) ?? .empty
        expect(postMenuReset.unigramCount, 0, "menu reset cleared unigrams")
        expect(postMenuReset.pairCount, 0, "menu reset cleared pairs")
        expect(
            FileManager.default.fileExists(atPath: filePath), false,
            "menu reset deleted learning.sohlearn from disk")
    }

    scenario("personal learning: Secure Event Input blocks both reads and writes and restores cleanly", engine: system) {
        _ in
        let store = makeEphemeralLearnerStore(storagePath: nil, debounceSeconds: 60)
        SohInputController.defaultLearnerStoreProvider = { store }
        SohInputController.defaultLmProvider = { loadedLmForM4 }

        // Learn 未来鉱石 in normal mode.
        let a = Context(engine: system)
        a.type("miraikouseki")
        expect(a.press(Key.space), true, "convert miraikouseki in normal mode")
        expect(selectConvertedSurface(a, targetMarked: "未来鉱石"), true, "select 未来鉱石")
        expect(a.press(Key.enter), true, "commit 未来鉱石")
        let revBeforeSecure = ((try? store.learner.stats().get()) ?? .empty).revision
        expect(revBeforeSecure > 0, true, "learned in normal mode")

        let b = Context(engine: system)
        b.type("miraikouseki")
        expect(b.press(Key.space), true, "verify learned before secure input")
        expect(b.client.markedString, "未来鉱石", "未来鉱石 active before secure input")
        b.press(Key.escape)
        b.press(Key.escape)

        // Enter Secure Event Input: reading AND writing personal learning must be blocked.
        SohInputController.isSecureEventInputEnabled = { true }
        b.type("miraikouseki")
        expect(b.press(Key.space), true, "convert miraikouseki under secure input")
        expect(
            b.client.markedString != "未来鉱石", true,
            "secure input detaches personal learning (read blocked)")
        b.press(Key.escape)
        b.press(Key.escape)

        // Attempt explicit selection + Enter under Secure Event Input: learner revision MUST NOT change.
        b.type("uchisokone")
        expect(b.press(Key.space), true, "convert uchisokone under secure input")
        expect(selectConvertedSurface(b, targetMarked: "うち損ね"), true, "select うち損ね under secure input")
        expect(b.press(Key.enter), true, "commit うち損ね under secure input")
        let revDuringSecure = ((try? store.learner.stats().get()) ?? .empty).revision
        expect(
            revDuringSecure, revBeforeSecure,
            "secure input completely blocks writes to personal learner")

        // Leave Secure Event Input: prior persistent learning resumes, secure choice was never learned.
        SohInputController.isSecureEventInputEnabled = { false }
        b.client.setDocument("", selected: NSRange(location: 0, length: 0))
        b.type("miraikouseki")
        expect(b.press(Key.space), true, "convert miraikouseki after leaving secure input")
        expect(b.client.markedString, "未来鉱石", "prior personal learning re-attached after secure input")
        b.press(Key.escape)
        b.press(Key.escape)

        let cAfterSecure = Context(engine: system)
        cAfterSecure.type("uchisokone")
        expect(cAfterSecure.press(Key.space), true, "convert uchisokone after leaving secure input")
        expect(
            cAfterSecure.client.markedString != "うち損ね", true,
            "explicit selection made during secure input was never recorded")
        cAfterSecure.press(Key.escape)
        cAfterSecure.press(Key.escape)
    }

    scenario("v0.3.3 host lifecycle: resize key classification, deactivate context isolation, mid-converting toggle OFF, and ResetAll clears M3", engine: system) {
        _ in
        // 1. KeyTranslation.isSegmentResizeKey matches Shift+Left/Right and Ctrl+I/O only.
        func isResize(_ event: NSEvent) -> Bool {
            KeyTranslation.isSegmentResizeKey(KeyTranslation.keyEvents(from: event)[0])
        }
        expect(isResize(Key.shiftLeft), true, "Shift+Left is resize")
        expect(isResize(Key.shiftRight), true, "Shift+Right is resize")
        expect(isResize(keyDown("\u{09}", ignoringModifiers: "i", keyCode: kVK_ANSI_I, flags: .control)), true, "Ctrl+I is resize")
        expect(isResize(keyDown("\u{0F}", ignoringModifiers: "o", keyCode: kVK_ANSI_O, flags: .control)), true, "Ctrl+O is resize")
        expect(isResize(Key.left), false, "plain Left is not resize")
        expect(isResize(Key.space), false, "Space is not resize")

        // 2. deactivateServer clears WorkContext so a reused controller with nil surrounding
        //    text never leaks Field 1's work context into Field 2.
        let c = Context(engine: system)
        let relevant = "キーボードで文字を打つ練習"
        c.client.setDocument(
            relevant, selected: NSRange(location: (relevant as NSString).length, length: 0))
        c.type("utteiru")
        expect(c.press(Key.space), true, "prime WorkContext in field 1")
        expect(c.client.markedString, "打っている", "field 1 sees 打っている")
        c.controller.deactivateServer(c.client)
        c.client.returnNilForAttributedSubstring = true
        c.type("utteiru")
        expect(c.press(Key.space), true, "convert in field 2 with nil attributedSubstring")
        expect(
            c.client.markedString, "売っている",
            "deactivateServer cleared WorkContext before field 2")
        c.press(Key.escape)
        c.press(Key.escape)

        // 3. Toggling Personal Learning OFF while CONVERTING keeps the open list frozen
        //    AND prevents Enter from recording a new personal-learning entry.
        let store = makeEphemeralLearnerStore(storagePath: nil, debounceSeconds: 60)
        SohInputController.defaultLearnerStoreProvider = { store }
        let m = Context(engine: system)
        m.type("miraikouseki")
        expect(m.press(Key.space), true, "start converting miraikouseki")
        expect(selectConvertedSurface(m, targetMarked: "未来鉱石"), true, "select 未来鉱石")
        let revBefore = ((try? store.learner.stats().get()) ?? .empty).revision
        let rowsBefore = CandidatePanel.shown?.rows ?? []
        m.controller.togglePersonalLearning(nil)
        expect(store.isEnabled, false, "personal learning toggled OFF mid-converting")
        expect(CandidatePanel.shown?.rows ?? [], rowsBefore, "open candidate list stayed frozen")
        expect(m.press(Key.enter), true, "Enter commits after mid-converting OFF toggle")
        let revAfter = ((try? store.learner.stats().get()) ?? .empty).revision
        expect(revAfter, revBefore, "Enter did NOT record to learner after mid-converting OFF toggle")

        // 4. resetAllLearning clears in-memory M3 session adaptation as well as M4.
        let r = Context(engine: system)
        r.type("uchisokone")
        expect(r.press(Key.space), true, "convert uchisokone")
        expect(selectConvertedSurface(r, targetMarked: "うち損ね"), true, "select うち損ね")
        expect(r.press(Key.enter), true, "commit explicit adaptation")
        r.client.setDocument("", selected: NSRange(location: 0, length: 0))
        r.controller.resetAllLearning(nil)
        r.type("uchisokone")
        expect(r.press(Key.space), true, "convert uchisokone after resetAllLearning")
        expect(
            r.client.markedString != "うち損ね", true,
            "resetAllLearning cleared active session M3 adaptation immediately")
        r.press(Key.escape)
        r.press(Key.escape)
    }

    if let loadedLmForDirect = loadedLmForM4 {
        scenario(
            "system dictionary + LM: Direct-mode digit & English left-context survives mode switch and respects mid-session Secure Input"
        ) { _ in
            SohInputController.defaultLmProvider = { loadedLmForDirect }
            SohInputController.isSecureEventInputEnabled = { false }
            let c = Context(engine: system)
            c.controller.ownClient = c.client
            c.client.returnNilForAttributedSubstring = true

            // Direct("2") -> Hiragana("shuukan") => "週間" (2週間)
            expect(c.press(Key.eisu), true, "switch to Soh 英数")
            expect(c.press(keyDown("2", keyCode: kVK_ANSI_2)), false, "Direct mode passes '2' through to client")
            expect(c.press(Key.kana), true, "switch back to Soh かな")
            c.type("shuukan")
            expect(c.press(Key.space), true, "convert shuukan after Direct '2'")
            expect(c.client.markedString, "週間", "Direct '2' left context steers shuukan to 週間")
            c.press(Key.escape)
            c.press(Key.escape)

            // Direct("main") -> Hiragana("nioitsuite") => "に追いついて" (mainに追いついて)
            expect(c.press(Key.eisu), true, "switch to Soh 英数 for main")
            for (ch, code) in [("m", kVK_ANSI_M), ("a", kVK_ANSI_A), ("i", kVK_ANSI_I), ("n", kVK_ANSI_N)] {
                expect(c.press(keyDown(ch, keyCode: code)), false, "Direct passes '\(ch)' through")
            }
            expect(c.press(Key.kana), true, "switch back to Soh かな after main")
            c.type("nioitsuite")
            expect(c.press(Key.space), true, "convert nioitsuite after Direct 'main'")
            expect(c.client.markedString, "に追いついて", "Direct 'main' left context steers nioitsuite to に追いついて")
            c.press(Key.escape)
            c.press(Key.escape)

            // Mid-session Secure Event Input (no activateServer!) in Direct mode MUST block capture.
            expect(c.press(Key.eisu), true, "switch to Soh 英数 before secure input")
            SohInputController.isSecureEventInputEnabled = { true }
            expect(c.press(keyDown("2", keyCode: kVK_ANSI_2)), false, "Direct passes '2' during secure input without recording")
            SohInputController.isSecureEventInputEnabled = { false }
            expect(c.press(Key.kana), true, "switch back to Soh かな after secure input")
            c.type("shuukan")
            expect(c.press(Key.space), true, "convert shuukan after secure input")
            expect(
                c.client.markedString, "習慣",
                "secure-field Direct '2' was never recorded into recent_committed -> stateless 習慣")
            c.press(Key.escape)
            c.press(Key.escape)

            // Leaving Secure Event Input without activateServer MUST re-enable Direct-mode
            // recent_committed immediately on subsequent Direct keystrokes.
            expect(c.press(Key.eisu), true, "switch to Soh 英数 before second secure round-trip")
            SohInputController.isSecureEventInputEnabled = { true }
            expect(c.press(keyDown("9", keyCode: kVK_ANSI_9)), false, "Direct passes '9' during secure input")
            SohInputController.isSecureEventInputEnabled = { false }
            expect(c.press(keyDown("2", keyCode: kVK_ANSI_2)), false, "Direct '2' after leaving secure input (no activateServer) resumes capture")
            expect(c.press(Key.kana), true, "switch back to Soh かな")
            c.type("shuukan")
            expect(c.press(Key.space), true, "convert shuukan after post-secure Direct '2'")
            expect(
                c.client.markedString, "週間",
                "Direct-mode recent_committed recovered without activateServer -> 週間")
            c.press(Key.escape)
            c.press(Key.escape)
        }
    }

    scenario("system dictionary: privacy check confirms zero surrounding or user text in OSLogStore") {
        _ in
        guard let messages = allHostLogMessages(since: privacyStart) else {
            expect(false, true, "this process can read its own OSLogStore entries")
            return
        }
        expect(!messages.isEmpty, true, "captured host log entries during M3/M4 scenarios")
        expect(
            messages.contains(where: { $0.hasPrefix("features set ") }), true,
            "features set log entries were emitted")
        expect(
            messages.contains(where: { $0.hasPrefix("learner loaded ") }), true,
            "learner loaded log entry was emitted with counts and status only")
        expect(
            messages.contains(where: { $0.hasPrefix("learner saved ") }), true,
            "learner saved log entry was emitted with counts and status only")
        expect(
            messages.contains(where: { $0.hasPrefix("learner control ") }), true,
            "learner control log entry was emitted with action and status only")
        if ranLocalLm {
            expect(
                messages.contains(where: { $0.hasPrefix("lm loaded ") }), true,
                "lm loaded log entry was emitted with label and timing only")
        }
        let forbidden = [
            "キーボード", "文字", "打つ", "練習", "打って", "売って",
            "昨日", "晴れて", "気持ち", "うち損ね", "損ね",
            "うっている", "うちそこね", "utteiru", "uchisokone",
            "効果", "出た", "こうか", "早く", "行かなきゃ", "はやく",
            "koukadeta", "hayakuikanakya",
            "未来", "鉱石", "功績", "残す", "みらい", "こうせき",
            "miraikouseki", "kousekiwonokosu",
            "週間", "習慣", "追いついて", "臭い付いて", "shuukan", "nioitsuite",
        ]
        var leaked = 0
        for message in messages {
            for secret in forbidden where message.contains(secret) {
                leaked += 1
            }
        }
        expect(leaked, 0, "zero surrounding-text, learned-word, or user-text substrings leaked into logs")
    }
}

@MainActor
func runDrawing() {
    // What the list draws, read back from an off-screen rendering at the
    // rectangles the view itself lays out.
    scenario("candidate drawing: numbers, hairlines and the selection band") { _ in
        let model = CandidateListModel(
            rows: ["漢字", "感じ", "幹事", "かんじ"], firstIndex: 0, selectedIndex: 0, total: 4)
        let glass = CandidateListView()
        glass.surface = .glass
        glass.model = model
        glass.frame = NSRect(origin: .zero, size: glass.preferredSize())
        guard let onGlass = Rendering(glass) else {
            expect(false, true, "rendering")
            return
        }
        for row in 0..<4 {
            expect(onGlass.touched(in: glass.numberRect(row)) > 0, true, "number \(row + 1) is drawn")
            expect(onGlass.touched(in: glass.textRect(row)) > 0, true, "text \(row + 1) is drawn")
        }
        // The right end of a row has no text: only a hairline or the band
        // can be there.
        func rightEnd(_ rect: NSRect) -> NSRect {
            NSRect(x: rect.maxX - 16, y: rect.minY, width: 12, height: rect.height)
        }
        let hairline = rightEnd(glass.separatorRect(below: 2).insetBy(dx: 0, dy: -1))
        expect(onGlass.touched(in: hairline) > 0, true, "hairline between rows 3 and 4")
        expect(
            onGlass.touched(in: hairline.offsetBy(dx: 0, dy: -8)), 0,
            "nothing just above the hairline")
        expect(
            onGlass.touched(in: rightEnd(glass.separatorRect(below: 3).insetBy(dx: 0, dy: -1))), 0,
            "no hairline under the last row")

        let band = glass.selectionRect(0)
        let inBand = NSPoint(x: band.maxX - 8, y: band.midY)
        let sameSpotBelow = NSPoint(x: inBand.x, y: glass.selectionRect(2).midY)
        expect(onGlass.alpha(inBand) > 0, true, "the selected row has a band")
        expect(onGlass.alpha(inBand) < 255, true, "the band on glass is translucent")
        expect(onGlass.alpha(sameSpotBelow), 0, "other rows have none")
        expect(
            onGlass.alpha(NSPoint(x: 1, y: band.midY)), 0,
            "the band leaves a margin at the edge")

        let opaque = CandidateListView()
        opaque.surface = .opaque
        opaque.model = model
        opaque.frame = glass.frame
        guard let onOpaque = Rendering(opaque) else {
            expect(false, true, "rendering")
            return
        }
        expect(onOpaque.alpha(inBand), 255, "opaque surface under the band")
        expect(
            onOpaque.pixel(inBand) != onOpaque.pixel(sameSpotBelow), true,
            "the band differs from the plain surface")
        expect(onOpaque.touched(in: opaque.numberRect(3)) > 0, true, "numbers on the opaque surface")

        // The position indicator appears only when there is more than a page.
        // With one page the band of the selected row reaches into that strip,
        // so the strip is looked at beside the other rows.
        let besideOtherRows = glass.scrollerTrackRect().intersection(
            glass.rowRect(1).union(glass.rowRect(3)))
        expect(onGlass.touched(in: besideOtherRows), 0, "no indicator for one page")
        glass.model = CandidateListModel(
            rows: ["漢字", "感じ", "幹事", "かんじ"], firstIndex: 0, selectedIndex: 1, total: 12)
        glass.frame = NSRect(origin: .zero, size: glass.preferredSize())
        expect(
            Rendering(glass).map { $0.touched(in: glass.scrollerTrackRect()) > 0 }, true,
            "indicator when the list is longer than the page")

        glass.model = .empty
        expect(drawnPixels(glass), 0, "nothing drawn for the empty model on glass")
        opaque.model = .empty
        expect(drawnPixels(opaque), 0, "nothing drawn for the empty model on the opaque surface")
    }

    // The surface of the list: glass where the system has it, opaque
    // elsewhere. Built the way CandidatePanel builds it, never shown.
    scenario("candidate surface: opaque fallback draws its own background") { _ in
        let list = CandidateListView()
        let root = CandidateBackdrop.install(list, allowGlass: false)
        expect(root === list, true, "the list is the content itself")
        expect(list.surface == .opaque, true, "opaque surface")
        list.model = CandidateListModel(
            rows: ["漢字", "感じ"], firstIndex: 0, selectedIndex: 0, total: 2)
        list.frame = NSRect(origin: .zero, size: list.preferredSize())
        expect(drawnPixels(list) > list.pixelCount * 9 / 10, true, "background fills the view")
    }

    scenario("candidate surface: on glass the list draws only selection and text") { _ in
        #if compiler(>=6.2)
        guard #available(macOS 26.0, *) else {
            print("     (skipped: this system has no glass effect view)")
            return
        }
        let list = CandidateListView()
        let root = CandidateBackdrop.install(list)
        expect(root is NSGlassEffectView, true, "glass is the content view")
        expect((root as? NSGlassEffectView)?.contentView === list, true, "the list is on the glass")
        expect(list.surface == .glass, true, "glass surface")
        list.model = CandidateListModel(
            rows: ["漢字", "感じ"], firstIndex: 0, selectedIndex: 0, total: 2)
        root.frame = NSRect(origin: .zero, size: list.preferredSize())
        root.layoutSubtreeIfNeeded()
        expect(list.frame.size, root.bounds.size, "the list fills the glass")
        let drawn = drawnPixels(list)
        expect(drawn > 0 && drawn < list.pixelCount / 2, true, "no background of its own")
        list.model = .empty
        expect(list.model.rows, [], "no candidate strings kept")
        expect(drawnPixels(list), 0, "nothing drawn once hidden")
        #else
        print("     (skipped: built without macOS 26 SDK / NSGlassEffectView)")
        #endif
    }

    // The real view, rendered off screen (no window). Hiding the panel sets
    // the empty model; that must leave neither strings nor a drawn list.
    scenario("candidate view: the empty model holds no text and draws nothing") { _ in
        let view = CandidateListView()
        view.model = CandidateListModel(
            rows: ["漢字", "感じ"], firstIndex: 0, selectedIndex: 0, total: 2)
        view.frame = NSRect(origin: .zero, size: view.preferredSize())
        expect(drawnPixels(view) > 0, true, "a list is drawn")
        view.model = .empty
        expect(view.model.rows, [], "no candidate strings kept")
        expect(drawnPixels(view), 0, "nothing drawn at the size of the last list")
        view.frame = NSRect(x: 0, y: 0, width: 1, height: 1)
        expect(drawnPixels(view), 0, "nothing drawn at the hidden size")
    }
}

@MainActor
func runAll() {
    // Before the first controller: a controller asks for the system's input
    // mode and personal learning store when it is created.
    SystemDouble.install()
    SohInputController.defaultLearnerStoreProvider = { makeEphemeralLearnerStore() }
    print(
        "core ABI \(soh_abi_version()), header ABI \(SOH_ABI_VERSION), dictionary \(CoreEngine.shared.dictionary.rawValue) (\(CoreEngine.shared.label.text))"
    )
    guard CoreEngine.shared.isUsable else {
        print("FAIL the core gave no engine (status \(CoreEngine.shared.status)); nothing was run")
        exit(EXIT_FAILURE)
    }

    runBasics()
    runSegments()
    runCandidateNumbers()
    runKeys()
    runInputModes()
    runEndings()
    runReentry()
    runReconversion()
    runEngine()
    runContextAndAdaptationBuiltIn()
    runSystemDictionary()
    runDrawing()

    print("\(Tally.checks) checks, \(Tally.failures) failed")
}

setvbuf(stdout, nil, _IOLBF, 0)  // keep the output if a scenario crashes
runAll()
exit(Tally.failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE)
