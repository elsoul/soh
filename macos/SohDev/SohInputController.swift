import Carbon
import Cocoa
import InputMethodKit

/// One instance per client input context, created by `IMKServer`. It owns one
/// core session for its whole life and renders what the core returns.
///
/// There is no input state machine here. The composition, the segments, the
/// candidates and the input mode are the core's; the host asks for them
/// (docs/architecture/core-boundary.md, section 2). The only composition
/// data the host keeps is `renderedPreedit`, the copy of the marked text it
/// last sent to the client.
///
/// InputMethodKit calls every method below on the main thread, which is how
/// calls on the session are serialized (section 6).
///
/// Not final only so that the host harness can supply `client()`, which
/// InputMethodKit provides in the running input method.
@objc(SohInputController)
class SohInputController: IMKInputController {
    /// The engine the session of a new context is made from: the one created
    /// at startup. A property only so that the host harness can run a context
    /// on another engine. Like everything here it is used on the main thread
    /// only, which is what stands behind `nonisolated(unsafe)`.
    nonisolated(unsafe) static var engine = CoreEngine.shared

    /// Feature flags enabled for a session whenever Secure Event Input is not
    /// active. A property so that the host harness can test feature settings.
    nonisolated(unsafe) static var defaultFeatures: UInt32 =
        SOH_FEATURE_WORK_CONTEXT | SOH_FEATURE_SESSION_ADAPTATION | SOH_FEATURE_LM_RERANK
        | SOH_FEATURE_PERSONAL_LEARNING

    /// Whether macOS Secure Event Input is active (for example in a password
    /// field). A property so that the host harness does not depend on live
    /// system state.
    nonisolated(unsafe) static var isSecureEventInputEnabled: () -> Bool = {
        IsSecureEventInputEnabled()
    }

    /// Default provider for the loaded local small language model. A property
    /// so that the host harness can inject a test model without touching the
    /// bundle or waiting on background I/O.
    nonisolated(unsafe) static var defaultLmProvider: () -> CoreLm? = {
        CoreLmStore.shared.current
    }

    /// Default provider for the personal learning store. A closure so the
    /// host harness can substitute an isolated store without ever touching
    /// `CoreLearnerStore.shared` or the user's Application Support directory.
    nonisolated(unsafe) static var defaultLearnerStoreProvider: () -> CoreLearnerStore = {
        CoreLearnerStore.shared
    }

    /// Monotonic scope id generator so every controller has a distinct scope
    /// for `soh_session_set_context` (never shared across controllers).
    nonisolated(unsafe) private static var nextScopeID: UInt64 = 1

    /// Released with the controller; `CoreSession.deinit` frees the session.
    private let core = CoreSession(engine: SohInputController.engine)

    /// Supplies the currently loaded local small language model, or `nil`
    /// while still loading or unavailable. Can be overridden per controller
    /// in the host harness (for example to simulate late background load).
    var lmProvider: () -> CoreLm? = SohInputController.defaultLmProvider

    /// Shared personal learning coordinator for this controller. Can be
    /// overridden per controller in tests.
    var learnerStore: CoreLearnerStore = SohInputController.defaultLearnerStoreProvider()

    /// Unique scope identifier owned by this controller.
    private let scopeID: UInt64

    /// Last feature mask applied to `core`, or `nil` when unknown (before
    /// initialization completes or after recovery).
    private var appliedFeatures: UInt32?

    /// Identity of the `CoreLm` instance currently attached to `core`, or
    /// `nil` when no model is attached.
    private var attachedLmID: ObjectIdentifier?

    /// Identity of the `CoreLearner` instance currently attached to `core`,
    /// or `nil` when no learner is attached.
    private var attachedLearnerID: ObjectIdentifier?

    /// Non-text digest of the last non-empty surrounding text sent to `core`,
    /// or `nil` when no work context is set. Keeps no document text in Swift.
    private var lastContextDigest: ContextDigest?

    /// What the client currently shows as marked text. Used to know whether
    /// marked text has to be cleared, and to commit it if the core fails.
    /// Always updated before the client is called (section 3.1).
    private var renderedPreedit = ""

    /// The call into the client that is changing its text right now, with
    /// the requests that arrived from the client while it runs. `nil` when
    /// no such call is running.
    private var clientCall: ClientCall?

    /// Nesting depth of active `callClient` and `flush` frames.
    /// `pendingTermination` runs only once the outermost frame and its
    /// settlement have finished.
    private var busyDepth = 0

    /// Deferred exit continuation recorded when `processWillTerminate(then:)`
    /// arrived while a client call or flush was running.
    private var pendingTermination: (() -> Void)?

    /// Counts the times a composition was ended other than by a key: forced
    /// commit, discard, recovery, input mode switch. Code that has just
    /// called the client compares it to see whether the composition ended
    /// meanwhile.
    private var endCount = 0

    /// "At the current selection or marked text", per IMKTextInput.
    private static let insertionPoint = NSRange(location: NSNotFound, length: NSNotFound)

    /// The longest selection, in UTF-16 code units, that is read from the
    /// client for a reconversion. The core takes at most 64 scalar values
    /// (section 4.7), which is at most 128 code units; a longer selection is
    /// not read at all.
    private static let longestReconversionUTF16 = 128

    /// Maximum surrounding text length, in UTF-16 code units, read immediately
    /// before the marked/insertion start when conversion begins (section 4.9).
    private static let maxContextUTF16 = 256

    override init!(server: IMKServer!, delegate: Any!, client inputClient: Any!) {
        let id = Self.nextScopeID
        Self.nextScopeID &+= 1
        if Self.nextScopeID == 0 { Self.nextScopeID = 1 }
        self.scopeID = id
        super.init(server: server, delegate: delegate, client: inputClient)
        // Section 3.1: right after the context is created, its session takes
        // the input mode the system is in. Nothing is composed yet, so there
        // is nothing to send to a client.
        adoptSystemInputMode(.created, client: nil)
        // Sections 4.9, 4.10: apply optional features unless Secure Event
        // Input is active.
        applyInitialFeatures()
    }

    /// The client a callback is about. InputMethodKit passes it as `sender`;
    /// the controller's own client is the same input context, so it is used
    /// when `sender` is missing. `nil` means there is nowhere to send text.
    private func textClient(_ sender: Any!) -> IMKTextInput? {
        (sender as? IMKTextInput) ?? client()
    }

    // MARK: Key events

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event, event.type == .keyDown, let client = textClient(sender) else {
            return false
        }

        // Guard every keystroke (including Direct / Soh 英数 mode and mode keys)
        // against Secure Event Input so password/PIN keystrokes never reach the
        // ephemeral `recent_committed` buffer even when focus moved into a
        // secure field without `activateServer` firing.
        if appliedFeatures != 0, Self.isSecureEventInputEnabled() {
            disableForSecureInput(client: client)
            Diagnostics.contextSync(.secureInput, lengthUTF16: 0)
        } else if appliedFeatures == 0, !Self.isSecureEventInputEnabled() {
            syncSecureInputWhenIdle(client: client)
        }

        // 英数 and かな switch the input mode; the core has no key for that
        // (section 4.6). They work in the middle of a composition too.
        if let mode = KeyTranslation.inputMode(forKeyCode: event.keyCode) {
            switchInputMode(to: mode, client: client)
            return true
        }

        let keys = KeyTranslation.keyEvents(from: event)
        if let number = KeyTranslation.candidateNumber(of: keys[0]) {
            switch chooseCandidate(numbered: number, client: client) {
            case .chosen: return true
            case .failed: return false
            case .notApplicable: break
            }
        }
        if KeyTranslation.isReconversionKey(keys[0]), startReconversion(client: client) {
            return true
        }

        // One event, except for a key that types several characters at once.
        // Those go to the core one after the other.
        var given = 0
        defer {
            if keys.count > 1 { Diagnostics.multipleCharacters(count: keys.count, given: given) }
        }
        for key in keys {
            let currentState: UInt32? = {
                if case .success(let snap) = core.snapshot() {
                    return snap.state
                }
                return nil
            }()
            let isConversionStart =
                currentState == SOH_STATE_COMPOSING && KeyTranslation.isConversionTrigger(key)
            let isResize =
                currentState == SOH_STATE_CONVERTING && KeyTranslation.isSegmentResizeKey(key)
            if isConversionStart {
                prepareContextForConversion(client: client)
            }
            let keyResult =
                (isConversionStart || isResize)
                ? core.handleConversionKey(key) : core.handleKey(key)
            switch keyResult {
            case .failure(let failure):
                recover(after: .handleKey, status: failure.status, client: client)
                // The first character was not processed by the core, so the
                // event goes to the client unchanged and nothing is lost.
                // After an earlier character was consumed it cannot go there
                // any more.
                return given > 0
            case .success(let response):
                given += 1
                Diagnostics.key(kind: key.kind, modifiers: key.modifiers, response: response)
                // Commit, preedit and candidates are applied whatever
                // `handled` says; `handled` only decides whether the client
                // also gets the event (section 4).
                apply(response, to: client)
                if !response.handled {
                    // Not handled on the first character: the client takes
                    // the event with every character it types.
                    if given == 1 { return false }
                    // Cannot happen under the contract: after a consumed
                    // character the session is composing, and a composing
                    // session consumes every printable character.
                    Diagnostics.contractViolation(
                        .extraCharacterNotHandled, expected: keys.count, actual: given)
                    return true
                }
            }
        }
        return true
    }

    // MARK: Choosing a candidate by its number (section 4.2)

    enum CandidateChoice {
        /// The candidate was chosen and the response applied.
        case chosen
        /// There is nothing to choose; the key takes the ordinary path
        /// through the core.
        case notApplicable
        /// The core failed and the session was reset; the key goes to the
        /// client.
        case failed
    }

    /// While the candidate list is on screen, a digit chooses the candidate
    /// with that number on the visible page. The core selects it and moves
    /// on to the next segment, or commits everything from the last one.
    ///
    /// Which candidate a number means is worked out from the core's state at
    /// this moment, the same way the page on screen was; the host keeps no
    /// list of its own. Whether the list is on screen is asked of the panel.
    private func chooseCandidate(numbered number: UInt32, client: IMKTextInput) -> CandidateChoice
    {
        guard candidatesAreShown,
            case .success(let shown) = core.snapshot(),
            shown.state == SOH_STATE_CONVERTING,
            let index = CandidateListModel.displayIndex(
                forNumber: number, selectedIndex: shown.selectedIndex,
                count: shown.candidateCount),
            case .success(let candidate) = core.candidate(at: index)
        else { return .notApplicable }
        return chooseCandidate(
            listID: shown.candidateListID, candidateID: candidate.id, number: number,
            client: client)
    }

    /// Not private so that the host harness can hand it a list that is no
    /// longer current.
    func chooseCandidate(
        listID: UInt64, candidateID: UInt64, number: UInt32, client: IMKTextInput
    ) -> CandidateChoice {
        switch core.chooseCandidate(listID: listID, candidateID: candidateID) {
        case .failure(let failure) where failure.status == SOH_STATUS_STALE:
            // Nothing changed in the core.
            Diagnostics.candidateChoiceRefused(number: number, status: failure.status)
            return .notApplicable
        case .failure(let failure):
            recover(after: .chooseCandidate, status: failure.status, client: client)
            return .failed
        case .success(let response):
            Diagnostics.candidateChosen(number: number, response: response)
            apply(response, to: client)
            return .chosen
        }
    }

    // MARK: Reconversion (section 4.7)

    /// Control+Shift+R while idle in hiragana mode: reads the text the
    /// client has selected and asks the core to convert it again. Returns
    /// false, with nothing read or changed beyond the selection itself, when
    /// the conversion does not start; the key then goes on as any other.
    ///
    /// The selected text goes to the core and nowhere else. It is not kept
    /// and not logged.
    private func startReconversion(client: IMKTextInput) -> Bool {
        guard case .success(let now) = core.snapshot(), now.state == SOH_STATE_IDLE,
            now.inputMode == SOH_INPUT_MODE_HIRAGANA
        else {
            Diagnostics.reconversion(.notIdle, selectionLenUTF16: 0, status: SOH_STATUS_OK)
            return false
        }
        let selection = client.selectedRange()
        guard selection.location != NSNotFound, selection.length != NSNotFound,
            selection.length > 0
        else {
            Diagnostics.reconversion(.noSelection, selectionLenUTF16: 0, status: SOH_STATUS_OK)
            return false
        }
        guard selection.length <= Self.longestReconversionUTF16 else {
            Diagnostics.reconversion(
                .selectionTooLong, selectionLenUTF16: selection.length, status: SOH_STATUS_OK)
            return false
        }
        if Self.isSecureEventInputEnabled() {
            disableForSecureInput(client: client)
            Diagnostics.contextSync(.secureInput, lengthUTF16: 0)
        } else if ensureDefaultFeatures(client: client), attachLmIfReady(client: client) {
            _ = attachLearnerIfReady(client: client)
        }

        // A client may give back more or less than it was asked for. Only
        // exactly the selection is converted, because the result replaces
        // exactly the selection.
        var actual = NSRange(location: NSNotFound, length: 0)
        guard let text = client.string(from: selection, actualRange: &actual),
            (text as NSString).length == selection.length
        else {
            Diagnostics.reconversion(
                .selectionUnreadable, selectionLenUTF16: selection.length, status: SOH_STATUS_OK)
            return false
        }

        if !Self.isSecureEventInputEnabled(),
            effectiveFeatures & SOH_FEATURE_WORK_CONTEXT != 0
        {
            syncSurroundingContext(from: client)
        }

        switch core.reconvert(text) {
        case .failure(let failure) where failure.status == SOH_STATUS_UNSUPPORTED:
            // Nothing changed in the core.
            Diagnostics.reconversion(
                .unsupported, selectionLenUTF16: selection.length, status: failure.status)
            return false
        case .failure(let failure):
            Diagnostics.reconversion(
                .failed, selectionLenUTF16: selection.length, status: failure.status)
            recover(after: .reconvert, status: failure.status, client: client)
            return false
        case .success(let response):
            Diagnostics.reconversion(
                .started, selectionLenUTF16: selection.length, status: SOH_STATUS_OK)
            // The client has no marked text now, so the first marked text
            // goes to its selection and replaces it.
            apply(response, to: client)
            return true
        }
    }

    // MARK: Input mode (sections 3.1 and 4.6)
    //
    // The session owns the mode. The host hands it every mode the system
    // reports and keeps none itself.

    /// The system tells the context which of Soh's input modes is selected:
    /// from the input menu, a shortcut, or the 英数 and かな keys.
    override func setValue(_ value: Any!, forTag tag: Int, client sender: Any!) {
        if tag == Int(kTextServiceInputModePropertyTag) {
            if let identifier = value as? String,
                let mode = SystemInputMode.coreMode(forIdentifier: identifier)
            {
                setInputMode(mode, reason: .system, client: textClient(sender))
            } else {
                Diagnostics.unknownInputModeIgnored()
            }
        }
        super.setValue(value, forTag: tag, client: sender)
    }

    /// The selected input source moved between Soh's modes and this context
    /// may not have been told. Called by `InputSourceMonitor`.
    func systemSelectedInputMode(_ mode: UInt32) {
        setInputMode(mode, reason: .sourceChanged, client: client())
    }

    /// Hands the session the mode the system is in now, if it is one of
    /// Soh's. Used when the context is created and when it is activated.
    private func adoptSystemInputMode(_ reason: Diagnostics.InputModeReason, client: IMKTextInput?)
    {
        guard case .soh(let mode?) = InputSourceMonitor.shared.selection() else { return }
        setInputMode(mode, reason: reason, client: client)
    }

    /// 英数 or かな was pressed. The session switches first, so the mode does
    /// not depend on what the system does with the key; then the system is
    /// asked to select the input source of that mode, so that the input menu
    /// shows it. When the system has switched already, there is nothing to
    /// ask.
    private func switchInputMode(to mode: UInt32, client: IMKTextInput) {
        setInputMode(mode, reason: .key, client: client)
        guard InputSourceMonitor.shared.selection() != .soh(inputMode: mode),
            let identifier = SystemInputMode.inputSourceIdentifier(forCoreMode: mode)
        else { return }
        Diagnostics.inputSourceRequested(mode: mode)
        client.selectMode(identifier)
    }

    /// Hands a mode to the session. An open composition is committed by the
    /// core before the switch, and that commit is inserted into the client.
    private func setInputMode(
        _ mode: UInt32, reason: Diagnostics.InputModeReason, client: IMKTextInput?
    ) {
        if let running = clientCall {
            // The client is in the middle of taking text. A mode the session
            // is already in asks for nothing. For another mode nothing is
            // inserted now; the switch, which ends the composition, is
            // settled when the call returns.
            if case .success(let now) = core.snapshot(), now.inputMode == mode { return }
            clientCall?.endings.append(.inputMode)
            clientCall?.inputMode = (mode, reason)
            Diagnostics.reentrantRequestDeferred(
                .inputMode, during: running.kind, renderedLenUTF16: renderedPreedit.utf16.count)
            return
        }
        if client == nil, isComposing {
            // Nowhere to send what the switch would commit (section 3).
            discard(.inputMode)
        }
        switch core.setInputMode(mode) {
        case .failure(let failure):
            if let client {
                recover(after: .setInputMode, status: failure.status, client: client)
            } else {
                Diagnostics.coreFailure(.setInputMode, status: failure.status, renderedLenUTF16: 0)
                resetCoreSession()
            }
            // The session is usable again; give it the mode once more.
            if case .success(let response) = core.setInputMode(mode) {
                Diagnostics.inputMode(
                    reason, requested: mode, mode: response.inputMode, committedLenUTF16: 0)
            }
        case .success(let response):
            Diagnostics.inputMode(
                reason, requested: mode, mode: response.inputMode,
                committedLenUTF16: response.commit.utf16.count)
            // Without a commit there was no composition, or the mode is the
            // one the session was in: nothing changed for the client.
            guard !response.commit.isEmpty, let client else { return }
            endCount += 1
            apply(response, to: client)
        }
    }

    private var isComposing: Bool {
        guard case .success(let now) = core.snapshot() else { return false }
        return now.state != SOH_STATE_IDLE
    }

    // MARK: Callbacks that start or end a context

    /// The client asks to end the composition (for example a click elsewhere
    /// in the text). May arrive more than once; the core answers the second
    /// request with an empty commit.
    override func commitComposition(_ sender: Any!) {
        flush(.commitRequest, sender: sender)
    }

    override func activateServer(_ sender: Any!) {
        CoreSession.ensureForegroundPerformancePolicy()
        Diagnostics.lifecycle(.activate)
        InputSourceMonitor.shared.contextActivated(self)
        dropCompositionTheClientEnded(sender)
        let activeClient = textClient(sender)
        adoptSystemInputMode(.activated, client: activeClient)
        syncSecureInputWhenIdle(client: activeClient)
        super.activateServer(sender)
    }

    /// Focus left this context, or another input source was selected.
    override func deactivateServer(_ sender: Any!) {
        flush(.deactivate, sender: sender)
        InputSourceMonitor.shared.contextDeactivated(self)
        super.deactivateServer(sender)
    }

    override func hidePalettes() {
        hideCandidates()
        super.hidePalettes()
    }

    /// The client is going away, so there is nowhere left to commit to.
    override func inputControllerWillClose() {
        InputSourceMonitor.shared.contextDeactivated(self)
        discard(.willClose)
        super.inputControllerWillClose()
    }

    /// Another input source was selected and this context got no
    /// deactivation (section 3.1). Called by `InputSourceMonitor`.
    func inputSourceLeftWithoutDeactivation() {
        flush(.sourceLeft, sender: nil)
    }

    /// The process is about to exit on `SIGTERM`. Commit any active
    /// composition to this context's client and hide the candidate panel,
    /// then run `finish`. If a client call is currently in flight, `finish`
    /// is deferred until the outermost client call and its settlement finish.
    func processWillTerminate(then finish: @escaping () -> Void = {}) {
        flush(.willTerminate, sender: nil)
        if clientCall != nil || busyDepth > 0 {
            if let existing = pendingTermination {
                pendingTermination = {
                    existing()
                    finish()
                }
            } else {
                pendingTermination = finish
            }
        } else {
            finish()
        }
    }

    private func drainPendingTermination() {
        guard busyDepth == 0, clientCall == nil, let finish = pendingTermination else { return }
        pendingTermination = nil
        finish()
    }

    // MARK: Input menu (contract section 4.12)

    override func menu() -> NSMenu! {
        let learningEnabled = learnerStore.isEnabled
        nonisolated(unsafe) let target = self
        nonisolated(unsafe) var built: NSMenu?
        MainActor.assumeIsolated {
            let menu = NSMenu(title: "Soh (dev)")

            let toggleItem = NSMenuItem(
                title: "個人学習を有効にする",
                action: #selector(togglePersonalLearning(_:)),
                keyEquivalent: "")
            toggleItem.target = target
            toggleItem.state = learningEnabled ? .on : .off
            menu.addItem(toggleItem)

            let forgetLastItem = NSMenuItem(
                title: "直前の学習を取り消す",
                action: #selector(forgetLastLearning(_:)),
                keyEquivalent: "")
            forgetLastItem.target = target
            menu.addItem(forgetLastItem)

            let resetItem = NSMenuItem(
                title: "個人学習をすべてリセット",
                action: #selector(resetAllLearning(_:)),
                keyEquivalent: "")
            resetItem.target = target
            menu.addItem(resetItem)

            built = menu
        }
        return built
    }

    @objc func togglePersonalLearning(_ sender: Any?) {
        learnerStore.setEnabled(!learnerStore.isEnabled)
        guard clientCall == nil else { return }
        if Self.isSecureEventInputEnabled() {
            disableForSecureInput(client: client())
        } else {
            // `soh_session_set_features` and `soh_session_set_learner` never
            // mutate an open candidate list while CONVERTING (contract 4.12),
            // so applying immediately stops an imminent Enter from learning
            // when the user turns Personal Learning OFF mid-conversion.
            if ensureDefaultFeatures(client: client()) {
                _ = attachLearnerIfReady(client: client())
            }
        }
    }

    @objc func forgetLastLearning(_ sender: Any?) {
        _ = learnerStore.forgetLast()
    }

    @objc func resetAllLearning(_ sender: Any?) {
        learnerStore.resetAll()
        _ = core.clearAdaptation()
    }

    // MARK: Applying a response (contract section 4, steps 1 to 3)

    private func apply(_ response: CoreResponse, to client: IMKTextInput) {
        let ends = endCount

        // 1. Commit. Inserting replaces the marked text in the client.
        if !response.commit.isEmpty {
            insert(response.commit, into: client)
            // O(1) revision check; schedules debounced background save only
            // when personal learning actually recorded a mutation.
            learnerStore.scheduleSaveIfDirty()
            // A deactivation that arrived during the insert was processed
            // when it returned; the rest of this response is then history.
            guard ends == endCount else { return }
        }

        // 2. Preedit. Empty means "clear", which is only sent when the client
        // still shows marked text: an empty marked text sent to a client
        // without one could replace its selection.
        if !response.preedit.isEmpty {
            showMarkedText(for: response, in: client)
        } else if !renderedPreedit.isEmpty {
            if response.handled {
                clearMarkedText(in: client)
            } else {
                // Not handled with nothing committed means the core was idle
                // and changed nothing, so it owns no marked text. The copy is
                // wrong; the client's text is left alone.
                Diagnostics.contractViolation(
                    .idleWithRenderedPreedit, expected: 0, actual: renderedPreedit.utf16.count)
                renderedPreedit = ""
            }
        }
        guard ends == endCount else { return }

        // 3. Candidates.
        renderCandidates(response, client: client)
    }

    /// Shows the list of the focused segment when the core asks for it and
    /// hides it otherwise. When to show is the core's decision (section 4.2).
    private func renderCandidates(_ response: CoreResponse, client: IMKTextInput) {
        let count = response.candidateCount
        guard response.showsCandidates, response.state == SOH_STATE_CONVERTING, count > 0 else {
            hideCandidates()
            return
        }
        // One corrected selection for both the page and the highlighted row.
        let page = CandidateListModel.page(selectedIndex: response.selectedIndex, count: count)
        if page.selectedIndex != response.selectedIndex {
            Diagnostics.contractViolation(
                .selectedIndex, expected: Int(count) - 1, actual: Int(response.selectedIndex))
        }

        var rows: [String] = []
        rows.reserveCapacity(page.indices.count)
        for index in page.indices {
            switch core.candidate(at: index) {
            case .success(let candidate):
                rows.append(candidate.text)
            case .failure(let failure):
                recover(after: .candidate, status: failure.status, client: client)
                return
            }
        }
        let model = CandidateListModel(
            rows: rows, firstIndex: Int(page.indices.lowerBound),
            selectedIndex: Int(page.selectedIndex), total: Int(count))

        // Screen rectangle of the line at the start of the focused segment.
        // The index is relative to the marked text.
        let endsBefore = endCount
        var lineRect = NSRect.zero
        _ = client.attributes(
            forCharacterIndex: response.focusStartUTF16, lineHeightRectangle: &lineRect)
        let clientLevel = Int(client.windowLevel())
        // The client may have ended the composition while it answered. Then
        // the list belongs to nothing and must not be shown.
        guard endsBefore == endCount else { return }
        let owner = ObjectIdentifier(self)
        MainActor.assumeIsolated {
            CandidatePanel.show(model, anchor: lineRect, clientLevel: clientLevel, owner: owner)
        }
    }

    private func hideCandidates() {
        let owner = ObjectIdentifier(self)
        MainActor.assumeIsolated { CandidatePanel.hide(owner: owner) }
    }

    /// Whether this context's candidate list is on screen. Asked of the
    /// panel; the host keeps no flag of its own.
    private var candidatesAreShown: Bool {
        let owner = ObjectIdentifier(self)
        return MainActor.assumeIsolated { CandidatePanel.isShowing(owner: owner) }
    }

    // MARK: Changing the client's text
    //
    // The only three places that change text in the client. Each updates the
    // host's copy first and then goes through `callClient`, which remembers
    // what the client asks for from inside the call and settles it after the
    // call has returned (section 3.1).

    private func insert(_ text: String, into client: IMKTextInput) {
        renderedPreedit = ""
        callClient(.insert, client) {
            client.insertText(text, replacementRange: Self.insertionPoint)
        }
    }

    private func showMarkedText(for response: CoreResponse, in client: IMKTextInput) {
        // While converting, the underline follows the segments.
        var segments: [NSRange] = []
        if response.state == SOH_STATE_CONVERTING {
            segments.reserveCapacity(Int(response.segmentCount))
            for index in 0..<response.segmentCount {
                switch core.segment(at: index) {
                case .success(let segment):
                    segments.append(segment.range)
                case .failure(let failure):
                    recover(after: .segment, status: failure.status, client: client)
                    return
                }
            }
        }
        let marked = MarkedText(response, segments: segments)
        renderedPreedit = response.preedit
        callClient(.mark, client) {
            client.setMarkedText(
                marked.text, selectionRange: marked.selection,
                replacementRange: Self.insertionPoint)
        }
    }

    private func clearMarkedText(in client: IMKTextInput) {
        renderedPreedit = ""
        callClient(.mark, client) {
            client.setMarkedText(
                "", selectionRange: NSRange(location: 0, length: 0),
                replacementRange: Self.insertionPoint)
        }
    }

    /// A call that changes the client's text, while it runs.
    private struct ClientCall {
        let kind: Diagnostics.ClientCall
        /// What the client asked for from inside the call, oldest first.
        /// Nothing has been done for these yet.
        var endings: [Diagnostics.Lifecycle] = []
        /// The input mode to switch to once the call has returned.
        var inputMode: (mode: UInt32, reason: Diagnostics.InputModeReason)?
    }

    private func callClient(
        _ kind: Diagnostics.ClientCall, _ client: IMKTextInput, _ call: () -> Void
    ) {
        busyDepth += 1
        let outer = clientCall
        clientCall = ClientCall(kind: kind)
        call()
        let finished = clientCall
        clientCall = outer
        if let finished { settle(finished, client: client) }
        busyDepth -= 1
        drainPendingTermination()
    }

    /// Handles what arrived from the client while a call into it ran, now
    /// that the call has returned (section 3.1).
    ///
    /// - A commit request during an insert: the insert was the answer.
    /// - Anything during a marked-text call: the client's marked range
    ///   decides. Still there, the request is handled as usual and the
    ///   commit is inserted. Gone, the client ended the composition by
    ///   itself; the session is cancelled and nothing is inserted, so that
    ///   the same text cannot go in twice.
    /// - A deactivation, a source change or a mode switch during an insert:
    ///   handled as usual.
    private func settle(_ call: ClientCall, client: IMKTextInput) {
        // One ending settles all of them. A commit request is the weakest:
        // it only matters when nothing else arrived.
        if let event = call.endings.last(where: { $0 != .commitRequest }) ?? call.endings.last {
            let deferredCount = call.endings.count
            switch call.kind {
            case .insert:
                if event == .commitRequest {
                    Diagnostics.reentrantRequestSettled(
                        event, during: .insert, outcome: .answeredByInsert, markedLenUTF16: 0,
                        deferredCount: deferredCount)
                } else {
                    Diagnostics.reentrantRequestSettled(
                        event, during: .insert, outcome: .processedAfterInsert, markedLenUTF16: 0,
                        deferredCount: deferredCount)
                    flush(event, sender: client)
                }
            case .mark:
                let marked = client.markedRange()
                let length = marked.location == NSNotFound ? 0 : marked.length
                if length > 0 {
                    Diagnostics.reentrantRequestSettled(
                        event, during: .mark, outcome: .committedMarkedTextLeft,
                        markedLenUTF16: length, deferredCount: deferredCount)
                    flush(event, sender: client)
                } else {
                    Diagnostics.reentrantRequestSettled(
                        event, during: .mark, outcome: .discardedNoMarkedText, markedLenUTF16: 0,
                        deferredCount: deferredCount)
                    discard(event)
                }
            }
        }
        if let request = call.inputMode {
            setInputMode(request.mode, reason: request.reason, client: client)
        }
    }

    // MARK: Ending a composition from the host side (contract section 3)

    /// Commits the composition to the same client and returns to IDLE.
    private func flush(_ event: Diagnostics.Lifecycle, sender: Any!) {
        // The client is in the middle of taking text from this context.
        // Inserting now could double it. The request is remembered and
        // settled when the call returns.
        if let running = clientCall {
            clientCall?.endings.append(event)
            Diagnostics.reentrantRequestDeferred(
                event, during: running.kind, renderedLenUTF16: renderedPreedit.utf16.count)
            return
        }
        guard let client = textClient(sender) else {
            discard(event)
            return
        }
        busyDepth += 1
        defer {
            busyDepth -= 1
            drainPendingTermination()
        }
        endCount += 1
        switch core.commit() {
        case .failure(let failure):
            recover(after: .commit, status: failure.status, client: client)
        case .success(let response):
            if !response.commit.isEmpty {
                insert(response.commit, into: client)
                learnerStore.scheduleSaveIfDirty()
            } else if !renderedPreedit.isEmpty {
                // The core is idle, so it owns no marked text. The copy is
                // wrong; nothing is inserted from it.
                Diagnostics.contractViolation(
                    .idleWithRenderedPreedit, expected: 0, actual: renderedPreedit.utf16.count)
                renderedPreedit = ""
            }
            Diagnostics.flushed(
                event, committed: !response.commit.isEmpty,
                lengthUTF16: response.commit.utf16.count)
            if event == .deactivate || event == .sourceLeft {
                // Prevent cross-field/cross-tab context and `recent_committed`
                // leakage when IMKit reuses one controller across views.
                _ = core.clearContext()
                lastContextDigest = nil
                _ = core.cancel()
            }
        }
        hideCandidates()
    }

    /// Drops the composition without inserting anything: there is no client
    /// to commit to, or the client ended the composition by itself.
    private func discard(_ event: Diagnostics.Lifecycle) {
        endCount += 1
        let lengthUTF16 = renderedPreedit.utf16.count
        renderedPreedit = ""
        if case .failure(let failure) = core.cancel() {
            Diagnostics.coreFailure(.cancel, status: failure.status, renderedLenUTF16: lengthUTF16)
            resetCoreSession()
        }
        if event == .deactivate || event == .sourceLeft || event == .willClose {
            _ = core.clearContext()
            lastContextDigest = nil
        }
        Diagnostics.flushed(event, committed: false, lengthUTF16: lengthUTF16)
        hideCandidates()
    }

    /// On activation: if the core still holds a composition but the client
    /// shows no marked text, the client ended it by itself while this
    /// context was not told. Drop it, or the next key would draw the old
    /// text again (section 3.1).
    ///
    /// Done on activation only, not per key: a client that cannot report its
    /// marked range would otherwise lose every composition.
    private func dropCompositionTheClientEnded(_ sender: Any!) {
        guard clientCall == nil, let client = textClient(sender) else { return }
        let state: UInt32
        switch core.snapshot() {
        case .success(let snapshot):
            state = snapshot.state
        case .failure(let failure):
            recover(after: .snapshot, status: failure.status, client: client)
            return
        }
        guard state != SOH_STATE_IDLE else { return }
        let marked = client.markedRange()
        guard marked.location == NSNotFound || marked.length == 0 else { return }

        endCount += 1
        let lengthUTF16 = renderedPreedit.utf16.count
        renderedPreedit = ""
        if case .failure(let failure) = core.cancel() {
            Diagnostics.coreFailure(.cancel, status: failure.status, renderedLenUTF16: lengthUTF16)
            resetCoreSession()
        }
        hideCandidates()
        Diagnostics.staleCompositionDiscarded(state: state, renderedLenUTF16: lengthUTF16)
    }

    // MARK: Work context, local LM, personal learning, and Secure Event Input (sections 4.9–4.12, 7)

    private var effectiveFeatures: UInt32 {
        var flags = Self.defaultFeatures
        if !learnerStore.isEnabled {
            flags &= ~SOH_FEATURE_PERSONAL_LEARNING
        }
        return flags
    }

    private func applyInitialFeatures() {
        let secure = Self.isSecureEventInputEnabled()
        let target: UInt32 = secure ? 0 : effectiveFeatures
        switch core.setFeatures(target) {
        case .success:
            appliedFeatures = target
            Diagnostics.featuresSet(flags: target, secureInput: secure)
            if !secure, attachLmIfReady(client: nil) {
                _ = attachLearnerIfReady(client: nil)
            }
        case .failure(let failure):
            handleFeatureFailure(.setFeatures, status: failure.status, client: nil)
        }
    }

    /// On activation while `IDLE` and outside any client call, syncs features,
    /// ready local LM, and personal learning attachment for Secure Event Input
    /// without reading surrounding text until conversion starts.
    private func syncSecureInputWhenIdle(client: IMKTextInput?) {
        guard clientCall == nil,
            case .success(let now) = core.snapshot(),
            now.state == SOH_STATE_IDLE
        else { return }
        if Self.isSecureEventInputEnabled() {
            disableForSecureInput(client: client)
        } else if ensureDefaultFeatures(client: client), attachLmIfReady(client: client) {
            _ = attachLearnerIfReady(client: client)
        }
    }

    /// Refreshes features, ready local LM, personal learning attachment, and
    /// surrounding text immediately before a Space or script-form key starts
    /// conversion from `COMPOSING`. Never runs during `CONVERTING` (candidate
    /// lists remain frozen) and never runs on ordinary character keystrokes.
    private func prepareContextForConversion(client: IMKTextInput) {
        guard clientCall == nil else { return }
        guard case .success(let now) = core.snapshot(),
            now.state == SOH_STATE_COMPOSING,
            now.inputMode == SOH_INPUT_MODE_HIRAGANA
        else { return }

        if Self.isSecureEventInputEnabled() {
            disableForSecureInput(client: client)
            Diagnostics.contextSync(.secureInput, lengthUTF16: 0)
            return
        }
        guard ensureDefaultFeatures(client: client) else { return }
        guard attachLmIfReady(client: client) else { return }
        guard attachLearnerIfReady(client: client) else { return }
        guard effectiveFeatures & SOH_FEATURE_WORK_CONTEXT != 0 else { return }

        syncSurroundingContext(from: client)
    }

    private func syncSurroundingContext(from client: IMKTextInput) {
        let endsBefore = endCount
        let surrounding = readSurroundingContext(from: client)
        // The client may have ended the composition while answering.
        guard endsBefore == endCount else { return }

        if let surrounding, !surrounding.isEmpty {
            let digest = ContextDigest(surrounding)
            if digest == lastContextDigest {
                Diagnostics.contextSync(.unchanged, lengthUTF16: surrounding.utf16.count)
                return
            }
            switch core.setContext(scopeID: scopeID, text: surrounding) {
            case .success:
                lastContextDigest = digest
                Diagnostics.contextSync(.updated, lengthUTF16: surrounding.utf16.count)
            case .failure(let failure):
                handleFeatureFailure(.setContext, status: failure.status, client: client)
            }
        } else if lastContextDigest != nil {
            switch core.clearContext() {
            case .success:
                lastContextDigest = nil
                Diagnostics.contextSync(.cleared, lengthUTF16: 0)
            case .failure(let failure):
                handleFeatureFailure(.clearContext, status: failure.status, client: client)
            }
        } else {
            Diagnostics.contextSync(.unavailable, lengthUTF16: 0)
        }
    }

    /// Reads up to `maxContextUTF16` UTF-16 code units immediately before the
    /// marked range (or selection when unmarked). Returns `nil` when the
    /// client reports no usable position or declines to return text.
    private func readSurroundingContext(from client: IMKTextInput) -> String? {
        let marked = client.markedRange()
        let end: Int
        if marked.location != NSNotFound && marked.length > 0 {
            end = marked.location
        } else {
            let selected = client.selectedRange()
            guard selected.location != NSNotFound else { return nil }
            end = selected.location
        }
        guard end > 0 else { return nil }
        let length = min(end, Self.maxContextUTF16)
        let range = NSRange(location: end - length, length: length)
        return client.attributedSubstring(from: range)?.string
    }

    private func disableForSecureInput(client: IMKTextInput?) {
        let changed = appliedFeatures != 0
        switch core.setFeatures(0) {
        case .success:
            appliedFeatures = 0
            if changed { Diagnostics.featuresSet(flags: 0, secureInput: true) }
        case .failure(let failure):
            handleFeatureFailure(.setFeatures, status: failure.status, client: client)
            return
        }
        if case .failure(let failure) = core.clearContext() {
            handleFeatureFailure(.clearContext, status: failure.status, client: client)
            return
        }
        lastContextDigest = nil
        if case .failure(let failure) = core.clearAdaptation() {
            handleFeatureFailure(.clearAdaptation, status: failure.status, client: client)
            return
        }
        if case .failure(let failure) = core.setLm(nil) {
            handleFeatureFailure(.setLm, status: failure.status, client: client)
            return
        }
        attachedLmID = nil
        if case .failure(let failure) = core.setLearner(nil) {
            handleFeatureFailure(.setLearner, status: failure.status, client: client)
            return
        }
        attachedLearnerID = nil
    }

    /// Attaches the loaded local language model if ready and not yet attached
    /// (or detaches if no longer available/enabled). Never blocks waiting for
    /// background loading, and never called during `CONVERTING`.
    @discardableResult
    private func attachLmIfReady(client: IMKTextInput?) -> Bool {
        let lm: CoreLm?
        if effectiveFeatures & SOH_FEATURE_LM_RERANK != 0,
            let candidate = lmProvider(), candidate.isUsable
        {
            lm = candidate
        } else {
            lm = nil
        }
        let targetID = lm.map(ObjectIdentifier.init)
        if attachedLmID == targetID { return true }
        switch core.setLm(lm) {
        case .success:
            attachedLmID = targetID
            return true
        case .failure(let failure):
            handleFeatureFailure(.setLm, status: failure.status, client: client)
            return false
        }
    }

    /// Attaches the shared personal learning store when enabled and usable,
    /// or detaches when disabled. Never called during `CONVERTING`.
    @discardableResult
    private func attachLearnerIfReady(client: IMKTextInput?) -> Bool {
        let learner: CoreLearner?
        if effectiveFeatures & SOH_FEATURE_PERSONAL_LEARNING != 0,
            learnerStore.learner.isUsable
        {
            learner = learnerStore.learner
        } else {
            learner = nil
        }
        let targetID = learner.map(ObjectIdentifier.init)
        if attachedLearnerID == targetID { return true }
        switch core.setLearner(learner) {
        case .success:
            attachedLearnerID = targetID
            return true
        case .failure(let failure):
            handleFeatureFailure(.setLearner, status: failure.status, client: client)
            return false
        }
    }

    private func ensureDefaultFeatures(client: IMKTextInput?) -> Bool {
        let target = effectiveFeatures
        if appliedFeatures == target { return true }
        switch core.setFeatures(target) {
        case .success:
            appliedFeatures = target
            Diagnostics.featuresSet(flags: target, secureInput: false)
            return true
        case .failure(let failure):
            handleFeatureFailure(.setFeatures, status: failure.status, client: client)
            return false
        }
    }

    private func handleFeatureFailure(
        _ operation: Diagnostics.Operation, status: Int32, client: IMKTextInput?
    ) {
        if let client {
            recover(after: operation, status: status, client: client)
        } else {
            Diagnostics.coreFailure(operation, status: status, renderedLenUTF16: 0)
            resetCoreSession()
        }
    }

    /// Resets the core session after a failure and keeps host-side feature,
    /// context, LM, and personal learning tracking in sync with the core
    /// (`soh_session_cancel` alone does not clear stored context or detach
    /// an LM or learner).
    private func resetCoreSession() {
        core.reset()
        _ = core.clearContext()
        _ = core.setLm(nil)
        _ = core.setLearner(nil)
        appliedFeatures = nil
        lastContextDigest = nil
        attachedLmID = nil
        attachedLearnerID = nil
    }

    // MARK: Failure (contract section 6)

    /// A core call returned something other than OK. Commit the last marked
    /// text the client was shown, reset the session, and carry on.
    ///
    /// Not private so that the host harness can run this path; the core
    /// offers no way to make a call fail on request.
    func recover(
        after operation: Diagnostics.Operation, status: Int32, client: IMKTextInput
    ) {
        endCount += 1
        Diagnostics.coreFailure(
            operation, status: status, renderedLenUTF16: renderedPreedit.utf16.count)
        if !renderedPreedit.isEmpty {
            insert(renderedPreedit, into: client)
        }
        resetCoreSession()
        hideCandidates()
    }
}

/// Non-text digest used to detect whether a surrounding-text snapshot changed
/// without retaining any client text in Swift memory (section 7).
private struct ContextDigest: Equatable {
    let byteCount: Int
    let hashA: UInt64
    let hashB: UInt64

    init(_ text: String) {
        var count = 0
        var a: UInt64 = 0xcbf29ce484222325
        var b: UInt64 = 0x84222325cbf29ce4
        for byte in text.utf8 {
            count += 1
            a ^= UInt64(byte)
            a &*= 0x100000001b3
            b &*= 0x9e3779b185ebca87
            b ^= UInt64(byte) &+ 0x9e3779b97f4a7c15
        }
        byteCount = count
        hashA = a
        hashB = b
    }
}

/// Marked text for one response, with ranges taken from the `_utf16` fields.
///
/// The underline is drawn the way the system's Japanese input draws it, and
/// the way `IMKInputController.mark(forStyle:at:)` of the macOS 27.2 SDK
/// returns it for the corresponding styles: thin (`NSUnderlineStyle.single`)
/// for text that is being composed and for converted segments, thick
/// (`.thick`) for the focused segment. Each segment is its own clause
/// (`NSMarkedClauseSegment`, the clause index). No color is set: the client
/// draws the underline in its own text color, which stays visible in dark
/// mode.
private struct MarkedText {
    let text: NSAttributedString
    let selection: NSRange

    init(_ response: CoreResponse, segments: [NSRange]) {
        let text = NSMutableAttributedString(string: response.preedit)
        let length = text.length  // UTF-16 code units, as NSString counts

        #if DEBUG
            if length != response.preeditLenUTF16 {
                Diagnostics.contractViolation(
                    .preeditLength, expected: length, actual: response.preeditLenUTF16)
            }
        #endif

        // The core's UTF-16 values are used as they are. The checks below
        // only stop an out-of-range value from raising inside AppKit.
        var caret = response.caretUTF16
        if caret > length {
            Diagnostics.contractViolation(.caret, expected: length, actual: caret)
            caret = length
        }

        var clause = 0
        func mark(_ range: NSRange, _ style: NSUnderlineStyle) {
            guard range.length > 0 else { return }
            text.addAttributes(
                [.underlineStyle: style.rawValue, .markedClauseSegment: clause], range: range)
            clause += 1
        }

        let converting = response.state == SOH_STATE_CONVERTING
        if converting, MarkedText.tile(segments, length: length) {
            // One underline per segment; the focused one stands out.
            for (index, range) in segments.enumerated() {
                mark(range, index == Int(response.focusedSegment) ? .thick : .single)
            }
            #if DEBUG
                let focus = NSRange(
                    location: response.focusStartUTF16, length: response.focusLenUTF16)
                if !segments.indices.contains(Int(response.focusedSegment))
                    || segments[Int(response.focusedSegment)] != focus
                {
                    Diagnostics.contractViolation(
                        .focusRange, expected: Int(response.focusedSegment),
                        actual: NSMaxRange(focus))
                }
            #endif
        } else {
            if converting {
                // The segments do not cover the preedit; fall back to the
                // focus range of the response.
                Diagnostics.contractViolation(
                    .segmentRanges, expected: length,
                    actual: segments.reduce(0) { $0 + $1.length })
            }
            var focus = NSRange(location: response.focusStartUTF16, length: response.focusLenUTF16)
            if NSMaxRange(focus) > length {
                Diagnostics.contractViolation(
                    .focusRange, expected: length, actual: NSMaxRange(focus))
                focus = NSRange(location: 0, length: 0)
            }
            if focus.length == 0 {
                mark(NSRange(location: 0, length: length), .single)
            } else {
                mark(NSRange(location: 0, length: focus.location), .single)
                mark(focus, .thick)
                mark(
                    NSRange(location: NSMaxRange(focus), length: length - NSMaxRange(focus)),
                    .single)
            }
        }

        self.text = text
        // The caret: where the next character goes while composing, the end
        // of the preedit while converting (section 4.1).
        self.selection = NSRange(location: caret, length: 0)
    }

    /// True when the ranges lie side by side from 0 to `length` with no gap
    /// and no overlap, as the contract promises (section 5).
    private static func tile(_ segments: [NSRange], length: Int) -> Bool {
        guard !segments.isEmpty else { return false }
        var next = 0
        for range in segments {
            guard range.location == next, range.length >= 0 else { return false }
            next = NSMaxRange(range)
        }
        return next == length
    }
}
