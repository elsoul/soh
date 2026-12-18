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
    /// at startup. Overridable by the host harness on the main thread.
    nonisolated(unsafe) static var engine = CoreEngine.shared

    /// Feature flags enabled whenever Secure Event Input is not active.
    nonisolated(unsafe) static var defaultFeatures: UInt32 =
        SOH_FEATURE_WORK_CONTEXT | SOH_FEATURE_SESSION_ADAPTATION | SOH_FEATURE_LM_RERANK
        | SOH_FEATURE_PERSONAL_LEARNING

    /// Whether macOS Secure Event Input is active (for example in a password field).
    nonisolated(unsafe) static var isSecureEventInputEnabled: () -> Bool = {
        IsSecureEventInputEnabled()
    }

    /// Default provider for the loaded local small language model.
    nonisolated(unsafe) static var defaultLmProvider: () -> CoreLm? = {
        CoreLmStore.shared.current
    }

    /// Default provider for the personal learning store.
    nonisolated(unsafe) static var defaultLearnerStoreProvider: () -> CoreLearnerStore = {
        CoreLearnerStore.shared
    }

    /// Monotonic scope id generator so every controller has a distinct scope.
    nonisolated(unsafe) private static var nextScopeID: UInt64 = 1

    /// Released with the controller; `CoreSession.deinit` frees the session.
    let core = CoreSession(engine: SohInputController.engine)

    /// Supplies the currently loaded local small language model, or `nil`.
    var lmProvider: () -> CoreLm? = SohInputController.defaultLmProvider

    /// Shared personal learning coordinator for this controller.
    var learnerStore: CoreLearnerStore = SohInputController.defaultLearnerStoreProvider()

    /// Unique scope identifier owned by this controller.
    let scopeID: UInt64

    /// Last feature mask applied to `core`, or `nil` when unknown.
    var appliedFeatures: UInt32?

    /// Identity of the `CoreLm` instance currently attached to `core`.
    var attachedLmID: ObjectIdentifier?

    /// Identity of the `CoreLearner` instance currently attached to `core`.
    var attachedLearnerID: ObjectIdentifier?

    /// Non-text digest of the last non-empty surrounding text sent to `core`.
    var lastContextDigest: ContextDigest?

    /// What the client currently shows as marked text. Always updated before
    /// the client is called (section 3.1).
    var renderedPreedit = ""

    /// The call into the client that is changing its text right now.
    var clientCall: ClientCall?

    /// Nesting depth of active `callClient` and `flush` frames.
    var busyDepth = 0

    /// Deferred exit continuation recorded during `processWillTerminate(then:)`.
    var pendingTermination: (() -> Void)?

    /// Counts the times a composition was ended other than by a key.
    var endCount = 0

    /// "At the current selection or marked text", per IMKTextInput.
    static let insertionPoint = NSRange(location: NSNotFound, length: NSNotFound)

    /// Longest selection, in UTF-16 code units, read for reconversion (section 4.7).
    static let longestReconversionUTF16 = 128

    /// Maximum surrounding text length, in UTF-16 code units (section 4.9).
    static let maxContextUTF16 = 256

    override init!(server: IMKServer!, delegate: Any!, client inputClient: Any!) {
        let id = Self.nextScopeID
        Self.nextScopeID &+= 1
        if Self.nextScopeID == 0 { Self.nextScopeID = 1 }
        self.scopeID = id
        super.init(server: server, delegate: delegate, client: inputClient)
        adoptSystemInputMode(.created, client: nil)
        applyInitialFeatures()
    }

    /// The client a callback is about (`sender`, falling back to `client()`).
    func textClient(_ sender: Any!) -> IMKTextInput? {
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
                return given > 0
            case .success(let response):
                given += 1
                Diagnostics.key(kind: key.kind, modifiers: key.modifiers, response: response)
                apply(response, to: client)
                if !response.handled {
                    if given == 1 { return false }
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
        case chosen
        case notApplicable
        case failed
    }

    /// While the candidate list is on screen, a digit chooses the candidate
    /// with that number on the visible page.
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

    // MARK: IMKInputController overrides & lifecycle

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

    override func deactivateServer(_ sender: Any!) {
        flush(.deactivate, sender: sender)
        InputSourceMonitor.shared.contextDeactivated(self)
        super.deactivateServer(sender)
    }

    override func hidePalettes() {
        hideCandidates()
        super.hidePalettes()
    }

    override func inputControllerWillClose() {
        InputSourceMonitor.shared.contextDeactivated(self)
        discard(.willClose)
        super.inputControllerWillClose()
    }

    override func menu() -> NSMenu! {
        buildInputMenu()
    }

    /// Another input source was selected and this context got no deactivation (section 3.1).
    func inputSourceLeftWithoutDeactivation() {
        flush(.sourceLeft, sender: nil)
    }

    /// Commits any active composition and hides the candidate panel on `SIGTERM`,
    /// deferring `finish` if a client call is currently in flight.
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

    func drainPendingTermination() {
        guard busyDepth == 0, clientCall == nil, let finish = pendingTermination else { return }
        pendingTermination = nil
        finish()
    }
}
