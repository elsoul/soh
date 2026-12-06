import os

/// The only place in the host that writes to the log.
///
/// Every entry point takes numbers and fixed names, never text that came
/// from the core's session or the client. Readings, preedit, candidates,
/// committed text, reconversion text and surrounding context text therefore
/// cannot reach the log through this type, and no other file may use `Logger`,
/// `print` or `NSLog` (docs/architecture/core-boundary.md, section 7).
///
/// The only text that is logged is the name of the dictionary the engine
/// runs on (`EngineLabel`) and the name of the loaded local language model
/// (`LmLabel`). Only the core bridge can construct those types, and the
/// contract (sections 4.8, 4.11) defines both as free of user text.
///
/// The key code and the code point of a key are text content for this
/// purpose and are not logged either; only the key kind is.
enum Diagnostics {
    private static let log = Logger(
        subsystem: "com.elsoullabo.inputmethod.SohDev", category: "host")

    /// What ended a composition from the host side, or asked for it.
    enum Lifecycle: String {
        case activate
        case deactivate
        case commitRequest = "commit-request"
        case willClose = "will-close"
        /// Another input source was selected and no deactivation arrived.
        case sourceLeft = "source-left"
        /// The input mode changed while a composition was open.
        case inputMode = "input-mode"
        /// The process received SIGTERM and is about to exit.
        case willTerminate = "will-terminate"
    }

    /// Core calls that can return a non-OK status.
    enum Operation: String {
        case handleKey = "handle-key"
        case commit
        case cancel
        case candidate
        case segment
        case chooseCandidate = "choose-candidate"
        case setInputMode = "set-input-mode"
        case reconvert
        case snapshot
        case sessionNew = "session-new"
        case setFeatures = "set-features"
        case setContext = "set-context"
        case clearContext = "clear-context"
        case clearAdaptation = "clear-adaptation"
        case setLm = "set-lm"
        case setLearner = "set-learner"
    }

    /// Values the core returned that break the boundary contract.
    enum Violation: String {
        case preeditLength = "preedit-len-utf16"
        case focusRange = "focus-range"
        case caret
        case selectedIndex = "selected-index"
        case segmentRanges = "segment-ranges"
        case idleWithRenderedPreedit = "idle-with-rendered-preedit"
        /// A later character of one key press was not consumed although the
        /// first one was.
        case extraCharacterNotHandled = "extra-character-not-handled"
    }

    enum StartupFailure: String {
        case connectionName = "missing-connection-name"
        case server = "imk-server"
    }

    /// The call into the client that was running when a request arrived.
    enum ClientCall: String {
        /// Inserting committed text.
        case insert
        /// Setting or clearing marked text.
        case mark
    }

    /// What was done, after the client call returned, for a request that
    /// arrived while it ran (contract section 3.1).
    enum ReentryOutcome: String {
        /// A commit request during an insert: the insert was the answer.
        case answeredByInsert = "answered-by-insert"
        /// A deactivation or the like during an insert: handled as usual.
        case processedAfterInsert = "processed-after-insert"
        /// During a marked-text call, and the client still had marked text
        /// afterwards: handled as usual, the commit was inserted.
        case committedMarkedTextLeft = "committed-marked-text-left"
        /// During a marked-text call, and the client had no marked text
        /// afterwards: it ended the composition itself; nothing was inserted.
        case discardedNoMarkedText = "discarded-no-marked-text"
    }

    /// Where a request for an input mode came from.
    enum InputModeReason: String {
        /// The system's current mode, read when the context was created.
        case created
        /// The system's current mode, read when the context was activated.
        case activated
        /// The system told the context (`setValue:forTag:client:`).
        case system
        /// The selected input source changed between Soh's modes.
        case sourceChanged = "source-changed"
        /// The 英数 or かな key.
        case key
    }

    /// How a request to reconvert the client's selection ended.
    enum Reconversion: String {
        case started
        /// Not idle, or not in hiragana mode.
        case notIdle = "not-idle"
        case noSelection = "no-selection"
        /// The client did not give the selected text, or not all of it.
        case selectionUnreadable = "selection-unreadable"
        case selectionTooLong = "selection-too-long"
        /// The core answered `SOH_STATUS_UNSUPPORTED`.
        case unsupported
        case failed
    }

    /// How surrounding context synchronization ended before conversion.
    enum ContextOutcome: String {
        case updated
        case unchanged
        case cleared
        case unavailable
        case secureInput = "secure-input"
    }

    /// User-initiated personal learning control actions.
    enum LearnerControl: String {
        case enabled
        case disabled
        case forgetLast = "forget-last"
        case resetAll = "reset-all"
    }

    static func started(hostABI: UInt32, coreABI: UInt32, engineStatus: Int32) {
        log.info(
            "started hostABI=\(hostABI, privacy: .public) coreABI=\(coreABI, privacy: .public) engineStatus=\(engineStatus, privacy: .public)"
        )
    }

    /// Which dictionary the engine runs on and how long creating it took.
    /// `dictionaryStatus` is the status of opening the dictionary file, or -1
    /// when there was no such file. `label` is the dictionary's name as the
    /// core reports it.
    static func engineCreated(_ engine: CoreEngine) {
        let dictionaryStatus = engine.dictionaryStatus ?? -1
        log.info(
            "engine dictionary=\(engine.dictionary.rawValue, privacy: .public) dictionaryStatus=\(dictionaryStatus, privacy: .public) label=\(engine.label.text, privacy: .public) createMs=\(engine.creationMilliseconds, privacy: .public)"
        )
    }

    static func startupFailed(_ reason: StartupFailure) {
        log.fault("startup failed reason=\(reason.rawValue, privacy: .public)")
    }

    static func lifecycle(_ event: Lifecycle) {
        log.info("lifecycle event=\(event.rawValue, privacy: .public)")
    }

    /// One handled or passed-through key. Lengths are UTF-16 code units.
    static func key(kind: UInt32, modifiers: UInt32, response: CoreResponse) {
        log.debug(
            "key kind=\(kind, privacy: .public) mods=\(modifiers, privacy: .public) handled=\(response.handled, privacy: .public) state=\(response.state, privacy: .public) mode=\(response.inputMode, privacy: .public) flags=\(response.flags, privacy: .public) commitLen=\(response.commit.utf16.count, privacy: .public) preeditLen=\(response.preeditLenUTF16, privacy: .public) caret=\(response.caretUTF16, privacy: .public) segments=\(response.segmentCount, privacy: .public) focused=\(response.focusedSegment, privacy: .public) candidates=\(response.candidateCount, privacy: .public) selected=\(response.selectedIndex, privacy: .public)"
        )
    }

    /// A key press that typed more than one character: how many there were
    /// and how many the core was given.
    static func multipleCharacters(count: Int, given: Int) {
        log.debug(
            "key with several characters count=\(count, privacy: .public) given=\(given, privacy: .public)"
        )
    }

    /// A commit forced by the host (focus loss, source switch, client request)
    /// or a discard when there was no client to commit to.
    static func flushed(_ event: Lifecycle, committed: Bool, lengthUTF16: Int) {
        log.info(
            "flush event=\(event.rawValue, privacy: .public) committed=\(committed, privacy: .public) len=\(lengthUTF16, privacy: .public)"
        )
    }

    static func coreFailure(_ operation: Operation, status: Int32, renderedLenUTF16: Int) {
        log.error(
            "core failure op=\(operation.rawValue, privacy: .public) status=\(status, privacy: .public) renderedLen=\(renderedLenUTF16, privacy: .public)"
        )
    }

    static func sessionReplaced(cancelStatus: Int32, usable: Bool) {
        log.error(
            "session replaced cancelStatus=\(cancelStatus, privacy: .public) usable=\(usable, privacy: .public)"
        )
    }

    static func contractViolation(_ violation: Violation, expected: Int, actual: Int) {
        log.fault(
            "contract violation kind=\(violation.rawValue, privacy: .public) expected=\(expected, privacy: .public) actual=\(actual, privacy: .public)"
        )
    }

    /// A request arrived while the client was taking text from the host.
    /// Nothing was inserted for it; it is settled when the call returns
    /// (contract 3.1).
    static func reentrantRequestDeferred(
        _ event: Lifecycle, during call: ClientCall, renderedLenUTF16: Int
    ) {
        log.info(
            "re-entrant request deferred event=\(event.rawValue, privacy: .public) during=\(call.rawValue, privacy: .public) renderedLen=\(renderedLenUTF16, privacy: .public)"
        )
    }

    /// Which branch of contract 3.1 a deferred request took. `markedLenUTF16`
    /// is the length of the client's marked range after the call, and 0 for
    /// the branches that do not look at it. `deferredCount` is how many
    /// re-entrant requests arrived during the call and were settled together.
    static func reentrantRequestSettled(
        _ event: Lifecycle, during call: ClientCall, outcome: ReentryOutcome,
        markedLenUTF16: Int, deferredCount: Int
    ) {
        log.info(
            "re-entrant request settled event=\(event.rawValue, privacy: .public) during=\(call.rawValue, privacy: .public) outcome=\(outcome.rawValue, privacy: .public) markedLen=\(markedLenUTF16, privacy: .public) deferred=\(deferredCount, privacy: .public)"
        )
    }

    /// The selected keyboard input source changed. Only whether it is one of
    /// Soh's is logged, never which other source it is.
    static func inputSourceChanged(sohSelected: Bool, contextActive: Bool) {
        log.info(
            "input source changed sohSelected=\(sohSelected, privacy: .public) contextActive=\(contextActive, privacy: .public)"
        )
    }

    /// On activation the core still held a composition that the client no
    /// longer showed. It was discarded without inserting anything.
    static func staleCompositionDiscarded(state: UInt32, renderedLenUTF16: Int) {
        log.info(
            "stale composition discarded on activation state=\(state, privacy: .public) renderedLen=\(renderedLenUTF16, privacy: .public)"
        )
    }

    /// An input mode was handed to the session. `mode` is the session's mode
    /// afterwards; `committedLenUTF16` is what the switch committed first.
    static func inputMode(
        _ reason: InputModeReason, requested: UInt32, mode: UInt32, committedLenUTF16: Int
    ) {
        log.info(
            "input mode reason=\(reason.rawValue, privacy: .public) requested=\(requested, privacy: .public) mode=\(mode, privacy: .public) commitLen=\(committedLenUTF16, privacy: .public)"
        )
    }

    /// The system was asked to select the input source of a mode, so that
    /// the input menu shows what the session is in.
    static func inputSourceRequested(mode: UInt32) {
        log.info("input source requested for mode=\(mode, privacy: .public)")
    }

    /// The system named an input mode that is not one of Soh's two.
    static func unknownInputModeIgnored() {
        log.info("unknown input mode from the system ignored")
    }

    /// A candidate was chosen with its number. The number is a position on
    /// the page, not text.
    static func candidateChosen(number: UInt32, response: CoreResponse) {
        log.debug(
            "candidate chosen number=\(number, privacy: .public) state=\(response.state, privacy: .public) focused=\(response.focusedSegment, privacy: .public) commitLen=\(response.commit.utf16.count, privacy: .public)"
        )
    }

    /// The core refused the candidate for a number (for example a list that
    /// is no longer current). Nothing changed; the key goes on to the core.
    static func candidateChoiceRefused(number: UInt32, status: Int32) {
        log.info(
            "candidate choice refused number=\(number, privacy: .public) status=\(status, privacy: .public)"
        )
    }

    /// A request to reconvert the client's selection. Only the length of the
    /// selection is logged, in UTF-16 code units.
    static func reconversion(_ outcome: Reconversion, selectionLenUTF16: Int, status: Int32) {
        log.info(
            "reconversion outcome=\(outcome.rawValue, privacy: .public) selectionLen=\(selectionLenUTF16, privacy: .public) status=\(status, privacy: .public)"
        )
    }

    /// The client gave no usable rectangle for the candidate panel.
    static func candidateAnchorUnavailable() {
        log.info("candidate anchor unavailable; using fallback position")
    }

    /// Optional session feature flags applied to the core.
    static func featuresSet(flags: UInt32, secureInput: Bool) {
        log.info(
            "features set flags=\(flags, privacy: .public) secureInput=\(secureInput, privacy: .public)"
        )
    }

    /// Surrounding context check before conversion. Logs only the outcome
    /// and UTF-16 length, never any text content.
    static func contextSync(_ outcome: ContextOutcome, lengthUTF16: Int) {
        log.debug(
            "context sync outcome=\(outcome.rawValue, privacy: .public) len=\(lengthUTF16, privacy: .public)"
        )
    }

    /// Result of loading the bundled local small language model on a background
    /// queue. Logs only status, the core-provided ASCII model label, and elapsed
    /// milliseconds, never user text (contract section 4.11).
    static func lmLoaded(_ lm: CoreLm) {
        log.info(
            "lm loaded usable=\(lm.isUsable, privacy: .public) status=\(lm.status, privacy: .public) label=\(lm.label.text, privacy: .public) loadMs=\(lm.loadMilliseconds, privacy: .public)"
        )
    }

    /// No bundled language model file was present; conversion falls back to
    /// the base lattice and ranking result without LM reranking.
    static func lmUnavailable() {
        log.info("lm unavailable reason=not-bundled")
    }

    /// Result of loading the personal learning store at startup. Logs only
    /// source, status codes, non-text counts, revision, and enabled state.
    static func learnerLoaded(_ learner: CoreLearner, enabled: Bool) {
        let fileStatus = learner.fileStatus ?? -1
        let stats = (try? learner.stats().get()) ?? .empty
        log.info(
            "learner loaded source=\(learner.source.rawValue, privacy: .public) status=\(learner.status, privacy: .public) fileStatus=\(fileStatus, privacy: .public) enabled=\(enabled, privacy: .public) unigrams=\(stats.unigramCount, privacy: .public) pairs=\(stats.pairCount, privacy: .public) rev=\(stats.revision, privacy: .public) loadMs=\(learner.loadMilliseconds, privacy: .public)"
        )
    }

    /// Result of saving or deleting the personal learning file off the typing path.
    static func learnerSaved(status: Int32, stats: CoreLearnerStats, deleted: Bool) {
        log.info(
            "learner saved deleted=\(deleted, privacy: .public) status=\(status, privacy: .public) unigrams=\(stats.unigramCount, privacy: .public) pairs=\(stats.pairCount, privacy: .public) rev=\(stats.revision, privacy: .public)"
        )
    }

    /// User-initiated personal learning control (toggle, forget-last, reset-all).
    static func learnerControl(_ action: LearnerControl, changed: Bool, status: Int32) {
        log.info(
            "learner control action=\(action.rawValue, privacy: .public) changed=\(changed, privacy: .public) status=\(status, privacy: .public)"
        )
    }

    /// Logged once if foreground performance policy or priority reset returns a
    /// non-zero status. Contains only integer status codes, never user text.
    static func foregroundPolicyStatus(priorityErrno: Int32, taskPolicyStatus: Int32) {
        log.info(
            "foreground policy status priorityErrno=\(priorityErrno, privacy: .public) taskPolicyStatus=\(taskPolicyStatus, privacy: .public)"
        )
    }

    /// Non-text latency & scheduling diagnostics emitted when a conversion or
    /// resize takes `>= 50 ms` (approaching the 80 ms LM budget).
    static func slowConversion(elapsedMs: Int, qosRaw: UInt32, lowPowerMode: Bool) {
        log.info(
            "slow conversion elapsedMs=\(elapsedMs, privacy: .public) qos=\(qosRaw, privacy: .public) lowPower=\(lowPowerMode, privacy: .public)"
        )
    }
}
