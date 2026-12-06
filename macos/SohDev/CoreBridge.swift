import Foundation

// Thin Swift wrappers over include/soh_core.h (ABI version 6). They add no
// behavior: they copy borrowed text out of session memory right after each
// call (contract section 5) and turn status codes into `Result`.

/// A non-OK status from the core. Carries the code only, never text.
struct CoreFailure: Error {
    let status: Int32
}

/// Owned copy of a `SohResponse`.
struct CoreResponse {
    let handled: Bool
    let state: UInt32
    let commit: String
    let preedit: String
    /// The `_utf16` fields are used as `NSRange` values as they are.
    let preeditLenUTF16: Int
    let caretUTF16: Int
    let focusStartUTF16: Int
    let focusLenUTF16: Int
    /// Nonzero while converting; names the list of the focused segment.
    let candidateListID: UInt64
    let candidateCount: UInt32
    let selectedIndex: UInt32
    /// Zero unless converting.
    let segmentCount: UInt32
    let focusedSegment: UInt32
    /// `SOH_INPUT_MODE_*` after the call.
    let inputMode: UInt32
    let flags: UInt32

    /// The core asks for the candidate list of the focused segment to be on
    /// screen. Without it the list is hidden (contract section 4, step 3).
    var showsCandidates: Bool { flags & SOH_RESPONSE_SHOW_CANDIDATES != 0 }

    /// The conversion was started from text that was already in the client.
    var isReconverting: Bool { flags & SOH_RESPONSE_RECONVERTING != 0 }

    fileprivate init(_ raw: SohResponse) {
        handled = raw.handled != 0
        state = raw.state
        commit = copyText(raw.commit)
        preedit = copyText(raw.preedit)
        preeditLenUTF16 = Int(raw.preedit_len_utf16)
        caretUTF16 = Int(raw.caret_utf16)
        focusStartUTF16 = Int(raw.focus_start_utf16)
        focusLenUTF16 = Int(raw.focus_len_utf16)
        candidateListID = raw.candidate_list_id
        candidateCount = raw.candidate_count
        selectedIndex = raw.selected_index
        segmentCount = raw.segment_count
        focusedSegment = raw.focused_segment
        inputMode = raw.input_mode
        flags = raw.flags
    }
}

/// Owned copy of what the host uses of a `SohCandidate`.
struct CoreCandidate {
    /// Identifies the candidate inside its list, whatever its position.
    let id: UInt64
    /// Surface text that would be committed.
    let text: String
}

/// What the host uses of a `SohSegment`: where the segment lies in the
/// preedit, in UTF-16 code units. Its text and reading are not copied; the
/// preedit of the response already holds everything that is drawn.
struct CoreSegment {
    let startUTF16: Int
    let lenUTF16: Int

    var range: NSRange { NSRange(location: startUTF16, length: lenUTF16) }
}

/// The short name of the dictionary an engine runs on, for the diagnostic
/// log. By contract (section 4.8) it never contains user text. It is its own
/// type so that the log can take this and nothing else that is text: it can
/// only be made here, from `soh_engine_dictionary_label`, and it is cut down
/// to a short run of plain ASCII on the way.
struct EngineLabel: Sendable {
    let text: String

    fileprivate static let unavailable = EngineLabel(text: "unavailable")

    fileprivate init(text: String) {
        self.text = text
    }

    fileprivate init(_ raw: SohStr) {
        text = sanitizeLabel(raw)
    }
}

/// The short ASCII name of a loaded local small language model, for the
/// diagnostic log. By contract (section 4.11) it never contains user text.
/// Only this bridge can make one, from `soh_lm_label`.
struct LmLabel: Sendable {
    let text: String

    fileprivate static let unavailable = LmLabel(text: "unavailable")

    fileprivate init(text: String) {
        self.text = text
    }

    fileprivate init(_ raw: SohStr) {
        text = sanitizeLabel(raw)
    }
}

/// Cuts a core-owned label down to at most 48 plain ASCII characters.
private func sanitizeLabel(_ raw: SohStr) -> String {
    let allowed = copyText(raw).unicodeScalars.prefix(48).map { scalar -> Character in
        let plain =
            scalar.isASCII
            && (scalar.properties.isAlphabetic || scalar.properties.numericType != nil
                || "-_.:+/@".unicodeScalars.contains(scalar))
        return plain ? Character(scalar) : "?"
    }
    return allowed.isEmpty ? "empty" : String(allowed)
}

/// Copies a borrowed `SohStr` (UTF-8, explicit length, no terminator).
private func copyText(_ text: SohStr) -> String {
    guard let base = text.ptr, text.len_bytes > 0 else { return "" }
    return String(decoding: UnsafeBufferPointer(start: base, count: text.len_bytes), as: UTF8.self)
}

/// An engine: the dictionary and the tables every session converts with.
/// `SohEngine` is immutable and thread-safe by contract (section 6), which is
/// what makes `@unchecked Sendable` sound.
///
/// Creating one is the only moment the core touches the file system, and
/// only to open the dictionary file it is given (section 4.8). The host does
/// it once, when the process starts; no key event ever reaches this code.
final class CoreEngine: @unchecked Sendable {
    /// Name of the compiled system dictionary in the bundle's Resources.
    static let dictionaryResource = (name: "system", type: "sohdict")

    /// The process-wide engine. First touched by `main.swift` at startup.
    static let shared = CoreEngine(
        dictionaryPath: Bundle.main.path(
            forResource: dictionaryResource.name, ofType: dictionaryResource.type))

    /// Which dictionary the engine runs on.
    enum Dictionary: String {
        /// The dictionary file that was given.
        case system
        /// The small synthetic dictionary compiled into the core: no file was
        /// given, or the file could not be used.
        case builtIn = "built-in"
        /// No engine could be created at all.
        case none
    }

    let dictionary: Dictionary
    /// Status of the call that produced the engine, or of the last attempt.
    let status: Int32
    /// Status of `soh_engine_new_with_dictionary`; `nil` when there was no
    /// file to try.
    let dictionaryStatus: Int32?
    let label: EngineLabel
    /// Time spent creating the engine, including a failed attempt to open
    /// the dictionary file.
    let creationMilliseconds: Int
    fileprivate let pointer: OpaquePointer?

    var isUsable: Bool { pointer != nil }

    /// Opens the dictionary file at `dictionaryPath`. Without a path, or
    /// when the core refuses the file, falls back to the built-in dictionary
    /// so that input keeps working.
    init(dictionaryPath: String?) {
        let started = DispatchTime.now().uptimeNanoseconds
        var engine: OpaquePointer?
        var dictionaryStatus: Int32?
        var status = SOH_STATUS_DICTIONARY
        var dictionary = Dictionary.none

        if let dictionaryPath {
            var created: OpaquePointer?
            let path = Array(dictionaryPath.utf8)
            let result = path.withUnsafeBufferPointer {
                soh_engine_new_with_dictionary(SOH_ABI_VERSION, $0.baseAddress, $0.count, &created)
            }
            dictionaryStatus = result
            status = result
            if result == SOH_STATUS_OK, created != nil {
                engine = created
                dictionary = .system
            }
        }
        if engine == nil {
            var created: OpaquePointer?
            status = soh_engine_new(SOH_ABI_VERSION, &created)
            if status == SOH_STATUS_OK, created != nil {
                engine = created
                dictionary = .builtIn
            }
        }

        var label = EngineLabel.unavailable
        if let engine {
            var raw = SohStr()
            if soh_engine_dictionary_label(engine, &raw) == SOH_STATUS_OK {
                label = EngineLabel(raw)
            }
        }

        self.pointer = engine
        self.dictionary = dictionary
        self.status = status
        self.dictionaryStatus = dictionaryStatus
        self.label = label
        self.creationMilliseconds = Int(
            (DispatchTime.now().uptimeNanoseconds - started) / 1_000_000)
    }

    deinit {
        // Sessions made from the engine stay valid (section 3).
        soh_engine_free(pointer)
    }
}

/// A compiled local small language model (`SohLm`), immutable and thread-safe
/// by contract (sections 4.11, 6), which makes `@unchecked Sendable` sound.
///
/// Opening a model file happens only here, from a background queue started at
/// process launch — never on the typing path.
final class CoreLm: @unchecked Sendable {
    /// Name of the compiled local small language model in the bundle's Resources.
    static let modelResource = (name: "system", type: "sohlm")

    /// Status returned by `soh_lm_open`, or `SOH_STATUS_MODEL` when no path was given.
    let status: Int32
    let label: LmLabel
    let loadMilliseconds: Int
    fileprivate let pointer: OpaquePointer?

    var isUsable: Bool { pointer != nil }

    /// Opens the compiled model file at `modelPath` read-only.
    init(modelPath: String?) {
        let started = DispatchTime.now().uptimeNanoseconds
        var lm: OpaquePointer?
        var status = SOH_STATUS_MODEL

        if let modelPath {
            var created: OpaquePointer?
            let path = Array(modelPath.utf8)
            let result = path.withUnsafeBufferPointer {
                soh_lm_open(SOH_ABI_VERSION, $0.baseAddress, $0.count, &created)
            }
            status = result
            if result == SOH_STATUS_OK, created != nil {
                lm = created
            }
        }

        var label = LmLabel.unavailable
        if let lm {
            var raw = SohStr()
            if soh_lm_label(lm, &raw) == SOH_STATUS_OK {
                label = LmLabel(raw)
            }
        }

        self.pointer = lm
        self.status = status
        self.label = label
        self.loadMilliseconds = Int(
            (DispatchTime.now().uptimeNanoseconds - started) / 1_000_000)
    }

    deinit {
        // Sessions that have this model attached keep what they need alive.
        soh_lm_free(pointer)
    }
}

/// Loads the bundled local small language model asynchronously on a background
/// queue at startup so neither launch nor typing ever blocks (section 4.11).
final class CoreLmStore: @unchecked Sendable {
    static let shared = CoreLmStore()

    private let lock = NSLock()
    private var started = false
    private var loaded: CoreLm?

    /// The loaded, usable model, or `nil` while loading, absent, or failed.
    var current: CoreLm? {
        lock.lock()
        defer { lock.unlock() }
        return loaded
    }

    /// Starts loading the bundled `system.sohlm` on a background queue. Safe
    /// to call once at startup; repeat calls are ignored. Never blocks.
    func startBackgroundLoad(
        modelPath: String? = Bundle.main.path(
            forResource: CoreLm.modelResource.name, ofType: CoreLm.modelResource.type)
    ) {
        lock.lock()
        if started {
            lock.unlock()
            return
        }
        started = true
        lock.unlock()

        guard let modelPath else {
            Diagnostics.lmUnavailable()
            return
        }
        DispatchQueue.global(qos: .userInitiated).async { [self] in
            let lm = CoreLm(modelPath: modelPath)
            if lm.isUsable {
                lock.lock()
                loaded = lm
                lock.unlock()
            }
            Diagnostics.lmLoaded(lm)
        }
    }
}

/// Non-text counts and mutation revision of a personal learning store, safe
/// to log or inspect (contract section 4.12).
struct CoreLearnerStats: Equatable, Sendable {
    let unigramCount: UInt32
    let pairCount: UInt32
    let revision: UInt64

    static let empty = CoreLearnerStats(unigramCount: 0, pairCount: 0, revision: 0)

    fileprivate init(_ raw: SohLearnerStats) {
        unigramCount = raw.unigram_count
        pairCount = raw.pair_count
        revision = raw.revision
    }

    init(unigramCount: UInt32, pairCount: UInt32, revision: UInt64) {
        self.unigramCount = unigramCount
        self.pairCount = pairCount
        self.revision = revision
    }
}

/// A controllable on-device personal learning store (`SohLearner`). Thread-safe
/// and shareable across sessions by contract (sections 4.12, 6), which makes
/// `@unchecked Sendable` sound.
///
/// All file system I/O (`open`, atomic `0700`/`0600` `save`, `delete`) is
/// performed by the C ABI off the typing path; Swift only hands over the path.
final class CoreLearner: @unchecked Sendable {
    /// How this learner was created at startup.
    enum Source: String {
        /// Loaded from an existing `.sohlearn` file.
        case file
        /// Started empty in memory (no file yet, or file could not be read).
        case empty
        /// Could not create even an empty learner.
        case none
    }

    let source: Source
    let status: Int32
    /// Status returned by `soh_learner_open_file`, or `nil` when no path was tried.
    let fileStatus: Int32?
    let loadMilliseconds: Int
    fileprivate let pointer: OpaquePointer?

    var isUsable: Bool { pointer != nil }

    /// Opens `storagePath` read-only via `soh_learner_open_file`, falling back
    /// to an empty in-memory store via `soh_learner_new` when missing or corrupt.
    init(storagePath: String?) {
        let started = DispatchTime.now().uptimeNanoseconds
        var created: OpaquePointer?
        var fileStatus: Int32?
        var status = SOH_STATUS_STORAGE
        var source = Source.none

        if let storagePath {
            var opened: OpaquePointer?
            let path = Array(storagePath.utf8)
            let result = path.withUnsafeBufferPointer {
                soh_learner_open_file(SOH_ABI_VERSION, $0.baseAddress, $0.count, &opened)
            }
            fileStatus = result
            status = result
            if result == SOH_STATUS_OK, opened != nil {
                created = opened
                source = .file
            }
        }
        if created == nil {
            var fresh: OpaquePointer?
            status = soh_learner_new(SOH_ABI_VERSION, &fresh)
            if status == SOH_STATUS_OK, fresh != nil {
                created = fresh
                source = .empty
            }
        }

        self.pointer = created
        self.source = source
        self.status = status
        self.fileStatus = fileStatus
        self.loadMilliseconds = Int(
            (DispatchTime.now().uptimeNanoseconds - started) / 1_000_000)
    }

    deinit {
        // Sessions holding this learner keep what they need alive (section 4.12).
        soh_learner_free(pointer)
    }

    func stats() -> Result<CoreLearnerStats, CoreFailure> {
        guard let pointer else { return .failure(CoreFailure(status: SOH_STATUS_INVALID_ARGUMENT)) }
        var raw = SohLearnerStats()
        let status = soh_learner_stats(pointer, &raw)
        guard status == SOH_STATUS_OK else { return .failure(CoreFailure(status: status)) }
        return .success(CoreLearnerStats(raw))
    }

    /// Undoes the most recently recorded learning event. Returns `true` if an
    /// entry was reverted. Never changes an open candidate list while converting.
    func forgetLast() -> Result<Bool, CoreFailure> {
        guard let pointer else { return .failure(CoreFailure(status: SOH_STATUS_INVALID_ARGUMENT)) }
        var removed: UInt32 = 0
        let status = soh_learner_forget_last(pointer, &removed)
        guard status == SOH_STATUS_OK else { return .failure(CoreFailure(status: status)) }
        return .success(removed != 0)
    }

    /// Removes all learned entries matching `reading`. Never changes an open
    /// candidate list while converting.
    func forgetReading(_ reading: String) -> Result<UInt32, CoreFailure> {
        guard let pointer else { return .failure(CoreFailure(status: SOH_STATUS_INVALID_ARGUMENT)) }
        let bytes = Array(reading.utf8)
        var removed: UInt32 = 0
        let status = bytes.withUnsafeBufferPointer {
            soh_learner_forget_reading(pointer, $0.baseAddress, $0.count, &removed)
        }
        guard status == SOH_STATUS_OK else { return .failure(CoreFailure(status: status)) }
        return .success(removed)
    }

    /// Clears every learned entry in memory. Never changes an open candidate
    /// list while converting.
    func clear() -> Result<Void, CoreFailure> {
        guard let pointer else { return .failure(CoreFailure(status: SOH_STATUS_INVALID_ARGUMENT)) }
        let status = soh_learner_clear(pointer)
        guard status == SOH_STATUS_OK else { return .failure(CoreFailure(status: status)) }
        return .success(())
    }

    /// Atomically writes the store to `path` (`0700` parent dir, `0600` file).
    /// Call only off the typing path (background queue or clean shutdown).
    func save(to path: String) -> Result<Void, CoreFailure> {
        guard let pointer else { return .failure(CoreFailure(status: SOH_STATUS_INVALID_ARGUMENT)) }
        let bytes = Array(path.utf8)
        let status = bytes.withUnsafeBufferPointer {
            soh_learner_save_file(pointer, $0.baseAddress, $0.count)
        }
        guard status == SOH_STATUS_OK else { return .failure(CoreFailure(status: status)) }
        return .success(())
    }

    /// Deletes the personal learning file at `path`. Succeeds when already absent.
    static func deleteFile(at path: String) -> Result<Void, CoreFailure> {
        let bytes = Array(path.utf8)
        let status = bytes.withUnsafeBufferPointer {
            soh_learner_delete_file($0.baseAddress, $0.count)
        }
        guard status == SOH_STATUS_OK else { return .failure(CoreFailure(status: status)) }
        return .success(())
    }
}

/// Process-wide coordinator for the controllable personal learning store:
/// startup load, enabled preference (`UserDefaults`), debounced background
/// atomic saves, clean-shutdown flush, and user control operations.
final class CoreLearnerStore: @unchecked Sendable {
    static let enabledDefaultsKey = "soh.personalLearningEnabled"
    static let shared = CoreLearnerStore()

    let learner: CoreLearner
    let storagePath: String?

    private let userDefaults: UserDefaults
    private let debounceSeconds: TimeInterval
    private let saveQueue = DispatchQueue(
        label: "com.elsoullabo.inputmethod.SohDev.learner.save", qos: .utility)
    private let lock = NSLock()
    private var enabled: Bool
    private var lastSavedRevision: UInt64
    private var pendingSaveWorkItem: DispatchWorkItem?

    /// Default path under the user's Application Support directory. Computes
    /// only the path string; all file I/O is delegated to the C ABI.
    static func defaultStoragePath() -> String? {
        guard
            let appSupport = NSSearchPathForDirectoriesInDomains(
                .applicationSupportDirectory, .userDomainMask, true
            ).first, !appSupport.isEmpty
        else { return nil }
        let bundleID = Bundle.main.bundleIdentifier ?? "com.elsoullabo.inputmethod.SohDev"
        return (appSupport as NSString).appendingPathComponent(
            "\(bundleID)/learning.sohlearn")
    }

    init(
        storagePath: String? = CoreLearnerStore.defaultStoragePath(),
        userDefaults: UserDefaults = .standard,
        debounceSeconds: TimeInterval = 1.5
    ) {
        self.storagePath = storagePath
        self.userDefaults = userDefaults
        self.debounceSeconds = debounceSeconds
        self.learner = CoreLearner(storagePath: storagePath)
        self.enabled = (userDefaults.object(forKey: Self.enabledDefaultsKey) as? Bool) ?? true
        let initialStats = (try? learner.stats().get()) ?? .empty
        self.lastSavedRevision = initialStats.revision
    }

    var isEnabled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return enabled
    }

    /// Toggles personal learning on/off and persists the preference. Takes
    /// effect on subsequent conversions; open candidate lists are unchanged.
    func setEnabled(_ newValue: Bool) {
        let changed: Bool
        lock.lock()
        changed = (enabled != newValue)
        enabled = newValue
        lock.unlock()
        userDefaults.set(newValue, forKey: Self.enabledDefaultsKey)
        Diagnostics.learnerControl(
            newValue ? .enabled : .disabled, changed: changed, status: SOH_STATUS_OK)
    }

    /// Undoes the most recent learning event and schedules a background save
    /// if an entry was removed.
    @discardableResult
    func forgetLast() -> Bool {
        switch learner.forgetLast() {
        case .success(let removed):
            Diagnostics.learnerControl(.forgetLast, changed: removed, status: SOH_STATUS_OK)
            if removed { scheduleSaveIfDirty() }
            return removed
        case .failure(let failure):
            Diagnostics.learnerControl(.forgetLast, changed: false, status: failure.status)
            return false
        }
    }

    /// Clears all learned entries in memory immediately and deletes the
    /// persisted file asynchronously on the background save queue.
    func resetAll() {
        lock.lock()
        pendingSaveWorkItem?.cancel()
        pendingSaveWorkItem = nil
        lock.unlock()

        let clearStatus: Int32
        switch learner.clear() {
        case .success:
            clearStatus = SOH_STATUS_OK
            if case .success(let stats) = learner.stats() {
                lock.lock()
                lastSavedRevision = max(lastSavedRevision, stats.revision)
                lock.unlock()
            }
        case .failure(let failure):
            clearStatus = failure.status
        }
        Diagnostics.learnerControl(
            .resetAll, changed: clearStatus == SOH_STATUS_OK, status: clearStatus)

        guard let storagePath else { return }
        saveQueue.async { [self] in
            let status: Int32
            switch CoreLearner.deleteFile(at: storagePath) {
            case .success: status = SOH_STATUS_OK
            case .failure(let failure): status = failure.status
            }
            let stats = (try? learner.stats().get()) ?? .empty
            Diagnostics.learnerSaved(status: status, stats: stats, deleted: true)
        }
    }

    /// O(1) revision check called after commits. Schedules a debounced
    /// background atomic save only when `learner.stats().revision` advanced;
    /// never blocks the typing path or performs I/O on the calling thread.
    func scheduleSaveIfDirty() {
        guard storagePath != nil, learner.isUsable else { return }
        guard case .success(let stats) = learner.stats() else { return }

        lock.lock()
        guard stats.revision > lastSavedRevision else {
            lock.unlock()
            return
        }
        pendingSaveWorkItem?.cancel()
        let workItem = DispatchWorkItem { [weak self] in
            self?.performSaveIfDirty()
        }
        pendingSaveWorkItem = workItem
        lock.unlock()

        saveQueue.asyncAfter(deadline: .now() + debounceSeconds, execute: workItem)
    }

    /// Drains any queued background save/delete and flushes dirty mutations
    /// synchronously before clean process termination (`SIGTERM`).
    func flushPendingSaveSync() {
        lock.lock()
        pendingSaveWorkItem?.cancel()
        pendingSaveWorkItem = nil
        lock.unlock()

        saveQueue.sync {
            self.performSaveIfDirty()
        }
    }

    private func performSaveIfDirty() {
        guard let storagePath, learner.isUsable else { return }
        guard case .success(let before) = learner.stats() else { return }

        lock.lock()
        let dirty = before.revision > lastSavedRevision
        lock.unlock()
        guard dirty else { return }

        switch learner.save(to: storagePath) {
        case .success:
            lock.lock()
            lastSavedRevision = max(lastSavedRevision, before.revision)
            lock.unlock()
            Diagnostics.learnerSaved(status: SOH_STATUS_OK, stats: before, deleted: false)
        case .failure(let failure):
            Diagnostics.learnerSaved(status: failure.status, stats: before, deleted: false)
        }
    }
}

/// One core session, owned by exactly one input controller. Not thread-safe:
/// the owner calls it from the main thread only.
final class CoreSession {
    /// Dedicated serial queue used to execute conversion-start calls outside
    /// incoming IMKit XPC vouchers so macOS keeps the local LM reranker on
    /// interactive performance cores rather than efficiency cores.
    private static let conversionQueue = DispatchQueue(
        label: "com.elsoullabo.inputmethod.SohDev.convert",
        qos: .userInteractive
    )

    /// Threshold (milliseconds) above which conversion/resize scheduling metrics
    /// (QoS class and Low Power Mode flag, zero user text) are recorded.
    private static let slowConversionLogThresholdMs = 50
    nonisolated(unsafe) private static var loggedForegroundPolicyFailure = false

    /// Re-asserts interactive QoS, clears Darwin background priority, and sets
    /// foreground performance-core task role so macOS RunningBoard / launchd
    /// does not leave this `LSUIElement` IMKServer throttled on efficiency cores
    /// after idle deactivation or input-source switches. Safe to call on startup
    /// and from `activateServer(_:)`.
    static func ensureForegroundPerformancePolicy() {
        _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)
        errno = 0
        let prioResult = setpriority(PRIO_DARWIN_PROCESS, 0, 0)
        let prioErrno: Int32 = prioResult == 0 ? 0 : errno
        var foregroundRole = task_category_policy_data_t(role: TASK_FOREGROUND_APPLICATION)
        let foregroundRoleCount = mach_msg_type_number_t(
            MemoryLayout<task_category_policy_data_t>.size / MemoryLayout<integer_t>.size
        )
        let policyStatus = withUnsafeMutablePointer(to: &foregroundRole) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(foregroundRoleCount)) { raw in
                task_policy_set(
                    mach_task_self_,
                    task_policy_flavor_t(TASK_CATEGORY_POLICY),
                    raw,
                    foregroundRoleCount
                )
            }
        }
        if (prioErrno != 0 || policyStatus != KERN_SUCCESS), !loggedForegroundPolicyFailure {
            loggedForegroundPolicyFailure = true
            Diagnostics.foregroundPolicyStatus(
                priorityErrno: prioErrno, taskPolicyStatus: Int32(policyStatus))
        }
    }

    private let engine: CoreEngine
    /// `nil` only when the core refused to create a session.
    private var pointer: OpaquePointer?

    init(engine: CoreEngine) {
        self.engine = engine
        self.pointer = CoreSession.makeSession(engine)
    }

    deinit {
        // Does not commit; the controller commits or cancels before this.
        soh_session_free(pointer)
    }

    func handleKey(_ event: SohKeyEvent) -> Result<CoreResponse, CoreFailure> {
        call { session, out in
            var event = event
            return soh_session_handle_key(session, &event, out)
        }
    }

    /// Runs `handleKey` synchronously on `conversionQueue` with a voucher-detached
    /// `.userInteractive` work item while the main thread waits. Strictly
    /// serialized with all other calls on this session.
    func handleConversionKey(_ event: SohKeyEvent) -> Result<CoreResponse, CoreFailure> {
        runDetachedUserInteractive {
            self.handleKey(event)
        }
    }

    private final class DetachedWorkBox<T>: @unchecked Sendable {
        var result: T?
        var work: (() -> T)?
        init(_ work: @escaping () -> T) { self.work = work }
    }

    private func runDetachedUserInteractive<T>(_ body: @escaping () -> T) -> T {
        let box = DetachedWorkBox(body)
        let sem = DispatchSemaphore(value: 0)
        let item = DispatchWorkItem(qos: .userInteractive, flags: [.enforceQoS, .detached]) {
            _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)
            let started = DispatchTime.now().uptimeNanoseconds
            do {
                if let fn = box.work {
                    box.work = nil
                    box.result = fn()
                }
            }
            let elapsedMs = Int((DispatchTime.now().uptimeNanoseconds &- started) / 1_000_000)
            if elapsedMs >= CoreSession.slowConversionLogThresholdMs {
                Diagnostics.slowConversion(
                    elapsedMs: elapsedMs,
                    qosRaw: qos_class_self().rawValue,
                    lowPowerMode: ProcessInfo.processInfo.isLowPowerModeEnabled)
            }
            sem.signal()
        }
        CoreSession.conversionQueue.async(execute: item)
        sem.wait()
        return box.result!
    }

    /// Commits the composition. `commit` is empty when idle, which is what
    /// makes a repeated host commit request harmless.
    func commit() -> Result<CoreResponse, CoreFailure> {
        call { session, out in soh_session_commit(session, out) }
    }

    func cancel() -> Result<CoreResponse, CoreFailure> {
        call { session, out in soh_session_cancel(session, out) }
    }

    /// The current state, without changing it.
    func snapshot() -> Result<CoreResponse, CoreFailure> {
        call { session, out in soh_session_snapshot(session, out) }
    }

    /// Switches the input mode. A composition in progress is committed first
    /// and comes back in `commit`.
    func setInputMode(_ mode: UInt32) -> Result<CoreResponse, CoreFailure> {
        call { session, out in soh_session_set_input_mode(session, mode, out) }
    }

    /// The candidate at a display index of the focused segment's list.
    func candidate(at index: UInt32) -> Result<CoreCandidate, CoreFailure> {
        guard let pointer else { return .failure(CoreFailure(status: SOH_STATUS_INVALID_ARGUMENT)) }
        var candidate = SohCandidate()
        let status = soh_session_candidate(pointer, index, &candidate)
        guard status == SOH_STATUS_OK else { return .failure(CoreFailure(status: status)) }
        return .success(CoreCandidate(id: candidate.id, text: copyText(candidate.text)))
    }

    /// Where the segment at an index lies in the preedit.
    func segment(at index: UInt32) -> Result<CoreSegment, CoreFailure> {
        guard let pointer else { return .failure(CoreFailure(status: SOH_STATUS_INVALID_ARGUMENT)) }
        var segment = SohSegment()
        let status = soh_session_segment(pointer, index, &segment)
        guard status == SOH_STATUS_OK else { return .failure(CoreFailure(status: status)) }
        return .success(
            CoreSegment(startUTF16: Int(segment.start_utf16), lenUTF16: Int(segment.len_utf16)))
    }

    /// Selects a candidate by its id and leaves the focus where it is.
    /// `SOH_STATUS_STALE` when the list is no longer the focused segment's
    /// or the id is not in it; nothing changes then.
    func selectCandidate(listID: UInt64, candidateID: UInt64) -> Result<CoreResponse, CoreFailure> {
        call { session, out in soh_session_select_candidate(session, listID, candidateID, out) }
    }

    /// Selects a candidate by its id and moves on: to the next segment, or,
    /// from the last one, to a commit of the whole composition.
    /// `SOH_STATUS_STALE` as for `selectCandidate`.
    func chooseCandidate(listID: UInt64, candidateID: UInt64) -> Result<CoreResponse, CoreFailure> {
        call { session, out in soh_session_choose_candidate(session, listID, candidateID, out) }
    }

    /// Starts converting text that is already in the client.
    /// `SOH_STATUS_UNSUPPORTED`, with nothing changed, when it cannot start.
    func reconvert(_ text: String) -> Result<CoreResponse, CoreFailure> {
        runDetachedUserInteractive {
            let bytes = Array(text.utf8)
            return self.call { session, out in
                bytes.withUnsafeBufferPointer {
                    soh_session_reconvert(session, $0.baseAddress, $0.count, out)
                }
            }
        }
    }

    /// Enables or disables optional session features (`SOH_FEATURE_*`).
    /// Never changes an open candidate list while converting (sections 4.9, 4.10).
    func setFeatures(_ flags: UInt32) -> Result<Void, CoreFailure> {
        callStatus { session in soh_session_set_features(session, flags) }
    }

    /// Supplies a UTF-8 snapshot of surrounding/work text for `scopeID`.
    /// Kept strictly in session memory; never changes an open candidate list.
    func setContext(scopeID: UInt64, text: String) -> Result<Void, CoreFailure> {
        let bytes = Array(text.utf8)
        return callStatus { session in
            bytes.withUnsafeBufferPointer {
                soh_session_set_context(session, scopeID, $0.baseAddress, $0.count)
            }
        }
    }

    /// Clears any work context stored in the session.
    func clearContext() -> Result<Void, CoreFailure> {
        callStatus { session in soh_session_clear_context(session) }
    }

    /// Clears any explicit-selection adaptation stored in the session.
    func clearAdaptation() -> Result<Void, CoreFailure> {
        callStatus { session in soh_session_clear_adaptation(session) }
    }

    /// Attaches an immutable local language model, or detaches any attached
    /// model when `lm` is `nil` (or not usable). Never changes an open
    /// candidate list while converting (section 4.11).
    func setLm(_ lm: CoreLm?) -> Result<Void, CoreFailure> {
        let lmPointer = lm?.pointer
        return callStatus { session in soh_session_set_lm(session, lmPointer) }
    }

    /// Attaches a shared controllable personal learning store, or detaches
    /// when `learner` is `nil` (or not usable). Never changes an open
    /// candidate list while converting (section 4.12).
    func setLearner(_ learner: CoreLearner?) -> Result<Void, CoreFailure> {
        let learnerPointer = learner?.pointer
        return callStatus { session in soh_session_set_learner(session, learnerPointer) }
    }

    /// Returns the session to IDLE after a failure: cancel, which also clears
    /// a poisoned session. If even that fails, the session is replaced.
    func reset() {
        switch cancel() {
        case .success:
            return
        case .failure(let failure):
            soh_session_free(pointer)
            pointer = CoreSession.makeSession(engine)
            Diagnostics.sessionReplaced(cancelStatus: failure.status, usable: pointer != nil)
        }
    }

    private func callStatus(_ body: (OpaquePointer) -> Int32) -> Result<Void, CoreFailure> {
        guard let pointer else { return .failure(CoreFailure(status: SOH_STATUS_INVALID_ARGUMENT)) }
        let status = body(pointer)
        guard status == SOH_STATUS_OK else { return .failure(CoreFailure(status: status)) }
        return .success(())
    }

    private func call(
        _ body: (OpaquePointer, UnsafeMutablePointer<SohResponse>) -> Int32
    ) -> Result<CoreResponse, CoreFailure> {
        guard let pointer else { return .failure(CoreFailure(status: SOH_STATUS_INVALID_ARGUMENT)) }
        var out = SohResponse()
        let status = body(pointer, &out)
        guard status == SOH_STATUS_OK else { return .failure(CoreFailure(status: status)) }
        // Copy now: the borrowed pointers die at the next call on this session.
        return .success(CoreResponse(out))
    }

    private static func makeSession(_ engine: CoreEngine) -> OpaquePointer? {
        guard let enginePointer = engine.pointer else { return nil }
        var session: OpaquePointer?
        let status = soh_session_new(enginePointer, &session)
        guard status == SOH_STATUS_OK else {
            Diagnostics.coreFailure(.sessionNew, status: status, renderedLenUTF16: 0)
            return nil
        }
        return session
    }
}
