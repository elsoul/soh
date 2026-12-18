import Foundation

// Engine, local LM, and personal-learning C ABI constructors and file entry
// points over include/soh_core.h (ABI version 6; contracts 4.8, 4.11, 4.12).
// Every file-system path handed to the core passes exclusively through this file.

/// Immutable, thread-safe conversion engine (`SohEngine`, contract section 6).
/// Created once at process launch; no key event ever reaches this constructor.
final class CoreEngine: @unchecked Sendable {
    static let dictionaryResource = (name: "system", type: "sohdict")

    /// The process-wide engine. First touched by `main.swift` at startup.
    static let shared = CoreEngine(
        dictionaryPath: Bundle.main.path(
            forResource: dictionaryResource.name, ofType: dictionaryResource.type))

    enum Dictionary: String {
        case system
        case builtIn = "built-in"
        case none
    }

    let dictionary: Dictionary
    let status: Int32
    let dictionaryStatus: Int32?
    let label: EngineLabel
    let creationMilliseconds: Int
    let pointer: OpaquePointer?

    var isUsable: Bool { pointer != nil }

    /// Opens `dictionaryPath`, falling back to the built-in dictionary when absent or refused.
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
        soh_engine_free(pointer)
    }
}

/// Immutable, thread-safe compiled local language model (`SohLm`, sections 4.11, 6).
/// Opened only from a background queue started at process launch.
final class CoreLm: @unchecked Sendable {
    static let modelResource = (name: "system", type: "sohlm")

    let status: Int32
    let label: LmLabel
    let loadMilliseconds: Int
    let pointer: OpaquePointer?

    var isUsable: Bool { pointer != nil }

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

    var current: CoreLm? {
        lock.lock()
        defer { lock.unlock() }
        return loaded
    }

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

/// Controllable on-device personal learning store (`SohLearner`, sections 4.12, 6).
/// All file I/O (`open`, atomic `0700`/`0600` `save`, `delete`) happens via C ABI off the typing path.
final class CoreLearner: @unchecked Sendable {
    enum Source: String {
        case file
        case empty
        case none
    }

    let source: Source
    let status: Int32
    let fileStatus: Int32?
    let loadMilliseconds: Int
    let pointer: OpaquePointer?

    var isUsable: Bool { pointer != nil }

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
        soh_learner_free(pointer)
    }

    /// Atomically writes the store to `path` (`0700` parent dir, `0600` file) off the typing path.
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

    let userDefaults: UserDefaults
    let debounceSeconds: TimeInterval
    let saveQueue = DispatchQueue(
        label: "com.elsoullabo.inputmethod.SohDev.learner.save", qos: .utility)
    let lock = NSLock()
    var enabled: Bool
    var lastSavedRevision: UInt64
    var pendingSaveWorkItem: DispatchWorkItem?

    static func defaultStoragePath() -> String? {
        guard
            let appSupport = NSSearchPathForDirectoriesInDomains(
                .applicationSupportDirectory, .userDomainMask, true
            ).first, !appSupport.isEmpty
        else { return nil }
        let bundleID = Bundle.main.bundleIdentifier ?? "com.elsoullabo.inputmethod.SohDev"
        return (appSupport as NSString).appendingPathComponent("\(bundleID)/learning.sohlearn")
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

    func performSaveIfDirty() {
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
