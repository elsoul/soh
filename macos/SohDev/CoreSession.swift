import Foundation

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
