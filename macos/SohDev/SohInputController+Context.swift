import Cocoa
import InputMethodKit

/// Non-text digest used to detect whether a surrounding-text snapshot changed
/// without retaining any client text in Swift memory (section 7).
struct ContextDigest: Equatable {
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

extension SohInputController {
    // MARK: Work context, local LM, personal learning, and Secure Event Input (sections 4.9–4.12, 7)

    var effectiveFeatures: UInt32 {
        var flags = Self.defaultFeatures
        if !learnerStore.isEnabled {
            flags &= ~SOH_FEATURE_PERSONAL_LEARNING
        }
        return flags
    }

    func applyInitialFeatures() {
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
    func syncSecureInputWhenIdle(client: IMKTextInput?) {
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
    func prepareContextForConversion(client: IMKTextInput) {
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

    func syncSurroundingContext(from client: IMKTextInput) {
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

    func disableForSecureInput(client: IMKTextInput?) {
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
    func attachLmIfReady(client: IMKTextInput?) -> Bool {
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
    func attachLearnerIfReady(client: IMKTextInput?) -> Bool {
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

    func ensureDefaultFeatures(client: IMKTextInput?) -> Bool {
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

    func handleFeatureFailure(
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
    /// context, LM, and personal learning tracking in sync with the core.
    func resetCoreSession() {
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
