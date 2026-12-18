import Cocoa
import InputMethodKit

extension SohInputController {
    // MARK: Input menu (contract section 4.12)

    func buildInputMenu() -> NSMenu? {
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

    // MARK: Input mode (sections 3.1 and 4.6)

    /// The selected input source moved between Soh's modes and this context
    /// may not have been told. Called by `InputSourceMonitor`.
    func systemSelectedInputMode(_ mode: UInt32) {
        setInputMode(mode, reason: .sourceChanged, client: client())
    }

    /// Hands the session the mode the system is in now, if it is one of
    /// Soh's. Used when the context is created and when it is activated.
    func adoptSystemInputMode(_ reason: Diagnostics.InputModeReason, client: IMKTextInput?) {
        guard case .soh(let mode?) = InputSourceMonitor.shared.selection() else { return }
        setInputMode(mode, reason: reason, client: client)
    }

    /// 英数 or かな was pressed: switches the session first, then asks the
    /// system to select that mode's input source if not already selected.
    func switchInputMode(to mode: UInt32, client: IMKTextInput) {
        setInputMode(mode, reason: .key, client: client)
        guard InputSourceMonitor.shared.selection() != .soh(inputMode: mode),
            let identifier = SystemInputMode.inputSourceIdentifier(forCoreMode: mode)
        else { return }
        Diagnostics.inputSourceRequested(mode: mode)
        client.selectMode(identifier)
    }

    /// Hands a mode to the session. An open composition is committed by the
    /// core before the switch, and that commit is inserted into the client.
    func setInputMode(
        _ mode: UInt32, reason: Diagnostics.InputModeReason, client: IMKTextInput?
    ) {
        if let running = clientCall {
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
            if case .success(let response) = core.setInputMode(mode) {
                Diagnostics.inputMode(
                    reason, requested: mode, mode: response.inputMode, committedLenUTF16: 0)
            }
        case .success(let response):
            Diagnostics.inputMode(
                reason, requested: mode, mode: response.inputMode,
                committedLenUTF16: response.commit.utf16.count)
            guard !response.commit.isEmpty, let client else { return }
            endCount += 1
            apply(response, to: client)
        }
    }

    var isComposing: Bool {
        guard case .success(let now) = core.snapshot() else { return false }
        return now.state != SOH_STATE_IDLE
    }

    // MARK: Reconversion (section 4.7)

    /// Control+Shift+R while idle in hiragana mode: reads the text the
    /// client has selected and asks the core to convert it again.
    func startReconversion(client: IMKTextInput) -> Bool {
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
            apply(response, to: client)
            return true
        }
    }

    // MARK: Ending a composition from the host side (contract section 3)

    /// Commits the composition to the same client and returns to IDLE.
    func flush(_ event: Diagnostics.Lifecycle, sender: Any!) {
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

    /// Drops the composition without inserting anything.
    func discard(_ event: Diagnostics.Lifecycle) {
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

    /// On activation: drops a stale composition if the client already cleared
    /// its marked text while this context was not told (section 3.1).
    func dropCompositionTheClientEnded(_ sender: Any!) {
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
}
