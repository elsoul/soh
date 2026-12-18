import Foundation

// Thin Swift value types and non-file learner helpers over include/soh_core.h
// (ABI version 6). Borrowed text is copied out of session memory immediately
// after each C ABI call (contract section 5).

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

    init(_ raw: SohResponse) {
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
/// log. By contract (section 4.8) it never contains user text. Only the core
/// bridge can build one, from `soh_engine_dictionary_label` (cut down to a
/// short run of plain ASCII) or `.unavailable`.
struct EngineLabel: Sendable {
    let text: String

    static let unavailable = EngineLabel(text: "unavailable")

    private init(text: String) {
        self.text = text
    }

    init(_ raw: SohStr) {
        text = sanitizeLabel(raw)
    }
}

/// The short ASCII name of a loaded local small language model, for the
/// diagnostic log. By contract (section 4.11) it never contains user text.
/// Only the core bridge can build one, from `soh_lm_label` or `.unavailable`.
struct LmLabel: Sendable {
    let text: String

    static let unavailable = LmLabel(text: "unavailable")

    private init(text: String) {
        self.text = text
    }

    init(_ raw: SohStr) {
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
func copyText(_ text: SohStr) -> String {
    guard let base = text.ptr, text.len_bytes > 0 else { return "" }
    return String(decoding: UnsafeBufferPointer(start: base, count: text.len_bytes), as: UTF8.self)
}

/// Non-text counts and mutation revision of a personal learning store, safe
/// to log or inspect (contract section 4.12).
struct CoreLearnerStats: Equatable, Sendable {
    let unigramCount: UInt32
    let pairCount: UInt32
    let revision: UInt64

    static let empty = CoreLearnerStats(unigramCount: 0, pairCount: 0, revision: 0)

    init(_ raw: SohLearnerStats) {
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

extension CoreLearner {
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
}

extension CoreLearnerStore {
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
}
