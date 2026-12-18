import Cocoa
import InputMethodKit

extension SohInputController {
    /// A call that changes the client's text, while it runs.
    struct ClientCall {
        let kind: Diagnostics.ClientCall
        /// What the client asked for from inside the call, oldest first.
        /// Nothing has been done for these yet.
        var endings: [Diagnostics.Lifecycle] = []
        /// The input mode to switch to once the call has returned.
        var inputMode: (mode: UInt32, reason: Diagnostics.InputModeReason)?
    }

    // MARK: Applying a response (contract section 4, steps 1 to 3)

    func apply(_ response: CoreResponse, to client: IMKTextInput) {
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
    func renderCandidates(_ response: CoreResponse, client: IMKTextInput) {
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

    func hideCandidates() {
        let owner = ObjectIdentifier(self)
        MainActor.assumeIsolated { CandidatePanel.hide(owner: owner) }
    }

    /// Whether this context's candidate list is on screen. Asked of the
    /// panel; the host keeps no flag of its own.
    var candidatesAreShown: Bool {
        let owner = ObjectIdentifier(self)
        return MainActor.assumeIsolated { CandidatePanel.isShowing(owner: owner) }
    }

    // MARK: Changing the client's text
    //
    // The only three places that change text in the client. Each updates the
    // host's copy first and then goes through `callClient`, which remembers
    // what the client asks for from inside the call and settles it after the
    // call has returned (section 3.1).

    func insert(_ text: String, into client: IMKTextInput) {
        renderedPreedit = ""
        callClient(.insert, client) {
            client.insertText(text, replacementRange: Self.insertionPoint)
        }
    }

    func showMarkedText(for response: CoreResponse, in client: IMKTextInput) {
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

    func clearMarkedText(in client: IMKTextInput) {
        renderedPreedit = ""
        callClient(.mark, client) {
            client.setMarkedText(
                "", selectionRange: NSRange(location: 0, length: 0),
                replacementRange: Self.insertionPoint)
        }
    }

    func callClient(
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
    func settle(_ call: ClientCall, client: IMKTextInput) {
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
}

/// Marked text for one response, with ranges taken from the `_utf16` fields.
///
/// Draws thin (`NSUnderlineStyle.single`) underline for composing text and
/// non-focused segments, and thick (`.thick`) for the focused segment, with
/// `NSMarkedClauseSegment` per segment and no explicit underline color so the
/// client's text color stays legible in light and dark mode.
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
