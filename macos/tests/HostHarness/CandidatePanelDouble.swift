import Cocoa

/// Stand-in for the real candidate panel (macos/SohDev/CandidatePanel.swift)
/// in the host harness. It has the same static interface and records what the
/// controller asked for instead of putting a window on the screen.
@MainActor
enum CandidatePanel {
    private(set) static var shown: CandidateListModel?
    private(set) static var anchor = NSRect.zero
    private(set) static var showCount = 0
    private static var owner: ObjectIdentifier?

    static func show(
        _ model: CandidateListModel, anchor: NSRect, clientLevel: Int, owner: ObjectIdentifier
    ) {
        shown = model
        self.anchor = anchor
        self.owner = owner
        showCount += 1
    }

    static func hide(owner: ObjectIdentifier) {
        guard self.owner == owner else { return }
        shown = nil
        self.owner = nil
    }

    static func isShowing(owner: ObjectIdentifier) -> Bool {
        self.owner == owner
    }
}
