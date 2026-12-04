import Cocoa

/// A borderless panel that shows candidates without taking key focus from
/// the client application. Its surface is Liquid Glass where the system has
/// it and an opaque background elsewhere (see `CandidateBackdrop`).
///
/// Chosen over `IMKCandidates` because that class identifies candidates by
/// their string (`candidateStringIdentifier:`), keeps its own selection
/// (`selectedCandidate`, `candidateSelectionChanged:`) and takes key events
/// before the controller by default. Each of those would put a second copy
/// of the selection on the host side.
@MainActor
final class CandidatePanel {
    private static var instance: CandidatePanel?

    /// Shows or updates the list for `owner` next to `anchor` (screen
    /// coordinates of the line at the start of the focused segment).
    static func show(
        _ model: CandidateListModel, anchor: NSRect, clientLevel: Int, owner: ObjectIdentifier
    ) {
        let panel = instance ?? CandidatePanel()
        instance = panel
        panel.present(model, anchor: anchor, clientLevel: clientLevel, owner: owner)
    }

    /// Hides the list if `owner` is the controller that showed it, and drops
    /// what it showed.
    static func hide(owner: ObjectIdentifier) {
        guard let panel = instance, panel.owner == owner else { return }
        panel.dismiss()
    }

    /// Whether the list of `owner` is on screen. The controller asks this
    /// instead of remembering it: a digit picks a candidate only while the
    /// list it numbers is shown (contract section 4.2).
    static func isShowing(owner: ObjectIdentifier) -> Bool {
        instance?.owner == owner
    }

    private let window: NSPanel
    private let listView = CandidateListView()
    private var owner: ObjectIdentifier?

    private init() {
        window = NonKeyPanel(
            contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered, defer: true)
        window.isFloatingPanel = true
        window.hidesOnDeactivate = false
        window.isReleasedWhenClosed = false
        window.isOpaque = false
        window.backgroundColor = .clear
        window.hasShadow = true
        window.animationBehavior = .none
        // Candidates are chosen with the keyboard only (contract section 8).
        // A click on the panel is not handled here; it goes to whatever
        // window is under the panel.
        window.ignoresMouseEvents = true
        window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
        window.contentView = CandidateBackdrop.install(listView)
    }

    private func present(
        _ model: CandidateListModel, anchor: NSRect, clientLevel: Int, owner: ObjectIdentifier
    ) {
        listView.model = model
        let size = listView.preferredSize()
        let origin = frameOrigin(for: size, anchor: anchor)
        window.setFrame(NSRect(origin: origin, size: size), display: true)
        // One above the client window, as IMKTextInput.windowLevel documents,
        // and never below ordinary pop-up menus.
        let popUpLevel = Int(CGWindowLevelForKey(.popUpMenuWindow))
        window.level = NSWindow.Level(rawValue: max(clientLevel + 1, popUpLevel))
        self.owner = owner
        window.orderFrontRegardless()
    }

    /// Takes the list off the screen without keeping its content.
    ///
    /// The model is replaced by the empty one, which releases the candidate
    /// strings. The window is then redrawn, empty and shrunk to the smallest
    /// size it takes (one point, or the minimum of the glass view), while it
    /// still has a surface to draw into, so the image of the last list is
    /// replaced as well. Only after that is it ordered out. Candidate text
    /// is thus referenced by the panel only while a list is on screen.
    private func dismiss() {
        listView.model = .empty
        window.setFrame(
            NSRect(origin: window.frame.origin, size: NSSize(width: 1, height: 1)), display: true)
        window.orderOut(nil)
        owner = nil
    }

    private func frameOrigin(for size: NSSize, anchor: NSRect) -> NSPoint {
        let gap: CGFloat = 4
        let fallbackFrame = NSRect(x: 0, y: 0, width: 1280, height: 720)
        guard isUsable(anchor) else {
            Diagnostics.candidateAnchorUnavailable()
            // Keep the panel where it is if it is already up; otherwise use
            // a corner of the main screen.
            if window.isVisible { return window.frame.origin }
            let visible = NSScreen.main?.visibleFrame ?? fallbackFrame
            return NSPoint(x: visible.minX + 16, y: visible.minY + 16)
        }
        let screen = NSScreen.screens.first { $0.frame.contains(anchor.origin) } ?? NSScreen.main
        let visible = screen?.visibleFrame ?? fallbackFrame
        var x = anchor.minX
        var y = anchor.minY - gap - size.height  // below the line
        if y < visible.minY { y = anchor.maxY + gap }  // no room: above it
        x = max(visible.minX, min(x, visible.maxX - size.width))
        y = max(visible.minY, min(y, visible.maxY - size.height))
        return NSPoint(x: x, y: y)
    }

    /// Some clients answer with a zero or non-finite rectangle.
    private func isUsable(_ rect: NSRect) -> Bool {
        let values = [rect.origin.x, rect.origin.y, rect.size.width, rect.size.height]
        return values.allSatisfy(\.isFinite) && rect != .zero
    }
}

/// Never becomes key or main, so the client keeps the keyboard.
private final class NonKeyPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}
