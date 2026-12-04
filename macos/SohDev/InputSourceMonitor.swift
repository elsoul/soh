import Carbon
import Cocoa

/// Watches which keyboard input source is selected, from inside the input
/// method process (docs/architecture/core-boundary.md, section 3.1).
///
/// Two things can change without the active input context being told:
///
/// - Another process selects a different input source. The context may get
///   neither a commit request nor a deactivation; its composition would stay
///   in the core and be drawn again later. As soon as the monitor sees that
///   Soh is no longer selected, it has the context commit, without waiting.
/// - The selection moves between Soh's own input modes. The monitor hands
///   the mode to the context, which passes it to its session.
///
/// It is also where a context asks what the system has selected, when it is
/// created and when it is activated.
///
/// The notification is a system-wide distributed notification on this Mac.
/// The host only receives it; nothing is posted and nothing leaves the
/// machine.
///
/// Like the input controllers it talks to, the monitor is used on the main
/// thread only: InputMethodKit calls the controllers there, and distributed
/// notifications are delivered there. That confinement, checked at each
/// entry, is what stands behind `nonisolated(unsafe)`.
final class InputSourceMonitor: NSObject {
    nonisolated(unsafe) static let shared = InputSourceMonitor()

    /// What Text Input Sources reports as selected, as far as the host cares.
    enum Selection: Equatable {
        /// An input source of something else.
        case other
        /// One of Soh's. `inputMode` is the core mode it stands for, or
        /// `nil` when the source is Soh's but not a mode the host knows.
        case soh(inputMode: UInt32?)
    }

    /// The selected keyboard input source. A property so that the host
    /// harness can stand in for the system.
    var selection: () -> Selection = InputSourceMonitor.readSelection

    /// The context that was activated last and has not been deactivated.
    private weak var activeController: SohInputController?
    private var isObserving = false

    func start() {
        dispatchPrecondition(condition: .onQueue(.main))
        guard !isObserving else { return }
        isObserving = true
        // AppKit suspends distributed notifications for an application that
        // is not active, and an input method never is. Immediate delivery is
        // the suspension behavior that still gets through.
        DistributedNotificationCenter.default().addObserver(
            self, selector: #selector(selectedSourceChanged(_:)),
            name: NSNotification.Name(kTISNotifySelectedKeyboardInputSourceChanged as String),
            object: nil, suspensionBehavior: .deliverImmediately)
    }

    func contextActivated(_ controller: SohInputController) {
        dispatchPrecondition(condition: .onQueue(.main))
        activeController = controller
    }

    func contextDeactivated(_ controller: SohInputController) {
        dispatchPrecondition(condition: .onQueue(.main))
        if activeController === controller { activeController = nil }
    }

    /// The process is about to exit on `SIGTERM`. Commit any composition open
    /// in the active context before running `finish`.
    func processWillTerminate(then finish: @escaping () -> Void = {}) {
        dispatchPrecondition(condition: .onQueue(.main))
        if let controller = activeController {
            controller.processWillTerminate(then: finish)
        } else {
            finish()
        }
    }

    @objc private func selectedSourceChanged(_ notification: Notification) {
        selectedSourceDidChange()
    }

    /// What the notification leads to. Not private so that the host harness
    /// can run it; the notification itself is the system's.
    ///
    /// There is no wait before the commit. When the user switches with the
    /// system's own shortcut, the context also receives a commit request and
    /// a deactivation, before or after this. Whichever comes first commits;
    /// the session is idle for the other, which then inserts nothing.
    ///
    /// The context stays the active one after a commit from here: the system
    /// has not deactivated it, and it may not activate it again when Soh is
    /// selected later.
    func selectedSourceDidChange() {
        dispatchPrecondition(condition: .onQueue(.main))
        let selected = selection()
        Diagnostics.inputSourceChanged(
            sohSelected: selected != .other, contextActive: activeController != nil)
        guard let controller = activeController else { return }
        switch selected {
        case .other:
            controller.inputSourceLeftWithoutDeactivation()
        case .soh(let inputMode):
            if let inputMode { controller.systemSelectedInputMode(inputMode) }
        }
    }

    /// Asks Text Input Sources for the selected keyboard input source. When
    /// the answer cannot be read, this reports "not Soh": committing what is
    /// displayed is the safe side, since it only ends a composition early.
    static func readSelection() -> Selection {
        guard let source = TISCopyCurrentKeyboardInputSource()?.takeRetainedValue(),
            let raw = TISGetInputSourceProperty(source, kTISPropertyInputSourceID)
        else { return .other }
        let selected = Unmanaged<CFString>.fromOpaque(raw).takeUnretainedValue() as String
        guard SystemInputMode.isOwnInputSource(selected) else { return .other }
        return .soh(inputMode: SystemInputMode.coreMode(forIdentifier: selected))
    }
}
