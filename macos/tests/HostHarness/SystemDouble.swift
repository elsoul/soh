/// Stand-in, in the host harness, for what Text Input Sources reports as the
/// selected keyboard input source. The harness never reads or changes the
/// real one, so its result does not depend on what is selected on the Mac.
enum SystemDouble {
    /// What the "system" has selected. Scenarios change it the way a user
    /// or another process would.
    nonisolated(unsafe) static var selection = InputSourceMonitor.Selection.soh(
        inputMode: SOH_INPUT_MODE_HIRAGANA)

    /// Makes the monitor ask this double. Called before any controller is
    /// created, because a controller asks when it is created.
    static func install() {
        InputSourceMonitor.shared.selection = { SystemDouble.selection }
    }

    static func select(_ mode: UInt32) {
        selection = .soh(inputMode: mode)
    }
}
