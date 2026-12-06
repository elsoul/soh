import Carbon.HIToolbox
import Cocoa

/// Turns a key-down `NSEvent` into `SohKeyEvent`s.
///
/// This is a mechanical translation. What a key means in each state is the
/// core's decision (contract section 4), so modified keys are passed on as
/// they are and nothing is filtered here. The three things the host decides
/// from a key by itself are named at the end: the keys that switch the input
/// mode, the number that picks a candidate, and the key that starts a
/// reconversion.
enum KeyTranslation {
    private static let commandModifiers = SOH_MOD_CONTROL | SOH_MOD_OPTION | SOH_MOD_COMMAND

    /// The core events for one key-down. Never empty.
    ///
    /// It holds more than one event only for a key that types several
    /// characters at once (some layouts have such keys). They are given to
    /// the core in order, so that none of them is dropped.
    static func keyEvents(from event: NSEvent) -> [SohKeyEvent] {
        let modifiers = modifierBits(event.modifierFlags)

        // Keys with a fixed meaning are recognised by virtual key code, so
        // they do not depend on the keyboard layout.
        if let kind = namedKind(keyCode: Int(event.keyCode)) {
            return [SohKeyEvent(kind: kind, codepoint: 0, modifiers: modifiers)]
        }
        let other = [SohKeyEvent(kind: SOH_KEY_OTHER, codepoint: 0, modifiers: modifiers)]

        if modifiers & commandModifiers != 0 {
            // `SohKeyEvent.codepoint` is the character with Shift applied and
            // Control, Option and Command ignored, which is what
            // `charactersIgnoringModifiers` holds: Control+H is "h" there,
            // and Control+Shift+; on a US keyboard is ":". `characters` is
            // not usable here: it is the control character (U+0008 for
            // Control+H), and it loses Shift (";" for Control+Shift+;).
            // Seen on macOS 27.2; see docs/development/macos-dev-build.md.
            guard let scalar = event.charactersIgnoringModifiers?.unicodeScalars.first,
                isPrintable(scalar)
            else { return other }
            return [SohKeyEvent(kind: SOH_KEY_CHAR, codepoint: scalar.value, modifiers: modifiers)]
        }

        // Without those modifiers `characters` is what the key types, with
        // Shift and Caps Lock applied. (`charactersIgnoringModifiers` leaves
        // Caps Lock out, and the contract wants the letter as the system
        // reports it: section 4.3, header note on SOH_MOD_CAPS_LOCK.)
        let typed = (event.characters ?? "").unicodeScalars.prefix(while: isPrintable)
        guard !typed.isEmpty else { return other }
        return typed.map {
            SohKeyEvent(kind: SOH_KEY_CHAR, codepoint: $0.value, modifiers: modifiers)
        }
    }

    // MARK: Keys the host looks at itself

    /// The input mode a key asks for: the 英数 and かな keys of a JIS
    /// keyboard (or keys remapped to them). `nil` for every other key. Which
    /// keys switch the mode is the host's decision (contract section 4.6).
    static func inputMode(forKeyCode keyCode: UInt16) -> UInt32? {
        switch Int(keyCode) {
        case kVK_JIS_Eisu: return SOH_INPUT_MODE_DIRECT
        case kVK_JIS_Kana: return SOH_INPUT_MODE_HIRAGANA
        default: return nil
        }
    }

    /// The number a key carries for picking a candidate: 1 to 9 for the
    /// digit characters, without Control, Option or Command, and `nil` for
    /// everything else. The decision is by character, so the keys of the
    /// numeric keypad count as well, and so does a layout that needs Shift
    /// to produce digits.
    static func candidateNumber(of key: SohKeyEvent) -> UInt32? {
        guard key.kind == SOH_KEY_CHAR, key.modifiers & commandModifiers == 0,
            (0x31...0x39).contains(key.codepoint)
        else { return nil }
        return key.codepoint - 0x30
    }

    /// Control+Shift+R, the key that starts a reconversion of the client's
    /// selection (contract section 4.7).
    static func isReconversionKey(_ key: SohKeyEvent) -> Bool {
        let relevant = commandModifiers | SOH_MOD_SHIFT
        return key.kind == SOH_KEY_CHAR
            && key.modifiers & relevant == SOH_MOD_CONTROL | SOH_MOD_SHIFT
            && (key.codepoint == 0x52 || key.codepoint == 0x72)
    }

    /// Keys that transition a composing session into conversion: Space
    /// (including Shift+Space) and the five Control script-form keys
    /// (J, K, L without Shift; `;` and `:` with or without Shift; section 4.1).
    /// Used only to decide when to refresh surrounding context before handing
    /// the key to the core.
    static func isConversionTrigger(_ key: SohKeyEvent) -> Bool {
        if key.modifiers & commandModifiers == 0 {
            return key.kind == SOH_KEY_SPACE
                || (key.kind == SOH_KEY_CHAR && key.codepoint == 0x20)
        }
        guard key.kind == SOH_KEY_CHAR, key.modifiers & commandModifiers == SOH_MOD_CONTROL else {
            return false
        }
        if key.codepoint == 0x3A || key.codepoint == 0x3B { return true }
        guard key.modifiers & SOH_MOD_SHIFT == 0 else { return false }
        switch key.codepoint {
        case 0x4A, 0x6A, 0x4B, 0x6B, 0x4C, 0x6C: return true
        default: return false
        }
    }

    /// Keys that grow or shrink the focused conversion segment while `CONVERTING`:
    /// Shift+Left, Shift+Right, Control+I, and Control+O (contract section 4.5).
    /// Routed through `conversionQueue` so tail re-planning with the local LM
    /// stays on interactive performance cores.
    static func isSegmentResizeKey(_ key: SohKeyEvent) -> Bool {
        let relevant = commandModifiers | SOH_MOD_SHIFT
        if key.kind == SOH_KEY_LEFT || key.kind == SOH_KEY_RIGHT {
            return key.modifiers & relevant == SOH_MOD_SHIFT
        }
        if key.kind == SOH_KEY_CHAR && key.modifiers & relevant == SOH_MOD_CONTROL {
            switch key.codepoint {
            case 0x49, 0x69, 0x4F, 0x6F: return true
            default: return false
            }
        }
        return false
    }

    // MARK: Pieces

    private static func namedKind(keyCode: Int) -> UInt32? {
        switch keyCode {
        case kVK_Return, kVK_ANSI_KeypadEnter: return SOH_KEY_ENTER
        case kVK_Space: return SOH_KEY_SPACE
        case kVK_Delete: return SOH_KEY_BACKSPACE
        case kVK_Escape: return SOH_KEY_ESCAPE
        case kVK_Tab: return SOH_KEY_TAB
        case kVK_LeftArrow: return SOH_KEY_LEFT
        case kVK_RightArrow: return SOH_KEY_RIGHT
        case kVK_UpArrow: return SOH_KEY_UP
        case kVK_DownArrow: return SOH_KEY_DOWN
        case kVK_ForwardDelete: return SOH_KEY_DELETE_FORWARD
        case kVK_Home: return SOH_KEY_HOME
        case kVK_End: return SOH_KEY_END
        default: return nil
        }
    }

    /// Function keys arrive as private-use scalars (U+F700...) and some keys
    /// as control characters; neither is a printable character.
    private static func isPrintable(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.properties.generalCategory {
        case .control, .privateUse, .unassigned, .surrogate, .lineSeparator, .paragraphSeparator:
            return false
        default:
            return true
        }
    }

    private static func modifierBits(_ flags: NSEvent.ModifierFlags) -> UInt32 {
        var bits: UInt32 = 0
        if flags.contains(.shift) { bits |= SOH_MOD_SHIFT }
        if flags.contains(.control) { bits |= SOH_MOD_CONTROL }
        if flags.contains(.option) { bits |= SOH_MOD_OPTION }
        if flags.contains(.command) { bits |= SOH_MOD_COMMAND }
        if flags.contains(.capsLock) { bits |= SOH_MOD_CAPS_LOCK }
        return bits
    }
}
