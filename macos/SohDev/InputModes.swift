import Foundation

/// The input modes of Soh as the system knows them, and the core mode each
/// one stands for (docs/architecture/core-boundary.md, sections 3.1 and 4.6).
///
/// Info.plist declares two input modes under `ComponentInputModeDict`, the
/// same way the system's own Japanese input method declares its hiragana and
/// roman modes:
///
///     mode key (also the value the system hands to setValue:forTag:client:)
///     com.apple.inputmethod.Japanese   input source <bundle id>.Japanese
///     com.apple.inputmethod.Roman      input source <bundle id>.Roman
///
/// The core's session owns the mode; nothing here stores one. This type only
/// translates identifiers.
enum SystemInputMode {
    /// `kTextServiceInputModeJapanese` and `kTextServiceInputModeRoman` of
    /// TextServices.h, as plain strings.
    static let japaneseModeKey = "com.apple.inputmethod.Japanese"
    static let romanModeKey = "com.apple.inputmethod.Roman"

    /// Suffixes of the two `TISInputSourceID`s in Info.plist.
    private static let japaneseSuffix = ".Japanese"
    private static let romanSuffix = ".Roman"

    static var bundleIdentifier: String {
        Bundle.main.bundleIdentifier ?? "com.elsoullabo.inputmethod.SohDev"
    }

    /// The core mode for an identifier the system uses for one of Soh's
    /// modes. Both spellings are accepted, the mode key and the input source
    /// identifier, because the system uses the first in one place
    /// (`setValue:forTag:client:`) and the second in another (Text Input
    /// Sources). `nil` for anything else.
    static func coreMode(forIdentifier identifier: String) -> UInt32? {
        let own = bundleIdentifier
        switch identifier {
        case japaneseModeKey, own + japaneseSuffix: return SOH_INPUT_MODE_HIRAGANA
        case romanModeKey, own + romanSuffix: return SOH_INPUT_MODE_DIRECT
        default: return nil
        }
    }

    /// The input source identifier of the mode, for asking the system to
    /// select it. `nil` for a mode the system has no source for.
    static func inputSourceIdentifier(forCoreMode mode: UInt32) -> String? {
        switch mode {
        case SOH_INPUT_MODE_HIRAGANA: return bundleIdentifier + japaneseSuffix
        case SOH_INPUT_MODE_DIRECT: return bundleIdentifier + romanSuffix
        default: return nil
        }
    }

    /// True when the identifier names this input method or one of its modes.
    static func isOwnInputSource(_ identifier: String) -> Bool {
        let own = bundleIdentifier
        return identifier == own || identifier.hasPrefix(own + ".")
    }
}
