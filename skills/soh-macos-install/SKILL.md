---
name: soh-macos-install
description: Install the Soh Japanese input method (IME) on an Apple Silicon Mac from the signed GitHub Release, enable the "Soh" and "Soh 英数" input sources, and verify that kana-kanji conversion works. Use when someone asks to install, set up, enable, update or check Soh (soh.elsoul.nl) on macOS, or says Soh does not show up in the input menu.
---

# Install Soh on macOS

Soh is shipped for macOS as an Apple-notarized installer package that puts
`Soh.app` into `/Library/Input Methods/`. Installing it takes four steps:
download and verify, install the package, enable the input sources, check.

Requirements: Apple Silicon (`uname -m` prints `arm64`), macOS 12 or later,
an administrator account (the package installs system-wide).

Identifiers used below:

| What | Identifier |
| --- | --- |
| Input method bundle | `com.elsoullabo.inputmethod.Soh` |
| Hiragana mode ("Soh") | `com.elsoullabo.inputmethod.Soh.Japanese` |
| Alphanumeric mode ("Soh 英数") | `com.elsoullabo.inputmethod.Soh.Roman` |
| Package receipt | `com.elsoullabo.inputmethod.Soh` |
| Input source tool | `/Library/Input Methods/Soh.app/Contents/Resources/sohimctl` |

## 1. Download and verify

If the user already downloaded `Soh-<version>-arm64.dmg` (usually in
`~/Downloads`), use that file. Otherwise fetch the latest release from
https://github.com/elsoul/soh/releases (the download page is
https://soh.elsoul.nl/en/download/):

```bash
VERSION=$(curl -fsSL https://api.github.com/repos/elsoul/soh/releases/latest | sed -n 's/.*"tag_name": *"v\([^"]*\)".*/\1/p')
cd ~/Downloads
curl -fLO "https://github.com/elsoul/soh/releases/download/v$VERSION/Soh-$VERSION-arm64.dmg"
curl -fLO "https://github.com/elsoul/soh/releases/download/v$VERSION/Soh-$VERSION-arm64.dmg.sha256"
shasum -a 256 -c "Soh-$VERSION-arm64.dmg.sha256"
```

The checksum must print `OK`. Stop if it does not.

Mount the image without opening a Finder window and check the package
signature:

```bash
MNT=$(mktemp -d)
hdiutil attach -nobrowse -readonly -mountpoint "$MNT" ~/Downloads/Soh-$VERSION-arm64.dmg
pkgutil --check-signature "$MNT/Install Soh.pkg"
```

Expect `Developer ID Installer: ELSOUL LABO B.V. (WQKVF95A8W)` and
`Notarization: trusted by the Apple notary service`. Stop if either is missing.

## 2. Install the package

The package writes to `/Library/Input Methods`, so it needs administrator
rights. Its `preinstall` stops a running Soh. Its `postinstall` registers
`Soh.app` with LaunchServices and the Text Input Sources service, so in-place
upgrades use the same command.

In a terminal the user controls:

```bash
sudo installer -pkg "$MNT/Install Soh.pkg" -target /
```

When an agent runs the install and `sudo -n true` fails (a password is
needed), never ask for the password in chat. Let macOS ask the user
directly instead:

```bash
osascript -e "do shell script \"/usr/sbin/installer -pkg '$MNT/Install Soh.pkg' -target /\" with prompt \"Install Soh\" with administrator privileges"
```

The user types the password into the system dialog. The install ends with
`installer: The install was successful.` Unmount the image afterwards:

```bash
hdiutil detach "$MNT"
```

Double-clicking `Install Soh.pkg` in Finder does the same thing through the
graphical installer.

## 3. Enable the input sources

Both modes must be enabled: `Soh` for Japanese and `Soh 英数` for
alphanumeric input. In editors, terminals, browsers and chat apps, use
`Soh 英数` instead of macOS `ABC`. Soh then keeps the English or code
words just typed as context for the next Japanese phrase.

```bash
IMCTL="/Library/Input Methods/Soh.app/Contents/Resources/sohimctl"
"$IMCTL" enable com.elsoullabo.inputmethod.Soh
"$IMCTL" enable com.elsoullabo.inputmethod.Soh.Japanese
"$IMCTL" enable com.elsoullabo.inputmethod.Soh.Roman
"$IMCTL" list
```

`sohimctl --dry-run <command>` shows what a changing command would do.

**Known behaviour:** right after a fresh install, `enable` may report success
for all three IDs. The two modes then appear in `list`, but the parent
`com.elsoullabo.inputmethod.Soh` stays `disabled`. While it is disabled,
`select` fails with `OSStatus -50`. To fix it, open the Input Sources editor
once:

```bash
open "x-apple.systempreferences:com.apple.Keyboard-Settings.extension"
```

Then go to **Text Input → Input Sources → Edit…** (テキスト入力 → 入力ソース →
編集…). `Soh` and `Soh 英数` are listed. If they are missing, add them with
**+ → Japanese (日本語) → Soh / Soh 英数**. Click **Done**. Run `"$IMCTL" list`
again. All three Soh entries must now show `enabled`. If Soh still does not
appear, log out and log in once.

Then select Soh:

```bash
"$IMCTL" select com.elsoullabo.inputmethod.Soh.Japanese
"$IMCTL" current   # com.elsoullabo.inputmethod.Soh.Japanese
```

## 4. Verify

`pgrep -lx Soh` shows the running input method process.

For a real typing test, open a new TextEdit document with Soh selected. Type
`nihongo`. The marked text `にほんご` appears. Press Space; it converts to
`日本語`. Press Return to commit it.

For agents that drive the GUI: the test must send individual key presses
(`n`, `i`, `h`, …), the way a keyboard does. A "type this string" action
that injects Unicode text skips the input method, and raw romaji such as
`nihongo` lands in the document. That is a problem with the test, not
with Soh. Close the test document without saving.

## Uninstall

This removes the system-wide installation from step 2 (administrator rights
needed). `macos/scripts/uninstall.sh` in this repository only removes the
per-user development build in `~/Library/Input Methods`.

```bash
IMCTL="/Library/Input Methods/Soh.app/Contents/Resources/sohimctl"
"$IMCTL" select com.apple.keylayout.ABC
for id in com.elsoullabo.inputmethod.Soh.Japanese com.elsoullabo.inputmethod.Soh.Roman com.elsoullabo.inputmethod.Soh; do "$IMCTL" disable "$id"; done
pkill -x Soh
sudo rm -rf "/Library/Input Methods/Soh.app"
sudo pkgutil --forget com.elsoullabo.inputmethod.Soh
```

The local learning store is not touched by this. To clear it first, use the
reset item in Soh's input menu. Entries may stay in the input menu until the
next login.
