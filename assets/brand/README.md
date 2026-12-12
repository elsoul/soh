# Soh Brand Assets (`assets/brand/`)

Canonical drop-in location for official Soh visual assets (app icons, key visuals, OGP images) used across:

- Public repository `README.md` / `README.ja.md`
- `https://soh.elsoul.nl` (landing page, hero, OGP)
- macOS app icon (`.icns`) and monochrome menu bar template icons
- Linux Ubuntu GNOME / IBus icon
- Windows 10 / 11 (TSF) installer & taskbar / language-bar integration

## Expected Filenames

| File | Format / Size | Usage |
| --- | --- | --- |
| `soh-icon-1024.png` | PNG `1024×1024` (sRGB, transparent or rounded-safe) | Source for macOS `.icns`, Linux `hicolor`, and Windows `.ico` |
| `soh-menubar-jp.svg` / `soh-menubar-en.svg` | Monochrome vector SVG (template mask) | macOS menu bar & Linux IBus status icon (light/dark auto-invert) |
| `soh-hero-light.png` / `soh-hero-dark.png` | PNG `2400×1350` (16:9, 2×) | README hero & `soh.elsoul.nl` first-view visual |
| `soh-ogp-1200x630.png` | PNG `1200×630` | Social share card (X, GitHub social preview, OpenGraph) |

> **Privacy rule (`AGENTS.md`)**: Commit only official brand artwork and synthetic UI illustrations here. Never place real work screenshots or personal text in this directory.

## Adopted key visuals

The approved cosmic-ore pearl-marble tablet with a **Hinomaru ruby (`#BC1626`)** gemstone is the product artwork (evoking the Japanese Hinomaru motif and harmonizing with ELSOUL LABO's red accent). The dark hero is the primary key visual; the light hero provides the matching appearance for light backgrounds. The three exported PNGs use the official ELSOUL LABO horizontal vector mark for their background and lock the left typographic column optically to the top and bottom horizons of the stone tablet on an Ulm invisible grid.

The hero files are used by both READMEs through a `<picture>` element. The OGP file is the `1200×630` sharing image; uploading it to repository or site social-preview settings is a separate integration step.

### Canonical copy

- **English headline:** Japanese input that reads intent.
- **Japanese headline:** 意図を読む、日本語入力。
- **Description:** Japanese input that reads intent — local-first Japanese IME in Rust with an on-device 100% Apache-2.0 LM for macOS, Ubuntu & Windows.

Use [soh-brand-copy.json](soh-brand-copy.json) when integrating this copy into the site. The visual renders the short English headline, Japanese headline, and three-platform official vector lockups (`macOS`, `Ubuntu`, `Windows`) under `Runs on`; the full Description remains selectable text in the README and site metadata.

### Source artwork and credits

Platform artwork is retained in `sources/`. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for its source and attribution. Official vector marks and wordmarks retain their original letterform and emblem curves without substituting typed UI font text; use the supplied light or dark variant.

**Soh vector logos:** Adopted wordmark, Hinomaru ruby emblem (`soh-symbol-ruby.svg` / `soh-symbol-ruby-inverse.svg`), and horizontal signatures (`soh-logo-horizontal-dark.svg` / `soh-logo-horizontal-light.svg`) live in [`logos/`](logos/) using the Hinomaru ruby accent (`#BC1626`) and neutral obsidian ink (`#1D1D20`) / warm paper (`#F7F7F3`). macOS menu-bar template icons (`あ` / `A`) are generated at build time by `macos/tools/make-icon.swift`.

**Platform row (R72):** The approved hero and OGP visuals identify **macOS**, **Ubuntu**, and **Windows** under `Runs on` using official distributed vector marks and vector wordmarks (`sources/macos-official-lockup-{dark,light}-import.svg`, `sources/ubuntu-official-lockup-{dark,light}-import.svg`, and `sources/windows-official-lockup-{dark,light}-import.svg`, zero typed UI font characters). Platform trademark and compatibility notices are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
