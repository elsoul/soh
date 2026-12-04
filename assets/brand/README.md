# Soh Brand Assets (`assets/brand/`)

Canonical drop-in location for official Soh visual assets (app icons, key visuals, OGP images) used across:

- Public repository `README.md` / `README.ja.md`
- `https://soh.elsoul.nl` (landing page, hero, OGP)
- macOS app icon (`.icns`) and monochrome menu bar template icons
- Linux Ubuntu GNOME / IBus icon

## Expected Filenames

| File | Format / Size | Usage |
| --- | --- | --- |
| `soh-icon-1024.png` | PNG `1024×1024` (sRGB, transparent or rounded-safe) | Source for macOS `.icns` and Linux `hicolor` icon |
| `soh-menubar-jp.svg` / `soh-menubar-en.svg` | Monochrome vector SVG (template mask) | macOS menu bar & Linux IBus status icon (light/dark auto-invert) |
| `soh-hero-light.png` / `soh-hero-dark.png` | PNG `2400×1350` (16:9, 2×) | README hero & `soh.elsoul.nl` first-view visual |
| `soh-ogp-1200x630.png` | PNG `1200×630` | Social share card (X, GitHub social preview, OpenGraph) |

> **Privacy rule (`AGENTS.md`)**: Commit only official brand artwork and synthetic UI illustrations here. Never place real work screenshots or personal text in this directory.

## Adopted key visuals

The approved cosmic-ore pearl-marble tablet with a **Hinomaru ruby (`#BC1626`)** gemstone is the product artwork (evoking the Japanese Hinomaru motif and harmonizing with ELSOUL LABO's red accent). The dark hero is the primary key visual; the light hero provides the matching appearance for light backgrounds. The three exported PNGs use the official ELSOUL LABO logo variant for their background.

The hero files are used by both READMEs through a `<picture>` element. The OGP file is the 1200×630 sharing image; uploading it to repository or site social-preview settings is a separate integration step.

### Canonical copy

- **English headline:** Japanese input that reads intent.
- **Japanese headline:** 意図を読む、日本語入力。
- **Description:** Japanese input that reads intent — local-first Japanese IME in Rust with a 39 MB on-device LM for macOS & Linux.

Use [soh-brand-copy.json](soh-brand-copy.json) when integrating this copy into the site. The visual contains the short English headline, Japanese headline, and platform compatibility row; the full Description remains selectable text in the README and site metadata.

### Source artwork and credits

Platform artwork is retained in `sources/`. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for its source and attribution. Official logos retain their original paths, colors, transparent regions, and proportions; use the supplied light or dark variant.

**Soh vector logos:** Adopted wordmark, Hinomaru ruby emblem (`soh-symbol-ruby.svg` / `soh-symbol-ruby-inverse.svg`), and horizontal signatures (`soh-logo-horizontal-dark.svg` / `soh-logo-horizontal-light.svg`) live in [`logos/`](logos/) using the Hinomaru ruby accent (`#BC1626`) and neutral obsidian ink (`#1D1D20`) / warm paper (`#F7F7F3`). macOS menu-bar template icons (`あ` / `A`) are generated at build time by `macos/tools/make-icon.swift`.

**Platform row (R66):** The approved hero/OGP now identify macOS and **Ubuntu** using the corresponding official macOS wordmark and Ubuntu Circle of Friends artwork. The macOS & Linux Description remains unchanged; the Ubuntu host is the tested Linux target. Ubuntu-logo rights and compatibility attribution are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
