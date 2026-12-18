#!/usr/bin/env python3
"""Validation and statistics script for Soh ranking data (data/ranking/*.tsv).

Uses Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import collections
import pathlib
import re
import sys

DIR = pathlib.Path(__file__).resolve().parent
WORD_PAIRS_PATH = DIR / "word-pairs.tsv"
WORD_PREFS_PATH = DIR / "word-preferences.tsv"

EXPECTED_PAIRS_HEADER = [
    "target_surface",
    "target_reading",
    "cue_surface",
    "cue_reading",
    "position",
    "weight",
    "group",
]
EXPECTED_PREFS_HEADER = [
    "surface",
    "reading",
    "weight",
    "note",
]

VALID_POSITIONS = {"before", "after", "either"}
VALID_WEIGHTS = {"1", "2", "3"}

# Hiragana (ぁ-ゖ, ゝ-ゞ) and prolonged sound mark (ー)
READING_RE = re.compile(r"^[\u3041-\u3096\u309d\u309e\u30fc]+$")


def is_hiragana(ch: str) -> bool:
    return "\u3041" <= ch <= "\u3096"


def is_stem_kana(ch: str) -> bool:
    return "\u3041" <= ch <= "\u309f"


def is_kana(ch: str) -> bool:
    return ("\u3041" <= ch <= "\u309f") or ("\u30a0" <= ch <= "\u30ff")


def check_kana_affix(surface: str, reading: str) -> bool:
    """Verify leading/trailing hiragana in surface agrees with reading."""
    # Trailing hiragana
    i = len(surface)
    while i > 0 and is_hiragana(surface[i - 1]):
        i -= 1
    trailing = surface[i:]
    if trailing and not reading.endswith(trailing):
        return False
    # Leading hiragana
    j = 0
    while j < len(surface) and is_hiragana(surface[j]):
        j += 1
    leading = surface[:j]
    if leading and not reading.startswith(leading):
        return False
    return True


def extract_stem(surface: str, reading: str) -> tuple[str, str, bool]:
    """Strip common trailing hiragana from surface and reading.

    Matches `crates/soh-core/src/dict/ranking/mod.rs::extract_stem`: returns
    `(stem_surface, stem_reading, exact)`, falling back to exact matching
    `(surface, reading, True)` when stripping would empty either side or leaves
    a pure-kana word untouched.
    """
    s_end = len(surface)
    r_end = len(reading)
    while (
        s_end > 0
        and r_end > 0
        and surface[s_end - 1] == reading[r_end - 1]
        and is_stem_kana(surface[s_end - 1])
    ):
        s_end -= 1
        r_end -= 1
    if (
        s_end == 0
        or r_end == 0
        or (s_end == len(surface) and all(is_kana(ch) for ch in surface))
    ):
        return surface, reading, True
    return surface[:s_end], reading[:r_end], False


def read_utf8_lines(path: pathlib.Path, errors: list[str]) -> list[str] | None:
    if not path.exists():
        errors.append(f"{path.name}: file does not exist")
        return None
    try:
        raw = path.read_bytes()
    except OSError as exc:
        errors.append(f"{path.name}: failed to read file: {exc}")
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        errors.append(f"{path.name}: invalid UTF-8: {exc}")
        return None
    if text.startswith("\ufeff"):
        errors.append(f"{path.name}: UTF-8 BOM is not allowed")
    return text.splitlines()


def validate_word_pairs(errors: list[str], warnings: list[str]) -> dict:
    lines = read_utf8_lines(WORD_PAIRS_PATH, errors)
    stats = {
        "rows": 0,
        "groups": set(),
        "targets": set(),
        "target_stems": collections.defaultdict(set),
        "cues": set(),
        "cue_stems": set(),
        "target_readings": set(),
        "positions": collections.Counter(),
        "weights": collections.Counter(),
        "section_rows": collections.Counter(),
        "section_groups": collections.defaultdict(set),
        "group_targets": collections.defaultdict(set),
    }
    if lines is None:
        return stats

    header_seen = False
    current_section = "(未分類)"
    seen_rows: set[tuple[str, str, str, str, str]] = set()
    seen_stems: dict[tuple[str, str, bool, str, str, bool, str], tuple[int, str]] = {}
    seen_stem_positions: dict[
        tuple[str, str, bool, str, str, bool], dict[str, tuple[int, str]]
    ] = collections.defaultdict(dict)
    # group -> cue_stem -> target_stem -> list[tuple[int, int, str, str]]
    group_cue_targets: dict[
        str,
        dict[
            tuple[str, str, bool],
            dict[tuple[str, str, bool], list[tuple[int, int, str, str]]],
        ],
    ] = collections.defaultdict(
        lambda: collections.defaultdict(lambda: collections.defaultdict(list))
    )

    for lineno, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        if line.startswith("#"):
            m = re.match(r"^#\s*===\s*(.+?)\s*===\s*$", line)
            if m:
                current_section = m.group(1)
            continue

        cols = line.split("\t")
        if not header_seen:
            header_seen = True
            if cols != EXPECTED_PAIRS_HEADER:
                errors.append(
                    f"{WORD_PAIRS_PATH.name}:{lineno}: unexpected header {cols!r}, "
                    f"expected {EXPECTED_PAIRS_HEADER!r}"
                )
            continue

        if len(cols) != len(EXPECTED_PAIRS_HEADER):
            errors.append(
                f"{WORD_PAIRS_PATH.name}:{lineno}: expected {len(EXPECTED_PAIRS_HEADER)} columns, "
                f"got {len(cols)}"
            )
            continue

        (
            target_surface,
            target_reading,
            cue_surface,
            cue_reading,
            position,
            weight_str,
            group,
        ) = cols

        for col_name, val in zip(EXPECTED_PAIRS_HEADER, cols):
            if val == "" or val != val.strip():
                errors.append(
                    f"{WORD_PAIRS_PATH.name}:{lineno}: empty or padded field '{col_name}': {val!r}"
                )

        if not READING_RE.match(target_reading):
            errors.append(
                f"{WORD_PAIRS_PATH.name}:{lineno}: invalid target_reading {target_reading!r}"
            )
        elif not check_kana_affix(target_surface, target_reading):
            errors.append(
                f"{WORD_PAIRS_PATH.name}:{lineno}: target kana affix mismatch "
                f"{target_surface!r}/{target_reading!r}"
            )
        if not READING_RE.match(cue_reading):
            errors.append(
                f"{WORD_PAIRS_PATH.name}:{lineno}: invalid cue_reading {cue_reading!r}"
            )
        elif not check_kana_affix(cue_surface, cue_reading):
            errors.append(
                f"{WORD_PAIRS_PATH.name}:{lineno}: cue kana affix mismatch "
                f"{cue_surface!r}/{cue_reading!r}"
            )
        if position not in VALID_POSITIONS:
            errors.append(
                f"{WORD_PAIRS_PATH.name}:{lineno}: invalid position {position!r}"
            )
        if weight_str not in VALID_WEIGHTS:
            errors.append(
                f"{WORD_PAIRS_PATH.name}:{lineno}: invalid weight {weight_str!r}"
            )
            continue
        weight = int(weight_str)

        if target_surface == cue_surface and target_reading == cue_reading:
            errors.append(
                f"{WORD_PAIRS_PATH.name}:{lineno}: self-cueing entry ({target_surface}/{target_reading})"
            )

        t_stem_s, t_stem_r, t_exact = extract_stem(target_surface, target_reading)
        c_stem_s, c_stem_r, c_exact = extract_stem(cue_surface, cue_reading)
        if not t_stem_s or not t_stem_r:
            errors.append(
                f"{WORD_PAIRS_PATH.name}:{lineno}: empty target stem for "
                f"{target_surface!r}/{target_reading!r}"
            )
        if not c_stem_s or not c_stem_r:
            errors.append(
                f"{WORD_PAIRS_PATH.name}:{lineno}: empty cue stem for "
                f"{cue_surface!r}/{cue_reading!r}"
            )

        row_key = (target_surface, target_reading, cue_surface, cue_reading, position)
        if row_key in seen_rows:
            errors.append(
                f"{WORD_PAIRS_PATH.name}:{lineno}: duplicate row {row_key!r}"
            )
        else:
            seen_rows.add(row_key)

        stem_key = (t_stem_s, t_stem_r, t_exact, c_stem_s, c_stem_r, c_exact, position)
        if stem_key in seen_stems:
            prev_lineno, prev_desc = seen_stems[stem_key]
            errors.append(
                f"{WORD_PAIRS_PATH.name}:{lineno}: duplicate stem-level pair "
                f"({target_surface}/{target_reading} <- {cue_surface}/{cue_reading} [{position}]) "
                f"collides with line {prev_lineno} ({prev_desc})"
            )
        else:
            seen_stems[stem_key] = (
                lineno,
                f"{target_surface}/{target_reading} <- {cue_surface}/{cue_reading}",
            )

        pair_stem_key = (t_stem_s, t_stem_r, t_exact, c_stem_s, c_stem_r, c_exact)
        pos_map = seen_stem_positions[pair_stem_key]
        if (position == "either" and ("before" in pos_map or "after" in pos_map)) or (
            position in ("before", "after") and "either" in pos_map
        ):
            other_pos = "either" if position != "either" else next(iter(pos_map))
            other_ln, other_desc = pos_map[other_pos]
            errors.append(
                f"{WORD_PAIRS_PATH.name}:{lineno}: overlapping position {position!r} vs {other_pos!r} "
                f"for stem pair ({target_surface}/{target_reading} <- {cue_surface}/{cue_reading}), "
                f"conflicts with line {other_ln} ({other_desc})"
            )
        pos_map[position] = (
            lineno,
            f"{target_surface}/{target_reading} <- {cue_surface}/{cue_reading}",
        )

        t_stem = (t_stem_s, t_stem_r, t_exact)
        c_stem = (c_stem_s, c_stem_r, c_exact)
        group_cue_targets[group][c_stem][t_stem].append(
            (lineno, weight, target_surface, cue_surface)
        )

        stats["rows"] += 1
        stats["groups"].add(group)
        stats["targets"].add((target_surface, target_reading))
        stats["target_stems"][t_stem].add((target_surface, target_reading, group))
        stats["cues"].add((cue_surface, cue_reading))
        stats["cue_stems"].add(c_stem)
        stats["target_readings"].add(target_reading)
        stats["positions"][position] += 1
        stats["weights"][weight] += 1
        stats["section_rows"][current_section] += 1
        stats["section_groups"][current_section].add(group)
        stats["group_targets"][group].add((target_surface, target_reading))

    if not header_seen:
        errors.append(f"{WORD_PAIRS_PATH.name}: missing header row")

    # Check each group has >= 2 distinct target surfaces
    for group, targets in sorted(stats["group_targets"].items()):
        surfaces = {s for s, _ in targets}
        if len(surfaces) < 2:
            errors.append(
                f"{WORD_PAIRS_PATH.name}: group {group!r} has fewer than 2 distinct target_surface values: {surfaces!r}"
            )

    # Check stem-level contradictions within the same group
    lower_weight_overlaps = 0
    for group, cue_map in sorted(group_cue_targets.items()):
        for (c_s, c_r, _c_ex), target_map in sorted(cue_map.items()):
            if len(target_map) < 2:
                continue
            w3_targets = [
                (t_stem, entries)
                for t_stem, entries in target_map.items()
                if any(w == 3 for _, w, _, _ in entries)
            ]
            if len(w3_targets) >= 2:
                desc = ", ".join(
                    f"{ents[0][2]}(lines={[ln for ln, _, _, _ in ents]})"
                    for _, ents in w3_targets
                )
                errors.append(
                    f"{WORD_PAIRS_PATH.name}: stem contradiction in group {group!r}: "
                    f"cue stem {c_s}/{c_r} has weight=3 for multiple targets: {desc}"
                )
            else:
                lower_weight_overlaps += 1
                desc = ", ".join(
                    f"{ents[0][2]}(w={[w for _, w, _, _ in ents]})"
                    for _, ents in sorted(target_map.items())
                )
                warnings.append(
                    f"{WORD_PAIRS_PATH.name}: shared cue stem in group {group!r}: "
                    f"{c_s}/{c_r} -> {desc}"
                )

    stats["lower_weight_overlaps"] = lower_weight_overlaps
    return stats


def validate_word_preferences(
    errors: list[str],
    warnings: list[str],
    pair_target_readings: set[str],
    pair_target_stems: dict[tuple[str, str, bool], set[tuple[str, str, str]]],
) -> dict:
    lines = read_utf8_lines(WORD_PREFS_PATH, errors)
    stats = {
        "rows": 0,
        "weights": collections.Counter(),
        "notes": collections.Counter(),
        "readings": set(),
        "overlap_with_pairs": 0,
        "stem_overlap_with_pairs": 0,
    }
    if lines is None:
        return stats

    header_seen = False
    seen_keys: set[tuple[str, str]] = set()
    seen_readings: dict[str, tuple[int, str]] = {}
    seen_pref_stems: dict[tuple[str, str, bool], tuple[int, str, int]] = {}

    for lineno, line in enumerate(lines, start=1):
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.split("\t")
        if not header_seen:
            header_seen = True
            if cols != EXPECTED_PREFS_HEADER:
                errors.append(
                    f"{WORD_PREFS_PATH.name}:{lineno}: unexpected header {cols!r}, "
                    f"expected {EXPECTED_PREFS_HEADER!r}"
                )
            continue

        if len(cols) != len(EXPECTED_PREFS_HEADER):
            errors.append(
                f"{WORD_PREFS_PATH.name}:{lineno}: expected {len(EXPECTED_PREFS_HEADER)} columns, "
                f"got {len(cols)}"
            )
            continue

        surface, reading, weight_str, note = cols
        for col_name, val in zip(EXPECTED_PREFS_HEADER[:3], cols[:3]):
            if val == "" or val != val.strip():
                errors.append(
                    f"{WORD_PREFS_PATH.name}:{lineno}: empty or padded field '{col_name}': {val!r}"
                )
        if note != note.strip():
            errors.append(
                f"{WORD_PREFS_PATH.name}:{lineno}: padded note field: {note!r}"
            )

        if not READING_RE.match(reading):
            errors.append(
                f"{WORD_PREFS_PATH.name}:{lineno}: invalid reading {reading!r}"
            )
        elif not check_kana_affix(surface, reading):
            errors.append(
                f"{WORD_PREFS_PATH.name}:{lineno}: kana affix mismatch {surface!r}/{reading!r}"
            )
        if weight_str not in VALID_WEIGHTS:
            errors.append(
                f"{WORD_PREFS_PATH.name}:{lineno}: invalid weight {weight_str!r}"
            )
            continue
        weight = int(weight_str)

        stem_s, stem_r, exact = extract_stem(surface, reading)
        if not stem_s or not stem_r:
            errors.append(
                f"{WORD_PREFS_PATH.name}:{lineno}: empty stem for {surface!r}/{reading!r}"
            )
        pref_stem = (stem_s, stem_r, exact)
        if pref_stem in seen_pref_stems:
            prev_ln, prev_s, prev_w = seen_pref_stems[pref_stem]
            if prev_w != weight:
                warnings.append(
                    f"{WORD_PREFS_PATH.name}:{lineno}: duplicate stem {stem_s}/{stem_r} "
                    f"({surface}, w={weight}) differs in weight from line {prev_ln} ({prev_s}, w={prev_w})"
                )
        else:
            seen_pref_stems[pref_stem] = (lineno, surface, weight)

        key = (surface, reading)
        if key in seen_keys:
            errors.append(
                f"{WORD_PREFS_PATH.name}:{lineno}: duplicate entry {key!r}"
            )
        else:
            seen_keys.add(key)

        if reading in seen_readings:
            prev_ln, prev_s = seen_readings[reading]
            warnings.append(
                f"{WORD_PREFS_PATH.name}:{lineno}: reading {reading!r} ({surface}) "
                f"also appears at line {prev_ln} ({prev_s})"
            )
        else:
            seen_readings[reading] = (lineno, surface)

        if reading in pair_target_readings:
            stats["overlap_with_pairs"] += 1
            warnings.append(
                f"{WORD_PREFS_PATH.name}:{lineno}: reading {reading!r} ({surface}) "
                f"also exists as a target_reading in word-pairs.tsv"
            )
        elif pref_stem in pair_target_stems:
            stats["stem_overlap_with_pairs"] += 1
            peers = ", ".join(
                f"{ts}/{tr}[{g}]" for ts, tr, g in sorted(pair_target_stems[pref_stem])
            )
            warnings.append(
                f"{WORD_PREFS_PATH.name}:{lineno}: stem {stem_s}/{stem_r} ({surface}/{reading}) "
                f"overlaps word-pairs.tsv target stem(s): {peers}"
            )

        stats["rows"] += 1
        stats["weights"][weight] += 1
        stats["notes"][note or "(なし)"] += 1
        stats["readings"].add(reading)

    if not header_seen:
        errors.append(f"{WORD_PREFS_PATH.name}: missing header row")

    return stats


def print_summary(pair_stats: dict, pref_stats: dict, warnings: list[str]) -> None:
    print("=== word-pairs.tsv 統計 ===")
    print(f"行数: {pair_stats['rows']}")
    print(f"組数 (group): {len(pair_stats['groups'])}")
    print(f"対象語数 (unique surface/reading): {len(pair_stats['targets'])}")
    print(f"手がかり語数 (unique surface/reading): {len(pair_stats['cues'])}")
    if pair_stats["groups"]:
        avg = pair_stats["rows"] / len(pair_stats["groups"])
        print(f"1組あたり平均行数: {avg:.2f}")
    print("position 分布:")
    for pos in ("before", "after", "either"):
        cnt = pair_stats["positions"].get(pos, 0)
        pct = (cnt / pair_stats["rows"] * 100.0) if pair_stats["rows"] else 0.0
        print(f"  {pos:6s}: {cnt:5d} ({pct:5.1f}%)")
    print("weight 分布:")
    for w in (3, 2, 1):
        cnt = pair_stats["weights"].get(w, 0)
        pct = (cnt / pair_stats["rows"] * 100.0) if pair_stats["rows"] else 0.0
        print(f"  weight={w}: {cnt:5d} ({pct:5.1f}%)")
    print("セクション（品詞・カテゴリ）別内訳:")
    for sec, cnt in pair_stats["section_rows"].items():
        gcnt = len(pair_stats["section_groups"][sec])
        print(f"  {sec}: {gcnt:4d} 組 / {cnt:5d} 行")

    print()
    print("=== word-preferences.tsv 統計 ===")
    print(f"行数: {pref_stats['rows']}")
    print("weight 分布:")
    for w in (3, 2, 1):
        cnt = pref_stats["weights"].get(w, 0)
        pct = (cnt / pref_stats["rows"] * 100.0) if pref_stats["rows"] else 0.0
        print(f"  weight={w}: {cnt:5d} ({pct:5.1f}%)")
    print("分類 (note) 別内訳:")
    for note, cnt in pref_stats["notes"].most_common():
        print(f"  {note}: {cnt:4d}")
    print(
        f"word-pairs.tsv 対象読みとの重複: {pref_stats['overlap_with_pairs']} 件"
    )
    print(f"警告件数: {len(warnings)}")


def check_mozc_reachability(
    mozc_dir: pathlib.Path,
    supplement_path: pathlib.Path,
    pair_stats: dict,
    warnings: list[str],
) -> None:
    dict_dir = mozc_dir / "src" / "data" / "dictionary_oss"
    dict_files = sorted(dict_dir.glob("dictionary*.txt"))
    if not dict_files:
        warnings.append(f"--mozc-dir: no dictionary*.txt files found under {dict_dir}")
        return
    present_stems: set[tuple[str, str, bool]] = set()
    present_exact: set[tuple[str, str]] = set()
    for p in dict_files:
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 5:
                r, s = parts[0], parts[4]
                present_exact.add((s, r))
                present_stems.add(extract_stem(s, r))
    if supplement_path.exists():
        for line in supplement_path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                r, s = parts[0], parts[1]
                present_exact.add((s, r))
                present_stems.add(extract_stem(s, r))
    unreachable_targets = []
    for t_stem, infos in sorted(pair_stats["target_stems"].items()):
        s_s, s_r, ex = t_stem
        found = ((s_s, s_r) in present_exact) if ex else (t_stem in present_stems)
        if not found:
            unreachable_targets.append((t_stem, sorted(infos)))
    if unreachable_targets:
        print(f"\n[mozc-reachability] unreachable target stems: {len(unreachable_targets)}")
        for (s_s, s_r, _), infos in unreachable_targets:
            print(f"  target stem {s_s}/{s_r}: {infos}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Soh ranking TSV tables.")
    parser.add_argument(
        "--mozc-dir",
        type=pathlib.Path,
        default=None,
        help="Optional Mozc OSS tree root for dictionary reachability diagnostics.",
    )
    args = parser.parse_args()

    errors: list[str] = []
    warnings: list[str] = []

    pair_stats = validate_word_pairs(errors, warnings)
    pref_stats = validate_word_preferences(
        errors,
        warnings,
        pair_stats["target_readings"],
        pair_stats["target_stems"],
    )

    print_summary(pair_stats, pref_stats, warnings)
    if args.mozc_dir is not None:
        check_mozc_reachability(
            args.mozc_dir,
            DIR.parent / "dictionary" / "supplement.tsv",
            pair_stats,
            warnings,
        )

    if warnings:
        print("\n--- 警告 ---")
        for w in warnings[:50]:
            print(f"WARN: {w}")
        if len(warnings) > 50:
            print(f"... and {len(warnings) - 50} more warnings")

    if errors:
        print(f"\n--- エラー ({len(errors)} 件) ---", file=sys.stderr)
        for err in errors[:100]:
            print(f"ERROR: {err}", file=sys.stderr)
        if len(errors) > 100:
            print(f"... and {len(errors) - 100} more errors", file=sys.stderr)
        return 1

    print("\nOK: すべての検査に合格しました。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
