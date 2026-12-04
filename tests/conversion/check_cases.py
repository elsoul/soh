#!/usr/bin/env python3
"""基本文章ケース（tests/conversion/cases/*.json）の検査。

調べるのは、形式（tests/conversion/FORMAT.md の 1 節）と、ケースの中だけで確かめられる
整合である。変換エンジンは呼ばない。期待する表記が日本語として妥当かどうかは調べない。

ローマ字かなは、docs/architecture/core-boundary.md の 4.3 節（ABI 版 3。数字、記号、
数字の間の記号、外来語の綴り、tch の促音、大文字の後ろを打った文字のままにする扱いを含む）
から書いた最小の実装である。製品コード（crates/）は参照していない。製品がこのとおりに
動くことの証拠にはならない。

使い方:
  python3 tests/conversion/check_cases.py              全ファイルを検査し、件数を出す
  python3 tests/conversion/check_cases.py --keys よみ   読みから打鍵列を作る（ケースを書くときの補助）
  python3 tests/conversion/check_cases.py --reading keys 打鍵列から読みを作る
"""

import argparse
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES_DIR = HERE / "cases"

# ---------------------------------------------------------------------------
# ローマ字かな、数字、記号、英字（契約 4.3 から書いた最小実装）
# ---------------------------------------------------------------------------

VOWELS = "aiueo"


def _build_core():
    """契約 4.3 の基本的な綴り（外来語の綴りは EXT に分けて持つ）。"""
    table = {}
    rows = {
        "": "あいうえお",
        "k": "かきくけこ",
        "g": "がぎぐげご",
        "s": "さしすせそ",
        "z": "ざじずぜぞ",
        "t": "たちつてと",
        "d": "だぢづでど",
        "n": "なにぬねの",
        "h": "はひふへほ",
        "b": "ばびぶべぼ",
        "p": "ぱぴぷぺぽ",
        "m": "まみむめも",
        "r": "らりるれろ",
    }
    for consonant, kana in rows.items():
        for vowel, k in zip(VOWELS, kana):
            table[consonant + vowel] = k
    table.update({"ya": "や", "yu": "ゆ", "yo": "よ", "wa": "わ", "wo": "を"})
    table.update({"shi": "し", "chi": "ち", "tsu": "つ", "fu": "ふ", "ji": "じ"})
    youon = {
        "ky": "き", "gy": "ぎ", "sy": "し", "sh": "し", "zy": "じ", "jy": "じ", "j": "じ",
        "ty": "ち", "ch": "ち", "dy": "ぢ", "ny": "に", "hy": "ひ", "by": "び", "py": "ぴ",
        "my": "み", "ry": "り",
    }
    for head, base in youon.items():
        for vowel, small in zip("auo", "ゃゅょ"):
            table[head + vowel] = base + small
    for prefix in "xl":
        for vowel, small in zip(VOWELS, "ぁぃぅぇぉ"):
            table[prefix + vowel] = small
        for tail, small in (("ya", "ゃ"), ("yu", "ゅ"), ("yo", "ょ"), ("tu", "っ")):
            table[prefix + tail] = small
    return table


CORE = _build_core()

# 契約 4.3 の外来語の綴り。ケースを書いた時点（367b114）では必須範囲になく、66e0247 で
# 必須範囲に入った。これを使うケースにはタグ「拡張綴り」を付ける（集計を分けて読むための
# 分類で、いまは前提ではない）。
EXT = {
    "fa": "ふぁ", "fi": "ふぃ", "fe": "ふぇ", "fo": "ふぉ",
    "she": "しぇ", "che": "ちぇ", "je": "じぇ",
    "thi": "てぃ", "dhi": "でぃ",
    "wi": "うぃ", "we": "うぇ",
    "va": "ゔぁ", "vi": "ゔぃ", "vu": "ゔ", "ve": "ゔぇ", "vo": "ゔぉ",
}

# 数字と数字の間に打つと、打った文字のまま（半角）になる記号（契約 4.3）。
NUMBER_SEPARATORS = ".,:/-"
SYMBOLS_M1 = {"-": "ー", ",": "、", ".": "。"}
# ABI 版 3 で契約 4.3 の表に加わった記号。
SYMBOLS_M2 = {
    "!": "！", "?": "？", "(": "（", ")": "）", "[": "「", "]": "」",
    "/": "・", "~": "〜", ":": "：", ";": "；",
}


class RomajiError(ValueError):
    pass


def romaji_to_reading(keys):
    """打鍵列を、Space を押す直前の読みに変える。

    戻り値は (読み, 使った規則の集合, 使った拡張綴りの一覧)。規則の名前:
      digit     数字が半角のまま読みに入る（ABI 版 3 で追加）
      m2symbol  ABI 版 3 で表に加わった記号の対応を使う
      rawsymbol 表にない ASCII 記号を打った文字のまま読みに入れる
      upper     大文字を打ち、以後を打った文字のままにする（ABI 版 3 で追加）
      ext       外来語の綴りを使う
    """
    out = []
    feats = set()
    ext_used = []
    # 数字の直後に打った . , : / - の、out の中での位置と打った文字。直後に数字が来たら
    # その記号を打った文字（半角）に直す。それ以外では表の文字のまま。
    separator = None
    i = 0
    n = len(keys)
    while i < n:
        c = keys[i]
        nxt = keys[i + 1] if i + 1 < n else ""
        if not 0x21 <= ord(c) <= 0x7E:
            raise RomajiError(f"印字可能な ASCII ではない文字: {c!r}（位置 {i}）")
        if "A" <= c <= "Z":
            # 大文字を打つと、その入力の残りは打った文字のままになる。
            feats.add("upper")
            out.append(keys[i:])
            break
        if c.isdigit():
            feats.add("digit")
            if separator is not None and separator[0] == len(out) - 1:
                out[separator[0]] = separator[1]
            separator = None
            out.append(c)
            i += 1
            continue
        after_digit = i > 0 and keys[i - 1].isdigit()
        if c in SYMBOLS_M1 or c in SYMBOLS_M2:
            if c in SYMBOLS_M2:
                feats.add("m2symbol")
            out.append(SYMBOLS_M1[c] if c in SYMBOLS_M1 else SYMBOLS_M2[c])
            separator = (len(out) - 1, c) if after_digit and c in NUMBER_SEPARATORS else None
            i += 1
            continue
        separator = None
        if not "a" <= c <= "z":
            if c == "'":
                raise RomajiError(f"アポストロフィは n の直後にだけ使う（位置 {i}）")
            feats.add("rawsymbol")
            out.append(c)
            i += 1
            continue
        if c == "n":
            if nxt == "":
                out.append("ん")  # Space の時点で末尾の n を確定する
                i += 1
                continue
            if nxt in ("n", "'"):
                out.append("ん")
                i += 2
                continue
            if nxt not in VOWELS and nxt != "y":
                out.append("ん")
                i += 1
                continue
        elif c not in VOWELS and nxt == c:
            out.append("っ")
            i += 1
            continue
        elif c == "t" and keys[i + 1:i + 3] == "ch":
            # ヘボン式の tch も促音にする（matcha → まっちゃ）。
            out.append("っ")
            i += 1
            continue
        for length in (3, 2, 1):
            chunk = keys[i:i + length]
            if len(chunk) < length:
                continue
            if chunk in CORE:
                out.append(CORE[chunk])
                i += length
                break
            if chunk in EXT:
                feats.add("ext")
                ext_used.append(chunk)
                out.append(EXT[chunk])
                i += length
                break
        else:
            raise RomajiError(f"かなにならない綴り: {keys[i:i + 3]!r}（位置 {i}）")
    return "".join(out), feats, ext_used


def _build_inverse():
    inverse = {}
    for romaji, kana in CORE.items():
        inverse.setdefault(kana, romaji)
    inverse.update({
        "し": "shi", "ち": "chi", "つ": "tsu", "ふ": "fu", "じ": "ji",
        "しゃ": "sha", "しゅ": "shu", "しょ": "sho",
        "ちゃ": "cha", "ちゅ": "chu", "ちょ": "cho",
        "じゃ": "ja", "じゅ": "ju", "じょ": "jo",
    })
    for romaji, kana in EXT.items():
        inverse[kana] = romaji
    for table in (SYMBOLS_M1, SYMBOLS_M2):
        for ascii_char, wide in table.items():
            inverse[wide] = ascii_char
    return inverse


INVERSE = _build_inverse()


def reading_to_keys(reading):
    """読みから打鍵列を作る。ヘボン式を使い、「ん」は必要なときだけ nn にする。"""
    units = []
    i = 0
    while i < len(reading):
        c = reading[i]
        if "A" <= c <= "Z":
            rest = reading[i:]
            if not rest.isascii():
                raise RomajiError("大文字の後ろにかなは続けられない")
            units.append(("raw", rest))
            break
        pair = reading[i:i + 2]
        if len(pair) == 2 and pair in INVERSE:
            units.append(("kana", INVERSE[pair]))
            i += 2
        elif c == "ん":
            units.append(("n", ""))
            i += 1
        elif c == "っ":
            units.append(("sokuon", ""))
            i += 1
        elif c in INVERSE:
            units.append(("kana", INVERSE[c]))
            i += 1
        elif c.isascii() and (c.isdigit() or not c.isalnum()) and c != "'":
            units.append(("raw", c))
            i += 1
        else:
            raise RomajiError(f"打鍵列にできない文字: {c!r}")
    keys = []
    for index, (kind, value) in enumerate(units):
        following = ""
        for later_kind, later_value in units[index + 1:index + 2]:
            if later_kind == "n":
                following = "n"
            elif later_kind == "sokuon":
                following = "x"  # 促音は次の子音の重ね打ちか xtu で、どちらも子音で始まる
            else:
                following = later_value[:1]
        if kind == "n":
            keys.append("nn" if following and following in "aiueoyn" else "n")
        elif kind == "sokuon":
            if following and "a" <= following <= "z" and following not in "aiueon":
                keys.append(following)
            else:
                keys.append("xtu")
        else:
            keys.append(value)
    result = "".join(keys)
    back, _, _ = romaji_to_reading(result)
    if back != reading:
        raise RomajiError(f"往復で一致しない: {reading!r} → {result!r} → {back!r}")
    return result


# ---------------------------------------------------------------------------
# 表記と読みの照合（書き間違いを見つけるための弱い検査）
# ---------------------------------------------------------------------------

def _fold_width(text):
    """全角の ASCII 相当（！、？、（ など）を半角にそろえる。照合のためだけに使う。"""
    return "".join(chr(ord(ch) - 0xFEE0) if 0xFF01 <= ord(ch) <= 0xFF5E else ch for ch in text)


def _is_hiragana(ch):
    return "ぁ" <= ch <= "ゖ"


def _is_katakana(ch):
    return "ァ" <= ch <= "ヶ"


def surface_matches_reading(surface, reading):
    """表記のかなと記号が、読みの中に同じ順で現れるかを調べる。

    続いた漢字（と「々」「ヶ」）は、まとめて 1 文字以上の任意の読みに当てる。続いた数字と
    英字は、読みに同じ並びがあればそれに、なければ任意の読みに当てる（「1000枚」と読み
    せんまい）。送り仮名や助詞の書き間違いは見つかるが、漢字の読み違いは見つからない。
    """
    tokens = []  # (種類, 文字列)。種類は literal、alnum、any
    for ch in _fold_width(surface):
        if _is_hiragana(ch) or ch == "ー":
            kind, text = "literal", ch
        elif ch in "ヶヵ":
            kind, text = "any", ""
        elif _is_katakana(ch):
            kind, text = "literal", chr(ord(ch) - 0x60)
        elif ch.isascii() and ch.isalnum():
            kind, text = "alnum", ch
        elif ch.isascii() or ch in "、。「」・〜":
            kind, text = "literal", ch
        else:
            kind, text = "any", ""
        if tokens and tokens[-1][0] == kind:
            tokens[-1] = (kind, tokens[-1][1] + text)
        else:
            tokens.append((kind, text))
    parts = []
    for kind, text in tokens:
        if kind == "literal":
            parts.append(re.escape(text))
        elif kind == "alnum":
            parts.append("(?:" + re.escape(text) + "|.+?)")
        else:
            parts.append(".+?")
    return re.fullmatch("".join(parts), _fold_width(reading)) is not None


# ---------------------------------------------------------------------------
# ケースの検査
# ---------------------------------------------------------------------------

TIERS = ("required", "measured")
REQUIRES = ("top1", "reachable")
CASE_FIELDS = ("id", "tier", "tags", "keys", "reading", "segments", "accept", "require", "note")
SEGMENT_FIELDS = ("reading", "accept")
ID_PATTERN = re.compile(r"BS-[A-Z]+-[0-9]{3}")

CONJUGATION_TAGS = (
    "五段", "一段", "サ変", "カ変", "形容詞", "形容動詞",
    "て形", "た形", "否定", "受身", "使役", "可能", "ます形", "意向", "仮定", "命令",
)
KNOWN_TAGS = ("活用",) + CONJUGATION_TAGS + (
    "助詞", "文節", "短文", "長文", "頻出語", "同音異義語", "送り仮名", "カタカナ語",
    "数字・助数詞", "句読点・記号", "敬語", "口語", "英字混在", "かな書き", "回帰", "拡張綴り",
)
# ABI 版 3 で契約に入った規則。これに依存するケースは measured にし、note に前提を書く
# （docs/evaluation/m2-basic-cases.md の 4 節）。外来語の綴り（ext）は 66e0247 で必須範囲に
# 入ったので、ここには入れない。件数の表示には含める。
ASSUMED_FEATURES = ("digit", "m2symbol", "rawsymbol", "upper")
REPORTED_FEATURES = ASSUMED_FEATURES + ("ext",)


def expected_length_tags(segment_count):
    tags = set()
    if segment_count <= 2:
        tags.add("短文")
    if 3 <= segment_count <= 8:
        tags.add("文節")
    if segment_count >= 7:
        tags.add("長文")
    return tags


def check_case(case, errors):
    """1 ケースを調べる。問題は errors に足す。戻り値は使った規則の集合。"""
    cid = case.get("id", "<id なし>") if isinstance(case, dict) else "<形が違う>"

    def err(message):
        errors.append(f"{cid}: {message}")

    if not isinstance(case, dict):
        err("ケースが JSON のオブジェクトではない")
        return set()
    missing = [f for f in CASE_FIELDS if f not in case]
    extra = [f for f in case if f not in CASE_FIELDS]
    if missing:
        err(f"欄がない: {missing}")
        return set()
    if extra:
        err(f"形式にない欄: {extra}")
    for field in ("id", "tier", "keys", "reading", "require", "note"):
        if not isinstance(case[field], str):
            err(f"{field} が文字列ではない")
            return set()
    if not ID_PATTERN.fullmatch(case["id"]):
        err("id が BS-<英大文字>-<3 桁> の形ではない")
    if case["tier"] not in TIERS:
        err(f"tier が不正: {case['tier']!r}")
    if case["require"] not in REQUIRES:
        err(f"require が不正: {case['require']!r}")

    tags = case["tags"]
    if not isinstance(tags, list) or not tags or not all(isinstance(t, str) for t in tags):
        err("tags が空でない文字列の配列ではない")
        tags = []
    if len(set(tags)) != len(tags):
        err("tags に重複がある")
    for tag in tags:
        if tag not in KNOWN_TAGS:
            err(f"知らないタグ: {tag!r}")
    if any(t in CONJUGATION_TAGS for t in tags) != ("活用" in tags):
        err("タグ「活用」は、活用の種類のタグがあるときに、そのときだけ付ける")

    segments = case["segments"]
    if not isinstance(segments, list) or not segments:
        err("segments が空でない配列ではない")
        return set()
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict) or sorted(segment) != sorted(SEGMENT_FIELDS):
            err(f"segments[{index}] の欄が reading と accept だけではない")
            return set()
        if not isinstance(segment["reading"], str) or not segment["reading"]:
            err(f"segments[{index}].reading が空か、文字列ではない")
            return set()
        accept = segment["accept"]
        if not isinstance(accept, list) or not accept or not all(isinstance(a, str) and a for a in accept):
            err(f"segments[{index}].accept が空でない文字列の配列ではない")
            return set()
        if len(set(accept)) != len(accept):
            err(f"segments[{index}].accept に重複がある")
        for surface in accept:
            if not surface_matches_reading(surface, segment["reading"]):
                err(f"segments[{index}]: 表記 {surface!r} のかなが読み {segment['reading']!r} と合わない")

    reading = case["reading"]
    joined = "".join(s["reading"] for s in segments)
    if joined != reading:
        err(f"segments の読みの連結 {joined!r} が reading {reading!r} と一致しない")

    for tag in ("短文", "文節", "長文"):
        want = tag in expected_length_tags(len(segments))
        if want != (tag in tags):
            err(f"タグ「{tag}」が文節の数（{len(segments)}）と合わない")

    accept = case["accept"]
    if not isinstance(accept, list) or not accept or not all(isinstance(a, str) and a for a in accept):
        err("accept が空でない文字列の配列ではない")
        return set()
    if len(set(accept)) != len(accept):
        err("accept に重複がある")
    product = ["".join(combo) for combo in itertools.product(*(s["accept"] for s in segments))]
    if len(set(product)) != len(product):
        err("文節ごとの accept の組み合わせが、同じ文字列を二度作る")
    not_composable = [a for a in accept if a not in product]
    not_listed = [p for p in product if p not in accept]
    if not_composable:
        err(f"accept にあるが、文節ごとの accept の組み合わせで作れない: {not_composable}")
    if not_listed:
        err(f"文節ごとの accept の組み合わせなのに、accept にない: {not_listed}")
    for text in [reading, case["keys"]] + accept:
        if re.search(r"\s", text):
            err(f"空白を含む: {text!r}")

    feats = set()
    try:
        produced, feats, _ = romaji_to_reading(case["keys"])
    except RomajiError as exc:
        err(f"keys を読みにできない: {exc}")
    else:
        if produced != reading:
            err(f"keys {case['keys']!r} は {produced!r} になり、reading {reading!r} と一致しない")

    assumed = sorted(f for f in feats if f in ASSUMED_FEATURES)
    if assumed:
        if case["tier"] != "measured":
            err(f"数字・記号・大文字を前提にする keys（{assumed}）は measured に限る")
        if "前提" not in case["note"]:
            err(f"前提（{assumed}）を note に書いていない")
    if ("ext" in feats) != ("拡張綴り" in tags):
        err("タグ「拡張綴り」は、外来語の綴りを使うときに、そのときだけ付ける")
    return feats


def load_cases(paths, errors):
    cases = []
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            errors.append(f"{path.name}: JSON として読めない: {exc}")
            continue
        if not isinstance(data, dict) or sorted(data) != ["cases", "version"]:
            errors.append(f"{path.name}: 最上位の欄が version と cases だけではない")
            continue
        if data["version"] != 1:
            errors.append(f"{path.name}: version が 1 ではない")
        if not isinstance(data["cases"], list) or not data["cases"]:
            errors.append(f"{path.name}: cases が空でない配列ではない")
            continue
        for case in data["cases"]:
            cases.append((path.name, case))
    return cases


def main():
    parser = argparse.ArgumentParser(description="基本文章ケースの形式と整合を検査する")
    parser.add_argument("--keys", metavar="よみ", help="読みから打鍵列を作って終わる")
    parser.add_argument("--reading", metavar="KEYS", help="打鍵列から読みを作って終わる")
    parser.add_argument("--dir", type=Path, default=CASES_DIR, help="ケースのフォルダー")
    args = parser.parse_args()

    if args.keys is not None or args.reading is not None:
        try:
            if args.keys is not None:
                print(reading_to_keys(args.keys))
            else:
                print(romaji_to_reading(args.reading)[0])
        except RomajiError as exc:
            print(f"エラー: {exc}", file=sys.stderr)
            return 1
        return 0

    paths = sorted(args.dir.glob("*.json"))
    if not paths:
        print(f"エラー: {args.dir} にケースのファイルがない", file=sys.stderr)
        return 1

    errors = []
    cases = load_cases(paths, errors)

    seen_ids = {}
    seen_expectations = {}
    by_file = defaultdict(Counter)
    by_tag = defaultdict(Counter)
    by_require = defaultdict(Counter)
    by_feature = Counter()
    readings = defaultdict(list)
    for file_name, case in cases:
        feats = check_case(case, errors)
        if not isinstance(case, dict) or any(f not in case for f in CASE_FIELDS):
            continue
        cid = case["id"]
        if cid in seen_ids:
            errors.append(f"{cid}: id が重複している（{seen_ids[cid]} と {file_name}）")
        seen_ids[cid] = file_name
        try:
            signature = (
                case["reading"],
                case["require"],
                tuple((s["reading"], tuple(sorted(s["accept"]))) for s in case["segments"]),
            )
        except (TypeError, KeyError):
            continue
        if signature in seen_expectations:
            errors.append(f"{cid}: {seen_expectations[signature]} と読み・区切り・期待・require がすべて同じ")
        seen_expectations[signature] = cid
        readings[case["reading"]].append(cid)
        tier = case["tier"]
        by_file[file_name][tier] += 1
        by_require[case["require"]][tier] += 1
        for tag in case["tags"] if isinstance(case["tags"], list) else []:
            by_tag[tag][tier] += 1
        for feat in feats:
            by_feature[feat] += 1

    def row(name, counter):
        required, measured = counter["required"], counter["measured"]
        return f"  {name}\t{required}\t{measured}\t{required + measured}"

    total = Counter()
    for counter in by_file.values():
        total.update(counter)
    print(f"ファイル {len(paths)} 個、ケース {len(cases)} 件")
    print("\nファイル別（required / measured / 計）")
    for name in sorted(by_file):
        print(row(name, by_file[name]))
    print(row("計", total))
    print("\nrequire 別（required / measured / 計）")
    for name in REQUIRES:
        print(row(name, by_require[name]))
    print("\nタグ別（required / measured / 計。1 ケースに複数のタグが付く）")
    for tag in KNOWN_TAGS:
        if tag in by_tag:
            print(row(tag, by_tag[tag]))
    print("\n数字・記号・大文字・外来語の綴りを使うケース（重複あり）")
    for feat in REPORTED_FEATURES:
        print(f"  {feat}\t{by_feature[feat]}")
    shared = {r: ids for r, ids in readings.items() if len(ids) > 1}
    print(f"\n同じ読みを持つケースの組: {len(shared)} 組（期待や require が違えば正常）")
    for reading_text in sorted(shared):
        print(f"  {reading_text}\t{' '.join(shared[reading_text])}")

    if errors:
        print(f"\nエラー {len(errors)} 件", file=sys.stderr)
        for message in errors:
            print(f"  {message}", file=sys.stderr)
        return 1
    print("\nエラーなし")
    return 0


if __name__ == "__main__":
    sys.exit(main())
