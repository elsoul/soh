#!/usr/bin/env bash
# Static checks on the built bundle and on the host sources. Reads only.
#
#   1. property lists parse
#   2. code signature verifies, and there are no entitlements
#   3. the executable links only system libraries, none of them for networking
#   4. the executable imports no networking, screen capture or Accessibility
#      symbols
#   5. only Diagnostics.swift logs, and its entry points take no text
#   6. the two input modes are declared the way the scripts and the host
#      expect, with an icon each
#   7. the engine (dictionary), local LM (model), and personal learner file
#      operations happen only in CoreBridge.swift, wired from main.swift,
#      never via direct Swift file I/O or key handling
#   8. a bundle that carries the system dictionary and/or local LM (third-party
#      data/weights) carries all matching notices built with them
#   9. core conversion, context, and ranking modules stay within line-count
#      budgets (scripts/check-module-budgets.sh)
#
# These checks say nothing about whether input works on a Mac.
#
# Usage: macos/scripts/check.sh
# Owner: macOS input.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

binary="$SOH_APP/Contents/MacOS/$SOH_APP_NAME"
[ -x "$binary" ] || die "missing $binary (run macos/scripts/build.sh)"
failures=0
fail() {
  echo "FAIL: $*"
  failures=$((failures + 1))
}

echo "== 1. property lists & app icon"
plutil -lint "$SOH_APP/Contents/Info.plist" || fail "Info.plist"
for strings in "$SOH_APP"/Contents/Resources/*.lproj/InfoPlist.strings; do
  plutil -lint "$strings" || fail "$strings"
done
icon_name="$(plutil -extract CFBundleIconFile raw "$SOH_APP/Contents/Info.plist" 2>/dev/null || true)"
if [ -n "$icon_name" ] && [ -s "$SOH_APP/Contents/Resources/${icon_name%.icns}.icns" ]; then
  echo "app icon: Resources/${icon_name%.icns}.icns ($(wc -c <"$SOH_APP/Contents/Resources/${icon_name%.icns}.icns" | tr -d ' ') bytes)"
else
  fail "CFBundleIconFile missing or .icns absent in Resources"
fi

echo "== 2. signature"
codesign --verify --strict --verbose=2 "$SOH_APP" || fail "codesign --verify"
codesign -dv --verbose=2 "$SOH_APP" 2>&1 | grep -E '^(Identifier|Format|CodeDirectory|Signature|TeamIdentifier|Info\.plist)' || true
entitlements="$(codesign -d --entitlements - "$SOH_APP" 2>/dev/null || true)"
if [ -n "$entitlements" ]; then
  echo "$entitlements"
  fail "the bundle carries entitlements"
else
  echo "entitlements: none"
fi
lipo -archs "$binary"
[ "$(lipo -archs "$binary")" = "arm64" ] || fail "expected an arm64-only executable"

echo "== 3. linked libraries"
libraries="$(otool -L "$binary" | tail -n +2 | awk '{ print $1 }')"
echo "$libraries"
unexpected="$(echo "$libraries" | grep -v -E '^(/usr/lib/|/System/Library/Frameworks/)' || true)"
[ -z "$unexpected" ] || fail "libraries outside the system: $unexpected"
network_libraries="$(echo "$libraries" | grep -i -E 'CFNetwork|Network\.framework|libnetwork|libcurl|WebKit|libresolv|MultipeerConnectivity' || true)"
[ -z "$network_libraries" ] || fail "networking libraries: $network_libraries"

echo "== 4. imported symbols"
imports="$(nm -u "$binary" | awk '{ print $NF }')"
echo "imported symbols: $(echo "$imports" | wc -l | tr -d ' ')"
network_symbols="$(echo "$imports" | grep -E '^_(socket|connect|bind|listen|accept|send|sendto|sendmsg|recv|recvfrom|recvmsg|getaddrinfo|gethostbyname|getnameinfo|res_[a-z_0-9]+|nw_[a-z_0-9]+|CFSocket[A-Za-z]*|CFStream[A-Za-z]*|CFHost[A-Za-z]*|CFHTTP[A-Za-z]*|CFURLConnection[A-Za-z]*|curl_[a-z_]+)$|NSURLSession|NSURLConnection|NSStream|NSNetService|NWConnection|URLSession' || true)"
if [ -n "$network_symbols" ]; then
  echo "$network_symbols"
  fail "networking symbols are imported"
else
  echo "networking symbols: none"
fi
capture_symbols="$(echo "$imports" | grep -E 'CGWindowListCreateImage|CGDisplayCreateImage|CGDisplayStream|SCStream|SCShareableContent|SCScreenshot|AXUIElement|AXIsProcessTrusted|AXObserver|CGEventTap|CGEventPost|IOHIDManager|CGRequestScreenCaptureAccess|CGPreflightScreenCaptureAccess' || true)"
if [ -n "$capture_symbols" ]; then
  echo "$capture_symbols"
  fail "screen capture, Accessibility or event tap symbols are imported"
else
  echo "screen capture / Accessibility / event tap symbols: none"
fi

echo "== 5. logging in the host sources"
sources="$SOH_MACOS_DIR/SohDev"
stray="$(grep -n -E '\b(Logger|os_log|NSLog|print|debugPrint|dump)\(' "$sources"/*.swift | grep -v '/Diagnostics.swift:' || true)"
if [ -n "$stray" ]; then
  echo "$stray"
  fail "logging outside Diagnostics.swift"
else
  echo "logging calls outside Diagnostics.swift: none"
fi
# In Diagnostics.swift the word String may only name an enum's raw type, so
# no entry point can be handed text from the core or the client.
text_parameters="$(grep -n 'String' "$sources/Diagnostics.swift" | grep -v -E '^[0-9]+:[[:space:]]*(///|//)' | grep -v -E 'enum [A-Za-z]+: String \{' || true)"
if [ -n "$text_parameters" ]; then
  echo "$text_parameters"
  fail "Diagnostics.swift mentions String outside enum raw types"
else
  echo "Diagnostics.swift entry points take no String"
fi
# Every interpolated value must be marked public explicitly, so that each one
# was looked at; a text value would stand out here.
unmarked="$(grep -n -o -E '\\\([^)]*\)' "$sources/Diagnostics.swift" | grep -v 'privacy: .public' || true)"
if [ -n "$unmarked" ]; then
  echo "$unmarked"
  fail "log interpolation without an explicit privacy marker"
else
  echo "log interpolations: all explicit ($(grep -o 'privacy: .public' "$sources/Diagnostics.swift" | wc -l | tr -d ' '))"
fi

echo "== 6. input modes"
plist="$SOH_APP/Contents/Info.plist"
bundle_version="$(plutil -extract CFBundleVersion raw "$plist" 2>/dev/null || true)"
case "$bundle_version" in
  '' | *[!0-9]*) fail "CFBundleVersion is missing or non-numeric: '$bundle_version'" ;;
  *) [ "$bundle_version" -ge 2 ] || fail "CFBundleVersion must be >= 2 (got $bundle_version)" ;;
esac
echo "CFBundleVersion: $bundle_version"
unified_ui="$(plutil -extract ComponentInputModeDict.TISUnifiedUIForInputMethodEnabling raw "$plist" 2>/dev/null || true)"
[ -z "$unified_ui" ] || fail "TISUnifiedUIForInputMethodEnabling must not be set (hides modes in System Settings)"
mode_value() {
  plutil -extract "ComponentInputModeDict.tsInputModeListKey.$1.$2" raw "$plist" 2>/dev/null || true
}
check_mode() {
  local key="$1" source_id="$2" shortcut="$3" expected_lang="$4" icon lang
  # plutil takes dots in a key path as separators, so the dots of the mode
  # key are escaped.
  local path="${key//./\\.}"
  [ "$(mode_value "$path" TISInputSourceID)" = "$source_id" ] ||
    fail "$key: TISInputSourceID is not $source_id"
  lang="$(mode_value "$path" TISIntendedLanguage)"
  [ "$lang" = "$expected_lang" ] ||
    fail "$key: TISIntendedLanguage is '$lang', expected '$expected_lang'"
  [ "$(mode_value "$path" tsInputModeJISKeyboardShortcutKey)" = "$shortcut" ] ||
    fail "$key: tsInputModeJISKeyboardShortcutKey is not $shortcut"
  icon="$(mode_value "$path" tsInputModeMenuIconFileKey)"
  [ -n "$icon" ] && [ -s "$SOH_APP/Contents/Resources/$icon" ] ||
    fail "$key: menu icon file is missing in the bundle"
  echo "$key -> $source_id (lang $lang, JIS shortcut $shortcut, icon $icon)"
}
check_mode com.apple.inputmethod.Japanese "$SOH_MODE_ID" 1 ja
check_mode com.apple.inputmethod.Roman "$SOH_ROMAN_MODE_ID" 3 ja
roman_repertoire="$(mode_value 'com\.apple\.inputmethod\.Roman' 'tsInputModeCharacterRepertoireKey.0')"
[ "$roman_repertoire" = "Latn" ] ||
  fail "com.apple.inputmethod.Roman: tsInputModeCharacterRepertoireKey[0] is '$roman_repertoire', expected 'Latn'"
for id in "${SOH_MODE_IDS[@]}"; do
  grep -q "\"$id\"" "$SOH_APP/Contents/Resources/en.lproj/InfoPlist.strings" ||
    fail "no display name for $id"
done

echo "== 7. engine, dictionary, language model, and personal learner"
# The core touches files only via engine, language model, or personal learner
# C ABI calls (contracts 4.8, 4.11, 4.12). Constructors and file calls may
# appear in CoreBridge.swift alone, and startup wiring runs from main.swift.
constructors="$(grep -n -E 'soh_engine_new(_with_dictionary)?\(' "$sources"/*.swift | grep -v '/CoreBridge.swift:' || true)"
if [ -n "$constructors" ]; then
  echo "$constructors"
  fail "an engine constructor is called outside CoreBridge.swift"
else
  echo "engine constructors: called in CoreBridge.swift only"
fi
instances="$(grep -n -E 'CoreEngine\(' "$sources"/*.swift | grep -v '/CoreBridge.swift:' || true)"
if [ -n "$instances" ]; then
  echo "$instances"
  fail "an engine is created outside CoreBridge.swift"
else
  echo "engine instances: the shared one only"
fi
grep -q 'CoreEngine\.shared' "$sources/main.swift" ||
  fail "main.swift does not create the engine at startup"
lm_openers="$(grep -n -E 'soh_lm_open\(' "$sources"/*.swift | grep -v '/CoreBridge.swift:' || true)"
if [ -n "$lm_openers" ]; then
  echo "$lm_openers"
  fail "soh_lm_open is called outside CoreBridge.swift"
else
  echo "lm open: called in CoreBridge.swift only"
fi
lm_instances="$(grep -n -E 'CoreLm\(' "$sources"/*.swift | grep -v '/CoreBridge.swift:' || true)"
if [ -n "$lm_instances" ]; then
  echo "$lm_instances"
  fail "CoreLm is constructed outside CoreBridge.swift"
else
  echo "lm instances: constructed in CoreBridge.swift only"
fi
grep -q 'CoreLmStore\.shared\.startBackgroundLoad()' "$sources/main.swift" ||
  fail "main.swift does not start background LM loading at startup"
learner_io="$(grep -n -E 'soh_learner_(new|open_file|save_file|delete_file)\(' "$sources"/*.swift | grep -v '/CoreBridge.swift:' || true)"
if [ -n "$learner_io" ]; then
  echo "$learner_io"
  fail "soh_learner constructor or file call found outside CoreBridge.swift"
else
  echo "learner constructors/file calls: called in CoreBridge.swift only"
fi
learner_instances="$(grep -n -E 'CoreLearner\(' "$sources"/*.swift | grep -v '/CoreBridge.swift:' || true)"
if [ -n "$learner_instances" ]; then
  echo "$learner_instances"
  fail "CoreLearner is constructed outside CoreBridge.swift"
else
  echo "learner instances: constructed in CoreBridge.swift only"
fi
grep -q 'CoreLearnerStore\.shared' "$sources/main.swift" ||
  fail "main.swift does not wire CoreLearnerStore.shared at startup"
file_access="$(grep -n -E '(FileManager|FileHandle|fopen\(|contentsOf(File|URL)|write\(to(File)?:|OutputStream|InputStream)' "$sources"/*.swift || true)"
if [ -n "$file_access" ]; then
  echo "$file_access"
  fail "the host sources read or write files themselves"
else
  echo "file access in the host sources: none (dictionary, model, and learner paths are only handed to the core)"
fi
dictionary="$SOH_APP/Contents/Resources/$SOH_DICT_NAME"
dictionary_sha=""
if [ -f "$dictionary" ]; then
  dictionary_sha="$(shasum -a 256 "$dictionary" | awk '{ print $1 }')"
  echo "system dictionary in the bundle: $(wc -c <"$dictionary" | tr -d ' ') bytes, sha256 $dictionary_sha"
else
  echo "system dictionary in the bundle: none (the built-in dictionary will be used)"
fi
lm_file="$SOH_APP/Contents/Resources/$SOH_LM_NAME"
lm_sha=""
if [ -f "$lm_file" ]; then
  lm_sha="$(shasum -a 256 "$lm_file" | awk '{ print $1 }')"
  echo "local language model in the bundle: $(wc -c <"$lm_file" | tr -d ' ') bytes, sha256 $lm_sha"
else
  echo "local language model in the bundle: none (base lattice + ranking will be used)"
fi

echo "== 8. notices of third-party data"
# The system dictionary and local language model are built from third-party
# data/weights whose notices have to accompany every copy
# (THIRD_PARTY_NOTICES.md). The built-in dictionary needs none.
notices="$SOH_APP/Contents/Resources/$SOH_NOTICES_NAME"
if [ -n "$dictionary_sha" ] || [ -n "$lm_sha" ]; then
  bundled_listing="$(notice_listing "$notices")"
  if [ -z "$bundled_listing" ]; then
    fail "the bundle carries third-party dictionary/model data but no notices in Resources/$SOH_NOTICES_NAME"
  else
    printf '%s\n' "$bundled_listing" | while IFS=$'\t' read -r name bytes sha; do
      echo "notice: $name ($bytes bytes, sha256 $sha)"
    done
    matched_notice_dirs=()
    all_matched=1
    if [ -n "$dictionary_sha" ]; then
      if [ -f "$SOH_DICT_SOURCE" ] &&
        [ "$(shasum -a 256 "$SOH_DICT_SOURCE" | awk '{ print $1 }')" = "$dictionary_sha" ]; then
        dict_expected="$(notice_listing "$SOH_DICT_NOTICES")"
        if [ -z "$dict_expected" ]; then
          fail "no notices in $SOH_DICT_NOTICES for the bundled system dictionary"
        else
          missing_dict="$(comm -23 <(printf '%s\n' "$dict_expected") <(printf '%s\n' "$bundled_listing") || true)"
          if [ -n "$missing_dict" ]; then
            echo "$missing_dict"
            fail "dictionary notices missing or altered in bundle compared to $SOH_DICT_NOTICES"
          else
            echo "dictionary notices: match $SOH_DICT_NOTICES"
            matched_notice_dirs+=("$SOH_DICT_NOTICES")
          fi
        fi
      else
        echo "dictionary notices: not compared (bundled dictionary is not $SOH_DICT_SOURCE)"
        all_matched=0
      fi
    fi
    if [ -n "$lm_sha" ]; then
      if [ -f "$SOH_LM_SOURCE" ] &&
        [ "$(shasum -a 256 "$SOH_LM_SOURCE" | awk '{ print $1 }')" = "$lm_sha" ]; then
        lm_expected="$(notice_listing "$SOH_LM_NOTICES")"
        if [ -z "$lm_expected" ]; then
          fail "no notices in $SOH_LM_NOTICES for the bundled language model"
        else
          missing_lm="$(comm -23 <(printf '%s\n' "$lm_expected") <(printf '%s\n' "$bundled_listing") || true)"
          if [ -n "$missing_lm" ]; then
            echo "$missing_lm"
            fail "language model notices missing or altered in bundle compared to $SOH_LM_NOTICES"
          else
            echo "language model notices: match $SOH_LM_NOTICES"
            matched_notice_dirs+=("$SOH_LM_NOTICES")
          fi
        fi
      else
        echo "language model notices: not compared (bundled model is not $SOH_LM_SOURCE)"
        all_matched=0
      fi
    fi
    if [ "$all_matched" = 1 ] && [ "${#matched_notice_dirs[@]}" -gt 0 ]; then
      if [ "$bundled_listing" = "$(notice_union_listing "${matched_notice_dirs[@]}")" ]; then
        echo "notices: exact match with ${matched_notice_dirs[*]}"
      else
        fail "extra or unexpected notice files in $notices"
      fi
    fi
  fi
elif [ -n "$(notice_files "$notices")" ]; then
  fail "the bundle carries notices in Resources/$SOH_NOTICES_NAME but no system dictionary or language model"
else
  echo "no third-party data in the bundle; no notices needed"
fi

echo "== 9. core module line-count budgets"
"$SOH_ROOT/scripts/check-module-budgets.sh" || fail "core module line-count budgets"

echo
if [ "$failures" = 0 ]; then
  echo "static checks passed (build and static checks only; no input was exercised)"
else
  echo "static checks failed: $failures"
  exit 1
fi
