#!/usr/bin/env python3
"""Unit and boundary tests for scripts/check-module-budgets.sh.

Uses Python 3 standard library only. Exercises real repository state, exact
400-line production ceiling boundaries across 100% of all four workspace crates
(crates/{soh-core,soh-dict,soh-lm,soh-ffi}/src), off-by-one overflows, missing
trailing newlines, unlisted new-file / nested-tests.rs bypasses, sharded
multi-file aggregate overflows, inline-mod shadowing, ambiguous <dir>.rs +
<dir>/ detection, include*!() and #[path] / #[cfg_attr] guards, paths
containing spaces, broken symlinks, and empty roots.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check-module-budgets.sh"


def run_guard(*args: str, use_system_bash: bool = False) -> subprocess.CompletedProcess[str]:
    cmd = ["/bin/bash", str(SCRIPT), *args] if use_system_bash else [str(SCRIPT), *args]
    return subprocess.run(cmd, text=True, capture_output=True, check=False)


def write_lines(
    path: Path,
    count: int,
    trailing_newline: bool = True,
    prefix_lines: tuple[str, ...] = (),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if count == 0:
        path.write_bytes(b"")
        return
    if len(prefix_lines) > count:
        raise ValueError("prefix_lines exceeds requested line count")
    lines = list(prefix_lines) + [
        f"// line {i + 1}" for i in range(len(prefix_lines), count)
    ]
    body = "\n".join(lines)
    if trailing_newline:
        body += "\n"
    path.write_text(body, encoding="utf-8")


def populate_minimal_valid_tree(root: Path) -> None:
    write_lines(
        root / "crates/soh-core/src/engine/mod.rs",
        100,
        prefix_lines=("#[cfg(test)]", "mod tests;"),
    )
    write_lines(root / "crates/soh-core/src/engine/priors/mod.rs", 100)
    write_lines(root / "crates/soh-core/src/engine/tests.rs", 200)
    write_lines(
        root / "crates/soh-core/src/context/mod.rs",
        100,
        prefix_lines=("#[cfg(test)]", "mod tests;"),
    )
    write_lines(root / "crates/soh-core/src/context/tests.rs", 100)
    write_lines(
        root / "crates/soh-core/src/ranking/mod.rs",
        200,
        prefix_lines=("#[cfg(test)]", "mod tests;"),
    )
    write_lines(root / "crates/soh-core/src/ranking/tests.rs", 150)


class CheckModuleBudgetsTests(unittest.TestCase):
    def test_real_workspace_passes_and_bash32_compatible(self) -> None:
        res = run_guard("--verbose")
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("core module line-count budgets: OK", res.stdout)
        self.assertIn("<= 400L:", res.stdout)

        if Path("/bin/bash").exists():
            res_bash = run_guard("--quiet", use_system_bash=True)
            self.assertEqual(res_bash.returncode, 0, msg=res_bash.stderr)
            self.assertEqual(res_bash.stdout.strip(), "")

    def test_help_and_invalid_cli_flags(self) -> None:
        help_res = run_guard("--help")
        self.assertEqual(help_res.returncode, 0)
        self.assertIn("Usage:", help_res.stdout)

        bad_flag = run_guard("--unknown-flag")
        self.assertEqual(bad_flag.returncode, 2)

        missing_root_arg = run_guard("--root")
        self.assertEqual(missing_root_arg.returncode, 2)

        nonexistent_root = run_guard("--root", "/nonexistent/soh-budget-test-dir")
        self.assertEqual(nonexistent_root.returncode, 1)

    def test_exact_400_boundary_passes_and_401_fails_across_all_core_and_dict_modules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "workspace with spaces"
            populate_minimal_valid_tree(root)
            write_lines(root / "crates/soh-core/src/engine/priors/mod.rs", 400)
            write_lines(root / "crates/soh-core/src/session/mod.rs", 400)
            write_lines(root / "crates/soh-dict/src/sudachi/mod.rs", 400)
            write_lines(root / "crates/soh-lm/src/gemm/mod.rs", 400)
            write_lines(root / "crates/soh-ffi/src/lib.rs", 400)
            write_lines(root / "crates/soh-core/src/engine/tests.rs", 6000)

            ok = run_guard("--root", str(root))
            self.assertEqual(ok.returncode, 0, msg=ok.stderr)

            for rel in (
                "crates/soh-core/src/engine/priors/mod.rs",
                "crates/soh-core/src/session/mod.rs",
                "crates/soh-core/src/lattice/viterbi.rs",
                "crates/soh-core/src/dict/view.rs",
                "crates/soh-dict/src/sudachi/mod.rs",
                "crates/soh-lm/src/gemm/mod.rs",
                "crates/soh-lm/src/gemm/avx2/q8_lse.rs",
                "crates/soh-ffi/src/lib.rs",
            ):
                p = root / rel
                write_lines(p, 401)
                fail_res = run_guard("--root", str(root))
                self.assertEqual(fail_res.returncode, 1)
                self.assertIn(
                    f"{rel} has 401 lines, exceeding ceiling 400 (+1)",
                    fail_res.stderr,
                )
                write_lines(p, 100)

    def test_missing_trailing_newline_does_not_bypass_400_ceiling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            populate_minimal_valid_tree(root)
            # 401 lines with NO trailing '\n' (wc -l would report 400).
            write_lines(
                root / "crates/soh-core/src/engine/priors/mod.rs",
                401,
                trailing_newline=False,
            )
            res = run_guard("--root", str(root))
            self.assertEqual(res.returncode, 1)
            self.assertIn("401 lines, exceeding ceiling 400 (+1)", res.stderr)

    def test_unlisted_new_module_and_spoofed_or_nested_tests_are_capped_at_400(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            populate_minimal_valid_tree(root)
            write_lines(root / "crates/soh-dict/src/main.rs", 100)
            write_lines(root / "crates/soh-lm/src/lib.rs", 100)
            write_lines(root / "crates/soh-ffi/src/lib.rs", 100)

            for rel in (
                "crates/soh-core/src/engine/sub/priors_extra.rs",
                "crates/soh-core/src/engine/clamp_tests.rs",
                "crates/soh-core/src/engine/veto/tests.rs",
                "crates/soh-core/src/context/bias/tests.rs",
                "crates/soh-dict/src/sub/tests.rs",
                "crates/soh-dict/src/a/b/tests.rs",
                "crates/soh-lm/src/gemm/neon/tests.rs",
                "crates/soh-lm/src/gemm/avx2/tests.rs",
                "crates/soh-ffi/src/sub/tests.rs",
            ):
                p = root / rel
                write_lines(p, 400)
                self.assertEqual(run_guard("--root", str(root)).returncode, 0)

                write_lines(p, 401)
                bad = run_guard("--root", str(root))
                self.assertEqual(bad.returncode, 1)
                self.assertIn(f"{rel} has 401 lines, exceeding ceiling 400 (+1)", bad.stderr)
                p.unlink()

    def test_aggregate_production_ceilings_block_multi_file_sharding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            populate_minimal_valid_tree(root)
            # Base engine+context+ranking = 100 + 100 + 100 + 200 = 500.
            # Add 38 * 400 = 15,200 -> 15,700 > 15,600 ecr ceiling.
            ecr_shards = []
            for idx in range(38):
                sp = root / f"crates/soh-core/src/engine/shard_{idx:02d}.rs"
                write_lines(sp, 400)
                ecr_shards.append(sp)

            res_ecr = run_guard("--root", str(root))
            self.assertEqual(res_ecr.returncode, 1)
            self.assertIn(
                "aggregate production lines across engine/context/ranking = 15700, exceeding ceiling 15600 (+100)",
                res_ecr.stderr,
            )
            for sp in ecr_shards:
                sp.unlink()

            # Non-ecr soh-core sharding: base = 500. Add 67 * 400 = 26,800 -> 27,300 > 27,200 soh-core ceiling.
            core_shards = []
            for idx in range(67):
                sp = root / f"crates/soh-core/src/session/shard_{idx:02d}.rs"
                write_lines(sp, 400)
                core_shards.append(sp)
            res_core = run_guard("--root", str(root))
            self.assertEqual(res_core.returncode, 1)
            self.assertIn(
                "aggregate production lines across crates/soh-core/src = 27300, exceeding ceiling 27200 (+100)",
                res_core.stderr,
            )
            for sp in core_shards:
                sp.unlink()

            # soh-dict sharding: 13 * 400 = 5,200 passes; +1 line -> 5,201 fails closed.
            dict_shards = []
            for idx in range(13):
                sp = root / f"crates/soh-dict/src/shard_{idx:02d}.rs"
                write_lines(sp, 400)
                dict_shards.append(sp)
            self.assertEqual(run_guard("--root", str(root)).returncode, 0)
            dict_extra = root / "crates/soh-dict/src/shard_extra.rs"
            write_lines(dict_extra, 1)
            res_dict = run_guard("--root", str(root))
            self.assertEqual(res_dict.returncode, 1)
            self.assertIn(
                "aggregate production lines across crates/soh-dict/src = 5201, exceeding ceiling 5200 (+1)",
                res_dict.stderr,
            )
            shutil.rmtree(root / "crates/soh-dict")

            # soh-lm sharding: 39 * 400 = 15,600 passes; +1 line -> 15,601 fails closed.
            for idx in range(39):
                write_lines(root / f"crates/soh-lm/src/shard_{idx:02d}.rs", 400)
            self.assertEqual(run_guard("--root", str(root)).returncode, 0)
            write_lines(root / "crates/soh-lm/src/shard_extra.rs", 1)
            res_lm = run_guard("--root", str(root))
            self.assertEqual(res_lm.returncode, 1)
            self.assertIn(
                "aggregate production lines across crates/soh-lm/src = 15601, exceeding ceiling 15600 (+1)",
                res_lm.stderr,
            )
            shutil.rmtree(root / "crates/soh-lm")

            # soh-ffi sharding: 6 * 400 + 200 = 2,600 passes; +1 line -> 2,601 fails closed.
            for idx in range(6):
                write_lines(root / f"crates/soh-ffi/src/shard_{idx:02d}.rs", 400)
            write_lines(root / "crates/soh-ffi/src/tail.rs", 200)
            self.assertEqual(run_guard("--root", str(root)).returncode, 0)
            write_lines(root / "crates/soh-ffi/src/shard_extra.rs", 1)
            res_ffi = run_guard("--root", str(root))
            self.assertEqual(res_ffi.returncode, 1)
            self.assertIn(
                "aggregate production lines across crates/soh-ffi/src = 2601, exceeding ceiling 2600 (+1)",
                res_ffi.stderr,
            )

    def test_empty_root_missing_prod_modules_and_broken_symlink_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_root = Path(tmp) / "empty"
            empty_root.mkdir()
            self.assertEqual(run_guard("--root", str(empty_root)).returncode, 1)

            # Directory structure exists, but engine/ has only tests.rs and zero production .rs files.
            no_prod = Path(tmp) / "no_prod"
            write_lines(
                no_prod / "crates/soh-core/src/engine/tests.rs",
                10,
                prefix_lines=("#![cfg(test)]",),
            )
            write_lines(no_prod / "crates/soh-core/src/context/mod.rs", 10)
            write_lines(no_prod / "crates/soh-core/src/ranking/mod.rs", 10)
            res_no_prod = run_guard("--root", str(no_prod))
            self.assertEqual(res_no_prod.returncode, 1)
            self.assertIn("no production .rs modules found in crates/soh-core/src/engine", res_no_prod.stderr)

            # soh-lm/src or soh-ffi/src containing only tests.rs and zero production .rs files fails closed.
            no_lm_prod = Path(tmp) / "no_lm_prod"
            populate_minimal_valid_tree(no_lm_prod)
            write_lines(
                no_lm_prod / "crates/soh-lm/src/tests.rs",
                10,
                prefix_lines=("#![cfg(test)]",),
            )
            res_no_lm = run_guard("--root", str(no_lm_prod))
            self.assertEqual(res_no_lm.returncode, 1)
            self.assertIn("no production .rs modules found in crates/soh-lm/src", res_no_lm.stderr)

            # Broken symlink inside engine/ fails closed.
            broken_root = Path(tmp) / "broken"
            populate_minimal_valid_tree(broken_root)
            os.symlink(
                broken_root / "does_not_exist.rs",
                broken_root / "crates/soh-core/src/engine/dangling.rs",
            )
            res_broken = run_guard("--root", str(broken_root))
            self.assertEqual(res_broken.returncode, 1)
            self.assertIn("dangling.rs is not a readable regular file", res_broken.stderr)

    def test_ambiguous_module_and_inline_mod_shadowing_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            populate_minimal_valid_tree(root)

            # Simultaneous ranking.rs and ranking/mod.rs fails closed.
            ambig = root / "crates/soh-core/src/ranking.rs"
            write_lines(ambig, 50)
            res_ambig = run_guard("--root", str(root))
            self.assertEqual(res_ambig.returncode, 1)
            self.assertIn("ambiguous module ranking", res_ambig.stderr)
            ambig.unlink()

            # Rust-2018 style `<dir>.rs` + `<dir>/sub.rs` (with `<dir>/mod.rs` removed) ALSO fails closed.
            (root / "crates/soh-core/src/engine/mod.rs").unlink()
            rs2018 = root / "crates/soh-core/src/engine.rs"
            write_lines(rs2018, 400, prefix_lines=("#[cfg(test)]", "mod tests;"))
            res_rs2018 = run_guard("--root", str(root))
            self.assertEqual(res_rs2018.returncode, 1)
            self.assertIn("ambiguous module engine", res_rs2018.stderr)
            rs2018.unlink()
            write_lines(
                root / "crates/soh-core/src/engine/mod.rs",
                100,
                prefix_lines=("#[cfg(test)]", "mod tests;"),
            )

            # Inline `mod priors { ... }` shadowing engine/priors directory fails closed.
            decoy = root / "crates/soh-core/src/engine/extra.rs"
            write_lines(decoy, 20, prefix_lines=("mod priors { pub fn f() {} }",))
            res_inline = run_guard("--root", str(root))
            self.assertEqual(res_inline.returncode, 1)
            self.assertIn("uses forbidden inline mod {...} declaration", res_inline.stderr)

    def test_ungated_tests_rs_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            populate_minimal_valid_tree(root)

            # Removing #[cfg(test)] above `mod tests;` in engine/mod.rs fails closed.
            write_lines(
                root / "crates/soh-core/src/engine/mod.rs",
                100,
                prefix_lines=("mod tests;",),
            )
            res_ungated = run_guard("--root", str(root))
            self.assertEqual(res_ungated.returncode, 1)
            self.assertIn("crates/soh-core/src/engine/tests.rs is classified as a test budget", res_ungated.stderr)

            # Inner `#![cfg(test)]` at top of tests.rs restores test-only guarantee.
            write_lines(
                root / "crates/soh-core/src/engine/tests.rs",
                200,
                prefix_lines=("// test header", "#![cfg(test)]"),
            )
            res_inner = run_guard("--root", str(root))
            self.assertEqual(res_inner.returncode, 0, msg=res_inner.stderr)

            # Crate root `src/tests.rs` gated by `lib.rs` (e.g. soh-lm / soh-ffi) is also validated.
            write_lines(
                root / "crates/soh-lm/src/lib.rs",
                50,
                prefix_lines=("mod tests;",),
            )
            write_lines(root / "crates/soh-lm/src/tests.rs", 200)
            res_root_ungated = run_guard("--root", str(root))
            self.assertEqual(res_root_ungated.returncode, 1)
            self.assertIn("crates/soh-lm/src/tests.rs is classified as a test budget", res_root_ungated.stderr)

            write_lines(
                root / "crates/soh-lm/src/lib.rs",
                50,
                prefix_lines=("#[cfg(test)]", "mod tests;"),
            )
            self.assertEqual(run_guard("--root", str(root)).returncode, 0)

    def test_include_macro_and_path_attribute_bypasses_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            populate_minimal_valid_tree(root)

            # Comments mentioning include!() or #[path = "..."] must NOT false-positive.
            write_lines(
                root / "crates/soh-core/src/engine/priors/mod.rs",
                50,
                prefix_lines=("// Do not use include!(\"clamps.inc\") or #[path = \"../x.rs\"]",),
            )
            # Built-in synthetic TSV include_str! in dict/builtin.rs is permitted.
            write_lines(
                root / "crates/soh-core/src/dict/builtin.rs",
                30,
                prefix_lines=('pub const META: &str = include_str!("../../data/builtin/meta.tsv");',),
            )
            self.assertEqual(run_guard("--root", str(root)).returncode, 0)

            # Code `include!()` or same-line piggybacked `include![...]` inside dict/builtin.rs fails closed.
            for bad_builtin in (
                'include!("sneaky_code.rs");',
                'pub const META: &str = include_str!("../../data/builtin/meta.tsv"); include!["sneaky.rs"];',
            ):
                write_lines(
                    root / "crates/soh-core/src/dict/builtin.rs",
                    30,
                    prefix_lines=(bad_builtin,),
                )
                res_builtin_inc = run_guard("--root", str(root))
                self.assertEqual(res_builtin_inc.returncode, 1)
                self.assertIn("builtin.rs:1 uses forbidden include*!() macro", res_builtin_inc.stderr)
            (root / "crates/soh-core/src/dict/builtin.rs").unlink()

            # Non-comment include*! with paren, bracket, brace, or newline delimiters fails closed.
            for inc_form in (
                ('include!("priors_clamps.inc");',),
                ('include!["priors_clamps.inc"];',),
                ('include! { "priors_clamps.inc" }',),
                ("include!", '("priors_clamps.inc");'),
            ):
                write_lines(
                    root / "crates/soh-core/src/engine/priors/mod.rs",
                    50,
                    prefix_lines=inc_form,
                )
                res_inc = run_guard("--root", str(root))
                self.assertEqual(res_inc.returncode, 1)
                self.assertIn("priors/mod.rs:1 uses forbidden include*!() macro", res_inc.stderr)

            # Non-comment #[path = "..."], #[cfg_attr(..., path = "...")], and multi-line cfg_attr fail closed.
            for path_form in (
                ('#[path = "../priors_overflow.rs"]', "mod priors_overflow;"),
                ('#[cfg_attr(all(), path = "../priors_overflow.rs")]', "mod priors_overflow;"),
                ("#[cfg_attr(", "    all(),", '    path = "../priors_overflow.rs"', ")]", "mod priors_overflow;"),
            ):
                write_lines(
                    root / "crates/soh-core/src/engine/priors/mod.rs",
                    50,
                    prefix_lines=path_form,
                )
                res_path = run_guard("--root", str(root))
                self.assertEqual(res_path.returncode, 1)
                self.assertIn("uses forbidden #[path = ...] attribute", res_path.stderr)

    def test_linux_check_sh_wires_module_budget_guard(self) -> None:
        cc = shutil.which("cc")
        if not cc:
            self.skipTest("C compiler not available for synthetic ibus-engine-soh binary")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            populate_minimal_valid_tree(root)
            (root / "scripts").mkdir(parents=True, exist_ok=True)
            shutil.copy2(SCRIPT, root / "scripts" / "check-module-budgets.sh")

            (root / "linux" / "scripts").mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "linux" / "scripts" / "check.sh", root / "linux" / "scripts" / "check.sh")
            os.symlink(ROOT / "linux" / "ibus", root / "linux" / "ibus")

            bin_path = root / "target" / "linux" / "libexec" / "ibus-engine-soh"
            bin_path.parent.mkdir(parents=True, exist_ok=True)
            stub_c = Path(tmp) / "stub.c"
            stub_c.write_text('#include <stdio.h>\nint main(void) { puts("soh-core ABI 6"); return 0; }\n', encoding="utf-8")
            subprocess.run([cc, str(stub_c), "-o", str(bin_path)], check=True)

            xml_path = root / "target" / "linux" / "share" / "ibus" / "component" / "soh.xml"
            xml_path.parent.mkdir(parents=True, exist_ok=True)
            xml_path.write_text(
                '<?xml version="1.0" encoding="utf-8"?>\n'
                "<component><name>soh</name><license>Apache-2.0</license>"
                "<engines><engine><name>soh</name><language>ja</language><icon>soh</icon></engine></engines>"
                "</component>\n",
                encoding="utf-8",
            )

            linux_check = root / "linux" / "scripts" / "check.sh"
            ok = subprocess.run([str(linux_check)], text=True, capture_output=True, check=False)
            self.assertEqual(ok.returncode, 0, msg=f"stdout={ok.stdout}\nstderr={ok.stderr}")
            self.assertIn("== 6. core module line-count budgets", ok.stdout)

            # Overflow priors/mod.rs -> linux/scripts/check.sh must fail closed.
            write_lines(root / "crates/soh-core/src/engine/priors/mod.rs", 401)
            bad = subprocess.run([str(linux_check)], text=True, capture_output=True, check=False)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("FAIL: core module line-count budgets", bad.stderr)

    def test_three_os_host_400_boundary_aggregate_and_c_include_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            populate_minimal_valid_tree(root)
            write_lines(root / "macos/SohDev/SohInputController.swift", 400)
            write_lines(root / "macos/tests/HostHarness/main.swift", 4000)
            write_lines(root / "linux/ibus/soh_ibus_engine.c", 400)
            write_lines(root / "linux/ibus/tests/host_harness.c", 1200)
            write_lines(root / "windows/tsf/soh_tsf_service.cpp", 400)
            write_lines(root / "windows/tests/host_harness.cpp", 1400)

            self.assertEqual(run_guard("--root", str(root)).returncode, 0)

            # 401 lines in any production host file (or unlisted host test helper) fails closed.
            for rel in (
                "macos/SohDev/SohInputController.swift",
                "macos/tests/HostHarness/SystemDouble.swift",
                "linux/ibus/soh_ibus_engine.c",
                "linux/ibus/soh_ibus_engine_internal.h",
                "windows/tsf/soh_tsf_service.cpp",
                "windows/server/soh_server_internal.h",
            ):
                p = root / rel
                write_lines(p, 401)
                res = run_guard("--root", str(root))
                self.assertEqual(res.returncode, 1)
                self.assertIn(f"{rel} has 401 lines, exceeding ceiling 400 (+1)", res.stderr)
                write_lines(p, 100)

            # Non-header #include "*.inc" / "*.cpp" bypass in C/C++ fails closed.
            write_lines(
                root / "windows/tsf/soh_tsf_service.cpp",
                50,
                prefix_lines=('#include "soh_tsf_extra.inc"',),
            )
            res_c_inc = run_guard("--root", str(root))
            self.assertEqual(res_c_inc.returncode, 1)
            self.assertIn("uses forbidden non-header #include", res_c_inc.stderr)
            write_lines(root / "windows/tsf/soh_tsf_service.cpp", 100)

            # Production build script referencing host test harness fails closed.
            write_lines(
                root / "linux/scripts/build.sh",
                10,
                prefix_lines=('cc linux/ibus/tests/host_harness.c',),
            )
            res_iso = run_guard("--root", str(root))
            self.assertEqual(res_iso.returncode, 1)
            self.assertIn("must not be compiled by linux/scripts/build.sh", res_iso.stderr)
            shutil.rmtree(root / "linux/scripts")

            # Aggregate host sharding ceilings block multi-file bloat (e.g. macos > 5600).
            for idx in range(14):
                write_lines(root / f"macos/SohDev/Shard{idx:02d}.swift", 400)
            res_mac_agg = run_guard("--root", str(root))
            self.assertEqual(res_mac_agg.returncode, 1)
            self.assertIn("aggregate production lines across macos =", res_mac_agg.stderr)


if __name__ == "__main__":
    unittest.main()
