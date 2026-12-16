#!/usr/bin/env python3
"""Unit and boundary tests for scripts/check-module-budgets.sh.

Uses Python 3 standard library only. Exercises real repository state, exact
line-ceiling boundaries, off-by-one overflows, missing trailing newlines,
unlisted new-file bypasses, sharded multi-file aggregate overflows, paths
containing spaces, broken symlinks, and empty/malformed roots.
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
    write_lines(root / "crates/soh-core/src/engine/priors.rs", 100)
    write_lines(root / "crates/soh-core/src/engine/tests.rs", 200)
    write_lines(
        root / "crates/soh-core/src/context/mod.rs",
        100,
        prefix_lines=("#[cfg(test)]", "mod tests;"),
    )
    write_lines(root / "crates/soh-core/src/context/tests.rs", 100)
    write_lines(root / "crates/soh-core/src/ranking.rs", 200)


class CheckModuleBudgetsTests(unittest.TestCase):
    def test_real_workspace_passes_and_bash32_compatible(self) -> None:
        res = run_guard("--verbose")
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("core module line-count budgets: OK", res.stdout)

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

    def test_exact_boundary_passes_and_plus_one_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "workspace with spaces"
            populate_minimal_valid_tree(root)
            write_lines(root / "crates/soh-core/src/engine/priors.rs", 1400)
            write_lines(root / "crates/soh-core/src/ranking.rs", 3200)
            write_lines(root / "crates/soh-core/src/engine/tests.rs", 6000)

            ok = run_guard("--root", str(root))
            self.assertEqual(ok.returncode, 0, msg=ok.stderr)

            # Off-by-one overflow in priors.rs (1401 > 1400).
            write_lines(root / "crates/soh-core/src/engine/priors.rs", 1401)
            fail_priors = run_guard("--root", str(root))
            self.assertEqual(fail_priors.returncode, 1)
            self.assertIn("crates/soh-core/src/engine/priors.rs has 1401 lines, exceeding ceiling 1400 (+1)", fail_priors.stderr)

            # Reset priors.rs, test off-by-one overflow in ranking.rs (3201 > 3200).
            write_lines(root / "crates/soh-core/src/engine/priors.rs", 1400)
            write_lines(root / "crates/soh-core/src/ranking.rs", 3201)
            fail_ranking = run_guard("--root", str(root))
            self.assertEqual(fail_ranking.returncode, 1)
            self.assertIn("crates/soh-core/src/ranking.rs has 3201 lines, exceeding ceiling 3200 (+1)", fail_ranking.stderr)

    def test_missing_trailing_newline_does_not_bypass_ceiling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            populate_minimal_valid_tree(root)
            # 1401 lines with NO trailing '\n' (wc -l would report 1400).
            write_lines(
                root / "crates/soh-core/src/engine/priors.rs",
                1401,
                trailing_newline=False,
            )
            res = run_guard("--root", str(root))
            self.assertEqual(res.returncode, 1)
            self.assertIn("1401 lines, exceeding ceiling 1400 (+1)", res.stderr)

    def test_unlisted_new_module_and_spoofed_tests_filename_are_capped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            populate_minimal_valid_tree(root)

            # Exact 1000-line new module passes.
            extra = root / "crates/soh-core/src/engine/sub/priors_extra.rs"
            write_lines(extra, 1000)
            self.assertEqual(run_guard("--root", str(root)).returncode, 0)

            # 1001-line new module fails.
            write_lines(extra, 1001)
            res = run_guard("--root", str(root))
            self.assertEqual(res.returncode, 1)
            self.assertIn("priors_extra.rs has 1001 lines, exceeding ceiling 1000 (+1)", res.stderr)
            extra.unlink()

            # A non-canonical '*_tests.rs' file is still treated as a production module (ceiling 1000).
            spoof = root / "crates/soh-core/src/engine/clamp_tests.rs"
            write_lines(spoof, 1001)
            res_spoof = run_guard("--root", str(root))
            self.assertEqual(res_spoof.returncode, 1)
            self.assertIn("clamp_tests.rs has 1001 lines, exceeding ceiling 1000 (+1)", res_spoof.stderr)

    def test_aggregate_production_ceiling_blocks_multi_file_sharding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            populate_minimal_valid_tree(root)
            # Base production lines in minimal tree = 100 + 100 + 100 + 200 = 500.
            # Add 19 sharded files of 800 lines each (each <= 1000 individual ceiling):
            # 500 + 19 * 800 = 15,700 > 15,600 aggregate production ceiling.
            for idx in range(19):
                write_lines(root / f"crates/soh-core/src/engine/shard_{idx:02d}.rs", 800)

            res = run_guard("--root", str(root))
            self.assertEqual(res.returncode, 1)
            self.assertIn(
                "aggregate production lines across engine/context/ranking = 15700, exceeding ceiling 15600 (+100)",
                res.stderr,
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
            write_lines(no_prod / "crates/soh-core/src/ranking.rs", 10)
            res_no_prod = run_guard("--root", str(no_prod))
            self.assertEqual(res_no_prod.returncode, 1)
            self.assertIn("no production .rs modules found in crates/soh-core/src/engine", res_no_prod.stderr)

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

            # Overflow priors.rs -> linux/scripts/check.sh must fail closed.
            write_lines(root / "crates/soh-core/src/engine/priors.rs", 1401)
            bad = subprocess.run([str(linux_check)], text=True, capture_output=True, check=False)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("FAIL: core module line-count budgets", bad.stderr)

    def test_ranking_tests_split_tightens_prod_ceilings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            populate_minimal_valid_tree(root)
            # Split ranking tests into ranking/tests.rs: ranking.rs ceiling drops from 3200 to 1750,
            # and aggregate production ceiling drops from 15600 to 14170 so extracting 1427 inline
            # test lines cannot unlock +1400 lines of production clamps.
            write_lines(
                root / "crates/soh-core/src/ranking.rs",
                1750,
                prefix_lines=("#[cfg(test)]", "mod tests;"),
            )
            write_lines(root / "crates/soh-core/src/ranking/tests.rs", 1427)
            ok = run_guard("--root", str(root))
            self.assertEqual(ok.returncode, 0, msg=ok.stderr)

            # 1751 lines in ranking.rs fails when ranking/ exists (blocks +1,400-line production bloat).
            write_lines(
                root / "crates/soh-core/src/ranking.rs",
                1751,
                prefix_lines=("#[cfg(test)]", "mod tests;"),
            )
            fail_split = run_guard("--root", str(root))
            self.assertEqual(fail_split.returncode, 1)
            self.assertIn("crates/soh-core/src/ranking.rs has 1751 lines, exceeding ceiling 1750 (+1)", fail_split.stderr)

            # Aggregate production ceiling is tightened to 14170 when ranking/ exists.
            write_lines(
                root / "crates/soh-core/src/ranking.rs",
                1750,
                prefix_lines=("#[cfg(test)]", "mod tests;"),
            )
            # Base prod = 100 + 100 + 100 + 1750 = 2050. Add 13 * 940 = 12220 -> 14270 > 14170.
            for idx in range(13):
                write_lines(root / f"crates/soh-core/src/engine/split_shard_{idx:02d}.rs", 940)
            fail_agg = run_guard("--root", str(root))
            self.assertEqual(fail_agg.returncode, 1)
            self.assertIn("exceeding ceiling 14170 (+100)", fail_agg.stderr)

            # Ambiguous simultaneous ranking.rs and ranking/mod.rs fails closed.
            write_lines(root / "crates/soh-core/src/ranking/mod.rs", 100)
            fail_ambig = run_guard("--root", str(root))
            self.assertEqual(fail_ambig.returncode, 1)
            self.assertIn("ambiguous ranking module", fail_ambig.stderr)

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

    def test_include_macro_and_path_attribute_bypasses_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            populate_minimal_valid_tree(root)

            # Comments mentioning include!() or #[path = "..."] must NOT false-positive.
            write_lines(
                root / "crates/soh-core/src/engine/priors.rs",
                50,
                prefix_lines=("// Do not use include!(\"clamps.inc\") or #[path = \"../x.rs\"]",),
            )
            self.assertEqual(run_guard("--root", str(root)).returncode, 0)

            # Non-comment include!() fails closed.
            write_lines(
                root / "crates/soh-core/src/engine/priors.rs",
                50,
                prefix_lines=('include!("priors_clamps.inc");',),
            )
            res_inc = run_guard("--root", str(root))
            self.assertEqual(res_inc.returncode, 1)
            self.assertIn("priors.rs:1 uses forbidden include*!() macro", res_inc.stderr)

            # Non-comment #[path = "..."] fails closed.
            write_lines(
                root / "crates/soh-core/src/engine/priors.rs",
                50,
                prefix_lines=('#[path = "../priors_overflow.rs"]', "mod priors_overflow;"),
            )
            res_path = run_guard("--root", str(root))
            self.assertEqual(res_path.returncode, 1)
            self.assertIn("priors.rs:1 uses forbidden #[path = ...] attribute", res_path.stderr)


if __name__ == "__main__":
    unittest.main()
