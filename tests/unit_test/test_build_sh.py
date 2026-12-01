# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression tests for CLI option and path validation in root ``build.sh``."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_SH = REPO_ROOT / "build.sh"
BASH = shutil.which("bash") or "/bin/bash"


def _has_linux_cli_env():
    if not Path("/proc/cpuinfo").exists():
        return False
    res = subprocess.run(
        ["getopt", "-T"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=5,
        check=False,
    )
    return res.returncode == 4


@unittest.skipUnless(Path(BASH).exists(), "Bash is required")
class BuildShOptionValidationTest(unittest.TestCase):
    def test_rejects_unsafe_output_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_repo = root / "workspace" / "amct"
            fake_repo.mkdir(parents=True)
            cases = [
                (".", "unsafe directory"),
                ("..", "ancestor directory"),
                ("/", "unsafe directory"),
                (str(fake_repo), "unsafe directory"),
                (str(fake_repo.parent), "ancestor directory"),
            ]
            for unsafe, expected in cases:
                res = self._run_helper(
                    fake_repo,
                    f'validate_output_path --output_path "{unsafe}"',
                )
                self.assertNotEqual(res.returncode, 0, unsafe)
                self.assertIn(expected, res.stderr)

    def test_rejects_internal_working_output_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_repo = Path(tmp) / "workspace" / "amct"
            fake_repo.mkdir(parents=True)
            for internal in (
                "dist",
                "dist/sub",
                "build",
                "build/sub",
                "tmp",
                "amctgraph",
                ".git",
            ):
                res = self._run_helper(
                    fake_repo,
                    f'validate_output_path --output_path "{internal}"',
                )
                self.assertNotEqual(res.returncode, 0, internal)
                self.assertIn("working directory", res.stderr)

            for allowed in ("build_out", "custom_out"):
                ok = self._run_helper(
                    fake_repo,
                    f'validate_output_path --output_path "{allowed}"',
                )
                self.assertEqual(ok.returncode, 0, f"{allowed}: {ok.stderr}")
                self.assertIn(str((fake_repo / allowed).resolve()), ok.stdout)

    def test_rejects_existing_regular_file_as_output_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_repo = root / "amct"
            fake_repo.mkdir()
            target = root / "regular_file"
            target.write_text("keep", encoding="utf-8")
            res = self._run_helper(
                fake_repo,
                f'validate_output_path --output_path "{target}"',
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("not a directory", res.stderr)

    def test_rejects_empty_and_invalid_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_repo = Path(tmp) / "amct"
            fake_repo.mkdir()
            cases = [
                ('validate_output_path --output_path ""', "non-empty path"),
                (
                    'resolve_option_path --cann_3rd_lib_path "" false true',
                    "non-empty path",
                ),
                (
                    'resolve_option_path --cann_3rd_lib_path '
                    f'"{tmp}/missing" false true',
                    "does not exist or is not a directory",
                ),
                ('validate_positive_int -j "0"', "1..2147483647"),
                ('validate_positive_int -j "-1"', "positive integer"),
                ('validate_positive_int -j "abc"', "positive integer"),
                ('validate_positive_int -j "2147483648"', "1..2147483647"),
            ]
            for stmt, expected in cases:
                res = self._run_helper(fake_repo, stmt)
                self.assertNotEqual(res.returncode, 0, stmt)
                self.assertIn(expected, res.stderr)

    def test_accepts_valid_output_path_and_leading_zero_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_repo = root / "amct"
            fake_repo.mkdir()
            custom_out = root / "nested" / "out"
            res = self._run_helper(
                fake_repo,
                "\n".join(
                    [
                        'validate_positive_int -j "08"',
                        'echo "J=${PARSED_POSITIVE_INT}"',
                        f'OUT="$(validate_output_path --output_path "{custom_out}")"',
                        'echo "OUT=${OUT}"',
                    ]
                ),
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("J=8", res.stdout)
            self.assertIn(f"OUT={custom_out.resolve()}", res.stdout)

    def test_prepare_output_dir_preserves_unrelated_files_in_custom_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_repo = root / "amct"
            fake_repo.mkdir()
            custom_out = root / "custom_out"
            custom_out.mkdir()
            keep_file = custom_out / "keep.txt"
            keep_file.write_text("user-data", encoding="utf-8")
            stale_pkg = custom_out / "amct_package"
            stale_pkg.mkdir()
            (stale_pkg / "old.txt").write_text("stale", encoding="utf-8")
            stale_tar = custom_out / "amct_pytorch-1.0.tar.gz"
            stale_tar.write_text("stale-tar", encoding="utf-8")

            cmd = f'OUTPUT_PATH="$(validate_output_path --output_path "{custom_out}")"'
            res = self._run_helper(
                fake_repo,
                "\n".join([cmd, "prepare_output_dir"]),
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue(keep_file.exists())
            self.assertFalse(stale_pkg.exists())
            self.assertFalse(stale_tar.exists())

    @unittest.skipUnless(
        _has_linux_cli_env(),
        "Requires Linux /proc/cpuinfo and GNU getopt",
    )
    def test_cli_entry_rejects_unsafe_and_file_output_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            regular_file = Path(tmp) / "not_a_dir"
            regular_file.write_text("x", encoding="utf-8")
            for args, expected in (
                (["--output_path=.", "--help"], "unsafe directory"),
                (["--output_path=..", "--help"], "ancestor directory"),
                (["--output_path=/", "--help"], "unsafe directory"),
                (["--output_path=dist", "--help"], "working directory"),
                (["--output_path=build", "--help"], "working directory"),
                ([f"--output_path={regular_file}", "--help"], "not a directory"),
                (["--build-type=Invalid", "--help"], "Release or Debug"),
            ):
                res = self._run_build_sh(args)
                self.assertNotEqual(res.returncode, 0, args)
                self.assertIn(expected, res.stderr.lower() + res.stderr)

            valid_out = Path(tmp) / "out"
            ok = self._run_build_sh([f"--output_path={valid_out}", "--help"])
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertIn("Usage:", ok.stdout)

    def _run_helper(self, fake_repo, body):
        with tempfile.TemporaryDirectory() as harness_dir:
            build_copy = Path(harness_dir) / "build_lib.sh"
            lines = BUILD_SH.read_text(encoding="utf-8").splitlines()
            if lines and lines[-1].strip() == 'main "$@"':
                lines = lines[:-1]
            build_copy.write_text("\n".join(lines) + "\n", encoding="utf-8")
            harness = Path(harness_dir) / "run.sh"
            harness.write_text(
                "\n".join(
                    [
                        f"#!{BASH}",
                        "set -e",
                        f'source "{build_copy}"',
                        f'BASEPATH="{fake_repo}"',
                        body,
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            return subprocess.run(
                [BASH, str(harness)],
                cwd=str(fake_repo),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )

    def _run_build_sh(self, args):
        env = os.environ.copy()
        return subprocess.run(
            [BASH, str(BUILD_SH), *args],
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
