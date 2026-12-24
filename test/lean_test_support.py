# Copyright 2026 TOYOTA MOTOR CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path


LEAN_ROOT = Path(__file__).resolve().parents[1] / "privjail-lean"


def run_lean(
    tmp_path: Path, name: str, source: str
) -> subprocess.CompletedProcess[str]:
    script = tmp_path / name
    script.write_text(textwrap.dedent(source), encoding="utf-8")
    return subprocess.run(
        ["lake", "env", "lean", str(script)],
        cwd=LEAN_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def assert_lean_succeeded(result: subprocess.CompletedProcess[str]) -> None:
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output


def assert_lean_failed(result: subprocess.CompletedProcess[str], message: str) -> None:
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode != 0, output
    assert message in output, output
