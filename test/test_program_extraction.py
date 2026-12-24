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

import re
from pathlib import Path

from test.lean_test_support import run_lean


def test_reference_normal_list_get_extraction_uses_computed_index(
    tmp_path: Path,
) -> None:
    result = run_lean(
        tmp_path,
        "reference_normal_list_get.lean",
        """
import PrivJail.Program.Proof
import PrivJail.Program.Builder
import PrivJail.Extractor.ProgramPython

open PrivJail

def coreListGetRule : Rule [.pub Nat, .list (.pub Nat)] (.pub Nat) :=
  (Program.listGet .here (.there .here)).toRule

def builderListGetRule : Rule [.list (.pub Nat), .pub Nat] (.pub Nat) :=
  (Program.Builder.listGet (.var .here) (.var (.there .here))).toRule

def publicIndexIdentityRule : Rule [.pub Nat] (.pub Nat) :=
  (Program.var .here).toRule

def builderRuleIndexRule : Rule [.list (.pub Nat), .pub Nat] (.pub Nat) :=
  (Program.Builder.listGet
    (.var .here)
    (.rule publicIndexIdentityRule (.cons (.there .here) .nil))).toRule

open Lean Meta PrivJail.Extractor.Python

#eval show MetaM Unit from do
  logInfo (\u2190 renderRuleBody `coreListGetRule #["j", "xs"])
  logInfo "--- builder ---"
  logInfo (\u2190 renderRuleBody `builderListGetRule #["xs", "j"])
  logInfo "--- composed rule index ---"
  logInfo (\u2190 renderRuleBody `builderRuleIndexRule #["xs", "j"])
""",
    )
    output = f"{result.stdout}\n{result.stderr}"

    assert result.returncode == 0, output
    assert "return xs[j]" in output
    indexing_returns = re.findall(
        r"return\s+[A-Za-z_][A-Za-z0-9_]*\[[A-Za-z_][A-Za-z0-9_]*\]",
        output,
    )
    assert len(indexing_returns) == 3


def test_reference_normal_list_get_rejects_private_index(
    tmp_path: Path,
) -> None:
    result = run_lean(
        tmp_path,
        "private_list_index.lean",
        """
import PrivJail.Program.Core

open PrivJail

def invalidPrivateIndex {\u0393 : List CoreTy} {a : CoreTy}
    (indexRef : Ref \u0393 .privNat) (listRef : Ref \u0393 (.list a)) :
    Program \u0393 a :=
  .listGet indexRef listRef
""",
    )
    output = f"{result.stdout}\n{result.stderr}"

    assert result.returncode != 0
    assert "privNat" in output
    assert "pub" in output and "Nat" in output


def test_unknown_template_directive_fails_closed(
    tmp_path: Path,
) -> None:
    result = run_lean(
        tmp_path,
        "unknown_template_directive.lean",
        """
import PrivJail.Extractor.Template

open Lean Meta PrivJail.Extractor.Python

#eval show MetaM Unit from do
  let _ <- fillTemplate "class X:\\n    # @privjail: unknown_directive\\n"
  pure ()
""",
    )
    output = f"{result.stdout}\\n{result.stderr}"

    assert result.returncode != 0
    assert "unsupported template directive" in output
    assert "unknown_directive" in output
