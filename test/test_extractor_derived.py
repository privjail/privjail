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

import json
import math
from pathlib import Path

from test.lean_test_support import assert_lean_succeeded, run_lean


def test_scalar_and_list_derived_composition_extracts_to_stdlib(
    tmp_path: Path,
) -> None:
    generated = tmp_path / "scalar_list_composition.py"
    result = run_lean(
        tmp_path,
        "scalar_list_composition.lean",
        "\n".join(
            [
                "import PrivJail.Extractor.ProgramPython",
                "import PrivJail.AggBound",
                "import PrivJail.Extractor.Python.Numeric",
                "",
                "open PrivJail Lean Meta PrivJail.Extractor.Python",
                "",
                "@[python_helper] def scalarListComposition",
                "    (n k : Nat) (b : Float) (dims : List Nat) : Float × Bool × Nat :=",
                "  (descaleNatBound n k, AggBoundScalar.isValidFloatBound b, dims.natProd)",
                "",
                "#eval show MetaM Unit from do",
                f"  IO.FS.writeFile {json.dumps(str(generated))}",
                "    (← renderPythonHelper `scalarListComposition)",
                "",
            ]
        ),
    )
    assert_lean_succeeded(result)

    source = generated.read_text(encoding="utf-8")
    compile(source, str(generated), "exec")
    namespace: dict[str, object] = {"math": math}
    exec(compile(source, str(generated), "exec"), namespace)
    helper = namespace.get("_scalarListComposition")
    assert callable(helper)
    assert helper(3, 2, 1.5, [2, 3, 4]) == (0.75, (True, 24))
