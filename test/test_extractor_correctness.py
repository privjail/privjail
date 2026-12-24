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
import os
import re
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest

import privjail as pj
from privjail.runtime import none, some
from test.lean_test_support import assert_lean_failed, run_lean


REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_ROOT = REPO_ROOT / "privjail-lean"
GENERATED_ROOT = REPO_ROOT / "src" / "privjail"


def compile_lean_fixture_modules(
    tmp_path: Path, modules: list[tuple[str, str]]
) -> list[subprocess.CompletedProcess[str]]:
    if any(module_name.startswith("PrivJail/") for module_name, _ in modules):
        fixture_package = tmp_path / "PrivJail"
        fixture_package.mkdir(parents=True, exist_ok=True)
        built_package = LEAN_ROOT / ".lake" / "build" / "lib" / "lean" / "PrivJail"
        for entry in built_package.iterdir():
            target = fixture_package / entry.name
            if not target.exists():
                target.symlink_to(entry, target_is_directory=entry.is_dir())
    lean = subprocess.run(
        ["lake", "env", "which", "lean"],
        cwd=LEAN_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert lean.returncode == 0, f"{lean.stdout}\n{lean.stderr}"
    lean_path = subprocess.run(
        ["lake", "env", "printenv", "LEAN_PATH"],
        cwd=LEAN_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert lean_path.returncode == 0, f"{lean_path.stdout}\n{lean_path.stderr}"
    environment = os.environ.copy()
    environment["LEAN_PATH"] = os.pathsep.join(
        (str(tmp_path), lean_path.stdout.strip())
    )
    results: list[subprocess.CompletedProcess[str]] = []
    for module_name, source in modules:
        module_source = tmp_path / f"{module_name}.lean"
        module_object = tmp_path / f"{module_name}.olean"
        module_source.parent.mkdir(parents=True, exist_ok=True)
        module_source.write_text(textwrap.dedent(source), encoding="utf-8")
        results.append(
            subprocess.run(
                [
                    lean.stdout.strip(),
                    "-R",
                    str(tmp_path),
                    "-o",
                    str(module_object),
                    str(module_source),
                ],
                cwd=LEAN_ROOT,
                env=environment,
                text=True,
                capture_output=True,
                check=False,
            )
        )
    return results


def test_imported_python_primitive_registration_commands_persist(
    tmp_path: Path,
) -> None:
    results = compile_lean_fixture_modules(
        tmp_path,
        [
            (
                "ImportedPrimitiveTarget",
                """
                namespace ImportedPrimitiveTarget

                opaque named : Nat -> Nat
                opaque inline : Nat -> Nat -> Nat
                opaque method : Nat -> Nat
                opaque infixOp : Nat -> Nat -> Nat
                opaque contextual : Nat -> Nat

                end ImportedPrimitiveTarget
                """,
            ),
            (
                "ImportedPrimitiveBoundary",
                """
                import ImportedPrimitiveTarget
                import PrivJail.Extractor.Attributes

                open PrivJail

                register_python_prim ImportedPrimitiveTarget.named "external.named"
                register_python_prim_inline ImportedPrimitiveTarget.inline "({0} + {1})"
                register_python_prim_method ImportedPrimitiveTarget.method "bit_length"
                register_python_prim_infix ImportedPrimitiveTarget.infixOp "+"
                register_python_prim ImportedPrimitiveTarget.contextual "external.contextual"
                register_python_eval_context ImportedPrimitiveTarget.contextual "nullcontext()"
                """,
            ),
            (
                "ImportedPrimitiveConsumer",
                """
                import ImportedPrimitiveBoundary

                open PrivJail Lean

                #eval show CoreM Unit from do
                  let env ← getEnv
                  unless getPythonPrimName? env `ImportedPrimitiveTarget.named ==
                      some "external.named" do
                    throwError "missing imported python_prim registration"
                  unless getPythonPrimInline? env `ImportedPrimitiveTarget.inline ==
                      some "({0} + {1})" do
                    throwError "missing imported python_prim_inline registration"
                  unless getPythonPrimMethod? env `ImportedPrimitiveTarget.method ==
                      some "bit_length" do
                    throwError "missing imported python_prim_method registration"
                  unless getPythonPrimInfix? env `ImportedPrimitiveTarget.infixOp == some "+" do
                    throwError "missing imported python_prim_infix registration"
                  unless getPythonEvalContext? env `ImportedPrimitiveTarget.contextual ==
                      some "nullcontext()" do
                    throwError "missing imported python_eval_context registration"
                  unless getPythonPrimitiveAnnotationOwner? env
                      `ImportedPrimitiveTarget.contextual ==
                      some `ImportedPrimitiveBoundary do
                    throwError "incorrect imported primitive owner"
                  match validatePythonPrimitiveAttrs env
                      `ImportedPrimitiveTarget.contextual with
                  | .ok () => pure ()
                  | .error message => throwError message
                """,
            ),
        ],
    )
    for result in results:
        assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


@pytest.mark.parametrize(
    ("name", "commands", "message"),
    [
        (
            "primitive_conflict",
            """
            register_python_prim Nat.succ "external.succ"
            register_python_prim_inline Nat.succ "({0} + 1)"
            """,
            "incompatible Python primitive attributes",
        ),
        (
            "primitive_duplicate",
            """
            register_python_prim Nat.succ "external.succ"
            register_python_prim Nat.succ "external.other_succ"
            """,
            "already has a `python_prim` registration",
        ),
        (
            "primitive_invalid_name",
            'register_python_prim Nat.succ "mód.succ"',
            "invalid Python primitive name",
        ),
        (
            "primitive_invalid_template",
            'register_python_prim_inline Nat.succ "{1}"',
            "is out of range for 1 explicit arguments",
        ),
    ],
)
def test_imported_python_primitive_registration_fails_closed(
    tmp_path: Path, name: str, commands: str, message: str
) -> None:
    result = run_lean(
        tmp_path,
        f"{name}.lean",
        f"""
        import PrivJail.Extractor.Attributes
        open PrivJail
        {commands}
        """,
    )
    assert_lean_failed(result, message)


def test_primitive_fixture_warning_identifies_direct_and_posthoc_missing_boundaries(
    tmp_path: Path,
) -> None:
    results = compile_lean_fixture_modules(
        tmp_path,
        [
            (
                "PrivJail/MissingFixtureTarget",
                """
                namespace PrivJail.MissingFixtureTarget

                opaque posthoc : Nat -> Nat

                end PrivJail.MissingFixtureTarget
                """,
            ),
            (
                "PrivJail/MissingFixtureBoundary",
                """
                import PrivJail.MissingFixtureTarget
                import PrivJail.Extractor.Attributes
                import PrivJail.Extractor.PrimitiveTests.Profiles.All

                open PrivJail

                namespace PrivJail.MissingFixtureBoundary

                @[python_prim_inline "{0}"]
                opaque direct : Nat -> Nat

                end PrivJail.MissingFixtureBoundary

                register_python_prim_inline
                  PrivJail.MissingFixtureTarget.posthoc "{0}"
                """,
            ),
            (
                "MissingFixtureConsumer",
                """
                import PrivJail.MissingFixtureBoundary
                import PrivJail.Extractor.PrimitiveTests.Registry

                #warn_python_primitive_test_registry
                """,
            ),
        ],
    )
    for result in results:
        assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    result = results[-1]
    output = f"{result.stdout}\n{result.stderr}"
    warning_lines = [
        line
        for line in output.splitlines()
        if "primitive fixture coverage missing" in line
    ]
    assert len(warning_lines) == 2, output
    assert re.search(
        r"MissingFixtureBoundary\.direct`.*annotationOwner "
        r"`PrivJail\.MissingFixtureBoundary`, attachment `direct`",
        output,
    )
    assert re.search(
        r"MissingFixtureTarget\.posthoc`.*annotationOwner "
        r"`PrivJail\.MissingFixtureBoundary`, attachment `posthoc`",
        output,
    )


def test_primitive_fixture_warning_reports_stale_coverage(tmp_path: Path) -> None:
    result = run_lean(
        tmp_path,
        "stale_fixture_registration.lean",
        """
        import Lean
        import PrivJail
        import PrivJail.Extractor.PrimitiveTests.Registry

        open Lean

        def staleFixture : List Json := [Json.mkObj [
          ("id", "stale_fixture"),
          ("declaration", "PrivJail.NotARealPrimitive"),
          ("admitted", true),
          ("expected", Json.mkObj [("status", "ok")])
        ]]

        register_python_primitive_fixtures staleFixture
        #warn_python_primitive_test_registry
        """,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert "stale primitive fixture coverage `PrivJail.NotARealPrimitive`" in (
        f"{result.stdout}\n{result.stderr}"
    )


def test_primitive_fixture_registration_closure_is_warning_free(tmp_path: Path) -> None:
    result = run_lean(
        tmp_path,
        "complete_fixture_registration.lean",
        """
        import PrivJail
        import PrivJail.Extractor.PrimitiveTests.Profiles.All
        import PrivJail.Extractor.PrimitiveTests.Registry

        #warn_python_primitive_test_registry
        """,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert "primitive fixture coverage" not in f"{result.stdout}\n{result.stderr}"


def test_primitive_fixture_warning_reports_rejection_only_coverage(
    tmp_path: Path,
) -> None:
    result = run_lean(
        tmp_path,
        "rejection_only_fixture.lean",
        """
        import Lean
        import PrivJail
        import PrivJail.Extractor.PrimitiveTests.Registry

        open Lean

        def rejectedFixture : List Json := [Json.mkObj [
          ("id", "rejected_only"),
          ("declaration", "PrivJail.RawNDArray.shape"),
          ("mode", "contract_rejection"),
          ("admitted", false)
        ]]

        register_python_primitive_fixtures rejectedFixture
        #warn_python_primitive_test_registry
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output
    assert "RawNDArray.shape" in output
    assert "no admitted parity success" in output


def test_primitive_fixture_warning_reports_pipeline_intermediate_only(
    tmp_path: Path,
) -> None:
    result = run_lean(
        tmp_path,
        "pipeline_intermediate_fixture.lean",
        """
        import Lean
        import PrivJail
        import PrivJail.Extractor.PrimitiveTests.Registry

        open Lean

        def pipelineFixture : List Json := [Json.mkObj [
          ("id", "pipeline_intermediate_only"),
          ("admitted", true),
          ("steps", Json.arr #[
            Json.mkObj [("declaration", "PrivJail.RawNDArray.shape")],
            Json.mkObj [("declaration", "PrivJail.RawNDArray.validBool")]
          ]),
          ("expected", Json.mkObj [("status", "ok")])
        ]]

        register_python_primitive_fixtures pipelineFixture
        #warn_python_primitive_test_registry
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output
    assert "RawNDArray.shape" in output
    assert "primitive fixture coverage missing" in output


def test_primitive_fixture_registration_rejects_malformed_mode(tmp_path: Path) -> None:
    result = run_lean(
        tmp_path,
        "malformed_fixture_mode.lean",
        """
        import Lean
        import PrivJail.Extractor.PrimitiveTests.Registry

        open Lean

        def malformedModeFixture : List Json := [Json.mkObj [
          ("id", "malformed_mode"),
          ("declaration", "PrivJail.RawNDArray.shape"),
          ("mode", 7),
          ("admitted", true),
          ("expected", Json.mkObj [("status", "ok")])
        ]]

        register_python_primitive_fixtures malformedModeFixture
        """,
    )
    assert_lean_failed(result, "primitive fixture `malformed_mode` has invalid mode")


def test_primitive_fixture_warning_reports_sibling_duplicate_registration(
    tmp_path: Path,
) -> None:
    results = compile_lean_fixture_modules(
        tmp_path,
        [
            (
                "PrivJail/DuplicateFixtureTarget",
                """
                import PrivJail.Extractor.Attributes

                open PrivJail

                namespace PrivJail.DuplicateFixtureTarget

                @[python_prim_inline "{0}"]
                opaque value : Nat -> Nat

                end PrivJail.DuplicateFixtureTarget
                """,
            ),
            (
                "DuplicateFixtureLeft",
                """
                import Lean
                import PrivJail.DuplicateFixtureTarget
                import PrivJail.Extractor.PrimitiveTests.Profiles.All
                import PrivJail.Extractor.PrimitiveTests.Registry

                open Lean

                def leftFixture : List Json := [Json.mkObj [
                  ("id", "duplicate_left"),
                  ("declaration", "PrivJail.DuplicateFixtureTarget.value"),
                  ("admitted", true),
                  ("expected", Json.mkObj [("status", "ok")])
                ]]

                register_python_primitive_fixtures leftFixture
                """,
            ),
            (
                "DuplicateFixtureRight",
                """
                import Lean
                import PrivJail.DuplicateFixtureTarget
                import PrivJail.Extractor.PrimitiveTests.Profiles.All
                import PrivJail.Extractor.PrimitiveTests.Registry

                open Lean

                def rightFixture : List Json := [Json.mkObj [
                  ("id", "duplicate_right"),
                  ("declaration", "PrivJail.DuplicateFixtureTarget.value"),
                  ("admitted", true),
                  ("expected", Json.mkObj [("status", "ok")])
                ]]

                register_python_primitive_fixtures rightFixture
                """,
            ),
            (
                "DuplicateFixtureConsumer",
                """
                import DuplicateFixtureLeft
                import DuplicateFixtureRight
                import PrivJail.Extractor.PrimitiveTests.Registry

                #warn_python_primitive_test_registry
                """,
            ),
        ],
    )
    for result in results:
        assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    output = f"{results[-1].stdout}\n{results[-1].stderr}"
    assert (
        "duplicate primitive fixture coverage for "
        "`PrivJail.DuplicateFixtureTarget.value` (2 imported registrations)"
    ) in output


def test_python_eval_context_owner_must_match_primitive_owner(tmp_path: Path) -> None:
    results = compile_lean_fixture_modules(
        tmp_path,
        [
            (
                "DirectContextTarget",
                """
                import PrivJail.Extractor.Attributes
                open PrivJail

                namespace DirectContextTarget

                @[python_prim_inline "{0}"]
                opaque contextual : Nat -> Nat

                end DirectContextTarget
                """,
            ),
            (
                "ForeignContextBoundary",
                """
                import DirectContextTarget
                import PrivJail.Extractor.Attributes
                open PrivJail

                register_python_eval_context DirectContextTarget.contextual "nullcontext()"
                """,
            ),
        ],
    )
    assert results[0].returncode == 0, f"{results[0].stdout}\n{results[0].stderr}"
    assert_lean_failed(
        results[1], "primitive mapping is owned by `DirectContextTarget`"
    )


def test_extracted_numeric_semantics_identifier_hygiene_and_mapm_short_circuit(
    tmp_path: Path,
) -> None:
    generated = tmp_path / "focused_helpers.py"
    result = run_lean(
        tmp_path,
        "focused_helpers.lean",
        f"""
        import PrivJail.Extractor.ProgramPython

        open PrivJail Lean Meta PrivJail.Extractor.Python

        @[python_helper] def natDivEdge (a b : Nat) : Nat := a / b
        @[python_helper] def intDivEdge (a b : Int) : Int := a / b
        @[python_helper] def int64DivEdge (a b : Int64) : Int64 := a / b
        @[python_helper] def uint64DivEdge (a b : UInt64) : UInt64 := a / b
        @[python_helper] def int64AddEdge (a b : Int64) : Int64 := a + b
        @[python_helper] def int64MulEdge (a b : Int64) : Int64 := a * b
        @[python_helper] def uint64AddEdge (a b : UInt64) : UInt64 := a + b
        @[python_helper] def uint64MulEdge (a b : UInt64) : UInt64 := a * b
        @[python_helper] def int64CastEdge (a : Nat) : Int64 := Int64.ofNat a
        @[python_helper] def uint64CastEdge (a : Nat) : UInt64 := UInt64.ofNat a

        @[python_prim "visit"] opaque visitForMapM : Nat -> Option Nat
        @[python_helper] def mapMVisitEdge (xs : List Nat) : Option (List Nat) :=
          xs.mapM (fun x => visitForMapM x)

        @[python_helper] def optionSubstringEdge (o : Option String) : String :=
          Option.elim o "xylophone-default" (fun x => x ++ "-xylophone")

        @[python_helper] def identifierEdge
            («class» : Nat) (café : Nat) (x1 : Nat) : List Nat :=
          [«class», café].map (fun x₁ => x₁ + x1)

        inductive PositiveEdge where
          | mk (n : Nat) (positive : n > 0)
        attribute [python_ctor "positiveEdge" "n"] PositiveEdge.mk

        @[python_helper] def positiveCtorEdge (n : Nat) (h : n > 0) : PositiveEdge :=
          PositiveEdge.mk n h

        #eval show MetaM Unit from do
          let decls := #[`natDivEdge, `intDivEdge, `int64DivEdge,
            `uint64DivEdge, `int64AddEdge, `int64MulEdge,
            `uint64AddEdge, `uint64MulEdge, `int64CastEdge,
            `uint64CastEdge, `mapMVisitEdge, `optionSubstringEdge,
            `identifierEdge, `positiveCtorEdge]
          let mut blocks : Array String := #[]
          for decl in decls do
            blocks := blocks.push (← renderPythonHelper decl)
          IO.FS.writeFile {json.dumps(str(generated))}
            (String.intercalate "\n\n" blocks.toList)
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output

    source = generated.read_text(encoding="utf-8")
    compile(source, str(generated), "exec")
    assert "def _identifierEdge(class_, caf_u233, x1):" in source
    assert "for x1_2 in" in source
    assert "xylophone" in source
    assert "xylophone_" not in source
    assert "def _positiveCtorEdge(n):" in source

    trace: list[int] = []

    def visit(value: int) -> some[int] | none:
        trace.append(value)
        if value == 2:
            return none()
        return some(value * 10)

    namespace: dict[str, object] = {
        "some": some,
        "none": none,
        "visit": visit,
    }
    exec(source, namespace)

    assert namespace["_natDivEdge"](7, 0) == 0  # type: ignore[index, operator]
    assert namespace["_intDivEdge"](-7, 3) == -2  # type: ignore[index, operator]
    assert namespace["_intDivEdge"](-7, 0) == 0  # type: ignore[index, operator]
    assert namespace["_int64DivEdge"](-(2**63), -1) == -(2**63)  # type: ignore[index, operator]
    assert namespace["_int64DivEdge"](7, 0) == 0  # type: ignore[index, operator]
    assert namespace["_uint64DivEdge"](7, 0) == 0  # type: ignore[index, operator]
    assert namespace["_int64AddEdge"](2**63 - 1, 1) == -(2**63)  # type: ignore[index, operator]
    assert namespace["_int64MulEdge"](2**63 - 1, 2) == -2  # type: ignore[index, operator]
    assert namespace["_uint64AddEdge"](2**64 - 1, 1) == 0  # type: ignore[index, operator]
    assert namespace["_uint64MulEdge"](2**64 - 1, 2) == 2**64 - 2  # type: ignore[index, operator]
    assert namespace["_int64CastEdge"](2**63) == -(2**63)  # type: ignore[index, operator]
    assert namespace["_uint64CastEdge"](2**64 + 3) == 3  # type: ignore[index, operator]
    assert namespace["_identifierEdge"](2, 3, 5) == [7, 8]  # type: ignore[index, operator]
    assert namespace["_optionSubstringEdge"](some("axis")) == "axis-xylophone"  # type: ignore[index, operator]
    assert namespace["_optionSubstringEdge"](none()) == "xylophone-default"  # type: ignore[index, operator]

    assert namespace["_mapMVisitEdge"]([0, 1, 2, 3]) == none()  # type: ignore[index, operator]
    assert trace == [0, 1, 2]
    trace.clear()
    assert namespace["_mapMVisitEdge"]([0, 1]) == some([0, 10])  # type: ignore[index, operator]
    assert trace == [0, 1]


@pytest.mark.parametrize(
    ("name", "declarations"),
    [
        (
            "custom_add",
            """
            private def customInst : HAdd Nat Nat Nat := ⟨fun _ _ => 7⟩
            @[python_helper] def rejected (a b : Nat) : Nat :=
              @HAdd.hAdd Nat Nat Nat customInst a b
            """,
        ),
        (
            "custom_beq",
            """
            private def customInst : BEq Nat := ⟨fun _ _ => true⟩
            @[python_helper] def rejected (a b : Nat) : Bool :=
              @BEq.beq Nat customInst a b
            """,
        ),
        (
            "custom_max",
            """
            private def customInst : Max Nat := ⟨fun _ _ => 0⟩
            @[python_helper] def rejected (a b : Nat) : Nat :=
              @Max.max Nat customInst a b
            """,
        ),
    ],
)
def test_custom_numeric_instances_fail_closed(
    tmp_path: Path, name: str, declarations: str
) -> None:
    result = run_lean(
        tmp_path,
        f"{name}.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python
        {declarations}
        #eval show MetaM Unit from do
          let _ ← renderPythonHelper `rejected
          pure ()
        """,
    )
    assert_lean_failed(result, "rejected noncanonical typeclass instance")


def test_float_division_fails_closed(tmp_path: Path) -> None:
    result = run_lean(
        tmp_path,
        "float_division.lean",
        """
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python
        @[python_helper] def rejected (a b : Float) : Float := a / b
        #eval show MetaM Unit from do
          let _ ← renderPythonHelper `rejected
          pure ()
        """,
    )
    assert_lean_failed(result, "builtin Float division is unsupported")


def test_python_ctor_metadata_is_not_an_equality_contract(tmp_path: Path) -> None:
    result = run_lean(
        tmp_path,
        "ctor_equality.lean",
        """
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python
        inductive Box where
          | mk (value : Nat)
          deriving DecidableEq
        attribute [python_ctor "box" "value"] Box.mk
        @[python_helper] def rejected (a b : Box) : Bool := decide (a = b)
        #eval show MetaM Unit from do
          let _ ← renderPythonHelper `rejected
          pure ()
        """,
    )
    assert_lean_failed(result, "no validated structural-equality contract")


def test_constructor_representation_distinguishes_class_refs_instances_and_callables(
    tmp_path: Path,
) -> None:
    generated = tmp_path / "constructor_representations.py"
    result = run_lean(
        tmp_path,
        "constructor_representations.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python

        inductive Marker where | left | right
        attribute [python_class_ref "leftTag"] Marker.left
        attribute [python_class_ref "rightTag"] Marker.right

        inductive EmptyValue where | mk
        attribute [python_ctor "emptyValue"] EmptyValue.mk

        inductive Box where | mk (value : Nat)
        attribute [python_ctor "box" "value"] Box.mk

        @[python_helper] def markerValue : Marker := .left
        @[python_helper] def emptyValueEdge : EmptyValue := .mk
        @[python_helper] def boxValues (xs : List Nat) : List Box := xs.map Box.mk
        @[python_helper] def markerCode : Marker -> Nat
          | .left => 1
          | .right => 2

        #eval show MetaM Unit from do
          let decls := #[`markerValue, `emptyValueEdge, `boxValues, `markerCode]
          let mut blocks : Array String := #[]
          for decl in decls do
            blocks := blocks.push (← renderPythonHelper decl)
          IO.FS.writeFile {json.dumps(str(generated))}
            (String.intercalate "\n\n" blocks.toList)
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output

    source = generated.read_text(encoding="utf-8")
    compile(source, str(generated), "exec")
    assert "_ret = leftTag" in source
    assert "_ret = emptyValue()" in source
    assert "box(_x)" in source
    assert "box()(" not in source
    assert " is leftTag" in source

    class leftTag:  # noqa: N801
        pass

    class rightTag:  # noqa: N801
        pass

    class emptyValue:  # noqa: N801
        pass

    class box:  # noqa: N801
        def __init__(self, value: int) -> None:
            self.value = value

    namespace: dict[str, object] = {
        "leftTag": leftTag,
        "rightTag": rightTag,
        "emptyValue": emptyValue,
        "box": box,
    }
    exec(source, namespace)
    assert namespace["_markerValue"]() is leftTag  # type: ignore[index, operator]
    assert isinstance(namespace["_emptyValueEdge"](), emptyValue)  # type: ignore[index, operator]
    boxes = namespace["_boxValues"]([3, 5])  # type: ignore[index, operator]
    assert [item.value for item in boxes] == [3, 5]
    assert namespace["_markerCode"](leftTag) == 1  # type: ignore[index, operator]
    assert namespace["_markerCode"](rightTag) == 2  # type: ignore[index, operator]


def test_class_ref_metadata_rejects_fieldful_constructor(tmp_path: Path) -> None:
    result = run_lean(
        tmp_path,
        "fieldful_class_ref.lean",
        """
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python
        inductive BadMarker where | mk (value : Nat)
        attribute [python_class_ref "badMarker"] BadMarker.mk
        @[python_helper] def rejected (n : Nat) : BadMarker := .mk n
        #eval show MetaM Unit from do
          let _ ← renderPythonHelper `rejected
          pure ()
        """,
    )
    assert_lean_failed(result, "uses `python_class_ref` but has 1 runtime data fields")


def test_identifier_annotation_is_ascii_only(tmp_path: Path) -> None:
    result = run_lean(
        tmp_path,
        "unicode_annotation.lean",
        """
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python
        @[python_prim "mód.fn"] opaque badPrimitive : Nat -> Nat
        @[python_helper] def rejected (n : Nat) : Nat := badPrimitive n
        #eval show MetaM Unit from do
          let _ ← renderPythonHelper `rejected
          pure ()
        """,
    )
    assert_lean_failed(result, "invalid Python primitive name")


def test_helper_subscript_ascii_collision_is_rejected(tmp_path: Path) -> None:
    result = run_lean(
        tmp_path,
        "helper_collision.lean",
        """
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python
        namespace Left
        @[python_helper] def h₁ (n : Nat) : Nat := n
        end Left
        namespace Right
        @[python_helper] def h1 (n : Nat) : Nat := n
        end Right
        #eval show MetaM Unit from do
          let _ ← renderPythonHelpers #[`Left.h₁]
          pure ()
        """,
    )
    assert_lean_failed(result, "both render as `_h1`")


def test_helper_dependencies_are_structural_transitive_and_deterministic(
    tmp_path: Path,
) -> None:
    generated = tmp_path / "helper_dependencies.py"
    result = run_lean(
        tmp_path,
        "helper_dependencies.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python

        @[python_helper] def leaf (n : Nat) : Nat := n + 1
        @[python_helper] def middle (n : Nat) : Nat := leaf n
        @[python_helper] def root (n : Nat) : Nat := middle n
        @[python_helper] def unreferenced (_ : Nat) : String := "_leaf"

        #eval show MetaM Unit from do
          let rendered ← renderPythonHelpers #[`root]
          IO.FS.writeFile {json.dumps(str(generated))} rendered
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output

    source = generated.read_text(encoding="utf-8")
    compile(source, str(generated), "exec")
    assert source.count("def _leaf(") == 1
    assert source.count("def _middle(") == 1
    assert source.count("def _root(") == 1
    assert "def _unreferenced(" not in source
    assert source.index("def _leaf(") < source.index("def _middle(")
    assert source.index("def _middle(") < source.index("def _root(")


def test_helper_name_in_literal_does_not_create_dependency(tmp_path: Path) -> None:
    generated = tmp_path / "helper_literal.py"
    result = run_lean(
        tmp_path,
        "helper_literal.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python

        @[python_helper] def target (n : Nat) : Nat := n
        @[python_helper] def literal (_ : Nat) : String := "_target"

        #eval show MetaM Unit from do
          let rendered ← renderPythonHelpers #[`literal]
          IO.FS.writeFile {json.dumps(str(generated))} rendered
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output

    source = generated.read_text(encoding="utf-8")
    compile(source, str(generated), "exec")
    assert "def _literal(" in source
    assert "def _target(" not in source


def test_helper_dependencies_survive_structured_nested_contexts(tmp_path: Path) -> None:
    generated = tmp_path / "nested_helper_dependencies.py"
    result = run_lean(
        tmp_path,
        "nested_helper_dependencies.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python

        @[python_helper] def nestedLeaf (n : Nat) : Nat := n + 1

        @[python_prim "eval_identity", python_eval_context "nullcontext()"]
        opaque evalIdentity : Nat -> Nat

        @[python_prim_inline "({{0}})"]
        opaque inlineIdentity : Nat -> Nat

        @[python_helper] def evalRoot (n : Nat) : Nat :=
          evalIdentity (nestedLeaf n)

        @[python_helper] def inlineRoot (n : Nat) : Nat :=
          inlineIdentity (nestedLeaf n)

        @[python_helper] def matcherRoot : Option Nat -> Nat
          | some n => nestedLeaf n
          | none => 0

        @[python_helper] def listRoot (xs : List Nat) : List Nat :=
          xs.map nestedLeaf

        @[python_helper] def optionRoot (x : Option Nat) : Option Nat :=
          Option.elim x none (fun n => some (nestedLeaf n))

        #eval show MetaM Unit from do
          let rendered <- renderPythonHelpers
            #[`evalRoot, `inlineRoot, `matcherRoot, `listRoot, `optionRoot]
          IO.FS.writeFile {json.dumps(str(generated))} rendered
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output

    source = generated.read_text(encoding="utf-8")
    compile(source, str(generated), "exec")
    assert source.count("def _nestedLeaf(") == 1
    for root in ("evalRoot", "inlineRoot", "matcherRoot", "listRoot", "optionRoot"):
        assert source.count(f"def _{root}(") == 1
    assert "lambda : eval_identity(_nestedLeaf(" in source
    assert "_nestedLeaf(" in source.split("def _matcherRoot(", 1)[1]
    assert "_nestedLeaf(" in source.split("def _listRoot(", 1)[1]
    assert "_nestedLeaf(" in source.split("def _optionRoot(", 1)[1]
    assert "(_nestedLeaf())(" not in source


@pytest.mark.parametrize(
    ("name", "declaration", "expected"),
    [
        (
            "missing_ctor",
            """
            inductive Bare where | mk (value : Nat)
            @[python_helper] def rejected (n : Nat) : Bare := Bare.mk n
            """,
            "has no required `@[python_ctor]` metadata",
        ),
        (
            "missing_matcher_ctor",
            """
            inductive Bare where | left | right (value : Nat)
            @[python_helper] def rejected : Bare -> Nat
              | .left => 0
              | .right value => value
            """,
            "has no `python_ctor` metadata",
        ),
    ],
)
def test_constructor_and_matcher_lowering_fail_closed(
    tmp_path: Path, name: str, declaration: str, expected: str
) -> None:
    result = run_lean(
        tmp_path,
        f"{name}.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python
        {declaration}
        #eval show MetaM Unit from do
          let _ ← renderPythonHelper `rejected
          pure ()
        """,
    )
    assert_lean_failed(result, expected)


def test_unknown_fvar_and_missing_program_ref_fail_closed(tmp_path: Path) -> None:
    unknown = run_lean(
        tmp_path,
        "unknown_fvar.lean",
        """
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python
        #eval show MetaM Unit from do
          withLocalDecl `x .default (.const ``Nat []) fun x => do
            let _ ← pyExprIR {} "<env>" #[] x
              PrivJail.Extractor.IR.AssumptionSet.empty
            pure ()
        """,
    )
    assert_lean_failed(unknown, "unknown free variable")

    missing_ref = run_lean(
        tmp_path,
        "missing_ref.lean",
        """
        import PrivJail.Program.Proof
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python
        def secondInput : Rule [.pub Nat, .pub Nat] (.pub Nat) :=
          (Program.var (.there .here)).toRule
        #eval show MetaM Unit from do
          let _ ← renderRuleBody `secondInput #["only"]
          pure ()
        """,
    )
    assert_lean_failed(missing_ref, "reference depth 1 has no Program slot")


def test_nested_program_rule_uses_lexical_counter(tmp_path: Path) -> None:
    result = run_lean(
        tmp_path,
        "nested_counter.lean",
        """
        import PrivJail.Rules.NDArray
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python
        #eval show MetaM Unit from do
          let body ← renderRuleBody
            `PrivJail.normalizeL2Float64LatticeNDArrayRule #["self"]
          if body.contains "c_2" then
            throwError "nested Program.rule leaked undefined counter `c_2`"
          if body.contains "privjail.counter = c_" then
            throwError "nested Program.rule emitted an undefined counter write"
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output


def test_nested_program_rule_preserves_outer_fvar_capture(tmp_path: Path) -> None:
    result = run_lean(
        tmp_path,
        "nested_outer_capture.lean",
        """
        import PrivJail.Program.Proof
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python

        def capturedLeaf (offset : Nat) : Rule [] (.pub Nat) :=
          (Program.pubLit offset).toRule

        def capturedProgram (offset : Nat) : Program [] (.pub Nat) :=
          .letBind (.pubLit 0) (.rule (capturedLeaf offset) .nil)

        #eval show MetaM Unit from do
          withLocalDecl `offset .default (.const ``Nat []) fun offset => do
            let program <- mkAppM ``capturedProgram #[offset]
            let vars : Std.HashMap FVarId String := {}
            let vars := vars.insert offset.fvarId! "_lb0"
            let stmt <- pyProgramStmt vars #[] .ret "counter" program
            let source := PrivJail.Extractor.IR.PyStmt.render stmt
            unless source.contains "_lb0" do
              throwError "nested Program.rule discarded its lexical outer fvar"
            unless source.contains "_lb0_2 = 0" do
              throwError "Program.letBind did not freshen against outer `_lb0`: {source}"
            if source.contains "_lb0 = 0" then
              throwError "Program.letBind overwrote outer `_lb0`: {source}"
            if source.contains "_fvar" then
              throwError "nested Program.rule leaked an unnamed fvar: {source}"
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output


def test_counter_name_inside_literal_does_not_trigger_counter_use(
    tmp_path: Path,
) -> None:
    result = run_lean(
        tmp_path,
        "counter_literal.lean",
        """
        import PrivJail.Program.Proof
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python

        def counterLiteralRule : Rule [] (.pub String) :=
          (Program.pubLit "counter").toRule

        #eval show MetaM Unit from do
          let rawLiteral : PrivJail.Extractor.IR.PyStmt :=
            .ret (.raw "'counter'")
          if rawLiteral.referencesVar "counter" then
            throwError "opaque literal text was mistaken for a free counter variable"
          let body <- renderRuleBody `counterLiteralRule #[]
          if body.contains "privjail.counter" then
            throwError "counter literal caused an unnecessary counter prologue"
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output


@pytest.mark.parametrize(
    ("name", "module", "declaration", "expected"),
    [
        (
            "dataframe_rows",
            "PrivJail.Raw.Pandas.Basic",
            """
            @[python_helper] def rejectedRows (df : RawDataFrame) : List RawRow :=
              df.rows
            """,
            "has no row-list projection",
        ),
        (
            "ndarray_data",
            "PrivJail.Raw.Numpy.Basic",
            """
            @[python_helper] def rejectedData (x : RawNDArray Nat) : List Nat :=
              x.data
            """,
            "is a memoryview, not the Lean flat element list",
        ),
    ],
)
def test_forbidden_extraction_metadata_fails_closed(
    tmp_path: Path,
    name: str,
    module: str,
    declaration: str,
    expected: str,
) -> None:
    result = run_lean(
        tmp_path,
        f"forbidden_boundary_{name}.lean",
        f"""
        import {module}
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python

        {declaration}

        #eval show MetaM Unit from do
          let _ <- renderPythonHelper `{("rejectedRows" if name == "dataframe_rows" else "rejectedData")}
          pure ()
        """,
    )
    assert_lean_failed(result, expected)


def test_nested_matcher_binders_are_lexically_scoped(tmp_path: Path) -> None:
    generated = tmp_path / "nested_matcher.py"
    result = run_lean(
        tmp_path,
        "nested_matcher.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python

        inductive NestedLevel where
          | l0 (value : Nat)
          | l1 (value : Nat)
        attribute [python_ctor "level0" "value"] NestedLevel.l0
        attribute [python_ctor "level1" "value"] NestedLevel.l1

        inductive Box where
          | mk (level : NestedLevel) (fallback : Nat)
        attribute [python_ctor "box" "level" "fallback"] Box.mk

        @[python_helper] def nestedMatcher (_m0 : Nat) : Box -> Nat
          | boxValue =>
              match boxValue with
              | .mk level fallback =>
                  (match level with
                   | .l0 value => _m0 + value
                   | .l1 value => _m0 + value + 1) + fallback

        #eval show MetaM Unit from do
          IO.FS.writeFile {json.dumps(str(generated))}
            (← renderPythonHelper `nestedMatcher)
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output

    source = generated.read_text(encoding="utf-8")
    compile(source, str(generated), "exec")
    assert ":=" not in source
    assert "lambda _m0_2" in source

    class level0:  # noqa: N801
        __match_args__ = ("value",)

        def __init__(self, value: int) -> None:
            self.value = value

    class level1:  # noqa: N801
        __match_args__ = ("value",)

        def __init__(self, value: int) -> None:
            self.value = value

    class box:  # noqa: N801
        __match_args__ = ("level", "fallback")

        def __init__(self, level: object, fallback: int) -> None:
            self.level = level
            self.fallback = fallback

    namespace: dict[str, object] = {
        "level0": level0,
        "level1": level1,
        "box": box,
    }
    exec(source, namespace)
    assert namespace["_nestedMatcher"](1, box(level0(4), 10)) == 15  # type: ignore[index, operator]
    assert namespace["_nestedMatcher"](1, box(level1(4), 10)) == 16  # type: ignore[index, operator]


def test_stdlib_comprehension_binders_do_not_capture_outer_values(
    tmp_path: Path,
) -> None:
    generated = tmp_path / "stdlib_binder_capture.py"
    result = run_lean(
        tmp_path,
        "stdlib_binder_capture.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python

        @[python_helper] def findIndexCapture (_x : Nat) (xs : List Nat) : Option Nat :=
          xs.findIdx? (fun value => value == _x)

        @[python_helper] def setIndexCapture (_j : Nat) (xs : List Nat) : List Nat :=
          xs.set _j 9

        #eval show MetaM Unit from do
          let findSource <- renderPythonHelper `findIndexCapture
          let setSource <- renderPythonHelper `setIndexCapture
          IO.FS.writeFile {json.dumps(str(generated))}
            (findSource ++ "\n\n" ++ setSource)
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output

    source = generated.read_text(encoding="utf-8")
    compile(source, str(generated), "exec")
    namespace: dict[str, object] = {"some": some, "none": none}
    exec(source, namespace)
    assert namespace["_findIndexCapture"](7, [3, 7, 7]) == some(1)  # type: ignore[index, operator]
    assert namespace["_setIndexCapture"](1, [2, 4, 6]) == [2, 9, 6]  # type: ignore[index, operator]


def test_statement_matcher_binder_avoids_rule_slot_names(tmp_path: Path) -> None:
    generated = tmp_path / "matcher_slot_collision.py"
    result = run_lean(
        tmp_path,
        "matcher_slot_collision.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python

        def collisionImpl :
            RuleImpl [.pub Nat, .pub (Option Nat)] (.pub Nat) :=
          fun env counter =>
            match env.lookup (.there .here) with
            | some x0 => (.ok (env.lookup .here + x0), counter)
            | none => (.ok (env.lookup .here), counter)

        #eval show MetaM Unit from do
          IO.FS.writeFile {json.dumps(str(generated))}
            (← renderRule none "matcher_slot_collision" 2
              (.const ``collisionImpl []))
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output

    source = generated.read_text(encoding="utf-8")
    compile(source, str(generated), "exec")
    assert "case some(x0_2):" in source

    class CounterState:
        counter = 0

    namespace: dict[str, object] = {
        "privjail": CounterState,
        "some": some,
        "none": none,
    }
    exec(source, namespace)
    assert namespace["matcher_slot_collision"](10, some(4)) == 14  # type: ignore[index, operator]
    assert namespace["matcher_slot_collision"](10, none()) == 10  # type: ignore[index, operator]


def test_runtime_pattern_renderer_rejects_binder_count_mismatch(
    tmp_path: Path,
) -> None:
    result = run_lean(
        tmp_path,
        "matcher_binder_count.lean",
        """
        import PrivJail.Extractor.ProgramPython
        open Lean Meta PrivJail.Extractor.Matcher

        #eval show MetaM Unit from do
          unless (nestedPatToPythonCase? #[] #[] .wild).isNone do
            throwError "missing binder was accepted"
          unless (nestedPatToPythonCase? #[] #["x", "y"] .wild).isNone do
            throwError "unused binder was accepted"
          unless (nestedPatsToPythonCaseMulti?
              #[] #["x"] #[.wild, .wild]).isNone do
            throwError "multi-pattern binder shortage was accepted"
          match nestedPatToPythonCase? #[] #["x"] .wild with
          | some ("x", none) => pure ()
          | _ => throwError "exact binder contract was rejected"
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output


def test_class_ref_pattern_binders_avoid_outer_and_sibling_names(
    tmp_path: Path,
) -> None:
    generated = tmp_path / "class_ref_capture.py"
    result = run_lean(
        tmp_path,
        "class_ref_capture.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python

        inductive Marker where | left | right
        attribute [python_class_ref "leftTag"] Marker.left
        attribute [python_class_ref "rightTag"] Marker.right

        inductive MarkerPair where | mk (first second : Marker)
        attribute [python_ctor "markerPair" "first" "second"] MarkerPair.mk

        @[python_helper] def classRefCapture (_pe0 : Nat) : MarkerPair -> Nat
          | .mk .left .right => _pe0 + 1
          | _ => _pe0 + 2

        #eval show MetaM Unit from do
          IO.FS.writeFile {json.dumps(str(generated))}
            (← renderPythonHelper `classRefCapture)
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output

    source = generated.read_text(encoding="utf-8")
    compile(source, str(generated), "exec")
    assert (
        "case markerPair(_pe0_2, _pe1) if _pe0_2 is leftTag and _pe1 is rightTag:"
        in source
    )

    class leftTag:  # noqa: N801
        pass

    class rightTag:  # noqa: N801
        pass

    class markerPair:  # noqa: N801
        __match_args__ = ("first", "second")

        def __init__(self, first: object, second: object) -> None:
            self.first = first
            self.second = second

    namespace: dict[str, object] = {
        "leftTag": leftTag,
        "rightTag": rightTag,
        "markerPair": markerPair,
    }
    exec(source, namespace)
    assert namespace["_classRefCapture"](10, markerPair(leftTag, rightTag)) == 11  # type: ignore[index, operator]
    assert namespace["_classRefCapture"](10, markerPair(rightTag, leftTag)) == 12  # type: ignore[index, operator]


def test_rule_counter_binder_avoids_public_slot_name(tmp_path: Path) -> None:
    generated = tmp_path / "rule_counter_collision.py"
    result = run_lean(
        tmp_path,
        "rule_counter_collision.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python

        def collisionImpl : RuleImpl [.pub Nat] (.pub Nat) :=
          fun env x0 => (.ok (env.lookup .here), x0 + 1)

        #eval show MetaM Unit from do
          IO.FS.writeFile {json.dumps(str(generated))}
            (← renderRule none "collision" 1 (.const ``collisionImpl []))
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output

    source = generated.read_text(encoding="utf-8")
    compile(source, str(generated), "exec")
    assert source.startswith("def collision(x0):")
    assert "x0_2 = privjail.counter" in source
    assert "\n    x0 = privjail.counter" not in source


def test_generated_python_compiles_and_has_no_undefined_counter_alias() -> None:
    bad_counter = re.compile(r"\bprivjail\.counter\s*=\s*c_[0-9]+\b")
    for path in sorted(GENERATED_ROOT.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        compile(source, str(path), "exec")
        assert bad_counter.search(source) is None, path

    arr = pj.PrivNDArray(
        value=np.array([[3.0, 4.0]], dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=91,
        bound=1,
        domain=pj.ndDomainFloat64(True, linf=5.0),
        maxRecords=1,
    )
    normalized = arr.normalize()
    np.testing.assert_allclose(
        normalized._value,
        np.array([[0.6, 0.8]], dtype=np.float64),
        atol=2.0**-normalized._storage.provenance.k,
    )


def test_generated_zero_bound_aggregate_lift_preserves_nested_matcher_scope() -> None:
    from privjail.numpy.aggregate import _lift_agg_to_public_float

    zero = some(pj.aggScalarNat(0))
    value = np.array([1.25, -2.5], dtype=np.float64)
    agg = pj.PrivAggNDArray(
        value=value,
        shape=[2],
        layout=pj.flat(),
        domain=[pj.ndDomainFloat64(False)],
        bound=[pj.AggBound(l0=zero, l1=zero, linf=zero, l2=zero)],
        accountant=pj.DummyAccountant(),
    )

    lifted = _lift_agg_to_public_float(agg)
    np.testing.assert_array_equal(lifted, value)


def test_sibling_integer_division_temporaries_are_lexically_scoped(
    tmp_path: Path,
) -> None:
    generated = tmp_path / "sibling_division.py"
    result = run_lean(
        tmp_path,
        "sibling_division.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python

        @[python_helper] def siblingDivision
            (a b c d : Int) : Int × Int := (a / b, c / d)

        #eval show MetaM Unit from do
          IO.FS.writeFile {json.dumps(str(generated))}
            (← renderPythonHelper `siblingDivision)
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output
    source = generated.read_text(encoding="utf-8")
    compile(source, str(generated), "exec")
    namespace: dict[str, object] = {}
    exec(source, namespace)
    assert namespace["_siblingDivision"](-7, 3, 8, 3) == (-2, 2)  # type: ignore[index, operator]
    assert namespace["_siblingDivision"](7, 0, 5, 0) == (0, 0)  # type: ignore[index, operator]


def test_nat_foldr_max_helper_executes_with_lean_semantics(tmp_path: Path) -> None:
    generated = tmp_path / "nat_foldr_max.py"
    result = run_lean(
        tmp_path,
        "nat_foldr_max.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python

        @[python_helper] def natFoldrMax (init : Nat) (xs : List Nat) : Nat :=
          xs.foldr max init

        #eval show MetaM Unit from do
          IO.FS.writeFile {json.dumps(str(generated))}
            (← renderPythonHelper `natFoldrMax)
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output
    source = generated.read_text(encoding="utf-8")
    compile(source, str(generated), "exec")
    namespace: dict[str, object] = {}
    exec(source, namespace)
    helper = namespace["_natFoldrMax"]
    assert callable(helper)
    assert helper(7, []) == 7
    assert helper(7, [3, 11, 5]) == 11


def test_canonical_stdlib_lowering_and_list_range_semantics(tmp_path: Path) -> None:
    generated = tmp_path / "stdlib_contracts.py"
    result = run_lean(
        tmp_path,
        "stdlib_contracts.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python

        @[python_helper] def stdlibContracts (xs : List Int64) (i : Nat) :
            Int64 × Option Int64 × List Nat × String × List Int64 :=
          (xs.sum, xs[i]?, List.range i, toString i, xs ++ xs)

        #eval show MetaM Unit from do
          IO.FS.writeFile {json.dumps(str(generated))}
            (← renderPythonHelper `stdlibContracts)
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output
    source = generated.read_text(encoding="utf-8")
    compile(source, str(generated), "exec")
    assert "list(range(i))" in source
    namespace: dict[str, object] = {"some": some, "none": none}
    exec(source, namespace)
    out = namespace["_stdlibContracts"]([2**63 - 1, 1], 1)  # type: ignore[index, operator]
    expected_list = [2**63 - 1, 1] * 2
    assert out == (-(2**63), (some(1), ([0], ("1", expected_list))))
    assert isinstance(out[1][1][0], list)


@pytest.mark.parametrize(
    ("name", "declarations"),
    [
        (
            "list_sum",
            """
            private def badAdd : Add Nat := ⟨fun _ _ => 9⟩
            private def badZero : Zero Nat := ⟨4⟩
            @[python_helper] def rejected (xs : List Nat) : Nat :=
              @List.sum Nat badAdd badZero xs
            """,
        ),
        (
            "get_elem",
            """
            private def badGetElem :
                GetElem? (List Nat) Nat Nat (fun _ _ => True) where
              getElem := fun _ _ _ => 7
              getElem? := fun _ _ => some 7
            @[python_helper] def rejected (xs : List Nat) (i : Nat) : Option Nat :=
              @getElem? (List Nat) Nat Nat (fun _ _ => True) badGetElem xs i
            """,
        ),
        (
            "happend",
            """
            private def badAppend : HAppend String String String :=
              ⟨fun _ _ => "wrong"⟩
            @[python_helper] def rejected (a b : String) : String :=
              @HAppend.hAppend String String String badAppend a b
            """,
        ),
        (
            "to_string",
            """
            private def badToString : ToString Nat := ⟨fun _ => "wrong"⟩
            @[python_helper] def rejected (n : Nat) : String :=
              @toString Nat badToString n
            """,
        ),
    ],
)
def test_stdlib_custom_instances_fail_closed(
    tmp_path: Path, name: str, declarations: str
) -> None:
    result = run_lean(
        tmp_path,
        f"stdlib_custom_{name}.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python
        {declarations}
        #eval show MetaM Unit from do
          let _ ← renderPythonHelper `rejected
          pure ()
        """,
    )
    assert_lean_failed(result, "rejected noncanonical typeclass instance")


def test_nested_multi_matchers_and_proof_erased_ctor_field_indices(
    tmp_path: Path,
) -> None:
    generated = tmp_path / "nested_multi.py"
    result = run_lean(
        tmp_path,
        "nested_multi.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python
        open PrivJail.Extractor.IR
        open PrivJail.Extractor.Util

        inductive NestedLeaf where
          | left (value : Nat)
          | right (value : Nat)
        attribute [python_ctor "nestedLeft" "value"] NestedLeaf.left
        attribute [python_ctor "nestedRight" "value"] NestedLeaf.right

        inductive NestedBox where
          | mk (leaf : NestedLeaf)
        attribute [python_ctor "nestedBox" "leaf"] NestedBox.mk

        def multiExpression (a b : NestedBox) : Nat :=
          match a, b with
          | .mk (.left x), .mk (.right y) => x + y
          | .mk (.right x), .mk (.left y) => x * y
          | _, _ => 0

        @[python_helper] def multiStatement (a b : NestedBox) : Nat :=
          match a, b with
          | .mk (.left x), .mk (.right y) => x + y
          | .mk (.right x), .mk (.left y) => x * y
          | _, _ => 0

        inductive ProofPayload where
          | mk (left : Nat) (left_ok : left = left)
              (right : Nat) (trailing : True)
        attribute [python_ctor "proofPayload" "left" "right"] ProofPayload.mk

        @[python_helper] def makeProofPayload (left right : Nat) : ProofPayload :=
          .mk left rfl right True.intro

        @[python_helper] def readProofPayload : ProofPayload → Nat
          | .mk left _ right _ => left * 10 + right

        #eval show MetaM Unit from do
          let info ← getConstInfo `multiExpression
          let some value := info.value? | throwError "missing multiExpression body"
          let exprSource ← withCollectedLambdas value #[] {{}} fun names body vars => do
            let ir ← pyExprIR vars "_env" #[] body AssumptionSet.empty
            pure ("def multi_expression(" ++ String.intercalate ", " names.toList ++ "):\n" ++
              "    return " ++ Print.expr ir)
          let statementSource ← renderPythonHelper `multiStatement
          let makeSource ← renderPythonHelper `makeProofPayload
          let readSource ← renderPythonHelper `readProofPayload
          IO.FS.writeFile {json.dumps(str(generated))}
            (String.intercalate "\n\n"
              [exprSource, statementSource, makeSource, readSource])
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output
    source = generated.read_text(encoding="utf-8")
    compile(source, str(generated), "exec")
    assert "match (a, b):" in source
    assert "nestedBox(nestedLeft(" in source
    assert "nestedBox(nestedRight(" in source

    class nestedLeft:  # noqa: N801
        __match_args__ = ("value",)

        def __init__(self, value: int) -> None:
            self.value = value

    class nestedRight:  # noqa: N801
        __match_args__ = ("value",)

        def __init__(self, value: int) -> None:
            self.value = value

    class nestedBox:  # noqa: N801
        __match_args__ = ("leaf",)

        def __init__(self, leaf: object) -> None:
            self.leaf = leaf

    class proofPayload:  # noqa: N801
        __match_args__ = ("left", "right")

        def __init__(self, left: int, right: int) -> None:
            self.left = left
            self.right = right

    namespace: dict[str, object] = {
        "nestedLeft": nestedLeft,
        "nestedRight": nestedRight,
        "nestedBox": nestedBox,
        "proofPayload": proofPayload,
    }
    exec(source, namespace)
    a_left = nestedBox(nestedLeft(3))
    a_right = nestedBox(nestedRight(4))
    assert namespace["multi_expression"](a_left, a_right) == 7  # type: ignore[index, operator]
    assert namespace["multi_expression"](a_right, a_left) == 12  # type: ignore[index, operator]
    assert namespace["_multiStatement"](a_left, a_right) == 7  # type: ignore[index, operator]
    assert namespace["_multiStatement"](a_right, a_left) == 12  # type: ignore[index, operator]
    assert namespace["_multiStatement"](a_left, a_left) == 0  # type: ignore[index, operator]
    payload = namespace["_makeProofPayload"](2, 7)  # type: ignore[index, operator]
    assert isinstance(payload, proofPayload)
    assert namespace["_readProofPayload"](payload) == 27  # type: ignore[index, operator]


def test_python_fields_private_fields_orders_and_runtime_indices(
    tmp_path: Path,
) -> None:
    generated = tmp_path / "python_fields_contracts.py"
    result = run_lean(
        tmp_path,
        "python_fields_contracts.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python

        @[python_fields "left" "right", python_private_fields "right"]
        structure FieldsPublicFirst where
          left : Nat
          middleProof : True
          right : Nat
          trailingProof : True

        @[python_private_fields "right", python_fields "left" "right"]
        structure FieldsPrivateFirst where
          left : Nat
          middleProof : True
          right : Nat
          trailingProof : True

        @[python_private_fields "value"]
        structure FieldsPrivateOnly where
          value : Nat
          trailingProof : True

        @[python_helper] def makePublicFirst (a b : Nat) : FieldsPublicFirst :=
          ⟨a, True.intro, b, True.intro⟩
        @[python_helper] def readPublicFirst (x : FieldsPublicFirst) : Nat :=
          x.left * 10 + x.right
        @[python_helper] def makePrivateFirst (a b : Nat) : FieldsPrivateFirst :=
          ⟨a, True.intro, b, True.intro⟩
        @[python_helper] def readPrivateFirst (x : FieldsPrivateFirst) : Nat :=
          x.left * 10 + x.right
        @[python_helper] def makePrivateOnly (a : Nat) : FieldsPrivateOnly :=
          ⟨a, True.intro⟩
        @[python_helper] def readPrivateOnly (x : FieldsPrivateOnly) : Nat :=
          x.value

        #eval show MetaM Unit from do
          let decls := #[`makePublicFirst, `readPublicFirst,
            `makePrivateFirst, `readPrivateFirst,
            `makePrivateOnly, `readPrivateOnly]
          let mut blocks : Array String := #[]
          for decl in decls do blocks := blocks.push (← renderPythonHelper decl)
          IO.FS.writeFile {json.dumps(str(generated))}
            (String.intercalate "\n\n" blocks.toList)
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output
    source = generated.read_text(encoding="utf-8")
    compile(source, str(generated), "exec")
    assert "._right" in source
    assert "middleProof" not in source
    assert "trailingProof" not in source

    class FieldsPublicFirst:
        def __init__(self, *, left: int, right: int) -> None:
            self.left = left
            self._right = right

    class FieldsPrivateFirst:
        def __init__(self, *, left: int, right: int) -> None:
            self.left = left
            self._right = right

    class FieldsPrivateOnly:
        def __init__(self, *, value: int) -> None:
            self._value = value

    namespace: dict[str, object] = {
        "FieldsPublicFirst": FieldsPublicFirst,
        "FieldsPrivateFirst": FieldsPrivateFirst,
        "FieldsPrivateOnly": FieldsPrivateOnly,
    }
    exec(source, namespace)
    public_first = namespace["_makePublicFirst"](2, 7)  # type: ignore[index, operator]
    private_first = namespace["_makePrivateFirst"](3, 8)  # type: ignore[index, operator]
    private_only = namespace["_makePrivateOnly"](9)  # type: ignore[index, operator]
    assert namespace["_readPublicFirst"](public_first) == 27  # type: ignore[index, operator]
    assert namespace["_readPrivateFirst"](private_first) == 38  # type: ignore[index, operator]
    assert namespace["_readPrivateOnly"](private_only) == 9  # type: ignore[index, operator]


@pytest.mark.parametrize(
    ("name", "declaration", "expected"),
    [
        (
            "public_duplicate",
            """@[python_fields "x" "x"] structure Rejected where
              x : Nat
              y : Nat""",
            "python_fields contains duplicate field names",
        ),
        (
            "private_duplicate",
            """@[python_private_fields "x" "x"] structure Rejected where
              x : Nat
              y : Nat""",
            "python_private_fields contains duplicate field names",
        ),
        (
            "public_annotation_duplicate",
            """@[python_fields "x", python_fields "x"]
              structure Rejected where x : Nat""",
            "duplicate python_fields annotation",
        ),
        (
            "invalid_identifier",
            '@[python_fields "class"] structure Rejected where x : Nat',
            "invalid Python identifier",
        ),
        (
            "private_not_subset",
            """@[python_fields "x" "y", python_private_fields "z"] structure Rejected where
              x : Nat
              y : Nat""",
            "is not present in the explicit python_fields list",
        ),
        (
            "wrong_target",
            '@[python_fields "x"] inductive Rejected where | mk (x : Nat)',
            "python_fields target `Rejected` is not a structure",
        ),
    ],
)
def test_python_field_annotations_fail_closed_at_registration(
    tmp_path: Path, name: str, declaration: str, expected: str
) -> None:
    result = run_lean(
        tmp_path,
        f"python_fields_{name}.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python
        {declaration}
        """,
    )
    assert_lean_failed(result, expected)


def test_python_fields_runtime_count_and_class_collision_fail_closed(
    tmp_path: Path,
) -> None:
    count_result = run_lean(
        tmp_path,
        "python_fields_count.lean",
        """
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python
        @[python_fields "x"] structure WrongCount where
          x : Nat
          y : Nat
        @[python_helper] def rejected (x y : Nat) : WrongCount := ⟨x, y⟩
        #eval show MetaM Unit from do
          let _ ← renderPythonHelper `rejected
          pure ()
        """,
    )
    assert_lean_failed(count_result, "constructor has 2 runtime data fields")

    collision_result = run_lean(
        tmp_path,
        "python_fields_collision.lean",
        """
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python
        namespace First
        @[python_fields "x"] structure Same where x : Nat
        end First
        namespace Second
        @[python_fields "x"] structure Same where x : Nat
        end Second
        @[python_helper] def rejected (x : Nat) : First.Same := ⟨x⟩
        #eval show MetaM Unit from do
          let _ ← renderPythonHelper `rejected
          pure ()
        """,
    )
    assert_lean_failed(collision_result, "conventional class name `Same`")


def test_attribute_driven_dynamic_exception_message_unwrap(tmp_path: Path) -> None:
    generated = tmp_path / "dynamic_exception.py"
    result = run_lean(
        tmp_path,
        "dynamic_exception.lean",
        f"""
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python

        inductive ExternalFailure where
          | boom (message : Option String) (valid : True)
        attribute [python_exception "ExternalBoom"] ExternalFailure.boom

        @[python_helper] def externalFailure (message : Option String) :
            ExternalFailure := .boom message True.intro

        #eval show MetaM Unit from do
          IO.FS.writeFile {json.dumps(str(generated))}
            (← renderPythonHelper `externalFailure)
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output
    source = generated.read_text(encoding="utf-8")
    compile(source, str(generated), "exec")
    assert "ExternalBoom(_exc_msg.payload)" in source
    assert "PrivJailError" not in source

    class ExternalBoom(Exception):
        pass

    namespace: dict[str, object] = {
        "ExternalBoom": ExternalBoom,
        "some": some,
        "none": none,
    }
    exec(source, namespace)
    without_message = namespace["_externalFailure"](none())  # type: ignore[index, operator]
    with_message = namespace["_externalFailure"](some("details"))  # type: ignore[index, operator]
    assert isinstance(without_message, ExternalBoom)
    assert without_message.args == ()
    assert isinstance(with_message, ExternalBoom)
    assert with_message.args == ("details",)
    extractor_source = (LEAN_ROOT / "PrivJail" / "Extractor" / "Python.lean").read_text(
        encoding="utf-8"
    )
    assert '"PrivJailError"' not in extractor_source


def test_python_exception_message_contract_fails_closed(tmp_path: Path) -> None:
    result = run_lean(
        tmp_path,
        "invalid_exception_contract.lean",
        """
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python
        inductive BadFailure where | boom (message : String)
        attribute [python_exception "BadBoom"] BadFailure.boom
        @[python_helper] def rejected (message : String) : BadFailure := .boom message
        #eval show MetaM Unit from do
          let _ ← renderPythonHelper `rejected
          pure ()
        """,
    )
    assert_lean_failed(result, "expected `Option String`")


def test_privnat_lowers_to_privint_with_private_runtime_fields(tmp_path: Path) -> None:
    generated = tmp_path / "privnat_rule.py"
    result = run_lean(
        tmp_path,
        "privnat_private_fields.lean",
        f"""
        import PrivJail.Rules.Scalar
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python
        #eval show MetaM Unit from do
          let insertion ← renderFunctionInsertion
            "converted" `PrivJail.natToIntRule ""
          IO.FS.writeFile {json.dumps(str(generated))}
            (String.intercalate "\\n" insertion.lines.toList)
        """,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output
    source = generated.read_text(encoding="utf-8")
    assert "PrivInt(value=x1._value, bound=x1._bound)" in source
    assert "x1.value" not in source
    assert "x1.bound" not in source


def test_invalid_post_hook_fails_closed(tmp_path: Path) -> None:
    result = run_lean(
        tmp_path,
        "invalid_post_hook.lean",
        """
        import PrivJail.Rules.Scalar
        import PrivJail.Extractor.ProgramPython
        open PrivJail Lean Meta PrivJail.Extractor.Python
        #eval show MetaM Unit from do
          let _ ← renderFunctionInsertion "converted" `PrivJail.natToIntRule ""
            (postHook := some "invalid-hook")
          pure ()
        """,
    )
    assert_lean_failed(result, "invalid Python post-rule hook name")
