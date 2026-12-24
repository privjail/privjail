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
import subprocess
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from test.primitive_audit import (
    Boundary,
    EnvironmentInventory,
    ErasedProofParameter,
    MisplacedExtractionDirective,
    NonBoundaryDefinition,
    PrimitiveCoverage,
    analyze_template,
    check_contracts,
    check_fixture_coverage,
    check_primitive_test_registry,
    load_contracts,
    load_inventory,
    load_primitive_test_registry,
    successful_parity_declarations,
)
from test.primitive_parity import (
    check_fixture_document,
    load_fixture_document,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_ROOT = REPO_ROOT / "privjail-lean"
CONTRACTS_PATH = REPO_ROOT / "test" / "primitive_contracts.toml"


@dataclass(frozen=True)
class AuditOutputs:
    inventory: Path
    fixtures: Path
    registry: Path


def _run(
    command: list[str], *, cwd: Path, env: Mapping[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command, cwd=cwd, env=env, text=True, capture_output=True, check=False
    )


def _assert_success(result: subprocess.CompletedProcess[str]) -> None:
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output


@pytest.fixture(scope="module")
def audit_outputs(tmp_path_factory: pytest.TempPathFactory) -> AuditOutputs:
    output_dir = tmp_path_factory.mktemp("primitive-audit")
    inventory = output_dir / "inventory.json"
    fixtures = output_dir / "fixtures.json"
    registry = output_dir / "registry.json"

    build = _run(
        [
            "lake",
            "build",
            "PrivJail",
            "PrivJail.Extractor.PrimitiveAudit",
            "PrivJail.Extractor.PrimitiveParityFixtures",
            "PrivJail.Extractor.PrimitiveTests.Profiles.All",
        ],
        cwd=LEAN_ROOT,
    )
    _assert_success(build)

    inventory_driver = output_dir / "emit_inventory.lean"
    inventory_driver.write_text(
        "\n".join(
            [
                "import PrivJail",
                "import PrivJail.Extractor.PrimitiveAudit",
                "",
                f"#write_python_primitive_inventory {json.dumps(str(inventory))}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    _assert_success(_run(["lake", "env", "lean", str(inventory_driver)], cwd=LEAN_ROOT))

    fixture_driver = output_dir / "emit_fixtures.lean"
    fixture_driver.write_text(
        "\n".join(
            [
                "import PrivJail.Extractor.PrimitiveParityFixtures",
                "",
                f"#write_python_primitive_parity_fixtures {json.dumps(str(fixtures))}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    _assert_success(_run(["lake", "env", "lean", str(fixture_driver)], cwd=LEAN_ROOT))
    registry_driver = output_dir / "emit_registry.lean"
    registry_driver.write_text(
        "\n".join(
            [
                "import PrivJail",
                "import PrivJail.Extractor.PrimitiveTests.Profiles.All",
                "import PrivJail.Extractor.PrimitiveTests.Registry",
                f"#write_python_primitive_test_registry {json.dumps(str(registry))}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    _assert_success(_run(["lake", "env", "lean", str(registry_driver)], cwd=LEAN_ROOT))
    return AuditOutputs(inventory, fixtures, registry)


def test_environment_inventory_is_fully_classified(audit_outputs: AuditOutputs) -> None:
    boundaries = load_inventory(audit_outputs.inventory)
    contracts, project_symbols = load_contracts(CONTRACTS_PATH)
    errors, warnings = check_contracts(
        boundaries, contracts, project_symbols, REPO_ROOT
    )

    assert errors == []
    assert warnings == []
    assert len(boundaries) == len(contracts)
    assert boundaries.non_boundary_definitions == ()
    assert boundaries.misplaced_extraction_directives == ()
    assert not any(
        boundary.declaration_module.startswith("PrivJail.Rules")
        for boundary in boundaries
    )
    assert {contract["contract"] for contract in contracts.values()} == {
        "exact_raw_api",
        "preconditioned",
        "numerical_refinement",
        "representation_bridge",
        "intentional_fused_boundary",
    }


def test_fixture_registry_matches_manifest_and_observed_fixture_cases(
    audit_outputs: AuditOutputs,
) -> None:
    contracts, _ = load_contracts(CONTRACTS_PATH)
    registry = load_primitive_test_registry(audit_outputs.registry)
    fixtures = load_fixture_document(audit_outputs.fixtures)
    assert check_primitive_test_registry(registry, contracts, fixtures) == []
    assert check_fixture_coverage(contracts, fixtures) == []


def test_numpy_and_pandas_boundary_backends_are_exactly_pinned() -> None:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = project["project"]["dependencies"]

    assert len([item for item in dependencies if item.startswith("numpy==")]) == 1
    assert len([item for item in dependencies if item.startswith("pandas==")]) == 1


def test_inventory_reports_direct_and_posthoc_annotation_owners(
    audit_outputs: AuditOutputs,
) -> None:
    boundaries = {
        boundary.declaration: boundary
        for boundary in load_inventory(audit_outputs.inventory)
    }
    direct = boundaries["PrivJail.RawNDArray.sumRowsInt64"]
    assert direct.annotation_owner == "PrivJail.Raw.Numpy.Primitive"
    assert direct.attachment == "direct"

    posthoc = boundaries["PrivJail.RawNDArray.shape"]
    assert posthoc.annotation_owner == "PrivJail.Raw.Numpy.Primitive"
    assert posthoc.attachment == "posthoc"

    core_posthoc = boundaries["List.take"]
    assert core_posthoc.annotation_owner == "PrivJail.Extractor.Python.Numeric"
    assert core_posthoc.attachment == "posthoc"


def test_unclassified_environment_boundary_is_rejected() -> None:
    unclassified = Boundary(
        declaration="PrivJail.AuditFixture.unclassified",
        declaration_module="PrivJail.AuditFixture",
        declaration_line=1,
        kind="python_prim_inline",
        operation="len({0})",
        eval_context=None,
    )

    errors, _ = check_contracts([unclassified], {}, {}, REPO_ROOT)

    assert "missing contract: PrivJail.AuditFixture.unclassified" in errors


@pytest.mark.parametrize(
    "declaration_module",
    [
        "PrivJail.Rules.NDArray.Impls.ValueOps",
        "PrivJail.Raw.Numpy.Derived",
        "PrivJail.Raw.Pandas.Model",
        "PrivJail.Raw.Pandas.Proofs.Primitive",
    ],
)
def test_posthoc_registration_cannot_promote_nonboundary_layers(
    declaration_module: str,
) -> None:
    declaration = f"{declaration_module}.worker"
    boundary = Boundary(
        declaration=declaration,
        declaration_module=declaration_module,
        declaration_line=10,
        annotation_owner="PrivJail.Extractor.Python.Runtime",
        attachment="posthoc",
        kind="python_prim_inline",
        operation="np.asarray({0})",
        eval_context=None,
    )
    inventory = EnvironmentInventory(
        boundaries=(boundary,), declarations=frozenset({declaration})
    )
    contracts = {
        declaration: {
            "declaration": declaration,
            "declaration_module": declaration_module,
            "annotation_owner": "PrivJail.Extractor.Python.Runtime",
            "attachment": "posthoc",
            "annotation_location": "PrivJail/Extractor/Python/Runtime.lean:1",
            "backend": "interop",
            "contract": "exact_raw_api",
            "exactness": "fixture",
            "kind": "python_prim_inline",
            "operation": "np.asarray({0})",
            "eval_context": None,
            "reviewed_risks": [],
            "project_names": [],
            "owner_backends": ["interop"],
            "owner_contracts": ["exact_raw_api"],
        }
    }

    errors, _ = check_contracts(inventory, contracts, {}, REPO_ROOT)

    assert any(
        "posthoc primitive registration cannot promote" in error for error in errors
    )


@pytest.mark.parametrize(
    ("declaration", "type_"),
    [
        ("PrivJail.RawDataFrame.IndexValid", "PrivJail.RawDataFrame -> Prop"),
        ("PrivJail.RawDataFrame.referenceWorker", "Nat -> Nat"),
        ("PrivJail.RawDataFrame.recursiveWorker", "Nat -> Nat"),
        ("PrivJail.RawDataFrame.referenceTheorem", "True"),
    ],
)
def test_source_definition_in_primitive_module_is_rejected(
    declaration: str, type_: str
) -> None:
    inventory = EnvironmentInventory(
        boundaries=(),
        declarations=frozenset({declaration}),
        non_boundary_definitions=(
            NonBoundaryDefinition(
                declaration=declaration,
                declaration_module="PrivJail.Raw.Pandas.Primitive",
                declaration_line=42,
                type=type_,
            ),
        ),
    )

    errors, _ = check_contracts(inventory, {}, {}, REPO_ROOT)

    assert any(
        f"{declaration}: non-boundary source definition remains" in error
        and "Primitive modules must contain boundary definitions only" in error
        and "Model/Derived/Proofs" in error
        for error in errors
    )


def test_recursive_source_definition_is_emitted_by_lean_inventory(
    tmp_path: Path,
) -> None:
    _assert_success(
        _run(["lake", "build", "PrivJail.Extractor.PrimitiveAudit"], cwd=LEAN_ROOT)
    )
    fixture_root = tmp_path / "lean"
    fixture_package = fixture_root / "PrivJail"
    fixture_package.mkdir(parents=True)
    built_package = LEAN_ROOT / ".lake" / "build" / "lib" / "lean" / "PrivJail"
    for entry in built_package.iterdir():
        if entry.name == "Raw" and entry.is_dir():
            continue
        (fixture_package / entry.name).symlink_to(
            entry, target_is_directory=entry.is_dir()
        )

    raw_dir = fixture_package / "Raw"
    raw_dir.mkdir()
    for entry in (built_package / "Raw").iterdir():
        if entry.name == "Pandas" and entry.is_dir():
            continue
        (raw_dir / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())

    module_dir = raw_dir / "Pandas"
    module_dir.mkdir(parents=True)
    module_source = module_dir / "Primitive.lean"
    module_object = module_dir / "Primitive.olean"
    module_source.write_text(
        """namespace PrivJail.RawDataFrame

def recursiveWorker : Nat → Nat
  | 0 => 0
  | n + 1 => recursiveWorker n

end PrivJail.RawDataFrame
""",
        encoding="utf-8",
    )

    lean_executable = _run(["lake", "env", "which", "lean"], cwd=LEAN_ROOT)
    _assert_success(lean_executable)
    lean_path = _run(["lake", "env", "printenv", "LEAN_PATH"], cwd=LEAN_ROOT)
    _assert_success(lean_path)
    environment = os.environ.copy()
    environment["LEAN_PATH"] = os.pathsep.join(
        (str(fixture_root), lean_path.stdout.strip())
    )

    _assert_success(
        _run(
            [
                lean_executable.stdout.strip(),
                "-R",
                str(fixture_root),
                "-o",
                str(module_object),
                str(module_source),
            ],
            cwd=LEAN_ROOT,
            env=environment,
        )
    )

    inventory_path = tmp_path / "recursive-inventory.json"
    driver = fixture_root / "emit_inventory.lean"
    driver.write_text(
        "\n".join(
            [
                "import PrivJail.Raw.Pandas.Primitive",
                "import PrivJail.Extractor.PrimitiveAudit",
                "",
                f"#write_python_primitive_inventory {json.dumps(str(inventory_path))}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    _assert_success(
        _run(
            [
                lean_executable.stdout.strip(),
                "-R",
                str(fixture_root),
                str(driver),
            ],
            cwd=LEAN_ROOT,
            env=environment,
        )
    )

    inventory = load_inventory(inventory_path)
    assert [
        definition.declaration for definition in inventory.non_boundary_definitions
    ] == ["PrivJail.RawDataFrame.recursiveWorker"]


def test_inventory_loader_reads_general_nonboundary_definitions(tmp_path: Path) -> None:
    path = tmp_path / "inventory.json"
    path.write_text(
        json.dumps(
            {
                "schemaVersion": 8,
                "boundaries": [],
                "declarations": ["PrivJail.RawNDArray.referenceWorker"],
                "nonBoundaryDefinitions": [
                    {
                        "declaration": "PrivJail.RawNDArray.referenceWorker",
                        "declarationModule": "PrivJail.Raw.Numpy.Primitive",
                        "declarationLine": 12,
                        "type": "Nat -> Nat",
                    }
                ],
                "misplacedExtractionDirectives": [],
            }
        ),
        encoding="utf-8",
    )

    inventory = load_inventory(path)

    assert inventory.non_boundary_definitions == (
        NonBoundaryDefinition(
            declaration="PrivJail.RawNDArray.referenceWorker",
            declaration_module="PrivJail.Raw.Numpy.Primitive",
            declaration_line=12,
            type="Nat -> Nat",
        ),
    )


def test_inventory_loader_reads_misplaced_extraction_directives(
    tmp_path: Path,
) -> None:
    path = tmp_path / "inventory.json"
    path.write_text(
        json.dumps(
            {
                "schemaVersion": 8,
                "boundaries": [],
                "declarations": ["PrivJail.RawNDArray.auditModel"],
                "nonBoundaryDefinitions": [],
                "misplacedExtractionDirectives": [
                    {
                        "declaration": "PrivJail.RawNDArray.auditModel",
                        "declarationModule": "PrivJail.Raw.Numpy.Model",
                        "declarationLine": 12,
                        "directive": "python_unfold",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    inventory = load_inventory(path)

    assert inventory.misplaced_extraction_directives == (
        MisplacedExtractionDirective(
            declaration="PrivJail.RawNDArray.auditModel",
            declaration_module="PrivJail.Raw.Numpy.Model",
            declaration_line=12,
            directive="python_unfold",
        ),
    )

    errors, _ = check_contracts(inventory, {}, {}, REPO_ROOT)
    assert any(
        "python_unfold is attached in extraction-independent raw module "
        "PrivJail.Raw.Numpy.Model:12" in error
        for error in errors
    )


def test_inventory_loader_rejects_obsolete_predicate_only_schema(
    tmp_path: Path,
) -> None:
    path = tmp_path / "inventory-v4.json"
    path.write_text(
        json.dumps(
            {
                "schemaVersion": 4,
                "boundaries": [],
                "declarations": [],
                "nonBoundaryPredicateDefinitions": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unsupported Lean inventory schema 4"):
        load_inventory(path)


def test_unresolved_project_name_is_rejected() -> None:
    boundary = Boundary(
        declaration="PrivJail.AuditFixture.unresolved",
        declaration_module="PrivJail.AuditFixture",
        declaration_line=1,
        kind="python_prim",
        operation="missing_runtime_name",
        eval_context=None,
    )
    contract = {
        "declaration": boundary.declaration,
        "declaration_module": boundary.declaration_module,
        "annotation_owner": boundary.declaration_module,
        "attachment": "direct",
        "kind": boundary.kind,
        "operation": boundary.operation,
        "contract": "representation_bridge",
        "backend": "project_runtime",
        "representation": "The Lean fixture value would use this named project runtime constructor.",
        "project_names": ["missing_runtime_name"],
    }
    symbols = {
        "missing_runtime_name": {
            "name": "missing_runtime_name",
            "status": "unresolved",
            "reviewed": True,
            "rationale": "A review cannot make an absent runtime symbol executable.",
        }
    }

    errors, _ = check_contracts(
        [boundary], {boundary.declaration: contract}, symbols, REPO_ROOT
    )

    assert "project-local name 'missing_runtime_name' is unresolved" in errors


@pytest.mark.parametrize(
    ("operation", "eval_context"),
    [
        ("interval({0}, {1})", None),
        ("np.asarray({0})", "interval(0, 1)"),
    ],
)
def test_resolved_project_name_is_rejected_in_raw_primitive_owner(
    operation: str, eval_context: str | None
) -> None:
    boundary = Boundary(
        declaration="PrivJail.RawDataFrame.AuditFixture.projectName",
        declaration_module="PrivJail.Raw.Pandas.Primitive",
        declaration_line=1,
        kind="python_prim_inline",
        operation=operation,
        eval_context=eval_context,
    )
    contract = {
        "declaration": boundary.declaration,
        "declaration_module": boundary.declaration_module,
        "annotation_owner": boundary.declaration_module,
        "attachment": "direct",
        "kind": boundary.kind,
        "operation": boundary.operation,
        "eval_context": boundary.eval_context,
        "contract": "exact_raw_api",
        "backend": "numpy",
        "exactness": (
            f"{boundary.declaration} is a synthetic ownership fixture with a pinned operation."
        ),
        "project_names": ["interval"],
    }
    symbols = {
        "interval": {
            "name": "interval",
            "status": "resolved",
            "source": "src/privjail/pandas/domain.py",
            "symbol": "interval",
        }
    }

    errors, _ = check_contracts(
        [boundary], {boundary.declaration: contract}, symbols, REPO_ROOT
    )

    assert any(
        "raw primitive templates and eval contexts cannot reference project-local names "
        "['interval']" in error
        for error in errors
    )
    assert not any(
        "has no resolution record" in error or "is unresolved" in error
        for error in errors
    )


def test_representation_bridge_is_allowed_in_matching_raw_owner() -> None:
    boundary = Boundary(
        declaration="PrivJail.RawNDArray.AuditFixture.representation",
        declaration_module="PrivJail.Raw.Numpy.Primitive",
        declaration_line=1,
        kind="python_prim_inline",
        operation="{0}",
        eval_context=None,
    )
    contract = {
        "declaration": boundary.declaration,
        "declaration_module": boundary.declaration_module,
        "annotation_owner": boundary.declaration_module,
        "attachment": "direct",
        "kind": boundary.kind,
        "operation": boundary.operation,
        "contract": "representation_bridge",
        "backend": "representation",
        "representation": (
            f"{boundary.declaration} is a synthetic representation ownership fixture."
        ),
        "owner_backends": ["representation"],
        "owner_contracts": ["representation_bridge"],
    }

    errors, _ = check_contracts(
        [boundary], {boundary.declaration: contract}, {}, REPO_ROOT
    )

    assert errors == []


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        ("list({0})", "calls bare Python functions ['list']"),
        ("audit_helper({0})", "calls bare Python functions ['audit_helper']"),
        (
            "np.asarray({0}, dtype=object)",
            "references Python builtins ['object']",
        ),
        (
            "np.asarray({0}, dtype=bool)",
            "references Python builtins ['bool']",
        ),
        ("math.prod({0})", "uses Python math APIs ['math.prod']"),
        ("np.full({0}, math.inf)", "uses Python math APIs ['math.inf']"),
        ("({0} if {1} else {2})", "contains a Python ternary"),
    ],
)
def test_raw_primitive_owner_rejects_generic_python_control_and_stdlib(
    operation: str, message: str
) -> None:
    boundary = Boundary(
        declaration="PrivJail.RawNDArray.AuditFixture.genericPython",
        declaration_module="PrivJail.Raw.Numpy.Primitive",
        declaration_line=1,
        kind="python_prim_inline",
        operation=operation,
        eval_context=None,
    )
    contract = {
        "declaration": boundary.declaration,
        "declaration_module": boundary.declaration_module,
        "annotation_owner": boundary.declaration_module,
        "attachment": "direct",
        "kind": boundary.kind,
        "operation": boundary.operation,
        "contract": "exact_raw_api",
        "backend": "numpy",
        "exactness": f"{boundary.declaration} is a synthetic raw-owner policy fixture.",
        "owner_backends": ["numpy"],
        "owner_contracts": ["exact_raw_api"],
    }

    errors, _ = check_contracts(
        [boundary], {boundary.declaration: contract}, {}, REPO_ROOT
    )

    assert any(message in error for error in errors)


def test_raw_primitive_owner_builtin_check_respects_lambda_scope() -> None:
    boundary = Boundary(
        declaration="PrivJail.RawNDArray.AuditFixture.shadowedBuiltin",
        declaration_module="PrivJail.Raw.Numpy.Primitive",
        declaration_line=1,
        kind="python_prim_inline",
        operation="(lambda object: np.asarray(object, dtype='object'))({0})",
        eval_context=None,
    )
    contract = {
        "declaration": boundary.declaration,
        "declaration_module": boundary.declaration_module,
        "annotation_owner": boundary.declaration_module,
        "attachment": "direct",
        "kind": boundary.kind,
        "operation": boundary.operation,
        "contract": "exact_raw_api",
        "backend": "numpy",
        "exactness": f"{boundary.declaration} is a synthetic lambda-scope fixture.",
        "reviewed_risks": ["lambda"],
        "rationale": "The fixture checks lexical shadowing without invoking a builtin.",
        "owner_backends": ["numpy"],
        "owner_contracts": ["exact_raw_api"],
    }

    errors, _ = check_contracts(
        [boundary], {boundary.declaration: contract}, {}, REPO_ROOT
    )

    assert not any("references Python builtins" in error for error in errors)


def test_raw_pandas_scalar_bridge_requires_exact_builtin_review() -> None:
    boundary = Boundary(
        declaration="PrivJail.RawSeries.AuditFixture.sumInt64",
        declaration_module="PrivJail.Raw.Pandas.Primitive",
        declaration_line=1,
        kind="python_prim_inline",
        operation="int({0}.sum())",
        eval_context=None,
    )
    guard = "PrivJail.RawSeries.AuditFixture.sumFitsInt64"
    contract = {
        "declaration": boundary.declaration,
        "declaration_module": boundary.declaration_module,
        "annotation_owner": boundary.declaration_module,
        "attachment": "direct",
        "kind": boundary.kind,
        "operation": boundary.operation,
        "contract": "preconditioned",
        "backend": "pandas",
        "preconditions": "The synthetic pandas sum fits signed int64.",
        "precondition_evidence": [f"guard:{guard}"],
        "reviewed_raw_python_semantics": ["builtin:int"],
        "rationale": "int materializes the admitted pandas reduction scalar.",
        "owner_backends": ["pandas"],
        "owner_contracts": ["preconditioned"],
    }
    inventory = EnvironmentInventory(
        (boundary,), frozenset({boundary.declaration, guard})
    )

    errors, _ = check_contracts(
        inventory, {boundary.declaration: contract}, {}, REPO_ROOT
    )

    assert errors == []

    contract["reviewed_raw_python_semantics"] = []
    errors, _ = check_contracts(
        inventory, {boundary.declaration: contract}, {}, REPO_ROOT
    )
    assert any("references Python builtins ['int']" in error for error in errors)


def test_template_risk_counts_infix_operations() -> None:
    boundary = Boundary(
        declaration="PrivJail.RawSeries.AuditFixture.addAndMaterialize",
        declaration_module="PrivJail.Raw.Pandas.Primitive",
        declaration_line=1,
        kind="python_prim_inline",
        operation="(np.asarray({0}) + np.asarray({1})).tolist()",
        eval_context=None,
    )

    assert analyze_template(boundary).kinds == frozenset({"multi_operation"})


def test_dataframe_row_count_uses_the_pandas_shape_protocol() -> None:
    boundary = Boundary(
        declaration="PrivJail.RawDataFrame.nrows",
        declaration_module="PrivJail.Raw.Pandas.Primitive",
        declaration_line=1,
        kind="python_prim_inline",
        operation="{0}.shape[0]",
        eval_context=None,
    )
    contract = {
        "declaration": boundary.declaration,
        "declaration_module": boundary.declaration_module,
        "annotation_owner": boundary.declaration_module,
        "attachment": "direct",
        "kind": boundary.kind,
        "operation": boundary.operation,
        "contract": "exact_raw_api",
        "backend": "pandas",
        "exactness": (
            "PrivJail.RawDataFrame.nrows uses the DataFrame shape protocol to return its "
            "row count independently of columns and dtype."
        ),
        "owner_backends": ["numpy", "pandas"],
        "owner_contracts": ["exact_raw_api"],
    }

    errors, warnings = check_contracts(
        [boundary], {boundary.declaration: contract}, {}, REPO_ROOT
    )

    assert errors == []
    assert warnings == []


def test_annotation_owner_requires_boundary_module_shape() -> None:
    boundary = Boundary(
        declaration="PrivJail.Rules.AuditFixture.invalidOwner",
        declaration_module="PrivJail.Rules.NDArray",
        declaration_line=1,
        kind="python_prim_inline",
        operation="np.asarray({0})",
        eval_context=None,
    )
    contract = {
        "declaration": boundary.declaration,
        "declaration_module": boundary.declaration_module,
        "annotation_owner": boundary.declaration_module,
        "attachment": "direct",
        "kind": boundary.kind,
        "operation": boundary.operation,
        "contract": "preconditioned",
        "backend": "numpy",
        "preconditions": "A synthetic shape guard is required before conversion.",
        "precondition_evidence": ["guard:PrivJail.Rules.AuditFixture.guard"],
        "owner_backends": ["numpy"],
        "owner_contracts": ["preconditioned"],
    }
    inventory = EnvironmentInventory(
        (boundary,),
        frozenset({boundary.declaration, "PrivJail.Rules.AuditFixture.guard"}),
    )

    errors, _ = check_contracts(
        inventory, {boundary.declaration: contract}, {}, REPO_ROOT
    )

    assert any("must be PrivJail.Raw.Numpy.Primitive" in error for error in errors)


def test_manifest_owner_policy_restricts_backend_and_contract() -> None:
    boundary = Boundary(
        declaration="PrivJail.AuditFixture.invalidPolicy",
        declaration_module="PrivJail.Raw.Pandas.Primitive",
        declaration_line=1,
        kind="python_prim_inline",
        operation="np.asarray({0}, dtype='int64')",
        eval_context=None,
    )
    contract = {
        "declaration": boundary.declaration,
        "declaration_module": boundary.declaration_module,
        "annotation_owner": boundary.declaration_module,
        "attachment": "direct",
        "kind": boundary.kind,
        "operation": boundary.operation,
        "contract": "exact_raw_api",
        "backend": "numpy",
        "exactness": "A synthetic operation with a deliberately invalid owner policy.",
        "owner_backends": ["representation"],
        "owner_contracts": ["representation_bridge"],
    }

    errors, _ = check_contracts(
        [boundary], {boundary.declaration: contract}, {}, REPO_ROOT
    )

    assert any("backend 'numpy' is not allowed" in error for error in errors)
    assert any("contract 'exact_raw_api' is not allowed" in error for error in errors)


def test_unknown_owner_requires_explicit_architecture_update() -> None:
    boundary = Boundary(
        declaration="PrivJail.AuditFixture.futureRepresentation",
        declaration_module="PrivJail.Extractor.Python.FutureRepresentation",
        declaration_line=1,
        kind="python_prim_inline",
        operation="{0}",
        eval_context=None,
    )
    contract = {
        "declaration": boundary.declaration,
        "declaration_module": boundary.declaration_module,
        "annotation_owner": boundary.declaration_module,
        "attachment": "direct",
        "kind": boundary.kind,
        "operation": boundary.operation,
        "contract": "representation_bridge",
        "backend": "representation",
        "representation": "The runtime value is the direct representation of the Lean value.",
        "owner_backends": ["representation"],
        "owner_contracts": ["representation_bridge"],
    }

    errors, warnings = check_contracts(
        [boundary], {boundary.declaration: contract}, {}, REPO_ROOT
    )

    assert any("must be PrivJail.Raw.Numpy.Primitive" in error for error in errors)
    assert warnings == []


@pytest.mark.parametrize(
    ("owner", "target"),
    [
        ("PrivJail.Extractor.Python.Numeric", "PrivJail.PrivTerm.Common"),
        ("PrivJail.Extractor.Python.Runtime", "PrivJail.Numeric"),
        ("PrivJail.Raw.Numpy.Primitive", "PrivJail.Raw.Pandas.Basic"),
        ("PrivJail.Raw.Pandas.Primitive", "PrivJail.Raw.Numpy.Basic"),
    ],
)
def test_annotation_owner_cannot_cross_reviewed_target_boundary(
    owner: str, target: str
) -> None:
    boundary = Boundary(
        declaration="PrivJail.AuditFixture.crossOwnerTarget",
        declaration_module=target,
        declaration_line=1,
        annotation_owner=owner,
        attachment="posthoc",
        kind="python_prim_inline",
        operation="{0}",
        eval_context=None,
    )
    contract = {
        "declaration": boundary.declaration,
        "declaration_module": target,
        "annotation_owner": owner,
        "attachment": "posthoc",
        "annotation_location": "PrivJail/Extractor/Python/AuditFixture.lean:1",
        "kind": boundary.kind,
        "operation": boundary.operation,
        "contract": "representation_bridge",
        "backend": "representation",
        "representation": "Synthetic cross-owner target fixture.",
        "owner_backends": ["representation"],
        "owner_contracts": ["representation_bridge"],
    }

    errors, _ = check_contracts(
        [boundary], {boundary.declaration: contract}, {}, REPO_ROOT
    )

    assert any("cannot annotate declarations from" in error for error in errors)


def test_exact_profile_still_pins_each_operation(tmp_path: Path) -> None:
    manifest = tmp_path / "contracts.toml"
    manifest.write_text(
        """
manifest_version = 3

[profile.list_product]
contract = "exact_raw_api"
coverage = "profile"
exactness = "math.prod exactly computes the nonnegative integer list product."
members = ["List.auditProduct"]

[[group]]
declaration_module = "PrivJail.Raw.Numpy.Primitive"
backend = "numpy"
annotation_owner = "PrivJail.Raw.Numpy.Primitive"
attachment = "direct"

[[group.boundary]]
declaration = "List.auditProduct"
kind = "python_prim_inline"
operation = "np.prod({0})"
profile = "list_product"
""".strip(),
        encoding="utf-8",
    )
    contracts, project_symbols = load_contracts(manifest)
    boundary = Boundary(
        declaration="List.auditProduct",
        declaration_module="PrivJail.Raw.Numpy.Primitive",
        declaration_line=1,
        kind="python_prim_inline",
        operation="np.sum({0})",
        eval_context=None,
    )

    errors, _ = check_contracts([boundary], contracts, project_symbols, REPO_ROOT)

    assert any("manifest operation" in error for error in errors)


def _preconditioned_contract(boundary: Boundary) -> dict[str, object]:
    return {
        "declaration": boundary.declaration,
        "declaration_module": boundary.declaration_module,
        "annotation_owner": boundary.declaration_module,
        "attachment": "direct",
        "kind": boundary.kind,
        "operation": boundary.operation,
        "eval_context": boundary.eval_context,
        "contract": "preconditioned",
        "backend": "numpy",
        "preconditions": (
            f"{boundary.declaration}: the int64 array and scalar divisor satisfy the named "
            "signed-int64 admission evidence before numpy floor division executes."
        ),
        "owner_backends": ["numpy"],
        "owner_contracts": ["preconditioned"],
    }


def test_preconditioned_contract_without_evidence_is_rejected() -> None:
    boundary = Boundary(
        declaration="PrivJail.RawNDArray.AuditFixture.preconditioned",
        declaration_module="PrivJail.Raw.Numpy.Primitive",
        declaration_line=1,
        kind="python_prim_inline",
        operation="np.floor_divide({0}, {1})",
        eval_context=None,
    )
    contract = _preconditioned_contract(boundary)

    errors, _ = check_contracts(
        [boundary], {boundary.declaration: contract}, {}, REPO_ROOT
    )

    assert any(
        "precondition evidence must be a non-empty sorted unique precondition_evidence list"
        in error
        for error in errors
    )


def test_erased_precondition_evidence_is_checked_against_typed_binders() -> None:
    boundary = Boundary(
        declaration="PrivJail.RawNDArray.AuditFixture.erased",
        declaration_module="PrivJail.Raw.Numpy.Primitive",
        declaration_line=1,
        kind="python_prim_inline",
        operation="np.floor_divide({0}, {1})",
        eval_context=None,
        erased_proof_parameters=(
            ErasedProofParameter("hdivisor", "Int64.MIN.toInt ≤ divisor"),
        ),
    )
    contract = _preconditioned_contract(boundary) | {
        "precondition_evidence": ["erased:hmissing"]
    }

    errors, _ = check_contracts(
        [boundary], {boundary.declaration: contract}, {}, REPO_ROOT
    )

    assert any("absent erased proof parameter 'hmissing'" in error for error in errors)
    assert any("hdivisor: Int64.MIN.toInt ≤ divisor" in error for error in errors)

    contract["precondition_evidence"] = ["erased:hdivisor"]
    errors, _ = check_contracts(
        [boundary], {boundary.declaration: contract}, {}, REPO_ROOT
    )
    assert not any("precondition evidence" in error for error in errors)


def test_guard_precondition_evidence_must_exist_in_lean_environment() -> None:
    boundary = Boundary(
        declaration="PrivJail.RawNDArray.AuditFixture.guarded",
        declaration_module="PrivJail.Raw.Numpy.Primitive",
        declaration_line=1,
        kind="python_prim_inline",
        operation="np.floor_divide({0}, {1})",
        eval_context=None,
    )
    guard = "PrivJail.auditSignedInt64Guard"
    contract = _preconditioned_contract(boundary) | {
        "precondition_evidence": [f"guard:{guard}"]
    }
    without_guard = EnvironmentInventory((boundary,), frozenset({boundary.declaration}))

    errors, _ = check_contracts(
        without_guard, {boundary.declaration: contract}, {}, REPO_ROOT
    )
    assert any(f"evidence guard '{guard}' is absent" in error for error in errors)

    with_guard = EnvironmentInventory(
        (boundary,), frozenset({boundary.declaration, guard})
    )
    errors, _ = check_contracts(
        with_guard, {boundary.declaration: contract}, {}, REPO_ROOT
    )
    assert not any("evidence guard" in error for error in errors)


def test_posthoc_annotation_ownership_is_explicit() -> None:
    contracts, _ = load_contracts(CONTRACTS_PATH)
    posthoc = {
        declaration: contract
        for declaration, contract in contracts.items()
        if contract["attachment"] == "posthoc"
    }

    assert posthoc
    assert all(contract.get("annotation_location") for contract in posthoc.values())
    assert all(contract.get("annotation_owner") for contract in contracts.values())


def test_pshape_builders_use_ordinary_extraction(tmp_path: Path) -> None:
    _assert_success(
        _run(
            [
                "lake",
                "build",
                "PrivJail.Extractor.ProgramPython",
                "PrivJail.Rules.NDArray.Impls.MetadataReshape",
            ],
            cwd=LEAN_ROOT,
        )
    )
    generated = tmp_path / "pshape_helpers.py"
    driver = tmp_path / "emit_pshape_helpers.lean"
    driver.write_text(
        "\n".join(
            [
                "import PrivJail.Extractor.ProgramPython",
                "import PrivJail.Rules.NDArray.Impls.MetadataReshape",
                "",
                "open Lean Meta PrivJail PrivJail.Extractor.Python",
                "",
                "#eval show MetaM Unit from do",
                "  let head <- renderPythonHelper `PrivJail.mkRecordHeadPShape",
                "  let general <- renderPythonHelper `PrivJail.mkGeneralPShape",
                f'  IO.FS.writeFile {json.dumps(str(generated))} (head ++ "\\n" ++ general)',
                "",
            ]
        ),
        encoding="utf-8",
    )

    _assert_success(_run(["lake", "env", "lean", str(driver)], cwd=LEAN_ROOT))
    source = generated.read_text(encoding="utf-8")
    compile(source, str(generated), "exec")
    assert "[record()] + [shapeFixed(_x) for _x in suffix]" in source
    assert "[shapeFixed(_x) for _x in pre]" in source
    assert "[shapeFixed(_x) for _x in post]" in source


def test_shared_lean_python_parity_fixtures(audit_outputs: AuditOutputs) -> None:
    boundaries = {
        boundary.declaration: boundary
        for boundary in load_inventory(audit_outputs.inventory)
    }
    document = load_fixture_document(audit_outputs.fixtures)

    fixture_ids = {case["id"] for case in document["cases"]}
    assert {
        "exact_l1_int64_empty",
        "exact_l1_int64_min",
        "exact_l1_int64_sum_above_int64",
        "scalar_float_bits_negative_zero",
        "scalar_float_bits_canonical_nan",
        "scalar_float_ceil_negative_fraction",
        "scalar_float_abs_negative_zero",
        "scalar_float_neg_positive_zero",
        "scalar_float_to_int64_guarded_negative",
        "scalar_nat_bit_length_zero",
        "scalar_nat_bit_length_wide",
        "sum_int_cells_fit",
        "sum_float_cells_exact_dyadic",
        "sum_float_cells_nan",
        "all_rows_bool_empty",
        "all_rows_bool_false_cell",
        "floor_div_signed_negative_two",
        "floor_div_zero_totalized",
        "flatten_scalar",
        "flatten_zero_inner_axis",
        "max_empty",
        "max_nan_payload",
        "max_negative_zero_only",
        "maximum_source_nan",
        "maximum_scalar_nan",
        "maximum_zero_pairs_positive_scalar",
        "maximum_zero_pairs_negative_scalar",
        "float_clip_nan_signed_zero_bits",
        "uint64_upper_zero",
        "uint64_upper_max",
        "uint64_upper_max_plus_one_rejected_before_boundary",
        "const_like_rows_int_empty_shape",
        "const_like_rows_int_scalar_max",
        "histogramdd_int64_execution",
        "histogramdd_int64_empty_preserves_bin_shape",
        "histogramdd_int64_final_edges_and_rectangular_shape",
        "matmul_int64_lattice_execution",
        "sub_scaled_int64_public_execution",
        "floor_div_broadcast_where_else_mixed_rows",
        "dataframe_duplicate_column_positional_projection",
        "sum_int64_duplicate_column_index",
        "implicit_index_head_keeps_sentinel",
        "implicit_index_nonprefix_mask_materializes_labels",
        "append_column_by_name_core_execution",
        "groupby_sum_observed_execution",
        "groupby_get_group_positional_selection",
        "series_mismatch_positional_duplicate_labels",
        "assignment_truncates_before_positional_isetitem",
        "value_counts_nullable_category",
        "groupby_observed_nullable_category",
        "groupby_size_by_two_columns_execution",
        "crosstab_either_side_missing_dropped",
        "groupby_head_missing_key_is_group",
        "sort_duplicate_label_rejected",
        "cut_int_nullable_execution",
        "cut_int_nullable_float_labels_execution",
        "cut_above_binary64_exact_rejected",
        "ndarray_row_broadcast_shape_rejected",
        "astype_bool_to_int64",
        "categorical_int_materialize_then_add",
        "categorical_uint_materialize_then_compare",
        "categorical_bool_materialize_then_not",
        "astype_nullable_rejected_by_contract",
        "series_floor_div_signed_positional",
        "series_floor_div_zero_rejected",
    } <= fixture_ids
    exact_l1_values = {
        case["id"]: case["expected"]["result"]["value"]
        for case in document["cases"]
        if case["id"].startswith("exact_l1_int64_")
    }
    assert exact_l1_values == {
        "exact_l1_int64_empty": 0,
        "exact_l1_int64_min": 2**63,
        "exact_l1_int64_sum_above_int64": 2**64 - 1,
    }
    rejection = next(
        case
        for case in document["cases"]
        if case["id"] == "astype_nullable_rejected_by_contract"
    )
    assert rejection["mode"] == "backend_error"
    assert rejection["admitted"] is False
    zero_rejection = next(
        case
        for case in document["cases"]
        if case["id"] == "series_floor_div_zero_rejected"
    )
    assert zero_rejection["mode"] == "contract_rejection"
    assert zero_rejection["admitted"] is False
    uint64_rejection = next(
        case
        for case in document["cases"]
        if case["id"] == "uint64_upper_max_plus_one_rejected_before_boundary"
    )
    assert uint64_rejection["mode"] == "contract_rejection"
    assert uint64_rejection["admitted"] is False
    histogram = next(
        case
        for case in document["cases"]
        if case["id"] == "histogramdd_int64_execution"
    )
    assert histogram["contract_max_records"] == 2**53
    assert histogram["contract_max_records_admitted"] is True
    assert histogram["contract_max_records_plus_one_admitted"] is False
    groupby_sum = next(
        case
        for case in document["cases"]
        if case["id"] == "groupby_sum_observed_execution"
    )
    assert groupby_sum["expected"]["result"]["index"] == [2, 1]
    value_counts = next(
        case
        for case in document["cases"]
        if case["id"] == "value_counts_nullable_category"
    )
    assert value_counts["expected"]["result"]["index"] == ["a", "b", None]
    groupby_size = next(
        case
        for case in document["cases"]
        if case["id"] == "groupby_observed_nullable_category"
    )
    assert groupby_size["expected"]["result"]["index"] == ["b", "a"]
    crosstab = next(
        case
        for case in document["cases"]
        if case["id"] == "crosstab_either_side_missing_dropped"
    )
    assert crosstab["inputs"][0]["values"] == ["r2", None, "r1", "r2", "r1"]
    assert crosstab["inputs"][1]["values"] == ["c2", "c1", "c1", None, "c2"]
    assert crosstab["expected"]["result"]["index"] == ["r1", "r2"]
    assert crosstab["expected"]["result"]["columns"] == ["c1", "c2"]
    assert crosstab["expected"]["result"]["values"] == [[1, 1], [0, 1]]
    two_key_groupby = next(
        case
        for case in document["cases"]
        if case["id"] == "groupby_size_by_two_columns_execution"
    )
    assert two_key_groupby["expected"]["result"]["index_names"] == ["left", "right"]
    where_else = next(
        case
        for case in document["cases"]
        if case["id"] == "floor_div_broadcast_where_else_mixed_rows"
    )
    assert where_else["expected"]["result"]["values"] == [
        -2,
        2,
        902,
        903,
        2,
        -3,
    ]
    assert check_fixture_document(document, boundaries) == []


def test_every_profile_meets_its_successful_parity_coverage_policy(
    audit_outputs: AuditOutputs,
) -> None:
    contracts, _ = load_contracts(CONTRACTS_PATH)
    document = load_fixture_document(audit_outputs.fixtures)
    assert check_fixture_coverage(contracts, document) == []


def test_every_boundary_has_an_admitted_successful_parity_fixture(
    audit_outputs: AuditOutputs,
) -> None:
    contracts, _ = load_contracts(CONTRACTS_PATH)
    document = load_fixture_document(audit_outputs.fixtures)

    assert set(contracts) - successful_parity_declarations(document) == set()


def test_fixture_coverage_distinguishes_boundary_profile_and_rejection_cases() -> None:
    contracts = {
        "Fixture.boundaryA": {
            "profile": "strict",
            "coverage": "boundary",
        },
        "Fixture.boundaryB": {
            "profile": "strict",
            "coverage": "boundary",
        },
        "Fixture.profileA": {
            "profile": "representative",
            "coverage": "profile",
        },
        "Fixture.profileB": {
            "profile": "representative",
            "coverage": "profile",
        },
    }
    document: dict[str, Any] = {
        "cases": [
            {
                "declaration": "Fixture.boundaryA",
                "admitted": True,
                "expected": {"status": "ok"},
            },
            {
                "declaration": "Fixture.boundaryB",
                "mode": "contract_rejection",
                "admitted": False,
            },
            {
                "declaration": "Fixture.profileA",
                "admitted": True,
                "expected": {"status": "ok"},
            },
        ]
    }

    assert successful_parity_declarations(document) == {
        "Fixture.boundaryA",
        "Fixture.profileA",
    }
    assert check_fixture_coverage(contracts, document) == [
        "profile 'strict' requires successful parity for every boundary; "
        "missing ['Fixture.boundaryB']"
    ]


def test_registry_counts_only_terminal_pipeline_success() -> None:
    contracts = {
        "Fixture.intermediate": {"profile": "pipeline", "coverage": "profile"},
        "Fixture.observed": {"profile": "pipeline", "coverage": "profile"},
    }
    document: dict[str, Any] = {
        "cases": [
            {
                "id": "pipeline_success",
                "admitted": True,
                "steps": [
                    {"declaration": "Fixture.intermediate"},
                    {"declaration": "Fixture.observed"},
                ],
                "expected": {"status": "ok"},
            }
        ]
    }
    registry = [
        PrimitiveCoverage(
            "Fixture.observed", ("pipeline_success",), ("pipeline_success",)
        ),
    ]
    errors = check_primitive_test_registry(registry, contracts, document)
    assert any("registry declaration set mismatch" in error for error in errors)
    assert any("Fixture.intermediate" in error for error in errors)


def test_registry_keeps_rejection_cases_but_requires_success_for_manifest_boundary() -> (
    None
):
    contracts = {"Fixture.rejected": {"profile": "strict", "coverage": "boundary"}}
    document: dict[str, Any] = {
        "cases": [
            {
                "id": "rejected_only",
                "declaration": "Fixture.rejected",
                "mode": "contract_rejection",
                "admitted": False,
            }
        ]
    }
    registry = [PrimitiveCoverage("Fixture.rejected", ("rejected_only",), ())]
    errors = check_primitive_test_registry(registry, contracts, document)
    assert any("no admitted successful parity fixture" in error for error in errors)


def test_registry_reports_stale_fixture_declaration() -> None:
    document: dict[str, Any] = {
        "cases": [
            {
                "id": "stale_case",
                "declaration": "Fixture.stale",
                "admitted": True,
                "expected": {"status": "ok"},
            }
        ]
    }
    registry = [PrimitiveCoverage("Fixture.stale", ("stale_case",), ("stale_case",))]
    errors = check_primitive_test_registry(registry, {}, document)
    assert any("registry declaration set mismatch" in error for error in errors)


def test_pipeline_coverage_counts_only_the_observed_final_boundary() -> None:
    document: dict[str, Any] = {
        "cases": [
            {
                "admitted": True,
                "steps": [
                    {"declaration": "Fixture.intermediate"},
                    {"declaration": "Fixture.observed"},
                ],
                "expected": {"status": "ok"},
            }
        ]
    }

    assert successful_parity_declarations(document) == {"Fixture.observed"}


def test_successful_parity_coverage_requires_explicit_lean_admission() -> None:
    document: dict[str, Any] = {
        "cases": [
            {
                "declaration": "Fixture.missing",
                "expected": {"status": "ok"},
            },
            {
                "declaration": "Fixture.rejected",
                "admitted": False,
                "expected": {"status": "ok"},
            },
            {
                "declaration": "Fixture.admitted",
                "admitted": True,
                "expected": {"status": "ok"},
            },
        ]
    }

    assert successful_parity_declarations(document) == {"Fixture.admitted"}


def test_fixture_runner_requires_explicit_lean_admission() -> None:
    declaration = "PrivJail.AuditFixture.identityAdmission"
    boundary = Boundary(
        declaration=declaration,
        declaration_module="PrivJail.AuditFixture",
        declaration_line=1,
        kind="python_prim_inline",
        operation="{0}",
        eval_context=None,
    )
    document: dict[str, Any] = {
        "schema_version": 1,
        "cases": [
            {
                "id": "missing-admission",
                "declaration": declaration,
                "args": [{"kind": "literal", "value": 1}],
                "expected": {
                    "status": "ok",
                    "result": {"kind": "scalar", "value": 1, "python_type": "int"},
                },
            }
        ],
    }

    assert check_fixture_document(document, {declaration: boundary}) == [
        "missing-admission: parity input must carry an explicit Lean admission assertion"
    ]
