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

import argparse
import ast
import builtins
import json
import re
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from collections.abc import Iterator
from typing import Any, Iterable


PRIMITIVE_ATTRIBUTES = {
    "python_prim",
    "python_prim_inline",
    "python_prim_method",
    "python_prim_infix",
}
CONTRACT_CLASSES = {
    "exact_raw_api",
    "preconditioned",
    "numerical_refinement",
    "representation_bridge",
    "intentional_fused_boundary",
}
BACKENDS = {
    "interop",
    "stdlib",
    "numpy",
    "pandas",
    "project_runtime",
    "representation",
}
RAW_MODEL_PRIMITIVE_MODULES = {
    "PrivJail.Raw.Numpy.Primitive",
    "PrivJail.Raw.Pandas.Primitive",
}
EXTRACTOR_REGISTRATION_MODULES = {
    "PrivJail.Extractor.Python.Numeric",
    "PrivJail.Extractor.Python.Runtime",
}
ANNOTATION_OWNER_TARGETS = {
    "PrivJail.Extractor.Python.Numeric": {
        "Init.Data.Float",
        "Init.Data.List.Basic",
        "PrivJail.Numeric",
    },
    "PrivJail.Extractor.Python.Runtime": {
        "PrivJail.PrivTerm.Common",
        "PrivJail.PrivTerm.NDArray",
        "PrivJail.PrivTerm.Series",
    },
    "PrivJail.Raw.Numpy.Primitive": {
        "PrivJail.Raw.Numpy.Basic",
        "PrivJail.Raw.Numpy.Primitive",
    },
    "PrivJail.Raw.Pandas.Primitive": {
        "PrivJail.Raw.Pandas.Basic",
        "PrivJail.Raw.Pandas.Primitive",
    },
}
COMPOUND_RISKS = {
    "comprehension",
    "lambda",
    "mutation",
    "pipeline",
    "multi_operation",
}
_PYTHON_BUILTIN_NAMES = frozenset(dir(builtins))
_RAW_TEMPLATE_RUNTIME_NAMES = frozenset({"np", "pd"})
_RAW_TEMPLATE_ARGUMENT = re.compile(r"_arg[0-9]+\Z")


@dataclass(frozen=True)
class ErasedProofParameter:
    name: str
    type: str


@dataclass(frozen=True)
class Boundary:
    declaration: str
    declaration_module: str
    declaration_line: int
    kind: str
    operation: str
    eval_context: str | None
    erased_proof_parameters: tuple[ErasedProofParameter, ...] = ()
    annotation_owner: str | None = None
    attachment: str = "direct"

    def __post_init__(self) -> None:
        if self.annotation_owner is None:
            object.__setattr__(self, "annotation_owner", self.declaration_module)

    @property
    def erased_proof_parameter_names(self) -> frozenset[str]:
        return frozenset(parameter.name for parameter in self.erased_proof_parameters)

    @property
    def declaration_source(self) -> str:
        return f"{self.declaration_module.replace('.', '/')}.lean:{self.declaration_line}"

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> Boundary:
        return cls(
            declaration=value["declaration"],
            declaration_module=value["declarationModule"],
            declaration_line=value["declarationLine"],
            kind=value["kind"],
            operation=value["operation"],
            eval_context=value["evalContext"],
            erased_proof_parameters=tuple(
                ErasedProofParameter(name=parameter["name"], type=parameter["type"])
                for parameter in value.get("erasedProofParameters", [])
            ),
            annotation_owner=value["annotationOwner"],
            attachment=value["attachment"],
        )


@dataclass(frozen=True)
class NonBoundaryDefinition:
    declaration: str
    declaration_module: str
    declaration_line: int
    type: str

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> NonBoundaryDefinition:
        return cls(
            declaration=value["declaration"],
            declaration_module=value["declarationModule"],
            declaration_line=value["declarationLine"],
            type=value["type"],
        )


@dataclass(frozen=True)
class MisplacedExtractionDirective:
    declaration: str
    declaration_module: str
    declaration_line: int
    directive: str

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> MisplacedExtractionDirective:
        return cls(
            declaration=value["declaration"],
            declaration_module=value["declarationModule"],
            declaration_line=value["declarationLine"],
            directive=value["directive"],
        )


@dataclass(frozen=True)
class EnvironmentInventory:
    boundaries: tuple[Boundary, ...]
    declarations: frozenset[str]
    non_boundary_definitions: tuple[NonBoundaryDefinition, ...] = ()
    misplaced_extraction_directives: tuple[MisplacedExtractionDirective, ...] = ()

    def __iter__(self) -> Iterator[Boundary]:
        return iter(self.boundaries)

    def __len__(self) -> int:
        return len(self.boundaries)


@dataclass(frozen=True)
class PrimitiveCoverage:
    declaration: str
    case_ids: tuple[str, ...]
    successful_case_ids: tuple[str, ...]

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> PrimitiveCoverage:
        declaration = value.get("declaration")
        case_ids = value.get("caseIds")
        successful_case_ids = value.get("successfulCaseIds")
        if not isinstance(declaration, str) or not declaration:
            raise ValueError("primitive test registry declaration must be non-empty")
        if not isinstance(case_ids, list) or not all(
            isinstance(case_id, str) and case_id for case_id in case_ids
        ):
            raise ValueError(f"{declaration}: registry caseIds must be non-empty strings")
        if not isinstance(successful_case_ids, list) or not all(
            isinstance(case_id, str) and case_id for case_id in successful_case_ids
        ):
            raise ValueError(
                f"{declaration}: registry successfulCaseIds must be non-empty strings"
            )
        return cls(
            declaration=declaration,
            case_ids=tuple(case_ids),
            successful_case_ids=tuple(successful_case_ids),
        )


def load_primitive_test_registry(path: Path) -> tuple[PrimitiveCoverage, ...]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schemaVersion") != 2:
        raise ValueError(
            f"unsupported primitive test registry schema {document.get('schemaVersion')!r}"
        )
    values = document.get("coverage")
    if not isinstance(values, list):
        raise ValueError("primitive test registry coverage must be an array")
    if not all(isinstance(value, dict) for value in values):
        raise ValueError("primitive test registry coverage entries must be objects")
    coverage = tuple(PrimitiveCoverage.from_json(value) for value in values)
    declarations = [entry.declaration for entry in coverage]
    if declarations != sorted(set(declarations)):
        raise ValueError("primitive test registry declarations must be sorted and unique")
    for entry in coverage:
        if list(entry.case_ids) != sorted(set(entry.case_ids)):
            raise ValueError(
                f"{entry.declaration}: registry case IDs must be sorted and unique"
            )
        if list(entry.successful_case_ids) != sorted(set(entry.successful_case_ids)):
            raise ValueError(
                f"{entry.declaration}: registry successful case IDs must be sorted and unique"
            )
        if not set(entry.successful_case_ids) <= set(entry.case_ids):
            raise ValueError(
                f"{entry.declaration}: successful IDs must be a subset of case IDs"
            )
    return coverage


def check_primitive_test_registry(
    registry: Iterable[PrimitiveCoverage],
    contracts: dict[str, dict[str, Any]],
    fixture_document: dict[str, Any],
) -> list[str]:
    """Require registry coverage to be derived exactly from observed fixtures.

    For pipeline cases only the final step is an observed boundary.  Rejected
    or non-admitted cases remain in ``case_ids`` but never count as successful
    correspondence coverage.
    """
    expected: dict[str, tuple[set[str], set[str]]] = {}
    errors: list[str] = []
    seen_case_ids: set[str] = set()
    for case in fixture_document.get("cases", []):
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id:
            errors.append("fixture case is missing a non-empty id")
            continue
        if case_id in seen_case_ids:
            errors.append(f"duplicate fixture case ID: {case_id}")
            continue
        seen_case_ids.add(case_id)
        steps = case.get("steps")
        if steps is not None:
            if not isinstance(steps, list) or not steps:
                errors.append(f"{case_id}: pipeline steps must be a non-empty list")
                continue
            observed = steps[-1].get("declaration") if isinstance(steps[-1], dict) else None
        else:
            observed = case.get("declaration")
        if not isinstance(observed, str) or not observed:
            errors.append(f"{case_id}: missing observed declaration")
            continue
        case_ids, successful_ids = expected.setdefault(observed, (set(), set()))
        case_ids.add(case_id)
        if (
            case.get("mode", "parity") == "parity"
            and case.get("admitted") is True
            and case.get("expected", {}).get("status") == "ok"
        ):
            successful_ids.add(case_id)

    actual = {entry.declaration: entry for entry in registry}
    expected_declarations = set(contracts)
    if set(actual) != expected_declarations:
        errors.append(
            "registry declaration set mismatch: "
            f"missing={sorted(expected_declarations - set(actual))!r}, "
            f"stale={sorted(set(actual) - expected_declarations)!r}"
        )
    for declaration in sorted(set(actual) | set(expected)):
        entry = actual.get(declaration)
        expected_case_ids, expected_successful = expected.get(declaration, (set(), set()))
        if entry is None:
            continue
        if set(entry.case_ids) != expected_case_ids:
            errors.append(
                f"{declaration}: registry case IDs differ from fixture observation: "
                f"expected={sorted(expected_case_ids)!r}, actual={list(entry.case_ids)!r}"
            )
        if set(entry.successful_case_ids) != expected_successful:
            errors.append(
                f"{declaration}: registry successful case IDs differ from admitted parity: "
                f"expected={sorted(expected_successful)!r}, actual={list(entry.successful_case_ids)!r}"
            )
        if declaration in contracts and not expected_successful:
            errors.append(f"{declaration}: no admitted successful parity fixture")
    return errors


@dataclass(frozen=True)
class TemplateRisk:
    kinds: frozenset[str]
    project_names: frozenset[str]
    syntax_error: str | None = None


def load_inventory(path: Path) -> EnvironmentInventory:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schemaVersion") != 8:
        raise ValueError(f"unsupported Lean inventory schema {document.get('schemaVersion')!r}")
    values = document.get("boundaries")
    if not isinstance(values, list):
        raise ValueError("Lean inventory boundaries must be a JSON array")
    boundaries = [Boundary.from_json(value) for value in values]
    declarations = [boundary.declaration for boundary in boundaries]
    if len(declarations) != len(set(declarations)):
        raise ValueError("duplicate declaration in Lean environment inventory")
    for boundary in boundaries:
        if boundary.kind not in PRIMITIVE_ATTRIBUTES:
            raise ValueError(f"unknown primitive kind {boundary.kind!r} on {boundary.declaration}")
    declarations = document.get("declarations")
    if not isinstance(declarations, list) or not all(
        isinstance(declaration, str) for declaration in declarations
    ):
        raise ValueError("Lean inventory declarations must be a string array")
    if declarations != sorted(set(declarations)):
        raise ValueError("Lean inventory declarations must be sorted and unique")
    definition_values = document.get("nonBoundaryDefinitions")
    if not isinstance(definition_values, list):
        raise ValueError("Lean inventory nonBoundaryDefinitions must be a JSON array")
    non_boundary_definitions = tuple(
        NonBoundaryDefinition.from_json(value) for value in definition_values
    )
    definition_keys = [
        (item.declaration_module, item.declaration_line, item.declaration)
        for item in non_boundary_definitions
    ]
    if definition_keys != sorted(set(definition_keys)):
        raise ValueError(
            "Lean inventory nonBoundaryDefinitions must be sorted and unique"
        )
    directive_values = document.get("misplacedExtractionDirectives")
    if not isinstance(directive_values, list):
        raise ValueError(
            "Lean inventory misplacedExtractionDirectives must be a JSON array"
        )
    misplaced_extraction_directives = tuple(
        MisplacedExtractionDirective.from_json(value) for value in directive_values
    )
    directive_keys = [
        (
            item.declaration_module,
            item.declaration_line,
            item.declaration,
            item.directive,
        )
        for item in misplaced_extraction_directives
    ]
    if directive_keys != sorted(set(directive_keys)):
        raise ValueError(
            "Lean inventory misplacedExtractionDirectives must be sorted and unique"
        )
    return EnvironmentInventory(
        tuple(
            sorted(
                boundaries,
                key=lambda item: (
                    item.declaration_module,
                    item.declaration_line,
                    item.declaration,
                ),
            )
        ),
        frozenset(declarations),
        non_boundary_definitions,
        misplaced_extraction_directives,
    )


def _render_template_for_ast(boundary: Boundary) -> str:
    if boundary.kind == "python_prim_inline":
        return re.sub(r"\{(\d+)\}", lambda match: f"_arg{match.group(1)}", boundary.operation)
    if boundary.kind == "python_prim":
        return f"{boundary.operation}(_arg0)"
    if boundary.kind == "python_prim_method":
        return f"_receiver.{boundary.operation}(_arg0)"
    if boundary.kind == "python_prim_infix":
        return f"(_arg0 {boundary.operation} _arg1)"
    raise AssertionError(boundary.kind)


def _analyze_expression(source: str) -> TemplateRisk:
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as error:
        return TemplateRisk(frozenset(), frozenset(), f"{error.msg} at column {error.offset}")

    risks: set[str] = set()
    if any(isinstance(node, ast.Lambda) for node in ast.walk(tree)):
        risks.add("lambda")
    if any(
        isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp))
        for node in ast.walk(tree)
    ):
        risks.add("comprehension")

    mutation_methods = {"insert", "isetitem", "update", "append", "extend", "__setitem__"}
    pipeline_methods = {
        "astype",
        "drop",
        "groupby",
        "head",
        "pipe",
        "reindex",
        "rename",
        "reset_index",
        "size",
        "sum",
    }
    wrapper_calls = {
        "abs",
        "all",
        "bool",
        "float",
        "int",
        "isinstance",
        "len",
        "list",
        "max",
        "min",
        "range",
        "set",
        "tuple",
        "zip",
        "np.array",
        "np.asarray",
        "np.empty_like",
        "np.ones_like",
        "np.zeros_like",
    }

    def call_name(node: ast.Call) -> str:
        parts: list[str] = []
        current: ast.AST = node.func
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
        return ".".join(reversed(parts))

    def call_chain(node: ast.Call) -> list[str]:
        methods: list[str] = []
        current: ast.AST = node
        while isinstance(current, ast.Call) and isinstance(current.func, ast.Attribute):
            methods.append(current.func.attr)
            current = current.func.value
        return [method for method in methods if method not in {"array", "asarray"}]

    semantic_operations = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if call_name(node) not in wrapper_calls:
            semantic_operations += 1
        if isinstance(node.func, ast.Attribute) and node.func.attr in mutation_methods:
            risks.add("mutation")
        chain = call_chain(node)
        if len(chain) >= 2 and any(method in pipeline_methods for method in chain):
            risks.add("pipeline")
    # Calls are not the only executable operations in an inline template.
    # In particular, ``(np.asarray(a) + np.asarray(b)).tolist()`` fuses a
    # NumPy arithmetic operation with a representation conversion even though
    # the arithmetic is an AST operator rather than a Call node.  Count the
    # value-producing operator forms as well so such boundaries cannot evade
    # the compound-template review merely by using infix syntax.
    semantic_operations += sum(
        isinstance(node, (ast.BinOp, ast.BoolOp, ast.Compare))
        for node in ast.walk(tree)
    )
    if semantic_operations >= 2:
        risks.add("multi_operation")

    local_names = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Lambda):
            local_names.update(arg.arg for arg in node.args.args)
    allowed = set(dir(builtins)) | {"_receiver", "math", "np", "pd"}
    project_names = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and not node.id.startswith("_arg")
        and node.id not in local_names
        and node.id not in allowed
    }
    return TemplateRisk(frozenset(risks), frozenset(project_names))


def _is_boundary_owner_module(module: str) -> bool:
    return module in RAW_MODEL_PRIMITIVE_MODULES | EXTRACTOR_REGISTRATION_MODULES


def _is_forbidden_posthoc_target(module: str) -> bool:
    """Reject post-hoc promotion of composition/proof layers to boundaries."""
    if module == "PrivJail.Rules" or module.startswith("PrivJail.Rules."):
        return True
    segments = module.split(".")
    return any(segment in {"Derived", "Model", "Proofs"} for segment in segments)


def analyze_template(boundary: Boundary) -> TemplateRisk:
    operation = _analyze_expression(_render_template_for_ast(boundary))
    if operation.syntax_error or boundary.eval_context is None:
        return operation
    context = _analyze_expression(boundary.eval_context)
    if context.syntax_error:
        return TemplateRisk(
            operation.kinds,
            operation.project_names,
            f"invalid eval context: {context.syntax_error}",
        )
    return TemplateRisk(
        operation.kinds | context.kinds,
        operation.project_names | context.project_names,
    )


def _unbound_builtin_loads(tree: ast.Expression) -> set[str]:
    """Return builtin value references that are not shadowed by a lambda."""
    references: set[str] = set()
    scopes: list[set[str]] = []

    class Visitor(ast.NodeVisitor):
        def visit_Lambda(self, node: ast.Lambda) -> None:
            # Defaults are evaluated outside the lambda's parameter scope.
            for default in node.args.defaults:
                self.visit(default)
            for kw_default in node.args.kw_defaults:
                if kw_default is not None:
                    self.visit(kw_default)

            bound = {
                argument.arg
                for argument in (
                    *node.args.posonlyargs,
                    *node.args.args,
                    *node.args.kwonlyargs,
                )
            }
            if node.args.vararg is not None:
                bound.add(node.args.vararg.arg)
            if node.args.kwarg is not None:
                bound.add(node.args.kwarg.arg)
            scopes.append(bound)
            self.visit(node.body)
            scopes.pop()

        def visit_Name(self, node: ast.Name) -> None:
            if not isinstance(node.ctx, ast.Load):
                return
            if (
                node.id in _RAW_TEMPLATE_RUNTIME_NAMES
                or _RAW_TEMPLATE_ARGUMENT.fullmatch(node.id)
                or any(node.id in scope for scope in reversed(scopes))
            ):
                return
            if node.id in _PYTHON_BUILTIN_NAMES:
                references.add(node.id)

    Visitor().visit(tree)
    return references


def _raw_owner_ast_errors(
    boundary: Boundary, backend: object, contract: dict[str, Any]
) -> list[str]:
    """Keep generic Python control and stdlib/math semantics out of raw owners."""
    if boundary.annotation_owner not in RAW_MODEL_PRIMITIVE_MODULES or backend not in {
        "numpy",
        "pandas",
    }:
        return []
    trees: list[ast.Expression] = []
    for source in (
        _render_template_for_ast(boundary),
        *([boundary.eval_context] if boundary.eval_context is not None else []),
    ):
        try:
            trees.append(ast.parse(source, mode="eval"))
        except SyntaxError:
            continue
    nodes = [node for tree in trees for node in ast.walk(tree)]
    errors: list[str] = []
    has_ternary = any(isinstance(node, ast.IfExp) for node in nodes)
    builtin_loads = sorted(
        {name for tree in trees for name in _unbound_builtin_loads(tree)}
    )
    observed_reviewable = {
        *(f"builtin:{name}" for name in builtin_loads),
        *(["control:ternary"] if has_ternary else []),
    }
    reviewed_value = contract.get("reviewed_raw_python_semantics", [])
    reviewed: set[str] = set()
    if (
        not isinstance(reviewed_value, list)
        or not all(isinstance(value, str) and value for value in reviewed_value)
        or reviewed_value != sorted(set(reviewed_value))
    ):
        errors.append(
            f"{boundary.declaration}: reviewed_raw_python_semantics must be a sorted "
            "unique string list"
        )
    else:
        reviewed = set(reviewed_value)
        stale_reviews = sorted(reviewed - observed_reviewable)
        if stale_reviews:
            errors.append(
                f"{boundary.declaration}: reviewed_raw_python_semantics contains stale "
                f"entries {stale_reviews!r}"
            )
        if reviewed and contract.get("contract") not in {
            "preconditioned",
            "representation_bridge",
            "intentional_fused_boundary",
        }:
            errors.append(
                f"{boundary.declaration}: reviewed raw Python semantics require a "
                "preconditioned, representation, or intentional fused contract"
            )
        if reviewed and not contract.get("rationale"):
            errors.append(
                f"{boundary.declaration}: reviewed raw Python semantics require a rationale"
            )

    if has_ternary and "control:ternary" not in reviewed:
        errors.append(
            f"{boundary.declaration}: raw primitive template contains a Python ternary; "
            "move totalization/control to Lean Derived code or a single np/pd API option"
        )
    bare_calls = sorted(
        {
            node.func.id
            for node in nodes
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
        }
    )
    unreviewed_bare_calls = sorted(
        name for name in bare_calls if f"builtin:{name}" not in reviewed
    )
    if unreviewed_bare_calls:
        errors.append(
            f"{boundary.declaration}: raw primitive template calls bare Python functions "
            f"{unreviewed_bare_calls!r}; use one NumPy/pandas API or register backend-independent "
            "numeric semantics in Extractor.Python.Numeric"
        )
    unreviewed_builtin_loads = sorted(
        name for name in builtin_loads if f"builtin:{name}" not in reviewed
    )
    if unreviewed_builtin_loads:
        errors.append(
            f"{boundary.declaration}: raw primitive template references Python builtins "
            f"{unreviewed_builtin_loads!r}; use literal API metadata or register backend-independent "
            "numeric semantics in Extractor.Python.Numeric"
        )
    math_references = sorted(
        {
            f"math.{node.attr}"
            for node in nodes
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "math"
        }
    )
    if math_references:
        errors.append(
            f"{boundary.declaration}: raw primitive template uses Python math APIs "
            f"{math_references!r}; register stdlib/math semantics in "
            "Extractor.Python.Numeric"
        )
    return errors


def load_contracts(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if data.get("manifest_version") != 3:
        raise ValueError(
            f"unsupported primitive contract manifest version {data.get('manifest_version')!r}"
        )
    owner_policies = data.get("owner", {})
    if not isinstance(owner_policies, dict):
        raise ValueError("primitive annotation owners must be TOML tables")
    for module, policy in owner_policies.items():
        if not _is_boundary_owner_module(module):
            raise ValueError(
                f"annotation owner {module!r} must be a Raw Numpy/Pandas Primitive "
                "or Extractor.Python Numeric/Runtime module"
            )
        for field, allowed in (("backends", BACKENDS), ("contracts", CONTRACT_CLASSES)):
            values = policy.get(field)
            if (
                not isinstance(values, list)
                or not values
                or not all(isinstance(value, str) and value in allowed for value in values)
                or values != sorted(set(values))
            ):
                raise ValueError(
                    f"annotation owner {module!r}: {field} must be a sorted unique non-empty list"
                )
    profiles = data.get("profile", {})
    if not isinstance(profiles, dict):
        raise ValueError("primitive contract profiles must be TOML tables")
    profile_members: dict[str, set[str]] = {}
    member_owner: dict[str, str] = {}
    for name, profile in profiles.items():
        contract_class = profile.get("contract")
        if contract_class not in CONTRACT_CLASSES:
            raise ValueError(f"profile {name!r}: invalid contract class {contract_class!r}")
        required_detail = {
            "exact_raw_api": "exactness",
            "preconditioned": "preconditions",
            "numerical_refinement": "refinement",
            "representation_bridge": "representation",
            "intentional_fused_boundary": "rationale",
        }[contract_class]
        if not isinstance(profile.get(required_detail), str):
            raise ValueError(f"profile {name!r}: {required_detail} documentation is required")
        coverage = profile.get("coverage")
        if coverage not in {"boundary", "profile"}:
            raise ValueError(
                f"profile {name!r}: coverage must be 'boundary' or 'profile'"
            )
        if contract_class in {
            "numerical_refinement",
            "representation_bridge",
            "intentional_fused_boundary",
        } and coverage != "boundary":
            raise ValueError(
                f"profile {name!r}: {contract_class} requires boundary coverage"
            )
        members = profile.get("members")
        if (
            not isinstance(members, list)
            or not members
            or not all(isinstance(member, str) and member for member in members)
            or members != sorted(set(members))
        ):
            raise ValueError(f"profile {name!r}: members must be a sorted unique string list")
        profile_members[name] = set(members)
        for member in members:
            if owner := member_owner.get(member):
                raise ValueError(
                    f"primitive contract {member} occurs in profiles {owner!r} and {name!r}"
                )
            member_owner[member] = name

    groups = data.get("group", [])
    group_keys = [
        (
            group.get("declaration_module", ""),
            group.get("backend", ""),
            group.get("annotation_owner", ""),
            group.get("attachment", ""),
        )
        for group in groups
    ]
    if group_keys != sorted(group_keys):
        raise ValueError("primitive contract groups must be sorted by module/backend/owner")

    contracts: dict[str, dict[str, Any]] = {}
    used_profiles: set[str] = set()
    used_owner_policies: set[str] = set()
    for group in groups:
        defaults = {
            field: group.get(field)
            for field in (
                "declaration_module",
                "annotation_owner",
                "attachment",
                "backend",
            )
        }
        if any(value is None for value in defaults.values()):
            raise ValueError(f"contract group is missing ownership metadata: {group!r}")
        owner_policy = owner_policies.get(defaults["annotation_owner"])
        if owner_policy is not None:
            used_owner_policies.add(defaults["annotation_owner"])
        entries = group.get("boundary", [])
        declarations = [entry.get("declaration", "") for entry in entries]
        if declarations != sorted(declarations):
            raise ValueError(
                f"boundaries in {defaults['declaration_module']} / {defaults['backend']} "
                "must be sorted by declaration"
            )
        for entry in entries:
            declaration = entry.get("declaration")
            if not isinstance(declaration, str) or not declaration:
                raise ValueError("every boundary entry requires a declaration")
            if declaration in contracts:
                raise ValueError(f"duplicate primitive contract: {declaration}")
            profile_name = entry.get("profile")
            inherited: dict[str, Any] = {}
            if profile_name is not None:
                if not isinstance(profile_name, str) or profile_name not in profiles:
                    raise ValueError(f"{declaration}: unknown contract profile {profile_name!r}")
                if declaration not in profile_members[profile_name]:
                    raise ValueError(
                        f"{declaration}: is not a reviewed member of profile {profile_name!r}"
                    )
                semantic_fields = {
                    "contract",
                    "exactness",
                    "preconditions",
                    "refinement",
                    "representation",
                    "rationale",
                }
                forbidden = semantic_fields & entry.keys() & profiles[profile_name].keys()
                if forbidden:
                    raise ValueError(
                        f"{declaration}: profile entries cannot override {sorted(forbidden)}"
                    )
                inherited = {
                    key: value for key, value in profiles[profile_name].items() if key != "members"
                }
                used_profiles.add(profile_name)
            elif "contract" not in entry:
                raise ValueError(f"{declaration}: contract class or exact profile is required")
            contracts[declaration] = defaults | inherited | entry | {
                "declaration": declaration,
                "owner_backends": owner_policy.get("backends") if owner_policy else None,
                "owner_contracts": owner_policy.get("contracts") if owner_policy else None,
            }
    unused_profiles = set(profiles) - used_profiles
    if unused_profiles:
        raise ValueError(f"unused primitive contract profiles: {sorted(unused_profiles)}")
    unused_owner_policies = set(owner_policies) - used_owner_policies
    if unused_owner_policies:
        raise ValueError(
            f"unused primitive annotation owner policies: {sorted(unused_owner_policies)}"
        )
    for declaration, profile_name in member_owner.items():
        contract = contracts.get(declaration)
        if contract is None:
            raise ValueError(
                f"profile {profile_name!r} has member without boundary entry: {declaration}"
            )
        if contract.get("profile") != profile_name:
            raise ValueError(
                f"profile {profile_name!r} member {declaration} uses a different profile"
            )

    symbol_entries = data.get("project_symbol", [])
    project_symbols = {entry["name"]: entry for entry in symbol_entries}
    if len(project_symbols) != len(symbol_entries):
        raise ValueError("duplicate project-local symbol in primitive contract manifest")
    return contracts, project_symbols


def successful_parity_declarations(document: dict[str, Any]) -> set[str]:
    """Declarations checked by a successful, Lean-admitted fixture.

    A pipeline fixture observes only its final value.  Intermediate steps are
    deliberately excluded: a later operation could mask an incorrect
    intermediate representation or value, so merely executing a boundary is
    not correspondence evidence for that boundary.  Admission is explicit and
    fail-closed: a missing or false marker never counts as coverage.
    """
    covered: set[str] = set()
    for case in document.get("cases", []):
        if case.get("mode", "parity") != "parity":
            continue
        if case.get("expected", {}).get("status") != "ok":
            continue
        if case.get("admitted") is not True:
            continue
        if "steps" in case:
            steps = case["steps"]
            if steps:
                covered.add(steps[-1]["declaration"])
        else:
            covered.add(case["declaration"])
    return covered


def check_fixture_coverage(
    contracts: dict[str, dict[str, Any]], document: dict[str, Any]
) -> list[str]:
    """Apply each semantic profile's fail-closed success-coverage policy."""
    covered = successful_parity_declarations(document)
    profiles: dict[str, tuple[str, set[str]]] = {}
    for declaration, contract in contracts.items():
        profile = contract["profile"]
        coverage = contract["coverage"]
        if profile in profiles:
            existing_coverage, members = profiles[profile]
            if existing_coverage != coverage:
                raise ValueError(f"profile {profile!r} has inconsistent coverage policy")
            members.add(declaration)
        else:
            profiles[profile] = (coverage, {declaration})

    errors: list[str] = []
    for profile, (coverage, members) in sorted(profiles.items()):
        if coverage == "boundary":
            missing = sorted(members - covered)
            if missing:
                errors.append(
                    f"profile {profile!r} requires successful parity for every boundary; "
                    f"missing {missing!r}"
                )
        elif not (members & covered):
            errors.append(
                f"profile {profile!r} requires at least one successful parity fixture; "
                f"members are {sorted(members)!r}"
            )
    return errors


def _top_level_python_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(target.id for target in targets if isinstance(target, ast.Name))
    return names


def check_project_symbols(
    referenced_names: set[str],
    project_symbols: dict[str, dict[str, Any]],
    repo_root: Path,
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    for name in sorted(referenced_names - project_symbols.keys()):
        errors.append(f"project-local name {name!r} has no resolution record")
    for name in sorted(project_symbols.keys() - referenced_names):
        errors.append(f"stale project-local symbol record: {name}")
    for name in sorted(referenced_names & project_symbols.keys()):
        record = project_symbols[name]
        status = record.get("status")
        if status == "resolved":
            source = record.get("source")
            symbol = record.get("symbol")
            if not isinstance(source, str) or not isinstance(symbol, str):
                errors.append(f"project-local name {name!r}: resolved record needs source and symbol")
                continue
            path = repo_root / source
            if not path.is_file():
                errors.append(f"project-local name {name!r}: source does not exist: {source}")
                continue
            if symbol not in _top_level_python_names(path):
                errors.append(f"project-local name {name!r}: {symbol!r} is absent from {source}")
        elif status == "unresolved":
            errors.append(f"project-local name {name!r} is unresolved")
        else:
            errors.append(f"project-local name {name!r}: invalid status {status!r}")
    return errors, warnings


def _check_precondition_evidence(
    boundary: Boundary,
    contract: dict[str, Any],
    known_declarations: frozenset[str],
) -> list[str]:
    evidence = contract.get("precondition_evidence")
    if contract.get("contract") != "preconditioned" and evidence is None:
        return []
    if (
        not isinstance(evidence, list)
        or not evidence
        or not all(isinstance(item, str) and item for item in evidence)
        or evidence != sorted(set(evidence))
    ):
        return [
            f"{boundary.declaration}: precondition evidence must be a non-empty sorted unique "
            "precondition_evidence list"
        ]

    errors: list[str] = []
    proof_parameters = {
        parameter.name: parameter.type for parameter in boundary.erased_proof_parameters
    }
    for item in evidence:
        if item.startswith("erased:"):
            binder = item.removeprefix("erased:")
            if binder not in proof_parameters:
                available = [
                    f"{name}: {type_}" for name, type_ in sorted(proof_parameters.items())
                ]
                errors.append(
                    f"{boundary.declaration}: evidence names absent erased proof parameter "
                    f"{binder!r}; available parameters are {available!r}"
                )
        elif item.startswith("guard:"):
            guard = item.removeprefix("guard:")
            if guard not in known_declarations:
                errors.append(
                    f"{boundary.declaration}: evidence guard {guard!r} is absent from the "
                    "Lean environment"
                )
        else:
            errors.append(
                f"{boundary.declaration}: invalid precondition evidence {item!r}; use "
                "erased:<binder> or guard:<Lean declaration>"
            )
    return errors


def check_contracts(
    boundaries: EnvironmentInventory | Iterable[Boundary],
    contracts: dict[str, dict[str, Any]],
    project_symbols: dict[str, dict[str, Any]],
    repo_root: Path,
) -> tuple[list[str], list[str]]:
    boundary_items = list(boundaries)
    known_declarations = (
        boundaries.declarations
        if isinstance(boundaries, EnvironmentInventory)
        else frozenset(boundary.declaration for boundary in boundary_items)
    )
    boundary_map = {boundary.declaration: boundary for boundary in boundary_items}
    errors: list[str] = []
    if isinstance(boundaries, EnvironmentInventory):
        for definition in boundaries.non_boundary_definitions:
            errors.append(
                f"{definition.declaration}: non-boundary source definition remains in Primitive "
                f"ownership module {definition.declaration_module}:{definition.declaration_line}; "
                "Primitive modules must contain boundary definitions only; move reference workers, "
                "predicates, and theorems to Model/Derived/Proofs"
            )
        for directive in boundaries.misplaced_extraction_directives:
            errors.append(
                f"{directive.declaration}: {directive.directive} is attached in "
                f"extraction-independent raw module {directive.declaration_module}:"
                f"{directive.declaration_line}; Model and Proofs must not carry Python "
                "lowering directives"
            )
    for missing in sorted(boundary_map.keys() - contracts.keys()):
        errors.append(f"missing contract: {missing}")
    for stale in sorted(contracts.keys() - boundary_map.keys()):
        errors.append(f"stale contract: {stale}")

    referenced_names: set[str] = set()
    for declaration in sorted(boundary_map.keys() & contracts.keys()):
        boundary = boundary_map[declaration]
        contract = contracts[declaration]
        for field, actual in (
            ("declaration_module", boundary.declaration_module),
            ("annotation_owner", boundary.annotation_owner),
            ("attachment", boundary.attachment),
            ("kind", boundary.kind),
            ("operation", boundary.operation),
            ("eval_context", boundary.eval_context),
        ):
            if contract.get(field) != actual:
                errors.append(
                    f"{declaration}: manifest {field} is {contract.get(field)!r}, "
                    f"environment reports {actual!r}"
                )

        contract_class = contract.get("contract")
        backend = contract.get("backend")
        if contract_class not in CONTRACT_CLASSES:
            errors.append(f"{declaration}: invalid or missing contract class {contract_class!r}")
        if backend not in BACKENDS:
            errors.append(f"{declaration}: invalid backend {backend!r}")

        annotation_owner = contract.get("annotation_owner")
        attachment = contract.get("attachment")
        if not isinstance(annotation_owner, str) or not annotation_owner:
            errors.append(f"{declaration}: annotation_owner is required")
        if attachment not in {"direct", "posthoc"}:
            errors.append(f"{declaration}: attachment must be direct or posthoc")
        if attachment == "direct" and annotation_owner != boundary.declaration_module:
            errors.append(f"{declaration}: direct annotation owner differs from declaration module")
        if attachment == "posthoc" and not contract.get("annotation_location"):
            errors.append(f"{declaration}: posthoc attachment requires annotation_location")
        if attachment == "posthoc" and _is_forbidden_posthoc_target(
            boundary.declaration_module
        ):
            errors.append(
                f"{declaration}: posthoc primitive registration cannot promote "
                f"{boundary.declaration_module} to an extraction boundary; "
                "Rules, Derived, Model, and Proofs must remain outside the trusted "
                "primitive boundary"
            )
        if not isinstance(annotation_owner, str) or not _is_boundary_owner_module(
            annotation_owner
        ):
            errors.append(
                f"{declaration}: annotation owner {annotation_owner!r} must be "
                "PrivJail.Raw.Numpy.Primitive, PrivJail.Raw.Pandas.Primitive, "
                "PrivJail.Extractor.Python.Numeric, or PrivJail.Extractor.Python.Runtime"
            )
        elif boundary.declaration_module not in ANNOTATION_OWNER_TARGETS[annotation_owner]:
            errors.append(
                f"{declaration}: annotation owner {annotation_owner!r} cannot annotate "
                f"declarations from {boundary.declaration_module!r}; reviewed targets are "
                f"{sorted(ANNOTATION_OWNER_TARGETS[annotation_owner])!r}"
            )

        owner_backends = contract.get("owner_backends")
        owner_contracts = contract.get("owner_contracts")
        if not isinstance(owner_backends, list) or not isinstance(owner_contracts, list):
            errors.append(
                f"{declaration}: annotation owner {annotation_owner!r} has no manifest owner policy"
            )
        else:
            if backend not in owner_backends:
                errors.append(
                    f"{declaration}: backend {backend!r} is not allowed by annotation owner "
                    f"{annotation_owner!r} policy {owner_backends!r}"
                )
            if contract_class not in owner_contracts:
                errors.append(
                    f"{declaration}: contract {contract_class!r} is not allowed by annotation "
                    f"owner {annotation_owner!r} policy {owner_contracts!r}"
                )

        errors.extend(_raw_owner_ast_errors(boundary, backend, contract))

        required_detail = {
            "exact_raw_api": "exactness",
            "preconditioned": "preconditions",
            "numerical_refinement": "refinement",
            "representation_bridge": "representation",
            "intentional_fused_boundary": "rationale",
        }.get(contract_class) if isinstance(contract_class, str) else None
        detail = contract.get(required_detail) if required_detail else None
        if required_detail and (not isinstance(detail, str) or not detail.strip()):
            errors.append(f"{declaration}: {contract_class} requires {required_detail}")
        errors.extend(_check_precondition_evidence(boundary, contract, known_declarations))

        risk = analyze_template(boundary)
        if risk.syntax_error:
            errors.append(f"{declaration}: emitted expression is not parseable: {risk.syntax_error}")
            continue
        approved_risks = set(contract.get("reviewed_risks", []))
        if approved_risks != set(risk.kinds):
            errors.append(
                f"{declaration}: reviewed_risks {sorted(approved_risks)} do not match "
                f"discovered {sorted(risk.kinds)}"
            )
        if risk.kinds & COMPOUND_RISKS:
            if not contract.get("rationale"):
                errors.append(f"{declaration}: compound template requires a rationale")

        declared_names = set(contract.get("project_names", []))
        if declared_names != set(risk.project_names):
            errors.append(
                f"{declaration}: project_names {sorted(declared_names)} do not match "
                f"discovered {sorted(risk.project_names)}"
            )
        if annotation_owner in RAW_MODEL_PRIMITIVE_MODULES and risk.project_names:
            errors.append(
                f"{declaration}: raw primitive templates and eval contexts cannot reference "
                f"project-local names {sorted(risk.project_names)}"
            )
        referenced_names.update(risk.project_names)

    symbol_errors, warnings = check_project_symbols(
        referenced_names, project_symbols, repo_root
    )
    errors.extend(symbol_errors)
    return errors, warnings


def merged_inventory(
    boundaries: Iterable[Boundary], contracts: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    return [
        asdict(boundary)
        | {"declaration_source": boundary.declaration_source}
        | {"contract": contracts.get(boundary.declaration)}
        for boundary in boundaries
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Lean-to-Python primitive boundaries")
    parser.add_argument("command", choices=("inventory", "check"))
    parser.add_argument("--inventory", type=Path, required=True, help="JSON emitted by Lean")
    parser.add_argument(
        "--contracts", type=Path, default=Path(__file__).with_name("primitive_contracts.toml")
    )
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).parents[1])
    args = parser.parse_args()
    boundaries = load_inventory(args.inventory)
    contracts, project_symbols = load_contracts(args.contracts)
    if args.command == "inventory":
        print(json.dumps(merged_inventory(boundaries, contracts), indent=2, sort_keys=True))
        return 0
    errors, warnings = check_contracts(
        boundaries, contracts, project_symbols, args.repo_root
    )
    if errors:
        print("\n".join(errors))
        return 1
    for warning in warnings:
        print(f"warning: {warning}")
    print(f"audited {len(boundaries)} classified Python primitive boundaries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
