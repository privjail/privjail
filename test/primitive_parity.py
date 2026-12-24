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

import math
import json
import re
import warnings
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from privjail.numpy.domain import ndFloat64LatticeProvenance
from privjail.numpy.storage import (
    privNDArrayStorageLatticeFloat64,
    privNDArrayStoragePlain,
)
from privjail.pandas.domain import (
    FloatDomain,
    IntAny,
    IntDomain,
    float64 as valueDomainFloat64,
    floatInterval,
    int64 as valueDomainInt64,
    interval,
)
from privjail.runtime import none, some
from test.primitive_audit import Boundary


def _normalize(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, tuple):
        return [_normalize(item) for item in value]
    if isinstance(value, list):
        return [_normalize(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _normalize(item) for key, item in value.items()}
    return value


def _float64_bits(value: Any) -> int:
    return int(np.asarray(value, dtype="float64").reshape(()).view("uint64").item())


def _float64_array_bits(values: Any) -> list[int]:
    return [
        int(bits)
        for bits in np.asarray(values, dtype="float64")
        .reshape(-1)
        .view("uint64")
        .tolist()
    ]


def _observe_value(value: Any) -> Any:
    """Return a JSON value that does not quotient Python/pandas missing scalars."""
    if value is pd.NA:
        return {"kind": "pd_na"}
    if value is None:
        return {"kind": "none"}
    if isinstance(value, (float, np.floating)):
        return {"kind": "float64", "bits": _float64_bits(value)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return [_observe_value(item) for item in value]
    if isinstance(value, list):
        return [_observe_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _observe_value(item) for key, item in value.items()}
    return value


def _add_value_observations(result: dict[str, Any], key: str, raw_values: Any) -> None:
    observations = _observe_value(raw_values)
    if observations != _normalize(raw_values):
        result[key] = observations


def _build_index(spec: dict[str, Any], length: int) -> pd.Index:
    values = spec.get("index")
    name = spec.get("index_name")
    names = spec.get("index_names")
    dtype = spec.get("index_dtype")
    bits = spec.get("index_bits")
    if names is not None:
        if "index_name" in spec:
            raise ValueError("MultiIndex uses index_names, not index_name")
        if dtype not in (None, "object"):
            raise ValueError("index_names requires index_dtype 'object'")
        if bits is not None or spec.get("index_categories") is not None:
            raise ValueError(
                "MultiIndex cannot use flat index bits or categories metadata"
            )
        if not isinstance(names, list) or not names:
            raise ValueError("index_names must be a non-empty list")
        if values is None or values == []:
            return pd.MultiIndex.from_arrays([[] for _ in names], names=names)
        tuples = [tuple(value) for value in values]
        if any(len(value) != len(names) for value in tuples):
            raise ValueError("MultiIndex tuple width must match index_names")
        return pd.MultiIndex.from_tuples(tuples, names=names)
    if bits is not None:
        if dtype not in (None, "float64"):
            raise ValueError("index_bits requires index_dtype 'float64'")
        float_values = np.asarray(bits, dtype="uint64").view("float64")
        return pd.Index(float_values, dtype="float64", name=name)
    categories = spec.get("index_categories")
    if categories is not None:
        if dtype not in (None, "category"):
            raise ValueError("index_categories requires index_dtype 'category'")
        if values is None:
            raise ValueError("index_categories requires index values")
        return pd.CategoricalIndex(
            values,
            categories=categories,
            ordered=spec.get("index_category_ordered", False),
            name=name,
        )
    if values is None or values == []:
        return pd.RangeIndex(length, name=name)
    if dtype == "category":
        return pd.CategoricalIndex(
            values,
            ordered=spec.get("index_category_ordered", False),
            name=name,
        )
    return cast(pd.Index, pd.Index(values, dtype=dtype, name=name))


def _canonical_index(index: pd.Index) -> list[Any]:
    if (
        isinstance(index, pd.RangeIndex)
        and index.start == 0
        and index.stop == len(index)
        and index.step == 1
        and index.name is None
    ):
        return []
    return cast(list[Any], _normalize(index.tolist()))


def _canonical_axis_values(index: pd.Index, collapse_default_range: bool) -> list[Any]:
    if collapse_default_range:
        return _canonical_index(index)
    return cast(list[Any], _normalize(index.tolist()))


def _canonical_level_metadata(index: pd.Index, name: Any) -> dict[str, Any]:
    raw_values = index.tolist()
    result: dict[str, Any] = {
        "type": type(index).__name__,
        "dtype": str(index.dtype),
        "name": _normalize(name),
        "values": _normalize(raw_values),
    }
    _add_value_observations(result, "value_observations", raw_values)
    if isinstance(index, pd.CategoricalIndex):
        raw_categories = index.categories.tolist()
        result["categories"] = _normalize(raw_categories)
        result["category_ordered"] = bool(
            cast(pd.CategoricalDtype, index.dtype).ordered
        )
        _add_value_observations(result, "category_observations", raw_categories)
    elif index.dtype == np.dtype("float64"):
        result["value_bits"] = _float64_array_bits(
            index.to_numpy(dtype="float64", copy=False)
        )
    return result


def _canonical_axis_metadata(
    index: pd.Index, prefix: str, *, collapse_default_range: bool
) -> dict[str, Any]:
    raw_values = (
        []
        if collapse_default_range and _canonical_index(index) == []
        else index.tolist()
    )
    result: dict[str, Any] = {
        prefix: _canonical_axis_values(index, collapse_default_range),
        f"{prefix}_dtype": str(index.dtype),
        f"{prefix}_type": type(index).__name__,
    }
    _add_value_observations(result, f"{prefix}_value_observations", raw_values)
    if isinstance(index, pd.MultiIndex):
        result[f"{prefix}_names"] = _normalize(list(index.names))
        result[f"{prefix}_levels"] = [
            _canonical_level_metadata(index.get_level_values(position), name)
            for position, name in enumerate(index.names)
        ]
        if prefix == "columns":
            result["columns_name"] = _normalize(index.name)
    else:
        result[f"{prefix}_name"] = _normalize(index.name)
    if isinstance(index, pd.CategoricalIndex):
        raw_categories = index.categories.tolist()
        result[f"{prefix}_categories"] = _normalize(raw_categories)
        result[f"{prefix}_category_ordered"] = bool(
            cast(pd.CategoricalDtype, index.dtype).ordered
        )
        _add_value_observations(
            result, f"{prefix}_category_observations", raw_categories
        )
    elif index.dtype == np.dtype("float64"):
        result[f"{prefix}_bits"] = _float64_array_bits(
            index.to_numpy(dtype="float64", copy=False)
        )
    return result


def _canonical_index_metadata(index: pd.Index) -> dict[str, Any]:
    return _canonical_axis_metadata(index, "index", collapse_default_range=True)


def build_argument(spec: dict[str, Any]) -> Any:
    kind = spec["kind"]
    if kind == "literal":
        return spec["value"]
    if kind == "ndarray":
        if "value_bits" in spec:
            ndarray_values = np.asarray(spec["value_bits"], dtype="uint64").view(
                "float64"
            )
        else:
            ndarray_values = np.asarray(spec["values"], dtype=spec["dtype"])
        return ndarray_values.reshape(spec["shape"])
    if kind == "float64_scalar_bits":
        return np.asarray(spec["bits"], dtype="uint64").view("float64")[()]
    if kind == "runtime_int_domain":
        return IntDomain(lo=spec.get("lo"), hi=spec.get("hi"))
    if kind == "runtime_value_domain_ctor":
        constructors = {
            "int64": valueDomainInt64,
            "float64": valueDomainFloat64,
        }
        return constructors[spec["name"]]
    if kind == "runtime_int_any":
        return IntAny()
    if kind == "ndarray_lattice_provenance":
        return ndFloat64LatticeProvenance(
            spec["k"], spec.get("linf"), spec.get("l1"), spec.get("l2")
        )
    if kind == "ndarray_storage_plain":
        return privNDArrayStoragePlain(build_argument(spec["value"]))
    if kind == "ndarray_storage_lattice_float64":
        return privNDArrayStorageLatticeFloat64(
            build_argument(spec["raw"]), build_argument(spec["provenance"])
        )
    if kind == "series":
        series_values: Any
        if "value_bits" in spec:
            series_values = np.asarray(spec["value_bits"], dtype="uint64").view(
                "float64"
            )
        else:
            series_values = spec["values"]
        if spec["dtype"] == "category":
            series_values = pd.Categorical(
                series_values,
                categories=spec["categories"],
                ordered=spec.get("category_ordered", False),
            )
        else:
            series_values = pd.array(series_values, dtype=spec["dtype"])
        return pd.Series(
            series_values,
            index=_build_index(spec, len(series_values)),
            name=spec.get("name"),
        )
    if kind == "dataframe":
        columns = pd.Index(spec["columns"], name=spec.get("columns_name"))
        frame = pd.DataFrame(
            spec["values"],
            columns=columns,
            index=_build_index(spec, len(spec["values"])),
        )
        for position, dtype in enumerate(spec["dtypes"]):
            category = spec.get("column_categories", {}).get(str(position))
            column_values: Any
            if category is None:
                column_values = frame.iloc[:, position].astype(dtype)
            else:
                column_values = pd.Categorical(
                    frame.iloc[:, position],
                    categories=category["categories"],
                    ordered=category.get("ordered", False),
                )
            frame.isetitem(position, column_values)
        return frame
    raise ValueError(f"unknown fixture argument kind {kind!r}")


def canonicalize(value: Any) -> dict[str, Any]:
    if isinstance(value, some):
        return {"kind": "option", "tag": "some", "value": _normalize(value.payload)}
    if isinstance(value, none):
        return {"kind": "option", "tag": "none"}
    if isinstance(value, IntDomain):
        return {
            "kind": "runtime_int_domain",
            "lo": _normalize(value.lo),
            "hi": _normalize(value.hi),
        }
    if isinstance(value, FloatDomain):
        return {
            "kind": "runtime_float_domain",
            "lo": _normalize(value.lo),
            "hi": _normalize(value.hi),
        }
    if isinstance(value, IntAny):
        return {"kind": "runtime_int_any"}
    if isinstance(value, (valueDomainInt64, valueDomainFloat64)):
        return {
            "kind": "runtime_value_domain",
            "class": type(value).__name__,
            "spec": canonicalize(value.spec),
        }
    if isinstance(value, ndFloat64LatticeProvenance):
        return {
            "kind": "ndarray_lattice_provenance",
            "k": value.k,
            "linf": canonicalize(value.linf),
            "l1": canonicalize(value.l1),
            "l2": canonicalize(value.l2),
        }
    if isinstance(value, privNDArrayStoragePlain):
        return {
            "kind": "ndarray_storage",
            "variant": "plain",
            "value": canonicalize(value.value),
        }
    if isinstance(value, privNDArrayStorageLatticeFloat64):
        return {
            "kind": "ndarray_storage",
            "variant": "lattice_float64",
            "raw": canonicalize(value.raw),
            "provenance": canonicalize(value.provenance),
        }
    if isinstance(value, pd.Index):
        index_result: dict[str, Any] = {"kind": "index"}
        index_result.update(
            _canonical_axis_metadata(
                value, "index", collapse_default_range=False
            )
        )
        return index_result
    if isinstance(value, pd.Series):
        raw_values = value.astype(object).tolist()
        series_result: dict[str, Any] = {
            "kind": "series",
            "values": _normalize(raw_values),
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "name": _normalize(value.name),
            "nullable": bool(value.isna().any()),
        }
        _add_value_observations(series_result, "value_observations", raw_values)
        series_result.update(_canonical_index_metadata(value.index))
        if isinstance(value.dtype, pd.CategoricalDtype):
            raw_categories = value.cat.categories.tolist()
            series_result["categories"] = _normalize(raw_categories)
            series_result["category_ordered"] = bool(value.cat.ordered)
            _add_value_observations(
                series_result, "category_observations", raw_categories
            )
        if value.dtype == np.dtype("float64"):
            series_result["value_bits"] = _float64_array_bits(
                value.to_numpy(dtype="float64")
            )
        return series_result
    if isinstance(value, pd.DataFrame):
        raw_values = value.to_numpy(dtype=object).tolist()
        categories = {
            str(position): {
                "values": _normalize(value.iloc[:, position].cat.categories.tolist()),
                "ordered": bool(value.iloc[:, position].cat.ordered),
            }
            for position in range(value.shape[1])
            if isinstance(value.iloc[:, position].dtype, pd.CategoricalDtype)
        }
        frame_result: dict[str, Any] = {
            "kind": "dataframe",
            "values": _normalize(raw_values),
            "dtypes": [str(dtype) for dtype in value.dtypes],
            "shape": list(value.shape),
            "nullable": [
                bool(value.iloc[:, i].isna().any()) for i in range(value.shape[1])
            ],
            "categories": categories,
        }
        _add_value_observations(frame_result, "value_observations", raw_values)
        column_value_bits = {
            str(position): _float64_array_bits(
                value.iloc[:, position].to_numpy(dtype="float64", copy=False)
            )
            for position, dtype in enumerate(value.dtypes)
            if dtype == np.dtype("float64")
        }
        if column_value_bits:
            frame_result["column_value_bits"] = column_value_bits
        frame_result.update(
            _canonical_axis_metadata(
                value.columns, "columns", collapse_default_range=False
            )
        )
        frame_result.update(_canonical_index_metadata(value.index))
        return frame_result
    if isinstance(value, np.ndarray):
        ndarray_result: dict[str, Any] = {
            "kind": "ndarray",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
        }
        # Lean RawNDArray stores one row-major flat buffer; shape is checked
        # independently, including scalar and zero-size axes. Float64 uses
        # bits so NaN operand selection and signed-zero behavior are observable.
        if value.dtype == np.dtype("float64"):
            ndarray_result["value_bits"] = [
                int(bits) for bits in value.reshape(-1).view("uint64").tolist()
            ]
        else:
            ndarray_result["values"] = _normalize(value.reshape(-1).tolist())
        return ndarray_result
    if isinstance(value, (float, np.floating)):
        bits = _float64_bits(value)
        if math.isnan(float(value)):
            return {"kind": "float64_scalar", "is_nan": True, "bits": bits}
        return {
            "kind": "float64_scalar",
            "bits": bits,
        }
    normalized = _normalize(value)
    result = {
        "kind": "scalar",
        "value": normalized,
        "python_type": type(normalized).__name__,
    }
    _add_value_observations(result, "value_observation", value)
    return result


def render_expression(boundary: Boundary, argument_count: int) -> str:
    if boundary.kind == "python_prim_inline":
        return re.sub(
            r"\{(\d+)\}",
            lambda match: f"__args[{int(match.group(1))}]",
            boundary.operation,
        )
    if boundary.kind == "python_prim":
        return f"{boundary.operation}(*__args)"
    if boundary.kind == "python_prim_method":
        if argument_count == 0:
            raise ValueError(f"method primitive {boundary.declaration} has no receiver")
        return f"__args[-1].{boundary.operation}(*__args[:-1])"
    if boundary.kind == "python_prim_infix":
        if argument_count != 2:
            raise ValueError(
                f"infix primitive {boundary.declaration} needs two arguments"
            )
        return f"(__args[0] {boundary.operation} __args[1])"
    raise AssertionError(boundary.kind)


def execute_boundary(boundary: Boundary, args: list[Any]) -> Any:
    expression = render_expression(boundary, len(args))
    namespace = {
        "math": math,
        "np": np,
        "pd": pd,
        "__args": args,
        "floatInterval": floatInterval,
        "interval": interval,
        "none": none,
        "some": some,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        if boundary.eval_context is None:
            return eval(expression, namespace)
        else:
            context = eval(boundary.eval_context, namespace)
            with context:
                return eval(expression, namespace)


def _resolve_step_argument(
    spec: dict[str, Any], inputs: list[Any], bindings: dict[str, Any]
) -> Any:
    if "input" in spec:
        return inputs[spec["input"]]
    if "binding" in spec:
        return bindings[spec["binding"]]
    return build_argument(spec)


def execute_case(
    case: dict[str, Any], boundaries: dict[str, Boundary]
) -> dict[str, Any]:
    try:
        value: Any = None
        if "steps" not in case:
            boundary = boundaries[case["declaration"]]
            args = [build_argument(spec) for spec in case["args"]]
            value = execute_boundary(boundary, args)
        else:
            inputs = [build_argument(spec) for spec in case["inputs"]]
            bindings: dict[str, Any] = {}
            for step in case["steps"]:
                boundary = boundaries[step["declaration"]]
                args = [
                    _resolve_step_argument(spec, inputs, bindings)
                    for spec in step["args"]
                ]
                value = execute_boundary(boundary, args)
                if binding := step.get("bind"):
                    bindings[binding] = value
    except Exception as error:  # The fixture contract compares the exact error class.
        return {"status": "error", "error_type": type(error).__name__}
    return {"status": "ok", "result": canonicalize(value)}


_SCHEMA_V1_OPTIONAL_OBSERVATION_FIELDS = frozenset(
    {
        "category_observations",
        "column_value_bits",
        "columns_bits",
        "columns_categories",
        "columns_category_observations",
        "columns_category_ordered",
        "columns_levels",
        "columns_names",
        "columns_type",
        "columns_value_observations",
        "index_category_observations",
        "index_levels",
        "index_type",
        "index_value_observations",
        "value_observation",
        "value_observations",
    }
)


def _project_schema_v1_observations(actual: Any, expected: Any) -> Any:
    """Keep schema-v1 fixture documents valid while allowing strict opt-in."""
    if isinstance(actual, dict) and isinstance(expected, dict):
        projected: dict[str, Any] = {}
        for key, value in actual.items():
            if key in _SCHEMA_V1_OPTIONAL_OBSERVATION_FIELDS and key not in expected:
                continue
            if (
                key == "bits"
                and actual.get("kind") == "float64_scalar"
                and actual.get("is_nan") is True
                and key not in expected
            ):
                continue
            projected[key] = _project_schema_v1_observations(value, expected.get(key))
        return projected
    if isinstance(actual, list) and isinstance(expected, list):
        return [
            _project_schema_v1_observations(value, expected[position])
            if position < len(expected)
            else value
            for position, value in enumerate(actual)
        ]
    return actual


def check_fixture_document(
    document: dict[str, Any], boundaries: dict[str, Boundary]
) -> list[str]:
    if document.get("schema_version") != 1:
        return [f"unsupported fixture schema {document.get('schema_version')!r}"]
    errors: list[str] = []
    seen: set[str] = set()
    for case in document.get("cases", []):
        case_id = case["id"]
        if case_id in seen:
            errors.append(f"duplicate fixture id: {case_id}")
            continue
        seen.add(case_id)
        declarations = (
            [step["declaration"] for step in case["steps"]]
            if "steps" in case
            else [case["declaration"]]
        )
        missing = [
            declaration for declaration in declarations if declaration not in boundaries
        ]
        if missing:
            errors.append(
                f"{case_id}: declarations are absent from environment inventory: {missing!r}"
            )
            continue
        mode = case.get("mode", "parity")
        if mode not in {"parity", "contract_rejection", "backend_error"}:
            errors.append(f"{case_id}: unsupported fixture mode {mode!r}")
            continue
        if mode == "parity" and case.get("admitted") is not True:
            errors.append(
                f"{case_id}: parity input must carry an explicit Lean admission assertion"
            )
            continue
        if (
            mode in {"contract_rejection", "backend_error"}
            and case.get("admitted") is not False
        ):
            errors.append(
                f"{case_id}: rejected input must fail its Lean admission check"
            )
            continue
        if mode == "contract_rejection":
            continue
        if (
            mode == "backend_error"
            and case.get("expected", {}).get("status") != "error"
        ):
            errors.append(f"{case_id}: backend_error requires an expected error result")
            continue
        actual = execute_case(case, boundaries)
        comparison_actual = _project_schema_v1_observations(actual, case["expected"])
        if comparison_actual != case["expected"]:
            errors.append(
                f"{case_id}: expected {case['expected']!r}, emitted Python produced {actual!r}"
            )
    return errors


def load_fixture_document(path: Path) -> dict[str, Any]:
    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key in primitive fixture: {key!r}")
            result[key] = value
        return result

    return cast(
        dict[str, Any],
        json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_keys,
        ),
    )
