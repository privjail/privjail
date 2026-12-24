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

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import egrpc
from egrpc.grpc_interface import remote_connected
import numpy as np
import numpy.typing as npt

from ..accountants import (
    Accountant,
    ApproxDPAccountant,
    BudgetType,
    PureDPAccountant,
)
from .. import runtime
from ..datapath import client_mounts_active, to_request_path
from ..dataset_registry import DatasetPolicy, registered_dataset, registered_root
from ..runtime import none, some
from ..shape import PrivDim, record, shapeFixed
from .array import PrivNDArray
from .domain import (
    check_ndarray_domain,
    ndDomainFloat64,
    ndDomainInt64,
    ndDomainUInt64,
)


@dataclass(frozen=True)
class _PublicArrayPayload:
    value: Any


@dataclass(frozen=True)
class _PrivateArrayPayload:
    value: npt.NDArray[Any]
    pshape: list[PrivDim]
    domain: Any
    max_records: none | some[int]
    bound: int
    alignment_signature: str | None


def _fresh_load_accountant_name(base: str) -> str:
    """Choose a stable root name, adding a suffix for long-lived egrpc servers."""
    if not any(acc._root_name == base for acc in Accountant.accountant_registry):
        return base
    i = 1
    while True:
        candidate = f"{base}#{i}"
        if not any(acc._root_name == candidate for acc in Accountant.accountant_registry):
            return candidate
        i += 1


def _pshape_from_schema(shape: list[Any], runtime_shape: tuple[int, ...]) -> list[PrivDim]:
    if len(shape) != len(runtime_shape):
        raise ValueError("schema shape rank does not match loaded ndarray")
    out: list[PrivDim] = []
    for spec, actual in zip(shape, runtime_shape, strict=True):
        if spec is None:
            out.append(record())
        else:
            if isinstance(spec, bool) or not isinstance(spec, int) or spec < 0:
                raise ValueError("schema fixed shape dimensions must be nonnegative integers")
            n = spec
            if n != int(actual):
                raise ValueError("schema fixed shape dimension does not match loaded ndarray")
            out.append(shapeFixed(n))
    if sum(isinstance(dim, record) for dim in out) != 1:
        raise ValueError("PrivNDArray schema must contain exactly one null record axis")
    return out


def _optional_nat_bound(schema: dict[str, Any], name: str) -> int | None:
    if name not in schema:
        return None
    value = schema[name]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"ndarray schema {name} must be a nonnegative integer")
    return int(value)


def _domain_from_schema(dtype: str, schema: dict[str, Any]) -> Any:
    if dtype in {"int64", "int32", "int16", "int8", "uint8"}:
        linf = _optional_nat_bound(schema, "linf")
        if "value_range" in schema:
            value_range = schema["value_range"]
            if (
                not isinstance(value_range, list)
                or len(value_range) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) for v in value_range)
                or value_range[0] > value_range[1]
            ):
                raise ValueError("integer ndarray value_range must be [lo, hi] integers")
            if linf is None:
                lo, hi = value_range
                linf = max(abs(lo), abs(hi))
        return ndDomainInt64(
            linf=linf,
            l1=_optional_nat_bound(schema, "l1"),
            l2=_optional_nat_bound(schema, "l2"),
        )
    if dtype == "uint64":
        return ndDomainUInt64(linf=_optional_nat_bound(schema, "linf"))
    if dtype in {"float64", "float32"}:
        def optional_bound(name: str) -> float | None:
            if name not in schema:
                return None
            raw = schema[name]
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(
                    f"float64 schema {name} must be a nonnegative finite number"
                )
            bound = float(raw)
            if bound < 0.0 or not np.isfinite(bound):
                raise ValueError(f"float64 schema {name} must be a nonnegative finite bound")
            return bound

        finite = schema.get("finite", False)
        if not isinstance(finite, bool):
            raise ValueError("float64 schema finite must be boolean")
        return ndDomainFloat64(
            finite=finite,
            linf=optional_bound("linf"),
            l1=optional_bound("l1"),
            l2=optional_bound("l2"),
        )
    raise ValueError(f"unsupported PrivNDArray schema dtype: {dtype}")


def _coerce_value(dtype: str, raw: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    if dtype in {"int64", "int32", "int16", "int8", "uint8"}:
        return np.asarray(raw, dtype="int64")
    if dtype == "uint64":
        return np.asarray(raw, dtype="uint64")
    if dtype in {"float64", "float32"}:
        return np.asarray(raw, dtype="float64")
    raise ValueError(f"unsupported PrivNDArray schema dtype: {dtype}")


def _schema_max_records(
    entry: dict[str, Any], actual_records: int, name: str
) -> none | some[int]:
    raw = entry.get("maxRecords")
    if raw is None:
        return none()
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"ndarray schema maxRecords for {name!r} must be nonnegative")
    if actual_records > raw:
        raise ValueError(f"loaded ndarray {name!r} exceeds maxRecords limit")
    return some(raw)


def _schema_bound(entry: dict[str, Any], name: str) -> int:
    raw = entry.get("bound", 1)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"ndarray schema bound for {name!r} must be nonnegative")
    return int(raw)


def _load_ndarray_payloads(
    file: str | Path,
    schema_path: str | Path | None,
    *,
    require_explicit_schema: bool,
) -> list[tuple[str, _PublicArrayPayload | _PrivateArrayPayload]]:
    schema: dict[str, Any] = {}
    if schema_path is not None:
        schema = json.loads(Path(schema_path).read_text())
        if not isinstance(schema, dict):
            raise ValueError("NDArray schema must be an object")
    elif require_explicit_schema:
        raise ValueError("registered NDArray datasets require a schema")

    payloads: list[tuple[str, _PublicArrayPayload | _PrivateArrayPayload]] = []
    signature_record_counts: dict[str, int] = {}
    with np.load(file) as data:
        for name in data.files:
            raw_entry = schema.get(name)
            if raw_entry is None:
                if require_explicit_schema:
                    raise ValueError(
                        f"registered NDArray schema must declare array {name!r}"
                    )
                entry: dict[str, Any] = {}
            elif not isinstance(raw_entry, dict):
                raise ValueError(f"NDArray schema entry {name!r} must be an object")
            else:
                entry = raw_entry

            raw = np.asarray(data[name])
            public = entry.get("public", False)
            if not isinstance(public, bool):
                raise ValueError(f"NDArray schema public for {name!r} must be boolean")
            if public:
                schema_dtype = entry.get("dtype")
                if schema_dtype is not None and not isinstance(schema_dtype, str):
                    raise ValueError(f"NDArray schema dtype for {name!r} must be a string")
                if schema_dtype is not None and np.dtype(schema_dtype) != raw.dtype:
                    raise ValueError(
                        f"dtype mismatch for {name!r}: schema={schema_dtype}, actual={raw.dtype}"
                    )
                payloads.append((
                    name,
                    _PublicArrayPayload(
                        raw.item() if getattr(raw, "shape", None) == () else raw.copy()
                    ),
                ))
                continue

            if require_explicit_schema and "dtype" not in entry:
                raise ValueError(
                    f"registered NDArray schema must declare dtype for {name!r}"
                )
            if require_explicit_schema and "bound" not in entry:
                raise ValueError(
                    f"registered NDArray schema must declare bound for {name!r}"
                )
            raw_dtype = entry.get("dtype", str(raw.dtype))
            if not isinstance(raw_dtype, str):
                raise ValueError(f"NDArray schema dtype for {name!r} must be a string")
            dtype = raw_dtype
            schema_dtype = entry.get("dtype")
            if schema_dtype is not None and np.dtype(schema_dtype) != raw.dtype:
                raise ValueError(
                    f"dtype mismatch for {name!r}: schema={schema_dtype}, actual={raw.dtype}"
                )
            value = _coerce_value(dtype, raw)
            shape = entry.get("shape")
            if shape is None:
                if require_explicit_schema:
                    raise ValueError(
                        f"registered NDArray schema must declare shape for {name!r}"
                    )
                shape = [None, *list(value.shape[1:])]
            elif not isinstance(shape, list):
                raise ValueError(f"NDArray schema shape for {name!r} must be a list")
            pshape = _pshape_from_schema(list(shape), value.shape)
            record_axis = next(i for i, dim in enumerate(pshape) if isinstance(dim, record))
            domain = _domain_from_schema(dtype, entry)
            # Integer norm metadata is proof-bearing in DomainValid, so check
            # it exactly along the declared record axis using Python integers.
            # This also avoids np.abs(INT64_MIN) overflow for linf validation.
            check_ndarray_domain(value, domain, record_axis=record_axis)
            align_sig = entry.get("alignment_signature")
            if align_sig is not None and not isinstance(align_sig, str):
                raise ValueError("NDArray alignment_signature must be a string")
            record_count = int(value.shape[record_axis])
            if align_sig is not None:
                previous_count = signature_record_counts.setdefault(
                    align_sig, record_count
                )
                if previous_count != record_count:
                    raise ValueError(
                        "ndarrays sharing an alignment_signature must have equal "
                        "record-axis lengths"
                    )
            payloads.append((
                name,
                _PrivateArrayPayload(
                    value=value,
                    pshape=pshape,
                    domain=domain,
                    max_records=_schema_max_records(
                        entry, record_count, name
                    ),
                    bound=_schema_bound(entry, name),
                    alignment_signature=align_sig,
                ),
            ))
    return payloads


def _load_core(
    file: str | Path,
    schema_path: str | Path | None = None,
    *,
    accountant: str | None = "approx",
    budget_limit: BudgetType | None = None,
    root_accountant: Accountant[Any] | None = None,
    require_explicit_schema: bool = False,
) -> dict[str, PrivNDArray | npt.NDArray[Any] | int | float]:
    if root_accountant is None:
        acc: Accountant[Any]
        if accountant == "pure":
            acc = PureDPAccountant(
                budget_limit=PureDPAccountant.normalize_budget(budget_limit)
            )
        elif accountant == "approx":
            acc = ApproxDPAccountant(
                budget_limit=ApproxDPAccountant.normalize_budget(budget_limit)
            )
        else:
            raise ValueError(f"Unknown accountant: '{accountant}'")
        acc.set_as_root(name=_fresh_load_accountant_name(str(file)))
    else:
        acc = root_accountant

    out: dict[str, PrivNDArray | npt.NDArray[Any] | int | float] = {}
    signature_map: dict[str, int] = {}
    for name, payload in _load_ndarray_payloads(
        file,
        schema_path,
        require_explicit_schema=require_explicit_schema,
    ):
        if isinstance(payload, _PublicArrayPayload):
            out[name] = payload.value
            continue
        value = payload.value
        pshape = payload.pshape
        domain = payload.domain
        max_records = payload.max_records
        bound = payload.bound
        align_sig = payload.alignment_signature
        if align_sig is not None:
            if align_sig not in signature_map:
                signature_map[align_sig] = runtime.counter
                runtime.counter += 1
            align = signature_map[align_sig]
        else:
            align = runtime.counter
            runtime.counter += 1
        out[name] = PrivNDArray(
            value=value,
            pshape=pshape,
            align=align,
            bound=bound,
            domain=domain,
            maxRecords=max_records,
            accountant=acc,
        )
    return out


def validate_registered_ndarray(policy: DatasetPolicy) -> None:
    _load_ndarray_payloads(
        policy.data_path,
        policy.schema_path,
        require_explicit_schema=True,
    )


@egrpc.function
def _load_registered_ndarray(
    request_path: str,
) -> dict[str, PrivNDArray | npt.NDArray[Any] | int | float]:
    policy = registered_dataset(request_path, "ndarray")
    return _load_core(
        policy.data_path,
        policy.schema_path,
        root_accountant=registered_root(policy),
        require_explicit_schema=True,
    )


def load(
    file: str | Path,
    schema_path: str | Path | None = None,
    *,
    accountant: str | None = "approx",
    budget_limit: BudgetType | None = None,
) -> dict[str, PrivNDArray | npt.NDArray[Any] | int | float]:
    if remote_connected() or client_mounts_active():
        # As in read_csv, owner policy decides everything but the path.
        return _load_registered_ndarray(to_request_path(str(file)))
    if accountant is None:
        raise ValueError("load requires an accountant name")
    return _load_core(
        file,
        schema_path,
        accountant=accountant,
        budget_limit=budget_limit,
    )
