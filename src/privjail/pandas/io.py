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

import builtins
import json
import math
from pathlib import Path
from typing import Any

import egrpc
from egrpc.grpc_interface import remote_connected
import pandas as pd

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
from ..unit import row, user
from .dataframe import PrivDataFrame
from .domain import (
    FloatSpec,
    IntSpec,
    ValueDomain,
    any as anyDomain,
    bool as boolDomain,
    boolCategorical,
    float64,
    floatInterval,
    floatRange,
    int64,
    intCategorical,
    interval,
    intRange,
    nullableBool,
    nullableFloat64,
    nullableInt64,
    nullableString,
    string,
    stringCategorical,
    check_dataframe_domain,
)


def _fresh_load_accountant_name(base: str) -> str:
    # Multiple local/egrpc reads can reuse the same filepath in one process,
    # while root accountant names must be unique.
    if not any(acc._root_name == base for acc in Accountant.accountant_registry):
        return base
    i = 1
    while True:
        candidate = f"{base}#{i}"
        if not any(acc._root_name == candidate for acc in Accountant.accountant_registry):
            return candidate
        i += 1


def _column_schema(schema: dict[str, Any], col: str) -> dict[str, Any]:
    # Keep the legacy per-column lookup and also accept the
    # {"columns": {...}} wrapper used by newer schemas.
    columns = schema.get("columns")
    if isinstance(columns, dict):
        entry = columns.get(col, {})
    else:
        entry = schema.get(col, {})
    if not isinstance(entry, dict):
        raise ValueError(f"schema for column {col!r} must be an object")
    # Older schemas used `dtype`; legacy privjail schemas use `type`.
    if "type" not in entry and "dtype" in entry:
        entry = dict(entry)
        entry["type"] = "category" if "categories" in entry else entry["dtype"]
    return entry


def normalize_column_schema(col_schema: dict[str, Any]) -> dict[str, Any]:
    # Copy-first port of src/privjail/pandas/domain.py:normalize_column_schema.
    if "type" not in col_schema:
        raise ValueError("Column schema must have the 'type' field.")

    col_type = col_schema["type"]
    new_col_schema = dict(
        type=col_type,
        na_value=col_schema.get("na_value", ""),
        nullable=col_type in ["Int64", "Float64"] or "na_value" in col_schema,
    )

    if col_type in ["int64", "Int64", "float64", "Float64"]:
        if "range" not in col_schema:
            new_col_schema["range"] = [None, None]

        else:
            integer = col_type in ["int64", "Int64"]

            def valid_endpoint(value: object) -> bool:
                if value is None:
                    return True
                if isinstance(value, bool):
                    return False
                if integer:
                    return isinstance(value, int)
                return isinstance(value, (int, float)) and math.isfinite(float(value))

            if (
                not isinstance(col_schema["range"], list)
                or len(col_schema["range"]) != 2
                or not valid_endpoint(col_schema["range"][0])
                or not valid_endpoint(col_schema["range"][1])
                or (
                    col_schema["range"][0] is not None
                    and col_schema["range"][1] is not None
                    and col_schema["range"][0] > col_schema["range"][1]
                )
            ):
                expected = "integer" if integer else "finite number"
                raise ValueError(
                    "The 'range' field must be in the form [a, b], "
                    f"where a and b is a {expected} or null."
                )

            new_col_schema["range"] = col_schema["range"]

    elif col_type == "category":
        if "categories" not in col_schema:
            raise ValueError(
                "Please specify the 'categories' field for the column of type 'category'."
            )

        categories = col_schema["categories"]
        if not isinstance(categories, list):
            raise ValueError("The 'categories' field must be a list.")

        if len(categories) == 0:
            raise ValueError("The 'categories' list must have at least one element.")

        first_type = type(categories[0])
        # Bool categorical columns are Lean-backed too.
        if first_type not in (str, int, builtins.bool):
            raise ValueError("Categories must be strings, integers, or booleans.")

        if not builtins.all(isinstance(x, first_type) for x in categories):
            raise ValueError("All categories must have the same type.")

        new_col_schema["categories"] = categories

    elif col_type == "string":
        pass

    else:
        raise ValueError(f"Type '{col_type}' is not supported for dataframe column types.")

    return new_col_schema


def apply_column_schema(
    ser: pd.Series[Any], col_schema: dict[str, Any], col_name: str
) -> pd.Series[Any]:
    # Copy-first port of src/privjail/pandas/domain.py:apply_column_schema.
    ser = ser.replace(col_schema["na_value"], None)

    if col_schema["type"] == "int64":
        try:
            return ser.astype("int64")
        except pd.errors.IntCastingNaNError:
            raise ValueError(
                f"Column '{col_name}' may include NaN or inf values. "
                "Consider specifying 'Int64' for the column type."
            )

    elif col_schema["type"] == "category":
        category_dtype = pd.api.types.CategoricalDtype(categories=col_schema["categories"])
        return ser.astype(category_dtype)

    elif col_schema["type"] == "Int64":
        return ser.astype("Int64")

    elif col_schema["type"] == "Float64":
        return ser.astype("Float64")

    else:
        return ser.astype(col_schema["type"])


def column_schema2domain(col_schema: dict[str, Any]) -> ValueDomain:
    # Copy-first port of src/privjail/pandas/domain.py:column_schema2domain,
    # adapted to Lean-backed ValueDomain constructors.
    col_type = col_schema["type"]

    if col_type in ["int64", "Int64"]:
        lo, hi = col_schema["range"]
        payload: IntSpec
        if lo is None or hi is None:
            payload = anyDomain()
        else:
            payload = intRange(interval(int(lo), int(hi)))
        if col_type == "Int64":
            return nullableInt64(payload)
        return int64(payload)

    elif col_type in ["float64", "Float64"]:
        lo, hi = col_schema["range"]
        float_payload: FloatSpec
        if lo is None or hi is None:
            float_payload = anyDomain()
        else:
            float_payload = floatRange(floatInterval(float(lo), float(hi)))
        if col_type == "Float64":
            return nullableFloat64(float_payload)
        return float64(float_payload)

    elif col_type == "category":
        categories = col_schema["categories"]
        first = categories[0]
        if isinstance(first, str):
            if col_schema.get("nullable", False):
                return nullableString(stringCategorical(categories))
            return string(stringCategorical(categories))
        # Bool categories are represented by the bool Lean domain, not by
        # legacy CategoryDomain.
        if isinstance(first, builtins.bool):
            if col_schema.get("nullable", False):
                return nullableBool(boolCategorical(categories))
            return boolDomain(boolCategorical(categories))
        if col_schema.get("nullable", False):
            return nullableInt64(intCategorical(categories))
        return int64(intCategorical(categories))

    elif col_type == "string":
        # Legacy StrDomain maps to the polymorphic `any` spec carried by
        # the string Lean domain.
        if col_schema.get("nullable", False):
            return nullableString(anyDomain())
        return string(anyDomain())

    else:
        raise RuntimeError


def _unit_from_schema(schema: dict[str, Any], columns: list[str]) -> row | user:
    # Legacy read_csv stored a user_key column name; the current schema
    # stores a row/user unit with a column index and max frequency.
    schema_unit = schema.get("unit")
    if schema_unit is not None and schema_unit != "row":
        raise ValueError("DataFrame schema unit must be 'row' or use one user_key column")
    user_specs: list[tuple[int, int | None]] = []
    for i, col in enumerate(columns):
        spec = _column_schema(schema, col)
        user_key = spec.get("user_key", False)
        if not isinstance(user_key, bool):
            raise ValueError("DataFrame schema user_key must be boolean")
        if "maxFreq" in spec and not user_key:
            raise ValueError("DataFrame schema maxFreq requires user_key: true")
        if user_key:
            max_freq = spec.get("maxFreq")
            if max_freq is not None and (
                isinstance(max_freq, bool)
                or not isinstance(max_freq, int)
                or max_freq < 0
            ):
                raise ValueError("DataFrame schema maxFreq must be a nonnegative integer")
            user_specs.append((i, max_freq))
    if len(user_specs) > 1:
        raise ValueError("DataFrame schema may declare at most one user_key column")
    if schema_unit == "row" and user_specs:
        raise ValueError("DataFrame schema cannot combine unit: row with a user_key")
    if user_specs:
        key, max_freq = user_specs[0]
        return user(key, max_freq)
    return row()


def _schema_max_records(schema: dict[str, Any], actual_records: int) -> none | some[int]:
    raw = schema.get("maxRecords")
    if raw is None:
        return none()
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError("DataFrame schema maxRecords must be a nonnegative integer")
    if actual_records > raw:
        raise ValueError("loaded DataFrame exceeds maxRecords limit")
    return some(raw)


def _schema_bound(schema: dict[str, Any]) -> int:
    raw = schema.get("bound", 1)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError("DataFrame schema bound must be a nonnegative integer")
    return int(raw)


def _load_dataframe_payload(
    filepath: str | Path,
    schema_path: str | Path | None,
    *,
    shuffle: bool,
    require_explicit_schema: bool,
) -> tuple[pd.DataFrame, list[ValueDomain], row | user, int, none | some[int]]:
    df = pd.read_csv(filepath)
    if not df.columns.is_unique:
        raise ValueError("DataFrame columns must be unique")
    if shuffle:
        # Owner-controlled input shuffle is the compatibility point for
        # examples that bound each user's contribution with groupby().head().
        df = df.sample(frac=1)

    schema: dict[str, Any] = {}
    if schema_path is not None:
        schema = json.loads(Path(schema_path).read_text())
        if not isinstance(schema, dict):
            raise ValueError("DataFrame schema must be an object")
    elif require_explicit_schema:
        raise ValueError("registered DataFrame datasets require a schema")
    if require_explicit_schema and "bound" not in schema:
        raise ValueError("registered DataFrame schemas must declare bound")

    normalized_schemas: list[tuple[str, dict[str, Any]]] = []
    for col in df.columns:
        if not isinstance(col, str):
            raise ValueError("Column name must be a string.")
        spec = _column_schema(schema, col)
        if "type" not in spec:
            if require_explicit_schema:
                raise ValueError(
                    f"registered DataFrame schema must declare the type of column {col!r}"
                )
            spec = dict(type="string" if df.dtypes[col] == "object" else str(df.dtypes[col]))
        col_schema = normalize_column_schema(spec)
        df[col] = df[col].replace(col_schema["na_value"], None)
        normalized_schemas.append((col, col_schema))

    domains: list[ValueDomain] = []
    for col, col_schema in normalized_schemas:
        df[col] = apply_column_schema(df[col], col_schema, col)
        domains.append(column_schema2domain(col_schema))

    # DomainValid is an ingress assumption in the verified model.  Validate
    # every owner-declared range, category, dtype, and nullability fact before
    # the value can be registered or returned as a private term.
    check_dataframe_domain(df, domains)

    unit_value = _unit_from_schema(schema, list(df.columns))
    if isinstance(unit_value, user) and unit_value.maxFreq is not None:
        counts = df.iloc[:, unit_value.keyCol].value_counts(dropna=True)
        observed_max = 0 if counts.empty else int(counts.max())
        if observed_max > unit_value.maxFreq:
            raise ValueError("loaded DataFrame violates user-key maxFreq limit")

    return (
        df,
        domains,
        unit_value,
        _schema_bound(schema),
        _schema_max_records(schema, len(df)),
    )


def _read_csv_core(
    filepath: str | Path,
    schema_path: str | Path | None = None,
    *,
    accountant: str | None = "approx",
    budget_limit: BudgetType | None = None,
    shuffle: bool = False,
    root_accountant: Accountant[Any] | None = None,
    require_explicit_schema: bool = False,
) -> PrivDataFrame:
    df, domains, unit, bound, max_records = _load_dataframe_payload(
        filepath,
        schema_path,
        shuffle=shuffle,
        require_explicit_schema=require_explicit_schema,
    )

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
        acc.set_as_root(name=_fresh_load_accountant_name(str(filepath)))
    else:
        acc = root_accountant

    align = runtime.counter
    runtime.counter += 1
    return PrivDataFrame(
        value=df.copy(),
        domain=domains,
        align=align,
        bound=bound,
        unit=unit,
        maxRecords=max_records,
        accountant=acc,
    )


def validate_registered_dataframe(policy: DatasetPolicy) -> None:
    _load_dataframe_payload(
        policy.data_path,
        policy.schema_path,
        shuffle=bool(policy.options.get("shuffle", False)),
        require_explicit_schema=True,
    )


@egrpc.function
def _read_registered_csv(request_path: str) -> PrivDataFrame:
    policy = registered_dataset(request_path, "dataframe")
    return _read_csv_core(
        policy.data_path,
        policy.schema_path,
        shuffle=bool(policy.options.get("shuffle", False)),
        root_accountant=registered_root(policy),
        require_explicit_schema=True,
    )


def read_csv(
    filepath: str | Path,
    schema_path: str | Path | None = None,
    *,
    accountant: str | None = "approx",
    budget_limit: BudgetType | None = None,
    shuffle: bool = False,
) -> PrivDataFrame:
    if remote_connected() or client_mounts_active():
        # The file must be listed in the owner's privjail.json under a mounted
        # root (see privjail.datapath).  All other arguments are deliberately
        # kept client-side and cannot alter owner schema, loader options,
        # accountant family, or budget policy.
        return _read_registered_csv(to_request_path(str(filepath)))
    if accountant is None:
        raise ValueError("read_csv requires an accountant name")
    return _read_csv_core(
        filepath,
        schema_path,
        accountant=accountant,
        budget_limit=budget_limit,
        shuffle=shuffle,
    )
