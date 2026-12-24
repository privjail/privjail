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

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from test.primitive_audit import Boundary
from test.primitive_parity import (
    build_argument,
    canonicalize,
    check_fixture_document,
    load_fixture_document,
)


def float64_from_bits(bits: int) -> np.float64:
    return np.asarray(bits, dtype="uint64").view("float64")[()]


def test_fixture_loader_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    fixture = tmp_path / "duplicate.json"
    fixture.write_text(
        '{"schema_version": 1, "cases": [], "cases": []}', encoding="utf-8"
    )

    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_fixture_document(fixture)


@pytest.mark.parametrize("kind", ["series", "dataframe"])
def test_float64_index_bits_round_trip_signed_zero_and_nan_payloads(kind: str) -> None:
    bits = [
        0x0000000000000000,
        0x8000000000000000,
        0x7FF8000000000042,
        0xFFF80000000000A5,
    ]
    common = {
        "index": [0.0, -0.0, None, None],
        "index_bits": bits,
        "index_dtype": "float64",
        "index_name": "sample",
    }
    spec: dict[str, Any]
    if kind == "series":
        spec = common | {
            "kind": "series",
            "values": [1, 2, 3, 4],
            "dtype": "int64",
            "name": "value",
        }
    else:
        spec = common | {
            "kind": "dataframe",
            "values": [[1], [2], [3], [4]],
            "columns": ["value"],
            "dtypes": ["int64"],
        }

    result = canonicalize(build_argument(spec))

    assert result["index"] == [0.0, -0.0, None, None]
    assert result["index_bits"] == bits
    assert result["index_dtype"] == "float64"
    assert result["index_name"] == "sample"


@pytest.mark.parametrize(
    "spec",
    [
        {
            "kind": "series",
            "values": [10, 20, 30],
            "dtype": "int64",
            "index": ["b", "a", "b"],
            "index_dtype": "category",
            "index_name": "key",
            "index_categories": ["b", "a", "unused"],
            "index_category_ordered": True,
            "name": "value",
        },
        {
            "kind": "dataframe",
            "values": [[10], [20], [30]],
            "columns": ["value"],
            "dtypes": ["int64"],
            "index": ["b", "a", "b"],
            "index_dtype": "category",
            "index_name": "key",
            "index_categories": ["b", "a", "unused"],
            "index_category_ordered": True,
        },
    ],
)
def test_categorical_index_metadata_round_trip(spec: dict[str, Any]) -> None:
    result = canonicalize(build_argument(spec))

    assert result["index"] == ["b", "a", "b"]
    assert result["index_dtype"] == "category"
    assert result["index_name"] == "key"
    assert result["index_categories"] == ["b", "a", "unused"]
    assert result["index_category_ordered"] is True


def test_multiindex_names_round_trip() -> None:
    spec = {
        "kind": "series",
        "values": [10, 20, 30],
        "dtype": "int64",
        "index": [["b", "y"], ["a", "x"], ["b", "x"]],
        "index_dtype": "object",
        "index_names": ["left", "right"],
        "name": "size",
    }

    result = canonicalize(build_argument(spec))

    assert result["index"] == [["b", "y"], ["a", "x"], ["b", "x"]]
    assert result["index_dtype"] == "object"
    assert result["index_names"] == ["left", "right"]
    assert "index_name" not in result


def test_legacy_empty_index_still_round_trips_as_range_index_sentinel() -> None:
    spec = {
        "kind": "series",
        "values": [1, 2],
        "dtype": "int64",
        "index": [],
        "index_dtype": "int64",
        "index_name": None,
        "name": None,
    }

    result = canonicalize(build_argument(spec))

    assert result["index"] == []
    assert result["index_dtype"] == "int64"
    assert "index_bits" not in result
    assert "index_categories" not in result


def test_fixture_schema_requires_float_index_bits() -> None:
    declaration = "PrivJail.AuditFixture.identity"
    boundary = Boundary(
        declaration=declaration,
        declaration_module="PrivJail.AuditFixture",
        declaration_line=1,
        kind="python_prim_inline",
        operation="{0}",
        eval_context=None,
    )
    argument = {
        "kind": "series",
        "values": [1, 2],
        "dtype": "int64",
        "index": [0.0, None],
        "index_bits": [0x8000000000000000, 0x7FF8000000000042],
        "index_dtype": "float64",
        "index_name": None,
        "name": None,
    }
    legacy_result = canonicalize(build_argument(argument))
    legacy_result.pop("index_bits")
    document: dict[str, Any] = {
        "schema_version": 1,
        "cases": [
            {
                "id": "legacy-float-index",
                "admitted": True,
                "declaration": declaration,
                "args": [argument],
                "expected": {"status": "ok", "result": legacy_result},
            }
        ],
    }

    assert check_fixture_document(document, {declaration: boundary})
    document["cases"][0]["expected"]["result"]["index_bits"] = [
        0x8000000000000000,
        0x7FF8000000000042,
    ]
    assert check_fixture_document(document, {declaration: boundary}) == []


def test_fixture_schema_requires_categorical_index_metadata() -> None:
    declaration = "PrivJail.AuditFixture.identityCategory"
    boundary = Boundary(
        declaration=declaration,
        declaration_module="PrivJail.AuditFixture",
        declaration_line=1,
        kind="python_prim_inline",
        operation="{0}",
        eval_context=None,
    )
    argument = {
        "kind": "series",
        "values": [1, 2],
        "dtype": "int64",
        "index": ["b", "a"],
        "index_dtype": "category",
        "index_categories": ["b", "a", "unused"],
        "index_category_ordered": True,
        "index_name": "key",
        "name": None,
    }
    result = canonicalize(build_argument(argument))
    result.pop("index_category_ordered")
    document: dict[str, Any] = {
        "schema_version": 1,
        "cases": [
            {
                "id": "missing-category-order",
                "admitted": True,
                "declaration": declaration,
                "args": [argument],
                "expected": {"status": "ok", "result": result},
            }
        ],
    }

    assert check_fixture_document(document, {declaration: boundary})
    document["cases"][0]["expected"]["result"]["index_category_ordered"] = True
    assert check_fixture_document(document, {declaration: boundary}) == []


def test_fixture_schema_requires_multiindex_names() -> None:
    declaration = "PrivJail.AuditFixture.identityMultiIndex"
    boundary = Boundary(
        declaration=declaration,
        declaration_module="PrivJail.AuditFixture",
        declaration_line=1,
        kind="python_prim_inline",
        operation="{0}",
        eval_context=None,
    )
    argument = {
        "kind": "series",
        "values": [1, 2],
        "dtype": "int64",
        "index": [["a", "x"], ["b", "y"]],
        "index_dtype": "object",
        "index_names": ["left", "right"],
        "name": "size",
    }
    result = canonicalize(build_argument(argument))
    result.pop("index_names")
    document: dict[str, Any] = {
        "schema_version": 1,
        "cases": [
            {
                "id": "missing-multiindex-names",
                "admitted": True,
                "declaration": declaration,
                "args": [argument],
                "expected": {"status": "ok", "result": result},
            }
        ],
    }

    assert check_fixture_document(document, {declaration: boundary})
    document["cases"][0]["expected"]["result"]["index_names"] = ["left", "right"]
    assert check_fixture_document(document, {declaration: boundary}) == []


def test_canonicalizer_distinguishes_missing_values_and_float_bits() -> None:
    nan_bits = 0x7FF8000000000042
    values = pd.Series(
        [None, pd.NA, float64_from_bits(nan_bits), -0.0, 0.0],
        dtype=object,
    )

    result = canonicalize(values)

    assert result["values"][:3] == [None, None, None]
    assert result["value_observations"] == [
        {"kind": "none"},
        {"kind": "pd_na"},
        {"kind": "float64", "bits": nan_bits},
        {"kind": "float64", "bits": 0x8000000000000000},
        {"kind": "float64", "bits": 0x0000000000000000},
    ]
    assert canonicalize(None)["value_observation"] == {"kind": "none"}
    assert canonicalize(pd.NA)["value_observation"] == {"kind": "pd_na"}
    assert canonicalize(float64_from_bits(nan_bits)) == {
        "kind": "float64_scalar",
        "is_nan": True,
        "bits": nan_bits,
    }


def test_canonicalizer_records_float_dataframe_bits_by_column_position() -> None:
    left_bits = [0x7FF8000000000042, 0x8000000000000000]
    right_bits = [0x7FF8000000000043, 0x0000000000000000]
    frame = pd.DataFrame(
        {
            0: np.asarray(left_bits, dtype="uint64").view("float64"),
            1: np.asarray(right_bits, dtype="uint64").view("float64"),
        }
    )
    frame.columns = ["duplicate", "duplicate"]

    result = canonicalize(frame)

    assert result["columns"] == ["duplicate", "duplicate"]
    assert result["column_value_bits"] == {
        "0": left_bits,
        "1": right_bits,
    }
    assert result["value_observations"][0] == [
        {"kind": "float64", "bits": left_bits[0]},
        {"kind": "float64", "bits": right_bits[0]},
    ]


def test_canonicalizer_records_multiindex_level_metadata_on_both_axes() -> None:
    categorical = pd.Categorical(
        ["b", "a", "b"],
        categories=["b", "a", "unused"],
        ordered=True,
    )
    floats = np.asarray(
        [0x8000000000000000, 0x7FF8000000000042, 0x3FF8000000000000],
        dtype="uint64",
    ).view("float64")
    index = pd.MultiIndex.from_arrays(
        [categorical, floats], names=["category", "score"]
    )
    series_result = canonicalize(pd.Series([1, 2, 3], index=index))
    frame_result = canonicalize(pd.DataFrame([[1, 2, 3]], columns=index))

    category_level = series_result["index_levels"][0]
    float_level = series_result["index_levels"][1]
    observed_float_bits = (
        index.get_level_values(1)
        .to_numpy(dtype="float64", copy=False)
        .view("uint64")
        .tolist()
    )

    assert series_result["index_type"] == "MultiIndex"
    assert series_result["index_names"] == ["category", "score"]
    assert category_level == {
        "type": "CategoricalIndex",
        "dtype": "category",
        "name": "category",
        "values": ["b", "a", "b"],
        "categories": ["b", "a", "unused"],
        "category_ordered": True,
    }
    assert float_level["name"] == "score"
    assert float_level["dtype"] == "float64"
    assert float_level["value_bits"] == observed_float_bits
    assert float_level["value_bits"][0] == 0x8000000000000000
    assert frame_result["columns_type"] == "MultiIndex"
    assert frame_result["columns_names"] == ["category", "score"]
    assert frame_result["columns_levels"] == series_result["index_levels"]


def test_canonicalizer_preserves_default_rangeindex_quotient_and_axis_type() -> None:
    implicit = pd.Series([10, 20, 30, 40])
    head = canonicalize(implicit.head(2))
    non_prefix = canonicalize(implicit.iloc[np.asarray([1, 3], dtype=np.intp)])
    explicit = canonicalize(pd.Series([10, 20], index=pd.Index([0, 1], dtype="int64")))

    assert head["index"] == []
    assert head["index_type"] == "RangeIndex"
    assert non_prefix["index"] == [1, 3]
    assert explicit["index"] == [0, 1]
    assert explicit["index_type"] == "Index"


def test_fixture_schema_v1_can_opt_in_to_lossless_observations() -> None:
    declaration = "PrivJail.AuditFixture.identityLossless"
    boundary = Boundary(
        declaration=declaration,
        declaration_module="PrivJail.AuditFixture",
        declaration_line=1,
        kind="python_prim_inline",
        operation="{0}",
        eval_context=None,
    )
    argument = {
        "kind": "series",
        "value_bits": [0x7FF8000000000042, 0x8000000000000000],
        "values": [None, -0.0],
        "dtype": "float64",
        "index": [],
        "index_dtype": "int64",
        "index_name": None,
        "name": None,
    }
    expected_result = canonicalize(build_argument(argument))
    legacy_result = copy.deepcopy(expected_result)
    legacy_result.pop("value_observations")
    legacy_result.pop("index_type")
    document: dict[str, Any] = {
        "schema_version": 1,
        "cases": [
            {
                "id": "lossless-opt-in",
                "admitted": True,
                "declaration": declaration,
                "args": [argument],
                "expected": {"status": "ok", "result": legacy_result},
            }
        ],
    }

    assert check_fixture_document(document, {declaration: boundary}) == []

    strict_result = copy.deepcopy(expected_result)
    strict_result["value_observations"][0]["bits"] += 1
    document["cases"][0]["expected"]["result"] = strict_result
    assert check_fixture_document(document, {declaration: boundary})

    document["cases"][0]["expected"]["result"] = expected_result
    assert check_fixture_document(document, {declaration: boundary}) == []
