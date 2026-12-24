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

from . import util as _util  # noqa: F401
from .aggregate import (
    AggBound,
    PrivAggDataFrame,
    PrivAggSeries,
    aggScalarDyadic,
    aggScalarFloat64,
    aggScalarNat,
    byColumn,
    byValue,
    flat,
)
from .dataframe import PrivDataFrame
from .domain import (
    BoolCategorical,
    BoolDomain,
    CategoryDomain,
    Domain,
    FloatDomain,
    FloatCategorical,
    FloatRange,
    IntAny,
    IntCategorical,
    IntDomain,
    IntRange,
    PublicDomain,
    RealDomain,
    StringCategorical,
    StrDomain,
    ValueDomain,
    any,
    bool,
    boolCategorical,
    float64,
    floatCategorical,
    floatInterval,
    floatRange,
    int64,
    intCategorical,
    intRange,
    interval,
    nullableBool,
    nullableFloat64,
    nullableInt64,
    nullableString,
    nullableUInt64,
    string,
    stringCategorical,
    uint64,
    uintCategorical,
)


def __getattr__(name: str) -> object:
    if name == "PrivDataFrame":
        from .dataframe import PrivDataFrame

        return PrivDataFrame
    if name == "PrivSeries":
        from .series import PrivSeries

        return PrivSeries
    if name == "read_csv":
        from .io import read_csv

        return read_csv
    if name == "crosstab":
        from .functions import crosstab

        return crosstab
    if name == "cut":
        from .functions import cut

        return cut
    raise AttributeError(name)

__all__ = [
    "BoolCategorical",
    "BoolDomain",
    "CategoryDomain",
    "Domain",
    "FloatDomain",
    "FloatCategorical",
    "FloatRange",
    "AggBound",
    "IntAny",
    "IntCategorical",
    "IntDomain",
    "IntRange",
    "PublicDomain",
    "RealDomain",
    "StringCategorical",
    "StrDomain",
    "ValueDomain",
    "PrivDataFrame",
    "PrivAggDataFrame",
    "PrivAggSeries",
    "PrivSeries",
    "aggScalarDyadic",
    "aggScalarFloat64",
    "aggScalarNat",
    "any",
    "bool",
    "boolCategorical",
    "byColumn",
    "byValue",
    "crosstab",
    "cut",
    "flat",
    "float64",
    "floatCategorical",
    "floatInterval",
    "floatRange",
    "int64",
    "intCategorical",
    "intRange",
    "interval",
    "nullableBool",
    "nullableFloat64",
    "nullableInt64",
    "nullableString",
    "nullableUInt64",
    "read_csv",
    "string",
    "stringCategorical",
    "uint64",
    "uintCategorical",
]
