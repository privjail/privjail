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
import weakref
from collections.abc import Sequence as SequenceABC
from numbers import Integral
from typing import Any, Sequence

import egrpc
import numpy as np
import pandas as pd

import privjail.runtime as privjail

from ..accountant import (
    Accountant,
    assign_accountant,
    init_accountant,
    post_rule_inherit_accountant,
    post_rule_parallel_groupby_accountant,
)
from ..numpy.array import PrivNDArray
from ..numpy.domain import ndDomainFloat64, ndDomainInt64
from ..runtime import AlignmentMismatchError, DomainMismatchError, DomainUnboundedError, none, some
from ..scalar import PrivInt
from ..shape import record, shapeFixed
from ..unit import row, series_user, user
from .aggregate import AggBound, PrivAggDataFrame, PrivAggSeries, aggScalarNat, byColumn, byValue, flat
from .domain import (
    BoolCategorical,
    FloatCategorical,
    IntAny,
    IntCategorical,
    IntRange,
    PublicDomain,
    StringCategorical,
    ValueDomain,
    bool,
    float64,
    int64,
    interval,
    nullableBool,
    nullableFloat64,
    nullableInt64,
    nullableString,
    nullableUInt64,
    non_nullable_domain,
    public_domain_view,
    string,
    uint64,
)

from .groupby import PrivDataFrameGroupBy
from .series import PrivSeries


def _check_nonnegative_int(name: str, value: int) -> None:
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative int")


def _normalize_optional_int(name: str, value: int | none | some[int] | None) -> none | some[int]:
    if isinstance(value, some):
        _check_nonnegative_int(name, value.payload)
        return value
    if isinstance(value, none):
        return value
    if value is None:
        return none()
    _check_nonnegative_int(name, value)
    return some(value)


def _transfer_remote_ref(target: object, source: object) -> bool:
    if not hasattr(target, "__instance_ref") or not hasattr(source, "__instance_ref"):
        return False
    cls = type(target)
    instance_map = getattr(cls, "__instance_map_client", None)
    old_ref = getattr(target, "__instance_ref")
    new_ref = getattr(source, "__instance_ref")
    if instance_map is not None:
        instance_map[new_ref] = weakref.ref(target)
        instance_map[old_ref] = weakref.ref(source)
    setattr(target, "__instance_ref", new_ref)
    setattr(source, "__instance_ref", old_ref)
    return True



# auto-generated from `PrivJail.groupByColumnByNameAnyUnitDataFrameRule` (template `@privjail: def_function`)
@egrpc.function
def _groupby_groups_by_name(x1: PrivDataFrame, x2: str) -> list[PrivDataFrame]:
    def __rule():
        c = privjail.counter
        df = x1
        match df._unit:
            case row():
                b = True
            case user(keyCol, maxFreq):
                b = False
        _lb2 = b
        if _lb2:
            df = x1
            name = x2
            match _colNameToIndex(df._value.columns, name):
                case some(i):
                    _lb3 = i
                case none():
                    raise IndexError((("column " + str(name)) + " not found"))
            df = x1
            i = _lb3
            match df._unit:
                case user(keyCol, maxFreq):
                    raise DomainMismatchError()
                case row():
                    match (some(df._domain[i]) if ((0 <= i) and (i < len(df._domain))) else none()):
                        case some(d):
                            match d:
                                case int64(IntCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case nullableInt64(IntCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case uint64(IntCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case nullableUInt64(IntCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case bool(BoolCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case nullableBool(BoolCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case string(StringCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case nullableString(StringCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case float64(FloatCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case nullableFloat64(FloatCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case x:
                                    _t2 = none()
                        case none():
                            _t2 = none()
                    match _t2:
                        case some(targets):
                            privjail.counter = (c + len(targets))
                            return [PrivDataFrame(value=df._value[df._value.iloc[:, i] == t].reset_index(drop=True), domain=df._domain, align=(c + j), bound=df._bound, unit=df._unit, maxRecords=df._maxRecords) for j, t in enumerate(targets)]
                        case none():
                            raise DomainMismatchError()
        else:
            df = x1
            match df._unit:
                case row():
                    raise DomainMismatchError()
                case user(keyCol, mf):
                    match mf:
                        case none():
                            raise DomainUnboundedError()
                        case some(k):
                            _lb3 = PrivDataFrame(value=df._value, domain=df._domain, align=df._align, bound=(k * df._bound), unit=row(), maxRecords=df._maxRecords)
            df = _lb3
            name = x2
            match _colNameToIndex(df._value.columns, name):
                case some(i):
                    _lb4 = i
                case none():
                    raise IndexError((("column " + str(name)) + " not found"))
            df = _lb3
            i = _lb4
            match df._unit:
                case user(keyCol, maxFreq):
                    raise DomainMismatchError()
                case row():
                    match (some(df._domain[i]) if ((0 <= i) and (i < len(df._domain))) else none()):
                        case some(d):
                            match d:
                                case int64(IntCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case nullableInt64(IntCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case uint64(IntCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case nullableUInt64(IntCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case bool(BoolCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case nullableBool(BoolCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case string(StringCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case nullableString(StringCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case float64(FloatCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case nullableFloat64(FloatCategorical(cd)):
                                    _t2 = some([_x for _x in cd])
                                case x:
                                    _t2 = none()
                        case none():
                            _t2 = none()
                    match _t2:
                        case some(targets):
                            privjail.counter = (c + len(targets))
                            return [PrivDataFrame(value=df._value[df._value.iloc[:, i] == t].reset_index(drop=True), domain=df._domain, align=(c + j), bound=df._bound, unit=df._unit, maxRecords=df._maxRecords) for j, t in enumerate(targets)]
                        case none():
                            raise DomainMismatchError()
    return post_rule_parallel_groupby_accountant(__rule(), inputs=(x1, x2), rule="PrivJail.groupByColumnByNameAnyUnitDataFrameRule", kind="function")

# auto-generated from `PrivJail.groupBySizeByNameDataFrameRule` (template `@privjail: def_function`)
@egrpc.function
def _groupby_size_by_name(x1: PrivDataFrame, x2: str) -> PrivAggSeries:
    def __rule():
        df = x1
        match df._unit:
            case row():
                b = True
            case user(keyCol, maxFreq):
                b = False
        _lb2 = b
        if _lb2:
            df = x1
            name = x2
            match _colNameToIndex(df._value.columns, name):
                case some(i):
                    _lb3 = i
                case none():
                    raise IndexError((("column " + str(name)) + " not found"))
            df = x1
            i = _lb3
            match df._unit:
                case user(keyCol, maxFreq):
                    raise DomainMismatchError("groupBySizeDataFrameRule requires row-level DataFrame")
                case row():
                    match df._maxRecords:
                        case none():
                            raise DomainUnboundedError("groupBySizeDataFrameRule requires input.maxRecords to be set")
                        case some(N):
                            if (N < (2 ** 63)):
                                match (some(df._domain[i]) if ((0 <= i) and (i < len(df._domain))) else none()):
                                    case some(d):
                                        match d:
                                            case int64(IntCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableInt64(IntCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case uint64(IntCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableUInt64(IntCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case bool(BoolCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableBool(BoolCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case string(StringCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableString(StringCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case float64(FloatCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableFloat64(FloatCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case x:
                                                _t2 = none()
                                    case none():
                                        _t2 = none()
                                match _t2:
                                    case none():
                                        raise DomainMismatchError("groupBySizeDataFrameRule requires a categorical groupby column")
                                    case some(targets):
                                        return PrivAggSeries(value=((observed := df._value.groupby(df._value.iloc[:, i], observed=True, sort=False).size()), observed.reindex(targets, fill_value=0).rename("size"))[-1], layout=flat(), domain=[int64(IntAny())], bound=[AggBound(l0=none(), l1=some(aggScalarNat(df._bound)), linf=none(), l2=none())])
                            else:
                                raise ValueError("groupBySizeDataFrameRule requires maxRecords < 2^63 for Int64 fit")
        else:
            df = x1
            match df._unit:
                case row():
                    raise DomainMismatchError()
                case user(keyCol, mf):
                    match mf:
                        case none():
                            raise DomainUnboundedError()
                        case some(k):
                            _lb3 = PrivDataFrame(value=df._value, domain=df._domain, align=df._align, bound=(k * df._bound), unit=row(), maxRecords=df._maxRecords)
            df = _lb3
            name = x2
            match _colNameToIndex(df._value.columns, name):
                case some(i):
                    _lb4 = i
                case none():
                    raise IndexError((("column " + str(name)) + " not found"))
            df = _lb3
            i = _lb4
            match df._unit:
                case user(keyCol, maxFreq):
                    raise DomainMismatchError("groupBySizeDataFrameRule requires row-level DataFrame")
                case row():
                    match df._maxRecords:
                        case none():
                            raise DomainUnboundedError("groupBySizeDataFrameRule requires input.maxRecords to be set")
                        case some(N):
                            if (N < (2 ** 63)):
                                match (some(df._domain[i]) if ((0 <= i) and (i < len(df._domain))) else none()):
                                    case some(d):
                                        match d:
                                            case int64(IntCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableInt64(IntCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case uint64(IntCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableUInt64(IntCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case bool(BoolCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableBool(BoolCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case string(StringCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableString(StringCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case float64(FloatCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableFloat64(FloatCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case x:
                                                _t2 = none()
                                    case none():
                                        _t2 = none()
                                match _t2:
                                    case none():
                                        raise DomainMismatchError("groupBySizeDataFrameRule requires a categorical groupby column")
                                    case some(targets):
                                        return PrivAggSeries(value=((observed := df._value.groupby(df._value.iloc[:, i], observed=True, sort=False).size()), observed.reindex(targets, fill_value=0).rename("size"))[-1], layout=flat(), domain=[int64(IntAny())], bound=[AggBound(l0=none(), l1=some(aggScalarNat(df._bound)), linf=none(), l2=none())])
                            else:
                                raise ValueError("groupBySizeDataFrameRule requires maxRecords < 2^63 for Int64 fit")
    return post_rule_inherit_accountant(__rule(), inputs=(x1, x2), rule="PrivJail.groupBySizeByNameDataFrameRule", kind="function")

# auto-generated from `PrivJail.groupBySizeByTwoNamesDataFrameRule` (template `@privjail: def_function`)
@egrpc.function
def _groupby_size_by_names2(x1: PrivDataFrame, x2: str, x3: str) -> PrivAggSeries:
    def __rule():
        df = x1
        match df._unit:
            case row():
                b = True
            case user(keyCol, maxFreq):
                b = False
        _lb3 = b
        if _lb3:
            df = x1
            name = x2
            match _colNameToIndex(df._value.columns, name):
                case some(i):
                    _lb4 = i
                case none():
                    raise IndexError((("column " + str(name)) + " not found"))
            df = x1
            name = x3
            match _colNameToIndex(df._value.columns, name):
                case some(i):
                    _lb5 = i
                case none():
                    raise IndexError((("column " + str(name)) + " not found"))
            df = x1
            i = _lb4
            j = _lb5
            match df._unit:
                case user(keyCol, maxFreq):
                    raise DomainMismatchError("groupBySizeTwoColumnsDataFrameRule requires row-level DataFrame")
                case row():
                    match df._maxRecords:
                        case none():
                            raise DomainUnboundedError("groupBySizeTwoColumnsDataFrameRule requires input.maxRecords to be set")
                        case some(N):
                            if (N < (2 ** 63)):
                                match (some(df._domain[i]) if ((0 <= i) and (i < len(df._domain))) else none()):
                                    case some(d):
                                        match d:
                                            case int64(IntCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case nullableInt64(IntCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case uint64(IntCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case nullableUInt64(IntCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case bool(BoolCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case nullableBool(BoolCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case string(StringCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case nullableString(StringCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case float64(FloatCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case nullableFloat64(FloatCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case x:
                                                _t3 = none()
                                    case none():
                                        _t3 = none()
                                match (some(df._domain[j]) if ((0 <= j) and (j < len(df._domain))) else none()):
                                    case some(d):
                                        match d:
                                            case int64(IntCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case nullableInt64(IntCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case uint64(IntCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case nullableUInt64(IntCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case bool(BoolCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case nullableBool(BoolCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case string(StringCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case nullableString(StringCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case float64(FloatCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case nullableFloat64(FloatCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case x:
                                                _t4 = none()
                                    case none():
                                        _t4 = none()
                                match (_t3, _t4):
                                    case (some(targets1), some(targets2)):
                                        return PrivAggSeries(value=((observed := df._value.groupby([df._value.iloc[:, i], df._value.iloc[:, j]], observed=True, sort=False).size()), ((name1 := (df._value.columns[i] if ((0 <= i) and (i < len(df._value.columns))) else "")), ((name2 := (df._value.columns[j] if ((0 <= j) and (j < len(df._value.columns))) else "")), ((targetIndex := pd.MultiIndex.from_product([targets1, targets2], names=[name1, name2])), observed.reindex(targetIndex, fill_value=0).rename("size"))[-1])[-1])[-1])[-1], layout=flat(), domain=[int64(IntRange(interval(0, N)))], bound=[AggBound(l0=none(), l1=some(aggScalarNat(df._bound)), linf=none(), l2=none())])
                                    case (x, x_2):
                                        raise DomainMismatchError("groupBySizeTwoColumnsDataFrameRule requires two categorical groupby columns")
                            else:
                                raise ValueError("groupBySizeTwoColumnsDataFrameRule requires maxRecords < 2^63 for Int64 fit")
        else:
            df = x1
            match df._unit:
                case row():
                    raise DomainMismatchError()
                case user(keyCol, mf):
                    match mf:
                        case none():
                            raise DomainUnboundedError()
                        case some(k):
                            _lb4 = PrivDataFrame(value=df._value, domain=df._domain, align=df._align, bound=(k * df._bound), unit=row(), maxRecords=df._maxRecords)
            df = _lb4
            name = x2
            match _colNameToIndex(df._value.columns, name):
                case some(i):
                    _lb5 = i
                case none():
                    raise IndexError((("column " + str(name)) + " not found"))
            df = _lb4
            name = x3
            match _colNameToIndex(df._value.columns, name):
                case some(i):
                    _lb6 = i
                case none():
                    raise IndexError((("column " + str(name)) + " not found"))
            df = _lb4
            i = _lb5
            j = _lb6
            match df._unit:
                case user(keyCol, maxFreq):
                    raise DomainMismatchError("groupBySizeTwoColumnsDataFrameRule requires row-level DataFrame")
                case row():
                    match df._maxRecords:
                        case none():
                            raise DomainUnboundedError("groupBySizeTwoColumnsDataFrameRule requires input.maxRecords to be set")
                        case some(N):
                            if (N < (2 ** 63)):
                                match (some(df._domain[i]) if ((0 <= i) and (i < len(df._domain))) else none()):
                                    case some(d):
                                        match d:
                                            case int64(IntCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case nullableInt64(IntCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case uint64(IntCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case nullableUInt64(IntCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case bool(BoolCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case nullableBool(BoolCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case string(StringCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case nullableString(StringCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case float64(FloatCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case nullableFloat64(FloatCategorical(cd)):
                                                _t3 = some([_x for _x in cd])
                                            case x:
                                                _t3 = none()
                                    case none():
                                        _t3 = none()
                                match (some(df._domain[j]) if ((0 <= j) and (j < len(df._domain))) else none()):
                                    case some(d):
                                        match d:
                                            case int64(IntCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case nullableInt64(IntCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case uint64(IntCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case nullableUInt64(IntCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case bool(BoolCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case nullableBool(BoolCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case string(StringCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case nullableString(StringCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case float64(FloatCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case nullableFloat64(FloatCategorical(cd)):
                                                _t4 = some([_x for _x in cd])
                                            case x:
                                                _t4 = none()
                                    case none():
                                        _t4 = none()
                                match (_t3, _t4):
                                    case (some(targets1), some(targets2)):
                                        return PrivAggSeries(value=((observed := df._value.groupby([df._value.iloc[:, i], df._value.iloc[:, j]], observed=True, sort=False).size()), ((name1 := (df._value.columns[i] if ((0 <= i) and (i < len(df._value.columns))) else "")), ((name2 := (df._value.columns[j] if ((0 <= j) and (j < len(df._value.columns))) else "")), ((targetIndex := pd.MultiIndex.from_product([targets1, targets2], names=[name1, name2])), observed.reindex(targetIndex, fill_value=0).rename("size"))[-1])[-1])[-1])[-1], layout=flat(), domain=[int64(IntRange(interval(0, N)))], bound=[AggBound(l0=none(), l1=some(aggScalarNat(df._bound)), linf=none(), l2=none())])
                                    case (x, x_2):
                                        raise DomainMismatchError("groupBySizeTwoColumnsDataFrameRule requires two categorical groupby columns")
                            else:
                                raise ValueError("groupBySizeTwoColumnsDataFrameRule requires maxRecords < 2^63 for Int64 fit")
    return post_rule_inherit_accountant(__rule(), inputs=(x1, x2, x3), rule="PrivJail.groupBySizeByTwoNamesDataFrameRule", kind="function")

# auto-generated from `PrivJail.groupBySumByNameDataFrameRule` (template `@privjail: def_function`)
@egrpc.function
def _groupby_sum_by_name(x1: PrivDataFrame, x2: str) -> PrivAggDataFrame:
    def __rule():
        df = x1
        match df._unit:
            case row():
                b = True
            case user(keyCol, maxFreq):
                b = False
        _lb2 = b
        if _lb2:
            df = x1
            name = x2
            match _colNameToIndex(df._value.columns, name):
                case some(i):
                    _lb3 = i
                case none():
                    raise IndexError((("column " + str(name)) + " not found"))
            df = x1
            keyCol = _lb3
            match df._unit:
                case user(keyCol_2, maxFreq):
                    raise DomainMismatchError("groupBySumDataFrameRule requires row-level DataFrame")
                case row():
                    match df._maxRecords:
                        case none():
                            raise DomainUnboundedError("groupBySumDataFrameRule requires input.maxRecords to be set")
                        case some(N):
                            if (len(df._value.columns) == len(df._domain)):
                                match (some(df._domain[keyCol]) if ((0 <= keyCol) and (keyCol < len(df._domain))) else none()):
                                    case some(d):
                                        match d:
                                            case int64(IntCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableInt64(IntCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case uint64(IntCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableUInt64(IntCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case bool(BoolCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableBool(BoolCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case string(StringCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableString(StringCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case float64(FloatCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableFloat64(FloatCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case x:
                                                _t2 = none()
                                    case none():
                                        _t2 = none()
                                match _t2:
                                    case none():
                                        raise DomainMismatchError("groupBySumDataFrameRule requires a categorical groupby column")
                                    case some(targets):
                                        match _perColumnMaxAbs_q(keyCol, df._domain):
                                            case none():
                                                raise DomainMismatchError("groupBySumDataFrameRule requires bounded int64 non-key columns")
                                            case some(maxAbsList):
                                                if all((((N * C) <= abs(9223372036854775807)) for C in maxAbsList)):
                                                    return PrivAggDataFrame(value=((observed := df._value.iloc[:, np.arange(df._value.shape[1]) != keyCol].groupby(df._value.iloc[:, keyCol], observed=True, sort=False).sum()), observed.reindex(targets, fill_value=0).astype('int64'))[-1], layout=byColumn(), domain=[int64(IntRange(interval((-(N * C)), (N * C)))) for C in maxAbsList], bound=[AggBound(l0=none(), l1=some(aggScalarNat((df._bound * C))), linf=none(), l2=none()) for C in maxAbsList])
                                                else:
                                                    raise ValueError("groupBySumDataFrameRule requires N * maxAbs(col) to fit Int64")
                            else:
                                raise DomainMismatchError("groupBySumDataFrameRule requires schema/columns length agreement")
        else:
            df = x1
            match df._unit:
                case row():
                    raise DomainMismatchError()
                case user(keyCol, mf):
                    match mf:
                        case none():
                            raise DomainUnboundedError()
                        case some(k):
                            _lb3 = PrivDataFrame(value=df._value, domain=df._domain, align=df._align, bound=(k * df._bound), unit=row(), maxRecords=df._maxRecords)
            df = _lb3
            name = x2
            match _colNameToIndex(df._value.columns, name):
                case some(i):
                    _lb4 = i
                case none():
                    raise IndexError((("column " + str(name)) + " not found"))
            df = _lb3
            keyCol = _lb4
            match df._unit:
                case user(keyCol_2, maxFreq):
                    raise DomainMismatchError("groupBySumDataFrameRule requires row-level DataFrame")
                case row():
                    match df._maxRecords:
                        case none():
                            raise DomainUnboundedError("groupBySumDataFrameRule requires input.maxRecords to be set")
                        case some(N):
                            if (len(df._value.columns) == len(df._domain)):
                                match (some(df._domain[keyCol]) if ((0 <= keyCol) and (keyCol < len(df._domain))) else none()):
                                    case some(d):
                                        match d:
                                            case int64(IntCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableInt64(IntCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case uint64(IntCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableUInt64(IntCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case bool(BoolCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableBool(BoolCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case string(StringCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableString(StringCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case float64(FloatCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case nullableFloat64(FloatCategorical(cd)):
                                                _t2 = some([_x for _x in cd])
                                            case x:
                                                _t2 = none()
                                    case none():
                                        _t2 = none()
                                match _t2:
                                    case none():
                                        raise DomainMismatchError("groupBySumDataFrameRule requires a categorical groupby column")
                                    case some(targets):
                                        match _perColumnMaxAbs_q(keyCol, df._domain):
                                            case none():
                                                raise DomainMismatchError("groupBySumDataFrameRule requires bounded int64 non-key columns")
                                            case some(maxAbsList):
                                                if all((((N * C) <= abs(9223372036854775807)) for C in maxAbsList)):
                                                    return PrivAggDataFrame(value=((observed := df._value.iloc[:, np.arange(df._value.shape[1]) != keyCol].groupby(df._value.iloc[:, keyCol], observed=True, sort=False).sum()), observed.reindex(targets, fill_value=0).astype('int64'))[-1], layout=byColumn(), domain=[int64(IntRange(interval((-(N * C)), (N * C)))) for C in maxAbsList], bound=[AggBound(l0=none(), l1=some(aggScalarNat((df._bound * C))), linf=none(), l2=none()) for C in maxAbsList])
                                                else:
                                                    raise ValueError("groupBySumDataFrameRule requires N * maxAbs(col) to fit Int64")
                            else:
                                raise DomainMismatchError("groupBySumDataFrameRule requires schema/columns length agreement")
    return post_rule_inherit_accountant(__rule(), inputs=(x1, x2), rule="PrivJail.groupBySumByNameDataFrameRule", kind="function")


@egrpc.remoteclass
class PrivDataFrame:
    # Verified methods generated from Lean are inserted here by
    # privjail-lean/extract_privjail_python.lean.

    # auto-generated from `PrivJail.dataFrameColumnsRule` (template `@privjail: def_property`)
    @egrpc.property
    def columns(self) -> list[str]:
        return list(self._value.columns)

    # auto-generated from `PrivJail.dataFrameDomainRule` (template `@privjail: def_property`)
    @egrpc.property
    def domain(self) -> list[ValueDomain]:
        return self._domain

    # auto-generated from `PrivJail.dataFrameUnitRule` (template `@privjail: def_property`)
    @egrpc.property
    def unit(self) -> row | user:
        return self._unit

    # auto-generated from `PrivJail.dataFrameAlignRule` (template `@privjail: def_property`)
    @egrpc.property
    def align(self) -> int:
        return self._align

    # auto-generated from `PrivJail.dataFrameBoundRule` (template `@privjail: def_property`)
    @egrpc.property
    def bound(self) -> int:
        return self._bound

    # auto-generated from `PrivJail.dataFrameMaxRecordsRule` (template `@privjail: def_property`)
    @egrpc.property
    def maxRecords(self) -> some[int] | none:
        return self._maxRecords

    # auto-generated from `PrivJail.shapeDataFrameRule` (template `@privjail: def_property`)
    @egrpc.property
    def shape(self) -> tuple[PrivInt, int]:
        def __rule():
            df = self
            match df._unit:
                case row():
                    b = True
                case user(keyCol, maxFreq):
                    b = False
            _lb1 = b
            if _lb1:
                df = self
                match df._unit:
                    case user(keyCol, maxFreq):
                        raise DomainMismatchError()
                    case row():
                        return (PrivInt(value=df._value.shape[0], bound=df._bound), len(df._domain))
            else:
                df = self
                match df._unit:
                    case row():
                        raise DomainMismatchError()
                    case user(keyCol, mf):
                        match mf:
                            case none():
                                raise DomainUnboundedError()
                            case some(k):
                                return (PrivInt(value=df._value.shape[0], bound=(k * df._bound)), len(df._domain))
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.shapeDataFrameRule", kind="property")

    # auto-generated from `PrivJail.isRowDataFrameRule` (template `@privjail: def_method`)
    @egrpc.method
    def is_row(self) -> __import__("builtins").bool:
        df = self
        match df._unit:
            case row():
                b = True
            case user(keyCol, maxFreq):
                b = False
        return b

    # auto-generated from `PrivJail.columnByIndexDataFrameRule` (template `@privjail: def_method`)
    @egrpc.method
    def _col(self, x1: int) -> PrivSeries:
        def __rule():
            v = self
            i = x1
            match v._unit:
                case row():
                    match (some(v._domain[i]) if ((0 <= i) and (i < len(v._domain))) else none()):
                        case none():
                            raise IndexError((((("column " + str(i)) + " out of bounds (width ") + str(len(v._domain))) + ")"))
                        case some(d):
                            match d:
                                case int64(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=int64(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                                case nullableInt64(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=nullableInt64(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                                case uint64(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=uint64(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                                case nullableUInt64(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=nullableUInt64(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                                case bool(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=bool(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                                case nullableBool(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=nullableBool(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                                case string(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=string(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                                case nullableString(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=nullableString(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                                case float64(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=float64(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                                case nullableFloat64(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=nullableFloat64(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                case user(keyCol, maxFreq):
                    raise DomainMismatchError("columnByIndexDataFrameRule requires row-level DataFrame; use userToRowDataFrameRule first")
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.columnByIndexDataFrameRule", kind="method")

    # auto-generated from `PrivJail.columnByIndexUserDataFrameRule` (template `@privjail: def_method`)
    @egrpc.method
    def _user_col(self, x1: int) -> PrivSeries:
        def __rule():
            v = self
            i = x1
            match v._unit:
                case user(key, maxFreq):
                    outUnit = _userColSeriesUnit(key, maxFreq, i)
                    outBound = _userColSeriesBound(key, maxFreq, v._bound, i)
                    match (some(v._domain[i]) if ((0 <= i) and (i < len(v._domain))) else none()):
                        case none():
                            raise IndexError((((("column " + str(i)) + " out of bounds (width ") + str(len(v._domain))) + ")"))
                        case some(d):
                            match d:
                                case int64(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=int64(s), align=v._align, bound=outBound, unit=outUnit, maxRecords=v._maxRecords)
                                case nullableInt64(s):
                                    raise DomainMismatchError()
                                case uint64(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=uint64(s), align=v._align, bound=outBound, unit=outUnit, maxRecords=v._maxRecords)
                                case nullableUInt64(s):
                                    raise DomainMismatchError()
                                case bool(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=bool(s), align=v._align, bound=outBound, unit=outUnit, maxRecords=v._maxRecords)
                                case nullableBool(s):
                                    raise DomainMismatchError()
                                case string(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=string(s), align=v._align, bound=outBound, unit=outUnit, maxRecords=v._maxRecords)
                                case nullableString(s):
                                    raise DomainMismatchError()
                                case float64(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=float64(s), align=v._align, bound=outBound, unit=outUnit, maxRecords=v._maxRecords)
                                case nullableFloat64(s):
                                    raise DomainMismatchError()
                case row():
                    raise DomainMismatchError("columnByIndexUserDataFrameRule requires user-level DataFrame; use columnByIndexDataFrameRule for row-level")
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.columnByIndexUserDataFrameRule", kind="method")

    # auto-generated from `PrivJail.columnByNameDataFrameRule` (template `@privjail: def_method`)
    @egrpc.method
    def _col_by_name(self, x1: str) -> PrivSeries:
        def __rule():
            df = self
            name = x1
            match _colNameToIndex(df._value.columns, name):
                case some(i):
                    _lb2 = i
                case none():
                    raise IndexError((("column " + str(name)) + " not found"))
            v = self
            i = _lb2
            match v._unit:
                case row():
                    match (some(v._domain[i]) if ((0 <= i) and (i < len(v._domain))) else none()):
                        case none():
                            raise IndexError((((("column " + str(i)) + " out of bounds (width ") + str(len(v._domain))) + ")"))
                        case some(d):
                            match d:
                                case int64(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=int64(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                                case nullableInt64(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=nullableInt64(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                                case uint64(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=uint64(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                                case nullableUInt64(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=nullableUInt64(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                                case bool(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=bool(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                                case nullableBool(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=nullableBool(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                                case string(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=string(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                                case nullableString(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=nullableString(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                                case float64(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=float64(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                                case nullableFloat64(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=nullableFloat64(s), align=v._align, bound=some(v._bound), unit=row(), maxRecords=v._maxRecords)
                case user(keyCol, maxFreq):
                    raise DomainMismatchError("columnByIndexDataFrameRule requires row-level DataFrame; use userToRowDataFrameRule first")
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.columnByNameDataFrameRule", kind="method")

    # auto-generated from `PrivJail.columnByNameUserDataFrameRule` (template `@privjail: def_method`)
    @egrpc.method
    def _user_col_by_name(self, x1: str) -> PrivSeries:
        def __rule():
            df = self
            name = x1
            match _colNameToIndex(df._value.columns, name):
                case some(i):
                    _lb2 = i
                case none():
                    raise IndexError((("column " + str(name)) + " not found"))
            v = self
            i = _lb2
            match v._unit:
                case user(key, maxFreq):
                    outUnit = _userColSeriesUnit(key, maxFreq, i)
                    outBound = _userColSeriesBound(key, maxFreq, v._bound, i)
                    match (some(v._domain[i]) if ((0 <= i) and (i < len(v._domain))) else none()):
                        case none():
                            raise IndexError((((("column " + str(i)) + " out of bounds (width ") + str(len(v._domain))) + ")"))
                        case some(d):
                            match d:
                                case int64(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=int64(s), align=v._align, bound=outBound, unit=outUnit, maxRecords=v._maxRecords)
                                case nullableInt64(s):
                                    raise DomainMismatchError()
                                case uint64(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=uint64(s), align=v._align, bound=outBound, unit=outUnit, maxRecords=v._maxRecords)
                                case nullableUInt64(s):
                                    raise DomainMismatchError()
                                case bool(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=bool(s), align=v._align, bound=outBound, unit=outUnit, maxRecords=v._maxRecords)
                                case nullableBool(s):
                                    raise DomainMismatchError()
                                case string(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=string(s), align=v._align, bound=outBound, unit=outUnit, maxRecords=v._maxRecords)
                                case nullableString(s):
                                    raise DomainMismatchError()
                                case float64(s):
                                    return PrivSeries(value=v._value.iloc[:, i], domain=float64(s), align=v._align, bound=outBound, unit=outUnit, maxRecords=v._maxRecords)
                                case nullableFloat64(s):
                                    raise DomainMismatchError()
                case row():
                    raise DomainMismatchError("columnByIndexUserDataFrameRule requires user-level DataFrame; use columnByIndexDataFrameRule for row-level")
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.columnByNameUserDataFrameRule", kind="method")

    # auto-generated from `PrivJail.selectColumnsDataFrameRule` (template `@privjail: def_method`)
    @egrpc.method
    def _select_columns(self, x1: list[int]) -> PrivDataFrame:
        def __rule():
            df = self
            cols = x1
            if all(((j < len(df._value.columns)) for j in cols)):
                if all(((j < len(df._domain)) for j in cols)):
                    match df._unit:
                        case row():
                            return PrivDataFrame(value=df._value.iloc[:, cols], domain=_selectColumnsDomain(cols, df._domain), align=df._align, bound=df._bound, unit=row(), maxRecords=df._maxRecords)
                        case user(key, mf):
                            match _selectedKeyPosition(cols, key):
                                case some(newKey):
                                    return PrivDataFrame(value=df._value.iloc[:, cols], domain=_selectColumnsDomain(cols, df._domain), align=df._align, bound=df._bound, unit=user(newKey, mf), maxRecords=df._maxRecords)
                                case none():
                                    match mf:
                                        case none():
                                            raise DomainUnboundedError()
                                        case some(m):
                                            return PrivDataFrame(value=df._value.iloc[:, cols], domain=_selectColumnsDomain(cols, df._domain), align=df._align, bound=(m * df._bound), unit=row(), maxRecords=df._maxRecords)
                else:
                    raise DomainMismatchError("selectColumnsDataFrameRule requires selected columns to exist in the tracked domain")
            else:
                raise IndexError((("selectColumnsDataFrameRule column out of bounds (width " + str(len(df._value.columns))) + ")"))
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.selectColumnsDataFrameRule", kind="method")

    # auto-generated from `PrivJail.selectColumnsByNameDataFrameRule` (template `@privjail: def_method`)
    @egrpc.method
    def _select_columns_by_name(self, x1: list[str]) -> PrivDataFrame:
        def __rule():
            df = self
            names = x1
            _mapm_out = []
            _t2 = (some(_mapm_out) if all((((_mapm_result := _colNameToIndex(df._value.columns, _mapm_item)), ((_mapm_out.append(_mapm_result.payload) is None) if isinstance(_mapm_result, some) else False))[-1] for _mapm_item in names)) else none())
            match _t2:
                case some(idxs):
                    _lb2 = idxs
                case none():
                    raise IndexError("column not found")
            df = self
            cols = _lb2
            if all(((j < len(df._value.columns)) for j in cols)):
                if all(((j < len(df._domain)) for j in cols)):
                    match df._unit:
                        case row():
                            return PrivDataFrame(value=df._value.iloc[:, cols], domain=_selectColumnsDomain(cols, df._domain), align=df._align, bound=df._bound, unit=row(), maxRecords=df._maxRecords)
                        case user(key, mf):
                            match _selectedKeyPosition(cols, key):
                                case some(newKey):
                                    return PrivDataFrame(value=df._value.iloc[:, cols], domain=_selectColumnsDomain(cols, df._domain), align=df._align, bound=df._bound, unit=user(newKey, mf), maxRecords=df._maxRecords)
                                case none():
                                    match mf:
                                        case none():
                                            raise DomainUnboundedError()
                                        case some(m):
                                            return PrivDataFrame(value=df._value.iloc[:, cols], domain=_selectColumnsDomain(cols, df._domain), align=df._align, bound=(m * df._bound), unit=row(), maxRecords=df._maxRecords)
                else:
                    raise DomainMismatchError("selectColumnsDataFrameRule requires selected columns to exist in the tracked domain")
            else:
                raise IndexError((("selectColumnsDataFrameRule column out of bounds (width " + str(len(df._value.columns))) + ")"))
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.selectColumnsByNameDataFrameRule", kind="method")

    # auto-generated from `PrivJail.maskDataFrameRule` (template `@privjail: def_method`)
    @egrpc.method
    def _mask(self, x1: PrivSeries) -> PrivDataFrame:
        def __rule():
            c = privjail.counter
            df = self
            mask = x1
            match df._unit:
                case user(keyCol, maxFreq):
                    raise DomainMismatchError()
                case row():
                    match mask._domain:
                        case int64(s):
                            raise DomainMismatchError()
                        case nullableInt64(s):
                            raise DomainMismatchError()
                        case uint64(s):
                            raise DomainMismatchError()
                        case nullableUInt64(s):
                            raise DomainMismatchError()
                        case bool(s):
                            if (df._align == mask._align):
                                privjail.counter = (c + 1)
                                return PrivDataFrame(value=((n := min(df._value.shape[0], mask._value.values.shape[0])), ((df_p := df._value.head(n)), ((mask_p := mask._value.iloc[:n].astype('bool')), df_p.iloc[mask_p.values])[-1])[-1])[-1], domain=df._domain, align=c, bound=df._bound, unit=df._unit, maxRecords=df._maxRecords)
                            else:
                                raise AlignmentMismatchError()
                        case nullableBool(s):
                            raise DomainMismatchError()
                        case string(s):
                            raise DomainMismatchError()
                        case nullableString(s):
                            raise DomainMismatchError()
                        case float64(s):
                            raise DomainMismatchError()
                        case nullableFloat64(s):
                            raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.maskDataFrameRule", kind="method")

    # auto-generated from `PrivJail.maskUserDataFrameRule` (template `@privjail: def_method`)
    @egrpc.method
    def _user_mask(self, x1: PrivSeries) -> PrivDataFrame:
        def __rule():
            c = privjail.counter
            df = self
            mask = x1
            match df._unit:
                case row():
                    raise DomainMismatchError()
                case user(_key, _mf):
                    match mask._domain:
                        case int64(s):
                            raise DomainMismatchError()
                        case nullableInt64(s):
                            raise DomainMismatchError()
                        case uint64(s):
                            raise DomainMismatchError()
                        case nullableUInt64(s):
                            raise DomainMismatchError()
                        case bool(s):
                            if (df._align == mask._align):
                                privjail.counter = (c + 1)
                                return PrivDataFrame(value=((n := min(df._value.shape[0], mask._value.values.shape[0])), ((df_p := df._value.head(n)), ((mask_p := mask._value.iloc[:n].astype('bool')), df_p.iloc[mask_p.values])[-1])[-1])[-1], domain=df._domain, align=c, bound=df._bound, unit=df._unit, maxRecords=df._maxRecords)
                            else:
                                raise AlignmentMismatchError()
                        case nullableBool(s):
                            raise DomainMismatchError()
                        case string(s):
                            raise DomainMismatchError()
                        case nullableString(s):
                            raise DomainMismatchError()
                        case float64(s):
                            raise DomainMismatchError()
                        case nullableFloat64(s):
                            raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.maskUserDataFrameRule", kind="method")

    # auto-generated from `PrivJail.assignColumnByNameDataFrameRule` (template `@privjail: def_method`)
    @egrpc.method
    def _assign_column_by_name(self, x1: str, x2: PrivSeries) -> PrivDataFrame:
        def __rule():
            df = self
            name = x1
            _lb3 = isinstance(_colNameToIndex(df._value.columns, name), some)
            if _lb3:
                df = self
                name = x1
                match _colNameToIndex(df._value.columns, name):
                    case some(i):
                        _lb4 = i
                    case none():
                        raise IndexError((("column " + str(name)) + " not found"))
                df = self
                i = _lb4
                series = x2
                match (some(df._domain[i]) if ((0 <= i) and (i < len(df._domain))) else none()):
                    case none():
                        raise DomainMismatchError()
                    case some(val):
                        match df._unit:
                            case user(key, maxFreq):
                                if (i == key):
                                    raise DomainMismatchError()
                                else:
                                    if (df._align == series._align):
                                        return PrivDataFrame(value=((n := min(df._value.shape[0], series._value.values.shape[0])), df._value.head(n).copy(deep=False).pipe(lambda _df: (_df.isetitem(i, series._value.iloc[:n].array), _df)[1]))[-1], domain=[(series._domain if (_j == i) else _x) for _j, _x in enumerate(df._domain)], align=df._align, bound=df._bound, unit=df._unit, maxRecords=df._maxRecords)
                                    else:
                                        raise AlignmentMismatchError()
                            case row():
                                if (df._align == series._align):
                                    return PrivDataFrame(value=((n := min(df._value.shape[0], series._value.values.shape[0])), df._value.head(n).copy(deep=False).pipe(lambda _df: (_df.isetitem(i, series._value.iloc[:n].array), _df)[1]))[-1], domain=[(series._domain if (_j == i) else _x) for _j, _x in enumerate(df._domain)], align=df._align, bound=df._bound, unit=df._unit, maxRecords=df._maxRecords)
                                else:
                                    raise AlignmentMismatchError()
            else:
                df = self
                name = x1
                series = x2
                match _colNameToIndex(df._value.columns, name):
                    case some(val):
                        raise IndexError((("column " + str(name)) + " already exists"))
                    case none():
                        match df._unit:
                            case user(key, maxFreq):
                                if (key < len(df._domain)):
                                    if (df._align == series._align):
                                        return PrivDataFrame(value=((n := min(df._value.shape[0], series._value.values.shape[0])), df._value.head(n).copy(deep=False).pipe(lambda _df: (_df.insert(_df.shape[1], name, series._value.iloc[:n].array, allow_duplicates=True), _df)[1]))[-1], domain=(df._domain + [series._domain]), align=df._align, bound=df._bound, unit=df._unit, maxRecords=df._maxRecords)
                                    else:
                                        raise AlignmentMismatchError()
                                else:
                                    raise DomainMismatchError()
                            case row():
                                if (df._align == series._align):
                                    return PrivDataFrame(value=((n := min(df._value.shape[0], series._value.values.shape[0])), df._value.head(n).copy(deep=False).pipe(lambda _df: (_df.insert(_df.shape[1], name, series._value.iloc[:n].array, allow_duplicates=True), _df)[1]))[-1], domain=(df._domain + [series._domain]), align=df._align, bound=df._bound, unit=df._unit, maxRecords=df._maxRecords)
                                else:
                                    raise AlignmentMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1, x2), rule="PrivJail.assignColumnByNameDataFrameRule", kind="method")

    # auto-generated from `PrivJail.userToRowDataFrameRule` (template `@privjail: def_method`)
    @egrpc.method
    def to_row(self) -> PrivDataFrame:
        def __rule():
            df = self
            match df._unit:
                case row():
                    raise DomainMismatchError()
                case user(keyCol, mf):
                    match mf:
                        case none():
                            raise DomainUnboundedError()
                        case some(k):
                            return PrivDataFrame(value=df._value, domain=df._domain, align=df._align, bound=(k * df._bound), unit=row(), maxRecords=df._maxRecords)
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.userToRowDataFrameRule", kind="method")

    # auto-generated from `PrivJail.headRowsDataFrameRule` (template `@privjail: def_method`)
    @egrpc.method
    def _head_rows(self, x1: int) -> PrivDataFrame:
        def __rule():
            c = privjail.counter
            df = self
            k = x1
            match df._unit:
                case user(keyCol, maxFreq):
                    raise DomainMismatchError("headRowsDataFrameRule requires row-level DataFrame; use userToRowDataFrameRule first")
                case row():
                    privjail.counter = (c + 1)
                    return PrivDataFrame(value=df._value.head(k), domain=df._domain, align=c, bound=(2 * df._bound), unit=df._unit, maxRecords=_capDataFrameMaxRecords(df._maxRecords, k))
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.headRowsDataFrameRule", kind="method")

    # auto-generated from `PrivJail.tailRowsDataFrameRule` (template `@privjail: def_method`)
    @egrpc.method
    def _tail_rows(self, x1: int) -> PrivDataFrame:
        def __rule():
            c = privjail.counter
            df = self
            k = x1
            match df._unit:
                case user(keyCol, maxFreq):
                    raise DomainMismatchError("tailRowsDataFrameRule requires row-level DataFrame; use userToRowDataFrameRule first")
                case row():
                    privjail.counter = (c + 1)
                    return PrivDataFrame(value=df._value.tail(k), domain=df._domain, align=c, bound=(2 * df._bound), unit=df._unit, maxRecords=_capDataFrameMaxRecords(df._maxRecords, k))
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.tailRowsDataFrameRule", kind="method")

    # auto-generated from `PrivJail.sortValuesByNameDataFrameRule` (template `@privjail: def_method`)
    @egrpc.method
    def _sort_values_by_name(self, x1: str) -> PrivDataFrame:
        def __rule():
            c = privjail.counter
            df = self
            name = x1
            match df._unit:
                case user(keyCol, maxFreq):
                    raise DomainMismatchError("sortValuesByNameDataFrameRule requires row-level DataFrame; use userToRowDataFrameRule first")
                case row():
                    match _uniqueColNameToIndex(df._value.columns, name):
                        case none():
                            raise IndexError((("column " + str(name)) + " not found"))
                        case some(i):
                            match (some(df._domain[i]) if ((0 <= i) and (i < len(df._domain))) else none()):
                                case none():
                                    raise IndexError((("column " + str(i)) + " has no domain"))
                                case some(dom):
                                    match dom:
                                        case int64(IntRange(d)):
                                            match ((some(d.lo) if d.lo is not None else none()), (some(d.hi) if d.hi is not None else none())):
                                                case (some(lo), some(hi)):
                                                    if (((-9223372036854775808) <= lo) and ((lo <= hi) and (hi <= 9223372036854775807))):
                                                        _t2 = some([(lo + off) for off in list(range((max(int((hi - lo)), 0) + 1)))])
                                                    else:
                                                        _t2 = none()
                                                case (x, x_2):
                                                    _t2 = none()
                                        case x:
                                            _t2 = none()
                                    match _t2:
                                        case none():
                                            raise DomainMismatchError("sortValuesByNameDataFrameRule requires a finite int64 range key column")
                                        case some(targets):
                                            privjail.counter = (c + 1)
                                            return PrivDataFrame(value=df._value.sort_values(by=name, kind='stable'), domain=df._domain, align=c, bound=df._bound, unit=df._unit, maxRecords=df._maxRecords)
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.sortValuesByNameDataFrameRule", kind="method")

    # auto-generated from `PrivJail.dropnaAnyUnitDataFrameRule` (template `@privjail: def_method`)
    @egrpc.method
    def dropna(self) -> PrivDataFrame:
        def __rule():
            c = privjail.counter
            df = self
            match df._unit:
                case row():
                    b = True
                case user(keyCol, maxFreq):
                    b = False
            _lb1 = b
            if _lb1:
                df = self
                match df._unit:
                    case user(keyCol, maxFreq):
                        raise DomainMismatchError()
                    case row():
                        privjail.counter = (c + 1)
                        return PrivDataFrame(value=df._value.dropna(), domain=[((lambda _m1: (((lambda s: int64(s)))(_m1.spec) if isinstance(_m1, nullableInt64) else (((lambda s: uint64(s)))(_m1.spec) if isinstance(_m1, nullableUInt64) else (((lambda s: bool(s)))(_m1.spec) if isinstance(_m1, nullableBool) else (((lambda s: string(s)))(_m1.spec) if isinstance(_m1, nullableString) else (((lambda s: float64(s)))(_m1.spec) if isinstance(_m1, nullableFloat64) else ((lambda d: d))(_m1))))))))(_x) for _x in df._domain], align=c, bound=df._bound, unit=df._unit, maxRecords=df._maxRecords)
            else:
                df = self
                match df._unit:
                    case row():
                        raise DomainMismatchError()
                    case user(keyCol, maxFreq):
                        privjail.counter = (c + 1)
                        return PrivDataFrame(value=df._value.dropna(), domain=[((lambda _m1: (((lambda s: int64(s)))(_m1.spec) if isinstance(_m1, nullableInt64) else (((lambda s: uint64(s)))(_m1.spec) if isinstance(_m1, nullableUInt64) else (((lambda s: bool(s)))(_m1.spec) if isinstance(_m1, nullableBool) else (((lambda s: string(s)))(_m1.spec) if isinstance(_m1, nullableString) else (((lambda s: float64(s)))(_m1.spec) if isinstance(_m1, nullableFloat64) else ((lambda d: d))(_m1))))))))(_x) for _x in df._domain], align=c, bound=df._bound, unit=df._unit, maxRecords=df._maxRecords)
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.dropnaAnyUnitDataFrameRule", kind="method")

    # auto-generated from `PrivJail.headByUserByNameDataFrameRule` (template `@privjail: def_method`)
    @egrpc.method
    def _head_by_user_by_name(self, x1: str, x2: int) -> PrivDataFrame:
        def __rule():
            c = privjail.counter
            df = self
            name = x1
            match _colNameToIndex(df._value.columns, name):
                case some(i):
                    _lb3 = i
                case none():
                    raise IndexError((("column " + str(name)) + " not found"))
            df = self
            key = _lb3
            k_int = x2
            if (0 <= k_int):
                k = max(int(k_int), 0)
                match df._unit:
                    case row():
                        raise DomainMismatchError()
                    case user(key_p, maxFreq):
                        if (key_p == key):
                            privjail.counter = (c + 1)
                            return PrivDataFrame(value=df._value.groupby(df._value.iloc[:, key], dropna=False).head(k).reset_index(drop=True), domain=df._domain, align=c, bound=df._bound, unit=user(key, some(_headByUserOutputMaxFreq(k, maxFreq))), maxRecords=df._maxRecords)
                        else:
                            raise DomainMismatchError()
            else:
                raise ValueError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1, x2), rule="PrivJail.headByUserByNameDataFrameRule", kind="method")

    # auto-generated from `PrivJail.sumDataFrameRule` (template `@privjail: def_method`)
    @egrpc.method
    def sum(self) -> PrivAggSeries:
        def __rule():
            df = self
            match df._unit:
                case user(keyCol, maxFreq):
                    raise DomainMismatchError("sumDataFrameRule requires row-level DataFrame")
                case row():
                    match df._maxRecords:
                        case none():
                            raise DomainUnboundedError("sumDataFrameRule requires input.maxRecords to be set")
                        case some(N):
                            if (len(df._value.columns) == len(df._domain)):
                                match _perColumnMaxAbsAll_q(df._domain):
                                    case none():
                                        raise DomainMismatchError("sumDataFrameRule requires bounded int64 columns")
                                    case some(maxAbsList):
                                        if all((((N * C) <= abs(9223372036854775807)) for C in maxAbsList)):
                                            sums = df._value.sum()
                                            return PrivAggSeries(value=sums, layout=byValue(), domain=[int64(IntRange(interval((-(N * C)), (N * C)))) for C in maxAbsList], bound=[AggBound(l0=none(), l1=some(aggScalarNat((df._bound * C))), linf=none(), l2=none()) for C in maxAbsList])
                                        else:
                                            raise ValueError("sumDataFrameRule requires N * maxAbs(col) to fit Int64")
                            else:
                                raise DomainMismatchError("sumDataFrameRule requires schema/columns length agreement")
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.sumDataFrameRule", kind="method")

    # auto-generated from `PrivJail.dataFrameToInt64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _to_numpy_int64(self) -> PrivNDArray:
        def __rule():
            df = self
            match df._unit:
                case user(keyCol, maxFreq):
                    raise DomainMismatchError()
                case row():
                    if _allInt(df._domain):
                        ncols = len(df._domain)
                        return PrivNDArray(storage=df._value.iloc[:, :ncols].to_numpy(dtype='int64', copy=True), pshape=[record(), shapeFixed(ncols)], align=df._align, bound=df._bound, domain=ndDomainInt64(some(_int64Linf(df._domain)), none(), none()), maxRecords=df._maxRecords)
                    else:
                        raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.dataFrameToInt64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.dataFrameToFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _to_numpy_float64(self) -> PrivNDArray:
        def __rule():
            df = self
            match df._unit:
                case user(keyCol, maxFreq):
                    raise DomainMismatchError()
                case row():
                    if _allFloat(df._domain):
                        ncols = len(df._domain)
                        return PrivNDArray(storage=df._value.iloc[:, :ncols].to_numpy(dtype='float64', copy=True), pshape=[record(), shapeFixed(ncols)], align=df._align, bound=df._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=df._maxRecords)
                    else:
                        raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.dataFrameToFloat64NDArrayRule", kind="method")

    def __init__(
        self,
        value: pd.DataFrame,
        domain: Sequence[ValueDomain],
        align: int,
        bound: int,
        unit: row | user,
        maxRecords: int | none | some[int] | None,
        *,
        accountant: Accountant[Any] | None = None,
    ) -> None:
        if not isinstance(value, pd.DataFrame):
            raise TypeError("PrivDataFrame raw value must be a pd.DataFrame")
        _check_nonnegative_int("align", align)
        _check_nonnegative_int("bound", bound)
        if not isinstance(unit, (row, user)):
            raise TypeError("unit must be row() or user(...)")

        self._value = value
        self._columns = list(value.columns)
        self._domain = list(domain)
        self._align = align
        self._bound = bound
        self._unit = unit
        self._maxRecords = _normalize_optional_int("maxRecords", maxRecords)
        init_accountant(self, accountant)

    @egrpc.property
    def accountant(self) -> Accountant[Any]:
        return self._accountant

    @accountant.setter
    def accountant(self, accountant: Accountant[Any]) -> None:
        assign_accountant(self, accountant)

    @property
    def domains(self) -> dict[str, PublicDomain]:
        return {
            str(col): public_domain_view(domain)
            for col, domain in zip(self._display_columns(), self._display_domain())
        }

    def _display_columns(self) -> list[str]:
        fields = getattr(self, "__dict__", {})
        if "_columns" in fields:
            return [str(col) for col in self._columns]
        if "_value" in fields:
            return [str(col) for col in self._value.columns]
        return list(self.columns)

    def _display_domain(self) -> list[ValueDomain]:
        fields = getattr(self, "__dict__", {})
        if "_domain" in fields:
            return list(self._domain)
        return list(self.domain)

    def _get_dummy_df(self, n_rows: int = 3) -> pd.DataFrame:
        # Match the legacy REPL display: show public column metadata, never
        # private cell values.
        columns = self._display_columns()
        index = list(range(n_rows)) + ["..."]
        dummy_data = [["***" for _ in columns] for _ in range(n_rows)]
        dummy_data.append(["..." for _ in columns])
        return pd.DataFrame(dummy_data, index=index, columns=columns)

    def __str__(self) -> str:
        with pd.option_context("display.show_dimensions", False):
            return self._get_dummy_df().__str__()

    def __repr__(self) -> str:
        with pd.option_context("display.show_dimensions", False):
            return self._get_dummy_df().__repr__()

    def _repr_html_(self) -> Any:
        with pd.option_context("display.show_dimensions", False):
            return self._get_dummy_df()._repr_html_()  # type: ignore[attr-defined]

    def col(self, key: int | str) -> PrivSeries:
        if isinstance(key, str):
            if self.is_row():
                return self._col_by_name(key)
            return self._user_col_by_name(key)
        if isinstance(key, builtins.bool) or not isinstance(key, Integral):
            raise TypeError("PrivDataFrame.col requires an integer index or column name")
        index = int(key)
        if self.is_row():
            return self._col(index)
        return self._user_col(index)

    def select_columns(self, columns: Sequence[int] | Sequence[str]) -> PrivDataFrame:
        if isinstance(columns, (str, bytes)) or not isinstance(columns, SequenceABC):
            raise TypeError("PrivDataFrame.select_columns requires a sequence of columns")
        cols = list(columns)
        if all(not isinstance(col, builtins.bool) and isinstance(col, Integral) for col in cols):
            int_cols = [int(col) for col in cols]
            if any(col < 0 for col in int_cols):
                raise IndexError("PrivDataFrame.select_columns column index out of bounds")
            return self._select_columns(int_cols)
        if all(isinstance(col, str) for col in cols):
            return self._select_columns_by_name(cols)
        raise TypeError("PrivDataFrame.select_columns requires all-int or all-str columns")

    def head(self, n: int) -> PrivDataFrame:
        if isinstance(n, builtins.bool) or not isinstance(n, Integral):
            raise TypeError("PrivDataFrame.head requires an integer row count")
        if int(n) < 0:
            raise ValueError("PrivDataFrame.head row count must be nonnegative")
        return self._head_rows(int(n))

    def tail(self, n: int) -> PrivDataFrame:
        if isinstance(n, builtins.bool) or not isinstance(n, Integral):
            raise TypeError("PrivDataFrame.tail requires an integer row count")
        if int(n) < 0:
            raise ValueError("PrivDataFrame.tail row count must be nonnegative")
        return self._tail_rows(int(n))

    def sort_values(self, by: str, *, ascending: bool = True) -> PrivDataFrame:
        if not isinstance(by, str):
            raise TypeError("PrivDataFrame.sort_values currently requires a column name")
        if ascending is not True:
            raise NotImplementedError("PrivDataFrame.sort_values currently supports ascending=True only")
        return self._sort_values_by_name(by)

    def groupby(self, key: str | Sequence[str]) -> PrivDataFrameGroupBy:
        return PrivDataFrameGroupBy(self, key)

    def with_column(self, key: str, value: PrivSeries) -> PrivDataFrame:
        if not isinstance(key, str):
            raise TypeError("PrivDataFrame.with_column requires a string column name")
        if not isinstance(value, PrivSeries):
            raise TypeError("PrivDataFrame.with_column requires a PrivSeries value")
        return self._assign_column_by_name(key, value)

    def __setitem__(self, key: str, value: PrivSeries) -> None:
        updated = self.with_column(key, value)
        if _transfer_remote_ref(self, updated):
            return
        self._value = updated._value
        self._domain = updated._domain
        self._align = updated._align
        self._bound = updated._bound
        self._unit = updated._unit
        self._maxRecords = updated._maxRecords
        if hasattr(updated, "_accountant"):
            self._accountant = updated._accountant
        if hasattr(updated, "_accounting_group"):
            self._accounting_group = updated._accounting_group

    def to_numpy(self) -> Any:
        kinds = [domain.kind for domain in self.domain]
        if not self.is_row():
            raise DomainMismatchError("PrivDataFrame.to_numpy requires a row-level DataFrame")
        if all(kind == "int64" for kind in kinds):
            return self._to_numpy_int64()
        if all(kind == "float64" for kind in kinds):
            return self._to_numpy_float64()
        raise DomainMismatchError("PrivDataFrame.to_numpy requires all-int64 or all-float64 columns")

    @property
    def values(self) -> Any:
        return self.to_numpy()

    def __getitem__(
        self,
        key: str | Sequence[str] | PrivSeries,
    ) -> PrivSeries | PrivDataFrame:
        if isinstance(key, PrivSeries):
            if self.is_row():
                return self._mask(key)
            return self._user_mask(key)
        if isinstance(key, str):
            return self.col(key)
        if isinstance(key, SequenceABC) and not isinstance(key, (str, bytes)):
            columns = list(key)
            if all(isinstance(col, str) for col in columns):
                return self._select_columns_by_name(columns)
            raise TypeError("PrivDataFrame.__getitem__ column lists must contain column names")
        raise TypeError("PrivDataFrame.__getitem__ expects a column name, list of names, or boolean PrivSeries")


def _maxAbs_q(d):
    match ((some(d.lo) if d.lo is not None else none()), (some(d.hi) if d.hi is not None else none())):
        case (some(lo), some(hi)):
            _ret = some(max(abs(lo), abs(hi)))
        case (x, x_2):
            _ret = none()
    return _ret


def _allFloat(pd):
    _ret = all((((lambda _m0: (((lambda s: True))(_m0.spec) if isinstance(_m0, float64) else ((lambda x: False))(_m0))))(d) for d in pd))
    return _ret


def _allInt(pd):
    _ret = all((((lambda _m0: (((lambda s: True))(_m0.spec) if isinstance(_m0, int64) else ((lambda x: False))(_m0))))(d) for d in pd))
    return _ret


def _int64Linf(pd):
    _ret = max(([0] + [_int64ColumnLinf(_x) for _x in pd]))
    return _ret


def _int64ColumnLinf(d):
    match _intMaxAbs_q(d):
        case some(C):
            _ret = min(C, (2 ** 63))
        case none():
            _ret = (2 ** 63)
    return _ret


def _intMaxAbs_q(x):
    match x:
        case int64(IntRange(d)):
            _ret = _maxAbs_q(d)
        case x_2:
            _ret = none()
    return _ret


def _capDataFrameMaxRecords(maxRecords, k):
    match maxRecords:
        case none():
            _ret = some(k)
        case some(N):
            _ret = some((N if (N <= k) else k))
    return _ret


def _colNameToIndex(columns, name):
    _ret = next((some(_i) for _i, _x in enumerate(columns) if (_x == name)), none())
    return _ret


def _columnDomainAt(pd, j):
    match (some(pd[j]) if ((0 <= j) and (j < len(pd))) else none()):
        case some(d):
            _ret = d
        case none():
            _ret = int64(IntAny())
    return _ret


def _headByUserOutputMaxFreq(n, x):
    match x:
        case none():
            _ret = n
        case some(m):
            _ret = min(n, m)
    return _ret


def _perColumnMaxAbs_q(i, pd):
    _mapm_out = []
    _ret = (some(_mapm_out) if all((((_mapm_result := (_intMaxAbs_q((pd[j] if ((0 <= j) and (j < len(pd))) else None)) if ((0 <= j) and (j < len(pd))) else none())), ((_mapm_out.append(_mapm_result.payload) is None) if isinstance(_mapm_result, some) else False))[-1] for j in [j for j in list(range(len(pd))) if (j != i)])) else none())
    return _ret


def _perColumnMaxAbsAll_q(pd):
    _mapm_out = []
    _ret = (some(_mapm_out) if all((((_mapm_result := (_intMaxAbs_q((pd[j] if ((0 <= j) and (j < len(pd))) else None)) if ((0 <= j) and (j < len(pd))) else none())), ((_mapm_out.append(_mapm_result.payload) is None) if isinstance(_mapm_result, some) else False))[-1] for j in list(range(len(pd))))) else none())
    return _ret


def _selectColumnsDomain(cols, pd):
    _ret = [_columnDomainAt(pd, _x) for _x in cols]
    return _ret


def _selectedKeyPosition(cols, key):
    _ret = next((some(_i) for _i, _x in enumerate(cols) if (_x == key)), none())
    return _ret


def _uniqueColNameToIndex(columns, name):
    if (list(columns).count(name) == 1):
        _ret = _colNameToIndex(columns, name)
    else:
        _ret = none()
    return _ret


def _userColSeriesBound(key, maxFreq, dfBound, i):
    if (i == key):
        _ret = some(dfBound)
    else:
        match maxFreq:
            case none():
                _ret = none()
            case some(m):
                _ret = some((m * dfBound))
    return _ret


def _userColSeriesUnit(key, maxFreq, i):
    if (i == key):
        _ret = series_user(maxFreq)
    else:
        _ret = row()
    return _ret
