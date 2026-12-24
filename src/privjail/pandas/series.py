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
import math
from numbers import Integral, Real
from typing import Any

import egrpc
import numpy as np
import pandas as pd

import privjail.runtime as privjail

from ..accountant import Accountant, assign_accountant, init_accountant, post_rule_inherit_accountant
from ..runtime import (
    AlignmentMismatchError,
    DomainMismatchError,
    DomainUnboundedError,
    error,
    none,
    ok,
    some,
)
from ..scalar import PrivInt
from ..unit import row, series_user
from .aggregate import AggBound, PrivAggSeries, aggScalarNat, flat
from .domain import (
    BoolCategorical,
    FloatCategorical,
    FloatRange,
    IntAny,
    IntCategorical,
    IntRange,
    StringCategorical,
    ValueDomain,
    bool,
    float64,
    floatInterval,
    int64,
    interval,
    nullableBool,
    nullableFloat64,
    nullableInt64,
    nullableString,
    nullableUInt64,
    public_domain_view,
    string,
    uint64,
)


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


@egrpc.remoteclass
class PrivSeries:
    # Verified methods generated from Lean are inserted here by
    # privjail-lean/extract_privjail_python.lean.

    # auto-generated from `PrivJail.seriesDomainRule` (template `@privjail: def_property`)
    @egrpc.property
    def domain(self) -> ValueDomain:
        return self._domain

    # auto-generated from `PrivJail.seriesAlignRule` (template `@privjail: def_property`)
    @egrpc.property
    def align(self) -> int:
        return self._align

    # auto-generated from `PrivJail.seriesBoundRule` (template `@privjail: def_property`)
    @egrpc.property
    def bound(self) -> some[int] | none:
        return self._bound

    # auto-generated from `PrivJail.seriesMaxRecordsRule` (template `@privjail: def_property`)
    @egrpc.property
    def maxRecords(self) -> some[int] | none:
        return self._maxRecords

    # auto-generated from `PrivJail.seriesSizeRule` (template `@privjail: def_property`)
    @egrpc.property
    def size(self) -> PrivInt:
        def __rule():
            v = self
            match _finiteBound(v):
                case ok(B):
                    return PrivInt(value=len(list(v._value.to_numpy(dtype=object, copy=False))), bound=B)
                case error(e):
                    raise e
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.seriesSizeRule", kind="property")

    # auto-generated from `PrivJail.valueCountsSeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _value_counts(self) -> PrivAggSeries:
        def __rule():
            s = self
            match s._maxRecords:
                case none():
                    raise DomainUnboundedError("valueCountsSeriesRule requires input.maxRecords to be set")
                case some(N):
                    if (N < (2 ** 63)):
                        match s._domain:
                            case int64(IntCategorical(cd)):
                                _t1 = some([_x for _x in cd])
                            case nullableInt64(IntCategorical(cd)):
                                _t1 = some([_x for _x in cd])
                            case uint64(IntCategorical(cd)):
                                _t1 = some([_x for _x in cd])
                            case nullableUInt64(IntCategorical(cd)):
                                _t1 = some([_x for _x in cd])
                            case bool(BoolCategorical(cd)):
                                _t1 = some([_x for _x in cd])
                            case nullableBool(BoolCategorical(cd)):
                                _t1 = some([_x for _x in cd])
                            case string(StringCategorical(cd)):
                                _t1 = some([_x for _x in cd])
                            case nullableString(StringCategorical(cd)):
                                _t1 = some([_x for _x in cd])
                            case float64(FloatCategorical(cd)):
                                _t1 = some([_x for _x in cd])
                            case nullableFloat64(FloatCategorical(cd)):
                                _t1 = some([_x for _x in cd])
                            case x:
                                _t1 = none()
                        match _t1:
                            case none():
                                raise DomainMismatchError("valueCountsSeriesRule requires a categorical domain")
                            case some(targets):
                                match _finiteBound(s):
                                    case ok(B):
                                        return PrivAggSeries(value=((observed := s._value.astype('object').value_counts(sort=False, dropna=False)), observed.reindex(targets, fill_value=0).astype('int64'))[-1], layout=flat(), domain=[int64(IntRange(interval(0, N)))], bound=[AggBound(l0=none(), l1=some(aggScalarNat(B)), linf=none(), l2=none())])
                                    case error(e):
                                        raise e
                    else:
                        raise ValueError("valueCountsSeriesRule requires maxRecords < 2^63 for Int64 fit")
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.valueCountsSeriesRule", kind="method")

    # auto-generated from `PrivJail.sumInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def sum(self) -> PrivInt:
        def __rule():
            v = self
            match (v._maxRecords, _intMaxAbs_q(v._domain), _finiteBound(v)):
                case (some(N), some(C), ok(B)):
                    if ((N * C) <= max(int(9223372036854775807), 0)):
                        return PrivInt(value=int(v._value.sum()), bound=(B * C))
                    else:
                        raise ValueError("sumInt64SeriesRule: N * C exceeds Int64 fast-path range")
                case (x, x_2, error(e)):
                    raise e
                case (x, x_2, x_3):
                    raise DomainUnboundedError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.sumInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.notBoolSeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def not_bool(self) -> PrivSeries:
        def __rule():
            v = self
            normalized = _normalizeMapped(v._value, (~v._value.astype('bool')))
            match (bool, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t1 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t1 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t1 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t1 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t1 = none()
            match _t1:
                case some(sIn):
                    return PrivSeries(value=normalized, domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.notBoolSeriesRule", kind="method")

    # auto-generated from `PrivJail.absInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def __abs__(self) -> PrivSeries:
        def __rule():
            v = self
            normalized = _normalizeMapped(v._value, v._value.astype('int64').abs())
            match (int64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t1 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t1 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t1 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t1 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t1 = none()
            match _t1:
                case some(sIn):
                    return PrivSeries(value=normalized, domain=int64(IntAny()), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.absInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.negInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def __neg__(self) -> PrivSeries:
        def __rule():
            v = self
            normalized = _normalizeMapped(v._value, (-v._value.astype('int64')))
            match (int64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t1 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t1 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t1 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t1 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t1 = none()
            match _t1:
                case some(sIn):
                    return PrivSeries(value=normalized, domain=int64(IntAny()), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.negInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.castUInt64ToInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _astype_int64_from_uint64(self) -> PrivSeries:
        def __rule():
            v = self
            normalized = _normalizeMapped(v._value, v._value.astype('int64'))
            match (uint64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t1 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t1 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t1 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t1 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t1 = none()
            match _t1:
                case some(sIn):
                    return PrivSeries(value=normalized, domain=int64(IntAny()), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.castUInt64ToInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.castBoolToInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _astype_int64_from_bool(self) -> PrivSeries:
        def __rule():
            v = self
            normalized = _normalizeMapped(v._value, v._value.astype('int64'))
            match (bool, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t1 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t1 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t1 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t1 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t1 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t1 = none()
            match _t1:
                case some(sIn):
                    return PrivSeries(value=normalized, domain=int64(IntAny()), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.castBoolToInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.gtConstInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _gt_const(self, x1: int) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (int64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('int64') > a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.gtConstInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.ltConstInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _lt_const(self, x1: int) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (int64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('int64') < a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.ltConstInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.geConstInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _ge_const(self, x1: int) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (int64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('int64') >= a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.geConstInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.leConstInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _le_const(self, x1: int) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (int64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('int64') <= a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.leConstInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.eqConstInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _eq_const(self, x1: int) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (int64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('int64') == a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.eqConstInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.neConstInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _ne_const(self, x1: int) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (int64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('int64') != a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.neConstInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.gtConstUInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _gt_const_uint64(self, x1: int) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (uint64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('uint64') > a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.gtConstUInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.ltConstUInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _lt_const_uint64(self, x1: int) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (uint64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('uint64') < a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.ltConstUInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.geConstUInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _ge_const_uint64(self, x1: int) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (uint64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('uint64') >= a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.geConstUInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.leConstUInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _le_const_uint64(self, x1: int) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (uint64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('uint64') <= a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.leConstUInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.eqConstUInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _eq_const_uint64(self, x1: int) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (uint64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('uint64') == a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.eqConstUInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.neConstUInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _ne_const_uint64(self, x1: int) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (uint64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('uint64') != a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.neConstUInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.eqConstBoolSeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _eq_const_bool(self, x1: __import__("builtins").bool) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (bool, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('bool') == a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.eqConstBoolSeriesRule", kind="method")

    # auto-generated from `PrivJail.neConstBoolSeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _ne_const_bool(self, x1: __import__("builtins").bool) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (bool, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('bool') != a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.neConstBoolSeriesRule", kind="method")

    # auto-generated from `PrivJail.eqConstStringSeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _eq_const_string(self, x1: str) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (string, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value == a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.eqConstStringSeriesRule", kind="method")

    # auto-generated from `PrivJail.neConstStringSeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _ne_const_string(self, x1: str) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (string, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value != a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.neConstStringSeriesRule", kind="method")

    # auto-generated from `PrivJail.andConstBoolSeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _and_const_bool(self, x1: __import__("builtins").bool) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (bool, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('bool') & a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.andConstBoolSeriesRule", kind="method")

    # auto-generated from `PrivJail.orConstBoolSeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _or_const_bool(self, x1: __import__("builtins").bool) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (bool, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('bool') | a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.orConstBoolSeriesRule", kind="method")

    # auto-generated from `PrivJail.addConstInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _add_const(self, x1: int) -> PrivSeries:
        def __rule():
            v = self
            k = x1
            match (int64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case none():
                    raise DomainMismatchError()
                case some(sIn):
                    match sIn:
                        case IntAny():
                            _t2 = ok(IntAny())
                        case IntRange(d):
                            if (isinstance((some(d.lo) if d.lo is not None else none()), some) and isinstance((some(d.hi) if d.hi is not None else none()), some)):
                                _t2_d = (((some(interval(((some(d.lo) if d.lo is not None else none()).payload + k), ((some(d.hi) if d.hi is not None else none()).payload + k))) if (((-9223372036854775808) <= ((some(d.lo) if d.lo is not None else none()).payload + k)) and (((some(d.hi) if d.hi is not None else none()).payload + k) <= 9223372036854775807)) else none()) if isinstance((some(d.hi) if d.hi is not None else none()), some) else none()) if isinstance((some(d.lo) if d.lo is not None else none()), some) else none())
                                match _t2_d:
                                    case some(d_p):
                                        _t2 = ok(IntRange(d_p))
                                    case none():
                                        _t2 = error(ValueError())
                            else:
                                _t2 = ok(IntAny())
                        case IntCategorical(a):
                            _t2 = ok(IntAny())
                    match _t2:
                        case ok(sOut):
                            return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('int64') + k)), domain=int64(sOut), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                        case error(e):
                            raise e
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.addConstInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.subConstInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _sub_const(self, x1: int) -> PrivSeries:
        def __rule():
            v = self
            k = x1
            match (int64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case none():
                    raise DomainMismatchError()
                case some(sIn):
                    match sIn:
                        case IntAny():
                            _t2 = ok(IntAny())
                        case IntRange(d):
                            if (isinstance((some(d.lo) if d.lo is not None else none()), some) and isinstance((some(d.hi) if d.hi is not None else none()), some)):
                                _t2_d = (((some(interval(((some(d.lo) if d.lo is not None else none()).payload - k), ((some(d.hi) if d.hi is not None else none()).payload - k))) if (((-9223372036854775808) <= ((some(d.lo) if d.lo is not None else none()).payload - k)) and (((some(d.hi) if d.hi is not None else none()).payload - k) <= 9223372036854775807)) else none()) if isinstance((some(d.hi) if d.hi is not None else none()), some) else none()) if isinstance((some(d.lo) if d.lo is not None else none()), some) else none())
                                match _t2_d:
                                    case some(d_p):
                                        _t2 = ok(IntRange(d_p))
                                    case none():
                                        _t2 = error(ValueError())
                            else:
                                _t2 = ok(IntAny())
                        case IntCategorical(a):
                            _t2 = ok(IntAny())
                    match _t2:
                        case ok(sOut):
                            return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('int64') - k)), domain=int64(sOut), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                        case error(e):
                            raise e
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.subConstInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.mulConstInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _mul_const(self, x1: int) -> PrivSeries:
        def __rule():
            v = self
            k = x1
            match (int64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case none():
                    raise DomainMismatchError()
                case some(sIn):
                    match sIn:
                        case IntAny():
                            _t2 = ok(IntAny())
                        case IntRange(d):
                            if (isinstance((some(d.lo) if d.lo is not None else none()), some) and isinstance((some(d.hi) if d.hi is not None else none()), some)):
                                _t2_d = ((((lo := (some(d.lo) if d.lo is not None else none()).payload), ((hi := (some(d.hi) if d.hi is not None else none()).payload), ((kI := k), (some(interval(0, 0)) if (kI == 0) else ((some(interval((lo * kI), (hi * kI))) if (((-9223372036854775808) <= (lo * kI)) and ((hi * kI) <= 9223372036854775807)) else none()) if (0 < kI) else (some(interval((hi * kI), (lo * kI))) if (((-9223372036854775808) <= (hi * kI)) and ((lo * kI) <= 9223372036854775807)) else none()))))[-1])[-1])[-1] if isinstance((some(d.hi) if d.hi is not None else none()), some) else none()) if isinstance((some(d.lo) if d.lo is not None else none()), some) else none())
                                match _t2_d:
                                    case some(d_p):
                                        _t2 = ok(IntRange(d_p))
                                    case none():
                                        _t2 = error(ValueError())
                            else:
                                _t2 = ok(IntAny())
                        case IntCategorical(a):
                            _t2 = ok(IntAny())
                    match _t2:
                        case ok(sOut):
                            return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('int64') * k)), domain=int64(sOut), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                        case error(e):
                            raise e
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.mulConstInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.gtConstFloat64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _gt_const_float64(self, x1: float) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (float64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('float64') > a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.gtConstFloat64SeriesRule", kind="method")

    # auto-generated from `PrivJail.ltConstFloat64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _lt_const_float64(self, x1: float) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (float64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('float64') < a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.ltConstFloat64SeriesRule", kind="method")

    # auto-generated from `PrivJail.geConstFloat64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _ge_const_float64(self, x1: float) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (float64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('float64') >= a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.geConstFloat64SeriesRule", kind="method")

    # auto-generated from `PrivJail.leConstFloat64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _le_const_float64(self, x1: float) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            match (float64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match _t2:
                case some(sIn):
                    return PrivSeries(value=_normalizeMapped(v._value, (v._value.astype('float64') <= a)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.leConstFloat64SeriesRule", kind="method")

    # auto-generated from `PrivJail.clipFloat64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _clip_float64(self, x1: float, x2: float) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            b = x2
            match (float64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t3 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t3 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t3 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t3 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t3 = none()
            match _t3:
                case some(sIn):
                    if ((a <= b) and (math.isfinite(a) and (math.isfinite(b) and ((a <= a) and ((a <= b) and ((a <= b) and (b <= b))))))):
                        return PrivSeries(value=_normalizeMapped(v._value, v._value.astype('float64').clip(a, b)), domain=float64(FloatRange(floatInterval(a, b))), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                    else:
                        raise ValueError()
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1, x2), rule="PrivJail.clipFloat64SeriesRule", kind="method")

    # auto-generated from `PrivJail.clipInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _clip_int64(self, x1: int, x2: int) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            b = x2
            match (int64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t3 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t3 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t3 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t3 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t3 = none()
            match _t3:
                case some(sIn):
                    if (a <= b):
                        return PrivSeries(value=_normalizeMapped(v._value, v._value.astype('int64').clip(a, b)), domain=int64(IntRange(interval(a, b))), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                    else:
                        raise ValueError()
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1, x2), rule="PrivJail.clipInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.betweenInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _between_int64(self, x1: int, x2: int) -> PrivSeries:
        def __rule():
            v = self
            a = x1
            b = x2
            match (int64, v._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t3 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t3 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t3 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t3 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t3 = none()
            match _t3:
                case some(sIn):
                    if (a <= b):
                        return PrivSeries(value=_normalizeMapped(v._value, v._value.astype('int64').between(a, b)), domain=bool(BoolCategorical([False, True])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                    else:
                        raise ValueError()
                case none():
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1, x2), rule="PrivJail.betweenInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.addInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _add_series(self, x1: PrivSeries) -> PrivSeries:
        def __rule():
            v1 = self
            v2 = x1
            out = _normalizeZipped(v1._value, v2._value, ((n := min(v1._value.values.shape[0], v2._value.values.shape[0])), ((l := v1._value.iloc[:n]), ((r := v2._value.iloc[:n]), pd.Series((np.asarray(l.astype('int64').array, dtype='int64') + np.asarray(r.astype('int64').array, dtype='int64')).tolist(), index=l.index, name=l.name, dtype='int64'))[-1])[-1])[-1])
            match (int64, v1._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match (int64, v2._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t3 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t3 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t3 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t3 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t3 = none()
            match (_t2, _t3):
                case (some(s1), some(s2)):
                    if (v1._align == v2._align):
                        return PrivSeries(value=out, domain=int64(IntAny()), align=v1._align, bound=_zipWithSeriesBound(v1, v2), unit=row(), maxRecords=v1._maxRecords)
                    else:
                        raise AlignmentMismatchError()
                case (x, x_2):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.addInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.subInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _sub_series(self, x1: PrivSeries) -> PrivSeries:
        def __rule():
            v1 = self
            v2 = x1
            out = _normalizeZipped(v1._value, v2._value, ((n := min(v1._value.values.shape[0], v2._value.values.shape[0])), ((l := v1._value.iloc[:n]), ((r := v2._value.iloc[:n]), pd.Series((np.asarray(l.astype('int64').array, dtype='int64') - np.asarray(r.astype('int64').array, dtype='int64')).tolist(), index=l.index, name=l.name, dtype='int64'))[-1])[-1])[-1])
            match (int64, v1._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match (int64, v2._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t3 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t3 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t3 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t3 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t3 = none()
            match (_t2, _t3):
                case (some(s1), some(s2)):
                    if (v1._align == v2._align):
                        return PrivSeries(value=out, domain=int64(IntAny()), align=v1._align, bound=_zipWithSeriesBound(v1, v2), unit=row(), maxRecords=v1._maxRecords)
                    else:
                        raise AlignmentMismatchError()
                case (x, x_2):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.subInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.mulInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _mul_series(self, x1: PrivSeries) -> PrivSeries:
        def __rule():
            v1 = self
            v2 = x1
            out = _normalizeZipped(v1._value, v2._value, ((n := min(v1._value.values.shape[0], v2._value.values.shape[0])), ((l := v1._value.iloc[:n]), ((r := v2._value.iloc[:n]), pd.Series((np.asarray(l.astype('int64').array, dtype='int64') * np.asarray(r.astype('int64').array, dtype='int64')).tolist(), index=l.index, name=l.name, dtype='int64'))[-1])[-1])[-1])
            match (int64, v1._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match (int64, v2._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t3 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t3 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t3 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t3 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t3 = none()
            match (_t2, _t3):
                case (some(s1), some(s2)):
                    if (v1._align == v2._align):
                        return PrivSeries(value=out, domain=int64(IntAny()), align=v1._align, bound=_zipWithSeriesBound(v1, v2), unit=row(), maxRecords=v1._maxRecords)
                    else:
                        raise AlignmentMismatchError()
                case (x, x_2):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.mulInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.ltInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _lt_series(self, x1: PrivSeries) -> PrivSeries:
        def __rule():
            v1 = self
            v2 = x1
            out = _normalizeZipped(v1._value, v2._value, ((n := min(v1._value.values.shape[0], v2._value.values.shape[0])), ((l := v1._value.iloc[:n]), ((r := v2._value.iloc[:n]), pd.Series(np.less(np.asarray(l.astype('int64').array, dtype='int64'), np.asarray(r.astype('int64').array, dtype='int64')).tolist(), index=l.index, name=l.name, dtype='bool'))[-1])[-1])[-1])
            match (int64, v1._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match (int64, v2._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t3 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t3 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t3 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t3 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t3 = none()
            match (_t2, _t3):
                case (some(s1), some(s2)):
                    if (v1._align == v2._align):
                        return PrivSeries(value=out, domain=bool(BoolCategorical([False, True])), align=v1._align, bound=_zipWithSeriesBound(v1, v2), unit=row(), maxRecords=v1._maxRecords)
                    else:
                        raise AlignmentMismatchError()
                case (x, x_2):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.ltInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.leInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _le_series(self, x1: PrivSeries) -> PrivSeries:
        def __rule():
            v1 = self
            v2 = x1
            out = _normalizeZipped(v1._value, v2._value, ((n := min(v1._value.values.shape[0], v2._value.values.shape[0])), ((l := v1._value.iloc[:n]), ((r := v2._value.iloc[:n]), pd.Series(np.less_equal(np.asarray(l.astype('int64').array, dtype='int64'), np.asarray(r.astype('int64').array, dtype='int64')).tolist(), index=l.index, name=l.name, dtype='bool'))[-1])[-1])[-1])
            match (int64, v1._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match (int64, v2._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t3 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t3 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t3 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t3 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t3 = none()
            match (_t2, _t3):
                case (some(s1), some(s2)):
                    if (v1._align == v2._align):
                        return PrivSeries(value=out, domain=bool(BoolCategorical([False, True])), align=v1._align, bound=_zipWithSeriesBound(v1, v2), unit=row(), maxRecords=v1._maxRecords)
                    else:
                        raise AlignmentMismatchError()
                case (x, x_2):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.leInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.gtInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _gt_series(self, x1: PrivSeries) -> PrivSeries:
        def __rule():
            v1 = self
            v2 = x1
            out = _normalizeZipped(v1._value, v2._value, ((n := min(v1._value.values.shape[0], v2._value.values.shape[0])), ((l := v1._value.iloc[:n]), ((r := v2._value.iloc[:n]), pd.Series(np.greater(np.asarray(l.astype('int64').array, dtype='int64'), np.asarray(r.astype('int64').array, dtype='int64')).tolist(), index=l.index, name=l.name, dtype='bool'))[-1])[-1])[-1])
            match (int64, v1._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match (int64, v2._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t3 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t3 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t3 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t3 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t3 = none()
            match (_t2, _t3):
                case (some(s1), some(s2)):
                    if (v1._align == v2._align):
                        return PrivSeries(value=out, domain=bool(BoolCategorical([False, True])), align=v1._align, bound=_zipWithSeriesBound(v1, v2), unit=row(), maxRecords=v1._maxRecords)
                    else:
                        raise AlignmentMismatchError()
                case (x, x_2):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.gtInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.geInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _ge_series(self, x1: PrivSeries) -> PrivSeries:
        def __rule():
            v1 = self
            v2 = x1
            out = _normalizeZipped(v1._value, v2._value, ((n := min(v1._value.values.shape[0], v2._value.values.shape[0])), ((l := v1._value.iloc[:n]), ((r := v2._value.iloc[:n]), pd.Series(np.greater_equal(np.asarray(l.astype('int64').array, dtype='int64'), np.asarray(r.astype('int64').array, dtype='int64')).tolist(), index=l.index, name=l.name, dtype='bool'))[-1])[-1])[-1])
            match (int64, v1._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match (int64, v2._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t3 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t3 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t3 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t3 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t3 = none()
            match (_t2, _t3):
                case (some(s1), some(s2)):
                    if (v1._align == v2._align):
                        return PrivSeries(value=out, domain=bool(BoolCategorical([False, True])), align=v1._align, bound=_zipWithSeriesBound(v1, v2), unit=row(), maxRecords=v1._maxRecords)
                    else:
                        raise AlignmentMismatchError()
                case (x, x_2):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.geInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.eqInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _eq_series(self, x1: PrivSeries) -> PrivSeries:
        def __rule():
            v1 = self
            v2 = x1
            out = _normalizeZipped(v1._value, v2._value, ((n := min(v1._value.values.shape[0], v2._value.values.shape[0])), ((l := v1._value.iloc[:n]), ((r := v2._value.iloc[:n]), pd.Series(np.equal(np.asarray(l.astype('int64').array, dtype='int64'), np.asarray(r.astype('int64').array, dtype='int64')).tolist(), index=l.index, name=l.name, dtype='bool'))[-1])[-1])[-1])
            match (int64, v1._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match (int64, v2._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t3 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t3 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t3 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t3 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t3 = none()
            match (_t2, _t3):
                case (some(s1), some(s2)):
                    if (v1._align == v2._align):
                        return PrivSeries(value=out, domain=bool(BoolCategorical([False, True])), align=v1._align, bound=_zipWithSeriesBound(v1, v2), unit=row(), maxRecords=v1._maxRecords)
                    else:
                        raise AlignmentMismatchError()
                case (x, x_2):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.eqInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.neInt64SeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _ne_series(self, x1: PrivSeries) -> PrivSeries:
        def __rule():
            v1 = self
            v2 = x1
            out = _normalizeZipped(v1._value, v2._value, ((n := min(v1._value.values.shape[0], v2._value.values.shape[0])), ((l := v1._value.iloc[:n]), ((r := v2._value.iloc[:n]), pd.Series(np.not_equal(np.asarray(l.astype('int64').array, dtype='int64'), np.asarray(r.astype('int64').array, dtype='int64')).tolist(), index=l.index, name=l.name, dtype='bool'))[-1])[-1])[-1])
            match (int64, v1._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match (int64, v2._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t3 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t3 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t3 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t3 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t3 = none()
            match (_t2, _t3):
                case (some(s1), some(s2)):
                    if (v1._align == v2._align):
                        return PrivSeries(value=out, domain=bool(BoolCategorical([False, True])), align=v1._align, bound=_zipWithSeriesBound(v1, v2), unit=row(), maxRecords=v1._maxRecords)
                    else:
                        raise AlignmentMismatchError()
                case (x, x_2):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.neInt64SeriesRule", kind="method")

    # auto-generated from `PrivJail.andBoolSeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _and_series(self, x1: PrivSeries) -> PrivSeries:
        def __rule():
            v1 = self
            v2 = x1
            out = _normalizeZipped(v1._value, v2._value, ((n := min(v1._value.values.shape[0], v2._value.values.shape[0])), ((l := v1._value.iloc[:n]), ((r := v2._value.iloc[:n]), pd.Series(np.logical_and(np.asarray(l.astype('bool').array, dtype=bool), np.asarray(r.astype('bool').array, dtype=bool)).tolist(), index=l.index, name=l.name, dtype='bool'))[-1])[-1])[-1])
            match (bool, v1._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match (bool, v2._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t3 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t3 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t3 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t3 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t3 = none()
            match (_t2, _t3):
                case (some(s1), some(s2)):
                    if (v1._align == v2._align):
                        return PrivSeries(value=out, domain=bool(BoolCategorical([False, True])), align=v1._align, bound=_zipWithSeriesBound(v1, v2), unit=row(), maxRecords=v1._maxRecords)
                    else:
                        raise AlignmentMismatchError()
                case (x, x_2):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.andBoolSeriesRule", kind="method")

    # auto-generated from `PrivJail.orBoolSeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def _or_series(self, x1: PrivSeries) -> PrivSeries:
        def __rule():
            v1 = self
            v2 = x1
            out = _normalizeZipped(v1._value, v2._value, ((n := min(v1._value.values.shape[0], v2._value.values.shape[0])), ((l := v1._value.iloc[:n]), ((r := v2._value.iloc[:n]), pd.Series(np.logical_or(np.asarray(l.astype('bool').array, dtype=bool), np.asarray(r.astype('bool').array, dtype=bool)).tolist(), index=l.index, name=l.name, dtype='bool'))[-1])[-1])[-1])
            match (bool, v1._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t2 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t2 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t2 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t2 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t2 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t2 = none()
            match (bool, v2._domain):
                case (_pe0, int64(s)) if _pe0 is int64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is int64:
                    _t3 = none()
                case (_pe0, uint64(s)) if _pe0 is uint64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is uint64:
                    _t3 = none()
                case (_pe0, bool(s)) if _pe0 is bool:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is bool:
                    _t3 = none()
                case (_pe0, string(s)) if _pe0 is string:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is string:
                    _t3 = none()
                case (_pe0, float64(s)) if _pe0 is float64:
                    _t3 = some(s)
                case (_pe0, x) if _pe0 is float64:
                    _t3 = none()
            match (_t2, _t3):
                case (some(s1), some(s2)):
                    if (v1._align == v2._align):
                        return PrivSeries(value=out, domain=bool(BoolCategorical([False, True])), align=v1._align, bound=_zipWithSeriesBound(v1, v2), unit=row(), maxRecords=v1._maxRecords)
                    else:
                        raise AlignmentMismatchError()
                case (x, x_2):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.orBoolSeriesRule", kind="method")

    def __init__(
        self,
        value: pd.Series[Any],
        domain: ValueDomain,
        align: int,
        bound: int | none | some[int] | None,
        maxRecords: int | none | some[int] | None,
        unit: row | series_user = row(),
        *,
        accountant: Accountant[Any] | None = None,
    ) -> None:
        if not isinstance(value, pd.Series):
            raise TypeError("PrivSeries raw value must be a pd.Series")
        _check_nonnegative_int("align", align)

        self._value = value
        self._domain = domain
        self._align = align
        self._bound = _normalize_optional_int("bound", bound)
        if not isinstance(unit, (row, series_user)):
            raise TypeError("unit must be row() or series_user(...)")
        self._unit = unit
        self._maxRecords = _normalize_optional_int("maxRecords", maxRecords)
        init_accountant(self, accountant)

    @egrpc.property
    def accountant(self) -> Accountant[Any]:
        return self._accountant

    @accountant.setter
    def accountant(self, accountant: Accountant[Any]) -> None:
        assign_accountant(self, accountant)

    def _get_dummy_ser(self, n_rows: int = 3) -> pd.Series:
        # Keep REPL display value-redacted. The series name is not currently
        # verified public metadata in privjail, so it is intentionally omitted.
        index = list(range(n_rows)) + ["..."]
        dummy_data = ["***" for _ in range(n_rows)] + ["..."]
        return pd.Series(dummy_data, index=index)

    def _display_domain(self) -> ValueDomain:
        fields = getattr(self, "__dict__", {})
        if "_domain" in fields:
            return self._domain
        return self.domain

    def _display_dtype(self) -> str:
        return public_domain_view(self._display_domain()).dtype

    def __str__(self) -> str:
        with pd.option_context("display.show_dimensions", False):
            return self._get_dummy_ser().__str__().replace(
                "dtype: object",
                f"dtype: {self._display_dtype()}",
            )

    def __repr__(self) -> str:
        with pd.option_context("display.show_dimensions", False):
            return self._get_dummy_ser().__repr__().replace(
                "dtype: object",
                f"dtype: {self._display_dtype()}",
            )

    def astype(self, dtype: Any) -> PrivSeries:
        target_is_int64 = (
            dtype is int64
            or pd.api.types.pandas_dtype(dtype) == pd.api.types.pandas_dtype("int64")
        )
        if not target_is_int64:
            raise TypeError(
                f"PrivSeries.astype: target {dtype!r} is not backed by a verified rule"
            )
        if self.domain.kind == "uint64":
            return self._astype_int64_from_uint64()
        if self.domain.kind == "bool":
            return self._astype_int64_from_bool()
        if self.domain.kind == "int64":
            return self
        raise DomainMismatchError()

    def _integer_const_rhs(self, other: Any) -> int:
        if isinstance(other, builtins.bool) or not isinstance(other, Integral):
            raise TypeError("PrivSeries const comparison requires an integer RHS")
        return int(other)

    def _int64_const_rhs(self, other: Any) -> int:
        if self.domain.kind != "int64":
            raise DomainMismatchError()
        value = self._integer_const_rhs(other)
        if value < -(2**63) or value > 2**63 - 1:
            raise ValueError("PrivSeries int64 const operation requires an Int64 RHS")
        return value

    def _uint64_const_rhs(self, other: Any) -> int:
        if self.domain.kind != "uint64":
            raise DomainMismatchError()
        value = self._integer_const_rhs(other)
        if value < 0:
            raise ValueError("PrivSeries uint64 const comparison requires a nonnegative RHS")
        if value > 2**64 - 1:
            raise ValueError("PrivSeries uint64 const comparison requires a UInt64 RHS")
        return value

    def _bool_const_rhs(self, other: Any) -> bool:
        if self.domain.kind != "bool":
            raise DomainMismatchError()
        if not isinstance(other, builtins.bool):
            raise TypeError("PrivSeries bool const operation requires a bool RHS")
        return other

    def _float64_const_rhs(self, other: Any) -> float:
        if self.domain.kind != "float64":
            raise DomainMismatchError()
        if isinstance(other, builtins.bool) or not isinstance(other, Real):
            raise TypeError("PrivSeries float64 const comparison requires a numeric RHS")
        value = float(other)
        if not math.isfinite(value):
            raise ValueError("PrivSeries float64 const comparison requires a finite RHS")
        return value

    def _string_const_rhs(self, other: Any) -> str:
        if self.domain.kind != "string":
            raise DomainMismatchError()
        if not isinstance(other, str):
            raise TypeError("PrivSeries string const comparison requires a string RHS")
        return other

    def _series_rhs(self, other: Any) -> PrivSeries:
        if not isinstance(other, PrivSeries):
            raise TypeError("PrivSeries binary operation requires a PrivSeries RHS")
        return other

    def clip(self, lower: Any, upper: Any) -> PrivSeries:
        if self.domain.kind == "int64":
            return self._clip_int64(
                self._int64_const_rhs(lower),
                self._int64_const_rhs(upper),
            )
        if self.domain.kind == "float64":
            return self._clip_float64(
                self._float64_const_rhs(lower),
                self._float64_const_rhs(upper),
            )
        raise DomainMismatchError()

    def between(self, left: Any, right: Any) -> PrivSeries:
        if self.domain.kind != "int64":
            raise DomainMismatchError()
        return self._between_int64(
            self._int64_const_rhs(left),
            self._int64_const_rhs(right),
        )

    @property
    def shape(self) -> tuple[PrivInt]:
        return (self.size,)

    @property
    def ndim(self) -> int:
        return 1

    def mean(self, eps: float) -> float:
        eps_each = eps / 2
        return self.sum().reveal(eps=eps_each) / self.shape[0].reveal(eps=eps_each)

    def value_counts(
        self,
        normalize: bool = False,
        sort: bool = False,
        ascending: bool = False,
        bins: int | None = None,
        dropna: bool = True,
    ) -> PrivAggSeries:
        # The verified rule returns counts in categorical domain order,
        # matching pandas `value_counts(sort=False)`. Other pandas modes
        # need separate verified rules before they can be exposed.
        if normalize is not False:
            raise NotImplementedError("privjail.value_counts currently supports normalize=False only")
        if sort is not False:
            raise NotImplementedError("privjail.value_counts currently supports sort=False only")
        if ascending is not False:
            raise NotImplementedError("privjail.value_counts currently supports ascending=False only")
        if bins is not None:
            raise NotImplementedError("privjail.value_counts currently does not support bins")
        if dropna is not True:
            raise NotImplementedError("privjail.value_counts currently supports dropna=True only")
        return self._value_counts()

    def __add__(self, other: Any) -> PrivSeries:
        if isinstance(other, PrivSeries):
            return self._add_series(other)
        return self._add_const(self._int64_const_rhs(other))

    def __radd__(self, other: Any) -> PrivSeries:
        return self._add_const(self._int64_const_rhs(other))

    def __sub__(self, other: Any) -> PrivSeries:
        if isinstance(other, PrivSeries):
            return self._sub_series(other)
        return self._sub_const(self._int64_const_rhs(other))

    def __mul__(self, other: Any) -> PrivSeries:
        if isinstance(other, PrivSeries):
            return self._mul_series(other)
        return self._mul_const(self._int64_const_rhs(other))

    def __rmul__(self, other: Any) -> PrivSeries:
        return self._mul_const(self._int64_const_rhs(other))

    def __gt__(self, other: int | bool | str | float | PrivSeries) -> PrivSeries:
        if isinstance(other, PrivSeries):
            return self._gt_series(other)
        if self.domain.kind == "int64":
            return self._gt_const(self._int64_const_rhs(other))
        if self.domain.kind == "uint64":
            return self._gt_const_uint64(self._uint64_const_rhs(other))
        if self.domain.kind == "float64":
            return self._gt_const_float64(self._float64_const_rhs(other))
        raise DomainMismatchError()

    def __lt__(self, other: int | bool | str | float | PrivSeries) -> PrivSeries:
        if isinstance(other, PrivSeries):
            return self._lt_series(other)
        if self.domain.kind == "int64":
            return self._lt_const(self._int64_const_rhs(other))
        if self.domain.kind == "uint64":
            return self._lt_const_uint64(self._uint64_const_rhs(other))
        if self.domain.kind == "float64":
            return self._lt_const_float64(self._float64_const_rhs(other))
        raise DomainMismatchError()

    def __ge__(self, other: int | bool | str | float | PrivSeries) -> PrivSeries:
        if isinstance(other, PrivSeries):
            return self._ge_series(other)
        if self.domain.kind == "int64":
            return self._ge_const(self._int64_const_rhs(other))
        if self.domain.kind == "uint64":
            return self._ge_const_uint64(self._uint64_const_rhs(other))
        if self.domain.kind == "float64":
            return self._ge_const_float64(self._float64_const_rhs(other))
        raise DomainMismatchError()

    def __le__(self, other: int | bool | str | float | PrivSeries) -> PrivSeries:
        if isinstance(other, PrivSeries):
            return self._le_series(other)
        if self.domain.kind == "int64":
            return self._le_const(self._int64_const_rhs(other))
        if self.domain.kind == "uint64":
            return self._le_const_uint64(self._uint64_const_rhs(other))
        if self.domain.kind == "float64":
            return self._le_const_float64(self._float64_const_rhs(other))
        raise DomainMismatchError()

    def __eq__(self, other: int | bool | str | float | PrivSeries) -> PrivSeries:  # type: ignore[override]
        if isinstance(other, PrivSeries):
            return self._eq_series(other)
        if self.domain.kind == "int64":
            return self._eq_const(self._int64_const_rhs(other))
        if self.domain.kind == "uint64":
            return self._eq_const_uint64(self._uint64_const_rhs(other))
        if self.domain.kind == "bool":
            return self._eq_const_bool(self._bool_const_rhs(other))
        if self.domain.kind == "string":
            return self._eq_const_string(self._string_const_rhs(other))
        raise DomainMismatchError()

    def __ne__(self, other: int | bool | str | float | PrivSeries) -> PrivSeries:  # type: ignore[override]
        if isinstance(other, PrivSeries):
            return self._ne_series(other)
        if self.domain.kind == "int64":
            return self._ne_const(self._int64_const_rhs(other))
        if self.domain.kind == "uint64":
            return self._ne_const_uint64(self._uint64_const_rhs(other))
        if self.domain.kind == "bool":
            return self._ne_const_bool(self._bool_const_rhs(other))
        if self.domain.kind == "string":
            return self._ne_const_string(self._string_const_rhs(other))
        raise DomainMismatchError()

    def __and__(self, other: bool | PrivSeries) -> PrivSeries:
        if isinstance(other, PrivSeries):
            return self._and_series(other)
        return self._and_const_bool(self._bool_const_rhs(other))

    def __rand__(self, other: Any) -> PrivSeries:
        if isinstance(other, PrivSeries):
            return other._and_series(self)
        return self._and_const_bool(self._bool_const_rhs(other))

    def __or__(self, other: bool | PrivSeries) -> PrivSeries:
        if isinstance(other, PrivSeries):
            return self._or_series(other)
        return self._or_const_bool(self._bool_const_rhs(other))

    def __ror__(self, other: Any) -> PrivSeries:
        if isinstance(other, PrivSeries):
            return other._or_series(self)
        return self._or_const_bool(self._bool_const_rhs(other))


def _maxAbs_q(d):
    match ((some(d.lo) if d.lo is not None else none()), (some(d.hi) if d.hi is not None else none())):
        case (some(lo), some(hi)):
            _ret = some(max(abs(lo), abs(hi)))
        case (x, x_2):
            _ret = none()
    return _ret


def _boundOpt(v):
    match v._unit:
        case row():
            _ret = v._bound
        case series_user(maxFreq):
            _ret = none()
    return _ret


def _finiteBound(v):
    match _boundOpt(v):
        case some(n):
            _ret = ok(n)
        case none():
            _ret = error(DomainUnboundedError("operation requires a finite standalone sensitivity bound"))
    return _ret


def _normalizeMapped(source, result):
    if (result.values.shape[0] == source.values.shape[0]):
        _ret = result.set_axis(source.index)
    else:
        _ret = result.reset_index(drop=True)
    return _ret


def _normalizeZipped(left, right, result):
    n = min(left.values.shape[0], right.values.shape[0])
    if (result.values.shape[0] == n):
        _ret = result.set_axis(left.iloc[:n].index)
    else:
        _ret = result.reset_index(drop=True)
    return _ret


def _intMaxAbs_q(x):
    match x:
        case int64(IntRange(d)):
            _ret = _maxAbs_q(d)
        case x_2:
            _ret = none()
    return _ret


def _zipWithSeriesBound(v1, v2):
    match (v1._unit, v2._unit):
        case (row(), row()):
            _ret = v1._bound
        case (x, x_2):
            _ret = none()
    return _ret
