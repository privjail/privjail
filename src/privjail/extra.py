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

import egrpc
import numpy as np
import pandas as pd

from .accountant import post_rule_inherit_accountant
from .pandas.domain import (
    BoolCategorical,
    FloatCategorical,
    IntCategorical,
    StringCategorical,
    bool,
    float64,
    int64,
    nullableBool,
    nullableFloat64,
    nullableInt64,
    nullableString,
    nullableUInt64,
    string,
    uint64,
)
from .pandas.series import PrivSeries
from .runtime import (
    AlignmentMismatchError,
    DomainMismatchError,
    DomainUnboundedError,
    error,
    none,
    ok,
    some,
)
from .runtime import eval_context as _pj_eval_context
from .scalar import PrivFloat
from .unit import row

_GINI_EXACT_INT_LIMIT = 1 << 53
_GINI_INT64_MAX = (1 << 63) - 1
_GINI_MAX_SCALE_K = 52


# auto-generated from `PrivJail.Extra.giniScoreSeriesRule` (template `@privjail: def_function`)
@egrpc.function
def _gini_score_series(x1: PrivSeries, x2: PrivSeries, x3: int) -> PrivFloat:
    def __rule():
        index = x1
        columns = x2
        k = x3
        match index._maxRecords:
            case none():
                raise DomainUnboundedError("giniScoreSeriesRule requires index.maxRecords to be set")
            case some(N):
                if ((k < 63) and (((max(1, N) * (2 ** k)) <= (2 ** 53)) and (((max(1, N) * max(1, N)) * (2 ** k)) <= abs(9223372036854775807)))):
                    if (index._align == columns._align):
                        match columns._unit:
                            case row():
                                match index._domain:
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
                                match _t3:
                                    case none():
                                        raise DomainMismatchError("giniScoreSeriesRule requires categorical index Series")
                                    case some(rowTargets):
                                        match columns._domain:
                                            case string(StringCategorical(cd)):
                                                _t3 = some(cd)
                                            case x:
                                                _t3 = none()
                                        match _t3:
                                            case none():
                                                raise DomainMismatchError("giniScoreSeriesRule requires string categorical columns Series")
                                            case some(colTargets):
                                                match _finiteBound(index):
                                                    case ok(B):
                                                        return PrivFloat(valueInt=_giniScoreStringColumnsFixed(rowTargets, colTargets, index._value, columns._value, k), k=k, boundInt=((2 * B) * (2 ** k)))
                                                    case error(e):
                                                        raise e
                            case x:
                                raise DomainMismatchError("giniScoreSeriesRule requires row-level columns Series")
                    else:
                        raise AlignmentMismatchError("giniScoreSeriesRule requires aligned Series")
                else:
                    raise ValueError("giniScoreSeriesRule fixed-point execution envelope exceeded")
    return post_rule_inherit_accountant(__rule(), inputs=(x1, x2, x3), rule="PrivJail.Extra.giniScoreSeriesRule", kind="function")


def _check_nonnegative_int(name: str, value: int) -> None:
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative int")


def _auto_gini_scale_k(index: PrivSeries) -> int:
    max_records = index.maxRecords
    if not isinstance(max_records, some):
        raise DomainUnboundedError("gini_score requires maxRecords for automatic k")

    n_records = int(max_records.payload)
    n_envelope = max(1, n_records)
    # The extracted scorer evaluates count^2 * scale in pandas int64.  The
    # final score also stays inside the exact float64 integer envelope used
    # when fixed-point PrivFloat values are materialized.
    exact_float_scale = _GINI_EXACT_INT_LIMIT // n_envelope
    int64_intermediate_scale = _GINI_INT64_MAX // (n_envelope * n_envelope)
    max_scale = min(exact_float_scale, int64_intermediate_scale)
    if max_scale < 1:
        raise ValueError(
            "gini_score cannot choose a safe fixed-point scale for maxRecords"
        )
    return min(_GINI_MAX_SCALE_K, max_scale.bit_length() - 1)


def _normalize_gini_scale_k(index: PrivSeries, k: int | None) -> int:
    if k is None:
        return _auto_gini_scale_k(index)
    _check_nonnegative_int("k", k)
    return int(k)


def gini_score(index: PrivSeries, target: PrivSeries, k: int | None = None) -> PrivFloat:
    if not isinstance(index, PrivSeries) or not isinstance(target, PrivSeries):
        raise TypeError("pj.extra.gini_score requires PrivSeries index and target")

    scale_k = _normalize_gini_scale_k(index, k)
    return _gini_score_series(index, target, scale_k)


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


def _crosstabStringColumns(rowTargets, colTargets, index, columns):
    n = min(index.values.shape[0], columns.values.shape[0])
    n_2 = min(index.values.shape[0], columns.values.shape[0])
    left = index.iloc[:n_2]
    right = columns.iloc[:n_2]
    leftValues = np.asarray(left)
    rightValues = np.asarray(right)
    observed = pd.crosstab(leftValues, rightValues, values=None, rownames=None, colnames=None, aggfunc=None, margins=False, margins_name='All', dropna=True, normalize=False)
    cols = observed.reindex(colTargets, axis='columns', fill_value=0)
    rows = cols.reindex(rowTargets, fill_value=0)
    _ret = rows.astype('int64')
    return _ret


def _giniScoreStringColumnsFixed(rowTargets, colTargets, index, columns, k):
    match colTargets:
        case []:
            _ret = 0
        case [head, *tail]:
            counts = _crosstabStringColumns(rowTargets, colTargets, index, columns)
            rowTotals = counts.sum(axis=1)
            rowSquares = (counts * counts).sum(axis=1)
            nonempty = (rowTotals != 0)
            denominators = rowTotals.where(nonempty, 1)
            scaledSquares = (rowSquares * ((((2 ** k) + 9223372036854775808) % 18446744073709551616) - 9223372036854775808))
            n = min(scaledSquares.values.shape[0], denominators.values.shape[0])
            l = scaledSquares.iloc[:n]
            r = denominators.iloc[:n]
            quotients = pd.Series(_pj_eval_context(np.errstate(divide='ignore', invalid='ignore', over='ignore'), (lambda : np.floor_divide(np.asarray(l.astype('int64').array, dtype='int64'), np.asarray(r.astype('int64').array, dtype='int64')).tolist())), index=l.index, name=l.name, dtype='int64')
            scaledTotals = (rowTotals * ((((2 ** k) + 9223372036854775808) % 18446744073709551616) - 9223372036854775808))
            n = min(quotients.values.shape[0], scaledTotals.values.shape[0])
            l = quotients.iloc[:n]
            r = scaledTotals.iloc[:n]
            contributions = pd.Series((np.asarray(l.astype('int64').array, dtype='int64') - np.asarray(r.astype('int64').array, dtype='int64')).tolist(), index=l.index, name=l.name, dtype='int64')
            _ret = int(contributions.where(nonempty, 0).sum())
    return _ret
