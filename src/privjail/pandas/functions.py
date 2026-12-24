# Copyright 2025 TOYOTA MOTOR CORPORATION.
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
from collections.abc import Sequence as SequenceABC
import math
from numbers import Integral
from numbers import Real

import egrpc
import numpy as np
import pandas as pd

import privjail.runtime as privjail

from ..accountant import post_rule_inherit_accountant
from ..runtime import (
    AlignmentMismatchError,
    DomainMismatchError,
    DomainUnboundedError,
    error,
    none,
    ok,
    some,
)
from ..unit import row
from ..util import DPError
from .aggregate import AggBound, PrivAggDataFrame, aggScalarNat, flat
from .domain import (
    BoolCategorical,
    FloatCategorical,
    FloatRange,
    IntAny,
    IntCategorical,
    IntRange,
    StringCategorical,
    bool,
    float64,
    int64,
    interval,
    nullableBool,
    nullableFloat64,
    nullableInt64,
    nullableString,
    nullableUInt64,
    string,
    uint64,
)
from .series import PrivSeries



# auto-generated from `PrivJail.crosstabSeriesRule` (template `@privjail: def_function`)
@egrpc.function
def _crosstab_verified(x1: PrivSeries, x2: PrivSeries) -> PrivAggDataFrame:
    def __rule():
        index = x1
        columns = x2
        match index._maxRecords:
            case none():
                raise DomainUnboundedError("crosstabSeriesRule requires index.maxRecords to be set")
            case some(N):
                if (N < (2 ** 63)):
                    if (index._align == columns._align):
                        if (columns._unit == row()):
                            match index._domain:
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
                            match _t2:
                                case none():
                                    raise DomainMismatchError("crosstabSeriesRule requires categorical index Series")
                                case some(rowTargets):
                                    match columns._domain:
                                        case string(StringCategorical(cd)):
                                            _t2 = some(cd)
                                        case x:
                                            _t2 = none()
                                    match _t2:
                                        case none():
                                            raise DomainMismatchError("crosstabSeriesRule requires string categorical columns Series")
                                        case some(colTargets):
                                            match _finiteBound(index):
                                                case ok(B):
                                                    return PrivAggDataFrame(value=_crosstabStringColumns(rowTargets, colTargets, index._value, columns._value), layout=flat(), domain=[int64(IntAny())], bound=[AggBound(l0=none(), l1=some(aggScalarNat(B)), linf=none(), l2=none())])
                                                case error(e):
                                                    raise e
                        else:
                            raise DomainMismatchError("crosstabSeriesRule requires row-level columns Series")
                    else:
                        raise AlignmentMismatchError("crosstabSeriesRule requires aligned Series")
                else:
                    raise ValueError("crosstabSeriesRule requires index.maxRecords < 2^63 for Int64 fit")
    return post_rule_inherit_accountant(__rule(), inputs=(x1, x2), rule="PrivJail.crosstabSeriesRule", kind="function")

# auto-generated from `PrivJail.quantizeFloat64SeriesRule` (template `@privjail: def_function`)
@egrpc.function
def _quantize_float64(x1: PrivSeries, x2: float, x3: float, x4: int) -> PrivSeries:
    def __rule():
        v = x1
        a = x2
        b = x3
        cc = x4
        match (float64, v._domain):
            case (_pe0, int64(s)) if _pe0 is int64:
                _t4 = some(s)
            case (_pe0, x) if _pe0 is int64:
                _t4 = none()
            case (_pe0, uint64(s)) if _pe0 is uint64:
                _t4 = some(s)
            case (_pe0, x) if _pe0 is uint64:
                _t4 = none()
            case (_pe0, bool(s)) if _pe0 is bool:
                _t4 = some(s)
            case (_pe0, x) if _pe0 is bool:
                _t4 = none()
            case (_pe0, string(s)) if _pe0 is string:
                _t4 = some(s)
            case (_pe0, x) if _pe0 is string:
                _t4 = none()
            case (_pe0, float64(s)) if _pe0 is float64:
                _t4 = some(s)
            case (_pe0, x) if _pe0 is float64:
                _t4 = none()
        match _t4:
            case some(sIn):
                if ((0 <= cc) and (((a <= b) and (math.isfinite(a) and (math.isfinite(b) and ((a <= a) and ((a <= b) and ((a <= b) and (b <= b))))))) and (int((a * float((2 ** max(int(cc), 0))))) <= int((b * float((2 ** max(int(cc), 0)))))))):
                    return PrivSeries(value=_normalizeMapped(v._value, _quantizeFloat(a, b, float((2 ** max(int(cc), 0))), int((a * float((2 ** max(int(cc), 0))))), int((b * float((2 ** max(int(cc), 0))))), v._value)), domain=int64(IntRange(interval(int((a * float((2 ** max(int(cc), 0))))), int((b * float((2 ** max(int(cc), 0)))))))), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                else:
                    raise ValueError()
            case none():
                raise DomainMismatchError()
    return post_rule_inherit_accountant(__rule(), inputs=(x1, x2, x3, x4), rule="PrivJail.quantizeFloat64SeriesRule", kind="function")

# auto-generated from `PrivJail.cutNullableInt64SeriesRule` (template `@privjail: def_function`)
@egrpc.function
def _cut_int64_nullable(x1: PrivSeries, x2: int, x3: int, x4: int) -> PrivSeries:
    def __rule():
        v = x1
        lo = x2
        width = x3
        nbins = x4
        match (int64, v._domain):
            case (_pe0, int64(s)) if _pe0 is int64:
                _t4 = some(s)
            case (_pe0, x) if _pe0 is int64:
                _t4 = none()
            case (_pe0, uint64(s)) if _pe0 is uint64:
                _t4 = some(s)
            case (_pe0, x) if _pe0 is uint64:
                _t4 = none()
            case (_pe0, bool(s)) if _pe0 is bool:
                _t4 = some(s)
            case (_pe0, x) if _pe0 is bool:
                _t4 = none()
            case (_pe0, string(s)) if _pe0 is string:
                _t4 = some(s)
            case (_pe0, x) if _pe0 is string:
                _t4 = none()
            case (_pe0, float64(s)) if _pe0 is float64:
                _t4 = some(s)
            case (_pe0, x) if _pe0 is float64:
                _t4 = none()
        match _t4:
            case some(sIn):
                if (((lambda _m4: (((lambda : False))() if isinstance(_m4, IntAny) else (((lambda d: ((lambda _m4: (((lambda lo_2, hi: ((((-(2 ** 53)) <= lo_2) and (lo_2 <= (2 ** 53))) and (((-(2 ** 53)) <= hi) and (hi <= (2 ** 53))))))(_m4[0].payload, _m4[1].payload) if (isinstance(_m4[0], some) and isinstance(_m4[1], some)) else ((lambda x, x_2: False))(_m4[0], _m4[1]))))(((some(d.lo) if d.lo is not None else none()), (some(d.hi) if d.hi is not None else none())))))(_m4.interval) if isinstance(_m4, IntRange) else ((lambda c_2: all(((((-(2 ** 53)) <= x) and (x <= (2 ** 53))) for x in c_2))))(_m4.cats)))))(sIn) and ((((-(2 ** 53)) <= lo) and (lo <= (2 ** 53))) and (((-(2 ** 53)) <= (lo + (width * nbins))) and ((lo + (width * nbins)) <= (2 ** 53))))):
                    if ((0 < nbins) and ((max(int(nbins), 0) <= (2 ** 64)) and (0 < width))):
                        return PrivSeries(value=pd.cut(v._value, bins=[((((lo + ((((width * (((i + 9223372036854775808) % 18446744073709551616) - 9223372036854775808)) + 9223372036854775808) % 18446744073709551616) - 9223372036854775808)) + 9223372036854775808) % 18446744073709551616) - 9223372036854775808) for i in list(range((max(int(nbins), 0) + 1)))], right=False, labels=False).astype('UInt64'), domain=nullableUInt64(IntCategorical([(_x % 18446744073709551616) for _x in list(range(min(max(int(nbins), 0), (2 ** 64))))])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                    else:
                        raise ValueError()
                else:
                    raise ValueError()
            case none():
                raise DomainMismatchError()
    return post_rule_inherit_accountant(__rule(), inputs=(x1, x2, x3, x4), rule="PrivJail.cutNullableInt64SeriesRule", kind="function")

# auto-generated from `PrivJail.cutNullableInt64WithFloat64LabelsSeriesRule` (template `@privjail: def_function`)
@egrpc.function
def _cut_int64_nullable_float_labels(x1: PrivSeries, x2: int, x3: int, x4: int, x5: list[float]) -> PrivSeries:
    def __rule():
        v = x1
        lo = x2
        width = x3
        nbins = x4
        labels = x5
        match (int64, v._domain):
            case (_pe0, int64(s)) if _pe0 is int64:
                _t5 = some(s)
            case (_pe0, x) if _pe0 is int64:
                _t5 = none()
            case (_pe0, uint64(s)) if _pe0 is uint64:
                _t5 = some(s)
            case (_pe0, x) if _pe0 is uint64:
                _t5 = none()
            case (_pe0, bool(s)) if _pe0 is bool:
                _t5 = some(s)
            case (_pe0, x) if _pe0 is bool:
                _t5 = none()
            case (_pe0, string(s)) if _pe0 is string:
                _t5 = some(s)
            case (_pe0, x) if _pe0 is string:
                _t5 = none()
            case (_pe0, float64(s)) if _pe0 is float64:
                _t5 = some(s)
            case (_pe0, x) if _pe0 is float64:
                _t5 = none()
        match _t5:
            case some(sIn):
                if (((lambda _m5: (((lambda : False))() if isinstance(_m5, IntAny) else (((lambda d: ((lambda _m5: (((lambda lo_2, hi: ((((-(2 ** 53)) <= lo_2) and (lo_2 <= (2 ** 53))) and (((-(2 ** 53)) <= hi) and (hi <= (2 ** 53))))))(_m5[0].payload, _m5[1].payload) if (isinstance(_m5[0], some) and isinstance(_m5[1], some)) else ((lambda x, x_2: False))(_m5[0], _m5[1]))))(((some(d.lo) if d.lo is not None else none()), (some(d.hi) if d.hi is not None else none())))))(_m5.interval) if isinstance(_m5, IntRange) else ((lambda c_2: all(((((-(2 ** 53)) <= x) and (x <= (2 ** 53))) for x in c_2))))(_m5.cats)))))(sIn) and ((((-(2 ** 53)) <= lo) and (lo <= (2 ** 53))) and (((-(2 ** 53)) <= (lo + (width * nbins))) and ((lo + (width * nbins)) <= (2 ** 53))))):
                    if (((0 < nbins) and ((max(int(nbins), 0) <= (2 ** 64)) and (0 < width))) and (((0 < len(labels)) and (all((all((((some([np.float64(_x).view(np.uint64) for _x in labels][i]) if ((0 <= i) and (i < len([np.float64(_x).view(np.uint64) for _x in labels]))) else none()) != (some([np.float64(_x).view(np.uint64) for _x in labels][j]) if ((0 <= j) and (j < len([np.float64(_x).view(np.uint64) for _x in labels]))) else none())) for i in list(range(j)))) for j in list(range(len([np.float64(_x).view(np.uint64) for _x in labels]))))) and (all((all((((some([((bits := np.float64(_x).view(np.uint64)), (0 if (bits == 9223372036854775808) else bits))[-1] for _x in labels][i]) if ((0 <= i) and (i < len([((bits := np.float64(_x).view(np.uint64)), (0 if (bits == 9223372036854775808) else bits))[-1] for _x in labels]))) else none()) != (some([((bits := np.float64(_x).view(np.uint64)), (0 if (bits == 9223372036854775808) else bits))[-1] for _x in labels][j]) if ((0 <= j) and (j < len([((bits := np.float64(_x).view(np.uint64)), (0 if (bits == 9223372036854775808) else bits))[-1] for _x in labels]))) else none())) for i in list(range(j)))) for j in list(range(len([((lambda bits: (0 if (bits == 9223372036854775808) else bits)))(np.float64(_x).view(np.uint64)) for _x in labels]))))) and all((math.isfinite(f) for f in labels))))) and (len(labels) == max(int(nbins), 0)))):
                        return PrivSeries(value=pd.cut(v._value, bins=[((((lo + ((((width * (((i + 9223372036854775808) % 18446744073709551616) - 9223372036854775808)) + 9223372036854775808) % 18446744073709551616) - 9223372036854775808)) + 9223372036854775808) % 18446744073709551616) - 9223372036854775808) for i in list(range((max(int(nbins), 0) + 1)))], right=False, labels=labels), domain=nullableFloat64(FloatCategorical([_x for _x in labels])), align=v._align, bound=_boundOpt(v), unit=row(), maxRecords=v._maxRecords)
                    else:
                        raise ValueError()
                else:
                    raise ValueError()
            case none():
                raise DomainMismatchError()
    return post_rule_inherit_accountant(__rule(), inputs=(x1, x2, x3, x4, x5), rule="PrivJail.cutNullableInt64WithFloat64LabelsSeriesRule", kind="function")


def _int_bin_edges(bins: SequenceABC[object]) -> list[int]:
    if len(bins) < 2:
        raise ValueError("cut() requires at least two bin edges")
    out: list[int] = []
    for edge in bins:
        if isinstance(edge, builtins.bool) or not isinstance(edge, Integral):
            raise NotImplementedError("privjail.cut currently supports integer bin edges only")
        out.append(int(edge))
    if any(lo >= hi for lo, hi in zip(out, out[1:])):
        raise ValueError("cut() bins must be strictly increasing")
    widths = [hi - lo for lo, hi in zip(out, out[1:])]
    width = widths[0]
    if any(w != width for w in widths):
        raise NotImplementedError("privjail.cut currently supports equal-width bins only")
    if width <= 0:
        raise ValueError("cut() bin width must be positive")
    return out


def _truncate_scaled(value: float, scale_bits: int) -> int:
    return int(value * float(2**scale_bits))


def _float_cut_params(bins: SequenceABC[object]) -> tuple[float, float, int, int, int]:
    if len(bins) < 2:
        raise ValueError("cut() requires at least two bin edges")
    edges: list[float] = []
    for edge in bins:
        if isinstance(edge, builtins.bool) or not isinstance(edge, Real):
            raise NotImplementedError("privjail.cut currently supports numeric bin edges only")
        value = float(edge)
        if not math.isfinite(value):
            raise ValueError("cut() float bins must be finite")
        edges.append(value)
    if any(lo >= hi for lo, hi in zip(edges, edges[1:])):
        raise ValueError("cut() bins must be strictly increasing")
    widths = [hi - lo for lo, hi in zip(edges, edges[1:])]
    width = widths[0]
    if any(not math.isclose(w, width, rel_tol=1e-12, abs_tol=1e-12) for w in widths):
        raise NotImplementedError("privjail.cut currently supports equal-width bins only")

    # Float cut is a visible verified composition: quantize float64
    # values onto a dyadic integer grid, then run the equal-width
    # nullable int64 cut rule. Public output labels remain UInt64 bin
    # ids unless explicit float labels are supplied.
    scale_bits = 20
    lo_q = _truncate_scaled(edges[0], scale_bits)
    hi_q = _truncate_scaled(edges[-1], scale_bits)
    width_q = max(1, _truncate_scaled(width, scale_bits))
    if lo_q > hi_q:
        raise ValueError("cut() quantized float bin bounds are invalid")
    return edges[0], edges[-1], scale_bits, lo_q, width_q


def _float_label_key(label: float) -> str:
    return float(label).hex()


def _require_int64_scaled_cut_params(
    x: PrivSeries,
    scale_bits: int,
    lo_q: int,
    width_q: int,
) -> None:
    # Int64 input with floating bins is implemented by a public dyadic
    # scale before the verified nullable int cut. Require a finite public
    # input range so the scale cannot overflow Int64 silently.
    if not isinstance(x.domain.spec, IntRange):
        raise DPError("privjail.cut with float bins currently requires int64 range metadata")
    lo = x.domain.spec.interval.lo
    hi = x.domain.spec.interval.hi
    if lo is None or hi is None:
        raise DPError("privjail.cut with float bins currently requires bounded int64 range metadata")
    scale = 2**scale_bits
    int64_lo = -(2**63)
    int64_hi = 2**63 - 1
    if lo * scale < int64_lo or hi * scale > int64_hi:
        raise ValueError("cut() int64 domain range overflows after dyadic scaling")
    if lo_q < int64_lo or lo_q > int64_hi:
        raise ValueError("cut() quantized bin lower bound is outside Int64 range")
    if width_q <= 0 or width_q > int64_hi:
        raise ValueError("cut() quantized bin width is outside Int64 range")


def _normalize_cut_float_labels(labels: SequenceABC[object] | bool | None, nbins: int) -> list[float] | None:
    if labels is False:
        return None
    if labels is None:
        # The verified rule returns UInt64 bin ids instead of pandas
        # Interval labels.
        return None
    if isinstance(labels, (str, bytes)) or not isinstance(labels, SequenceABC):
        raise NotImplementedError("privjail.cut currently supports UInt64 or float categorical labels only")
    if len(labels) != nbins:
        raise ValueError("cut() labels must have one entry per bin")
    expected = list(range(nbins))
    actual: list[int] = []
    all_integral = True
    for label in labels:
        if isinstance(label, builtins.bool) or not isinstance(label, Integral):
            all_integral = False
            break
        actual.append(int(label))
    if all_integral:
        if actual != expected:
            raise NotImplementedError("privjail.cut currently supports labels [0, ..., nbins-1] or float labels")
        return None

    float_labels: list[float] = []
    for label in labels:
        if isinstance(label, builtins.bool) or not isinstance(label, Real):
            raise NotImplementedError("privjail.cut currently supports UInt64 or float categorical labels only")
        value = float(label)
        if not math.isfinite(value):
            raise ValueError("cut() float labels must be finite")
        float_labels.append(value)
    if len({_float_label_key(label) for label in float_labels}) != len(float_labels):
        raise ValueError("cut() float labels must have unique IEEE-754 bit patterns")
    return float_labels


def cut(
    x: PrivSeries,
    bins: list[int | float],
    right: bool = True,
    labels: list[int | float] | bool | None = None,
    retbins: bool = False,
    precision: int = 3,
    include_lowest: bool = False,
) -> PrivSeries:
    # Copy-first public API shape from legacy `privjail.pandas.functions.cut`.
    # Only Lean-verified equal-width numeric binning is exposed here. Values
    # outside the edge range become nullable NA, matching pandas
    # `cut(..., right=False)` before a visible `dropna()`.
    if retbins:
        raise NotImplementedError("privjail.cut currently does not support retbins=True")
    if right is not False:
        raise NotImplementedError("privjail.cut currently supports right=False only")
    if precision != 3:
        raise NotImplementedError("privjail.cut currently ignores only the default precision")
    _ = include_lowest

    if isinstance(bins, (str, bytes)) or not isinstance(bins, SequenceABC):
        raise TypeError("cut() bins must be a sequence of numeric edges")
    nbins = len(bins) - 1
    float_labels = _normalize_cut_float_labels(labels, nbins)

    if x.domain.kind == "int64":
        if all(not isinstance(edge, builtins.bool) and isinstance(edge, Integral) for edge in bins):
            edges = _int_bin_edges(bins)
            if float_labels is not None:
                return _cut_int64_nullable_float_labels(x, edges[0], edges[1] - edges[0], nbins, float_labels)
            return _cut_int64_nullable(x, edges[0], edges[1] - edges[0], nbins)
        else:
            _lo, _hi, scale_bits, lo_q, width_q = _float_cut_params(bins)
            _require_int64_scaled_cut_params(x, scale_bits, lo_q, width_q)
            scaled = x * (2**scale_bits)
            if float_labels is not None:
                return _cut_int64_nullable_float_labels(scaled, lo_q, width_q, nbins, float_labels)
            return _cut_int64_nullable(scaled, lo_q, width_q, nbins)

    if x.domain.kind == "float64":
        lo, hi, scale_bits, lo_q, width_q = _float_cut_params(bins)
        if not isinstance(x.domain.spec, FloatRange):
            raise DPError("privjail.cut currently requires float64 range metadata")
        domain_interval = x.domain.spec.interval
        # Quantize over the declared input range, not the bin range.  This
        # keeps valid out-of-window cells outside the integer cut interval
        # instead of clipping them into boundary bins.
        quantized = _quantize_float64(
            x,
            domain_interval.lo,
            domain_interval.hi,
            scale_bits,
        )
        if float_labels is not None:
            return _cut_int64_nullable_float_labels(quantized, lo_q, width_q, nbins, float_labels)
        return _cut_int64_nullable(quantized, lo_q, width_q, nbins)

    raise DPError("privjail.cut currently requires an int64 or float64 PrivSeries")


def crosstab(
    index: PrivSeries,
    columns: PrivSeries,
    values: PrivSeries | None = None,
    rownames: list[str] | None = None,
    colnames: list[str] | None = None,
    *,
    aggfunc: None = None,
    margins: bool = False,
    margins_name: str = "All",
    dropna: bool = True,
    normalize: bool | str | int = False,
) -> PrivAggDataFrame:
    # Copy-first port of src/privjail/pandas/functions.py:crosstab.
    # ULDP is not part of the current object model.

    if normalize is not False:
        raise NotImplementedError("privjail.crosstab currently supports normalize=False only")

    if values is not None or aggfunc is not None:
        raise NotImplementedError("privjail.crosstab currently supports count aggregation only")

    if margins:
        # Sensitivity must be managed separately for value counts and margins
        raise DPError("`margins=True` is not supported. Please manually calculate margins after adding noise.")

    # The verified rule currently fixes pandas `rownames=None`,
    # `colnames=None`, and `dropna=True`.
    if rownames is not None or colnames is not None:
        raise NotImplementedError
    if dropna is not True:
        raise NotImplementedError

    # Categorical metadata is carried by the Lean-backed domain spec
    # classes rather than legacy CategoryDomain.
    if not isinstance(index.domain.spec, (IntCategorical, BoolCategorical, StringCategorical)):
        raise DPError("Series for crosstab() must be of a categorical type")

    if isinstance(columns.domain.spec, StringCategorical):
        pass
    elif isinstance(columns.domain.spec, (IntCategorical, BoolCategorical)):
        # RawDataFrame column labels are `List String`, so this initial
        # verified crosstab scope rejects non-string columns.
        raise DPError("Series for crosstab() currently requires string categorical columns")
    else:
        raise DPError("Series for crosstab() must be of a categorical type")

    # Alignment and sensitivity are checked by the verified
    # crosstabSeriesRule instead of hand-written pandas plumbing.
    _ = margins_name
    return _crosstab_verified(index, columns)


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


def _normalizeMapped(source, result):
    if (result.values.shape[0] == source.values.shape[0]):
        _ret = result.set_axis(source.index)
    else:
        _ret = result.reset_index(drop=True)
    return _ret


def _quantizeFloat(lo, hi, scale, qlo, qhi, s):
    xs = s.values.astype('float64')
    clipped = xs.clip(lo, hi)
    scaled = (clipped * scale)
    ints = scaled.astype('int64')
    _ret = pd.Series([(qlo if (n < qlo) else (qhi if (qhi < n) else n)) for n in ints], index=s.index, name=s.name, dtype='int64')
    return _ret
