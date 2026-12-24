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

import warnings

import numpy as np
import pandas as pd
import pytest

import privjail as pj
import privjail.pandas as ppd
import privjail.pandas.functions as pandas_functions_module

from test.runtime_support import (
    _patch_inherit_accountant_hook,
)


def test_generated_series_not_bool_uses_raw_pandas_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = pd.Series(
        [True, False, True],
        index=pd.Index(["a", "b", "c"], name="rid"),
        name="flag",
        dtype="bool",
    )
    accountant = pj.DummyAccountant()
    series = pj.PrivSeries(
        value=value,
        domain=pj.bool(pj.boolCategorical([False, True])),
        align=5,
        bound=2,
        maxRecords=3,
        accountant=accountant,
    )
    calls: list[tuple[object, tuple[object, ...], str, str]] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        calls.append((result, inputs, rule, kind))
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    out = series.not_bool()

    pd.testing.assert_series_equal(out._value, ~value)
    assert out._value.index.equals(value.index)
    assert out._value.index.name == "rid"
    assert out._value.name == "flag"
    assert out.domain == pj.bool(pj.boolCategorical([False, True]))
    assert out.align == series.align
    assert out.bound == series.bound
    assert out.maxRecords == series.maxRecords
    assert out.accountant is accountant
    assert calls == [(out, (series,), "PrivJail.notBoolSeriesRule", "method")]


def test_generated_series_not_bool_domain_mismatch() -> None:
    series = pj.PrivSeries(
        value=pd.Series([True, False], dtype="bool"),
        domain=pj.int64(pj.any()),
        align=0,
        bound=1,
        maxRecords=2,
    )

    with pytest.raises(pj.DomainMismatchError):
        series.not_bool()


def test_generated_series_zero_arg_maps_use_raw_pandas_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accountant = pj.DummyAccountant()
    calls: list[tuple[object, tuple[object, ...], str, str]] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        calls.append((result, inputs, rule, kind))
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    int_value = pd.Series(
        [-2, 0, 3],
        index=pd.Index(["a", "b", "c"], name="rid"),
        name="score",
        dtype="int64",
    )
    int_series = pj.PrivSeries(
        value=int_value,
        domain=pj.int64(pj.intRange(pj.interval(-3, 3))),
        align=6,
        bound=4,
        maxRecords=3,
        accountant=accountant,
    )

    abs_out = abs(int_series)
    neg_out = -int_series

    pd.testing.assert_series_equal(abs_out._value, abs(int_value))
    pd.testing.assert_series_equal(neg_out._value, -int_value)
    for out in (abs_out, neg_out):
        assert out._value.index.equals(int_value.index)
        assert out._value.index.name == "rid"
        assert out._value.name == "score"
        assert out.domain == pj.int64(pj.any())
        assert out.align == int_series.align
        assert out.bound == int_series.bound
        assert out.maxRecords == int_series.maxRecords
        assert out.accountant is accountant

    uint_value = pd.Series(
        [1, 2, 3],
        index=pd.Index([10, 11, 12], name="row"),
        name="count",
        dtype="uint64",
    )
    uint_series = pj.PrivSeries(
        value=uint_value,
        domain=pj.uint64(pj.any()),
        align=7,
        bound=5,
        maxRecords=3,
        accountant=accountant,
    )
    uint_out = uint_series.astype("int64")

    pd.testing.assert_series_equal(uint_out._value, uint_value.astype("int64"))
    assert uint_out._value.index.equals(uint_value.index)
    assert uint_out._value.index.name == "row"
    assert uint_out._value.name == "count"
    assert uint_out.domain == pj.int64(pj.any())
    assert uint_out.align == uint_series.align
    assert uint_out.bound == uint_series.bound
    assert uint_out.maxRecords == uint_series.maxRecords
    assert uint_out.accountant is accountant

    bool_value = pd.Series(
        [True, False, True],
        index=pd.Index(["x", "y", "z"], name="rid"),
        name="flag",
        dtype="bool",
    )
    bool_series = pj.PrivSeries(
        value=bool_value,
        domain=pj.bool(pj.boolCategorical([False, True])),
        align=8,
        bound=6,
        maxRecords=3,
        accountant=accountant,
    )
    bool_out = bool_series.astype(pj.int64)

    pd.testing.assert_series_equal(bool_out._value, bool_value.astype("int64"))
    assert bool_out._value.index.equals(bool_value.index)
    assert bool_out._value.index.name == "rid"
    assert bool_out._value.name == "flag"
    assert bool_out.domain == pj.int64(pj.any())
    assert bool_out.align == bool_series.align
    assert bool_out.bound == bool_series.bound
    assert bool_out.maxRecords == bool_series.maxRecords
    assert bool_out.accountant is accountant

    assert calls == [
        (abs_out, (int_series,), "PrivJail.absInt64SeriesRule", "method"),
        (neg_out, (int_series,), "PrivJail.negInt64SeriesRule", "method"),
        (uint_out, (uint_series,), "PrivJail.castUInt64ToInt64SeriesRule", "method"),
        (bool_out, (bool_series,), "PrivJail.castBoolToInt64SeriesRule", "method"),
    ]


def test_generated_series_zero_arg_map_domain_mismatch() -> None:
    series = pj.PrivSeries(
        value=pd.Series([True, False], dtype="bool"),
        domain=pj.bool(pj.boolCategorical([False, True])),
        align=0,
        bound=1,
        maxRecords=2,
    )

    with pytest.raises(pj.DomainMismatchError):
        abs(series)


def test_generated_series_int_const_comparisons_use_raw_pandas_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = pd.Series(
        [-1, 1, 3],
        index=pd.Index(["a", "b", "c"], name="rid"),
        name="score",
        dtype="int64",
    )
    accountant = pj.DummyAccountant()
    series = pj.PrivSeries(
        value=value,
        domain=pj.int64(pj.intRange(pj.interval(-2, 4))),
        align=9,
        bound=7,
        maxRecords=3,
        accountant=accountant,
    )
    calls: list[tuple[object, tuple[object, ...], str, str]] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        calls.append((result, inputs, rule, kind))
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    lt_out = series < 2
    eq_out = series == 1

    pd.testing.assert_series_equal(lt_out._value, value < 2)
    pd.testing.assert_series_equal(eq_out._value, value == 1)
    for out in (lt_out, eq_out):
        assert out._value.index.equals(value.index)
        assert out._value.index.name == "rid"
        assert out._value.name == "score"
        assert out.domain == pj.bool(pj.boolCategorical([False, True]))
        assert out.align == series.align
        assert out.bound == series.bound
        assert out.maxRecords == series.maxRecords
        assert out.accountant is accountant

    assert len(calls) == 2
    assert calls[0][0] is lt_out
    assert calls[0][1][0] is series
    assert calls[0][1][1] == 2
    assert calls[0][2:] == ("PrivJail.ltConstInt64SeriesRule", "method")
    assert calls[1][0] is eq_out
    assert calls[1][1][0] is series
    assert calls[1][1][1] == 1
    assert calls[1][2:] == ("PrivJail.eqConstInt64SeriesRule", "method")


def test_generated_series_int_const_comparison_domain_mismatch() -> None:
    series = pj.PrivSeries(
        value=pd.Series([True, False], dtype="bool"),
        domain=pj.bool(pj.boolCategorical([False, True])),
        align=0,
        bound=1,
        maxRecords=2,
    )

    with pytest.raises(pj.DomainMismatchError):
        series < 1


def test_generated_series_uint64_const_comparisons_use_raw_pandas_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = pd.Series(
        [1, 2, 4],
        index=pd.Index(["a", "b", "c"], name="rid"),
        name="count",
        dtype="uint64",
    )
    accountant = pj.DummyAccountant()
    series = pj.PrivSeries(
        value=value,
        domain=pj.uint64(pj.any()),
        align=10,
        bound=8,
        maxRecords=3,
        accountant=accountant,
    )
    calls: list[tuple[object, tuple[object, ...], str, str]] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        calls.append((result, inputs, rule, kind))
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    ge_out = series >= 2
    ne_out = series != 4

    pd.testing.assert_series_equal(ge_out._value, value >= 2)
    pd.testing.assert_series_equal(ne_out._value, value != 4)
    for out in (ge_out, ne_out):
        assert out._value.index.equals(value.index)
        assert out._value.index.name == "rid"
        assert out._value.name == "count"
        assert out.domain == pj.bool(pj.boolCategorical([False, True]))
        assert out.align == series.align
        assert out.bound == series.bound
        assert out.maxRecords == series.maxRecords
        assert out.accountant is accountant

    assert len(calls) == 2
    assert calls[0][0] is ge_out
    assert calls[0][1][0] is series
    assert calls[0][1][1] == 2
    assert calls[0][2:] == ("PrivJail.geConstUInt64SeriesRule", "method")
    assert calls[1][0] is ne_out
    assert calls[1][1][0] is series
    assert calls[1][1][1] == 4
    assert calls[1][2:] == ("PrivJail.neConstUInt64SeriesRule", "method")


def test_generated_series_bool_const_ops_use_raw_pandas_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = pd.Series(
        [True, False, True],
        index=pd.Index(["x", "y", "z"], name="rid"),
        name="flag",
        dtype="bool",
    )
    accountant = pj.DummyAccountant()
    series = pj.PrivSeries(
        value=value,
        domain=pj.bool(pj.boolCategorical([False, True])),
        align=11,
        bound=9,
        maxRecords=3,
        accountant=accountant,
    )
    calls: list[tuple[object, tuple[object, ...], str, str]] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        calls.append((result, inputs, rule, kind))
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    eq_out = series == True
    and_out = series & True
    or_out = False | series

    pd.testing.assert_series_equal(eq_out._value, value == True)
    pd.testing.assert_series_equal(and_out._value, value & True)
    pd.testing.assert_series_equal(or_out._value, value | False)
    for out in (eq_out, and_out, or_out):
        assert out._value.index.equals(value.index)
        assert out._value.index.name == "rid"
        assert out._value.name == "flag"
        assert out.domain == pj.bool(pj.boolCategorical([False, True]))
        assert out.align == series.align
        assert out.bound == series.bound
        assert out.maxRecords == series.maxRecords
        assert out.accountant is accountant

    assert len(calls) == 3
    assert calls[0][0] is eq_out
    assert calls[0][1][0] is series
    assert calls[0][1][1] is True
    assert calls[0][2:] == ("PrivJail.eqConstBoolSeriesRule", "method")
    assert calls[1][0] is and_out
    assert calls[1][1][0] is series
    assert calls[1][1][1] is True
    assert calls[1][2:] == ("PrivJail.andConstBoolSeriesRule", "method")
    assert calls[2][0] is or_out
    assert calls[2][1][0] is series
    assert calls[2][1][1] is False
    assert calls[2][2:] == ("PrivJail.orConstBoolSeriesRule", "method")


def test_generated_series_bool_const_rhs_type_mismatch() -> None:
    series = pj.PrivSeries(
        value=pd.Series([True, False], dtype="bool"),
        domain=pj.bool(pj.boolCategorical([False, True])),
        align=0,
        bound=1,
        maxRecords=2,
    )

    with pytest.raises(TypeError):
        series & 1


def test_generated_series_uint64_const_rhs_range_mismatch() -> None:
    series = pj.PrivSeries(
        value=pd.Series([1, 2], dtype="uint64"),
        domain=pj.uint64(pj.any()),
        align=0,
        bound=1,
        maxRecords=2,
    )

    with pytest.raises(ValueError):
        series >= 2**64


def test_generated_series_int_scalar_arithmetic_uses_raw_pandas_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = pd.Series(
        [-1, 0, 3],
        index=pd.Index(["a", "b", "c"], name="rid"),
        name="score",
        dtype="int64",
    )
    accountant = pj.DummyAccountant()
    series = pj.PrivSeries(
        value=value,
        domain=pj.int64(pj.intRange(pj.interval(-1, 3))),
        align=14,
        bound=12,
        maxRecords=3,
        accountant=accountant,
    )
    calls: list[tuple[object, tuple[object, ...], str, str]] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        calls.append((result, inputs, rule, kind))
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    add_out = series + 2
    sub_out = series - 2
    mul_out = series * 2

    pd.testing.assert_series_equal(add_out._value, value + 2)
    pd.testing.assert_series_equal(sub_out._value, value - 2)
    pd.testing.assert_series_equal(mul_out._value, value * 2)
    assert add_out.domain == pj.int64(pj.intRange(pj.interval(1, 5)))
    assert sub_out.domain == pj.int64(pj.intRange(pj.interval(-3, 1)))
    assert mul_out.domain == pj.int64(pj.intRange(pj.interval(-2, 6)))
    for out in (add_out, sub_out, mul_out):
        assert out._value.index.equals(value.index)
        assert out._value.index.name == "rid"
        assert out._value.name == "score"
        assert out.align == series.align
        assert out.bound == series.bound
        assert out.maxRecords == series.maxRecords
        assert out.accountant is accountant

    assert calls == [
        (add_out, (series, 2), "PrivJail.addConstInt64SeriesRule", "method"),
        (sub_out, (series, 2), "PrivJail.subConstInt64SeriesRule", "method"),
        (mul_out, (series, 2), "PrivJail.mulConstInt64SeriesRule", "method"),
    ]


def test_generated_series_int_scalar_rhs_range_mismatch() -> None:
    series = pj.PrivSeries(
        value=pd.Series([1, 2], dtype="int64"),
        domain=pj.int64(pj.any()),
        align=0,
        bound=1,
        maxRecords=2,
    )

    with pytest.raises(ValueError):
        series + 2**63


def test_generated_series_float64_const_comparisons_use_raw_pandas_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = pd.Series(
        [0.5, 1.5, 2.5],
        index=pd.Index(["a", "b", "c"], name="rid"),
        name="score",
        dtype="float64",
    )
    accountant = pj.DummyAccountant()
    series = pj.PrivSeries(
        value=value,
        domain=pj.float64(pj.floatRange(pj.floatInterval(0.0, 3.0))),
        align=15,
        bound=13,
        maxRecords=3,
        accountant=accountant,
    )
    calls: list[tuple[object, tuple[object, ...], str, str]] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        calls.append((result, inputs, rule, kind))
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    gt_out = series > 1.5
    le_out = series <= 1.5

    pd.testing.assert_series_equal(gt_out._value, value > 1.5)
    pd.testing.assert_series_equal(le_out._value, value <= 1.5)
    for out in (gt_out, le_out):
        assert out._value.index.equals(value.index)
        assert out._value.index.name == "rid"
        assert out._value.name == "score"
        assert out.domain == pj.bool(pj.boolCategorical([False, True]))
        assert out.align == series.align
        assert out.bound == series.bound
        assert out.maxRecords == series.maxRecords
        assert out.accountant is accountant

    assert calls == [
        (gt_out, (series, 1.5), "PrivJail.gtConstFloat64SeriesRule", "method"),
        (le_out, (series, 1.5), "PrivJail.leConstFloat64SeriesRule", "method"),
    ]


def test_generated_series_float64_const_rhs_validation() -> None:
    series = pj.PrivSeries(
        value=pd.Series([1.0, 2.0], dtype="float64"),
        domain=pj.float64(pj.floatRange(pj.floatInterval(0.0, 3.0))),
        align=0,
        bound=1,
        maxRecords=2,
    )

    with pytest.raises(TypeError):
        series > True

    with pytest.raises(ValueError):
        series > float("inf")


def test_generated_series_float64_eq_remains_unsupported() -> None:
    series = pj.PrivSeries(
        value=pd.Series([1.0, 2.0], dtype="float64"),
        domain=pj.float64(pj.floatRange(pj.floatInterval(0.0, 3.0))),
        align=0,
        bound=1,
        maxRecords=2,
    )

    with pytest.raises(pj.DomainMismatchError):
        series == 1.0


def test_generated_series_clip_and_between_use_raw_pandas_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accountant = pj.DummyAccountant()
    calls: list[tuple[object, tuple[object, ...], str, str]] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        calls.append((result, inputs, rule, kind))
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    int_value = pd.Series(
        [-3, -1, 2, 5],
        index=pd.Index(["a", "b", "c", "d"], name="rid"),
        name="score",
        dtype="int64",
    )
    int_series = pj.PrivSeries(
        value=int_value,
        domain=pj.int64(pj.intRange(pj.interval(-5, 5))),
        align=16,
        bound=14,
        maxRecords=4,
        accountant=accountant,
    )

    int_clip = int_series.clip(-1, 2)
    between = int_series.between(-1, 2)

    pd.testing.assert_series_equal(int_clip._value, int_value.clip(-1, 2))
    pd.testing.assert_series_equal(between._value, int_value.between(-1, 2))
    assert int_clip.domain == pj.int64(pj.intRange(pj.interval(-1, 2)))
    assert between.domain == pj.bool(pj.boolCategorical([False, True]))
    for out in (int_clip, between):
        assert out._value.index.equals(int_value.index)
        assert out._value.index.name == "rid"
        assert out._value.name == "score"
        assert out.align == int_series.align
        assert out.bound == int_series.bound
        assert out.maxRecords == int_series.maxRecords
        assert out.accountant is accountant

    float_value = pd.Series(
        [0.25, 1.5, 3.75],
        index=pd.Index(["x", "y", "z"], name="rid"),
        name="ratio",
        dtype="float64",
    )
    float_series = pj.PrivSeries(
        value=float_value,
        domain=pj.float64(pj.floatRange(pj.floatInterval(0.0, 4.0))),
        align=17,
        bound=15,
        maxRecords=3,
        accountant=accountant,
    )

    float_clip = float_series.clip(1.0, 2.0)

    pd.testing.assert_series_equal(float_clip._value, float_value.clip(1.0, 2.0))
    assert float_clip._value.index.equals(float_value.index)
    assert float_clip._value.index.name == "rid"
    assert float_clip._value.name == "ratio"
    assert float_clip.domain == pj.float64(pj.floatRange(pj.floatInterval(1.0, 2.0)))
    assert float_clip.align == float_series.align
    assert float_clip.bound == float_series.bound
    assert float_clip.maxRecords == float_series.maxRecords
    assert float_clip.accountant is accountant

    assert calls == [
        (int_clip, (int_series, -1, 2), "PrivJail.clipInt64SeriesRule", "method"),
        (between, (int_series, -1, 2), "PrivJail.betweenInt64SeriesRule", "method"),
        (
            float_clip,
            (float_series, 1.0, 2.0),
            "PrivJail.clipFloat64SeriesRule",
            "method",
        ),
    ]


def test_generated_series_clip_and_between_guard_failures() -> None:
    int_series = pj.PrivSeries(
        value=pd.Series([1, 2], dtype="int64"),
        domain=pj.int64(pj.any()),
        align=0,
        bound=1,
        maxRecords=2,
    )
    float_series = pj.PrivSeries(
        value=pd.Series([1.0, 2.0], dtype="float64"),
        domain=pj.float64(pj.floatRange(pj.floatInterval(0.0, 3.0))),
        align=0,
        bound=1,
        maxRecords=2,
    )

    with pytest.raises(ValueError):
        int_series.clip(3, 1)

    with pytest.raises(ValueError):
        int_series.between(3, 1)

    with pytest.raises(ValueError):
        float_series.clip(3.0, 1.0)

    with pytest.raises(pj.DomainMismatchError):
        float_series.between(1.0, 2.0)


def test_generated_series_quantize_uses_raw_pandas_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accountant = pj.DummyAccountant()
    calls: list[tuple[object, tuple[object, ...], str, str]] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        calls.append((result, inputs, rule, kind))
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    float_value = pd.Series(
        [-1.25, 0.1, 1.9],
        index=pd.Index(["a", "b", "c"], name="rid"),
        name="ratio",
        dtype="float64",
    )
    float_series = pj.PrivSeries(
        value=float_value,
        domain=pj.float64(pj.floatRange(pj.floatInterval(-2.0, 3.0))),
        align=18,
        bound=16,
        maxRecords=3,
        accountant=accountant,
    )

    quantized = pandas_functions_module._quantize_float64(float_series, -1.0, 2.0, 1)
    scale = float(2**1)
    qlo = int(-1.0 * scale)
    qhi = int(2.0 * scale)
    expected_quantized = (
        (float_value.clip(-1.0, 2.0) * scale).astype("int64").clip(qlo, qhi)
    )

    pd.testing.assert_series_equal(quantized._value, expected_quantized)
    assert quantized._value.index.equals(float_value.index)
    assert quantized._value.index.name == "rid"
    assert quantized._value.name == "ratio"
    assert quantized.domain == pj.int64(pj.intRange(pj.interval(qlo, qhi)))
    assert quantized.align == float_series.align
    assert quantized.bound == float_series.bound
    assert quantized.maxRecords == float_series.maxRecords
    assert quantized.accountant is accountant

    assert calls == [
        (
            quantized,
            (float_series, -1.0, 2.0, 1),
            "PrivJail.quantizeFloat64SeriesRule",
            "function",
        ),
    ]


def test_generated_series_quantize_guard_failures() -> None:
    float_series = pj.PrivSeries(
        value=pd.Series([1.0, 2.0], dtype="float64"),
        domain=pj.float64(pj.floatRange(pj.floatInterval(0.0, 3.0))),
        align=0,
        bound=1,
        maxRecords=2,
    )
    int_series = pj.PrivSeries(
        value=pd.Series([1, 2], dtype="int64"),
        domain=pj.int64(pj.any()),
        align=0,
        bound=1,
        maxRecords=2,
    )

    with pytest.raises(ValueError):
        pandas_functions_module._quantize_float64(float_series, 2.0, 1.0, 1)

    with pytest.raises(ValueError):
        pandas_functions_module._quantize_float64(float_series, 1.0, 2.0, -1)

    with pytest.raises(pj.DomainMismatchError):
        pandas_functions_module._quantize_float64(int_series, 0.0, 1.0, 1)


def test_generated_series_quantize_materializes_categorical_float_storage() -> None:
    value = pd.Series(
        pd.Categorical(
            [-1.25, 0.1, 1.9],
            categories=[-1.25, 0.1, 1.9],
            ordered=True,
        ),
        index=pd.Index(["a", "b", "c"], name="rid"),
        name="ratio",
    )
    series = pj.PrivSeries(
        value=value,
        domain=pj.float64(pj.floatRange(pj.floatInterval(-2.0, 3.0))),
        align=18,
        bound=16,
        maxRecords=3,
    )

    out = pandas_functions_module._quantize_float64(series, -1.0, 2.0, 1)
    expected = (
        (value.astype("float64").clip(-1.0, 2.0) * 2.0).astype("int64").clip(-2, 4)
    )
    pd.testing.assert_series_equal(out._value, expected)
    assert out._value.dtype == np.dtype("int64")
    assert out._value.index.equals(value.index)
    assert out._value.name == value.name


def test_generated_series_quantize_is_warning_free() -> None:
    float_series = pj.PrivSeries(
        value=pd.Series([-1.0e200, -1.25, 0.0, 1.75, 1.0e200], dtype="float64"),
        domain=pj.float64(pj.floatRange(pj.floatInterval(-1.0e200, 1.0e200))),
        align=0,
        bound=1,
        maxRecords=5,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        quantized = pandas_functions_module._quantize_float64(
            float_series, -2.0, 2.0, 3
        )

    pd.testing.assert_series_equal(
        quantized._value,
        np.floor((float_series._value.clip(-2.0, 2.0) * float(2**3)) + 0.5)
        .astype("int64")
        .clip(-16, 16),
    )


def test_pandas_cut_public_wrapper_uses_verified_int_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accountant = pj.DummyAccountant()
    value = pd.Series([-5, 0, 9, 10, 25], name="age_bin_source", dtype="int64")
    series = pj.PrivSeries(
        value=value,
        domain=pj.int64(pj.intRange(pj.interval(-5, 25))),
        align=21,
        bound=3,
        maxRecords=5,
        accountant=accountant,
    )
    calls: list[tuple[object, tuple[object, ...], str, str]] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        calls.append((result, inputs, rule, kind))
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    out = ppd.cut(
        series,
        bins=[0, 10, 20, 30],
        labels=[0, 1, 2],
        right=False,
        include_lowest=True,
    )

    expected = pd.Series([pd.NA, 0, 0, 1, 2], name="age_bin_source", dtype="UInt64")
    pd.testing.assert_series_equal(out._value, expected)
    assert out.domain == pj.nullableUInt64(pj.uintCategorical([0, 1, 2]))
    assert out.align == series.align
    assert out.bound == series.bound
    assert out.maxRecords == series.maxRecords
    assert out.accountant is accountant
    assert calls == [
        (out, (series, 0, 10, 3), "PrivJail.cutNullableInt64SeriesRule", "function"),
    ]


def test_pandas_cut_public_wrapper_maps_float_labels_with_verified_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accountant = pj.DummyAccountant()
    value = pd.Series([-5, 0, 9, 10, 25], name="age_bin_source", dtype="int64")
    series = pj.PrivSeries(
        value=value,
        domain=pj.int64(pj.intRange(pj.interval(-5, 25))),
        align=22,
        bound=3,
        maxRecords=5,
        accountant=accountant,
    )
    calls: list[tuple[str, str]] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        calls.append((rule, kind))
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    out = ppd.cut(
        series,
        bins=[0.0, 10.0, 20.0, 30.0],
        labels=[5.0, 15.0, 25.0],
        right=False,
        include_lowest=True,
    )

    expected = pd.Series(
        pd.Categorical(
            [np.nan, 5.0, 5.0, 15.0, 25.0],
            categories=[5.0, 15.0, 25.0],
            ordered=True,
        ),
        name="age_bin_source",
    )
    pd.testing.assert_series_equal(out._value, expected)
    assert isinstance(out._value.dtype, pd.CategoricalDtype)
    assert list(out._value.dtype.categories) == [5.0, 15.0, 25.0]
    assert out.domain == pj.nullableFloat64(pj.floatCategorical([5.0, 15.0, 25.0]))
    assert out.align == series.align
    assert out.bound == series.bound
    assert out.maxRecords == series.maxRecords
    assert out.accountant is accountant
    assert calls == [
        ("PrivJail.mulConstInt64SeriesRule", "method"),
        ("PrivJail.cutNullableInt64WithFloat64LabelsSeriesRule", "function"),
    ]
