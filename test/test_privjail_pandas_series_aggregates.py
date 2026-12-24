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
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import privjail as pj
import privjail.pandas as ppd
import privjail.runtime as runtime
from privjail.accountants import (
    PureDPAccountant,
)

from test.runtime_support import (
    PROJECT_ROOT,
    _patch_inherit_accountant_hook,
    _privjail_server_command,
    _unused_localhost_port,
    _write_dataset_registry,
)


def test_generated_series_int_binary_ops_use_raw_pandas_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = pd.Index(["a", "b", "c"], name="rid")
    left_value = pd.Series([1, 2, 3], index=index, name="score", dtype="int64")
    right_value = pd.Series([3, 1, 4], index=index, name="score", dtype="int64")
    accountant = pj.DummyAccountant()
    left = pj.PrivSeries(
        value=left_value,
        domain=pj.int64(pj.any()),
        align=12,
        bound=10,
        maxRecords=3,
        accountant=accountant,
    )
    right = pj.PrivSeries(
        value=right_value,
        domain=pj.int64(pj.any()),
        align=12,
        bound=20,
        maxRecords=4,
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

    add_out = left + right
    lt_out = left < right

    pd.testing.assert_series_equal(add_out._value, left_value + right_value)
    pd.testing.assert_series_equal(lt_out._value, left_value < right_value)
    assert add_out.domain == pj.int64(pj.any())
    assert lt_out.domain == pj.bool(pj.boolCategorical([False, True]))
    for out in (add_out, lt_out):
        assert out.align == left.align
        assert out.bound == left.bound
        assert out.maxRecords == left.maxRecords
        assert out.accountant is accountant

    assert len(calls) == 2
    assert calls[0][0] is add_out
    assert calls[0][1][0] is left
    assert calls[0][1][1] is right
    assert calls[0][2:] == ("PrivJail.addInt64SeriesRule", "method")
    assert calls[1][0] is lt_out
    assert calls[1][1][0] is left
    assert calls[1][1][1] is right
    assert calls[1][2:] == ("PrivJail.ltInt64SeriesRule", "method")


def test_generated_series_bool_binary_ops_use_raw_pandas_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = pd.Index(["x", "y", "z"], name="rid")
    left_value = pd.Series([True, False, True], index=index, name="flag", dtype="bool")
    right_value = pd.Series(
        [False, False, True], index=index, name="flag", dtype="bool"
    )
    accountant = pj.DummyAccountant()
    left = pj.PrivSeries(
        value=left_value,
        domain=pj.bool(pj.boolCategorical([False, True])),
        align=13,
        bound=11,
        maxRecords=3,
        accountant=accountant,
    )
    right = pj.PrivSeries(
        value=right_value,
        domain=pj.bool(pj.boolCategorical([False, True])),
        align=13,
        bound=12,
        maxRecords=4,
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

    out = left & right

    pd.testing.assert_series_equal(out._value, left_value & right_value)
    assert out.domain == pj.bool(pj.boolCategorical([False, True]))
    assert out.align == left.align
    assert out.bound == left.bound
    assert out.maxRecords == left.maxRecords
    assert out.accountant is accountant
    assert len(calls) == 1
    assert calls[0][0] is out
    assert calls[0][1][0] is left
    assert calls[0][1][1] is right
    assert calls[0][2:] == ("PrivJail.andBoolSeriesRule", "method")


def test_generated_series_binary_alignment_mismatch() -> None:
    left = pj.PrivSeries(
        value=pd.Series([1, 2], dtype="int64"),
        domain=pj.int64(pj.any()),
        align=1,
        bound=1,
        maxRecords=2,
    )
    right = pj.PrivSeries(
        value=pd.Series([1, 2], dtype="int64"),
        domain=pj.int64(pj.any()),
        align=2,
        bound=1,
        maxRecords=2,
    )

    with pytest.raises(pj.AlignmentMismatchError):
        left + right


def test_generated_series_value_counts_uses_raw_pandas_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = pd.Series(
        [1, 2, 1, 3],
        dtype="int64",
        index=pd.Index(["a", "b", "c", "d"], name="rid"),
        name="kind",
    )
    accountant = pj.DummyAccountant()
    series = pj.PrivSeries(
        value=value,
        domain=pj.int64(pj.intCategorical([1, 2, 3, 4])),
        align=9,
        bound=5,
        maxRecords=4,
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

    out = series.value_counts(sort=False)

    expected = (
        value.astype("object")
        .value_counts(sort=False, dropna=False)
        .reindex([1, 2, 3, 4], fill_value=0)
        .astype("int64")
    )
    pd.testing.assert_series_equal(out._value, expected)
    assert isinstance(out, pj.PrivAggSeries)
    assert out.layout == pj.flat()
    assert out.domain == [pj.int64(pj.intRange(pj.interval(0, 4)))]
    assert len(out.bound) == 1
    assert out.bound[0].l0 == runtime.none()
    assert out.bound[0].linf == runtime.none()
    assert out.bound[0].l2 == runtime.none()
    assert out.bound[0].l1 == runtime.some(pj.aggScalarNat(5))
    assert out.accountant is accountant
    assert len(calls) == 1
    assert calls[0][0] is out
    assert calls[0][1][0] is series
    assert calls[0][2:] == ("PrivJail.valueCountsSeriesRule", "method")


def test_generated_series_value_counts_accepts_nullable_categorical_dropna() -> None:
    value = pd.Series(
        pd.Categorical([0, None, 1, 1], categories=[0, 1, 2]),
        name="bucket",
    )
    series = pj.PrivSeries(
        value=value,
        domain=pj.nullableInt64(pj.intCategorical([0, 1, 2])),
        align=9,
        bound=5,
        maxRecords=4,
    )

    out = series.value_counts(sort=False)

    expected = (
        value.value_counts(sort=False).reindex([0, 1, 2], fill_value=0).astype("int64")
    )
    pd.testing.assert_series_equal(out._value, expected)
    assert out.bound[0].l1 == runtime.some(pj.aggScalarNat(5))


def test_privaggseries_max_from_value_counts_uses_verified_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = pd.Series([1, 2, 1, 3], dtype="int64", name="kind")
    accountant = pj.DummyAccountant()
    series = pj.PrivSeries(
        value=value,
        domain=pj.int64(pj.intCategorical([1, 2, 3, 4])),
        align=11,
        bound=5,
        maxRecords=4,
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

    counts = series.value_counts(sort=False)
    out = counts.max()

    assert isinstance(out, pj.PrivInt)
    assert out._value == 2
    assert out._bound == 5
    assert calls[0][2:] == ("PrivJail.valueCountsSeriesRule", "method")
    assert calls[1][1] == (counts,)
    assert calls[1][2:] == ("PrivJail.maxAggSeriesRule", "method")


def test_privaggseries_max_reveal_spends_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import privjail.mechanism as mechanism

    def fake_laplace(loc: object, scale: object, size: object = None) -> object:
        assert loc == 2
        assert scale == pytest.approx(10.0)
        assert size == ()
        return loc

    monkeypatch.setattr(mechanism._np.random, "laplace", fake_laplace)
    accountant = PureDPAccountant()
    series = pj.PrivSeries(
        value=pd.Series([1, 2, 1, 3], dtype="int64", name="kind"),
        domain=pj.int64(pj.intCategorical([1, 2, 3, 4])),
        align=12,
        bound=5,
        maxRecords=4,
        accountant=accountant,
    )

    out = series.value_counts(sort=False).max()

    assert isinstance(out, pj.PrivInt)
    assert out.accountant is accountant
    assert out.reveal(eps=0.5) == pytest.approx(2.0)
    assert accountant.budget_spent == pytest.approx(0.5)


def test_privint_addition_and_argmax_use_verified_scalar_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import privjail.mechanism as mechanism

    choices: list[tuple[int, tuple[float, ...]]] = []

    def fake_choice(n: int, p: object) -> int:
        probabilities = tuple(float(x) for x in p)
        choices.append((n, probabilities))
        return int(np.argmax(probabilities))

    monkeypatch.setattr(mechanism._np.random, "choice", fake_choice)
    accountant = PureDPAccountant()
    series = pj.PrivSeries(
        value=pd.Series([1, 2, 1, 3], dtype="int64", name="kind"),
        domain=pj.int64(pj.intCategorical([1, 2, 3, 4])),
        align=13,
        bound=5,
        maxRecords=4,
        accountant=accountant,
    )

    left = series.value_counts(sort=False).max()
    right = series.value_counts(sort=False).max()
    total = 0
    total += left
    total += right

    assert isinstance(total, pj.PrivInt)
    assert total._value == 4
    assert total._bound == 10
    assert total.accountant is accountant
    assert pj.argmax([left, total], eps=0.5) == 1
    assert choices and choices[-1][0] == 2
    assert accountant.budget_spent == pytest.approx(0.5)


def test_privfloat_scaling_reveal_and_argmax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import privjail.mechanism as mechanism

    choices: list[tuple[int, tuple[float, ...]]] = []

    def fake_choice(n: int, p: object) -> int:
        probabilities = tuple(float(x) for x in p)
        choices.append((n, probabilities))
        return int(np.argmax(probabilities))

    def fake_laplace(loc: object, scale: object, size: object | None = None) -> float:
        return float(loc)

    monkeypatch.setattr(mechanism._np.random, "choice", fake_choice)
    monkeypatch.setattr(mechanism._np.random, "laplace", fake_laplace)

    accountant = PureDPAccountant()
    low = pj.PrivFloat(valueInt=3, k=2, boundInt=2, accountant=accountant)
    high = pj.PrivFloat(valueInt=7, k=2, boundInt=4, accountant=accountant)

    assert not hasattr(low, "value")
    assert not hasattr(low, "bound")
    assert not hasattr(low, "valueInt")
    assert not hasattr(low, "k")
    assert not hasattr(low, "boundInt")
    assert low._valueInt / (2**low._k) == pytest.approx(0.75)
    assert low._boundInt / (2**low._k) == pytest.approx(0.5)
    assert not hasattr(low, "sensitivity")
    assert high._valueInt / (2**high._k) == pytest.approx(1.75)
    assert high._boundInt / (2**high._k) == pytest.approx(1.0)
    assert high.reveal(eps=0.25) == pytest.approx(1.75)
    assert accountant.budget_spent == pytest.approx(0.25)

    assert pj.argmax([low, high], eps=0.5) == 1
    assert pj.exponential_mechanism([low, high], eps=0.5) == 1
    assert choices and choices[-1][0] == 2
    assert accountant.budget_spent == pytest.approx(1.25)


def test_privfloat_argmax_rejects_mixed_scores() -> None:
    priv_float = pj.PrivFloat(valueInt=1, k=1, boundInt=1)
    priv_int = pj.PrivInt(value=1, bound=1)

    with pytest.raises(TypeError, match="PrivFloat scores cannot be mixed"):
        pj.argmax([priv_float, 1.0], eps=0.5)
    with pytest.raises(TypeError):
        pj.argmax([priv_int, priv_float], eps=0.5)


def test_priv_scalar_repr_redacts_private_values() -> None:
    priv_int = pj.PrivInt(value=123456, bound=789)
    priv_float = pj.PrivFloat(valueInt=123456, k=4, boundInt=789)
    priv_dim = pj.PrivDimInt(priv_int, align=42, scale=3)

    assert str(priv_int) == "<*** (int)>"
    assert repr(priv_int) == "<*** (int)>"
    assert str(priv_float) == "<*** (float)>"
    assert repr(priv_float) == "<*** (float)>"
    assert str(priv_dim) == "<*** (dim int)>"
    assert repr(priv_dim) == "<*** (dim int)>"
    for text in (repr(priv_int), repr(priv_float), repr(priv_dim)):
        assert "123456" not in text
        assert "789" not in text


def test_priv_pandas_repr_redacts_private_values() -> None:
    domain = ppd.int64(ppd.intRange(ppd.interval(0, 1000)))
    df = pj.PrivDataFrame(
        pd.DataFrame({"a": [123, 456], "b": [789, 321]}),
        [domain, domain],
        align=0,
        bound=1,
        unit=pj.row(),
        maxRecords=2,
    )
    series = pj.PrivSeries(
        pd.Series([123, 456], name="private_name"),
        domain,
        align=0,
        bound=1,
        maxRecords=2,
    )

    df_repr = repr(df)
    df_html = df._repr_html_()
    series_repr = repr(series)

    assert "***" in df_repr
    assert "a" in df_repr
    assert "b" in df_repr
    assert "***" in df_html
    assert "dtype: int64" in series_repr
    for text in (df_repr, df_html, series_repr):
        assert "123" not in text
        assert "456" not in text
        assert "789" not in text
        assert "private_name" not in text


def test_privaggseries_max_reveal_over_egrpc(tmp_path: Path) -> None:
    csv_path = tmp_path / "max_count.csv"
    schema_path = tmp_path / "max_count.json"
    pd.DataFrame({"kind": [1, 2, 1, 3]}).to_csv(csv_path, index=False)
    schema_path.write_text(
        json.dumps(
            {
                "unit": "row",
                "maxRecords": 4,
                "bound": 5,
                "columns": {
                    "kind": {"dtype": "int64", "categories": [1, 2, 3, 4]},
                },
            }
        )
    )
    datasets_path = _write_dataset_registry(
        tmp_path,
        {
            str(csv_path): {
                "kind": "dataframe",
                "path": str(csv_path),
                "schema": str(schema_path),
            }
        },
    )
    port = _unused_localhost_port()
    server = subprocess.Popen(
        _privjail_server_command(port, datasets=datasets_path),
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    connected = False
    failed: BaseException | None = None
    try:
        deadline = time.monotonic() + 10.0
        while True:
            if server.poll() is not None:
                stdout, stderr = server.communicate(timeout=5)
                raise AssertionError(
                    f"privjail egrpc server exited early:\n{stdout}\n{stderr}"
                )
            try:
                pj.connect("127.0.0.1", port)
                connected = True
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
        while True:
            if server.poll() is not None:
                stdout, stderr = server.communicate(timeout=5)
                raise AssertionError(
                    f"privjail egrpc server exited early:\n{stdout}\n{stderr}"
                )
            try:
                pj.budgets_spent()
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)

        df = ppd.read_csv(str(csv_path), str(schema_path))
        released = df["kind"].value_counts(sort=False).max().reveal(eps=0.5)
        assert isinstance(released, float)
        assert math.isfinite(released)

        spent = pj.budgets_spent()[str(csv_path)][1]
        assert spent == pytest.approx((0.5, 0.0))
    except BaseException as exc:
        failed = exc
        raise
    finally:
        if connected:
            pj.disconnect()
        server.terminate()
        try:
            stdout, stderr = server.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            stdout, stderr = server.communicate(timeout=5)
        if failed is not None and (stdout or stderr):
            print(stdout)
            print(stderr)


def test_privint_addition_and_argmax_over_egrpc(tmp_path: Path) -> None:
    csv_path = tmp_path / "privint_scores.csv"
    schema_path = tmp_path / "privint_scores.json"
    pd.DataFrame(
        {
            "kind": [1, 2, 1, 3],
            "other": [2, 2, 3, 3],
        }
    ).to_csv(csv_path, index=False)
    schema_path.write_text(
        json.dumps(
            {
                "unit": "row",
                "maxRecords": 4,
                "bound": 5,
                "columns": {
                    "kind": {"dtype": "int64", "categories": [1, 2, 3, 4]},
                    "other": {"dtype": "int64", "categories": [2, 3]},
                },
            }
        )
    )
    datasets_path = _write_dataset_registry(
        tmp_path,
        {
            str(csv_path): {
                "kind": "dataframe",
                "path": str(csv_path),
                "schema": str(schema_path),
            }
        },
    )
    port = _unused_localhost_port()
    server = subprocess.Popen(
        _privjail_server_command(port, datasets=datasets_path),
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    connected = False
    failed: BaseException | None = None
    try:
        deadline = time.monotonic() + 10.0
        while True:
            if server.poll() is not None:
                stdout, stderr = server.communicate(timeout=5)
                raise AssertionError(
                    f"privjail egrpc server exited early:\n{stdout}\n{stderr}"
                )
            try:
                pj.connect("127.0.0.1", port)
                connected = True
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
        while True:
            if server.poll() is not None:
                stdout, stderr = server.communicate(timeout=5)
                raise AssertionError(
                    f"privjail egrpc server exited early:\n{stdout}\n{stderr}"
                )
            try:
                pj.budgets_spent()
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)

        df = ppd.read_csv(str(csv_path), str(schema_path))
        left = df["kind"].value_counts(sort=False).max()
        right = df["other"].value_counts(sort=False).max()
        total = 0
        total += left
        total += right

        assert pj.argmax([left], eps=0.25) == 0
        assert pj.argmax([left, total], eps=0.125) in {0, 1}
        released = total.reveal(eps=0.5)
        assert isinstance(released, float)
        assert math.isfinite(released)

        spent = pj.budgets_spent()[str(csv_path)][1]
        assert spent == pytest.approx((0.875, 0.0))
    except BaseException as exc:
        failed = exc
        raise
    finally:
        if connected:
            pj.disconnect()
        server.terminate()
        try:
            stdout, stderr = server.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            stdout, stderr = server.communicate(timeout=5)
        if failed is not None and (stdout or stderr):
            print(stdout)
            print(stderr)


def test_privaggseries_max_rejects_signed_int_domain() -> None:
    agg = pj.PrivAggSeries(
        value=pd.Series([-3, -2], dtype="int64"),
        layout=pj.flat(),
        domain=[pj.int64(pj.intRange(pj.interval(-3, 0)))],
        bound=[
            pj.AggBound(
                l0=runtime.none(),
                l1=runtime.some(pj.aggScalarNat(1)),
                linf=runtime.none(),
                l2=runtime.none(),
            )
        ],
    )

    with pytest.raises(pj.DomainMismatchError):
        agg.max()


def test_generated_series_value_counts_guards() -> None:
    supported = pj.PrivSeries(
        value=pd.Series([1, 2], dtype="int64"),
        domain=pj.int64(pj.intCategorical([1, 2])),
        align=0,
        bound=1,
        maxRecords=2,
    )
    categorical = pj.PrivSeries(
        value=pd.Series([1, 2], dtype="int64"),
        domain=pj.int64(pj.intCategorical([1, 2])),
        align=0,
        bound=1,
        maxRecords=None,
    )
    non_categorical = pj.PrivSeries(
        value=pd.Series([1, 2], dtype="int64"),
        domain=pj.int64(pj.any()),
        align=0,
        bound=1,
        maxRecords=2,
    )
    unbounded = pj.PrivSeries(
        value=pd.Series([1, 2], dtype="int64"),
        domain=pj.int64(pj.intCategorical([1, 2])),
        align=0,
        bound=None,
        maxRecords=2,
    )

    with pytest.raises(pj.DomainUnboundedError):
        categorical.value_counts()
    with pytest.raises(pj.DomainMismatchError):
        non_categorical.value_counts()
    with pytest.raises(pj.DomainUnboundedError):
        unbounded.value_counts()
    with pytest.raises(NotImplementedError, match="sort=False"):
        supported.value_counts(sort=True)
    with pytest.raises(NotImplementedError, match="normalize=False"):
        supported.value_counts(normalize=True)
    with pytest.raises(NotImplementedError, match="dropna=True"):
        supported.value_counts(dropna=False)


def test_construct_priv_series_lightweight_for_domain_checks() -> None:
    ser = pd.Series([1, 2, 3], dtype="int64")
    term = pj.PrivSeries(
        value=ser,
        domain=pj.int64(pj.intRange(pj.interval(0, 3))),
        align=1,
        bound=None,
        maxRecords=3,
    )

    assert term._value is ser
    mismatch = pj.PrivSeries(
        value=ser,
        domain=pj.float64(pj.floatRange(pj.floatInterval(0.0, 3.0))),
        align=1,
        bound=None,
        maxRecords=3,
    )
    assert mismatch.domain.kind == "float64"
