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
import privjail.numpy as pnp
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


def test_generated_dataframe_to_numpy_uses_fixed_dtype_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row_index = pd.Index(["r1", "r2", "r3"], name="rid")
    int_frame = pd.DataFrame(
        {
            "a": np.array([1, -2, 3], dtype=np.int64),
            "b": np.array([4, 5, -6], dtype=np.int64),
        },
        index=row_index,
    )
    float_frame = pd.DataFrame(
        {
            "x": np.array([1.25, 2.5, 3.75], dtype=np.float64),
            "y": np.array([4.0, 5.5, 6.25], dtype=np.float64),
        },
        index=row_index,
    )
    accountant = pj.DummyAccountant()
    int_df = pj.PrivDataFrame(
        value=int_frame,
        domain=[
            pj.int64(pj.intRange(pj.interval(-10, 10))),
            pj.int64(pj.intRange(pj.interval(-10, 10))),
        ],
        align=21,
        bound=3,
        unit=pj.row(),
        maxRecords=3,
        accountant=accountant,
    )
    float_df = pj.PrivDataFrame(
        value=float_frame,
        domain=[
            pj.float64(pj.floatRange(pj.floatInterval(0.0, 10.0))),
            pj.float64(pj.floatRange(pj.floatInterval(0.0, 10.0))),
        ],
        align=22,
        bound=4,
        unit=pj.row(),
        maxRecords=3,
        accountant=accountant,
    )
    mixed_df = pj.PrivDataFrame(
        value=pd.DataFrame(
            {
                "a": pd.Series([1, 2, 3], dtype="int64"),
                "b": pd.Series([True, False, True], dtype="bool"),
            }
        ),
        domain=[
            pj.int64(pj.intRange(pj.interval(0, 10))),
            pj.bool(pj.boolCategorical([False, True])),
        ],
        align=23,
        bound=2,
        unit=pj.row(),
        maxRecords=3,
    )
    user_df = pj.PrivDataFrame(
        value=int_frame,
        domain=[
            pj.int64(pj.intRange(pj.interval(-10, 10))),
            pj.int64(pj.intRange(pj.interval(-10, 10))),
        ],
        align=24,
        bound=2,
        unit=pj.user(0),
        maxRecords=3,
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

    int_out = int_df.to_numpy()
    float_out = float_df.to_numpy()

    np.testing.assert_array_equal(
        int_out._value, int_frame.to_numpy(dtype="int64", copy=True)
    )
    np.testing.assert_allclose(
        float_out._value, float_frame.to_numpy(dtype="float64", copy=True)
    )
    assert int_out._value.dtype == np.dtype("int64")
    assert float_out._value.dtype == np.dtype("float64")
    assert int_out._value.dtype != np.dtype("object")
    assert float_out._value.dtype != np.dtype("object")
    assert int_out.pshape == [pj.record(), pj.shapeFixed(2)]
    assert float_out.pshape == [pj.record(), pj.shapeFixed(2)]
    assert int_out.align == int_df.align
    assert float_out.align == float_df.align
    assert int_out.bound == int_df.bound
    assert float_out.bound == float_df.bound
    assert int_out.maxRecords == int_df.maxRecords
    assert float_out.maxRecords == float_df.maxRecords
    assert int_out.domain == pj.ndDomainInt64(linf=10)
    assert float_out.domain == pj.ndDomainFloat64(
        False, runtime.none(), runtime.none(), runtime.none()
    )
    assert int_out.accountant is accountant
    assert float_out.accountant is accountant
    assert calls == [
        (int_out, (int_df,), "PrivJail.dataFrameToInt64NDArrayRule", "method"),
        (float_out, (float_df,), "PrivJail.dataFrameToFloat64NDArrayRule", "method"),
    ]

    with pytest.raises(pj.DomainMismatchError):
        mixed_df.to_numpy()
    with pytest.raises(pj.DomainMismatchError):
        user_df.to_numpy()


def test_selected_dataframe_values_preserve_tight_int64_linf() -> None:
    frame = pd.DataFrame(
        {
            "a": np.array([0, 1, 2], dtype=np.int64),
            "b": np.array([2, 1, 0], dtype=np.int64),
            "c": np.array([1, 0, 2], dtype=np.int64),
        }
    )
    df = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intRange(pj.interval(0, 84))),
            pj.int64(pj.intRange(pj.interval(0, 99))),
            pj.int64(pj.intRange(pj.interval(0, 8))),
        ],
        align=31,
        bound=1,
        unit=pj.row(),
        maxRecords=3,
    )

    values = df.select_columns([2, 1]).values
    assert values.domain == pj.ndDomainInt64(linf=99)

    hist, _edges = pnp.histogramdd(values, bins=[range(4), range(4)])
    assert isinstance(hist, pj.PrivAggNDArray)
    assert hist._value.sum() == 3


def test_dataframe_to_numpy_clamps_declared_int64_linf_to_machine_range() -> None:
    df = pj.PrivDataFrame(
        value=pd.DataFrame({"x": np.array([0, 1], dtype=np.int64)}),
        domain=[pj.int64(pj.intRange(pj.interval(0, 2**64)))],
        align=32,
        bound=1,
        unit=pj.row(),
        maxRecords=2,
    )

    values = df.to_numpy()
    assert values.domain == pj.ndDomainInt64(linf=2**63)


def test_dataframe_to_numpy_uses_machine_linf_without_declared_bounds() -> None:
    unbounded = pj.PrivDataFrame(
        value=pd.DataFrame({"x": np.array([0, 1], dtype=np.int64)}),
        domain=[pj.int64(pj.any())],
        align=33,
        bound=1,
        unit=pj.row(),
        maxRecords=2,
    )
    empty_schema = pj.PrivDataFrame(
        value=pd.DataFrame(index=pd.RangeIndex(2)),
        domain=[],
        align=34,
        bound=1,
        unit=pj.row(),
        maxRecords=2,
    )

    assert unbounded.to_numpy().domain == pj.ndDomainInt64(linf=2**63)
    assert empty_schema.to_numpy().domain == pj.ndDomainInt64(linf=0)


@pytest.mark.parametrize(
    ("max_freq", "n", "expected_cap"),
    [(3, 2, 2), (3, 5, 3), (None, 2, 2)],
)
def test_generated_dataframe_groupby_head_tightens_user_max_freq(
    max_freq: int | None,
    n: int,
    expected_cap: int,
) -> None:
    frame = pd.DataFrame(
        {
            "user_id": pd.Series([1, 1, 1, 2], dtype="int64"),
            "score": pd.Series([10, 20, 30, 40], dtype="int64"),
        }
    )
    df = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intRange(pj.interval(0, 2))),
            pj.int64(pj.intRange(pj.interval(0, 40))),
        ],
        align=81,
        bound=2,
        unit=pj.user(keyCol=0, maxFreq=max_freq),
        maxRecords=4,
    )

    out = df.groupby("user_id").head(n)

    expected = frame.groupby(frame["user_id"]).head(n).reset_index(drop=True)
    pd.testing.assert_frame_equal(out._value, expected)
    assert out.unit == pj.user(keyCol=0, maxFreq=expected_cap)
    assert out.bound == df.bound
    assert out.maxRecords == df.maxRecords
    assert df.unit == pj.user(keyCol=0, maxFreq=max_freq)


def test_generated_dataframe_head_tail_row_level_verified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame(
        {
            "x": pd.Series([1, 2, 3, 4], dtype="int64"),
            "flag": pd.Series([True, False, True, False], dtype="bool"),
        },
        index=pd.Index(["a", "b", "c", "d"], name="rid"),
    )
    accountant = pj.DummyAccountant()
    df = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intRange(pj.interval(0, 4))),
            pj.bool(pj.boolCategorical([False, True])),
        ],
        align=44,
        bound=3,
        unit=pj.row(),
        maxRecords=4,
        accountant=accountant,
    )
    user_df = pj.PrivDataFrame(
        value=frame,
        domain=df.domain,
        align=45,
        bound=3,
        unit=pj.user(keyCol=0, maxFreq=1),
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
    monkeypatch.setattr(runtime, "counter", 500)

    head = df.head(2)
    tail = df.tail(2)

    pd.testing.assert_frame_equal(head._value, frame.head(2))
    pd.testing.assert_frame_equal(tail._value, frame.tail(2))
    assert head.domain == df.domain
    assert tail.domain == df.domain
    assert head.unit == df.unit
    assert tail.unit == df.unit
    assert head.maxRecords == runtime.some(2)
    assert tail.maxRecords == runtime.some(2)
    assert head.bound == 2 * df.bound
    assert tail.bound == 2 * df.bound
    assert head.align == 500
    assert tail.align == 501
    assert runtime.counter == 502
    assert head.accountant is accountant
    assert tail.accountant is accountant
    assert calls == [
        (head, (df, 2), "PrivJail.headRowsDataFrameRule", "method"),
        (tail, (df, 2), "PrivJail.tailRowsDataFrameRule", "method"),
    ]

    with pytest.raises(pj.DomainMismatchError):
        user_df.head(1)
    with pytest.raises(pj.DomainMismatchError):
        user_df.tail(1)
    with pytest.raises(ValueError):
        df.head(-1)
    with pytest.raises(ValueError):
        df.tail(-1)
    with pytest.raises(TypeError):
        df.head(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        df.tail(1.5)  # type: ignore[arg-type]


def test_generated_dataframe_head_tail_tighten_unknown_max_records() -> None:
    frame = pd.DataFrame({"x": pd.Series([1, 2, 3, 4], dtype="int64")})
    df = pj.PrivDataFrame(
        value=frame,
        domain=[pj.int64(pj.intRange(pj.interval(0, 4)))],
        align=10,
        bound=1,
        unit=pj.row(),
        maxRecords=None,
    )

    head = df.head(3)
    tail = df.tail(2)

    pd.testing.assert_frame_equal(head._value, frame.head(3))
    pd.testing.assert_frame_equal(tail._value, frame.tail(2))
    assert head.maxRecords == runtime.some(3)
    assert tail.maxRecords == runtime.some(2)
    assert head.bound == 2
    assert tail.bound == 2


def test_generated_dataframe_sort_values_row_level_verified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame(
        {
            "age": pd.Series([42, 31, 35, 31], dtype="int64"),
            "income": pd.Series(
                pd.Categorical(
                    [">50K", "<=50K", ">50K", "<=50K"],
                    categories=["<=50K", ">50K"],
                )
            ),
        },
        index=pd.Index(["a", "b", "c", "d"], name="rid"),
    )
    accountant = pj.DummyAccountant()
    df = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intRange(pj.interval(17, 91))),
            pj.string(pj.stringCategorical(["<=50K", ">50K"])),
        ],
        align=44,
        bound=3,
        unit=pj.row(),
        maxRecords=4,
        accountant=accountant,
    )
    user_df = pj.PrivDataFrame(
        value=frame,
        domain=df.domain,
        align=45,
        bound=3,
        unit=pj.user(keyCol=0, maxFreq=1),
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
    monkeypatch.setattr(runtime, "counter", 700)

    sorted_df = df.sort_values("age")
    expected = frame.sort_values(by="age", kind="stable")
    pd.testing.assert_frame_equal(sorted_df._value, expected)
    assert sorted_df.domain == df.domain
    assert sorted_df.unit == df.unit
    assert sorted_df.maxRecords == df.maxRecords
    assert sorted_df.bound == df.bound
    assert sorted_df.align == 700
    assert runtime.counter == 701
    assert sorted_df.accountant is accountant

    head_counts = sorted_df.head(2)["income"].value_counts(sort=False)
    tail_counts = sorted_df.tail(2)["income"].value_counts(sort=False)
    pd.testing.assert_series_equal(
        head_counts._value,
        expected.head(2)["income"]
        .value_counts(sort=False)
        .reindex(["<=50K", ">50K"], fill_value=0)
        .astype("int64"),
    )
    pd.testing.assert_series_equal(
        tail_counts._value,
        expected.tail(2)["income"]
        .value_counts(sort=False)
        .reindex(["<=50K", ">50K"], fill_value=0)
        .astype("int64"),
    )
    assert calls[0] == (
        sorted_df,
        (df, "age"),
        "PrivJail.sortValuesByNameDataFrameRule",
        "method",
    )

    with pytest.raises(pj.DomainMismatchError):
        user_df.sort_values("age")
    with pytest.raises(pj.DomainMismatchError):
        df.sort_values("income")
    with pytest.raises(IndexError):
        df.sort_values("missing")
    with pytest.raises(TypeError):
        df.sort_values(["age"])  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        df.sort_values("age", ascending=False)


def test_generated_dataframe_head_tail_over_egrpc(tmp_path: Path) -> None:
    csv_path = tmp_path / "head_tail.csv"
    schema_path = tmp_path / "head_tail.json"
    pd.DataFrame({"x": [1, 2, 3, 4]}).to_csv(csv_path, index=False)
    schema_path.write_text(
        json.dumps(
            {
                "unit": "row",
                "maxRecords": 4,
                "bound": 1,
                "columns": {
                    "x": {"type": "int64", "range": [0, 4]},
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
        head_released = df.head(2).sum().reveal(mech="laplace", scale=8.0)
        tail_released = df.tail(2).sum().reveal(mech="laplace", scale=8.0)
        assert isinstance(head_released, pd.Series)
        assert isinstance(tail_released, pd.Series)
        assert list(head_released.index) == ["x"]
        assert list(tail_released.index) == ["x"]
        assert np.isfinite(head_released.to_numpy(dtype=np.float64)).all()
        assert np.isfinite(tail_released.to_numpy(dtype=np.float64)).all()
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


def test_generated_dataframe_sum_returns_by_value_agg_series(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame(
        {
            "x": pd.Series([1, 2, 3, 4], dtype="int64"),
            "y": pd.Series([2, 1, 2, 1], dtype="int64"),
        }
    )
    accountant = pj.DummyAccountant()
    df = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intRange(pj.interval(0, 4))),
            pj.int64(pj.intRange(pj.interval(0, 2))),
        ],
        align=88,
        bound=2,
        unit=pj.row(),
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

    summed = df.sum()
    expected = frame.sum().astype("int64")
    pd.testing.assert_series_equal(summed._value, expected)
    assert isinstance(summed, pj.PrivAggSeries)
    assert summed.layout == pj.byValue()
    assert summed.domain == [
        pj.int64(pj.IntRange(pj.interval(-16, 16))),
        pj.int64(pj.IntRange(pj.interval(-8, 8))),
    ]
    assert summed.bound == [
        pj.AggBound(
            l0=runtime.none(),
            l1=runtime.some(pj.aggScalarNat(8)),
            linf=runtime.none(),
            l2=runtime.none(),
        ),
        pj.AggBound(
            l0=runtime.none(),
            l1=runtime.some(pj.aggScalarNat(4)),
            linf=runtime.none(),
            l2=runtime.none(),
        ),
    ]
    assert summed.accountant is accountant
    assert calls[0][1] == (df,)
    assert calls[0][2:] == ("PrivJail.sumDataFrameRule", "method")


def test_generated_dataframe_shape_returns_private_row_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import privjail.mechanism as mechanism

    frame = pd.DataFrame({"x": pd.Series([1, 2, 3], dtype="int64")})
    accountant = PureDPAccountant()
    df = pj.PrivDataFrame(
        value=frame,
        domain=[pj.int64(pj.intRange(pj.interval(0, 3)))],
        align=91,
        bound=2,
        unit=pj.row(),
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

    def fake_laplace(loc: object, scale: object, size: object = None) -> object:
        assert loc == 3
        assert scale == pytest.approx(4.0)
        assert size == ()
        return loc

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)
    monkeypatch.setattr(mechanism._np.random, "laplace", fake_laplace)

    shape = df.shape

    assert isinstance(shape, tuple)
    rows, cols = shape
    assert isinstance(rows, pj.PrivInt)
    assert cols == 1
    assert rows.accountant is accountant
    assert rows == pj.PrivInt(value=3, bound=2)
    assert calls[0][1] == (df,)
    assert calls[0][2:] == ("PrivJail.shapeDataFrameRule", "property")

    released = rows.reveal(eps=0.5)
    assert released == pytest.approx(3.0)
    assert accountant.budget_spent == pytest.approx(0.5)


def test_privjail_dataframe_shape_reveal_over_egrpc(tmp_path: Path) -> None:
    csv_path = tmp_path / "shape.csv"
    schema_path = tmp_path / "shape.json"
    pd.DataFrame({"x": [1, 2, 3]}).to_csv(csv_path, index=False)
    schema_path.write_text(
        json.dumps(
            {
                "unit": "row",
                "maxRecords": 3,
                "bound": 2,
                "columns": {
                    "x": {"type": "int64", "range": [0, 3]},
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
        rows, cols = df.shape
        assert cols == 1
        released = rows.reveal(eps=0.5)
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


def test_generated_dataframe_groupby_size_and_sum_use_raw_pandas_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame(
        {
            "kind": pd.Series([1, 2, 1, 3], dtype="int64"),
            "count": pd.Series([10, 20, -5, 7], dtype="int64"),
            "score": pd.Series([2, -1, 3, 0], dtype="int64"),
        },
        index=pd.Index(["a", "b", "c", "d"], name="rid"),
    )
    accountant = pj.DummyAccountant()
    df = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intCategorical([1, 2, 3, 4])),
            pj.int64(pj.intRange(pj.interval(-5, 10))),
            pj.int64(pj.intRange(pj.interval(-2, 3))),
        ],
        align=4,
        bound=2,
        unit=pj.row(),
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

    size = df.groupby("kind").size()
    expected_size = (
        frame.groupby(frame.iloc[:, 0], observed=False, sort=False)
        .size()
        .reindex([1, 2, 3, 4], fill_value=0)
        .astype("int64")
        .rename("size")
    )
    pd.testing.assert_series_equal(size._value, expected_size)
    assert isinstance(size, pj.PrivAggSeries)
    assert size.layout == pj.flat()
    assert size.domain == [pj.int64(pj.any())]
    assert size.bound == [
        pj.AggBound(
            l0=runtime.none(),
            l1=runtime.some(pj.aggScalarNat(2)),
            linf=runtime.none(),
            l2=runtime.none(),
        )
    ]
    assert size.accountant is accountant

    summed = df.groupby("kind").sum()
    expected_sum = (
        frame.drop(frame.columns[0], axis=1)
        .groupby(frame.iloc[:, 0], observed=False, sort=False)
        .sum()
        .reindex([1, 2, 3, 4], fill_value=0)
        .astype("int64")
    )
    pd.testing.assert_frame_equal(summed._value, expected_sum)
    assert isinstance(summed, pj.PrivAggDataFrame)
    assert summed.layout == pj.byColumn()
    assert summed.domain == [
        pj.int64(pj.IntRange(pj.interval(-40, 40))),
        pj.int64(pj.IntRange(pj.interval(-12, 12))),
    ]
    assert summed.bound == [
        pj.AggBound(
            l0=runtime.none(),
            l1=runtime.some(pj.aggScalarNat(20)),
            linf=runtime.none(),
            l2=runtime.none(),
        ),
        pj.AggBound(
            l0=runtime.none(),
            l1=runtime.some(pj.aggScalarNat(6)),
            linf=runtime.none(),
            l2=runtime.none(),
        ),
    ]
    assert summed.accountant is accountant
    assert calls[0][1][0] is df
    assert calls[0][1][1] == "kind"
    assert calls[1][1][0] is df
    assert calls[1][1][1] == "kind"
    assert [call[2:] for call in calls] == [
        ("PrivJail.groupBySizeByNameDataFrameRule", "function"),
        ("PrivJail.groupBySumByNameDataFrameRule", "function"),
    ]


def test_generated_dataframe_groupby_two_key_size_uses_verified_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame(
        {
            "lat_bin": pd.Series(["low", "high", "low", "mid"], dtype="object"),
            "lon_bin": pd.Series(["west", "west", "east", "east"], dtype="object"),
            "taxi_id": pd.Series([1, 2, 3, 4], dtype="int64"),
        },
        index=pd.Index(["a", "b", "c", "d"], name="rid"),
    )
    accountant = pj.DummyAccountant()
    df = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.string(pj.stringCategorical(["low", "mid", "high"])),
            pj.string(pj.stringCategorical(["west", "east"])),
            pj.int64(pj.intRange(pj.interval(1, 4))),
        ],
        align=4,
        bound=2,
        unit=pj.row(),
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

    size = df.groupby(["lat_bin", "lon_bin"]).size()
    expected_index = pd.MultiIndex.from_product(
        [["low", "mid", "high"], ["west", "east"]],
        names=["lat_bin", "lon_bin"],
    )
    expected = (
        frame.groupby([frame.iloc[:, 0], frame.iloc[:, 1]], observed=False, sort=False)
        .size()
        .reindex(expected_index, fill_value=0)
        .astype("int64")
        .rename("size")
    )
    pd.testing.assert_series_equal(size._value, expected)
    assert isinstance(size, pj.PrivAggSeries)
    assert size.layout == pj.flat()
    assert size.domain == [pj.int64(pj.IntRange(pj.interval(0, 4)))]
    assert size.bound == [
        pj.AggBound(
            l0=runtime.none(),
            l1=runtime.some(pj.aggScalarNat(2)),
            linf=runtime.none(),
            l2=runtime.none(),
        )
    ]
    assert size.accountant is accountant
    assert calls[0][1] == (df, "lat_bin", "lon_bin")
    assert calls[0][2:] == ("PrivJail.groupBySizeByTwoNamesDataFrameRule", "function")

    with pytest.raises(NotImplementedError):
        df.groupby(["lat_bin", "lon_bin"]).sum()
    with pytest.raises(NotImplementedError):
        df.groupby(["lat_bin"]).size()


def test_dataframe_groupby_mean_matches_legacy_reveal_composition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import privjail.mechanism as mechanism

    frame = pd.DataFrame(
        {
            "kind": pd.Series([1, 2, 1, 3], dtype="int64"),
            "count": pd.Series([10, 20, -5, 7], dtype="int64"),
            "score": pd.Series([2, -1, 3, 0], dtype="int64"),
        }
    )
    accountant = PureDPAccountant()
    df = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intCategorical([1, 2, 3])),
            pj.int64(pj.intRange(pj.interval(-5, 20))),
            pj.int64(pj.intRange(pj.interval(-1, 3))),
        ],
        align=4,
        bound=2,
        unit=pj.row(),
        maxRecords=4,
        accountant=accountant,
    )
    monkeypatch.setattr(
        mechanism._np.random,
        "laplace",
        lambda *, loc, scale, size=None: np.asarray(loc, dtype=np.float64),
    )

    released = df.groupby("kind")[["count", "score"]].mean(eps=0.9)

    expected_sum = (
        frame[["kind", "count", "score"]]
        .drop("kind", axis=1)
        .groupby(frame["kind"], observed=False, sort=False)
        .sum()
        .reindex([1, 2, 3], fill_value=0)
        .astype("int64")
    )
    expected_size = (
        frame.groupby(frame["kind"], observed=False, sort=False)
        .size()
        .reindex([1, 2, 3], fill_value=0)
        .astype("int64")
        .rename("size")
    )
    expected = expected_sum.astype("float64").div(
        expected_size.astype("float64"), axis=0
    )
    pd.testing.assert_frame_equal(released, expected)
    assert accountant.budget_spent == pytest.approx(0.9)


def test_generated_dataframe_groupby_guards() -> None:
    frame = pd.DataFrame(
        {
            "kind": pd.Series([1, 2], dtype="int64"),
            "count": pd.Series([10, 20], dtype="int64"),
        }
    )
    row_df = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intCategorical([1, 2])),
            pj.int64(pj.intRange(pj.interval(0, 20))),
        ],
        align=0,
        bound=1,
        unit=pj.row(),
        maxRecords=2,
    )
    user_df = pj.PrivDataFrame(
        value=frame,
        domain=row_df.domain,
        align=0,
        bound=1,
        unit=pj.user(keyCol=0, maxFreq=1),
        maxRecords=2,
    )
    non_categorical_key = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.any()),
            pj.int64(pj.intRange(pj.interval(0, 20))),
        ],
        align=0,
        bound=1,
        unit=pj.row(),
        maxRecords=2,
    )
    no_max_records = pj.PrivDataFrame(
        value=frame,
        domain=row_df.domain,
        align=0,
        bound=1,
        unit=pj.row(),
        maxRecords=None,
    )
    unbounded_non_key = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intCategorical([1, 2])),
            pj.int64(pj.any()),
        ],
        align=0,
        bound=1,
        unit=pj.row(),
        maxRecords=2,
    )

    with pytest.raises(IndexError):
        row_df.groupby("missing").size()
    with pytest.raises(TypeError):
        row_df.groupby(0)  # type: ignore[arg-type]
    user_size = user_df.groupby("kind").size()
    assert user_size.bound == [
        pj.AggBound(
            l0=runtime.none(),
            l1=runtime.some(pj.aggScalarNat(1)),
            linf=runtime.none(),
            l2=runtime.none(),
        )
    ]
    with pytest.raises(pj.DomainMismatchError):
        non_categorical_key.groupby("kind").size()
    with pytest.raises(pj.DomainUnboundedError):
        no_max_records.groupby("kind").size()
    with pytest.raises(pj.DomainMismatchError):
        unbounded_non_key.groupby("kind").sum()
