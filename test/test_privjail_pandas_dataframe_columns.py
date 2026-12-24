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

import gc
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

from test.runtime_support import (
    PROJECT_ROOT,
    _patch_inherit_accountant_hook,
    _privjail_server_command,
    _unused_localhost_port,
    _write_dataset_registry,
)


@pytest.mark.parametrize("copy_on_write", [False, True])
@pytest.mark.parametrize("column_kind", ["numpy", "nullable", "string", "categorical"])
def test_dataframe_functional_column_updates_preserve_source_and_dtype(
    copy_on_write: bool,
    column_kind: str,
) -> None:
    with pd.option_context("mode.copy_on_write", copy_on_write):
        if column_kind == "numpy":
            values = pd.Series([1, 2, 3], index=[10, 11, 12], dtype="int64")
            domain = pj.int64(pj.intRange(pj.interval(0, 3)))
        elif column_kind == "nullable":
            values = pd.Series([1, pd.NA, 3], index=[10, 11, 12], dtype="Int64")
            domain = pj.nullableInt64(pj.intRange(pj.interval(0, 3)))
        elif column_kind == "string":
            values = pd.Series(["a", "b", "c"], index=[10, 11, 12], dtype="string")
            domain = pj.string(pj.stringCategorical(["a", "b", "c"]))
        else:
            values = pd.Series(
                pd.Categorical(
                    ["a", None, "c"], categories=["a", "b", "c"], ordered=True
                ),
                index=[10, 11, 12],
            )
            domain = pj.nullableString(pj.stringCategorical(["a", "b", "c"]))

        if column_kind == "numpy":
            target_values = pd.Series([3, 2, 1], index=[10, 11, 12], dtype="int64")
        elif column_kind == "nullable":
            target_values = pd.Series([3, pd.NA, 1], index=[10, 11, 12], dtype="Int64")
        elif column_kind == "string":
            target_values = pd.Series(
                ["c", "b", "a"], index=[10, 11, 12], dtype="string"
            )
        else:
            target_values = pd.Series(
                pd.Categorical(
                    ["c", None, "a"], categories=["a", "b", "c"], ordered=True
                ),
                index=[10, 11, 12],
            )

        input_frame = pd.DataFrame({"base": values, "target": target_values})
        original = input_frame.copy(deep=True)

        replaced = pj.PrivDataFrame(
            value=input_frame,
            domain=[domain, domain],
            align=901,
            bound=1,
            unit=pj.row(),
            maxRecords=3,
        )
        replacement = replaced["base"]
        replaced_out = replaced.with_column("target", replacement)
        expected_replaced = original.copy(deep=True)
        expected_replaced["target"] = original["base"]
        pd.testing.assert_frame_equal(replaced_out._value, expected_replaced)
        pd.testing.assert_frame_equal(replaced._value, original)
        pd.testing.assert_frame_equal(input_frame, original)
        assert list(replaced_out._value.index) == [10, 11, 12]
        assert replaced_out._value["target"].dtype == values.dtype

        append_input = input_frame.copy(deep=True)
        appended = pj.PrivDataFrame(
            value=append_input,
            domain=[domain, domain],
            align=902,
            bound=1,
            unit=pj.row(),
            maxRecords=3,
        )
        appended_out = appended.with_column("added", appended["base"])
        expected_appended = original.copy(deep=True)
        expected_appended["added"] = original["base"]
        pd.testing.assert_frame_equal(appended_out._value, expected_appended)
        pd.testing.assert_frame_equal(appended._value, original)
        pd.testing.assert_frame_equal(append_input, original)
        assert list(appended_out._value.index) == [10, 11, 12]
        assert appended_out._value["added"].dtype == values.dtype


def test_float_numeric_rules_cross_verified_dense_cast_for_categorical_storage() -> (
    None
):
    values = pd.Series(
        pd.Categorical([1.0, 2.0, 1.0], categories=[1.0, 2.0], ordered=True),
        dtype="category",
    )
    series = pj.PrivSeries(
        value=values,
        domain=pj.float64(pj.floatCategorical([1.0, 2.0])),
        align=903,
        bound=1,
        maxRecords=3,
    )

    compared = series._gt_const_float64(1.5)
    pd.testing.assert_series_equal(
        compared._value,
        pd.Series([False, True, False], dtype="bool"),
    )
    clipped = series._clip_float64(1.5, 2.0)
    pd.testing.assert_series_equal(
        clipped._value,
        pd.Series([1.5, 2.0, 1.5], dtype="float64"),
    )


def test_priv_dataframe_setitem_replaces_existing_column_with_verified_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accountant = pj.DummyAccountant()
    frame = pd.DataFrame(
        {
            "latitude": pd.Series([0, 9, 10, 25], dtype="int64"),
            "lat_bin": pd.Series([0, 0, 0, 0], dtype="uint64"),
        }
    )
    df = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intRange(pj.interval(0, 30))),
            pj.uint64(pj.uintCategorical([0, 1, 2])),
        ],
        align=121,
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

    cut = ppd.cut(df["latitude"], bins=[0, 10, 20, 30], labels=[0, 1, 2], right=False)
    old_align = df.align
    df["lat_bin"] = cut

    expected = pd.Series([0, 0, 1, 2], name="lat_bin", dtype="UInt64")
    pd.testing.assert_series_equal(df._value["lat_bin"], expected)
    assert df.domain == [
        pj.int64(pj.intRange(pj.interval(0, 30))),
        pj.nullableUInt64(pj.uintCategorical([0, 1, 2])),
    ]
    assert df.bound == 2
    assert isinstance(df.maxRecords, runtime.some)
    assert df.maxRecords.payload == 4
    assert df.align == old_align
    assert df.accountant is accountant

    counts = df["lat_bin"].value_counts(sort=False)
    max_count = counts.max()
    assert max_count._value == 2
    assert max_count._bound == 2
    assert [(rule, kind) for _result, _inputs, rule, kind in calls] == [
        ("PrivJail.columnByNameDataFrameRule", "method"),
        ("PrivJail.cutNullableInt64SeriesRule", "function"),
        ("PrivJail.assignColumnByNameDataFrameRule", "method"),
        ("PrivJail.columnByNameDataFrameRule", "method"),
        ("PrivJail.valueCountsSeriesRule", "method"),
        ("PrivJail.maxAggSeriesRule", "method"),
    ]
    assert calls[2][1] == (df, "lat_bin", cut)


def test_priv_dataframe_setitem_appends_new_column_positionally_with_verified_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accountant = pj.DummyAccountant()
    df = pj.PrivDataFrame(
        value=pd.DataFrame(
            {"a": pd.Series([10, 20], index=[100, 101], dtype="int64")},
            index=[100, 101],
        ),
        domain=[pj.int64(pj.intRange(pj.interval(0, 100)))],
        align=707,
        bound=2,
        unit=pj.row(),
        maxRecords=2,
        accountant=accountant,
    )
    series = pj.PrivSeries(
        value=pd.Series([1, 2], index=[101, 100], name="b", dtype="Int64"),
        domain=pj.nullableInt64(pj.intRange(pj.interval(0, 2))),
        align=df.align,
        bound=df.bound,
        unit=pj.series_user(maxFreq=2),
        maxRecords=2,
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

    old_align = df.align
    df["b"] = series

    expected = pd.DataFrame(
        {
            "a": pd.Series([10, 20], index=[100, 101], dtype="int64"),
            "b": pd.Series([1, 2], index=[100, 101], dtype="Int64"),
        },
        index=[100, 101],
    )
    pd.testing.assert_frame_equal(df._value, expected)
    assert df.domain == [
        pj.int64(pj.intRange(pj.interval(0, 100))),
        pj.nullableInt64(pj.intRange(pj.interval(0, 2))),
    ]
    assert df.bound == 2
    assert df.align == old_align
    assert df.accountant is accountant
    assert [(rule, kind) for _result, _inputs, rule, kind in calls] == [
        ("PrivJail.assignColumnByNameDataFrameRule", "method"),
    ]
    assert calls[0][1] == (df, "b", series)


def test_user_dataframe_setitem_preserves_user_unit_for_non_key_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accountant = pj.DummyAccountant()
    frame = pd.DataFrame(
        {
            "user_id": pd.Series([1, 1, 2], dtype="int64"),
            "score": pd.Series([10, 20, 30], dtype="int64"),
            "flag": pd.Series([True, False, True], dtype="bool"),
        }
    )
    df = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intRange(pj.interval(0, 10))),
            pj.int64(pj.intRange(pj.interval(0, 100))),
            pj.bool(pj.boolCategorical([False, True])),
        ],
        align=812,
        bound=2,
        unit=pj.user(keyCol=0, maxFreq=2),
        maxRecords=3,
        accountant=accountant,
    )
    replacement = df["flag"]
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

    old_align = df.align
    df["score"] = replacement

    expected = frame.copy()
    expected["score"] = frame["flag"]
    pd.testing.assert_frame_equal(df._value, expected)
    assert df.domain == [
        pj.int64(pj.intRange(pj.interval(0, 10))),
        pj.bool(pj.boolCategorical([False, True])),
        pj.bool(pj.boolCategorical([False, True])),
    ]
    assert df.unit == pj.user(keyCol=0, maxFreq=2)
    assert df.bound == 2
    assert df.align == old_align
    assert df.maxRecords == runtime.some(3)
    assert df.accountant is accountant
    assert [(rule, kind) for _result, _inputs, rule, kind in calls] == [
        ("PrivJail.assignColumnByNameDataFrameRule", "method"),
    ]


def test_user_dataframe_setitem_rejects_user_key_column() -> None:
    frame = pd.DataFrame(
        {
            "user_id": pd.Series([1, 1, 2], dtype="int64"),
            "score": pd.Series([10, 20, 30], dtype="int64"),
        }
    )
    df = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intRange(pj.interval(0, 10))),
            pj.int64(pj.intRange(pj.interval(0, 100))),
        ],
        align=813,
        bound=2,
        unit=pj.user(keyCol=0, maxFreq=2),
        maxRecords=3,
    )
    replacement = df["score"]

    with pytest.raises(pj.DomainMismatchError):
        df["user_id"] = replacement


def test_user_dataframe_setitem_appends_column_preserving_user_unit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accountant = pj.DummyAccountant()
    frame = pd.DataFrame(
        {
            "user_id": pd.Series([1, 1, 2], dtype="int64"),
            "score": pd.Series([10, 20, 30], dtype="int64"),
        }
    )
    df = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intRange(pj.interval(0, 10))),
            pj.int64(pj.intRange(pj.interval(0, 100))),
        ],
        align=814,
        bound=2,
        unit=pj.user(keyCol=0, maxFreq=2),
        maxRecords=3,
        accountant=accountant,
    )
    added = df["score"]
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

    old_align = df.align
    df["score_copy"] = added

    expected = frame.copy()
    expected["score_copy"] = frame["score"]
    pd.testing.assert_frame_equal(df._value, expected)
    assert df.domain == [
        pj.int64(pj.intRange(pj.interval(0, 10))),
        pj.int64(pj.intRange(pj.interval(0, 100))),
        pj.int64(pj.intRange(pj.interval(0, 100))),
    ]
    assert df.unit == pj.user(keyCol=0, maxFreq=2)
    assert df.bound == 2
    assert df.align == old_align
    assert df.maxRecords == runtime.some(3)
    assert df.accountant is accountant
    assert [(rule, kind) for _result, _inputs, rule, kind in calls] == [
        ("PrivJail.assignColumnByNameDataFrameRule", "method"),
    ]


def test_user_dataframe_setitem_preserves_user_unit_over_egrpc(tmp_path: Path) -> None:
    csv_path = tmp_path / "user_setitem.csv"
    schema_path = tmp_path / "user_setitem.json"
    pd.DataFrame(
        {
            "user_id": pd.Series([1, 1, 2], dtype="int64"),
            "score": pd.Series([10, 20, 30], dtype="int64"),
            "flag": pd.Series([True, False, True], dtype="bool"),
        }
    ).to_csv(csv_path, index=False)
    schema_path.write_text(
        json.dumps(
            {
                "maxRecords": 3,
                "bound": 2,
                "columns": {
                    "user_id": {
                        "type": "int64",
                        "range": [0, 10],
                        "user_key": True,
                        "maxFreq": 2,
                    },
                    "score": {"type": "int64", "range": [0, 100]},
                    "flag": {"type": "category", "categories": [False, True]},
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
    # Collect disconnected local remoteclass objects before opening a client.
    gc.collect()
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
        old_align = df.align
        head_one = df.groupby("user_id").head(1)
        head_many = df.groupby("user_id").head(4)
        assert head_one.unit == pj.user(keyCol=0, maxFreq=1)
        assert head_many.unit == pj.user(keyCol=0, maxFreq=2)

        reordered = df.select_columns([2, 0, 1])
        assert reordered.unit == pj.user(keyCol=1, maxFreq=2)
        assert reordered.bound == 2
        assert reordered.align == old_align
        replacement = reordered["flag"]
        precomputed_user_id = reordered["user_id"]
        indexed_user_id = reordered.col(1)
        assert precomputed_user_id.bound == runtime.some(2)
        assert indexed_user_id.bound == runtime.some(2)
        reordered["score"] = replacement
        reordered["user_id_copy"] = precomputed_user_id
        assert reordered.unit == pj.user(keyCol=1, maxFreq=2)
        assert reordered.align == old_align

        without_key = df.select_columns([2, 1])
        assert isinstance(without_key.unit, pj.row)
        assert without_key.bound == 4
        assert without_key.align == old_align

        duplicate_key = df.select_columns([0, 2, 0])
        assert duplicate_key.unit == pj.user(keyCol=0, maxFreq=2)
        assert duplicate_key.bound == 2
        assert duplicate_key.align == old_align

        precomputed_key = df["user_id"]
        row_view = df.to_row()
        row_view["user_id_copy"] = precomputed_key
        assert isinstance(row_view.unit, pj.row)
        assert row_view.bound == 4
        assert row_view.align == old_align

        with pytest.raises(pj.DomainMismatchError):
            df["user_id"] = df["flag"]

        df["score"] = df["flag"]

        assert df.unit == pj.user(keyCol=0, maxFreq=2)
        assert df.bound == 2
        assert df.align == old_align
        assert df.maxRecords == runtime.some(3)
        assert df["score"].bound == runtime.some(4)
        # Release the extra index-path proxy while the egrpc connection is live.
        del head_one, head_many, indexed_user_id
        gc.collect()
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


def test_priv_dataframe_setitem_replaces_existing_column_over_egrpc(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "setitem_cut.csv"
    schema_path = tmp_path / "setitem_cut.json"
    pd.DataFrame(
        {
            "latitude": pd.Series([0, 9, 10, 25], dtype="int64"),
            "lat_bin": pd.Series([0, 0, 0, 0], dtype="int64"),
        }
    ).to_csv(csv_path, index=False)
    schema_path.write_text(
        json.dumps(
            {
                "unit": "row",
                "maxRecords": 4,
                "bound": 2,
                "columns": {
                    "latitude": {"type": "int64", "range": [0, 30]},
                    "lat_bin": {"type": "int64", "range": [0, 2]},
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
        old_align = df.align

        df["lat_bin"] = ppd.cut(
            df["latitude"],
            bins=[0, 10, 20, 30],
            labels=[0, 1, 2],
            right=False,
        )
        assert df.align == old_align
        released = (
            df["lat_bin"].value_counts(sort=False).reveal(mech="laplace", scale=8.0)
        )
        assert isinstance(released, pd.Series)
        assert list(released.index) == [0, 1, 2]
        assert np.isfinite(released.to_numpy(dtype=np.float64)).all()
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


def test_priv_dataframe_setitem_appends_new_column_over_egrpc(tmp_path: Path) -> None:
    csv_path = tmp_path / "append_cut.csv"
    schema_path = tmp_path / "append_cut.json"
    pd.DataFrame({"latitude": pd.Series([0, 9, 10, 25], dtype="int64")}).to_csv(
        csv_path,
        index=False,
    )
    schema_path.write_text(
        json.dumps(
            {
                "unit": "row",
                "maxRecords": 4,
                "bound": 2,
                "columns": {
                    "latitude": {"type": "int64", "range": [0, 30]},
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
        old_align = df.align
        df["lat_bin"] = ppd.cut(
            df["latitude"],
            bins=[0, 10, 20, 30],
            labels=[0, 1, 2],
            right=False,
        )
        assert df.align == old_align
        released = (
            df["lat_bin"].value_counts(sort=False).reveal(mech="laplace", scale=8.0)
        )
        assert isinstance(released, pd.Series)
        assert list(released.index) == [0, 1, 2]
        assert np.isfinite(released.to_numpy(dtype=np.float64)).all()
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


def test_generated_dataframe_col_uses_raw_pandas_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame(
        {
            "count": pd.Series([1, 2, 3], dtype="int64"),
            "flag": pd.Series([True, False, True], dtype="bool"),
            "score": pd.Series([1.5, 2.5, 3.5], dtype="float64"),
        },
        index=pd.Index(["a", "b", "c"], name="rid"),
    )
    accountant = pj.DummyAccountant()
    df = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intRange(pj.interval(0, 5))),
            pj.bool(pj.boolCategorical([False, True])),
            pj.float64(pj.floatRange(pj.floatInterval(0.0, 5.0))),
        ],
        align=12,
        bound=3,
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

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    int_col = df.col(0)
    bool_col = df.col(1)
    float_col = df.col(2)

    pd.testing.assert_series_equal(int_col._value, frame.iloc[:, 0])
    pd.testing.assert_series_equal(bool_col._value, frame.iloc[:, 1])
    pd.testing.assert_series_equal(float_col._value, frame.iloc[:, 2])
    assert int_col.domain == df.domain[0]
    assert bool_col.domain == df.domain[1]
    assert float_col.domain == df.domain[2]
    for out in (int_col, bool_col, float_col):
        assert out._value.index.equals(frame.index)
        assert out.align == df.align
        assert out.bound == runtime.some(df.bound)
        assert out.maxRecords == df.maxRecords
        assert out.accountant is accountant
    assert int_col._value.name == "count"
    assert bool_col._value.name == "flag"
    assert float_col._value.name == "score"
    assert calls == [
        (int_col, (df, 0), "PrivJail.columnByIndexDataFrameRule", "method"),
        (bool_col, (df, 1), "PrivJail.columnByIndexDataFrameRule", "method"),
        (float_col, (df, 2), "PrivJail.columnByIndexDataFrameRule", "method"),
    ]


def test_generated_user_dataframe_col_uses_raw_pandas_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame(
        {
            "user_id": pd.Series([1, 1, 2], dtype="int64"),
            "flag": pd.Series([True, False, True], dtype="bool"),
            "score": pd.Series([1.5, 2.5, 3.5], dtype="float64"),
        },
        index=pd.Index(["a", "b", "c"], name="rid"),
    )
    accountant = pj.DummyAccountant()
    df = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intRange(pj.interval(0, 5))),
            pj.bool(pj.boolCategorical([False, True])),
            pj.float64(pj.floatRange(pj.floatInterval(0.0, 5.0))),
        ],
        align=13,
        bound=2,
        unit=pj.user(keyCol=0, maxFreq=2),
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

    int_col = df.col(0)
    bool_col = df.col(1)
    float_col = df.col(2)

    pd.testing.assert_series_equal(int_col._value, frame.iloc[:, 0])
    pd.testing.assert_series_equal(bool_col._value, frame.iloc[:, 1])
    pd.testing.assert_series_equal(float_col._value, frame.iloc[:, 2])
    assert int_col.domain == df.domain[0]
    assert bool_col.domain == df.domain[1]
    assert float_col.domain == df.domain[2]
    assert isinstance(int_col._unit, pj.series_user)
    assert int_col._unit.maxFreq == 2
    assert int_col.bound == runtime.some(df.bound)
    with pytest.raises(pj.DomainUnboundedError):
        int_col.sum()
    for out in (bool_col, float_col):
        assert out._unit == pj.row()
        assert out.bound == runtime.some(4)
    for out in (int_col, bool_col, float_col):
        assert out._value.index.equals(frame.index)
        assert out.align == df.align
        assert out.maxRecords == df.maxRecords
        assert out.accountant is accountant
    assert int_col._value.name == "user_id"
    assert bool_col._value.name == "flag"
    assert float_col._value.name == "score"
    assert calls == [
        (int_col, (df, 0), "PrivJail.columnByIndexUserDataFrameRule", "method"),
        (bool_col, (df, 1), "PrivJail.columnByIndexUserDataFrameRule", "method"),
        (float_col, (df, 2), "PrivJail.columnByIndexUserDataFrameRule", "method"),
    ]


@pytest.mark.parametrize(
    ("key_values", "key_domain"),
    [
        (
            pd.Series([1, 1, 2], dtype="int64"),
            pj.int64(pj.intRange(pj.interval(0, 5))),
        ),
        (
            pd.Series([1, 1, 2], dtype="uint64"),
            pj.uint64(pj.uintCategorical([1, 2])),
        ),
        (
            pd.Series([False, False, True], dtype="bool"),
            pj.bool(pj.boolCategorical([False, True])),
        ),
        (
            pd.Series(["a", "a", "b"], dtype="object"),
            pj.string(pj.stringCategorical(["a", "b"])),
        ),
        (
            pd.Series([1.5, 1.5, 2.5], dtype="float64"),
            pj.float64(pj.floatCategorical([1.5, 2.5])),
        ),
    ],
    ids=["int64", "uint64", "bool", "string", "float64"],
)
def test_user_dataframe_key_projection_bound_for_supported_dtypes(
    key_values: pd.Series,
    key_domain: object,
) -> None:
    frame = pd.DataFrame({"key": key_values})
    df = pj.PrivDataFrame(
        value=frame,
        domain=[key_domain],
        align=1313,
        bound=3,
        unit=pj.user(keyCol=0, maxFreq=2),
        maxRecords=3,
    )

    by_index = df.col(0)
    by_name = df["key"]

    for projected in (by_index, by_name):
        pd.testing.assert_series_equal(projected._value, frame["key"])
        assert projected._unit == pj.series_user(maxFreq=2)
        assert projected.bound == runtime.some(3)
        assert projected.align == df.align
        assert projected.maxRecords == df.maxRecords


def test_generated_dataframe_col_by_name_uses_verified_rules_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame(
        {
            "count": pd.Series([1, 2, 3], dtype="int64"),
            "flag": pd.Series([True, False, True], dtype="bool"),
        },
        index=pd.Index(["a", "b", "c"], name="rid"),
    )
    accountant = pj.DummyAccountant()
    row_df = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intRange(pj.interval(0, 5))),
            pj.bool(pj.boolCategorical([False, True])),
        ],
        align=14,
        bound=3,
        unit=pj.row(),
        maxRecords=3,
        accountant=accountant,
    )
    user_df = pj.PrivDataFrame(
        value=frame,
        domain=row_df.domain,
        align=15,
        bound=2,
        unit=pj.user(keyCol=0, maxFreq=2),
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

    count_col = row_df["count"]
    user_key_col = user_df["count"]
    flag_col = user_df["flag"]

    pd.testing.assert_series_equal(count_col._value, frame["count"])
    pd.testing.assert_series_equal(flag_col._value, frame["flag"])
    assert count_col._value.index.equals(frame.index)
    assert flag_col._value.index.equals(frame.index)
    assert count_col._value.name == "count"
    assert flag_col._value.name == "flag"
    assert count_col.domain == row_df.domain[0]
    assert flag_col.domain == user_df.domain[1]
    assert count_col.align == row_df.align
    assert flag_col.align == user_df.align
    assert count_col.bound == runtime.some(row_df.bound)
    assert user_key_col._unit == pj.series_user(maxFreq=2)
    assert user_key_col.bound == runtime.some(user_df.bound)
    assert user_key_col.align == user_df.align
    assert user_key_col.accountant is accountant
    assert flag_col._unit == pj.row()
    assert flag_col.bound == runtime.some(4)
    assert count_col.maxRecords == row_df.maxRecords
    assert flag_col.maxRecords == user_df.maxRecords
    assert count_col.accountant is accountant
    assert flag_col.accountant is accountant
    assert calls == [
        (count_col, (row_df, "count"), "PrivJail.columnByNameDataFrameRule", "method"),
        (user_key_col, (user_df, "count"), "PrivJail.columnByNameUserDataFrameRule", "method"),
        (flag_col, (user_df, "flag"), "PrivJail.columnByNameUserDataFrameRule", "method"),
    ]


def test_generated_dataframe_select_columns_uses_raw_pandas_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame(
        {
            "count": pd.Series([1, 2, 3], dtype="int64"),
            "flag": pd.Series([True, False, True], dtype="bool"),
            "score": pd.Series([1.5, 2.5, 3.5], dtype="float64"),
        },
        index=pd.Index(["a", "b", "c"], name="rid"),
    )
    accountant = pj.DummyAccountant()
    df = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intRange(pj.interval(0, 5))),
            pj.bool(pj.boolCategorical([False, True])),
            pj.float64(pj.floatRange(pj.floatInterval(0.0, 5.0))),
        ],
        align=16,
        bound=3,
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

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    by_index = df.select_columns([0, 2])
    by_name = df[["count", "score"]]

    pd.testing.assert_frame_equal(by_index._value, frame.iloc[:, [0, 2]])
    pd.testing.assert_frame_equal(by_name._value, frame[["count", "score"]])
    assert by_index._value.index.equals(frame.index)
    assert by_name._value.index.equals(frame.index)
    assert list(by_index._value.columns) == ["count", "score"]
    assert list(by_name._value.columns) == ["count", "score"]
    assert by_index.domain == [df.domain[0], df.domain[2]]
    assert by_name.domain == [df.domain[0], df.domain[2]]
    for out in (by_index, by_name):
        assert out.align == df.align
        assert out.bound == df.bound
        assert isinstance(out.unit, pj.row)
        assert out.maxRecords == df.maxRecords
        assert out.accountant is accountant
    assert calls == [
        (by_index, (df, [0, 2]), "PrivJail.selectColumnsDataFrameRule", "method"),
        (
            by_name,
            (df, ["count", "score"]),
            "PrivJail.selectColumnsByNameDataFrameRule",
            "method",
        ),
    ]


def test_user_dataframe_select_columns_preserves_source_alignment() -> None:
    frame = pd.DataFrame(
        {
            "user_id": pd.Series([1, 1, 2], dtype="int64"),
            "score": pd.Series([10, 20, 30], dtype="int64"),
            "flag": pd.Series([True, False, True], dtype="bool"),
        }
    )
    domain = [
        pj.int64(pj.intRange(pj.interval(0, 10))),
        pj.int64(pj.intRange(pj.interval(0, 100))),
        pj.bool(pj.boolCategorical([False, True])),
    ]
    df = pj.PrivDataFrame(
        value=frame,
        domain=domain,
        align=1717,
        bound=3,
        unit=pj.user(keyCol=0, maxFreq=2),
        maxRecords=3,
    )

    reordered = df.select_columns([2, 0, 1])
    pd.testing.assert_frame_equal(reordered._value, frame.iloc[:, [2, 0, 1]])
    assert reordered.domain == [domain[2], domain[0], domain[1]]
    assert reordered.unit == pj.user(keyCol=1, maxFreq=2)
    assert reordered.bound == 3
    assert reordered.align == df.align

    reordered_by_name = df[["flag", "user_id", "score"]]
    pd.testing.assert_frame_equal(
        reordered_by_name._value,
        frame[["flag", "user_id", "score"]],
    )
    assert reordered_by_name.domain == [domain[2], domain[0], domain[1]]
    assert reordered_by_name.unit == pj.user(keyCol=1, maxFreq=2)
    assert reordered_by_name.bound == 3
    assert reordered_by_name.align == df.align

    replacement = reordered["flag"]
    precomputed_user_id = reordered["user_id"]
    assert precomputed_user_id._unit == pj.series_user(maxFreq=2)
    assert precomputed_user_id.bound == runtime.some(reordered.bound)
    reordered["score"] = replacement
    reordered["user_id_copy"] = precomputed_user_id
    expected_reordered = frame.iloc[:, [2, 0, 1]].copy()
    expected_reordered["score"] = expected_reordered["flag"]
    expected_reordered["user_id_copy"] = frame["user_id"]
    pd.testing.assert_frame_equal(reordered._value, expected_reordered)
    assert reordered.unit == pj.user(keyCol=1, maxFreq=2)
    assert reordered.align == df.align
    with pytest.raises(pj.DomainMismatchError):
        reordered["user_id"] = precomputed_user_id

    without_key = df.select_columns([2, 1])
    pd.testing.assert_frame_equal(without_key._value, frame.iloc[:, [2, 1]])
    assert without_key.domain == [domain[2], domain[1]]
    assert isinstance(without_key.unit, pj.row)
    assert without_key.bound == 6
    assert without_key.align == df.align

    duplicate_key = df.select_columns([0, 2, 0])
    pd.testing.assert_frame_equal(duplicate_key._value, frame.iloc[:, [0, 2, 0]])
    assert duplicate_key.domain == [domain[0], domain[2], domain[0]]
    assert duplicate_key.unit == pj.user(keyCol=0, maxFreq=2)
    assert duplicate_key.bound == 3
    assert duplicate_key.align == df.align

    empty = df.select_columns([])
    pd.testing.assert_frame_equal(empty._value, frame.iloc[:, []])
    assert isinstance(empty.unit, pj.row)
    assert empty.bound == 6
    assert empty.align == df.align

    precomputed_key = df["user_id"]
    assert precomputed_key.bound == runtime.some(df.bound)
    row_view = df.to_row()
    row_view["user_id_copy"] = precomputed_key
    expected_row_view = frame.copy()
    expected_row_view["user_id_copy"] = frame["user_id"]
    pd.testing.assert_frame_equal(row_view._value, expected_row_view)
    assert isinstance(row_view.unit, pj.row)
    assert row_view.bound == 6
    assert row_view.align == df.align


def test_user_dataframe_select_columns_requires_max_freq_without_key() -> None:
    frame = pd.DataFrame(
        {
            "user_id": pd.Series([1, 1, 2], dtype="int64"),
            "score": pd.Series([10, 20, 30], dtype="int64"),
        }
    )
    df = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intRange(pj.interval(0, 10))),
            pj.int64(pj.intRange(pj.interval(0, 100))),
        ],
        align=1718,
        bound=3,
        unit=pj.user(keyCol=0),
        maxRecords=3,
    )

    key_only = df.select_columns([0])
    assert key_only.unit == pj.user(keyCol=0)
    assert key_only.align == df.align
    assert key_only["user_id"].bound == runtime.some(df.bound)
    with pytest.raises(pj.DomainUnboundedError):
        df.select_columns([1])
    with pytest.raises(pj.DomainUnboundedError):
        df.select_columns([])


def test_generated_dataframe_col_bad_index_and_type_errors() -> None:
    frame = pd.DataFrame(
        {
            "user_id": pd.Series([1, 1], dtype="int64"),
            "flag": pd.Series([True, False], dtype="bool"),
        }
    )
    domain = [
        pj.int64(pj.intRange(pj.interval(0, 2))),
        pj.bool(pj.boolCategorical([False, True])),
    ]
    row_df = pj.PrivDataFrame(
        value=frame,
        domain=domain,
        align=0,
        bound=1,
        unit=pj.row(),
        maxRecords=2,
    )
    user_df = pj.PrivDataFrame(
        value=frame,
        domain=domain,
        align=0,
        bound=1,
        unit=pj.user(keyCol=0, maxFreq=2),
        maxRecords=2,
    )

    with pytest.raises(IndexError):
        row_df.col(2)
    with pytest.raises(IndexError):
        user_df.col(2)
    pd.testing.assert_series_equal(row_df.col("flag")._value, frame["flag"])
    with pytest.raises(IndexError):
        row_df["missing"]
    with pytest.raises(IndexError):
        user_df["missing"]
    with pytest.raises(IndexError):
        row_df.select_columns([0, 2])
    with pytest.raises(IndexError):
        row_df.select_columns([-1])
    with pytest.raises(IndexError):
        row_df.select_columns(["flag", "missing"])
    with pytest.raises(TypeError):
        row_df.select_columns([0, "flag"])  # type: ignore[list-item]
    selected_key = user_df.select_columns([0])
    assert selected_key.unit == pj.user(keyCol=0, maxFreq=2)
    assert selected_key.align == user_df.align
