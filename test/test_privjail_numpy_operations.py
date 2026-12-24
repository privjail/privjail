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

import json
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

import privjail as pj
import privjail.numpy as pnp
import privjail.runtime as runtime

from test.runtime_support import (
    PROJECT_ROOT,
    _patch_inherit_accountant_hook,
    _privjail_server_command,
    _unused_localhost_port,
    _write_dataset_registry,
)


def test_privjail_numpy_public_helpers_do_not_handwrite_private_ops() -> None:
    assert pnp.eye(2).dtype == np.dtype(float)
    np.testing.assert_array_equal(pnp.maximum(np.array([1, 3]), 2), np.array([2, 3]))
    np.testing.assert_allclose(
        pnp.exp(np.array([0.0, 1.0])), np.exp(np.array([0.0, 1.0]))
    )
    np.testing.assert_array_equal(
        pnp.concatenate([np.array([[1]]), np.array([[2]])], axis=1),
        np.array([[1, 2]]),
    )

    arr = pj.PrivNDArray(
        value=np.array([[1.0, 2.0]], dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=0,
        bound=1,
        domain=pj.ndDomainFloat64(True, linf=2.0),
        maxRecords=1,
    )

    def assert_same_metadata(out: object) -> pj.PrivNDArray:
        assert isinstance(out, pj.PrivNDArray)
        assert out.pshape == arr.pshape
        assert out.align == arr.align
        assert out.bound == arr.bound
        assert out.maxRecords == arr.maxRecords
        assert out.accountant is arr.accountant
        return out

    max_out = pnp.maximum(arr, 1.5)
    assert_same_metadata(max_out)
    np.testing.assert_allclose(max_out._value, np.maximum(arr._value, 1.5))
    exp_out = pnp.exp(arr)
    assert_same_metadata(exp_out)
    np.testing.assert_allclose(exp_out._value, np.exp(arr._value))
    large = pj.PrivNDArray(
        value=np.array([[800.0, 0.0]], dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=0,
        bound=1,
        domain=pj.ndDomainFloat64(True),
        maxRecords=1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        large_exp = pnp.exp(large)
    assert isinstance(large_exp, pj.PrivNDArray)
    assert np.isinf(large_exp._value[0, 0])
    assert large_exp._value[0, 1] == pytest.approx(1.0)
    gt_out = arr > 1.5
    assert_same_metadata(gt_out)
    np.testing.assert_allclose(gt_out._value, np.where(arr._value > 1.5, 1.0, 0.0))
    np.testing.assert_allclose(assert_same_metadata(arr * 2.0)._value, arr._value * 2.0)
    np.testing.assert_allclose(assert_same_metadata(2.0 * arr)._value, 2.0 * arr._value)
    np.testing.assert_allclose(assert_same_metadata(arr + 1.5)._value, arr._value + 1.5)
    np.testing.assert_allclose(assert_same_metadata(1.5 + arr)._value, 1.5 + arr._value)
    np.testing.assert_allclose(assert_same_metadata(arr / 2.0)._value, arr._value / 2.0)
    huge_div = pj.PrivNDArray(
        value=np.array([[1.0e308, 1.0]], dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=0,
        bound=1,
        domain=pj.ndDomainFloat64(False),
        maxRecords=1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        huge_div_out = huge_div / 1.0e-308
    assert np.isinf(huge_div_out._value[0, 0])
    assert huge_div_out._value[0, 1] == pytest.approx(1.0e308)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError):
            arr / 0.0
        with pytest.raises(ValueError):
            arr / float("nan")
    weights = np.array([[1.0, 0.5, -1.0], [0.0, 2.0, 1.0]], dtype=np.float64)
    matmul_out = arr @ weights
    assert isinstance(matmul_out, pj.PrivNDArray)
    assert matmul_out.pshape == [pj.record(), pj.shapeFixed(3)]
    assert matmul_out.align == arr.align
    assert matmul_out.bound == arr.bound
    assert matmul_out.maxRecords == arr.maxRecords
    assert matmul_out.accountant is arr.accountant
    np.testing.assert_allclose(matmul_out._value, arr._value @ weights)
    right = pj.PrivNDArray(
        value=np.array([[5.0]], dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(1)],
        align=arr.align,
        bound=3,
        domain=pj.ndDomainFloat64(True, linf=5.0),
        maxRecords=arr.maxRecords,
    )
    concat_out = pnp.concatenate([arr, right], axis=1)
    assert isinstance(concat_out, pj.PrivNDArray)
    assert concat_out.pshape == [pj.record(), pj.shapeFixed(3)]
    assert concat_out.align == arr.align
    assert concat_out.bound == arr.bound
    assert concat_out.maxRecords == arr.maxRecords
    assert concat_out.accountant is arr.accountant
    assert concat_out.domain == pj.ndDomainFloat64(
        False, runtime.none(), runtime.none(), runtime.none()
    )
    np.testing.assert_allclose(
        concat_out._value, np.concatenate([arr._value, right._value], axis=1)
    )
    with pytest.raises(NotImplementedError, match="generated verified NDArray rule"):
        pnp.concatenate([arr, right], axis=0)
    with pytest.raises(NotImplementedError, match="generated verified NDArray rule"):
        pnp.concatenate([arr, right._value], axis=1)


def test_privjail_int64_division_casts_through_verified_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accountant = pj.DummyAccountant()
    arr = pj.PrivNDArray(
        value=np.array([[0, 255], [128, 64]], dtype=np.int64),
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=21,
        bound=3,
        domain=pj.ndDomainInt64(linf=255),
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

    out = arr / 255.0

    assert isinstance(out, pj.PrivNDArray)
    np.testing.assert_allclose(out._value, arr._value.astype("float64") / 255.0)
    assert out._value.dtype == np.dtype("float64")
    assert out._value.dtype != np.dtype("object")
    assert out.pshape == arr.pshape
    assert out.align == arr.align
    assert out.bound == arr.bound
    assert out.maxRecords == arr.maxRecords
    assert out.accountant is accountant
    assert out.domain == pj.ndDomainFloat64(
        False, runtime.none(), runtime.none(), runtime.none()
    )
    assert [call[2] for call in calls] == [
        "PrivJail.castInt64ToFloat64NDArrayRule",
        "PrivJail.divConstFloat64NDArrayRule",
    ]
    assert calls[0][1] == (arr,)
    assert calls[1][1] == (calls[0][0], 255.0)


def test_privjail_eye_private_label_gather_uses_verified_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accountant = pj.DummyAccountant()
    labels = pj.PrivNDArray(
        value=np.array([0, 2, 1], dtype=np.int64),
        pshape=[pj.record()],
        align=17,
        bound=2,
        domain=pj.ndDomainInt64(linf=2),
        maxRecords=3,
        accountant=accountant,
    )
    hook_calls: list[tuple[object, tuple[object, ...], str, str]] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        hook_calls.append((result, inputs, rule, kind))
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    table = pnp.eye(3)
    assert isinstance(table, pj.PrivAggNDArray)
    assert table.dtype == np.dtype("float64")
    with pytest.raises(pj.DomainMismatchError, match="explicit uint64"):
        table[labels]

    prepared_labels = labels.astype("uint64").clip(0, 2)
    out = table[prepared_labels]

    assert isinstance(out, pj.PrivNDArray)
    np.testing.assert_allclose(
        out._value, np.eye(3, dtype=np.float64)[prepared_labels._value]
    )
    assert out._value.dtype == np.dtype("float64")
    assert out.pshape == [pj.record(), pj.shapeFixed(3)]
    assert out.domain == pj.ndDomainFloat64(
        False, runtime.none(), runtime.none(), runtime.none()
    )
    assert out.align == labels.align
    assert out.bound == labels.bound
    assert out.maxRecords == labels.maxRecords
    assert out.accountant is accountant
    assert [call[2] for call in hook_calls] == [
        "PrivJail.castInt64ToUInt64NDArrayRule",
        "PrivJail.clipUInt64WithIntBoundsNDArrayRule",
        "PrivJail.gatherPublicFloat64NDArrayRule",
    ]
    assert hook_calls[0][1] == (labels,)
    assert hook_calls[1][1] == (hook_calls[0][0], 0, 2)
    assert hook_calls[2][1][1] is prepared_labels

    bad_labels = pj.PrivNDArray(
        value=np.array([3], dtype=np.uint64),
        pshape=[pj.record()],
        align=17,
        bound=1,
        domain=pj.ndDomainUInt64(linf=3),
        maxRecords=1,
    )
    with pytest.raises(pj.DomainMismatchError, match="exceed"):
        table[bad_labels]
    clipped = table[bad_labels.clip(0, 2)]
    np.testing.assert_allclose(clipped._value, np.eye(3, dtype=np.float64)[[2]])
    with pytest.raises(TypeError, match="PrivNDArray labels"):
        table[np.array([0], dtype=np.uint64)]


def test_privjail_ndarray_float_binary_ops_use_verified_rules() -> None:
    accountant = pj.DummyAccountant()
    left = pj.PrivNDArray(
        value=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=9,
        bound=2,
        domain=pj.ndDomainFloat64(True, linf=4.0),
        maxRecords=2,
        accountant=accountant,
    )
    right = pj.PrivNDArray(
        value=np.array([[0.5, 1.5], [2.5, 3.5]], dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=9,
        bound=3,
        domain=pj.ndDomainFloat64(True, linf=4.0),
        maxRecords=2,
        accountant=pj.DummyAccountant(),
    )

    sub_out = left - right
    mul_out = left * right

    for out in (sub_out, mul_out):
        assert isinstance(out, pj.PrivNDArray)
        assert out.pshape == left.pshape
        assert out.align == left.align
        assert out.bound == left.bound
        assert out.maxRecords == left.maxRecords
        assert out.accountant is accountant
        assert out.domain == pj.ndDomainFloat64(
            False, runtime.none(), runtime.none(), runtime.none()
        )
        assert not hasattr(out.storage, "provenance")
        assert not hasattr(out.storage, "raw")
        assert out._value.dtype == np.dtype("float64")
        assert out._value.dtype != np.dtype("object")

    np.testing.assert_allclose(sub_out._value, left._value - right._value)
    np.testing.assert_allclose(mul_out._value, left._value * right._value)

    inplace = left.copy()
    inplace -= right
    np.testing.assert_allclose(inplace._value, left._value - right._value)
    assert inplace.pshape == left.pshape
    assert inplace.align == left.align
    assert inplace.bound == left.bound
    assert inplace.maxRecords == left.maxRecords
    assert inplace.accountant is accountant
    assert not hasattr(inplace.storage, "provenance")
    assert not hasattr(inplace.storage, "raw")


def test_privjail_ndarray_float_rank3_broadcast_mul_uses_verified_rule() -> None:
    accountant = pj.DummyAccountant()
    left = pj.PrivNDArray(
        value=np.arange(6, dtype=np.float64).reshape(2, 3, 1),
        pshape=[pj.record(), pj.shapeFixed(3), pj.shapeFixed(1)],
        align=13,
        bound=4,
        domain=pj.ndDomainFloat64(True, linf=5.0),
        maxRecords=2,
        accountant=accountant,
    )
    right = pj.PrivNDArray(
        value=np.array(
            [[[1.0, 2.0, 3.0, 4.0]], [[0.5, 1.5, 2.5, 3.5]]], dtype=np.float64
        ),
        pshape=[pj.record(), pj.shapeFixed(1), pj.shapeFixed(4)],
        align=13,
        bound=5,
        domain=pj.ndDomainFloat64(True, linf=4.0),
        maxRecords=2,
    )

    out = left * right

    assert isinstance(out, pj.PrivNDArray)
    assert out.pshape == [pj.record(), pj.shapeFixed(3), pj.shapeFixed(4)]
    assert out.align == left.align
    assert out.bound == left.bound
    assert out.maxRecords == left.maxRecords
    assert out.accountant is accountant
    assert out.domain == pj.ndDomainFloat64(
        False, runtime.none(), runtime.none(), runtime.none()
    )
    assert out._value.dtype == np.dtype("float64")
    assert out._value.dtype != np.dtype("object")
    np.testing.assert_allclose(out._value, left._value * right._value)


def test_privjail_row_keepdims_empty_width_boundaries() -> None:
    accountant = pj.DummyAccountant()
    arr = pj.PrivNDArray(
        value=np.empty((2, 0), dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(0)],
        align=22,
        bound=7,
        domain=pj.ndDomainFloat64(False),
        maxRecords=2,
        accountant=accountant,
    )

    row_sum = arr.sum(axis=1, keepdims=True)
    assert row_sum.pshape == [pj.record(), pj.shapeFixed(1)]
    assert row_sum.accountant is accountant
    np.testing.assert_allclose(row_sum._value, arr._value.sum(axis=1, keepdims=True))

    with pytest.raises(runtime.ShapeMismatchError):
        arr.max(axis=1, keepdims=True)


def test_privjail_ndarray_reshape_uses_verified_priv_dim_int() -> None:
    accountant = pj.DummyAccountant()
    value = np.arange(12, dtype=np.float64).reshape(2, 2, 3)
    arr = pj.PrivNDArray(
        value=value,
        pshape=[pj.record(), pj.shapeFixed(2), pj.shapeFixed(3)],
        align=23,
        bound=8,
        domain=pj.ndDomainFloat64(False),
        maxRecords=2,
        accountant=accountant,
    )

    record_dim = arr.shape[0]
    assert isinstance(record_dim, pj.PrivDimInt)
    assert record_dim.accountant is accountant
    assert not hasattr(record_dim, "base")
    assert not hasattr(record_dim, "align")
    assert not hasattr(record_dim, "scale")
    record_count = record_dim + 0
    assert isinstance(record_count, pj.PrivInt)
    assert not hasattr(record_count, "value")
    assert not hasattr(record_count, "bound")
    assert record_count._value == value.shape[0]
    assert record_count._bound == arr.bound
    scaled_dim = record_dim * 3
    assert isinstance(scaled_dim, pj.PrivDimInt)
    scaled_count = scaled_dim + 0
    assert scaled_count._value == value.shape[0] * 3
    assert scaled_count._bound == arr.bound * 3
    with pytest.raises(ValueError):
        record_dim * -1
    assert arr.shape[1] == 2
    assert arr.shape[2] == 3

    out = arr.reshape(arr.shape[0], -1)

    assert isinstance(out, pj.PrivNDArray)
    assert out.pshape == [pj.record(), pj.shapeFixed(6)]
    assert out.align == arr.align
    assert out.bound == arr.bound
    assert out.domain == arr.domain
    assert out.maxRecords == arr.maxRecords
    assert out.accountant is accountant
    assert out._value.dtype == np.dtype("float64")
    assert out._value.dtype != np.dtype("object")
    assert not out._value.flags.writeable
    np.testing.assert_array_equal(out._value, value.reshape(value.shape[0], -1))

    rank2 = pj.PrivNDArray(
        value=np.arange(6, dtype=np.float64).reshape(2, 3),
        pshape=[pj.record(), pj.shapeFixed(3)],
        align=23,
        bound=8,
        domain=pj.ndDomainFloat64(False),
        maxRecords=2,
        accountant=accountant,
    )
    trailing = rank2[:, :, None]
    leading = rank2[:, None, :]
    assert trailing.pshape == [pj.record(), pj.shapeFixed(3), pj.shapeFixed(1)]
    assert leading.pshape == [pj.record(), pj.shapeFixed(1), pj.shapeFixed(3)]
    assert trailing.accountant is accountant
    assert leading.accountant is accountant
    np.testing.assert_array_equal(trailing._value, rank2._value[:, :, None])
    np.testing.assert_array_equal(leading._value, rank2._value[:, None, :])

    with pytest.raises(TypeError, match="arr.shape\\[0\\]"):
        arr.reshape(value.shape[0], -1)
    with pytest.raises(TypeError, match="suffix dimensions"):
        arr.reshape(arr.shape[0], 2.5)


def test_privjail_ndarray_reshape_priv_dim_int_over_egrpc(tmp_path: Path) -> None:
    value = np.arange(12, dtype=np.float64).reshape(2, 2, 3)
    data_path = tmp_path / "reshape_dim.npz"
    schema_path = tmp_path / "reshape_dim.json"
    np.savez(data_path, x=value)
    schema_path.write_text(
        json.dumps(
            {
                "x": {
                    "dtype": "float64",
                    "shape": [None, 2, 3],
                    "maxRecords": 2,
                    "bound": 1,
                }
            }
        )
    )
    datasets = _write_dataset_registry(
        tmp_path,
        {
            str(data_path): {
                "kind": "ndarray",
                "path": str(data_path),
                "schema": str(schema_path),
            }
        },
    )
    port = _unused_localhost_port()
    server = subprocess.Popen(
        _privjail_server_command(port, datasets=datasets),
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

        arr = pnp.load(str(data_path), schema_path=str(schema_path))["x"]
        record_dim = arr.shape[0]
        assert isinstance(record_dim, pj.PrivDimInt)
        assert isinstance(record_dim + 0, pj.PrivInt)

        out = arr.reshape(record_dim, -1)

        assert out.shape[1] == 6
        assert out.pshape == [pj.record(), pj.shapeFixed(6)]
        assert out.bound == arr.bound
        assert out.align == arr.align
        assert out.maxRecords == runtime.some(2)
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


def test_generated_privterm_method_uses_accountant_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = np.array([[1, 2], [3, 4]], dtype=np.int64)
    arr = pj.PrivNDArray(
        value=value,
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=0,
        bound=1,
        domain=pj.ndDomainInt64(linf=4),
        maxRecords=2,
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

    result = arr.verified_identity()

    assert result is arr
    assert calls == [(arr, (arr,), "PrivJail.identityNDArrayRule", "method")]


def test_generated_ndarray_transpose_uses_raw_numpy_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.int64)
    accountant = pj.DummyAccountant()
    arr = pj.PrivNDArray(
        value=value,
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=7,
        bound=3,
        domain=pj.ndDomainInt64(linf=6),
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

    out = arr.transpose()

    np.testing.assert_array_equal(out._value, np.swapaxes(value, 0, 1))
    assert out.pshape == [pj.shapeFixed(2), pj.record()]
    assert out.align == arr.align
    assert out.bound == arr.bound
    assert out.domain is arr.domain
    assert out.maxRecords == arr.maxRecords
    assert out.accountant is accountant
    assert not out._value.flags.writeable
    assert calls == [(out, (arr,), "PrivJail.transposeNDArrayRule", "method")]
