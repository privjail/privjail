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
import math
import os
import json
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

import privjail as pj
import privjail.numpy as pnp
import privjail.numpy.array as ndarray_module
import privjail.numpy.storage as ndarray_storage
import privjail.runtime as runtime
from privjail.numpy.array import _matmul_lattice_quantize_k_from_metadata

from test.runtime_support import (
    PROJECT_ROOT,
    _expected_l2_clip_int64_rows,
    _lattice_provenance,
    _lattice_witness_payload,
    _patch_inherit_accountant_hook,
    _privjail_server_command,
    _unused_localhost_port,
    _write_dataset_registry,
)


def _expected_l1_clip_int64_rows(value: np.ndarray, C: int) -> np.ndarray:
    rows = value.reshape((value.shape[0], -1))
    norms = np.abs(rows).sum(axis=1)
    bshape = (value.shape[0],) + (1,) * (value.ndim - 1)
    internal_c = max(C - math.prod(value.shape[1:]), 0)
    active = (norms > C).reshape(bshape)
    scaled = np.floor_divide(
        internal_c * value,
        norms.reshape(bshape),
        out=np.zeros_like(value, dtype="int64"),
        where=active,
    )
    return np.where((norms <= C).reshape(bshape), value, scaled)


def _expected_l1_clip_float64_rows(value: np.ndarray, C: float) -> np.ndarray:
    rows = value.reshape((value.shape[0], -1))
    norms = np.abs(rows).sum(axis=1)
    bshape = (value.shape[0],) + (1,) * (value.ndim - 1)
    scales = np.divide(
        C,
        norms,
        out=np.ones_like(norms, dtype="float64"),
        where=np.logical_not(norms <= C),
    )
    return np.where(
        (norms <= C).reshape(bshape),
        value,
        value * scales.reshape(bshape),
    )


def _expected_l2_clip_float64_rows(value: np.ndarray, C: float) -> np.ndarray:
    rows = value.reshape((value.shape[0], -1))
    norms = np.sqrt(np.square(rows).sum(axis=1))
    bshape = (value.shape[0],) + (1,) * (value.ndim - 1)
    scales = np.divide(
        C,
        norms,
        out=np.ones_like(norms, dtype="float64"),
        where=np.logical_not(norms <= C),
    )
    return np.where(
        (norms <= C).reshape(bshape),
        value,
        value * scales.reshape(bshape),
    )


def test_privjail_ndarray_inplace_sub_updates_lattice_provenance() -> None:
    accountant = pj.DummyAccountant()
    provenance = pj.ndFloat64LatticeProvenance(k=3, linf=8, l2=8)
    left = pj.PrivNDArray(
        storage=ndarray_storage.privNDArrayStorageLatticeFloat64(
            np.array([[1, 2]], dtype=np.int64),
            provenance,
        ),
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=29,
        bound=1,
        domain=pj.ndDomainFloat64(False, linf=1.0, l2=1.0),
        maxRecords=1,
        accountant=accountant,
    )
    right = pj.PrivNDArray(
        value=np.array([[0.125, 0.125]], dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=29,
        bound=1,
        domain=pj.ndDomainFloat64(False, linf=1.0, l2=1.0),
        maxRecords=1,
        accountant=pj.DummyAccountant(),
    )

    left -= right

    np.testing.assert_allclose(left._value, np.array([[0.0, 0.125]], dtype=np.float64))
    assert left.domain == pj.ndDomainFloat64(False)
    assert not hasattr(left.storage, "provenance")
    assert not hasattr(left.storage, "raw")
    assert left.accountant is accountant


def test_privjail_ndarray_normalize_and_numpy_shaped_softmax_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accountant = pj.DummyAccountant()
    arr = pj.PrivNDArray(
        value=np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(3)],
        align=21,
        bound=6,
        domain=pj.ndDomainFloat64(True, linf=5.0),
        maxRecords=2,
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

    normalized = arr.normalize()
    normalized_via_top_level = pj.normalize(arr)
    for out in (normalized, normalized_via_top_level):
        assert isinstance(out, pj.PrivNDArray)
        assert out.pshape == arr.pshape
        assert out.align == arr.align
        assert out.bound == arr.bound
        assert out.maxRecords == arr.maxRecords
        assert out.accountant is accountant
        assert out.domain == pj.ndDomainFloat64(
            False, runtime.some(1.0), runtime.none(), runtime.some(1.0)
        )
        provenance = _lattice_provenance(out)
        assert isinstance(provenance, pj.ndFloat64LatticeProvenance)
        out_witness = _lattice_witness_payload(out)
        np.testing.assert_allclose(
            out._value,
            out_witness.astype(np.float64) * (2.0**-provenance.k),
        )
        assert not out_witness.flags.writeable
        assert out._value.dtype == np.dtype("float64")
        assert out._value.dtype != np.dtype("object")
    norms = np.sqrt(np.square(arr._value.reshape(arr._value.shape[0], -1)).sum(axis=1))
    expected_normalized = np.where(
        (norms > 0).reshape((arr._value.shape[0], 1)),
        arr._value / np.where(norms > 0, norms, 1.0).reshape((arr._value.shape[0], 1)),
        arr._value,
    )
    np.testing.assert_allclose(normalized._value, expected_normalized)
    np.testing.assert_allclose(normalized_via_top_level._value, expected_normalized)
    assert [call[2] for call in hook_calls] == [
        "PrivJail.normalizeL2Float64LatticeNDArrayRule",
        "PrivJail.normalizeL2Float64LatticeNDArrayRule",
    ]

    softmax_in = pj.PrivNDArray(
        value=np.array(
            [[1.0, 2.0, 3.0], [-1000.0, -1001.0, -1002.0]], dtype=np.float64
        ),
        pshape=[pj.record(), pj.shapeFixed(3)],
        align=22,
        bound=7,
        domain=pj.ndDomainFloat64(False),
        maxRecords=2,
        accountant=accountant,
    )
    row_max = softmax_in.max(axis=1, keepdims=True)
    shifted_priv = softmax_in - row_max
    exps_priv = pnp.exp(shifted_priv)
    row_sum = exps_priv.sum(axis=1, keepdims=True)
    softmax_out = exps_priv / row_sum
    shifted = softmax_in._value - softmax_in._value.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    sums = exps.sum(axis=1, keepdims=True)
    expected_softmax = exps / sums
    assert row_max.pshape == [pj.record(), pj.shapeFixed(1)]
    assert row_sum.pshape == [pj.record(), pj.shapeFixed(1)]
    np.testing.assert_allclose(
        row_max._value, softmax_in._value.max(axis=1, keepdims=True)
    )
    np.testing.assert_allclose(row_sum._value, sums)
    assert isinstance(softmax_out, pj.PrivNDArray)
    assert softmax_out.pshape == softmax_in.pshape
    assert softmax_out.align == softmax_in.align
    assert softmax_out.bound == softmax_in.bound
    assert softmax_out.maxRecords == softmax_in.maxRecords
    assert softmax_out.accountant is accountant
    assert softmax_out.domain == pj.ndDomainFloat64(False)
    assert softmax_out._value.dtype == np.dtype("float64")
    assert softmax_out._value.dtype != np.dtype("object")
    np.testing.assert_allclose(softmax_out._value, expected_softmax)


def test_privjail_ndarray_l1_normalize_uses_verified_lattice_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values_float = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    values_int = values_float.astype(np.int64)
    accountant = pj.DummyAccountant()
    float_arr = pj.PrivNDArray(
        value=values_float,
        pshape=[pj.record(), pj.shapeFixed(3)],
        align=31,
        bound=4,
        domain=pj.ndDomainFloat64(True, linf=5.0),
        maxRecords=2,
        accountant=accountant,
    )
    int_arr = pj.PrivNDArray(
        value=values_int,
        pshape=[pj.record(), pj.shapeFixed(3)],
        align=32,
        bound=4,
        domain=pj.ndDomainInt64(linf=4),
        maxRecords=2,
        accountant=accountant,
    )
    hook_calls: list[str] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        hook_calls.append(rule)
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    float_out = float_arr.normalize(ord=1)
    int_out = pj.normalize(int_arr, ord=1)

    expected = np.array(
        [[3.0 / 7.0, 4.0 / 7.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64
    )
    for out, source in ((float_out, float_arr), (int_out, int_arr)):
        assert out.pshape == source.pshape
        assert out.align == source.align
        assert out.bound == source.bound
        assert out.maxRecords == source.maxRecords
        assert out.accountant is accountant
        assert out.domain == pj.ndDomainFloat64(
            False, runtime.some(1.0), runtime.some(1.0), runtime.none()
        )
        provenance = _lattice_provenance(out)
        witness = _lattice_witness_payload(out)
        assert isinstance(provenance.l1, runtime.some)
        assert isinstance(provenance.linf, runtime.some)
        assert isinstance(provenance.l2, runtime.none)
        witness_l1_max = np.abs(witness).sum(axis=1, dtype=np.int64).max(initial=0)
        assert witness_l1_max <= provenance.l1.payload
        np.testing.assert_allclose(out._value, expected, atol=2.0**-provenance.k)

    assert hook_calls == [
        "PrivJail.normalizeL1Float64LatticeNDArrayRule",
        "PrivJail.normalizeL1Int64LatticeNDArrayRule",
    ]
    with pytest.raises(ValueError, match="ord=1 or ord=2"):
        float_arr.normalize(ord=0)


def test_privjail_ndarray_row_keepdims_division_totalizes_zero_denominators() -> None:
    accountant = pj.DummyAccountant()
    left = pj.PrivNDArray(
        value=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=23,
        bound=2,
        domain=pj.ndDomainFloat64(False),
        maxRecords=2,
        accountant=accountant,
    )
    rows = pj.PrivNDArray(
        value=np.array([[0.0], [2.0]], dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(1)],
        align=23,
        bound=2,
        domain=pj.ndDomainFloat64(False),
        maxRecords=2,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = left / rows

    assert isinstance(out, pj.PrivNDArray)
    assert out.pshape == left.pshape
    assert out.align == left.align
    assert out.bound == left.bound
    assert out.maxRecords == left.maxRecords
    assert out.accountant is accountant
    assert out.domain == pj.ndDomainFloat64(False)
    assert out._value.dtype == np.dtype("float64")
    assert out._value.dtype != np.dtype("object")
    np.testing.assert_allclose(
        out._value, np.array([[1.0, 2.0], [1.5, 2.0]], dtype=np.float64)
    )


def test_generated_int_floor_divide_helpers_totalize_zero_denominators() -> None:
    rows = np.array([0, 4], dtype=np.int64)
    zero = np.array([0, 0], dtype=np.int64)
    neg_one = np.array([-1, -1], dtype=np.int64)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        lo = ndarray_module._rowFloorSqrtIntExecStepLo(rows, zero, zero)
        hi = ndarray_module._rowFloorSqrtIntExecStepHi(rows, zero, zero)
        ok = ndarray_module._rowFloorSqrtIntCandidateOk(rows, neg_one)

    np.testing.assert_array_equal(lo, zero)
    np.testing.assert_array_equal(hi, zero)
    np.testing.assert_array_equal(ok, np.array([False, False]))


def test_numpy_multiply_int64_output_resolves_through_float64_loop() -> None:
    resolved = np.multiply.resolve_dtypes(
        (np.dtype("float64"), np.dtype("float64"), np.dtype("int64")),
        casting="unsafe",
    )

    assert resolved == (
        np.dtype("float64"),
        np.dtype("float64"),
        np.dtype("float64"),
    )


@pytest.mark.parametrize("k", [0, 1, 21, 26, 40, 52])
def test_numpy_multiply_int64_output_matches_multiply_then_cast(k: int) -> None:
    scale = float(1 << k)
    int64_upper_safe = np.nextafter(np.float64(2**63), np.float64(0.0))
    targets = np.array(
        [
            -(2.0**63),
            np.nextafter(np.float64(-(2**63)), np.float64(0.0)),
            -(2.0**62),
            -1.5,
            -1.0,
            -0.5,
            -0.0,
            0.0,
            0.5,
            1.0,
            1.5,
            np.nextafter(np.float64(2**62), np.float64(0.0)),
            2.0**62,
            int64_upper_safe,
        ],
        dtype=np.float64,
    )
    boundary_values = targets / scale
    rng = np.random.default_rng(0x50524A + k)
    guard_values = rng.uniform(-0.999, 0.999, size=4096) * ((2.0**62) / scale)
    values = np.concatenate((boundary_values, guard_values)).astype(np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        expected = (values * scale).astype("int64")
        actual = np.multiply(
            values,
            scale,
            out=np.empty_like(values, dtype="int64"),
            casting="unsafe",
        )

    assert actual.dtype == np.dtype("int64")
    np.testing.assert_array_equal(actual, expected)


def test_numpy_vecdot_int64_matches_guarded_square_then_row_sum() -> None:
    int64_max = int(np.iinfo(np.int64).max)
    width_four_bound = math.isqrt(int64_max // 4)
    width_three_bound = math.isqrt(int64_max // 3)
    cases = [
        np.empty((3, 0), dtype=np.int64),
        np.empty((0, 5), dtype=np.int64),
        np.array([[0], [1], [-1], [math.isqrt(int64_max)]], dtype=np.int64),
        np.array([[3, -4], [-5, 12], [0, 0]], dtype=np.int64),
        np.array(
            [
                [width_three_bound, -width_three_bound, width_three_bound],
                [-7, 11, -13],
            ],
            dtype=np.int64,
        ),
        np.array(
            [
                [
                    width_four_bound,
                    -width_four_bound,
                    width_four_bound,
                    -width_four_bound,
                ]
            ],
            dtype=np.int64,
        ),
    ]

    for values in cases:
        expected = np.square(values).sum(axis=1, dtype="int64")
        actual = np.vecdot(values, values, axis=1, dtype="int64")

        assert actual.dtype == np.dtype("int64")
        np.testing.assert_array_equal(actual, expected)


def test_generated_row_floor_sqrt_fast_path_does_not_evaluate_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = np.array([0, 1, 2, 3, 4, 15, 16, 17, 10**12], dtype=np.int64)

    def fail_fallback(_rows: np.ndarray) -> np.ndarray:
        raise AssertionError(
            "fallback should not be evaluated on the candidate fast path"
        )

    monkeypatch.setattr(ndarray_module, "_rowFloorSqrtIntExecFallback", fail_fallback)

    out = ndarray_module._rowFloorSqrtIntExec(rows)
    expected = np.array([math.isqrt(int(x)) for x in rows], dtype=np.int64)
    np.testing.assert_array_equal(out, expected)


def test_generated_row_floor_sqrt_uses_fallback_only_when_candidates_miss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = np.array([4, 9], dtype=np.int64)
    expected = np.array([2, 3], dtype=np.int64)
    calls = {"n": 0}

    monkeypatch.setattr(
        ndarray_module,
        "_rowFloorSqrtIntCandidateOk",
        lambda _rows, _cand: np.zeros_like(np.asarray(_rows), dtype=bool),
    )

    def fallback(_rows: np.ndarray) -> np.ndarray:
        calls["n"] += 1
        np.testing.assert_array_equal(_rows, rows)
        return expected

    monkeypatch.setattr(ndarray_module, "_rowFloorSqrtIntExecFallback", fallback)

    np.testing.assert_array_equal(ndarray_module._rowFloorSqrtIntExec(rows), expected)
    assert calls["n"] == 1


def test_privjail_lattice_float64_sum_consumes_witness_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accountant = pj.DummyAccountant()
    arr = pj.PrivNDArray(
        value=np.array([[3.0, 4.0, 0.0], [0.0, 5.0, 12.0]], dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(3)],
        align=22,
        bound=4,
        domain=pj.ndDomainFloat64(True, linf=12.0),
        maxRecords=2,
        accountant=accountant,
    )
    hook_calls: list[str] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        hook_calls.append(rule)
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    normalized = arr.normalize()
    total = normalized.sum(axis=0)

    assert isinstance(total, pj.PrivAggNDArray)
    assert total.accountant is accountant
    assert isinstance(total.bound[0].l2, runtime.some)
    assert isinstance(total.bound[0].l2.payload, pj.aggScalarDyadic)
    np.testing.assert_allclose(total._value, normalized._value.sum(axis=0))
    assert "PrivJail.quantizeFloat64NDArrayRule" not in hook_calls
    assert "PrivJail.clipL2RowsInt64NDArrayRule" not in hook_calls
    assert hook_calls == [
        "PrivJail.normalizeL2Float64LatticeNDArrayRule",
        "PrivJail.latticeWitnessFloat64NDArrayRule",
        "PrivJail.latticeScaleKFloat64NDArrayRule",
        "PrivJail.sumRowsL2NDArrayRule",
        "PrivJail.descaleInt64ToFloat64AggNDArrayRule",
    ]


def test_privjail_lattice_float64_matmul_consumes_witness_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accountant = pj.DummyAccountant()
    arr = pj.PrivNDArray(
        value=np.array([[3.0, 4.0, 0.0]], dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(3)],
        align=22,
        bound=1,
        domain=pj.ndDomainFloat64(True, linf=100.0),
        maxRecords=1,
        accountant=accountant,
    )
    hook_calls: list[str] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        hook_calls.append(rule)
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    normalized = arr.normalize()
    cov = normalized.T @ normalized

    assert isinstance(cov, pj.PrivAggNDArray)
    assert cov.accountant is accountant
    assert cov.shape == [3, 3]
    assert isinstance(cov.bound[0].l2, runtime.some)
    assert isinstance(cov.bound[0].l2.payload, pj.aggScalarDyadic)
    np.testing.assert_allclose(cov._value, normalized._value.T @ normalized._value)
    assert "PrivJail.quantizeFloat64NDArrayRule" not in hook_calls
    assert "PrivJail.quantizeFloat64WithKNDArrayRule" not in hook_calls
    assert "PrivJail.clipL2RowsInt64NDArrayRule" not in hook_calls
    assert hook_calls == [
        "PrivJail.normalizeL2Float64LatticeNDArrayRule",
        "PrivJail.transposeNDArrayRule",
        "PrivJail.latticeWitnessFloat64NDArrayRule",
        "PrivJail.latticeWitnessFloat64NDArrayRule",
        "PrivJail.latticeScaleKFloat64NDArrayRule",
        "PrivJail.latticeScaleKFloat64NDArrayRule",
        "PrivJail.matMulInt64LatticeNDArrayRule",
        "PrivJail.descaleInt64ToFloat64AggNDArrayRule",
    ]


def test_l1_normalized_float_matmul_consumes_lattice_witness_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accountant = pj.DummyAccountant()
    arr = pj.PrivNDArray(
        value=np.array([[3.0, 4.0]], dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=73,
        bound=1,
        # This public bound selects a witness scale whose product stays exactly
        # representable by the verified binary64 matmul boundary.
        domain=pj.ndDomainFloat64(True, linf=1024.0),
        maxRecords=1,
        accountant=accountant,
    )
    hook_calls: list[str] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        hook_calls.append(rule)
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    normalized = arr.normalize(ord=1)
    covariance = normalized.T @ normalized

    assert covariance.accountant is accountant
    assert covariance.shape == [2, 2]
    assert isinstance(covariance.bound[0].l1, runtime.some)
    assert isinstance(covariance.bound[0].l1.payload, pj.aggScalarDyadic)
    assert isinstance(covariance.bound[0].l2, runtime.none)
    np.testing.assert_allclose(
        covariance._value,
        normalized._value.T @ normalized._value,
    )
    assert "PrivJail.quantizeFloat64NDArrayRule" not in hook_calls
    assert "PrivJail.quantizeFloat64WithKNDArrayRule" not in hook_calls
    assert "PrivJail.clipL1RowsInt64NDArrayRule" not in hook_calls
    assert "PrivJail.clipL2RowsInt64NDArrayRule" not in hook_calls
    assert hook_calls == [
        "PrivJail.normalizeL1Float64LatticeNDArrayRule",
        "PrivJail.transposeNDArrayRule",
        "PrivJail.latticeWitnessFloat64NDArrayRule",
        "PrivJail.latticeWitnessFloat64NDArrayRule",
        "PrivJail.latticeScaleKFloat64NDArrayRule",
        "PrivJail.latticeScaleKFloat64NDArrayRule",
        "PrivJail.matMulInt64LatticeNDArrayRule",
        "PrivJail.descaleInt64ToFloat64AggNDArrayRule",
    ]


def test_private_lattice_matmul_selects_common_norm_with_l2_priority() -> None:
    left_value = np.array([[1, 0], [0, 1]], dtype=np.int64)
    right_value = np.array([[2, 0], [0, 2]], dtype=np.int64)

    def int_pair(
        left_domain: pj.ndDomainInt64,
        right_domain: pj.ndDomainInt64,
    ) -> tuple[pj.PrivNDArray, pj.PrivNDArray]:
        return (
            pj.PrivNDArray(
                value=left_value.copy(),
                pshape=[pj.shapeFixed(2), pj.record()],
                align=71,
                bound=3,
                domain=left_domain,
                maxRecords=2,
            ),
            pj.PrivNDArray(
                value=right_value.copy(),
                pshape=[pj.record(), pj.shapeFixed(2)],
                align=71,
                bound=3,
                domain=right_domain,
                maxRecords=2,
            ),
        )

    left_l1, right_l1 = int_pair(
        pj.ndDomainInt64(linf=1, l1=1),
        pj.ndDomainInt64(linf=2, l1=2),
    )
    l1_out = left_l1 @ right_l1
    np.testing.assert_array_equal(l1_out._value, left_value @ right_value)
    assert isinstance(l1_out.bound[0].l1, runtime.some)
    assert isinstance(l1_out.bound[0].l1.payload, pj.aggScalarNat)
    assert l1_out.bound[0].l1.payload.n == 6
    assert isinstance(l1_out.bound[0].l2, runtime.none)

    left_both, right_both = int_pair(
        pj.ndDomainInt64(linf=1, l1=1, l2=1),
        pj.ndDomainInt64(linf=2, l1=2, l2=2),
    )
    l2_out = left_both @ right_both
    np.testing.assert_array_equal(l2_out._value, left_value @ right_value)
    assert isinstance(l2_out.bound[0].l1, runtime.none)
    assert isinstance(l2_out.bound[0].l2, runtime.some)
    assert isinstance(l2_out.bound[0].l2.payload, pj.aggScalarNat)
    assert l2_out.bound[0].l2.payload.n == 6

    left_mixed, right_mixed = int_pair(
        pj.ndDomainInt64(linf=1, l1=1),
        pj.ndDomainInt64(linf=2, l2=2),
    )
    with pytest.raises(pj.DomainUnboundedError, match="common declared L1 or L2"):
        left_mixed @ right_mixed

    float_left = pj.PrivNDArray(
        value=left_value.astype(np.float64),
        pshape=[pj.shapeFixed(2), pj.record()],
        align=72,
        bound=3,
        domain=pj.ndDomainFloat64(True, linf=1.0, l1=1.0),
        maxRecords=2,
    )
    float_right = pj.PrivNDArray(
        value=right_value.astype(np.float64),
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=72,
        bound=3,
        domain=pj.ndDomainFloat64(True, linf=2.0, l1=2.0),
        maxRecords=2,
    )
    float_l1_out = float_left @ float_right
    np.testing.assert_allclose(float_l1_out._value, left_value @ right_value)
    assert isinstance(float_l1_out.bound[0].l1, runtime.some)
    assert isinstance(float_l1_out.bound[0].l1.payload, pj.aggScalarDyadic)
    assert isinstance(float_l1_out.bound[0].l2, runtime.none)

    float_right_l2 = pj.PrivNDArray(
        value=right_value.astype(np.float64),
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=72,
        bound=3,
        domain=pj.ndDomainFloat64(True, linf=2.0, l2=2.0),
        maxRecords=2,
    )
    with pytest.raises(pj.DomainUnboundedError, match="common declared L1 or L2"):
        float_left @ float_right_l2


def test_int64_lattice_matmul_float64_boundary_exactness() -> None:
    scale = 2**20
    left = np.array([[scale, -scale], [scale - 3, scale + 5]], dtype=np.int64)
    right = np.array(
        [[scale - 7, scale + 11], [scale + 13, -scale + 17]], dtype=np.int64
    )
    expected = left.astype(object) @ right.astype(object)

    result_float = left.astype(np.float64) @ right.astype(np.float64)
    np.testing.assert_array_equal(result_float, expected.astype(np.float64))
    np.testing.assert_array_equal(
        result_float.astype(np.int64), expected.astype(np.int64)
    )


def test_privjail_lattice_float64_ordinary_ops_materialize_explicitly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accountant = pj.DummyAccountant()
    arr = pj.PrivNDArray(
        value=np.array([[3.0, 4.0, 0.0]], dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(3)],
        align=22,
        bound=1,
        domain=pj.ndDomainFloat64(True, linf=100.0),
        maxRecords=1,
        accountant=accountant,
    )
    hook_calls: list[str] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        hook_calls.append(rule)
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    normalized = arr.normalize()
    mask = normalized > 0.0
    exps = pnp.exp(normalized)

    np.testing.assert_allclose(mask._value, np.where(normalized._value > 0.0, 1.0, 0.0))
    np.testing.assert_allclose(exps._value, np.exp(normalized._value))
    assert mask.accountant is accountant
    assert exps.accountant is accountant
    assert not hasattr(mask.storage, "provenance")
    assert not hasattr(mask.storage, "raw")
    assert not hasattr(exps.storage, "provenance")
    assert not hasattr(exps.storage, "raw")
    assert hook_calls == [
        "PrivJail.normalizeL2Float64LatticeNDArrayRule",
        "PrivJail.materializeFloat64NDArrayRule",
        "PrivJail.gtConstFloat64NDArrayRule",
        "PrivJail.materializeFloat64NDArrayRule",
        "PrivJail.expFloat64NDArrayRule",
    ]


def test_generated_ndarray_int64_row_clips_use_vectorized_numpy_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = np.array([[3, 4], [1, -1], [-6, 8], [0, 0]], dtype=np.int64)
    accountant = pj.DummyAccountant()
    arr = pj.PrivNDArray(
        value=value,
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=12,
        bound=4,
        domain=pj.ndDomainInt64(linf=8),
        maxRecords=4,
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

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        l1_out = pj.clip_norm(arr, bound=5, ord=1)
        l2_out = pj.clip_norm(arr, bound=5, ord=2)

    expected_l1 = _expected_l1_clip_int64_rows(value, 5)
    expected_l2 = _expected_l2_clip_int64_rows(value, 5)
    np.testing.assert_array_equal(l1_out._value, expected_l1)
    np.testing.assert_array_equal(l2_out._value, expected_l2)

    for out in (l1_out, l2_out):
        assert out._value.dtype == np.dtype("int64")
        assert out._value.dtype != np.dtype("object")
        assert out.pshape == arr.pshape
        assert out.align == arr.align
        assert out.bound == arr.bound
        assert out.maxRecords == arr.maxRecords
        assert out.accountant is accountant
        assert not out._value.flags.writeable

    assert l1_out.domain == pj.ndDomainInt64(
        runtime.some(5), runtime.some(5), runtime.none()
    )
    assert l2_out.domain == pj.ndDomainInt64(
        runtime.some(5), runtime.none(), runtime.some(5)
    )
    assert hook_calls == [
        (l1_out, (arr, 5), "PrivJail.clipL1RowsInt64NDArrayRule", "method"),
        (l2_out, (arr, 5), "PrivJail.clipL2RowsInt64NDArrayRule", "method"),
    ]


def test_generated_ndarray_float64_row_clips_use_vectorized_numpy_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = np.array(
        [[3.0, 4.0], [0.0, 0.0], [1.0, -1.0], [-6.0, 8.0]], dtype=np.float64
    )
    accountant = pj.DummyAccountant()
    arr = pj.PrivNDArray(
        value=value,
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=13,
        bound=5,
        domain=pj.ndDomainFloat64(True, linf=10.0),
        maxRecords=4,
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

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        l1_out = pj.clip_norm(arr, bound=5.0, ord=1)
        l2_out = pj.clip_norm(arr, bound=5.0, ord=2)

    expected_l1 = _expected_l1_clip_float64_rows(value, 5.0)
    expected_l2 = _expected_l2_clip_float64_rows(value, 5.0)
    np.testing.assert_allclose(l1_out._value, expected_l1)
    np.testing.assert_allclose(l2_out._value, expected_l2)

    for out in (l1_out, l2_out):
        assert out._value.dtype == np.dtype("float64")
        assert out._value.dtype != np.dtype("object")
        assert out.pshape == arr.pshape
        assert out.align == arr.align
        assert out.bound == arr.bound
        assert out.maxRecords == arr.maxRecords
        assert out.accountant is accountant
        assert not out._value.flags.writeable

    assert l1_out.domain.finite is False
    assert l2_out.domain.finite is False
    assert isinstance(l1_out.domain.l1, runtime.some)
    assert isinstance(l2_out.domain.l2, runtime.some)
    assert float(l1_out.domain.l1.payload) >= 5.0
    assert float(l2_out.domain.l2.payload) >= 5.0
    assert _lattice_provenance(l1_out).l1 != runtime.none()
    assert _lattice_provenance(l2_out).l2 != runtime.none()
    assert [call[2] for call in hook_calls] == [
        "PrivJail.quantizeFloat64WithKNDArrayRule",
        "PrivJail.clipL1RowsInt64NDArrayRule",
        "PrivJail.descaleInt64ToFloat64NDArrayRule",
        "PrivJail.quantizeFloat64WithKNDArrayRule",
        "PrivJail.clipL2RowsInt64NDArrayRule",
        "PrivJail.descaleInt64ToFloat64NDArrayRule",
    ]


def test_generated_ndarray_float64_clip_normalize_nonfinite_paths_are_warning_free() -> (
    None
):
    nonfinite = pj.PrivNDArray(
        value=np.array([[np.nan, np.inf], [-np.inf, 1.0]], dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=43,
        bound=2,
        domain=pj.ndDomainFloat64(False, linf=2.0),
        maxRecords=2,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(pj.DomainUnboundedError):
            pj.clip_norm(nonfinite, bound=2.0, ord=1)
        with pytest.raises(pj.DomainUnboundedError):
            pj.clip_norm(nonfinite, bound=2.0, ord=2)

    repaired = pnp.nan_to_num(nonfinite, nan=0.0, posinf=0.0, neginf=0.0)
    assert repaired.domain == pj.ndDomainFloat64(
        True, runtime.some(2.0), runtime.none(), runtime.none()
    )
    np.testing.assert_array_equal(
        repaired._value,
        np.nan_to_num(nonfinite._value, nan=0.0, posinf=0.0, neginf=0.0),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        repaired_l1 = pj.clip_norm(repaired, bound=2.0, ord=1)
        repaired_l2 = pj.clip_norm(repaired, bound=2.0, ord=2)
        repaired_norm = pj.clip_norm(repaired, bound=2.0, ord=2)

    assert repaired_l1.domain.finite is False
    assert repaired_l2.domain.finite is False
    assert isinstance(repaired_l1.domain.l1, runtime.some)
    assert isinstance(repaired_l2.domain.l2, runtime.some)
    assert float(repaired_l1.domain.l1.payload) >= 2.0
    assert float(repaired_l2.domain.l2.payload) >= 2.0
    assert repaired_norm.domain == repaired_l2.domain
    assert _lattice_provenance(repaired_l1).l1 != runtime.none()
    assert _lattice_provenance(repaired_l2).l2 != runtime.none()
    repaired_l1.sum(axis=0)
    repaired_l2.sum(axis=0)

    with pytest.raises(NotImplementedError, match="explicit posinf"):
        pnp.nan_to_num(repaired_l2)
    with pytest.raises(
        NotImplementedError, match="requires nan, posinf, and neginf to match"
    ):
        pnp.nan_to_num(repaired_l2, nan=0.0, posinf=1.0, neginf=0.0)

    finite_zero_row = pj.PrivNDArray(
        value=np.array([[0.0, 0.0], [-3.0, 4.0], [5.0, -12.0]], dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=44,
        bound=3,
        domain=pj.ndDomainFloat64(True, linf=12.0),
        maxRecords=3,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        normalized = pj.normalize(finite_zero_row)

    assert normalized.domain == pj.ndDomainFloat64(
        False, runtime.some(1.0), runtime.none(), runtime.some(1.0)
    )
    np.testing.assert_allclose(
        normalized._value[0], np.array([0.0, 0.0], dtype=np.float64)
    )

    huge_finite = pj.PrivNDArray(
        value=np.array([[1e308, -1e308]], dtype=np.float64),
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=45,
        bound=1,
        domain=pj.ndDomainFloat64(True, linf=1e308),
        maxRecords=1,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(pj.DomainUnboundedError):
            pj.clip_norm(huge_finite, bound=1.0, ord=2)


def test_generated_ndarray_float64_row_clips_are_warning_free_over_egrpc(
    tmp_path: Path,
) -> None:
    value = np.array(
        [[3.0, 4.0], [0.0, 0.0], [1.0, -1.0], [-6.0, 8.0]],
        dtype=np.float64,
    )
    data_path = tmp_path / "clip_rows.npz"
    schema_path = tmp_path / "clip_rows.json"
    np.savez(data_path, x=value)
    schema_path.write_text(
        json.dumps(
            {
                "x": {
                    "dtype": "float64",
                    "shape": [None, 2],
                    "maxRecords": 4,
                    "bound": 1,
                    "finite": True,
                    "linf": 10.0,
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
    ledger = tmp_path / "clip_rows.sqlite"
    port = _unused_localhost_port()
    env = os.environ.copy()
    env["PYTHONWARNINGS"] = "error::RuntimeWarning"
    server = subprocess.Popen(
        _privjail_server_command(port, datasets=datasets, ledger=ledger),
        cwd=PROJECT_ROOT,
        env=env,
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
        assert isinstance(arr, pj.PrivNDArray)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            l1_out = pj.clip_norm(arr, bound=5.0, ord=1)
            l2_out = pj.clip_norm(arr, bound=5.0, ord=2)
            normalized_l1 = arr.normalize(ord=1)
            zero_rows = arr.max(axis=1, keepdims=True) * 0.0
            div_out = arr / zero_rows
            with pytest.raises(ValueError):
                arr / 0.0
            l1_out.sum(axis=0)
            l2_out.sum(axis=0)
            exp_out = pnp.exp(arr + 800.0)
            exp_idx = pj.exponential_mechanism(
                [0.0, 1.0],
                sensitivity=1.0,
                accountant=arr.accountant,
                eps=0.5,
            )

        l1_has_provenance, l1_provenance = l1_out._lattice_float64_provenance()
        l2_has_provenance, l2_provenance = l2_out._lattice_float64_provenance()
        assert l1_has_provenance is True
        assert l2_has_provenance is True
        assert l1_out.domain.finite is False
        assert l2_out.domain.finite is False
        assert isinstance(l1_out.domain.l1, runtime.some)
        assert isinstance(l2_out.domain.l2, runtime.some)
        assert float(l1_out.domain.l1.payload) >= 5.0
        assert float(l2_out.domain.l2.payload) >= 5.0
        assert l1_provenance.l1 != runtime.none()
        assert l2_provenance.l2 != runtime.none()
        assert normalized_l1.domain == pj.ndDomainFloat64(
            False, runtime.some(1.0), runtime.some(1.0), runtime.none()
        )
        assert div_out.domain == pj.ndDomainFloat64(False)
        assert div_out.pshape == arr.pshape
        assert exp_out.domain == pj.ndDomainFloat64(False)
        assert exp_out.pshape == arr.pshape
        assert exp_idx in (0, 1)
        eps_spent, delta_spent = arr.accountant.budget_spent
        assert eps_spent == pytest.approx(0.5)
        assert delta_spent == pytest.approx(0.0)
        del normalized_l1
    except BaseException as exc:
        failed = exc
        raise
    finally:
        if connected:
            pj.disconnect()
        gc.collect()
        server.terminate()
        try:
            stdout, stderr = server.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            stdout, stderr = server.communicate(timeout=5)
        if failed is not None and (stdout or stderr):
            print(stdout)
            print(stderr)
        assert "RuntimeWarning" not in stderr


def test_generated_ndarray_float64_sum_uses_quantize_descale_hourglass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = np.array([[1.0, 2.0], [3.0, -4.0], [2.0, 1.0]], dtype=np.float64)
    accountant = pj.DummyAccountant()
    arr = pj.PrivNDArray(
        value=value,
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=14,
        bound=6,
        domain=pj.ndDomainFloat64(True, linf=5.0, l2=5.0),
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

    total = arr.sum(axis=0)

    assert isinstance(total, pj.PrivAggNDArray)
    assert total.accountant is accountant
    assert total._value.dtype == np.dtype("float64")
    assert total._value.dtype != np.dtype("object")
    np.testing.assert_allclose(total._value, value.sum(axis=0))
    assert isinstance(total.bound[0].l2, runtime.some)
    assert isinstance(total.bound[0].l2.payload, pj.aggScalarDyadic)
    assert total.bound[0].l2.payload.n * (
        2.0 ** -total.bound[0].l2.payload.k
    ) == pytest.approx(30.0)
    assert [call[2] for call in hook_calls] == [
        "PrivJail.quantizeFloat64NDArrayRule",
        "PrivJail.clipL2RowsInt64NDArrayRule",
        "PrivJail.sumRowsL2NDArrayRule",
        "PrivJail.descaleInt64ToFloat64AggNDArrayRule",
    ]


def test_generated_ndarray_float64_l1_sum_uses_quantize_l1_waist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = np.array([[1.0, 2.0], [-1.0, 1.0], [2.0, -2.0]], dtype=np.float64)
    accountant = pj.DummyAccountant()
    arr = pj.PrivNDArray(
        value=value,
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=24,
        bound=6,
        domain=pj.ndDomainFloat64(True, linf=5.0, l1=5.0),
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

    total = arr.sum(axis=0)

    assert isinstance(total, pj.PrivAggNDArray)
    assert total.accountant is accountant
    assert total._value.dtype == np.dtype("float64")
    assert total._value.dtype != np.dtype("object")
    np.testing.assert_allclose(total._value, value.sum(axis=0))
    assert [call[2] for call in hook_calls] == [
        "PrivJail.quantizeFloat64NDArrayRule",
        "PrivJail.clipL1RowsInt64NDArrayRule",
        "PrivJail.sumRowsL1NDArrayRule",
        "PrivJail.descaleInt64ToFloat64AggNDArrayRule",
    ]


def test_generated_lattice_matmul_quantize_k_matches_mnist_budget() -> None:
    assert (
        _matmul_lattice_quantize_k_from_metadata(
            1.0,
            60_000,
            784,
            runtime.none(),
            runtime.some(1.0),
            1.0,
            60_000,
            784,
            runtime.none(),
            runtime.some(1.0),
            1.0,
            1.0,
        )
        == 18
    )
    assert (
        _matmul_lattice_quantize_k_from_metadata(
            1.0,
            60_000,
            784,
            runtime.some(1.0),
            runtime.none(),
            1.0,
            60_000,
            784,
            runtime.some(1.0),
            runtime.none(),
            1.0,
            1.0,
            1,
        )
        == 18
    )
