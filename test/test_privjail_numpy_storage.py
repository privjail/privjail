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


import numpy as np
import pytest

import privjail as pj
import privjail.numpy as pnp
import privjail.numpy.storage as ndarray_storage
import privjail.runtime as runtime

from test.runtime_support import (
    _lattice_provenance,
    _lattice_witness_payload,
)


def test_ndarray_constructor_is_lightweight_for_domain_checks() -> None:
    arr = pj.PrivNDArray(
        value=np.array([1.0], dtype=np.float64),
        pshape=[pj.record()],
        align=0,
        bound=1,
        domain=pj.ndDomainInt64(),
        maxRecords=None,
    )

    assert arr.domain.kind == "int64"


def test_import_and_construct_priv_ndarray() -> None:
    value = np.array([[1, 2], [3, 4]], dtype=np.int64)
    arr = pj.PrivNDArray(
        value=value,
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=0,
        bound=1,
        domain=pj.ndDomainInt64(linf=4),
        maxRecords=2,
    )

    assert arr._value is value
    assert not arr._value.flags.writeable
    assert arr.domain.kind == "int64"
    assert arr.maxRecords == runtime.some(2)
    assert arr.verified_bound() == 1
    assert arr.verified_identity() is arr


def test_privjail_histogramdd_int64_flatten() -> None:
    value = np.array([[0, 0], [0, 1], [1, 2], [2, 1]], dtype=np.int64)
    arr = pj.PrivNDArray(
        value=value,
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=0,
        bound=1,
        domain=pj.ndDomainInt64(linf=2),
        maxRecords=4,
    )

    hist, edges = pnp.histogramdd(arr, bins=[list(range(4)), list(range(4))])
    expected = np.array(
        [
            [1, 1, 0],
            [0, 0, 1],
            [0, 1, 0],
        ],
        dtype=np.int64,
    )

    assert isinstance(hist, pj.PrivAggNDArray)
    assert [edge.tolist() for edge in edges] == [[0.0, 1.0, 2.0, 3.0]] * 2
    np.testing.assert_array_equal(hist._value, expected)

    flat = hist.flatten()
    assert flat.shape == [9]
    assert flat.domain == hist.domain
    assert flat.bound == hist.bound
    np.testing.assert_array_equal(flat._value, expected.reshape(9))


def test_privjail_histogramdd_rejects_noninteger_private_edges() -> None:
    value = np.array([[0, 0], [1, 1]], dtype=np.int64)
    arr = pj.PrivNDArray(
        value=value,
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=0,
        bound=1,
        domain=pj.ndDomainInt64(linf=1),
        maxRecords=2,
    )

    with pytest.raises(ValueError, match="integer-valued bin edges"):
        pnp.histogramdd(arr, bins=[np.linspace(0.0, 1.0, 3), np.array([0, 1, 2])])


def test_priv_ndarray_accepts_plain_storage_constructor() -> None:
    value = np.array([[1, 2], [3, 4]], dtype=np.int64)
    arr = pj.PrivNDArray(
        storage=value,
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=0,
        bound=1,
        domain=pj.ndDomainInt64(linf=4),
        maxRecords=2,
    )

    assert arr._value is value
    assert arr.storage.value is value
    assert not value.flags.writeable

    with pytest.raises(TypeError, match="either value or storage"):
        pj.PrivNDArray(
            value=value.copy(),
            storage=value.copy(),
            pshape=[pj.record(), pj.shapeFixed(2)],
            domain=pj.ndDomainInt64(linf=4),
            maxRecords=2,
        )


def test_priv_ndarray_lattice_storage_materializes_value_lazily() -> None:
    witness = np.array([[16, 32]], dtype=np.int64)
    provenance = pj.ndFloat64LatticeProvenance(k=4, linf=32, l2=36)
    storage = ndarray_storage.privNDArrayStorageLatticeFloat64(witness, provenance)

    arr = pj.PrivNDArray(
        storage=storage,
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=0,
        bound=1,
        domain=pj.ndDomainFloat64(False),
        maxRecords=1,
    )

    assert arr.storage is storage
    assert storage._value_cache is None
    np.testing.assert_array_equal(arr.storage.raw, witness)
    assert storage._value_cache is None

    materialized = arr._value

    assert storage._value_cache is materialized
    assert materialized is arr._value
    np.testing.assert_array_equal(materialized, witness.astype(np.float64) * (2.0**-4))
    assert not materialized.flags.writeable


def test_privjail_float64_lattice_provenance_metadata_roundtrip() -> None:
    from privjail.domain import check_ndarray_domain
    from privjail.numpy.util import (
        NDDomainFloat64Payload,
        NDFloat64LatticeProvenancePayload,
    )

    provenance = pj.ndFloat64LatticeProvenance(k=7, linf=32, l2=36)
    domain = pj.ndDomainFloat64(False, linf=1.25)
    witness = np.array([[16, 32]], dtype=np.int64)

    with pytest.raises(ValueError, match="k must be a nonnegative int"):
        pj.ndFloat64LatticeProvenance(k=-1)
    with pytest.raises(ValueError, match="l2 must be a nonnegative int"):
        pj.ndFloat64LatticeProvenance(k=0, l2=1.25)  # type: ignore[arg-type]

    assert domain.kind == "float64"

    match domain:
        case pj.ndDomainFloat64(finite, linf, l1, l2):
            assert finite is False
            assert linf == runtime.some(1.25)
            assert l1 == runtime.none()
            assert l2 == runtime.none()
        case _:
            raise AssertionError(
                "ndDomainFloat64 should keep 4-field pattern compatibility"
            )

    unpacked = NDDomainFloat64Payload.pack(domain).unpack()
    assert unpacked == domain
    check_ndarray_domain(np.array([0.125, 0.25], dtype=np.float64), unpacked)

    provenance_unpacked = NDFloat64LatticeProvenancePayload.pack(provenance).unpack()
    assert provenance_unpacked == provenance

    arr = pj.PrivNDArray(
        storage=ndarray_storage.privNDArrayStorageLatticeFloat64(witness, provenance),
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=0,
        bound=1,
        domain=pj.ndDomainFloat64(False),
        maxRecords=1,
    )
    assert _lattice_provenance(arr) == provenance
    assert _lattice_provenance(arr).linf == runtime.some(32)
    assert _lattice_provenance(arr).l1 == runtime.none()
    assert _lattice_provenance(arr).l2 == runtime.some(36)
    arr_witness = _lattice_witness_payload(arr)
    np.testing.assert_array_equal(arr_witness, witness)
    assert not arr_witness.flags.writeable

    reshaped = arr.reshape(arr.shape[0], -1)
    assert _lattice_provenance(reshaped) == provenance
    reshaped_witness = _lattice_witness_payload(reshaped)
    np.testing.assert_array_equal(reshaped_witness, witness.reshape((1, 2)))
    np.testing.assert_array_equal(reshaped._value, arr._value.reshape((1, 2)))

    transposed = arr.T
    assert _lattice_provenance(transposed) == provenance
    transposed_witness = _lattice_witness_payload(transposed)
    np.testing.assert_array_equal(transposed_witness, witness.T)
    np.testing.assert_array_equal(transposed._value, arr._value.T)

    copied = arr.copy()
    assert _lattice_provenance(copied) == provenance
    copied_witness = _lattice_witness_payload(copied)
    np.testing.assert_array_equal(copied_witness, witness)
    assert not copied_witness.flags.writeable


def test_generated_ndarray_descale_int64_to_float64_produces_lattice_provenance() -> (
    None
):
    accountant = pj.DummyAccountant()
    value = np.array([[2, -4], [6, 8]], dtype=np.int64)
    arr = pj.PrivNDArray(
        value=value,
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=0,
        bound=1,
        domain=pj.ndDomainInt64(linf=8, l1=14, l2=10),
        maxRecords=2,
        accountant=accountant,
    )

    out = arr._descale_int64_nd_to_float64(2)

    np.testing.assert_array_equal(out._value, value.astype(np.float64) * 0.25)
    assert out.domain == pj.ndDomainFloat64(False, linf=2.0, l1=3.5, l2=2.5)
    assert _lattice_provenance(out) == pj.ndFloat64LatticeProvenance(
        k=2, linf=8, l1=14, l2=10
    )
    assert type(out.storage).__name__ == "privNDArrayStorageLatticeFloat64"
    assert out.storage.provenance == _lattice_provenance(out)
    np.testing.assert_array_equal(out.storage.raw, value)
    assert not out.storage.raw.flags.writeable
    np.testing.assert_array_equal(out.storage.value, out._value)
    assert out.storage.value is out._value
    assert out.storage.value is out.storage.value
    assert not out.storage.value.flags.writeable
    out_witness = _lattice_witness_payload(out)
    np.testing.assert_array_equal(out_witness, value)
    assert not out_witness.flags.writeable
    assert out.accountant is accountant

    with pytest.raises(pj.DomainUnboundedError, match="scale k must be non-negative"):
        arr._descale_int64_nd_to_float64(-1)

    missing_linf = pj.PrivNDArray(
        value=np.array([[2, -4]], dtype=np.int64),
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=0,
        bound=1,
        domain=pj.ndDomainInt64(l1=6, l2=5),
        maxRecords=1,
    )
    with pytest.raises(pj.DomainUnboundedError, match="domain lacks .int64 Linf"):
        missing_linf._descale_int64_nd_to_float64(2)


def test_privjail_float64_clip_uses_lattice_provenance_when_supported() -> None:
    accountant = pj.DummyAccountant()
    value = np.array([[-0.5, 0.5, 2.0]], dtype=np.float64)
    arr = pj.PrivNDArray(
        value=value,
        pshape=[pj.record(), pj.shapeFixed(3)],
        align=0,
        bound=1,
        domain=pj.ndDomainFloat64(True, linf=2.0),
        maxRecords=1,
        accountant=accountant,
    )

    out = arr.clip(0.0, 1.0)

    np.testing.assert_allclose(out._value, np.clip(value, 0.0, 1.0))
    assert out.accountant is accountant
    assert out.pshape == arr.pshape
    assert out.align == arr.align
    assert out.bound == arr.bound
    assert out.maxRecords == arr.maxRecords
    provenance = _lattice_provenance(out)
    assert isinstance(provenance, pj.ndFloat64LatticeProvenance)
    assert provenance.linf == runtime.some(2**provenance.k)
    assert provenance.l1 == runtime.none()
    assert provenance.l2 == runtime.none()
    out_witness = _lattice_witness_payload(out)
    np.testing.assert_allclose(
        out._value,
        out_witness.astype(np.float64) * (2.0**-provenance.k),
    )
    assert not out_witness.flags.writeable


def test_privjail_float64_clip_falls_back_without_lattice_metadata() -> None:
    value = np.array([[-0.5, 0.5, 2.0]], dtype=np.float64)
    arr = pj.PrivNDArray(
        value=value,
        pshape=[pj.record(), pj.shapeFixed(3)],
        align=0,
        bound=1,
        domain=pj.ndDomainFloat64(True),
        maxRecords=1,
    )

    out = arr.clip(0.0, 1.0)

    np.testing.assert_array_equal(out._value, np.clip(value, 0.0, 1.0))
    assert out.domain == pj.ndDomainFloat64(True, linf=1.0)
    assert not hasattr(out.storage, "provenance")
    assert not hasattr(out.storage, "raw")
