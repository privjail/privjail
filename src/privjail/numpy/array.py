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
from collections.abc import Sequence
from typing import Any

import egrpc
import numpy as np

import privjail.runtime as privjail  # noqa: F401

from ..accountant import Accountant, assign_accountant, init_accountant, post_rule_inherit_accountant
from ..pandas.aggregate import AggBound, aggScalarNat, flat
from ..runtime import (
    AlignmentMismatchError,
    DomainMismatchError,
    DomainUnboundedError,
    ShapeMismatchError,
    error,
    none,
    ok,
    some,
)
from ..runtime import eval_context as _pj_eval_context
from ..scalar import PrivDimInt, PrivInt
from ..shape import PrivDim, record, shapeFixed
from .aggregate import PrivAggNDArray
from .domain import (
    ndDomainFloat64,
    ndDomainInt64,
    ndDomainUInt64,
    ndFloat64LatticeProvenance as NDArrayFloat64LatticeProvenance,
)
from .storage import privNDArrayStorageLatticeFloat64, privNDArrayStoragePlain

NDArrayDomain = ndDomainInt64 | ndDomainFloat64 | ndDomainUInt64
_INT64_MAX_ABS = 9223372036854775807
_EXACT_BINARY64_INT_BOUND = 9007199254740992
_DESCALE_SCALE_MAX = 52
_QUANTIZE_CAST_LIMIT = 4611686018427387904.0


class _PlainNDArrayStorage(privNDArrayStoragePlain):
    pass



# auto-generated from `PrivJail.gatherPublicFloat64NDArrayRule` (template `@privjail: def_function`)
@egrpc.function
def _gather_public_float(x1: np.ndarray, x2: PrivNDArray) -> PrivNDArray:
    def __rule():
        raw_table = x1
        labels = x2
        if (np.asarray(raw_table).size == math.prod(np.asarray(raw_table).shape)):
            match (raw_table.shape, labels._pshape):
                case ([_K_rt, D], [record()]):
                    match labels._domain:
                        case ndDomainUInt64(some(Bmax)):
                            if ((Bmax + 1) <= _K_rt):
                                return PrivNDArray(storage=raw_table[labels._storage.value], pshape=[record(), shapeFixed(D)], align=labels._align, bound=labels._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=labels._maxRecords)
                            else:
                                raise DomainMismatchError()
                        case x:
                            raise DomainMismatchError()
                case (x, x_2):
                    raise DomainMismatchError()
        else:
            raise DomainMismatchError()
    return post_rule_inherit_accountant(__rule(), inputs=(x1, x2), rule="PrivJail.gatherPublicFloat64NDArrayRule", kind="function")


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


def _clip_int_bound(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("NDArray int64 row clipping bound must be an int")
    if value < 0:
        raise ValueError("NDArray row clipping bound must be nonnegative")
    return value


def _clip_float_bound(value: object) -> float:
    if isinstance(value, bool):
        raise TypeError("NDArray float64 row clipping bound must be numeric")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise TypeError("NDArray float64 row clipping bound must be numeric") from exc
    if out < 0 or not np.isfinite(out):
        raise ValueError("NDArray row clipping bound must be nonnegative and finite")
    return out


def _float_scalar_const(value: object) -> float:
    if isinstance(value, bool):
        raise TypeError("NDArray float64 scalar constant must be numeric")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise TypeError("NDArray float64 scalar constant must be numeric") from exc
    if not np.isfinite(out):
        raise ValueError("NDArray float64 scalar constant must be finite")
    return out


def _float64_public_matrix(value: object) -> np.ndarray[Any, Any]:
    out = np.asarray(value)
    if out.dtype != np.dtype("float64"):
        raise TypeError("public matrix operand must have dtype float64")
    if out.ndim != 2:
        raise ValueError("public matrix operand must be rank 2")
    return out


def _is_rank3_broadcast_mul_shape(left: Sequence[PrivDim], right: Sequence[PrivDim]) -> bool:
    return (
        len(left) == 3
        and len(right) == 3
        and isinstance(left[0], record)
        and isinstance(right[0], record)
        and isinstance(left[1], shapeFixed)
        and isinstance(left[2], shapeFixed)
        and isinstance(right[1], shapeFixed)
        and isinstance(right[2], shapeFixed)
        and left[2].n == 1
        and right[1].n == 1
    )


def _is_row_keepdims_broadcast_shape(left: Sequence[PrivDim], right: Sequence[PrivDim]) -> bool:
    return (
        len(left) == 2
        and len(right) == 2
        and isinstance(left[0], record)
        and isinstance(right[0], record)
        and isinstance(left[1], shapeFixed)
        and isinstance(right[1], shapeFixed)
        and right[1].n == 1
    )


def _option_payload_int(value: object) -> int | None:
    if isinstance(value, some):
        return int(value.payload)
    return None


def _option_payload_float(value: object) -> float | None:
    if isinstance(value, some):
        return float(value.payload)
    return None


def _float_ceil_mag_nat(value: float) -> int:
    out = max(int(np.ceil(abs(value))), 0)
    return 1 if out == 0 else out


def _budget_k(cap: int, base: int, width: int) -> int:
    bits = int(base).bit_length()
    return 0 if cap <= bits else (cap - bits) // width


def _quantize_auto_k(B: float, n: int, D: int, l1: object, l2: object) -> int:
    cell = _float_ceil_mag_nat(B)
    k = _budget_k(52, int(n) * cell, 1)
    l1_bound = _option_payload_float(l1)
    if l1_bound is not None:
        k = min(
            k,
            _budget_k(62, int(D) * cell, 1),
            _budget_k(62, cell * _float_ceil_mag_nat(l1_bound), 2),
        )
    l2_bound = _option_payload_float(l2)
    if l2_bound is not None:
        k = min(
            k,
            _budget_k(62, int(D) * cell * cell, 2),
            _budget_k(62, cell * _float_ceil_mag_nat(l2_bound), 2),
        )
    return int(k)


def _quantize_bound(k: int, value: float) -> int:
    return int(value * float(2**int(k)))


def _ceil_scaled_mag_nat(k: int, value: float) -> int:
    return max(int(np.ceil(abs(value) * float(2**int(k)))), 0)


def _nat_ceil_sqrt(value: int) -> int:
    root = math.isqrt(max(int(value), 0))
    return root if root * root == value else root + 1


def _quantize_l1_clip_radius(k: int, D: int, C: float) -> int:
    return _ceil_scaled_mag_nat(k, C) + int(D)


def _quantize_l2_clip_radius(k: int, D: int, C: float) -> int:
    return _ceil_scaled_mag_nat(k, C) + _nat_ceil_sqrt(int(D))


def _quantize_range_guard_ok(lo: float, hi: float, k: int) -> bool:
    scaled_lo = lo * float(2**int(k))
    scaled_hi = hi * float(2**int(k))
    return (
        lo <= hi
        and np.isfinite(lo)
        and np.isfinite(hi)
        and _quantize_bound(k, lo) <= _quantize_bound(k, hi)
        and np.isfinite(scaled_lo)
        and np.isfinite(scaled_hi)
        and -_QUANTIZE_CAST_LIMIT <= scaled_lo
        and scaled_hi <= _QUANTIZE_CAST_LIMIT
    )


def _int64_nat_guard_ok(value: int) -> bool:
    return int(value) <= _INT64_MAX_ABS


def _exact_binary64_nat_guard_ok(value: int) -> bool:
    return int(value) <= _EXACT_BINARY64_INT_BOUND


def _float_quantize_params(v: "PrivNDArray") -> tuple[float, int, int, object, object] | None:
    pshape = list(v.pshape)
    domain = v.domain
    max_records = _option_payload_int(v.maxRecords)
    if (
        len(pshape) == 2
        and isinstance(pshape[0], record)
        and isinstance(pshape[1], shapeFixed)
        and isinstance(domain, ndDomainFloat64)
        and domain.finite
        and isinstance(domain.linf, some)
        and max_records is not None
    ):
        return (float(domain.linf.payload), int(max_records), int(pshape[1].n), domain.l1, domain.l2)
    return None


def _l1_clip_lattice_quantize_k(v: "PrivNDArray", C: float) -> int:
    params = _float_quantize_params(v)
    if params is None:
        raise DomainUnboundedError()
    B, n, D, l1, l2 = params
    k0 = min(_quantize_auto_k(B, n, D, l1, l2), _DESCALE_SCALE_MAX)
    for k in range(k0, -1, -1):
        cell_bound = max(abs(_quantize_bound(k, -B)), abs(_quantize_bound(k, B)))
        radius = _quantize_l1_clip_radius(k, D, C)
        if (
            _quantize_range_guard_ok(-B, B, k)
            and _int64_nat_guard_ok(radius)
            and _int64_nat_guard_ok(D * cell_bound)
            and _int64_nat_guard_ok(cell_bound * radius)
        ):
            return k
    raise DomainUnboundedError()


def _l2_clip_lattice_quantize_k(v: "PrivNDArray", C: float) -> int:
    params = _float_quantize_params(v)
    if params is None:
        raise DomainUnboundedError()
    B, n, D, l1, l2 = params
    k0 = min(_quantize_auto_k(B, n, D, l1, l2), _DESCALE_SCALE_MAX)
    for k in range(k0, -1, -1):
        cell_bound = max(abs(_quantize_bound(k, -B)), abs(_quantize_bound(k, B)))
        radius = _quantize_l2_clip_radius(k, D, C)
        if (
            _quantize_range_guard_ok(-B, B, k)
            and _int64_nat_guard_ok(radius)
            and _int64_nat_guard_ok(D * cell_bound * cell_bound)
            and _int64_nat_guard_ok(cell_bound * radius)
        ):
            return k
    raise DomainUnboundedError()


def _clip_lattice_quantize_k_option(v: "PrivNDArray", lo: float, hi: float) -> int | None:
    params = _float_quantize_params(v)
    if params is None:
        return None
    B, n, D, l1, l2 = params
    k0 = min(_quantize_auto_k(B, n, D, l1, l2), _DESCALE_SCALE_MAX)
    for k in range(k0, -1, -1):
        qlo = _quantize_bound(k, lo)
        qhi = _quantize_bound(k, hi)
        if (
            _quantize_range_guard_ok(-B, B, k)
            and _quantize_range_guard_ok(lo, hi, k)
            and _exact_binary64_nat_guard_ok(max(abs(qlo), abs(qhi)))
        ):
            return k
    return None


def _matmul_lattice_quantize_k_from_metadata(
    Bx: float,
    nx: int,
    Dx: int,
    l1x: object,
    l2x: object,
    By: float,
    ny: int,
    Dy: int,
    l1y: object,
    l2y: object,
    Cx: float,
    Cy: float,
    ord: int = 2,
) -> int:
    kx = _quantize_auto_k(Bx, nx, Dx, l1x, l2x)
    ky = _quantize_auto_k(By, ny, Dy, l1y, l2y)
    k0 = min(kx, ky, 26)
    if ord == 2:
        radius_fn = _quantize_l2_clip_radius
    elif ord == 1:
        radius_fn = _quantize_l1_clip_radius
    else:
        raise ValueError("private matmul supports ord=1 or ord=2 only")
    for k in range(k0, -1, -1):
        cell = radius_fn(k, Dx, Cx) * radius_fn(k, Dy, Cy)
        if min(nx, ny) * cell <= _EXACT_BINARY64_INT_BOUND:
            return k
    raise DomainUnboundedError()


def _common_matmul_norm_bounds(
    left: NDArrayDomain, right: NDArrayDomain
) -> tuple[int, float | int, float | int] | None:
    if isinstance(left, ndDomainInt64) and isinstance(right, ndDomainInt64):
        if isinstance(left.l2, some) and isinstance(right.l2, some):
            return (2, int(left.l2.payload), int(right.l2.payload))
        if isinstance(left.l1, some) and isinstance(right.l1, some):
            return (1, int(left.l1.payload), int(right.l1.payload))
        return None
    if isinstance(left, ndDomainFloat64) and isinstance(right, ndDomainFloat64):
        if isinstance(left.l2, some) and isinstance(right.l2, some):
            return (2, float(left.l2.payload), float(right.l2.payload))
        if isinstance(left.l1, some) and isinstance(right.l1, some):
            return (1, float(left.l1.payload), float(right.l1.payload))
    return None


def _matmul_int64_lattice_agg_params_ok(
    left_pshape: Sequence[PrivDim],
    left_align: int,
    left_domain: NDArrayDomain,
    left_max_records: none | some[int],
    right_pshape: Sequence[PrivDim],
    right_align: int,
    right_domain: NDArrayDomain,
    right_max_records: none | some[int],
) -> bool:
    if left_align != right_align:
        return False
    if not (
        len(left_pshape) == 2
        and isinstance(left_pshape[0], shapeFixed)
        and isinstance(left_pshape[1], record)
        and len(right_pshape) == 2
        and isinstance(right_pshape[0], record)
        and isinstance(right_pshape[1], shapeFixed)
    ):
        return False
    nl = _option_payload_int(left_max_records)
    nr = _option_payload_int(right_max_records)
    if nl is None or nr is None:
        return False
    common = _common_matmul_norm_bounds(left_domain, right_domain)
    if common is None:
        return False
    _, Cx, Cy = common
    cell = int(Cx) * int(Cy)
    total = min(nl, nr) * cell
    return total <= _INT64_MAX_ABS and total <= _EXACT_BINARY64_INT_BOUND


def _record_head_width(pshape: Sequence[PrivDim]) -> int:
    match list(pshape):
        case [record(), shapeFixed(D)]:
            return int(D)
        case _:
            raise ShapeMismatchError("expected [record(), shapeFixed(D)]")


def _reshape_args(shape: tuple[object, ...]) -> tuple[PrivDimInt, list[int]]:
    if len(shape) == 1 and isinstance(shape[0], Sequence) and not isinstance(shape[0], (str, bytes)):
        shape = tuple(shape[0])
    if not shape:
        raise TypeError("PrivNDArray.reshape requires a shape")
    dim = shape[0]
    if not isinstance(dim, PrivDimInt):
        raise TypeError("PrivNDArray.reshape currently requires arr.shape[0] as the first dimension")
    suffix: list[int] = []
    for axis in shape[1:]:
        if isinstance(axis, bool) or not isinstance(axis, int):
            raise TypeError("PrivNDArray.reshape suffix dimensions must be public ints")
        suffix.append(axis)
    return dim, suffix


@egrpc.remoteclass
class PrivNDArray:
    # Verified methods generated from Lean are inserted here by
    # privjail-lean/extract_privjail_python.lean.

    # auto-generated from `PrivJail.ndArrayPShapeRule` (template `@privjail: def_property`)
    @egrpc.property
    def pshape(self) -> list[PrivDim]:
        return self._pshape

    # auto-generated from `PrivJail.ndArrayAlignRule` (template `@privjail: def_property`)
    @egrpc.property
    def align(self) -> int:
        return self._align

    # auto-generated from `PrivJail.ndArrayBoundRule` (template `@privjail: def_property`)
    @egrpc.property
    def bound(self) -> int:
        return self._bound

    # auto-generated from `PrivJail.ndArrayDomainRule` (template `@privjail: def_property`)
    @egrpc.property
    def domain(self) -> NDArrayDomain:
        return self._domain

    # auto-generated from `PrivJail.ndArrayMaxRecordsRule` (template `@privjail: def_property`)
    @egrpc.property
    def maxRecords(self) -> some[int] | none:
        return self._maxRecords

    # auto-generated from `PrivJail.ndArrayPublicShapeRule` (template `@privjail: def_method`)
    @egrpc.method
    def _public_shape(self) -> list[some[int] | none]:
        return [_privDimToOptionInt(_x) for _x in self._pshape]

    # auto-generated from `PrivJail.identityNDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def copy(self) -> PrivNDArray:
        def __rule():
            return self
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.identityNDArrayRule", kind="method")

    # auto-generated from `PrivJail.ndArrayBoundRule` (template `@privjail: def_method`)
    @egrpc.method
    def verified_bound(self) -> int:
        return self._bound

    # auto-generated from `PrivJail.identityNDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def verified_identity(self) -> PrivNDArray:
        def __rule():
            return self
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.identityNDArrayRule", kind="method")

    # auto-generated from `PrivJail.ndArrayRecordAxisSizeRule` (template `@privjail: def_method`)
    @egrpc.method
    def _record_axis_size(self) -> PrivDimInt:
        def __rule():
            v = self
            match _recordAxisIdxFlat(v._pshape):
                case some(idx):
                    n = (v._storage.value.shape[idx] if idx < len(v._storage.value.shape) else 0)
                    return PrivDimInt(base=PrivInt(value=n, bound=v._bound), align=v._align, scale=1)
                case none():
                    raise ShapeMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.ndArrayRecordAxisSizeRule", kind="method")

    # auto-generated from `PrivJail.reshapeNDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _reshape_verified(self, x1: PrivDimInt, x2: list[int]) -> PrivNDArray:
        def __rule():
            v = self
            d = x1
            dims = x2
            if (d._align == v._align):
                if (d._scale == 1):
                    match v._pshape:
                        case [record(), *tail]:
                            per_record_size = math.prod(np.asarray(v._storage.value).shape[1:])
                            neg_one_dims = [x for x in dims if (x == (-1))]
                            neg_one_count = len(neg_one_dims)
                            positive_dims = [x for x in dims if (x != (-1))]
                            negative_dims = [x for x in positive_dims if (x < 0)]
                            _t3 = (none() if (neg_one_count > 1) else (none() if (len(negative_dims) != 0) else ((positive_product := math.prod([max(int(_x), 0) for _x in positive_dims])), ((some([max(int(_x), 0) for _x in dims]) if (positive_product == per_record_size) else none()) if (neg_one_count == 0) else (none() if (positive_product == 0) else ((inferred := (0 if (positive_product == 0) else (per_record_size // positive_product))), (none() if ((inferred * positive_product) != per_record_size) else some([(inferred if (x == (-1)) else max(int(x), 0)) for x in dims])))[-1])))[-1]))
                            match _t3:
                                case none():
                                    raise ValueError()
                                case some(suffix):
                                    new_record_axis = (v._storage.value.shape[0] if 0 < len(v._storage.value.shape) else 0)
                                    if (math.prod(suffix) == per_record_size):
                                        return PrivNDArray(storage=v._storage.reshape(([new_record_axis] + suffix)), pshape=([record()] + [shapeFixed(_x) for _x in suffix]), align=v._align, bound=v._bound, domain=v._domain, maxRecords=v._maxRecords)
                                    else:
                                        raise ShapeMismatchError()
                        case x:
                            raise DomainMismatchError()
                else:
                    raise DomainMismatchError()
            else:
                raise AlignmentMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1, x2), rule="PrivJail.reshapeNDArrayRule", kind="method")

    # auto-generated from `PrivJail.transposeNDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def transpose(self) -> PrivNDArray:
        def __rule():
            match self._pshape:
                case [dim1, dim2]:
                    if (2 <= len(np.asarray(self._storage.value).shape)):
                        return PrivNDArray(storage=self._storage.swapAxes01(), pshape=[dim2, dim1], align=self._align, bound=self._bound, domain=self._domain, maxRecords=self._maxRecords)
                    else:
                        raise ShapeMismatchError()
                case x:
                    raise NotImplementedError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.transposeNDArrayRule", kind="method")

    # auto-generated from `PrivJail.clipL1RowsInt64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _l1_clip_int64(self, x1: int) -> PrivNDArray:
        def __rule():
            C_int = x1
            if (0 <= C_int):
                if (max(int(C_int), 0) <= abs(9223372036854775807)):
                    match _normClipNativeParams_q(self):
                        case none():
                            raise DomainUnboundedError()
                        case some(p):
                            if (((p[1] * p[0]) <= abs(9223372036854775807)) and ((p[0] * max(int(C_int), 0)) <= abs(9223372036854775807))):
                                return PrivNDArray(storage=((norms := ((rows := ((lambda _m2: (((lambda n, inner: np.asarray(self._storage.value).reshape([n, math.prod(inner)])))(_m2[0], _m2[1:]) if (len(_m2) >= 1) else ((lambda : self._storage.value))())))(self._storage.value.shape)), ((absRows := np.absolute(rows)), np.asarray(absRows).sum(axis=1, dtype='int64'))[-1])[-1]), ((rowWidth := math.prod((self._storage.value.shape[1:] if (len(self._storage.value.shape) > 0) else []))), ((internalC := max((max(int(C_int), 0) - rowWidth), 0)), ((numerator := (internalC * self._storage.value)), ((activeRows := (np.asarray(norms) > max(int(C_int), 0))), ((active := np.asarray(activeRows).reshape(([(numerator.shape[0] if (len(numerator.shape) > 0) else 0)] + [1 for x in (numerator.shape[1:] if (len(numerator.shape) > 0) else [])]))), ((denom := np.asarray(norms).reshape(([(numerator.shape[0] if (len(numerator.shape) > 0) else 0)] + [1 for x in (numerator.shape[1:] if (len(numerator.shape) > 0) else [])]))), np.floor_divide(np.asarray(numerator), np.asarray(denom), out=np.array(np.asarray(self._storage.value), copy=True), where=np.asarray(active)))[-1])[-1])[-1])[-1])[-1])[-1])[-1], pshape=self._pshape, align=self._align, bound=self._bound, domain=ndDomainInt64(some(max(int(C_int), 0)), some(max(int(C_int), 0)), none()), maxRecords=self._maxRecords)
                            else:
                                raise ValueError()
                else:
                    raise ValueError()
            else:
                raise ValueError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.clipL1RowsInt64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.clipL2RowsInt64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _l2_clip_int64(self, x1: int) -> PrivNDArray:
        def __rule():
            C_int = x1
            if (0 <= C_int):
                if (max(int(C_int), 0) <= abs(9223372036854775807)):
                    match _normClipNativeParams_q(self):
                        case none():
                            raise DomainUnboundedError()
                        case some(p):
                            if ((((p[1] * p[0]) * p[0]) <= abs(9223372036854775807)) and (((p[0] * max(int(C_int), 0)) <= abs(9223372036854775807)) and ((max(int(C_int), 0) * max(int(C_int), 0)) <= abs(9223372036854775807)))):
                                return PrivNDArray(storage=((sqSums := ((rows := ((lambda _m2: (((lambda n, inner: np.asarray(self._storage.value).reshape([n, math.prod(inner)])))(_m2[0], _m2[1:]) if (len(_m2) >= 1) else ((lambda : self._storage.value))())))(self._storage.value.shape)), np.vecdot(np.asarray(rows), np.asarray(rows), axis=1, dtype='int64'))[-1]), ((roots := _rowFloorSqrtIntExec(sqSums)), ((rootsSq := (np.asarray(roots) * np.asarray(roots))), ((needs := (np.asarray(rootsSq) < np.asarray(sqSums))), ((bumps := np.asarray(needs).astype('int64')), ((divisors := (np.asarray(roots) + np.asarray(bumps))), ((rowWidth := math.prod((self._storage.value.shape[1:] if (len(self._storage.value.shape) > 0) else []))), ((slack := ((r := math.isqrt(rowWidth)), (r if ((r * r) == rowWidth) else (r + 1)))[-1]), ((internalC := max((max(int(C_int), 0) - slack), 0)), ((numerator := (internalC * self._storage.value)), ((activeRows := (np.asarray(sqSums) > (max(int(C_int), 0) * max(int(C_int), 0)))), ((active := np.asarray(activeRows).reshape(([(numerator.shape[0] if (len(numerator.shape) > 0) else 0)] + [1 for x in (numerator.shape[1:] if (len(numerator.shape) > 0) else [])]))), ((denom := np.asarray(divisors).reshape(([(numerator.shape[0] if (len(numerator.shape) > 0) else 0)] + [1 for x in (numerator.shape[1:] if (len(numerator.shape) > 0) else [])]))), np.floor_divide(np.asarray(numerator), np.asarray(denom), out=np.array(np.asarray(self._storage.value), copy=True), where=np.asarray(active)))[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1], pshape=self._pshape, align=self._align, bound=self._bound, domain=ndDomainInt64(some(max(int(C_int), 0)), none(), some(max(int(C_int), 0))), maxRecords=self._maxRecords)
                            else:
                                raise ValueError()
                else:
                    raise ValueError()
            else:
                raise ValueError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.clipL2RowsInt64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.normalizeL2RowsInt64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _l2_normalize_int64(self, x1: int) -> PrivNDArray:
        def __rule():
            C_int = x1
            if (0 <= C_int):
                if (max(int(C_int), 0) <= abs(9223372036854775807)):
                    match _normClipNativeParams_q(self):
                        case none():
                            raise DomainUnboundedError()
                        case some(p):
                            if ((((p[1] * p[0]) * p[0]) <= abs(9223372036854775807)) and (((p[0] * max(int(C_int), 0)) <= abs(9223372036854775807)) and (((max(int(C_int), 0) * max(int(C_int), 0)) <= abs(9223372036854775807)) and (((p[1] * max(int(C_int), 0)) * max(int(C_int), 0)) <= abs(9223372036854775807))))):
                                return PrivNDArray(storage=((preclip := ((sqSums := ((rows := ((lambda _m2: (((lambda n, inner: np.asarray(self._storage.value).reshape([n, math.prod(inner)])))(_m2[0], _m2[1:]) if (len(_m2) >= 1) else ((lambda : self._storage.value))())))(self._storage.value.shape)), np.vecdot(np.asarray(rows), np.asarray(rows), axis=1, dtype='int64'))[-1]), ((roots := _rowFloorSqrtIntExec(sqSums)), ((rootsSq := (np.asarray(roots) * np.asarray(roots))), ((needs := (np.asarray(rootsSq) < np.asarray(sqSums))), ((bumps := np.asarray(needs).astype('int64')), ((divisors := (np.asarray(roots) + np.asarray(bumps))), ((numerator := (max(int(C_int), 0) * np.absolute(self._storage.value))), ((quot := ((safeRows := np.maximum(np.asarray(divisors), 1)), ((denom := np.asarray(safeRows).reshape(([(numerator.shape[0] if (len(numerator.shape) > 0) else 0)] + [1 for x in (numerator.shape[1:] if (len(numerator.shape) > 0) else [])]))), np.floor_divide(np.asarray(numerator), np.asarray(denom)))[-1])[-1]), (np.sign(self._storage.value) * quot))[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1]), ((sqSums := ((rows := ((lambda _m2: (((lambda n, inner: np.asarray(preclip).reshape([n, math.prod(inner)])))(_m2[0], _m2[1:]) if (len(_m2) >= 1) else ((lambda : preclip))())))(preclip.shape)), np.vecdot(np.asarray(rows), np.asarray(rows), axis=1, dtype='int64'))[-1]), ((roots := _rowFloorSqrtIntExec(sqSums)), ((rootsSq := (np.asarray(roots) * np.asarray(roots))), ((needs := (np.asarray(rootsSq) < np.asarray(sqSums))), ((bumps := np.asarray(needs).astype('int64')), ((divisors := (np.asarray(roots) + np.asarray(bumps))), ((rowWidth := math.prod((preclip.shape[1:] if (len(preclip.shape) > 0) else []))), ((slack := ((r := math.isqrt(rowWidth)), (r if ((r * r) == rowWidth) else (r + 1)))[-1]), ((internalC := max((max(int(C_int), 0) - slack), 0)), ((numerator := (internalC * preclip)), ((activeRows := (np.asarray(sqSums) > (max(int(C_int), 0) * max(int(C_int), 0)))), ((active := np.asarray(activeRows).reshape(([(numerator.shape[0] if (len(numerator.shape) > 0) else 0)] + [1 for x in (numerator.shape[1:] if (len(numerator.shape) > 0) else [])]))), ((denom := np.asarray(divisors).reshape(([(numerator.shape[0] if (len(numerator.shape) > 0) else 0)] + [1 for x in (numerator.shape[1:] if (len(numerator.shape) > 0) else [])]))), np.floor_divide(np.asarray(numerator), np.asarray(denom), out=np.array(np.asarray(preclip), copy=True), where=np.asarray(active)))[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1], pshape=self._pshape, align=self._align, bound=self._bound, domain=ndDomainInt64(some(max(int(C_int), 0)), none(), some(max(int(C_int), 0))), maxRecords=self._maxRecords)
                            else:
                                raise ValueError()
                else:
                    raise ValueError()
            else:
                raise ValueError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.normalizeL2RowsInt64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.clipFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _clip_float_nd(self, x1: float, x2: float) -> PrivNDArray:
        def __rule():
            v = self
            lo = x1
            hi = x2
            match v._domain:
                case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                    if ((lo <= hi) and (math.isfinite(lo) and math.isfinite(hi))):
                        return PrivNDArray(storage=v._storage.value.clip(lo, hi), pshape=v._pshape, align=v._align, bound=v._bound, domain=_clipFloatOutDomain(v._domain, (abs(hi) if (abs(lo) <= abs(hi)) else abs(lo))), maxRecords=v._maxRecords)
                    else:
                        raise ValueError()
                case ndDomainInt64(linf_q, l1_q, l2_q):
                    raise DomainMismatchError()
                case ndDomainUInt64(linf_q):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1, x2), rule="PrivJail.clipFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.clipFloat64LatticeNDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _clip_float_lattice_nd(self, x1: float, x2: float) -> PrivNDArray:
        def __rule():
            if ((x1 <= x2) and (math.isfinite(x1) and math.isfinite(x2))):
                match _clipLatticeQuantizeKOption(self, x1, x2):
                    case some(k):
                        _lb3 = k
                    case none():
                        raise DomainUnboundedError()
            else:
                raise ValueError()
            _lb4 = int((x1 * float((2 ** _lb3))))
            _lb5 = int((x2 * float((2 ** _lb3))))
            _lb6 = _lb3
            match _quantizeNDArrayParams_q(self):
                case none():
                    raise DomainUnboundedError()
                case some(p):
                    if (((((-p[0]) <= p[0]) and (math.isfinite((-p[0])) and (math.isfinite(p[0]) and (((-p[0]) <= (-p[0])) and (((-p[0]) <= p[0]) and (((-p[0]) <= p[0]) and (p[0] <= p[0]))))))) and (int(((-p[0]) * float((2 ** _lb3)))) <= int((p[0] * float((2 ** _lb3)))))) and (math.isfinite(((-p[0]) * float((2 ** _lb3)))) and (math.isfinite((p[0] * float((2 ** _lb3)))) and (((-46116860184273879040e-1) <= ((-p[0]) * float((2 ** _lb3)))) and ((p[0] * float((2 ** _lb3))) <= 46116860184273879040e-1))))):
                        _lb7 = (_quantizeNDArrayOutput(self, (-p[0]), p[0], _lb3, p[2], p[3], p[4]), _lb3)
                    else:
                        raise ValueError()
            _lb8 = _lb7[0]
            v = _lb8
            lo = _lb4
            hi = _lb5
            match v._domain:
                case ndDomainInt64(linf_q, l1_q, l2_q):
                    if (lo <= hi):
                        _lb9 = PrivNDArray(storage=v._storage.value.clip(lo, hi), pshape=v._pshape, align=v._align, bound=v._bound, domain=ndDomainInt64(some(max(abs(lo), abs(hi))), none(), none()), maxRecords=v._maxRecords)
                    else:
                        raise ValueError()
                case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                    raise DomainMismatchError()
                case ndDomainUInt64(linf_q):
                    raise DomainMismatchError()
            arr = _lb9
            kI = _lb6
            if (0 <= kI):
                k = max(int(kI), 0)
                match arr._domain:
                    case ndDomainInt64(linf, l1, l2):
                        match arr._domain:
                            case ndDomainInt64(some(linfC), l1_q, l2_q):
                                if (linfC <= 9007199254740992):
                                    _t2 = some(linfC)
                                else:
                                    _t2 = none()
                            case x:
                                _t2 = none()
                        match _t2:
                            case some(val):
                                if (k <= 52):
                                    return PrivNDArray(storage=privNDArrayStorageLatticeFloat64(arr._storage.value, NDArrayFloat64LatticeProvenance(k=k, linf=linf, l1=l1, l2=l2)), pshape=arr._pshape, align=arr._align, bound=arr._bound, domain=_descaleNDArrayFloat64Domain(k, linf, l1, l2), maxRecords=arr._maxRecords)
                                else:
                                    raise DomainUnboundedError("ndarray descale: scale k > 52 exceeds binary64 exact-scaling budget")
                            case none():
                                raise DomainUnboundedError("ndarray descale: domain lacks .int64 Linf bound ≤ 2^53")
                    case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                        raise DomainMismatchError()
                    case ndDomainUInt64(linf_q):
                        raise DomainMismatchError()
            else:
                raise DomainUnboundedError("ndarray descale: scale k must be non-negative")
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1, x2), rule="PrivJail.clipFloat64LatticeNDArrayRule", kind="method")

    # auto-generated from `PrivJail.sumRowsL1NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _sum_rows_l1(self) -> PrivAggNDArray:
        def __rule():
            match _sumRowsAggParams_q(self):
                case some(p):
                    raw = self._storage.value
                    return PrivAggNDArray(value=np.asarray(self._storage.value).sum(axis=0, dtype='int64'), shape=(raw.shape[1:] if (len(raw.shape) > 0) else []), layout=flat(), domain=[ndDomainInt64(some((p[2] * (p[1] + 1))), none(), none())], bound=[AggBound(l0=none(), l1=some(aggScalarNat((self._bound * (p[1] + 1)))), linf=none(), l2=none())])
                case none():
                    raise _sumRowsAggErrorKind(self)
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.sumRowsL1NDArrayRule", kind="method")

    # auto-generated from `PrivJail.sumRowsL2NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _sum_rows_l2(self) -> PrivAggNDArray:
        def __rule():
            match _sumRowsAggL2Params_q(self):
                case some(p):
                    raw = self._storage.value
                    return PrivAggNDArray(value=np.asarray(self._storage.value).sum(axis=0, dtype='int64'), shape=(raw.shape[1:] if (len(raw.shape) > 0) else []), layout=flat(), domain=[ndDomainInt64(some((p[2] * (p[1] + 1))), none(), none())], bound=[AggBound(l0=none(), l1=none(), linf=none(), l2=some(aggScalarNat((self._bound * (p[1] + 1)))))])
                case none():
                    raise _sumRowsAggL2ErrorKind(self)
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.sumRowsL2NDArrayRule", kind="method")

    # auto-generated from `PrivJail.latticeProvenanceFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _lattice_float64_provenance(self) -> tuple[__import__("builtins").bool, NDArrayFloat64LatticeProvenance]:
        match self._storage:
            case privNDArrayStorageLatticeFloat64(a, p):
                return (True, p)
            case privNDArrayStoragePlain(a):
                return (False, NDArrayFloat64LatticeProvenance(k=0, linf=none(), l1=none(), l2=none()))

    # auto-generated from `PrivJail.latticeWitnessFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _lattice_float64_witness(self) -> PrivNDArray:
        def __rule():
            arr = self
            match arr._storage:
                case privNDArrayStorageLatticeFloat64(raw, p):
                    return PrivNDArray(storage=raw, pshape=arr._pshape, align=arr._align, bound=arr._bound, domain=ndDomainInt64(p.linf, p.l1, p.l2), maxRecords=arr._maxRecords)
                case privNDArrayStoragePlain(a):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.latticeWitnessFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.latticeScaleKFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _lattice_float64_scale_k(self) -> int:
        def __rule():
            match self._storage:
                case privNDArrayStorageLatticeFloat64(a, p):
                    return p.k
                case privNDArrayStoragePlain(a):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.latticeScaleKFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.materializeFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _materialize_float64_nd(self) -> PrivNDArray:
        def __rule():
            arr = self
            match arr._domain:
                case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                    return PrivNDArray(storage=arr._storage.value, pshape=arr._pshape, align=arr._align, bound=arr._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=arr._maxRecords)
                case ndDomainInt64(linf_q, l1_q, l2_q):
                    raise DomainMismatchError()
                case ndDomainUInt64(linf_q):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.materializeFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.quantizeFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _quantize_float_nd(self) -> tuple[PrivNDArray, int]:
        def __rule():
            match _quantizeNDArrayParams_q(self):
                case none():
                    raise DomainUnboundedError()
                case some(p):
                    k = _quantizeAutoK(p[0], p[1], p[2], p[3], p[4])
                    if (((((-p[0]) <= p[0]) and (math.isfinite((-p[0])) and (math.isfinite(p[0]) and (((-p[0]) <= (-p[0])) and (((-p[0]) <= p[0]) and (((-p[0]) <= p[0]) and (p[0] <= p[0]))))))) and (int(((-p[0]) * float((2 ** k)))) <= int((p[0] * float((2 ** k)))))) and (math.isfinite(((-p[0]) * float((2 ** k)))) and (math.isfinite((p[0] * float((2 ** k)))) and (((-46116860184273879040e-1) <= ((-p[0]) * float((2 ** k)))) and ((p[0] * float((2 ** k))) <= 46116860184273879040e-1))))):
                        return (_quantizeNDArrayOutput(self, (-p[0]), p[0], k, p[2], p[3], p[4]), k)
                    else:
                        raise ValueError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.quantizeFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.quantizeFloat64WithKNDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _quantize_float_nd_with_k(self, x1: int) -> tuple[PrivNDArray, int]:
        def __rule():
            match _quantizeNDArrayParams_q(self):
                case none():
                    raise DomainUnboundedError()
                case some(p):
                    if (((((-p[0]) <= p[0]) and (math.isfinite((-p[0])) and (math.isfinite(p[0]) and (((-p[0]) <= (-p[0])) and (((-p[0]) <= p[0]) and (((-p[0]) <= p[0]) and (p[0] <= p[0]))))))) and (int(((-p[0]) * float((2 ** x1)))) <= int((p[0] * float((2 ** x1)))))) and (math.isfinite(((-p[0]) * float((2 ** x1)))) and (math.isfinite((p[0] * float((2 ** x1)))) and (((-46116860184273879040e-1) <= ((-p[0]) * float((2 ** x1)))) and ((p[0] * float((2 ** x1))) <= 46116860184273879040e-1))))):
                        return (_quantizeNDArrayOutput(self, (-p[0]), p[0], x1, p[2], p[3], p[4]), x1)
                    else:
                        raise ValueError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.quantizeFloat64WithKNDArrayRule", kind="method")

    # auto-generated from `PrivJail.matMulInt64LatticeNDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _matmul_priv_int64_lattice_agg(self, x1: PrivNDArray) -> PrivAggNDArray:
        def __rule():
            match _matMulInt64LatticeAggParams_q(self, x1):
                case some(p):
                    rawLeft = self._storage.value
                    rawRight = x1._storage.value
                    return PrivAggNDArray(value=(np.asarray(rawLeft).astype('float64') @ np.asarray(rawRight).astype('float64')).astype('int64'), shape=[p[0], p[1]], layout=flat(), domain=[ndDomainInt64(some((p[4] * (p[2] * p[3]))), none(), none())], bound=[(AggBound(l0=none(), l1=none(), linf=none(), l2=some(aggScalarNat((self._bound * (p[2] * p[3]))))) if p[5] else AggBound(l0=none(), l1=some(aggScalarNat((self._bound * (p[2] * p[3])))), linf=none(), l2=none()))])
                case none():
                    raise _matMulInt64LatticeAggErrorKind(self, x1)
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.matMulInt64LatticeNDArrayRule", kind="method")

    # auto-generated from `PrivJail.subFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _sub_float_nd(self, x1: PrivNDArray) -> PrivNDArray:
        def __rule():
            v1 = self
            v2 = x1
            match (v1._domain, v2._domain):
                case (ndDomainFloat64(finite, linf_q, l1_q, l2_q), ndDomainFloat64(finite_2, linf_q_2, l1_q_2, l2_q_2)):
                    if ((v1._pshape == v2._pshape) and (v1._align == v2._align)):
                        return PrivNDArray(storage=(v1._storage.value - v2._storage.value), pshape=v1._pshape, align=v1._align, bound=v1._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=v1._maxRecords)
                    else:
                        raise AlignmentMismatchError()
                case (x, x_2):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.subFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.subByRowsKeepdimsFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _sub_by_rows_keepdims_float_nd(self, x1: PrivNDArray) -> PrivNDArray:
        def __rule():
            match (self._domain, x1._domain):
                case (ndDomainFloat64(finite, linf_q, l1_q, l2_q), ndDomainFloat64(finite_2, linf_q_2, l1_q_2, l2_q_2)):
                    match self._pshape:
                        case [record(), shapeFixed(D)]:
                            if (x1._pshape == [record(), shapeFixed(1)]):
                                _t2 = some(D)
                            else:
                                _t2 = none()
                        case x:
                            _t2 = none()
                    match _t2:
                        case some(D):
                            if (self._align == x1._align):
                                return PrivNDArray(storage=(self._storage.value - x1._storage.value), pshape=[record(), shapeFixed(D)], align=self._align, bound=self._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=self._maxRecords)
                            else:
                                raise AlignmentMismatchError()
                        case none():
                            raise ShapeMismatchError()
                case (x, x_2):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.subByRowsKeepdimsFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.divByRowsKeepdimsFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _div_by_rows_keepdims_float_nd(self, x1: PrivNDArray) -> PrivNDArray:
        def __rule():
            match (self._domain, x1._domain):
                case (ndDomainFloat64(finite, linf_q, l1_q, l2_q), ndDomainFloat64(finite_2, linf_q_2, l1_q_2, l2_q_2)):
                    match self._pshape:
                        case [record(), shapeFixed(D)]:
                            if (x1._pshape == [record(), shapeFixed(1)]):
                                _t2 = some(D)
                            else:
                                _t2 = none()
                        case x:
                            _t2 = none()
                    match _t2:
                        case some(D):
                            if (self._align == x1._align):
                                return PrivNDArray(storage=np.divide(np.asarray(self._storage.value), np.asarray(x1._storage.value), out=np.array(self._storage.value, copy=True), where=(np.asarray(x1._storage.value) != 0)), pshape=[record(), shapeFixed(D)], align=self._align, bound=self._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=self._maxRecords)
                            else:
                                raise AlignmentMismatchError()
                        case none():
                            raise ShapeMismatchError()
                case (x, x_2):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.divByRowsKeepdimsFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.mulFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _mul_float_nd(self, x1: PrivNDArray) -> PrivNDArray:
        def __rule():
            v1 = self
            v2 = x1
            match (v1._domain, v2._domain):
                case (ndDomainFloat64(finite, linf_q, l1_q, l2_q), ndDomainFloat64(finite_2, linf_q_2, l1_q_2, l2_q_2)):
                    if ((v1._pshape == v2._pshape) and (v1._align == v2._align)):
                        return PrivNDArray(storage=_pj_eval_context(np.errstate(over='ignore', invalid='ignore', divide='ignore'), (lambda : (v1._storage.value * v2._storage.value))), pshape=v1._pshape, align=v1._align, bound=v1._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=v1._maxRecords)
                    else:
                        raise AlignmentMismatchError()
                case (x, x_2):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.mulFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.broadcastMulRank3Float64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _broadcast_mul_rank3_nd(self, x1: PrivNDArray) -> PrivNDArray:
        def __rule():
            match (self._domain, x1._domain):
                case (ndDomainFloat64(finite, linf_q, l1_q, l2_q), ndDomainFloat64(finite_2, linf_q_2, l1_q_2, l2_q_2)):
                    match (self._pshape, x1._pshape):
                        case ([record(), shapeFixed(D), shapeFixed(e1)], [record(), shapeFixed(e2), shapeFixed(M)]):
                            if ((e1 == 1) and (e2 == 1)):
                                _t2 = some((D, M))
                            else:
                                _t2 = none()
                        case (x, x_2):
                            _t2 = none()
                    match _t2:
                        case some((D, M)):
                            if (self._align == x1._align):
                                return PrivNDArray(storage=_pj_eval_context(np.errstate(over='ignore', invalid='ignore', divide='ignore'), (lambda : (self._storage.value * x1._storage.value))), pshape=[record(), shapeFixed(D), shapeFixed(M)], align=self._align, bound=self._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=self._maxRecords)
                            else:
                                raise AlignmentMismatchError()
                        case none():
                            raise DomainMismatchError()
                case (x, x_2):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.broadcastMulRank3Float64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.normalizeL2Int64LatticeNDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _normalize_int64_lattice(self) -> PrivNDArray:
        def __rule():
            match _normalizeInt64LatticeScaleKOption(self):
                case some(k):
                    _lb1 = k
                case none():
                    raise DomainUnboundedError()
            _lb2 = (2 ** _lb1)
            _lb3 = _lb1
            C_int = _lb2
            if (0 <= C_int):
                if (max(int(C_int), 0) <= abs(9223372036854775807)):
                    match _normClipNativeParams_q(self):
                        case none():
                            raise DomainUnboundedError()
                        case some(p):
                            if ((((p[1] * p[0]) * p[0]) <= abs(9223372036854775807)) and (((p[0] * max(int(C_int), 0)) <= abs(9223372036854775807)) and (((max(int(C_int), 0) * max(int(C_int), 0)) <= abs(9223372036854775807)) and (((p[1] * max(int(C_int), 0)) * max(int(C_int), 0)) <= abs(9223372036854775807))))):
                                _lb4 = PrivNDArray(storage=((preclip := ((sqSums := ((rows := ((lambda _m2: (((lambda n, inner: np.asarray(self._storage.value).reshape([n, math.prod(inner)])))(_m2[0], _m2[1:]) if (len(_m2) >= 1) else ((lambda : self._storage.value))())))(self._storage.value.shape)), np.vecdot(np.asarray(rows), np.asarray(rows), axis=1, dtype='int64'))[-1]), ((roots := _rowFloorSqrtIntExec(sqSums)), ((rootsSq := (np.asarray(roots) * np.asarray(roots))), ((needs := (np.asarray(rootsSq) < np.asarray(sqSums))), ((bumps := np.asarray(needs).astype('int64')), ((divisors := (np.asarray(roots) + np.asarray(bumps))), ((numerator := (max(int(C_int), 0) * np.absolute(self._storage.value))), ((quot := ((safeRows := np.maximum(np.asarray(divisors), 1)), ((denom := np.asarray(safeRows).reshape(([(numerator.shape[0] if (len(numerator.shape) > 0) else 0)] + [1 for x in (numerator.shape[1:] if (len(numerator.shape) > 0) else [])]))), np.floor_divide(np.asarray(numerator), np.asarray(denom)))[-1])[-1]), (np.sign(self._storage.value) * quot))[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1]), ((sqSums := ((rows := ((lambda _m2: (((lambda n, inner: np.asarray(preclip).reshape([n, math.prod(inner)])))(_m2[0], _m2[1:]) if (len(_m2) >= 1) else ((lambda : preclip))())))(preclip.shape)), np.vecdot(np.asarray(rows), np.asarray(rows), axis=1, dtype='int64'))[-1]), ((roots := _rowFloorSqrtIntExec(sqSums)), ((rootsSq := (np.asarray(roots) * np.asarray(roots))), ((needs := (np.asarray(rootsSq) < np.asarray(sqSums))), ((bumps := np.asarray(needs).astype('int64')), ((divisors := (np.asarray(roots) + np.asarray(bumps))), ((rowWidth := math.prod((preclip.shape[1:] if (len(preclip.shape) > 0) else []))), ((slack := ((r := math.isqrt(rowWidth)), (r if ((r * r) == rowWidth) else (r + 1)))[-1]), ((internalC := max((max(int(C_int), 0) - slack), 0)), ((numerator := (internalC * preclip)), ((activeRows := (np.asarray(sqSums) > (max(int(C_int), 0) * max(int(C_int), 0)))), ((active := np.asarray(activeRows).reshape(([(numerator.shape[0] if (len(numerator.shape) > 0) else 0)] + [1 for x in (numerator.shape[1:] if (len(numerator.shape) > 0) else [])]))), ((denom := np.asarray(divisors).reshape(([(numerator.shape[0] if (len(numerator.shape) > 0) else 0)] + [1 for x in (numerator.shape[1:] if (len(numerator.shape) > 0) else [])]))), np.floor_divide(np.asarray(numerator), np.asarray(denom), out=np.array(np.asarray(preclip), copy=True), where=np.asarray(active)))[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1], pshape=self._pshape, align=self._align, bound=self._bound, domain=ndDomainInt64(some(max(int(C_int), 0)), none(), some(max(int(C_int), 0))), maxRecords=self._maxRecords)
                            else:
                                raise ValueError()
                else:
                    raise ValueError()
            else:
                raise ValueError()
            arr = _lb4
            kI = _lb3
            if (0 <= kI):
                k = max(int(kI), 0)
                match arr._domain:
                    case ndDomainInt64(linf, l1, l2):
                        match arr._domain:
                            case ndDomainInt64(some(linfC), l1_q, l2_q):
                                if (linfC <= 9007199254740992):
                                    _t2 = some(linfC)
                                else:
                                    _t2 = none()
                            case x:
                                _t2 = none()
                        match _t2:
                            case some(val):
                                if (k <= 52):
                                    return PrivNDArray(storage=privNDArrayStorageLatticeFloat64(arr._storage.value, NDArrayFloat64LatticeProvenance(k=k, linf=linf, l1=l1, l2=l2)), pshape=arr._pshape, align=arr._align, bound=arr._bound, domain=_descaleNDArrayFloat64Domain(k, linf, l1, l2), maxRecords=arr._maxRecords)
                                else:
                                    raise DomainUnboundedError("ndarray descale: scale k > 52 exceeds binary64 exact-scaling budget")
                            case none():
                                raise DomainUnboundedError("ndarray descale: domain lacks .int64 Linf bound ≤ 2^53")
                    case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                        raise DomainMismatchError()
                    case ndDomainUInt64(linf_q):
                        raise DomainMismatchError()
            else:
                raise DomainUnboundedError("ndarray descale: scale k must be non-negative")
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.normalizeL2Int64LatticeNDArrayRule", kind="method")

    # auto-generated from `PrivJail.normalizeL2Float64LatticeNDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _normalize_float64_lattice(self) -> PrivNDArray:
        def __rule():
            match _normalizeLatticeQuantizeKOption(self):
                case some(k):
                    _lb1 = k
                case none():
                    raise DomainUnboundedError()
            _lb2 = (2 ** _lb1)
            _lb3 = _lb1
            match _quantizeNDArrayParams_q(self):
                case none():
                    raise DomainUnboundedError()
                case some(p):
                    if (((((-p[0]) <= p[0]) and (math.isfinite((-p[0])) and (math.isfinite(p[0]) and (((-p[0]) <= (-p[0])) and (((-p[0]) <= p[0]) and (((-p[0]) <= p[0]) and (p[0] <= p[0]))))))) and (int(((-p[0]) * float((2 ** _lb1)))) <= int((p[0] * float((2 ** _lb1)))))) and (math.isfinite(((-p[0]) * float((2 ** _lb1)))) and (math.isfinite((p[0] * float((2 ** _lb1)))) and (((-46116860184273879040e-1) <= ((-p[0]) * float((2 ** _lb1)))) and ((p[0] * float((2 ** _lb1))) <= 46116860184273879040e-1))))):
                        _lb4 = (_quantizeNDArrayOutput(self, (-p[0]), p[0], _lb1, p[2], p[3], p[4]), _lb1)
                    else:
                        raise ValueError()
            _lb5 = _lb4[0]
            C_int = _lb2
            if (0 <= C_int):
                if (max(int(C_int), 0) <= abs(9223372036854775807)):
                    match _normClipNativeParams_q(_lb5):
                        case none():
                            raise DomainUnboundedError()
                        case some(p):
                            if ((((p[1] * p[0]) * p[0]) <= abs(9223372036854775807)) and (((p[0] * max(int(C_int), 0)) <= abs(9223372036854775807)) and (((max(int(C_int), 0) * max(int(C_int), 0)) <= abs(9223372036854775807)) and (((p[1] * max(int(C_int), 0)) * max(int(C_int), 0)) <= abs(9223372036854775807))))):
                                _lb6 = PrivNDArray(storage=((preclip := ((sqSums := ((rows := ((lambda _m2: (((lambda n, inner: np.asarray(_lb5._storage.value).reshape([n, math.prod(inner)])))(_m2[0], _m2[1:]) if (len(_m2) >= 1) else ((lambda : _lb5._storage.value))())))(_lb5._storage.value.shape)), np.vecdot(np.asarray(rows), np.asarray(rows), axis=1, dtype='int64'))[-1]), ((roots := _rowFloorSqrtIntExec(sqSums)), ((rootsSq := (np.asarray(roots) * np.asarray(roots))), ((needs := (np.asarray(rootsSq) < np.asarray(sqSums))), ((bumps := np.asarray(needs).astype('int64')), ((divisors := (np.asarray(roots) + np.asarray(bumps))), ((numerator := (max(int(C_int), 0) * np.absolute(_lb5._storage.value))), ((quot := ((safeRows := np.maximum(np.asarray(divisors), 1)), ((denom := np.asarray(safeRows).reshape(([(numerator.shape[0] if (len(numerator.shape) > 0) else 0)] + [1 for x in (numerator.shape[1:] if (len(numerator.shape) > 0) else [])]))), np.floor_divide(np.asarray(numerator), np.asarray(denom)))[-1])[-1]), (np.sign(_lb5._storage.value) * quot))[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1]), ((sqSums := ((rows := ((lambda _m2: (((lambda n, inner: np.asarray(preclip).reshape([n, math.prod(inner)])))(_m2[0], _m2[1:]) if (len(_m2) >= 1) else ((lambda : preclip))())))(preclip.shape)), np.vecdot(np.asarray(rows), np.asarray(rows), axis=1, dtype='int64'))[-1]), ((roots := _rowFloorSqrtIntExec(sqSums)), ((rootsSq := (np.asarray(roots) * np.asarray(roots))), ((needs := (np.asarray(rootsSq) < np.asarray(sqSums))), ((bumps := np.asarray(needs).astype('int64')), ((divisors := (np.asarray(roots) + np.asarray(bumps))), ((rowWidth := math.prod((preclip.shape[1:] if (len(preclip.shape) > 0) else []))), ((slack := ((r := math.isqrt(rowWidth)), (r if ((r * r) == rowWidth) else (r + 1)))[-1]), ((internalC := max((max(int(C_int), 0) - slack), 0)), ((numerator := (internalC * preclip)), ((activeRows := (np.asarray(sqSums) > (max(int(C_int), 0) * max(int(C_int), 0)))), ((active := np.asarray(activeRows).reshape(([(numerator.shape[0] if (len(numerator.shape) > 0) else 0)] + [1 for x in (numerator.shape[1:] if (len(numerator.shape) > 0) else [])]))), ((denom := np.asarray(divisors).reshape(([(numerator.shape[0] if (len(numerator.shape) > 0) else 0)] + [1 for x in (numerator.shape[1:] if (len(numerator.shape) > 0) else [])]))), np.floor_divide(np.asarray(numerator), np.asarray(denom), out=np.array(np.asarray(preclip), copy=True), where=np.asarray(active)))[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1])[-1], pshape=_lb5._pshape, align=_lb5._align, bound=_lb5._bound, domain=ndDomainInt64(some(max(int(C_int), 0)), none(), some(max(int(C_int), 0))), maxRecords=_lb5._maxRecords)
                            else:
                                raise ValueError()
                else:
                    raise ValueError()
            else:
                raise ValueError()
            arr = _lb6
            kI = _lb3
            if (0 <= kI):
                k = max(int(kI), 0)
                match arr._domain:
                    case ndDomainInt64(linf, l1, l2):
                        match arr._domain:
                            case ndDomainInt64(some(linfC), l1_q, l2_q):
                                if (linfC <= 9007199254740992):
                                    _t2 = some(linfC)
                                else:
                                    _t2 = none()
                            case x:
                                _t2 = none()
                        match _t2:
                            case some(val):
                                if (k <= 52):
                                    return PrivNDArray(storage=privNDArrayStorageLatticeFloat64(arr._storage.value, NDArrayFloat64LatticeProvenance(k=k, linf=linf, l1=l1, l2=l2)), pshape=arr._pshape, align=arr._align, bound=arr._bound, domain=_descaleNDArrayFloat64Domain(k, linf, l1, l2), maxRecords=arr._maxRecords)
                                else:
                                    raise DomainUnboundedError("ndarray descale: scale k > 52 exceeds binary64 exact-scaling budget")
                            case none():
                                raise DomainUnboundedError("ndarray descale: domain lacks .int64 Linf bound ≤ 2^53")
                    case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                        raise DomainMismatchError()
                    case ndDomainUInt64(linf_q):
                        raise DomainMismatchError()
            else:
                raise DomainUnboundedError("ndarray descale: scale k must be non-negative")
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.normalizeL2Float64LatticeNDArrayRule", kind="method")

    # auto-generated from `PrivJail.normalizeL1Int64LatticeNDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _normalize_int64_l1_lattice(self) -> PrivNDArray:
        def __rule():
            match _normalizeInt64L1LatticeScaleKOption(self):
                case some(k):
                    _lb1 = k
                case none():
                    raise DomainUnboundedError()
            _lb2 = (2 ** _lb1)
            _lb3 = _lb1
            C_int = _lb2
            if (0 <= C_int):
                if (max(int(C_int), 0) <= abs(9223372036854775807)):
                    match _normClipNativeParams_q(self):
                        case none():
                            raise DomainUnboundedError()
                        case some(p):
                            if (((p[1] * p[0]) <= abs(9223372036854775807)) and ((p[0] * max(int(C_int), 0)) <= abs(9223372036854775807))):
                                _lb4 = PrivNDArray(storage=((norms := ((rows := ((lambda _m2: (((lambda n, inner: np.asarray(self._storage.value).reshape([n, math.prod(inner)])))(_m2[0], _m2[1:]) if (len(_m2) >= 1) else ((lambda : self._storage.value))())))(self._storage.value.shape)), ((absRows := np.absolute(rows)), np.asarray(absRows).sum(axis=1, dtype='int64'))[-1])[-1]), ((numerator := (max(int(C_int), 0) * np.absolute(self._storage.value))), ((quot := ((safeRows := np.maximum(np.asarray(norms), 1)), ((denom := np.asarray(safeRows).reshape(([(numerator.shape[0] if (len(numerator.shape) > 0) else 0)] + [1 for x in (numerator.shape[1:] if (len(numerator.shape) > 0) else [])]))), np.floor_divide(np.asarray(numerator), np.asarray(denom)))[-1])[-1]), (np.sign(self._storage.value) * quot))[-1])[-1])[-1], pshape=self._pshape, align=self._align, bound=self._bound, domain=ndDomainInt64(some(max(int(C_int), 0)), some(max(int(C_int), 0)), none()), maxRecords=self._maxRecords)
                            else:
                                raise ValueError()
                else:
                    raise ValueError()
            else:
                raise ValueError()
            arr = _lb4
            kI = _lb3
            if (0 <= kI):
                k = max(int(kI), 0)
                match arr._domain:
                    case ndDomainInt64(linf, l1, l2):
                        match arr._domain:
                            case ndDomainInt64(some(linfC), l1_q, l2_q):
                                if (linfC <= 9007199254740992):
                                    _t2 = some(linfC)
                                else:
                                    _t2 = none()
                            case x:
                                _t2 = none()
                        match _t2:
                            case some(val):
                                if (k <= 52):
                                    return PrivNDArray(storage=privNDArrayStorageLatticeFloat64(arr._storage.value, NDArrayFloat64LatticeProvenance(k=k, linf=linf, l1=l1, l2=l2)), pshape=arr._pshape, align=arr._align, bound=arr._bound, domain=_descaleNDArrayFloat64Domain(k, linf, l1, l2), maxRecords=arr._maxRecords)
                                else:
                                    raise DomainUnboundedError("ndarray descale: scale k > 52 exceeds binary64 exact-scaling budget")
                            case none():
                                raise DomainUnboundedError("ndarray descale: domain lacks .int64 Linf bound ≤ 2^53")
                    case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                        raise DomainMismatchError()
                    case ndDomainUInt64(linf_q):
                        raise DomainMismatchError()
            else:
                raise DomainUnboundedError("ndarray descale: scale k must be non-negative")
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.normalizeL1Int64LatticeNDArrayRule", kind="method")

    # auto-generated from `PrivJail.normalizeL1Float64LatticeNDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _normalize_float64_l1_lattice(self) -> PrivNDArray:
        def __rule():
            match _normalizeL1LatticeQuantizeKOption(self):
                case some(k):
                    _lb1 = k
                case none():
                    raise DomainUnboundedError()
            _lb2 = (2 ** _lb1)
            _lb3 = _lb1
            match _quantizeNDArrayParams_q(self):
                case none():
                    raise DomainUnboundedError()
                case some(p):
                    if (((((-p[0]) <= p[0]) and (math.isfinite((-p[0])) and (math.isfinite(p[0]) and (((-p[0]) <= (-p[0])) and (((-p[0]) <= p[0]) and (((-p[0]) <= p[0]) and (p[0] <= p[0]))))))) and (int(((-p[0]) * float((2 ** _lb1)))) <= int((p[0] * float((2 ** _lb1)))))) and (math.isfinite(((-p[0]) * float((2 ** _lb1)))) and (math.isfinite((p[0] * float((2 ** _lb1)))) and (((-46116860184273879040e-1) <= ((-p[0]) * float((2 ** _lb1)))) and ((p[0] * float((2 ** _lb1))) <= 46116860184273879040e-1))))):
                        _lb4 = (_quantizeNDArrayOutput(self, (-p[0]), p[0], _lb1, p[2], p[3], p[4]), _lb1)
                    else:
                        raise ValueError()
            _lb5 = _lb4[0]
            C_int = _lb2
            if (0 <= C_int):
                if (max(int(C_int), 0) <= abs(9223372036854775807)):
                    match _normClipNativeParams_q(_lb5):
                        case none():
                            raise DomainUnboundedError()
                        case some(p):
                            if (((p[1] * p[0]) <= abs(9223372036854775807)) and ((p[0] * max(int(C_int), 0)) <= abs(9223372036854775807))):
                                _lb6 = PrivNDArray(storage=((norms := ((rows := ((lambda _m2: (((lambda n, inner: np.asarray(_lb5._storage.value).reshape([n, math.prod(inner)])))(_m2[0], _m2[1:]) if (len(_m2) >= 1) else ((lambda : _lb5._storage.value))())))(_lb5._storage.value.shape)), ((absRows := np.absolute(rows)), np.asarray(absRows).sum(axis=1, dtype='int64'))[-1])[-1]), ((numerator := (max(int(C_int), 0) * np.absolute(_lb5._storage.value))), ((quot := ((safeRows := np.maximum(np.asarray(norms), 1)), ((denom := np.asarray(safeRows).reshape(([(numerator.shape[0] if (len(numerator.shape) > 0) else 0)] + [1 for x in (numerator.shape[1:] if (len(numerator.shape) > 0) else [])]))), np.floor_divide(np.asarray(numerator), np.asarray(denom)))[-1])[-1]), (np.sign(_lb5._storage.value) * quot))[-1])[-1])[-1], pshape=_lb5._pshape, align=_lb5._align, bound=_lb5._bound, domain=ndDomainInt64(some(max(int(C_int), 0)), some(max(int(C_int), 0)), none()), maxRecords=_lb5._maxRecords)
                            else:
                                raise ValueError()
                else:
                    raise ValueError()
            else:
                raise ValueError()
            arr = _lb6
            kI = _lb3
            if (0 <= kI):
                k = max(int(kI), 0)
                match arr._domain:
                    case ndDomainInt64(linf, l1, l2):
                        match arr._domain:
                            case ndDomainInt64(some(linfC), l1_q, l2_q):
                                if (linfC <= 9007199254740992):
                                    _t2 = some(linfC)
                                else:
                                    _t2 = none()
                            case x:
                                _t2 = none()
                        match _t2:
                            case some(val):
                                if (k <= 52):
                                    return PrivNDArray(storage=privNDArrayStorageLatticeFloat64(arr._storage.value, NDArrayFloat64LatticeProvenance(k=k, linf=linf, l1=l1, l2=l2)), pshape=arr._pshape, align=arr._align, bound=arr._bound, domain=_descaleNDArrayFloat64Domain(k, linf, l1, l2), maxRecords=arr._maxRecords)
                                else:
                                    raise DomainUnboundedError("ndarray descale: scale k > 52 exceeds binary64 exact-scaling budget")
                            case none():
                                raise DomainUnboundedError("ndarray descale: domain lacks .int64 Linf bound ≤ 2^53")
                    case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                        raise DomainMismatchError()
                    case ndDomainUInt64(linf_q):
                        raise DomainMismatchError()
            else:
                raise DomainUnboundedError("ndarray descale: scale k must be non-negative")
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.normalizeL1Float64LatticeNDArrayRule", kind="method")

    # auto-generated from `PrivJail.maxRowsKeepdimsFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _max_rows_keepdims_float_nd(self) -> PrivNDArray:
        def __rule():
            match self._pshape:
                case [record(), shapeFixed(D)]:
                    if (D == 0):
                        if False:
                            _t1 = some(D)
                        else:
                            _t1 = none()
                    else:
                        _t1 = some(D)
                case x:
                    _t1 = none()
            match _t1:
                case some(val):
                    match self._domain:
                        case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                            return PrivNDArray(storage=(lambda x: (lambda m: np.where(m == 0, np.where(np.any((x == 0) & ~np.signbit(x), axis=1, keepdims=True), 0.0, -0.0), m))(x.max(axis=1, keepdims=True, initial=-np.inf)))(self._storage.value), pshape=[record(), shapeFixed(1)], align=self._align, bound=self._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=self._maxRecords)
                        case ndDomainInt64(linf_q, l1_q, l2_q):
                            raise DomainMismatchError()
                        case ndDomainUInt64(linf_q):
                            raise DomainMismatchError()
                case none():
                    raise ShapeMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.maxRowsKeepdimsFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.sumRowsKeepdimsFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _sum_rows_keepdims_float_nd(self) -> PrivNDArray:
        def __rule():
            match self._pshape:
                case [record(), shapeFixed(D)]:
                    if (D == 0):
                        if True:
                            _t1 = some(D)
                        else:
                            _t1 = none()
                    else:
                        _t1 = some(D)
                case x:
                    _t1 = none()
            match _t1:
                case some(val):
                    match self._domain:
                        case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                            return PrivNDArray(storage=np.asarray(self._storage.value).sum(axis=1, keepdims=True), pshape=[record(), shapeFixed(1)], align=self._align, bound=self._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=self._maxRecords)
                        case ndDomainInt64(linf_q, l1_q, l2_q):
                            raise DomainMismatchError()
                        case ndDomainUInt64(linf_q):
                            raise DomainMismatchError()
                case none():
                    raise ShapeMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.sumRowsKeepdimsFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.expFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _exp_float_nd(self) -> PrivNDArray:
        def __rule():
            v = self
            match v._domain:
                case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                    return PrivNDArray(storage=_pj_eval_context(np.errstate(over='ignore', invalid='ignore', divide='ignore'), (lambda : np.exp(v._storage.value))), pshape=v._pshape, align=v._align, bound=v._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=v._maxRecords)
                case ndDomainInt64(linf_q, l1_q, l2_q):
                    raise DomainMismatchError()
                case ndDomainUInt64(linf_q):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.expFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.matMulFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _matmul_float_nd(self, x1: np.ndarray) -> PrivNDArray:
        def __rule():
            match _matMulFloatParams_q(self, x1):
                case none():
                    raise ShapeMismatchError()
                case some(p):
                    match self._domain:
                        case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                            return PrivNDArray(storage=(self._storage.value @ x1), pshape=[record(), shapeFixed(p[1])], align=self._align, bound=self._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=self._maxRecords)
                        case ndDomainInt64(linf_q, l1_q, l2_q):
                            raise DomainMismatchError()
                        case ndDomainUInt64(linf_q):
                            raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.matMulFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.concatAxis1Float64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _concat_axis1(self, x1: PrivNDArray) -> PrivNDArray:
        def __rule():
            match (self._domain, x1._domain):
                case (ndDomainFloat64(finite, linf_q, l1_q, l2_q), ndDomainFloat64(finite_2, linf_q_2, l1_q_2, l2_q_2)):
                    match (self._pshape, x1._pshape):
                        case ([record(), shapeFixed(D)], [record(), shapeFixed(M)]):
                            _t2 = some((D, M))
                        case (x, x_2):
                            _t2 = none()
                    match _t2:
                        case some((D, M)):
                            if (self._align == x1._align):
                                return PrivNDArray(storage=np.concatenate([self._storage.value, x1._storage.value], axis=1), pshape=[record(), shapeFixed((D + M))], align=self._align, bound=self._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=self._maxRecords)
                            else:
                                raise AlignmentMismatchError()
                        case none():
                            raise DomainMismatchError()
                case (x, x_2):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.concatAxis1Float64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.maxConstFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _max_const_float_nd(self, x1: float) -> PrivNDArray:
        def __rule():
            v = self
            a = x1
            match v._domain:
                case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                    return PrivNDArray(storage=(lambda x, a: np.where((x == 0) & (a == 0), x + a, np.maximum(x, a)))(v._storage.value, a), pshape=v._pshape, align=v._align, bound=v._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=v._maxRecords)
                case ndDomainInt64(linf_q, l1_q, l2_q):
                    raise DomainMismatchError()
                case ndDomainUInt64(linf_q):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.maxConstFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.gtConstFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _gt_const_float_nd(self, x1: float) -> PrivNDArray:
        def __rule():
            v = self
            a = x1
            match v._domain:
                case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                    return PrivNDArray(storage=np.where(v._storage.value > a, 1.0, 0.0), pshape=v._pshape, align=v._align, bound=v._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=v._maxRecords)
                case ndDomainInt64(linf_q, l1_q, l2_q):
                    raise DomainMismatchError()
                case ndDomainUInt64(linf_q):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.gtConstFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.mulConstFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _mul_const_float_nd(self, x1: float) -> PrivNDArray:
        def __rule():
            v = self
            a = x1
            match v._domain:
                case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                    return PrivNDArray(storage=_pj_eval_context(np.errstate(over='ignore', invalid='ignore', divide='ignore'), (lambda : (v._storage.value * a))), pshape=v._pshape, align=v._align, bound=v._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=v._maxRecords)
                case ndDomainInt64(linf_q, l1_q, l2_q):
                    raise DomainMismatchError()
                case ndDomainUInt64(linf_q):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.mulConstFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.sanitizeFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _nan_to_num_uniform_float_nd(self, x1: float) -> PrivNDArray:
        def __rule():
            v = self
            a = x1
            match v._domain:
                case ndDomainFloat64(finite, linf, l1, l2):
                    if math.isfinite(a):
                        return PrivNDArray(storage=np.where(np.asarray(np.isfinite(v._storage.value)), np.asarray(v._storage.value), a), pshape=v._pshape, align=v._align, bound=v._bound, domain=ndDomainFloat64(True, linf, l1, l2), maxRecords=v._maxRecords)
                    else:
                        raise ValueError()
                case ndDomainInt64(linf_q, l1_q, l2_q):
                    raise DomainMismatchError()
                case ndDomainUInt64(linf_q):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.sanitizeFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.addConstFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _add_const_float_nd(self, x1: float) -> PrivNDArray:
        def __rule():
            v = self
            a = x1
            match v._domain:
                case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                    return PrivNDArray(storage=(v._storage.value + a), pshape=v._pshape, align=v._align, bound=v._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=v._maxRecords)
                case ndDomainInt64(linf_q, l1_q, l2_q):
                    raise DomainMismatchError()
                case ndDomainUInt64(linf_q):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.addConstFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.divConstFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _div_const_float_nd(self, x1: float) -> PrivNDArray:
        def __rule():
            v = self
            a = x1
            match v._domain:
                case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                    if ((a < 0e-1) or (0e-1 < a)):
                        return PrivNDArray(storage=_pj_eval_context(np.errstate(over='ignore', invalid='ignore', divide='ignore'), (lambda : (v._storage.value / a))), pshape=v._pshape, align=v._align, bound=v._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=v._maxRecords)
                    else:
                        raise ValueError()
                case ndDomainInt64(linf_q, l1_q, l2_q):
                    raise DomainMismatchError()
                case ndDomainUInt64(linf_q):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.divConstFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.castInt64ToFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _astype_float64_from_int64(self) -> PrivNDArray:
        def __rule():
            arr = self
            match arr._domain:
                case ndDomainInt64(linf_q, l1_q, l2_q):
                    return PrivNDArray(storage=arr._storage.value.astype('float64'), pshape=arr._pshape, align=arr._align, bound=arr._bound, domain=ndDomainFloat64(False, none(), none(), none()), maxRecords=arr._maxRecords)
                case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                    raise DomainMismatchError()
                case ndDomainUInt64(linf_q):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.castInt64ToFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.descaleInt64ToFloat64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _descale_int64_nd_to_float64(self, x1: int) -> PrivNDArray:
        def __rule():
            arr = self
            kI = x1
            if (0 <= kI):
                k = max(int(kI), 0)
                match arr._domain:
                    case ndDomainInt64(linf, l1, l2):
                        match arr._domain:
                            case ndDomainInt64(some(linfC), l1_q, l2_q):
                                if (linfC <= 9007199254740992):
                                    _t2 = some(linfC)
                                else:
                                    _t2 = none()
                            case x:
                                _t2 = none()
                        match _t2:
                            case some(val):
                                if (k <= 52):
                                    return PrivNDArray(storage=privNDArrayStorageLatticeFloat64(arr._storage.value, NDArrayFloat64LatticeProvenance(k=k, linf=linf, l1=l1, l2=l2)), pshape=arr._pshape, align=arr._align, bound=arr._bound, domain=_descaleNDArrayFloat64Domain(k, linf, l1, l2), maxRecords=arr._maxRecords)
                                else:
                                    raise DomainUnboundedError("ndarray descale: scale k > 52 exceeds binary64 exact-scaling budget")
                            case none():
                                raise DomainUnboundedError("ndarray descale: domain lacks .int64 Linf bound ≤ 2^53")
                    case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                        raise DomainMismatchError()
                    case ndDomainUInt64(linf_q):
                        raise DomainMismatchError()
            else:
                raise DomainUnboundedError("ndarray descale: scale k must be non-negative")
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.descaleInt64ToFloat64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.castInt64ToUInt64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _astype_uint64_from_int64(self) -> PrivNDArray:
        def __rule():
            arr = self
            match arr._domain:
                case ndDomainInt64(linf_q, l1_q, l2_q):
                    return PrivNDArray(storage=arr._storage.value.astype('uint64'), pshape=arr._pshape, align=arr._align, bound=arr._bound, domain=ndDomainUInt64(none()), maxRecords=arr._maxRecords)
                case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                    raise DomainMismatchError()
                case ndDomainUInt64(linf_q):
                    raise DomainMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.castInt64ToUInt64NDArrayRule", kind="method")

    # auto-generated from `PrivJail.clipUInt64WithIntBoundsNDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _clip_uint64(self, x1: int, x2: int) -> PrivNDArray:
        def __rule():
            arr = self
            lo = x1
            hi = x2
            if ((lo == 0) and (0 <= hi)):
                K = (max(int(hi), 0) + 1)
                if (K <= (2 ** 64)):
                    match arr._domain:
                        case ndDomainUInt64(linf_q):
                            return PrivNDArray(storage=(np.clip(arr._storage.value, 0, (0 if (K == 0) else max((K - 1), 0))) if ((0 if (K == 0) else max((K - 1), 0)) < 18446744073709551616) else arr._storage.value), pshape=arr._pshape, align=arr._align, bound=arr._bound, domain=ndDomainUInt64(some(max((K - 1), 0))), maxRecords=arr._maxRecords)
                        case ndDomainInt64(linf_q, l1_q, l2_q):
                            raise DomainMismatchError()
                        case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
                            raise DomainMismatchError()
                else:
                    raise ValueError()
            else:
                raise ValueError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1, x2), rule="PrivJail.clipUInt64WithIntBoundsNDArrayRule", kind="method")

    # auto-generated from `PrivJail.histogramDDInt64NDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _histogramdd_int64(self, x1: list[list[int]]) -> PrivAggNDArray:
        def __rule():
            v = self
            edges = x1
            match v._maxRecords:
                case none():
                    raise DomainUnboundedError("histogramdd requires input.maxRecords to be set")
                case some(N):
                    if (N <= 9007199254740992):
                        match v._pshape:
                            case [record(), shapeFixed(D)]:
                                if ((len(edges) == D) and all(((((1 < len(e)) and all((((lambda x: (abs(x) <= 9007199254740992)))(_x) for _x in e))) and all((((e[i] if ((0 <= i) and (i < len(e))) else 0) < (e[(i + 1)] if ((0 <= (i + 1)) and ((i + 1) < len(e))) else 0)) for i in list(range(max((len(e) - 1), 0)))))) for e in edges))):
                                    match v._domain:
                                        case ndDomainInt64(some(B), l1_q, l2_q):
                                            if (B <= 9007199254740992):
                                                return PrivAggNDArray(value=np.histogramdd(np.asarray(v._storage.value, dtype='int64'), bins=edges)[0].astype('int64'), shape=[max((len(e) - 1), 0) for e in edges], layout=flat(), domain=[ndDomainInt64(some(N), none(), none())], bound=[AggBound(l0=none(), l1=some(aggScalarNat(v._bound)), linf=none(), l2=none())])
                                            else:
                                                raise ValueError("histogramdd requires input |values| <= 2^53")
                                        case ndDomainInt64(none(), l1_q, l2_q):
                                            raise DomainUnboundedError("histogramdd requires a finite input linf bound")
                                        case x:
                                            raise DomainMismatchError("histogramdd requires an int64 NDArray")
                                else:
                                    raise ShapeMismatchError("histogramdd bins must match the record width, be strictly increasing, and stay within +/-2^53")
                            case x:
                                raise DomainMismatchError("histogramdd requires pshape [record, fixed D]")
                    else:
                        raise ValueError("histogramdd requires maxRecords <= 2^53 for exact counts")
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.histogramDDInt64NDArrayRule", kind="method")

    __array_priority__ = 1000

    def __init__(
        self,
        value: np.ndarray[Any, Any] | None = None,
        pshape: Sequence[PrivDim] | None = None,
        align: int = 0,
        bound: int = 0,
        domain: NDArrayDomain | None = None,
        maxRecords: int | none | some[int] | None = None,
        *,
        storage: object | None = None,
        accountant: Accountant[Any] | None = None,
    ) -> None:
        storage_obj: object | None = None
        if value is not None and storage is not None:
            raise TypeError("PrivNDArray accepts either value or storage, not both")
        if storage is not None:
            if isinstance(storage, privNDArrayStoragePlain):
                storage_obj = storage
                value = storage.value  # type: ignore[assignment]
            elif isinstance(storage, privNDArrayStorageLatticeFloat64):
                storage_obj = storage
                value = storage.raw  # type: ignore[assignment]
            else:
                value = storage  # type: ignore[assignment]
        if not isinstance(value, np.ndarray):
            raise TypeError("PrivNDArray raw value must be an np.ndarray")
        if pshape is None:
            raise TypeError("PrivNDArray.pshape is required")
        if domain is None:
            raise TypeError("PrivNDArray.domain is required")
        _check_nonnegative_int("align", align)
        _check_nonnegative_int("bound", bound)
        value.setflags(write=False)

        self._storage = storage_obj if storage_obj is not None else _PlainNDArrayStorage(value)
        self._pshape = list(pshape)
        self._align = align
        self._bound = bound
        self._domain = domain
        self._maxRecords = _normalize_optional_int("maxRecords", maxRecords)
        init_accountant(self, accountant)

    @property
    def _value(self) -> np.ndarray[Any, Any]:
        """Compatibility view derived from the canonical ndarray storage."""
        value = self._storage.value
        if not isinstance(value, np.ndarray):  # Defensive guard for custom storage objects.
            raise TypeError("PrivNDArray storage value must be an np.ndarray")
        return value

    @property
    def storage(self) -> object:
        return self._storage

    @storage.setter
    def storage(self, storage: object) -> None:
        self._storage = storage

    @egrpc.property
    def accountant(self) -> Accountant[Any]:
        return self._accountant

    @accountant.setter
    def accountant(self, accountant: Accountant[Any]) -> None:
        assign_accountant(self, accountant)

    def _row_clip(self, C: object, ord_: int) -> "PrivNDArray":
        domain = self.domain
        if isinstance(domain, ndDomainInt64):
            if ord_ == 1:
                return self._l1_clip_int64(_clip_int_bound(C))
            if ord_ == 2:
                return self._l2_clip_int64(_clip_int_bound(C))
        elif isinstance(domain, ndDomainFloat64):
            if ord_ == 1:
                return self._l1_clip_float64_lattice(_clip_float_bound(C))
            if ord_ == 2:
                return self._l2_clip_float64_lattice(_clip_float_bound(C))
        raise DomainMismatchError("row clip requires int64 or float64 NDArray domain")

    def _l1_clip(self, C: object) -> "PrivNDArray":
        return self._row_clip(C, 1)

    def _l2_clip(self, C: object) -> "PrivNDArray":
        return self._row_clip(C, 2)

    def _row_clip_float64_lattice(self, C: float, ord_: int) -> "PrivNDArray":
        """Clip float rows through the verified int64 lattice path.

        The public operation is still a row-wise float clip. Internally,
        the rule boundary first maps finite, publicly bounded float cells
        onto a dyadic int64 lattice, applies the proven int64 row clip,
        and returns a lattice-backed float64 view. The float view is
        materialized only when a later operation explicitly leaves the
        lattice path. This is where the output L1/L2 fact becomes
        proof-bearing instead of a float declaration.
        """
        if ord_ == 1:
            scale = _l1_clip_lattice_quantize_k(self, float(C))
            radius_fn = _quantize_l1_clip_radius
            clip_method = "_l1_clip_int64"
        elif ord_ == 2:
            scale = _l2_clip_lattice_quantize_k(self, float(C))
            radius_fn = _quantize_l2_clip_radius
            clip_method = "_l2_clip_int64"
        else:
            raise ValueError("row lattice clip supports ord=1 or ord=2 only")

        quantized, scale = self._quantize_float_nd_with_k(int(scale))
        D = _record_head_width(self.pshape)
        radius = radius_fn(int(scale), int(D), float(C))
        clipped = getattr(quantized, clip_method)(int(radius))
        return clipped._descale_int64_nd_to_float64(int(scale))

    def _l1_clip_float64_lattice(self, C: float) -> "PrivNDArray":
        return self._row_clip_float64_lattice(C, 1)

    def _l2_clip_float64_lattice(self, C: float) -> "PrivNDArray":
        return self._row_clip_float64_lattice(C, 2)

    def normalize(self, ord: int = 2) -> "PrivNDArray":
        if ord == 2:
            int_method = self._normalize_int64_lattice
            float_method = self._normalize_float64_lattice
        elif ord == 1:
            int_method = self._normalize_int64_l1_lattice
            float_method = self._normalize_float64_l1_lattice
        else:
            raise ValueError("PrivNDArray.normalize supports ord=1 or ord=2 only")
        if isinstance(self.domain, ndDomainInt64):
            return int_method()
        if isinstance(self.domain, ndDomainFloat64):
            return float_method()
        raise DomainMismatchError("PrivNDArray.normalize requires int64 or float64 domain")

    @property
    def shape(self) -> tuple[object, ...]:
        dims: list[object] = []
        for dim in self._public_shape():
            if isinstance(dim, none):
                dims.append(self._record_axis_size())
            elif isinstance(dim, some):
                dims.append(int(dim.payload))
            else:
                raise TypeError("PrivNDArray shape metadata must be none() or some(int)")
        return tuple(dims)

    @property
    def ndim(self) -> int:
        return len(self._public_shape())

    @property
    def T(self) -> "PrivNDArray":
        return self.transpose()

    def reshape(self, *shape: object) -> "PrivNDArray":
        dim, suffix = _reshape_args(shape)
        return self._reshape_verified(dim, suffix)

    def _materialize_lattice_float64_if_needed(self) -> "PrivNDArray":
        if not isinstance(self.domain, ndDomainFloat64):
            return self
        has_provenance, _provenance = self._lattice_float64_provenance()
        if has_provenance:
            return self._materialize_float64_nd()
        return self

    def __getitem__(self, idx: object) -> object:
        if not isinstance(idx, tuple):
            raise TypeError("PrivNDArray indexing currently supports only full-slice None insertion")
        if self.ndim != 2:
            raise NotImplementedError("PrivNDArray None insertion currently supports rank-2 arrays")
        if idx == (slice(None), slice(None), None):
            return self.reshape(self.shape[0], self.shape[1], 1)
        if idx == (slice(None), None, slice(None)):
            return self.reshape(self.shape[0], 1, self.shape[1])
        raise NotImplementedError("PrivNDArray indexing currently supports x[:, :, None] and x[:, None, :]")

    def sum(self, axis: int = 0, keepdims: bool = False) -> Any:
        if axis == 1 and keepdims:
            if not isinstance(self.domain, ndDomainFloat64):
                raise DomainMismatchError("PrivNDArray.sum(axis=1, keepdims=True) requires float64 domain")
            return self._materialize_lattice_float64_if_needed()._sum_rows_keepdims_float_nd()
        if axis != 0 or keepdims:
            raise NotImplementedError(
                "PrivNDArray.sum currently supports axis=0 or axis=1 with keepdims=True"
            )
        if isinstance(self.domain, ndDomainFloat64):
            has_provenance, lattice_bounds = self._lattice_float64_provenance()
            if has_provenance:
                witness = self._lattice_float64_witness()
                witness_domain = witness.domain
                scale = self._lattice_float64_scale_k()
                if isinstance(lattice_bounds.l2, some) and isinstance(witness_domain.l2, some):
                    return witness._sum_rows_l2()._descale_int64_to_float64(int(scale))
                if isinstance(lattice_bounds.l1, some) and isinstance(witness_domain.l1, some):
                    return witness._sum_rows_l1()._descale_int64_to_float64(int(scale))

            quantized, scale = self._quantize_float_nd()
            if isinstance(self.domain.l2, some):
                l2_bound = _option_payload_float(self.domain.l2)
                if l2_bound is None:
                    raise DomainUnboundedError(
                        "PrivNDArray.sum(axis=0) float64 quantize step lost the input L2 bound"
                    )
                D = _record_head_width(self.pshape)
                radius = _quantize_l2_clip_radius(int(scale), int(D), l2_bound)
                agg = quantized._l2_clip_int64(int(radius))._sum_rows_l2()
            elif isinstance(self.domain.l1, some):
                l1_bound = _option_payload_float(self.domain.l1)
                if l1_bound is None:
                    raise DomainUnboundedError(
                        "PrivNDArray.sum(axis=0) float64 quantize step lost the input L1 bound"
                    )
                D = _record_head_width(self.pshape)
                radius = _quantize_l1_clip_radius(int(scale), int(D), l1_bound)
                agg = quantized._l1_clip_int64(int(radius))._sum_rows_l1()
            else:
                raise DomainUnboundedError(
                    "PrivNDArray.sum(axis=0) float64 input needs a declared L1 or L2 bound"
                )
            return agg._descale_int64_to_float64(int(scale))
        if not isinstance(self.domain, ndDomainInt64):
            raise DomainMismatchError("PrivNDArray.sum(axis=0) currently requires int64 domain")
        if isinstance(self.domain.l1, some):
            return self._sum_rows_l1()
        if isinstance(self.domain.l2, some):
            return self._sum_rows_l2()
        if _option_payload_int(self.maxRecords) is None:
            raise NotImplementedError("PrivNDArray.sum(axis=0) requires maxRecords")
        else:
            raise NotImplementedError("PrivNDArray.sum(axis=0) requires l1/l2-clipped int64 input")

    def max(self, axis: int | None = None, keepdims: bool = False) -> "PrivNDArray":
        if axis == 1 and keepdims:
            if not isinstance(self.domain, ndDomainFloat64):
                raise DomainMismatchError("PrivNDArray.max(axis=1, keepdims=True) requires float64 domain")
            return self._materialize_lattice_float64_if_needed()._max_rows_keepdims_float_nd()
        raise NotImplementedError("PrivNDArray.max currently supports axis=1, keepdims=True")

    def __isub__(self, other: object) -> "PrivNDArray":
        return self.__sub__(other)

    def __sub__(self, other: object) -> "PrivNDArray":
        if not isinstance(other, PrivNDArray):
            raise TypeError("PrivNDArray subtraction requires another PrivNDArray")
        if not isinstance(self.domain, ndDomainFloat64) or not isinstance(other.domain, ndDomainFloat64):
            raise DomainMismatchError("PrivNDArray subtraction currently requires float64 domains")
        left = self._materialize_lattice_float64_if_needed()
        right = other._materialize_lattice_float64_if_needed()
        if _is_row_keepdims_broadcast_shape(left.pshape, right.pshape):
            return left._sub_by_rows_keepdims_float_nd(right)
        return left._sub_float_nd(right)

    def __mul__(self, other: object) -> "PrivNDArray":
        if isinstance(other, PrivNDArray):
            if not isinstance(self.domain, ndDomainFloat64) or not isinstance(other.domain, ndDomainFloat64):
                raise DomainMismatchError("PrivNDArray multiplication currently requires float64 domains")
            left = self._materialize_lattice_float64_if_needed()
            right = other._materialize_lattice_float64_if_needed()
            if _is_rank3_broadcast_mul_shape(left.pshape, right.pshape):
                return left._broadcast_mul_rank3_nd(right)
            return left._mul_float_nd(right)
        if not isinstance(self.domain, ndDomainFloat64):
            raise DomainMismatchError("PrivNDArray * scalar currently requires float64 domain")
        return self._materialize_lattice_float64_if_needed()._mul_const_float_nd(_float_scalar_const(other))

    def __rmul__(self, other: object) -> "PrivNDArray":
        if isinstance(other, PrivNDArray):
            return other.__mul__(self)
        return self.__mul__(other)

    def __add__(self, other: object) -> "PrivNDArray":
        if not isinstance(self.domain, ndDomainFloat64):
            raise DomainMismatchError("PrivNDArray + scalar currently requires float64 domain")
        return self._materialize_lattice_float64_if_needed()._add_const_float_nd(_float_scalar_const(other))

    def __radd__(self, other: object) -> "PrivNDArray":
        return self.__add__(other)

    def __truediv__(self, other: object) -> "PrivNDArray":
        if isinstance(other, PrivNDArray):
            if not isinstance(self.domain, ndDomainFloat64) or not isinstance(other.domain, ndDomainFloat64):
                raise DomainMismatchError("PrivNDArray division currently requires float64 domains")
            left = self._materialize_lattice_float64_if_needed()
            right = other._materialize_lattice_float64_if_needed()
            if _is_row_keepdims_broadcast_shape(left.pshape, right.pshape):
                return left._div_by_rows_keepdims_float_nd(right)
            raise NotImplementedError("PrivNDArray division by another PrivNDArray currently supports [N,D] / [N,1]")
        scalar = _float_scalar_const(other)
        if isinstance(self.domain, ndDomainFloat64):
            return self._materialize_lattice_float64_if_needed()._div_const_float_nd(scalar)
        if isinstance(self.domain, ndDomainInt64):
            return self._astype_float64_from_int64()._div_const_float_nd(scalar)
        raise DomainMismatchError("PrivNDArray / scalar currently requires int64 or float64 domain")

    def exp(self) -> "PrivNDArray":
        return self._materialize_lattice_float64_if_needed()._exp_float_nd()

    def astype(self, dtype: object) -> "PrivNDArray":
        dtype_obj = np.dtype(dtype)
        if dtype_obj == np.dtype("float64"):
            if isinstance(self.domain, ndDomainFloat64):
                return self
            if isinstance(self.domain, ndDomainInt64):
                return self._astype_float64_from_int64()
            raise DomainMismatchError("PrivNDArray.astype('float64') requires int64 or float64 domain")
        if dtype_obj == np.dtype("uint64"):
            if isinstance(self.domain, ndDomainUInt64):
                return self
            if isinstance(self.domain, ndDomainInt64):
                return self._astype_uint64_from_int64()
            raise DomainMismatchError("PrivNDArray.astype('uint64') requires int64 or uint64 domain")
        raise TypeError("PrivNDArray.astype currently supports only float64 and uint64")

    def clip(self, lo: object, hi: object) -> "PrivNDArray":
        if isinstance(self.domain, ndDomainFloat64):
            lo_f = _float_scalar_const(lo)
            hi_f = _float_scalar_const(hi)

            if _clip_lattice_quantize_k_option(self, lo_f, hi_f) is not None:
                return self._clip_float_lattice_nd(lo_f, hi_f)
            return self._clip_float_nd(lo_f, hi_f)
        if isinstance(self.domain, ndDomainUInt64):
            if isinstance(lo, bool) or isinstance(hi, bool) or not isinstance(lo, int) or not isinstance(hi, int):
                raise TypeError("PrivNDArray uint64 clip bounds must be int")
            return self._clip_uint64(lo, hi)
        raise DomainMismatchError("PrivNDArray.clip currently supports float64 or uint64 domain")

    def _float_quantize_metadata_record_head(self) -> tuple[float, int, int, object, object]:
        if not isinstance(self.domain, ndDomainFloat64):
            raise DomainMismatchError("float lattice matmul requires float64 domain")
        if not isinstance(self.domain.linf, some):
            raise DomainUnboundedError(
                "float lattice matmul requires a declared per-cell bound before quantization"
            )
        n = _option_payload_int(self.maxRecords)
        if n is None:
            raise DomainUnboundedError("float lattice matmul requires maxRecords")
        match self.pshape:
            case [record(), shapeFixed(D)]:
                return (float(self.domain.linf.payload), int(n), int(D), self.domain.l1, self.domain.l2)
            case [shapeFixed(D), record()]:
                return (float(self.domain.linf.payload), int(n), int(D), self.domain.l1, self.domain.l2)
            case _:
                raise ShapeMismatchError("float lattice matmul requires rank-2 record/fixed shape")

    @staticmethod
    def _matmul_lattice_quantize_k(
        left: "PrivNDArray", right: "PrivNDArray", Cx: float, Cy: float, ord: int
    ) -> int:
        Bx, nx, Dx, l1x, l2x = left._float_quantize_metadata_record_head()
        By, ny, Dy, l1y, l2y = right._float_quantize_metadata_record_head()
        return _matmul_lattice_quantize_k_from_metadata(
            Bx, nx, Dx, l1x, l2x, By, ny, Dy, l1y, l2y, float(Cx), float(Cy), ord
        )

    def _norm_clip_int64_by_record_axis(self, C: int, ord: int) -> "PrivNDArray":
        if ord == 2:
            clip_method = "_l2_clip_int64"
        elif ord == 1:
            clip_method = "_l1_clip_int64"
        else:
            raise ValueError("private matmul supports ord=1 or ord=2 only")
        match self.pshape:
            case [record(), shapeFixed(_)]:
                return getattr(self, clip_method)(int(C))
            case [shapeFixed(_), record()]:
                return getattr(self.transpose(), clip_method)(int(C)).transpose()
            case _:
                raise ShapeMismatchError("int64 lattice matmul requires rank-2 record/fixed shape")

    def _quantize_norm_clip_for_lattice_matmul(
        self, C: float, k: int, ord: int
    ) -> tuple["PrivNDArray", int]:
        if ord == 2:
            radius_fn = _quantize_l2_clip_radius
        elif ord == 1:
            radius_fn = _quantize_l1_clip_radius
        else:
            raise ValueError("private matmul supports ord=1 or ord=2 only")
        match self.pshape:
            case [record(), shapeFixed(D)]:
                q, k = self._quantize_float_nd_with_k(int(k))
                radius = radius_fn(int(k), int(D), float(C))
                return q._norm_clip_int64_by_record_axis(int(radius), ord), int(k)
            case [shapeFixed(D), record()]:
                qt, k = self.transpose()._quantize_float_nd_with_k(int(k))
                radius = radius_fn(int(k), int(D), float(C))
                return qt._norm_clip_int64_by_record_axis(int(radius), ord).transpose(), int(k)
            case _:
                raise ShapeMismatchError("float lattice matmul requires rank-2 record/fixed shape")

    def _matmul_priv_lattice_float64_direct(self, other: "PrivNDArray") -> Any | None:
        left_has_provenance, left_provenance = self._lattice_float64_provenance()
        right_has_provenance, right_provenance = other._lattice_float64_provenance()
        if (
            not left_has_provenance
            or not right_has_provenance
        ):
            return None

        left_domain = ndDomainInt64(left_provenance.linf, left_provenance.l1, left_provenance.l2)
        right_domain = ndDomainInt64(right_provenance.linf, right_provenance.l1, right_provenance.l2)
        if not _matmul_int64_lattice_agg_params_ok(
            self.pshape,
            self.align,
            left_domain,
            self.maxRecords,
            other.pshape,
            other.align,
            right_domain,
            other.maxRecords,
        ):
            return None

        left_witness = self._lattice_float64_witness()
        right_witness = other._lattice_float64_witness()
        left_scale = self._lattice_float64_scale_k()
        right_scale = other._lattice_float64_scale_k()
        return left_witness._matmul_priv_int64_lattice_agg(right_witness)._descale_int64_to_float64(
            int(left_scale) + int(right_scale)
        )

    def __matmul__(self, other: object) -> Any:
        if isinstance(other, PrivNDArray):
            if isinstance(self.domain, ndDomainInt64) and isinstance(other.domain, ndDomainInt64):
                if _common_matmul_norm_bounds(self.domain, other.domain) is None:
                    raise DomainUnboundedError(
                        "PrivNDArray private matmul requires a common declared L1 or L2 bound"
                    )
                return self._matmul_priv_int64_lattice_agg(other)
            if isinstance(self.domain, ndDomainFloat64) and isinstance(other.domain, ndDomainFloat64):
                direct = self._matmul_priv_lattice_float64_direct(other)
                if direct is not None:
                    return direct
                common = _common_matmul_norm_bounds(self.domain, other.domain)
                if common is None:
                    raise DomainUnboundedError(
                        "PrivNDArray private matmul requires a common declared L1 or L2 bound"
                    )
                ord, Cx_raw, Cy_raw = common
                Cx = float(Cx_raw)
                Cy = float(Cy_raw)
                k = self._matmul_lattice_quantize_k(self, other, Cx, Cy, ord)
                qx, kx = self._quantize_norm_clip_for_lattice_matmul(Cx, k, ord)
                qy, ky = other._quantize_norm_clip_for_lattice_matmul(Cy, k, ord)
                return qx._matmul_priv_int64_lattice_agg(qy)._descale_int64_to_float64(int(kx) + int(ky))
            raise DomainMismatchError("PrivNDArray @ PrivNDArray requires matching int64 or float64 domains")
        if not isinstance(self.domain, ndDomainFloat64):
            raise DomainMismatchError("PrivNDArray @ public matrix currently requires float64 domain")
        return self._materialize_lattice_float64_if_needed()._matmul_float_nd(_float64_public_matrix(other))

    def __gt__(self, other: object) -> "PrivNDArray":
        if not isinstance(self.domain, ndDomainFloat64):
            raise DomainMismatchError("PrivNDArray > scalar currently requires float64 domain")
        return self._materialize_lattice_float64_if_needed()._gt_const_float_nd(_float_scalar_const(other))


def _floatRecordL1Bound_q(x):
    match x:
        case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
            _ret = l1_q
        case ndDomainInt64(linf_q, l1_q, l2_q):
            _ret = none()
        case ndDomainUInt64(linf_q):
            _ret = none()
    return _ret


def _floatRecordL2Bound_q(x):
    match x:
        case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
            _ret = l2_q
        case ndDomainInt64(linf_q, l1_q, l2_q):
            _ret = none()
        case ndDomainUInt64(linf_q):
            _ret = none()
    return _ret


def _floatRecordLinfBound_q(x):
    match x:
        case ndDomainFloat64(finite, linf_q, l1_q, l2_q):
            _ret = linf_q
        case ndDomainInt64(linf_q, l1_q, l2_q):
            _ret = none()
        case ndDomainUInt64(linf_q):
            _ret = none()
    return _ret


def _floatRecordsFinite(x):
    match x:
        case ndDomainFloat64(fin, linf_q, l1_q, l2_q):
            _ret = fin
        case ndDomainInt64(linf_q, l1_q, l2_q):
            _ret = False
        case ndDomainUInt64(linf_q):
            _ret = False
    return _ret


def _rowFloorSqrtIntCandidateOk(rows, cand):
    zero = np.full_like(np.asarray(cand), 0, dtype='int64')
    nonneg = (np.asarray(zero) <= np.asarray(cand))
    denom = np.maximum(np.asarray(cand), 1)
    lower = (np.asarray(cand) <= np.asarray(_pj_eval_context(np.errstate(over='ignore', invalid='ignore', divide='ignore'), (lambda : np.floor_divide(np.asarray(rows), np.asarray(denom), out=np.zeros_like(np.asarray(rows), dtype='int64'), where=(np.asarray(denom) != 0))))))
    next = (np.asarray(cand) + 1)
    upper = (np.asarray(_pj_eval_context(np.errstate(over='ignore', invalid='ignore', divide='ignore'), (lambda : np.floor_divide(np.asarray(rows), np.asarray(next), out=np.zeros_like(np.asarray(rows), dtype='int64'), where=(np.asarray(next) != 0))))) < np.asarray(next))
    _ret = np.logical_and(np.asarray(nonneg), np.asarray(np.logical_and(np.asarray(lower), np.asarray(upper))))
    return _ret


def _rowFloorSqrtIntExec(rows):
    nonneg = np.maximum(np.asarray(rows), 0)
    asFloat = np.asarray(nonneg).astype('float64')
    seed = np.asarray(np.floor(np.sqrt(np.asarray(asFloat)))).astype('int64')
    base = np.maximum(np.asarray((np.asarray(seed) - 1)), 0)
    cand0 = base
    cand1 = (np.asarray(base) + 1)
    cand2 = (np.asarray(base) + 2)
    ok0 = _rowFloorSqrtIntCandidateOk(rows, cand0)
    ok1 = _rowFloorSqrtIntCandidateOk(rows, cand1)
    ok2 = _rowFloorSqrtIntCandidateOk(rows, cand2)
    okAny = np.logical_or(np.asarray(ok0), np.asarray(np.logical_or(np.asarray(ok1), np.asarray(ok2))))
    if np.asarray(okAny).all().item():
        _ret = np.where(np.asarray(ok0), np.asarray(cand0), np.asarray(np.where(np.asarray(ok1), np.asarray(cand1), np.asarray(cand2))))
    else:
        _ret = np.where(np.asarray(ok0), np.asarray(cand0), np.asarray(np.where(np.asarray(ok1), np.asarray(cand1), np.asarray(np.where(np.asarray(ok2), np.asarray(cand2), np.asarray(_rowFloorSqrtIntExecFallback(rows)))))))
    return _ret


def _rowFloorSqrtIntExecFallback(rows):
    lo0 = np.full_like(np.asarray(rows), 0, dtype='int64')
    hi0 = np.full_like(np.asarray(rows), 4294967295, dtype='int64')
    lo1 = _rowFloorSqrtIntExecStepLo(rows, lo0, hi0)
    hi1 = _rowFloorSqrtIntExecStepHi(rows, lo0, hi0)
    lo2 = _rowFloorSqrtIntExecStepLo(rows, lo1, hi1)
    hi2 = _rowFloorSqrtIntExecStepHi(rows, lo1, hi1)
    lo3 = _rowFloorSqrtIntExecStepLo(rows, lo2, hi2)
    hi3 = _rowFloorSqrtIntExecStepHi(rows, lo2, hi2)
    lo4 = _rowFloorSqrtIntExecStepLo(rows, lo3, hi3)
    hi4 = _rowFloorSqrtIntExecStepHi(rows, lo3, hi3)
    lo5 = _rowFloorSqrtIntExecStepLo(rows, lo4, hi4)
    hi5 = _rowFloorSqrtIntExecStepHi(rows, lo4, hi4)
    lo6 = _rowFloorSqrtIntExecStepLo(rows, lo5, hi5)
    hi6 = _rowFloorSqrtIntExecStepHi(rows, lo5, hi5)
    lo7 = _rowFloorSqrtIntExecStepLo(rows, lo6, hi6)
    hi7 = _rowFloorSqrtIntExecStepHi(rows, lo6, hi6)
    lo8 = _rowFloorSqrtIntExecStepLo(rows, lo7, hi7)
    hi8 = _rowFloorSqrtIntExecStepHi(rows, lo7, hi7)
    lo9 = _rowFloorSqrtIntExecStepLo(rows, lo8, hi8)
    hi9 = _rowFloorSqrtIntExecStepHi(rows, lo8, hi8)
    lo10 = _rowFloorSqrtIntExecStepLo(rows, lo9, hi9)
    hi10 = _rowFloorSqrtIntExecStepHi(rows, lo9, hi9)
    lo11 = _rowFloorSqrtIntExecStepLo(rows, lo10, hi10)
    hi11 = _rowFloorSqrtIntExecStepHi(rows, lo10, hi10)
    lo12 = _rowFloorSqrtIntExecStepLo(rows, lo11, hi11)
    hi12 = _rowFloorSqrtIntExecStepHi(rows, lo11, hi11)
    lo13 = _rowFloorSqrtIntExecStepLo(rows, lo12, hi12)
    hi13 = _rowFloorSqrtIntExecStepHi(rows, lo12, hi12)
    lo14 = _rowFloorSqrtIntExecStepLo(rows, lo13, hi13)
    hi14 = _rowFloorSqrtIntExecStepHi(rows, lo13, hi13)
    lo15 = _rowFloorSqrtIntExecStepLo(rows, lo14, hi14)
    hi15 = _rowFloorSqrtIntExecStepHi(rows, lo14, hi14)
    lo16 = _rowFloorSqrtIntExecStepLo(rows, lo15, hi15)
    hi16 = _rowFloorSqrtIntExecStepHi(rows, lo15, hi15)
    lo17 = _rowFloorSqrtIntExecStepLo(rows, lo16, hi16)
    hi17 = _rowFloorSqrtIntExecStepHi(rows, lo16, hi16)
    lo18 = _rowFloorSqrtIntExecStepLo(rows, lo17, hi17)
    hi18 = _rowFloorSqrtIntExecStepHi(rows, lo17, hi17)
    lo19 = _rowFloorSqrtIntExecStepLo(rows, lo18, hi18)
    hi19 = _rowFloorSqrtIntExecStepHi(rows, lo18, hi18)
    lo20 = _rowFloorSqrtIntExecStepLo(rows, lo19, hi19)
    hi20 = _rowFloorSqrtIntExecStepHi(rows, lo19, hi19)
    lo21 = _rowFloorSqrtIntExecStepLo(rows, lo20, hi20)
    hi21 = _rowFloorSqrtIntExecStepHi(rows, lo20, hi20)
    lo22 = _rowFloorSqrtIntExecStepLo(rows, lo21, hi21)
    hi22 = _rowFloorSqrtIntExecStepHi(rows, lo21, hi21)
    lo23 = _rowFloorSqrtIntExecStepLo(rows, lo22, hi22)
    hi23 = _rowFloorSqrtIntExecStepHi(rows, lo22, hi22)
    lo24 = _rowFloorSqrtIntExecStepLo(rows, lo23, hi23)
    hi24 = _rowFloorSqrtIntExecStepHi(rows, lo23, hi23)
    lo25 = _rowFloorSqrtIntExecStepLo(rows, lo24, hi24)
    hi25 = _rowFloorSqrtIntExecStepHi(rows, lo24, hi24)
    lo26 = _rowFloorSqrtIntExecStepLo(rows, lo25, hi25)
    hi26 = _rowFloorSqrtIntExecStepHi(rows, lo25, hi25)
    lo27 = _rowFloorSqrtIntExecStepLo(rows, lo26, hi26)
    hi27 = _rowFloorSqrtIntExecStepHi(rows, lo26, hi26)
    lo28 = _rowFloorSqrtIntExecStepLo(rows, lo27, hi27)
    hi28 = _rowFloorSqrtIntExecStepHi(rows, lo27, hi27)
    lo29 = _rowFloorSqrtIntExecStepLo(rows, lo28, hi28)
    hi29 = _rowFloorSqrtIntExecStepHi(rows, lo28, hi28)
    lo30 = _rowFloorSqrtIntExecStepLo(rows, lo29, hi29)
    hi30 = _rowFloorSqrtIntExecStepHi(rows, lo29, hi29)
    lo31 = _rowFloorSqrtIntExecStepLo(rows, lo30, hi30)
    hi31 = _rowFloorSqrtIntExecStepHi(rows, lo30, hi30)
    lo32 = _rowFloorSqrtIntExecStepLo(rows, lo31, hi31)
    _ret = lo32
    return _ret


def _rowFloorSqrtIntExecStepHi(rows, lo, hi):
    mid = _pj_eval_context(np.errstate(over='ignore', invalid='ignore', divide='ignore'), (lambda : np.floor_divide(np.asarray((np.asarray((np.asarray(lo) + np.asarray(hi))) + 1)), 2, out=np.zeros_like(np.asarray((np.asarray((np.asarray(lo) + np.asarray(hi))) + 1)), dtype='int64'), where=(2 != 0))))
    ok = (np.asarray(mid) <= np.asarray(_pj_eval_context(np.errstate(over='ignore', invalid='ignore', divide='ignore'), (lambda : np.floor_divide(np.asarray(rows), np.asarray(mid), out=np.zeros_like(np.asarray(rows), dtype='int64'), where=(np.asarray(mid) != 0))))))
    _ret = np.where(np.asarray(ok), np.asarray(hi), np.asarray((np.asarray(mid) - 1)))
    return _ret


def _rowFloorSqrtIntExecStepLo(rows, lo, hi):
    mid = _pj_eval_context(np.errstate(over='ignore', invalid='ignore', divide='ignore'), (lambda : np.floor_divide(np.asarray((np.asarray((np.asarray(lo) + np.asarray(hi))) + 1)), 2, out=np.zeros_like(np.asarray((np.asarray((np.asarray(lo) + np.asarray(hi))) + 1)), dtype='int64'), where=(2 != 0))))
    ok = (np.asarray(mid) <= np.asarray(_pj_eval_context(np.errstate(over='ignore', invalid='ignore', divide='ignore'), (lambda : np.floor_divide(np.asarray(rows), np.asarray(mid), out=np.zeros_like(np.asarray(rows), dtype='int64'), where=(np.asarray(mid) != 0))))))
    _ret = np.where(np.asarray(ok), np.asarray(mid), np.asarray(lo))
    return _ret


def _budgetK(cap, base, w):
    bl = base.bit_length()
    if (cap <= bl):
        _ret = 0
    else:
        _ret = (0 if (w == 0) else (max((cap - bl), 0) // w))
    return _ret


def _clipFloatOutDomain(d, b):
    match d:
        case ndDomainFloat64(fin, linf_q, l1_q, l2_q):
            _ret = ndDomainFloat64(fin, some(b), none(), none())
        case ndDomainInt64(linf_q, l1_q, l2_q):
            _ret = ndDomainFloat64(False, some(b), none(), none())
        case ndDomainUInt64(linf_q):
            _ret = ndDomainFloat64(False, some(b), none(), none())
    return _ret


def _clipLatticeQuantizeKCandidateOk(B, lo, hi, k):
    qlo = int((lo * float((2 ** k))))
    qhi = int((hi * float((2 ** k))))
    _ret = ((_quantizeRangeGuardOk((-B), B, k) and _quantizeRangeGuardOk(lo, hi, k)) and _exactBinary64NatGuardOk(max(abs(qlo), abs(qhi))))
    return _ret


def _clipLatticeQuantizeKOption(v, lo, hi):
    match _quantizeNDArrayParams_q(v):
        case none():
            _ret = none()
        case some(p):
            k0 = min(_quantizeAutoK(p[0], p[1], p[2], p[3], p[4]), 52)
            candidates = [k for k in [max((k0 - i), 0) for i in list(range((k0 + 1)))] if _clipLatticeQuantizeKCandidateOk(p[0], lo, hi, k)]
            _ret = (some(candidates[0]) if (len(candidates) > 0) else none())
    return _ret


def _descaleNDArrayFloat64Domain(k, linf, l1, l2):
    _ret = ndDomainFloat64(False, ((lambda _m0: (((lambda : none()))() if isinstance(_m0, none) else ((lambda n: some((float(n) * (2.0 ** (-int(k)))))))(_m0.payload))))(linf), ((lambda _m0: (((lambda : none()))() if isinstance(_m0, none) else ((lambda n: some((float(n) * (2.0 ** (-int(k)))))))(_m0.payload))))(l1), ((lambda _m0: (((lambda : none()))() if isinstance(_m0, none) else ((lambda n: some((float(n) * (2.0 ** (-int(k)))))))(_m0.payload))))(l2))
    return _ret


def _exactBinary64NatGuardOk(n):
    if (n <= 9007199254740992):
        _ret = True
    else:
        _ret = False
    return _ret


def _floatCeilMagNat(B):
    c = max(int(int(np.ceil(abs(B)))), 0)
    if (c == 0):
        _ret = 1
    else:
        _ret = c
    return _ret


def _int64NatGuardOk(n):
    if (n <= abs(9223372036854775807)):
        _ret = True
    else:
        _ret = False
    return _ret


def _matMulFloatParams_q(v, w):
    match v._pshape:
        case [record(), shapeFixed(D)]:
            match w.shape:
                case [d0, M]:
                    if (d0 == D):
                        _ret = some((D, M))
                    else:
                        _ret = none()
                case x:
                    _ret = none()
        case x:
            _ret = none()
    return _ret


def _matMulInt64LatticeAggErrorKind(left, right):
    match (left._pshape, right._pshape):
        case ([shapeFixed(n), record()], [record(), shapeFixed(n_2)]):
            match (left._maxRecords, right._maxRecords):
                case (some(Nl), some(Nr)):
                    match _matMulInt64LatticeCommonNorm_q(left._domain, right._domain):
                        case some(norm):
                            N = min(Nl, Nr)
                            cell = (norm[0] * norm[1])
                            if ((N * cell) <= abs(9223372036854775807)):
                                if ((N * cell) <= 9007199254740992):
                                    if (left._align == right._align):
                                        _ret = DomainMismatchError()
                                    else:
                                        _ret = AlignmentMismatchError()
                                else:
                                    _ret = DomainUnboundedError()
                            else:
                                _ret = DomainUnboundedError()
                        case none():
                            _ret = DomainUnboundedError()
                case (x, x_2):
                    _ret = DomainUnboundedError()
        case (x, x_2):
            _ret = ShapeMismatchError()
    return _ret


def _matMulInt64LatticeAggParams_q(left, right):
    match (left._pshape, right._pshape, left._maxRecords, right._maxRecords):
        case ([shapeFixed(D), record()], [record(), shapeFixed(M)], some(Nl), some(Nr)):
            match _matMulInt64LatticeCommonNorm_q(left._domain, right._domain):
                case some(norm):
                    N = min(Nl, Nr)
                    cell = (norm[0] * norm[1])
                    if ((N * cell) <= abs(9223372036854775807)):
                        if ((N * cell) <= 9007199254740992):
                            if (left._align == right._align):
                                _ret = some((D, M, norm[0], norm[1], N, norm[2]))
                            else:
                                _ret = none()
                        else:
                            _ret = none()
                    else:
                        _ret = none()
                case none():
                    _ret = none()
        case (x, x_2, x_3, x_4):
            _ret = none()
    return _ret


def _matMulInt64LatticeCommonNorm_q(left, right):
    match (left, right):
        case (ndDomainInt64(linf_q, l1_q, some(Cx)), ndDomainInt64(linf_q_2, l1_q_2, some(Cy))):
            _ret = some((Cx, Cy, True))
        case (ndDomainInt64(linf_q, some(Cx), l2_q), ndDomainInt64(linf_q_2, some(Cy), l2_q_2)):
            _ret = some((Cx, Cy, False))
        case (x, x_2):
            _ret = none()
    return _ret


def _normClipNativeParams_q(v):
    match v._pshape:
        case [record(), shapeFixed(D)]:
            match v._domain:
                case ndDomainInt64(some(B), l1_q, l2_q):
                    _ret = some((B, D))
                case x:
                    _ret = none()
        case x:
            _ret = none()
    return _ret


def _normalizeInt64L1LatticeScaleKCandidateOk(B, D, N_q, k):
    radius = (2 ** k)
    _ret = ((((_int64NatGuardOk((D * B)) and _int64NatGuardOk((B * radius))) and _int64NatGuardOk(radius)) and _exactBinary64NatGuardOk(radius)) and ((lambda _m0: (((lambda N: _exactBinary64NatGuardOk((N * radius))))(_m0.payload) if isinstance(_m0, some) else ((lambda : True))())))(N_q))
    return _ret


def _normalizeInt64L1LatticeScaleKOption(v):
    match _normClipNativeParams_q(v):
        case none():
            _ret = none()
        case some(p):
            candidates = [k for k in [max((52 - i), 0) for i in list(range((52 + 1)))] if _normalizeInt64L1LatticeScaleKCandidateOk(p[0], p[1], v._maxRecords, k)]
            _ret = (some(candidates[0]) if (len(candidates) > 0) else none())
    return _ret


def _normalizeInt64LatticeScaleKCandidateOk(B, D, N_q, k):
    radius = (2 ** k)
    _ret = ((((((_int64NatGuardOk(((D * B) * B)) and _int64NatGuardOk((B * radius))) and _int64NatGuardOk((radius * radius))) and _int64NatGuardOk(((D * radius) * radius))) and _int64NatGuardOk(radius)) and _exactBinary64NatGuardOk(radius)) and ((lambda _m0: (((lambda N: _exactBinary64NatGuardOk(((N * radius) * radius))))(_m0.payload) if isinstance(_m0, some) else ((lambda : True))())))(N_q))
    return _ret


def _normalizeInt64LatticeScaleKOption(v):
    match _normClipNativeParams_q(v):
        case none():
            _ret = none()
        case some(p):
            candidates = [k for k in [max((52 - i), 0) for i in list(range((52 + 1)))] if _normalizeInt64LatticeScaleKCandidateOk(p[0], p[1], v._maxRecords, k)]
            _ret = (some(candidates[0]) if (len(candidates) > 0) else none())
    return _ret


def _normalizeL1LatticeQuantizeKCandidateOk(B, D, k):
    cellBound = max(abs(int(((-B) * float((2 ** k))))), abs(int((B * float((2 ** k))))))
    radius = (2 ** k)
    _ret = (((_quantizeRangeGuardOk((-B), B, k) and _int64NatGuardOk((D * cellBound))) and _int64NatGuardOk((cellBound * radius))) and _int64NatGuardOk(radius))
    return _ret


def _normalizeL1LatticeQuantizeKOption(v):
    match _quantizeNDArrayParams_q(v):
        case none():
            _ret = none()
        case some(p):
            k0 = min(_quantizeAutoK(p[0], p[1], p[2], p[3], p[4]), 52)
            candidates = [k for k in [max((k0 - i), 0) for i in list(range((k0 + 1)))] if _normalizeL1LatticeQuantizeKCandidateOk(p[0], p[2], k)]
            _ret = (some(candidates[0]) if (len(candidates) > 0) else none())
    return _ret


def _normalizeLatticeQuantizeKCandidateOk(B, D, k):
    cellBound = max(abs(int(((-B) * float((2 ** k))))), abs(int((B * float((2 ** k))))))
    radius = (2 ** k)
    _ret = (((((_quantizeRangeGuardOk((-B), B, k) and _int64NatGuardOk(((D * cellBound) * cellBound))) and _int64NatGuardOk((cellBound * radius))) and _int64NatGuardOk((radius * radius))) and _int64NatGuardOk(((D * radius) * radius))) and _int64NatGuardOk(radius))
    return _ret


def _normalizeLatticeQuantizeKOption(v):
    match _quantizeNDArrayParams_q(v):
        case none():
            _ret = none()
        case some(p):
            k0 = min(_quantizeAutoK(p[0], p[1], p[2], p[3], p[4]), 52)
            candidates = [k for k in [max((k0 - i), 0) for i in list(range((k0 + 1)))] if _normalizeLatticeQuantizeKCandidateOk(p[0], p[2], k)]
            _ret = (some(candidates[0]) if (len(candidates) > 0) else none())
    return _ret


def _privDimToOptionInt(d):
    match d:
        case shapeFixed(n):
            _ret = some(n)
        case record():
            _ret = none()
    return _ret


def _quantizeAutoK(B, n, D, l1_q, l2_q):
    c = _floatCeilMagNat(B)
    k = _budgetK(52, (n * c), 1)
    match l1_q:
        case some(C1):
            k_2 = min(k, min(_budgetK(62, (D * c), 1), _budgetK(62, (c * _floatCeilMagNat(C1)), 2)))
        case none():
            k_2 = k
    match l2_q:
        case some(C2):
            k_3 = min(k_2, min(_budgetK(62, ((D * c) * c), 2), _budgetK(62, (c * _floatCeilMagNat(C2)), 2)))
        case none():
            k_3 = k_2
    _ret = k_3
    return _ret


def _quantizeNDArrayOutput(v, lo, hi, k, D, l1_q, l2_q):
    cellBound = max(abs(int((lo * float((2 ** k))))), abs(int((hi * float((2 ** k))))))
    _ret = PrivNDArray(storage=_pj_eval_context(np.errstate(over='ignore', invalid='ignore', divide='ignore'), (lambda : np.multiply(np.asarray(v._storage.value), float((2 ** k)), out=np.empty_like(np.asarray(v._storage.value), dtype='int64'), casting='unsafe'))).clip(int((lo * float((2 ** k)))), int((hi * float((2 ** k))))), pshape=v._pshape, align=v._align, bound=v._bound, domain=ndDomainInt64(some(cellBound), _quantizedDeclaredNormBound(D, cellBound, l1_q), _quantizedDeclaredNormBound(D, cellBound, l2_q)), maxRecords=v._maxRecords)
    return _ret


def _quantizeNDArrayParams_q(v):
    match v._pshape:
        case [record(), shapeFixed(D)]:
            match _floatRecordLinfBound_q(v._domain):
                case some(B):
                    if _floatRecordsFinite(v._domain):
                        match v._maxRecords:
                            case some(n):
                                _ret = some((B, n, D, _floatRecordL1Bound_q(v._domain), _floatRecordL2Bound_q(v._domain)))
                            case none():
                                _ret = none()
                    else:
                        _ret = none()
                case none():
                    _ret = none()
        case x:
            _ret = none()
    return _ret


def _quantizeRangeGuardOk(lo, hi, k):
    if ((((lo <= hi) and (math.isfinite(lo) and (math.isfinite(hi) and ((lo <= lo) and ((lo <= hi) and ((lo <= hi) and (hi <= hi))))))) and (int((lo * float((2 ** k)))) <= int((hi * float((2 ** k)))))) and (math.isfinite((lo * float((2 ** k)))) and (math.isfinite((hi * float((2 ** k)))) and (((-46116860184273879040e-1) <= (lo * float((2 ** k)))) and ((hi * float((2 ** k))) <= 46116860184273879040e-1))))):
        _ret = True
    else:
        _ret = False
    return _ret


def _quantizedDeclaredNormBound(D, cellBound, x):
    match x:
        case some(val):
            _ret = some((D * cellBound))
        case none():
            _ret = none()
    return _ret


def _recordAxisIdxFlat(ps):
    _ret = next((some(_i) for _i, _x in enumerate(ps) if ((lambda d: ((lambda _m0: (((lambda : True))() if isinstance(_m0, record) else ((lambda x: False))(_m0))))(d)))(_x)), none())
    return _ret


def _sumRowsAggErrorKind(v):
    match (some(v._pshape[0]) if (len(v._pshape) > 0) else none()):
        case some(record()):
            match v._domain:
                case ndDomainInt64(linf_q, none(), l2_q):
                    _ret = DomainUnboundedError()
                case x:
                    _ret = DomainMismatchError()
        case x:
            _ret = ShapeMismatchError()
    return _ret


def _sumRowsAggL2ErrorKind(v):
    match (some(v._pshape[0]) if (len(v._pshape) > 0) else none()):
        case some(record()):
            match v._domain:
                case ndDomainInt64(linf_q, l1_q, none()):
                    _ret = DomainUnboundedError()
                case x:
                    _ret = DomainMismatchError()
        case x:
            _ret = ShapeMismatchError()
    return _ret


def _sumRowsAggL2Params_q(v):
    match ((some(v._pshape[0]) if (len(v._pshape) > 0) else none()), v._maxRecords):
        case (some(record()), some(N)):
            match v._domain:
                case ndDomainInt64(linf_q, l1_q, some(bound)):
                    if (bound == 0):
                        _ret = none()
                    else:
                        if ((N * bound) <= abs(9223372036854775807)):
                            _ret = some(((v._pshape[1:] if (len(v._pshape) > 0) else []), max((bound - 1), 0), N))
                        else:
                            _ret = none()
                case x:
                    _ret = none()
        case (x, x_2):
            _ret = none()
    return _ret


def _sumRowsAggParams_q(v):
    match ((some(v._pshape[0]) if (len(v._pshape) > 0) else none()), v._maxRecords):
        case (some(record()), some(N)):
            match v._domain:
                case ndDomainInt64(linf_q, some(bound), l2_q):
                    if (bound == 0):
                        _ret = none()
                    else:
                        if ((N * bound) <= abs(9223372036854775807)):
                            _ret = some(((v._pshape[1:] if (len(v._pshape) > 0) else []), max((bound - 1), 0), N))
                        else:
                            _ret = none()
                case x:
                    _ret = none()
        case (x, x_2):
            _ret = none()
    return _ret
