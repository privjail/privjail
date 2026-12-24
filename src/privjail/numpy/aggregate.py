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
from typing import Any, Sequence

import egrpc
import numpy as np

from ..accountant import Accountant, assign_accountant, init_accountant, post_rule_inherit_accountant
from ..pandas.aggregate import (
    AggBound,
    aggScalarDyadic,
    aggScalarFloat64,
    aggScalarNat,
    flat,
)
from ..runtime import (
    DomainMismatchError,
    DomainUnboundedError,
    ShapeMismatchError,
    error,
    none,
    ok,
    some,
)
from ..runtime import eval_context as _pj_eval_context
from ..scalar import PrivFloat
from .domain import ndDomainFloat64, ndDomainInt64, ndDomainUInt64

NDArrayDomain = ndDomainInt64 | ndDomainFloat64 | ndDomainUInt64
_INT64_MAX = (1 << 63) - 1
_PUBLIC_RESIDUAL_MAX_SCALE_K = 20


def _linf_bound_from_single_int64_domain(domain: Sequence[Any]) -> int:
    match list(domain):
        case [ndDomainInt64(some(linf), _l1, _l2)]:
            return int(linf)
        case [ndDomainInt64(none(), _l1, _l2)]:
            raise DomainUnboundedError("x - public requires an int64 linf domain bound")
        case [ndDomainInt64(_linf, _l1, _l2)]:
            raise DomainUnboundedError("x - public requires an int64 linf domain bound")
        case [_]:
            raise DomainMismatchError("x - public requires a flat int64 aggregate")
        case _:
            raise DomainMismatchError("x - public requires a single flat aggregate domain")


def _broadcast_public_residual(public: object, shape: Sequence[int]) -> np.ndarray[Any, Any]:
    shape_tuple = tuple(int(dim) for dim in shape)
    try:
        arr = np.broadcast_to(np.asarray(public, dtype=np.float64), shape_tuple)
    except ValueError as exc:
        raise ValueError("public residual shape does not match the private aggregate shape") from exc
    arr = np.asarray(arr, dtype=np.float64).reshape(-1)
    if not bool(np.isfinite(arr).all()):
        raise ValueError("public residual must be finite")
    return arr


def _quantize_public_residual(
    public: object,
    *,
    shape: Sequence[int],
    private_linf: int,
) -> tuple[list[int], int, int]:
    """Quantize a public residual vector for the verified fixed-point rule."""

    arr = _broadcast_public_residual(public, shape)
    private_linf = int(private_linf)
    for k in range(_PUBLIC_RESIDUAL_MAX_SCALE_K, -1, -1):
        scale = 1 << k
        scaled = np.rint(arr * float(scale))
        if not bool(np.isfinite(scaled).all()):
            continue
        estimate = [int(v) for v in scaled]
        public_linf = max((abs(v) for v in estimate), default=0)
        if scale * private_linf + public_linf <= _INT64_MAX:
            return estimate, k, public_linf
    raise OverflowError("public residual is too large for the verified int64 rule")


@egrpc.remoteclass
class PrivAggNDArray:
    # Verified methods generated from Lean are inserted here by
    # privjail-lean/extract_privjail_python.lean.

    # auto-generated from `PrivJail.aggNDArrayShapeRule` (template `@privjail: def_property`)
    @egrpc.property
    def shape(self) -> list[int]:
        return self._shape

    # auto-generated from `PrivJail.aggNDArrayLayoutRule` (template `@privjail: def_property`)
    @egrpc.property
    def layout(self) -> flat:
        return self._layout

    # auto-generated from `PrivJail.aggNDArrayDomainRule` (template `@privjail: def_property`)
    @egrpc.property
    def domain(self) -> list[NDArrayDomain]:
        return self._domain

    # auto-generated from `PrivJail.aggNDArrayBoundRule` (template `@privjail: def_property`)
    @egrpc.property
    def bound(self) -> list[AggBound]:
        return self._bound

    # auto-generated from `PrivJail.descaleInt64ToFloat64AggNDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _descale_int64_to_float64(self, x1: int) -> PrivAggNDArray:
        def __rule():
            v = self
            kI = x1
            if (0 <= kI):
                k = max(int(kI), 0)
                match v._domain:
                    case [ndDomainInt64(linf_q, l1_q, l2_q), *tail]:
                        match v._domain:
                            case [ndDomainInt64(some(linfC), l1_q_2, l2_q_2), *tail_2]:
                                if (linfC <= 9007199254740992):
                                    _t2 = some(linfC)
                                else:
                                    _t2 = none()
                            case x:
                                _t2 = none()
                        match _t2:
                            case some(val):
                                if (k <= 52):
                                    match v._bound:
                                        case [b, *tail_2]:
                                            match b.l1:
                                                case none():
                                                    _t2_d = ok(none())
                                                case some(aggScalarNat(n)):
                                                    B = (float(n) * (2.0 ** (-int(k))))
                                                    if (math.isfinite(B) and (0e-1 <= B)):
                                                        _t2_d = ok(some(aggScalarDyadic(n, k)))
                                                    else:
                                                        _t2_d = error(DomainUnboundedError("descale: result Float bound not finite + nonneg"))
                                                case some(aggScalarFloat64(b_2)):
                                                    _t2_d = error(DomainUnboundedError("descale: float bound on int64 input not supported"))
                                                case some(aggScalarDyadic(n, k_2)):
                                                    _t2_d = error(DomainUnboundedError("descale: dyadic bound on int64 input not supported"))
                                            match _t2_d:
                                                case error(e):
                                                    _t2 = error(e)
                                                case ok(l1_p):
                                                    match b.l2:
                                                        case none():
                                                            _t2_d = ok(none())
                                                        case some(aggScalarNat(n)):
                                                            B = (float(n) * (2.0 ** (-int(k))))
                                                            if (math.isfinite(B) and (0e-1 <= B)):
                                                                _t2_d = ok(some(aggScalarDyadic(n, k)))
                                                            else:
                                                                _t2_d = error(DomainUnboundedError("descale: result Float bound not finite + nonneg"))
                                                        case some(aggScalarFloat64(b_2)):
                                                            _t2_d = error(DomainUnboundedError("descale: float bound on int64 input not supported"))
                                                        case some(aggScalarDyadic(n, k_2)):
                                                            _t2_d = error(DomainUnboundedError("descale: dyadic bound on int64 input not supported"))
                                                    match _t2_d:
                                                        case error(e):
                                                            _t2 = error(e)
                                                        case ok(l2_p):
                                                            _t2 = ok(AggBound(l0=none(), l1=l1_p, linf=none(), l2=l2_p))
                                            match _t2:
                                                case ok(bDescaled):
                                                    return PrivAggNDArray(value=_pj_eval_context(np.errstate(over='ignore', invalid='ignore', divide='ignore'), (lambda : (v._value.astype('float64') * (2.0 ** (-int(k)))))), shape=v._shape, layout=flat(), domain=[ndDomainFloat64(False, none(), none(), none())], bound=[bDescaled])
                                                case error(e):
                                                    raise e
                                        case []:
                                            raise ShapeMismatchError()
                                else:
                                    raise DomainUnboundedError("descale: scale k > 52 exceeds binary64 exact-scaling budget")
                            case none():
                                raise DomainUnboundedError("descale: domain lacks .int64 Linf bound ≤ 2^53")
                    case x:
                        raise DomainMismatchError()
            else:
                raise DomainUnboundedError("descale: scale k must be non-negative")
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.descaleInt64ToFloat64AggNDArrayRule", kind="method")

    # auto-generated from `PrivJail.reshapeInt64AggNDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _reshape_verified(self, x1: list[int]) -> PrivAggNDArray:
        def __rule():
            v = self
            newShape = x1
            if (math.prod(newShape) == math.prod(v._shape)):
                match v._layout:
                    case flat():
                        match v._domain:
                            case [ndDomainInt64(linf_q, l1_q, l2_q)]:
                                match v._bound:
                                    case [b]:
                                        return PrivAggNDArray(value=np.asarray(v._value).reshape(tuple(int(s) for s in newShape)), shape=newShape, layout=flat(), domain=[ndDomainInt64(linf_q, l1_q, l2_q)], bound=[b])
                                    case x:
                                        raise DomainMismatchError("reshape requires a flat int64 aggregate")
                            case x:
                                raise DomainMismatchError("reshape requires a flat int64 aggregate")
            else:
                raise ShapeMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.reshapeInt64AggNDArrayRule", kind="method")

    # auto-generated from `PrivJail.subScaledPublicAggNDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _sub_scaled_public(self, x1: list[int], x2: int, x3: int) -> PrivAggNDArray:
        def __rule():
            v = self
            estimate = x1
            k = x2
            E = x3
            if (len(estimate) == math.prod(v._shape)):
                if all(((abs(x) <= E) for x in estimate)):
                    match v._layout:
                        case flat():
                            match v._domain:
                                case [ndDomainInt64(some(C), l1_q, l2_q), *tail]:
                                    match v._bound:
                                        case [b, *tail_2]:
                                            match b.l1:
                                                case some(aggScalarNat(B)):
                                                    if (k <= 62):
                                                        if ((((2 ** k) * C) + E) <= abs(9223372036854775807)):
                                                            return PrivAggNDArray(value=((scaled := ((2 ** k) * v._value)), ((estimateVector := np.asarray(estimate, dtype='int64')), ((estimateArray := np.asarray(estimateVector).reshape(v._value.shape)), (scaled - estimateArray))[-1])[-1])[-1], shape=v._shape, layout=flat(), domain=[ndDomainInt64(none(), none(), none())], bound=[AggBound(l0=none(), l1=some(aggScalarDyadic(((2 ** k) * B), k)), linf=none(), l2=none())])
                                                        else:
                                                            raise ValueError("public residual scaling may overflow Int64")
                                                    else:
                                                        raise ValueError("public residual scale exponent exceeds native Int64")
                                                case x:
                                                    raise DomainUnboundedError()
                                        case x:
                                            raise DomainMismatchError()
                                case [ndDomainInt64(none(), l1_q, l2_q), *tail]:
                                    raise DomainUnboundedError("public residual requires an int64 linf domain bound")
                                case [head, *tail]:
                                    raise DomainMismatchError()
                                case x:
                                    raise ShapeMismatchError()
                else:
                    raise ValueError("public residual estimate exceeds declared public bound")
            else:
                raise ShapeMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1, x2, x3), rule="PrivJail.subScaledPublicAggNDArrayRule", kind="method")

    # auto-generated from `PrivJail.l1NormInt64AggNDArrayRule` (template `@privjail: def_method`)
    @egrpc.method
    def _l1_norm_int64(self) -> PrivFloat:
        def __rule():
            v = self
            match v._layout:
                case flat():
                    match v._domain:
                        case [ndDomainInt64(linf_q, l1_q, l2_q), *tail]:
                            match v._bound:
                                case [b, *tail_2]:
                                    match b.l1:
                                        case some(aggScalarNat(B)):
                                            return PrivFloat(valueInt=sum(abs(int(_x)) for _x in np.asarray(v._value, dtype='int64').flat), k=0, boundInt=B)
                                        case some(aggScalarDyadic(B, k)):
                                            return PrivFloat(valueInt=sum(abs(int(_x)) for _x in np.asarray(v._value, dtype='int64').flat), k=k, boundInt=B)
                                        case x:
                                            raise DomainUnboundedError()
                                case x:
                                    raise DomainMismatchError()
                        case [head, *tail]:
                            raise DomainMismatchError()
                        case x:
                            raise ShapeMismatchError()
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.l1NormInt64AggNDArrayRule", kind="method")

    def __init__(
        self,
        value: np.ndarray[Any, Any],
        shape: Sequence[int],
        layout: flat | type[flat],
        domain: Sequence[Any],
        bound: Sequence[AggBound],
        *,
        accountant: Accountant[Any] | None = None,
    ) -> None:
        if not isinstance(value, np.ndarray):
            raise TypeError("PrivAggNDArray raw value must be an np.ndarray")
        if layout is flat:
            layout = flat()
        if not isinstance(layout, flat):
            raise TypeError("PrivAggNDArray.layout must be flat()")
        value.setflags(write=False)
        self._value = value
        self._shape = [int(n) for n in shape]
        self._layout = layout
        self._domain = list(domain)
        self._bound = list(bound)
        init_accountant(self, accountant)

    @egrpc.property
    def accountant(self) -> Accountant[Any]:
        return self._accountant

    @accountant.setter
    def accountant(self, accountant: Accountant[Any]) -> None:
        assign_accountant(self, accountant)

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._value.dtype

    def reshape(self, *shape: object) -> "PrivAggNDArray":
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            raw_shape = shape[0]
        else:
            raw_shape = shape
        new_shape = [int(dim) for dim in raw_shape]
        if any(dim < 0 for dim in new_shape):
            raise ValueError("PrivAggNDArray.reshape requires explicit nonnegative dimensions")
        return self._reshape_verified(new_shape)

    def flatten(self) -> "PrivAggNDArray":
        return self.reshape(math.prod(int(dim) for dim in self.shape))

    def __sub__(self, other: object) -> "PrivAggNDArray":
        if isinstance(other, PrivAggNDArray):
            return NotImplemented
        shape = self.shape
        private_linf = _linf_bound_from_single_int64_domain(self.domain)
        estimate, k, public_linf = _quantize_public_residual(
            other,
            shape=shape,
            private_linf=private_linf,
        )
        return self._sub_scaled_public(estimate, k, public_linf)

    def __rsub__(self, other: object) -> object:
        if isinstance(other, PrivAggNDArray):
            return NotImplemented
        return NotImplemented

    def __getitem__(self, key: object) -> object:
        from .array import PrivNDArray, _gather_public_float

        if not isinstance(key, PrivNDArray):
            raise TypeError("PrivAggNDArray indexing currently requires PrivNDArray labels")
        if len(self.shape) < 1 or self.shape[0] <= 0:
            raise ValueError("PrivAggNDArray gather requires a nonempty public table")
        if not isinstance(key.domain, ndDomainUInt64):
            raise DomainMismatchError("PrivAggNDArray labels must be explicit uint64 PrivNDArray")
        linf = key.domain.linf
        if not isinstance(linf, some):
            raise DomainUnboundedError("PrivAggNDArray labels require a finite uint64 linf bound")
        if int(linf.payload) + 1 > int(self.shape[0]):
            raise DomainMismatchError("PrivAggNDArray labels may exceed the public table rows")
        raw_table = _lift_agg_to_public_float(self)
        return _gather_public_float(raw_table, key)

    def reveal(
        self,
        *,
        eps: float | None = None,
        delta: float | None = None,
        rho: float | None = None,
        scale: float | None = None,
        mech: str = "gaussian",
    ) -> np.ndarray[Any, Any]:
        from ..mechanism import _reveal_priv_agg_ndarray

        return _reveal_priv_agg_ndarray(
            self,
            eps=eps,
            delta=delta,
            rho=rho,
            scale=scale,
            mech=mech,
        )



# auto-generated from `PrivJail.publicFloat64NDArrayToZeroBoundAggNDArrayRule` (template `@privjail: def_function`)
@egrpc.function
def _lift_public_float_to_agg(x1: np.ndarray) -> PrivAggNDArray:
    raw = x1
    if (np.asarray(raw).size == math.prod(np.asarray(raw).shape)):
        return PrivAggNDArray(value=raw, shape=raw.shape, layout=flat(), domain=[ndDomainFloat64(False, none(), none(), none())], bound=[AggBound(l0=some(aggScalarNat(0)), l1=some(aggScalarNat(0)), linf=some(aggScalarNat(0)), l2=some(aggScalarNat(0)))])
    else:
        raise ShapeMismatchError()

# auto-generated from `PrivJail.zeroBoundAggNDArrayToPublicFloat64NDArrayRule` (template `@privjail: def_function`)
@egrpc.function
def _lift_agg_to_public_float(x1: PrivAggNDArray) -> np.ndarray:
    v = x1
    if ((lambda _m1: (((lambda b, tail: ((((((lambda x: ((lambda _m1: (((lambda n: (n == 0)))(_m1.n) if isinstance(_m1, aggScalarNat) else (((lambda b_2: (b_2 == 0e-1)))(_m1.b) if isinstance(_m1, aggScalarFloat64) else ((lambda n, k: (n == 0)))(_m1.n, _m1.k)))))(x)))(b.l0.payload) if isinstance(b.l0, some) else False) and (((lambda x: ((lambda _m1: (((lambda n: (n == 0)))(_m1.n) if isinstance(_m1, aggScalarNat) else (((lambda b_2: (b_2 == 0e-1)))(_m1.b) if isinstance(_m1, aggScalarFloat64) else ((lambda n, k: (n == 0)))(_m1.n, _m1.k)))))(x)))(b.l1.payload) if isinstance(b.l1, some) else False)) and (((lambda x: ((lambda _m1: (((lambda n: (n == 0)))(_m1.n) if isinstance(_m1, aggScalarNat) else (((lambda b_2: (b_2 == 0e-1)))(_m1.b) if isinstance(_m1, aggScalarFloat64) else ((lambda n, k: (n == 0)))(_m1.n, _m1.k)))))(x)))(b.linf.payload) if isinstance(b.linf, some) else False)) and (((lambda x: ((lambda _m1: (((lambda n: (n == 0)))(_m1.n) if isinstance(_m1, aggScalarNat) else (((lambda b_2: (b_2 == 0e-1)))(_m1.b) if isinstance(_m1, aggScalarFloat64) else ((lambda n, k: (n == 0)))(_m1.n, _m1.k)))))(x)))(b.l2.payload) if isinstance(b.l2, some) else False))))(_m1[0], _m1[1:]) if (len(_m1) >= 1) else ((lambda : False))())))(v._bound):
        match v._domain:
            case [ndDomainFloat64(finite, linf_q, l1_q, l2_q)]:
                return v._value
            case x:
                raise DomainMismatchError()
    else:
        raise DomainMismatchError()
