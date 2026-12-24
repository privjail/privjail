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

from dataclasses import dataclass
import math
from numbers import Integral
from typing import Any, Literal

import numpy as np

from ..runtime import none, some


class DomainError(ValueError):
    pass


ValueKindName = Literal["int64", "uint64", "bool", "float64"]
OptionBound = int | float | some[int] | some[float] | none | None


def _normalize_option(value: OptionBound) -> some[Any] | none:
    if isinstance(value, some):
        return value
    if isinstance(value, none):
        return value
    if value is None:
        return none()
    return some(value)


def _option_payload(value: OptionBound) -> int | float | None:
    if isinstance(value, some):
        return value.payload
    if isinstance(value, none):
        return None
    return value


def _normalize_nat(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a nonnegative int")
    out = int(value)
    if out < 0:
        raise ValueError(f"{name} must be a nonnegative int")
    return out


def _normalize_nat_option(
    name: str, value: int | some[int] | none | None
) -> some[int] | none:
    opt = _normalize_option(value)
    if isinstance(opt, some):
        return some(_normalize_nat(name, opt.payload))
    return opt


@dataclass(frozen=True)
class ndDomainInt64:
    linf: int | some[int] | none | None = None
    l1: int | some[int] | none | None = None
    l2: int | some[int] | none | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "linf", _normalize_option(self.linf))
        object.__setattr__(self, "l1", _normalize_option(self.l1))
        object.__setattr__(self, "l2", _normalize_option(self.l2))

    @property
    def kind(self) -> ValueKindName:
        return "int64"


@dataclass(frozen=True)
class ndFloat64LatticeProvenance:
    """Public metadata for an exact dyadic float64 view of an int64 witness.

    `k` is the descale factor. The optional integer bounds describe the
    witness row before descale; consumers that need proof-carrying facts
    must explicitly opt into this metadata.
    """

    k: int
    linf: int | some[int] | none | None = None
    l1: int | some[int] | none | None = None
    l2: int | some[int] | none | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "k", _normalize_nat("k", self.k))
        object.__setattr__(self, "linf", _normalize_nat_option("linf", self.linf))
        object.__setattr__(self, "l1", _normalize_nat_option("l1", self.l1))
        object.__setattr__(self, "l2", _normalize_nat_option("l2", self.l2))


@dataclass(frozen=True)
class ndDomainFloat64:
    __match_args__ = ("finite", "linf", "l1", "l2")

    finite: bool = False
    linf: float | some[float] | none | None = None
    l1: float | some[float] | none | None = None
    l2: float | some[float] | none | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "linf", _normalize_option(self.linf))
        object.__setattr__(self, "l1", _normalize_option(self.l1))
        object.__setattr__(self, "l2", _normalize_option(self.l2))

    @property
    def kind(self) -> ValueKindName:
        return "float64"


@dataclass(frozen=True)
class ndDomainUInt64:
    linf: int | some[int] | none | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "linf", _normalize_option(self.linf))

    @property
    def kind(self) -> ValueKindName:
        return "uint64"


def numpy_dtype_kind(dtype: np.dtype[Any]) -> ValueKindName:
    dtype = np.dtype(dtype)
    if dtype == np.dtype("int64"):
        return "int64"
    if dtype == np.dtype("uint64"):
        return "uint64"
    if dtype == np.dtype("float64"):
        return "float64"
    raise DomainError(f"unsupported ndarray dtype: {dtype}")


def _exact_int_record_norms(
    value: np.ndarray[Any, Any], record_axis: int
) -> tuple[list[int], list[int]]:
    if not 0 <= record_axis < value.ndim:
        raise DomainError("record axis is outside the ndarray rank")
    moved = np.moveaxis(value, record_axis, 0)
    records = moved.reshape((value.shape[record_axis], math.prod(moved.shape[1:])))
    l1_norms: list[int] = []
    l2_squares: list[int] = []
    for record_value in records:
        cells = (int(cell) for cell in record_value)
        abs_cells = [abs(cell) for cell in cells]
        l1_norms.append(sum(abs_cells))
        l2_squares.append(sum(cell * cell for cell in abs_cells))
    return l1_norms, l2_squares


def check_ndarray_domain(
    value: np.ndarray[Any, Any],
    domain: Any,
    *,
    record_axis: int | None = None,
) -> None:
    actual = numpy_dtype_kind(value.dtype)
    expected = getattr(domain, "kind", None)
    if actual != expected:
        raise DomainError(f"dtype/domain mismatch: value is {actual}, domain is {expected}")
    if isinstance(domain, ndDomainFloat64) and domain.finite and not np.isfinite(value).all():
        raise DomainError("float64 ndarray contains NaN or infinite values")
    if isinstance(domain, ndDomainInt64):
        linf = _option_payload(domain.linf)
        if linf is not None and linf < 2**63:
            # Comparing extrema avoids both Python-per-cell iteration and
            # np.abs(INT64_MIN), whose int64 result overflows back to itself.
            if value.min(initial=0) < -linf or value.max(initial=0) > linf:
                raise DomainError("int64 ndarray violates linf domain")
        l1 = _option_payload(domain.l1)
        l2 = _option_payload(domain.l2)
        if (l1 is not None or l2 is not None) and record_axis is None:
            raise DomainError("int64 l1/l2 domain validation requires a record axis")
        if record_axis is not None and (l1 is not None or l2 is not None):
            l1_norms, l2_squares = _exact_int_record_norms(value, record_axis)
            if l1 is not None and any(norm > l1 for norm in l1_norms):
                raise DomainError("int64 ndarray violates per-record l1 domain")
            if l2 is not None and any(square > l2 * l2 for square in l2_squares):
                raise DomainError("int64 ndarray violates per-record l2 domain")
    if isinstance(domain, ndDomainUInt64):
        linf = _option_payload(domain.linf)
        if linf is not None and value.max(initial=0) > linf:
            raise DomainError("uint64 ndarray violates linf domain")
