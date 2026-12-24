# Copyright 2025 TOYOTA MOTOR CORPORATION.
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
from typing import Any, get_origin

import numpy as _np
import numpy.typing as _npt
import egrpc

from ..runtime import none, some
from ..shape import record, shapeFixed
from .domain import (
    ndDomainFloat64,
    ndDomainInt64,
    ndDomainUInt64,
    ndFloat64LatticeProvenance,
)

egrpc.register_primitive_type(_np.integer, "int64")
egrpc.register_primitive_type(_np.floating, "double")

def _numpy_subtype_rule(type_hint1: Any, type_hint2: Any) -> bool | None:
    type_origin1 = get_origin(type_hint1)
    type_origin2 = get_origin(type_hint2)

    if type_origin1 is _np.integer and type_origin2 is None:
        return type_hint2 in (int, float)
    elif type_origin1 is _np.floating and type_origin2 is None:
        return type_hint2 is float
    elif type_origin1 is None and type_origin2 in (_np.integer, _np.floating):
        return False

    return None

egrpc.register_subtype_rule(_numpy_subtype_rule)


@egrpc.dataclass
class SomePayload:
    kind: str
    int_value: int
    float_value: float

    @classmethod
    def pack(cls, value: some[Any]) -> SomePayload:
        payload = value.payload
        if isinstance(payload, bool):
            payload = int(payload)
        if isinstance(payload, int):
            return cls(kind="int", int_value=int(payload), float_value=0.0)
        if isinstance(payload, float):
            return cls(kind="float", int_value=0, float_value=float(payload))
        raise TypeError("privjail metadata only supports int/float option payloads")

    def unpack(self) -> some[Any]:
        if self.kind == "int":
            return some(int(self.int_value))
        if self.kind == "float":
            return some(float(self.float_value))
        raise TypeError(f"unknown option payload kind: {self.kind!r}")


@egrpc.dataclass
class NonePayload:
    marker: bool

    @classmethod
    def pack(cls, value: none) -> NonePayload:
        return cls(marker=True)

    def unpack(self) -> none:
        return none()


@egrpc.dataclass
class ShapeFixedPayload:
    n: int

    @classmethod
    def pack(cls, value: shapeFixed) -> ShapeFixedPayload:
        return cls(n=int(value.n))

    def unpack(self) -> shapeFixed:
        return shapeFixed(int(self.n))


@egrpc.dataclass
class RecordPayload:
    marker: bool

    @classmethod
    def pack(cls, value: record) -> RecordPayload:
        return cls(marker=True)

    def unpack(self) -> record:
        return record()


def _option_present(value: object) -> bool:
    return isinstance(value, some)


def _option_int(value: object) -> int:
    return int(value.payload) if isinstance(value, some) else 0


def _option_float(value: object) -> float:
    return float(value.payload) if isinstance(value, some) else 0.0


@egrpc.dataclass
class NDDomainInt64Payload:
    linf_present: bool
    linf: int
    l1_present: bool
    l1: int
    l2_present: bool
    l2: int

    @classmethod
    def pack(cls, value: ndDomainInt64) -> NDDomainInt64Payload:
        return cls(
            linf_present=_option_present(value.linf),
            linf=_option_int(value.linf),
            l1_present=_option_present(value.l1),
            l1=_option_int(value.l1),
            l2_present=_option_present(value.l2),
            l2=_option_int(value.l2),
        )

    def unpack(self) -> ndDomainInt64:
        return ndDomainInt64(
            some(int(self.linf)) if self.linf_present else none(),
            some(int(self.l1)) if self.l1_present else none(),
            some(int(self.l2)) if self.l2_present else none(),
        )


@egrpc.dataclass
class NDDomainFloat64Payload:
    finite: bool
    linf_present: bool
    linf: float
    l1_present: bool
    l1: float
    l2_present: bool
    l2: float

    @classmethod
    def pack(cls, value: ndDomainFloat64) -> NDDomainFloat64Payload:
        return cls(
            finite=bool(value.finite),
            linf_present=_option_present(value.linf),
            linf=_option_float(value.linf),
            l1_present=_option_present(value.l1),
            l1=_option_float(value.l1),
            l2_present=_option_present(value.l2),
            l2=_option_float(value.l2),
        )

    def unpack(self) -> ndDomainFloat64:
        return ndDomainFloat64(
            bool(self.finite),
            some(float(self.linf)) if self.linf_present else none(),
            some(float(self.l1)) if self.l1_present else none(),
            some(float(self.l2)) if self.l2_present else none(),
        )


@egrpc.dataclass
class NDFloat64LatticeProvenancePayload:
    k: int
    linf_present: bool
    linf: int
    l1_present: bool
    l1: int
    l2_present: bool
    l2: int

    @classmethod
    def pack(
        cls, value: ndFloat64LatticeProvenance
    ) -> NDFloat64LatticeProvenancePayload:
        return cls(
            k=int(value.k),
            linf_present=_option_present(value.linf),
            linf=_option_int(value.linf),
            l1_present=_option_present(value.l1),
            l1=_option_int(value.l1),
            l2_present=_option_present(value.l2),
            l2=_option_int(value.l2),
        )

    def unpack(self) -> ndFloat64LatticeProvenance:
        return ndFloat64LatticeProvenance(
            int(self.k),
            some(int(self.linf)) if self.linf_present else none(),
            some(int(self.l1)) if self.l1_present else none(),
            some(int(self.l2)) if self.l2_present else none(),
        )


@egrpc.dataclass
class NDDomainUInt64Payload:
    linf_present: bool
    linf: int

    @classmethod
    def pack(cls, value: ndDomainUInt64) -> NDDomainUInt64Payload:
        return cls(linf_present=_option_present(value.linf), linf=_option_int(value.linf))

    def unpack(self) -> ndDomainUInt64:
        return ndDomainUInt64(some(int(self.linf)) if self.linf_present else none())


egrpc.register_type(some, SomePayload)
egrpc.register_type(none, NonePayload)
egrpc.register_type(shapeFixed, ShapeFixedPayload)
egrpc.register_type(record, RecordPayload)
egrpc.register_type(ndDomainInt64, NDDomainInt64Payload)
egrpc.register_type(ndDomainFloat64, NDDomainFloat64Payload)
egrpc.register_type(ndDomainUInt64, NDDomainUInt64Payload)
egrpc.register_type(ndFloat64LatticeProvenance, NDFloat64LatticeProvenancePayload)


@egrpc.dataclass
class NDArrayPayload:
    data  : bytes
    shape : tuple[int, ...]
    dtype : str

    @classmethod
    def pack(cls, array: _npt.NDArray[Any]) -> NDArrayPayload:
        if not array.flags.c_contiguous:
            array = _np.ascontiguousarray(array)
        return cls(data  = array.tobytes(),
                   shape = array.shape,
                   dtype = str(array.dtype))

    def unpack(self) -> _npt.NDArray[Any]:
        dtype = _np.dtype(self.dtype)
        arr = _np.frombuffer(self.data, dtype=dtype)
        return arr.reshape(self.shape)

egrpc.register_type(_np.ndarray, NDArrayPayload)
