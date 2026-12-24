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

from typing import Any

import numpy as np

from .domain import ndFloat64LatticeProvenance as NDArrayFloat64LatticeProvenance


class privNDArrayStoragePlain:  # noqa: N801
    __match_args__ = ("value",)

    def __init__(self, value: np.ndarray[Any, Any]) -> None:
        self.value = value
        self.value.setflags(write=False)

    def reshape(self, new_shape: list[int]) -> "privNDArrayStoragePlain":
        return privNDArrayStoragePlain(
            np.asarray(self.value).reshape(tuple(int(s) for s in new_shape))
        )

    def swapAxes01(self) -> "privNDArrayStoragePlain":  # noqa: N802
        return privNDArrayStoragePlain(np.swapaxes(self.value, 0, 1))

    def sliceRecords(self, mask: np.ndarray[Any, Any]) -> "privNDArrayStoragePlain":  # noqa: N802
        return privNDArrayStoragePlain(self.value[mask])


class privNDArrayStorageLatticeFloat64:  # noqa: N801
    __match_args__ = ("raw", "provenance")

    def __init__(
        self,
        raw: np.ndarray[Any, Any],
        provenance: NDArrayFloat64LatticeProvenance,
    ) -> None:
        self.raw = raw
        self.raw.setflags(write=False)
        self.provenance = provenance
        self._value_cache: np.ndarray[Any, Any] | None = None

    @property
    def value(self) -> np.ndarray[Any, Any]:
        if self._value_cache is None:
            value = self.raw.astype("float64") * (2.0 ** (-int(self.provenance.k)))
            value.setflags(write=False)
            self._value_cache = value
        return self._value_cache

    def reshape(self, new_shape: list[int]) -> "privNDArrayStorageLatticeFloat64":
        return privNDArrayStorageLatticeFloat64(
            np.asarray(self.raw).reshape(tuple(int(s) for s in new_shape)),
            self.provenance,
        )

    def swapAxes01(self) -> "privNDArrayStorageLatticeFloat64":  # noqa: N802
        return privNDArrayStorageLatticeFloat64(
            np.swapaxes(self.raw, 0, 1),
            self.provenance,
        )

    def sliceRecords(
        self, mask: np.ndarray[Any, Any]
    ) -> "privNDArrayStorageLatticeFloat64":  # noqa: N802
        return privNDArrayStorageLatticeFloat64(self.raw[mask], self.provenance)
