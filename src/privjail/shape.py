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
from typing import Sequence


@dataclass(frozen=True)
class shapeFixed:
    n: int

    def __post_init__(self) -> None:
        if self.n < 0:
            raise ValueError("fixed shape dimension must be nonnegative")


@dataclass(frozen=True)
class record:
    pass


PrivDim = shapeFixed | record
PrivShape = list[PrivDim]


def record_axis(pshape: Sequence[PrivDim]) -> int:
    axes = [i for i, dim in enumerate(pshape) if isinstance(dim, record)]
    if len(axes) != 1:
        raise ValueError("pshape must contain exactly one record axis")
    return axes[0]


def check_pshape(pshape: Sequence[PrivDim], runtime_shape: Sequence[int]) -> int:
    if len(pshape) != len(runtime_shape):
        raise ValueError("pshape rank must match ndarray rank")
    axis = record_axis(pshape)
    for dim, actual in zip(pshape, runtime_shape, strict=True):
        if isinstance(dim, shapeFixed) and dim.n != int(actual):
            raise ValueError("fixed pshape dimension does not match runtime shape")
    return axis
