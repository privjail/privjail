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

from .aggregate import PrivAggNDArray


def norm(
    x: object,
    ord: object = None,
    axis: object = None,
    keepdims: bool = False,
) -> Any:
    if isinstance(x, PrivAggNDArray):
        if ord != 1:
            raise NotImplementedError("PrivAggNDArray norm currently supports ord=1 only")
        if axis is not None or keepdims:
            raise NotImplementedError(
                "PrivAggNDArray norm currently supports only the flattened L1 norm"
            )
        return x._l1_norm_int64()

    return np.linalg.norm(x, ord=ord, axis=axis, keepdims=keepdims)


__all__ = ["norm"]
