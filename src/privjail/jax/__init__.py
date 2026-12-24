# Copyright 2026 Shumpei Shiina.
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

"""Experimental JAX support.

Sensitivity tracking for JAX arrays is NOT formally verified: unlike the
NumPy/Pandas rules, which are extracted from the Lean formalization, the
rules in this package are hand-written Python. Private arrays enter it
through asarray(), which converts a verified PrivNDArray.
"""

from . import util as _util  # noqa: F401
from .array import PrivArray, SensitiveArray, asarray
from . import lax
from . import mechanism as _mechanism  # noqa: F401
from . import privacy as _privacy  # noqa: F401
from .helper import clipped_grad
from .jit import JitWrapped, jit
from .array_base import SensitiveDimInt
from .realexpr import RealExpr
from .api import clip_norm, gaussian_mechanism, normalize, sample


__all__ = [
    "JitWrapped",
    "PrivArray",
    "RealExpr",
    "SensitiveArray",
    "SensitiveDimInt",
    "asarray",
    "clip_norm",
    "clipped_grad",
    "gaussian_mechanism",
    "jit",
    "lax",
    "normalize",
    "sample",
]
