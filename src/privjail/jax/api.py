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

# Pytree-level entry points of the JAX backend. privjail.clip_norm,
# normalize, sample and gaussian_mechanism dispatch here for JAX values.

from __future__ import annotations
from typing import Any

import jax
import jax.numpy as jnp

from ..util import realnum
from .array import PrivArray, SensitiveArray
from .helper import _sample_jax_impl, clip_norm as _clip_norm, normalize as _normalize
from .mechanism import gaussian_mechanism as _gaussian_mechanism
from .util import require_static

def clip_norm(arr: Any, bound: realnum, ord: int | None = None) -> Any:
    require_static(bound, "clip_norm bound")
    require_static(ord, "clip_norm ord")
    leaves, treedef = jax.tree.flatten(arr)
    if not leaves:
        return arr
    arrays = [
        leaf if isinstance(leaf, PrivArray) else jnp.asarray(leaf)
        for leaf in leaves
    ]
    clipped = _clip_norm(arrays, bound, ord)
    return jax.tree.unflatten(treedef, clipped)

def normalize(arr: Any, ord: int | None = None) -> Any:
    require_static(ord, "normalize ord")
    array = arr if isinstance(arr, PrivArray) else jnp.asarray(arr)
    return _normalize(array, ord)

def sample(*arrays: PrivArray, q: float, method: str = "poisson") -> PrivArray | tuple[PrivArray, ...]:
    if not arrays:
        raise ValueError("At least one array is required.")
    if not all(isinstance(array, PrivArray) for array in arrays):
        raise TypeError("sample operands must use the same array backend.")
    result = _sample_jax_impl(tuple(arrays), q, method)
    if len(arrays) == 1:
        return result[0]
    return result

def gaussian_mechanism(prisoner : Any,
                       *,
                       eps      : float | None = None,
                       delta    : float | None = None,
                       rho      : float | None = None,
                       scale    : float | None = None,
                       ) -> Any:
    if eps is not None or rho is not None:
        raise ValueError("JAX Gaussian release currently accepts scale and delta.")
    if scale is None:
        raise ValueError("scale must be specified.")

    require_static(scale, "gaussian_mechanism scale")
    require_static(delta, "gaussian_mechanism delta")
    leaves, treedef = jax.tree.flatten(prisoner)
    if not leaves:
        raise ValueError("gaussian_mechanism requires at least one array.")
    arrays = [
        leaf if isinstance(leaf, SensitiveArray) else jnp.asarray(leaf)
        for leaf in leaves
    ]
    noisy = _gaussian_mechanism(arrays, scale, delta)
    return jax.tree.unflatten(treedef, noisy)
