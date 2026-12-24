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

from collections.abc import Sequence
from importlib import import_module
from typing import Any

import numpy as np

from . import util  # noqa: F401
from .domain import (
    DomainError,
    ndDomainFloat64,
    ndDomainInt64,
    ndDomainUInt64,
    ndFloat64LatticeProvenance,
)


def __getattr__(name: str) -> object:
    if name == "PrivAggNDArray":
        from .aggregate import PrivAggNDArray

        return PrivAggNDArray
    if name == "PrivNDArray":
        from .array import PrivNDArray

        return PrivNDArray
    if name == "load":
        from .io import load

        return load
    if name == "linalg":
        return import_module(f"{__name__}.linalg")
    raise AttributeError(name)


def _missing_verified_method(name: str) -> NotImplementedError:
    return NotImplementedError(
        f"privjail.numpy.{name} requires a generated verified NDArray rule that "
        "is not exposed yet"
    )


def maximum(x: object, y: object) -> object:
    from .array import PrivNDArray, _float_scalar_const

    if isinstance(x, PrivNDArray):
        materialized = x._materialize_lattice_float64_if_needed()
        method = getattr(materialized, "_max_const_float_nd", None)
        if method is None:
            raise _missing_verified_method("maximum")
        return method(_float_scalar_const(y))
    return np.maximum(x, y)


def exp(x: object) -> object:
    from .array import PrivNDArray

    if isinstance(x, PrivNDArray):
        method = getattr(x, "exp", None)
        if method is None:
            raise _missing_verified_method("exp")
        return method()
    return np.exp(x)


def nan_to_num(
    x: object,
    copy: bool = True,
    nan: object = 0.0,
    posinf: object | None = None,
    neginf: object | None = None,
) -> object:
    from .array import PrivNDArray, _float_scalar_const

    if isinstance(x, PrivNDArray):
        if copy is False:
            raise NotImplementedError("privjail.numpy.nan_to_num always returns a new PrivNDArray")
        if posinf is None or neginf is None:
            raise NotImplementedError(
                "privjail.numpy.nan_to_num for PrivNDArray requires explicit posinf and neginf"
            )
        nan_value = _float_scalar_const(nan)
        pos_value = _float_scalar_const(posinf)
        neg_value = _float_scalar_const(neginf)
        if pos_value != nan_value or neg_value != nan_value:
            raise NotImplementedError(
                "privjail.numpy.nan_to_num currently requires nan, posinf, and neginf to match"
            )
        method = getattr(x, "_nan_to_num_uniform_float_nd", None)
        if method is None:
            raise _missing_verified_method("nan_to_num")
        return method(nan_value)
    return np.nan_to_num(x, copy=copy, nan=nan, posinf=posinf, neginf=neginf)


def concatenate(arrays: Sequence[object], axis: int = 0) -> object:
    from .array import PrivNDArray

    if any(isinstance(arr, PrivNDArray) for arr in arrays):
        if (
            len(arrays) != 2
            or axis != 1
            or not isinstance(arrays[0], PrivNDArray)
            or not isinstance(arrays[1], PrivNDArray)
        ):
            raise _missing_verified_method("concatenate")
        left = arrays[0]._materialize_lattice_float64_if_needed()
        right = arrays[1]._materialize_lattice_float64_if_needed()
        method = getattr(left, "_concat_axis1", None)
        if method is None:
            raise _missing_verified_method("concatenate")
        return method(right)
    return np.concatenate(arrays, axis=axis)


def eye(n: int, m: int | None = None, k: int = 0, dtype: object = float) -> PrivAggNDArray:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("privjail.numpy.eye requires a nonnegative integer size")
    if m is not None and m != n:
        raise NotImplementedError("privjail.numpy.eye currently supports square tables only")
    if k != 0:
        raise NotImplementedError("privjail.numpy.eye currently supports k=0 only")
    dtype_obj = np.dtype(float if dtype is None else dtype)
    if dtype_obj != np.dtype("float64"):
        raise TypeError("privjail.numpy.eye currently supports float64 dtype only")
    from .aggregate import _lift_public_float_to_agg

    # Manual public ingress: create the raw public table, then immediately
    # lift it through the verified zero-bound aggregate rule.
    return _lift_public_float_to_agg(np.eye(n, dtype=np.float64))


def _histogramdd_edges(
    sample: PrivNDArray,
    bins: int | Sequence[int] | Sequence[Sequence[object]],
    range: Sequence[tuple[object, object]] | None,
) -> list[list[int]]:
    if sample.ndim != 2:
        raise ValueError("privjail.numpy.histogramdd currently requires an (N, D) PrivNDArray")
    dim = int(sample.shape[1])
    def is_edge_sequence(value: object) -> bool:
        if isinstance(value, (str, bytes)):
            return False
        try:
            len(value)  # type: ignore[arg-type]
        except TypeError:
            return False
        return True

    def coerce_int_edges(axis_edges: object) -> list[int]:
        arr = np.asarray(axis_edges)
        if arr.ndim != 1:
            raise ValueError("histogramdd bin edges must be one-dimensional")
        if arr.size <= 1:
            raise ValueError("histogramdd bin edges must contain at least two values")
        arr_float = arr.astype(float)
        rounded = np.rint(arr_float)
        if not np.all(np.isfinite(arr_float)) or not np.all(arr_float == rounded):
            raise ValueError(
                "privjail.numpy.histogramdd for private samples currently "
                "requires integer-valued bin edges"
            )
        return [int(edge) for edge in rounded.tolist()]

    if is_edge_sequence(bins) and len(bins) > 0 and is_edge_sequence(bins[0]):  # type: ignore[index]
        if range is not None:
            raise ValueError("`range` must be None when explicit bin edges are provided.")
        edges = [coerce_int_edges(axis_edges) for axis_edges in bins]  # type: ignore[union-attr]
        if len(edges) != dim:
            raise ValueError("`bins` length must match the dimensionality of the sample.")
        return edges

    if range is None:
        raise ValueError("`range` must be specified when bins are given as counts.")
    if len(range) != dim:
        raise ValueError("`range` length must match the dimensionality of the sample.")
    if isinstance(bins, (int, np.integer)) and not isinstance(bins, bool):
        bin_counts = [int(bins)] * dim
    elif is_edge_sequence(bins):
        bin_counts = [int(count) for count in bins]
        if len(bin_counts) != dim:
            raise ValueError("`bins` length must match the dimensionality of the sample.")
    else:
        raise TypeError("`bins` must be an int, a sequence of ints, or explicit edge sequences")
    if any(count <= 0 for count in bin_counts):
        raise ValueError("`bins` counts must be positive")
    edges_float = [
        np.linspace(float(lo), float(hi), num=count + 1)
        for count, (lo, hi) in zip(bin_counts, range, strict=True)
    ]
    return [coerce_int_edges(axis_edges) for axis_edges in edges_float]


def histogramdd(
    sample: object,
    bins: int | Sequence[int] | Sequence[Sequence[object]] = 10,
    range: Sequence[tuple[object, object]] | None = None,
) -> tuple[object, tuple[np.ndarray[Any, Any], ...]]:
    from .array import PrivNDArray

    if isinstance(sample, PrivNDArray):
        edges = _histogramdd_edges(sample, bins, range)
        hist = sample._histogramdd_int64(edges)
        return hist, tuple(np.asarray(axis_edges, dtype=float) for axis_edges in edges)
    return np.histogramdd(sample, bins=bins, range=range)


__all__ = [
    "concatenate",
    "DomainError",
    "exp",
    "histogramdd",
    "eye",
    "load",
    "linalg",
    "maximum",
    "nan_to_num",
    "PrivAggNDArray",
    "PrivNDArray",
    "ndDomainFloat64",
    "ndDomainInt64",
    "ndDomainUInt64",
    "ndFloat64LatticeProvenance",
]
