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

import egrpc
from egrpc import connect, disconnect, proto_file_content, serve
from .accountant import (
    Accountant,
    DummyAccountant,
    get_accountant,
    inherit_accountant,
    inherited_accountant,
    post_rule_inherit_accountant,
    set_accountant,
)
from .accountants import (
    ApproxDPAccountant,
    BudgetExceededError,
    PureDPAccountant,
    RDPAccountant,
    zCDPAccountant,
    accountant_state,
    budgets_spent,
)
from .domain import (
    BoolCategorical,
    DomainError,
    FloatCategorical,
    FloatDomain,
    FloatRange,
    IntAny,
    IntCategorical,
    IntDomain,
    IntRange,
    StringCategorical,
    ValueDomain,
    any,
    bool,
    boolCategorical,
    float64,
    floatCategorical,
    floatInterval,
    floatRange,
    int64,
    intCategorical,
    intRange,
    interval,
    nullableBool,
    nullableFloat64,
    nullableInt64,
    nullableString,
    nullableUInt64,
    ndDomainFloat64,
    ndDomainInt64,
    ndDomainUInt64,
    ndFloat64LatticeProvenance,
    string,
    stringCategorical,
    uint64,
    uintCategorical,
)
from .shape import PrivDim, PrivShape, record, shapeFixed
from .runtime import (
    AlignmentMismatchError,
    DomainMismatchError,
    DomainUnboundedError,
    PrivJailError,
    ShapeMismatchError,
    reset_counter,
)
from .scalar import PrivDimInt, PrivFloat, PrivInt
from .numpy import PrivAggNDArray, PrivNDArray, load
from .pandas import (
    AggBound,
    PrivAggDataFrame,
    PrivAggSeries,
    PrivDataFrame,
    PrivSeries,
    aggScalarDyadic,
    aggScalarFloat64,
    aggScalarNat,
    byColumn,
    byValue,
    flat,
)
from .unit import row, series_user, user
from .privacy import RDP, approxDP, pureDP, zCDP, sample as _sample
from .mechanism import (
    argmax,
    argmin,
    exponential_mechanism,
    gaussian_mechanism as _gaussian_mechanism,
    laplace_mechanism,
)
from . import extra
from .session import Session, LaunchError, local_session, connect_session, spawn_session, gateway_session, shutdown_remote_server
from .pandas import functions as _pandas_functions  # noqa: F401
from .pandas.io import read_csv as _pandas_read_csv  # noqa: F401


import importlib.util as _importlib_util

from .util import DPError

# The experimental (unverified) JAX backend needs the optional "jax" extra.
# It is imported eagerly when available so that servers register its egrpc
# functions.
if all(_importlib_util.find_spec(name) is not None for name in ("jax", "sympy")):
    from . import jax
    from .jax import SensitiveDimInt
else:
    jax = None  # type: ignore[assignment]


def _jax_backend():  # noqa: ANN202
    if jax is None:
        raise ImportError('JAX values require the optional extra: pip install "privjail[jax]"')
    return jax


# The functions below also accept values of the JAX backend and dispatch
# them to privjail.jax.

def clip_norm(arr, bound, ord: int = 2):  # noqa: A002, ANN001, ANN201
    if not isinstance(arr, PrivNDArray):
        return _jax_backend().clip_norm(arr, bound, ord)
    if ord == 2:
        return arr._l2_clip(bound)
    if ord == 1:
        return arr._l1_clip(bound)
    raise ValueError("clip_norm: only ord=1 or ord=2 is verified")


def normalize(arr, ord: int = 2):  # noqa: ANN001, ANN201
    if not isinstance(arr, PrivNDArray):
        return _jax_backend().normalize(arr, ord)
    return arr.normalize(ord=ord)


def sample(*arrays, q: float, method: str = "poisson"):  # noqa: ANN002, ANN201
    if jax is not None and arrays and all(isinstance(array, jax.PrivArray) for array in arrays):
        return jax.sample(*arrays, q=q, method=method)
    return _sample(*arrays, q=q, method=method)


def gaussian_mechanism(value, *, sensitivity=None, accountant=None, **params):  # noqa: ANN001, ANN003, ANN201
    if sensitivity is None and accountant is None:
        return _jax_backend().gaussian_mechanism(value, **params)
    return _gaussian_mechanism(value, sensitivity=sensitivity, accountant=accountant, **params)

__all__ = [
    "DPError",
    "LaunchError",
    "Session",
    "connect_session",
    "gateway_session",
    "local_session",
    "shutdown_remote_server",
    "spawn_session",
    "Accountant",
    "AlignmentMismatchError",
    "AggBound",
    "ApproxDPAccountant",
    "BudgetExceededError",
    "BoolCategorical",
    "DomainError",
    "DomainMismatchError",
    "DomainUnboundedError",
    "DummyAccountant",
    "FloatDomain",
    "FloatRange",
    "IntAny",
    "IntCategorical",
    "IntDomain",
    "IntRange",
    "StringCategorical",
    "ValueDomain",
    "PrivDataFrame",
    "PrivAggDataFrame",
    "PrivAggNDArray",
    "PrivAggSeries",
    "PrivDim",
    "PrivDimInt",
    "PrivFloat",
    "PrivInt",
    "PrivJailError",
    "PrivNDArray",
    "PrivSeries",
    "PrivShape",
    "PureDPAccountant",
    "RDP",
    "RDPAccountant",
    "any",
    "accountant_state",
    "aggScalarDyadic",
    "aggScalarFloat64",
    "aggScalarNat",
    "argmax",
    "argmin",
    "approxDP",
    "bool",
    "boolCategorical",
    "budgets_spent",
    "clip_norm",
    "connect",
    "byColumn",
    "byValue",
    "disconnect",
    "egrpc",
    "extra",
    "exponential_mechanism",
    "float64",
    "floatCategorical",
    "flat",
    "floatInterval",
    "floatRange",
    "gaussian_mechanism",
    "get_accountant",
    "inherit_accountant",
    "inherited_accountant",
    "int64",
    "intCategorical",
    "intRange",
    "interval",
    "nullableBool",
    "nullableFloat64",
    "nullableInt64",
    "nullableString",
    "nullableUInt64",
    "load",
    "laplace_mechanism",
    "ndDomainFloat64",
    "ndDomainInt64",
    "ndDomainUInt64",
    "ndFloat64LatticeProvenance",
    "normalize",
    "post_rule_inherit_accountant",
    "proto_file_content",
    "pureDP",
    "record",
    "reset_counter",
    "row",
    "series_user",
    "sample",
    "set_accountant",
    "shapeFixed",
    "ShapeMismatchError",
    "serve",
    "string",
    "stringCategorical",
    "uint64",
    "uintCategorical",
    "user",
    "zCDPAccountant",
    "zCDP",
]

if jax is not None:
    __all__ += ["SensitiveDimInt", "jax"]
