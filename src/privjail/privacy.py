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

import contextlib
import sys
from collections.abc import Iterator, Sequence
from typing import Any, TypeVar, overload

import numpy as _np
import numpy.typing as _npt
import egrpc
from egrpc.grpc_interface import remote_connected

from . import runtime
from .accountant import get_accountant, set_accountant
from .accountants import (
    Accountant,
    ApproxDPAccountant,
    BudgetType,
    PureDPAccountant,
    RDPAccountant,
    zCDPAccountant,
)
from .numpy.array import PrivNDArray
from .shape import record
from .util import DPError, realnum


# `clip_norm` and `normalize` are intentionally absent here. The top-level API
# routes those operations to verified Lean-extracted ndarray methods.

# Accountant factory supporting nested budget and accountant modes.
@egrpc.function
def create_accountant(accountant_type : str,
                      *,
                      parent          : Accountant[Any],
                      budget_limit    : BudgetType | None        = None,
                      delta           : realnum | None           = None,
                      alpha           : Sequence[realnum] | None = None,
                      prepaid         : bool                     = False,
                      ) -> Accountant[Any]:
    if prepaid and budget_limit is None:
        raise ValueError("prepaid=True requires budget_limit to be specified")

    accountant_type_lower = accountant_type.lower()

    # zCDP/RDP odometer (non-prepaid mode) is not implemented
    if accountant_type_lower in ("zcdp", "rdp"):
        if budget_limit is None or not prepaid:
            raise NotImplementedError(
                f"{accountant_type_lower.upper()} odometer is not implemented. "
                "Use prepaid=True with budget_limit to use filter mode."
            )

    # budget_limit creates an intermediate accountant of the parent's type
    if budget_limit is not None:
        parent = type(parent)(budget_limit=budget_limit, parent=parent, prepaid=prepaid)
        if delta is None and isinstance(budget_limit, tuple):
            delta = budget_limit[1]

    delta_float = float(delta) if delta is not None else None
    if accountant_type_lower == "pure":
        return PureDPAccountant(parent=parent)
    elif accountant_type_lower == "approx":
        return ApproxDPAccountant(parent=parent)
    elif accountant_type_lower == "zcdp":
        return zCDPAccountant(parent=parent, delta=delta_float)
    elif accountant_type_lower == "rdp":
        assert alpha is not None
        alpha_float = [float(a) for a in alpha]
        return RDPAccountant(alpha=alpha_float, parent=parent, delta=delta_float)
    else:
        raise ValueError(f"Unknown DP type: {accountant_type}. Expected 'pure', 'approx', 'zcdp', or 'rdp'.")


# Terms here are plain Python objects, so the context block works over objects
# that expose accountant access through `get_accountant` / `set_accountant`.
P = TypeVar("P")


# Context manager for temporarily installing accountant state.
@contextlib.contextmanager
def _dp_context(prisoners       : P | Sequence[P],
                accountant_type : str,
                budget_limit    : BudgetType | None        = None,
                delta           : realnum | None           = None,
                alpha           : Sequence[realnum] | None = None,
                prepaid         : bool                     = False,
                ) -> Iterator[P | Sequence[P]]:
    # Terms expose accountant state directly instead of inheriting it from
    # `Prisoner`.
    if hasattr(prisoners, "accountant"):
        prisoner_list: list[P] = [prisoners]
    else:
        prisoner_list = list(prisoners)

    if len(prisoner_list) == 0:
        raise ValueError("At least one prisoner is required")

    # Python context managers do not cross the egrpc process boundary, so
    # remote contexts use explicit enter/exit calls for the accountant
    # families used by migrated examples.
    if remote_connected():
        from .pandas.dataframe import PrivDataFrame

        # JAX arrays exist only if the optional JAX backend is loaded.
        jax_array = sys.modules.get("privjail.jax.array")
        JaxPrivArray = jax_array.PrivArray if jax_array is not None else None

        accountant_type_lower = accountant_type.lower()
        rdp_enter: Any = _rdp_enter_tuple_impl
        zcdp_enter: Any
        exit_context: Any
        if all(isinstance(term, PrivDataFrame) for term in prisoner_list):
            zcdp_enter = _zcdp_enter_dataframe_tuple_impl
            exit_context = _accountant_exit_dataframe_tuple_impl
        elif JaxPrivArray is not None and all(isinstance(term, JaxPrivArray) for term in prisoner_list):
            from .jax import privacy as jax_privacy

            rdp_enter = jax_privacy.rdp_enter_impl
            zcdp_enter = jax_privacy.zcdp_enter_impl
            exit_context = jax_privacy.exit_impl
        else:
            zcdp_enter = _zcdp_enter_tuple_impl
            exit_context = _rdp_exit_impl

        if accountant_type_lower == "rdp" and isinstance(budget_limit, tuple):
            eps, limit_delta = budget_limit
            old_remote = rdp_enter(
                tuple(prisoner_list),
                [float(a) for a in (alpha or [])],
                float(eps),
                float(limit_delta),
                bool(prepaid),
                float(delta) if delta is not None else None,
            )
        elif accountant_type_lower == "zcdp" and isinstance(budget_limit, tuple):
            eps, limit_delta = budget_limit
            old_remote = zcdp_enter(
                tuple(prisoner_list),
                float(eps),
                float(limit_delta),
                bool(prepaid),
                float(delta) if delta is not None else None,
            )
        else:
            raise NotImplementedError(
                "remote privacy context currently supports RDP/zCDP with (eps, delta)"
            )
        try:
            yield prisoners
        finally:
            exit_context(tuple(prisoner_list), old_remote)
        return

    # Check all terms share the same accountant before installing a child
    # accountant on each of them.
    first_accountant = get_accountant(prisoner_list[0])
    for p in prisoner_list[1:]:
        if get_accountant(p) is not first_accountant:
            raise DPError("All prisoners must have the same accountant")

    old_accountants = [get_accountant(p) for p in prisoner_list]
    new_accountant = create_accountant(accountant_type, parent=first_accountant, budget_limit=budget_limit, delta=delta, alpha=alpha, prepaid=prepaid)

    for p in prisoner_list:
        set_accountant(p, new_accountant)
    try:
        yield prisoners
    finally:
        for p, old_acc in zip(prisoner_list, old_accountants):
            set_accountant(p, old_acc)


@contextlib.contextmanager
def pureDP(prisoners    : P | Sequence[P],
           budget_limit : BudgetType | None = None,
           prepaid      : bool              = False,
           ) -> Iterator[P | Sequence[P]]:
    with _dp_context(prisoners, "pure", budget_limit=budget_limit, prepaid=prepaid) as ctx:
        yield ctx


@contextlib.contextmanager
def approxDP(prisoners    : P | Sequence[P],
             budget_limit : BudgetType | None = None,
             prepaid      : bool              = False,
             ) -> Iterator[P | Sequence[P]]:
    with _dp_context(prisoners, "approx", budget_limit=budget_limit, prepaid=prepaid) as ctx:
        yield ctx


@contextlib.contextmanager
def zCDP(prisoners    : P | Sequence[P],
         budget_limit : BudgetType | None = None,
         delta        : realnum | None    = None,
         prepaid      : bool              = False,
         ) -> Iterator[P | Sequence[P]]:
    with _dp_context(prisoners, "zcdp", budget_limit=budget_limit, delta=delta, prepaid=prepaid) as ctx:
        yield ctx


@contextlib.contextmanager
def RDP(prisoners    : P | Sequence[P],
        alpha        : Sequence[realnum],
        budget_limit : BudgetType | None = None,
        delta        : realnum | None    = None,
        prepaid      : bool              = False,
        ) -> Iterator[P | Sequence[P]]:
    with _dp_context(prisoners, "rdp", budget_limit=budget_limit, delta=delta, alpha=alpha, prepaid=prepaid) as ctx:
        yield ctx


@egrpc.function
def _rdp_enter_tuple_impl(
    terms: tuple[P, ...],
    alpha: list[float],
    eps: float,
    limit_delta: float,
    prepaid: bool,
    delta: float | None,
) -> tuple[Accountant[Any] | None, ...]:
    # Server-side counterpart of the remote branch in `_dp_context`.
    term_list = list(terms)
    if len(term_list) == 0:
        raise ValueError("At least one prisoner is required")

    parent = get_accountant(term_list[0])
    for term in term_list[1:]:
        if get_accountant(term) is not parent:
            raise DPError("All prisoners must have the same accountant")

    old = tuple(get_accountant(term) for term in term_list)
    acc = create_accountant(
        "rdp",
        parent=parent,
        budget_limit=(float(eps), float(limit_delta)),
        delta=float(limit_delta) if delta is None else float(delta),
        alpha=[float(a) for a in alpha],
        prepaid=prepaid,
    )
    for term in term_list:
        set_accountant(term, acc)
    return old


@egrpc.function
def _zcdp_enter_tuple_impl(
    terms: tuple[P, ...],
    eps: float,
    limit_delta: float,
    prepaid: bool,
    delta: float | None,
) -> tuple[Accountant[Any] | None, ...]:
    # Server-side counterpart of the remote zCDP branch in `_dp_context`.
    term_list = list(terms)
    if len(term_list) == 0:
        raise ValueError("At least one prisoner is required")

    parent = get_accountant(term_list[0])
    for term in term_list[1:]:
        if get_accountant(term) is not parent:
            raise DPError("All prisoners must have the same accountant")

    old = tuple(get_accountant(term) for term in term_list)
    acc = create_accountant(
        "zcdp",
        parent=parent,
        budget_limit=(float(eps), float(limit_delta)),
        delta=float(limit_delta) if delta is None else float(delta),
        prepaid=prepaid,
    )
    for term in term_list:
        set_accountant(term, acc)
    return old


@egrpc.function
def _zcdp_enter_dataframe_tuple_impl(
    terms: tuple[P, ...],
    eps: float,
    limit_delta: float,
    prepaid: bool,
    delta: float | None,
) -> tuple[Accountant[Any] | None, ...]:
    # Same server-side operation as `_zcdp_enter_tuple_impl`, specialized
    # for DataFrame refs so egrpc can deserialize AIM's privacy context.
    term_list = list(terms)
    if len(term_list) == 0:
        raise ValueError("At least one prisoner is required")

    parent = get_accountant(term_list[0])
    for term in term_list[1:]:
        if get_accountant(term) is not parent:
            raise DPError("All prisoners must have the same accountant")

    old = tuple(get_accountant(term) for term in term_list)
    acc = create_accountant(
        "zcdp",
        parent=parent,
        budget_limit=(float(eps), float(limit_delta)),
        delta=float(limit_delta) if delta is None else float(delta),
        prepaid=prepaid,
    )
    for term in term_list:
        set_accountant(term, acc)
    return old


@egrpc.function
def _rdp_exit_impl(terms: tuple[P, ...], old: tuple[Accountant[Any] | None, ...]) -> None:
    # Server-side counterpart of the finally block in `_dp_context`.
    for term, prev in zip(terms, old):
        if prev is not None:
            set_accountant(term, prev)


@egrpc.function
def _accountant_exit_dataframe_tuple_impl(
    terms: tuple[P, ...], old: tuple[Accountant[Any] | None, ...]
) -> None:
    # DataFrame-specialized counterpart of `_rdp_exit_impl`.
    for term, prev in zip(terms, old):
        if prev is not None:
            set_accountant(term, prev)


# Sampling helper for aligned private terms.
@overload
def sample(array: PrivNDArray, /, *, q: float, method: str = "poisson") -> PrivNDArray: ...
@overload
def sample(*arrays: PrivNDArray, q: float, method: str = "poisson") -> tuple[PrivNDArray, ...]: ...

def sample(*arrays: PrivNDArray, q: float, method: str = "poisson") -> PrivNDArray | tuple[PrivNDArray, ...]:
    result = _sample_impl(arrays, q, method)
    if len(arrays) == 1:
        return result[0]
    return result


# Sampling implementation with explicit alignment and accountant handling.
@egrpc.function
def _sample_impl(arrays: tuple[PrivNDArray, ...], q: float, method: str) -> tuple[PrivNDArray, ...]:
    # The explicit order keeps local and remote sampling behavior aligned.
    if len(arrays) == 0:
        raise ValueError("At least one array is required.")

    if not (0.0 < q <= 1.0):
        raise ValueError("Sampling rate q must be in (0, 1].")

    if method != "poisson":
        raise ValueError(f"Unknown sampling method: '{method}'")

    first = arrays[0]

    # Legacy type hints are enforced at runtime because egrpc calls can
    # cross a process boundary.
    if not all(isinstance(arr, PrivNDArray) for arr in arrays):
        raise TypeError("sample currently supports PrivNDArray inputs")

    # `alignment_signature` is represented by the verified align counter.
    if not all(arr.align == first.align for arr in arrays[1:]):
        raise DPError("All arrays must have the same align id.")

    # A sampled group must share one accounting lineage before deriving its
    # subsampling accountant from `first`.
    if not all(arr.accountant is first.accountant for arr in arrays[1:]):
        raise DPError("All arrays must have the same accountant")

    # `privacy_axis > 0` is not represented yet. PrivJail treats the
    # leading `record` dimension in `pshape` as the privacy axis.
    assert all(len(arr.pshape) > 0 and isinstance(arr.pshape[0], record) for arr in arrays)

    # Each aligned input must expose the same adjacent-database bound.
    if not all(arr.bound == 1 for arr in arrays):
        raise DPError("Subsampling requires adjacent databases (max_distance=1)")

    first_storage = first.storage
    n = first_storage.raw.shape[0] if hasattr(first_storage, "raw") else first_storage.value.shape[0]
    mask: _npt.NDArray[_np.bool_] = _np.random.random(n) < q

    parent_accountant = first.accountant
    child_accountant = parent_accountant.create_subsampling_accountant(q)

    # Allocate a fresh alignment id for the sampled terms.
    sig = runtime.counter
    runtime.counter += 1
    results: list[PrivNDArray] = []
    for arr in arrays:
        # `pshape`, `bound`, and `maxRecords` carry the privacy-axis and
        # adjacency metadata.
        # `maxRecords` stays the public cap, not the sampled runtime length.
        out = PrivNDArray(storage    = arr.storage.sliceRecords(mask),
                          pshape     = arr.pshape,
                          align      = sig,
                          bound      = arr.bound,
                          domain     = arr.domain,
                          maxRecords = arr.maxRecords,
                          accountant = child_accountant)
        results.append(out)

    return tuple(results)


# Resolve the egrpc annotation strings below after both modules have loaded,
# without introducing a privacy/dataframe import cycle.
from .pandas.dataframe import PrivDataFrame  # noqa: E402, F401


_rdp_enter_tuple_impl.__annotations__.update(
    {
        "terms": "tuple[PrivNDArray, ...]",
        "return": "tuple[Accountant | None, ...]",
    }
)
_zcdp_enter_tuple_impl.__annotations__.update(
    {
        "terms": "tuple[PrivNDArray, ...]",
        "return": "tuple[Accountant | None, ...]",
    }
)
_zcdp_enter_dataframe_tuple_impl.__annotations__.update(
    {
        "terms": "tuple[PrivDataFrame, ...]",
        "return": "tuple[Accountant | None, ...]",
    }
)
_rdp_exit_impl.__annotations__.update(
    {
        "terms": "tuple[PrivNDArray, ...]",
        "old": "tuple[Accountant | None, ...]",
        "return": type(None),
    }
)
_accountant_exit_dataframe_tuple_impl.__annotations__.update(
    {
        "terms": "tuple[PrivDataFrame, ...]",
        "old": "tuple[Accountant | None, ...]",
        "return": type(None),
    }
)
