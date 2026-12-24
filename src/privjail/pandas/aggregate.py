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
from typing import Any, Sequence, TypeAlias

import egrpc
import pandas as pd

from ..accountant import Accountant, assign_accountant, init_accountant, post_rule_inherit_accountant
from ..runtime import DomainMismatchError, none, some
from ..scalar import PrivInt
from .domain import IntRange, ValueDomain, int64, interval


@egrpc.dataclass
@dataclass(frozen=True)
class aggScalarNat:  # noqa: N801
    n: int


@egrpc.dataclass
@dataclass(frozen=True)
class aggScalarFloat64:  # noqa: N801
    b: float


@egrpc.dataclass
@dataclass(frozen=True)
class aggScalarDyadic:  # noqa: N801
    n: int
    k: int


AggBoundScalar: TypeAlias = aggScalarNat | aggScalarFloat64 | aggScalarDyadic
AggBoundComponent: TypeAlias = none | some[AggBoundScalar]


@egrpc.dataclass
@dataclass(frozen=True)
class AggBound:
    l0: AggBoundComponent
    l1: AggBoundComponent
    linf: AggBoundComponent
    l2: AggBoundComponent


@egrpc.dataclass
class flat:  # noqa: N801
    __match_args__: tuple[str, ...] = ()

    def __repr__(self) -> str:
        return "flat()"

    def __eq__(self, other: object) -> bool:
        return type(other) is flat or other is flat


@egrpc.dataclass
class byValue:  # noqa: N801
    __match_args__: tuple[str, ...] = ()

    def __repr__(self) -> str:
        return "byValue()"

    def __eq__(self, other: object) -> bool:
        return type(other) is byValue or other is byValue


@egrpc.dataclass
class byColumn:  # noqa: N801
    __match_args__: tuple[str, ...] = ()

    def __repr__(self) -> str:
        return "byColumn()"

    def __eq__(self, other: object) -> bool:
        return type(other) is byColumn or other is byColumn


@egrpc.remoteclass
class PrivAggSeries:
    # Verified methods generated from Lean are inserted here by
    # privjail-lean/extract_privjail_python.lean.

    # auto-generated from `PrivJail.maxAggSeriesRule` (template `@privjail: def_method`)
    @egrpc.method
    def max(self) -> PrivInt:
        def __rule():
            s = self
            if (s._layout == flat()):
                match s._domain:
                    case [int64(IntRange(d)), *tail]:
                        match (some(d.lo) if d.lo is not None else none()):
                            case some(lo):
                                if (0 <= lo):
                                    match s._bound:
                                        case [b, *tail_2]:
                                            match b.l1:
                                                case some(aggScalarNat(n)):
                                                    return PrivInt(value=(0 if len(s._value) == 0 else int(max(0, s._value.max()))), bound=n)
                                                case some(val):
                                                    raise DomainMismatchError("maxAggSeriesRule requires a natural L1 bound")
                                                case none():
                                                    raise DomainUnboundedError("maxAggSeriesRule requires an L1 bound")
                                        case []:
                                            raise DomainUnboundedError("maxAggSeriesRule requires an L1 bound")
                                else:
                                    raise DomainMismatchError("maxAggSeriesRule requires a nonnegative int64 range")
                            case none():
                                raise DomainMismatchError("maxAggSeriesRule requires a nonnegative int64 range")
                    case [int64(s_2), *tail]:
                        raise DomainMismatchError("maxAggSeriesRule requires a nonnegative int64 range")
                    case x:
                        raise DomainMismatchError("maxAggSeriesRule requires flat int64 aggregate Series")
            else:
                raise DomainMismatchError("maxAggSeriesRule requires flat aggregate Series")
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.maxAggSeriesRule", kind="method")

    def __init__(
        self,
        value: pd.Series,
        layout: flat | byValue | type[flat] | type[byValue],
        domain: Sequence[ValueDomain],
        bound: Sequence[AggBound],
        *,
        accountant: Accountant[Any] | None = None,
    ) -> None:
        if not isinstance(value, pd.Series):
            raise TypeError("PrivAggSeries raw value must be a pd.Series")
        if layout is flat:
            layout = flat()
        elif layout is byValue:
            layout = byValue()
        if not isinstance(layout, (flat, byValue)):
            raise TypeError("PrivAggSeries.layout must be flat() or byValue()")

        self._value = value
        self._layout = layout
        self._domain = list(domain)
        self._bound = list(bound)
        init_accountant(self, accountant)

    @property
    def layout(self) -> flat | byValue:
        return self._layout

    @property
    def domain(self) -> list[ValueDomain]:
        return self._domain

    @property
    def bound(self) -> list[AggBound]:
        return self._bound

    @egrpc.property
    def accountant(self) -> Accountant[Any]:
        return self._accountant

    @accountant.setter
    def accountant(self, accountant: Accountant[Any]) -> None:
        assign_accountant(self, accountant)

    def reveal(
        self,
        *,
        eps: float | None = None,
        delta: float | None = None,
        rho: float | None = None,
        scale: float | None = None,
        mech: str = "laplace",
    ) -> pd.Series:
        from ..mechanism import _reveal_priv_agg_series

        return _reveal_priv_agg_series(
            self,
            eps=eps,
            delta=delta,
            rho=rho,
            scale=scale,
            mech=mech,
        )

@egrpc.remoteclass
class PrivAggDataFrame:
    def __init__(
        self,
        value: pd.DataFrame,
        layout: flat | byColumn | type[flat] | type[byColumn],
        domain: Sequence[ValueDomain],
        bound: Sequence[AggBound],
        *,
        accountant: Accountant[Any] | None = None,
    ) -> None:
        if not isinstance(value, pd.DataFrame):
            raise TypeError("PrivAggDataFrame raw value must be a pd.DataFrame")
        if layout is flat:
            layout = flat()
        elif layout is byColumn:
            layout = byColumn()
        if not isinstance(layout, (flat, byColumn)):
            raise TypeError("PrivAggDataFrame.layout must be flat() or byColumn()")

        self._value = value
        self._layout = layout
        self._domain = list(domain)
        self._bound = list(bound)
        init_accountant(self, accountant)

    @property
    def layout(self) -> flat | byColumn:
        return self._layout

    @property
    def domain(self) -> list[ValueDomain]:
        return self._domain

    @property
    def bound(self) -> list[AggBound]:
        return self._bound

    @egrpc.property
    def accountant(self) -> Accountant[Any]:
        return self._accountant

    @accountant.setter
    def accountant(self, accountant: Accountant[Any]) -> None:
        assign_accountant(self, accountant)

    def reveal(
        self,
        *,
        eps: float | None = None,
        delta: float | None = None,
        rho: float | None = None,
        scale: float | None = None,
        mech: str = "laplace",
    ) -> pd.DataFrame:
        from ..mechanism import _reveal_priv_agg_dataframe

        return _reveal_priv_agg_dataframe(
            self,
            eps=eps,
            delta=delta,
            rho=rho,
            scale=scale,
            mech=mech,
        )
