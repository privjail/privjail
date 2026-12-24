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

import math
import egrpc

from .accountant import assign_accountant, init_accountant, post_rule_inherit_accountant
from .accountants import Accountant


# auto-generated from `PrivJail.forgetDimIntRule` (template `@privjail: def_function`)
@egrpc.function
def _forget_dim(x1: PrivDimInt) -> PrivInt:
    def __rule():
        return x1._base
    return post_rule_inherit_accountant(__rule(), inputs=(x1,), rule="PrivJail.forgetDimIntRule", kind="function")


def _quantize_public_float(value: object, k: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("public scalar must be an int or float")
    value_float = float(value)
    if not math.isfinite(value_float):
        raise ValueError("public scalar must be finite")
    return int(round(value_float * (2**int(k))))


@egrpc.remoteclass
class PrivInt:
    # Verified methods generated from Lean are inserted here by
    # privjail-lean/extract_privjail_python.lean.

    # auto-generated from `PrivJail.addIntRule` (template `@privjail: def_method`)
    @egrpc.method
    def _add_priv(self, x1: PrivInt) -> PrivInt:
        def __rule():
            v1 = self
            v2 = x1
            return PrivInt(value=(v1._value + v2._value), bound=(v1._bound + v2._bound))
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.addIntRule", kind="method")

    # auto-generated from `PrivJail.addConstIntRule` (template `@privjail: def_method`)
    @egrpc.method
    def _add_const(self, x1: int) -> PrivInt:
        def __rule():
            v = self
            k = x1
            return PrivInt(value=(v._value + k), bound=v._bound)
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.addConstIntRule", kind="method")

    # auto-generated from `PrivJail.subIntRule` (template `@privjail: def_method`)
    @egrpc.method
    def _sub_priv(self, x1: PrivInt) -> PrivInt:
        def __rule():
            v1 = self
            v2 = x1
            return PrivInt(value=(v1._value - v2._value), bound=(v1._bound + v2._bound))
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.subIntRule", kind="method")

    # auto-generated from `PrivJail.mulConstIntRule` (template `@privjail: def_method`)
    @egrpc.method
    def _mul_const(self, x1: int) -> PrivInt:
        def __rule():
            v = self
            k = x1
            return PrivInt(value=(k * v._value), bound=(abs(k) * v._bound))
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.mulConstIntRule", kind="method")

    # auto-generated from `PrivJail.negIntRule` (template `@privjail: def_method`)
    @egrpc.method
    def __neg__(self) -> PrivInt:
        def __rule():
            return PrivInt(value=(-self._value), bound=self._bound)
        return post_rule_inherit_accountant(__rule(), inputs=(self,), rule="PrivJail.negIntRule", kind="method")

    def __init__(
        self,
        value: int,
        bound: int,
        *,
        accountant: Accountant | None = None,
    ) -> None:
        self._value = int(value)
        self._bound = int(bound)
        init_accountant(self, accountant)

    @egrpc.property
    def accountant(self) -> Accountant:
        return self._accountant

    @accountant.setter
    def accountant(self, accountant: Accountant) -> None:
        assign_accountant(self, accountant)

    def __str__(self) -> str:
        return "<*** (int)>"

    def __repr__(self) -> str:
        return "<*** (int)>"

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, PrivInt)
            and self._value == other._value
            and self._bound == other._bound
        )

    def __add__(self, other: object) -> "PrivInt":
        if isinstance(other, PrivDimInt):
            return self._add_priv(other._forget())
        if isinstance(other, PrivInt):
            return self._add_priv(other)
        if isinstance(other, bool) or not isinstance(other, int):
            return NotImplemented
        return self._add_const(int(other))

    def __radd__(self, other: object) -> "PrivInt":
        if isinstance(other, bool) or not isinstance(other, int):
            return NotImplemented
        return self._add_const(int(other))

    def __sub__(self, other: object) -> "PrivInt":
        if isinstance(other, PrivDimInt):
            return self._sub_priv(other._forget())
        if isinstance(other, PrivInt):
            return self._sub_priv(other)
        return NotImplemented

    def __mul__(self, other: object) -> "PrivInt":
        if isinstance(other, (PrivInt, PrivDimInt)):
            raise TypeError(
                "PrivInt * PrivInt is not a verified rule. Use a public int multiplier."
            )
        if isinstance(other, bool) or not isinstance(other, int):
            return NotImplemented
        return self._mul_const(int(other))

    def __rmul__(self, other: object) -> "PrivInt":
        return self * other

    def reveal(self, eps: float | None = None) -> float:
        from .mechanism import _reveal_priv_int

        return _reveal_priv_int(self, eps=eps)


@egrpc.remoteclass
class PrivFloat:
    # Verified methods generated from Lean are inserted here by
    # privjail-lean/extract_privjail_python.lean.

    # auto-generated from `PrivJail.privFloatScaleKRule` (template `@privjail: def_property`)
    @egrpc.property
    def _scale_k(self) -> int:
        return self._k

    # auto-generated from `PrivJail.addConstScaledFloatRule` (template `@privjail: def_method`)
    @egrpc.method
    def _add_const_scaled(self, x1: int) -> PrivFloat:
        def __rule():
            v = self
            z = x1
            return PrivFloat(valueInt=(v._valueInt + z), k=v._k, boundInt=v._boundInt)
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.addConstScaledFloatRule", kind="method")

    # auto-generated from `PrivJail.subConstScaledFloatRule` (template `@privjail: def_method`)
    @egrpc.method
    def _sub_const_scaled(self, x1: int) -> PrivFloat:
        def __rule():
            v = self
            z = x1
            return PrivFloat(valueInt=(v._valueInt - z), k=v._k, boundInt=v._boundInt)
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.subConstScaledFloatRule", kind="method")

    # auto-generated from `PrivJail.mulConstScaledFloatRule` (template `@privjail: def_method`)
    @egrpc.method
    def _mul_const_scaled(self, x1: int, x2: int) -> PrivFloat:
        def __rule():
            v = self
            z = x1
            k = x2
            return PrivFloat(valueInt=(z * v._valueInt), k=(v._k + k), boundInt=(abs(z) * v._boundInt))
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1, x2), rule="PrivJail.mulConstScaledFloatRule", kind="method")

    def __init__(
        self,
        valueInt: int,
        k: int,
        boundInt: int,
        *,
        accountant: Accountant | None = None,
    ) -> None:
        self._valueInt = int(valueInt)
        self._k = int(k)
        self._boundInt = int(boundInt)
        init_accountant(self, accountant)

    @egrpc.property
    def accountant(self) -> Accountant:
        return self._accountant

    @accountant.setter
    def accountant(self, accountant: Accountant) -> None:
        assign_accountant(self, accountant)

    def __str__(self) -> str:
        return "<*** (float)>"

    def __repr__(self) -> str:
        return "<*** (float)>"

    def __add__(self, other: object) -> "PrivFloat":
        if isinstance(other, bool) or not isinstance(other, (int, float)):
            return NotImplemented
        return self._add_const_scaled(_quantize_public_float(other, self._scale_k))

    def __radd__(self, other: object) -> "PrivFloat":
        return self + other

    def __sub__(self, other: object) -> "PrivFloat":
        if isinstance(other, bool) or not isinstance(other, (int, float)):
            return NotImplemented
        return self._sub_const_scaled(_quantize_public_float(other, self._scale_k))

    def __mul__(self, other: object) -> "PrivFloat":
        if isinstance(other, bool) or not isinstance(other, (int, float)):
            return NotImplemented
        scale_k = self._scale_k
        factor_int = _quantize_public_float(other, scale_k)
        return self._mul_const_scaled(factor_int, scale_k)

    def __rmul__(self, other: object) -> "PrivFloat":
        return self * other

    def reveal(self, eps: float | None = None) -> float:
        from .mechanism import _reveal_priv_float

        return _reveal_priv_float(self, eps=eps)


@egrpc.remoteclass
class PrivDimInt:
    # Verified methods generated from Lean are inserted here by
    # privjail-lean/extract_privjail_python.lean.

    # auto-generated from `PrivJail.mulConstDimIntRule` (template `@privjail: def_method`)
    @egrpc.method
    def _mul_const(self, x1: int) -> PrivDimInt:
        def __rule():
            v = self
            k = x1
            if (k < 0):
                raise ValueError()
            else:
                return PrivDimInt(base=PrivInt(value=(k * v._base._value), bound=(abs(k) * v._base._bound)), align=v._align, scale=(abs(k) * v._scale))
        return post_rule_inherit_accountant(__rule(), inputs=(self, x1), rule="PrivJail.mulConstDimIntRule", kind="method")

    def __init__(
        self,
        base: PrivInt,
        align: int,
        scale: int,
        *,
        accountant: Accountant | None = None,
    ) -> None:
        if not isinstance(base, PrivInt):
            raise TypeError("PrivDimInt base must be a PrivInt")
        self._base = base
        self._align = int(align)
        self._scale = int(scale)
        init_accountant(self, accountant, parents=(base,))

    @egrpc.property
    def accountant(self) -> Accountant:
        return self._accountant

    @accountant.setter
    def accountant(self, accountant: Accountant) -> None:
        assign_accountant(self, accountant)

    def __str__(self) -> str:
        return "<*** (dim int)>"

    def __repr__(self) -> str:
        return "<*** (dim int)>"

    def _forget(self) -> PrivInt:
        return _forget_dim(self)

    def __add__(self, other: object) -> PrivInt:
        return self._forget() + other

    def __radd__(self, other: object) -> PrivInt:
        return self._forget().__radd__(other)

    def __sub__(self, other: object) -> PrivInt:
        return self._forget() - other

    def __neg__(self) -> PrivInt:
        return -self._forget()

    def __mul__(self, other: object) -> "PrivDimInt":
        if isinstance(other, (PrivInt, PrivDimInt)):
            raise TypeError(
                "PrivDimInt * PrivInt is not a verified rule. Use a public int multiplier."
            )
        if isinstance(other, bool) or not isinstance(other, int):
            return NotImplemented
        return self._mul_const(int(other))

    def __rmul__(self, other: object) -> "PrivDimInt":
        return self * other

    def reveal(self, eps: float | None = None) -> float:
        return self._forget().reveal(eps=eps)
