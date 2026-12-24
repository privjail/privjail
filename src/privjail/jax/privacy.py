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

# Remote privacy contexts (pj.RDP, pj.zCDP) for JAX arrays: the same
# server-side operations as in privjail.privacy, specialized for PrivArray
# refs so that egrpc can deserialize them.

from __future__ import annotations
from typing import Any

import egrpc

from ..accountants import Accountant
from ..privacy import _rdp_enter_tuple_impl, _zcdp_enter_tuple_impl, _rdp_exit_impl
from .array import PrivArray

@egrpc.function
def rdp_enter_impl(
    terms: tuple[PrivArray, ...],
    alpha: list[float],
    eps: float,
    limit_delta: float,
    prepaid: bool,
    delta: float | None,
) -> tuple[Accountant[Any] | None, ...]:
    return _rdp_enter_tuple_impl.__wrapped__(terms, alpha, eps, limit_delta, prepaid, delta)  # type: ignore[attr-defined,no-any-return]

@egrpc.function
def zcdp_enter_impl(
    terms: tuple[PrivArray, ...],
    eps: float,
    limit_delta: float,
    prepaid: bool,
    delta: float | None,
) -> tuple[Accountant[Any] | None, ...]:
    return _zcdp_enter_tuple_impl.__wrapped__(terms, eps, limit_delta, prepaid, delta)  # type: ignore[attr-defined,no-any-return]

@egrpc.function
def exit_impl(terms: tuple[PrivArray, ...], old: tuple[Accountant[Any] | None, ...]) -> None:
    _rdp_exit_impl.__wrapped__(terms, old)  # type: ignore[attr-defined]
