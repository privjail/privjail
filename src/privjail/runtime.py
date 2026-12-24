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
from collections.abc import Callable
from typing import Any, Generic, TypeVar

counter: int = 0

T = TypeVar("T")


def eval_context(ctx: Any, thunk: Callable[[], T]) -> T:
    """Evaluate one generated expression under its declared Python context."""
    with ctx:
        return thunk()


@dataclass(frozen=True)
class some(Generic[T]):  # noqa: A001
    payload: T


class none:  # noqa: A001
    __match_args__: tuple[str, ...] = ()

    def __repr__(self) -> str:
        return "none()"

    def __eq__(self, other: object) -> bool:
        return type(other) is none


@dataclass(frozen=True)
class ok(Generic[T]):  # noqa: A001
    payload: T


@dataclass(frozen=True)
class error(Generic[T]):  # noqa: A001
    payload: T


class PrivJailError(Exception):
    pass


class ShapeMismatchError(PrivJailError):
    pass


class AlignmentMismatchError(PrivJailError):
    pass


class DomainMismatchError(PrivJailError):
    pass


class DomainUnboundedError(PrivJailError):
    pass


def reset_counter() -> None:
    global counter
    counter = 0
