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

from .runtime import none, some


@egrpc.dataclass
class row:
    marker: bool

    def __init__(self, marker: bool = True) -> None:
        # egrpc oneof fields need at least one serialized field to mark
        # presence. `row` carries no semantic payload; this marker is only a
        # transport tag.
        self.marker = True

    def __repr__(self) -> str:
        return "row()"

    def __eq__(self, other: object) -> bool:
        return type(other) is row


def _normalize_max_freq(maxFreq: int | some[int] | none | None) -> some[int] | none:
    option: some[int] | none
    if isinstance(maxFreq, some):
        option = maxFreq
    elif isinstance(maxFreq, none):
        option = maxFreq
    elif maxFreq is None:
        option = none()
    else:
        option = some(int(maxFreq))
    if isinstance(option, some) and option.payload < 0:
        raise ValueError("maxFreq must be nonnegative")
    return option


@egrpc.dataclass
class user:
    __match_args__ = ("keyCol", "maxFreqOption")

    keyCol: int
    maxFreqOption: some[int] | none

    def __init__(
        self,
        keyCol: int,
        maxFreq: int | some[int] | none | None = None,
        maxFreqOption: some[int] | none | None = None,
        _maxFreqOption: some[int] | none | None = None,
    ) -> None:
        self.keyCol = int(keyCol)
        if maxFreqOption is not None:
            if maxFreq is not None:
                raise TypeError("user() received both maxFreq and maxFreqOption")
            maxFreq = maxFreqOption
        if _maxFreqOption is not None:
            if maxFreq is not None:
                raise TypeError("user() received both maxFreq and _maxFreqOption")
            maxFreq = _maxFreqOption
        self.maxFreqOption = _normalize_max_freq(maxFreq)
        self.__post_init__()

    def __post_init__(self) -> None:
        if self.keyCol < 0:
            raise ValueError("keyCol must be nonnegative")

    @property
    def maxFreq(self) -> int | None:
        if isinstance(self.maxFreqOption, some):
            return self.maxFreqOption.payload
        return None

    def __repr__(self) -> str:
        return f"user(keyCol={self.keyCol!r}, maxFreq={self.maxFreq!r})"


@egrpc.dataclass
class series_user:
    __match_args__ = ("maxFreqOption",)

    maxFreqOption: some[int] | none

    def __init__(
        self,
        maxFreq: int | some[int] | none | None = None,
        maxFreqOption: some[int] | none | None = None,
        _maxFreqOption: some[int] | none | None = None,
    ) -> None:
        if maxFreqOption is not None:
            if maxFreq is not None:
                raise TypeError("series_user() received both maxFreq and maxFreqOption")
            maxFreq = maxFreqOption
        if _maxFreqOption is not None:
            if maxFreq is not None:
                raise TypeError("series_user() received both maxFreq and _maxFreqOption")
            maxFreq = _maxFreqOption
        self.maxFreqOption = _normalize_max_freq(maxFreq)

    @property
    def maxFreq(self) -> int | None:
        if isinstance(self.maxFreqOption, some):
            return self.maxFreqOption.payload
        return None

    def __repr__(self) -> str:
        return f"series_user(maxFreq={self.maxFreq!r})"
