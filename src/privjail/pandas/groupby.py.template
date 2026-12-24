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

from collections.abc import Iterator, Sequence as SequenceABC
from typing import TYPE_CHECKING

import pandas as pd

from .aggregate import PrivAggDataFrame, PrivAggSeries
from .domain import BoolCategorical, FloatCategorical, IntCategorical, StringCategorical

if TYPE_CHECKING:
    from .dataframe import PrivDataFrame


class PrivDataFrameGroupBy:
    def __init__(self, df: PrivDataFrame, key: str | SequenceABC[str]) -> None:
        if isinstance(key, str):
            self._key: str | list[str] = key
        elif isinstance(key, SequenceABC) and all(isinstance(k, str) for k in key):
            keys = list(key)
            if len(keys) != 2:
                raise NotImplementedError(
                    "PrivDataFrame.groupby currently supports exactly two column names"
                )
            self._key = keys
        else:
            raise TypeError(
                "PrivDataFrame.groupby expects a column-name string or a sequence of strings"
            )
        self._df = df

    def _single_key(self, op: str) -> str:
        if not isinstance(self._key, str):
            raise NotImplementedError(f"PrivDataFrameGroupBy.{op} supports only one groupby key")
        return self._key

    def _key_categories(self) -> list[int | bool | float | str]:
        key = self._single_key("iteration")
        columns = list(self._df.columns)
        try:
            domain = self._df.domain[columns.index(key)]
        except ValueError as exc:
            raise KeyError(key) from exc
        spec = domain.spec
        if isinstance(spec, IntCategorical):
            return list(spec.cats)
        if isinstance(spec, BoolCategorical):
            return list(spec.cats)
        if isinstance(spec, StringCategorical):
            return list(spec.cats)
        if isinstance(spec, FloatCategorical):
            return list(spec.cats)
        raise TypeError("PrivDataFrame.groupby iteration requires a categorical key domain")

    def groups(self) -> list[tuple[int | bool | float | str, PrivDataFrame]]:
        from .dataframe import _groupby_groups_by_name

        key = self._single_key("groups")
        return list(zip(self._key_categories(), _groupby_groups_by_name(self._df, key)))

    def __iter__(self) -> Iterator[tuple[int | bool | float | str, PrivDataFrame]]:
        yield from self.groups()

    def __getitem__(self, columns: str | list[str]) -> PrivDataFrameGroupBy:
        key = self._single_key("__getitem__")
        if isinstance(columns, str):
            selected = [key, columns]
        elif isinstance(columns, SequenceABC):
            selected = [key, *list(columns)]
        else:
            raise TypeError("PrivDataFrameGroupBy column selection requires a string or sequence")
        return PrivDataFrameGroupBy(self._df.select_columns(selected), key)

    def head(self, n: int) -> PrivDataFrame:
        key = self._single_key("head")
        if not isinstance(n, int):
            raise TypeError("PrivDataFrameGroupBy.head requires an integer row count")
        return self._df._head_by_user_by_name(key, n)

    def size(self) -> PrivAggSeries:
        from .dataframe import _groupby_size_by_name, _groupby_size_by_names2

        if isinstance(self._key, str):
            return _groupby_size_by_name(self._df, self._key)
        return _groupby_size_by_names2(self._df, self._key[0], self._key[1])

    def sum(self) -> PrivAggDataFrame:
        from .dataframe import _groupby_sum_by_name

        key = self._single_key("sum")
        return _groupby_sum_by_name(self._df, key)

    def mean(self, eps: float) -> pd.DataFrame:
        df_sum = self.sum()
        ser_size = self.size()

        n_cols = len(self._df.columns) - 1
        eps_each = eps / (n_cols + 1)

        return df_sum.reveal(eps=eps_each * n_cols).div(ser_size.reveal(eps=eps_each), axis=0)
