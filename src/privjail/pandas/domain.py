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

import builtins
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from dataclasses import field
from typing import Any, Literal, Sequence, TypeAlias

import egrpc
import numpy as np
import pandas as pd

from ..numpy.domain import DomainError
from ..util import ElementType


@egrpc.dataclass
class Domain(ABC):
    # Copy-first public metadata shape from legacy `privjail.pandas.domain`.
    # This is a public schema view, not the internal domain representation
    # used by verified rules.
    dtype: str

    @abstractmethod
    def type(self) -> type:
        pass


@egrpc.dataclass
class BoolDomain(Domain):
    dtype: str = "bool"

    def type(self) -> type:
        return builtins.bool


@egrpc.dataclass
class RealDomain(Domain):
    range: tuple[int | float | None, int | float | None]

    def type(self) -> type:
        return int if self.dtype in ("int64", "Int64", "uint64") else float


@egrpc.dataclass
class StrDomain(Domain):
    dtype: str = "string"

    def type(self) -> type:
        return str


@egrpc.dataclass
class CategoryDomain(Domain):
    dtype: str = "categories"
    categories: Sequence[ElementType] = field(default_factory=list)

    def type(self) -> type:
        assert len(self.categories) > 0
        return type(self.categories[0])


PublicDomain = BoolDomain | RealDomain | StrDomain | CategoryDomain


@egrpc.dataclass
@dataclass(frozen=True)
class IntDomain:
    lo: int | None = None
    hi: int | None = None

    def __post_init__(self) -> None:
        if self.lo is not None and not isinstance(self.lo, int):
            raise TypeError("lo must be int or None")
        if self.hi is not None and not isinstance(self.hi, int):
            raise TypeError("hi must be int or None")
        if self.lo is not None and self.hi is not None and self.lo > self.hi:
            raise ValueError("lo must be <= hi")

    @property
    def lo_(self) -> int | None:
        return self.lo

    @property
    def hi_(self) -> int | None:
        return self.hi

    def contains(self, value: Any) -> builtins.bool:
        if not isinstance(value, (int, np.integer)) or isinstance(value, builtins.bool):
            return False
        n = int(value)
        if self.lo is not None and n < self.lo:
            return False
        if self.hi is not None and n > self.hi:
            return False
        return True


def interval(lo: int, hi: int) -> IntDomain:
    return IntDomain(lo=lo, hi=hi)


@egrpc.dataclass
@dataclass(frozen=True)
class IntAny:
    pass


@egrpc.dataclass
@dataclass(frozen=True)
class IntRange:
    interval: IntDomain


@egrpc.dataclass
@dataclass(frozen=True)
class IntCategorical:
    cats: tuple[int, ...]

    def __init__(self, cats: Sequence[int]):
        object.__setattr__(self, "cats", tuple(int(c) for c in cats))


@egrpc.dataclass
@dataclass(frozen=True)
class BoolCategorical:
    cats: tuple[builtins.bool, ...]

    def __init__(self, cats: Sequence[builtins.bool]):
        object.__setattr__(self, "cats", tuple(builtins.bool(c) for c in cats))


@egrpc.dataclass
@dataclass(frozen=True)
class StringCategorical:
    cats: tuple[str, ...]

    def __init__(self, cats: Sequence[str]):
        object.__setattr__(self, "cats", tuple(str(c) for c in cats))


@egrpc.dataclass
@dataclass(frozen=True)
class FloatCategorical:
    cats: tuple[float, ...]

    def __init__(self, cats: Sequence[float]):
        out = tuple(float(c) for c in cats)
        if not builtins.all(math.isfinite(c) for c in out):
            raise ValueError("float categorical values must be finite")
        if len({c.hex() for c in out}) != len(out):
            raise ValueError("float categorical values must have unique IEEE-754 bit patterns")
        pandas_keys = tuple("zero" if c == 0.0 else c.hex() for c in out)
        if len(set(pandas_keys)) != len(out):
            raise ValueError(
                "float categorical values must have unique pandas equality keys"
            )
        object.__setattr__(self, "cats", out)


@egrpc.dataclass
@dataclass(frozen=True)
class FloatDomain:
    lo: float
    hi: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.lo) or not math.isfinite(self.hi):
            raise ValueError("float interval endpoints must be finite")
        if self.lo > self.hi:
            raise ValueError("lo must be <= hi")

    def contains(self, value: Any) -> builtins.bool:
        try:
            x = float(value)
        except (TypeError, ValueError):
            return False
        return math.isfinite(x) and self.lo <= x <= self.hi


def floatInterval(lo: float, hi: float) -> FloatDomain:
    return FloatDomain(float(lo), float(hi))


@egrpc.dataclass
@dataclass(frozen=True)
class FloatRange:
    interval: FloatDomain


def any() -> IntAny:  # noqa: A001
    return IntAny()


def intRange(d: IntDomain) -> IntRange:
    return IntRange(d)


def intCategorical(cats: Sequence[int]) -> IntCategorical:
    return IntCategorical(cats)


def uintCategorical(cats: Sequence[int]) -> IntCategorical:
    return IntCategorical(cats)


def boolCategorical(cats: Sequence[builtins.bool]) -> BoolCategorical:
    return BoolCategorical(cats)


def stringCategorical(cats: Sequence[str]) -> StringCategorical:
    return StringCategorical(cats)


def floatCategorical(cats: Sequence[float]) -> FloatCategorical:
    return FloatCategorical(cats)


def floatRange(d: FloatDomain) -> FloatRange:
    return FloatRange(d)


ValueKindName = Literal["int64", "uint64", "bool", "string", "float64"]

IntSpec: TypeAlias = IntAny | IntRange | IntCategorical
UIntSpec: TypeAlias = IntAny | IntCategorical
BoolSpec: TypeAlias = IntAny | BoolCategorical
StringSpec: TypeAlias = IntAny | StringCategorical
FloatSpec: TypeAlias = IntAny | FloatRange | FloatCategorical


def is_missing_value(value: Any) -> builtins.bool:
    try:
        return builtins.bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


class _ValueDomain:
    spec: object

    @property
    def kind(self) -> ValueKindName:
        raise NotImplementedError

    @property
    def nullable(self) -> builtins.bool:
        return False

    def contains(self, value: Any) -> builtins.bool:
        if is_missing_value(value):
            return self.nullable
        spec = self.spec
        if isinstance(spec, IntAny):
            return True
        if isinstance(spec, IntRange):
            return spec.interval.contains(value)
        if isinstance(spec, IntCategorical):
            if is_missing_value(value):
                return False
            try:
                return int(value) in spec.cats
            except (TypeError, ValueError):
                return False
        if isinstance(spec, BoolCategorical):
            return builtins.bool(value) in spec.cats
        if isinstance(spec, StringCategorical):
            return isinstance(value, str) and value in spec.cats
        if isinstance(spec, FloatCategorical):
            try:
                x = float(value)
            except (TypeError, ValueError):
                return False
            return math.isfinite(x) and x.hex() in {c.hex() for c in spec.cats}
        if isinstance(spec, FloatRange):
            return spec.interval.contains(value)
        raise TypeError(f"unsupported domain spec: {type(spec).__name__}")


@egrpc.dataclass
@dataclass(frozen=True)
class int64(_ValueDomain):  # noqa: A001
    spec: IntSpec

    @property
    def kind(self) -> ValueKindName:
        return "int64"


@egrpc.dataclass
@dataclass(frozen=True)
class nullableInt64(_ValueDomain):  # noqa: N801
    spec: IntSpec

    @property
    def kind(self) -> ValueKindName:
        return "int64"

    @property
    def nullable(self) -> builtins.bool:
        return True


@egrpc.dataclass
@dataclass(frozen=True)
class uint64(_ValueDomain):  # noqa: A001
    spec: UIntSpec

    @property
    def kind(self) -> ValueKindName:
        return "uint64"


@egrpc.dataclass
@dataclass(frozen=True)
class nullableUInt64(_ValueDomain):  # noqa: N801
    spec: UIntSpec

    @property
    def kind(self) -> ValueKindName:
        return "uint64"

    @property
    def nullable(self) -> builtins.bool:
        return True


@egrpc.dataclass
@dataclass(frozen=True)
class bool(_ValueDomain):  # noqa: A001
    spec: BoolSpec

    @property
    def kind(self) -> ValueKindName:
        return "bool"


@egrpc.dataclass
@dataclass(frozen=True)
class nullableBool(_ValueDomain):  # noqa: N801
    spec: BoolSpec

    @property
    def kind(self) -> ValueKindName:
        return "bool"

    @property
    def nullable(self) -> builtins.bool:
        return True


@egrpc.dataclass
@dataclass(frozen=True)
class string(_ValueDomain):  # noqa: A001
    spec: StringSpec

    @property
    def kind(self) -> ValueKindName:
        return "string"


@egrpc.dataclass
@dataclass(frozen=True)
class nullableString(_ValueDomain):  # noqa: N801
    spec: StringSpec

    @property
    def kind(self) -> ValueKindName:
        return "string"

    @property
    def nullable(self) -> builtins.bool:
        return True


@egrpc.dataclass
@dataclass(frozen=True)
class float64(_ValueDomain):  # noqa: A001
    spec: FloatSpec

    @property
    def kind(self) -> ValueKindName:
        return "float64"


@egrpc.dataclass
@dataclass(frozen=True)
class nullableFloat64(_ValueDomain):  # noqa: N801
    spec: FloatSpec

    @property
    def kind(self) -> ValueKindName:
        return "float64"

    @property
    def nullable(self) -> builtins.bool:
        return True


ValueDomain: TypeAlias = (
    int64
    | nullableInt64
    | uint64
    | nullableUInt64
    | bool
    | nullableBool
    | string
    | nullableString
    | float64
    | nullableFloat64
)


def non_nullable_domain(domain: ValueDomain) -> ValueDomain:
    if isinstance(domain, nullableInt64):
        return int64(domain.spec)
    if isinstance(domain, nullableUInt64):
        return uint64(domain.spec)
    if isinstance(domain, nullableBool):
        return bool(domain.spec)
    if isinstance(domain, nullableString):
        return string(domain.spec)
    if isinstance(domain, nullableFloat64):
        return float64(domain.spec)
    return domain


def public_domain_view(domain: ValueDomain) -> PublicDomain:
    spec = domain.spec
    if isinstance(spec, IntAny):
        dtype = "Int64" if domain.nullable and domain.kind == "int64" else domain.kind
        return RealDomain(dtype=dtype, range=(None, None))
    if isinstance(spec, IntRange):
        dtype = "Int64" if domain.nullable and domain.kind == "int64" else domain.kind
        return RealDomain(dtype=dtype, range=(spec.interval.lo, spec.interval.hi))
    if isinstance(spec, FloatRange):
        dtype = "Float64" if domain.nullable and domain.kind == "float64" else domain.kind
        return RealDomain(dtype=dtype, range=(spec.interval.lo, spec.interval.hi))
    if isinstance(spec, IntCategorical):
        return CategoryDomain(categories=list(spec.cats))
    if isinstance(spec, BoolCategorical):
        return CategoryDomain(categories=list(spec.cats))
    if isinstance(spec, StringCategorical):
        return CategoryDomain(categories=list(spec.cats))
    if isinstance(spec, FloatCategorical):
        return CategoryDomain(categories=list(spec.cats))
    raise TypeError(f"unsupported domain spec: {type(spec).__name__}")


def pandas_dtype_kind(dtype: Any) -> ValueKindName:
    dtype = pd.api.types.pandas_dtype(dtype)
    if isinstance(dtype, pd.CategoricalDtype):
        categories = list(dtype.categories)
        if categories and builtins.all(isinstance(x, str) for x in categories):
            return "string"
        if categories and builtins.all(isinstance(x, (int, np.integer)) and not isinstance(x, builtins.bool) for x in categories):
            return "int64"
        if categories and builtins.all(isinstance(x, (builtins.bool, np.bool_)) for x in categories):
            return "bool"
        if categories and builtins.all(isinstance(x, (float, np.floating)) for x in categories):
            return "float64"
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    if pd.api.types.is_unsigned_integer_dtype(dtype):
        return "uint64"
    if pd.api.types.is_integer_dtype(dtype):
        return "int64"
    if dtype == np.dtype("object") or pd.api.types.is_string_dtype(dtype):
        return "string"
    if pd.api.types.is_float_dtype(dtype):
        return "float64"
    raise DomainError(f"unsupported pandas dtype: {dtype}")


def check_series_domain(value: pd.Series[Any], domain: ValueDomain) -> None:
    if value.isna().any() and not domain.nullable:
        raise DomainError("series values include missing values, which are not yet supported")
    actual = pandas_dtype_kind(value.dtype)
    if actual != domain.kind:
        raise DomainError(f"dtype/domain mismatch: value is {actual}, domain is {domain.kind}")

    spec = domain.spec
    if isinstance(spec, IntAny):
        return

    present = value.dropna()
    valid = True
    if isinstance(spec, IntRange):
        lo = spec.interval.lo
        hi = spec.interval.hi
        valid = builtins.bool(
            (lo is None or present.ge(lo).all())
            and (hi is None or present.le(hi).all())
        )
    elif isinstance(spec, FloatRange):
        numeric = present.to_numpy(dtype=np.float64, na_value=np.nan)
        valid = builtins.bool(
            np.isfinite(numeric).all()
            and (numeric >= spec.interval.lo).all()
            and (numeric <= spec.interval.hi).all()
        )
    elif isinstance(spec, FloatCategorical):
        allowed_bits = {np.float64(value).view(np.uint64).item() for value in spec.cats}
        numeric = present.to_numpy(dtype=np.float64, na_value=np.nan)
        actual_bits = numeric.view(np.uint64)
        valid = builtins.bool(
            np.isfinite(numeric).all()
            and builtins.all(bit in allowed_bits for bit in actual_bits)
        )
    elif isinstance(spec, (IntCategorical, BoolCategorical, StringCategorical)):
        valid = builtins.bool(present.isin(spec.cats).all())
    else:
        valid = builtins.all(domain.contains(x) for x in present)

    if not valid:
        raise DomainError("series values do not satisfy domain")


def check_dataframe_domain(value: pd.DataFrame, domain: Sequence[ValueDomain]) -> None:
    if len(domain) != len(value.columns):
        raise DomainError("dataframe domain length must match number of columns")
    for i, col_domain in enumerate(domain):
        try:
            check_series_domain(value.iloc[:, i], col_domain)
        except DomainError as exc:
            raise DomainError(f"column {value.columns[i]!r}: {exc}") from exc
