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

from typing import Any, Iterable, cast

from .accountants import (
    Accountant,
    AccountingGroup,
    DummyAccountant,
    ParallelAccountant,
    get_lsca_of_same_family,
)
from .util import DPError


def init_accountant(
    term: Any,
    accountant: Accountant[Any] | None = None,
    *,
    parents: Iterable[Any] = (),
    accounting_group: AccountingGroup | None = None,
) -> Accountant[Any]:
    """Initialize a term's accountant and accounting-group lineage.

    Root terms without an explicit accountant use ``DummyAccountant``.
    Derived terms inherit from one parent or join compatible parent
    accountants at their least shared common ancestor.
    """
    parent_list = list(parents)

    if len(parent_list) == 0:
        # Root term.
        if accountant is None:
            term._accountant = DummyAccountant()
            term._accounting_group = None
        else:
            term._accountant = accountant
            term._accounting_group = (
                accounting_group if accounting_group is not None else accountant.accounting_group
            )

    elif accountant is not None:
        # An explicit accountant is valid only for a single-parent term.
        if len(parent_list) != 1:
            raise ValueError("different accountant cannot be set for a term with multiple parents")
        term._accountant = accountant
        term._accounting_group = (
            accounting_group if accounting_group is not None else accountant.accounting_group
        )

    elif len(parent_list) == 1:
        # Single parent.
        term._accountant = parent_list[0].accountant
        term._accounting_group = parent_list[0]._accounting_group

    else:
        # Multiple parents.
        parent_accountants = [
            p.accountant
            for p in parent_list
            if not isinstance(p.accountant, DummyAccountant)
        ]
        if len(parent_accountants) == 0:
            # Dummy-backed parents do not contribute a privacy budget.
            term._accountant = parent_list[0].accountant
            term._accounting_group = None
        else:
            lsca_accountant = get_lsca_of_same_family(parent_accountants)
            term._accountant = (
                lsca_accountant.get_parent()
                if isinstance(lsca_accountant, ParallelAccountant)
                else lsca_accountant
            )
            term._accounting_group = term._accountant.accounting_group

    return cast(Accountant[Any], term._accountant)


def get_accountant(term: Any) -> Accountant[Any] | None:
    return getattr(term, "accountant", None)


def assign_accountant(term: Any, accountant: Accountant[Any]) -> None:
    if term._accounting_group is None:
        term._accountant = accountant
        return
    acc_group = accountant.accounting_group
    if acc_group is None or not acc_group.is_ancestor_or_same(term._accounting_group):
        raise DPError(
            "accountant's accounting_group must be an ancestor or the same as prisoner's accounting_group"
        )
    term._accountant = accountant


def set_accountant(term: Any, accountant: Accountant[Any]) -> Any:
    if hasattr(term, "accountant"):
        setattr(term, "accountant", accountant)
    return term


def inherited_accountant(inputs: Iterable[Any]) -> Accountant[Any]:
    parent_list = [value for value in inputs if hasattr(value, "accountant")]
    if len(parent_list) == 0:
        return DummyAccountant()
    if len(parent_list) == 1:
        return cast(Accountant[Any], parent_list[0].accountant)
    parent_accountants = [
        p.accountant
        for p in parent_list
        if not isinstance(p.accountant, DummyAccountant)
    ]
    if len(parent_accountants) == 0:
        return cast(Accountant[Any], parent_list[0].accountant)
    lsca_accountant = get_lsca_of_same_family(parent_accountants)
    return (
        lsca_accountant.get_parent()
        if isinstance(lsca_accountant, ParallelAccountant)
        else lsca_accountant
    )


def inherit_accountant(output: Any, *inputs: Any) -> Any:
    parents = tuple(value for value in inputs if hasattr(value, "accountant"))
    if isinstance(output, tuple):
        for item in output:
            if hasattr(item, "accountant"):
                init_accountant(item, parents=parents)
        return output
    if isinstance(output, list):
        for item in output:
            if hasattr(item, "accountant"):
                init_accountant(item, parents=parents)
        return output
    if hasattr(output, "accountant"):
        init_accountant(output, parents=parents)
    return output


def post_rule_inherit_accountant(
    output: Any,
    *,
    inputs: tuple[Any, ...],
    rule: str = "",
    kind: str = "",
) -> Any:
    return inherit_accountant(output, *inputs)


def post_rule_parallel_groupby_accountant(
    output: Any,
    *,
    inputs: tuple[Any, ...],
    rule: str = "",
    kind: str = "",
) -> Any:
    if not inputs:
        return output

    parent_term = inputs[0]
    if getattr(parent_term, "bound", None) != 1:
        raise DPError("Parallel composition requires adjacent databases (max_distance=1)")

    if isinstance(output, tuple):
        items = list(output)
    elif isinstance(output, list):
        items = output
    else:
        items = [output]

    parent_accountant = inherited_accountant((parent_term,))
    child_accountants = parent_accountant.create_parallel_accountants(len(items))
    for item, child_accountant in zip(items, child_accountants, strict=True):
        init_accountant(item, child_accountant, parents=(parent_term,))
    return output
