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

import pandas as pd
import privjail as pj
import privjail.runtime as runtime


def test_reset_counter_updates_runtime_module() -> None:
    runtime.counter = 5

    pj.reset_counter()

    assert runtime.counter == 0


def test_accountant_inheritance_hook() -> None:
    accountant = pj.DummyAccountant()
    src = pj.PrivSeries(
        value=pd.Series([1], dtype="int64"),
        domain=pj.int64(pj.any()),
        align=0,
        bound=1,
        maxRecords=1,
        accountant=accountant,
    )
    out = pj.PrivSeries(
        value=pd.Series([1], dtype="int64"),
        domain=pj.int64(pj.any()),
        align=0,
        bound=1,
        maxRecords=1,
    )

    result = pj.post_rule_inherit_accountant(
        out, inputs=(src,), rule="demo", kind="series"
    )

    assert result is out
    assert out.accountant is accountant


def test_accountant_hook_ignores_public_tuple_outputs() -> None:
    accountant = pj.DummyAccountant()
    src = pj.PrivSeries(
        value=pd.Series([1], dtype="int64"),
        domain=pj.int64(pj.any()),
        align=0,
        bound=1,
        maxRecords=1,
        accountant=accountant,
    )
    out = pj.PrivSeries(
        value=pd.Series([1], dtype="int64"),
        domain=pj.int64(pj.any()),
        align=0,
        bound=1,
        maxRecords=1,
    )

    result = pj.post_rule_inherit_accountant(
        (out, 3),
        inputs=(src,),
        rule="demo",
        kind="function",
    )

    assert result == (out, 3)
    assert out.accountant is accountant
