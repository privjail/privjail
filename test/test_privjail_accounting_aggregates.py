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

import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import privjail as pj
import privjail.numpy as pnp
import privjail.pandas as ppd
import privjail.runtime as runtime
from privjail.accountants import (
    ApproxDPAccountant,
    PureDPAccountant,
    RDPAccountant,
    RDPSubsamplingAccountant,
    zCDPAccountant,
)
from privjail.mechanism import (
    classical_gaussian_coefficient,
    eps_from_sigma_delta,
    resolve_gaussian_budget,
    resolve_gaussian_params_approx,
    sigma_from_eps_delta,
)
from privjail.util import DPError

from test.runtime_support import (
    PROJECT_ROOT,
    _patch_inherit_accountant_hook,
    _privjail_server_command,
    _unused_localhost_port,
    _write_dataset_registry,
)


def test_privjail_rdp_tuple_budget_uses_approx_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = np.array([[3, 4], [1, 2]], dtype=np.int64)
    arr = pj.PrivNDArray(
        value=value,
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=0,
        bound=1,
        domain=pj.ndDomainInt64(linf=5),
        maxRecords=2,
        accountant=ApproxDPAccountant(),
    )

    monkeypatch.setattr(
        np.random,
        "normal",
        lambda *, loc, scale, size=None: np.asarray(loc, dtype=np.float64),
    )

    with pj.RDP([arr], alpha=[2.0, 4.0], budget_limit=(5.0, 1e-5), prepaid=True):
        assert isinstance(arr.accountant.parent, ApproxDPAccountant)
        assert arr.accountant.parent.budget_spent == pytest.approx((0.0, 1e-5))

        total = pj.clip_norm(arr, bound=5, ord=2).sum(axis=0)
        total.reveal(mech="gaussian", scale=10.0)

        eps, delta = arr.accountant.parent.budget_spent
        assert eps > 0.0
        assert delta == pytest.approx(1e-5)


def test_privjail_aggregate_reveal_uses_legacy_laplace_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import privjail.mechanism as mechanism

    monkeypatch.setattr(
        mechanism._np.random,
        "laplace",
        lambda *, loc, scale, size=None: np.asarray(loc, dtype=np.float64),
    )

    accountant = PureDPAccountant()
    agg = pj.PrivAggNDArray(
        value=np.array([10.0, 20.0], dtype=np.float64),
        shape=[2],
        layout=pj.flat(),
        domain=[],
        bound=[
            pj.AggBound(
                l0=runtime.none(),
                l1=runtime.some(pj.aggScalarNat(2)),
                linf=runtime.none(),
                l2=runtime.none(),
            )
        ],
        accountant=accountant,
    )

    released = agg.reveal(mech="laplace", eps=0.5)

    np.testing.assert_array_equal(released, agg._value)
    assert accountant.budget_spent == pytest.approx(0.5)

    approx = ApproxDPAccountant()
    agg_approx = pj.PrivAggNDArray(
        value=np.array([10.0, 20.0], dtype=np.float64),
        shape=[2],
        layout=pj.flat(),
        domain=[],
        bound=[
            pj.AggBound(
                l0=runtime.none(),
                l1=runtime.some(pj.aggScalarNat(2)),
                linf=runtime.none(),
                l2=runtime.none(),
            )
        ],
        accountant=approx,
    )
    agg_approx.reveal(mech="laplace", scale=8.0)
    assert approx.budget_spent == pytest.approx((0.25, 0.0))

    with pytest.raises(ValueError, match="L1 sensitivity"):
        pj.PrivAggNDArray(
            value=np.array([10.0, 20.0], dtype=np.float64),
            shape=[2],
            layout=pj.flat(),
            domain=[],
            bound=[
                pj.AggBound(
                    l0=runtime.none(),
                    l1=runtime.none(),
                    linf=runtime.none(),
                    l2=runtime.some(pj.aggScalarNat(2)),
                )
            ],
            accountant=PureDPAccountant(),
        ).reveal(mech="laplace", eps=0.5)

    with pytest.raises(RuntimeError, match="Pure or Approx"):
        pj.PrivAggNDArray(
            value=np.array([1.0], dtype=np.float64),
            shape=[1],
            layout=pj.flat(),
            domain=[],
            bound=agg.bound,
            accountant=zCDPAccountant(),
        ).reveal(mech="laplace", eps=0.5)

    with pytest.raises(RuntimeError, match="Pure or Approx"):
        pj.PrivAggNDArray(
            value=np.array([1.0], dtype=np.float64),
            shape=[1],
            layout=pj.flat(),
            domain=[],
            bound=agg.bound,
            accountant=RDPAccountant(alpha=[2.0, 4.0]),
        ).reveal(mech="laplace", eps=0.5)


def test_privagg_ndarray_public_residual_l1_norm_uses_verified_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accountant = pj.DummyAccountant()
    agg = pj.PrivAggNDArray(
        value=np.array([10, 20, -5], dtype=np.int64),
        shape=[3],
        layout=pj.flat(),
        domain=[pj.ndDomainInt64(linf=25)],
        bound=[
            pj.AggBound(
                l0=runtime.none(),
                l1=runtime.some(pj.aggScalarNat(2)),
                linf=runtime.none(),
                l2=runtime.none(),
            )
        ],
        accountant=accountant,
    )
    calls: list[tuple[object, tuple[object, ...], str, str]] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        calls.append((result, inputs, rule, kind))
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    public = np.array([9.5, 18.25, -4.25], dtype=np.float64)
    residual = agg - public

    assert isinstance(residual, pj.PrivAggNDArray)
    assert residual.accountant is accountant
    assert isinstance(residual.bound[0].l1, runtime.some)
    residual_bound = residual.bound[0].l1.payload
    assert isinstance(residual_bound, pj.aggScalarDyadic)
    scale = 1 << residual_bound.k
    estimate = np.array([int(v) for v in np.rint(public * scale)], dtype=object)
    expected = (agg._value.astype(object) * scale - estimate).astype(np.int64)
    np.testing.assert_array_equal(residual._value, expected)
    assert residual.domain == [pj.ndDomainInt64()]
    assert residual_bound.n == scale * 2

    norm = pnp.linalg.norm(residual, 1)

    assert isinstance(norm, pj.PrivFloat)
    assert norm._valueInt == int(np.abs(expected.astype(object)).sum())
    assert norm._k == residual_bound.k
    assert norm._boundInt == residual_bound.n
    assert norm.accountant is accountant
    assert [call[2:] for call in calls] == [
        ("PrivJail.subScaledPublicAggNDArrayRule", "method"),
        ("PrivJail.l1NormInt64AggNDArrayRule", "method"),
    ]
    # The hook trace and public result above verify the extracted rule path.


def test_privagg_ndarray_public_residual_l1_norm_over_egrpc(tmp_path: Path) -> None:
    npz_path = tmp_path / "agg_residual.npz"
    schema_path = tmp_path / "agg_residual.json"
    np.savez(npz_path, x=np.array([[10, 20, -5]], dtype=np.int64))
    schema_path.write_text(
        json.dumps(
            {
                "x": {
                    "dtype": "int64",
                    "shape": [None, 3],
                    "value_range": [-25, 25],
                    "maxRecords": 1,
                    "bound": 2,
                }
            }
        )
    )
    datasets = _write_dataset_registry(
        tmp_path,
        {
            str(npz_path): {
                "kind": "ndarray",
                "path": str(npz_path),
                "schema": str(schema_path),
                "budget_limit": [2_000_000_000.0, 1e-3],
            }
        },
    )
    port = _unused_localhost_port()
    server = subprocess.Popen(
        _privjail_server_command(port, datasets=datasets),
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    connected = False
    failed: BaseException | None = None
    try:
        deadline = time.monotonic() + 10.0
        while True:
            if server.poll() is not None:
                stdout, stderr = server.communicate(timeout=5)
                raise AssertionError(
                    f"privjail egrpc server exited early:\n{stdout}\n{stderr}"
                )
            try:
                pj.connect("127.0.0.1", port)
                connected = True
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
        while True:
            if server.poll() is not None:
                stdout, stderr = server.communicate(timeout=5)
                raise AssertionError(
                    f"privjail egrpc server exited early:\n{stdout}\n{stderr}"
                )
            try:
                pj.budgets_spent()
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)

        loaded = pnp.load(str(npz_path), str(schema_path))
        agg = pj.clip_norm(loaded["x"], bound=35, ord=1).sum(axis=0)

        norm = pnp.linalg.norm(agg - np.array([9.5, 18.25, -4.25]), 1)
        assert norm.reveal(eps=1_000_000_000.0) == pytest.approx(3.0, abs=1e-5)
    except BaseException as exc:
        failed = exc
        raise
    finally:
        if connected:
            pj.disconnect()
        server.terminate()
        try:
            stdout, stderr = server.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            stdout, stderr = server.communicate(timeout=5)
        if failed is not None and (stdout or stderr):
            print(stdout)
            print(stderr)


def test_privjail_aggregate_reveal_uses_legacy_gaussian_budgets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import privjail.mechanism as mechanism

    monkeypatch.setattr(
        mechanism._np.random,
        "normal",
        lambda *, loc, scale, size=None: np.asarray(loc, dtype=np.float64),
    )

    bound = [
        pj.AggBound(
            l0=runtime.none(),
            l1=runtime.none(),
            linf=runtime.none(),
            l2=runtime.some(pj.aggScalarNat(2)),
        )
    ]

    approx = ApproxDPAccountant()
    agg_approx = pj.PrivAggNDArray(
        value=np.array([1.0], dtype=np.float64),
        shape=[1],
        layout=pj.flat(),
        domain=[],
        bound=bound,
        accountant=approx,
    )
    agg_approx.reveal(mech="gaussian", delta=1e-5, scale=10.0)
    expected_eps = 2.0 * math.sqrt(2.0 * math.log(1.25 / 1e-5)) / 10.0
    assert approx.budget_spent == pytest.approx((expected_eps, 1e-5))

    zcdp = zCDPAccountant()
    agg_zcdp = pj.PrivAggNDArray(
        value=np.array([1.0], dtype=np.float64),
        shape=[1],
        layout=pj.flat(),
        domain=[],
        bound=bound,
        accountant=zcdp,
    )
    agg_zcdp.reveal(mech="gaussian", scale=5.0)
    assert zcdp.budget_spent == pytest.approx((2.0 * 2.0) / (2.0 * 5.0 * 5.0))

    rdp = RDPAccountant(alpha=[2.0, 4.0])
    agg_rdp = pj.PrivAggNDArray(
        value=np.array([1.0], dtype=np.float64),
        shape=[1],
        layout=pj.flat(),
        domain=[],
        bound=bound,
        accountant=rdp,
    )
    agg_rdp.reveal(mech="gaussian", scale=8.0)
    assert rdp.budget_spent == pytest.approx(
        {
            2.0: 2.0 * 2.0 * 2.0 / (2.0 * 8.0 * 8.0),
            4.0: 4.0 * 2.0 * 2.0 / (2.0 * 8.0 * 8.0),
        }
    )

    parent_rdp = RDPAccountant(alpha=[2.0, 4.0])
    sampled = parent_rdp.create_subsampling_accountant(0.25)
    assert isinstance(sampled.parent, RDPSubsamplingAccountant)
    agg_sampled = pj.PrivAggNDArray(
        value=np.array([1.0], dtype=np.float64),
        shape=[1],
        layout=pj.flat(),
        domain=[],
        bound=bound,
        accountant=sampled,
    )
    agg_sampled.reveal(mech="gaussian", scale=8.0)
    expected_sampled = {
        a: mechanism.subsampled_rdp_eps_from_sigma(2.0, 8.0, a, 0.25)
        for a in [2.0, 4.0]
    }
    assert sampled.budget_spent == pytest.approx(expected_sampled)
    assert parent_rdp.budget_spent == pytest.approx(expected_sampled)

    with pytest.raises(DPError, match="Pure DP"):
        pj.PrivAggNDArray(
            value=np.array([1.0], dtype=np.float64),
            shape=[1],
            layout=pj.flat(),
            domain=[],
            bound=bound,
            accountant=PureDPAccountant(),
        ).reveal(mech="gaussian", scale=8.0)


def test_privjail_pandas_aggregate_reveal_uses_mechanism_for_series_and_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import privjail.mechanism as mechanism

    monkeypatch.setattr(
        mechanism._np.random,
        "laplace",
        lambda *, loc, scale, size=None: np.asarray(loc, dtype=np.float64),
    )
    monkeypatch.setattr(
        mechanism._np.random,
        "normal",
        lambda *, loc, scale, size=None: np.asarray(loc, dtype=np.float64),
    )

    bound = [
        pj.AggBound(
            l0=runtime.none(),
            l1=runtime.none(),
            linf=runtime.none(),
            l2=runtime.some(pj.aggScalarNat(2)),
        )
    ]

    series_accountant = ApproxDPAccountant()
    series = pj.PrivAggSeries(
        value=pd.Series([3.0, 4.0], index=["a", "b"], name="score"),
        layout=pj.flat(),
        domain=[],
        bound=bound,
        accountant=series_accountant,
    )
    released_series = series.reveal(mech="gaussian", scale=10.0, delta=1e-5)
    pd.testing.assert_series_equal(
        released_series,
        pd.Series([3.0, 4.0], index=["a", "b"], name="score"),
    )
    expected_eps = 2.0 * math.sqrt(2.0 * math.log(1.25 / 1e-5)) / 10.0
    assert series_accountant.budget_spent == pytest.approx((expected_eps, 1e-5))

    frame_accountant = ApproxDPAccountant()
    laplace_bound = [
        pj.AggBound(
            l0=runtime.none(),
            l1=runtime.some(pj.aggScalarNat(2)),
            linf=runtime.none(),
            l2=runtime.none(),
        )
    ]
    frame = pj.PrivAggDataFrame(
        value=pd.DataFrame(
            {"x": [1.0, 2.0], "y": [3.0, 4.0]},
            index=["r0", "r1"],
        ),
        layout=pj.flat(),
        domain=[],
        bound=laplace_bound,
        accountant=frame_accountant,
    )
    released_frame = frame.reveal(mech="laplace", scale=8.0)
    pd.testing.assert_frame_equal(
        released_frame,
        pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]}, index=["r0", "r1"]),
    )
    assert frame_accountant.budget_spent == pytest.approx((0.25, 0.0))

    partitioned_accountant = ApproxDPAccountant()
    partitioned_frame = pj.PrivAggDataFrame(
        value=pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]}),
        layout=pj.byColumn(),
        domain=[],
        bound=[
            pj.AggBound(
                l0=runtime.none(),
                l1=runtime.some(pj.aggScalarNat(2)),
                linf=runtime.none(),
                l2=runtime.none(),
            ),
            pj.AggBound(
                l0=runtime.none(),
                l1=runtime.some(pj.aggScalarNat(6)),
                linf=runtime.none(),
                l2=runtime.none(),
            ),
        ],
        accountant=partitioned_accountant,
    )
    released_partitioned = partitioned_frame.reveal(mech="laplace", scale=4.0)
    pd.testing.assert_frame_equal(
        released_partitioned,
        pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]}),
    )
    assert partitioned_accountant.budget_spent == pytest.approx((2.0, 0.0))

    zcdp_accountant = zCDPAccountant()
    frame_zcdp = pj.PrivAggDataFrame(
        value=pd.DataFrame({"x": [5.0], "y": [6.0]}),
        layout=pj.flat(),
        domain=[],
        bound=bound,
        accountant=zcdp_accountant,
    )
    released_zcdp = frame_zcdp.reveal(mech="gaussian", scale=5.0)
    pd.testing.assert_frame_equal(released_zcdp, pd.DataFrame({"x": [5.0], "y": [6.0]}))
    assert zcdp_accountant.budget_spent == pytest.approx(
        (2.0 * 2.0) / (2.0 * 5.0 * 5.0)
    )

    partitioned_zcdp = zCDPAccountant()
    partitioned_gaussian = pj.PrivAggDataFrame(
        value=pd.DataFrame({"x": [1.0], "y": [2.0]}),
        layout=pj.byColumn(),
        domain=[],
        bound=partitioned_frame.bound,
        accountant=partitioned_zcdp,
    )
    released_partitioned_gaussian = partitioned_gaussian.reveal(
        mech="gaussian", scale=10.0
    )
    pd.testing.assert_frame_equal(
        released_partitioned_gaussian,
        pd.DataFrame({"x": [1.0], "y": [2.0]}),
    )
    assert partitioned_zcdp.budget_spent == pytest.approx(
        (2.0 * 2.0 + 6.0 * 6.0) / (2.0 * 10.0 * 10.0)
    )


def test_privjail_exponential_mechanism_uses_legacy_budgets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import privjail.mechanism as mechanism

    calls: list[np.ndarray] = []

    def fake_choice(n: int, *, p: np.ndarray) -> int:
        assert n == 3
        calls.append(np.asarray(p, dtype=np.float64))
        return int(np.argmax(p))

    monkeypatch.setattr(mechanism._np.random, "choice", fake_choice)

    scores = [0.0, 2.0, 4.0]
    sensitivity = 2.0

    pure = PureDPAccountant()
    assert (
        pj.exponential_mechanism(
            scores, sensitivity=sensitivity, accountant=pure, eps=0.8
        )
        == 2
    )
    assert pure.budget_spent == pytest.approx(0.8)

    approx = ApproxDPAccountant()
    assert (
        pj.exponential_mechanism(
            scores, sensitivity=sensitivity, accountant=approx, eps=0.6
        )
        == 2
    )
    assert approx.budget_spent == pytest.approx((0.6, 0.0))

    zcdp = zCDPAccountant()
    assert (
        pj.exponential_mechanism(
            scores, sensitivity=sensitivity, accountant=zcdp, eps=0.4
        )
        == 2
    )
    assert zcdp.budget_spent == pytest.approx((0.4 * 0.4) / 8.0)

    zcdp_rho = zCDPAccountant()
    assert (
        pj.exponential_mechanism(
            scores, sensitivity=sensitivity, accountant=zcdp_rho, rho=0.125
        )
        == 2
    )
    assert zcdp_rho.budget_spent == pytest.approx(0.125)

    with pytest.raises(RuntimeError, match="Pure, Approx, or zCDP"):
        pj.exponential_mechanism(
            scores,
            sensitivity=sensitivity,
            accountant=RDPAccountant(alpha=[2.0, 4.0]),
            eps=0.8,
        )

    assert (
        pj.argmax(
            scores, sensitivity=sensitivity, accountant=PureDPAccountant(), eps=0.8
        )
        == 2
    )
    assert (
        pj.argmin(
            scores, sensitivity=sensitivity, accountant=PureDPAccountant(), eps=0.8
        )
        == 0
    )

    exponents = np.asarray([0.8 * score / sensitivity / 2.0 for score in scores])
    expected = np.exp(exponents - exponents.max())
    expected = expected / expected.sum()
    np.testing.assert_allclose(calls[0], expected)


def test_privjail_pandas_aggregate_reveal_uses_mechanism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import privjail.mechanism as mechanism

    monkeypatch.setattr(
        mechanism._np.random,
        "laplace",
        lambda *, loc, scale, size=None: np.asarray(loc, dtype=np.float64),
    )

    accountant = ApproxDPAccountant()
    value = pd.Series([3.0, 4.0], index=["a", "b"], name="count")
    agg = pj.PrivAggSeries(
        value=value,
        layout=pj.flat(),
        domain=[],
        bound=[
            pj.AggBound(
                l0=runtime.none(),
                l1=runtime.some(pj.aggScalarNat(2)),
                linf=runtime.none(),
                l2=runtime.none(),
            )
        ],
        accountant=accountant,
    )

    released = agg.reveal(mech="laplace", scale=8.0)

    assert isinstance(released, pd.Series)
    pd.testing.assert_series_equal(released, value)
    assert accountant.budget_spent == pytest.approx((0.25, 0.0))


def test_privjail_pandas_aggregate_reveal_over_egrpc(tmp_path: Path) -> None:
    csv_path = tmp_path / "pandas_reveal.csv"
    schema_path = tmp_path / "pandas_reveal.json"
    pd.DataFrame(
        {
            "kind": [0, 1, 0, 1],
            "x": [1, 2, 3, 4],
            "y": [2, 1, 2, 1],
        }
    ).to_csv(csv_path, index=False)
    schema_path.write_text(
        json.dumps(
            {
                "maxRecords": 4,
                "bound": 1,
                "columns": {
                    "kind": {"dtype": "int64", "categories": [0, 1]},
                    "x": {"dtype": "int64", "range": [0, 4]},
                    "y": {"dtype": "int64", "range": [0, 2]},
                },
            }
        )
    )
    nullable_csv_path = tmp_path / "pandas_reveal_nullable.csv"
    nullable_schema_path = tmp_path / "pandas_reveal_nullable.json"
    pd.DataFrame(
        {
            "age": ["31", "?", "42"],
            "income": [">50K", "<=50K", "?"],
        }
    ).to_csv(nullable_csv_path, index=False)
    nullable_schema_path.write_text(
        json.dumps(
            {
                "maxRecords": 3,
                "bound": 1,
                "age": {"type": "Int64", "na_value": "?", "range": [17, 91]},
                "income": {
                    "type": "category",
                    "na_value": "?",
                    "categories": ["<=50K", ">50K"],
                },
            }
        )
    )
    datasets = _write_dataset_registry(
        tmp_path,
        {
            str(csv_path): {
                "kind": "dataframe",
                "path": str(csv_path),
                "schema": str(schema_path),
            },
            str(nullable_csv_path): {
                "kind": "dataframe",
                "path": str(nullable_csv_path),
                "schema": str(nullable_schema_path),
            },
        },
    )
    port = _unused_localhost_port()
    server = subprocess.Popen(
        _privjail_server_command(port, datasets=datasets),
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    connected = False
    failed: BaseException | None = None
    try:
        deadline = time.monotonic() + 10.0
        while True:
            if server.poll() is not None:
                stdout, stderr = server.communicate(timeout=5)
                raise AssertionError(
                    f"privjail egrpc server exited early:\n{stdout}\n{stderr}"
                )
            try:
                pj.connect("127.0.0.1", port)
                connected = True
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
        while True:
            if server.poll() is not None:
                stdout, stderr = server.communicate(timeout=5)
                raise AssertionError(
                    f"privjail egrpc server exited early:\n{stdout}\n{stderr}"
                )
            try:
                pj.budgets_spent()
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)

        df = ppd.read_csv(str(csv_path), str(schema_path))
        assert df.columns == ["kind", "x", "y"]
        assert df.domains["kind"].categories == [0, 1]
        assert df.domains["x"].dtype == "int64"
        assert df.domains["x"].range == (0, 4)
        released_series = df["kind"].value_counts().reveal(mech="laplace", scale=8.0)
        assert isinstance(released_series, pd.Series)
        assert list(released_series.index) == [0, 1]
        assert np.isfinite(released_series.to_numpy(dtype=np.float64)).all()

        released_frame = df.groupby("kind").sum().reveal(mech="laplace", scale=8.0)
        assert isinstance(released_frame, pd.DataFrame)
        assert list(released_frame.columns) == ["x", "y"]
        assert list(released_frame.index) == [0, 1]
        assert np.isfinite(released_frame.to_numpy(dtype=np.float64)).all()

        sorted_head = (
            df.sort_values("x")
            .head(2)["kind"]
            .value_counts(sort=False)
            .reveal(mech="laplace", scale=8.0)
        )
        sorted_tail = (
            df.sort_values("x")
            .tail(2)["kind"]
            .value_counts(sort=False)
            .reveal(mech="laplace", scale=8.0)
        )
        assert isinstance(sorted_head, pd.Series)
        assert isinstance(sorted_tail, pd.Series)
        assert list(sorted_head.index) == [0, 1]
        assert list(sorted_tail.index) == [0, 1]
        assert np.isfinite(sorted_head.to_numpy(dtype=np.float64)).all()
        assert np.isfinite(sorted_tail.to_numpy(dtype=np.float64)).all()

        dropna_df = ppd.read_csv(
            str(nullable_csv_path),
            str(nullable_schema_path),
        ).dropna()
        released_dropna = (
            dropna_df["income"]
            .value_counts(sort=False)
            .reveal(mech="laplace", scale=8.0)
        )
        assert isinstance(released_dropna, pd.Series)
        assert list(released_dropna.index) == ["<=50K", ">50K"]
        assert np.isfinite(released_dropna.to_numpy(dtype=np.float64)).all()

        spent = pj.budgets_spent()[str(csv_path)][1]
        assert spent[0] > 0.0
        assert spent[1] == pytest.approx(0.0)
    except BaseException as exc:
        failed = exc
        raise
    finally:
        if connected:
            pj.disconnect()
        server.terminate()
        try:
            stdout, stderr = server.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            stdout, stderr = server.communicate(timeout=5)
        if failed is not None and (stdout or stderr):
            print(stdout)
            print(stderr)


@pytest.mark.parametrize("eps", [1.0, 1.1, math.nan, math.inf])
def test_classical_gaussian_rejects_invalid_epsilon(eps: float) -> None:
    with pytest.raises(DPError, match="epsilon in"):
        resolve_gaussian_params_approx(1.0, eps=eps, delta=1e-5)


@pytest.mark.parametrize("delta", [0.0, 1.0, 1.1, math.nan, math.inf])
def test_classical_gaussian_rejects_invalid_delta(delta: float) -> None:
    with pytest.raises(DPError, match="delta in"):
        resolve_gaussian_params_approx(1.0, eps=0.5, delta=delta)


def test_classical_gaussian_rounds_calibration_outward() -> None:
    sensitivity = 3.0
    eps = 0.5
    delta = 1e-5
    coefficient = classical_gaussian_coefficient(delta)
    sigma = sigma_from_eps_delta(sensitivity, eps, delta)
    assert coefficient * coefficient > 2.0 * math.log(1.25 / delta)
    assert sigma > sensitivity * coefficient / eps

    accounted_eps = eps_from_sigma_delta(sensitivity, sigma * 2.0, delta)
    assert accounted_eps > sensitivity * coefficient / (sigma * 2.0)
    assert 0.0 < accounted_eps < 1.0

    with pytest.raises(DPError, match="epsilon in"):
        resolve_gaussian_params_approx(
            sensitivity,
            delta=delta,
            scale=sensitivity * coefficient,
        )


def test_partitioned_classical_gaussian_validates_outer_delta() -> None:
    accountant = pj.ApproxDPAccountant()
    for delta in (1.0, 1.5, math.nan, math.inf):
        with pytest.raises(DPError, match="delta in"):
            resolve_gaussian_budget([1.0, 1.0], accountant, eps=0.5, delta=delta)

    budget, scales = resolve_gaussian_budget(
        [1.0, 1.0], accountant, eps=1.5, delta=1e-5
    )
    assert budget == pytest.approx((1.5, 1e-5))
    assert isinstance(scales, list)
    assert all(math.isfinite(scale) and scale > 0.0 for scale in scales)
