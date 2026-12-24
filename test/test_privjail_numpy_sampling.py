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
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

import privjail as pj
import privjail.numpy as pnp
import privjail.runtime as runtime
from privjail.accountants import (
    ApproxDPAccountant,
)
from privjail.util import DPError

from test.runtime_support import (
    PROJECT_ROOT,
    _privjail_server_command,
    _unused_localhost_port,
    _write_dataset_registry,
)


def test_privjail_sample_sum_gaussian_rdp_over_egrpc(tmp_path: Path) -> None:
    data_path = tmp_path / "sample_rdp.npz"
    schema_path = tmp_path / "sample_rdp.json"
    np.savez(
        data_path,
        x=np.array([[3, 4], [0, 5], [1, 1]], dtype=np.int64),
        n=np.array(3, dtype=np.int64),
    )
    schema_path.write_text(
        json.dumps(
            {
                "x": {
                    "dtype": "int64",
                    "shape": [None, 2],
                    "maxRecords": 3,
                    "bound": 1,
                    "linf": 5,
                },
                "n": {"dtype": "int64", "public": True},
            }
        )
    )
    datasets = _write_dataset_registry(
        tmp_path,
        {
            str(data_path): {
                "kind": "ndarray",
                "path": str(data_path),
                "schema": str(schema_path),
                "budget_limit": [200.0, 1e-3],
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

        loaded = pnp.load(str(data_path), schema_path=str(schema_path))
        assert int(loaded["n"]) == 3
        x = loaded["x"]
        source_align = x.align
        with pj.RDP([x], alpha=[2.0, 4.0], budget_limit=(100.0, 1e-5), prepaid=True):
            xs = pj.sample(x, q=1.0)
            assert xs.align != source_align
            assert xs.maxRecords == runtime.some(3)
            released = (
                pj.clip_norm(xs, bound=5, ord=2)
                .sum(axis=0)
                .reveal(mech="gaussian", scale=10.0)
            )
        assert np.shape(released) == (2,)
        spent = pj.budgets_spent()[str(data_path)][1]
        assert spent[0] > 0.0
        assert spent[1] == pytest.approx(1e-5)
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


def test_privjail_subsampled_gaussian_rdp_is_stable_for_large_terms() -> None:
    import privjail.mechanism as mechanism

    eps = mechanism.subsampled_rdp_eps_from_sigma(
        sensitivity=4.0,
        sigma=0.4,
        alpha=128.0,
        sampling_rate=10000 / 60000,
    )
    assert math.isfinite(eps)
    assert eps > 0.0
    assert mechanism.rdp_eps_from_sigma(2.0, 8.0, 4.0) == pytest.approx(0.125)


def test_privjail_sample_applies_one_mask_to_same_align_arrays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x_value = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.int64)
    y_value = np.array([[10], [20], [30]], dtype=np.int64)
    x = pj.PrivNDArray(
        value=x_value,
        pshape=[pj.record(), pj.shapeFixed(2)],
        align=42,
        bound=1,
        domain=pj.ndDomainInt64(linf=6),
        maxRecords=3,
        accountant=ApproxDPAccountant(),
    )
    y = pj.PrivNDArray(
        value=y_value,
        pshape=[pj.record(), pj.shapeFixed(1)],
        align=42,
        bound=1,
        domain=pj.ndDomainInt64(linf=30),
        maxRecords=3,
        accountant=x.accountant,
    )

    monkeypatch.setattr(
        np.random,
        "random",
        lambda n: np.array([0.8, 0.1, 0.2], dtype=np.float64)[:n],
    )

    with pj.RDP([x, y], alpha=[2.0], budget_limit=(10.0, 1e-5), prepaid=True):
        xs, ys = pj.sample(x, y, q=0.5)

    np.testing.assert_array_equal(xs._value, x_value[[1, 2]])
    np.testing.assert_array_equal(ys._value, y_value[[1, 2]])
    assert xs.maxRecords == runtime.some(3)
    assert ys.maxRecords == runtime.some(3)
    assert xs.align == ys.align
    assert xs.align != x.align
    assert ys.align != y.align
    assert xs.accountant is ys.accountant


def test_privjail_sample_rejects_alignment_mismatch() -> None:
    x = pj.PrivNDArray(
        value=np.array([[1], [2]], dtype=np.int64),
        pshape=[pj.record(), pj.shapeFixed(1)],
        align=101,
        bound=1,
        domain=pj.ndDomainInt64(linf=2),
        maxRecords=2,
    )
    y = pj.PrivNDArray(
        value=np.array([[3], [4]], dtype=np.int64),
        pshape=[pj.record(), pj.shapeFixed(1)],
        align=102,
        bound=1,
        domain=pj.ndDomainInt64(linf=4),
        maxRecords=2,
        accountant=x.accountant,
    )

    with pytest.raises(DPError, match="same align id"):
        pj.sample(x, y, q=0.5)


def test_privjail_sample_rejects_accountant_mismatch() -> None:
    x = pj.PrivNDArray(
        value=np.array([[1], [2]], dtype=np.int64),
        pshape=[pj.record(), pj.shapeFixed(1)],
        align=151,
        bound=1,
        domain=pj.ndDomainInt64(linf=2),
        maxRecords=2,
    )
    y = pj.PrivNDArray(
        value=np.array([[3], [4]], dtype=np.int64),
        pshape=[pj.record(), pj.shapeFixed(1)],
        align=151,
        bound=1,
        domain=pj.ndDomainInt64(linf=4),
        maxRecords=2,
    )

    with pytest.raises(DPError, match="same accountant"):
        pj.sample(x, y, q=0.5)


def test_privjail_sample_rejects_non_adjacent_bound() -> None:
    x = pj.PrivNDArray(
        value=np.array([[1], [2]], dtype=np.int64),
        pshape=[pj.record(), pj.shapeFixed(1)],
        align=201,
        bound=2,
        domain=pj.ndDomainInt64(linf=2),
        maxRecords=2,
    )

    with pytest.raises(DPError, match="max_distance=1"):
        pj.sample(x, q=0.5)


def test_privjail_sample_rejects_non_adjacent_second_input() -> None:
    x = pj.PrivNDArray(
        value=np.array([[1], [2]], dtype=np.int64),
        pshape=[pj.record(), pj.shapeFixed(1)],
        align=301,
        bound=1,
        domain=pj.ndDomainInt64(linf=2),
        maxRecords=2,
    )
    y = pj.PrivNDArray(
        value=np.array([[3], [4]], dtype=np.int64),
        pshape=[pj.record(), pj.shapeFixed(1)],
        align=301,
        bound=2,
        domain=pj.ndDomainInt64(linf=4),
        maxRecords=2,
        accountant=x.accountant,
    )

    with pytest.raises(DPError, match="max_distance=1"):
        pj.sample(x, y, q=0.5)


def test_privjail_sample_rejects_non_ndarray_input() -> None:
    with pytest.raises(TypeError, match="PrivNDArray inputs"):
        pj.sample(np.array([[1], [2]], dtype=np.int64), q=0.5)
