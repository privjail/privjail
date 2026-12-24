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
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import threading
from types import MappingProxyType
from typing import Any, Literal, Mapping, cast
import warnings

from .accountants import (
    Accountant,
    ApproxDPAccountant,
    BudgetExceededError,
    PureDPAccountant,
)


DatasetKind = Literal["dataframe", "ndarray"]
RootFamily = Literal["pure", "approx"]


class DatasetPolicyError(ValueError):
    pass


@dataclass(frozen=True)
class DatasetPolicy:
    dataset_id: str
    kind: DatasetKind
    data_path: Path
    schema_path: Path
    source_id: str
    accountant_family: RootFamily
    budget_limit: float | tuple[float, float]
    options: Mapping[str, Any]
    fingerprint: str


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize_budget_limit(family: RootFamily, value: Any) -> float | tuple[float, float]:
    if family == "pure":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise DatasetPolicyError("pure budget_limit must be a nonnegative finite number")
        limit = float(value)
        if limit < 0.0 or not math.isfinite(limit):
            raise DatasetPolicyError("pure budget_limit must be a nonnegative finite number")
        return limit

    if not isinstance(value, list) or len(value) != 2:
        raise DatasetPolicyError("approx budget_limit must be [epsilon, delta]")
    if any(isinstance(part, bool) or not isinstance(part, (int, float)) for part in value):
        raise DatasetPolicyError(
            "approx budget_limit requires numeric epsilon and delta"
        )
    eps, delta = float(value[0]), float(value[1])
    if (
        eps < 0.0
        or delta < 0.0
        or delta >= 1.0
        or not math.isfinite(eps)
        or not math.isfinite(delta)
    ):
        raise DatasetPolicyError(
            "approx budget_limit requires finite epsilon >= 0 and delta in [0, 1)"
        )
    return (eps, delta)


def _budget_json(family: RootFamily, budget: Any) -> str:
    if family == "pure":
        return _canonical_json(float(budget))
    return _canonical_json([float(budget[0]), float(budget[1])])


def _budget_from_json(family: RootFamily, encoded: str) -> Any:
    value = json.loads(encoded)
    if family == "pure":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RuntimeError("invalid pure-DP budget in dataset ledger")
        pure_spent = float(value)
        if pure_spent < 0.0 or not math.isfinite(pure_spent):
            raise RuntimeError("invalid pure-DP budget in dataset ledger")
        return pure_spent
    if not isinstance(value, list) or len(value) != 2:
        raise RuntimeError("invalid approximate-DP budget in dataset ledger")
    if any(isinstance(part, bool) or not isinstance(part, (int, float)) for part in value):
        raise RuntimeError("invalid approximate-DP budget in dataset ledger")
    approx_spent = (float(value[0]), float(value[1]))
    if any(part < 0.0 or not math.isfinite(part) for part in approx_spent):
        raise RuntimeError("invalid approximate-DP budget in dataset ledger")
    return approx_spent


def _root_accountant(policy: DatasetPolicy) -> Accountant[Any]:
    if policy.accountant_family == "pure":
        root: Accountant[Any] = PureDPAccountant(
            budget_limit=cast(float, policy.budget_limit)
        )
    else:
        root = ApproxDPAccountant(
            budget_limit=cast(tuple[float, float], policy.budget_limit)
        )
    root._owner_controlled_root = True
    root.set_as_root(policy.source_id)
    return root


class RootBudgetAuthority:
    """Authoritative root spend state for one stable source.

    A missing ledger keeps the same lock/limit behavior for process-local
    concurrent callers.  With a ledger, every spend is serialized with
    `BEGIN IMMEDIATE`, and the durable row is committed before the mechanism
    result can return through egrpc.
    """

    def __init__(self, policy: DatasetPolicy, ledger_path: Path | None):
        self._policy = policy
        self._ledger_path = ledger_path
        self._lock = threading.RLock()
        self._memory_spent: Any | None = None

    def _connect(self) -> sqlite3.Connection:
        assert self._ledger_path is not None
        conn = sqlite3.connect(self._ledger_path, timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA busy_timeout = 30000")
        # `synchronous` is connection-local.  Every spend/refresh connection
        # therefore requests FULL durability rather than relying on whatever
        # mode happened to initialize the database.
        conn.execute("PRAGMA synchronous = FULL")
        return conn

    def initialize(self, accountant: Accountant[Any]) -> Any:
        if self._ledger_path is None:
            with self._lock:
                self._memory_spent = accountant.zero()
                return self._memory_spent

        self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS source_budgets (
                    source_id TEXT PRIMARY KEY,
                    policy_fingerprint TEXT NOT NULL,
                    family TEXT NOT NULL,
                    budget_limit TEXT NOT NULL,
                    budget_spent TEXT NOT NULL
                )
                """
            )
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT policy_fingerprint, family, budget_limit, budget_spent "
                "FROM source_budgets WHERE source_id = ?",
                (self._policy.source_id,),
            ).fetchone()
            if row is None:
                spent = accountant.zero()
                conn.execute(
                    "INSERT INTO source_budgets VALUES (?, ?, ?, ?, ?)",
                    (
                        self._policy.source_id,
                        self._policy.fingerprint,
                        self._policy.accountant_family,
                        _budget_json(self._policy.accountant_family, self._policy.budget_limit),
                        _budget_json(self._policy.accountant_family, spent),
                    ),
                )
                conn.commit()
                return spent

            fingerprint, family, encoded_limit, encoded_spent = row
            expected_limit = _budget_json(
                self._policy.accountant_family, self._policy.budget_limit
            )
            if (
                fingerprint != self._policy.fingerprint
                or family != self._policy.accountant_family
                or encoded_limit != expected_limit
            ):
                conn.rollback()
                raise DatasetPolicyError(
                    f"ledger policy mismatch for source_id {self._policy.source_id!r}; "
                    "an explicit ledger migration is required"
                )
            spent = _budget_from_json(self._policy.accountant_family, encoded_spent)
            if accountant.exceeds(spent, self._policy.budget_limit):
                conn.rollback()
                raise DatasetPolicyError(
                    f"ledger spend exceeds configured limit for {self._policy.source_id!r}"
                )
            conn.commit()
            return spent

    def commit(self, accountant: Accountant[Any], budget: Any) -> Any:
        with self._lock:
            if self._ledger_path is None:
                if self._memory_spent is None:
                    raise RuntimeError("in-process budget authority was not initialized")
                current = self._memory_spent
                next_spent = accountant.compose(current, budget)
                if accountant.exceeds(next_spent, self._policy.budget_limit):
                    raise BudgetExceededError()
                self._memory_spent = next_spent
                accountant._budget_spent = next_spent
                return next_spent

            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT policy_fingerprint, budget_spent FROM source_budgets "
                    "WHERE source_id = ?",
                    (self._policy.source_id,),
                ).fetchone()
                if row is None or row[0] != self._policy.fingerprint:
                    conn.rollback()
                    raise DatasetPolicyError(
                        f"ledger policy changed for source_id {self._policy.source_id!r}"
                    )
                current = _budget_from_json(self._policy.accountant_family, row[1])
                next_spent = accountant.compose(current, budget)
                if accountant.exceeds(next_spent, self._policy.budget_limit):
                    conn.rollback()
                    raise BudgetExceededError()
                conn.execute(
                    "UPDATE source_budgets SET budget_spent = ? WHERE source_id = ?",
                    (
                        _budget_json(self._policy.accountant_family, next_spent),
                        self._policy.source_id,
                    ),
                )
                conn.commit()
                accountant._budget_spent = next_spent
                return next_spent

    def refresh(self, accountant: Accountant[Any]) -> Any:
        with self._lock:
            if self._ledger_path is None:
                if self._memory_spent is None:
                    raise RuntimeError("in-process budget authority was not initialized")
                accountant._budget_spent = self._memory_spent
                return self._memory_spent
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT policy_fingerprint, budget_spent FROM source_budgets "
                    "WHERE source_id = ?",
                    (self._policy.source_id,),
                ).fetchone()
            if row is None or row[0] != self._policy.fingerprint:
                raise DatasetPolicyError(
                    f"ledger policy changed for source_id {self._policy.source_id!r}"
                )
            spent = _budget_from_json(self._policy.accountant_family, row[1])
            if accountant.exceeds(spent, self._policy.budget_limit):
                raise DatasetPolicyError(
                    f"ledger spend exceeds configured limit for {self._policy.source_id!r}"
                )
            accountant._budget_spent = spent
            return spent


class DatasetRegistry:
    def __init__(
        self,
        entries: dict[str, DatasetPolicy],
        roots: dict[str, Accountant[Any]],
        ledger_path: Path | None,
    ):
        self._entries = entries
        self._roots = roots
        self._ledger_path = ledger_path

    @classmethod
    def empty(cls) -> DatasetRegistry:
        return cls({}, {}, None)

    @classmethod
    def load(cls, config_path: str | Path, ledger_path: str | Path | None) -> DatasetRegistry:
        config = Path(config_path).expanduser().resolve(strict=True)
        payload = json.loads(config.read_text())
        if not isinstance(payload, dict) or set(payload) != {"datasets"}:
            raise DatasetPolicyError("datasets.json must contain only a top-level 'datasets' map")
        raw_entries = payload["datasets"]
        if not isinstance(raw_entries, dict):
            raise DatasetPolicyError("datasets.json 'datasets' must be an object")

        base = config.parent
        entries: dict[str, DatasetPolicy] = {}
        source_fingerprints: dict[str, str] = {}
        for dataset_id, raw in raw_entries.items():
            if not isinstance(dataset_id, str) or not dataset_id:
                raise DatasetPolicyError("dataset IDs must be nonempty strings")
            if not isinstance(raw, dict):
                raise DatasetPolicyError(f"dataset {dataset_id!r} policy must be an object")
            allowed = {
                "kind",
                "path",
                "schema",
                "source_id",
                "accountant",
                "budget_limit",
                "options",
            }
            unknown = set(raw) - allowed
            if unknown:
                raise DatasetPolicyError(
                    f"dataset {dataset_id!r} has unsupported fields: {sorted(unknown)}"
                )
            missing = allowed - {"options"} - set(raw)
            if missing:
                raise DatasetPolicyError(
                    f"dataset {dataset_id!r} is missing fields: {sorted(missing)}"
                )

            kind = raw["kind"]
            if kind not in ("dataframe", "ndarray"):
                raise DatasetPolicyError(f"dataset {dataset_id!r} has invalid kind")
            source_id = raw["source_id"]
            if not isinstance(source_id, str) or not source_id:
                raise DatasetPolicyError("source_id must be a nonempty string")
            family = raw["accountant"]
            if family not in ("pure", "approx"):
                raise DatasetPolicyError("accountant must be 'pure' or 'approx'")

            if not isinstance(raw["path"], str) or not isinstance(raw["schema"], str):
                raise DatasetPolicyError("dataset path and schema must be strings")
            data_path = (base / raw["path"]).expanduser().resolve(strict=True)
            schema_path = (base / raw["schema"]).expanduser().resolve(strict=True)
            if not data_path.is_file() or not schema_path.is_file():
                raise DatasetPolicyError("registered data and schema paths must be files")
            options = raw.get("options", {})
            if not isinstance(options, dict):
                raise DatasetPolicyError("dataset options must be an object")
            allowed_options = {"shuffle"} if kind == "dataframe" else set()
            unknown_options = set(options) - allowed_options
            if unknown_options:
                raise DatasetPolicyError(
                    f"dataset {dataset_id!r} has unsupported loader options: "
                    f"{sorted(unknown_options)}"
                )
            if "shuffle" in options and not isinstance(options["shuffle"], bool):
                raise DatasetPolicyError("dataframe option 'shuffle' must be boolean")

            budget_limit = _normalize_budget_limit(family, raw["budget_limit"])
            descriptor = {
                "kind": kind,
                "data_path": str(data_path),
                "schema_path": str(schema_path),
                "schema_sha256": _file_digest(schema_path),
                "source_id": source_id,
                "accountant": family,
                "budget_limit": budget_limit,
                "options": options,
            }
            fingerprint = hashlib.sha256(_canonical_json(descriptor).encode()).hexdigest()
            previous = source_fingerprints.setdefault(source_id, fingerprint)
            if previous != fingerprint:
                raise DatasetPolicyError(
                    f"aliases for source_id {source_id!r} must have identical owner policy"
                )
            entries[dataset_id] = DatasetPolicy(
                dataset_id=dataset_id,
                kind=kind,
                data_path=data_path,
                schema_path=schema_path,
                source_id=source_id,
                accountant_family=family,
                budget_limit=budget_limit,
                options=MappingProxyType(dict(options)),
                fingerprint=fingerprint,
            )

        # Validate every source before roots are made visible to analysts.
        validated_sources: set[str] = set()
        for policy in entries.values():
            if policy.source_id in validated_sources:
                continue
            if policy.kind == "dataframe":
                from .pandas.io import validate_registered_dataframe

                validate_registered_dataframe(policy)
            else:
                from .numpy.io import validate_registered_ndarray

                validate_registered_ndarray(policy)
            validated_sources.add(policy.source_id)

        ledger = None if ledger_path is None else Path(ledger_path).expanduser().resolve()
        roots: dict[str, Accountant[Any]] = {}
        staged_known: dict[str, tuple[str, Path | None, Accountant[Any]]] = {}
        for policy in entries.values():
            if policy.source_id in roots:
                continue
            known = _known_roots.get(policy.source_id)
            if known is not None:
                known_fingerprint, known_ledger, known_root = known
                if known_fingerprint != policy.fingerprint or known_ledger != ledger:
                    raise DatasetPolicyError(
                        f"source_id {policy.source_id!r} is already configured with a "
                        "different policy or ledger; restart or migrate explicitly"
                    )
                known_root.refresh_root_budget_spent()
                roots[policy.source_id] = known_root
                continue
            root = _root_accountant(policy)
            authority = RootBudgetAuthority(policy, ledger)
            root._budget_spent = authority.initialize(root)
            root.install_root_budget_authority(authority)
            roots[policy.source_id] = root
            staged_known[policy.source_id] = (policy.fingerprint, ledger, root)
        _known_roots.update(staged_known)
        return cls(entries, roots, ledger)

    def get(self, dataset_id: str, kind: DatasetKind) -> DatasetPolicy:
        if not self._entries:
            raise PermissionError(
                "private dataset loading is disabled; start the server with --datasets"
            )
        try:
            policy = self._entries[dataset_id]
        except KeyError as exc:
            raise PermissionError(f"dataset {dataset_id!r} is not registered") from exc
        if policy.kind != kind:
            raise DatasetPolicyError(
                f"dataset {dataset_id!r} is registered as {policy.kind}, not {kind}"
            )
        return policy

    def root_for(self, policy: DatasetPolicy) -> Accountant[Any]:
        return self._roots[policy.source_id]


_registry = DatasetRegistry.empty()
_known_roots: dict[str, tuple[str, Path | None, Accountant[Any]]] = {}
_configuration_lock = threading.RLock()


def configure_dataset_registry(
    datasets_path: str | Path | None,
    ledger_path: str | Path | None = None,
) -> None:
    global _registry
    with _configuration_lock:
        if datasets_path is None:
            _registry = DatasetRegistry.empty()
            Accountant.authoritative_root_registry.clear()
            return

        # Parse, validate, and initialize every new root before publishing any
        # part of the replacement registry.
        registry = DatasetRegistry.load(datasets_path, ledger_path)
        _registry = registry
        Accountant.authoritative_root_registry.clear()
        Accountant.authoritative_root_registry.update(registry._roots)
        if ledger_path is None:
            warnings.warn(
                "PrivJail dataset ledger is disabled; source budgets are enforced in process "
                "but restart persistence is disabled",
                RuntimeWarning,
                stacklevel=2,
            )


def registered_dataset(dataset_id: str, kind: DatasetKind) -> DatasetPolicy:
    return _registry.get(dataset_id, kind)


def registered_root(policy: DatasetPolicy) -> Accountant[Any]:
    return _registry.root_for(policy)
