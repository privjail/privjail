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
import os
from pathlib import Path, PurePosixPath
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
from .datapath import match_root


DatasetKind = Literal["dataframe", "ndarray"]
RootFamily = Literal["pure", "approx"]
Roots = Mapping[str, tuple[str, str]]

POLICY_FILE = "privjail.json"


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


def _relative_policy_path(value: Any, what: str) -> PurePosixPath:
    if not isinstance(value, str) or not value:
        raise DatasetPolicyError(f"{what} must be a nonempty string")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in ("", ".", "..") for part in value.split("/")):
        raise DatasetPolicyError(
            f"{what} {value!r} must be a normalized path relative to the directory "
            f"containing {POLICY_FILE}"
        )
    return path


class DatasetRegistry:
    """Owner policies of the files that clients may load.

    Each root R (see privjail.datapath) may contain a privjail.json written
    by the data owner, mapping files under R to their policy:

        {"datasets": {"train.csv": {"kind": "dataframe",
                                    "schema": "adult.json",
                                    "accountant": "approx",
                                    "budget_limit": [10.0, 1e-6]}}}

    Files not listed there cannot be loaded. Budgets are named by the file's
    canonical path unless the owner gives an explicit `source_id`.
    """

    def __init__(
        self,
        roots: dict[str, tuple[str, str]],
        entries: dict[tuple[str, str], DatasetPolicy],
        accountants: dict[str, Accountant[Any]],
        ledger_path: Path | None,
    ):
        self._roots = roots
        self._entries = entries
        self._accountants = accountants
        self._ledger_path = ledger_path

    @classmethod
    def empty(cls) -> DatasetRegistry:
        return cls({}, {}, {}, None)

    @classmethod
    def _load_policy_file(
        cls, remote: str, real: str, canon: str
    ) -> dict[tuple[str, str], DatasetPolicy]:
        base = Path(real)
        config = base / POLICY_FILE
        if not config.is_file():
            warnings.warn(
                f"{remote} has no {POLICY_FILE}; no file under it can be loaded",
                RuntimeWarning,
                stacklevel=3,
            )
            return {}
        payload = json.loads(config.read_text())
        if not isinstance(payload, dict) or set(payload) != {"datasets"}:
            raise DatasetPolicyError(f"{POLICY_FILE} must contain only a top-level 'datasets' map")
        raw_entries = payload["datasets"]
        if not isinstance(raw_entries, dict):
            raise DatasetPolicyError(f"{POLICY_FILE} 'datasets' must be an object")

        entries: dict[tuple[str, str], DatasetPolicy] = {}
        for rel, raw in raw_entries.items():
            rel_path = _relative_policy_path(rel, "dataset path")
            name = canon.rstrip("/") + "/" + rel
            if not isinstance(raw, dict):
                raise DatasetPolicyError(f"dataset {rel!r} policy must be an object")
            allowed = {
                "kind",
                "schema",
                "source_id",
                "accountant",
                "budget_limit",
                "options",
            }
            unknown = set(raw) - allowed
            if unknown:
                raise DatasetPolicyError(
                    f"dataset {rel!r} has unsupported fields: {sorted(unknown)}"
                )
            missing = allowed - {"options", "source_id"} - set(raw)
            if missing:
                raise DatasetPolicyError(
                    f"dataset {rel!r} is missing fields: {sorted(missing)}"
                )

            kind = raw["kind"]
            if kind not in ("dataframe", "ndarray"):
                raise DatasetPolicyError(f"dataset {rel!r} has invalid kind")
            source_id = raw.get("source_id", name)
            if not isinstance(source_id, str) or not source_id:
                raise DatasetPolicyError("source_id must be a nonempty string")
            family = raw["accountant"]
            if family not in ("pure", "approx"):
                raise DatasetPolicyError("accountant must be 'pure' or 'approx'")

            schema_rel = _relative_policy_path(raw["schema"], "dataset schema")
            if not (base / rel_path).exists():
                warnings.warn(
                    f"{name} is listed in {POLICY_FILE} but does not exist; it cannot be loaded",
                    RuntimeWarning,
                    stacklevel=3,
                )
                continue
            data_path = (base / rel_path).resolve(strict=True)
            schema_path = (base / schema_rel).resolve(strict=True)
            if not data_path.is_file() or not schema_path.is_file():
                raise DatasetPolicyError("registered data and schema paths must be files")
            options = raw.get("options", {})
            if not isinstance(options, dict):
                raise DatasetPolicyError("dataset options must be an object")
            allowed_options = {"shuffle"} if kind == "dataframe" else set()
            unknown_options = set(options) - allowed_options
            if unknown_options:
                raise DatasetPolicyError(
                    f"dataset {rel!r} has unsupported loader options: "
                    f"{sorted(unknown_options)}"
                )
            if "shuffle" in options and not isinstance(options["shuffle"], bool):
                raise DatasetPolicyError("dataframe option 'shuffle' must be boolean")

            budget_limit = _normalize_budget_limit(family, raw["budget_limit"])
            # Real paths are left out: on the gateway they differ per session.
            descriptor = {
                "kind": kind,
                "schema_sha256": _file_digest(schema_path),
                "source_id": source_id,
                "accountant": family,
                "budget_limit": budget_limit,
                "options": options,
            }
            fingerprint = hashlib.sha256(_canonical_json(descriptor).encode()).hexdigest()
            entries[(remote, rel)] = DatasetPolicy(
                dataset_id=name,
                kind=kind,
                data_path=data_path,
                schema_path=schema_path,
                source_id=source_id,
                accountant_family=family,
                budget_limit=budget_limit,
                options=MappingProxyType(dict(options)),
                fingerprint=fingerprint,
            )
        return entries

    @classmethod
    def load(cls, roots: Roots, ledger_path: str | Path | None) -> DatasetRegistry:
        roots = dict(roots)
        entries: dict[tuple[str, str], DatasetPolicy] = {}
        for remote, (real, canon) in roots.items():
            entries.update(cls._load_policy_file(remote, real, canon))

        source_fingerprints: dict[str, str] = {}
        for policy in entries.values():
            previous = source_fingerprints.setdefault(policy.source_id, policy.fingerprint)
            if previous != policy.fingerprint:
                raise DatasetPolicyError(
                    f"datasets sharing source_id {policy.source_id!r} must have identical "
                    "owner policy"
                )

        # Validate every source before accountants are made visible to analysts.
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
        accountants: dict[str, Accountant[Any]] = {}
        staged_known: dict[str, tuple[str, Path | None, Accountant[Any]]] = {}
        for policy in entries.values():
            if policy.source_id in accountants:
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
                accountants[policy.source_id] = known_root
                continue
            root = _root_accountant(policy)
            authority = RootBudgetAuthority(policy, ledger)
            root._budget_spent = authority.initialize(root)
            root.install_root_budget_authority(authority)
            accountants[policy.source_id] = root
            staged_known[policy.source_id] = (policy.fingerprint, ledger, root)
        _known_roots.update(staged_known)
        return cls(roots, entries, accountants, ledger)

    def get(self, request_path: str, kind: DatasetKind) -> DatasetPolicy:
        if not self._roots:
            raise PermissionError(
                "private dataset loading is disabled; start the server with --root"
            )
        remote, _real, canon, rel = match_root(request_path, self._roots)
        try:
            policy = self._entries[(remote, rel)]
        except KeyError as exc:
            raise PermissionError(
                f"{canon.rstrip('/')}/{rel} is not listed in {POLICY_FILE}"
            ) from exc
        if policy.kind != kind:
            raise DatasetPolicyError(
                f"dataset {policy.dataset_id!r} is registered as {policy.kind}, not {kind}"
            )
        return policy

    def root_for(self, policy: DatasetPolicy) -> Accountant[Any]:
        return self._accountants[policy.source_id]


_registry = DatasetRegistry.empty()
_known_roots: dict[str, tuple[str, Path | None, Accountant[Any]]] = {}
_configuration_lock = threading.RLock()


def directory_roots(*dirs: str | Path) -> dict[str, tuple[str, str]]:
    """Roots for local directories, each named by its absolute path."""
    roots: dict[str, tuple[str, str]] = {}
    for d in dirs:
        absolute = os.path.normpath(os.path.abspath(os.path.expanduser(d)))
        roots[absolute] = (absolute, absolute)
    return roots


def configure_dataset_registry(
    roots: Roots | str | Path | None,
    ledger_path: str | Path | None = None,
) -> None:
    """Set the roots whose privjail.json files decide what can be loaded.
    A directory may be given in place of `roots` (see directory_roots)."""
    global _registry
    with _configuration_lock:
        if roots is None:
            _registry = DatasetRegistry.empty()
            Accountant.authoritative_root_registry.clear()
            return
        if isinstance(roots, (str, Path)):
            roots = directory_roots(roots)

        # Parse, validate, and initialize every new root before publishing any
        # part of the replacement registry.
        registry = DatasetRegistry.load(roots, ledger_path)
        _registry = registry
        Accountant.authoritative_root_registry.clear()
        Accountant.authoritative_root_registry.update(registry._accountants)
        if ledger_path is None and registry._entries:
            warnings.warn(
                "PrivJail dataset ledger is disabled; source budgets are enforced in process "
                "but restart persistence is disabled",
                RuntimeWarning,
                stacklevel=2,
            )


def dataset_registry_configured() -> bool:
    return bool(_registry._roots)


def registered_dataset(request_path: str, kind: DatasetKind) -> DatasetPolicy:
    return _registry.get(request_path, kind)


def registered_root(policy: DatasetPolicy) -> Accountant[Any]:
    return _registry.root_for(policy)
