# Copyright 2025 TOYOTA MOTOR CORPORATION.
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

"""session.py -- unified session/lifecycle interface for privjail's
deployment modes:

  local_session(mounts)        -- everything runs in-process; no server.
  connect_session(host, port)  -- connect to a server someone else launched
                                   and manages; never touches its lifecycle.
  spawn_session(port, mounts)  -- launch a dataserver as a local subprocess,
                                   own its whole lifecycle.
  gateway_session(host, ..., mounts)
                               -- launch the gateway over ssh (attestation,
                                   mount, dataserver), own its whole
                                   lifecycle including both ssh processes.

mounts={R: L} means the same in local, spawn and gateway sessions, in the
order of `mount R L`: directory R where the data server runs (this machine,
or the gateway) appears to privjail's file-reading functions as the local
directory L. L must be an existing empty directory (relative to the current
directory); only the files listed in the data owner's privjail.json in R can
be read, with the schema and budget given there. ["R"] is short for
{R: basename(R)}. See privjail.datapath and privjail.dataset_registry.

All four return a Session, usable as a context manager (or via explicit
.close()) with the same shape regardless of mode -- what close() actually
does depends on how the session was created. The rule that makes this
coherent: whichever constructor launched a server is the one whose close()
retires it; connect_session never touches a server it didn't create.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
from typing import Callable, Mapping, Optional, Sequence

import egrpc
from egrpc import connect as _egrpc_connect, disconnect as _egrpc_disconnect

from .datapath import check_mount_points, set_client_mounts
from .dataset_registry import configure_dataset_registry
from .dirspec import default_name, path_error

_SERVER_STARTED_RE = re.compile(r"Server started on port (\d+) \(pid = (\d+)\)")


class LaunchError(Exception):
    pass


@egrpc.function
def shutdown_remote_server() -> None:
    egrpc.shutdown_server()


class Session:
    """Returned by local_session()/connect_session()/spawn_session()/
    gateway_session(). Use as a context manager, or call .close()
    explicitly; safe to call close() more than once."""

    def __init__(self, port: Optional[int], close_fn: Callable[[], None]):
        self.port = port
        self._close_fn = close_fn
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._close_fn()

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


MountsArg = Sequence[str] | Mapping[str, str] | None


def _mount_pairs(mounts: MountsArg) -> list[tuple[str, str]]:
    """[(absolute local mount point L, R)], with the mount points checked
    (each an existing empty directory, no two the same or nested). Only the
    client keeps L; the server only learns R."""
    if mounts is None:
        return []
    pairs = list(mounts.items()) if isinstance(mounts, Mapping) else [(r, default_name(r)) for r in mounts]
    points = check_mount_points([local for _, local in pairs])
    return [(point, remote) for point, (remote, _) in zip(points, pairs)]


def _local_dir(path: str) -> str:
    p = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(p):
        raise FileNotFoundError(f"{path!r} is not a directory")
    return p


def _with_mounts(session_close: Callable[[], None], mounts: list[tuple[str, str]] | None) -> Callable[[], None]:
    """Activates the client-side mounts; the returned close undoes them."""
    set_client_mounts(mounts)

    def close() -> None:
        try:
            session_close()
        finally:
            set_client_mounts(None)
    return close


def local_session(mounts: MountsArg = None, ledger: Optional[str] = None) -> Session:
    """Mode 1: no server; everything runs in-process. With mounts (of local
    directories), the same mount rules as the other modes apply in-process,
    with budgets kept in `ledger` if given. close() only drops the mounts."""
    pairs = [(m, _local_dir(b)) for m, b in _mount_pairs(mounts)]
    if mounts is not None:
        configure_dataset_registry({r: (r, r) for _, r in pairs}, ledger)

    def _close() -> None:
        if mounts is not None:
            configure_dataset_registry(None)
    return Session(port=None, close_fn=_with_mounts(_close, pairs if mounts is not None else None))


def connect_session(host: str, port: int) -> Session:
    """Mode 2: connect to a server someone else launched and manages.
    close() only disconnects -- it never shuts the server down, since this
    session doesn't own it."""
    _egrpc_connect(host, port)
    return Session(port=port, close_fn=_egrpc_disconnect)


def _wait_for_banner(proc: subprocess.Popen[str], label: str, timeout: float) -> int:
    """Waits for `proc`'s stdout to print "Server started on port <port>
    (pid = <pid>)." and returns the port. Keeps draining stdout for the
    life of the process (even after the port is found) so the child never
    blocks on a full pipe. Raises LaunchError on early exit or timeout."""
    port_found = threading.Event()
    result: dict[str, int] = {}
    output_lines: list[str] = []

    def reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            output_lines.append(line)
            if "port" not in result:
                m = _SERVER_STARTED_RE.search(line)
                if m:
                    result["port"] = int(m.group(1))
                    port_found.set()

    threading.Thread(target=reader, daemon=True).start()

    deadline = time.monotonic() + timeout
    while not port_found.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            proc.terminate()
            raise LaunchError(
                f"{label} did not report a server port within {timeout}s. "
                f"Output so far:\n{''.join(output_lines)}"
            )
        if proc.poll() is not None:
            raise LaunchError(
                f"{label} exited (code {proc.returncode}) before starting "
                f"the server. Output:\n{''.join(output_lines)}"
            )
        port_found.wait(timeout=min(0.2, remaining))

    return result["port"]


def _shutdown_and_disconnect() -> None:
    try:
        shutdown_remote_server()
    finally:
        _egrpc_disconnect()


def spawn_session(port: int = 0, timeout: float = 10.0, mounts: MountsArg = None,
                  ledger: Optional[str] = None) -> Session:
    """Mode 3a: launch a dataserver as a local subprocess and connect to
    it. close() asks it to shut down over RPC and disconnects, falling
    back to killing the subprocess if it doesn't exit promptly. mounts are
    of local directories, as in the other modes; budgets are kept in
    `ledger` if given."""
    pairs = [(m, _local_dir(b)) for m, b in _mount_pairs(mounts)]
    proc = subprocess.Popen(
        [sys.executable, "-m", "privjail.server.dataserver", str(port),
         *[x for r in sorted({r for _, r in pairs}) for x in ("--root", r, r, r)],
         *(["--ledger", os.path.abspath(os.path.expanduser(ledger))] if ledger is not None else [])],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assigned_port = _wait_for_banner(proc, "local dataserver", timeout)
    _egrpc_connect("localhost", assigned_port)

    def _close() -> None:
        try:
            _shutdown_and_disconnect()
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()

    return Session(port=assigned_port,
                   close_fn=_with_mounts(_close, pairs if mounts is not None else None))


def gateway_session(host: str, local_port: int,
                    mounts: MountsArg = None,
                    timeout: float = 60.0) -> Session:
    """Mode 3b: launch the gateway over ssh (attestation, mount,
    dataserver), tunnel a local port to it, and connect. close() asks the
    remote server to shut down, disconnects, and tears down both ssh
    processes.

    `mounts` maps the encrypted directories to use -- by their path on the
    gateway as granted by the data owner (absolute, or ~/... in your home
    there) -- to local mount points: {"~/data_enc": "data"} makes it appear
    as the (existing, empty) local directory ./data."""
    if not mounts:
        raise ValueError("gateway_session needs at least one directory in `mounts`")
    for remote in mounts:
        err = path_error(remote)
        if err:
            raise ValueError(f"invalid gateway directory {remote!r}: {err}")
    pairs = _mount_pairs(mounts)
    words = sorted({r for _, r in pairs})   # plain characters only (path_error), no quoting needed
    gateway_proc = subprocess.Popen(
        ["ssh", host, *words],
        # kept open for the session: the gateway shuts down when it closes
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    remote_port = _wait_for_banner(gateway_proc, f"`ssh {host}`", timeout)

    tunnel_proc = subprocess.Popen(["ssh", "-L", f"{local_port}:localhost:{remote_port}", host, "-N"])

    _egrpc_connect("localhost", local_port)

    def _close() -> None:
        try:
            _shutdown_and_disconnect()
        finally:
            tunnel_proc.terminate()
            # closing stdin ends the remote session; give the gateway a moment
            # to stop the dataserver and unmount before cutting the connection
            if gateway_proc.stdin is not None:
                gateway_proc.stdin.close()
            try:
                gateway_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                gateway_proc.terminate()

    return Session(port=local_port, close_fn=_with_mounts(_close, pairs))
