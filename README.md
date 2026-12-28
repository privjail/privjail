# PrivJail

[![CI](https://github.com/privjail/privjail/actions/workflows/ci.yaml/badge.svg)](https://github.com/privjail/privjail/actions/workflows/ci.yaml)
[![PyPI](https://img.shields.io/pypi/v/privjail)](https://pypi.org/project/privjail/)
[![Python](https://img.shields.io/pypi/pyversions/privjail)](https://pypi.org/project/privjail/)
[![License](https://img.shields.io/pypi/l/privjail)](https://github.com/privjail/privjail/blob/main/LICENSE)

PrivJail enforces differential privacy in Python.

**Warning: this project is in development and is not recommended for production use.**

Security and stability are not guaranteed, and breaking changes may occur.

## Installation

PrivJail requires Python 3.11 or later.

```sh
pip install privjail
```

## Basic Query

The repository keeps one small example based on the Adult dataset. Download
the data and run it locally:

```sh
./examples/download_dataset_adult.bash
uv run python examples/basic_query.py --eps 1.0
```

Custom local files can be supplied with `--data-path` and `--schema-path`.

### Process isolation

For untrusted analysts, the data stays in a separate server process. The
data owner lists the files that may be loaded, with their schemas and
budgets, in a `privjail.json` placed in the data directory (see
[`examples/privjail.json`](examples/privjail.json)); paths are relative to
that directory, and files not listed cannot be loaded. Start the server on
the directory:

```sh
uv run python -m privjail serve localhost 12345 --root examples
```

Run the client in another terminal:

```sh
uv run python examples/basic_query.py --eps 1.0 \
  --remote --host localhost --port 12345
```

In remote mode, the schema and budget arguments of `read_csv` and `load`
are ignored; the server's `privjail.json` decides them. Budgets are named
by the file's path on the server unless `privjail.json` gives a
`source_id`. Add `--ledger budgets.sqlite3` to keep budgets spent across
server restarts; without a ledger, budget state lasts for the server
process only. A `privjail.json` whose policy changes while a ledger already
records the file makes the server refuse to start until the ledger is
migrated.

### Sessions

`privjail.Session` launches and connects to the server in one place, and
makes a server directory `R` appear to `read_csv` and `load` as an empty
local directory `L` (`mounts={R: L}`), so the same analysis code runs in
every mode:

```python
import privjail as pj
import privjail.pandas as ppd

with pj.spawn_session(mounts={"/data/adult": "adult"}):    # local server process
    df = ppd.read_csv("adult/train.csv")
```

`local_session` runs in-process with the same mount rules,
`connect_session` connects to a running server, and `gateway_session`
launches the server over ssh on a gateway that decrypts the data inside a
TDX VM (see `privjail-admin`). In every mode, `privjail.json` in `R`
decides what can be loaded.

## JAX (experimental, unverified)

`privjail.jax` runs JAX computations, including `jax.jit`-compiled
training steps, on private arrays, e.g. for DP-SGD
([`examples/dpsgd_jax.py`](examples/dpsgd_jax.py)). It needs the optional
`jax` extra (`pip install "privjail[jax]"`; the development environment
includes it):

```sh
uv run python examples/download_dataset_mnist.py
uv run python examples/dpsgd_jax.py
```

Its sensitivity tracking is **not formally verified**: the rules for JAX
primitives are hand-written Python, unlike the NumPy/Pandas rules extracted
from the Lean formalization. Private data enters it only through
`privjail.jax.asarray()`, which converts a verified `PrivNDArray`;
`privjail.clip_norm`, `normalize`, `sample` and `gaussian_mechanism` also
accept JAX values.

## Development

Install the root environment from the committed lock file:

```sh
uv sync
uv run pytest
```

Lean sources and the extraction driver live in `privjail-lean/`:

```sh
cd privjail-lean
lake build
lake env lean extract_privjail_python.lean
```

The generated Python is checked into `src/privjail`; templates and Lean
definitions are the source of truth for new verified operations.

## Reference

PrivJail is described in the following paper, which appears at SIGMOD 2027:

> Shumpei Shiina, Sho Nakatani, Takumi Hiraoka, and Kenjiro Taura.
> PrivJail: Toward Verified Differential Privacy in Pythonic Data Processing.
> *Proc. ACM Manag. Data* 5, 1 (SIGMOD), Article 47 (February 2027).
> https://doi.org/10.1145/3875399

## License

This project is licensed under the Apache License 2.0; see [LICENSE](LICENSE).

Copyright 2025-2026 TOYOTA MOTOR CORPORATION.
