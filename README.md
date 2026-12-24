# PrivJail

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
For process isolation, start the server with the owner-controlled dataset
registry:

```sh
uv run python -m privjail serve localhost 12345 \
  --datasets examples/datasets.json
```

Run the client in another terminal:

```sh
uv run python examples/basic_query.py --eps 1.0 \
  --remote --host localhost --port 12345
```

Remote clients pass the registered dataset ID (`adult_train`); the server
keeps the data and schema paths under owner control. Add
`--ledger budgets.sqlite3` to persist source budgets across server restarts.
Without a ledger, budget state lasts for the server process only.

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

Benchmark implementations and their reproducible environments are maintained
under [`pjbench/`](pjbench/README.md). They are separate from the small
repository example and use the benchmark lock file.

## License

This project is licensed under the Apache License 2.0; see [LICENSE](LICENSE).

Copyright 2025-2026 TOYOTA MOTOR CORPORATION.
