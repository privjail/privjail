# Test Suite Taxonomy

Tests are organized by the contract they protect. Add a new test beside the
closest protected boundary, keeping shared construction and expected-value
helpers in `runtime_support.py` only when they are used across modules.

Runtime tests assert public or verified behavior; exact lowering belongs in
extractor tests or primitive contract/parity manifests. Raw `python_prim*`
edge cases are centralized in Lean-emitted parity fixtures, not local NumPy or
pandas reimplementations.

Runtime tests must not inspect Lean or generated Python source. Source-shape
assertions belong only in extractor or audit tests where emitted syntax,
ownership, or fail-closed behavior is itself the contract under review.

| Area | Modules |
| --- | --- |
| NumPy storage and ordinary API operations | `test_privjail_numpy_storage.py`, `test_privjail_numpy_operations.py` |
| NumPy lattice and fixed-point algorithms | `test_privjail_numpy_lattice.py` |
| NumPy sampling and subsampling | `test_privjail_numpy_sampling.py` |
| Runtime counter and accountant hook behavior | `test_privjail_runtime_core.py` |
| Basic query and benchmark/egrpc workflows | `test_privjail_examples_egrpc.py` |
| Accounting, mechanisms, and aggregate release | `test_privjail_accounting_aggregates.py`, `test_privjail_pandas_aggregates.py` |
| Program/list extraction and type safety | `test_program_extraction.py` |
| Derived extraction and interop composition | `test_extractor_derived.py` |
| Series elementwise and typed operations | `test_privjail_pandas_series_elementwise.py` |
| Series aggregation, categorical, and alignment behavior | `test_privjail_pandas_series_aggregates.py` |
| DataFrame column access and assignment | `test_privjail_pandas_dataframe_columns.py` |
| DataFrame nullable, cut, and ingress behavior | `test_privjail_pandas_dataframe_nullable_cut.py` |
| DataFrame groupby, reductions, shape, and row operations | `test_privjail_pandas_dataframe_groupby.py` |
| Lean-emitted primitive parity and fixture schema | `test_primitive_parity.py` |
| Raw Lean model examples | `test_raw_pandas_boundary.py`, `test_raw_ndarray_boundary.py` |

The raw boundary, primitive-audit, dataset-registry, and extractor-correctness
modules remain separate because they validate manifests, Lean-generated
inventory, or fixture execution rather than product runtime behavior.
