# Python Primitive Audit

`PrivJail.Extractor.PrimitiveAudit` reads primitive attributes, declaration
modules/ranges, erased proposition binders, and declaration names from the Lean
environment. Python does not parse Lean source. The reviewed manifest in
`primitive_contracts.toml` must contain exactly one entry for every environment
boundary; missing, stale, and unclassified entries all fail.
Every classified boundary must also be the directly observed result of at
least one admitted successful Lean/Python parity fixture; a rejection-only
case, a profile neighbor, or an unobserved intermediate pipeline step is not
enough. Pipeline fixtures compare their final value, so only the last step
counts as correspondence coverage. The fixture document must carry
`admitted=true`, emitted by the Lean fixture definition; a missing or false
marker fails closed and does not count toward coverage.

The Lean fixture import closure also derives a schema-versioned coverage
registry from the actual `List Json` fixture term. It records terminal
declarations, all observed case IDs, and admitted successful case IDs; no
separate hand-written declaration or case-ID registration is used. Intermediate
pipeline steps do not count as observations. The extraction driver imports
`Profiles.All` and emits nonfatal source-identifying warnings
before lowering when a boundary is missing, has no admitted parity success, or
is stale. Python audit tests require the registry's declaration, case, and
success sets to match the emitted fixture document exactly; TOML remains the
source of truth for semantic profile membership and execute every admitted
case against the emitted Python boundary. The complete registration closure
intentionally imports the compiled profile fixtures, while the compatibility
fixture writer remains a thin aggregator.
`Profiles.All` is a default Lake target, so `lake build` refreshes this
persistent index before the canonical extraction driver runs. Warnings cover
the driver's imported Lean environment; a module that is not part of that
import closure is outside that extraction run.

Inventory schema version 8 records the persistent annotation owner and derives
`direct` versus `posthoc` attachment for every boundary. It includes declarations
owned by Lean core when a PrivJail Extractor registration module attaches their Python
representation post-hoc. The environment is the source of truth for ownership;
the manifest supplies only the post-hoc source line that Lean's persistent
extension does not retain. The schema also reports
every source-backed definition, opaque declaration, or theorem in a
`PrivJail.*.Primitive` ownership module that has no
`python_prim*` boundary attribute. Primitive modules contain boundary
definitions only: reference workers and predicates belong in `Model` or
`Derived`, while theorem-bearing material, including `PrimitiveFacts`, belongs
under `Proofs`.
It also reports `python_unfold` and `python_helper` directives found in raw
`Model` or `Proofs` modules. Those layers define Lean semantics and proofs
without Python-lowering policy; generic extraction directives belong in
`Derived` and trusted boundary annotations belong in `Primitive`.
Equation-compiler helpers and declarations without a source range are excluded
from this source-level ownership check.

`PrivJail.Raw.Numpy.Primitive` and `PrivJail.Raw.Pandas.Primitive` own all
carrier-specific NumPy and pandas boundaries, including explicitly classified
representation and positional bridges. Templates classified with the NumPy or
pandas backend may not reference project-local names, Python builtins, bare
Python functions, `math.*`, or Python ternaries; totalization belongs in Lean
Derived code or an explicit NumPy/pandas API option. Representation and fused
bridges remain visible in the same raw owner but use their distinct manifest
backend and contract class. A pandas scalar/representation boundary that
unavoidably materializes a Python builtin or control step must list the exact
observed operations in `reviewed_raw_python_semantics` and provide a rationale;
missing and stale review entries both fail the audit.

Backend-independent helpers have pure definitions in `PrivJail.Numeric` and
post-hoc Python registrations in `PrivJail.Extractor.Python.Numeric`.
Non-raw PrivJail runtime representations are registered by
`PrivJail.Extractor.Python.Runtime`. Neither registration owner may promote
`Rules`, `Derived`, `Model`, or `Proofs` declarations to trusted primitives.
Each owner also has a closed set of declaration modules it may annotate, so a
valid owner cannot be reused to register an unrelated semantic layer.

NumPy and pandas boundary behavior is tested against the exact runtime versions
pinned by `pyproject.toml` (`numpy==2.1.3`, `pandas==2.3.3`). Changing either
pin requires rerunning the complete correspondence suite and reviewing the
generated inventory rather than treating the upgrade as dependency-only churn.

Every used owner has one `[owner.<module>]` manifest record declaring its
allowed backend and contract classes. The checker admits exactly the two raw
Primitive owners and the two Extractor registration owners, rejecting Rules,
model modules, and undeclared owners. Separate semantic families, such as a
representation bridge and a fused positional operation, use separate backend,
profile, and contract classifications within the relevant raw owner.

The checker deliberately does not grade contract prose or infer operation
families from declaration names. Semantic quality is established by review and
Lean-computed parity fixtures. Automated checks cover complete classification,
environment-derived owner and attachment, owner policy, typed precondition
evidence, exact template/risk metadata, and admitted successful-fixture
coverage. For a preconditioned boundary, the manifest records the typed Lean
guard or producer that establishes admission, while the reviewed Lean fixture
explicitly attests that its concrete input is admitted. The marker is not a
machine-generated proof that an arbitrary guard applies. Reviewing both that
the concrete fixture satisfies the named evidence and that the evidence covers
the boundary's full mathematical precondition remains part of boundary review;
the checker does not synthesize arbitrary propositions.

Fixture schema version 1 always compares the semantic fields represented by
the Lean raw model, including values, logical dtype, shape, labels, names,
nullability, and categorical domains. Extra observations of backend-physical
details that the Lean model intentionally quotients away (for example the
concrete pandas `Index` subclass, MultiIndex level storage, and noncanonical
NaN payload bits) are optional globally but become strict whenever a fixture
includes them. Boundary families whose contract depends on one of those
details must opt in explicitly; canonicalizer-only tests do not count as
primitive correspondence coverage.

To add a primitive contract:

1. Run `lake build PrivJail PrivJail.Extractor.PrimitiveAudit
   PrivJail.Extractor.PrimitiveParityFixtures` in `privjail-lean`.
2. Import the public `PrivJail` module plus
   `PrivJail.Extractor.PrimitiveAudit` in a temporary Lean driver, then invoke
   `#write_python_primitive_inventory "/tmp/inventory.json"`. Every executable
   boundary must be reachable from the public import closure; there is no
   second hand-maintained module list that can silently omit it.
3. Add the declaration to the sorted `[[group]]` for its declaration module,
   backend, annotation owner, and attachment. Choose `exact_raw_api`,
   `preconditioned`, `numerical_refinement`, `representation_bridge`, or
   `intentional_fused_boundary`; there is no default classification. Add or
   update the owner's `[owner.<module>]` record with the reviewed backend and
   contract classes. Owner modules must be one of
   `PrivJail.Raw.Numpy.Primitive`, `PrivJail.Raw.Pandas.Primitive`,
   `PrivJail.Extractor.Python.Numeric`, or
   `PrivJail.Extractor.Python.Runtime`.
4. Reuse a `[profile.*]` only when every listed declaration has the same
   semantic contract. Every profile has an explicit sorted `members` list, and
   every boundary still pins its exact kind, operation, evaluation context, and
   profile. Keep nontrivial families narrow; declaration-specific fields may
   add ownership or AST review evidence but cannot override profile semantics.
   Every profile also declares `coverage = "boundary" | "profile"`.
   Numerical refinements, representation bridges, and intentional fused
   boundaries require a successful fixture for every member. Exact raw and
   preconditioned profiles normally require one representative success fixture;
   heterogeneous profiles must be split or upgraded to boundary coverage.
5. Record the declaration module separately from `annotation_owner` and
   `attachment`. Inventory-derived owner and attachment must match the manifest.
   A post-hoc attachment also requires `annotation_location`. A separately
   attached `python_eval_context` must have the same persistent owner as its
   primitive mapping.
6. Every `preconditioned` profile needs sorted `precondition_evidence`. Use
   `erased:<binder>` for an inventoried proposition parameter or
   `guard:<Lean.declaration>` for the public admission helper used by extracted
   callers. The checker validates binder identity/type availability and guard
   existence. Guard call-graph completeness remains a review obligation.
7. Review the semantic prose for the exact observables and known differences,
   such as rounding order, NaN payloads, signed zero, saturation, or backend
   exceptions. This review is intentionally not a keyword-based automated
   check; executable fixture coverage is the automated semantic backstop.
8. Copy the emitted operation, kind, evaluation context, AST risks, and
   project-local names exactly. Every project-local name must resolve to a
   checked Python source symbol; unresolved records are errors. A resolved
   project-local name is still forbidden when the annotation owner is a raw
   `Primitive` module. Comprehensions, lambdas, mutation, pipelines, and
   multi-operation expressions are compound boundaries and require a concrete
   rationale in addition to their exact `reviewed_risks` list.
9. Add a fixture in the corresponding domain module under
   `PrivJail.Extractor.PrimitiveTests.Profiles` when the boundary represents
   a new value, dtype, shape, index, name, nullable, category, or error behavior.
   `parity` cases must use the actual Lean result. `contract_rejection` checks
   only a Lean-computed false admission result and does not invent backend
   behavior. Use `backend_error` with the same false admission result when the
   backend exception itself is useful guard coverage. Rejection and backend
   error cases never satisfy success-coverage policy.

The fixture runner executes the exact inventory template with shared inputs and
compares values plus dtype, shape, index, name, actual missingness, and
categorical metadata. Float64 index bits, categorical index categories/order,
and pandas MultiIndex level names are strict observables; expected fixtures may
not omit them. Dtype and
missingness are separate observables: dtype
records pandas storage such as `Int64`, `boolean`, or `category`, while the
canonical `nullable` field means `isna().any()` for a Series and reports that
boolean per DataFrame column. It does not mean that a dtype is nullable-capable.
An unnamed zero-based `RangeIndex` normalizes to Lean's empty-index sentinel;
non-prefix subsets retain concrete labels. This is a systematic fixture
harness, not a generic Lean evaluator, so new semantic families still need
representative Lean-computed cases.

Run the focused check with:

```text
.venv/bin/python -m pytest test/test_primitive_audit.py
```
