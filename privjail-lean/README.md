# PrivJail Lean Formalization

This repository contains a Lean 4 model of PrivJail's core runtime sensitivity
tracking logic.

PrivJail is a Python library for writing differentially private data analysis
programs. Unlike static sensitivity type systems, PrivJail tracks metadata at
runtime: sensitivity bounds, domains, alignment tags, and (for ndarrays) shape.
This Lean project proves that the tracked metadata is sound for a small
executable core language.

## Main Guarantee

The central theorem is `DBProgram.output_guarantee` in
`PrivJail/Program/Proof.lean`:

```lean
theorem output_guarantee {db : DBSpec} {D D' : db.Input} {ty : CoreTy}
    (p : DBProgram db ty)
    {v : CoreTy.denote ty}
    (h : p.run D = .ok v) :
    ∃ v', p.run D' = .ok v' ∧ OutputRel db.metric D D' ty v v'
```

Informally:

> If a PrivJail core program succeeds on one database, it also succeeds on
> every other database; and the two outputs satisfy a guarantee whose shape
> mirrors the output type.

`OutputRel` is recursive over the output type:

```lean
noncomputable def OutputRel {DB : Type} (mDB : Metric DB) (D D' : DB) :
    (ty : CoreTy) → CoreTy.denote ty → CoreTy.denote ty → Prop
  | .privNat, v, v'            => mDB.dist D D' ≤ 1 → PrivNat.OutputBounded v v'
  | .privInt, v, v'            => mDB.dist D D' ≤ 1 → PrivInt.OutputBounded v v'
  | .privFloat, v, v'          => mDB.dist D D' ≤ 1 → PrivFloat.OutputBounded v v'
  | .privDimInt, v, v'         => mDB.dist D D' ≤ 1 → PrivInt.OutputBounded v.base v'.base
  | .privNDArray, v, v'        => mDB.dist D D' ≤ 1 → PrivNDArray.OutputBounded v v'
  | .privSeries, v, v'         => mDB.dist D D' ≤ 1 → PrivSeries.OutputBounded v v'
  | .privDataFrame, v, v'      => mDB.dist D D' ≤ 1 → PrivDataFrame.OutputBounded v v'
  | .privAggNDArray, v, v'     => mDB.dist D D' ≤ 1 → PrivAggNDArray.OutputBounded v v'
  | .privAggSeries, v, v'      => mDB.dist D D' ≤ 1 → PrivAggSeries.OutputBounded v v'
  | .privAggDataFrame, v, v'   => mDB.dist D D' ≤ 1 → PrivAggDataFrame.OutputBounded v v'
  | .pub _, n, n'              => n = n'
  | .pair a b, v, v'           => OutputRel mDB D D' a v.1 v'.1
                                ∧ OutputRel mDB D D' b v.2 v'.2
  | .list a, xs, ys            => listForall₂ (OutputRel mDB D D' a) xs ys
```

So:

- **public** components (`.pub _`) are equal across runs — adjacency is not
  needed;
- **private** components (`.privNat`, `.privInt`, `.privFloat`, `.privDimInt`,
  `.privNDArray`, `.privSeries`, `.privDataFrame`, `.privAggNDArray`,
  `.privAggSeries`, `.privAggDataFrame`)
  satisfy their tracked sensitivity bound under DB adjacency;
- **compound** outputs (`.pair`, `.list`) decompose component-wise or
  element-wise, so a public subterm gives equality while a private subterm
  gives a bound.

`DBProgram.run` returns a typed `Result PrivJailError α`. The dual of the
main theorem, `DBProgram.run_error_stable`, certifies **error-kind
stability**: if `p.run D = .error e`, then `p.run D' = .error e` (with the
*same* error kind) on every other database. Error kinds
(`.shapeMismatch`, `.domainMismatch`, `.domainUnbounded`,
`.alignmentMismatch`, `.indexError`, `.valueError`, `.notImplementedError`)
are part of the rule semantics, so the Python extractor can lower them
directly to typed exceptions.

## What Is Modeled

The core language is intentionally small but executable. It includes:

- **scalar values**: private nat / int / fixed-point float
  (`.privNat`, `.privInt`, `.privFloat`, `.privDimInt`);
- **ndarrays**: runtime-shape arrays backed by a flat-buffer `RawNDArray`,
  with one `.record` axis denoting the privacy axis (`.privNDArray`);
- **pandas Series**: private columns (`.privSeries`);
- **pandas DataFrames**: private tables (`.privDataFrame`);
- **aggregate values**: aggregate ndarrays, Series, and DataFrames
  (`.privAggNDArray`, `.privAggSeries`, `.privAggDataFrame`);
- **public and compound values**: `.pub α`, `.pair a b`, and `.list a`;
- **rules** for filter, mask, clip, sum, value counts, categorical
  conversion, gather, groupby, matmul, L1/L2 normalization, L1/L2 clipping,
  softmax, and DP-SGD-style row pipelines;
- **reference-normal structural operators** over typed de Bruijn refs as part
  of the core language (not rules): `.pair leftRef rightRef`, `.fst pairRef`,
  `.snd pairRef`, and `.listGet indexRef listRef`. The index is a public `Nat`
  environment ref; fixed indices are introduced with
  `Program.Builder.listGetNat`;
- **presentation builders** from `PrivJail.Program.Builder` accept compound
  programs, evaluate them in documented left-to-right order, and expand to
  explicit `letBind` plus reference-only core operations without a second AST.

See `PrivJail/Examples.lean` for concrete programs (DP-SGD-style training
step, bound extraction, shape introspection, groupby-sum over a categorical
column, …). The examples can be evaluated with Lean's `#eval`.

## What Is Not Modeled

This repository does not prove the whole Python implementation correct.

In particular:

- there is no formal bisimulation between Python PrivJail and this Lean core;
- `PrivJail/DP.lean` contains a small abstract pure-DP layer and Laplace
  mechanism axioms; the Python mechanism implementations and accountants are
  not part of the current end-to-end theorem;
- the main theorem proves sensitivity-bound and public-stability soundness, not
  an end-to-end privacy theorem for arbitrary Python code;
- Pandas and NumPy behavior is represented by executable raw semantic models;
  correspondence between explicitly annotated Python primitives and those
  Lean models remains a reviewed and tested extraction boundary.

## Code Organization

The implementation keeps executable definitions, proofs, and Python lowering
separate:

- `PrivJail/Program/{Core,Builder,Proof}.lean` contains the reference-normal
  core language, presentation-only smart constructors, and program soundness;
- `PrivJail/PrivTerm/` defines each private value family and its local metadata
  and relational semantics;
- `PrivJail/RecordSequence/` provides the generic record-sequence capability,
  metric laws, adapters, paths, and canonical registry used by alignment
  proofs. `PrivNDArray`, `PrivSeries`, and `PrivDataFrame` are registered
  capabilities of this abstraction;
- `PrivJail/Raw/Pandas/` and `PrivJail/Raw/Numpy/` separate semantic models,
  primitive operations, derived operations, and proofs;
- `PrivJail/Numeric.lean` owns backend-independent scalar/list semantics;
  `PrivJail/Extractor/Python/{Numeric,Runtime}.lean` owns the corresponding
  post-hoc Python registrations and non-raw runtime representations;
- `PrivJail/Rules/<Type>.lean` exposes verified `Rule` bundles. Matching
  `Rules/<Type>/Impls*.lean` and `Rules/<Type>/Proofs*.lean` files contain the
  executable `RuleImpl`s and their soundness proofs. Program compositions may
  remain in the public bundle when they add no new proof obligation;
- `PrivJail/Extractor/` contains Python lowering and the primitive-boundary
  audit infrastructure.

## Why Alignment Matters

The main technical issue is alignment.

PrivJail allows element-wise operations only when two record sequences have
the same alignment tag. The tag is runtime metadata, but the proof must attach
semantic meaning to it: sequences with the same tag must be views of a common
record source.

That semantic fact is maintained by the program-level invariant
`SourceAlignInv`. Rules do not manipulate the whole invariant directly.
Instead, each rule proves local obligations about its own `RuleImpl`,
and the program proof composes those obligations across the whole program.

The alignment layer works through `RecordSequenceImpl`, not by branching over
NDArray, Series, and DataFrame cases throughout the program proof. Each private
record type supplies its record projection, alignment and bound accessors,
metric specification, and the laws connecting them to `ControlRel`,
`BoundRel`, and `MetadataValid`. This keeps the program theorem generic and
provides the extension point for future record-bearing private types.

For ndarrays, the record axis is identified by a `.record` marker in the
runtime `PrivShape`, and the canonical record view is
`RawNDArray.recordsAlongBottom`. Shape-sensitive operations (matmul, swap
axes, …) use Option-returning primitives whose success is justified by
`ShapeValid`.

## Rule Separation

The most important design choice in this formalization is that every verified
PrivJail operation is packaged as a rule with an executable implementation and
several separate proof obligations.

This separation matters because PrivJail's runtime metadata has several
different jobs. A rule can be correct about control flow but wrong about
sensitivity; it can preserve domains but break alignment; it can preserve an
alignment tag but fail to preserve the semantic record correspondence behind
that tag. Treating all of these as one large "soundness" theorem makes the
proof hard to maintain and obscures which part of a rule is responsible for
which guarantee.

The current rule interface separates the proof into local responsibilities:

- `control_sound`: paired runs produce the same next counter and agree on
  success versus error, error kind, and every `ControlRel`-visible output;
- `counter_sound`: the counter never decreases in any single execution. It
  requires neither a paired run nor metadata validity;
- `metadata_sound`: a successful single execution produces the type-specific
  `MetadataValid` bundle, including shape, domain, size, and, where applicable,
  finiteness and ndarray provenance obligations;
- `bound_sound`: under `EnvMetricInv`, two successful executions with a shared
  output counter and `ControlRel`-related outputs satisfy output `BoundRel`;
- `align_sound`: under the same inputs and explicit counter monotonicity,
  returns the rule-local `AlignmentEvidence`.

These obligations are intentionally local. A rule proves facts about one
application of its own `RuleImpl`. It does not know the whole program
environment, and it does not update the global alignment invariant itself.
The interpreter combines the local source update with `bound_sound` and the
incoming `SourceAlignInv` to construct the invariant for the extended
environment.

For binary (and higher-arity) rules, shared-source evidence is threaded
through `SourceAlignInv`; rules query a derived pairwise view inside
`bound_sound` rather than receiving a separate oracle.

The program proof then maintains:

- `EnvControlInv`: paired metadata/control agreement;
- `EnvMetricInv`: `EnvControlInv` plus `EnvBoundRel` and `SourceAlignInv`;
- `BoundRel`: per-value relational sensitivity evidence;
- `SourceAlignInv`: cross-environment alignment/source evidence;
- `MetadataValid`: type-specific single-run metadata invariants.

The result is a compositional proof architecture: rule authors prove small
operation-specific facts, while the program theorem explains why those facts
compose into a whole-program output guarantee.

## Design Principles

- `*Valid` predicates (`ShapeValid`, `DomainValid`, `SizeValid`, and where
  relevant `FiniteValid` and `ProvenanceValid`, bundled as `MetadataValid`)
  are single-run invariants.
- `*Rel` predicates relate two independent executions (`ControlRel`,
  `BoundRel`).
- `ControlRel` is an internal invariant used to chain rule proofs; it is
  intentionally not exposed in `OutputRel`.
- `OutputRel` carries only user-observable guarantees — public
  components state equality, private components state bounds, pair decomposes.
- Shape, domain, alignment, and pshape metadata are runtime values, not type
  indices. This matches the Python/NumPy/Pandas surface, where these values
  are discovered at runtime.
- Public outputs are proven *stable*, not merely bounded by zero: observing a
  `.pub α` value does not require adjacency.
- Compound outputs expose guarantees component-wise.

If a caller wants to observe internal metadata (e.g. domain, alignment,
shape), they should expose it through a dedicated rule whose output type is
public, then read it through the same `output_guarantee`.

## Python Extraction Boundary

`Rule` is the public extraction boundary: it bundles a computable `RuleImpl`
with an erased `RuleSoundness` witness. Composed programs are first reduced to
the reference-normal `Program` core and then converted to the same `Rule`
interface; the extractor does not interpret a second surface AST.

Raw operations whose Python execution replaces their Lean body are marked by
one of the `python_prim*` annotations. These annotations are explicit trust
points, not Lean proofs. `Extractor/PrimitiveAudit.lean` inventories every
such boundary; the audit tests reject extraction directives placed in
semantic-model or proof modules. Compact parity profiles live under
`Extractor/PrimitiveTests/Profiles/`; extraction emits a warning when a
registered primitive has no admitted successful parity fixture. The Python
test suite evaluates the generated fixtures against NumPy and pandas,
including boundary and exceptional inputs.

## Building

This project uses Lean 4 and Lake.

```bash
lake build
lake env lean extract_privjail_python.lean
```

The second command regenerates the Python modules under `../src/privjail/` and
reports missing or stale primitive parity coverage. From the repository root,
run the Python validation with:

```bash
uv run pytest
```

To find the main theorem:

```bash
grep -n "DBProgram.output_guarantee\|^theorem output_guarantee" PrivJail/Program/Proof.lean
```

To run the example evaluations, open `PrivJail/Examples.lean` in a Lean-aware
editor or build the project and inspect the `#eval` results in the Lean server.
