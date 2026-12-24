/-
Copyright 2026 TOYOTA MOTOR CORPORATION.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-/

import PrivJail.RuleInterface
import PrivJail.Raw.Numpy
import PrivJail.RuleHelpers.NDArray.Impls
import PrivJail.Rules.NDArray.Impls.ValueOps

namespace PrivJail

/-! Executable structural helpers and storage-view implementations for private NDArray rules. -/

/-- Helper: matches `pshape = .record :: rest`.

    Decomposed into a list-`casesOn` then `PrivDim`-`casesOn` (two
    explicit matches) rather than the more natural `.record :: rest`
    fused pattern. The fused pattern compiles to Lean's
    `_sparseCasesOn_1` auxiliary which itself unfolds to `List.rec` —
    a kernel recursor the Python extractor has no rendering hook for
    (the extractor has no rendering hook for that recursor). The two-step
    form compiles to vanilla `match_1`
    auxiliaries that the extractor already handles. Semantics
    unchanged. -/
@[python_unfold]
def recordHeadParams? (v : PrivNDArray) : Option PrivShape :=
  match v.pshape with
  | [] => none
  | h :: rest =>
    match h with
    | .record => some rest
    | .fixed _ => none

-- The match expressions inside `recordHeadParams?` now generate two
-- vanilla `casesOn`-backed aux constants (no `_sparseCasesOn` since
-- the catchall was replaced with an explicit `.fixed _` case). Register
-- both `match_*` constants for the extractor's auto-unfold list so
-- callers' `@[python_unfold]` re-entry can lower the match cleanly.
register_python_unfold PrivJail.recordHeadParams?.match_1
register_python_unfold PrivJail.recordHeadParams?.match_3


/-- Map a `Int64 → Int64` function over every element of an Int64
    ndarray. Shape, pshape, align, bound are preserved. Domain becomes
    `.any .int64`. Returns `.domainMismatch` for non-int64 inputs. -/
@[reducible] def mapInt64NDArrayImpl (proj : Int64 → Int64) :
    RuleImpl [.privNDArray] .privNDArray :=
  fun env c =>
    let v := env.lookup .here
    match v.value with
    | .int64 raw =>
        (.ok { storage := .plain (.int64 (raw.map proj)),
               pshape := v.pshape,
               align := v.align,
               bound := v.bound,
               domain := .int64 none none none,
               maxRecords := v.maxRecords }, c)
    | .float64 _ => (.error .domainMismatch, c)
    | .uint64 _ => (.error .domainMismatch, c)

/-! ### Lattice-backed float64 storage consumption

These internal rules expose the int64 witness stored inside
`.latticeFloat64` storage. They do not change `BoundRel`: for
lattice-backed storage, `PrivNDArray.records` already uses the witness
records as the primary privacy metric. -/

@[reducible] def latticeProvenanceFloat64NDArrayImpl :
    RuleImpl [.privNDArray]
      (.pair (.pub Bool) (.pub NDArrayFloat64LatticeProvenance)) := fun env c =>
  match (env.lookup .here).storage with
  | .latticeFloat64 _ p => (.ok (true, p), c)
  | .plain _ => (.ok (false, { k := 0, linf? := none, l1? := none, l2? := none }), c)

@[reducible] def latticeWitnessFloat64NDArrayImpl :
    RuleImpl [.privNDArray] .privNDArray := fun env c =>
  let arr : PrivNDArray := env.lookup .here
  match arr.storage with
  | .latticeFloat64 raw p =>
      (.ok {
        storage := .plain (.int64 raw)
        pshape := arr.pshape
        align := arr.align
        bound := arr.bound
        domain := .int64 p.linfBound? p.l1Bound? p.l2Bound?
        maxRecords := arr.maxRecords }, c)
  | .plain _ => (.error .domainMismatch, c)

@[reducible] def latticeScaleKFloat64NDArrayImpl :
    RuleImpl [.privNDArray] (.pub Int) := fun env c =>
  match (env.lookup .here).storage with
  | .latticeFloat64 _ p => (.ok ((p.k : Nat) : Int), c)
  | .plain _ => (.error .domainMismatch, c)

/-! ### Explicit float64 materialization / weakening

Ordinary float operations consume the materialized float view. When the
input is lattice-backed, this rule is the explicit boundary that weakens the
storage to plain float64 and drops numeric float claims. -/

@[reducible] def materializeFloat64NDArrayImpl :
    RuleImpl [.privNDArray] .privNDArray := fun env c =>
  let arr : PrivNDArray := env.lookup .here
  match arr.domain with
  | .float64 _ _ _ _ =>
      (.ok {
        storage := .plain arr.value,
        pshape := arr.pshape,
        align := arr.align,
        bound := arr.bound,
        domain := .float64 false none none none,
        maxRecords := arr.maxRecords }, c)
  | .int64 _ _ _ => (.error .domainMismatch, c)
  | .uint64 _ => (.error .domainMismatch, c)


end PrivJail
