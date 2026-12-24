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
import PrivJail.Rules.NDArray.Impls.ValueOps

namespace PrivJail

/-! Executable aggregate-reduction implementations for private NDArrays. -/

/-- Parameters extracted from `sumRowsL1NDArrayRule` apply success: pshape rest
    after the leading `.record`, the L1 cap (C+1), and the `maxRecords`
    cap `N`. The row-count cap is public size metadata used for
    Int64-overflow checks; `v.bound` is privacy sensitivity, not a
    public row-count cap. -/
@[python_fields "rest" "C" "N", python_internal_struct]
structure SumRowsAggParams where
  rest : PrivShape
  C : Nat
  N : Nat

@[python_helper]
def sumRowsAggParams? (v : PrivNDArray) : Option SumRowsAggParams :=
  -- Requires `v.maxRecords = some N` and the overflow guard
  -- `N * bound ≤ Int64.maxValue.toInt.natAbs` so the column-wise sum
  -- stays within Int64 range.
  match v.pshape.head?, v.maxRecords with
  | some .record, some N =>
      match v.domain with
      | .int64 _ (some bound) _ =>
          if _h : bound = 0 then none
          else if N * bound ≤ Int64.maxValue.toInt.natAbs then
            some ⟨v.pshape.tail, bound - 1, N⟩
          else none
      | _ => none
  | _, _ => none

/-! L2 mirror of the `sumRowsAgg*` params layer: identical
    shape, keyed on `recordL2SqLeInt64`. `SumRowsAggParams` and
    `sumRowsAggErrorKind` are shared. -/

@[python_helper]
def sumRowsAggL2Params? (v : PrivNDArray) : Option SumRowsAggParams :=
  -- Refactored from the 2-discriminand `match v.pshape, v.domain
  -- with` + `Nat.succ C` pattern to a sequence of single-discr
  -- matches with an explicit `if bound = 0` guard, so the extractor
  -- can lower each match independently (the multi-discr matcher
  -- needs every `List` ctor registered, and `Nat.succ` patterns
  -- have no Python sequence-pattern equivalent — `Nat` is `int` in
  -- Python).  Semantics unchanged.
  match v.pshape.head?, v.maxRecords with
  | some .record, some N =>
      match v.domain with
      | .int64 _ _ (some bound) =>
          if _h : bound = 0 then none
          else if N * bound ≤ Int64.maxValue.toInt.natAbs then
            some ⟨v.pshape.tail, bound - 1, N⟩
          else none
      | _ => none
  | _, _ => none

/-- Error kind for `sumRowsL1NDArrayRule` when `sumRowsAggParams?` returns `none`.
    `.shapeMismatch` when the pshape lacks a record head; otherwise the
    domain is wrong — `.domainUnbounded` when no L1 bound is recorded,
    `.domainMismatch` when a bound is recorded but is `0` (rule requires
    a positive bound). -/
@[python_helper]
def sumRowsAggErrorKind (v : PrivNDArray) : PrivJailError :=
  -- Refactored from the 2-discriminand `match v.pshape, v.domain with`
  -- to a single-discriminand outer match on `Option PrivDim` so the
  -- expression-position `lowerMatcherExprIR?` can render it.  The
  -- value-position multi-discr matcher needs every ctor registered
  -- (including `List.cons`/`List.nil`), which we deliberately do not
  -- register because Python lists are runtime sequences.  The
  -- equivalent semantics: the outer match decides "is pshape's head
  -- the record axis?", and only then dispatches on `v.domain`.
  match v.pshape.head? with
  | some .record =>
      match v.domain with
      | .int64 _ none _ => .domainUnbounded
      | _ => .domainMismatch
  | _ => .shapeMismatch

/-- L2 mirror of `sumRowsAggErrorKind` (keyed on the `l2?` fact). -/
@[python_helper]
def sumRowsAggL2ErrorKind (v : PrivNDArray) : PrivJailError :=
  match v.pshape.head? with
  | some .record =>
      match v.domain with
      | .int64 _ _ none => .domainUnbounded
      | _ => .domainMismatch
  | _ => .shapeMismatch



/-! Sum axis-0 rows of a dynamic ndarray producing an aggregate-output
    NDArray. Requires domain `.recordL1LeInt64 C`, record axis at
    position 0, and `v.maxRecords = some N` with `N * (C + 1)` fitting
    in `Int64`.

    The output is a flat `PrivAggNDArray` with
    `value = .int64 (sumColumnsInt64 raw)` and
    `AggBound.l1 = some (v.bound * (C + 1))`. The bound proof composes
    the raw column-sum view with `sumList_dist_le_lcsDist`. -/

/-- Result helper for `sumRowsL1NDArrayImpl`.

The executable implementation uses the total `toInt64` projection. The public
params guard and dtype coherence prove that this projection is the actual
int64 payload in every successful semantic branch. -/
@[python_unfold]
def sumRowsAggResult (v : PrivNDArray) :
    Result PrivJailError PrivAggNDArray :=
  match sumRowsAggParams? v with
  | some p =>
      let raw := v.value.toInt64
      .ok {
        value  := v.value.sumColumnsInt64,
        shape  := raw.shape.tail,
        layout := .flat,
        -- Aggregate value-domain Linf = N * (C+1): a per-cell magnitude
        -- bound on the column-sum output. This is distinct from the
        -- sensitivity bound in `bound[0].l1`.
        domain := [NDArrayDomain.int64 (some (p.N * (p.C + 1))) none none],
        bound  := [{ l0 := none,
                     l1 := some (.nat (v.bound * (p.C + 1))),
                     linf := none,
                     l2 := none }] }
  | none => .error (sumRowsAggErrorKind v)

@[reducible] def sumRowsL1NDArrayImpl :
    RuleImpl [.privNDArray] .privAggNDArray :=
  fun env c => (sumRowsAggResult (env.lookup .here), c)

/-- Result helper for `sumRowsL2NDArrayImpl`. The output is a
    `PrivAggNDArray` with `AggBound.l2 = some (v.bound · (C+1))`,
    carrying the **linear** L2 sensitivity. -/
@[python_unfold]
def sumRowsAggL2Result (v : PrivNDArray) :
    Result PrivJailError PrivAggNDArray :=
  match sumRowsAggL2Params? v with
  | some p =>
      let raw := v.value.toInt64
      .ok {
        value  := v.value.sumColumnsInt64,
        shape  := raw.shape.tail,
        layout := .flat,
        -- Aggregate value-domain Linf = N * (C+1), the per-cell
        -- bound on the column-sum output. The L2 input bound
        -- (L2 norm ≤ p.C+1) implies per-cell |.| ≤ p.C+1.
        domain := [NDArrayDomain.int64 (some (p.N * (p.C + 1))) none none],
        bound  := [{ l0 := none,
                     l1 := none,
                     linf := none,
                     l2 := some (.nat (v.bound * (p.C + 1))) }] }
  | none => .error (sumRowsAggL2ErrorKind v)

@[reducible] def sumRowsL2NDArrayImpl :
    RuleImpl [.privNDArray] .privAggNDArray :=
  fun env c => (sumRowsAggL2Result (env.lookup .here), c)


end PrivJail
