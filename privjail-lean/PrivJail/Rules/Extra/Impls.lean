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
import PrivJail.Raw.Pandas.Validity

/-! # Extra application-level rule implementations

This module contains the executable definitions and guards for the
DiffPID3 Gini scorer. Proofs live in `PrivJail.Rules.Extra.Proofs`.
-/

namespace PrivJail

namespace ValueDomain

/-- Column-category extractor local to Extra. This mirrors the
`crosstabSeriesRule` restriction: crosstab output columns are pandas
column labels, so the target Series must have string categories. -/
@[python_unfold] def giniStringCategoricalTargets? : ValueDomain → Option (List String)
  | .string (.categorical cd) => some cd.categories
  | _ => none

end ValueDomain

namespace Extra

/-- Dyadic scale used by fixed-point private scalar scores. -/
@[python_unfold] def fixedScale (k : ℕ) : ℕ := 2 ^ k

/-- Nonnegative Int64 cell to Nat, defaulting negative values to zero.
The crosstab producer only emits nonnegative cells, but this total
definition keeps the raw scorer total. -/
@[python_unfold] def nonnegInt64ToNat (x : Int64) : ℕ :=
  x.toInt.toNat

/-- Fixed-point Gini contribution of one split-child row.

For row counts `n_c` and `n = Σ_c n_c`, the paper term is

`- n * (1 - Σ_c (n_c / n)^2) = (Σ_c n_c^2) / n - n`.

This returns `floor(2^k * ((Σ_c n_c^2) / n - n))` as an integer. Empty
rows contribute zero. -/
@[python_unfold] def giniRowScoreFixed (k : ℕ) (cells : List Int64) : ℤ :=
  let counts := cells.map nonnegInt64ToNat
  let n := counts.sum
  if n = 0 then
    0
  else
    let scale := fixedScale k
    let sq := (counts.map (fun x => x * x)).sum
    ((scale * sq / n : ℕ) : ℤ) - ((scale * n : ℕ) : ℤ)

/-- Proof-oriented Gini row scorer over natural count vectors. This is
definitionally the same arithmetic as `giniRowScoreFixed`, without the
`Int64 → Nat` projection noise. -/
@[python_unfold] def giniRowScoreNatFixed (k : ℕ) (counts : List ℕ) : ℤ :=
  let n := counts.sum
  if n = 0 then
    0
  else
    let scale := fixedScale k
    let sq := (counts.map (fun x => x * x)).sum
    ((scale * sq / n : ℕ) : ℤ) - ((scale * n : ℕ) : ℤ)


@[python_unfold] def giniPairRowCounts
    (rowTarget : RawValue) (colTargets : List String)
    (pairs : List (RawValue × RawValue)) : List ℕ :=
  colTargets.map (fun colTarget =>
    catCount (rowTarget, RawValue.string colTarget) pairs)

/-- Direct pair-list fixed-point Gini scorer. This is the Lean
specification used by the rule proof; the extracted Python primitive may
still execute the equivalent pandas crosstab implementation. -/
@[python_unfold] def giniScorePairsFixed
    (k : ℕ) (rowTargets : List RawValue) (colTargets : List String)
    (pairs : List (RawValue × RawValue)) : ℤ :=
  (rowTargets.map (fun rowTarget =>
    giniRowScoreNatFixed k (giniPairRowCounts rowTarget colTargets pairs))).sum

@[python_unfold] def giniScoreFixed (k : ℕ) (df : RawDataFrame) : ℤ :=
  df.rows.foldl
    (fun acc row => acc + giniRowScoreFixed k (RawRow.toInt64List df.columns.length row))
    0

end Extra

namespace RawSeries

/-- Executable fixed-point DiffPID3 Gini scorer over two aligned raw
categorical Series. Extraction emits this derived Lean definition as a
generated helper whose body is the reviewed crosstab pipeline and its
per-operation vectorized DataFrame/Series primitives. Keeping the helper
named makes the generated rule readable without adding a trusted Python
implementation boundary. -/
@[python_helper]
def giniScoreStringColumnsFixed
    (rowTargets : List RawValue) (colTargets : List String)
    (index columns : RawSeries) (k : ℕ) : ℤ :=
  match htargets : colTargets with
  | [] => 0
  | _ :: _ =>
      let counts := index.crosstabStringColumns rowTargets colTargets columns
      counts.giniScoreInt64 (Int64.ofNat (Extra.fixedScale k)) (by
        simp [counts, htargets])
        (RawSeries.crosstabStringColumns_rows_int64
          rowTargets colTargets index columns)

end RawSeries

namespace Extra

/-- Integer sensitivity budget for the fixed-point DiffPID3 Gini scorer.

For row-level LCS distance `B`, the real sensitivity is `2 * B`. At
dyadic scale `2^k`, the integer witness bound is therefore
`2 * B * 2^k`. Distance precedes the scale exponent in the argument order.
The executable scorer uses flooring in each row contribution; the verified
path-length proof shows that this introduces no additional integer slack. -/
@[python_unfold] def giniScoreBoundInt (B k : ℕ) : ℕ :=
  2 * B * fixedScale k

/-- Public execution envelope for the extracted int64 Gini scorer.

`n * 2^k ≤ 2^53` keeps the final fixed-point score exactly representable
when `PrivFloat` is viewed as float64.  The stronger quadratic condition
keeps every contingency-table intermediate in signed int64: each count,
its square, the row sum of squares, and that sum multiplied by `2^k`.
Using `max 1 N` also gives the empty-input case a finite scale limit. -/
@[python_unfold] def giniScoreExecutionSafe (N k : ℕ) : Prop :=
  -- Keep this cheap check first: extraction preserves conjunction order as
  -- Python short-circuit `and`, so hostile public `k` values cannot force a
  -- huge `2^k` allocation before rejection.
  k < 63 ∧
    max 1 N * fixedScale k ≤ 2 ^ 53 ∧
    max 1 N * max 1 N * fixedScale k ≤ Int64.maxValue.toInt.natAbs

private instance (N k : ℕ) : Decidable (giniScoreExecutionSafe N k) := by
  unfold giniScoreExecutionSafe
  infer_instance

/-- Executable side of the DiffPID3 fixed-point Gini score rule.

This mirrors `crosstabSeriesImpl`'s public guards: the two Series must be
aligned, the split Series must be categorical, and the target Series must
be a row-level string categorical Series. The first Series must have a
finite record bound `B`; the output sensitivity is `2 * B`. The soundness
proof lifts the aligned Series relations to edit paths over
`index.toRawValues.zip columns.toRawValues`. -/
@[reducible] def giniScoreSeriesImpl :
    RuleImpl [.privSeries, .privSeries, .pub ℕ] .privFloat :=
  fun env c =>
    let index := env.lookup .here
    let columns := env.lookup (.there .here)
    let k := env.lookup (.there (.there .here))
    match index.maxRecords with
    | none =>
        (.error (.domainUnbounded
          (some "giniScoreSeriesRule requires index.maxRecords to be set")), c)
    | some N =>
        if _hSafe : giniScoreExecutionSafe N k then
          if _halign : index.align = columns.align then
          match columns.unit with
          | .row =>
              match index.domain.categoricalTargets with
              | none =>
                  (.error (.domainMismatch
                    (some "giniScoreSeriesRule requires categorical index Series")), c)
              | some rowTargets =>
                  match columns.domain.giniStringCategoricalTargets? with
                  | none =>
                      (.error (.domainMismatch
                        (some "giniScoreSeriesRule requires string categorical columns Series")), c)
                  | some colTargets =>
                      match index.finiteBound with
                      | .ok B =>
                          (.ok { valueInt := RawSeries.giniScoreStringColumnsFixed
                                            rowTargets colTargets index.value columns.value k,
                                 k := k,
                                 boundInt := giniScoreBoundInt B k },
                           c)
                      | .error e => (.error e, c)
          | _ =>
              (.error (.domainMismatch
                (some "giniScoreSeriesRule requires row-level columns Series")), c)
          else
            (.error (.alignmentMismatch
              (some "giniScoreSeriesRule requires aligned Series")), c)
        else
          (.error (.valueError
            (some "giniScoreSeriesRule fixed-point execution envelope exceeded")), c)


end Extra

end PrivJail
