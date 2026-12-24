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

import PrivJail.Raw.Pandas.Basic
import PrivJail.Raw.Numpy.Basic
import PrivJail.Numeric

/-!
  Pure reference-model helpers used by raw pandas boundaries.

  These definitions describe Lean-side list, row, and cell semantics. They do
  not introduce trusted Python primitive boundaries; `Primitive.lean` imports
  this module and keeps the corresponding pandas/NumPy annotations visible in
  one place.
-/

namespace PrivJail

/-! ### DataFrame-to-NumPy row models -/

/-- Lift a row to a rank-1 `RawNDArray Int64` of shape `[ncols]`. -/
def RawRow.toInt64NDArrayRow (ncols : ℕ) (row : RawRow) : RawNDArray Int64 :=
  ⟨[ncols], RawRow.toInt64List ncols row⟩

/-- Lift a row to a rank-1 `RawNDArray Float` of shape `[ncols]`. -/
def RawRow.toFloat64NDArrayRow (ncols : ℕ) (row : RawRow) : RawNDArray Float :=
  ⟨[ncols], RawRow.toFloat64List ncols row⟩

namespace SeriesPrim

/-! ### pandas scalar float clipping -/

/-
  pandas normalizes scalar bounds with Python's `min` / `max`. In the
  numerically-equal case those functions retain the first argument, which is
  observable for signed zero. The `lo < hi` / `lo ≤ hi` split models that tie
  behavior without requiring a LinearOrder instance for `Float`.
-/
inductive ClipFloatChoice where
  | keep
  | replace (value : Float)

def clipFloatChoice (lo hi x : Float) : ClipFloatChoice :=
  let ordered : Float → ClipFloatChoice := fun value =>
    if lo < hi then
      if lo ≤ value then
        (if value ≤ hi then .keep else .replace hi)
      else
        .replace lo
    else if lo ≤ hi then
      if lo ≤ value then
        (if value ≤ hi then .keep else .replace lo)
      else
        .replace lo
    else
      if hi ≤ value then
        if value ≤ lo then .keep else .replace lo
        else .replace hi
  let clamp : Float → ClipFloatChoice := fun value =>
    if (floatOfBits (floatBits lo)).isFinite = true ∧
        (floatOfBits (floatBits hi)).isFinite = true then
      ordered value
    else if lo.isNaN then
      if hi.isNaN then .keep else if hi < value then .replace hi else .keep
    else if hi.isNaN then
      if value < lo then .replace lo else .keep
    else
      ordered value
  if x.isFinite = true then clamp x
  else if x.isNaN = true then .keep
  else clamp x

def clipFloatCell (lo hi x : Float) : Float :=
  match clipFloatChoice lo hi x with
  | .keep => x
  | .replace value => value

def clipFloatBitsCell (lo hi : Float) (b : UInt64) : UInt64 :=
  match clipFloatChoice lo hi (floatOfBits b) with
  | .keep => b
  | .replace value => floatBits value

/-- Half-open `[left, right)` lookup for an explicit integer edge list. The
    final edge is exclusive, matching `pd.cut(..., right=False)`. Malformed
    edge lists are outside the public rule guard and return no label. -/
def cutIntBinsLabelFrom (offset : Nat) : List Int64 → Int64 → Option UInt64
  | _ :: [], _ => none
  | left :: right :: rest, x =>
      if left ≤ x && x < right then
        some (UInt64.ofNat offset)
      else
        cutIntBinsLabelFrom (offset + 1) (right :: rest) x
  | [], _ => none

def cutIntBinsLabel (bins : List Int64) (x : Int64) : Option UInt64 :=
  cutIntBinsLabelFrom 0 bins x

def labelAtOrLast : List Float → Nat → Float
  | [], _ => 0.0
  | [x], _ => x
  | x :: _xs, 0 => x
  | _x :: xs, n + 1 => labelAtOrLast xs n

def labelFloatBits (labels : List Float) (i : UInt64) : UInt64 :=
  floatBits (labelAtOrLast labels i.toNat)

/-- Fast `Int64`-payload sum, defined mathematically as
    `(xs.map Int64.toInt).sum`. -/
def fastSumInt64 (xs : List Int64) : ℤ := (xs.map Int64.toInt).sum

/-- Total mathematical maximum for an `Int64` payload, with zero for an
    empty list and as a lower bound for nonempty lists. -/
def fastMaxInt64 (xs : List Int64) : ℤ := ListIntL1.max0 (xs.map Int64.toInt)

end SeriesPrim

namespace RawSeries

def takeValues (k : ℕ) : RawSeriesValues → RawSeriesValues
  | .int64 xs => .int64 (xs.take k)
  | .nullableInt64 xs => .nullableInt64 (xs.take k)
  | .uint64 xs => .uint64 (xs.take k)
  | .nullableUInt64 xs => .nullableUInt64 (xs.take k)
  | .bool xs => .bool (xs.take k)
  | .nullableBool xs => .nullableBool (xs.take k)
  | .string xs => .string (xs.take k)
  | .nullableString xs => .nullableString (xs.take k)
  | .float64 xs => .float64 (xs.take k)
  | .nullableFloat64 xs => .nullableFloat64 (xs.take k)

def crosstabObservedPairsFromValues (index columns : List RawValue) :
    List (RawValue × RawValue) :=
  (index.zip columns).filter (fun p =>
    match p.1, p.2 with
    | .missing, _ => false
    | _, .string _ => true
    | _, _ => false)

def crosstabObservedPairs (index columns : RawSeries) :
    List (RawValue × RawValue) :=
  crosstabObservedPairsFromValues index.toRawValues columns.toRawValues

end RawSeries

namespace RawValue

/-- Ordering used by pandas `crosstab` for one homogeneous categorical
    row axis. Verified callers provide one value kind, so constructor order
    only totalizes raw-model inputs outside that contract. -/
@[reducible] def crosstabLE (a b : RawValue) : Bool :=
  match a, b with
  | .int64 x, .int64 y => decide (x ≤ y)
  | .uint64 x, .uint64 y => decide (x ≤ y)
  | .bool x, .bool y => decide (x ≤ y)
  | .string x, .string y => decide (x ≤ y)
  | .float64 x, .float64 y => decide (floatOfBits x ≤ floatOfBits y)
  | .missing, .missing => true
  | .int64 _, _ => true
  | _, .int64 _ => false
  | .uint64 _, _ => true
  | _, .uint64 _ => false
  | .bool _, _ => true
  | _, .bool _ => false
  | .string _, _ => true
  | _, .string _ => false
  | .float64 _, _ => true
  | _, .float64 _ => false

end RawValue

namespace RawSeries

def crosstabObservedRowTargets (index columns : List RawValue) : List RawValue :=
  let pairs := crosstabObservedPairsFromValues index columns
  (pairs.map Prod.fst).dedup.mergeSort RawValue.crosstabLE

def crosstabObservedColumnTargets (index columns : List RawValue) : List String :=
  let pairs := crosstabObservedPairsFromValues index columns
  (pairs.filterMap (fun p =>
    match p.2 with
    | .string s => some s
    | _ => none)).dedup.mergeSort (fun a b => decide (a ≤ b))

/-! Reference workers for compound Series boundary semantics. Primitive
declarations delegate here so the boundary module only pairs a name and a
Python operation with its already-defined Lean model. -/

abbrev takeRowsModel (k : ℕ) (s : RawSeries) : RawSeries :=
  { values := takeValues k s.values
    index := s.index.take k
    name := s.name }

abbrev valueCountsObservedModel (s : RawSeries) : RawSeries :=
  let xs := s.toRawValues
  let distinct := firstOccurrences xs
  { values := .int64 (distinct.map (fun v => Int64.ofNat (xs.count v)))
    index := distinct.map RawValue.toRawIndex
    name := some "count" }

abbrev reindexByRawValuesModel
    (targets : List RawValue) (fill : Int64) (s : RawSeries) : RawSeries :=
  match s.values with
  | .int64 xs =>
      { values := .int64 (targets.map (fun t =>
          match s.effectiveIndex.idxOf? t.toRawIndex with
          | some i => xs[i]?.getD fill
          | none => fill))
        index := targets.map RawValue.toRawIndex
        name := s.name }
  | _ =>
      { values := .int64 (targets.map (fun _ => fill))
        index := targets.map RawValue.toRawIndex
        name := s.name }

abbrev reindexByRawIndexModel
    (target : RawIndex) (fill : Int64) (s : RawSeries) : RawSeries :=
  match s.values with
  | .int64 xs =>
      { values := .int64 (target.map (fun t =>
          match s.effectiveIndex.idxOf? t with
          | some i => xs[i]?.getD fill
          | none => fill))
        index := target
        name := s.name }
  | _ =>
      { values := .int64 (target.map (fun _ => fill))
        index := target
        name := s.name }

abbrev astypeInt64FromInt64Model (s : RawSeries) : RawSeries :=
  match s.values with
  | .int64 _ => s
  | _ => panic! "RawSeries.astypeInt64FromInt64 received a non-int64 series"

abbrev astypeInt64FromUInt64Model (s : RawSeries) : RawSeries :=
  match s.values with
  | .uint64 xs =>
      { s with values := .int64 (xs.map (fun u => Int64.ofNat u.toNat)) }
  | _ => panic! "RawSeries.astypeInt64FromUInt64 received a non-uint64 series"

abbrev astypeInt64FromBoolModel (s : RawSeries) : RawSeries :=
  match s.values with
  | .bool xs =>
      { s with values := .int64 (xs.map (fun b => if b then 1 else 0)) }
  | _ => panic! "RawSeries.astypeInt64FromBool received a non-bool series"

abbrev whereConstIntModel
    (cond : RawSeries) (other : Int64) (s : RawSeries) : RawSeries :=
  { s with values := (.int64
      (s.values.toInt64List.zipWith
        (fun x keep => if keep then x else other)
        cond.values.toBoolList)) }

abbrev cutIntNullableBinsModel
    (bins : List Int64) (s : RawSeries) : RawSeries :=
  { s with values := (.nullableUInt64
      (s.values.toInt64List.map (SeriesPrim.cutIntBinsLabel bins))) }

abbrev cutIntNullableFloatLabelsBinsModel
    (bins : List Int64) (labels : List Float) (s : RawSeries) : RawSeries :=
  { s with values := (.nullableFloat64
      (s.values.toInt64List.map (fun x =>
        (SeriesPrim.cutIntBinsLabel bins x).map
          (SeriesPrim.labelFloatBits labels)))) }

abbrev crosstabObservedStringColumnsCoreModel
    (index columns : List RawValue) : RawDataFrame :=
  let pairs := crosstabObservedPairsFromValues index columns
  let rowTargets := crosstabObservedRowTargets index columns
  let colTargets := crosstabObservedColumnTargets index columns
  { rows := rowTargets.map (fun rowTarget =>
      colTargets.map (fun colTarget =>
        RawValue.int64 (Int64.ofNat
          ((pairs.filter (fun p =>
            p.1 = rowTarget ∧ p.2 = RawValue.string colTarget)).length))))
    columns := colTargets
    index := rowTargets.map RawValue.toRawIndex }

end RawSeries

namespace RawDataFrame

def sortRowsByInt64Targets
    (i : ℕ) (targets : List ℤ) (df : RawDataFrame) : List RawRow :=
  bucketBy targets (fun row => (RawRow.colInt64 i row).toInt) df.rows

def sortIndexByInt64Targets
    (i : ℕ) (targets : List ℤ) (df : RawDataFrame) : RawIndex :=
  (bucketBy targets (fun pair : RawIndexValue × RawRow => (RawRow.colInt64 i pair.2).toInt)
    (df.effectiveIndex.zip df.rows)).map Prod.fst

end RawDataFrame

namespace RawDataFrame

/-! Pure typed column projections used by RawSeries constructors and proofs.
    Their pandas `iloc` boundaries are the `*Series` declarations in
    `Primitive.lean`; these list views are not extraction boundaries. -/
def colInt64 (i : ℕ) (df : RawDataFrame) : List Int64 :=
  df.rows.map (RawRow.colInt64 i)

def colNullableInt64 (i : ℕ) (df : RawDataFrame) : List (Option Int64) :=
  df.rows.map (RawRow.colNullableInt64 i)

def colUInt64 (i : ℕ) (df : RawDataFrame) : List UInt64 :=
  df.rows.map (RawRow.colUInt64 i)

def colNullableUInt64 (i : ℕ) (df : RawDataFrame) : List (Option UInt64) :=
  df.rows.map (RawRow.colNullableUInt64 i)

def colBool (i : ℕ) (df : RawDataFrame) : List Bool :=
  df.rows.map (RawRow.colBool i)

def colNullableBool (i : ℕ) (df : RawDataFrame) : List (Option Bool) :=
  df.rows.map (RawRow.colNullableBool i)

def colString (i : ℕ) (df : RawDataFrame) : List String :=
  df.rows.map (RawRow.colString i)

def colNullableString (i : ℕ) (df : RawDataFrame) : List (Option String) :=
  df.rows.map (RawRow.colNullableString i)

def colFloat64 (i : ℕ) (df : RawDataFrame) : List UInt64 :=
  df.rows.map (RawRow.colFloat64 i)

def colNullableFloat64 (i : ℕ) (df : RawDataFrame) : List (Option UInt64) :=
  df.rows.map (RawRow.colNullableFloat64 i)

/-- Square one int64 cell. The fallback is unreachable under `squareInt`'s
    proof-carrying all-int64 contract. -/
def squareIntCell : RawValue → RawValue
  | .int64 x => .int64 (x * x)
  | _ => .int64 0

/-- Square every cell in one int64 row. -/
def squareIntRow (row : RawRow) : RawRow :=
  row.map squareIntCell

/-- Mathematical int64-cell row sum wrapped into int64. The caller's execution
    envelope must ensure that the sum is in signed-64-bit range. -/
def sumInt64Row (row : RawRow) : Int64 :=
  Int64.ofInt (row.map RawValue.toInt).sum

/-- Column-`j` sum across a list of rows, treating non-int64 cells as 0.
    Performed in `ℤ` and wrapped back into `Int64`; callers must establish the
    signed-64-bit execution envelope. -/
def sumInt64ColAt (j : ℕ) (rows : List RawRow) : Int64 :=
  Int64.ofInt (rows.foldl
    (fun acc row =>
      acc + match row[j]? with
            | some (.int64 n) => n.toInt
            | _ => 0)
    (0 : ℤ))

/-! Reference workers for DataFrame boundaries whose mathematical behavior
needs row/index traversal. Keeping them here prevents pandas annotations from
obscuring the pure Lean model in `Primitive.lean`. -/

abbrev squareIntModel (df : RawDataFrame) : RawDataFrame :=
  { df with rows := df.rows.map squareIntRow }

abbrev sumRowsInt64Model (df : RawDataFrame) : RawSeries :=
  { values := .int64 (df.rows.map sumInt64Row)
    index := df.index
    name := none }

abbrev maskRowsBySeriesCoreModel
    (df : RawDataFrame) (mask : RawSeries) : RawDataFrame :=
  let bs := mask.toBoolList
  let rows := (df.rows.zip bs).filterMap (fun (r, b) => if b then some r else none)
  let labels := (df.effectiveIndex.zip bs).filterMap
    (fun (i, b) => if b then some i else none)
  { rows := rows
    columns := df.columns
    index := df.subsetIndex labels }

abbrev dropnaModel (df : RawDataFrame) : RawDataFrame :=
  let rows := df.rows.filter (fun row => !rowHasMissing row)
  let labels := (df.effectiveIndex.zip
    (df.rows.map (fun row => !rowHasMissing row))).filterMap
      (fun (i, keep) => if keep then some i else none)
  { rows := rows
    columns := df.columns
    index := df.subsetIndex labels }

abbrev setColumnByIndexCoreModel
    (i : ℕ) (df : RawDataFrame) (s : RawSeries) : RawDataFrame :=
  { rows := (df.rows.zip s.toRawValues).map (fun (r, v) => r.set i v)
    columns := df.columns
    index := if df.index = [] then [] else (df.index.zip s.toRawValues).map Prod.fst }

abbrev appendColumnByNameCoreModel
    (name : String) (df : RawDataFrame) (s : RawSeries) : RawDataFrame :=
  { rows := (df.rows.zip s.toRawValues).map (fun (r, v) => r ++ [v])
    columns := df.columns ++ [name]
    index := if df.index = [] then [] else (df.index.zip s.toRawValues).map Prod.fst }

abbrev sortValuesByInt64TargetsModel
    (targets : List ℤ) (col : String) (df : RawDataFrame) : RawDataFrame :=
  match df.columns.idxOf? col with
  | some i =>
      { rows := sortRowsByInt64Targets i targets df
        columns := df.columns
        index := sortIndexByInt64Targets i targets df }
  | none => df

abbrev groupbyHeadKModel
    (key k : ℕ) (df : RawDataFrame) : RawDataFrame :=
  { rows := RawRows.headKPerUser key k df.rows
    columns := df.columns
    index := RawRows.headKPerUserLabelsAux key k []
      (df.effectiveIndex.zip df.rows) }

abbrev headRowsModel (k : ℕ) (df : RawDataFrame) : RawDataFrame :=
  let rows := df.rows.take k
  let labels := df.effectiveIndex.take k
  { rows := rows
    columns := df.columns
    index := df.subsetIndex labels }

abbrev tailRowsModel (k : ℕ) (df : RawDataFrame) : RawDataFrame :=
  let rows := (df.rows.reverse.take k).reverse
  let labels := (df.effectiveIndex.reverse.take k).reverse
  { rows := rows
    columns := df.columns
    index := df.subsetIndex labels }

abbrev groupbyGetGroupModel
    (i : ℕ) (target : RawValue) (df : RawDataFrame) : RawDataFrame :=
  let rows := df.rows.filter (rowEqValueAt i target)
  let labels := (df.effectiveIndex.zip
    (df.rows.map (rowEqValueAt i target))).filterMap
      (fun (l, keep) => if keep then some l else none)
  { rows := rows
    columns := df.columns
    index := df.subsetIndex labels }

abbrev groupbySizeObservedModel
    (i : ℕ) (df : RawDataFrame) : RawSeries :=
  let keys := (df.rows.filterMap (fun r => r[i]?)).filter
    (fun v => v != RawValue.missing)
  let targets := firstOccurrences keys
  { values := .int64 (targets.map (fun v => Int64.ofNat (keys.count v)))
    index := targets.map RawValue.toRawIndex
    name := none }

abbrev groupbySizeByCols2TerminalModel
    (i j : ℕ) (df : RawDataFrame) : RawSeries :=
  let pairs := (df.rows.filterMap (rowPairAt? i j)).filter
    (fun p => p.1 != RawValue.missing ∧ p.2 != RawValue.missing)
  let observed := firstOccurrences pairs
  { values := .int64 (observed.map (fun p => Int64.ofNat (pairs.count p)))
    index := observed.map (fun p => RawIndexValue.tuple [p.1, p.2])
    name := none }

abbrev sumInt64SeriesModel (df : RawDataFrame) : RawSeries :=
  { values := .int64 (List.ofFn (fun j : Fin df.columns.length =>
      sumInt64ColAt j.val df.rows))
    index := df.columns.map RawIndexValue.string
    name := none }

abbrev groupbySumObservedModel
    (i : ℕ) (df : RawDataFrame) : RawDataFrame :=
  let keys := (df.rows.filterMap (fun r => r[i]?)).filter
    (fun v => v != RawValue.missing)
  let targets := firstOccurrences keys
  { rows := targets.map (fun t =>
      ((List.range df.columns.length).filter (· ≠ i)).map (fun j =>
        RawValue.int64 (sumInt64ColAt j (df.filterByValue i t).rows)))
    columns := df.columns.eraseIdx i
    index := targets.map RawValue.toRawIndex }

abbrev reindexRowsByRawValuesModel
    (targets : List RawValue) (fill : Int64) (df : RawDataFrame) : RawDataFrame :=
  { rows := targets.map (fun t =>
      match df.effectiveIndex.idxOf? t.toRawIndex with
      | some k => df.rows[k]?.getD (df.columns.map (fun _ => RawValue.int64 fill))
      | none => df.columns.map (fun _ => RawValue.int64 fill))
    columns := df.columns
    index := targets.map RawValue.toRawIndex }

abbrev reindexColumnsByStringsModel
    (targets : List String) (fill : Int64) (df : RawDataFrame) : RawDataFrame :=
  { rows := df.rows.map (fun row =>
      targets.map (fun target =>
        match df.columns.idxOf? target with
        | some j => row[j]?.getD (RawValue.int64 fill)
        | none => RawValue.int64 fill))
    columns := targets
    index := df.index }

abbrev selectColumnsModel
    (cols : List ℕ) (df : RawDataFrame) : RawDataFrame :=
  { rows := df.rows.map (fun row =>
      cols.map (fun j => match row[j]? with
        | some v => v
        | none => RawValue.int64 0))
    columns := cols.map (fun j => match df.columns[j]? with
      | some n => n
      | none => "")
    index := df.index }

end RawDataFrame

end PrivJail
