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
import PrivJail.Raw.Pandas.Proofs.PrimitiveFacts
import PrivJail.Extractor.Attributes

/-!
  Raw DataFrame derived layer: composed pandas-shaped pipelines that
  compose multiple primitives (`Primitive.lean`). Derived helpers do
  not introduce new trusted Python boundaries: `@[python_unfold]`
  marks helpers that should expand during extraction so generated
  code is expressed in terms of the underlying raw pandas/NumPy API
  primitives.

  This module hosts binning helpers and composed `RawSeries` /
  aggregate pipelines whose implementation is more than a single
  raw API call.
-/

namespace PrivJail

namespace SeriesPrim

/-- Build equal-width integer edges for the public `(lo, width, nbins)`
    interface. Extraction unfolds this derived list construction before the
    explicit-edge pandas `cut` primitive is invoked. -/
@[python_unfold]
def equalWidthIntBins (lo width : Int64) (nbins : Int) : List Int64 :=
  (List.range (nbins.toNat + 1)).map (fun i => lo + width * Int64.ofNat i)

/-- Equal-width lookup is a derived specialization of the explicit-edge
    reference model, not a second raw primitive. -/
@[python_unfold]
def cutIntNullableLabel (lo width : Int64) (nbins : Int) (x : Int64) :
    Option UInt64 :=
  cutIntBinsLabel (equalWidthIntBins lo width nbins) x

def gtConstFloat (a : Float) (xs : List UInt64) : List Bool :=
  xs.map (fun b => decide (floatOfBits b > a))
def ltConstFloat (a : Float) (xs : List UInt64) : List Bool :=
  xs.map (fun b => decide (floatOfBits b < a))
def geConstFloat (a : Float) (xs : List UInt64) : List Bool :=
  xs.map (fun b => decide (floatOfBits b ≥ a))
def leConstFloat (a : Float) (xs : List UInt64) : List Bool :=
  xs.map (fun b => decide (floatOfBits b ≤ a))

def clipFloat (lo hi : Float) (xs : List UInt64) : List UInt64 :=
  xs.map (SeriesPrim.clipFloatBitsCell lo hi)

def gtConstInt (k : Int64) (xs : List Int64) : List Bool :=
  xs.map (fun x => decide (x > k))
def ltConstInt (k : Int64) (xs : List Int64) : List Bool :=
  xs.map (fun x => decide (x < k))
def geConstInt (k : Int64) (xs : List Int64) : List Bool :=
  xs.map (fun x => decide (x ≥ k))
def leConstInt (k : Int64) (xs : List Int64) : List Bool :=
  xs.map (fun x => decide (x ≤ k))
def eqConstInt (k : Int64) (xs : List Int64) : List Bool :=
  xs.map (fun x => decide (x = k))
def neConstInt (k : Int64) (xs : List Int64) : List Bool :=
  xs.map (fun x => decide (x ≠ k))

def gtConstUInt64 (k : UInt64) (xs : List UInt64) : List Bool :=
  xs.map (fun x => decide (x > k))
def ltConstUInt64 (k : UInt64) (xs : List UInt64) : List Bool :=
  xs.map (fun x => decide (x < k))
def geConstUInt64 (k : UInt64) (xs : List UInt64) : List Bool :=
  xs.map (fun x => decide (x ≥ k))
def leConstUInt64 (k : UInt64) (xs : List UInt64) : List Bool :=
  xs.map (fun x => decide (x ≤ k))
def eqConstUInt64 (k : UInt64) (xs : List UInt64) : List Bool :=
  xs.map (fun x => decide (x = k))
def neConstUInt64 (k : UInt64) (xs : List UInt64) : List Bool :=
  xs.map (fun x => decide (x ≠ k))

def eqConstBool (k : Bool) (xs : List Bool) : List Bool := xs.map (fun x => decide (x = k))
def neConstBool (k : Bool) (xs : List Bool) : List Bool := xs.map (fun x => decide (x ≠ k))

def eqConstString (k : String) (xs : List String) : List Bool :=
  xs.map (fun x => decide (x = k))
def neConstString (k : String) (xs : List String) : List Bool :=
  xs.map (fun x => decide (x ≠ k))

def andConstBool (k : Bool) (xs : List Bool) : List Bool := xs.map (fun x => x && k)
def orConstBool  (k : Bool) (xs : List Bool) : List Bool := xs.map (fun x => x || k)
def notBool (xs : List Bool) : List Bool := xs.map (fun x => !x)

def addConstInt (k : Int64) (xs : List Int64) : List Int64 := xs.map (fun x => x + k)
def subConstInt (k : Int64) (xs : List Int64) : List Int64 := xs.map (fun x => x - k)
def mulConstInt (k : Int64) (xs : List Int64) : List Int64 := xs.map (fun x => x * k)
def absInt (xs : List Int64) : List Int64 :=
  xs.map (fun x => if x < 0 then -x else x)
def negInt (xs : List Int64) : List Int64 := xs.map (fun x => -x)
def natToInt (xs : List UInt64) : List Int64 :=
  xs.map (fun x => Int64.ofNat x.toNat)
def boolToInt (xs : List Bool) : List Int64 :=
  xs.map (fun b => if b then (1 : Int64) else (0 : Int64))
def clipInt (lo hi : ℤ) (xs : List ℤ) : List ℤ :=
  xs.map (fun n => max lo (min hi n))
@[python_unfold]
def clipInt64 (lo hi : Int64) (xs : List Int64) : List Int64 :=
  xs.map (fun n => if n < lo then lo else if hi < n then hi else n)

def addIntSeries (xs ys : List Int64) : List Int64 := xs.zipWith (· + ·) ys
def subIntSeries (xs ys : List Int64) : List Int64 := xs.zipWith (· - ·) ys
def mulIntSeries (xs ys : List Int64) : List Int64 := xs.zipWith (· * ·) ys
def ltIntSeries (xs ys : List Int64) : List Bool :=
  xs.zipWith (fun a b => decide (a < b)) ys
def leIntSeries (xs ys : List Int64) : List Bool :=
  xs.zipWith (fun a b => decide (a ≤ b)) ys
def gtIntSeries (xs ys : List Int64) : List Bool :=
  xs.zipWith (fun a b => decide (a > b)) ys
def geIntSeries (xs ys : List Int64) : List Bool :=
  xs.zipWith (fun a b => decide (a ≥ b)) ys
def eqIntSeries (xs ys : List Int64) : List Bool :=
  xs.zipWith (fun a b => decide (a = b)) ys
def neIntSeries (xs ys : List Int64) : List Bool :=
  xs.zipWith (fun a b => decide (a ≠ b)) ys
def andBoolSeries (xs ys : List Bool) : List Bool := xs.zipWith (· && ·) ys
def orBoolSeries (xs ys : List Bool) : List Bool := xs.zipWith (· || ·) ys

end SeriesPrim

/-! ### `RawSeries` derived wrappers (composed pandas pipelines) -/

namespace RawSeries

/-! ### Series axis selection

Raw callbacks return an already-materialized pandas Series. These derived
compositions adjust only its row axis through atomic pandas metadata APIs, so
the callback's physical dtype (including extension/categorical storage) is
never reconstructed through `RawSeries.mk`. Physical pandas axis names are
left unchanged because the raw boundary must preserve pandas semantics even
though the Lean model does not inspect those names. -/

@[reducible, python_helper]
def normalizeMapped (source result : RawSeries) : RawSeries :=
  if result.values.length = source.values.length then
    result.setAxisFrom source
  else
    result.resetIndex

@[reducible, python_helper]
def normalizeZipped (left right result : RawSeries) : RawSeries :=
  let n := min left.values.length right.values.length
  if result.values.length = n then
    result.setAxisFrom (left.takeRows n)
  else
    result.resetIndex

/-! ### Lean-only categorical label maps

These helpers operate on already-materialized category ids. User-facing
`cut(..., labels=[...])` extracts through the dedicated pandas cut boundary,
so neither helper introduces a Python primitive of its own. -/

/-- Map public UInt64 category ids to public float64 labels. -/
def mapUInt64ToFloatLabels (labels : List Float) (s : RawSeries) : RawSeries :=
  { s with values := .float64 (s.values.toUInt64List.map (SeriesPrim.labelFloatBits labels)) }

/-- Preserve missing category ids while mapping present ids to float labels. -/
def mapNullableUInt64ToFloatLabels (labels : List Float) (s : RawSeries) : RawSeries :=
  { s with values :=
      (RawSeriesValues.nullableFloat64
        (s.values.toNullableUInt64List.map
          (fun x => x.map (SeriesPrim.labelFloatBits labels)))) }

/-! `RawSeries` has no categorical-domain field. Forget the pandas
    categorical dtype before counting so the raw observed-value model cannot
    accidentally inherit unrepresented unobserved categories. -/

@[python_unfold]
def valueCounts (s : RawSeries) : RawSeries :=
  s.forgetCategories.valueCountsObserved

/-! ### Positional Series compositions

The primitive array operators in `Primitive.lean` are intentionally
payload-level operations. These derived wrappers make the pandas runtime
match Lean `List.zipWith`: both operands are truncated to the shorter length,
then the result is rebuilt with the left operand's surviving labels/name. -/

@[python_unfold]
def addIntSeries (s1 s2 : RawSeries) : RawSeries :=
  let n := min s1.values.length s2.values.length
  let l := s1.takeRows n
  let r := s2.takeRows n
  l.withInt64Values (RawSeries.addIntSeriesArray (materializeInt64 l) (materializeInt64 r))

@[python_unfold]
def subIntSeries (s1 s2 : RawSeries) : RawSeries :=
  let n := min s1.values.length s2.values.length
  let l := s1.takeRows n
  let r := s2.takeRows n
  l.withInt64Values (RawSeries.subIntSeriesArray (materializeInt64 l) (materializeInt64 r))

@[python_unfold]
def mulIntSeries (s1 s2 : RawSeries) : RawSeries :=
  let n := min s1.values.length s2.values.length
  let l := s1.takeRows n
  let r := s2.takeRows n
  l.withInt64Values (RawSeries.mulIntSeriesArray (materializeInt64 l) (materializeInt64 r))

@[python_unfold]
def floorDivIntSeries (s1 s2 : RawSeries)
    (hden : ∀ d ∈ s2.values.toInt64List, d ≠ 0) : RawSeries :=
  let n := min s1.values.length s2.values.length
  let l := s1.takeRows n
  let r := s2.takeRows n
  have htake : r.values.toInt64List = s2.values.toInt64List.take n := by
    cases s2 with
    | mk values index name =>
      cases values <;>
      simp [r, takeRows, takeValues, RawSeriesValues.toInt64List]
  have hden' : ∀ d ∈ (materializeInt64 r).values.toInt64List, d ≠ 0 := by
    intro d hd
    apply hden
    have hd' : d ∈ r.values.toInt64List := by
      simpa [materializeInt64] using hd
    rw [htake] at hd'
    exact List.mem_of_mem_take hd'
  l.withInt64Values (RawSeries.floorDivIntSeriesArray (materializeInt64 l)
    (materializeInt64 r) hden')

@[python_unfold]
def ltIntSeries (s1 s2 : RawSeries) : RawSeries :=
  let n := min s1.values.length s2.values.length
  let l := s1.takeRows n
  let r := s2.takeRows n
  l.withBoolValues (RawSeries.ltIntSeriesArray (materializeInt64 l) (materializeInt64 r))

@[python_unfold]
def leIntSeries (s1 s2 : RawSeries) : RawSeries :=
  let n := min s1.values.length s2.values.length
  let l := s1.takeRows n
  let r := s2.takeRows n
  l.withBoolValues (RawSeries.leIntSeriesArray (materializeInt64 l) (materializeInt64 r))

@[python_unfold]
def gtIntSeries (s1 s2 : RawSeries) : RawSeries :=
  let n := min s1.values.length s2.values.length
  let l := s1.takeRows n
  let r := s2.takeRows n
  l.withBoolValues (RawSeries.gtIntSeriesArray (materializeInt64 l) (materializeInt64 r))

@[python_unfold]
def geIntSeries (s1 s2 : RawSeries) : RawSeries :=
  let n := min s1.values.length s2.values.length
  let l := s1.takeRows n
  let r := s2.takeRows n
  l.withBoolValues (RawSeries.geIntSeriesArray (materializeInt64 l) (materializeInt64 r))

@[python_unfold]
def eqIntSeries (s1 s2 : RawSeries) : RawSeries :=
  let n := min s1.values.length s2.values.length
  let l := s1.takeRows n
  let r := s2.takeRows n
  l.withBoolValues (RawSeries.eqIntSeriesArray (materializeInt64 l) (materializeInt64 r))

@[python_unfold]
def neIntSeries (s1 s2 : RawSeries) : RawSeries :=
  let n := min s1.values.length s2.values.length
  let l := s1.takeRows n
  let r := s2.takeRows n
  l.withBoolValues (RawSeries.neIntSeriesArray (materializeInt64 l) (materializeInt64 r))

@[python_unfold]
def andBoolSeries (s1 s2 : RawSeries) : RawSeries :=
  let n := min s1.values.length s2.values.length
  let l := s1.takeRows n
  let r := s2.takeRows n
  l.withBoolValues (RawSeries.andBoolSeriesArray (materializeBool l) (materializeBool r))

@[python_unfold]
def orBoolSeries (s1 s2 : RawSeries) : RawSeries :=
  let n := min s1.values.length s2.values.length
  let l := s1.takeRows n
  let r := s2.takeRows n
  l.withBoolValues (RawSeries.orBoolSeriesArray (materializeBool l) (materializeBool r))


/-- Quantize a float64-valued Series using a composed pandas/numpy
    pipeline. Extraction emits a named helper composed from the primitive
    raw steps: clip, multiply, astype-int64, then integer clip. -/
@[python_helper]
def quantizeFloat (lo hi scale : Float) (qlo qhi : Int64) (s : RawSeries) : RawSeries :=
  let xs := SeriesPrim.toFloatView s.values.toFloat64List
  let clipped := SeriesPrim.clipFloatView lo hi xs
  let scaled := SeriesPrim.mulConstFloatView scale clipped
  let ints := SeriesPrim.floatViewToInt64 scaled
  s.withInt64Values (SeriesPrim.clipInt64 qlo qhi ints)

/-! The public cut APIs retain their `(lo, width, nbins)` surface, but edge
    construction is an explicit Lean composition. The raw pandas calls
    receive the same edge list that the reference model uses. -/

@[python_unfold]
def cutIntNullable (lo width : Int64) (nbins : Int) (s : RawSeries) : RawSeries :=
    s.cutIntNullableBins (SeriesPrim.equalWidthIntBins lo width nbins)

@[python_unfold]
def cutIntNullableFloatLabels
    (lo width : Int64) (nbins : Int) (labels : List Float) (s : RawSeries) : RawSeries :=
  s.cutIntNullableFloatLabelsBins
    (SeriesPrim.equalWidthIntBins lo width nbins) labels

end RawSeries

/-! ### Positional mask composition

`maskRows` is the Lean zip/filter model used by proofs. It is deliberately
not a Python boundary: pandas list masks require exact length, while this
model truncates to the shorter operand. The extracted terminal boundary is
`maskRowsBySeriesCore` in `Primitive.lean`; this wrapper establishes equal
length and materializes bool storage. -/

namespace RawDataFrame

def maskRows (df : RawDataFrame) (bs : List Bool) : RawDataFrame :=
  let rows := (df.rows.zip bs).filterMap (fun (r, b) => if b then some r else none)
  let labels := (df.effectiveIndex.zip bs).filterMap
    (fun (i, b) => if b then some i else none)
  { rows := rows,
    columns := df.columns,
    index := df.subsetIndex labels }

@[python_unfold]
def maskRowsBySeries (df : RawDataFrame) (mask : RawSeries) : RawDataFrame :=
  let n := min df.nrows mask.values.length
  let df' := df.headRows n
  let mask' := (mask.takeRows n).materializeBool
  df'.maskRowsBySeriesCore mask' (by
    change (df.rows.take n).length = (RawSeries.takeValues n mask.values).length
    rw [RawSeries.takeValues_length]
    simp [n, nrows])

end RawDataFrame

/-! ### Total positional DataFrame assignment

The atomic assignment boundaries below require equal-length operands at the
pandas call site. These derived wrappers first truncate both axes to the
Lean `List.zip` length, so the extracted operations are total on admitted raw
inputs while retaining the atomic `isetitem` / `insert` primitive. -/

namespace RawDataFrame

@[python_unfold]
def setColumnByIndex (i : ℕ) (df : RawDataFrame) (s : RawSeries) : RawDataFrame :=
  let n := min df.nrows s.values.length
  (df.headRows n).setColumnByIndexCore i (s.takeRows n)

@[python_unfold]
def appendColumnByName (name : String) (df : RawDataFrame) (s : RawSeries) :
    RawDataFrame :=
  let n := min df.nrows s.values.length
  (df.headRows n).appendColumnByNameCore name (s.takeRows n)

end RawDataFrame

/-! ### `RawDataFrame` derived wrappers (composed pandas pipelines)

These `@[python_unfold]` defs compose multiple `Primitive.lean`
operations into per-API pandas pipelines. They carry no
`@[python_prim*]` — the extraction simply unfolds them so the user
sees the underlying composed primitives. -/

namespace RawDataFrame

/-- Keep the first `k` rows of each user, identified by column `key`,
    with a fresh `RangeIndex`. Extraction unfolds the per-API pandas
    chain `df.groupby(df.iloc[:, key]).head(k).reset_index(drop=True)`;
    the only trusted unit is `groupbyHeadK`. -/
@[python_unfold]
def headByUser (key k : ℕ) (df : RawDataFrame) : RawDataFrame :=
  (df.groupbyHeadK key k).resetIndex

@[python_unfold]
def groupbyGetGroupByCol (i : ℕ) (target : RawValue) (df : RawDataFrame) :
    RawDataFrame :=
  (df.groupbyGetGroup i target).resetIndex

/-- List-view pandas consumer: `[df.groupby(df.columns[i]).get_group(v) for v in targets]`.
    One filtered DataFrame per target. -/
@[reducible] def groupbyGroupsByCol (i : ℕ) (targets : List RawValue) (df : RawDataFrame) :
    List RawDataFrame :=
  targets.map (fun t => df.groupbyGetGroupByCol i t)

/-- Composition `groupby(key).size().reindex(targets, 0).rename("size")`: the
    categorical-target group-size pipeline.
    Extraction unfolds the per-API chain; the only trusted unit is
    `groupbySizeObserved`. The compact targets-indexed form used by the
    sensitivity proofs is `groupbySizeByCol_eq` (in `Rules/Aggregate`). -/
@[python_unfold]
def groupbySizeByCol (i : ℕ) (targets : List RawValue) (df : RawDataFrame) :
    RawSeries :=
  let observed := df.groupbySizeObserved i
  let hunique : RawSeries.IndexUnique observed := by
    right
    exact RawValue.nodup_toRawIndex_map (firstOccurrences_nodup _)
  (observed.reindexByRawValues targets 0 hunique).rename "size"

/-! Two-key group-size pipeline. The raw terminal only performs the observed
    groupby size. The target product is an explicit pandas MultiIndex bridge;
    raw-index reindex and rename boundaries complete the public categorical
    grid. -/
@[python_unfold]
def groupbySizeByCols2 (i j : ℕ) (targets₁ targets₂ : List RawValue)
    (df : RawDataFrame) : RawSeries :=
  let observed := df.groupbySizeByCols2Terminal i j
  let hunique : RawSeries.IndexUnique observed := by
    right
    apply List.Nodup.map
    · intro a b h
      cases a with
      | mk a₁ a₂ =>
        cases b with
        | mk b₁ b₂ =>
          cases h
          rfl
    · exact firstOccurrences_nodup _
  let name₁ := df.columns[i]?.getD ""
  let name₂ := df.columns[j]?.getD ""
  let targetIndex := RawIndex.multiIndexFromProduct targets₁ targets₂ name₁ name₂
  (observed.reindexByRawIndex targetIndex 0 hunique).rename "size"

/-- Composition `drop(key).groupby(key).sum().reindex(targets, 0)`: the
    categorical-target group-sum pipeline.
    Extraction unfolds the per-API chain; the only trusted unit is
    `groupbySumObserved`. The compact targets-indexed form used by the
    sensitivity proofs is `groupbySumByCol_eq` (in `Rules/Aggregate`). -/
@[python_unfold]
def groupbySumByCol (i : ℕ) (targets : List RawValue) (df : RawDataFrame) :
    RawDataFrame :=
  let observed := df.groupbySumObserved i
  let hunique : RawDataFrame.IndexUnique observed := by
    right
    exact RawValue.nodup_toRawIndex_map (firstOccurrences_nodup _)
  (observed.reindexRowsByRawValues targets 0 hunique).astypeInt64

/-- Vectorized fixed-point Gini score over a nonnegative int64 contingency
    table. Extraction unfolds to DataFrame/Series arithmetic primitives;
    callers are responsible for the fixed-width execution envelope. -/
@[python_unfold]
def giniScoreInt64 (scale : Int64) (df : RawDataFrame)
    (hcolumns : df.columns ≠ [])
    (hcells : ∀ row, row ∈ df.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n) : ℤ :=
  let rowTotals := df.sumRowsInt64 hcolumns hcells
  let rowSquares := (df.squareInt hcells).sumRowsInt64
    (RawDataFrame.squareInt_columns_nonempty df hcells hcolumns)
    (RawDataFrame.squareInt_rows_int64 df hcells)
  let nonempty := rowTotals.neConstInt 0
  let denominators := RawSeries.whereConstInt nonempty 1 rowTotals
  let scaledSquares := rowSquares.mulConstInt scale
  let quotients := scaledSquares.floorDivIntSeries denominators
    (RawSeries.whereNeZeroDenominators_nonzero rowTotals)
  let scaledTotals := rowTotals.mulConstInt scale
  let contributions := quotients.subIntSeries scaledTotals
  (RawSeries.whereConstInt nonempty 0 contributions).sumInt64

end RawDataFrame

namespace RawSeries

@[python_unfold]
def crosstabObservedStringColumns (index columns : RawSeries) : RawDataFrame :=
  let n := min index.values.length columns.values.length
  let left := index.takeRows n
  let right := columns.takeRows n
  let leftValues := left.toPositionalValues
  let rightValues := right.toPositionalValues
  RawSeries.crosstabObservedStringColumnsCore leftValues rightValues (by
    simp only [leftValues, rightValues, RawSeries.toPositionalValues,
      RawSeries.toRawValues_length]
    change (RawSeries.takeRows n index).values.length =
      (RawSeries.takeRows n columns).values.length
    simp [RawSeries.takeRows, RawSeries.takeValues_length, n])

/-- Composition `pd.crosstab(index, columns).reindex(rowTargets)
    .reindex(colTargets, axis="columns").astype("int64")`, followed by
    row- and column-axis name normalization.

    Extraction unfolds the per-API chain. The only crosstab-specific
    trusted unit is the observed `pd.crosstab` primitive; target
    materialisation is expressed through the same reindex/cast raw APIs
    used by other pandas aggregate pipelines. -/
@[python_helper]
def crosstabStringColumns
    (rowTargets : List RawValue) (colTargets : List String)
    (index columns : RawSeries) : RawDataFrame :=
  let n := min index.values.length columns.values.length
  let observed := index.crosstabObservedStringColumns columns
  let hcols : RawDataFrame.ColumnsUnique observed := by
    change List.Nodup (RawSeries.crosstabObservedColumnTargets
      (index.takeRows n).toRawValues (columns.takeRows n).toRawValues)
    unfold RawSeries.crosstabObservedColumnTargets
    exact List.Nodup.mergeSort (List.nodup_dedup _)
  let cols := observed.reindexColumnsByStrings colTargets 0 hcols
  let hrows : RawDataFrame.IndexUnique cols := by
    right
    change List.Nodup (List.map RawValue.toRawIndex
      (RawSeries.crosstabObservedRowTargets
        (index.takeRows n).toRawValues (columns.takeRows n).toRawValues))
    apply RawValue.nodup_toRawIndex_map
    unfold RawSeries.crosstabObservedRowTargets
    exact List.Nodup.mergeSort (List.nodup_dedup _)
  let rows := cols.reindexRowsByRawValues rowTargets 0 hrows
  rows.astypeInt64

end RawSeries

/-- Safe value-counts pipeline: count occurrences of each public
    categorical target in `s.toRawValues`. Output is an `Int64` count
    vector indexed by `targets`. Extraction unfolds the composition so
    the generated Python is the per-API pandas chain
    `s.value_counts(sort=False, dropna=False).reindex(targets, fill_value=0).astype('int64')`. -/
@[python_unfold]
def RawSeries.valueCountsByTargets (targets : List RawValue) (s : RawSeries) :
    RawSeries :=
  let observed := s.valueCounts
  let hunique : RawSeries.IndexUnique observed := by
    right
    exact RawValue.nodup_toRawIndex_map (firstOccurrences_nodup _)
  (observed.reindexByRawValues targets 0 hunique).astypeInt64FromInt64
end PrivJail
