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
import PrivJail.Raw.Pandas
import PrivJail.Rules.DataFrame.Impls.Dropna
import PrivJail.Extractor.Attributes

namespace PrivJail

@[reducible, python_helper]
def headByUserOutputMaxFreq (n : Nat) : Option Nat → Nat
  | none => n
  | some m => min n m

@[reducible, python_unfold] def headByUserDataFrameImpl :
    RuleImpl [.privDataFrame, .pub ℕ, .pub ℤ] .privDataFrame :=
  fun env c =>
    let df := env.lookup .here
    let key := env.lookup (.there .here)
    -- `k` is the Python-facing head limit, so it arrives as signed
    -- `.pub ℤ`. Guard `0 ≤ k` then call the existing `headByUser`
    -- body with `k.toNat`. The `key` slot stays `.pub ℕ` because the
    -- composed `headByUserByNameDataFrameRule` resolves it internally via
    -- `columnIndexByNameDataFrameRule`; it never crosses the Python boundary.
    let k_int : ℤ := env.lookup (.there (.there .here))
    if 0 ≤ k_int then
      let k : ℕ := k_int.toNat
      match df.unit with
      | .row => (.error .domainMismatch, c)
      | .user key' maxFreq =>
          if key' = key then
            (.ok { value := df.value.headByUser key k,
                   domain := df.domain,
                   unit := .user key (some (headByUserOutputMaxFreq k maxFreq)),
                   maxRecords := df.maxRecords,
                   align := c,
                   bound := df.bound }, c + 1)
          else
            (.error .domainMismatch, c)
    else
      (.error .valueError, c)

@[reducible] def userToRowDataFrameImpl : RuleImpl [.privDataFrame] .privDataFrame :=
  fun env c =>
    let df := env.lookup .here
    -- The Python extractor's matcher renderer expects one alternative
    -- per constructor of its scrutinee, so the nested `.user _ (some k)`
    -- pattern is split into an outer match on `df.unit` and an inner
    -- match on the user-level `maxFreq : Option ℕ`. Semantics are
    -- unchanged.
    match df.unit with
    | .row => (.error .domainMismatch, c)
    | .user _ mf =>
        match mf with
        | none => (.error .domainUnbounded, c)
        | some k =>
            (.ok { value := df.value,
                   domain := df.domain,
                   unit := .row,
                   maxRecords := df.maxRecords,
                   align := df.align,
                   bound := k * df.bound }, c)

@[reducible] def isRowDataFrameImpl : RuleImpl [.privDataFrame] (.pub Bool) :=
  fun env c =>
    let df := env.lookup .here
    let b : Bool := match df.unit with
      | .row => true
      | .user _ _ => false
    (.ok b, c)

@[reducible] def shapeUserDataFrameImpl :
    RuleImpl [.privDataFrame] (.pair .privNat (.pub Int)) :=
  fun env c =>
    let df := env.lookup .here
    match df.unit with
    | .row => (.error .domainMismatch, c)
    | .user _ mf =>
        match mf with
        | none => (.error .domainUnbounded, c)
        | some k =>
            (.ok (⟨df.value.nrows, k * df.bound⟩,
              Int.ofNat df.domain.length), c)

@[reducible] def maskUserDataFrameImpl :
    RuleImpl [.privDataFrame, .privSeries] (.privDataFrame) :=
  fun env c =>
    let df := env.lookup .here
      let mask := env.lookup (.there .here)
      match df.unit with
      | .row => (.error .domainMismatch, c)
      | .user _key _mf =>
          match mask.domain with
          | .int64 _ => (.error .domainMismatch, c)
          | .nullableInt64 _ => (.error .domainMismatch, c)
          | .uint64 _ => (.error .domainMismatch, c)
          | .nullableUInt64 _ => (.error .domainMismatch, c)
          | .bool _ =>
              if df.align = mask.align then
                (.ok { value := df.value.maskRowsBySeries mask.value,
                       domain := df.domain,
                       unit := df.unit,
                       maxRecords := df.maxRecords,
                       align := c,
                       bound := df.bound }, c + 1)
              else (.error .alignmentMismatch, c)
          | .nullableBool _ => (.error .domainMismatch, c)
          | .string _ => (.error .domainMismatch, c)
          | .nullableString _ => (.error .domainMismatch, c)
          | .float64 _ => (.error .domainMismatch, c)
          | .nullableFloat64 _ => (.error .domainMismatch, c)

@[reducible] def dropnaUserDataFrameImpl :
    RuleImpl [.privDataFrame] .privDataFrame :=
  fun env c =>
    let df := env.lookup .here
    match df.unit with
    | .row => (.error .domainMismatch, c)
    | .user _ _ =>
        (.ok { value := df.value.dropna,
               domain := df.domain.dropnaDomain,
               unit := df.unit,
               maxRecords := df.maxRecords,
               align := c,
               bound := df.bound }, c + 1)

@[reducible, python_helper] def userColSeriesUnit (key : ℕ) (maxFreq : Option ℕ) (i : ℕ) :
    SeriesPrivacyUnit :=
  if i = key then .user maxFreq else .row

@[reducible, python_helper] def userColSeriesBound (key : ℕ) (maxFreq : Option ℕ)
    (dfBound i : ℕ) : Option ℕ :=
  if i = key then some dfBound else
    match maxFreq with
    | none => none
    | some m => some (m * dfBound)

/-- Raw-value translator corresponding to the typed DataFrame column
    accessor selected by a domain entry. Accessors are total by defaulting;
    `checkDataFrame_userColTranslator_keyValueValid` below identifies them
    with the actual key cell only on DomainValid endpoint rows. -/

def userColTranslator (i : ℕ) (d : ValueDomain) : RawRow → RawValue :=
  match d with
  | .int64 _ => fun row => RawValue.int64 (RawRow.colInt64 i row)
  | .nullableInt64 _ => fun row =>
      RawSeriesValues.nullableCell RawValue.int64 (RawRow.colNullableInt64 i row)
  | .uint64 _ => fun row => RawValue.uint64 (RawRow.colUInt64 i row)
  | .nullableUInt64 _ => fun row =>
      RawSeriesValues.nullableCell RawValue.uint64 (RawRow.colNullableUInt64 i row)
  | .bool _ => fun row => RawValue.bool (RawRow.colBool i row)
  | .nullableBool _ => fun row =>
      RawSeriesValues.nullableCell RawValue.bool (RawRow.colNullableBool i row)
  | .string _ => fun row => RawValue.string (RawRow.colString i row)
  | .nullableString _ => fun row =>
      RawSeriesValues.nullableCell RawValue.string (RawRow.colNullableString i row)
  | .float64 _ => fun row => RawValue.float64 (RawRow.colFloat64 i row)
  | .nullableFloat64 _ => fun row =>
      RawSeriesValues.nullableCell RawValue.float64 (RawRow.colNullableFloat64 i row)

@[reducible] def columnByIndexUserDataFrameImpl : RuleImpl [.privDataFrame, .pub ℕ] (.privSeries) :=
  fun env c =>
    let v := env.lookup .here
    let i : ℕ := env.lookup (.there .here)
    match v.unit with
    | .user key maxFreq =>
        let outUnit := userColSeriesUnit key maxFreq i
        let outBound := userColSeriesBound key maxFreq v.bound i
        ((match v.domain[i]? with
          | none =>
              Result.error (.indexError (some s!"column {i} out of bounds (width {v.domain.length})"))
          | some d =>
              match d with
              | .int64 s =>
                  Result.ok { value := v.value.colInt64Series i,
                              domain := .int64 s,
                              align := v.align,
                              bound := outBound,
                              unit := outUnit,
                              maxRecords := v.maxRecords }
              | .nullableInt64 _ => Result.error .domainMismatch
              | .uint64 s =>
                  Result.ok { value := v.value.colUInt64Series i,
                              domain := .uint64 s,
                              align := v.align,
                              bound := outBound,
                              unit := outUnit,
                              maxRecords := v.maxRecords }
              | .nullableUInt64 _ => Result.error .domainMismatch
              | .bool s =>
                  Result.ok { value := v.value.colBoolSeries i,
                              domain := .bool s,
                              align := v.align,
                              bound := outBound,
                              unit := outUnit,
                              maxRecords := v.maxRecords }
              | .nullableBool _ => Result.error .domainMismatch
              | .string s =>
                  Result.ok { value := v.value.colStringSeries i,
                              domain := .string s,
                              align := v.align,
                              bound := outBound,
                              unit := outUnit,
                              maxRecords := v.maxRecords }
              | .nullableString _ => Result.error .domainMismatch
              | .float64 s =>
                  Result.ok { value := v.value.colFloat64Series i,
                              domain := .float64 s,
                              align := v.align,
                              bound := outBound,
                              unit := outUnit,
                              maxRecords := v.maxRecords }
              | .nullableFloat64 _ => Result.error .domainMismatch), c)
    | .row =>
        (Result.error (.domainMismatch
          (some "columnByIndexUserDataFrameRule requires user-level DataFrame; use columnByIndexDataFrameRule for row-level")), c)

end PrivJail
