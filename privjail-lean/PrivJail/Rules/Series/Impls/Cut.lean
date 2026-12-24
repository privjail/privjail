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

import PrivJail.Rules.Series.Impls

namespace PrivJail

@[python_unfold]
def uint64SizeNat : ℕ := 2 ^ 64

/-- UInt64 categorical domain `[0, n)`. The explicit upper proof keeps
    `UInt64.ofNat` injective on the category list, so the domain satisfies
    the `CategoryDomain` no-duplicates invariant. -/
@[python_unfold]
def uint64RangeCategoryDomain (n : ℕ) (hn : n ≤ UInt64.size) : CategoryDomain UInt64 := by
  refine ⟨(List.range n).map UInt64.ofNat, ?_⟩
  refine List.Nodup.map_on ?_ (List.nodup_range)
  intro a ha b hb hab
  have ha_lt_n : a < n := List.mem_range.mp ha
  have hb_lt_n : b < n := List.mem_range.mp hb
  have ha_lt : a < UInt64.size := Nat.lt_of_lt_of_le ha_lt_n hn
  have hb_lt : b < UInt64.size := Nat.lt_of_lt_of_le hb_lt_n hn
  have hto := congrArg UInt64.toNat hab
  have hsize : UInt64.size = 2 ^ 64 := rfl
  have htoa : (UInt64.ofNat a).toNat = a % 2 ^ 64 := by
    simpa [UInt64.ofNat] using (UInt64.toNat_ofNat (n := a))
  have htob : (UInt64.ofNat b).toNat = b % 2 ^ 64 := by
    simpa [UInt64.ofNat] using (UInt64.toNat_ofNat (n := b))
  rw [htoa, htob, ← hsize, Nat.mod_eq_of_lt ha_lt, Nat.mod_eq_of_lt hb_lt] at hto
  exact hto

/- `pd.cut` converts integer inputs and bin endpoints through binary64.
   Keep this raw contract only where that conversion is exact. -/
@[python_unfold]
def cutInt64Float64ExactLimit : Int := 2 ^ 53

@[python_unfold]
def cutInt64Float64Exact (x : Int) : Bool :=
  decide (-cutInt64Float64ExactLimit ≤ x ∧ x ≤ cutInt64Float64ExactLimit)

@[python_unfold]
def cutInt64InputFloat64Safe : ValueDomainSpec .int64 → Bool
  | .any => false
  | .intRange d =>
      match d.lo?, d.hi? with
      | some lo, some hi => cutInt64Float64Exact lo && cutInt64Float64Exact hi
      | _, _ => false
  | .categorical c => c.categories.all (fun x => cutInt64Float64Exact x.toInt)

@[python_unfold]
def cutInt64BinsFloat64Safe (lo width : Int64) (nbins : Int) : Bool :=
  cutInt64Float64Exact lo.toInt &&
    cutInt64Float64Exact (lo.toInt + width.toInt * nbins)

@[python_unfold]
def cutNullableInt64InputFloat64Safe
    (sIn : ValueDomainSpec .int64) (lo width : Int64) (nbins : Int) : Bool :=
  cutInt64InputFloat64Safe sIn && cutInt64BinsFloat64Safe lo width nbins

@[reducible, python_unfold]
def CutNullableInt64Guard (_lo width : Int64) (nbins : Int) : Prop :=
  0 < nbins ∧ nbins.toNat ≤ uint64SizeNat ∧ 0 < width

instance : ∀ lo width nbins, Decidable (CutNullableInt64Guard lo width nbins) :=
  fun _ _ _ => inferInstance

@[reducible, python_unfold] def cutNullableInt64OutDomain (nbins : Int) : ValueDomain :=
  .nullableUInt64 (.categorical
    (uint64RangeCategoryDomain (min nbins.toNat uint64SizeNat)
      (Nat.min_le_right _ _)))

@[reducible] def cutNullableInt64RawValue (lo width : Int64) (nbins : Int) :
    RawValue → RawValue
  | .int64 x =>
      RawSeriesValues.nullableCell RawValue.uint64
        (SeriesPrim.cutIntNullableLabel lo width nbins x)
  | _ => RawValue.missing

@[reducible] def cutNullableInt64SeriesImpl :
    RuleImpl [.privSeries, .pub Int64, .pub Int64, .pub Int] (.privSeries) :=
  fun env c =>
    let v := env.lookup .here
    let lo : Int64 := env.lookup (.there .here)
    let width : Int64 := env.lookup (.there (.there .here))
    let nbins : Int := env.lookup (.there (.there (.there .here)))
    ((match ValueKind.domainSpec .int64 v.domain with
      | some sIn =>
          (fun _ =>
            if _hsafe : cutNullableInt64InputFloat64Safe sIn lo width nbins = true then
              if _hguard : CutNullableInt64Guard lo width nbins then
                Result.ok { value := v.value.cutIntNullable lo width nbins,
                            domain := cutNullableInt64OutDomain nbins,
                            align := v.align, bound := v.boundOpt, unit := .row,
                            maxRecords := v.maxRecords }
              else Result.error .valueError
            else Result.error .valueError) sIn
      | none => Result.error .domainMismatch), c)

@[reducible, python_unfold]
def CutNullableInt64WithFloat64LabelsGuard
    (lo width : Int64) (nbins : Int) (labels : List Float) : Prop :=
  CutNullableInt64Guard lo width nbins ∧ FloatLabelsGuard labels ∧
    labels.length = nbins.toNat

instance : ∀ lo width nbins labels,
    Decidable (CutNullableInt64WithFloat64LabelsGuard lo width nbins labels) :=
  fun _ _ _ _ => inferInstance

@[reducible, python_unfold] def cutNullableInt64WithFloat64LabelsOutDomain
    {lo width : Int64} {nbins : Int}
    (labels : List Float)
    (hguard : CutNullableInt64WithFloat64LabelsGuard lo width nbins labels) :
    ValueDomain :=
  .nullableFloat64
    (.categorical { categories := labels.map floatBits,
                    nodup := hguard.2.1.nodup })

@[reducible] def cutNullableInt64WithFloat64LabelsRawValue
    (lo width : Int64) (nbins : Int) (labels : List Float) :
    RawValue → RawValue
  | .int64 x =>
      RawSeriesValues.nullableCell RawValue.float64
        ((SeriesPrim.cutIntNullableLabel lo width nbins x).map
          (SeriesPrim.labelFloatBits labels))
  | _ => RawValue.missing

@[reducible] def cutNullableInt64WithFloat64LabelsSeriesImpl :
    RuleImpl [.privSeries, .pub Int64, .pub Int64, .pub Int, .pub (List Float)]
      (.privSeries) :=
  fun env c =>
    let v := env.lookup .here
    let lo : Int64 := env.lookup (.there .here)
    let width : Int64 := env.lookup (.there (.there .here))
    let nbins : Int := env.lookup (.there (.there (.there .here)))
    let labels : List Float := env.lookup (.there (.there (.there (.there .here))))
    ((match ValueKind.domainSpec .int64 v.domain with
      | some sIn =>
          if _hsafe : cutNullableInt64InputFloat64Safe sIn lo width nbins = true then
            if hguard : CutNullableInt64WithFloat64LabelsGuard lo width nbins labels then
              Result.ok { value := v.value.cutIntNullableFloatLabels lo width nbins labels,
                          domain := cutNullableInt64WithFloat64LabelsOutDomain labels hguard,
                          align := v.align, bound := v.boundOpt, unit := .row,
                          maxRecords := v.maxRecords }
            else Result.error .valueError
          else Result.error .valueError
      | none => Result.error .domainMismatch), c)

end PrivJail
