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
import PrivJail.RuleHelpers.Quantize.Impls
import PrivJail.Rules.Series.Impls.ValueCounts
import Mathlib.Data.List.Nodup

namespace PrivJail

namespace IntDomain
/-- Safe shifted-interval: shift the domain by `k.toInt` (math),
    succeeding only when both endpoints land in the `Int64` range so
    every cell's `(x + k) : Int64` equals `x.toInt + k.toInt` (math)
    by `Int64.toInt_add_of_in_range`. Restricted to fully bounded
    intervals (`lo? = some ∧ hi? = some`); one-sided or unbounded
    inputs return `none`. -/
@[python_unfold]
def safeAddConst? (k : Int64) (d : IntDomain) : Option IntDomain :=
  if hlo : d.lo?.isSome then
    if hhi : d.hi?.isSome then
      if Int64.minValue.toInt ≤ d.lo?.get hlo + k.toInt ∧
         d.hi?.get hhi + k.toInt ≤ Int64.maxValue.toInt then
        some (interval (d.lo?.get hlo + k.toInt) (d.hi?.get hhi + k.toInt) (by
          have hlo_eq : d.lo? = some (d.lo?.get hlo) := (Option.some_get hlo).symm
          have hhi_eq : d.hi? = some (d.hi?.get hhi) := (Option.some_get hhi).symm
          have := d.valid hlo_eq hhi_eq
          omega))
      else
        none
    else none
  else none

/-- Subtraction analogue: shift the domain by `-k.toInt`. -/
@[python_unfold]
def safeSubConst? (k : Int64) (d : IntDomain) : Option IntDomain :=
  if hlo : d.lo?.isSome then
    if hhi : d.hi?.isSome then
      if Int64.minValue.toInt ≤ d.lo?.get hlo - k.toInt ∧
         d.hi?.get hhi - k.toInt ≤ Int64.maxValue.toInt then
        some (interval (d.lo?.get hlo - k.toInt) (d.hi?.get hhi - k.toInt) (by
          have hlo_eq : d.lo? = some (d.lo?.get hlo) := (Option.some_get hlo).symm
          have hhi_eq : d.hi? = some (d.hi?.get hhi) := (Option.some_get hhi).symm
          have := d.valid hlo_eq hhi_eq
          omega))
      else
        none
    else none
  else none

/-- Multiplication analogue: scale the domain by `k.toInt`, dispatching
    on the sign of `k`:
    * `k = 0` → `[0, 0]`
    * `k > 0` → `[lo*k, hi*k]`
    * `k < 0` → `[hi*k, lo*k]` (endpoints swap)
    Returns `none` if the input is not fully bounded or if either scaled
    endpoint overflows the `Int64` range. -/
@[python_unfold]
def safeMulConst? (k : Int64) (d : IntDomain) : Option IntDomain :=
  if hlo : d.lo?.isSome then
    if hhi : d.hi?.isSome then
      let lo := d.lo?.get hlo
      let hi := d.hi?.get hhi
      let kI := k.toInt
      if hk0 : kI = 0 then
        some (interval 0 0 (le_refl _))
      else if hkpos : 0 < kI then
        if Int64.minValue.toInt ≤ lo * kI ∧ hi * kI ≤ Int64.maxValue.toInt then
          some (interval (lo * kI) (hi * kI) (by
            have hlo_eq : d.lo? = some lo := (Option.some_get hlo).symm
            have hhi_eq : d.hi? = some hi := (Option.some_get hhi).symm
            have hlohi : lo ≤ hi := d.valid hlo_eq hhi_eq
            nlinarith))
        else
          none
      else
        -- kI < 0
        if Int64.minValue.toInt ≤ hi * kI ∧ lo * kI ≤ Int64.maxValue.toInt then
          some (interval (hi * kI) (lo * kI) (by
            have hlo_eq : d.lo? = some lo := (Option.some_get hlo).symm
            have hhi_eq : d.hi? = some hi := (Option.some_get hhi).symm
            have hlohi : lo ≤ hi := d.valid hlo_eq hhi_eq
            have hkneg : kI ≤ 0 := by omega
            nlinarith))
        else
          none
    else none
  else none
end IntDomain

namespace ValueDomainSpec
@[python_unfold]
def negateInt : ValueDomainSpec .int64 → ValueDomainSpec .int64 :=
  fun _ => .any
end ValueDomainSpec

@[reducible, python_helper] def zipWithSeriesBound (v₁ v₂ : PrivSeries) : Option ℕ :=
  match v₁.unit, v₂.unit with
  | .row, .row => v₁.bound
  | _, _ => none

@[reducible] def seriesDomainImpl :
    RuleImpl [.privSeries] (.pub ValueDomain) :=
  fun env c => (.ok (env.lookup .here).domain, c)

@[reducible] def seriesAlignImpl :
    RuleImpl [.privSeries] (.pub AlignTag) :=
  fun env c => (.ok (env.lookup .here).align, c)

@[reducible] def seriesBoundImpl :
    RuleImpl [.privSeries] (.pub (Option Nat)) :=
  fun env c => (.ok (env.lookup .here).bound, c)

@[reducible] def seriesMaxRecordsImpl :
    RuleImpl [.privSeries] (.pub (Option Nat)) :=
  fun env c => (.ok (env.lookup .here).maxRecords, c)

@[python_unfold]
def rawSeriesLength (s : RawSeries) : ℕ :=
  s.toRawValues.length

@[reducible] def seriesSizeImpl : RuleImpl [.privSeries] .privNat :=
  fun env c =>
    let v := env.lookup .here
    ((match v.finiteBound with
      | .ok B => Result.ok ⟨rawSeriesLength v.value, B⟩
      | .error e => Result.error e), c)

@[reducible] def mapSeriesWithPubDefaultRawSeries (kIn kOut : ValueKind)
    (A : Type) (raw : A → List kIn.denote → List kOut.denote)
    (a : A) (s : RawSeries) : RawSeries :=
  RawSeries.ofValuesWithIndex (kOut.mkColumn (raw a (kIn.payload s.values)))
    s.index s.name

/-! RawSeries callbacks are value-level extension points. Normalize their
    row metadata at the rule boundary so the privacy-side validity invariant
    cannot depend on an untrusted callback preserving index shape. The raw
    Derived composition uses `set_axis` / `reset_index` and keeps the callback
    result's physical pandas dtype intact. -/

@[reducible] def mapSeriesWithPubPrimImpl
    (kIn kOut : ValueKind) (A : Type)
    (guard : A → Prop) [∀ a, Decidable (guard a)]
    (err : PrivJailError)
    (raw : A → List kIn.denote → List kOut.denote)
    (outDomain : (a : A) → guard a →
                 ValueDomainSpec kIn → ValueDomainSpec kOut)
    (rawSeries : A → RawSeries → RawSeries :=
      mapSeriesWithPubDefaultRawSeries kIn kOut A raw) :
    RuleImpl [.privSeries, .pub A] (.privSeries) :=
  fun env c =>
    let v := env.lookup .here
    let a : A := env.lookup (.there .here)
    ((match kIn.domainSpec v.domain with
      | some sIn =>
          if hguard : guard a then
            Result.ok { value := RawSeries.normalizeMapped v.value (rawSeries a v.value),
                        domain := kOut.directMkDomain (outDomain a hguard sIn),
                        align := v.align, bound := v.boundOpt, unit := .row,
                        maxRecords := v.maxRecords }
          else Result.error err
      | none => Result.error .domainMismatch), c)

@[reducible] def mapSeriesWithPub2DefaultRawSeries
    (kIn kOut : ValueKind) (A B : Type)
    (raw : A → B → List kIn.denote → List kOut.denote)
    (a : A) (b : B) (s : RawSeries) : RawSeries :=
  RawSeries.ofValuesWithIndex (kOut.mkColumn (raw a b (kIn.payload s.values)))
    s.index s.name

@[reducible] def mapSeriesWithPub2PrimImpl
    (kIn kOut : ValueKind) (A B : Type)
    (guard : A → B → Prop) [∀ a b, Decidable (guard a b)]
    (err : PrivJailError)
    (raw : A → B → List kIn.denote → List kOut.denote)
    (outDomain : (a : A) → (b : B) → guard a b →
                 ValueDomainSpec kIn → ValueDomainSpec kOut)
    (rawSeries : A → B → RawSeries → RawSeries :=
      mapSeriesWithPub2DefaultRawSeries kIn kOut A B raw) :
    RuleImpl [.privSeries, .pub A, .pub B] (.privSeries) :=
  fun env c =>
    let v := env.lookup .here
    let a : A := env.lookup (.there .here)
    let b : B := env.lookup (.there (.there .here))
    ((match kIn.domainSpec v.domain with
      | some sIn =>
          if hguard : guard a b then
            Result.ok { value := RawSeries.normalizeMapped v.value (rawSeries a b v.value),
                        domain := kOut.directMkDomain (outDomain a b hguard sIn),
                        align := v.align, bound := v.boundOpt, unit := .row,
                        maxRecords := v.maxRecords }
          else Result.error err
      | none => Result.error .domainMismatch), c)

@[reducible] def mapSeriesWithPub3DefaultRawSeries
    (kIn kOut : ValueKind) (A B C : Type)
    (raw : A → B → C → List kIn.denote → List kOut.denote)
    (a : A) (b : B) (cc : C) (s : RawSeries) : RawSeries :=
  RawSeries.ofValuesWithIndex (kOut.mkColumn (raw a b cc (kIn.payload s.values)))
    s.index s.name

@[reducible] def mapSeriesWithPub3PrimImpl
    (kIn kOut : ValueKind) (A B C : Type)
    (guard : A → B → C → Prop) [∀ a b c, Decidable (guard a b c)]
    (err : PrivJailError)
    (raw : A → B → C → List kIn.denote → List kOut.denote)
    (outDomain : (a : A) → (b : B) → (c : C) → guard a b c →
                 ValueDomainSpec kIn → ValueDomainSpec kOut)
    (rawSeries : A → B → C → RawSeries → RawSeries :=
      mapSeriesWithPub3DefaultRawSeries kIn kOut A B C raw) :
    RuleImpl [.privSeries, .pub A, .pub B, .pub C] (.privSeries) :=
  fun env c =>
    let v := env.lookup .here
    let a : A := env.lookup (.there .here)
    let b : B := env.lookup (.there (.there .here))
    let cc : C := env.lookup (.there (.there (.there .here)))
    ((match kIn.domainSpec v.domain with
      | some sIn =>
          if hguard : guard a b cc then
            Result.ok { value := RawSeries.normalizeMapped v.value (rawSeries a b cc v.value),
                        domain := kOut.directMkDomain (outDomain a b cc hguard sIn),
                        align := v.align, bound := v.boundOpt, unit := .row,
                        maxRecords := v.maxRecords }
          else Result.error err
      | none => Result.error .domainMismatch), c)

@[reducible] def zipWithSeriesDefaultRawSeries (kIn1 kIn2 kOut : ValueKind)
    (raw : List kIn1.denote → List kIn2.denote → List kOut.denote)
    (s1 s2 : RawSeries) : RawSeries :=
  let n := min s1.values.length s2.values.length
  RawSeries.ofValuesWithIndex
    (kOut.mkColumn (raw (kIn1.payload s1.values) (kIn2.payload s2.values)))
    (s1.index.take n) s1.name

@[reducible] def zipWithSeriesPrimImpl (kIn1 kIn2 kOut : ValueKind)
    (raw : List kIn1.denote → List kIn2.denote → List kOut.denote)
    (outDomain : ValueDomainSpec kIn1 → ValueDomainSpec kIn2 → ValueDomainSpec kOut)
    (rawSeries : RawSeries → RawSeries → RawSeries :=
      zipWithSeriesDefaultRawSeries kIn1 kIn2 kOut raw) :
    RuleImpl [.privSeries, .privSeries] (.privSeries) :=
  fun env c =>
    let v1 := env.lookup .here
    let v2 := env.lookup (.there .here)
    let out := RawSeries.normalizeZipped v1.value v2.value
      (rawSeries v1.value v2.value)
    ((match kIn1.domainSpec v1.domain, kIn2.domainSpec v2.domain with
      | some s1, some s2 =>
          if v1.align = v2.align then
            Result.ok { value := out,
                        domain := kOut.directMkDomain (outDomain s1 s2),
                        align := v1.align, bound := zipWithSeriesBound v1 v2,
                        unit := .row,
                        maxRecords := v1.maxRecords }
          else Result.error .alignmentMismatch
      | _, _ => Result.error .domainMismatch), c)

@[reducible] def mapSeriesDefaultRawSeries (kIn kOut : ValueKind)
    (raw : List kIn.denote → List kOut.denote) (s : RawSeries) : RawSeries :=
  RawSeries.ofValuesWithIndex (kOut.mkColumn (raw (kIn.payload s.values)))
    s.index s.name

@[reducible] def mapSeriesPrimImpl (kIn kOut : ValueKind)
    (raw : List kIn.denote → List kOut.denote)
    (outDomain : ValueDomainSpec kIn → ValueDomainSpec kOut)
    (rawSeries : RawSeries → RawSeries :=
      mapSeriesDefaultRawSeries kIn kOut raw) :
    RuleImpl [.privSeries] (.privSeries) :=
  fun env c =>
    let v := env.lookup .here
    let normalized := RawSeries.normalizeMapped v.value (rawSeries v.value)
    ((match kIn.domainSpec v.domain with
      | some sIn =>
          Result.ok { value := normalized,
                      domain := kOut.directMkDomain (outDomain sIn),
                      align := v.align, bound := v.boundOpt, unit := .row,
                      maxRecords := v.maxRecords }
      | none => Result.error .domainMismatch), c)

@[python_unfold]
def boolCategoryDomain : CategoryDomain Bool := ⟨[false, true], by decide⟩

/-- Shorthand: the `ValueDomainSpec .bool` from the canonical categorical
    domain. Extraction unfolds the body (`BoolCategorical([False, True])`)
    instead of referencing a hand-maintained template constant. -/
@[python_unfold]
def boolCatSpec : ValueDomainSpec .bool := .categorical boolCategoryDomain

@[reducible] def mapInt64SeriesWithPubInt64DomainPrimImpl
    (raw : ValueKind.denote .int64 → List (ValueKind.denote .int64) →
           List (ValueKind.denote .int64))
    (outSpec : ValueKind.denote .int64 → ValueDomainSpec .int64 →
               Result PrivJailError (ValueDomainSpec .int64))
    (rawSeries : Int64 → RawSeries → RawSeries :=
      mapSeriesWithPubDefaultRawSeries .int64 .int64 Int64 raw) :
    RuleImpl [.privSeries, .pub Int64] (.privSeries) :=
  fun env c =>
    let v := env.lookup .here
    let k : Int64 := env.lookup (.there .here)
    ((match ValueKind.domainSpec .int64 v.domain with
      | none => Result.error .domainMismatch
      | some sIn =>
          match outSpec k sIn with
          | .ok sOut =>
              Result.ok { value := RawSeries.normalizeMapped v.value (rawSeries k v.value),
                          domain := .int64 sOut,
                          align := v.align, bound := v.boundOpt, unit := .row,
                          maxRecords := v.maxRecords }
          | .error e => Result.error e), c)

@[python_unfold]
def addConstInt64OutSpec (k : Int64) :
    ValueDomainSpec .int64 → Result PrivJailError (ValueDomainSpec .int64)
  | .any => .ok .any
  | .intRange d =>
      if d.lo?.isSome ∧ d.hi?.isSome then
        match IntDomain.safeAddConst? k d with
        | some d' => .ok (.intRange d')
        | none    => .error .valueError
      else
        .ok .any
  | .categorical _ => .ok .any

/-- Dispatch outSpec for `mulConst`: finite intRange → precise scaled
    interval (sign-aware, error on overflow); other shapes → `.any`. -/
@[python_unfold]
def mulConstInt64OutSpec (k : Int64) :
    ValueDomainSpec .int64 → Result PrivJailError (ValueDomainSpec .int64)
  | .any => .ok .any
  | .intRange d =>
      if d.lo?.isSome ∧ d.hi?.isSome then
        match IntDomain.safeMulConst? k d with
        | some d' => .ok (.intRange d')
        | none    => .error .valueError
      else
        .ok .any
  | .categorical _ => .ok .any

/-- Dispatch outSpec for `subConst`: same shape as `addConstInt64OutSpec`. -/
@[python_unfold]
def subConstInt64OutSpec (k : Int64) :
    ValueDomainSpec .int64 → Result PrivJailError (ValueDomainSpec .int64)
  | .any => .ok .any
  | .intRange d =>
      if d.lo?.isSome ∧ d.hi?.isSome then
        match IntDomain.safeSubConst? k d with
        | some d' => .ok (.intRange d')
        | none    => .error .valueError
      else
        .ok .any
  | .categorical _ => .ok .any

/-- `s + k`: precise interval propagation when the input `.intRange` is
    finite and the shifted endpoints fit in `Int64`; otherwise `.any`;
    error only when finite-range overflow is detected. -/
@[reducible, python_unfold] def ClipInt64Guard (lo hi : Int64) : Prop := lo ≤ hi

instance (lo hi : Int64) : Decidable (ClipInt64Guard lo hi) := by
  unfold ClipInt64Guard; exact inferInstance

@[python_unfold]
def uint64ListNodupBool (xs : List UInt64) : Bool :=
  (List.range xs.length).all (fun j =>
    (List.range j).all (fun i => decide (xs[i]? ≠ xs[j]?)))

theorem uint64ListNodupBool_eq_true_iff (xs : List UInt64) :
    uint64ListNodupBool xs = true ↔ xs.Nodup := by
  rw [uint64ListNodupBool, List.all_eq_true,
    List.nodup_iff_getElem?_ne_getElem?]
  constructor
  · intro h i j hij hj
    have h_j := h j (List.mem_range.mpr hj)
    rw [List.all_eq_true] at h_j
    simpa using h_j i (List.mem_range.mpr hij)
  · intro h j hj
    rw [List.mem_range] at hj
    rw [List.all_eq_true]
    intro i hi
    rw [List.mem_range] at hi
    simpa using h i j hi hj

/-- Equality key used by pandas categorical labels. Finite binary64 values
    have unique bit patterns except that pandas identifies signed zeros, so
    canonicalize `-0.0` to the `+0.0` key before checking uniqueness. -/
@[python_unfold]
def floatCategoricalKey (f : Float) : UInt64 :=
  let bits := ScalarPrim.floatBitsExact f
  if bits = 0x8000000000000000 then 0 else bits

@[python_unfold]
def FloatLabelsGuard (labels : List Float) : Prop :=
  0 < labels.length ∧
    uint64ListNodupBool (labels.map ScalarPrim.floatBitsExact) = true ∧
    uint64ListNodupBool (labels.map floatCategoricalKey) = true ∧
    labels.all (fun f =>
      Float.isFinite (floatOfBits (floatBits f))) = true

instance : ∀ labels, Decidable (FloatLabelsGuard labels) := fun labels => by
  unfold FloatLabelsGuard
  exact inferInstance

theorem FloatLabelsGuard.nonempty {labels : List Float}
    (hlabels : FloatLabelsGuard labels) : labels ≠ [] := by
  intro h
  subst labels
  simp [FloatLabelsGuard] at hlabels

theorem FloatLabelsGuard.nodup {labels : List Float}
    (hlabels : FloatLabelsGuard labels) : (labels.map floatBits).Nodup := by
  have h := (uint64ListNodupBool_eq_true_iff _).mp hlabels.2.1
  simpa [ScalarPrim.floatBitsExact, floatBits] using h

theorem FloatLabelsGuard.finite {labels : List Float}
    (hlabels : FloatLabelsGuard labels) (f : Float) (hf : f ∈ labels) :
    (floatOfBits (floatBits f)).isFinite = true := by
  exact (List.all_eq_true.mp hlabels.2.2.2) f hf

@[reducible] def mapNullableUInt64LabelsToFloat64RawValue (labels : List Float) :
    RawValue → RawValue
  | .uint64 x => RawValue.float64 (SeriesPrim.labelFloatBits labels x)
  | .missing => RawValue.missing
  | _ => RawValue.missing

@[reducible, python_unfold] def mapNullableUInt64LabelsToFloat64OutDomain (labels : List Float)
    (hlabels : FloatLabelsGuard labels) : ValueDomain :=
  .nullableFloat64
    (.categorical { categories := labels.map floatBits,
                    nodup := hlabels.nodup })

@[reducible] def mapNullableUInt64LabelsToFloat64SeriesImpl :
    RuleImpl [.privSeries, .pub (List Float)] (.privSeries) :=
  fun env c =>
    let v := env.lookup .here
    let labels : List Float := env.lookup (.there .here)
    ((match ValueKind.nullableDomainSpec .uint64 v.domain with
      | some _sIn =>
          if hguard : FloatLabelsGuard labels then
            Result.ok { value := (RawSeries.normalizeMapped v.value
              (v.value.mapNullableUInt64ToFloatLabels labels)),
                        domain := mapNullableUInt64LabelsToFloat64OutDomain labels hguard,
                        align := v.align, bound := v.boundOpt, unit := .row,
                        maxRecords := v.maxRecords }
          else Result.error .valueError
      | none => Result.error .domainMismatch), c)

@[reducible] def sumInt64SeriesImpl : RuleImpl [.privSeries] .privInt :=
  fun env c =>
    let v := env.lookup .here
    ((match v.maxRecords, v.domain.intMaxAbs?, v.finiteBound with
      | some N, some C, .ok B =>
          if N * C ≤ Int64.maxValue.toNatClampNeg then
            Result.ok ⟨v.value.sumInt64, B * C⟩
          else
            Result.error (.valueError "sumInt64SeriesRule: N * C exceeds Int64 fast-path range")
      | _, _, .error e => Result.error e
      | _, _, _ => Result.error .domainUnbounded), c)


end PrivJail
