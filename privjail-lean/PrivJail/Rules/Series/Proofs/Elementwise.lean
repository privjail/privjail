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

import PrivJail.Rules.Series.Impls.Elementwise

import PrivJail.Rules.Series.Proofs

noncomputable section

namespace PrivJail

def gtConstFloat64SeriesRuleSound : RuleSoundness gtConstFloat64SeriesImpl :=
  mapSeriesWithPubPrimSoundness .float64 .bool Float
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.gtConstFloat)
    (proj := fun (a : Float) (b : UInt64) => decide (floatOfBits b > a))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := fun a s => RawSeries.gtConstFloat a (RawSeries.materializeFloat64 s))
    (rawSeries_values := by
      intro a d sIn s _ _
      simp only [RawSeries.materializeFloat64]
      rw [RawSeries.gtConstFloat_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro a d sIn s h_dom hcheck
      simp only [RawSeries.materializeFloat64]
      rw [RawSeries.gtConstFloat_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def ltConstFloat64SeriesRuleSound : RuleSoundness ltConstFloat64SeriesImpl :=
  mapSeriesWithPubPrimSoundness .float64 .bool Float
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.ltConstFloat)
    (proj := fun (a : Float) (b : UInt64) => decide (floatOfBits b < a))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := fun a s => RawSeries.ltConstFloat a (RawSeries.materializeFloat64 s))
    (rawSeries_values := by
      intro a d sIn s _ _
      simp only [RawSeries.materializeFloat64]
      rw [RawSeries.ltConstFloat_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro a d sIn s h_dom hcheck
      simp only [RawSeries.materializeFloat64]
      rw [RawSeries.ltConstFloat_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def geConstFloat64SeriesRuleSound : RuleSoundness geConstFloat64SeriesImpl :=
  mapSeriesWithPubPrimSoundness .float64 .bool Float
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.geConstFloat)
    (proj := fun (a : Float) (b : UInt64) => decide (floatOfBits b ≥ a))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := fun a s => RawSeries.geConstFloat a (RawSeries.materializeFloat64 s))
    (rawSeries_values := by
      intro a d sIn s _ _
      simp only [RawSeries.materializeFloat64]
      rw [RawSeries.geConstFloat_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro a d sIn s h_dom hcheck
      simp only [RawSeries.materializeFloat64]
      rw [RawSeries.geConstFloat_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def leConstFloat64SeriesRuleSound : RuleSoundness leConstFloat64SeriesImpl :=
  mapSeriesWithPubPrimSoundness .float64 .bool Float
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.leConstFloat)
    (proj := fun (a : Float) (b : UInt64) => decide (floatOfBits b ≤ a))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := fun a s => RawSeries.leConstFloat a (RawSeries.materializeFloat64 s))
    (rawSeries_values := by
      intro a d sIn s _ _
      simp only [RawSeries.materializeFloat64]
      rw [RawSeries.leConstFloat_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro a d sIn s h_dom hcheck
      simp only [RawSeries.materializeFloat64]
      rw [RawSeries.leConstFloat_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def clipFloat64SeriesRuleSound : RuleSoundness clipFloat64SeriesImpl :=
  mapSeriesWithPub2PrimSoundness .float64 .float64 Float Float
    (guard := ClipFloatGuard)
    (err := .valueError)
    (raw := fun (lo hi : Float) (xs : List UInt64) =>
      SeriesPrim.clipFloat lo hi xs)
    (proj := fun (lo hi : Float) (b : UInt64) =>
      SeriesPrim.clipFloatBitsCell lo hi b)
    (raw_eq_map := fun _ _ _ => rfl)
    (outDomain := fun lo hi _ _ => .floatRange (FloatDomain.interval lo hi))
    (rawSeries := fun lo hi s => RawSeries.clipFloat lo hi (RawSeries.materializeFloat64 s))
    (rawSeries_values := by
      intro lo hi d sIn s _ _
      simp only [RawSeries.materializeFloat64]
      rw [RawSeries.clipFloat_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro lo hi d sIn s h_dom hcheck
      simp only [RawSeries.materializeFloat64]
      rw [RawSeries.clipFloat_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)
    (hdom := by
      intro lo hi hg _sIn xs _hcheck hfinIn y hy
      rcases List.mem_map.mp hy with ⟨x, hx, hyx⟩
      have hxfin : (floatOfBits x).isFinite = true := hfinIn x hx
      have hLowLo : lo ≤ floatOfBits (floatBits lo) := hg.2.2.2.1
      have hLowHi : floatOfBits (floatBits lo) ≤ hi := hg.2.2.2.2.1
      have hHighLo : lo ≤ floatOfBits (floatBits hi) := hg.2.2.2.2.2.1
      have hHighHi : floatOfBits (floatBits hi) ≤ hi := hg.2.2.2.2.2.2
      have hlofin : (floatOfBits (floatBits lo)).isFinite = true := hg.2.1
      have hhifin : (floatOfBits (floatBits hi)).isFinite = true := hg.2.2.1
      simp only [floatOfBits] at hxfin hLowLo hLowHi hHighLo hHighHi hlofin hhifin
      have hfiniteBounds :
          (Float.ofBits (floatBits lo)).isFinite = true ∧
            (Float.ofBits (floatBits hi)).isFinite = true :=
        And.intro hlofin hhifin
      subst hyx
      show FloatDomain.contains _ _
      simp only [FloatDomain.contains, FloatDomain.interval]
      by_cases hlt : lo < hi
      · by_cases h1 : lo ≤ floatOfBits x
        · change lo ≤ Float.ofBits x at h1
          by_cases h2 : floatOfBits x ≤ hi
          · change Float.ofBits x ≤ hi at h2
            simp [floatOfBits, SeriesPrim.clipFloatBitsCell, SeriesPrim.clipFloatChoice,
                hxfin, hfiniteBounds, hlt, h1, h2]
          · change ¬Float.ofBits x ≤ hi at h2
            simp [floatOfBits, SeriesPrim.clipFloatBitsCell, SeriesPrim.clipFloatChoice,
                hxfin, hfiniteBounds, hlt, h1, h2, hHighLo, hHighHi]
        · change ¬lo ≤ Float.ofBits x at h1
          simp [floatOfBits, SeriesPrim.clipFloatBitsCell, SeriesPrim.clipFloatChoice,
              hxfin, hfiniteBounds, hlt, h1, hLowLo, hLowHi]
      · by_cases h1 : lo ≤ floatOfBits x
        · change lo ≤ Float.ofBits x at h1
          by_cases h2 : floatOfBits x ≤ hi
          · change Float.ofBits x ≤ hi at h2
            simp [floatOfBits, SeriesPrim.clipFloatBitsCell, SeriesPrim.clipFloatChoice,
                hxfin, hfiniteBounds, hlt, hg.1, h1, h2]
          · change ¬Float.ofBits x ≤ hi at h2
            simp [floatOfBits, SeriesPrim.clipFloatBitsCell, SeriesPrim.clipFloatChoice,
                hxfin, hfiniteBounds, hlt, hg.1, h1, h2, hLowLo, hLowHi]
        · change ¬lo ≤ Float.ofBits x at h1
          simp [floatOfBits, SeriesPrim.clipFloatBitsCell, SeriesPrim.clipFloatChoice,
              hxfin, hfiniteBounds, hlt, hg.1, h1, hLowLo, hLowHi])
    (hfin := by
      intro lo hi hg b hb
      show ValueKind.FiniteDenote .float64 _
      dsimp only [ValueKind.FiniteDenote]
      have hlofin : (floatOfBits (floatBits lo)).isFinite = true := hg.2.1
      have hhifin : (floatOfBits (floatBits hi)).isFinite = true := hg.2.2.1
      simp only [floatOfBits] at hb hlofin hhifin
      have hfiniteBounds :
          (Float.ofBits (floatBits lo)).isFinite = true ∧
            (Float.ofBits (floatBits hi)).isFinite = true :=
        And.intro hlofin hhifin
      change (Float.ofBits b).isFinite = true at hb
      by_cases hlt : lo < hi
      · by_cases h1 : lo ≤ Float.ofBits b
        · by_cases h2 : Float.ofBits b ≤ hi
          · simp [floatOfBits, SeriesPrim.clipFloatBitsCell, SeriesPrim.clipFloatChoice,
              hb, hfiniteBounds, hlt, h1, h2]
          · simp [floatOfBits, SeriesPrim.clipFloatBitsCell, SeriesPrim.clipFloatChoice,
              hb, hfiniteBounds, hlt, h1, h2]
        · simp [floatOfBits, SeriesPrim.clipFloatBitsCell, SeriesPrim.clipFloatChoice,
            hb, hfiniteBounds, hlt, h1]
      · by_cases h1 : lo ≤ Float.ofBits b
        · by_cases h2 : Float.ofBits b ≤ hi
          · simp [floatOfBits, SeriesPrim.clipFloatBitsCell, SeriesPrim.clipFloatChoice,
              hb, hfiniteBounds, hlt, hg.1, h1, h2]
          · simp [floatOfBits, SeriesPrim.clipFloatBitsCell, SeriesPrim.clipFloatChoice,
              hb, hfiniteBounds, hlt, hg.1, h1, h2]
        · simp [floatOfBits, SeriesPrim.clipFloatBitsCell, SeriesPrim.clipFloatChoice,
            hb, hfiniteBounds, hlt, hg.1, h1])

def gtConstInt64SeriesRuleSound : RuleSoundness gtConstInt64SeriesImpl :=
  mapSeriesWithPubPrimSoundness .int64 .bool Int64
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.gtConstInt)
    (proj := fun (k : Int64) (x : Int64) => decide (x > k))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.gtConstInt)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.gtConstInt_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.gtConstInt_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def ltConstInt64SeriesRuleSound : RuleSoundness ltConstInt64SeriesImpl :=
  mapSeriesWithPubPrimSoundness .int64 .bool Int64
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.ltConstInt)
    (proj := fun (k : Int64) (x : Int64) => decide (x < k))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.ltConstInt)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.ltConstInt_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.ltConstInt_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def geConstInt64SeriesRuleSound : RuleSoundness geConstInt64SeriesImpl :=
  mapSeriesWithPubPrimSoundness .int64 .bool Int64
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.geConstInt)
    (proj := fun (k : Int64) (x : Int64) => decide (x ≥ k))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.geConstInt)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.geConstInt_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.geConstInt_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def leConstInt64SeriesRuleSound : RuleSoundness leConstInt64SeriesImpl :=
  mapSeriesWithPubPrimSoundness .int64 .bool Int64
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.leConstInt)
    (proj := fun (k : Int64) (x : Int64) => decide (x ≤ k))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.leConstInt)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.leConstInt_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.leConstInt_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def eqConstInt64SeriesRuleSound : RuleSoundness eqConstInt64SeriesImpl :=
  mapSeriesWithPubPrimSoundness .int64 .bool Int64
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.eqConstInt)
    (proj := fun (k : Int64) (x : Int64) => decide (x = k))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.eqConstInt)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.eqConstInt_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.eqConstInt_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def neConstInt64SeriesRuleSound : RuleSoundness neConstInt64SeriesImpl :=
  mapSeriesWithPubPrimSoundness .int64 .bool Int64
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.neConstInt)
    (proj := fun (k : Int64) (x : Int64) => decide (x ≠ k))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.neConstInt)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.neConstInt_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.neConstInt_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def gtConstUInt64SeriesRuleSound : RuleSoundness gtConstUInt64SeriesImpl :=
  mapSeriesWithPubPrimSoundness .uint64 .bool UInt64
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.gtConstUInt64)
    (proj := fun (k : UInt64) (x : UInt64) => decide (x > k))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.gtConstUInt64)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.gtConstUInt64_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.gtConstUInt64_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def ltConstUInt64SeriesRuleSound : RuleSoundness ltConstUInt64SeriesImpl :=
  mapSeriesWithPubPrimSoundness .uint64 .bool UInt64
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.ltConstUInt64)
    (proj := fun (k : UInt64) (x : UInt64) => decide (x < k))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.ltConstUInt64)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.ltConstUInt64_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.ltConstUInt64_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def geConstUInt64SeriesRuleSound : RuleSoundness geConstUInt64SeriesImpl :=
  mapSeriesWithPubPrimSoundness .uint64 .bool UInt64
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.geConstUInt64)
    (proj := fun (k : UInt64) (x : UInt64) => decide (x ≥ k))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.geConstUInt64)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.geConstUInt64_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.geConstUInt64_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def leConstUInt64SeriesRuleSound : RuleSoundness leConstUInt64SeriesImpl :=
  mapSeriesWithPubPrimSoundness .uint64 .bool UInt64
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.leConstUInt64)
    (proj := fun (k : UInt64) (x : UInt64) => decide (x ≤ k))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.leConstUInt64)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.leConstUInt64_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.leConstUInt64_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def eqConstUInt64SeriesRuleSound : RuleSoundness eqConstUInt64SeriesImpl :=
  mapSeriesWithPubPrimSoundness .uint64 .bool UInt64
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.eqConstUInt64)
    (proj := fun (k : UInt64) (x : UInt64) => decide (x = k))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.eqConstUInt64)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.eqConstUInt64_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.eqConstUInt64_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def neConstUInt64SeriesRuleSound : RuleSoundness neConstUInt64SeriesImpl :=
  mapSeriesWithPubPrimSoundness .uint64 .bool UInt64
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.neConstUInt64)
    (proj := fun (k : UInt64) (x : UInt64) => decide (x ≠ k))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.neConstUInt64)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.neConstUInt64_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.neConstUInt64_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def eqConstBoolSeriesRuleSound : RuleSoundness eqConstBoolSeriesImpl :=
  mapSeriesWithPubPrimSoundness .bool .bool Bool
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.eqConstBool)
    (proj := fun (k : Bool) (x : Bool) => decide (x = k))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.eqConstBool)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.eqConstBool_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.eqConstBool_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def neConstBoolSeriesRuleSound : RuleSoundness neConstBoolSeriesImpl :=
  mapSeriesWithPubPrimSoundness .bool .bool Bool
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.neConstBool)
    (proj := fun (k : Bool) (x : Bool) => decide (x ≠ k))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.neConstBool)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.neConstBool_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.neConstBool_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def eqConstStringSeriesRuleSound : RuleSoundness eqConstStringSeriesImpl :=
  mapSeriesWithPubPrimSoundness .string .bool String
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.eqConstString)
    (proj := fun (k : String) (x : String) => decide (x = k))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.eqConstString)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.eqConstString_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.eqConstString_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def neConstStringSeriesRuleSound : RuleSoundness neConstStringSeriesImpl :=
  mapSeriesWithPubPrimSoundness .string .bool String
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.neConstString)
    (proj := fun (k : String) (x : String) => decide (x ≠ k))
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.neConstString)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.neConstString_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.neConstString_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def andConstBoolSeriesRuleSound : RuleSoundness andConstBoolSeriesImpl :=
  mapSeriesWithPubPrimSoundness .bool .bool Bool
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.andConstBool)
    (proj := fun (k : Bool) (x : Bool) => x && k)
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.andConstBool)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.andConstBool_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.andConstBool_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def orConstBoolSeriesRuleSound : RuleSoundness orConstBoolSeriesImpl :=
  mapSeriesWithPubPrimSoundness .bool .bool Bool
    (guard := fun _ => True) (err := .valueError)
    (raw := SeriesPrim.orConstBool)
    (proj := fun (k : Bool) (x : Bool) => x || k)
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun _ _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.orConstBool)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.orConstBool_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.orConstBool_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def notBoolSeriesRuleSound : RuleSoundness notBoolSeriesImpl :=
  mapSeriesPrimSoundness .bool .bool
    (raw := SeriesPrim.notBool)
    (proj := fun (x : Bool) => !x)
    (raw_eq_map := fun _ => rfl)
    (outDomain := fun _ => boolCatSpec)
    (hdom := fun _ _ _ y _ => mem_boolCategoryDomain y)
    (rawSeries := RawSeries.notBool)
    (rawSeries_values := by
      intro d sIn s _ _
      rw [RawSeries.notBool_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro d sIn s h_dom hcheck
      rw [RawSeries.notBool_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def addConstInt64SeriesRuleSound : RuleSoundness addConstInt64SeriesImpl :=
  mapInt64SeriesWithPubInt64DomainPrimSoundness
    (raw := SeriesPrim.addConstInt)
    (proj := fun (k : Int64) (x : Int64) => x + k)
    (raw_eq_map := fun _ _ => rfl)
    (outSpec := addConstInt64OutSpec)
    (rawSeries := RawSeries.addConstInt)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.addConstInt_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.addConstInt_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)
    (hdom := by
      intro k sIn sOut xs hspec hxs y hy
      cases sIn with
      | any =>
          simp only [addConstInt64OutSpec, Result.ok.injEq] at hspec
          subst hspec
          trivial
      | intRange d =>
          simp only [addConstInt64OutSpec] at hspec
          split_ifs at hspec with hfin
          · cases hsafe : IntDomain.safeAddConst? k d with
            | none => rw [hsafe] at hspec; simp at hspec
            | some d' =>
                rw [hsafe] at hspec
                simp only [Result.ok.injEq] at hspec
                subst hspec
                simp only [List.mem_map] at hy
                obtain ⟨x, hxIn, hxy⟩ := hy
                subst hxy
                exact IntDomain.safeAddConst?_sound hsafe (hxs x hxIn)
          · simp only [Result.ok.injEq] at hspec
            subst hspec
            trivial
      | categorical _ =>
          simp only [addConstInt64OutSpec, Result.ok.injEq] at hspec
          subst hspec
          trivial)

def subConstInt64SeriesRuleSound : RuleSoundness subConstInt64SeriesImpl :=
  mapInt64SeriesWithPubInt64DomainPrimSoundness
    (raw := SeriesPrim.subConstInt)
    (proj := fun (k : Int64) (x : Int64) => x - k)
    (raw_eq_map := fun _ _ => rfl)
    (outSpec := subConstInt64OutSpec)
    (rawSeries := RawSeries.subConstInt)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.subConstInt_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.subConstInt_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)
    (hdom := by
      intro k sIn sOut xs hspec hxs y hy
      cases sIn with
      | any =>
          simp only [subConstInt64OutSpec, Result.ok.injEq] at hspec
          subst hspec
          trivial
      | intRange d =>
          simp only [subConstInt64OutSpec] at hspec
          split_ifs at hspec with hfin
          · cases hsafe : IntDomain.safeSubConst? k d with
            | none => rw [hsafe] at hspec; simp at hspec
            | some d' =>
                rw [hsafe] at hspec
                simp only [Result.ok.injEq] at hspec
                subst hspec
                simp only [List.mem_map] at hy
                obtain ⟨x, hxIn, hxy⟩ := hy
                subst hxy
                exact IntDomain.safeSubConst?_sound hsafe (hxs x hxIn)
          · simp only [Result.ok.injEq] at hspec
            subst hspec
            trivial
      | categorical _ =>
          simp only [subConstInt64OutSpec, Result.ok.injEq] at hspec
          subst hspec
          trivial)

def mulConstInt64SeriesRuleSound : RuleSoundness mulConstInt64SeriesImpl :=
  mapInt64SeriesWithPubInt64DomainPrimSoundness
    (raw := SeriesPrim.mulConstInt)
    (proj := fun (k : Int64) (x : Int64) => x * k)
    (raw_eq_map := fun _ _ => rfl)
    (outSpec := mulConstInt64OutSpec)
    (rawSeries := RawSeries.mulConstInt)
    (rawSeries_values := by
      intro k d sIn s _ _
      rw [RawSeries.mulConstInt_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro k d sIn s h_dom hcheck
      rw [RawSeries.mulConstInt_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)
    (hdom := by
      intro k sIn sOut xs hspec hxs y hy
      cases sIn with
      | any =>
          simp only [mulConstInt64OutSpec, Result.ok.injEq] at hspec
          subst hspec
          trivial
      | intRange d =>
          simp only [mulConstInt64OutSpec] at hspec
          split_ifs at hspec with hfin
          · cases hsafe : IntDomain.safeMulConst? k d with
            | none => rw [hsafe] at hspec; simp at hspec
            | some d' =>
                rw [hsafe] at hspec
                simp only [Result.ok.injEq] at hspec
                subst hspec
                simp only [List.mem_map] at hy
                obtain ⟨x, hxIn, hxy⟩ := hy
                subst hxy
                exact IntDomain.safeMulConst?_sound hsafe (hxs x hxIn)
          · simp only [Result.ok.injEq] at hspec
            subst hspec
            trivial
      | categorical _ =>
          simp only [mulConstInt64OutSpec, Result.ok.injEq] at hspec
          subst hspec
          trivial)

def absInt64SeriesRuleSound : RuleSoundness absInt64SeriesImpl :=
  mapSeriesPrimSoundness .int64 .int64
    (raw := SeriesPrim.absInt)
    (proj := fun (x : Int64) => if x < 0 then -x else x)
    (raw_eq_map := fun _ => rfl)
    (outDomain := fun _ => .any)
    (hdom := fun _ _ _ _ _ => trivial)
    (rawSeries := RawSeries.absInt)
    (rawSeries_values := by
      intro d sIn s _ _
      rw [RawSeries.absInt_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro d sIn s h_dom hcheck
      rw [RawSeries.absInt_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def negInt64SeriesRuleSound : RuleSoundness negInt64SeriesImpl :=
  mapSeriesPrimSoundness .int64 .int64
    (raw := SeriesPrim.negInt)
    (proj := fun (x : Int64) => -x)
    (raw_eq_map := fun _ => rfl)
    (outDomain := fun s => s.negateInt)
    (hdom := fun _ _ _ _ _ => trivial)
    (rawSeries := RawSeries.negInt)
    (rawSeries_values := by
      intro d sIn s _ _
      rw [RawSeries.negInt_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro d sIn s h_dom hcheck
      rw [RawSeries.negInt_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)

def castUInt64ToInt64SeriesRuleSound : RuleSoundness castUInt64ToInt64SeriesImpl :=
  mapSeriesPrimSoundness .uint64 .int64
    (raw := SeriesPrim.natToInt)
    (proj := fun (x : UInt64) => Int64.ofNat x.toNat)
    (raw_eq_map := fun _ => rfl)
    (outDomain := fun _ => .any)
    (hdom := fun _ _ _ _ _ => trivial)
    (rawSeries := RawSeries.astypeInt64FromUInt64)
    (rawSeries_values := by
        intro d sIn s h_dom hcheck
        rw [ValueKind.mkDomain_of_domainSpec h_dom] at hcheck
        cases s with
        | mk values idx name =>
            change ValueDomain.checkColumn (.uint64 sIn) values at hcheck
            cases values with
            | int64 xs => exact False.elim hcheck
            | nullableInt64 xs => exact False.elim hcheck
            | uint64 xs => rfl
            | nullableUInt64 xs => exact False.elim hcheck
            | bool xs => exact False.elim hcheck
            | nullableBool xs => exact False.elim hcheck
            | string xs => exact False.elim hcheck
            | nullableString xs => exact False.elim hcheck
            | float64 xs => exact False.elim hcheck
            | nullableFloat64 xs => exact False.elim hcheck)
    (rawSeries_toRawValues := by
        intro d sIn s h_dom hcheck
        rw [ValueKind.mkDomain_of_domainSpec h_dom] at hcheck
        cases s with
        | mk values idx name =>
            change ValueDomain.checkColumn (.uint64 sIn) values at hcheck
            cases values with
            | int64 xs => exact False.elim hcheck
            | nullableInt64 xs => exact False.elim hcheck
            | uint64 xs =>
                exact (ValueKind.map_liftProj_mkValue .uint64 .int64
                  (fun (x : UInt64) => Int64.ofNat x.toNat) xs).symm
            | nullableUInt64 xs => exact False.elim hcheck
            | bool xs => exact False.elim hcheck
            | nullableBool xs => exact False.elim hcheck
            | string xs => exact False.elim hcheck
            | nullableString xs => exact False.elim hcheck
            | float64 xs => exact False.elim hcheck
            | nullableFloat64 xs => exact False.elim hcheck)

def castBoolToInt64SeriesRuleSound : RuleSoundness castBoolToInt64SeriesImpl :=
  mapSeriesPrimSoundness .bool .int64
    (raw := SeriesPrim.boolToInt)
    (proj := fun (b : Bool) => if b then (1 : Int64) else (0 : Int64))
    (raw_eq_map := fun _ => rfl)
    (outDomain := fun _ => .any)
    (hdom := fun _ _ _ _ _ => trivial)
    (rawSeries := RawSeries.astypeInt64FromBool)
    (rawSeries_values := by
        intro d sIn s h_dom hcheck
        rw [ValueKind.mkDomain_of_domainSpec h_dom] at hcheck
        cases s with
        | mk values idx name =>
            change ValueDomain.checkColumn (.bool sIn) values at hcheck
            cases values with
            | int64 xs => exact False.elim hcheck
            | nullableInt64 xs => exact False.elim hcheck
            | uint64 xs => exact False.elim hcheck
            | nullableUInt64 xs => exact False.elim hcheck
            | bool xs => rfl
            | nullableBool xs => exact False.elim hcheck
            | string xs => exact False.elim hcheck
            | nullableString xs => exact False.elim hcheck
            | float64 xs => exact False.elim hcheck
            | nullableFloat64 xs => exact False.elim hcheck)
    (rawSeries_toRawValues := by
        intro d sIn s h_dom hcheck
        rw [ValueKind.mkDomain_of_domainSpec h_dom] at hcheck
        cases s with
        | mk values idx name =>
            change ValueDomain.checkColumn (.bool sIn) values at hcheck
            cases values with
            | int64 xs => exact False.elim hcheck
            | nullableInt64 xs => exact False.elim hcheck
            | uint64 xs => exact False.elim hcheck
            | nullableUInt64 xs => exact False.elim hcheck
            | bool xs =>
                exact (ValueKind.map_liftProj_mkValue .bool .int64
                  (fun (b : Bool) => if b then (1 : Int64) else (0 : Int64)) xs).symm
            | nullableBool xs => exact False.elim hcheck
            | string xs => exact False.elim hcheck
            | nullableString xs => exact False.elim hcheck
            | float64 xs => exact False.elim hcheck
            | nullableFloat64 xs => exact False.elim hcheck)

def addInt64SeriesRuleSound : RuleSoundness addInt64SeriesImpl :=
  zipWithSeriesPrimSoundness .int64 .int64 .int64
    (raw := SeriesPrim.addIntSeries)
    (proj := fun (x y : Int64) => x + y)
    (raw_eq_zipWith := fun _ _ => rfl)
    (outDomain := fun _ _ => .any)
    (hdom := fun _ _ _ _ _ _ _ _ => trivial)
    (rawSeries := RawSeries.addIntSeries)
    (rawSeries_values := by
      intro d1 d2 sIn1 sIn2 s1 s2 _ _ _ _
      rw [RawSeries.addIntSeries_values]
      cases s1.values <;> cases s2.values <;> rfl)

def subInt64SeriesRuleSound : RuleSoundness subInt64SeriesImpl :=
  zipWithSeriesPrimSoundness .int64 .int64 .int64
    (raw := SeriesPrim.subIntSeries)
    (proj := fun (x y : Int64) => x - y)
    (raw_eq_zipWith := fun _ _ => rfl)
    (outDomain := fun _ _ => .any)
    (hdom := fun _ _ _ _ _ _ _ _ => trivial)
    (rawSeries := RawSeries.subIntSeries)
    (rawSeries_values := by
      intro d1 d2 sIn1 sIn2 s1 s2 _ _ _ _
      rw [RawSeries.subIntSeries_values]
      cases s1.values <;> cases s2.values <;> rfl)

def mulInt64SeriesRuleSound : RuleSoundness mulInt64SeriesImpl :=
  zipWithSeriesPrimSoundness .int64 .int64 .int64
    (raw := SeriesPrim.mulIntSeries)
    (proj := fun (x y : Int64) => x * y)
    (raw_eq_zipWith := fun _ _ => rfl)
    (outDomain := fun _ _ => .any)
    (hdom := fun _ _ _ _ _ _ _ _ => trivial)
    (rawSeries := RawSeries.mulIntSeries)
    (rawSeries_values := by
      intro d1 d2 sIn1 sIn2 s1 s2 _ _ _ _
      rw [RawSeries.mulIntSeries_values]
      cases s1.values <;> cases s2.values <;> rfl)

def ltInt64SeriesRuleSound : RuleSoundness ltInt64SeriesImpl :=
  zipWithSeriesPrimSoundness .int64 .int64 .bool
    (raw := SeriesPrim.ltIntSeries)
    (proj := fun (x y : Int64) => decide (x < y))
    (raw_eq_zipWith := fun _ _ => rfl)
    (outDomain := fun _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ _ z _ => mem_boolCategoryDomain z)
    (rawSeries := RawSeries.ltIntSeries)
    (rawSeries_values := by
      intro d1 d2 sIn1 sIn2 s1 s2 _ _ _ _
      rw [RawSeries.ltIntSeries_values]
      cases s1.values <;> cases s2.values <;> rfl)

def leInt64SeriesRuleSound : RuleSoundness leInt64SeriesImpl :=
  zipWithSeriesPrimSoundness .int64 .int64 .bool
    (raw := SeriesPrim.leIntSeries)
    (proj := fun (x y : Int64) => decide (x ≤ y))
    (raw_eq_zipWith := fun _ _ => rfl)
    (outDomain := fun _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ _ z _ => mem_boolCategoryDomain z)
    (rawSeries := RawSeries.leIntSeries)
    (rawSeries_values := by
      intro d1 d2 sIn1 sIn2 s1 s2 _ _ _ _
      rw [RawSeries.leIntSeries_values]
      cases s1.values <;> cases s2.values <;> rfl)

def gtInt64SeriesRuleSound : RuleSoundness gtInt64SeriesImpl :=
  zipWithSeriesPrimSoundness .int64 .int64 .bool
    (raw := SeriesPrim.gtIntSeries)
    (proj := fun (x y : Int64) => decide (x > y))
    (raw_eq_zipWith := fun _ _ => rfl)
    (outDomain := fun _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ _ z _ => mem_boolCategoryDomain z)
    (rawSeries := RawSeries.gtIntSeries)
    (rawSeries_values := by
      intro d1 d2 sIn1 sIn2 s1 s2 _ _ _ _
      rw [RawSeries.gtIntSeries_values]
      cases s1.values <;> cases s2.values <;> rfl)

def geInt64SeriesRuleSound : RuleSoundness geInt64SeriesImpl :=
  zipWithSeriesPrimSoundness .int64 .int64 .bool
    (raw := SeriesPrim.geIntSeries)
    (proj := fun (x y : Int64) => decide (x ≥ y))
    (raw_eq_zipWith := fun _ _ => rfl)
    (outDomain := fun _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ _ z _ => mem_boolCategoryDomain z)
    (rawSeries := RawSeries.geIntSeries)
    (rawSeries_values := by
      intro d1 d2 sIn1 sIn2 s1 s2 _ _ _ _
      rw [RawSeries.geIntSeries_values]
      cases s1.values <;> cases s2.values <;> rfl)

def eqInt64SeriesRuleSound : RuleSoundness eqInt64SeriesImpl :=
  zipWithSeriesPrimSoundness .int64 .int64 .bool
    (raw := SeriesPrim.eqIntSeries)
    (proj := fun (x y : Int64) => decide (x = y))
    (raw_eq_zipWith := fun _ _ => rfl)
    (outDomain := fun _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ _ z _ => mem_boolCategoryDomain z)
    (rawSeries := RawSeries.eqIntSeries)
    (rawSeries_values := by
      intro d1 d2 sIn1 sIn2 s1 s2 _ _ _ _
      rw [RawSeries.eqIntSeries_values]
      cases s1.values <;> cases s2.values <;> rfl)

def neInt64SeriesRuleSound : RuleSoundness neInt64SeriesImpl :=
  zipWithSeriesPrimSoundness .int64 .int64 .bool
    (raw := SeriesPrim.neIntSeries)
    (proj := fun (x y : Int64) => decide (x ≠ y))
    (raw_eq_zipWith := fun _ _ => rfl)
    (outDomain := fun _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ _ z _ => mem_boolCategoryDomain z)
    (rawSeries := RawSeries.neIntSeries)
    (rawSeries_values := by
      intro d1 d2 sIn1 sIn2 s1 s2 _ _ _ _
      rw [RawSeries.neIntSeries_values]
      cases s1.values <;> cases s2.values <;> rfl)

def andBoolSeriesRuleSound : RuleSoundness andBoolSeriesImpl :=
  zipWithSeriesPrimSoundness .bool .bool .bool
    (raw := SeriesPrim.andBoolSeries)
    (proj := fun (x y : Bool) => x && y)
    (raw_eq_zipWith := fun _ _ => rfl)
    (outDomain := fun _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ _ z _ => mem_boolCategoryDomain z)
    (rawSeries := RawSeries.andBoolSeries)
    (rawSeries_values := by
      intro d1 d2 sIn1 sIn2 s1 s2 _ _ _ _
      rw [RawSeries.andBoolSeries_values]
      cases s1.values <;> cases s2.values <;> rfl)

def orBoolSeriesRuleSound : RuleSoundness orBoolSeriesImpl :=
  zipWithSeriesPrimSoundness .bool .bool .bool
    (raw := SeriesPrim.orBoolSeries)
    (proj := fun (x y : Bool) => x || y)
    (raw_eq_zipWith := fun _ _ => rfl)
    (outDomain := fun _ _ => boolCatSpec)
    (hdom := fun _ _ _ _ _ _ z _ => mem_boolCategoryDomain z)
    (rawSeries := RawSeries.orBoolSeries)
    (rawSeries_values := by
      intro d1 d2 sIn1 sIn2 s1 s2 _ _ _ _
      rw [RawSeries.orBoolSeries_values]
      cases s1.values <;> cases s2.values <;> rfl)

def clipInt64SeriesRuleSound : RuleSoundness clipInt64SeriesImpl :=
  mapSeriesWithPub2PrimSoundness .int64 .int64 Int64 Int64
    (guard := ClipInt64Guard)
    (err := .valueError)
    (raw := fun (lo hi : Int64) (xs : List Int64) =>
      SeriesPrim.clipInt64 lo hi xs)
    (proj := fun (lo hi : Int64) (n : Int64) =>
      if n < lo then lo else if hi < n then hi else n)
    (raw_eq_map := fun _ _ _ => rfl)
    (outDomain := fun lo hi h _ =>
      .intRange (.interval lo.toInt hi.toInt (Int64.le_iff_toInt_le.mp h)))
    (rawSeries := RawSeries.clipInt)
    (rawSeries_values := by
      intro lo hi d sIn s _ _
      rw [RawSeries.clipInt_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro lo hi d sIn s h_dom hcheck
      rw [RawSeries.clipInt_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)
    (hdom := by
      intro lo hi h _ xs _ _ y hy
      rcases List.mem_map.mp hy with ⟨x, _, rfl⟩
      have hbounds := SeriesPrim.clipInt64_toInt_mem_interval (n := x) h
      refine (IntDomain.contains_interval (Int64.le_iff_toInt_le.mp h)).mpr ?_
      exact hbounds)

def betweenInt64SeriesRuleSound : RuleSoundness betweenInt64SeriesImpl :=
  mapSeriesWithPub2PrimSoundness .int64 .bool Int64 Int64
    (guard := fun (lo hi : Int64) => lo ≤ hi)
    (err := .valueError)
    (raw := fun (lo hi : Int64) (xs : List Int64) =>
      xs.map (fun n => decide (lo ≤ n) && decide (n ≤ hi)))
    (proj := fun (lo hi : Int64) (n : Int64) => decide (lo ≤ n) && decide (n ≤ hi))
    (raw_eq_map := fun _ _ _ => rfl)
    (outDomain := fun _ _ _ _ => boolCatSpec)
    (rawSeries := RawSeries.betweenInt)
    (rawSeries_values := by
      intro lo hi d sIn s _ _
      rw [RawSeries.betweenInt_values]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro lo hi d sIn s h_dom hcheck
      rw [RawSeries.betweenInt_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;> rfl)
    (hdom := fun _ _ _ _ _ _ _ y _ => mem_boolCategoryDomain y)

def mapUInt64LabelsToFloat64SeriesRuleSound : RuleSoundness mapUInt64LabelsToFloat64SeriesImpl :=
  mapSeriesWithPubPrimSoundness .uint64 .float64 (List Float)
    (guard := FloatLabelsGuard)
    (err := .valueError)
    (raw := fun labels xs => xs.map (SeriesPrim.labelFloatBits labels))
    (proj := fun labels x => SeriesPrim.labelFloatBits labels x)
    (raw_eq_map := fun _ _ => rfl)
    (outDomain := fun labels hlabels _ =>
      .categorical { categories := labels.map floatBits, nodup := hlabels.nodup })
    (hdom := by
      intro labels hlabels _ xs _ y hy
      rcases List.mem_map.mp hy with ⟨x, _hx, rfl⟩
      exact SeriesPrim.labelFloatBits_mem x hlabels.nonempty)
    (hfin := by
      intro labels hlabels x _
      rcases List.mem_map.mp (SeriesPrim.labelFloatBits_mem x hlabels.nonempty) with ⟨f, hf, hfx⟩
      dsimp only [ValueKind.FiniteDenote]
      rw [← hfx]
      exact hlabels.finite f hf)
    (rawSeries := RawSeries.mapUInt64ToFloatLabels)
    (rawSeries_values := by
      intro labels d sIn s _ _
      rw [RawSeries.mapUInt64ToFloatLabels]
      cases s.values <;> rfl)
    (rawSeries_toRawValues := by
      intro labels d sIn s h_dom hcheck
      rw [RawSeries.mapUInt64ToFloatLabels]
      rw [show s.toRawValues =
          (ValueKind.uint64.payload s.values).map ValueKind.uint64.mkValue from
        ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;>
        simp [ValueKind.payload, RawSeriesValues.toUInt64List, RawSeriesValues.toRawValues,
          List.map_map, Function.comp_def, ValueKind.mkValue]
      all_goals rfl)

end PrivJail
