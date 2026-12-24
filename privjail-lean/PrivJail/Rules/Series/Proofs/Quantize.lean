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

import PrivJail.Rules.Series.Proofs
import PrivJail.Rules.Series.Impls.Quantize

noncomputable section

namespace PrivJail

def quantizeFloat64SeriesRuleSound : RuleSoundness quantizeFloat64SeriesImpl :=
  mapSeriesWithPub3PrimSoundness .float64 .int64 Float Float ℤ
    (guard := QuantizeFloat64GuardInt)
    (err := .valueError)
    (raw := fun (lo hi : Float) (k : ℤ) (xs : List UInt64) =>
      SeriesPrim.clipInt64 (quantizeBound k.toNat lo) (quantizeBound k.toNat hi)
        (SeriesPrim.floatViewToInt64
          (SeriesPrim.mulConstFloatView (ScalarPrim.natToFloat (2 ^ k.toNat))
            (SeriesPrim.clipFloatView lo hi (SeriesPrim.toFloatView xs)))))
    (proj := fun (lo hi : Float) (k : ℤ) (b : UInt64) =>
      let clipped := SeriesPrim.clipFloatCell lo hi (floatOfBits b)
      let q : Int64 := Float.toInt64
        (clipped * ScalarPrim.natToFloat (2 ^ k.toNat))
      if q < quantizeBound k.toNat lo then quantizeBound k.toNat lo
      else if quantizeBound k.toNat hi < q then quantizeBound k.toNat hi else q)
    (raw_eq_map := by
      intro lo hi k xs
      simp only [SeriesPrim.toFloatView, SeriesPrim.clipFloatView,
        SeriesPrim.mulConstFloatView, SeriesPrim.floatViewToInt64,
        SeriesPrim.clipInt64, List.map_map, Function.comp_def]
      rfl)
    (outDomain := fun lo hi k h _ =>
      .intRange (.interval (quantizeBound k.toNat lo).toInt
        (quantizeBound k.toNat hi).toInt
        (Int64.le_iff_toInt_le.mp h.2.2)))
    (hdom := by
      intro lo hi k h _ xs _ y hy
      rcases List.mem_map.mp hy with ⟨x, _, rfl⟩
      let clipped := SeriesPrim.clipFloatCell lo hi (floatOfBits x)
      let q : Int64 := Float.toInt64
        (clipped * ScalarPrim.natToFloat (2 ^ k.toNat))
      have hbounds := SeriesPrim.clipInt64_toInt_mem_interval
        (n := q)
        h.2.2
      refine (IntDomain.contains_interval (Int64.le_iff_toInt_le.mp h.2.2)).mpr ?_
      exact hbounds)
    (rawSeries := fun lo hi k =>
      RawSeries.quantizeFloat lo hi (ScalarPrim.natToFloat (2 ^ k.toNat))
        (quantizeBound k.toNat lo) (quantizeBound k.toNat hi))
    (rawSeries_values := by
      intro lo hi k d sIn s _ _
      rw [RawSeries.quantizeFloat_values]
      cases s.values <;>
        simp [ValueKind.payload, ValueKind.mkColumn, RawSeriesValues.toFloat64List,
          SeriesPrim.toFloatView, SeriesPrim.clipFloatView,
          SeriesPrim.mulConstFloatView, SeriesPrim.floatViewToInt64,
          SeriesPrim.clipInt64, List.map_map, Function.comp_def]
      all_goals rfl)
    (rawSeries_toRawValues := by
      intro lo hi k d sIn s h_dom hcheck
      rw [RawSeries.quantizeFloat_toRawValues, RawSeries.toRawValues_eq]
      rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck]
      rw [ValueKind.map_liftProj_mkValue]
      cases s.values <;>
        simp [RawSeriesValues.toFloat64List, ValueKind.payload, List.map_map,
          Function.comp_def, SeriesPrim.toFloatView, SeriesPrim.clipFloatView,
          SeriesPrim.mulConstFloatView, SeriesPrim.floatViewToInt64,
          SeriesPrim.clipInt64]
      all_goals rfl)

end PrivJail
