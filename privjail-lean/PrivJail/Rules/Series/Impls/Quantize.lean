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

import PrivJail.RuleHelpers.Quantize.Impls
import PrivJail.Rules.Series.Impls

namespace PrivJail

/-! ### `quantizeFloat64SeriesRule`: float column → integer waist

clip → `×2^k` → `astype(int64)` → **ℤ-side clamp** into the quantized
endpoints. The verified output interval comes entirely from the final
integer clamp — no propositional float reasoning anywhere. Downstream,
the existing Int64 sum machinery (with its `N·C ≤ Int64.max` checked
guard) applies unchanged. -/

/-- Guard for `quantizeFloat64SeriesRule`'s `Int`-facing wrapper: require
    `0 ≤ k` so `k.toNat = k.toNat` matches the Nat-indexed body, then
    delegate to the shared `QuantizeFloatGuard`. -/
@[python_unfold]
def QuantizeFloat64GuardInt (lo hi : Float) (k : ℤ) : Prop :=
  0 ≤ k ∧ QuantizeFloatGuard lo hi k.toNat

instance : ∀ lo hi k, Decidable (QuantizeFloat64GuardInt lo hi k) := fun lo hi k => by
  unfold QuantizeFloat64GuardInt; exact inferInstance

@[reducible] def quantizeFloat64SeriesImpl : RuleImpl [.privSeries, .pub Float, .pub Float, .pub ℤ] (.privSeries) :=
  mapSeriesWithPub3PrimImpl .float64 .int64 Float Float ℤ
    (guard := QuantizeFloat64GuardInt)
    (err := .valueError)
    (raw := fun (lo hi : Float) (k : ℤ) (xs : List UInt64) =>
      SeriesPrim.clipInt64 (quantizeBound k.toNat lo) (quantizeBound k.toNat hi)
        (SeriesPrim.floatViewToInt64
          (SeriesPrim.mulConstFloatView (ScalarPrim.natToFloat (2 ^ k.toNat))
            (SeriesPrim.clipFloatView lo hi (SeriesPrim.toFloatView xs)))))
    (outDomain := fun lo hi k h _ =>
      .intRange (.interval (quantizeBound k.toNat lo).toInt
        (quantizeBound k.toNat hi).toInt
        (Int64.le_iff_toInt_le.mp h.2.2)))
    (rawSeries := fun lo hi k =>
      RawSeries.quantizeFloat lo hi (ScalarPrim.natToFloat (2 ^ k.toNat))
        (quantizeBound k.toNat lo) (quantizeBound k.toNat hi))

end PrivJail
