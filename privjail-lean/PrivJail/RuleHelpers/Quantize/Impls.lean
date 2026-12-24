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

namespace PrivJail

/-- Guard for float Series clipping: ordered finite endpoints and the
    bit-round-trip facts required by the logical float representation. -/
@[python_unfold]
def ClipFloatGuard (lo hi : Float) : Prop :=
  lo ≤ hi ∧
    Float.isFinite (floatOfBits (floatBits lo)) = true ∧
    Float.isFinite (floatOfBits (floatBits hi)) = true ∧
    lo ≤ floatOfBits (floatBits lo) ∧
    floatOfBits (floatBits lo) ≤ hi ∧
    lo ≤ floatOfBits (floatBits hi) ∧
    floatOfBits (floatBits hi) ≤ hi

instance : ∀ lo hi, Decidable (ClipFloatGuard lo hi) := fun lo hi => by
  unfold ClipFloatGuard; exact inferInstance

/-- Quantized image of a bound endpoint under the scale and truncate steps. -/
@[python_unfold]
def quantizeBound (k : ℕ) (v : Float) : Int64 :=
  ScalarPrim.floatToInt64 (v * ScalarPrim.natToFloat (2 ^ k))

/-- Finite ordered float bounds with a nonempty quantized interval. -/
@[python_unfold]
def QuantizeFloatGuard (lo hi : Float) (k : ℕ) : Prop :=
  ClipFloatGuard lo hi ∧ quantizeBound k lo ≤ quantizeBound k hi

instance : ∀ lo hi k, Decidable (QuantizeFloatGuard lo hi k) := fun lo hi k => by
  unfold QuantizeFloatGuard; exact inferInstance

/-- Integer magnitude used by the automatic quantization scale budget. -/
@[python_helper]
def floatCeilMagNat (B : Float) : ℕ :=
  let c := (ScalarPrim.floatToInt64 (ScalarPrim.floatCeil
    (ScalarPrim.floatAbs B))).toInt.toNat
  if c = 0 then 1 else c

/-- Largest `k` satisfying `base * 2^(w*k) ≤ 2^cap`. -/
@[python_helper]
def budgetK (cap : ℕ) (base : ℕ) (w : ℕ) : ℕ :=
  let bl := ScalarPrim.natBitLength base
  if cap ≤ bl then 0 else (cap - bl) / w

/-- Select a public dyadic scale within descale and norm budgets. -/
@[python_helper]
def quantizeAutoK (B : Float) (n : ℕ) (D : ℕ)
    (l1? : Option Float) (l2? : Option Float) : ℕ :=
  let c := floatCeilMagNat B
  let k := budgetK 52 (n * c) 1
  let k := match l1? with
    | some C1 =>
        min k (min (budgetK 62 (D * c) 1)
                   (budgetK 62 (c * floatCeilMagNat C1) 2))
    | none => k
  let k := match l2? with
    | some C2 =>
        min k (min (budgetK 62 (D * c * c) 2)
                   (budgetK 62 (c * floatCeilMagNat C2) 2))
    | none => k
  k

/-- Preconditions for the float-to-Int64 conversion in quantization. -/
@[python_unfold]
def QuantizeCastGuard (lo hi : Float) (k : ℕ) : Prop :=
  Float.isFinite
    (lo * ScalarPrim.natToFloat (2 ^ k)) = true ∧
  Float.isFinite
    (hi * ScalarPrim.natToFloat (2 ^ k)) = true ∧
  ScalarPrim.floatNeg (4611686018427387904.0 : Float)
    ≤ lo * ScalarPrim.natToFloat (2 ^ k) ∧
  hi * ScalarPrim.natToFloat (2 ^ k)
    ≤ (4611686018427387904.0 : Float)

instance : ∀ lo hi k, Decidable (QuantizeCastGuard lo hi k) := fun lo hi k => by
  unfold QuantizeCastGuard; exact inferInstance

end PrivJail
