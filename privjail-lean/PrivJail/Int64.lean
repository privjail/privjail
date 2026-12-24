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

import Mathlib.Data.Int.Notation

/-! Generic exactness lemmas for Lean's fixed-width signed integer bridge. -/

namespace PrivJail

theorem Int64.toInt_ofInt_of_in_range {n : ℤ}
    (hlo : Int64.minValue.toInt ≤ n) (hhi : n ≤ Int64.maxValue.toInt) :
    (Int64.ofInt n).toInt = n := by
  rw [Int64.toInt_ofInt]
  apply Int.bmod_eq_of_le
  · have hsize : (-((Int64.size : ℤ) / 2)) = -2 ^ 63 := by decide
    rw [hsize]
    rw [Int64.toInt_minValue] at hlo
    exact hlo
  · have hsize : (((Int64.size : ℤ) + 1) / 2) = 2 ^ 63 := by decide
    rw [hsize]
    rw [Int64.toInt_maxValue] at hhi
    omega

theorem Int64.toInt_ofInt_of_natAbs_le {n : ℤ}
    (h : n.natAbs ≤ Int64.maxValue.toInt.natAbs) :
    (Int64.ofInt n).toInt = n := by
  apply Int64.toInt_ofInt_of_in_range
  · have hmax : Int64.maxValue.toInt = 2^63 - 1 := by decide
    have hmin : Int64.minValue.toInt = -(2^63) := by decide
    rw [hmin]
    rw [hmax] at h
    omega
  · have hmax : Int64.maxValue.toInt = 2^63 - 1 := by decide
    rw [hmax] at h ⊢
    omega

theorem Int64.toInt_add_of_in_range {x k : Int64}
    (hlo : Int64.minValue.toInt ≤ x.toInt + k.toInt)
    (hhi : x.toInt + k.toInt ≤ Int64.maxValue.toInt) :
    (x + k).toInt = x.toInt + k.toInt := by
  have hwrap : Int64.ofInt (x.toInt + k.toInt) = x + k := by
    simp [Int64.ofInt_add]
  rw [← hwrap]
  exact Int64.toInt_ofInt_of_in_range hlo hhi

theorem Int64.toInt_sub_of_in_range {x k : Int64}
    (hlo : Int64.minValue.toInt ≤ x.toInt - k.toInt)
    (hhi : x.toInt - k.toInt ≤ Int64.maxValue.toInt) :
    (x - k).toInt = x.toInt - k.toInt := by
  have hwrap : Int64.ofInt (x.toInt - k.toInt) = x - k := by
    simp [Int64.ofInt_sub]
  rw [← hwrap]
  exact Int64.toInt_ofInt_of_in_range hlo hhi

theorem Int64.toInt_mul_of_in_range {x k : Int64}
    (hlo : Int64.minValue.toInt ≤ x.toInt * k.toInt)
    (hhi : x.toInt * k.toInt ≤ Int64.maxValue.toInt) :
    (x * k).toInt = x.toInt * k.toInt := by
  have hwrap : Int64.ofInt (x.toInt * k.toInt) = x * k := by
    simp [Int64.ofInt_mul]
  rw [← hwrap]
  exact Int64.toInt_ofInt_of_in_range hlo hhi

end PrivJail
