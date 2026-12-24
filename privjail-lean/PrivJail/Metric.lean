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

/-
  PrivJail Formalization — Metric (structure, not class)

  Metric is a value, not a typeclass. Same type can have multiple metrics
  (e.g., List ℤ with LCS distance vs L1 distance).
-/
import Mathlib.Data.Nat.Order.Lemmas

universe u

/-- A metric on type α with ℕ-valued distance. -/
structure Metric (α : Type u) where
  dist : α → α → ℕ
  dist_self (x : α) : dist x x = 0
  dist_symm (x y : α) : dist x y = dist y x
  dist_triangle (x y z : α) : dist x z ≤ dist x y + dist y z

/-- Standard metric on ℕ: |x - y| -/
def Metric.nat : Metric ℕ where
  dist x y := if x ≥ y then x - y else y - x
  dist_self x := by simp [ge_iff_le]
  dist_symm x y := by split_ifs <;> omega
  dist_triangle x y z := by split_ifs <;> omega

/-- Standard metric on ℤ: |x - y|.natAbs -/
def Metric.int : Metric ℤ where
  dist x y := (x - y).natAbs
  dist_self x := by simp
  dist_symm x y := by rw [show x - y = -(y - x) from by omega, Int.natAbs_neg]
  dist_triangle x y z := by
    have h := Int.natAbs_add_le (x - y) (y - z)
    rwa [show (x - y) + (y - z) = x - z from by omega] at h

theorem Metric.dist_to_fixed_le {α : Type u} (m : Metric α) (x y z : α) :
    Metric.nat.dist (m.dist x z) (m.dist y z) ≤ m.dist x y := by
  dsimp [Metric.nat]
  by_cases h : m.dist x z ≥ m.dist y z
  · rw [if_pos h]
    have htri := m.dist_triangle x y z
    omega
  · rw [if_neg h]
    have htri := m.dist_triangle y x z
    rw [m.dist_symm y x] at htri
    omega

theorem Metric.int_dist_natCast_eq_nat (x y : ℕ) :
    Metric.int.dist (x : ℤ) (y : ℤ) = Metric.nat.dist x y := by
  dsimp [Metric.int, Metric.nat]
  by_cases h : x ≥ y
  · rw [if_pos h]
    rw [show ((x : ℤ) - (y : ℤ)).natAbs = x - y from by
      rw [← Int.ofNat_sub h]; exact Int.natAbs_natCast _]
  · rw [if_neg h]
    rw [show (x : ℤ) - (y : ℤ) = -((y : ℤ) - (x : ℤ)) by omega,
        Int.natAbs_neg]
    rw [show ((y : ℤ) - (x : ℤ)).natAbs = y - x from by
      rw [← Int.ofNat_sub (Nat.le_of_not_ge h)]; exact Int.natAbs_natCast _]

/-! ### IsBounded -/

/-- f has sensitivity at most d w.r.t. input metric mDB and output metric mα. -/
def IsBounded {DB : Type u} {α : Type v}
    (mDB : Metric DB) (mα : Metric α) (f : DB → α) (d : ℕ) : Prop :=
  ∀ D D' : DB, mDB.dist D D' ≤ 1 → mα.dist (f D) (f D') ≤ d

/-! ### FilterNonexp -/

/-- A `Metric` on `List σ` is **filter-nonexpansive** when keeping the same
    `List.filter` predicate-indexed subsequence on both related lists does
    not increase distance:

    ```
    ∀ p, m.dist (xs.filter p) (ys.filter p) ≤ m.dist xs ys
    ```

    This is a closure property of the metric itself — keeping a common
    subset of the canonical source records cannot grow the source distance.
    It is metric structure, not an operation-specific fact about any
    particular consumer; any consumer that derives outputs by retaining a
    source-indexed subset of records can rely on it. -/
def Metric.FilterNonexp {σ : Type u} (m : Metric (List σ)) : Prop :=
  ∀ (p : σ → Bool) (xs ys : List σ),
    m.dist (xs.filter p) (ys.filter p) ≤ m.dist xs ys
