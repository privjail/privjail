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

import PrivJail.Extractor.Attributes

/-! # `PrivShape`: privacy-annotated runtime ndarray shape

A `PrivShape` is a list of `PrivDim` axes (`fixed n` or `record`) used
by the PrivJail rule layer to track which axis of a private ndarray
carries the record/privacy dimension. It is separate from the raw
ndarray shape so the raw data carrier remains independent of privacy
semantics. -/

namespace PrivJail

/-- A single dimension in a privacy-annotated shape. -/
inductive PrivDim where
  /-- A fixed (non-privacy) axis with known size. -/
  | fixed (n : Nat)
  /-- The privacy record axis (exactly one per private ndarray). -/
  | record
deriving DecidableEq, Repr

attribute [python_ctor "shapeFixed" "n"] PrivDim.fixed
-- The extractor represents this constructor with the runtime name `record`.
attribute [python_ctor "record"]         PrivDim.record
attribute [python_structural_eq] PrivDim

/-- Privacy-annotated shape: a list of `PrivDim` describing each axis. -/
abbrev PrivShape := List PrivDim

/-- The concrete size of a dimension, treating `record` as a given `n`. -/
def PrivDim.size (n : Nat) : PrivDim → Nat
  | .fixed k => k
  | .record => n

/-- Extract the concrete shape from a `PrivShape`, using `n` for the
    record axis. -/
def PrivShape.toShape (ps : PrivShape) (n : Nat) : List Nat :=
  ps.map (PrivDim.size n)

/-- A `PrivShape` has exactly one record axis. -/
def hasOneRecordAxis : PrivShape → Prop
  | [] => False
  | .record :: rest => rest.all (· matches .fixed _)
  | .fixed _ :: rest => hasOneRecordAxis rest

instance : Decidable (hasOneRecordAxis ([] : PrivShape)) := isFalse id
instance {rest : PrivShape} [inst : Decidable (rest.all (· matches .fixed _))] :
    Decidable (hasOneRecordAxis (.record :: rest)) := inst
instance {n : Nat} {rest : PrivShape} [inst : Decidable (hasOneRecordAxis rest)] :
    Decidable (hasOneRecordAxis (.fixed n :: rest)) := inst

/-- Index of the record axis in a `PrivShape`, if it exists. -/
def recordAxisIdx : PrivShape → Option Nat
  | [] => none
  | .record :: _ => some 0
  | .fixed _ :: rest => (recordAxisIdx rest).map (· + 1)

/-- The fixed payload shape: all axis sizes with the record axis removed. -/
def payloadShape (ps : PrivShape) : List Nat :=
  ps.filterMap fun
    | .fixed k => some k
    | .record => none

/-- Number of records: the size of the runtime axis corresponding to `record`. -/
def recordCount (ps : PrivShape) (runtimeShape : List Nat) : Nat :=
  match ps, runtimeShape with
  | .record :: _, n :: _ => n
  | .fixed _ :: ps', _ :: ns' => recordCount ps' ns'
  | _, _ => 0

/-! ### MetadataComponent.ShapeValid: PrivShape ↔ runtime shape consistency -/

/-- A `PrivShape` is consistent with a concrete runtime shape:
    same rank, and each `fixed k` axis has runtime size `k`. -/
def shapeValid : PrivShape → List Nat → Prop
  | [], [] => True
  | .fixed k :: ps, n :: ns => k = n ∧ shapeValid ps ns
  | .record :: ps, _ :: ns => shapeValid ps ns
  | _, _ => False

/-- Term-mode Decidable instance for shapeValid (avoids List.rec
    codegen failure of the tactic-based version). -/
def decidableShapeValid : ∀ ps ns, Decidable (shapeValid ps ns)
  | [], [] => isTrue trivial
  | [], _ :: _ => isFalse id
  | .record :: _, [] => isFalse id
  | .fixed _ :: _, [] => isFalse id
  | .record :: ps, _ :: ns => decidableShapeValid ps ns
  | .fixed k :: ps, n :: ns =>
      if hk : k = n then
        match decidableShapeValid ps ns with
        | isTrue h => isTrue ⟨hk, h⟩
        | isFalse h => isFalse (fun ⟨_, hr⟩ => h hr)
      else isFalse (fun ⟨hk', _⟩ => hk hk')

instance (ps : PrivShape) (ns : List Nat) : Decidable (shapeValid ps ns) :=
  decidableShapeValid ps ns

/-- shapeValid is preserved by swapping the two outermost dims. -/
theorem shapeValid_swap {d₁ d₂ : PrivDim} {rest : PrivShape}
    {m n : Nat} {restShape : List Nat}
    (h : shapeValid (d₁ :: d₂ :: rest) (m :: n :: restShape)) :
    shapeValid (d₂ :: d₁ :: rest) (n :: m :: restShape) := by
  cases d₁ <;> cases d₂ <;> simp [shapeValid] at h ⊢
  · exact ⟨h.2.1, h.1, h.2.2⟩
  · exact ⟨h.1, h.2⟩
  · exact ⟨h.1, h.2⟩
  · exact h

/-- hasOneRecordAxis is preserved by swapping the two outermost dims. -/
theorem hasOneRecordAxis_swap {d₁ d₂ : PrivDim} {rest : PrivShape}
    (h : hasOneRecordAxis (d₁ :: d₂ :: rest)) :
    hasOneRecordAxis (d₂ :: d₁ :: rest) := by
  cases d₁ <;> cases d₂ <;> simp_all [hasOneRecordAxis]

/-- All-fixed pshape pins the runtime shape uniquely. -/
theorem shapeValid_all_fixed_eq :
    ∀ (ps : PrivShape) {sh1 sh2 : List Nat},
      ps.all (· matches .fixed _) →
      shapeValid ps sh1 → shapeValid ps sh2 → sh1 = sh2
  | [], sh1, sh2, _, h1, h2 => by
      cases sh1 with
      | nil => cases sh2 with | nil => rfl | cons _ _ => exact h2.elim
      | cons _ _ => exact h1.elim
  | .record :: _, _, _, hall, _, _ => by
      simp only [List.all_cons, Bool.and_eq_true] at hall
      exact absurd hall.1 (by decide)
  | .fixed n :: ps', sh1, sh2, hall, h1, h2 => by
      have hall' : ps'.all (· matches .fixed _) := by
        simp only [List.all_cons, Bool.and_eq_true] at hall
        exact hall.2
      cases sh1 with
      | nil => exact h1.elim
      | cons n1 ns1 =>
          cases sh2 with
          | nil => exact h2.elim
          | cons n2 ns2 =>
              obtain ⟨hk1, hps1⟩ := h1
              obtain ⟨hk2, hps2⟩ := h2
              have hns := shapeValid_all_fixed_eq ps' hall' hps1 hps2
              subst hns; rw [← hk1, hk2]

/-- All-fixed pshape pinned by `shapeValid` equals the runtime shape
    mapped through `.fixed`. Used by reshape soundness proofs. -/
theorem shapeValid_all_fixed_eq_map_fixed :
    ∀ {ps : PrivShape} {sh : List Nat},
      ps.all (· matches .fixed _) →
      shapeValid ps sh →
      ps = sh.map PrivDim.fixed := by
  intro ps
  induction ps with
  | nil =>
      intro sh _ h
      cases sh with
      | nil => rfl
      | cons _ _ => exact h.elim
  | cons d rest ih =>
      cases d with
      | record =>
          intro _ hall _
          simp only [List.all_cons, Bool.and_eq_true] at hall
          exact absurd hall.1 (by decide)
      | fixed k =>
          intro sh hall h
          have hall' : rest.all (· matches .fixed _) := by
            simp only [List.all_cons, Bool.and_eq_true] at hall
            exact hall.2
          cases sh with
          | nil => exact h.elim
          | cons n ns =>
              obtain ⟨hk, hrest⟩ := h
              have hns := ih hall' hrest
              show (PrivDim.fixed k) :: rest = (n :: ns).map PrivDim.fixed
              rw [hk, hns]
              rfl

/-- Two valid shapes against the same pshape with exactly one record
    axis and equal record-axis count are equal: fixed axes are pinned
    by `shapeValid`, the single record axis is pinned by `recordCount`.
    Used in binary cellwise rules' bound_sound / align_sound to derive
    runtime shape equality from `SourceAlignInv`-derived record-count
    equality without a runtime shape check. -/
theorem shapeValid_unique_record_axis_eq :
    ∀ (ps : PrivShape) {sh1 sh2 : List Nat},
      hasOneRecordAxis ps →
      shapeValid ps sh1 → shapeValid ps sh2 →
      recordCount ps sh1 = recordCount ps sh2 → sh1 = sh2
  | [], _, _, h, _, _, _ => h.elim
  | .fixed n :: ps', sh1, sh2, hone, h1, h2, hrec => by
      have hone' : hasOneRecordAxis ps' := hone
      cases sh1 with
      | nil => exact h1.elim
      | cons n1 ns1 =>
          cases sh2 with
          | nil => exact h2.elim
          | cons n2 ns2 =>
              obtain ⟨hk1, hps1⟩ := h1
              obtain ⟨hk2, hps2⟩ := h2
              simp only [recordCount] at hrec
              have hns := shapeValid_unique_record_axis_eq ps' hone' hps1 hps2 hrec
              subst hns; rw [← hk1, hk2]
  | .record :: ps', sh1, sh2, hone, h1, h2, hrec => by
      have hall : ps'.all (· matches .fixed _) := hone
      cases sh1 with
      | nil => exact h1.elim
      | cons n1 ns1 =>
          cases sh2 with
          | nil => exact h2.elim
          | cons n2 ns2 =>
              have hps1 : shapeValid ps' ns1 := h1
              have hps2 : shapeValid ps' ns2 := h2
              simp only [recordCount] at hrec
              have hns := shapeValid_all_fixed_eq ps' hall hps1 hps2
              subst hns; rw [hrec]

end PrivJail
