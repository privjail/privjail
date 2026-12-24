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
  PrivJail Formalization — List Metric (LCS distance)

  LCS distance = minimum number of insert/delete operations.
  Defined via EditStep/EditPath. All properties proved.
-/
import PrivJail.Metric
import PrivJail.Numeric
import PrivJail.Extractor.Attributes
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Algebra.Order.Group.MinMax

universe u

variable {α : Type u}

/-! ### EditStep / EditPath -/

inductive EditStep : List α → List α → Prop where
  | ins (pre : List α) (x : α) (suf : List α) :
      EditStep (pre ++ suf) (pre ++ [x] ++ suf)
  | del (pre : List α) (x : α) (suf : List α) :
      EditStep (pre ++ [x] ++ suf) (pre ++ suf)

theorem EditStep.symm {l₁ l₂ : List α} (h : EditStep l₁ l₂) : EditStep l₂ l₁ := by
  cases h with
  | ins pre x suf => exact .del pre x suf
  | del pre x suf => exact .ins pre x suf

theorem EditStep.length_diff {l₁ l₂ : List α} (h : EditStep l₁ l₂) :
    (l₁.length : ℤ) - l₂.length = 1 ∨ (l₁.length : ℤ) - l₂.length = -1 := by
  cases h with
  | ins pre x suf => right; simp [List.length_append]
  | del pre x suf => left; simp [List.length_append]

/-- map preserves EditStep. -/
theorem EditStep.map {β : Type*} (f : α → β) {l₁ l₂ : List α}
    (h : EditStep l₁ l₂) : EditStep (l₁.map f) (l₂.map f) := by
  cases h with
  | ins pre x suf =>
    simp only [List.map_append, List.map_cons, List.map_nil]
    exact .ins (pre.map f) (f x) (suf.map f)
  | del pre x suf =>
    simp only [List.map_append, List.map_cons, List.map_nil]
    exact .del (pre.map f) (f x) (suf.map f)

inductive EditPath : List α → List α → ℕ → Prop where
  | refl (l : List α) : EditPath l l 0
  | step {l₁ l₂ l₃ : List α} {n : ℕ} :
      EditStep l₁ l₂ → EditPath l₂ l₃ n → EditPath l₁ l₃ (n + 1)

theorem EditPath.append {l₁ l₂ l₃ : List α} {m n : ℕ}
    (h₁ : EditPath l₁ l₂ m) (h₂ : EditPath l₂ l₃ n) :
    EditPath l₁ l₃ (m + n) := by
  induction h₁ with
  | refl => simp; exact h₂
  | step hs _ ih =>
    have h := EditPath.step hs (ih h₂)
    convert h using 1; omega

theorem EditPath.reverse {l₁ l₂ : List α} {n : ℕ}
    (h : EditPath l₁ l₂ n) : EditPath l₂ l₁ n := by
  induction h with
  | refl => exact .refl _
  | step hs _ ih =>
    have := ih.append (.step hs.symm (.refl _))
    simpa using this

private theorem path_to_nil : (l : List α) → EditPath l [] l.length
  | [] => .refl []
  | a :: as => by
    have : EditStep (a :: as) as := by
      have h := EditStep.del [] a as; simpa using h
    have := EditPath.step this (path_to_nil as)
    simpa [List.length_cons] using this

theorem EditPath.exists_path (l₁ l₂ : List α) :
    EditPath l₁ l₂ (l₁.length + l₂.length) :=
  (path_to_nil l₁).append (path_to_nil l₂).reverse

theorem EditPath.length_bound {l₁ l₂ : List α} {n : ℕ}
    (h : EditPath l₁ l₂ n) :
    Metric.nat.dist l₁.length l₂.length ≤ n := by
  induction h with
  | refl =>
    simp only [Metric.nat]
    split_ifs <;> omega
  | step hs _ ih =>
    simp only [Metric.nat] at ih ⊢
    have hd := hs.length_diff
    split_ifs at ih ⊢ <;> (cases hd with | inl h => omega | inr h => omega)

/-- map preserves EditPath. -/
theorem EditPath.map {β : Type*} (f : α → β) {l₁ l₂ : List α} {n : ℕ}
    (h : EditPath l₁ l₂ n) : EditPath (l₁.map f) (l₂.map f) n := by
  induction h with
  | refl => exact .refl _
  | step hs _ ih => exact .step (hs.map f) ih

/-- Prepending a fixed element preserves a single edit step. -/
theorem EditStep.cons_left (a : α) {l₁ l₂ : List α}
    (h : EditStep l₁ l₂) : EditStep (a :: l₁) (a :: l₂) := by
  cases h with
  | ins pre x suf =>
      have e₁ : (a :: pre) ++ suf = a :: (pre ++ suf) := by simp
      have e₂ : (a :: pre) ++ [x] ++ suf = a :: (pre ++ [x] ++ suf) := by simp
      have := EditStep.ins (a :: pre) x suf
      rw [e₁, e₂] at this
      exact this
  | del pre x suf =>
      have e₁ : (a :: pre) ++ [x] ++ suf = a :: (pre ++ [x] ++ suf) := by simp
      have e₂ : (a :: pre) ++ suf = a :: (pre ++ suf) := by simp
      have := EditStep.del (a :: pre) x suf
      rw [e₁, e₂] at this
      exact this

/-- Prefixing a fixed list preserves a single edit step. -/
theorem EditStep.append_left (pre : List α) {l₁ l₂ : List α}
    (h : EditStep l₁ l₂) : EditStep (pre ++ l₁) (pre ++ l₂) := by
  cases h with
  | ins pre₀ x suf =>
      simpa [List.append_assoc] using EditStep.ins (pre ++ pre₀) x suf
  | del pre₀ x suf =>
      simpa [List.append_assoc] using EditStep.del (pre ++ pre₀) x suf

/-- Suffixing a fixed list preserves a single edit step. -/
theorem EditStep.append_right (suf₀ : List α) {l₁ l₂ : List α}
    (h : EditStep l₁ l₂) : EditStep (l₁ ++ suf₀) (l₂ ++ suf₀) := by
  cases h with
  | ins pre x suf =>
      simpa [List.append_assoc] using EditStep.ins pre x (suf ++ suf₀)
  | del pre x suf =>
      simpa [List.append_assoc] using EditStep.del pre x (suf ++ suf₀)

/-- Prepending a fixed element preserves an edit path. -/
theorem EditPath.cons_left (a : α) :
    {l₁ l₂ : List α} → {n : ℕ} → EditPath l₁ l₂ n → EditPath (a :: l₁) (a :: l₂) n
  | _, _, _, .refl _ => .refl _
  | _, _, _, .step hs hp => .step (hs.cons_left a) (EditPath.cons_left a hp)

/-- Prefixing a fixed list preserves an edit path. -/
theorem EditPath.append_left (pre : List α) :
    {l₁ l₂ : List α} → {n : ℕ} → EditPath l₁ l₂ n → EditPath (pre ++ l₁) (pre ++ l₂) n
  | _, _, _, .refl _ => .refl _
  | _, _, _, .step hs hp => .step (hs.append_left pre) (EditPath.append_left pre hp)

/-- Suffixing a fixed list preserves an edit path. -/
theorem EditPath.append_right (suf : List α) :
    {l₁ l₂ : List α} → {n : ℕ} → EditPath l₁ l₂ n → EditPath (l₁ ++ suf) (l₂ ++ suf) n
  | _, _, _, .refl _ => .refl _
  | _, _, _, .step hs hp => .step (hs.append_right suf) (EditPath.append_right suf hp)

/-- Reversing both sides preserves a single edit step. -/
theorem EditStep.reverse_lists {l₁ l₂ : List α}
    (h : EditStep l₁ l₂) : EditStep l₁.reverse l₂.reverse := by
  cases h with
  | ins pre x suf =>
      simpa [List.reverse_append, List.singleton_append] using
        (EditStep.ins (suf.reverse) x (pre.reverse))
  | del pre x suf =>
      simpa [List.reverse_append, List.singleton_append] using
        (EditStep.del (suf.reverse) x (pre.reverse))

/-- Reversing both sides preserves edit path length. -/
theorem EditPath.reverse_lists :
    {l₁ l₂ : List α} → {n : ℕ} → EditPath l₁ l₂ n → EditPath l₁.reverse l₂.reverse n
  | _, _, _, .refl _ => .refl _
  | _, _, _, .step hs hp => .step hs.reverse_lists (EditPath.reverse_lists hp)

private theorem take_succ_to_take_path (k : ℕ) :
    (xs : List α) → ∃ m, m ≤ 1 ∧ EditPath (xs.take (k + 1)) (xs.take k) m
  | [] => by
      cases k <;> exact ⟨0, by omega, by exact EditPath.refl []⟩
  | x :: xs => by
      cases k with
      | zero =>
          refine ⟨1, by omega, ?_⟩
          simpa using (EditPath.step (EditStep.del [] x []) (EditPath.refl []))
      | succ k =>
          obtain ⟨m, hm, hpath⟩ := take_succ_to_take_path k xs
          exact ⟨m, hm, by simpa using hpath.cons_left x⟩

private theorem editStep_ins_take_path (k : ℕ) (pre : List α) (x : α) (suf : List α) :
    ∃ m, m ≤ 2 ∧ EditPath ((pre ++ suf).take k) ((pre ++ [x] ++ suf).take k) m := by
  induction pre generalizing k with
  | nil =>
      cases k with
      | zero => exact ⟨0, by omega, by exact EditPath.refl []⟩
      | succ k =>
          obtain ⟨m, hm, hpath⟩ := take_succ_to_take_path k suf
          let hstep : EditStep (suf.take k) (x :: suf.take k) := by
            simpa using (EditStep.ins [] x (suf.take k))
          refine ⟨m + 1, by omega, ?_⟩
          simpa [List.singleton_append] using hpath.append (.step hstep (.refl _))
  | cons a pre ih =>
      cases k with
      | zero => exact ⟨0, by omega, by exact EditPath.refl []⟩
      | succ k =>
          obtain ⟨m, hm, hpath⟩ := ih k
          exact ⟨m, hm, by simpa using hpath.cons_left a⟩

private theorem EditStep.take_path {l₁ l₂ : List α} (h : EditStep l₁ l₂) (k : ℕ) :
    ∃ m, m ≤ 2 ∧ EditPath (l₁.take k) (l₂.take k) m := by
  cases h with
  | ins pre x suf => exact editStep_ins_take_path k pre x suf
  | del pre x suf =>
      obtain ⟨m, hm, hpath⟩ := editStep_ins_take_path k pre x suf
      exact ⟨m, hm, hpath.reverse⟩

private theorem EditPath.take_aux (k : ℕ) :
    {l₁ l₂ : List α} → {n : ℕ} → EditPath l₁ l₂ n →
      ∃ m, m ≤ 2 * n ∧ EditPath (l₁.take k) (l₂.take k) m
  | _, _, _, .refl _ => ⟨0, by omega, by exact EditPath.refl _⟩
  | _, _, _, .step hs hp => by
      obtain ⟨m₁, hm₁, h₁⟩ := hs.take_path k
      obtain ⟨m₂, hm₂, h₂⟩ := EditPath.take_aux k hp
      exact ⟨m₁ + m₂, by omega, h₁.append h₂⟩

/-! ### LCS distance -/

private theorem exists_edit_path (l₁ l₂ : List α) :
    ∃ n, EditPath l₁ l₂ n :=
  ⟨_, EditPath.exists_path l₁ l₂⟩

noncomputable def lcsDist (l₁ l₂ : List α) : ℕ :=
  @Nat.find (EditPath l₁ l₂) (Classical.decPred _) (exists_edit_path l₁ l₂)

theorem lcsDist_spec (l₁ l₂ : List α) :
    EditPath l₁ l₂ (lcsDist l₁ l₂) :=
  @Nat.find_spec (EditPath l₁ l₂) (Classical.decPred _) (exists_edit_path l₁ l₂)

theorem EditPath.lcsDist_le {l₁ l₂ : List α} {n : ℕ}
    (h : EditPath l₁ l₂ n) : lcsDist l₁ l₂ ≤ n :=
  @Nat.find_min' (EditPath l₁ l₂) (Classical.decPred _) (exists_edit_path l₁ l₂) n h

private theorem lcsDist_le {l₁ l₂ : List α} {n : ℕ}
    (h : EditPath l₁ l₂ n) : lcsDist l₁ l₂ ≤ n :=
  EditPath.lcsDist_le h

/-! ### LCS Metric value -/

/-- Computable runtime stub for `Metric.lcs`. Returns 0 for all pairs.
    Used only as a code-generation target for `@[implemented_by]` — the
    `Metric.lcs` value is noncomputable since `lcsDist` uses `Nat.find`
    over a non-decidable predicate; this stub lets downstream `def`s
    typed with `Metric.lcs` (e.g. `DBProgram` instances) still compile. -/
def Metric.lcsImpl : Metric (List α) where
  dist _ _ := 0
  dist_self _ := rfl
  dist_symm _ _ := rfl
  dist_triangle _ _ _ := Nat.zero_le _

/-- LCS metric on lists (edit distance). -/
@[implemented_by Metric.lcsImpl]
noncomputable def Metric.lcs : Metric (List α) where
  dist := lcsDist
  dist_self l := Nat.le_zero.mp (lcsDist_le (.refl l))
  dist_symm l₁ l₂ := Nat.le_antisymm
    (lcsDist_le (lcsDist_spec l₂ l₁).reverse)
    (lcsDist_le (lcsDist_spec l₁ l₂).reverse)
  dist_triangle l₁ l₂ l₃ :=
    lcsDist_le ((lcsDist_spec l₁ l₂).append (lcsDist_spec l₂ l₃))

/-- map does not increase LCS distance. -/
theorem lcsDist_map_le {β : Type*} (f : α → β) (l₁ l₂ : List α) :
    lcsDist (l₁.map f) (l₂.map f) ≤ lcsDist l₁ l₂ :=
  lcsDist_le ((lcsDist_spec l₁ l₂).map f)

/-- Taking a public prefix is 2-Lipschitz under LCS edit distance.

One insertion before the truncation boundary can replace the last retained
element, which costs two insert/delete edits after truncation. -/
theorem lcsDist_take_le_two (k : ℕ) (l₁ l₂ : List α) :
    lcsDist (l₁.take k) (l₂.take k) ≤ 2 * lcsDist l₁ l₂ := by
  obtain ⟨m, hm, hpath⟩ := (lcsDist_spec l₁ l₂).take_aux k
  exact le_trans (lcsDist_le hpath) hm

/-- Reversing both sides does not increase LCS edit distance. -/
theorem lcsDist_reverse_le (l₁ l₂ : List α) :
    lcsDist l₁.reverse l₂.reverse ≤ lcsDist l₁ l₂ :=
  lcsDist_le ((lcsDist_spec l₁ l₂).reverse_lists)

/-- Taking a public suffix is 2-Lipschitz under LCS edit distance. -/
theorem lcsDist_tail_le_two (k : ℕ) (l₁ l₂ : List α) :
    lcsDist ((l₁.reverse.take k).reverse) ((l₂.reverse.take k).reverse)
      ≤ 2 * lcsDist l₁ l₂ := by
  refine Nat.le_trans (lcsDist_reverse_le _ _) ?_
  refine Nat.le_trans (lcsDist_take_le_two k l₁.reverse l₂.reverse) ?_
  exact Nat.mul_le_mul_left 2 (lcsDist_reverse_le l₁ l₂)

/-! ### InsertOne -/

inductive InsertOne : List α → List α → Prop where
  | mk (pre : List α) (x : α) (suf : List α) :
      InsertOne (pre ++ suf) (pre ++ [x] ++ suf)

theorem InsertOne.dist_le {l₁ l₂ : List α} (h : InsertOne l₁ l₂) :
    Metric.lcs.dist l₁ l₂ ≤ 1 := by
  cases h with | mk pre x suf =>
    exact lcsDist_le (.step (.ins pre x suf) (.refl _))

theorem InsertOne.length_eq {l₁ l₂ : List α} (h : InsertOne l₁ l₂) :
    l₂.length = l₁.length + 1 := by
  cases h with | mk pre x suf => simp [List.length_append]; omega

theorem InsertOne.map {β : Type*} (f : α → β) {l₁ l₂ : List α}
    (h : InsertOne l₁ l₂) : InsertOne (l₁.map f) (l₂.map f) := by
  cases h with | mk pre x suf =>
    simp only [List.map_append, List.map_cons, List.map_nil]
    exact InsertOne.mk (pre.map f) (f x) (suf.map f)

/-- |length difference| ≤ LCS distance -/
theorem length_dist_le_lcsDist (l₁ l₂ : List α) :
    Metric.nat.dist l₁.length l₂.length ≤ Metric.lcs.dist l₁ l₂ :=
  (lcsDist_spec l₁ l₂).length_bound

/-! ### Filter preserves LCS distance -/

private theorem EditStep.filter {p : α → Bool} {l₁ l₂ : List α}
    (h : EditStep l₁ l₂) : EditPath (l₁.filter p) (l₂.filter p) 1 ∨
    l₁.filter p = l₂.filter p := by
  cases h with
  | ins pre x suf =>
    simp only [List.filter_append, List.filter_cons]
    by_cases hp : p x = true
    · left
      simp only [hp, ite_true]
      exact .step (.ins (pre.filter p) x (suf.filter p)) (.refl _)
    · right
      simp only [Bool.not_eq_true] at hp
      simp [hp]
  | del pre x suf =>
    simp only [List.filter_append, List.filter_cons]
    by_cases hp : p x = true
    · left
      simp only [hp, ite_true]
      exact .step (.del (pre.filter p) x (suf.filter p)) (.refl _)
    · right
      simp only [Bool.not_eq_true] at hp
      simp [hp]

private theorem EditPath.filter_aux {p : α → Bool} {l₁ l₂ : List α} {n : ℕ}
    (h : EditPath l₁ l₂ n) :
    ∃ m, m ≤ n ∧ EditPath (l₁.filter p) (l₂.filter p) m := by
  induction h with
  | refl => exact ⟨0, le_refl 0, .refl _⟩
  | step hs _ ih =>
    obtain ⟨m, hm, hpath⟩ := ih
    match hs.filter (p := p) with
    | .inl hstep =>
      exact ⟨m + 1, by omega, by rw [Nat.add_comm]; exact hstep.append hpath⟩
    | .inr heq =>
      exact ⟨m, by omega, heq ▸ hpath⟩

/-- filter does not increase LCS distance. -/
theorem lcsDist_filter_le (p : α → Bool) (l₁ l₂ : List α) :
    lcsDist (l₁.filter p) (l₂.filter p) ≤ lcsDist l₁ l₂ := by
  obtain ⟨m, hm, hpath⟩ := (lcsDist_spec l₁ l₂).filter_aux (p := p)
  exact le_trans (lcsDist_le hpath) hm

/-- `Metric.lcs` is **filter-nonexpansive** (see `Metric.FilterNonexp`):
    retaining the same `List.filter` subsequence on both related lists does
    not increase the LCS distance. -/
theorem Metric.lcs_filter_nonexp {α : Type} :
    Metric.FilterNonexp (Metric.lcs (α := α)) :=
  fun p xs ys => lcsDist_filter_le p xs ys

/-! ### Bucket-stable filtering preserves LCS distance -/

private theorem bucketBy_insert_eq_of_notMem {κ : Type*} [DecidableEq κ]
    {targets : List κ} {key : α → κ} {pre suf : List α} {x : α}
    (hnot : key x ∉ targets) :
    bucketBy targets key (pre ++ [x] ++ suf) =
      bucketBy targets key (pre ++ suf) := by
  induction targets with
  | nil =>
      rfl
  | cons t ts ih =>
      have hne : key x ≠ t := by
        intro h
        exact hnot (by simp [h])
      have hnot_tail : key x ∉ ts := by
        intro ht
        exact hnot (by simp [ht])
      simpa [bucketBy, List.filter_append, hne] using ih hnot_tail

private theorem EditStep.bucketBy_insert {κ : Type*} [DecidableEq κ]
    {targets : List κ} (hnodup : targets.Nodup)
    (key : α → κ) (pre suf : List α) (x : α) :
    EditPath (bucketBy targets key (pre ++ suf))
      (bucketBy targets key (pre ++ [x] ++ suf)) 1 ∨
    bucketBy targets key (pre ++ suf) =
      bucketBy targets key (pre ++ [x] ++ suf) := by
  induction targets with
  | nil =>
      right
      rfl
  | cons t ts ih =>
      have hnodup_tail : ts.Nodup := hnodup.tail
      by_cases hx : key x = t
      · have hnot_tail : key x ∉ ts := by
          have ht_not : t ∉ ts := (List.nodup_cons.mp hnodup).1
          simpa [hx] using ht_not
        have hrest :
            bucketBy ts key (pre ++ [x] ++ suf) =
              bucketBy ts key (pre ++ suf) :=
          bucketBy_insert_eq_of_notMem (targets := ts) (key := key)
            (pre := pre) (suf := suf) (x := x) hnot_tail
        have hrest_flat :
            List.flatMap
                (fun t => List.filter (fun x => decide (key x = t)) pre ++
                  List.filter (fun x => decide (key x = t)) (x :: suf)) ts =
              List.flatMap
                (fun t => List.filter (fun x => decide (key x = t)) pre ++
                  List.filter (fun x => decide (key x = t)) suf) ts := by
          simpa [bucketBy, List.filter_append] using hrest
        left
        have hstep : EditStep
            ((pre.filter (fun y => decide (key y = t)) ++
                suf.filter (fun y => decide (key y = t))) ++
              bucketBy ts key (pre ++ suf))
            ((pre.filter (fun y => decide (key y = t)) ++
                x :: suf.filter (fun y => decide (key y = t))) ++
              bucketBy ts key (pre ++ suf)) := by
          simpa [List.append_assoc] using
            EditStep.ins (pre.filter (fun y => decide (key y = t))) x
              (suf.filter (fun y => decide (key y = t)) ++
                bucketBy ts key (pre ++ suf))
        simpa [bucketBy, List.filter_append, hx, hrest_flat, List.append_assoc] using
          (EditPath.step hstep (EditPath.refl _))
      · have ih' := ih hnodup_tail
        cases ih' with
        | inl hpath =>
            left
            have hpath' := hpath.append_left
              ((pre ++ suf).filter (fun y => decide (key y = t)))
            simpa [bucketBy, List.filter_append, hx, List.append_assoc] using hpath'
        | inr heq =>
            right
            have heq_flat :
                List.flatMap
                    (fun t => List.filter (fun x => decide (key x = t)) pre ++
                      List.filter (fun x => decide (key x = t)) suf) ts =
                  List.flatMap
                    (fun t => List.filter (fun x => decide (key x = t)) pre ++
                      List.filter (fun x => decide (key x = t)) (x :: suf)) ts := by
              simpa [bucketBy, List.filter_append] using heq
            simp [bucketBy, List.filter_append, hx, heq_flat]

theorem EditStep.bucketBy {κ : Type*} [DecidableEq κ]
    {targets : List κ} (hnodup : targets.Nodup) (key : α → κ)
    {xs ys : List α} (h : EditStep xs ys) :
    EditPath (bucketBy targets key xs) (bucketBy targets key ys) 1 ∨
    bucketBy targets key xs = bucketBy targets key ys := by
  cases h with
  | ins pre x suf =>
      exact EditStep.bucketBy_insert (targets := targets) hnodup key pre suf x
  | del pre x suf =>
      have h := EditStep.bucketBy_insert (targets := targets) hnodup key pre suf x
      cases h with
      | inl hp =>
          left
          exact hp.reverse
      | inr heq =>
          right
          exact heq.symm

private theorem EditPath.bucketBy_aux {κ : Type*} [DecidableEq κ]
    {targets : List κ} (hnodup : targets.Nodup) (key : α → κ)
    {xs ys : List α} {n : ℕ} (h : EditPath xs ys n) :
    ∃ m, m ≤ n ∧ EditPath (bucketBy targets key xs) (bucketBy targets key ys) m := by
  induction h with
  | refl =>
      exact ⟨0, le_refl 0, .refl _⟩
  | step hs _ ih =>
      obtain ⟨m, hm, hpath⟩ := ih
      match hs.bucketBy hnodup key with
      | .inl hstep =>
          exact ⟨m + 1, by omega, by rw [Nat.add_comm]; exact hstep.append hpath⟩
      | .inr heq =>
          exact ⟨m, by omega, heq ▸ hpath⟩

/-- Stable bucketization by a public target order is non-expansive for
    insertion/deletion LCS distance. -/
theorem lcsDist_bucketBy_le {κ : Type*} [DecidableEq κ]
    (targets : List κ) (hnodup : targets.Nodup) (key : α → κ)
    (xs ys : List α) :
    lcsDist (bucketBy targets key xs) (bucketBy targets key ys) ≤
      lcsDist xs ys := by
  obtain ⟨m, hm, hpath⟩ :=
    (lcsDist_spec xs ys).bucketBy_aux (targets := targets) hnodup key
  exact le_trans (lcsDist_le hpath) hm

theorem mem_of_mem_bucketBy {κ : Type*} [DecidableEq κ]
    {targets : List κ} {key : α → κ} {xs : List α} {x : α}
    (h : x ∈ bucketBy targets key xs) : x ∈ xs := by
  induction targets with
  | nil =>
      simp [bucketBy] at h
  | cons t ts ih =>
      simp [bucketBy] at h
      cases h with
      | inl hx =>
          exact hx.1
      | inr hx =>
          exact hx.2

theorem bucketBy_length_le {κ : Type*} [DecidableEq κ]
    (targets : List κ) (hnodup : targets.Nodup) (key : α → κ)
    (xs : List α) :
    (bucketBy targets key xs).length ≤ xs.length := by
  have hdist := lcsDist_bucketBy_le targets hnodup key xs []
  have hlen := length_dist_le_lcsDist (bucketBy targets key xs) ([] : List α)
  have hnil : bucketBy targets key ([] : List α) = [] := by
    simp [bucketBy]
  rw [hnil] at hdist
  have hlen' : (bucketBy targets key xs).length ≤
      lcsDist (bucketBy targets key xs) [] := by
    simpa [Metric.nat] using hlen
  have hdist' : lcsDist (bucketBy targets key xs) [] ≤ xs.length :=
    le_trans hdist (lcsDist_le (path_to_nil xs))
  exact le_trans hlen' hdist'

/-! ### L1 metric on natural-number lists -/

namespace ListNatL1

/-- L1 distance on lists of natural numbers, padding the shorter list with zeros. -/
def dist : List ℕ → List ℕ → ℕ
  | [], [] => 0
  | x :: xs, [] => x + dist xs []
  | [], y :: ys => y + dist [] ys
  | x :: xs, y :: ys => Metric.nat.dist x y + dist xs ys

@[simp] theorem dist_nil_nil : dist [] [] = 0 := by
  simp [dist]

@[simp] theorem dist_cons_nil (x : ℕ) (xs : List ℕ) :
    dist (x :: xs) [] = x + dist xs [] := by
  simp [dist]

@[simp] theorem dist_nil_cons (y : ℕ) (ys : List ℕ) :
    dist [] (y :: ys) = y + dist [] ys := by
  simp [dist]

@[simp] theorem dist_cons_cons (x y : ℕ) (xs ys : List ℕ) :
    dist (x :: xs) (y :: ys) = Metric.nat.dist x y + dist xs ys := by
  simp [dist]

@[simp] theorem nat_dist_zero_left (x : ℕ) : Metric.nat.dist 0 x = x := by
  simp [Metric.nat]
  intro h
  omega

@[simp] theorem nat_dist_zero_right (x : ℕ) : Metric.nat.dist x 0 = x := by
  simp [Metric.nat]

@[simp] theorem nat_dist_add_one_right (n : ℕ) : Metric.nat.dist n (n + 1) = 1 := by
  simp [Metric.nat]

theorem nat_dist_add_add_le (x y a b : ℕ) :
    Metric.nat.dist (x + a) (y + b) ≤ Metric.nat.dist x y + Metric.nat.dist a b := by
  simp [Metric.nat]
  split_ifs <;> omega

theorem dist_self : ∀ xs : List ℕ, dist xs xs = 0
  | [] => by simp
  | x :: xs => by simp [dist_self xs, Metric.nat.dist_self]

theorem dist_symm : ∀ xs ys : List ℕ, dist xs ys = dist ys xs
  | [], [] => by simp
  | _ :: xs, [] => by simp [dist_symm xs []]
  | [], _ :: ys => by simp [dist_symm [] ys]
  | x :: xs, y :: ys => by simp [Metric.nat.dist_symm, dist_symm xs ys]

theorem dist_triangle : ∀ xs ys zs : List ℕ, dist xs zs ≤ dist xs ys + dist ys zs
  | [], [], [] => by simp
  | [], [], _ :: _ => by simp
  | [], _ :: _, [] => by simp
  | _ :: _, [], [] => by simp
  | [], y :: ys, z :: zs => by
      have hhead := Metric.nat.dist_triangle 0 y z
      have htail := dist_triangle ([] : List ℕ) ys zs
      simp at hhead htail ⊢
      omega
  | x :: xs, [], z :: zs => by
      have hhead := Metric.nat.dist_triangle x 0 z
      have htail := dist_triangle xs ([] : List ℕ) zs
      simp at hhead htail ⊢
      omega
  | x :: xs, y :: ys, [] => by
      have hhead := Metric.nat.dist_triangle x y 0
      have htail := dist_triangle xs ys ([] : List ℕ)
      simp at hhead htail ⊢
      omega
  | x :: xs, y :: ys, z :: zs => by
      have hhead := Metric.nat.dist_triangle x y z
      have htail := dist_triangle xs ys zs
      simp
      omega

theorem sum_dist_le_l1 : ∀ xs ys : List ℕ, Metric.nat.dist xs.sum ys.sum ≤ dist xs ys
  | [], [] => by simp
  | x :: xs, [] => by
      have ih := sum_dist_le_l1 xs []
      simp at ih ⊢
      omega
  | [], y :: ys => by
      have ih := sum_dist_le_l1 [] ys
      simp at ih ⊢
      omega
  | x :: xs, y :: ys => by
      have hhead := nat_dist_add_add_le x y xs.sum ys.sum
      have ih := sum_dist_le_l1 xs ys
      simp [List.sum_cons]
      omega

end ListNatL1

/-- L1 metric on lists of natural numbers. -/
def Metric.l1NatList : Metric (List ℕ) where
  dist := ListNatL1.dist
  dist_self := ListNatL1.dist_self
  dist_symm := ListNatL1.dist_symm
  dist_triangle := ListNatL1.dist_triangle

/-! ### L1 metric on integer lists (zero-padded) -/

namespace ListIntL1

/-- L1 distance on lists of integers; pads the shorter list with 0. -/
def dist : List ℤ → List ℤ → ℕ
  | [], [] => 0
  | x :: xs, [] => x.natAbs + dist xs []
  | [], y :: ys => y.natAbs + dist [] ys
  | x :: xs, y :: ys => (x - y).natAbs + dist xs ys

@[simp] theorem dist_nil_nil : dist [] [] = 0 := by simp [dist]

@[simp] theorem dist_cons_nil (x : ℤ) (xs : List ℤ) :
    dist (x :: xs) [] = x.natAbs + dist xs [] := by simp [dist]

@[simp] theorem dist_nil_cons (y : ℤ) (ys : List ℤ) :
    dist [] (y :: ys) = y.natAbs + dist [] ys := by simp [dist]

@[simp] theorem dist_cons_cons (x y : ℤ) (xs ys : List ℤ) :
    dist (x :: xs) (y :: ys) = (x - y).natAbs + dist xs ys := by simp [dist]

theorem dist_nil_right_eq_sum_natAbs : ∀ xs : List ℤ,
    dist xs [] = (xs.map Int.natAbs).sum
  | [] => by simp
  | x :: xs => by
      simp [dist_nil_right_eq_sum_natAbs xs]

theorem sum_map_natCast_int {α : Type*} (f : α → ℕ) :
    ∀ xs : List α,
      (xs.map (fun x => (f x : ℤ))).sum = ((xs.map f).sum : ℤ)
  | [] => by simp
  | x :: xs => by simp [sum_map_natCast_int f xs]

theorem dist_self : ∀ xs : List ℤ, dist xs xs = 0
  | [] => by simp
  | _ :: xs => by simp [dist_self xs]

private theorem natAbs_sub_swap (x y : ℤ) : (x - y).natAbs = (y - x).natAbs := by
  have : x - y = -(y - x) := by omega
  rw [this, Int.natAbs_neg]

theorem dist_symm : ∀ xs ys : List ℤ, dist xs ys = dist ys xs
  | [], [] => by simp
  | _ :: xs, [] => by simp [dist_symm xs []]
  | [], _ :: ys => by simp [dist_symm [] ys]
  | x :: xs, y :: ys => by
      simp [dist_symm xs ys, natAbs_sub_swap x y]

private theorem natAbs_sub_le_triangle (x y z : ℤ) :
    (x - z).natAbs ≤ (x - y).natAbs + (y - z).natAbs := by
  have hxyz : x - z = (x - y) + (y - z) := by omega
  rw [hxyz]; exact Int.natAbs_add_le _ _

theorem dist_triangle : ∀ xs ys zs : List ℤ, dist xs zs ≤ dist xs ys + dist ys zs
  | [], [], [] => by simp
  | [], [], _ :: _ => by simp
  | [], _ :: _, [] => by simp
  | _ :: _, [], [] => by simp
  | [], y :: ys, z :: zs => by
      have hzero : z.natAbs ≤ y.natAbs + (y - z).natAbs := by
        have h := natAbs_sub_le_triangle (0 : ℤ) y z
        simpa using h
      have htail := dist_triangle ([] : List ℤ) ys zs
      simp at htail ⊢
      omega
  | x :: xs, [], z :: zs => by
      have hzero : (x - z).natAbs ≤ x.natAbs + z.natAbs := by
        have h := natAbs_sub_le_triangle x (0 : ℤ) z
        simpa using h
      have htail := dist_triangle xs ([] : List ℤ) zs
      simp at htail ⊢
      omega
  | x :: xs, y :: ys, [] => by
      have hzero : x.natAbs ≤ (x - y).natAbs + y.natAbs := by
        have h := natAbs_sub_le_triangle x y (0 : ℤ)
        simpa using h
      have htail := dist_triangle xs ys ([] : List ℤ)
      simp at htail ⊢
      omega
  | x :: xs, y :: ys, z :: zs => by
      have hhead := natAbs_sub_le_triangle x y z
      have htail := dist_triangle xs ys zs
      simp
      omega

/-! Translation invariance and zero-norm: required for sumList sensitivity. -/

/-- L1 distance is invariant under left zipWith-addition by a common third list. -/
theorem dist_zipWith_add_left :
    ∀ (a b c : List ℤ),
      a.length = b.length → b.length = c.length →
      dist (List.zipWith (· + ·) c a) (List.zipWith (· + ·) c b) = dist a b
  | [], [], [], _, _ => by simp
  | a :: as, b :: bs, c :: cs, hl₁, hl₂ => by
      simp only [List.length_cons] at hl₁ hl₂
      have ihl₁ : as.length = bs.length := by omega
      have ihl₂ : bs.length = cs.length := by omega
      simp only [List.zipWith_cons_cons, dist_cons_cons]
      have hhead : ((c + a) - (c + b)).natAbs = (a - b).natAbs := by
        congr 1; omega
      rw [hhead, dist_zipWith_add_left as bs cs ihl₁ ihl₂]

/-- L1 distance is invariant under right zipWith-addition by a common third list. -/
theorem dist_zipWith_add_right :
    ∀ (a b c : List ℤ),
      a.length = b.length → b.length = c.length →
      dist (List.zipWith (· + ·) a c) (List.zipWith (· + ·) b c) = dist a b
  | [], [], [], _, _ => by simp
  | a :: as, b :: bs, c :: cs, hl₁, hl₂ => by
      simp only [List.length_cons] at hl₁ hl₂
      have ihl₁ : as.length = bs.length := by omega
      have ihl₂ : bs.length = cs.length := by omega
      simp only [List.zipWith_cons_cons, dist_cons_cons]
      have hhead : ((a + c) - (b + c)).natAbs = (a - b).natAbs := by
        congr 1; omega
      rw [hhead, dist_zipWith_add_right as bs cs ihl₁ ihl₂]

/-- L1 distance from a zero-filled list equals the sum of absolute values. -/
theorem dist_replicate_zero :
    ∀ (n : ℕ) (a : List ℤ), a.length = n →
      dist (List.replicate n 0) a = (a.map Int.natAbs).sum
  | 0, [], _ => by simp
  | n + 1, x :: xs, h => by
      simp only [List.length_cons] at h
      have hxs : xs.length = n := by omega
      simp only [List.replicate, dist_cons_cons, List.map_cons, List.sum_cons]
      have : ((0 : ℤ) - x).natAbs = x.natAbs := by
        have : (0 : ℤ) - x = -x := by omega
        rw [this, Int.natAbs_neg]
      rw [this, dist_replicate_zero n xs hxs]

/-- zipWith-add by a zero-replicate is the identity (when sizes match). -/
theorem zipWith_add_replicate_zero_right :
    ∀ (a : List ℤ) (n : ℕ), a.length = n →
      List.zipWith (· + ·) a (List.replicate n 0) = a
  | [], 0, _ => by simp
  | x :: xs, n + 1, h => by
      simp only [List.length_cons] at h
      have hxs : xs.length = n := by omega
      simp only [List.replicate, List.zipWith_cons_cons]
      rw [zipWith_add_replicate_zero_right xs n hxs]
      simp

theorem zipWith_add_replicate_zero_left :
    ∀ (a : List ℤ) (n : ℕ), a.length = n →
      List.zipWith (· + ·) (List.replicate n 0) a = a
  | [], 0, _ => by simp
  | x :: xs, n + 1, h => by
      simp only [List.length_cons] at h
      have hxs : xs.length = n := by omega
      simp only [List.replicate, List.zipWith_cons_cons]
      rw [zipWith_add_replicate_zero_left xs n hxs]
      simp

/-- For two lists of equal length, the L1 distance is the sum of pointwise
    `natAbs`-differences. -/
theorem dist_eq_zipWith_natAbs_sub :
    ∀ (a b : List ℤ), a.length = b.length →
      dist a b = (List.zipWith (fun x y => (x - y).natAbs) a b).sum
  | [], [], _ => by simp
  | x :: xs, y :: ys, h => by
      simp only [List.length_cons] at h
      have hL : xs.length = ys.length := by omega
      simp only [dist_cons_cons, List.zipWith_cons_cons, List.sum_cons]
      rw [dist_eq_zipWith_natAbs_sub xs ys hL]

/-- Scaling both sides of an integer L1 vector by the same public
    integer multiplies the distance by at most `|k|`. -/
theorem dist_map_mul_left (k : ℤ) :
    ∀ xs ys : List ℤ,
      dist (xs.map (fun x => k * x)) (ys.map (fun y => k * y)) ≤
        k.natAbs * dist xs ys
  | [], [] => by simp
  | x :: xs, [] => by
      have ih := dist_map_mul_left k xs []
      simp only [List.map_cons, List.map_nil, dist_cons_nil]
      have hhead : (k * x).natAbs = k.natAbs * x.natAbs := by
        rw [Int.natAbs_mul]
      rw [hhead]
      calc k.natAbs * x.natAbs + dist (xs.map fun x => k * x) []
          ≤ k.natAbs * x.natAbs + k.natAbs * dist xs [] :=
            Nat.add_le_add_left ih _
        _ = k.natAbs * (x.natAbs + dist xs []) := by
            rw [Nat.mul_add]
  | [], y :: ys => by
      have ih := dist_map_mul_left k [] ys
      simp only [List.map_cons, List.map_nil, dist_nil_cons]
      have hhead : (k * y).natAbs = k.natAbs * y.natAbs := by
        rw [Int.natAbs_mul]
      rw [hhead]
      calc k.natAbs * y.natAbs + dist [] (ys.map fun y => k * y)
          ≤ k.natAbs * y.natAbs + k.natAbs * dist [] ys :=
            Nat.add_le_add_left ih _
        _ = k.natAbs * (y.natAbs + dist [] ys) := by
            rw [Nat.mul_add]
  | x :: xs, y :: ys => by
      have ih := dist_map_mul_left k xs ys
      simp only [List.map_cons, dist_cons_cons]
      have hhead : (k * x - k * y).natAbs =
          k.natAbs * (x - y).natAbs := by
        rw [show k * x - k * y = k * (x - y) by ring, Int.natAbs_mul]
      rw [hhead]
      calc k.natAbs * (x - y).natAbs +
            dist (xs.map fun x => k * x) (ys.map fun y => k * y)
          ≤ k.natAbs * (x - y).natAbs + k.natAbs * dist xs ys :=
            Nat.add_le_add_left ih _
        _ = k.natAbs * ((x - y).natAbs + dist xs ys) := by
            rw [Nat.mul_add]

/-- Subtracting the same public vector after scaling both private vectors
    does not increase L1 distance beyond the scaling factor. -/
theorem dist_zipWith_scaled_sub_right_le (k : ℤ) :
    ∀ xs ys es : List ℤ,
      xs.length = ys.length → xs.length = es.length →
      dist (List.zipWith (fun x e => k * x - e) xs es)
        (List.zipWith (fun y e => k * y - e) ys es) ≤
        k.natAbs * dist xs ys
  | [], [], [], _, _ => by simp
  | [], [], _ :: _, _, hxe => by simp at hxe
  | [], _ :: _, _, hxy, _ => by simp at hxy
  | _ :: _, [], _, hxy, _ => by simp at hxy
  | x :: xs, y :: ys, [], _, hxe => by simp at hxe
  | x :: xs, y :: ys, e :: es, hxy, hxe => by
      simp only [List.length_cons] at hxy hxe
      have hxy' : xs.length = ys.length := by omega
      have hxe' : xs.length = es.length := by omega
      have ih := dist_zipWith_scaled_sub_right_le k xs ys es hxy' hxe'
      simp only [List.zipWith_cons_cons, dist_cons_cons]
      have hhead : ((k * x - e) - (k * y - e)).natAbs =
          k.natAbs * (x - y).natAbs := by
        rw [show (k * x - e) - (k * y - e) = k * (x - y) by ring,
          Int.natAbs_mul]
      rw [hhead]
      calc k.natAbs * (x - y).natAbs +
            dist (List.zipWith (fun x e => k * x - e) xs es)
              (List.zipWith (fun y e => k * y - e) ys es)
          ≤ k.natAbs * (x - y).natAbs + k.natAbs * dist xs ys :=
            Nat.add_le_add_left ih _
        _ = k.natAbs * ((x - y).natAbs + dist xs ys) := by
            rw [Nat.mul_add]

private theorem max0_abs_sub_le_max (a b c d : ℤ) :
    (max a b - max c d).natAbs ≤ max (a - c).natAbs (b - d).natAbs := by
  have h := abs_max_sub_max_le_max a b c d
  rw [Int.abs_eq_natAbs, Int.abs_eq_natAbs, Int.abs_eq_natAbs] at h
  exact_mod_cast h

/-- `max0` is 1-Lipschitz from zero-padded integer-list L1 distance to
    scalar integer distance. -/
theorem max0_dist_le_l1 : ∀ xs ys : List ℤ,
    Metric.int.dist (max0 xs) (max0 ys) ≤ dist xs ys
  | [], [] => by simp [max0, Metric.int]
  | x :: xs, [] => by
      have hhead := max0_abs_sub_le_max x (max0 xs) 0 0
      have ih := max0_dist_le_l1 xs []
      simp [Metric.int, max0] at hhead ih ⊢
      omega
  | [], y :: ys => by
      have hhead := max0_abs_sub_le_max 0 0 y (max0 ys)
      have ih := max0_dist_le_l1 [] ys
      simp [Metric.int, max0] at hhead ih ⊢
      omega
  | x :: xs, y :: ys => by
      have hhead := max0_abs_sub_le_max x (max0 xs) y (max0 ys)
      have ih := max0_dist_le_l1 xs ys
      simp [Metric.int, max0] at hhead ih ⊢
      omega

end ListIntL1

/-- L1 metric on lists of integers (zero-padded for shorter list). -/
def Metric.l1IntList : Metric (List ℤ) where
  dist := ListIntL1.dist
  dist_self := ListIntL1.dist_self
  dist_symm := ListIntL1.dist_symm
  dist_triangle := ListIntL1.dist_triangle

/-! ### L1 metric on `List Int64`

`Metric.l1Int64List` lifts `Metric.l1IntList` along `Int64.toInt`. The
*runtime* data is `List Int64` (extractable directly to numpy/pandas
int64 columns); the `.toInt` cast inside the `dist` definition is
proof-only and never appears in extracted code. Used by
`PrivAggSeries.BoundRel` (and `valueCountsSeriesRule`'s output) so that the
DP bound on a count vector is expressed natively in `Int64`. -/

def Metric.l1Int64List : Metric (List Int64) where
  dist xs ys := Metric.l1IntList.dist (xs.map Int64.toInt) (ys.map Int64.toInt)
  dist_self _ := ListIntL1.dist_self _
  dist_symm _ _ := ListIntL1.dist_symm _ _
  dist_triangle _ _ _ := ListIntL1.dist_triangle _ _ _

/-! ### Squared L2 distance on `List ℤ`

`ListIntSqL2.dist` is the squared L2 distance `Σ (xᵢ - yᵢ)²`
between two lists of integers (zero-padded). This is **not** a true
metric (squared distance does not satisfy the triangle inequality),
but it is the natural Nat-valued quantity for `Option ℕ`
`AggBound.l2` carriers: it lets a Gaussian-mechanism-style sensitivity
bound be expressed in pure ℕ arithmetic without `sqrt`.

Used by `PrivAggNDArray.BoundRelBody`'s L2 arm and by aggregate
bound proofs such as `sumRowsL2NDArrayRule`. -/

namespace ListIntSqL2

/-- Squared L2 distance on lists of integers; zero-padded. -/
def dist : List ℤ → List ℤ → ℕ
  | [], [] => 0
  | x :: xs, [] => x.natAbs ^ 2 + dist xs []
  | [], y :: ys => y.natAbs ^ 2 + dist [] ys
  | x :: xs, y :: ys => (x - y).natAbs ^ 2 + dist xs ys

@[simp] theorem dist_nil_nil : dist [] [] = 0 := by simp [dist]

@[simp] theorem dist_cons_nil (x : ℤ) (xs : List ℤ) :
    dist (x :: xs) [] = x.natAbs ^ 2 + dist xs [] := by simp [dist]

@[simp] theorem dist_nil_cons (y : ℤ) (ys : List ℤ) :
    dist [] (y :: ys) = y.natAbs ^ 2 + dist [] ys := by simp [dist]

@[simp] theorem dist_cons_cons (x y : ℤ) (xs ys : List ℤ) :
    dist (x :: xs) (y :: ys) = (x - y).natAbs ^ 2 + dist xs ys := by simp [dist]

theorem dist_self : ∀ xs : List ℤ, dist xs xs = 0
  | [] => by simp
  | x :: xs => by simp [dist_self xs]

theorem dist_symm : ∀ xs ys : List ℤ, dist xs ys = dist ys xs
  | [], [] => rfl
  | x :: xs, [] => by simp [dist_symm xs []]
  | [], y :: ys => by simp [dist_symm [] ys]
  | x :: xs, y :: ys => by
    simp only [dist_cons_cons]
    have h_sub : (x - y).natAbs = (y - x).natAbs := by
      have : x - y = -(y - x) := by omega
      rw [this, Int.natAbs_neg]
    rw [h_sub, dist_symm xs ys]

end ListIntSqL2

/-- Squared L2 distance on `List Int64`, bridged via `Int64.toInt`.
    Not a `Metric` instance (squared L2 violates triangle inequality);
    exposed as a plain `def` so `PrivAggNDArray.BoundRelBody` can call
    it without claiming the full metric axioms. -/
def Metric.l2SqInt64List_dist (xs ys : List Int64) : ℕ :=
  ListIntSqL2.dist (xs.map Int64.toInt) (ys.map Int64.toInt)

@[simp] theorem Metric.l2SqInt64List_dist_self (xs : List Int64) :
    Metric.l2SqInt64List_dist xs xs = 0 := by
  unfold Metric.l2SqInt64List_dist
  exact ListIntSqL2.dist_self _

theorem Metric.l2SqInt64List_dist_symm (xs ys : List Int64) :
    Metric.l2SqInt64List_dist xs ys = Metric.l2SqInt64List_dist ys xs := by
  unfold Metric.l2SqInt64List_dist
  exact ListIntSqL2.dist_symm _ _

/-- `ListIntSqL2.dist` on same-length lists is the sum of per-coordinate
    squared differences. Useful when bridging via `List.ofFn`. -/
theorem ListIntSqL2.dist_eq_sum_zipWith_sq (a b : List ℤ) (hL : a.length = b.length) :
    ListIntSqL2.dist a b
      = (List.zipWith (fun x y => (x - y).natAbs ^ 2) a b).sum := by
  induction a generalizing b with
  | nil =>
    cases b with
    | nil => simp
    | cons _ _ => simp at hL
  | cons x xs ih =>
    cases b with
    | nil => simp at hL
    | cons y ys =>
      have hL' : xs.length = ys.length := by simpa using hL
      simp only [dist_cons_cons, List.zipWith_cons_cons, List.sum_cons]
      rw [ih ys hL']

/-! ### Discrete Cauchy-Schwarz for `List ℤ`

The squared sum is bounded by the length times the sum of squares. This
is the discrete special case of Cauchy-Schwarz (`f = g`) — the same
inequality is in mathlib as `sq_sum_le_card_mul_sum_sq` over `Finset`,
but the EditPath / sumList machinery in `RawNDArray.lean` works on
`List ℤ`, so we restate it directly for lists. -/

/-- Discrete Cauchy-Schwarz: `(Σⱼ xⱼ)² ≤ n · Σⱼ xⱼ²` for `xs : List ℤ`
    with `n = xs.length`. Proven by induction; the cons step uses the
    identity `(n·hd - S)² ≥ 0 ⟹ n²·hd² + S² ≥ 2n·hd·S` plus the
    inductive bound `S² ≤ n · T`, then divides out one factor of `n`. -/
theorem ListIntSqL2.sq_sum_le_length_mul_sum_sq (xs : List ℤ) :
    (xs.sum) ^ 2 ≤ (xs.length : ℤ) * (xs.map (· ^ 2)).sum := by
  induction xs with
  | nil => simp
  | cons hd tl ih =>
    -- Notation: S = tl.sum, T = (tl.map sq).sum, n = tl.length.
    -- IH: S² ≤ n · T.  Goal: (hd + S)² ≤ (n + 1) · (hd² + T).
    -- Step: multiply target by (n + 1) (a positive integer) so the
    -- algebraic identity collapses cleanly via `nlinarith`.
    have h_sq_S : tl.sum ^ 2 ≤ (tl.length : ℤ) * (tl.map (· ^ 2)).sum := ih
    have h_amgm : 2 * (tl.length : ℤ) * hd * tl.sum
                 ≤ (tl.length : ℤ) ^ 2 * hd ^ 2 + tl.sum ^ 2 := by
      nlinarith [sq_nonneg ((tl.length : ℤ) * hd - tl.sum)]
    -- The cons-step inequality:
    --   (n+1)(hd² + T) - (hd + S)²
    --   = n·hd² + n·T + T - 2·hd·S - S²
    -- Multiplying both sides by n:
    --   n·((n+1)(hd² + T) - (hd + S)²)
    --   = n²·hd² + n²·T - 2n·hd·S - n·S² + n·T - hd² + hd²    (organize)
    -- and we have n²·hd² + S² ≥ 2n·hd·S, n·T ≥ S², so the n-scaled
    -- diff is ≥ 0, and for n > 0 we conclude.
    by_cases hn : tl.length = 0
    · -- n = 0: tl = [], S = 0, T = 0; goal collapses to hd² ≤ 1 · (hd² + 0).
      have h_nil : tl = [] := List.length_eq_zero_iff.mp hn
      subst h_nil
      simp
    · have hpos : (0 : ℤ) < (tl.length : ℤ) := by
        have : 0 < tl.length := Nat.pos_of_ne_zero hn
        exact_mod_cast this
      -- Final inequality: multiply by n, both sides become a sum of squares ≥ 0.
      have h_mul_target :
          (tl.length : ℤ) * ((tl.length + 1 : ℤ) * (hd ^ 2 + (tl.map (· ^ 2)).sum)
            - (hd + tl.sum) ^ 2) ≥ 0 := by
        nlinarith [h_amgm, h_sq_S, sq_nonneg ((tl.length : ℤ) * hd - tl.sum)]
      -- Conclude with positive multiplication.
      have h_diff_nn :
          (tl.length + 1 : ℤ) * (hd ^ 2 + (tl.map (· ^ 2)).sum) - (hd + tl.sum) ^ 2 ≥ 0 := by
        have := h_mul_target
        rcases mul_nonneg_iff.mp this with ⟨_, h⟩ | ⟨hneg, _⟩
        · exact h
        · linarith
      simp only [List.sum_cons, List.length_cons, List.map_cons, Nat.cast_add, Nat.cast_one]
      linarith [h_diff_nn]

/-- ℕ-typed Cauchy-Schwarz on lists: `(xs.sum)^2 ≤ xs.length · Σ xⱼ²`
    for `xs : List ℕ`. Derived from the ℤ-typed version via list `Nat.cast`
    bridges proven by induction (avoiding `push_cast` to keep `natAbs`/`abs`
    distinctions stable). -/
theorem ListIntSqL2.sq_sum_le_length_mul_sum_sq_nat (xs : List ℕ) :
    xs.sum ^ 2 ≤ xs.length * (xs.map (· ^ 2)).sum := by
  have h_sum_cast :
      (xs.map (fun n : ℕ => (n : ℤ))).sum = ((xs.sum : ℕ) : ℤ) := by
    induction xs with
    | nil => simp
    | cons hd tl ih =>
        simp only [List.map_cons, List.sum_cons]
        rw [ih, ← Nat.cast_add]
  have h_inner_cast :
      (xs.map (fun (n : ℕ) => ((n : ℤ) ^ 2))).sum
        = (((xs.map (· ^ 2)).sum : ℕ) : ℤ) := by
    clear h_sum_cast
    induction xs with
    | nil => simp
    | cons hd tl ih =>
        simp only [List.map_cons, List.sum_cons]
        rw [ih, ← Nat.cast_pow, ← Nat.cast_add]
  have h := ListIntSqL2.sq_sum_le_length_mul_sum_sq (xs.map (fun n : ℕ => (n : ℤ)))
  rw [List.length_map, h_sum_cast, List.map_map] at h
  have h_compose :
      ((fun (x : ℤ) => x ^ 2) ∘ fun (n : ℕ) => (n : ℤ))
        = (fun n : ℕ => ((n : ℤ) ^ 2)) := by
    funext n; rfl
  rw [h_compose] at h
  rw [h_inner_cast] at h
  -- h : ((xs.sum : ℕ) : ℤ)^2 ≤ (xs.length : ℤ) * (((xs.map (·^2)).sum : ℕ) : ℤ)
  exact_mod_cast h

/-! ### Histograms over categorical domains -/

@[simp] theorem catHist_nil [DecidableEq α] (xs : List α) : catHist [] xs = [] := rfl

@[simp] theorem catHist_cons [DecidableEq α] (cat : α) (cats xs : List α) :
    catHist (cat :: cats) xs = catCount cat xs :: catHist cats xs := rfl

theorem catCount_append [DecidableEq α] (cat : α) (xs ys : List α) :
    catCount cat (xs ++ ys) = catCount cat xs + catCount cat ys := by
  simp [catCount, List.filter_append]

theorem catCount_singleton [DecidableEq α] (cat x : α) :
    catCount cat [x] = if x = cat then 1 else 0 := by
  by_cases h : x = cat <;> simp [catCount, h]

theorem catCount_insert [DecidableEq α] (cat x : α) (pre suf : List α) :
    catCount cat (pre ++ [x] ++ suf) =
      catCount cat (pre ++ suf) + if x = cat then 1 else 0 := by
  rw [show pre ++ [x] ++ suf = pre ++ ([x] ++ suf) by rw [List.append_assoc]]
  rw [catCount_append cat pre ([x] ++ suf), catCount_append cat pre suf]
  rw [catCount_append cat [x] suf, catCount_singleton]
  omega

theorem catCount_insert_cons [DecidableEq α] (cat x : α) (pre suf : List α) :
    catCount cat (pre ++ x :: suf) =
      catCount cat (pre ++ suf) + if x = cat then 1 else 0 := by
  rw [← show pre ++ [x] ++ suf = pre ++ x :: suf by simp]
  exact catCount_insert cat x pre suf

theorem catHist_insert_eq_of_not_mem [DecidableEq α]
    {cats : List α} {x : α} (pre suf : List α) (hnot : x ∉ cats) :
    catHist cats (pre ++ x :: suf) = catHist cats (pre ++ suf) := by
  induction cats with
  | nil => simp
  | cons c cats ih =>
      simp at hnot
      have hxc : x ≠ c := hnot.1
      have htail : x ∉ cats := hnot.2
      simp only [catHist_cons, catCount_insert_cons, ih htail]
      simp [hxc]

theorem catHist_insert_l1_le_one [DecidableEq α]
    (cats : List α) (hnodup : cats.Nodup) (x : α) (pre suf : List α) :
    ListNatL1.dist (catHist cats (pre ++ suf)) (catHist cats (pre ++ x :: suf)) ≤ 1 := by
  induction cats with
  | nil => simp
  | cons c cats ih =>
      simp at hnodup
      have htail_nodup : cats.Nodup := hnodup.2
      by_cases hxc : x = c
      · have hxnot_tail : x ∉ cats := by
          intro hx
          exact hnodup.1 (hxc ▸ hx)
        have htail_eq := catHist_insert_eq_of_not_mem (cats := cats) pre suf hxnot_tail
        simp only [catHist_cons, ListNatL1.dist_cons_cons]
        rw [htail_eq, ListNatL1.dist_self]
        have hcount : catCount c (pre ++ x :: suf) = catCount c (pre ++ suf) + 1 := by
          simp [catCount_insert_cons, hxc]
        rw [hcount]
        simp
      · have htail := ih htail_nodup
        simp only [catHist_cons, ListNatL1.dist_cons_cons]
        have hcount : catCount c (pre ++ x :: suf) = catCount c (pre ++ suf) := by
          simp [catCount_insert_cons, hxc]
        rw [hcount]
        simpa [Metric.nat.dist_self] using htail

theorem EditStep.catHist_l1_le_one [DecidableEq α]
    {l₁ l₂ : List α} (h : EditStep l₁ l₂) (cats : List α) (hnodup : cats.Nodup) :
    Metric.l1NatList.dist (catHist cats l₁) (catHist cats l₂) ≤ 1 := by
  cases h with
  | ins pre x suf =>
      simpa [Metric.l1NatList] using catHist_insert_l1_le_one cats hnodup x pre suf
  | del pre x suf =>
      rw [Metric.l1NatList.dist_symm]
      simpa [Metric.l1NatList] using catHist_insert_l1_le_one cats hnodup x pre suf

theorem EditPath.catHist_l1_bound [DecidableEq α]
    {l₁ l₂ : List α} {n : ℕ} (h : EditPath l₁ l₂ n)
    (cats : List α) (hnodup : cats.Nodup) :
    Metric.l1NatList.dist (catHist cats l₁) (catHist cats l₂) ≤ n := by
  induction h with
  | refl =>
      simp [Metric.l1NatList.dist_self]
  | @step l₁ l₂ l₃ n hs _ ih =>
      calc Metric.l1NatList.dist (catHist cats l₁) (catHist cats l₃)
          ≤ Metric.l1NatList.dist (catHist cats l₁) (catHist cats l₂) +
            Metric.l1NatList.dist (catHist cats l₂) (catHist cats l₃) :=
              Metric.l1NatList.dist_triangle _ _ _
        _ ≤ 1 + n := Nat.add_le_add (hs.catHist_l1_le_one cats hnodup) ih
        _ = n + 1 := by omega

theorem catHist_l1_le_lcsDist [DecidableEq α] (cats : List α) (hnodup : cats.Nodup)
    (l₁ l₂ : List α) :
    Metric.l1NatList.dist (catHist cats l₁) (catHist cats l₂) ≤ Metric.lcs.dist l₁ l₂ :=
  (lcsDist_spec l₁ l₂).catHist_l1_bound cats hnodup

/-! ### Int64 count vector

`catHistInt64` is the count vector returned to the user as a native
`List Int64` (matching pandas's `Series.value_counts().astype('int64')`
output). It is the lift of `catHist` (which returns `List ℕ`) along
`Int64.ofNat`.

Overflow safety: when all counts fit in `[0, 2^63)` — guaranteed by
`xs.length < 2^63` since each count is at most the list length —
`Int64.ofNat` is exact and the L1 distance on the `List Int64` view
equals the L1 distance on the `List ℕ` view. This in turn is bounded
by the LCS distance via `catHist_l1_le_lcsDist`. -/

theorem catCount_le_length [DecidableEq α] (c : α) (xs : List α) :
    catCount c xs ≤ xs.length := by
  simp [catCount]; exact List.length_filter_le _ _

theorem catHist_cells_le_length [DecidableEq α]
    (cats xs : List α) {n : ℕ} (h : n ∈ catHist cats xs) : n ≤ xs.length := by
  simp [catHist, List.mem_map] at h
  obtain ⟨c, _, hc⟩ := h
  subst hc
  exact catCount_le_length c xs

/-- L1 distance on `ℕ` lists equals the L1 distance on the same lists
    cast to `ℤ`. Pure list induction, no Int64. -/
private theorem listIntL1_dist_map_natCast_eq_listNatL1 :
    ∀ (xs ys : List ℕ),
    ListIntL1.dist (xs.map (·: ℕ → ℤ)) (ys.map (·: ℕ → ℤ)) = ListNatL1.dist xs ys
  | [], [] => by simp
  | [], y :: ys => by
      have ih := listIntL1_dist_map_natCast_eq_listNatL1 [] ys
      simp only [List.map_nil, List.map_cons, ListIntL1.dist_nil_cons,
                 ListNatL1.dist_nil_cons, Int.natAbs_natCast] at *
      omega
  | x :: xs, [] => by
      have ih := listIntL1_dist_map_natCast_eq_listNatL1 xs []
      simp only [List.map_nil, List.map_cons, ListIntL1.dist_cons_nil,
                 ListNatL1.dist_cons_nil, Int.natAbs_natCast] at *
      omega
  | x :: xs, y :: ys => by
      have ih := listIntL1_dist_map_natCast_eq_listNatL1 xs ys
      simp only [List.map_cons, ListIntL1.dist_cons_cons,
                 ListNatL1.dist_cons_cons, Metric.nat] at *
      split_ifs <;> omega

/-- When all cells of an ℕ list fit in `[0, 2^63)`, mapping through
    `Int64.ofNat` then back via `Int64.toInt` is the same as casting to ℤ.
    Used to bridge L1Int64 to L1Int (and then to L1Nat). -/
private theorem map_ofNat_toInt_eq_map_natCast
    (xs : List ℕ) (h : ∀ z ∈ xs, z < 2^63) :
    (xs.map Int64.ofNat).map Int64.toInt = xs.map (·: ℕ → ℤ) := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
      have hx : x < 2^63 := h x (by simp)
      have hxs : ∀ z ∈ xs, z < 2^63 := fun z hz => h z (by simp [hz])
      simp only [List.map_cons, Int64.toInt_ofNat_of_lt hx]
      rw [ih hxs]

/-- Pointwise: when both lists are bounded by `2^63`, the L1Int64 distance
    of their `Int64.ofNat`-lifts equals the L1Nat distance. The key per-cell
    fact is `Int64.toInt_ofNat_of_lt` (Lean core stdlib). -/
private theorem listIntL1_map_ofNat_toInt_dist_eq
    {xs ys : List ℕ}
    (hxs : ∀ z ∈ xs, z < 2^63) (hys : ∀ z ∈ ys, z < 2^63) :
    ListIntL1.dist ((xs.map Int64.ofNat).map Int64.toInt)
      ((ys.map Int64.ofNat).map Int64.toInt)
    = ListNatL1.dist xs ys := by
  rw [map_ofNat_toInt_eq_map_natCast xs hxs,
      map_ofNat_toInt_eq_map_natCast ys hys]
  exact listIntL1_dist_map_natCast_eq_listNatL1 xs ys

/-- L1 distance bound for `catHistInt64` lifted from
    `catHist_l1_le_lcsDist`. Requires both input lists' lengths to fit
    in `[0, 2^63)` so `Int64.ofNat` of any cell count is exact. -/
theorem catHistInt64_l1_le_lcsDist [DecidableEq α]
    (cats : List α) (hnodup : cats.Nodup)
    (xs ys : List α) (hxs : xs.length < 2^63) (hys : ys.length < 2^63) :
    Metric.l1Int64List.dist (catHistInt64 cats xs) (catHistInt64 cats ys)
      ≤ Metric.lcs.dist xs ys := by
  show ListIntL1.dist _ _ ≤ _
  unfold catHistInt64
  have hcxs : ∀ z ∈ catHist cats xs, z < 2^63 :=
    fun z hz => Nat.lt_of_le_of_lt (catHist_cells_le_length cats xs hz) hxs
  have hcys : ∀ z ∈ catHist cats ys, z < 2^63 :=
    fun z hz => Nat.lt_of_le_of_lt (catHist_cells_le_length cats ys hz) hys
  rw [listIntL1_map_ofNat_toInt_dist_eq hcxs hcys]
  exact catHist_l1_le_lcsDist cats hnodup xs ys

/-! ### Sum distance bound -/

section KeyedSum

variable {α : Type*} {κ : Type*} [DecidableEq κ]

def keyedSumPerTarget (t : κ) (key : α → Option κ) (val : α → ℤ)
    (xs : List α) : ℤ :=
  ((xs.filter (fun x => decide (key x = some t))).map val).sum

def keyedSumInt (targets : List κ) (key : α → Option κ) (val : α → ℤ)
    (xs : List α) : List ℤ :=
  targets.map (fun t => keyedSumPerTarget t key val xs)

@[simp] theorem keyedSumInt_nil (key : α → Option κ) (val : α → ℤ)
    (xs : List α) :
    keyedSumInt [] key val xs = [] := rfl

@[simp] theorem keyedSumInt_cons (t : κ) (targets : List κ)
    (key : α → Option κ) (val : α → ℤ) (xs : List α) :
    keyedSumInt (t :: targets) key val xs =
      keyedSumPerTarget t key val xs :: keyedSumInt targets key val xs := rfl

theorem keyedSumPerTarget_append (t : κ) (key : α → Option κ) (val : α → ℤ)
    (xs ys : List α) :
    keyedSumPerTarget t key val (xs ++ ys) =
      keyedSumPerTarget t key val xs + keyedSumPerTarget t key val ys := by
  simp [keyedSumPerTarget, List.filter_append, List.map_append, List.sum_append]

theorem keyedSumPerTarget_singleton (t : κ) (key : α → Option κ) (val : α → ℤ)
    (x : α) :
    keyedSumPerTarget t key val [x] = if key x = some t then val x else 0 := by
  by_cases h : key x = some t <;> simp [keyedSumPerTarget, h]

theorem keyedSumPerTarget_insert (t : κ) (key : α → Option κ) (val : α → ℤ)
    (x : α) (pre suf : List α) :
    keyedSumPerTarget t key val (pre ++ x :: suf) =
      keyedSumPerTarget t key val (pre ++ suf) +
        if key x = some t then val x else 0 := by
  rw [show pre ++ x :: suf = pre ++ ([x] ++ suf) by simp]
  rw [keyedSumPerTarget_append t key val pre ([x] ++ suf)]
  rw [keyedSumPerTarget_append t key val [x] suf]
  rw [keyedSumPerTarget_append t key val pre suf]
  rw [keyedSumPerTarget_singleton]
  omega

theorem keyedSumInt_insert_eq_of_forall_ne
    {targets : List κ} {key : α → Option κ} {val : α → ℤ} {x : α}
    (pre suf : List α) (hnot : ∀ t ∈ targets, key x ≠ some t) :
    keyedSumInt targets key val (pre ++ x :: suf) =
      keyedSumInt targets key val (pre ++ suf) := by
  induction targets with
  | nil => simp
  | cons t targets ih =>
      have ht : key x ≠ some t := hnot t (by simp)
      have htail : ∀ u ∈ targets, key x ≠ some u := by
        intro u hu
        exact hnot u (by simp [hu])
      have hcell :
          keyedSumPerTarget t key val (pre ++ x :: suf) =
            keyedSumPerTarget t key val (pre ++ suf) := by
        rw [keyedSumPerTarget_insert]
        simp [ht]
      simp only [keyedSumInt_cons]
      rw [hcell, ih htail]

theorem keyedSumInt_insert_l1_le
    (targets : List κ) (hnodup : targets.Nodup)
    (key : α → Option κ) (val : α → ℤ) (C : ℕ)
    (x : α) (pre suf : List α) (hx : (val x).natAbs ≤ C) :
    Metric.l1IntList.dist
      (keyedSumInt targets key val (pre ++ suf))
      (keyedSumInt targets key val (pre ++ x :: suf)) ≤ C := by
  show ListIntL1.dist
      (keyedSumInt targets key val (pre ++ suf))
      (keyedSumInt targets key val (pre ++ x :: suf)) ≤ C
  induction targets with
  | nil => simp
  | cons t targets ih =>
      simp at hnodup
      by_cases hkey : key x = some t
      · have htail_not : ∀ u ∈ targets, key x ≠ some u := by
          intro u hu huk
          have hut : u = t := by
            simp_all
          exact hnodup.1 (by simpa [hut] using hu)
        have htail_eq :=
          keyedSumInt_insert_eq_of_forall_ne
            (targets := targets) (key := key) (val := val) (x := x) pre suf htail_not
        simp only [keyedSumInt_cons, ListIntL1.dist_cons_cons]
        rw [htail_eq, ListIntL1.dist_self]
        have hhead :
            keyedSumPerTarget t key val (pre ++ x :: suf) =
              keyedSumPerTarget t key val (pre ++ suf) + val x := by
          rw [keyedSumPerTarget_insert]
          simp [hkey]
        rw [hhead]
        have habs :
            (keyedSumPerTarget t key val (pre ++ suf) -
              (keyedSumPerTarget t key val (pre ++ suf) + val x)).natAbs =
              (val x).natAbs := by
          rw [show keyedSumPerTarget t key val (pre ++ suf) -
              (keyedSumPerTarget t key val (pre ++ suf) + val x) = -val x by omega,
            Int.natAbs_neg]
        rw [habs]
        simpa using hx
      · have htail := ih hnodup.2
        simp only [keyedSumInt_cons, ListIntL1.dist_cons_cons]
        have hhead :
            keyedSumPerTarget t key val (pre ++ x :: suf) =
              keyedSumPerTarget t key val (pre ++ suf) := by
          rw [keyedSumPerTarget_insert]
          simp [hkey]
        rw [hhead]
        simpa using htail

theorem EditStep.keyedSumInt_l1_le_C
    {l₁ l₂ : List α} (h : EditStep l₁ l₂)
    (targets : List κ) (hnodup : targets.Nodup)
    (key : α → Option κ) (val : α → ℤ) (C : ℕ)
    (hC : ∀ x, (val x).natAbs ≤ C) :
    Metric.l1IntList.dist
      (keyedSumInt targets key val l₁)
      (keyedSumInt targets key val l₂) ≤ C := by
  cases h with
  | ins pre x suf =>
      simpa [Metric.l1IntList] using
        keyedSumInt_insert_l1_le targets hnodup key val C x pre suf (hC x)
  | del pre x suf =>
      rw [Metric.l1IntList.dist_symm]
      simpa [Metric.l1IntList] using
        keyedSumInt_insert_l1_le targets hnodup key val C x pre suf (hC x)

theorem EditPath.keyedSumInt_l1_bound
    {l₁ l₂ : List α} {n : ℕ} (h : EditPath l₁ l₂ n)
    (targets : List κ) (hnodup : targets.Nodup)
    (key : α → Option κ) (val : α → ℤ) (C : ℕ)
    (hC : ∀ x, (val x).natAbs ≤ C) :
    Metric.l1IntList.dist
      (keyedSumInt targets key val l₁)
      (keyedSumInt targets key val l₂) ≤ n * C := by
  induction h with
  | refl =>
      simp [Metric.l1IntList.dist_self]
  | @step l₁ l₂ l₃ n hs _ ih =>
      calc Metric.l1IntList.dist
              (keyedSumInt targets key val l₁)
              (keyedSumInt targets key val l₃)
          ≤ Metric.l1IntList.dist
              (keyedSumInt targets key val l₁)
              (keyedSumInt targets key val l₂) +
            Metric.l1IntList.dist
              (keyedSumInt targets key val l₂)
              (keyedSumInt targets key val l₃) :=
              Metric.l1IntList.dist_triangle _ _ _
        _ ≤ C + n * C := Nat.add_le_add
              (hs.keyedSumInt_l1_le_C targets hnodup key val C hC) ih
        _ = (n + 1) * C := by rw [Nat.add_mul]; omega

theorem keyedSumPerTarget_congr_val
    {t : κ} {key : α → Option κ} {val₁ val₂ : α → ℤ} {xs : List α}
    (hval : ∀ x ∈ xs, val₁ x = val₂ x) :
    keyedSumPerTarget t key val₁ xs = keyedSumPerTarget t key val₂ xs := by
  induction xs with
  | nil => simp [keyedSumPerTarget]
  | cons x xs ih =>
      have hx : val₁ x = val₂ x := hval x (by simp)
      have htail : ∀ y ∈ xs, val₁ y = val₂ y := by
        intro y hy
        exact hval y (by simp [hy])
      by_cases hkey : key x = some t
      · simpa [keyedSumPerTarget, hkey, hx] using ih htail
      · simpa [keyedSumPerTarget, hkey] using ih htail

theorem keyedSumInt_congr_val
    {targets : List κ} {key : α → Option κ} {val₁ val₂ : α → ℤ} {xs : List α}
    (hval : ∀ x ∈ xs, val₁ x = val₂ x) :
    keyedSumInt targets key val₁ xs = keyedSumInt targets key val₂ xs := by
  induction targets with
  | nil => simp
  | cons t targets ih =>
      simp [keyedSumInt_cons, keyedSumPerTarget_congr_val (t := t) hval, ih]

theorem keyedSumInt_l1_le_mul_lcsDist
    {targets : List κ} (hnodup : targets.Nodup)
    (key : α → Option κ) (val : α → ℤ) (C : ℕ)
    (xs ys : List α)
    (hxs : ∀ x ∈ xs, (val x).natAbs ≤ C)
    (hys : ∀ y ∈ ys, (val y).natAbs ≤ C) :
    Metric.l1IntList.dist
      (keyedSumInt targets key val xs)
      (keyedSumInt targets key val ys)
    ≤ Metric.lcs.dist xs ys * C := by
  classical
  let val' : α → ℤ := fun z => if z ∈ xs ∨ z ∈ ys then val z else 0
  have hC' : ∀ z, (val' z).natAbs ≤ C := by
    intro z
    by_cases hx : z ∈ xs
    · simp [val', hx, hxs z hx]
    · by_cases hy : z ∈ ys
      · simp [val', hx, hy, hys z hy]
      · simp [val', hx, hy]
  have hxs_val : ∀ z ∈ xs, val' z = val z := by
    intro z hz
    simp [val', hz]
  have hys_val : ∀ z ∈ ys, val' z = val z := by
    intro z hz
    simp [val', hz]
  rw [← keyedSumInt_congr_val (targets := targets) (key := key)
        (val₁ := val') (val₂ := val) (xs := xs) hxs_val]
  rw [← keyedSumInt_congr_val (targets := targets) (key := key)
        (val₁ := val') (val₂ := val) (xs := ys) hys_val]
  exact (lcsDist_spec xs ys).keyedSumInt_l1_bound targets hnodup key val' C hC'

end KeyedSum

/-! ### Clamped sum distance bound -/

/-- Clamp an integer to [lo, hi]. -/
def clampInt (lo hi : ℤ) (x : ℤ) : ℤ := max lo (min hi x)

theorem clampInt_bound (lo hi : ℤ) (hle : lo ≤ hi) (hlo : 0 ≤ -lo) (x : ℤ) :
    (clampInt lo hi x).natAbs ≤ max lo.natAbs hi.natAbs := by
  simp [clampInt]; omega

/-- The range of clampInt: hi - lo. -/
theorem clampInt_range (lo hi : ℤ) (hle : lo ≤ hi) (x : ℤ) :
    clampInt lo hi x - clampInt lo hi 0 ≤ hi - lo := by
  simp [clampInt]; omega

/-- Difference of two clamped values is bounded by hi - lo. -/
theorem clampInt_diff_bound (lo hi : ℤ) (hle : lo ≤ hi) (x y : ℤ) :
    (clampInt lo hi x - clampInt lo hi y).natAbs ≤ (hi - lo).natAbs := by
  simp [clampInt]; omega

/-- One insert/delete on a list where all |x| ≤ C changes sum by ≤ C. -/
private theorem EditStep.bounded_sum_dist {l₁ l₂ : List ℤ}
    (h : EditStep l₁ l₂) (C : ℕ)
    (hC₁ : ∀ x ∈ l₁, x.natAbs ≤ C) (hC₂ : ∀ x ∈ l₂, x.natAbs ≤ C) :
    Metric.int.dist l₁.sum l₂.sum ≤ C := by
  simp [Metric.int]
  cases h with
  | ins pre x suf =>
      have hx : x.natAbs ≤ C := hC₂ x (by simp [List.mem_append, List.mem_cons])
      simp [List.sum_append, List.sum_cons]; omega
  | del pre x suf =>
      have hx : x.natAbs ≤ C := hC₁ x (by simp [List.mem_append, List.mem_cons])
      simp [List.sum_append, List.sum_cons]; omega

/-- Clamped value is within [lo, hi]. -/
theorem clampInt_le (lo hi : ℤ) (hle : lo ≤ hi) (x : ℤ) :
    lo ≤ clampInt lo hi x ∧ clampInt lo hi x ≤ hi := by
  simp [clampInt]; omega

/-- One EditStep on original lists changes clamped sum by ≤ max(|lo|, |hi|). -/
private theorem EditStep.clampSum_step {l₁ l₂ : List ℤ}
    (h : EditStep l₁ l₂) (lo hi : ℤ) (hle : lo ≤ hi) :
    Metric.int.dist (l₁.map (clampInt lo hi)).sum (l₂.map (clampInt lo hi)).sum ≤
    max lo.natAbs hi.natAbs := by
  cases h with
  | ins pre x suf =>
      simp [List.map_append, List.sum_append, List.sum_cons, Metric.int]
      have := clampInt_le lo hi hle x; omega
  | del pre x suf =>
      simp [List.map_append, List.sum_append, List.sum_cons, Metric.int]
      have := clampInt_le lo hi hle x; omega

private theorem EditPath.clampSum_bound {l₁ l₂ : List ℤ} {n : ℕ}
    (h : EditPath l₁ l₂ n) (lo hi : ℤ) (hle : lo ≤ hi) :
    Metric.int.dist (l₁.map (clampInt lo hi)).sum (l₂.map (clampInt lo hi)).sum ≤
    n * max lo.natAbs hi.natAbs := by
  induction h with
  | refl => simp [Metric.int]
  | @step la lb lc m hs hp ih =>
      calc Metric.int.dist (la.map (clampInt lo hi)).sum (lc.map (clampInt lo hi)).sum
          ≤ Metric.int.dist (la.map (clampInt lo hi)).sum (lb.map (clampInt lo hi)).sum +
            Metric.int.dist (lb.map (clampInt lo hi)).sum (lc.map (clampInt lo hi)).sum :=
              Metric.int.dist_triangle _ _ _
        _ ≤ max lo.natAbs hi.natAbs + m * max lo.natAbs hi.natAbs :=
              Nat.add_le_add (hs.clampSum_step lo hi hle) ih
        _ = (m + 1) * max lo.natAbs hi.natAbs := by
              rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]

theorem clampSum_dist_le (l₁ l₂ : List ℤ) (lo hi : ℤ) (hle : lo ≤ hi) :
    Metric.int.dist (l₁.map (clampInt lo hi)).sum (l₂.map (clampInt lo hi)).sum ≤
    Metric.lcs.dist l₁ l₂ * max lo.natAbs hi.natAbs :=
  (lcsDist_spec l₁ l₂).clampSum_bound lo hi hle

/-! ### `catHistInt64` ↔ `catHist` round-trip -/

/-- Map identity helper: when every cell `z` of `xs` satisfies
    `z < 2^63`, mapping through `Int64.ofNat ∘ .toInt.toNat` is the
    identity. Pure list induction. -/
private theorem map_ofNat_toInt_toNat_eq_self
    (xs : List ℕ) (h : ∀ z ∈ xs, z < 2^63) :
    xs.map (fun n => (Int64.ofNat n).toInt.toNat) = xs := by
  induction xs with
  | nil => rfl
  | cons z zs ih =>
      have hz : z < 2^63 := h z (by simp)
      have hzs : ∀ y ∈ zs, y < 2^63 := fun y hy => h y (by simp [hy])
      simp only [List.map_cons]
      rw [Int64.toInt_ofNat_of_lt hz, Int.toNat_natCast]
      congr 1
      exact ih hzs

/-- When `xs.length < 2^63`, the Int64-tagged count vector round-trips
    back to its `ℕ` view via `.toInt.toNat`. Used by the L1-Laplace
    bridge (DP.lean): `valueCountsSeriesRule`'s output stores cells as
    `Int64`, but the universal-D `IsBounded l1NatList` witness in
    `PrivAggSeries.BoundRel` uses the `ℕ` view. -/
theorem catHistInt64_toNatList_eq [DecidableEq α]
    (cats : List α) (xs : List α) (hLen : xs.length < 2^63) :
    (catHistInt64 cats xs).map (fun c => c.toInt.toNat) = catHist cats xs := by
  unfold catHistInt64
  rw [List.map_map]
  -- Goal: (catHist cats xs).map (fun n => (Int64.ofNat n).toInt.toNat) = catHist cats xs
  have hcells : ∀ z ∈ catHist cats xs, z < 2^63 :=
    fun z hz => Nat.lt_of_le_of_lt (catHist_cells_le_length cats xs hz) hLen
  exact map_ofNat_toInt_toNat_eq_self _ hcells
