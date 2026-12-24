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
  Batch-only user-edit metric on `RawDataFrame`.

  Differences from `Metric.userRows`:

  * `UserStepBatch` has only `delete` / `insert` constructors. No
    `UserStep.edit` (single-row EditStep) degenerate case.
  * User identifier is `Option RawValue`: `none` covers rows that
    lack a `key` column, so batch operations can reach the empty
    list from any starting `RawDataFrame`. This restores totality
    (every pair of row lists is connected by some path) without
    relying on the row-level edit case.

  The bridge theorem (`lcs.dist ≤ k * userBatchDist`) becomes
  proof-engineering-tractable because `UserStep.edit` — which can
  push per-user counts above `k` and thus require path
  normalization — is absent.

-/
import PrivJail.Metric.List
import PrivJail.Raw.Pandas

namespace PrivJail

/-! Raw user-id accessors (`RawRow.userKey` / `hasUserKey`) and the
per-user truncation `RawRows.headKPerUser` are defined in
`PrivJail.Raw.Pandas` so they live next to the other extractable
DataFrame primitives. This file proves the metric-side properties:
`userBoundedBatch`, the user-batch metric / step / path, and the
bridge theorem `lcs.dist ≤ k * userBatchDist`. -/

/-! ### `userBounded` predicate -/

/-- Every Option-valued user `u` occurs at most `k` times in `l`'s
    `key` column. -/
def userBoundedBatch (key k : ℕ) (l : List RawRow) : Prop :=
  ∀ u : Option RawValue, (l.filter (RawRow.hasUserKey key u)).length ≤ k

theorem userBoundedBatch_nil (key k : ℕ) : userBoundedBatch key k [] := by
  intro u; simp

/-- `eraseUserKey u xs` preserves the per-user bound for every user
    (the deleted user has 0 rows; others have a sublist of their
    original count). -/
theorem userBoundedBatch_eraseUserKey (key k : ℕ) (u : Option RawValue)
    (xs : List RawRow) (hxs : userBoundedBatch key k xs) :
    userBoundedBatch key k (RawRows.eraseUserKey key u xs) := by
  intro v
  unfold RawRows.eraseUserKey
  have hsub : (xs.filter (fun row => !RawRow.hasUserKey key u row)).Sublist xs :=
    List.filter_sublist
  have : ((xs.filter (fun row => !RawRow.hasUserKey key u row)).filter
            (RawRow.hasUserKey key v)).Sublist
            (xs.filter (RawRow.hasUserKey key v)) :=
    hsub.filter (RawRow.hasUserKey key v)
  exact Nat.le_trans this.length_le (hxs v)

/-- `userBoundedBatch` is preserved by taking any sublist: dropping
    rows can only decrease per-user counts. Used by
    `maskUserDataFrameRule.metadata_sound` to lift the user-batch frequency
    cap through `maskRows` (whose output is a sublist of the input). -/
theorem userBoundedBatch_sublist (key k : ℕ) {xs ys : List RawRow}
    (hsub : ys.Sublist xs) (h : userBoundedBatch key k xs) :
    userBoundedBatch key k ys := by
  intro u
  have hsub_f : (ys.filter (RawRow.hasUserKey key u)).Sublist
      (xs.filter (RawRow.hasUserKey key u)) :=
    hsub.filter _
  exact Nat.le_trans hsub_f.length_le (h u)

/-! ### EditPath cons-lifting helpers (shared utility) -/

/-- An `EditStep` lifts to a longer list by prepending any element. -/
theorem EditStep.cons_left {α : Type*} (a : α) {l₁ l₂ : List α}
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

/-- An `EditPath` lifts to a longer list by prepending any element. -/
theorem EditPath.cons_left {α : Type*} (a : α) :
    {l₁ l₂ : List α} → {n : ℕ} → EditPath l₁ l₂ n → EditPath (a :: l₁) (a :: l₂) n
  | _, _, _, .refl _ => .refl _
  | _, _, _, .step hs hp => .step (EditStep.cons_left a hs) (EditPath.cons_left a hp)

/-- Walk `xs` removing every row that satisfies `p`. The resulting
    `EditPath` has length equal to the count of removed rows. -/
theorem EditPath.filter_remove (p : RawRow → Bool) :
    (xs : List RawRow) →
    EditPath xs (xs.filter (fun row => !p row)) (xs.filter p).length
  | [] => by simp; exact .refl _
  | a :: rest => by
      by_cases ha : p a
      · have hf₁ : (a :: rest).filter (fun row => !p row)
                  = rest.filter (fun row => !p row) := by
          simp [ha]
        have hf₂ : ((a :: rest).filter p).length
                  = (rest.filter p).length + 1 := by
          simp [ha]
        rw [hf₁, hf₂]
        have step1 : EditStep (a :: rest) rest := by
          have := EditStep.del (α := RawRow) [] a rest
          simpa using this
        have ih := EditPath.filter_remove p rest
        have hpath : EditPath (a :: rest) (rest.filter (fun row => !p row))
                  ((rest.filter p).length + 1) :=
          EditPath.step step1 ih
        exact hpath
      · have hf₁ : (a :: rest).filter (fun row => !p row)
                  = a :: rest.filter (fun row => !p row) := by
          simp [ha]
        have hf₂ : ((a :: rest).filter p).length = (rest.filter p).length := by
          simp [ha]
        rw [hf₁, hf₂]
        exact EditPath.cons_left a (EditPath.filter_remove p rest)

/-- Specialization: `EditPath xs (eraseUserKey key u xs) (count of u-rows)`. -/
theorem EditPath.eraseUserKey (key : ℕ) (u : Option RawValue) (xs : List RawRow) :
    EditPath xs (RawRows.eraseUserKey key u xs)
      (xs.filter (RawRow.hasUserKey key u)).length := by
  unfold RawRows.eraseUserKey
  exact EditPath.filter_remove (RawRow.hasUserKey key u) xs

/-! ### Row-type-generic batch-only step / path -/

/-- Remove every record with the selected canonical user identifier. -/
def eraseUserBy {Row : Type} (userId : Row → Option RawValue)
    (u : Option RawValue) (xs : List Row) : List Row :=
  xs.filter (fun row => !decide (userId row = u))

/-- A user-level delete/insert step over an arbitrary record type.

The step retains full record equality for unaffected users; `userId` only
selects the complete user group removed or inserted by the step. -/
inductive UserBatchStep {Row : Type} (userId : Row → Option RawValue) :
    List Row → List Row → Prop where
  | delete (u : Option RawValue) (xs : List Row) :
      UserBatchStep userId xs (eraseUserBy userId u xs)
  | insert (u : Option RawValue) (ys : List Row) :
      UserBatchStep userId (eraseUserBy userId u ys) ys

theorem UserBatchStep.symm {Row : Type} {userId : Row → Option RawValue}
    {xs ys : List Row} (h : UserBatchStep userId xs ys) :
    UserBatchStep userId ys xs :=
  match h with
  | .delete u l => .insert u l
  | .insert u l => .delete u l

/-- A finite path of whole-user insertions and deletions. -/
inductive UserBatchPath {Row : Type} (userId : Row → Option RawValue) :
    List Row → List Row → ℕ → Prop where
  | refl (l : List Row) : UserBatchPath userId l l 0
  | step {l₁ l₂ l₃ : List Row} {n : ℕ} :
      UserBatchStep userId l₁ l₂ → UserBatchPath userId l₂ l₃ n →
      UserBatchPath userId l₁ l₃ (n + 1)

theorem UserBatchPath.append {Row : Type}
    {userId : Row → Option RawValue} {l₁ l₂ l₃ : List Row} {m n : ℕ}
    (h₁ : UserBatchPath userId l₁ l₂ m)
    (h₂ : UserBatchPath userId l₂ l₃ n) :
    UserBatchPath userId l₁ l₃ (m + n) := by
  induction h₁ with
  | refl => simp; exact h₂
  | step hs _ ih =>
      have h := UserBatchPath.step hs (ih h₂)
      convert h using 1; omega

theorem UserBatchPath.reverse {Row : Type}
    {userId : Row → Option RawValue} {l₁ l₂ : List Row} {n : ℕ}
    (h : UserBatchPath userId l₁ l₂ n) :
    UserBatchPath userId l₂ l₁ n := by
  induction h with
  | refl => exact .refl _
  | step hs _ ih =>
      simpa using ih.append (.step hs.symm (.refl _))

private theorem eraseUserBy_length_lt {Row : Type}
    (userId : Row → Option RawValue) (a : Row) (rest : List Row) :
    (eraseUserBy userId (userId a) (a :: rest)).length <
      (a :: rest).length := by
  unfold eraseUserBy
  simp only [List.filter_cons, decide_true, Bool.not_true, Bool.false_eq_true,
    ↓reduceIte]
  exact Nat.lt_succ_of_le (List.length_filter_le _ _)

private theorem userBatchPath_to_nil_aux {Row : Type}
    (userId : Row → Option RawValue) :
    (bound : ℕ) → (xs : List Row) → xs.length ≤ bound →
      ∃ n, UserBatchPath userId xs [] n
  | 0, xs, hle => by
      cases xs with
      | nil => exact ⟨0, .refl _⟩
      | cons _ _ => simp at hle
  | _ + 1, [], _ => ⟨0, .refl _⟩
  | bound + 1, a :: rest, hle => by
      have hstep : UserBatchStep userId (a :: rest)
          (eraseUserBy userId (userId a) (a :: rest)) :=
        .delete (userId a) (a :: rest)
      have hlen : (eraseUserBy userId (userId a) (a :: rest)).length ≤
          bound := by
        have := eraseUserBy_length_lt userId a rest
        omega
      obtain ⟨n, hpath⟩ := userBatchPath_to_nil_aux userId bound
        (eraseUserBy userId (userId a) (a :: rest)) hlen
      exact ⟨n + 1, .step hstep hpath⟩

theorem UserBatchPath.exists_path {Row : Type}
    (userId : Row → Option RawValue) (xs ys : List Row) :
    ∃ n, UserBatchPath userId xs ys n := by
  obtain ⟨m, hxs⟩ := userBatchPath_to_nil_aux userId xs.length xs rfl.le
  obtain ⟨n, hys⟩ := userBatchPath_to_nil_aux userId ys.length ys rfl.le
  exact ⟨m + n, hxs.append hys.reverse⟩

/-- Shortest whole-user path length for an arbitrary record projection. -/
noncomputable def userBatchDistBy {Row : Type}
    (userId : Row → Option RawValue) (xs ys : List Row) : ℕ :=
  @Nat.find (UserBatchPath userId xs ys) (Classical.decPred _)
    (UserBatchPath.exists_path userId xs ys)

theorem userBatchDistBy_spec {Row : Type}
    (userId : Row → Option RawValue) (xs ys : List Row) :
    UserBatchPath userId xs ys (userBatchDistBy userId xs ys) :=
  @Nat.find_spec (UserBatchPath userId xs ys) (Classical.decPred _)
    (UserBatchPath.exists_path userId xs ys)

theorem userBatchDistBy_le {Row : Type}
    {userId : Row → Option RawValue} {xs ys : List Row} {n : ℕ}
    (h : UserBatchPath userId xs ys n) :
    userBatchDistBy userId xs ys ≤ n :=
  @Nat.find_min' (UserBatchPath userId xs ys) (Classical.decPred _)
    (UserBatchPath.exists_path userId xs ys) n h

theorem eraseUserBy_map {Src Dst : Type}
    (srcUserId : Src → Option RawValue)
    (dstUserId : Dst → Option RawValue) (f : Src → Dst)
    (huser : ∀ row, dstUserId (f row) = srcUserId row)
    (u : Option RawValue) (xs : List Src) :
    eraseUserBy dstUserId u (xs.map f) =
      (eraseUserBy srcUserId u xs).map f := by
  induction xs with
  | nil => rfl
  | cons row xs ih =>
      simp only [eraseUserBy, List.map_cons, List.filter_cons] at ih ⊢
      rw [huser row, ih]
      by_cases hkeep : (!decide (srcUserId row = u)) = true <;>
        simp [hkeep]

theorem UserBatchStep.map {Src Dst : Type}
    {srcUserId : Src → Option RawValue}
    {dstUserId : Dst → Option RawValue} (f : Src → Dst)
    (huser : ∀ row, dstUserId (f row) = srcUserId row)
    {xs ys : List Src} (h : UserBatchStep srcUserId xs ys) :
    UserBatchStep dstUserId (xs.map f) (ys.map f) := by
  cases h with
  | delete u xs =>
      rw [← eraseUserBy_map srcUserId dstUserId f huser u xs]
      exact .delete u (xs.map f)
  | insert u ys =>
      rw [← eraseUserBy_map srcUserId dstUserId f huser u ys]
      exact .insert u (ys.map f)

theorem UserBatchPath.map {Src Dst : Type}
    {srcUserId : Src → Option RawValue}
    {dstUserId : Dst → Option RawValue} (f : Src → Dst)
    (huser : ∀ row, dstUserId (f row) = srcUserId row)
    {xs ys : List Src} {n : ℕ} (h : UserBatchPath srcUserId xs ys n) :
    UserBatchPath dstUserId (xs.map f) (ys.map f) n := by
  induction h with
  | refl => exact .refl _
  | step hs _ ih => exact .step (hs.map f huser) ih

theorem eraseUserBy_filter_map {Src Dst : Type}
    (srcUserId : Src → Option RawValue)
    (dstUserId : Dst → Option RawValue) (f : Src → Dst)
    (keep : Src → Bool)
    (huser : ∀ row, keep row = true → dstUserId (f row) = srcUserId row)
    (u : Option RawValue) (xs : List Src) :
    eraseUserBy dstUserId u
        ((xs.filter keep).map f) =
      ((eraseUserBy srcUserId u xs).filter keep).map f := by
  induction xs with
  | nil => rfl
  | cons row xs ih =>
      unfold eraseUserBy at ih ⊢
      cases hkeep : keep row with
      | false => simp [hkeep, ih]
      | true =>
          by_cases hid : srcUserId row = u
          · have hdst : dstUserId (f row) = u :=
              (huser row hkeep).trans hid
            simp [hkeep, hid, hdst, ih]
          · have hdst : ¬ dstUserId (f row) = u := by
              rw [huser row hkeep]
              exact hid
            simp [hkeep, hid, hdst, ih]

theorem UserBatchStep.filterMap {Src Dst : Type}
    {srcUserId : Src → Option RawValue}
    {dstUserId : Dst → Option RawValue} (f : Src → Dst)
    (keep : Src → Bool)
    (huser : ∀ row, keep row = true → dstUserId (f row) = srcUserId row)
    {xs ys : List Src} (h : UserBatchStep srcUserId xs ys) :
    UserBatchStep dstUserId
      ((xs.filter keep).map f)
      ((ys.filter keep).map f) := by
  cases h with
  | delete u xs =>
      rw [← eraseUserBy_filter_map srcUserId dstUserId f keep huser u xs]
      exact .delete u _
  | insert u ys =>
      rw [← eraseUserBy_filter_map srcUserId dstUserId f keep huser u ys]
      exact .insert u _

theorem UserBatchPath.filterMap {Src Dst : Type}
    {srcUserId : Src → Option RawValue}
    {dstUserId : Dst → Option RawValue} (f : Src → Dst)
    (keep : Src → Bool)
    (huser : ∀ row, keep row = true → dstUserId (f row) = srcUserId row)
    {xs ys : List Src} {n : ℕ} (h : UserBatchPath srcUserId xs ys n) :
    UserBatchPath dstUserId
      ((xs.filter keep).map f)
      ((ys.filter keep).map f) n := by
  induction h with
  | refl => exact .refl _
  | step hs _ ih => exact .step (hs.filterMap f keep huser) ih

theorem eraseUserBy_filterMap_userId {Row : Type}
    (userId : Row → Option RawValue) (u : Option RawValue)
    (xs : List Row) :
    (eraseUserBy userId u xs).filterMap userId =
      eraseUserBy (fun value : RawValue => some value) u
        (xs.filterMap userId) := by
  induction xs with
  | nil => rfl
  | cons row xs ih =>
      unfold eraseUserBy at ih ⊢
      cases hrow : userId row with
      | none =>
          cases u <;> simp [hrow, ih]
      | some value =>
          cases u with
          | none => simp [hrow, ih]
          | some target =>
              by_cases h : value = target <;>
                simp [hrow, h, ih]

theorem UserBatchStep.filterMap_userId {Row : Type}
    {userId : Row → Option RawValue} {xs ys : List Row}
    (h : UserBatchStep userId xs ys) :
    UserBatchStep (fun value : RawValue => some value)
      (xs.filterMap userId) (ys.filterMap userId) := by
  cases h with
  | delete u xs =>
      rw [eraseUserBy_filterMap_userId]
      exact .delete u (xs.filterMap userId)
  | insert u ys =>
      rw [eraseUserBy_filterMap_userId]
      exact .insert u (ys.filterMap userId)

theorem UserBatchPath.filterMap_userId {Row : Type}
    {userId : Row → Option RawValue} {xs ys : List Row} {n : ℕ}
    (h : UserBatchPath userId xs ys n) :
    UserBatchPath (fun value : RawValue => some value)
      (xs.filterMap userId) (ys.filterMap userId) n := by
  induction h with
  | refl => exact .refl _
  | step hs _ ih => exact .step hs.filterMap_userId ih

theorem userBatchDistBy_map_le {Src Dst : Type}
    (srcUserId : Src → Option RawValue)
    (dstUserId : Dst → Option RawValue) (f : Src → Dst)
    (huser : ∀ row, dstUserId (f row) = srcUserId row)
    (xs ys : List Src) :
    userBatchDistBy dstUserId (xs.map f) (ys.map f) ≤
      userBatchDistBy srcUserId xs ys :=
  userBatchDistBy_le
    ((userBatchDistBy_spec srcUserId xs ys).map f huser)

theorem userBatchDistBy_map_le_of_valid {Src Dst : Type}
    (srcUserId : Src → Option RawValue)
    (dstUserId : Dst → Option RawValue) (f : Src → Dst)
    (Valid : Src → Prop)
    (huser : ∀ row, Valid row → dstUserId (f row) = srcUserId row)
    (xs ys : List Src)
    (hvalid : ∀ row ∈ xs, Valid row)
    (hvalid' : ∀ row ∈ ys, Valid row) :
    userBatchDistBy dstUserId (xs.map f) (ys.map f) ≤
      userBatchDistBy srcUserId xs ys := by
  classical
  let keep : Src → Bool := fun row => decide (Valid row)
  have hkeep : ∀ row, keep row = true →
      dstUserId (f row) = srcUserId row := by
    intro row hrow
    exact huser row (of_decide_eq_true hrow)
  have hxs : xs.filter keep = xs := by
    apply List.filter_eq_self.mpr
    intro row hrow
    simp [keep, hvalid row hrow]
  have hys : ys.filter keep = ys := by
    apply List.filter_eq_self.mpr
    intro row hrow
    simp [keep, hvalid' row hrow]
  apply userBatchDistBy_le
  simpa [hxs, hys] using
    (userBatchDistBy_spec srcUserId xs ys).filterMap f keep hkeep

theorem userBatchDistBy_filterMap_userId_le {Row : Type}
    (userId : Row → Option RawValue) (xs ys : List Row) :
    userBatchDistBy (fun value : RawValue => some value)
        (xs.filterMap userId) (ys.filterMap userId) ≤
      userBatchDistBy userId xs ys :=
  userBatchDistBy_le
    (userBatchDistBy_spec userId xs ys).filterMap_userId

/-- Generic user-batch metric, retaining complete record values while using
`userId` to select whole-user insert/delete groups. -/
def Metric.userBatchByImpl {Row : Type}
    (_userId : Row → Option RawValue) : Metric (List Row) where
  dist _ _ := 0
  dist_self _ := rfl
  dist_symm _ _ := rfl
  dist_triangle _ _ _ := Nat.zero_le _

@[implemented_by Metric.userBatchByImpl]
noncomputable def Metric.userBatchBy {Row : Type}
    (userId : Row → Option RawValue) : Metric (List Row) where
  dist xs ys := userBatchDistBy userId xs ys
  dist_self xs := Nat.le_zero.mp (userBatchDistBy_le (.refl xs))
  dist_symm xs ys := Nat.le_antisymm
    (userBatchDistBy_le (userBatchDistBy_spec userId ys xs).reverse)
    (userBatchDistBy_le (userBatchDistBy_spec userId xs ys).reverse)
  dist_triangle xs ys zs :=
    userBatchDistBy_le
      ((userBatchDistBy_spec userId xs ys).append
        (userBatchDistBy_spec userId ys zs))

theorem Metric.userBatchBy_map_le {Src Dst : Type}
    (srcUserId : Src → Option RawValue)
    (dstUserId : Dst → Option RawValue) (f : Src → Dst)
    (huser : ∀ row, dstUserId (f row) = srcUserId row)
    (xs ys : List Src) :
    (Metric.userBatchBy dstUserId).dist (xs.map f) (ys.map f) ≤
      (Metric.userBatchBy srcUserId).dist xs ys :=
  userBatchDistBy_map_le srcUserId dstUserId f huser xs ys

theorem Metric.userBatchBy_map_le_of_valid {Src Dst : Type}
    (srcUserId : Src → Option RawValue)
    (dstUserId : Dst → Option RawValue) (f : Src → Dst)
    (Valid : Src → Prop)
    (huser : ∀ row, Valid row → dstUserId (f row) = srcUserId row)
    (xs ys : List Src)
    (hvalid : ∀ row ∈ xs, Valid row)
    (hvalid' : ∀ row ∈ ys, Valid row) :
    (Metric.userBatchBy dstUserId).dist (xs.map f) (ys.map f) ≤
      (Metric.userBatchBy srcUserId).dist xs ys :=
  userBatchDistBy_map_le_of_valid srcUserId dstUserId f Valid huser
    xs ys hvalid hvalid'

theorem Metric.userBatchBy_filterMap_userId_le {Row : Type}
    (userId : Row → Option RawValue) (xs ys : List Row) :
    (Metric.userBatchBy (fun value : RawValue => some value)).dist
        (xs.filterMap userId) (ys.filterMap userId) ≤
      (Metric.userBatchBy userId).dist xs ys :=
  userBatchDistBy_filterMap_userId_le userId xs ys

/-- Row-specialized aliases over the generic path model. -/
abbrev UserStepBatch (key : ℕ) : List RawRow → List RawRow → Prop :=
  UserBatchStep (RawRow.userKey key)

namespace UserStepBatch

def delete {key : ℕ} (u : Option RawValue) (xs : List RawRow) :
    UserStepBatch key xs (RawRows.eraseUserKey key u xs) := by
  simpa [UserStepBatch, eraseUserBy, RawRows.eraseUserKey,
    RawRow.hasUserKey] using
      (UserBatchStep.delete (userId := RawRow.userKey key) u xs)

def insert {key : ℕ} (u : Option RawValue) (ys : List RawRow) :
    UserStepBatch key (RawRows.eraseUserKey key u ys) ys := by
  simpa [UserStepBatch, eraseUserBy, RawRows.eraseUserKey,
    RawRow.hasUserKey] using
      (UserBatchStep.insert (userId := RawRow.userKey key) u ys)

end UserStepBatch

@[simp] theorem eraseUserBy_userKey (key : ℕ) (u : Option RawValue)
    (xs : List RawRow) :
    eraseUserBy (RawRow.userKey key) u xs =
      RawRows.eraseUserKey key u xs := by
  rfl

theorem UserStepBatch.symm {key : ℕ} {xs ys : List RawRow}
    (h : UserStepBatch key xs ys) : UserStepBatch key ys xs :=
  UserBatchStep.symm h

abbrev UserPathBatch (key : ℕ) : List RawRow → List RawRow → ℕ → Prop :=
  UserBatchPath (RawRow.userKey key)

namespace UserPathBatch

def refl {key : ℕ} (xs : List RawRow) : UserPathBatch key xs xs 0 :=
  UserBatchPath.refl xs

def step {key : ℕ} {l₁ l₂ l₃ : List RawRow} {n : ℕ}
    (hs : UserStepBatch key l₁ l₂) (hp : UserPathBatch key l₂ l₃ n) :
    UserPathBatch key l₁ l₃ (n + 1) :=
  UserBatchPath.step hs hp

end UserPathBatch

theorem UserPathBatch.append {key : ℕ} {l₁ l₂ l₃ : List RawRow} {m n : ℕ}
    (h₁ : UserPathBatch key l₁ l₂ m) (h₂ : UserPathBatch key l₂ l₃ n) :
    UserPathBatch key l₁ l₃ (m + n) :=
  UserBatchPath.append h₁ h₂

theorem UserPathBatch.reverse {key : ℕ} {l₁ l₂ : List RawRow} {n : ℕ}
    (h : UserPathBatch key l₁ l₂ n) : UserPathBatch key l₂ l₁ n := by
  exact UserBatchPath.reverse h

/-! ### Per-step lcs cost bound under endpoint invariants -/

/-- For a single batch step under endpoint invariants, the row-LCS
    distance is bounded by `k`. Two cases (delete / insert) — no
    edit case to consider, and no `1 ≤ k` side condition. -/
theorem UserStepBatch.lcsDist_bound {key k : ℕ}
    {xs ys : List RawRow}
    (hxs : userBoundedBatch key k xs) (hys : userBoundedBatch key k ys)
    (h : UserStepBatch key xs ys) : Metric.lcs.dist xs ys ≤ k := by
  cases h with
  | delete u =>
      have hpath := EditPath.eraseUserKey key u xs
      have hcost : Metric.lcs.dist xs (RawRows.eraseUserKey key u xs)
              ≤ (xs.filter (RawRow.hasUserKey key u)).length :=
        EditPath.lcsDist_le hpath
      exact Nat.le_trans hcost (hxs u)
  | insert u =>
      have hpath := (EditPath.eraseUserKey key u ys).reverse
      have hcost : Metric.lcs.dist (RawRows.eraseUserKey key u ys) ys
              ≤ (ys.filter (RawRow.hasUserKey key u)).length :=
        EditPath.lcsDist_le hpath
      exact Nat.le_trans hcost (hys u)

/-! ### Totality: every list reaches `[]`

    Strong induction on the list length. Each step deletes all rows
    of one Option-RawValue user identifier, strictly reducing length
    (we pick the user of the head row, which guarantees removal). -/

private theorem RawRows.eraseUserKey_length_lt {key : ℕ}
    (u : Option RawValue) (a : RawRow) (rest : List RawRow)
    (hu : RawRow.userKey key a = u) :
    (RawRows.eraseUserKey key u (a :: rest)).length < (a :: rest).length := by
  unfold RawRows.eraseUserKey
  show ((a :: rest).filter (fun row => !RawRow.hasUserKey key u row)).length
      < (a :: rest).length
  rw [List.filter_cons]
  have ha : RawRow.hasUserKey key u a = true := by
    unfold RawRow.hasUserKey; simp [hu]
  simp [ha]
  have hsub : (rest.filter (fun row => !RawRow.hasUserKey key u row)).length
              ≤ rest.length :=
    List.length_filter_le _ _
  exact Nat.lt_succ_of_le hsub

private theorem userPathBatch_to_nil_aux (key : ℕ) :
    (bound : ℕ) → (l : List RawRow) → l.length ≤ bound →
    ∃ n, UserPathBatch key l [] n
  | 0, l, hle => by
      cases l with
      | nil => exact ⟨0, .refl _⟩
      | cons _ _ => simp at hle
  | _ + 1, [], _ => ⟨0, .refl _⟩
  | bound + 1, a :: rest, hle => by
      let u : Option RawValue := RawRow.userKey key a
      have hstep : UserStepBatch key (a :: rest)
                    (RawRows.eraseUserKey key u (a :: rest)) :=
        .delete u (a :: rest)
      have hlen : (RawRows.eraseUserKey key u (a :: rest)).length ≤ bound := by
        have := RawRows.eraseUserKey_length_lt u a rest rfl
        omega
      obtain ⟨m, hpath⟩ :=
        userPathBatch_to_nil_aux key bound
          (RawRows.eraseUserKey key u (a :: rest)) hlen
      exact ⟨m + 1, .step hstep hpath⟩

/-- Every row list reaches the empty list by batch user-deletes. -/
theorem userPathBatch_to_nil (key : ℕ) (l : List RawRow) :
    ∃ n, UserPathBatch key l [] n :=
  userPathBatch_to_nil_aux key l.length l (Nat.le_refl _)

/-- Totality: any two row lists are connected, via `[]` as
    intermediary. -/
theorem UserPathBatch.exists_path (key : ℕ) (l₁ l₂ : List RawRow) :
    ∃ n, UserPathBatch key l₁ l₂ n := by
  obtain ⟨m, h₁⟩ := userPathBatch_to_nil key l₁
  obtain ⟨n, h₂⟩ := userPathBatch_to_nil key l₂
  exact ⟨m + n, h₁.append h₂.reverse⟩

/-! ### `userBatchDist` -/

noncomputable def userBatchDist (key : ℕ) (l₁ l₂ : List RawRow) : ℕ :=
  userBatchDistBy (RawRow.userKey key) l₁ l₂

theorem userBatchDist_spec (key : ℕ) (l₁ l₂ : List RawRow) :
    UserPathBatch key l₁ l₂ (userBatchDist key l₁ l₂) :=
  userBatchDistBy_spec (RawRow.userKey key) l₁ l₂

theorem userBatchDist_le {key : ℕ} {l₁ l₂ : List RawRow} {n : ℕ}
    (h : UserPathBatch key l₁ l₂ n) : userBatchDist key l₁ l₂ ≤ n :=
  userBatchDistBy_le h

/-! ### `Metric.userBatch` value -/

/-- Computable runtime stub. The real `userBatchDist` is
    noncomputable (`Nat.find` over a non-decidable predicate). -/
def Metric.userBatchImpl (_key : ℕ) : Metric RawDataFrame where
  dist _ _ := 0
  dist_self _ := rfl
  dist_symm _ _ := rfl
  dist_triangle _ _ _ := Nat.zero_le _

/-- Batch-only user-edit metric on `RawDataFrame`. -/
@[implemented_by Metric.userBatchImpl]
noncomputable def Metric.userBatch (key : ℕ) : Metric RawDataFrame where
  dist a b := userBatchDist key a.rows b.rows
  dist_self a := Nat.le_zero.mp (userBatchDist_le (.refl a.rows))
  dist_symm a b := Nat.le_antisymm
    (userBatchDist_le (userBatchDist_spec key b.rows a.rows).reverse)
    (userBatchDist_le (userBatchDist_spec key a.rows b.rows).reverse)
  dist_triangle a b c :=
    userBatchDist_le
      ((userBatchDist_spec key a.rows b.rows).append
        (userBatchDist_spec key b.rows c.rows))

/-! ### `Metric.userBatchRows`

    A `List RawRow`-level wrapper around `Metric.userBatch key`.
    Needed so that `AlignSource` (which holds `src : DB → List σ`,
    `metric : Metric (List σ)`) can use a user-edit-style metric for
    DataFrame sources.

    Distance is just `Metric.userBatch key` applied to the rows
    wrapped back into `RawDataFrame`. All three metric laws lift
    pointwise. -/
def Metric.userBatchRowsImpl (_key : ℕ) : Metric (List RawRow) where
  dist _ _ := 0
  dist_self _ := rfl
  dist_symm _ _ := rfl
  dist_triangle _ _ _ := Nat.zero_le _

@[implemented_by Metric.userBatchRowsImpl]
noncomputable def Metric.userBatchRows (key : ℕ) : Metric (List RawRow) :=
  Metric.userBatchBy (RawRow.userKey key)

/-- `Metric.userBatch key` on `RawDataFrame` agrees definitionally with
    `Metric.userBatchRows key` on the underlying row lists. -/
theorem Metric.userBatch_eq_userBatchRows (key : ℕ)
    (a b : RawDataFrame) :
    (Metric.userBatch key).dist a b
      = (Metric.userBatchRows key).dist a.rows b.rows := rfl

/-! ### Properties of `headKPerUser`

`RawRows.headKPerUser` and its structural unfolding lemmas
(`headKPerUserAux_nil`, `headKPerUserAux_cons`) are defined in
`PrivJail.Raw.Pandas`. Here we prove the metric-relevant properties:
per-user boundedness, commutation with `eraseUserKey`, and sublistness.
These properties are the foundation for the 1-Lipschitz lift to the
user-batch metric. -/

namespace RawRows

/-! #### Per-user bound -/

private theorem hasUserKey_eq_decide (key : ℕ) (u : Option RawValue) (a : RawRow) :
    RawRow.hasUserKey key u a = decide (RawRow.userKey key a = u) := rfl

/-- Per-user count invariant: for any `v`, the count of `v`-rows produced
    from `rest` (with `seen` already processed), plus the count of `v`-rows
    already in `seen` (capped at `k`), is at most `k`.

    At `seen = []` this collapses to `out.length ≤ k`. -/
private theorem headKPerUserAux_filter_length_le (key k : ℕ) :
    ∀ (seen rest : List RawRow) (v : Option RawValue),
      ((headKPerUserAux key k seen rest).filter (RawRow.hasUserKey key v)).length
        + (seen.filter (RawRow.hasUserKey key v)).length.min k ≤ k := by
  intro seen rest
  induction rest generalizing seen with
  | nil =>
      intro v
      simp only [headKPerUserAux_nil, List.filter_nil, List.length_nil, Nat.zero_add]
      exact Nat.min_le_right _ _
  | cons a rest ih =>
      intro v
      rw [headKPerUserAux_cons]
      simp only
      -- Split: is a's userKey equal to v?
      by_cases ha : RawRow.userKey key a = v
      · -- a satisfies `hasUserKey key v`
        have ha_user : RawRow.hasUserKey key v a = true := by
          rw [hasUserKey_eq_decide, ha]; simp
        -- v-count in seen ++ [a] = seen-v-count + 1
        have hsa_len :
            ((seen ++ [a]).filter (RawRow.hasUserKey key v)).length =
              (seen.filter (RawRow.hasUserKey key v)).length + 1 := by
          rw [List.filter_append]; simp [ha_user]
        -- a's userKey = v, so cnt for the if-test (cntU at u = v):
        -- cntU = seen-v-count.
        have hcnt_eq :
            (seen.filter (RawRow.hasUserKey key (RawRow.userKey key a))).length =
              (seen.filter (RawRow.hasUserKey key v)).length := by rw [ha]
        rw [hcnt_eq]
        set seenV := (seen.filter (RawRow.hasUserKey key v)).length with hsV
        -- IH on (seen ++ [a]): out-rest-v + (seenV + 1).min k ≤ k
        have ih_sa := ih (seen ++ [a]) v
        rw [hsa_len] at ih_sa
        by_cases hlt : seenV < k
        · -- kept
          simp only [hlt, if_true]
          rw [List.filter_cons]
          simp only [ha_user, if_true, List.length_cons]
          have hmin1 : (seenV + 1).min k = seenV + 1 := Nat.min_eq_left hlt
          have hmin0 : seenV.min k = seenV := Nat.min_eq_left (Nat.le_of_lt hlt)
          rw [hmin1] at ih_sa; rw [hmin0]; omega
        · -- skipped
          simp only [hlt, if_false]
          have hge : k ≤ seenV := Nat.le_of_not_lt hlt
          have hmin1 : (seenV + 1).min k = k :=
            Nat.min_eq_right (Nat.le_succ_of_le hge)
          have hmin0 : seenV.min k = k := Nat.min_eq_right hge
          rw [hmin1] at ih_sa; rw [hmin0]; omega
      · -- a doesn't satisfy `hasUserKey key v`
        have ha_nuser : RawRow.hasUserKey key v a = false := by
          rw [hasUserKey_eq_decide]; simp [ha]
        have hsa_len :
            ((seen ++ [a]).filter (RawRow.hasUserKey key v)).length =
              (seen.filter (RawRow.hasUserKey key v)).length := by
          rw [List.filter_append]; simp [ha_nuser]
        have ih_sa := ih (seen ++ [a]) v
        rw [hsa_len] at ih_sa
        by_cases hlt : (seen.filter
            (RawRow.hasUserKey key (RawRow.userKey key a))).length < k
        · simp only [hlt, if_true]
          rw [List.filter_cons]
          simp only [ha_nuser]
          exact ih_sa
        · simp only [hlt]
          exact ih_sa

theorem userBoundedBatch_headKPerUser (key k : ℕ) (xs : List RawRow) :
    userBoundedBatch key k (headKPerUser key k xs) := by
  intro v
  have h := headKPerUserAux_filter_length_le key k [] xs v
  simp at h
  exact h

/-! #### Sublist (used for domain preservation) -/

private theorem headKPerUserAux_sublist (key k : ℕ) :
    ∀ (seen rest : List RawRow),
      (headKPerUserAux key k seen rest).Sublist rest := by
  intro seen rest
  induction rest generalizing seen with
  | nil => exact .slnil
  | cons a rest ih =>
      rw [headKPerUserAux_cons]
      simp only
      by_cases hlt : (seen.filter
          (RawRow.hasUserKey key (RawRow.userKey key a))).length < k
      · simp only [hlt, if_true]
        exact .cons_cons a (ih (seen ++ [a]))
      · simp only [hlt]
        exact .cons a (ih (seen ++ [a]))

theorem headKPerUser_sublist (key k : ℕ) (xs : List RawRow) :
    (headKPerUser key k xs).Sublist xs :=
  headKPerUserAux_sublist key k [] xs

/-! #### Commutation with `eraseUserKey`

The 1-Lipschitz property of `headKPerUser` on the user-batch metric
rests on this single equality: erasing user `u` and then taking the
head-k commutes with taking the head-k and then erasing user `u`.

Key observations underlying the proof:
- The if-test in `headKPerUserAux` depends on
  `(seen.filter (hasUserKey key (userKey key a))).length`. When the row
  `a` is *not* a `u`-row, the test value is unchanged by stripping
  `u`-rows from `seen` (since `hasUserKey key v` excludes `u`-rows when
  `v ≠ u`).
- When `a` is a `u`-row, the LHS doesn't process it (it's filtered out
  of input), and the RHS filters it out of output regardless of whether
  it was kept by the if-test. -/

private theorem headKPerUserAux_eraseUserKey_comm_aux (key k : ℕ)
    (u : Option RawValue) :
    ∀ (seen xs : List RawRow),
      headKPerUserAux key k (seen.filter (fun r => !RawRow.hasUserKey key u r))
                            (xs.filter (fun r => !RawRow.hasUserKey key u r))
      = (headKPerUserAux key k seen xs).filter
          (fun r => !RawRow.hasUserKey key u r) := by
  intro seen xs
  induction xs generalizing seen with
  | nil =>
      simp only [headKPerUserAux_nil, List.filter_nil]
  | cons a rest ih =>
      by_cases ha : RawRow.userKey key a = u
      · -- a is a u-row: filtered out of input, also of output
        have ha_user : RawRow.hasUserKey key u a = true := by
          rw [hasUserKey_eq_decide, ha]; simp
        have h_input_filter :
            ((a :: rest).filter (fun r => !RawRow.hasUserKey key u r))
              = rest.filter (fun r => !RawRow.hasUserKey key u r) := by
          rw [List.filter_cons]; simp [ha_user]
        have h_seen_a :
            ((seen ++ [a]).filter (fun r => !RawRow.hasUserKey key u r))
              = seen.filter (fun r => !RawRow.hasUserKey key u r) := by
          rw [List.filter_append]; simp [ha_user]
        rw [h_input_filter]
        rw [headKPerUserAux_cons]
        simp only
        by_cases hlt : (seen.filter
            (RawRow.hasUserKey key (RawRow.userKey key a))).length < k
        · simp only [hlt, if_true]
          rw [List.filter_cons]
          simp only [ha_user]
          simp only [Bool.not_true]
          have ih_sa := ih (seen ++ [a])
          rw [h_seen_a] at ih_sa
          exact ih_sa
        · simp only [hlt]
          have ih_sa := ih (seen ++ [a])
          rw [h_seen_a] at ih_sa
          exact ih_sa
      · -- a is a non-u row: passes input filter, kept in output filter
        have ha_nuser : RawRow.hasUserKey key u a = false := by
          rw [hasUserKey_eq_decide]; simp [ha]
        have h_input_filter :
            ((a :: rest).filter (fun r => !RawRow.hasUserKey key u r))
              = a :: rest.filter (fun r => !RawRow.hasUserKey key u r) := by
          rw [List.filter_cons]; simp [ha_nuser]
        have h_seen_a :
            ((seen ++ [a]).filter (fun r => !RawRow.hasUserKey key u r))
              = seen.filter (fun r => !RawRow.hasUserKey key u r) ++ [a] := by
          rw [List.filter_append]; simp [ha_nuser]
        -- The if-test value is the same on filtered seen vs original seen,
        -- because userKey key a ≠ u so hasUserKey on (userKey a) excludes u-rows.
        have h_seen_filter_eq :
            (seen.filter (fun r => !RawRow.hasUserKey key u r)).filter
              (RawRow.hasUserKey key (RawRow.userKey key a))
            = seen.filter (RawRow.hasUserKey key (RawRow.userKey key a)) := by
          rw [List.filter_filter]
          apply List.filter_congr
          intro r _
          by_cases hrk : RawRow.hasUserKey key (RawRow.userKey key a) r
          · -- hasUserKey key (userKey a) r = true ⇒ userKey r = userKey a ≠ u
            have hr_uk : RawRow.userKey key r = RawRow.userKey key a := by
              have : decide (RawRow.userKey key r = RawRow.userKey key a) = true := by
                rw [← hasUserKey_eq_decide]; exact hrk
              exact decide_eq_true_eq.mp this
            have hnf : RawRow.hasUserKey key u r = false := by
              rw [hasUserKey_eq_decide]; simp [hr_uk, ha]
            simp [hrk, hnf]
          · simp [hrk]
        have h_cnt_eq :
            ((seen.filter (fun r => !RawRow.hasUserKey key u r)).filter
              (RawRow.hasUserKey key (RawRow.userKey key a))).length
            = (seen.filter (RawRow.hasUserKey key (RawRow.userKey key a))).length := by
          rw [h_seen_filter_eq]
        rw [h_input_filter]
        rw [headKPerUserAux_cons]
        simp only
        rw [headKPerUserAux_cons]
        simp only
        rw [h_cnt_eq]
        by_cases hlt : (seen.filter
            (RawRow.hasUserKey key (RawRow.userKey key a))).length < k
        · simp only [hlt, if_true]
          rw [List.filter_cons]
          simp only [ha_nuser]
          simp only [Bool.not_false, if_true]
          have ih_sa := ih (seen ++ [a])
          rw [h_seen_a] at ih_sa
          rw [ih_sa]
        · simp only [hlt, if_false]
          have ih_sa := ih (seen ++ [a])
          rw [h_seen_a] at ih_sa
          exact ih_sa

theorem headKPerUser_eraseUserKey (key k : ℕ) (u : Option RawValue)
    (xs : List RawRow) :
    headKPerUser key k (RawRows.eraseUserKey key u xs)
      = RawRows.eraseUserKey key u (headKPerUser key k xs) := by
  unfold headKPerUser RawRows.eraseUserKey
  have h := headKPerUserAux_eraseUserKey_comm_aux key k u [] xs
  simp at h
  exact h

end RawRows

/-! ### 1-Lipschitz lift of `headKPerUser` on the user-batch metric -/

/-- A single batch step lifts pointwise: applying `headKPerUser` to both
    sides of a `UserStepBatch` yields a `UserStepBatch` of the same kind
    (delete/insert) and same user `u`. Uses the commutation lemma. -/
theorem UserStepBatch.headKPerUser_lift {key k : ℕ} {xs ys : List RawRow}
    (h : UserStepBatch key xs ys) :
    UserStepBatch key (RawRows.headKPerUser key k xs)
                      (RawRows.headKPerUser key k ys) := by
  cases h with
  | delete u xs =>
      have hcomm := RawRows.headKPerUser_eraseUserKey key k u xs
      have h := UserStepBatch.delete (key := key) u (RawRows.headKPerUser key k xs)
      rw [← hcomm] at h
      exact h
  | insert u ys =>
      have hcomm := RawRows.headKPerUser_eraseUserKey key k u ys
      have h := UserStepBatch.insert (key := key) u (RawRows.headKPerUser key k ys)
      rw [← hcomm] at h
      exact h

/-- A batch path lifts pointwise with length preserved. -/
theorem UserPathBatch.headKPerUser_lift {key k : ℕ} :
    ∀ {xs ys : List RawRow} {n : ℕ},
      UserPathBatch key xs ys n →
      UserPathBatch key (RawRows.headKPerUser key k xs)
                        (RawRows.headKPerUser key k ys) n
  := by
    intro xs ys n h
    induction h with
    | refl => exact UserBatchPath.refl _
    | step hs _ ih =>
        exact UserBatchPath.step (UserStepBatch.headKPerUser_lift hs) ih

/-- 1-Lipschitz on `userBatchDist`. -/
theorem userBatchDist_headKPerUser_le (key k : ℕ) (xs ys : List RawRow) :
    userBatchDist key (RawRows.headKPerUser key k xs)
                      (RawRows.headKPerUser key k ys)
      ≤ userBatchDist key xs ys :=
  userBatchDist_le (userBatchDist_spec key xs ys).headKPerUser_lift

/-- 1-Lipschitz on `Metric.userBatchRows`. -/
theorem userBatchRows_headKPerUser_le (key k : ℕ) (xs ys : List RawRow) :
    (Metric.userBatchRows key).dist
        (RawRows.headKPerUser key k xs) (RawRows.headKPerUser key k ys)
      ≤ (Metric.userBatchRows key).dist xs ys :=
  userBatchDist_headKPerUser_le key k xs ys

/-! ### Bounded-intermediates user-batch path (proof auxiliary)

Auxiliary inductive used to prove the bridge theorem
`lcs.dist ≤ k * userBatchDist` under bounded endpoints. Each `step`
constructor records that the *destination* of the step is
`userBoundedBatch key k`. The source bound is supplied to consumers as a
separate hypothesis.

`BoundedUserPathBatch` is NOT the production metric. The production
metric `Metric.userBatchRows key` uses the unrestricted
`userBatchDist`. Bounded-intermediates paths are an auxiliary structure
used purely to lift the per-step bound (`UserStepBatch.lcsDist_bound`)
across an entire path with bounded endpoints. -/

inductive BoundedUserPathBatch (key k : ℕ) :
    List RawRow → List RawRow → ℕ → Prop where
  | refl (l : List RawRow) : BoundedUserPathBatch key k l l 0
  | step {l₁ l₂ l₃ : List RawRow} {n : ℕ} :
      UserStepBatch key l₁ l₂ →
      userBoundedBatch key k l₂ →
      BoundedUserPathBatch key k l₂ l₃ n →
      BoundedUserPathBatch key k l₁ l₃ (n + 1)

/-- Each bounded-intermediates path of length `n` between
    `userBoundedBatch key k`-bounded endpoints witnesses
    `lcs.dist ≤ k * n`. Per-step bound (`UserStepBatch.lcsDist_bound`)
    + triangle inequality. -/
theorem BoundedUserPathBatch.lcs_le {key k : ℕ} :
    ∀ {xs ys : List RawRow} {n : ℕ},
      userBoundedBatch key k xs →
      BoundedUserPathBatch key k xs ys n →
      Metric.lcs.dist xs ys ≤ k * n
  | _, _, _, _, .refl _ => by
      rw [Metric.lcs.dist_self]
      exact Nat.zero_le _
  | xs, ys, n+1, hxs, .step (l₂ := mid) hs hmid hp => by
      have h_step : Metric.lcs.dist xs mid ≤ k :=
        UserStepBatch.lcsDist_bound hxs hmid hs
      have h_rest : Metric.lcs.dist mid ys ≤ k * n :=
        BoundedUserPathBatch.lcs_le hmid hp
      have h_tri : Metric.lcs.dist xs ys ≤
          Metric.lcs.dist xs mid + Metric.lcs.dist mid ys :=
        Metric.lcs.dist_triangle xs mid ys
      have h_mul : k * (n + 1) = k + k * n := by
        rw [Nat.mul_succ]; omega
      omega

/-! ### Step commutation with `eraseUserKey`

Used internally by `bounded_normalize`: any user-batch step (on any
user `w`, possibly equal to `u`) can be "lifted" to operate on the
state with `u`'s rows pre-stripped. Filters commute, so deletion and
insertion of `w` are preserved after globally stripping `u`. -/

theorem UserStepBatch.commute_eraseUserKey (key : ℕ) (u : Option RawValue) :
    ∀ {l₁ l₂ : List RawRow},
      UserStepBatch key l₁ l₂ →
      UserStepBatch key (RawRows.eraseUserKey key u l₁)
                        (RawRows.eraseUserKey key u l₂)
  | _, _, .delete w l₁ => by
      -- l₂ = eraseUserKey w l₁. After eraseUserKey u on both:
      -- eraseUserKey u l₁ → eraseUserKey u (eraseUserKey w l₁)
      --   = eraseUserKey w (eraseUserKey u l₁) (filter commute).
      have h := UserStepBatch.delete (key := key) w (RawRows.eraseUserKey key u l₁)
      have heq : RawRows.eraseUserKey key w (RawRows.eraseUserKey key u l₁) =
                 RawRows.eraseUserKey key u (RawRows.eraseUserKey key w l₁) := by
        unfold RawRows.eraseUserKey
        rw [List.filter_filter, List.filter_filter]
        congr 1; funext r; simp [Bool.and_comm]
      rw [heq] at h
      exact h
  | _, _, .insert w l₂ => by
      -- l₁ = eraseUserKey w l₂. After eraseUserKey u:
      -- eraseUserKey u (eraseUserKey w l₂) → eraseUserKey u l₂
      --   = eraseUserKey w (eraseUserKey u l₂) → eraseUserKey u l₂.
      have h := UserStepBatch.insert (key := key) w (RawRows.eraseUserKey key u l₂)
      have heq : RawRows.eraseUserKey key w (RawRows.eraseUserKey key u l₂) =
                 RawRows.eraseUserKey key u (RawRows.eraseUserKey key w l₂) := by
        unfold RawRows.eraseUserKey
        rw [List.filter_filter, List.filter_filter]
        congr 1; funext r; simp [Bool.and_comm]
      rw [heq] at h
      exact h

/-- Path version: lift the per-step commutation. -/
theorem UserPathBatch.commute_eraseUserKey (key : ℕ) (u : Option RawValue) :
    ∀ {l₁ l₂ : List RawRow} {n : ℕ},
      UserPathBatch key l₁ l₂ n →
      UserPathBatch key (RawRows.eraseUserKey key u l₁)
                        (RawRows.eraseUserKey key u l₂) n
  := by
    intro l₁ l₂ n h
    induction h with
    | refl => exact UserBatchPath.refl _
    | step hs _ ih =>
        exact UserBatchPath.step
          (UserStepBatch.commute_eraseUserKey key u hs) ih

/-! ### Filter / eraseUserKey algebra (for bounded_normalize) -/

/-- Erasing a *different* user `v` doesn't change `u`-rows. -/
theorem RawRows.filter_eraseUserKey_diff (key : ℕ) (u v : Option RawValue)
    (hvu : v ≠ u) (l : List RawRow) :
    (RawRows.eraseUserKey key v l).filter (RawRow.hasUserKey key u) =
    l.filter (RawRow.hasUserKey key u) := by
  unfold RawRows.eraseUserKey
  rw [List.filter_filter]
  apply List.filter_congr
  intro r _
  by_cases h : RawRow.hasUserKey key u r = true
  · -- hasUserKey u r = true ⇒ userKey r = u ≠ v ⇒ hasUserKey v r = false.
    have hv_false : RawRow.hasUserKey key v r = false := by
      rw [hasUserKey_eq_decide]
      have hr_uk : RawRow.userKey key r = u := by
        rw [hasUserKey_eq_decide] at h
        exact decide_eq_true_eq.mp h
      simp [hr_uk]; intro heq; exact hvu heq.symm
    simp [h, hv_false]
  · simp [h]

/-- Erasing user `u` removes all `u`-rows. -/
theorem RawRows.filter_eraseUserKey_same (key : ℕ) (u : Option RawValue)
    (l : List RawRow) :
    (RawRows.eraseUserKey key u l).filter (RawRow.hasUserKey key u) = [] := by
  unfold RawRows.eraseUserKey
  rw [List.filter_filter]
  apply List.filter_eq_nil_iff.mpr
  intro r _ heq
  simp at heq

/-! ### Extracting a `delete u` step when `u`-count strictly decreases

Core lemma for `bounded_normalize`: if a path `l₁ → l₂` decreases the
`u`-row count, then a `delete u` step must occur somewhere along it
(an `insert u` cannot reduce u-count). By extracting and canceling
that step, we get a shorter path from `eraseUserKey key u l₁` to `l₂`. -/

theorem userPath_extract_del_u {key : ℕ} {u : Option RawValue} :
    ∀ (n : ℕ) {l₁ l₂ : List RawRow},
      (l₁.filter (RawRow.hasUserKey key u)).length >
        (l₂.filter (RawRow.hasUserKey key u)).length →
      UserPathBatch key l₁ l₂ n →
      ∃ m, m + 1 ≤ n ∧
        UserPathBatch key (RawRows.eraseUserKey key u l₁) l₂ m
  | 0, l₁, l₂, hcount, h_path => by
      cases h_path
      omega
  | n+1, l₁, l₂, hcount, h_path => by
      cases h_path with
      | step hs hp =>
          cases hs with
          | delete v =>
              by_cases hvu : v = u
              · -- Cancellation immediate: this delete is the one we want.
                subst hvu
                refine ⟨n, Nat.le_refl _, ?_⟩
                exact hp
              · -- v ≠ u: lift the delete step via commutation, recurse on hp.
                have hmid_count :
                    ((RawRows.eraseUserKey key v l₁).filter
                       (RawRow.hasUserKey key u)).length =
                    (l₁.filter (RawRow.hasUserKey key u)).length :=
                  by rw [RawRows.filter_eraseUserKey_diff key u v hvu]
                have hmid_count' :
                    ((RawRows.eraseUserKey key v l₁).filter
                       (RawRow.hasUserKey key u)).length >
                    (l₂.filter (RawRow.hasUserKey key u)).length := by
                  rw [hmid_count]; exact hcount
                obtain ⟨m₀, hm₀, h_rest⟩ :=
                  userPath_extract_del_u n hmid_count' hp
                have h_lifted :
                    UserStepBatch key (RawRows.eraseUserKey key u l₁)
                      (RawRows.eraseUserKey key u (RawRows.eraseUserKey key v l₁)) :=
                  (UserStepBatch.delete v l₁).commute_eraseUserKey key u
                refine ⟨m₀ + 1, by omega, ?_⟩
                exact .step h_lifted h_rest
          | insert v =>
              -- After cases: the step's source (= the path's source) has been
              -- substituted to `RawRows.eraseUserKey key v target`, where
              -- `target` is the step's destination (also the next path state).
              -- Rename the anonymous target binding so we can refer to it.
              rename_i target
              by_cases hvu : v = u
              · -- v = u: source = eraseUserKey u target, so source's u-count = 0.
                -- Then hcount: 0 > l₂.u.count, contradiction.
                subst hvu
                exfalso
                rw [eraseUserBy_userKey] at hcount
                rw [RawRows.filter_eraseUserKey_same] at hcount
                simp at hcount
              · -- v ≠ u: lift the insert step via commutation, recurse on hp.
                -- source.u.count = target.u.count (filter_eraseUserKey_diff).
                have hsrc_count :
                    ((RawRows.eraseUserKey key v target).filter
                       (RawRow.hasUserKey key u)).length =
                    (target.filter (RawRow.hasUserKey key u)).length :=
                  by rw [RawRows.filter_eraseUserKey_diff key u v hvu]
                have hmid_count' :
                    (target.filter (RawRow.hasUserKey key u)).length >
                    (l₂.filter (RawRow.hasUserKey key u)).length := by
                  rw [← hsrc_count]; exact hcount
                obtain ⟨m₀, hm₀, h_rest⟩ :=
                  userPath_extract_del_u n hmid_count' hp
                have h_lifted :
                    UserStepBatch key
                      (RawRows.eraseUserKey key u (RawRows.eraseUserKey key v target))
                      (RawRows.eraseUserKey key u target) :=
                  (UserStepBatch.insert v target).commute_eraseUserKey key u
                refine ⟨m₀ + 1, by omega, ?_⟩
                exact .step h_lifted h_rest

/-! ### Path normalization: any path can be reduced to a bounded one of ≤ length -/

/-- Any `UserPathBatch` with `userBoundedBatch`-bounded endpoints can be
    converted to a `BoundedUserPathBatch` (all intermediates bounded) of
    length `≤ n`. Combined with `BoundedUserPathBatch.lcs_le`, this is
    the bridge theorem.

    The induction structure:
    - `delete v`: the destination is bounded (`eraseUserKey` preserves
      boundedness), so recurse on the tail with `mid` as source.
    - `insert v` with `target.v.count ≤ k`: the destination is bounded
      (other users carried over from `xs`), recurse on the tail.
    - `insert v` with `target.v.count > k`: cancellation. The target has
      more `v`-rows than `ys` does (`ys` bounded), so by
      `userPath_extract_del_u` there's a `delete v` later in the path,
      and we can construct a shorter path `xs → ys` of length ≤ n - 1.
      Recurse on the shorter path. -/
theorem UserPathBatch.bounded_normalize {key k : ℕ} :
    ∀ (n : ℕ) {xs ys : List RawRow},
      userBoundedBatch key k xs →
      userBoundedBatch key k ys →
      UserPathBatch key xs ys n →
      ∃ m, m ≤ n ∧ BoundedUserPathBatch key k xs ys m := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
      intro xs ys hxs hys h_path
      cases h_path with
      | refl =>
          exact ⟨0, Nat.le_refl _, .refl _⟩
      | @step _ mid _ _ hs hp =>
          cases hs with
          | delete v =>
              -- Destination = eraseUserKey v xs, bounded.
              have hmid : userBoundedBatch key k (RawRows.eraseUserKey key v xs) :=
                userBoundedBatch_eraseUserKey key k v xs hxs
              obtain ⟨m₀, hm₀, bp⟩ :=
                ih _ (Nat.lt_succ_self _) hmid hys hp
              refine ⟨m₀ + 1, Nat.succ_le_succ hm₀, ?_⟩
              exact .step (.delete v xs) hmid bp
          | insert v =>
              -- `mid` here is the insert's target (named via outer @step pattern).
              -- xs has been substituted to `eraseUserKey v mid`.
              by_cases hvk : (mid.filter (RawRow.hasUserKey key v)).length ≤ k
              · -- target is bounded: for w = v we have hvk; for w ≠ v we have
                -- target.w.count = (eraseUserKey v target).w.count = xs.w.count.
                have htarget : userBoundedBatch key k mid := by
                  intro w
                  by_cases hwv : w = v
                  · subst hwv; exact hvk
                  · have hwv' : v ≠ w := fun h => hwv h.symm
                    have h_eq : (mid.filter (RawRow.hasUserKey key w)).length =
                        ((RawRows.eraseUserKey key v mid).filter
                          (RawRow.hasUserKey key w)).length := by
                      rw [RawRows.filter_eraseUserKey_diff key w v hwv']
                    rw [h_eq]; exact hxs w
                obtain ⟨m₀, hm₀, bp⟩ :=
                  ih _ (Nat.lt_succ_self _) htarget hys hp
                refine ⟨m₀ + 1, Nat.succ_le_succ hm₀, ?_⟩
                exact .step (.insert v mid) htarget bp
              · -- mid.v.count > k ≥ ys.v.count. Cancel insert v with later del-v.
                have hvk' : (mid.filter (RawRow.hasUserKey key v)).length >
                    (ys.filter (RawRow.hasUserKey key v)).length := by
                  have hys_v : (ys.filter (RawRow.hasUserKey key v)).length ≤ k := hys v
                  omega
                obtain ⟨m', hm', h_rest⟩ :=
                  userPath_extract_del_u _ hvk' hp
                -- h_rest : UserPathBatch (eraseUserKey v mid) ys m'.
                -- xs (after substitution) IS eraseUserKey v mid. The total
                -- outer path length is `hp.length + 1 = n + 1` where `n` is
                -- hp's length; we need m' < (hp.length + 1).
                -- hm' : m' + 1 ≤ hp.length, so m' < hp.length < hp.length + 1.
                obtain ⟨m, hm, bp⟩ :=
                  ih m' (by omega) hxs hys h_rest
                exact ⟨m, by omega, bp⟩

/-! ### Bridge theorem: `lcs.dist ≤ k * userBatchDist` -/

/-- **Bridge theorem**: for `userBoundedBatch key k`-bounded row lists
    `xs`, `ys`, the row-LCS distance is at most `k` times the batch-user
    distance. This is the core lemma underlying `userToRowDataFrameRule`:
    converting a `.user key (some k)` value to `.row` form costs at
    most a `k`-factor in sensitivity.

    Proof: `bounded_normalize` converts the shortest user-batch path
    (of length `userBatchDist`) into a `BoundedUserPathBatch` of length
    `m ≤ userBatchDist`; then `BoundedUserPathBatch.lcs_le` bounds the
    LCS distance by `k * m ≤ k * userBatchDist`. -/
theorem userBatchDist_lcs_bridge {key k : ℕ} {xs ys : List RawRow}
    (hxs : userBoundedBatch key k xs)
    (hys : userBoundedBatch key k ys) :
    Metric.lcs.dist xs ys ≤ k * userBatchDist key xs ys := by
  obtain ⟨m, hm, bp⟩ :=
    UserPathBatch.bounded_normalize _ hxs hys (userBatchDist_spec key xs ys)
  have hlcs := bp.lcs_le hxs
  have hmul : k * m ≤ k * userBatchDist key xs ys := Nat.mul_le_mul_left k hm
  omega

/-- Same bridge stated through `Metric.userBatchRows` for direct
    use in rule `bound_sound` proofs. -/
theorem userBatchRows_lcs_bridge {key k : ℕ} {xs ys : List RawRow}
    (hxs : userBoundedBatch key k xs)
    (hys : userBoundedBatch key k ys) :
    Metric.lcs.dist xs ys ≤ k * (Metric.userBatchRows key).dist xs ys :=
  userBatchDist_lcs_bridge hxs hys

/-! ### Filter nonexpansiveness on user-batch metric

Filtering both sides by the same row-wise predicate `f` is 1-Lipschitz under
the user-batch metric.

This is a pure metric-level fact (no cluster API dependency). It discharges
the user-level mask rule's metric obligation to show

```
(Metric.userBatchRows key).dist (xs.filter f) (ys.filter f)
  ≤ (Metric.userBatchRows key).dist xs ys
```

given a "same-source mask provenance" witness that supplies the
predicate `f` over which both runs agree.

Proof: induction on `UserPathBatch`. Each batch step is `delete u` or
`insert u` which commutes with `filter f`:

```
(eraseUserKey key u xs).filter f = eraseUserKey key u (xs.filter f)
```

because both reduce to `xs.filter (fun r => f r ∧ ¬ hasUserKey key u r)`.
So each step in the path lifts to a step on the filtered lists, and
the path length is preserved. -/

/-- `eraseUserKey` commutes with `List.filter`. -/
theorem RawRows.eraseUserKey_filter_comm (key : ℕ) (u : Option RawValue)
    (f : RawRow → Bool) (xs : List RawRow) :
    (RawRows.eraseUserKey key u xs).filter f =
      RawRows.eraseUserKey key u (xs.filter f) := by
  unfold RawRows.eraseUserKey
  induction xs with
  | nil => rfl
  | cons x rest ih =>
      by_cases hu : RawRow.hasUserKey key u x
      · by_cases hf : f x
        · simp [hu, hf, ih]
        · simp [hu, hf, ih]
      · by_cases hf : f x
        · simp [hu, hf, ih]
        · simp [hu, hf, ih]

/-- One `UserStepBatch` lifts through `List.filter f`. -/
theorem UserStepBatch.filter {key : ℕ} (f : RawRow → Bool)
    {xs ys : List RawRow} (h : UserStepBatch key xs ys) :
    UserStepBatch key (xs.filter f) (ys.filter f) := by
  cases h with
  | delete u xs =>
      rw [eraseUserBy_userKey]
      rw [RawRows.eraseUserKey_filter_comm]
      exact UserStepBatch.delete u (xs.filter f)
  | insert u ys =>
      rw [eraseUserBy_userKey]
      rw [RawRows.eraseUserKey_filter_comm]
      exact UserStepBatch.insert u (ys.filter f)

/-- A full `UserPathBatch` lifts through `List.filter f` with the
    same length. -/
theorem UserPathBatch.filter {key : ℕ} (f : RawRow → Bool)
    {xs ys : List RawRow} {n : ℕ} (h : UserPathBatch key xs ys n) :
    UserPathBatch key (xs.filter f) (ys.filter f) n := by
  induction h with
  | refl _ => exact .refl _
  | step hs _ ih => exact .step (UserStepBatch.filter f hs) ih

/-- `userBatchDist` is non-increasing under `List.filter` by a row-wise
    predicate. -/
theorem userBatchDist_filter_le (key : ℕ) (f : RawRow → Bool)
    (xs ys : List RawRow) :
    userBatchDist key (xs.filter f) (ys.filter f) ≤
      userBatchDist key xs ys :=
  userBatchDist_le ((userBatchDist_spec key xs ys).filter f)

/-- Filter nonexpansiveness through `Metric.userBatchRows`. The central
    lemma for `maskUserDataFrameRule.bound_sound`. -/
theorem userBatchRows_filter_le (key : ℕ) (f : RawRow → Bool)
    (xs ys : List RawRow) :
    (Metric.userBatchRows key).dist (xs.filter f) (ys.filter f) ≤
      (Metric.userBatchRows key).dist xs ys :=
  userBatchDist_filter_le key f xs ys

/-! ### User-key preserving row maps

Appending or replacing a non-key column is a row-wise transformation
that preserves the user id observed by the output DataFrame. The source
and output key columns need not be the same index: alignment sources may
use a source key `srcKey`, while the DataFrame output is measured by its
own `dstKey`. If `f` maps each source row to an output row whose
`dstKey` equals the source row's `srcKey`, then every source batch
delete/insert can be mirrored after applying `f`.
-/

theorem RawRows.eraseUserKey_map_srcKey
    (srcKey dstKey : ℕ) (u : Option RawValue) (f : RawRow → RawRow)
    (hkey : ∀ row, RawRow.userKey dstKey (f row) =
      RawRow.userKey srcKey row)
    (xs : List RawRow) :
    RawRows.eraseUserKey dstKey u (xs.map f) =
      (RawRows.eraseUserKey srcKey u xs).map f := by
  unfold RawRows.eraseUserKey
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      have hhas : RawRow.hasUserKey dstKey u (f x) =
          RawRow.hasUserKey srcKey u x := by
        unfold RawRow.hasUserKey
        rw [hkey x]
      by_cases hx : RawRow.hasUserKey srcKey u x
      · simp [hhas, hx, ih]
      · simp [hhas, hx, ih]

theorem UserStepBatch.map_srcKey {srcKey dstKey : ℕ}
    (f : RawRow → RawRow)
    (hkey : ∀ row, RawRow.userKey dstKey (f row) =
      RawRow.userKey srcKey row)
    {xs ys : List RawRow} (h : UserStepBatch srcKey xs ys) :
    UserStepBatch dstKey (xs.map f) (ys.map f) := by
  cases h with
  | delete u xs =>
      rw [eraseUserBy_userKey]
      rw [← RawRows.eraseUserKey_map_srcKey srcKey dstKey u f hkey xs]
      exact UserStepBatch.delete (key := dstKey) u (xs.map f)
  | insert u ys =>
      rw [eraseUserBy_userKey]
      rw [← RawRows.eraseUserKey_map_srcKey srcKey dstKey u f hkey ys]
      exact UserStepBatch.insert (key := dstKey) u (ys.map f)

theorem UserPathBatch.map_srcKey {srcKey dstKey : ℕ}
    (f : RawRow → RawRow)
    (hkey : ∀ row, RawRow.userKey dstKey (f row) =
      RawRow.userKey srcKey row)
    {xs ys : List RawRow} {n : ℕ} (h : UserPathBatch srcKey xs ys n) :
    UserPathBatch dstKey (xs.map f) (ys.map f) n := by
  induction h with
  | refl _ => exact .refl _
  | step hs _ ih => exact .step (UserStepBatch.map_srcKey f hkey hs) ih

theorem userBoundedBatch_map_srcKey
    (srcKey dstKey k : ℕ) (f : RawRow → RawRow)
    (hkey : ∀ row, RawRow.userKey dstKey (f row) =
      RawRow.userKey srcKey row)
    {xs : List RawRow} (hxs : userBoundedBatch srcKey k xs) :
    userBoundedBatch dstKey k (xs.map f) := by
  intro u
  have hlen : ((xs.map f).filter (RawRow.hasUserKey dstKey u)).length =
      (xs.filter (RawRow.hasUserKey srcKey u)).length := by
    clear hxs
    induction xs with
    | nil => rfl
    | cons x xs ih =>
        have hhas : RawRow.hasUserKey dstKey u (f x) =
            RawRow.hasUserKey srcKey u x := by
          unfold RawRow.hasUserKey
          rw [hkey x]
        by_cases hx : RawRow.hasUserKey srcKey u x
        · simp [hhas, hx, ih]
        · simp [hhas, hx, ih]
  rw [hlen]
  exact hxs u

theorem userBatchDist_map_srcKey_le
    (srcKey dstKey : ℕ) (f : RawRow → RawRow)
    (hkey : ∀ row, RawRow.userKey dstKey (f row) =
      RawRow.userKey srcKey row)
    (xs ys : List RawRow) :
    userBatchDist dstKey (xs.map f) (ys.map f) ≤ userBatchDist srcKey xs ys :=
  userBatchDist_le
    ((userBatchDist_spec srcKey xs ys).map_srcKey f hkey)

theorem userBatchRows_map_srcKey_le
    (srcKey dstKey : ℕ) (f : RawRow → RawRow)
    (hkey : ∀ row, RawRow.userKey dstKey (f row) =
      RawRow.userKey srcKey row)
    (xs ys : List RawRow) :
    (Metric.userBatchRows dstKey).dist (xs.map f) (ys.map f) ≤
      (Metric.userBatchRows srcKey).dist xs ys :=
  userBatchDist_map_srcKey_le srcKey dstKey f hkey xs ys

theorem RawRows.eraseUserKey_map_key_preserving
    (key : ℕ) (u : Option RawValue) (f : RawRow → RawRow)
    (hkey : ∀ row, RawRow.userKey key (f row) = RawRow.userKey key row)
    (xs : List RawRow) :
    RawRows.eraseUserKey key u (xs.map f) =
      (RawRows.eraseUserKey key u xs).map f :=
  RawRows.eraseUserKey_map_srcKey key key u f hkey xs

theorem UserStepBatch.map_key_preserving {key : ℕ}
    (f : RawRow → RawRow)
    (hkey : ∀ row, RawRow.userKey key (f row) = RawRow.userKey key row)
    {xs ys : List RawRow} (h : UserStepBatch key xs ys) :
    UserStepBatch key (xs.map f) (ys.map f) :=
  h.map_srcKey f hkey

theorem UserPathBatch.map_key_preserving {key : ℕ}
    (f : RawRow → RawRow)
    (hkey : ∀ row, RawRow.userKey key (f row) = RawRow.userKey key row)
    {xs ys : List RawRow} {n : ℕ} (h : UserPathBatch key xs ys n) :
    UserPathBatch key (xs.map f) (ys.map f) n :=
  h.map_srcKey f hkey

theorem userBoundedBatch_map_key_preserving
    (key k : ℕ) (f : RawRow → RawRow)
    (hkey : ∀ row, RawRow.userKey key (f row) = RawRow.userKey key row)
    {xs : List RawRow} (hxs : userBoundedBatch key k xs) :
    userBoundedBatch key k (xs.map f) :=
  userBoundedBatch_map_srcKey key key k f hkey hxs

theorem userBatchDist_map_key_preserving_le
    (key : ℕ) (f : RawRow → RawRow)
    (hkey : ∀ row, RawRow.userKey key (f row) = RawRow.userKey key row)
    (xs ys : List RawRow) :
    userBatchDist key (xs.map f) (ys.map f) ≤ userBatchDist key xs ys :=
  userBatchDist_map_srcKey_le key key f hkey xs ys

theorem userBatchRows_map_key_preserving_le
    (key : ℕ) (f : RawRow → RawRow)
    (hkey : ∀ row, RawRow.userKey key (f row) = RawRow.userKey key row)
    (xs ys : List RawRow) :
    (Metric.userBatchRows key).dist (xs.map f) (ys.map f) ≤
      (Metric.userBatchRows key).dist xs ys :=
  userBatchRows_map_srcKey_le key key f hkey xs ys

/-- Final compound lemma for `maskUserDataFrameRule.bound_sound`:
    when both DataFrame runs are masked by the same row-wise predicate
    `f` (the "same-source mask provenance" condition), the resulting
    mask outputs are 1-Lipschitz under `Metric.userBatchRows key`.

    Composes `RawDataFrame.maskRows_predicate_rows` (mask via predicate
    becomes filter) with `userBatchRows_filter_le` (filter is nonexp on
    user-batch metric). -/
theorem userBatchRows_maskRows_le (key : ℕ) (f : RawRow → Bool)
    (df df' : RawDataFrame) :
    (Metric.userBatchRows key).dist
      (df.maskRows (df.rows.map f)).rows
      (df'.maskRows (df'.rows.map f)).rows ≤
      (Metric.userBatchRows key).dist df.rows df'.rows := by
  rw [RawDataFrame.maskRows_predicate_rows, RawDataFrame.maskRows_predicate_rows]
  exact userBatchRows_filter_le key f df.rows df'.rows

/-! ## SameSourceMap row-wise factorization

`SameSourceMap xs xs' ys ys'` is the generic same-source provenance:
both `ys`/`ys'` are obtained from `xs`/`xs'` by the same `List.map f`
for a single function `f`. This is the row-wise factorization that
the `SourceAlignInv` layer manages as a
canonical query — independent of any operation-specific concept
(mask, sort key, …).

`SameSourceMask` is the Bool/DataFrame specialization used by the
user-level filter rule. -/
def SameSourceMap {α β : Type} (xs xs' : List α) (ys ys' : List β) : Prop :=
  ∃ f : α → β, ys = xs.map f ∧ ys' = xs'.map f

abbrev SameSourceMask (df df' : RawDataFrame) (mask mask' : List Bool) : Prop :=
  SameSourceMap df.rows df'.rows mask mask'

/-- Central nonexpansiveness lemma for `maskUserDataFrameRule.bound_sound`:
    given a `SameSourceMask` provenance witness, masking both runs
    preserves the user-batch metric (1-Lipschitz).

    This is the form that the rule's `bound_sound` will invoke once the
    cluster registry surfaces the provenance witness; the proof reduces
    to `userBatchRows_maskRows_le` after destructuring the witness. -/
theorem userBatchRows_maskRows_le_same_source (key : ℕ)
    {df df' : RawDataFrame} {mask mask' : List Bool}
    (h : SameSourceMask df df' mask mask') :
    (Metric.userBatchRows key).dist
      (df.maskRows mask).rows
      (df'.maskRows mask').rows ≤
      (Metric.userBatchRows key).dist df.rows df'.rows := by
  obtain ⟨f, hm, hm'⟩ := h
  subst hm
  subst hm'
  exact userBatchRows_maskRows_le key f df df'

/-! ## σ-level source provenance lemmas

For `maskUserDataFrameRule.bound_sound` via cluster-side σ-projection.
The Bool factor lookup yields `rowProj : σ → RawRow` and
`boolProj : σ → Bool`. The σ-level lemma below avoids the partial
`RawValue` unwrap and works directly with the cluster's canonical
source list and a `FilterNonexp` metric. -/

/-- `Metric.userBatchRows` is filter-nonexpansive. -/
theorem Metric.userBatchRows_filter_nonexp (key : ℕ) :
    Metric.FilterNonexp (Metric.userBatchRows key) :=
  fun p xs ys => userBatchRows_filter_le key p xs ys

/-- maskRows on a `xs.map rowProj` rows with `xs.map boolProj` mask equals
    `(xs.filter boolProj).map rowProj`. This is the σ-level commutation
    lemma: filtering on the canonical source by `boolProj` then mapping to
    rows is the same as masking the mapped rows by the projected bool list. -/
theorem RawDataFrame.maskRows_source_rows {σ : Type}
    (xs : List σ) (rowProj : σ → RawRow) (boolProj : σ → Bool) :
    (({ rows := xs.map rowProj } : RawDataFrame).maskRows
      (xs.map boolProj)).rows =
      (xs.filter boolProj).map rowProj := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      simp only [List.map_cons, List.zip_cons_cons, List.filterMap_cons,
        RawDataFrame.maskRows_rows] at ih ⊢
      by_cases h : boolProj x
      · simp [h, ih]
      · simp [h, ih]

/-- Central σ-level bound lemma for `maskUserDataFrameRule.bound_sound`.

    Given a cluster's canonical source `xs ys : List σ` with:
    - the input DF realized as `xs.map rowProj` / `ys.map rowProj`;
    - a Bool mask realized as `xs.map boolProj` / `ys.map boolProj`;
    - a metric `m` on `List σ` that is filter-nonexpansive;
    - `m.dist xs ys ≤ B`;
    - DF-side nonexpansiveness: `userBatchRows.dist` on mapped rows ≤ `m`;
    the masked output's userBatch distance is bounded by `B`. -/
theorem userBatchRows_maskRows_source_le {σ : Type} (key : ℕ)
    (m : Metric (List σ)) (hm : Metric.FilterNonexp m)
    (xs ys : List σ) (rowProj : σ → RawRow) (boolProj : σ → Bool)
    (hrow : ∀ as bs : List σ,
      (Metric.userBatchRows key).dist
        (as.map rowProj) (bs.map rowProj) ≤ m.dist as bs)
    {B : ℕ} (hB : m.dist xs ys ≤ B) :
    (Metric.userBatchRows key).dist
      (({ rows := xs.map rowProj } : RawDataFrame).maskRows
        (xs.map boolProj)).rows
      (({ rows := ys.map rowProj } : RawDataFrame).maskRows
        (ys.map boolProj)).rows
      ≤ B := by
  rw [RawDataFrame.maskRows_source_rows,
      RawDataFrame.maskRows_source_rows]
  exact Nat.le_trans (hrow _ _) (Nat.le_trans (hm boolProj xs ys) hB)

end PrivJail
