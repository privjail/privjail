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

import PrivJail.RuleHelpers
import PrivJail.Rules.DataFrame.Impls.HeadTail

noncomputable section

namespace PrivJail

private theorem RawDataFrame.mem_of_mem_headRows {df : RawDataFrame} {k : ℕ}
    {row : RawRow} (h : row ∈ (df.headRows k).rows) : row ∈ df.rows := by
  simp only [RawDataFrame.headRows_rows] at h
  exact List.mem_of_mem_take h

private theorem RawDataFrame.mem_of_mem_tailRows {df : RawDataFrame} {k : ℕ}
    {row : RawRow} (h : row ∈ (df.tailRows k).rows) : row ∈ df.rows := by
  simp only [RawDataFrame.tailRows_rows] at h
  rw [List.mem_reverse] at h
  have hrev : row ∈ df.rows.reverse := List.mem_of_mem_take h
  simpa using hrev

private theorem headRows_recordsCappedBy_cap
    {df : PrivDataFrame} {k : ℕ}
    (hCap : recordsCappedBy df.maxRecords df.value.rows) :
    recordsCappedBy (capDataFrameMaxRecords df.maxRecords k)
      (df.value.headRows k).rows := by
  unfold capDataFrameMaxRecords
  cases hMR : df.maxRecords with
  | none =>
      change (df.value.headRows k).rows.length ≤ k
      simp [RawDataFrame.headRows_rows, List.length_take]
  | some N =>
      rw [hMR] at hCap
      change (df.value.headRows k).rows.length ≤ (if N ≤ k then N else k)
      have hLenLeRows : (df.value.headRows k).rows.length ≤ df.value.rows.length := by
        simp [RawDataFrame.headRows_rows, List.length_take]
      have hLenLeK : (df.value.headRows k).rows.length ≤ k := by
        simp [RawDataFrame.headRows_rows, List.length_take]
      by_cases hNk : N ≤ k
      · rw [if_pos hNk]
        exact Nat.le_trans hLenLeRows hCap
      · rw [if_neg hNk]
        exact hLenLeK

private theorem tailRows_recordsCappedBy_cap
    {df : PrivDataFrame} {k : ℕ}
    (hCap : recordsCappedBy df.maxRecords df.value.rows) :
    recordsCappedBy (capDataFrameMaxRecords df.maxRecords k)
      (df.value.tailRows k).rows := by
  unfold capDataFrameMaxRecords
  cases hMR : df.maxRecords with
  | none =>
      change (df.value.tailRows k).rows.length ≤ k
      simp [RawDataFrame.tailRows_rows, List.length_take, List.length_reverse]
  | some N =>
      rw [hMR] at hCap
      change (df.value.tailRows k).rows.length ≤ (if N ≤ k then N else k)
      have hLenLeRows : (df.value.tailRows k).rows.length ≤ df.value.rows.length := by
        simp [RawDataFrame.tailRows_rows, List.length_take, List.length_reverse]
      have hLenLeK : (df.value.tailRows k).rows.length ≤ k := by
        simp [RawDataFrame.tailRows_rows, List.length_take, List.length_reverse]
      by_cases hNk : N ≤ k
      · rw [if_pos hNk]
        exact Nat.le_trans hLenLeRows hCap
      · rw [if_neg hNk]
        exact hLenLeK

private theorem headRows_records_bound {df df' : PrivDataFrame} {k : ℕ}
    (hdist : Metric.lcs.dist df.value.rows df'.value.rows ≤ df.bound) :
    Metric.lcs.dist (df.value.headRows k).rows (df'.value.headRows k).rows
      ≤ 2 * df.bound := by
  simp only [RawDataFrame.headRows_rows]
  exact Nat.le_trans (lcsDist_take_le_two k df.value.rows df'.value.rows)
    (Nat.mul_le_mul_left 2 hdist)

def headRowsDataFrameRuleSound :
    RuleSoundness headRowsDataFrameImpl where
  counter_sound := by
    intro env c
    dsimp only [headRowsDataFrameImpl, RuleImpl]
    cases hu_v : (env.lookup .here).unit <;> simp
  control_sound := by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨_, hdom, hb, hcols, hu, hmr⟩ := hctrl.lookup .here
    have hk : (env.lookup (.there .here) : ℕ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    refine ⟨?_, ?_⟩
    · dsimp only [headRowsDataFrameImpl, RuleImpl]
      cases hu_v : (env.lookup .here).unit with
      | user key mf =>
          have hu_v' : (env'.lookup .here).unit = .user key mf := hu ▸ hu_v
          simp [ hu_v']
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
          simp [ hu_v']
    · dsimp only [headRowsDataFrameImpl, RuleImpl]
      cases hu_v : (env.lookup .here).unit with
      | user key mf =>
          have hu_v' : (env'.lookup .here).unit = .user key mf := hu ▸ hu_v
          simp [ResultControlRel,  hu_v']
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
          simp [ResultControlRel,  hu_v', hk, ControlRel, PrivDataFrame.ControlRel,
            hdom, hcols,  hmr]
          omega
  metadata_sound := by
    intro env w c c' envVal h_apply
    refine { shape := ?_, domain := ?_, size := ?_, finite := ?_ }
    · dsimp only [headRowsDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          simp [hu_v] at h_apply
          obtain ⟨hw, _⟩ := h_apply
          subst w
          exact RawDataFrame.headRows_indexValid _ _ (envVal.metadata .here).shape
    · have hdom : ProdDomain.checkDataFrame (env.lookup .here).domain
          (env.lookup .here).value := (envVal.metadata .here).domain
      dsimp only [headRowsDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          simp [hu_v] at h_apply
          obtain ⟨hw, _⟩ := h_apply
          subst w
          exact ⟨
            (by
              intro row hrow
              exact hdom.1 row (RawDataFrame.mem_of_mem_headRows hrow)),
            (by
              intro i d hd row hrow
              exact hdom.2 i d hd row (RawDataFrame.mem_of_mem_headRows hrow))⟩
    · have hSize : MetadataComponent.SizeValid .privDataFrame (env.lookup .here) :=
        (envVal.metadata .here).size
      dsimp only [headRowsDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          simp [hu_v] at h_apply
          obtain ⟨hw, _⟩ := h_apply
          subst w
          obtain ⟨hCap, _⟩ := hSize
          exact ⟨headRows_recordsCappedBy_cap hCap, by trivial⟩
    · have hfin : PrivDataFrame.FiniteValid (env.lookup .here) :=
        (envVal.metadata .here).finite
      dsimp only [headRowsDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          simp [hu_v] at h_apply
          obtain ⟨hw, _⟩ := h_apply
          subst w
          intro row hrow cell hcell
          exact hfin row (RawDataFrame.mem_of_mem_headRows hrow) cell hcell
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have hctrl := hinv.control
    have h₁ := hrun
    have h₂ := hrun'
    obtain ⟨_, _, _, _, hu, _⟩ := hctrl.lookup .here
    have hk : (env.lookup (.there .here) : ℕ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [headRowsDataFrameImpl, RuleImpl] at h₁ h₂
    cases hu_v : (env.lookup .here).unit with
    | user _ _ => simp [hu_v] at h₁
    | row =>
        have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
        simp [hu_v] at h₁
        simp [hu_v', ← hk] at h₂
        obtain ⟨hw, _⟩ := h₁
        obtain ⟨hw', _⟩ := h₂
        subst w; subst w'
        obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
        rw [hu_v] at hdist
        refine ⟨PrivDataFrame.ControlRel.bound_eq hout, ?_⟩
        exact headRows_records_bound hdist
  align_sound := by
    intro env env' w w' c c' hinv hrun hrun' _hout _hmono
    have hctrl := hinv.control
    have h₁ := hrun
    have h₂ := hrun'
    obtain ⟨_, _, _, _, hu, _⟩ := hctrl.lookup .here
    have hk : (env.lookup (.there .here) : ℕ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [headRowsDataFrameImpl, RuleImpl] at h₁ h₂
    cases hu_v : (env.lookup .here).unit with
    | user _ _ => simp [hu_v] at h₁
    | row =>
        have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
        simp [hu_v] at h₁
        simp [hu_v', ← hk] at h₂
        obtain ⟨hw, hc1⟩ := h₁
        obtain ⟨hw', hc2⟩ := h₂
        subst w; subst c'; subst w'
        exact alignFresh hinv.sourceAlign .privDataFrame c rfl rfl (Nat.le_refl _)
          (Nat.le_refl _)
          (by simp [])
          (by simp [])
          (fun _hfin => by
            obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
            rw [hu_v] at hdist
            exact headRows_records_bound hdist)

private theorem tailRows_records_bound {df df' : PrivDataFrame} {k : ℕ}
    (hdist : Metric.lcs.dist df.value.rows df'.value.rows ≤ df.bound) :
    Metric.lcs.dist (df.value.tailRows k).rows (df'.value.tailRows k).rows
      ≤ 2 * df.bound := by
  simp only [RawDataFrame.tailRows_rows]
  exact Nat.le_trans (lcsDist_tail_le_two k df.value.rows df'.value.rows)
    (Nat.mul_le_mul_left 2 hdist)

def tailRowsDataFrameRuleSound :
    RuleSoundness tailRowsDataFrameImpl where
  counter_sound := by
    intro env c
    dsimp only [tailRowsDataFrameImpl, RuleImpl]
    cases hu_v : (env.lookup .here).unit <;> simp
  control_sound := by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨_, hdom, hb, hcols, hu, hmr⟩ := hctrl.lookup .here
    have hk : (env.lookup (.there .here) : ℕ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    refine ⟨?_, ?_⟩
    · dsimp only [tailRowsDataFrameImpl, RuleImpl]
      cases hu_v : (env.lookup .here).unit with
      | user key mf =>
          have hu_v' : (env'.lookup .here).unit = .user key mf := hu ▸ hu_v
          simp [ hu_v']
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
          simp [ hu_v']
    · dsimp only [tailRowsDataFrameImpl, RuleImpl]
      cases hu_v : (env.lookup .here).unit with
      | user key mf =>
          have hu_v' : (env'.lookup .here).unit = .user key mf := hu ▸ hu_v
          simp [ResultControlRel,  hu_v']
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
          simp [ResultControlRel,  hu_v', hk, ControlRel, PrivDataFrame.ControlRel,
            hdom, hcols,  hmr]
          omega
  metadata_sound := by
    intro env w c c' envVal h_apply
    refine { shape := ?_, domain := ?_, size := ?_, finite := ?_ }
    · dsimp only [tailRowsDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          simp [hu_v] at h_apply
          obtain ⟨hw, _⟩ := h_apply
          subst w
          exact RawDataFrame.tailRows_indexValid _ _ (envVal.metadata .here).shape
    · have hdom : ProdDomain.checkDataFrame (env.lookup .here).domain
          (env.lookup .here).value := (envVal.metadata .here).domain
      dsimp only [tailRowsDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          simp [hu_v] at h_apply
          obtain ⟨hw, _⟩ := h_apply
          subst w
          exact ⟨
            (by
              intro row hrow
              exact hdom.1 row (RawDataFrame.mem_of_mem_tailRows hrow)),
            (by
              intro i d hd row hrow
              exact hdom.2 i d hd row (RawDataFrame.mem_of_mem_tailRows hrow))⟩
    · have hSize : MetadataComponent.SizeValid .privDataFrame (env.lookup .here) :=
        (envVal.metadata .here).size
      dsimp only [tailRowsDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          simp [hu_v] at h_apply
          obtain ⟨hw, _⟩ := h_apply
          subst w
          obtain ⟨hCap, _⟩ := hSize
          exact ⟨tailRows_recordsCappedBy_cap hCap, by trivial⟩
    · have hfin : PrivDataFrame.FiniteValid (env.lookup .here) :=
        (envVal.metadata .here).finite
      dsimp only [tailRowsDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          simp [hu_v] at h_apply
          obtain ⟨hw, _⟩ := h_apply
          subst w
          intro row hrow cell hcell
          exact hfin row (RawDataFrame.mem_of_mem_tailRows hrow) cell hcell
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have hctrl := hinv.control
    have h₁ := hrun
    have h₂ := hrun'
    obtain ⟨_, _, _, _, hu, _⟩ := hctrl.lookup .here
    have hk : (env.lookup (.there .here) : ℕ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [tailRowsDataFrameImpl, RuleImpl] at h₁ h₂
    cases hu_v : (env.lookup .here).unit with
    | user _ _ => simp [hu_v] at h₁
    | row =>
        have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
        simp [hu_v] at h₁
        simp [hu_v', ← hk] at h₂
        obtain ⟨hw, _⟩ := h₁
        obtain ⟨hw', _⟩ := h₂
        subst w; subst w'
        obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
        rw [hu_v] at hdist
        refine ⟨PrivDataFrame.ControlRel.bound_eq hout, ?_⟩
        exact tailRows_records_bound hdist
  align_sound := by
    intro env env' w w' c c' hinv hrun hrun' _hout _hmono
    have hctrl := hinv.control
    have h₁ := hrun
    have h₂ := hrun'
    obtain ⟨_, _, _, _, hu, _⟩ := hctrl.lookup .here
    have hk : (env.lookup (.there .here) : ℕ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [tailRowsDataFrameImpl, RuleImpl] at h₁ h₂
    cases hu_v : (env.lookup .here).unit with
    | user _ _ => simp [hu_v] at h₁
    | row =>
        have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
        simp [hu_v] at h₁
        simp [hu_v', ← hk] at h₂
        obtain ⟨hw, hc1⟩ := h₁
        obtain ⟨hw', hc2⟩ := h₂
        subst w; subst c'; subst w'
        exact alignFresh hinv.sourceAlign .privDataFrame c rfl rfl (Nat.le_refl _)
          (Nat.le_refl _)
          (by simp [])
          (by simp [])
          (fun _hfin => by
            obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
            rw [hu_v] at hdist
            exact tailRows_records_bound hdist)


end PrivJail
