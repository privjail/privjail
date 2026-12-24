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
import PrivJail.Rules.DataFrame.Impls.Sort

noncomputable section

namespace PrivJail

private theorem int64SortTargets_nodup_of_in_range
    {lo hi : ℤ} (_hlo64 : Int64.minValue.toInt ≤ lo)
    (_hle : lo ≤ hi) (_hhi64 : hi ≤ Int64.maxValue.toInt) :
    ((List.range ((hi - lo).toNat + 1)).map
      (fun (off : ℕ) => lo + (off : ℤ))).Nodup := by
  refine List.Nodup.map_on ?_ (List.nodup_range)
  intro a ha b hb hab
  omega

private theorem int64SortTargets?_nodup {dom : ValueDomain} {targets : List ℤ}
    (h : int64SortTargets? dom = some targets) : targets.Nodup := by
  unfold int64SortTargets? at h
  split at h <;> try contradiction
  next d =>
    split at h <;> try contradiction
    next lo hi =>
      split at h <;> try contradiction
      next hguard =>
        cases h
        exact int64SortTargets_nodup_of_in_range hguard.1 hguard.2.1 hguard.2.2

private theorem sortValuesByName_records_bound {df df' : PrivDataFrame}
    {targets : List ℤ} {col : String} (hnodup : targets.Nodup)
    (hcols : df.value.columns = df'.value.columns)
    (hdist : Metric.lcs.dist df.value.rows df'.value.rows ≤ df.bound) :
    Metric.lcs.dist
        (df.value.sortValuesByInt64Targets targets col).rows
        (df'.value.sortValuesByInt64Targets targets col).rows
      ≤ df.bound :=
  Nat.le_trans
    (RawDataFrame.sortValuesByInt64Targets_lcs_le targets hnodup hcols)
    hdist

def sortValuesByNameDataFrameRuleSound :
    RuleSoundness sortValuesByNameDataFrameImpl where
  counter_sound := by
    intro env c
    dsimp only [sortValuesByNameDataFrameImpl, RuleImpl]
    cases hu_v : (env.lookup .here).unit with
    | user _ _ => simp
    | row =>
        simp
        cases hCol : uniqueColNameToIndex (env.lookup .here).value.columns
            (env.lookup (.there .here) : String) with
        | none => simp
        | some i =>
            simp
            cases hDom : (env.lookup .here).domain[i]? with
            | none => simp
            | some dom =>
                simp
                cases hTargets : int64SortTargets? dom <;> simp
  control_sound := by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨ha, hdomEq, hb, hcols, hu, hmr⟩ := hctrl.lookup .here
    have hname : (env.lookup (.there .here) : String) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    refine ⟨?_, ?_⟩
    · dsimp only [sortValuesByNameDataFrameImpl, RuleImpl]
      cases hu_v : (env.lookup .here).unit with
      | user key mf =>
          have hu_v' : (env'.lookup .here).unit = .user key mf := hu ▸ hu_v
          simp [ hu_v']
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
          cases hCol : uniqueColNameToIndex (env.lookup .here).value.columns
              (env.lookup (.there .here) : String) with
          | none =>
              have hCol' : uniqueColNameToIndex (env'.lookup .here).value.columns
                  (env'.lookup (.there .here) : String) = none := by
                rw [← hcols, ← hname]
                exact hCol
              simp [ hu_v',  hCol']
          | some i =>
              have hCol' : uniqueColNameToIndex (env'.lookup .here).value.columns
                  (env'.lookup (.there .here) : String) = some i := by
                rw [← hcols, ← hname]
                exact hCol
              cases hDom : (env.lookup .here).domain[i]? with
              | none =>
                  have hDom' : (env'.lookup .here).domain[i]? = none := by
                    rw [← hdomEq]
                    exact hDom
                  simp [ hu_v',  hCol', hDom, hDom']
              | some dom =>
                  have hDom' : (env'.lookup .here).domain[i]? = some dom := by
                    rw [← hdomEq]
                    exact hDom
                  cases hTargets : int64SortTargets? dom with
                  | none =>
                      simp [ hu_v',  hCol', hDom, hDom', hTargets]
                  | some targets =>
                      simp [ hu_v',  hCol', hDom, hDom', hTargets]
    · dsimp only [sortValuesByNameDataFrameImpl, RuleImpl]
      cases hu_v : (env.lookup .here).unit with
      | user key mf =>
          have hu_v' : (env'.lookup .here).unit = .user key mf := hu ▸ hu_v
          simp [ResultControlRel,  hu_v']
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
          cases hCol : uniqueColNameToIndex (env.lookup .here).value.columns
              (env.lookup (.there .here) : String) with
          | none =>
              have hCol' : uniqueColNameToIndex (env'.lookup .here).value.columns
                  (env'.lookup (.there .here) : String) = none := by
                rw [← hcols, ← hname]
                exact hCol
              simp [ResultControlRel, hu_v', hCol', hname]
          | some i =>
              have hCol' : uniqueColNameToIndex (env'.lookup .here).value.columns
                  (env'.lookup (.there .here) : String) = some i := by
                rw [← hcols, ← hname]
                exact hCol
              cases hDom : (env.lookup .here).domain[i]? with
              | none =>
                  have hDom' : (env'.lookup .here).domain[i]? = none := by
                    rw [← hdomEq]
                    exact hDom
                  simp [ResultControlRel,  hu_v',  hCol', hDom, hDom']
              | some dom =>
                  have hDom' : (env'.lookup .here).domain[i]? = some dom := by
                    rw [← hdomEq]
                    exact hDom
                  cases hTargets : int64SortTargets? dom with
                  | none =>
                      simp [ResultControlRel,  hu_v',  hCol', hDom, hDom',
                        hTargets]
                  | some targets =>
                      simp [ResultControlRel,  hu_v',  hCol',  hDom',
                        hTargets, ControlRel, PrivDataFrame.ControlRel,  hdomEq,
                        hb, hcols,  hmr]
  metadata_sound := by
    intro env w c c' envVal h_apply
    refine { shape := ?_, domain := ?_, size := ?_, finite := ?_ }
    · have hshape : RawDataFrame.IndexValid (env.lookup .here).value :=
        (envVal.metadata .here).shape
      dsimp only [sortValuesByNameDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          cases hCol : uniqueColNameToIndex (env.lookup .here).value.columns
              (env.lookup (.there .here) : String) with
          | none => simp [hu_v, hCol] at h_apply
          | some i =>
              cases hDom : (env.lookup .here).domain[i]? with
              | none => simp [hu_v, hCol, hDom] at h_apply
              | some dom =>
                  cases hTargets : int64SortTargets? dom with
                  | none => simp [hu_v, hCol, hDom, hTargets] at h_apply
                  | some targets =>
                      simp [hu_v, hCol, hDom, hTargets] at h_apply
                      obtain ⟨hw, _⟩ := h_apply
                      subst w
                      exact RawDataFrame.sortValuesByInt64Targets_indexValid
                        targets (env.lookup (.there .here) : String)
                        (env.lookup .here).value hshape
    · have hdom : ProdDomain.checkDataFrame (env.lookup .here).domain
          (env.lookup .here).value := (envVal.metadata .here).domain
      dsimp only [sortValuesByNameDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          cases hCol : uniqueColNameToIndex (env.lookup .here).value.columns
              (env.lookup (.there .here) : String) with
          | none => simp [hu_v, hCol] at h_apply
          | some i =>
              cases hDom : (env.lookup .here).domain[i]? with
              | none => simp [hu_v, hCol, hDom] at h_apply
              | some dom =>
                  cases hTargets : int64SortTargets? dom with
                  | none => simp [hu_v, hCol, hDom, hTargets] at h_apply
                  | some targets =>
                      simp [hu_v, hCol, hDom, hTargets] at h_apply
                      obtain ⟨hw, _⟩ := h_apply
                      subst w
                      exact ⟨
                        (by
                          intro row hrow
                          exact hdom.1 row
                            (RawDataFrame.mem_of_mem_sortValuesByInt64Targets hrow)),
                        (by
                          intro j d hd row hrow
                          exact hdom.2 j d hd row
                            (RawDataFrame.mem_of_mem_sortValuesByInt64Targets hrow))⟩
    · have hSize : MetadataComponent.SizeValid .privDataFrame (env.lookup .here) :=
        (envVal.metadata .here).size
      dsimp only [sortValuesByNameDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          cases hCol : uniqueColNameToIndex (env.lookup .here).value.columns
              (env.lookup (.there .here) : String) with
          | none => simp [hu_v, hCol] at h_apply
          | some i =>
              cases hDom : (env.lookup .here).domain[i]? with
              | none => simp [hu_v, hCol, hDom] at h_apply
              | some dom =>
                  cases hTargets : int64SortTargets? dom with
                  | none => simp [hu_v, hCol, hDom, hTargets] at h_apply
                  | some targets =>
                      simp [hu_v, hCol, hDom, hTargets] at h_apply
                      obtain ⟨hw, _⟩ := h_apply
                      subst w
                      obtain ⟨hCap, _⟩ := hSize
                      refine ⟨?_, by trivial⟩
                      cases hMR : (env.lookup .here).maxRecords with
                      | none => simp [recordsCappedBy]
                      | some N =>
                          rw [hMR] at hCap
                          simp only [recordsCappedBy] at hCap ⊢
                          exact Nat.le_trans
                            (RawDataFrame.sortValuesByInt64Targets_rows_length_le
                              targets (int64SortTargets?_nodup hTargets)
                              (env.lookup (.there .here) : String) (env.lookup .here).value)
                            hCap
    · have hfin : PrivDataFrame.FiniteValid (env.lookup .here) :=
        (envVal.metadata .here).finite
      dsimp only [sortValuesByNameDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          cases hCol : uniqueColNameToIndex (env.lookup .here).value.columns
              (env.lookup (.there .here) : String) with
          | none => simp [hu_v, hCol] at h_apply
          | some i =>
              cases hDom : (env.lookup .here).domain[i]? with
              | none => simp [hu_v, hCol, hDom] at h_apply
              | some dom =>
                  cases hTargets : int64SortTargets? dom with
                  | none => simp [hu_v, hCol, hDom, hTargets] at h_apply
                  | some targets =>
                      simp [hu_v, hCol, hDom, hTargets] at h_apply
                      obtain ⟨hw, _⟩ := h_apply
                      subst w
                      intro row hrow cell hcell
                      exact hfin row
                        (RawDataFrame.mem_of_mem_sortValuesByInt64Targets hrow) cell hcell
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have hctrl := hinv.control
    have h₁ := hrun
    have h₂ := hrun'
    obtain ⟨_, hdomEq, _, hcols, hu, _⟩ := hctrl.lookup .here
    have hname : (env.lookup (.there .here) : String) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [sortValuesByNameDataFrameImpl, RuleImpl] at h₁ h₂
    cases hu_v : (env.lookup .here).unit with
    | user _ _ => simp [hu_v] at h₁
    | row =>
        have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
        cases hCol : uniqueColNameToIndex (env.lookup .here).value.columns
            (env.lookup (.there .here) : String) with
        | none => simp [hu_v, hCol] at h₁
        | some i =>
            have hCol' : uniqueColNameToIndex (env'.lookup .here).value.columns
                (env'.lookup (.there .here) : String) = some i := by
              rw [← hcols, ← hname]
              exact hCol
            cases hDom : (env.lookup .here).domain[i]? with
            | none => simp [hu_v, hCol, hDom] at h₁
            | some dom =>
                have hDom' : (env'.lookup .here).domain[i]? = some dom := by
                  rw [← hdomEq]
                  exact hDom
                cases hTargets : int64SortTargets? dom with
                | none => simp [hu_v, hCol, hDom, hTargets] at h₁
                | some targets =>
                    simp [hu_v, hCol, hDom, hTargets] at h₁
                    rw [← hname] at h₂
                    have hCol'' : uniqueColNameToIndex (env'.lookup .here).value.columns
                        (env.lookup (.there .here) : String) = some i := by
                      rw [← hcols]
                      exact hCol
                    simp [hu_v', hCol'', hDom', hTargets] at h₂
                    obtain ⟨hw, _⟩ := h₁
                    obtain ⟨hw', _⟩ := h₂
                    subst w; subst w'
                    obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
                    rw [hu_v] at hdist
                    refine ⟨PrivDataFrame.ControlRel.bound_eq hout, ?_⟩
                    exact sortValuesByName_records_bound
                      (int64SortTargets?_nodup hTargets) hcols hdist
  align_sound := by
    intro env env' w w' c c' hinv hrun hrun' _hout _hmono
    have hctrl := hinv.control
    have h₁ := hrun
    have h₂ := hrun'
    obtain ⟨_, hdomEq, _, hcols, hu, _⟩ := hctrl.lookup .here
    have hname : (env.lookup (.there .here) : String) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [sortValuesByNameDataFrameImpl, RuleImpl] at h₁ h₂
    cases hu_v : (env.lookup .here).unit with
    | user _ _ => simp [hu_v] at h₁
    | row =>
        have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
        cases hCol : uniqueColNameToIndex (env.lookup .here).value.columns
            (env.lookup (.there .here) : String) with
        | none => simp [hu_v, hCol] at h₁
        | some i =>
            have hCol' : uniqueColNameToIndex (env'.lookup .here).value.columns
                (env'.lookup (.there .here) : String) = some i := by
              rw [← hcols, ← hname]
              exact hCol
            cases hDom : (env.lookup .here).domain[i]? with
            | none => simp [hu_v, hCol, hDom] at h₁
            | some dom =>
                have hDom' : (env'.lookup .here).domain[i]? = some dom := by
                  rw [← hdomEq]
                  exact hDom
                cases hTargets : int64SortTargets? dom with
                | none => simp [hu_v, hCol, hDom, hTargets] at h₁
                | some targets =>
                    simp [hu_v, hCol, hDom, hTargets] at h₁
                    rw [← hname] at h₂
                    have hCol'' : uniqueColNameToIndex (env'.lookup .here).value.columns
                        (env.lookup (.there .here) : String) = some i := by
                      rw [← hcols]
                      exact hCol
                    simp [hu_v', hCol'', hDom', hTargets] at h₂
                    obtain ⟨hw, hc1⟩ := h₁
                    obtain ⟨hw', hc2⟩ := h₂
                    subst w; subst c'; subst w'
                    exact alignFresh hinv.sourceAlign .privDataFrame c rfl rfl (Nat.le_refl _)
                      (Nat.le_refl _)
                      (by simp)
                      (by simp)
                      (fun _hfin => by
                        obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
                        rw [hu_v] at hdist
                        exact sortValuesByName_records_bound
                          (int64SortTargets?_nodup hTargets) hcols hdist)


end PrivJail
