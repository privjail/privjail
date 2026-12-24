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
import PrivJail.Rules.DataFrame.Impls.User
import PrivJail.Rules.DataFrame.Proofs.Dropna
import PrivJail.Rules.Series.Proofs

noncomputable section

namespace PrivJail

private theorem maskRowsBySeries_rows_eq_maskRows
    (df : RawDataFrame) (mask : RawSeries) :
    (df.maskRowsBySeries mask).rows =
      (df.maskRows mask.toBoolList).rows := by
  rw [RawDataFrame.maskRowsBySeries_rows, RawDataFrame.maskRows_rows]

private theorem maskRowsBySeries_sublist
    (df : RawDataFrame) (mask : RawSeries) :
    (df.maskRowsBySeries mask).rows.Sublist df.rows := by
  rw [maskRowsBySeries_rows_eq_maskRows]
  exact RawDataFrame.maskRows_sublist df mask.toBoolList

private theorem maskRowsBySeries_length_le
    (df : RawDataFrame) (mask : RawSeries) :
    (df.maskRowsBySeries mask).rows.length ≤ df.rows.length := by
  rw [maskRowsBySeries_rows_eq_maskRows]
  exact RawDataFrame.maskRows_length_le df mask.toBoolList

private theorem projectedSeries_valid
    (df : RawDataFrame) (values : RawSeriesValues) (name : Option String)
    (hlen : values.length = df.rows.length)
    (hidx : RawDataFrame.IndexValid df) :
    RawSeries.Valid { values := values, index := df.index, name := name } := by
  rcases hidx with hidx | hidx
  · exact Or.inl hidx
  · exact Or.inr (hidx.trans hlen.symm)

private theorem colInt64Series_valid (i : ℕ) (df : RawDataFrame)
    (hidx : RawDataFrame.IndexValid df) :
    RawSeries.Valid (df.colInt64Series i) := by
  apply projectedSeries_valid df
  · simp [RawDataFrame.colInt64, RawSeriesValues.length]
  · exact hidx

private theorem colUInt64Series_valid (i : ℕ) (df : RawDataFrame)
    (hidx : RawDataFrame.IndexValid df) :
    RawSeries.Valid (df.colUInt64Series i) := by
  apply projectedSeries_valid df
  · simp [RawDataFrame.colUInt64, RawSeriesValues.length]
  · exact hidx

private theorem colBoolSeries_valid (i : ℕ) (df : RawDataFrame)
    (hidx : RawDataFrame.IndexValid df) :
    RawSeries.Valid (df.colBoolSeries i) := by
  apply projectedSeries_valid df
  · simp [RawDataFrame.colBool, RawSeriesValues.length]
  · exact hidx

private theorem colStringSeries_valid (i : ℕ) (df : RawDataFrame)
    (hidx : RawDataFrame.IndexValid df) :
    RawSeries.Valid (df.colStringSeries i) := by
  apply projectedSeries_valid df
  · simp [RawDataFrame.colString, RawSeriesValues.length]
  · exact hidx

private theorem colFloat64Series_valid (i : ℕ) (df : RawDataFrame)
    (hidx : RawDataFrame.IndexValid df) :
    RawSeries.Valid (df.colFloat64Series i) := by
  apply projectedSeries_valid df
  · simp [RawDataFrame.colFloat64, RawSeriesValues.length]
  · exact hidx

private theorem userBoundedBatch_headKPerUser_outputMaxFreq
    (key n : Nat) (maxFreq : Option Nat) (rows : List RawRow)
    (hInput : ∀ m, maxFreq = some m → userBoundedBatch key m rows) :
    userBoundedBatch key (headByUserOutputMaxFreq n maxFreq)
      (RawRows.headKPerUser key n rows) := by
  cases maxFreq with
  | none =>
      exact RawRows.userBoundedBatch_headKPerUser key n rows
  | some m =>
      intro u
      apply Nat.le_min.2
      refine ⟨RawRows.userBoundedBatch_headKPerUser key n rows u, ?_⟩
      exact (userBoundedBatch_sublist key m
        (RawRows.headKPerUser_sublist key n rows) (hInput m rfl)) u

noncomputable def headByUserDataFrameRuleSound : RuleSoundness headByUserDataFrameImpl :=
  .ofBoundLocalAlign
    (counter_sound := by
      intro env c
      dsimp only [headByUserDataFrameImpl, RuleImpl]
      by_cases hguard : 0 ≤ (env.lookup (.there (.there .here)) : ℤ)
      · simp only [if_pos hguard]
        cases hu_v : (env.lookup .here).unit with
        | row => simp
        | user _ _ => simp ; split <;> omega
      · simp only [if_neg hguard]; omega)
    (control_sound := by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨ha, hd, hb, hcols, hu, hmr⟩ := hctrl.lookup .here
    dsimp only [headByUserDataFrameImpl, RuleImpl]
    have hkey : (env.lookup (.there .here) : ℕ)
        = (env'.lookup (.there .here) : ℕ) := hctrl.lookup (.there .here)
    have hk_int : (env.lookup (.there (.there .here)) : ℤ)
        = (env'.lookup (.there (.there .here)) : ℤ) :=
      hctrl.lookup (.there (.there .here))
    have hk : ((env.lookup (.there (.there .here)) : ℤ)).toNat
            = ((env'.lookup (.there (.there .here)) : ℤ)).toNat := by rw [hk_int]
    have hcounterEq : (headByUserDataFrameImpl env c).2 =
        (headByUserDataFrameImpl env' c).2 := by
      dsimp only [headByUserDataFrameImpl, RuleImpl]
      by_cases hguard : 0 ≤ (env.lookup (.there (.there .here)) : ℤ)
      · have hguard' : 0 ≤ (env'.lookup (.there (.there .here)) : ℤ) :=
          hk_int ▸ hguard
        simp only [if_pos hguard, if_pos hguard']
        cases hu_v : (env.lookup .here).unit with
        | row =>
            have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
            simp [ hu_v']
        | user key' mf =>
            have hu_v' : (env'.lookup .here).unit = .user key' mf := hu ▸ hu_v
            simp [ hu_v', hkey]
            split <;> rfl
      · have hguard' : ¬ 0 ≤ (env'.lookup (.there (.there .here)) : ℤ) :=
          fun h => hguard (hk_int ▸ h)
        simp only [if_neg hguard, if_neg hguard']
    refine ⟨hcounterEq, ?_⟩
    by_cases hguard : 0 ≤ (env.lookup (.there (.there .here)) : ℤ)
    · have hguard' : 0 ≤ (env'.lookup (.there (.there .here)) : ℤ) :=
        hk_int ▸ hguard
      simp only [if_pos hguard, if_pos hguard']
      cases hu_v : (env.lookup .here).unit with
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
          simp [ResultControlRel,  hu_v']
      | user key' mf =>
          have hu_v' : (env'.lookup .here).unit = .user key' mf := hu ▸ hu_v
          by_cases hkey_eq : key' = env.lookup (.there .here)
          · have hkey_eq' : key' = env'.lookup (.there .here) := by
              rw [← hkey]; exact hkey_eq
            simp [ResultControlRel,  hu_v', hkey_eq,
                  ControlRel, PrivDataFrame.ControlRel,  hd, hb, hcols,  hmr, hkey, hk]
          · have hkey_eq' : ¬ key' = env'.lookup (.there .here) := by
              rw [← hkey]; exact hkey_eq
            simp [ResultControlRel,  hu_v', hkey_eq, hkey_eq']
    · have hguard' : ¬ 0 ≤ (env'.lookup (.there (.there .here)) : ℤ) :=
        fun h => hguard (hk_int ▸ h)
      simp only [if_neg hguard, if_neg hguard', ResultControlRel])
    (metadata_sound := by
    intro env w c c' envVal h_apply
    dsimp only [headByUserDataFrameImpl, RuleImpl] at h_apply
    -- Public nonnegative-`k` guard split; the negative branch is
    -- contradictory in the success case.
    split at h_apply
    rotate_left
    · exact absurd h_apply (by simp)
    refine ⟨?_, ?_, ?_, ?_⟩
    · cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h_apply
      | user key' mf =>
          simp [hu_v] at h_apply
          split at h_apply
          · simp at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            left
            exact RawDataFrame.headByUser_index _ _ _
          · simp at h_apply
    · -- domain
      have hdomFn : ∀ {ty : CoreTy} (ref : Ref _ ty), MetadataComponent.DomainValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).domain
      cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h_apply
      | user key' mf =>
          simp [hu_v] at h_apply
          split at h_apply
          case isTrue hkey_eq =>
            simp at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            show ProdDomain.checkDataFrame _ _
            have hdc : ProdDomain.checkDataFrame (env.lookup .here).domain
                (env.lookup .here).value := hdomFn .here
            refine ⟨?_, ?_⟩
            · intro row hrow
              -- row in head-k output ⇒ row in input.rows (Sublist)
              have hsub :
                  (RawRows.headKPerUser (env.lookup (.there .here))
                     ((env.lookup (.there (.there .here)) : ℤ)).toNat
                     (env.lookup .here).value.rows).Sublist
                  (env.lookup .here).value.rows :=
                RawRows.headKPerUser_sublist _ _ _
              exact hdc.1 _ (hsub.mem hrow)
            · intro i d hd' row hrow
              apply hdc.2 i d hd' row
              have hsub :
                  (RawRows.headKPerUser (env.lookup (.there .here))
                     ((env.lookup (.there (.there .here)) : ℤ)).toNat
                     (env.lookup .here).value.rows).Sublist
                  (env.lookup .here).value.rows :=
                RawRows.headKPerUser_sublist _ _ _
              exact hsub.mem hrow
          case isFalse _ => simp at h_apply
    · -- size
      have hSize : MetadataComponent.SizeValid .privDataFrame (env.lookup .here) := (envVal.metadata .here).size
      cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h_apply
      | user key' mf =>
          simp [hu_v] at h_apply
          split at h_apply
          case isTrue hkey_eq =>
            simp at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            refine ⟨?_, ?_⟩
            · -- Record cap: sublist preserves length bound.
              have hSizeCap := hSize.1
              change recordsCappedBy (env.lookup .here).maxRecords
                       (env.lookup .here).value.rows at hSizeCap
              cases hMR : (env.lookup .here).maxRecords with
              | none => rw [hMR] at hSizeCap; simp [recordsCappedBy]
              | some N =>
                  rw [hMR] at hSizeCap
                  simp only [recordsCappedBy] at hSizeCap ⊢
                  refine Nat.le_trans ?_ hSizeCap
                  exact (RawRows.headKPerUser_sublist _ _ _).length_le
            · -- The output cap is bounded both by the requested head size
              -- and by any stronger cap already carried by the input.
              have hInput : ∀ m, mf = some m →
                  userBoundedBatch key' m (env.lookup .here).value.rows := by
                intro m hmf
                subst mf
                simpa [PrivDataFrame.SizeValid, hu_v] using hSize.2
              simpa [RawDataFrame.headByUser_rows, hkey_eq] using
                userBoundedBatch_headKPerUser_outputMaxFreq key'
                  ((env.lookup (.there (.there .here)) : ℤ)).toNat mf
                  (env.lookup .here).value.rows hInput
          case isFalse _ => simp at h_apply
    · -- finite: head-k output rows are a sublist of the input rows.
      have hfinDF : ∀ row ∈ (env.lookup .here).value.rows, ∀ cell ∈ row,
          RawValue.FiniteCell cell := (envVal.metadata .here).finite
      cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h_apply
      | user key' mf =>
          simp [hu_v] at h_apply
          split at h_apply
          case isTrue _ =>
            simp at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            intro row hrow cell hcell
            have hsub :
                (RawRows.headKPerUser (env.lookup (.there .here))
                   ((env.lookup (.there (.there .here)) : ℤ)).toNat
                   (env.lookup .here).value.rows).Sublist
                (env.lookup .here).value.rows :=
              RawRows.headKPerUser_sublist _ _ _
            exact hfinDF _ (hsub.mem hrow) cell hcell
          case isFalse _ => simp at h_apply)
    (sound := by
      intro env env' w w' c c' hinv h₁ h₂ hctrl_out
      have hctrl := hinv.control
      obtain ⟨_, _, _, _, hu, _⟩ := hctrl.lookup .here
      dsimp only [headByUserDataFrameImpl, RuleImpl] at h₁ h₂
      have hkey : (env.lookup (.there .here) : ℕ)
          = (env'.lookup (.there .here) : ℕ) := hctrl.lookup (.there .here)
      have hk_int : (env.lookup (.there (.there .here)) : ℤ)
          = (env'.lookup (.there (.there .here)) : ℤ) :=
        hctrl.lookup (.there (.there .here))
      have hk : ((env.lookup (.there (.there .here)) : ℤ)).toNat
              = ((env'.lookup (.there (.there .here)) : ℤ)).toNat := by rw [hk_int]
      -- Public nonnegative-`k` guard split.
      split at h₁
      rotate_left
      · exact absurd h₁ (by simp)
      split at h₂
      rotate_left
      · exact absurd h₂ (by simp)
      cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h₁
      | user key' mf =>
          have hu_v' : (env'.lookup .here).unit = .user key' mf := hu ▸ hu_v
          simp [hu_v] at h₁
          simp [hu_v'] at h₂
          split at h₁
          case isTrue hkey_eq =>
            have hkey_eq' : key' = env'.lookup (.there .here) := by
              rw [← hkey]; exact hkey_eq
            simp [hkey_eq'] at h₂
            simp at h₁ h₂
            obtain ⟨hw, hc⟩ := h₁; obtain ⟨hw', hc'⟩ := h₂
            cases hw; cases hc; cases hw'; cases hc'
            obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
            rw [hu_v] at hdist
            have hSize : MetadataComponent.SizeValid .privDataFrame
                (env.lookup .here) := (hinv.valid.metadata .here).size
            have hSize' : MetadataComponent.SizeValid .privDataFrame
                (env'.lookup .here) := (hinv.valid'.metadata .here).size
            have hInput : ∀ m, mf = some m →
                userBoundedBatch key' m (env.lookup .here).value.rows := by
              intro m hmf
              subst mf
              simpa [PrivDataFrame.SizeValid, hu_v] using hSize.2
            have hInput' : ∀ m, mf = some m →
                userBoundedBatch key' m (env'.lookup .here).value.rows := by
              intro m hmf
              subst mf
              simpa [PrivDataFrame.SizeValid, hu_v'] using hSize'.2
            have hkey_eq2 : key' = env.lookup (.there .here) := hkey_eq
            subst hkey_eq2
            change (Metric.userBatchRows (env.lookup (.there .here))).dist
                (env.lookup .here).value.rows
                (env'.lookup .here).value.rows
                ≤ (env.lookup .here).bound at hdist
            -- One distance derivation serves both the BoundRel and the
            -- fresh side-car's hdist.
            have hout : (Metric.userBatchRows (env.lookup (.there .here))).dist
                (RawDataFrame.headByUser (env.lookup (.there .here))
                  ((env.lookup (.there (.there .here)) : ℤ)).toNat
                  (env.lookup .here).value).rows
                (RawDataFrame.headByUser (env'.lookup (.there .here))
                  ((env'.lookup (.there (.there .here)) : ℤ)).toNat
                  (env'.lookup .here).value).rows
                ≤ (env.lookup .here).bound := by
              simp only [RawDataFrame.headByUser_rows, ← hkey, ← hk]
              exact Nat.le_trans
                (userBatchRows_headKPerUser_le _ _ _ _) hdist
            have hupdate : AlignmentEvidence env env' c (c + 1) .privDataFrame
                { value := RawDataFrame.headByUser (env.lookup (.there .here))
                    ((env.lookup (.there (.there .here)) : ℤ)).toNat
                    (env.lookup .here).value,
                  domain := (env.lookup .here).domain,
                  align := c,
                  bound := (env.lookup .here).bound,
                  unit := .user (env.lookup (.there .here))
                    (some (headByUserOutputMaxFreq
                      ((env.lookup (.there (.there .here)) : ℤ)).toNat mf)),
                  maxRecords := (env.lookup .here).maxRecords }
                { value := RawDataFrame.headByUser (env'.lookup (.there .here))
                    ((env'.lookup (.there (.there .here)) : ℤ)).toNat
                    (env'.lookup .here).value,
                  domain := (env'.lookup .here).domain,
                  align := c,
                  bound := (env'.lookup .here).bound,
                  unit := .user (env'.lookup (.there .here))
                    (some (headByUserOutputMaxFreq
                      ((env'.lookup (.there (.there .here)) : ℤ)).toNat mf)),
                  maxRecords := (env'.lookup .here).maxRecords } := by
              refine alignFresh hinv.sourceAlign .privDataFrame c rfl rfl (Nat.le_refl _)
                (Nat.le_refl _) ?_ ?_ ?_
              · dsimp [RecordCap.metricSpec, RecordMetricSpec.Valid,
                  RecordCap.impl, dataFrameRecordImpl, dataFrameRecordSpec]
                simpa [RawDataFrame.headByUser_rows] using
                  userBoundedBatch_headKPerUser_outputMaxFreq
                    (env.lookup (.there .here))
                    ((env.lookup (.there (.there .here)) : ℤ)).toNat
                    mf (env.lookup .here).value.rows hInput
              · dsimp [RecordCap.metricSpec, RecordMetricSpec.Valid,
                  RecordCap.impl, dataFrameRecordImpl, dataFrameRecordSpec]
                simpa [RawDataFrame.headByUser_rows, ← hkey, ← hk] using
                  userBoundedBatch_headKPerUser_outputMaxFreq
                    (env.lookup (.there .here))
                    ((env.lookup (.there (.there .here)) : ℤ)).toNat
                    mf (env'.lookup .here).value.rows hInput'
              intro _hfin
              dsimp [RecordCap.metricSpec, RecordCap.impl,
                dataFrameRecordImpl, dataFrameRecordSpec, RecordCap.bound]
              simpa [RawDataFrame.headByUser_rows] using hout
            exact ⟨⟨PrivDataFrame.ControlRel.bound_eq hctrl_out, hout⟩,
              fun _hmono => hupdate⟩
          case isFalse _ => simp at h₁)

noncomputable def userToRowDataFrameRuleSound : RuleSoundness userToRowDataFrameImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [userToRowDataFrameImpl, RuleImpl]
    cases hu_v : (env.lookup .here).unit with
    | row => simp
    | user _ mf => cases mf <;> simp )
  control_sound := by
    intro env env' c ctx
    have hcounter : ∀ env c, (userToRowDataFrameImpl env c).2 = c := by
      intro env c
      dsimp only [userToRowDataFrameImpl, RuleImpl]
      cases hu_v : (env.lookup .here).unit with
      | row => simp
      | user _ mf => cases mf <;> simp
    refine ⟨by rw [hcounter env c, hcounter env' c], ?_⟩
    obtain ⟨ha, hd, hb, hcols, hu, hmr⟩ := ctx.control.lookup .here
    dsimp only [userToRowDataFrameImpl, RuleImpl]
    cases hu_v : (env.lookup .here).unit with
    | row =>
        have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
        simp [ResultControlRel,  hu_v']
    | user key mf =>
        have hu_v' : (env'.lookup .here).unit = .user key mf := hu ▸ hu_v
        cases mf with
        | none => simp [ResultControlRel,  hu_v']
        | some k =>
            simp [ResultControlRel,  hu_v', ControlRel, PrivDataFrame.ControlRel,
                  ha, hd, hb, hcols, hmr]
  metadata_sound := by
    intro env w c c' envVal h_apply
    refine ⟨?_, ?_, ?_, ?_⟩
    · dsimp only [userToRowDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h_apply
      | user _ mf =>
          cases mf with
          | none => simp [hu_v] at h_apply
          | some _ =>
              simp [hu_v] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              exact (envVal.metadata .here).shape
    · -- domain
      have hdomFn : ∀ {ty : CoreTy} (ref : Ref _ ty), MetadataComponent.DomainValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).domain
      dsimp only [userToRowDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h_apply
      | user key mf =>
          cases mf with
          | none => simp [hu_v] at h_apply
          | some k =>
              simp [hu_v] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              -- Output's value = input's value; domain unchanged.
              exact hdomFn .here
    · -- size
      have hSize : MetadataComponent.SizeValid .privDataFrame (env.lookup .here) := (envVal.metadata .here).size
      dsimp only [userToRowDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h_apply
      | user key mf =>
          cases mf with
          | none => simp [hu_v] at h_apply
          | some k =>
              simp [hu_v] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              -- Output's value = input's value; maxRecords/value.rows unchanged.
              -- output unit is `.row`, so the
              -- user-batch arm is trivial; the record cap transfers from
              -- the input's first MetadataComponent.SizeValid conjunct.
              exact ⟨hSize.1, trivial⟩
    · -- finite: output value = input value.
      have hfinDF : ∀ row ∈ (env.lookup .here).value.rows, ∀ cell ∈ row,
          RawValue.FiniteCell cell := (envVal.metadata .here).finite
      dsimp only [userToRowDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h_apply
      | user key mf =>
          cases mf with
          | none => simp [hu_v] at h_apply
          | some k =>
              simp [hu_v] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              exact hfinDF
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hu := PrivDataFrame.ControlRel.unit_eq (hinv.control.lookup .here)
    dsimp only [userToRowDataFrameImpl, RuleImpl] at happly₁ happly₂
    cases hu_v : (env.lookup .here).unit with
    | row => simp [hu_v] at happly₁
    | user key mf =>
        have hu_v' : (env'.lookup .here).unit = .user key mf := hu ▸ hu_v
        cases mf with
        | none => simp [hu_v] at happly₁
        | some k =>
            simp [hu_v] at happly₁
            simp [hu_v'] at happly₂
            obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
            cases hw; cases hw'
            -- Input BoundRel for `.user key (some k)`: bound_eq + userBatch dist.
            obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
            rw [hu_v] at hdist
            change (Metric.userBatchRows key).dist
              (env.lookup .here).value.rows
              (env'.lookup .here).value.rows
              ≤ (env.lookup .here).bound at hdist
            -- MetadataComponent.SizeValid carries `userBoundedBatch key k` for both env sides.
            have hSize := (hinv.valid.metadata (ty := .privDataFrame) .here).size
            have hSize' := (hinv.valid'.metadata (ty := .privDataFrame) .here).size
            simp only [MetadataComponent.SizeValid, PrivDataFrame.SizeValid, hu_v, hu_v']
              at hSize hSize'
            obtain ⟨_, hbd⟩ := hSize
            obtain ⟨_, hbd'⟩ := hSize'
            -- Output BoundRel for `.row`: bound_eq + lcs distance bound.
            refine ⟨PrivDataFrame.ControlRel.bound_eq hctrl_out, ?_⟩
            show Metric.lcs.dist (env.lookup .here).value.rows
                                 (env'.lookup .here).value.rows
              ≤ k * (env.lookup .here).bound
            calc Metric.lcs.dist (env.lookup .here).value.rows
                  (env'.lookup .here).value.rows
                ≤ k * (Metric.userBatchRows key).dist (env.lookup .here).value.rows
                    (env'.lookup .here).value.rows :=
                  userBatchRows_lcs_bridge hbd hbd'
              _ ≤ k * (env.lookup .here).bound := Nat.mul_le_mul_left k hdist
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out _hmono
    have hu := PrivDataFrame.ControlRel.unit_eq (hinv.control.lookup .here)
    dsimp only [userToRowDataFrameImpl, RuleImpl] at h₁ h₂
    cases hu_v : (env.lookup .here).unit with
    | row => simp [hu_v] at h₁
    | user key mf =>
        have hu_v' : (env'.lookup .here).unit = .user key mf := hu ▸ hu_v
        cases mf with
        | none => simp [hu_v] at h₁
        | some k =>
            simp [hu_v] at h₁
            simp [hu_v'] at h₂
            obtain ⟨hw, hc⟩ := h₁; obtain ⟨hw', hc'⟩ := h₂
            cases hw; cases hc; cases hw'; cases hc'
            refine alignViewSidecar hinv.sourceAlign .here .privDataFrame
              .privDataFrame (fun row => row) rfl rfl ?_ ?_
              (Nat.le_refl _) (.scaledLcsMap k ?_ ?_ ?_ ?_ ?_)
            · simp [RecordCap.impl, dataFrameRecordImpl,
                dataFrameRecordSpec]
            · simp [RecordCap.impl, dataFrameRecordImpl,
                dataFrameRecordSpec]
            · intro hkind
              have hk := RecordCap.recordMetricMode_privDataFrame_user
                (env.lookup .here) key (some k) hu_v
              rw [hk] at hkind
              cases hkind
            · exact RecordCap.recordMetricMode_privDataFrame_row _ rfl
            · intro _
              trivial
            · exact Nat.le_refl _
            · intro σ kind hmeta
              exact hmeta.source_scale_of_user_destination
                (dstGrouping :=
                  { userId := RawRow.userKey key, maxFreq := some k })
                (by simp [RecordCap.metricSpec, RecordCap.impl,
                  dataFrameRecordImpl, dataFrameRecordSpec, hu_v,
                  RecordMetricSpec.userBatchRows])
                (by simp [RecordCap.metricSpec, RecordCap.impl,
                  dataFrameRecordImpl, dataFrameRecordSpec, hu_v,
                  RecordMetricSpec.userBatchRows]))

noncomputable def isRowDataFrameRuleSound : RuleSoundness isRowDataFrameImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := by
    intro env env' c ctx
    refine ⟨rfl, ?_⟩
    have hu := PrivDataFrame.ControlRel.unit_eq (ctx.control.lookup .here)
    dsimp only [isRowDataFrameImpl, RuleImpl]
    -- After `@[reducible]` dispatchers, the central
    -- `ResultControlRel`/`ControlRel` for `.pub Bool` already collapses
    -- to `b = b` via `hu`, so the explicit `cases ... <;> simp` is now
    -- redundant.
    simp only [ResultControlRel, hu]
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    -- Output type is `.pub Bool`; strict `BoundRel (.pub _) _ _` is `True`.
    intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

noncomputable def shapeUserDataFrameRuleSound : RuleSoundness shapeUserDataFrameImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [shapeUserDataFrameImpl, RuleImpl]
    cases (env.lookup .here).unit with
    | row => rfl
    | user _ mf => cases mf <;> rfl)
  control_sound := by
    intro env env' c ctx
    have hcounter : ∀ env c, (shapeUserDataFrameImpl env c).2 = c := by
      intro env c
      dsimp only [shapeUserDataFrameImpl, RuleImpl]
      cases (env.lookup .here).unit with
      | row => rfl
      | user _ mf => cases mf <;> rfl
    refine ⟨by rw [hcounter env c, hcounter env' c], ?_⟩
    obtain ⟨_, hdom, hb, _, hu, _⟩ := ctx.control.lookup .here
    dsimp only [shapeUserDataFrameImpl, RuleImpl]
    cases hu_v : (env.lookup .here).unit with
    | row =>
        have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
        simp [ResultControlRel,  hu_v']
    | user key mf =>
        have hu_v' : (env'.lookup .here).unit = .user key mf := hu ▸ hu_v
        cases mf with
        | none => simp [ResultControlRel,  hu_v']
        | some k =>
            simp only [ResultControlRel,  hu_v']
            refine ⟨?_, ?_⟩
            · show k * (env.lookup .here).bound
                  = k * (env'.lookup .here).bound
              rw [hb]
            · show Int.ofNat (env.lookup .here).domain.length
                  = Int.ofNat (env'.lookup .here).domain.length
              rw [hdom]
  metadata_sound := fun _ _ => ⟨trivial, trivial⟩
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hu := PrivDataFrame.ControlRel.unit_eq (hinv.control.lookup .here)
    dsimp only [shapeUserDataFrameImpl, RuleImpl] at happly₁ happly₂
    cases hu_v : (env.lookup .here).unit with
    | row => simp [hu_v] at happly₁
    | user key mf =>
        have hu_v' : (env'.lookup .here).unit = .user key mf := hu ▸ hu_v
        cases mf with
        | none => simp [hu_v] at happly₁
        | some k =>
            simp [hu_v] at happly₁
            simp [hu_v'] at happly₂
            obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
            cases hw; cases hw'
            obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
            rw [hu_v] at hdist
            change (Metric.userBatchRows key).dist
              (env.lookup .here).value.rows
              (env'.lookup .here).value.rows
              ≤ (env.lookup .here).bound at hdist
            have hSize := (hinv.valid.metadata (ty := .privDataFrame) .here).size
            have hSize' := (hinv.valid'.metadata (ty := .privDataFrame) .here).size
            simp only [MetadataComponent.SizeValid, PrivDataFrame.SizeValid,
              hu_v, hu_v'] at hSize hSize'
            obtain ⟨_, hbd⟩ := hSize
            obtain ⟨_, hbd'⟩ := hSize'
            refine ⟨⟨hctrl_out.1, ?_⟩, trivial⟩
            show Metric.nat.dist (env.lookup .here).value.rows.length
                                 (env'.lookup .here).value.rows.length
              ≤ k * (env.lookup .here).bound
            calc Metric.nat.dist (env.lookup .here).value.rows.length
                  (env'.lookup .here).value.rows.length
                ≤ Metric.lcs.dist (env.lookup .here).value.rows
                    (env'.lookup .here).value.rows :=
                  length_dist_le_lcsDist _ _
              _ ≤ k * (Metric.userBatchRows key).dist
                    (env.lookup .here).value.rows
                    (env'.lookup .here).value.rows :=
                  userBatchRows_lcs_bridge hbd hbd'
              _ ≤ k * (env.lookup .here).bound := Nat.mul_le_mul_left k hdist
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

noncomputable def maskUserDataFrameRuleSound :
    RuleSoundness maskUserDataFrameImpl :=
  .ofBoundLocalAlign
    (counter_sound := by
      intro env c
      dsimp only [maskUserDataFrameImpl, RuleImpl]
      cases hu : (env.lookup .here).unit with
      | row => simp
      | user _ _ =>
          cases h : (env.lookup (.there .here)).domain with
          | bool _ => simp; split <;> omega
          | int64 _ => simp
          | nullableInt64 _ => simp
          | uint64 _ => simp
          | nullableUInt64 _ => simp
          | nullableBool _ => simp
          | string _ => simp
          | nullableString _ => simp
          | float64 _ => simp
          | nullableFloat64 _ => simp)
    (control_sound := by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨ha₁, hd₁, hb₁, hc₁, hu₁, hmr₁⟩ := hctrl.lookup .here
    obtain ⟨ha₂, hd₂, _, _⟩ := hctrl.lookup (.there .here)
    have hcounterEq : (maskUserDataFrameImpl env c).2 =
        (maskUserDataFrameImpl env' c).2 := by
      dsimp only [maskUserDataFrameImpl, RuleImpl]
      cases hu_v : (env.lookup .here).unit with
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := hu₁ ▸ hu_v
          simp [ hu_v']
      | user key mf =>
          have hu_v' : (env'.lookup .here).unit = .user key mf := hu₁ ▸ hu_v
          cases hdom : (env.lookup (.there .here)).domain with
          | bool _ =>
              have hdom' : (env'.lookup (.there .here)).domain =
                  (env.lookup (.there .here)).domain := hd₂.symm
              by_cases halign :
                  (env.lookup .here).align = (env.lookup (.there .here)).align
              · have halign' : (env'.lookup .here).align =
                    (env'.lookup (.there .here)).align := by
                  rw [← ha₁, ← ha₂]; exact halign
                simp [ hu_v', hdom, hdom', halign, halign']
              · have halign' : ¬ ((env'.lookup .here).align =
                    (env'.lookup (.there .here)).align) := by
                  rw [← ha₁, ← ha₂]; exact halign
                simp [ hu_v', hdom, hdom', halign, halign']
          | int64 _ =>
              have hdom' := hd₂.symm
              simp [ hu_v', hdom, hdom']
          | nullableInt64 _ =>
              have hdom' := hd₂.symm
              simp [ hu_v', hdom, hdom']
          | uint64 _ =>
              have hdom' := hd₂.symm
              simp [ hu_v', hdom, hdom']
          | nullableUInt64 _ =>
              have hdom' := hd₂.symm
              simp [ hu_v', hdom, hdom']
          | nullableBool _ =>
              have hdom' := hd₂.symm
              simp [ hu_v', hdom, hdom']
          | string _ =>
              have hdom' := hd₂.symm
              simp [ hu_v', hdom, hdom']
          | nullableString _ =>
              have hdom' := hd₂.symm
              simp [ hu_v', hdom, hdom']
          | float64 _ =>
              have hdom' := hd₂.symm
              simp [ hu_v', hdom, hdom']
          | nullableFloat64 _ =>
              have hdom' := hd₂.symm
              simp [ hu_v', hdom, hdom']
    refine ⟨hcounterEq, ?_⟩
    dsimp only [maskUserDataFrameImpl, RuleImpl]
    cases hu_v : (env.lookup .here).unit with
    | row =>
        have hu_v' : (env'.lookup .here).unit = .row := hu₁ ▸ hu_v
        simp [ResultControlRel,  hu_v']
    | user key mf =>
        have hu_v' : (env'.lookup .here).unit = .user key mf := hu₁ ▸ hu_v
        cases hdom : (env.lookup (.there .here)).domain with
        | bool s =>
            have hdom' : (env'.lookup (.there .here)).domain = ValueDomain.bool s := by
              rw [← hd₂]; exact hdom
            by_cases halign : (env.lookup .here).align = (env.lookup (.there .here)).align
            · have halign' : (env'.lookup .here).align = (env'.lookup (.there .here)).align := by
                rw [← ha₁, ← ha₂]; exact halign
              simp [ResultControlRel,  hu_v',  hdom', halign, halign',
                    ControlRel, PrivDataFrame.ControlRel, hd₁, hb₁, hc₁,  hmr₁]
            · have halign' : ¬ ((env'.lookup .here).align = (env'.lookup (.there .here)).align) := by
                rw [← ha₁, ← ha₂]; exact halign
              simp [ResultControlRel,  hu_v',  hdom', halign, halign']
          | int64 _ =>
              have hdom' : (env'.lookup (.there .here)).domain = (env.lookup (.there .here)).domain :=
                hd₂.symm
              simp [ResultControlRel,  hu_v', hdom, hdom']
          | nullableInt64 _ =>
              have hdom' : (env'.lookup (.there .here)).domain = (env.lookup (.there .here)).domain :=
                hd₂.symm
              simp [ResultControlRel,  hu_v', hdom, hdom']
          | uint64 _ =>
              have hdom' : (env'.lookup (.there .here)).domain = (env.lookup (.there .here)).domain :=
                hd₂.symm
              simp [ResultControlRel,  hu_v', hdom, hdom']
          | nullableUInt64 _ =>
              have hdom' : (env'.lookup (.there .here)).domain = (env.lookup (.there .here)).domain :=
                hd₂.symm
              simp [ResultControlRel,  hu_v', hdom, hdom']
          | nullableBool _ =>
              have hdom' : (env'.lookup (.there .here)).domain = (env.lookup (.there .here)).domain :=
                hd₂.symm
              simp [ResultControlRel,  hu_v', hdom, hdom']
          | string _ =>
              have hdom' : (env'.lookup (.there .here)).domain = (env.lookup (.there .here)).domain :=
                hd₂.symm
              simp [ResultControlRel,  hu_v', hdom, hdom']
          | nullableString _ =>
              have hdom' : (env'.lookup (.there .here)).domain = (env.lookup (.there .here)).domain :=
                hd₂.symm
              simp [ResultControlRel,  hu_v', hdom, hdom']
            | float64 _ =>
                have hdom' : (env'.lookup (.there .here)).domain = (env.lookup (.there .here)).domain :=
                  hd₂.symm
                simp [ResultControlRel,  hu_v', hdom, hdom']
            | nullableFloat64 _ =>
                have hdom' : (env'.lookup (.there .here)).domain = (env.lookup (.there .here)).domain :=
                  hd₂.symm
                simp [ResultControlRel,  hu_v', hdom, hdom'])
    (metadata_sound := by
    intro env w c c' envVal h_apply
    refine ⟨?_, ?_, ?_, ?_⟩
    · dsimp only [maskUserDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h_apply
      | user _ _ =>
          cases hdom : (env.lookup (.there .here)).domain with
          | bool _ =>
              simp [hu_v, hdom] at h_apply
              split at h_apply
              · simp at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                exact RawDataFrame.maskRowsBySeries_indexValid _ _
                  (envVal.metadata .here).shape
              · simp at h_apply
          | int64 _ => simp [hu_v, hdom] at h_apply
          | nullableInt64 _ => simp [hu_v, hdom] at h_apply
          | uint64 _ => simp [hu_v, hdom] at h_apply
          | nullableUInt64 _ => simp [hu_v, hdom] at h_apply
          | nullableBool _ => simp [hu_v, hdom] at h_apply
          | string _ => simp [hu_v, hdom] at h_apply
          | nullableString _ => simp [hu_v, hdom] at h_apply
          | float64 _ => simp [hu_v, hdom] at h_apply
          | nullableFloat64 _ => simp [hu_v, hdom] at h_apply
    · -- domain
      have hdomFn : ∀ {ty : CoreTy} (ref : Ref _ ty), MetadataComponent.DomainValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).domain
      dsimp only [maskUserDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h_apply
      | user _ _ =>
          cases hdom : (env.lookup (.there .here)).domain with
          | bool _ =>
              simp [hu_v, hdom] at h_apply
              split at h_apply
              · simp at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                show ProdDomain.checkDataFrame _ _
                have hdc : ProdDomain.checkDataFrame (env.lookup .here).domain
                    (env.lookup .here).value := hdomFn .here
                refine ⟨?_, ?_⟩
                · intro row hrow
                  exact hdc.1 _ ((maskRowsBySeries_sublist _ _).mem hrow)
                · intro i d hd row hrow
                  apply hdc.2 i d hd row
                  exact (maskRowsBySeries_sublist _ _).mem hrow
              · simp at h_apply
            | int64 _ => simp [hu_v, hdom] at h_apply
            | nullableInt64 _ => simp [hu_v, hdom] at h_apply
            | uint64 _ => simp [hu_v, hdom] at h_apply
            | nullableUInt64 _ => simp [hu_v, hdom] at h_apply
            | nullableBool _ => simp [hu_v, hdom] at h_apply
            | string _ => simp [hu_v, hdom] at h_apply
            | nullableString _ => simp [hu_v, hdom] at h_apply
            | float64 _ => simp [hu_v, hdom] at h_apply
            | nullableFloat64 _ => simp [hu_v, hdom] at h_apply
    · -- size
      have hSize : MetadataComponent.SizeValid .privDataFrame (env.lookup .here) := (envVal.metadata .here).size
      dsimp only [maskUserDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h_apply
      | user key mf =>
          cases hdom : (env.lookup (.there .here)).domain with
          | bool _ =>
              simp [hu_v, hdom] at h_apply
              split at h_apply
              · simp at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                -- Output unit = .user key mf (preserved). MetadataComponent.SizeValid is
                -- the conjunction of record cap and userBoundedBatch
                -- (only when mf = some k). Both transfer through
                -- sublist: maskRows produces a sublist of input rows,
                -- so per-user counts and total length both decrease.
                refine ⟨?_, ?_⟩
                · -- Record cap.
                  have hSizeCap := hSize.1
                  change recordsCappedBy (env.lookup .here).maxRecords
                           (env.lookup .here).value.rows at hSizeCap
                  cases hMR : (env.lookup .here).maxRecords with
                  | none => rw [hMR] at hSizeCap; simp [recordsCappedBy]
                  | some N =>
                      rw [hMR] at hSizeCap
                      simp only [recordsCappedBy] at hSizeCap ⊢
                      exact Nat.le_trans
                        (maskRowsBySeries_length_le _ _) hSizeCap
                · -- User-batch frequency cap: transfers via sublist.
                  cases mf with
                  | none => trivial
                  | some k =>
                      have hbd : userBoundedBatch key k (env.lookup .here).value.rows := by
                        have h2 := hSize.2
                        rw [hu_v] at h2
                        exact h2
                      exact userBoundedBatch_sublist key k
                        (maskRowsBySeries_sublist _ _) hbd
              · simp at h_apply
            | int64 _ => simp [hu_v, hdom] at h_apply
            | nullableInt64 _ => simp [hu_v, hdom] at h_apply
            | uint64 _ => simp [hu_v, hdom] at h_apply
            | nullableUInt64 _ => simp [hu_v, hdom] at h_apply
            | nullableBool _ => simp [hu_v, hdom] at h_apply
            | string _ => simp [hu_v, hdom] at h_apply
            | nullableString _ => simp [hu_v, hdom] at h_apply
            | float64 _ => simp [hu_v, hdom] at h_apply
            | nullableFloat64 _ => simp [hu_v, hdom] at h_apply
    · -- finite: masked rows are a sublist of the input rows.
      have hfinDF : ∀ row ∈ (env.lookup .here).value.rows, ∀ cell ∈ row,
          RawValue.FiniteCell cell := (envVal.metadata .here).finite
      dsimp only [maskUserDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h_apply
      | user _ _ =>
          cases hdom : (env.lookup (.there .here)).domain with
          | bool _ =>
              simp [hu_v, hdom] at h_apply
              split at h_apply
              · simp at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                intro row hrow cell hcell
                exact hfinDF _ ((maskRowsBySeries_sublist _ _).mem hrow) cell hcell
              · simp at h_apply
            | int64 _ => simp [hu_v, hdom] at h_apply
            | nullableInt64 _ => simp [hu_v, hdom] at h_apply
            | uint64 _ => simp [hu_v, hdom] at h_apply
            | nullableUInt64 _ => simp [hu_v, hdom] at h_apply
            | nullableBool _ => simp [hu_v, hdom] at h_apply
            | string _ => simp [hu_v, hdom] at h_apply
            | nullableString _ => simp [hu_v, hdom] at h_apply
            | float64 _ => simp [hu_v, hdom] at h_apply
            | nullableFloat64 _ => simp [hu_v, hdom] at h_apply)
    (sound := by
      intro env env' w w' c c' hinv h₁ h₂ hctrl_out
      have hctrl := hinv.control
      have hvalid := hinv.valid
      have hvalid' := hinv.valid'
      have coreInv := hinv.sourceAlign
      obtain ⟨ha₁, _, _, _, hu₁, _⟩ := hctrl.lookup .here
      obtain ⟨ha₂, hd₂, _, _⟩ := hctrl.lookup (.there .here)
      dsimp only [maskUserDataFrameImpl, RuleImpl] at h₁ h₂
      cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h₁
      | user key mf =>
          have hu_v' : (env'.lookup .here).unit = .user key mf := hu₁ ▸ hu_v
          cases hdom : (env.lookup (.there .here)).domain with
          | bool s =>
              have hdom' : (env'.lookup (.there .here)).domain
                  = ValueDomain.bool s := by
                rw [← hd₂]; exact hdom
              by_cases halign : (env.lookup .here).align
                  = (env.lookup (.there .here)).align
              · have halign' : (env'.lookup .here).align
                    = (env'.lookup (.there .here)).align := by
                  rw [← ha₁, ← ha₂]; exact halign
                simp [hu_v, hdom, halign] at h₁
                simp [hu_v', hdom', halign'] at h₂
                obtain ⟨hw, hc⟩ := h₁; obtain ⟨hw', hc'⟩ := h₂
                cases hw; cases hc; cases hw'; cases hc'
                have hdv_mask := (hvalid.metadata (.there .here)).domain
                have hdv_mask' := (hvalid'.metadata (.there .here)).domain
                simp only [MetadataComponent.DomainValid, PrivSeries.DomainValid]
                  at hdv_mask hdv_mask'
                rw [hdom] at hdv_mask
                rw [hdom'] at hdv_mask'
                rcases hmval : (env.lookup (.there .here)).value.values with
                  _ | _ | _ | _ | bs | _ | _ | _ | _ | _
                all_goals rcases hmval' :
                  (env'.lookup (.there .here)).value.values with
                    _ | _ | _ | _ | bs' | _ | _ | _ | _ | _
                all_goals first
                  | (rw [hmval] at hdv_mask; exact hdv_mask.elim)
                  | (rw [hmval'] at hdv_mask'; exact hdv_mask'.elim)
                  | skip
                -- One masked-rows bound serves both the BoundRel and the
                -- fresh side-car's hdist. (Prop-existential destructuring
                -- must live inside a Prop goal, hence the have-block.)
                have hout : (Metric.userBatchRows key).dist
                    ((env.lookup .here).value.maskRows bs).rows
                    ((env'.lookup .here).value.maskRows bs').rows
                    ≤ (env.lookup .here).bound := by
                  have hAlignImpl :
                      (RecordCap.privDataFrame).impl.align (env.lookup .here) =
                      (RecordCap.privSeries).impl.align
                        (env.lookup (.there .here)) :=
                    halign
                  obtain ⟨σ, kind, xs, ys, rowProj, seriesProj,
                          hrows, hrows', hsvals, hsvals', hbnd_m,
                          Valid, hvalidXs, hvalidYs, hcoh, _hmeta⟩ :=
                    coreInv.sharedSources.userSourceAlignedViewOfRef
                      (.privDataFrame) (.privSeries) .here (.there .here)
                      (by
                        simp [RecordCap.IsUserLevel, RecordCap.metricSpec,
                          RecordCap.impl, dataFrameRecordImpl,
                          dataFrameRecordSpec, hu_v,
                          RecordMetricSpec.userBatchRows])
                      hAlignImpl trivial
                  simp only [RecordCap.impl, dataFrameRecordImpl,
                    dataFrameRecordSpec, seriesRecordImpl, seriesRecordSpec]
                    at hrows hrows' hsvals hsvals'
                  let boolProj : σ → Bool :=
                    fun s => RawValue.toBool (seriesProj s)
                  have h_projB : xs.map boolProj = bs := by
                    have h : bs.map RawValue.bool = xs.map seriesProj := by
                      have := hsvals; simp [RawSeries.toRawValues, hmval] at this; simpa using this
                    calc xs.map boolProj
                        = (xs.map seriesProj).map RawValue.toBool := by
                            rw [List.map_map]; rfl
                      _ = (bs.map RawValue.bool).map RawValue.toBool := by
                            rw [← h]
                      _ = bs := by rw [List.map_map]; exact List.map_id bs
                  have h_projB' : ys.map boolProj = bs' := by
                    have h : bs'.map RawValue.bool = ys.map seriesProj := by
                      have := hsvals'; simp [RawSeries.toRawValues, hmval'] at this; simpa using this
                    calc ys.map boolProj
                        = (ys.map seriesProj).map RawValue.toBool := by
                            rw [List.map_map]; rfl
                      _ = (bs'.map RawValue.bool).map RawValue.toBool := by
                            rw [← h]
                      _ = bs' := by rw [List.map_map]; exact List.map_id bs'
                  have hrows_eq : ((env.lookup .here).value.maskRows bs).rows
                      = (({ rows := xs.map rowProj } :
                          RawDataFrame).maskRows bs).rows := by
                    simp only [RawDataFrame.maskRows_rows]
                    rw [hrows]
                  have hrows_eq' : ((env'.lookup .here).value.maskRows bs').rows
                      = (({ rows := ys.map rowProj } :
                          RawDataFrame).maskRows bs').rows := by
                    simp only [RawDataFrame.maskRows_rows]
                    rw [hrows']
                  rw [hrows_eq, hrows_eq', ← h_projB, ← h_projB']
                  rw [RawDataFrame.maskRows_source_rows,
                    RawDataFrame.maskRows_source_rows]
                  have hmapped := hcoh.metric_nonexp
                      (dstGrouping :=
                        { userId := RawRow.userKey key, maxFreq := mf })
                      (by simp [RecordCap.metricSpec, RecordCap.impl,
                        dataFrameRecordImpl, dataFrameRecordSpec, hu_v,
                        RecordMetricSpec.userBatchRows])
                      (xs := xs.filter boolProj) (ys := ys.filter boolProj)
                      (fun row hrow =>
                        hvalidXs row (List.mem_filter.mp hrow).1)
                      (fun row hrow =>
                        hvalidYs row (List.mem_filter.mp hrow).1)
                  have hmapped' : (Metric.userBatchRows key).dist
                      ((xs.filter boolProj).map rowProj)
                      ((ys.filter boolProj).map rowProj) ≤
                        kind.metric.dist (xs.filter boolProj)
                          (ys.filter boolProj) := by
                    simpa [RecordCap.metricSpec, RecordCap.impl,
                      dataFrameRecordImpl, dataFrameRecordSpec, hu_v,
                      RecordMetricSpec.userBatchRows] using hmapped
                  exact Nat.le_trans hmapped'
                    (Nat.le_trans (kind.filter_nonexp boolProj xs ys) hbnd_m)
                have houtSeries : (Metric.userBatchRows key).dist
                    ((env.lookup .here).value.maskRowsBySeries
                      (env.lookup (.there .here)).value).rows
                    ((env'.lookup .here).value.maskRowsBySeries
                      (env'.lookup (.there .here)).value).rows
                    ≤ (env.lookup .here).bound := by
                  rw [maskRowsBySeries_rows_eq_maskRows,
                    maskRowsBySeries_rows_eq_maskRows]
                  simpa [RawSeries.toBoolList, hmval, hmval'] using hout
                have hupdate : AlignmentEvidence env env' c (c + 1) .privDataFrame
                  { value := (env.lookup .here).value.maskRowsBySeries
                      (env.lookup (.there .here)).value,
                    domain := (env.lookup .here).domain,
                    unit := .user key mf,
                    maxRecords := (env.lookup .here).maxRecords,
                    align := c,
                    bound := (env.lookup .here).bound }
                  { value := (env'.lookup .here).value.maskRowsBySeries
                      (env'.lookup (.there .here)).value,
                    domain := (env'.lookup .here).domain,
                    unit := .user key mf,
                    maxRecords := (env'.lookup .here).maxRecords,
                    align := c,
                    bound := (env'.lookup .here).bound } := by
                  exact alignFresh coreInv .privDataFrame c rfl rfl (Nat.le_refl _)
                    (Nat.le_refl _)
                    (by
                      dsimp [RecordCap.metricSpec, RecordMetricSpec.Valid,
                        RecordCap.impl, dataFrameRecordImpl, dataFrameRecordSpec]
                      cases mf with
                      | none => trivial
                      | some k =>
                          have hsize : MetadataComponent.SizeValid .privDataFrame
                              (env.lookup .here) :=
                            (hvalid.metadata .here).size
                          have hbd : userBoundedBatch key k
                              (env.lookup .here).value.rows := by
                            simpa [PrivDataFrame.SizeValid, hu_v] using hsize.2
                          exact userBoundedBatch_sublist key k
                            (maskRowsBySeries_sublist _ _) hbd)
                    (by
                      dsimp [RecordCap.metricSpec, RecordMetricSpec.Valid,
                        RecordCap.impl, dataFrameRecordImpl, dataFrameRecordSpec]
                      cases mf with
                      | none => trivial
                      | some k =>
                          have hsize : MetadataComponent.SizeValid .privDataFrame
                              (env'.lookup .here) :=
                            (hvalid'.metadata .here).size
                          have hbd : userBoundedBatch key k
                              (env'.lookup .here).value.rows := by
                            simpa [PrivDataFrame.SizeValid, hu_v'] using hsize.2
                          exact userBoundedBatch_sublist key k
                            (maskRowsBySeries_sublist _ _) hbd)
                    (fun _hfin => by
                      dsimp [RecordCap.metricSpec, RecordCap.impl,
                        dataFrameRecordImpl, dataFrameRecordSpec, RecordCap.bound]
                      exact houtSeries)
                exact ⟨⟨PrivDataFrame.ControlRel.bound_eq hctrl_out, by
                    exact houtSeries⟩,
                  fun _hmono => hupdate⟩
              · simp [hu_v, hdom, halign] at h₁
            | int64 _ => simp [hu_v, hdom] at h₁
            | nullableInt64 _ => simp [hu_v, hdom] at h₁
            | uint64 _ => simp [hu_v, hdom] at h₁
            | nullableUInt64 _ => simp [hu_v, hdom] at h₁
            | nullableBool _ => simp [hu_v, hdom] at h₁
            | string _ => simp [hu_v, hdom] at h₁
            | nullableString _ => simp [hu_v, hdom] at h₁
            | float64 _ => simp [hu_v, hdom] at h₁
            | nullableFloat64 _ => simp [hu_v, hdom] at h₁)

noncomputable def dropnaUserDataFrameRuleSound :
    RuleSoundness dropnaUserDataFrameImpl :=
  .ofBoundLocalAlign
    (counter_sound := by
      intro env c
      dsimp only [dropnaUserDataFrameImpl, RuleImpl]
      cases hu_v : (env.lookup .here).unit with
      | row => simp
      | user _ _ => simp )
    (control_sound := by
      intro env env' c ctx
      obtain ⟨_ha, hd, hb, hc, hu, hmr⟩ := ctx.control.lookup .here
      have hcounterEq : (dropnaUserDataFrameImpl env c).2 =
          (dropnaUserDataFrameImpl env' c).2 := by
        dsimp only [dropnaUserDataFrameImpl, RuleImpl]
        cases hu_v : (env.lookup .here).unit with
        | row =>
            have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
            simp [ hu_v']
        | user key mf =>
            have hu_v' : (env'.lookup .here).unit = .user key mf := hu ▸ hu_v
            simp [ hu_v']
      refine ⟨hcounterEq, ?_⟩
      dsimp only [dropnaUserDataFrameImpl, RuleImpl]
      cases hu_v : (env.lookup .here).unit with
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
          simp [ResultControlRel,  hu_v']
      | user key mf =>
          have hu_v' : (env'.lookup .here).unit = .user key mf := hu ▸ hu_v
          simp [ResultControlRel, ControlRel, PrivDataFrame.ControlRel,
            RawDataFrame.dropna_columns,  hu_v', hd, hb, hc,  hmr])
    (metadata_sound := by
      intro env w c c' envVal h_apply
      refine ⟨?_, ?_, ?_, ?_⟩
      · dsimp only [dropnaUserDataFrameImpl, RuleImpl] at h_apply
        cases hu_v : (env.lookup .here).unit with
        | row => simp [hu_v] at h_apply
        | user _ _ =>
            simp [hu_v] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            exact RawDataFrame.dropna_indexValid _
              (envVal.metadata .here).shape
      · have hdom : ProdDomain.checkDataFrame (env.lookup .here).domain
            (env.lookup .here).value := (envVal.metadata .here).domain
        dsimp only [dropnaUserDataFrameImpl, RuleImpl] at h_apply
        cases hu_v : (env.lookup .here).unit with
        | row => simp [hu_v] at h_apply
        | user _ _ =>
            simp [hu_v] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            exact ProdDomain.checkDataFrame_dropnaDomain
              (env.lookup .here).domain (env.lookup .here).value hdom
      · have hsize : MetadataComponent.SizeValid .privDataFrame
            (env.lookup .here) := (envVal.metadata .here).size
        dsimp only [dropnaUserDataFrameImpl, RuleImpl] at h_apply
        cases hu_v : (env.lookup .here).unit with
        | row => simp [hu_v] at h_apply
        | user key mf =>
            simp [hu_v] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            refine ⟨?_, ?_⟩
            · have hcap := hsize.1
              change recordsCappedBy (env.lookup .here).maxRecords
                (env.lookup .here).value.rows at hcap
              cases hMR : (env.lookup .here).maxRecords with
              | none => simp [recordsCappedBy]
              | some N =>
                  rw [hMR] at hcap
                  simp only [recordsCappedBy] at hcap ⊢
                  exact Nat.le_trans (List.length_filter_le _ _) hcap
            · cases mf with
              | none => trivial
              | some k =>
                  have hbd : userBoundedBatch key k
                      (env.lookup .here).value.rows := by
                    have h2 := hsize.2
                    rw [hu_v] at h2
                    exact h2
                  exact userBoundedBatch_sublist key k List.filter_sublist hbd
      · have hfin : ∀ row ∈ (env.lookup .here).value.rows, ∀ cell ∈ row,
            RawValue.FiniteCell cell := (envVal.metadata .here).finite
        dsimp only [dropnaUserDataFrameImpl, RuleImpl] at h_apply
        cases hu_v : (env.lookup .here).unit with
        | row => simp [hu_v] at h_apply
        | user _ _ =>
            simp [hu_v] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            intro row hrow cell hcell
            simp only [RawDataFrame.dropna_rows, List.mem_filter] at hrow
            exact hfin row hrow.1 cell hcell)
    (sound := by
      intro env env' w w' c c' hinv h₁ h₂ hctrl_out
      obtain ⟨_ha, _hd, _hb, _hc, hu, _hmr⟩ := hinv.control.lookup .here
      dsimp only [dropnaUserDataFrameImpl, RuleImpl] at h₁ h₂
      cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h₁
      | user key mf =>
          have hu_v' : (env'.lookup .here).unit = .user key mf := hu ▸ hu_v
          simp [hu_v] at h₁
          simp [hu_v'] at h₂
          obtain ⟨hw, hc⟩ := h₁
          obtain ⟨hw', hc'⟩ := h₂
          subst w; subst w'; subst c'
          obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
          rw [hu_v] at hdist
          have hout : (Metric.userBatchRows key).dist
              (env.lookup .here).value.dropna.rows
              (env'.lookup .here).value.dropna.rows
              ≤ (env.lookup .here).bound := by
            simp only [RawDataFrame.dropna_rows]
            exact Nat.le_trans
              (userBatchRows_filter_le key
                (fun row => !RawDataFrame.rowHasMissing row)
                (env.lookup .here).value.rows
                (env'.lookup .here).value.rows)
              hdist
          exact ⟨⟨PrivDataFrame.ControlRel.bound_eq hctrl_out, hout⟩,
            fun _hmono => alignFresh hinv.sourceAlign .privDataFrame c rfl rfl (Nat.le_refl _)
              (Nat.le_refl _)
              (by
                dsimp [RecordCap.metricSpec, RecordMetricSpec.Valid,
                  RecordCap.impl, dataFrameRecordImpl, dataFrameRecordSpec]
                cases mf with
                | none => trivial
                | some k =>
                    have hsize : MetadataComponent.SizeValid .privDataFrame
                        (env.lookup .here) :=
                      (hinv.valid.metadata .here).size
                    have hbd : userBoundedBatch key k
                        (env.lookup .here).value.rows := by
                      simpa [PrivDataFrame.SizeValid, hu_v] using hsize.2
                    simpa [RawDataFrame.dropna_rows] using
                      userBoundedBatch_sublist key k List.filter_sublist hbd)
              (by
                dsimp [RecordCap.metricSpec, RecordMetricSpec.Valid,
                  RecordCap.impl, dataFrameRecordImpl, dataFrameRecordSpec]
                cases mf with
                | none => trivial
                | some k =>
                    have hsize : MetadataComponent.SizeValid .privDataFrame
                        (env'.lookup .here) :=
                      (hinv.valid'.metadata .here).size
                    have hbd : userBoundedBatch key k
                        (env'.lookup .here).value.rows := by
                      simpa [PrivDataFrame.SizeValid, hu_v'] using hsize.2
                    simpa [RawDataFrame.dropna_rows] using
                      userBoundedBatch_sublist key k List.filter_sublist hbd)
              (fun _hfin => by
                dsimp [RecordCap.metricSpec, RecordCap.impl,
                  dataFrameRecordImpl, dataFrameRecordSpec, RecordCap.bound]
                simpa [RawDataFrame.dropna_rows] using hout)⟩)

private theorem ProdDomain.checkDataFrame_userColTranslator_keyValueValid
    {pd : ProdDomain} {df : RawDataFrame} {i : ℕ} {d : ValueDomain}
    (hdf : ProdDomain.checkDataFrame pd df) (hdi : pd[i]? = some d) :
    ∀ row ∈ df.rows, RawRow.KeyValueValid i (userColTranslator i d) row := by
  intro row hrow
  have hcheck := hdf.2 i d hdi row hrow
  unfold RawRow.KeyValueValid RawRow.userKey
  cases d <;>
    cases hcell : row[i]? with
    | none => simp [hcell] at hcheck
    | some cell =>
        cases cell <;>
          simp_all [userColTranslator, RawRow.colInt64,
            RawRow.colNullableInt64, RawRow.colUInt64,
            RawRow.colNullableUInt64, RawRow.colBool,
            RawRow.colNullableBool, RawRow.colString,
            RawRow.colNullableString, RawRow.colFloat64,
            RawRow.colNullableFloat64, RawSeriesValues.nullableCell]

theorem userCol_lcs_dist_le_mul_bound (proj : RawRow → RawValue)
    {key m B : ℕ} {rows rows' : List RawRow}
    (hbd : userBoundedBatch key m rows)
    (hbd' : userBoundedBatch key m rows')
    (hdist : (Metric.userBatchRows key).dist rows rows' ≤ B) :
    (Metric.lcs (α := RawValue)).dist (rows.map proj) (rows'.map proj) ≤
      m * B := by
  calc
    (Metric.lcs (α := RawValue)).dist (rows.map proj) (rows'.map proj)
        ≤ (Metric.lcs (α := RawRow)).dist rows rows' :=
          lcsDist_map_le proj rows rows'
    _ ≤ m * (Metric.userBatchRows key).dist rows rows' :=
          userBatchRows_lcs_bridge hbd hbd'
    _ ≤ m * B := Nat.mul_le_mul_left m hdist

noncomputable def userColNonKeySeriesViewMode
    (df : PrivDataFrame) (key : ℕ) (mf : Option ℕ) (i : ℕ)
    {translator : (RecordCap.privDataFrame).impl.Row →
      (RecordCap.privSeries).impl.Row}
    (hu : df.unit = .user key mf) (w : PrivSeries)
    (hwUnit : w.unit = userColSeriesUnit key mf i)
    (hwBound : w.bound = userColSeriesBound key mf df.bound i)
    (hi : i ≠ key) :
    ViewMetricMode RecordCap.privDataFrame df RecordCap.privSeries translator w := by
  cases mf with
    | none =>
        apply ViewMetricMode.noSourceBoundLcs
        · apply RecordCap.HasSourceBound.not_of_series_bound_none
          rw [hwBound]
          simp [userColSeriesBound, hi]
        · have hwu : w.unit = .row := by
            rw [hwUnit]
            simp [userColSeriesUnit, hi]
          exact RecordCap.recordMetricMode_privSeries_row w hwu
    | some m =>
        apply ViewMetricMode.scaledLcsMap m
        · have hk :
              (RecordCap.privDataFrame).recordMetricMode df = .user :=
            RecordCap.recordMetricMode_privDataFrame_user df key (some m) hu
          intro h
          rw [hk] at h
          cases h
        · have hwu : w.unit = .row := by
            rw [hwUnit]
            simp [userColSeriesUnit, hi]
          exact RecordCap.recordMetricMode_privSeries_row w hwu
        · intro _hfin
          trivial
        · have hb : w.bound = some (m * df.bound) := by
            rw [hwBound]
            simp [userColSeriesBound, hi]
          simp [hb]
        · intro σ kind hmeta
          exact hmeta.source_scale_of_user_destination
            (dstGrouping :=
              { userId := RawRow.userKey key, maxFreq := some m })
            (by simp [RecordCap.metricSpec, RecordCap.impl,
              dataFrameRecordImpl, dataFrameRecordSpec, hu,
              RecordMetricSpec.userBatchRows])
            (by simp [RecordCap.metricSpec, RecordCap.impl,
              dataFrameRecordImpl, dataFrameRecordSpec, hu,
              RecordMetricSpec.userBatchRows])

/-- Register a user-key projection as a finite `userBatchValues` member of
    the input DataFrame's existing source cluster. The typed accessor is
    justified only on the two DomainValid endpoint row lists. -/
private noncomputable def userKeyColAlignUpdate
    {env env' : Env [.privDataFrame, .pub ℕ]} {c c' : ℕ}
    {w w' : PrivSeries}
    (coreInv : SourceAlignInv env env' c) (hmono : c ≤ c')
    (key : ℕ) (mf : Option ℕ) (d : ValueDomain)
    (hunit : (env.lookup .here).unit = .user key mf)
    (hkey : (env.lookup (.there .here) : ℕ) = key)
    (hindex : (env.lookup .here).domain[env.lookup (.there .here)]? = some d)
    (hindex' : (env'.lookup .here).domain[env.lookup (.there .here)]? = some d)
    (hdom : ProdDomain.checkDataFrame (env.lookup .here).domain
      (env.lookup .here).value)
    (hdom' : ProdDomain.checkDataFrame (env'.lookup .here).domain
      (env'.lookup .here).value)
    (h_align : w.align = (env.lookup .here).align)
    (h_align' : w'.align = (env'.lookup .here).align)
    (h_records : w.value.toRawValues =
      (env.lookup .here).value.rows.map
        (userColTranslator (env.lookup (.there .here)) d))
    (h_records' : w'.value.toRawValues =
      (env'.lookup .here).value.rows.map
        (userColTranslator (env.lookup (.there .here)) d))
    (hunitOut : w.unit = .user mf)
    (hboundOut : w.bound = some (env.lookup .here).bound) :
    AlignmentEvidence env env' c c' .privSeries w w' := by
  let tr := userColTranslator (env.lookup (.there .here)) d
  let records : OutputRecordsViewProvenance env env' w w' :=
    { leafTy := .privDataFrame
      rrefIn := RecordRef.ofRef .here
      capIn := RecordCap.privDataFrame
      inLeaf := env.lookup .here
      inLeaf' := env'.lookup .here
      h_lookup := rfl
      h_lookup' := rfl
      capOut := RecordCap.privSeries
      translator := tr
      h_align := by simpa using h_align
      h_align' := by simpa using h_align'
      h_records := h_records
      h_records' := h_records' }
  apply alignUserBatchValuesViewSidecar coreInv hmono records
  refine
    { inputMode := RecordCap.recordMetricMode_privDataFrame_user
        (env.lookup .here) key mf hunit
      outputMode := RecordCap.recordMetricMode_privSeries_user w mf hunitOut
      finiteInput := ?_
      boundMono := ?_
      ValidRow := RawRow.KeyValueValid key tr
      validLeft := ?_
      validRight := ?_
      mapNonexp := ?_
      userMapOn := ?_
      userMetadata := ?_ }
  · intro _
    trivial
  · change (env.lookup .here).bound ≤ w.bound.getD 0
    simp [hboundOut]
  · simpa [tr, hkey] using
      (ProdDomain.checkDataFrame_userColTranslator_keyValueValid hdom hindex)
  · simpa [tr, hkey] using
      (ProdDomain.checkDataFrame_userColTranslator_keyValueValid hdom' hindex')
  · intro xs ys hvalidXs hvalidYs
    rw [RecordCap.recordMetric_privSeries_user w mf hunitOut,
      RecordCap.recordMetric_privDataFrame_user (env.lookup .here) key mf hunit]
    exact Metric.userBatchValues_map_le_userBatchRows_of_keyValueValid
      key tr xs ys hvalidXs hvalidYs
  · dsimp [records]
    simp only [RecordMetricSpec.UserMapCoherentOn,
      RecordCap.metricSpec,
         hunit,
      hunitOut, RecordMetricSpec.userBatchRows,
      RecordMetricSpec.userBatchValues]
    refine ⟨{ userId := RawRow.userKey key, maxFreq := mf }, rfl, ?_, ?_⟩
    · intro row hvalid
      exact hvalid.symm
    · intro xs ys hvalidXs hvalidYs
      exact Metric.userBatchValues_map_le_userBatchRows_of_keyValueValid
        key tr xs ys hvalidXs hvalidYs
  · dsimp [records]
    simp [RecordMetricSpec.UserMetadataCoherent,
      RecordCap.metricSpec,
         hunit,
      hunitOut, RecordMetricSpec.userBatchRows,
      RecordMetricSpec.userBatchValues]

noncomputable def columnByIndexUserDataFrameRuleSound : RuleSoundness columnByIndexUserDataFrameImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [columnByIndexUserDataFrameImpl, RuleImpl]
    cases (env.lookup .here).unit <;> rfl)
  control_sound := by
    intro env env' c ctx
    have hcounter : ∀ env c, (columnByIndexUserDataFrameImpl env c).2 = c := by
      intro env c
      dsimp only [columnByIndexUserDataFrameImpl, RuleImpl]
      cases (env.lookup .here).unit <;> rfl
    refine ⟨by rw [hcounter env c, hcounter env' c], ?_⟩
    have hctrl := ctx.control
    have hpdf := hctrl.lookup .here
    have hd := PrivDataFrame.ControlRel.domain_eq hpdf
    have hpub_i : (env.lookup (.there .here) : ℕ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [columnByIndexUserDataFrameImpl, RuleImpl]
    cases hu_v : (env.lookup .here).unit with
    | user k mf =>
        have hu_v' := PrivDataFrame.ControlRel.user_of_left hpdf hu_v
        simp only [ResultControlRel, hd, hpub_i,  hu_v']
        set_option linter.unusedSimpArgs false in
        cases h_dom : (env'.lookup .here).domain[env'.lookup (.there .here)]? with
        | none => simp_all [ControlRel, PrivSeries.ControlRel]
        | some d =>
              cases d with
              | int64 s => simp_all [ControlRel, PrivSeries.ControlRel]
              | nullableInt64 s => simp_all [ControlRel, PrivSeries.ControlRel]
              | uint64 s => simp_all [ControlRel, PrivSeries.ControlRel]
              | nullableUInt64 s => simp_all [ControlRel, PrivSeries.ControlRel]
              | bool s => simp_all [ControlRel, PrivSeries.ControlRel]
              | nullableBool s => simp_all [ControlRel, PrivSeries.ControlRel]
              | string s => simp_all [ControlRel, PrivSeries.ControlRel]
              | nullableString s => simp_all [ControlRel, PrivSeries.ControlRel]
              | float64 s => simp_all [ControlRel, PrivSeries.ControlRel]
              | nullableFloat64 s => simp_all [ControlRel, PrivSeries.ControlRel]
    | row =>
        have hu_v' := PrivDataFrame.ControlRel.row_of_left hpdf hu_v
        simp [ResultControlRel,  hu_v']
  metadata_sound := by
    intro env w c c' envVal h_apply
    refine ⟨?_, ?_, ?_, ?_⟩
    · have hidx : RawDataFrame.IndexValid (env.lookup .here).value :=
          (envVal.metadata .here).shape
      dsimp only [columnByIndexUserDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h_apply
      | user _ _ =>
          cases h_dom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
          | none => simp [hu_v, h_dom] at h_apply
          | some d =>
              cases d with
              | int64 _ =>
                  simp [hu_v, h_dom] at h_apply
                  obtain ⟨hw, _⟩ := h_apply; subst hw
                  exact colInt64Series_valid _ _ hidx
              | nullableInt64 _ => simp [hu_v, h_dom] at h_apply
              | uint64 _ =>
                  simp [hu_v, h_dom] at h_apply
                  obtain ⟨hw, _⟩ := h_apply; subst hw
                  exact colUInt64Series_valid _ _ hidx
              | nullableUInt64 _ => simp [hu_v, h_dom] at h_apply
              | bool _ =>
                  simp [hu_v, h_dom] at h_apply
                  obtain ⟨hw, _⟩ := h_apply; subst hw
                  exact colBoolSeries_valid _ _ hidx
              | nullableBool _ => simp [hu_v, h_dom] at h_apply
              | string _ =>
                  simp [hu_v, h_dom] at h_apply
                  obtain ⟨hw, _⟩ := h_apply; subst hw
                  exact colStringSeries_valid _ _ hidx
              | nullableString _ => simp [hu_v, h_dom] at h_apply
              | float64 _ =>
                  simp [hu_v, h_dom] at h_apply
                  obtain ⟨hw, _⟩ := h_apply; subst hw
                  exact colFloat64Series_valid _ _ hidx
              | nullableFloat64 _ => simp [hu_v, h_dom] at h_apply
    -- domain
    · have hdomFn : ∀ {ty : CoreTy} (ref : Ref _ ty), MetadataComponent.DomainValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).domain
      dsimp only [columnByIndexUserDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h_apply
      | user _ _ =>
          cases h_dom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
          | none => simp [hu_v, h_dom] at h_apply
          | some d =>
              have hdvc_full : ProdDomain.checkDataFrame
                  (env.lookup .here).domain (env.lookup .here).value := hdomFn .here
              have hdvc := hdvc_full.2
              cases d with
              | int64 s =>
                  simp [hu_v, h_dom] at h_apply
                  obtain ⟨hw, _⟩ := h_apply; subst hw
                  show ValueDomain.checkColumn _ _
                  unfold ValueDomain.checkColumn
                  intro y hy
                  simp only [RawDataFrame.colInt64,
                    List.mem_map] at hy
                  obtain ⟨row, hrow_mem, hyeq⟩ := hy
                  have hcheck := hdvc (env.lookup (.there .here)) _ h_dom row hrow_mem
                  rw [← hyeq]
                  unfold RawRow.colInt64
                  cases h_row_i : row[(env.lookup (.there .here) : ℕ)]? with
                  | none => rw [h_row_i] at hcheck; exact hcheck.elim
                  | some rv =>
                      cases rv with
                      | int64 n => rw [h_row_i] at hcheck; exact hcheck
                      | uint64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | bool _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | string _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | float64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | missing => rw [h_row_i] at hcheck; exact hcheck.elim
              | nullableInt64 _ => simp [hu_v, h_dom] at h_apply
              | uint64 s =>
                  simp [hu_v, h_dom] at h_apply
                  obtain ⟨hw, _⟩ := h_apply; subst hw
                  show ValueDomain.checkColumn _ _
                  unfold ValueDomain.checkColumn
                  intro y hy
                  simp only [ RawDataFrame.colUInt64,
                    List.mem_map] at hy
                  obtain ⟨row, hrow_mem, hyeq⟩ := hy
                  have hcheck := hdvc (env.lookup (.there .here)) _ h_dom row hrow_mem
                  rw [← hyeq]
                  unfold RawRow.colUInt64
                  cases h_row_i : row[(env.lookup (.there .here) : ℕ)]? with
                  | none => rw [h_row_i] at hcheck; exact hcheck.elim
                  | some rv =>
                      cases rv with
                      | int64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | uint64 n => rw [h_row_i] at hcheck; exact hcheck
                      | bool _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | string _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | float64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | missing => rw [h_row_i] at hcheck; exact hcheck.elim
              | nullableUInt64 _ => simp [hu_v, h_dom] at h_apply
              | bool s =>
                  simp [hu_v, h_dom] at h_apply
                  obtain ⟨hw, _⟩ := h_apply; subst hw
                  show ValueDomain.checkColumn _ _
                  unfold ValueDomain.checkColumn
                  intro y hy
                  simp only [  RawDataFrame.colBool,
                    List.mem_map] at hy
                  obtain ⟨row, hrow_mem, hyeq⟩ := hy
                  have hcheck := hdvc (env.lookup (.there .here)) _ h_dom row hrow_mem
                  rw [← hyeq]
                  unfold RawRow.colBool
                  cases h_row_i : row[(env.lookup (.there .here) : ℕ)]? with
                  | none => rw [h_row_i] at hcheck; exact hcheck.elim
                  | some rv =>
                      cases rv with
                      | int64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | uint64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | bool b => rw [h_row_i] at hcheck; exact hcheck
                      | string _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | float64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | missing => rw [h_row_i] at hcheck; exact hcheck.elim
              | nullableBool _ => simp [hu_v, h_dom] at h_apply
              | string s =>
                  simp [hu_v, h_dom] at h_apply
                  obtain ⟨hw, _⟩ := h_apply; subst hw
                  show ValueDomain.checkColumn _ _
                  unfold ValueDomain.checkColumn
                  intro y hy
                  simp only [RawDataFrame.colString, List.mem_map] at hy
                  obtain ⟨row, hrow_mem, hyeq⟩ := hy
                  have hcheck := hdvc (env.lookup (.there .here)) _ h_dom row hrow_mem
                  rw [← hyeq]
                  unfold RawRow.colString
                  cases h_row_i : row[(env.lookup (.there .here) : ℕ)]? with
                  | none => rw [h_row_i] at hcheck; exact hcheck.elim
                  | some rv =>
                      cases rv with
                      | int64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | uint64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | bool _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | string b => rw [h_row_i] at hcheck; exact hcheck
                      | float64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | missing => rw [h_row_i] at hcheck; exact hcheck.elim
              | nullableString _ => simp [hu_v, h_dom] at h_apply
              | float64 s =>
                  simp [hu_v, h_dom] at h_apply
                  obtain ⟨hw, _⟩ := h_apply; subst hw
                  show ValueDomain.checkColumn _ _
                  unfold ValueDomain.checkColumn
                  intro y hy
                  simp only [RawDataFrame.colFloat64, List.mem_map] at hy
                  obtain ⟨row, hrow_mem, hyeq⟩ := hy
                  have hcheck := hdvc (env.lookup (.there .here)) _ h_dom row hrow_mem
                  rw [← hyeq]
                  unfold RawRow.colFloat64
                  cases h_row_i : row[(env.lookup (.there .here) : ℕ)]? with
                  | none => rw [h_row_i] at hcheck; exact hcheck.elim
                  | some rv =>
                      cases rv with
                      | int64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | uint64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | bool _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | string _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | float64 b => rw [h_row_i] at hcheck; exact hcheck
                      | missing => rw [h_row_i] at hcheck; exact hcheck.elim
              | nullableFloat64 _ => simp [hu_v, h_dom] at h_apply
    -- size
    · have hszFull : MetadataComponent.SizeValid .privDataFrame (env.lookup .here) := (envVal.metadata .here).size
      have hsz := hszFull.1
      change recordsCappedBy (env.lookup .here).maxRecords _ at hsz
      dsimp only [columnByIndexUserDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h_apply
      | user _ _ =>
          cases hd : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
          | none => simp [hu_v, hd] at h_apply
            | some d =>
                cases d with
                | int64 _ =>
                    simp only [hu_v, hd, Prod.mk.injEq, Result.ok.injEq] at h_apply
                    obtain ⟨hw, _⟩ := h_apply; subst hw
                    show recordsCappedBy _ _
                    cases hM : (env.lookup .here).maxRecords with
                    | none => simp [recordsCappedBy]
                    | some N =>
                        rw [hM] at hsz
                        simpa [recordsCappedBy, RawSeries.toRawValues_eq,
                          RawSeriesValues.toRawValues, RawDataFrame.colInt64Series,
                          RawDataFrame.colInt64, List.length_map] using hsz
                | nullableInt64 _ => simp [hu_v, hd] at h_apply
                | uint64 _ =>
                    simp only [hu_v, hd, Prod.mk.injEq, Result.ok.injEq] at h_apply
                    obtain ⟨hw, _⟩ := h_apply; subst hw
                    show recordsCappedBy _ _
                    cases hM : (env.lookup .here).maxRecords with
                    | none => simp [recordsCappedBy]
                    | some N =>
                        rw [hM] at hsz
                        simpa [recordsCappedBy, RawSeries.toRawValues_eq,
                          RawSeriesValues.toRawValues, RawDataFrame.colUInt64Series,
                          RawDataFrame.colUInt64, List.length_map] using hsz
                | nullableUInt64 _ => simp [hu_v, hd] at h_apply
                | bool _ =>
                    simp only [hu_v, hd, Prod.mk.injEq, Result.ok.injEq] at h_apply
                    obtain ⟨hw, _⟩ := h_apply; subst hw
                    show recordsCappedBy _ _
                    cases hM : (env.lookup .here).maxRecords with
                    | none => simp [recordsCappedBy]
                    | some N =>
                        rw [hM] at hsz
                        simpa [recordsCappedBy, RawSeries.toRawValues_eq,
                          RawSeriesValues.toRawValues, RawDataFrame.colBoolSeries,
                          RawDataFrame.colBool, List.length_map] using hsz
                | nullableBool _ => simp [hu_v, hd] at h_apply
                | string _ =>
                    simp only [hu_v, hd, Prod.mk.injEq, Result.ok.injEq] at h_apply
                    obtain ⟨hw, _⟩ := h_apply; subst hw
                    show recordsCappedBy _ _
                    cases hM : (env.lookup .here).maxRecords with
                    | none => simp [recordsCappedBy]
                    | some N =>
                        rw [hM] at hsz
                        simpa [recordsCappedBy, RawSeries.toRawValues_eq,
                          RawSeriesValues.toRawValues, RawDataFrame.colStringSeries,
                          RawDataFrame.colString, List.length_map] using hsz
                | nullableString _ => simp [hu_v, hd] at h_apply
                | float64 _ =>
                    simp only [hu_v, hd, Prod.mk.injEq, Result.ok.injEq] at h_apply
                    obtain ⟨hw, _⟩ := h_apply; subst hw
                    show recordsCappedBy _ _
                    cases hM : (env.lookup .here).maxRecords with
                    | none => simp [recordsCappedBy]
                    | some N =>
                        rw [hM] at hsz
                        simpa [recordsCappedBy, RawSeries.toRawValues_eq,
                          RawSeriesValues.toRawValues, RawDataFrame.colFloat64Series,
                          RawDataFrame.colFloat64, List.length_map] using hsz
                | nullableFloat64 _ => simp [hu_v, hd] at h_apply
    · -- finite
      have hdomFn : ∀ {ty : CoreTy} (ref : Ref _ ty), MetadataComponent.DomainValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).domain
      have hfinDF : ∀ row ∈ (env.lookup .here).value.rows, ∀ cell ∈ row,
          RawValue.FiniteCell cell := (envVal.metadata .here).finite
      dsimp only [columnByIndexUserDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | row => simp [hu_v] at h_apply
      | user _ _ =>
      cases h_dom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
      | none => simp [hu_v, h_dom] at h_apply
      | some d =>
          have hdvc_full : ProdDomain.checkDataFrame
              (env.lookup .here).domain (env.lookup .here).value := hdomFn .here
          have hdvc := hdvc_full.2
          cases d with
            | int64 s =>
                simp [hu_v, h_dom] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                trivial
            | nullableInt64 _ => simp [hu_v, h_dom] at h_apply
            | uint64 s =>
                simp [hu_v, h_dom] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                trivial
            | nullableUInt64 _ => simp [hu_v, h_dom] at h_apply
            | bool s =>
                simp [hu_v, h_dom] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                trivial
            | nullableBool _ => simp [hu_v, h_dom] at h_apply
            | string s =>
                simp [hu_v, h_dom] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                trivial
            | nullableString _ => simp [hu_v, h_dom] at h_apply
            | float64 s =>
              simp [hu_v, h_dom] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              show RawSeriesValues.AllFinite _
              intro y hy
              simp only [RawDataFrame.colFloat64, List.mem_map] at hy
              obtain ⟨row, hrow_mem, hyeq⟩ := hy
              have hcheck := hdvc (env.lookup (.there .here)) _ h_dom row hrow_mem
              rw [← hyeq]
              unfold RawRow.colFloat64
              cases h_row_i : row[(env.lookup (.there .here) : ℕ)]? with
              | none => rw [h_row_i] at hcheck; exact hcheck.elim
              | some rv =>
                  cases rv with
                    | int64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | uint64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | bool _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | string _ => rw [h_row_i] at hcheck; exact hcheck.elim
                      | float64 b =>
                        have hcell : RawValue.FiniteCell (.float64 b) :=
                          hfinDF row hrow_mem _ (List.mem_of_getElem? h_row_i)
                        exact hcell
                      | missing => rw [h_row_i] at hcheck; exact hcheck.elim
            | nullableFloat64 _ => simp [hu_v, h_dom] at h_apply
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have hvalid := hinv.valid
    have hvalid' := hinv.valid'
    obtain ⟨_ha, hd, _, _hc, hu, _⟩ := hctrl.lookup .here
    have hpub_i : (env.lookup (.there .here) : ℕ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [columnByIndexUserDataFrameImpl, RuleImpl] at happly₁ happly₂
    cases hu_v : (env.lookup .here).unit with
    | row => simp [hu_v] at happly₁
    | user k mf =>
        have hu_v' : (env'.lookup .here).unit = .user k mf := hu ▸ hu_v
        have hdistUser : (Metric.userBatchRows k).dist
            (env.lookup .here).value.rows
            (env'.lookup .here).value.rows ≤
            (env.lookup .here).bound := by
          obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
          rw [hu_v] at hdist
          exact hdist
        have hcolLcs :
            ∀ {m : ℕ}, mf = some m → ∀ (proj : RawRow → RawValue),
              (Metric.lcs (α := RawValue)).dist
                ((env.lookup .here).value.rows.map proj)
                ((env'.lookup .here).value.rows.map proj) ≤
                  m * (env.lookup .here).bound := by
          intro m hmf proj
          have hSize :=
            (hvalid.metadata (ty := .privDataFrame) .here).size
          have hSize' :=
            (hvalid'.metadata (ty := .privDataFrame) .here).size
          simp only [MetadataComponent.SizeValid, PrivDataFrame.SizeValid,
            hu_v, hu_v'] at hSize hSize'
          obtain ⟨_, hbd0⟩ := hSize
          obtain ⟨_, hbd0'⟩ := hSize'
          have hbd : userBoundedBatch k m (env.lookup .here).value.rows := by
            simpa [hmf] using hbd0
          have hbd' : userBoundedBatch k m (env'.lookup .here).value.rows := by
            simpa [hmf] using hbd0'
          exact userCol_lcs_dist_le_mul_bound proj hbd hbd' hdistUser
        cases h_dom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
        | none => simp [hu_v, h_dom] at happly₁
        | some d =>
            have hd'_eq : (env'.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? = some d := by
              rw [← hd]; exact h_dom
            have hd'_eq' : (env'.lookup .here).domain[(env'.lookup (.there .here) : ℕ)]? = some d := by
              rw [← hpub_i]; exact hd'_eq
            let tr := userColTranslator (env.lookup (.there .here)) d
            have hdomDF : ProdDomain.checkDataFrame
                (env.lookup .here).domain (env.lookup .here).value :=
              (hvalid.metadata (ty := .privDataFrame) .here).domain
            have hdomDF' : ProdDomain.checkDataFrame
                (env'.lookup .here).domain (env'.lookup .here).value :=
              (hvalid'.metadata (ty := .privDataFrame) .here).domain
            have hvalidTr : ∀ row ∈ (env.lookup .here).value.rows,
                RawRow.KeyValueValid (env.lookup (.there .here)) tr row := by
              exact ProdDomain.checkDataFrame_userColTranslator_keyValueValid
                hdomDF h_dom
            have hvalidTr' : ∀ row ∈ (env'.lookup .here).value.rows,
                RawRow.KeyValueValid (env.lookup (.there .here)) tr row := by
              exact ProdDomain.checkDataFrame_userColTranslator_keyValueValid
                hdomDF' hd'_eq
            have hOutput :
                match userColSeriesUnit k mf (env.lookup (.there .here)),
                  userColSeriesBound k mf (env.lookup .here).bound
                    (env.lookup (.there .here)) with
                | .row, some n =>
                    (Metric.lcs (α := RawValue)).dist
                      ((env.lookup .here).value.rows.map tr)
                      ((env'.lookup .here).value.rows.map tr) ≤ n
                | .row, none => True
                | .user _, some n =>
                    Metric.userBatchValues.dist
                      ((env.lookup .here).value.rows.map tr)
                      ((env'.lookup .here).value.rows.map tr) ≤ n
                | .user _, none => True := by
              by_cases hi : (env.lookup (.there .here) : ℕ) = k
              · have hkey : Metric.userBatchValues.dist
                    ((env.lookup .here).value.rows.map tr)
                    ((env'.lookup .here).value.rows.map tr) ≤
                    (env.lookup .here).bound := by
                  exact (Metric.userBatchValues_map_le_userBatchRows_of_keyValueValid
                    k tr _ _
                    (by simpa [hi] using hvalidTr)
                    (by simpa [hi] using hvalidTr')).trans hdistUser
                simpa [userColSeriesUnit, userColSeriesBound, hi] using hkey
              · cases hmf : mf with
                | none =>
                    simp [userColSeriesUnit, userColSeriesBound, hi]
                | some m =>
                    have h := hcolLcs hmf tr
                    simpa [userColSeriesUnit, userColSeriesBound, hi, hmf] using h
            cases d <;>
              simp [hu_v, h_dom] at happly₁ <;>
              simp [hu_v', hd'_eq'] at happly₂ <;>
              obtain ⟨hw, _⟩ := happly₁ <;>
              obtain ⟨hw', _⟩ := happly₂ <;>
              cases hw <;> cases hw' <;>
              refine ⟨PrivSeries.ControlRel.bound_eq hctrl_out, ?_⟩ <;>
              simpa [tr, userColTranslator, RawSeriesValues.toRawValues,
                RawDataFrame.colInt64, RawDataFrame.colUInt64,
                RawDataFrame.colBool, RawDataFrame.colString,
                RawDataFrame.colFloat64, List.map_map, ← hpub_i,
                Function.comp_def] using hOutput
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hctrl := hinv.control
    have coreInv := hinv.sourceAlign
    obtain ⟨_ha, hd, _hb, _hc, hu, _⟩ := hctrl.lookup .here
    have hpub_i : (env.lookup (.there .here) : ℕ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [columnByIndexUserDataFrameImpl, RuleImpl] at h₁ h₂
    cases hu_v : (env.lookup .here).unit with
    | row => simp [hu_v] at h₁
    | user k mf =>
      have hu_v' : (env'.lookup .here).unit = .user k mf := hu ▸ hu_v
      cases h_dom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
      | none => simp [hu_v, h_dom] at h₁
      | some d =>
          have hd'_eq :
              (env'.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? =
                some d := by
            rw [← hd]
            exact h_dom
          have hd'_eq' : (env'.lookup .here).domain[(env'.lookup (.there .here) : ℕ)]? = some d := by
            rw [← hpub_i]
            exact hd'_eq
          have hdomDF : ProdDomain.checkDataFrame
              (env.lookup .here).domain (env.lookup .here).value :=
            (hinv.valid.metadata (ty := .privDataFrame) .here).domain
          have hdomDF' : ProdDomain.checkDataFrame
              (env'.lookup .here).domain (env'.lookup .here).value :=
            (hinv.valid'.metadata (ty := .privDataFrame) .here).domain
          cases d with
          | int64 _ =>
              simp [hu_v, h_dom] at h₁
              simp [hu_v', hd'_eq'] at h₂
              obtain ⟨hw, hc1⟩ := h₁; obtain ⟨hw', hc2⟩ := h₂
              cases hw; cases hc1; cases hw'; cases hc2
              by_cases hi : (env.lookup (.there .here) : ℕ) = k
              · exact userKeyColAlignUpdate coreInv hmono k mf _ hu_v hi
                  h_dom hd'_eq hdomDF hdomDF' rfl rfl
                  (by simp [userColTranslator, RawSeriesValues.toRawValues,
                    RawDataFrame.colInt64,
                    List.map_map])
                  (by simp [userColTranslator, RawSeriesValues.toRawValues,
                    RawDataFrame.colInt64,
                    hpub_i, List.map_map])
                  (by simp [userColSeriesUnit, hi])
                  (by simp [userColSeriesBound, hi])
              · exact alignViewSidecarSeries coreInv .here .privDataFrame
                  (fun row => RawValue.int64
                    (RawRow.colInt64 (env.lookup (.there .here)) row))
                  rfl rfl
                  (by simp [RawSeriesValues.toRawValues, RawDataFrame.colInt64,
                    List.map_map])
                  (by simp [RawSeriesValues.toRawValues, RawDataFrame.colInt64,
                    hpub_i, List.map_map])
                  hmono
                  (userColNonKeySeriesViewMode (env.lookup .here) k mf
                    (env.lookup (.there .here)) hu_v _ rfl rfl hi)
          | nullableInt64 _ => simp [hu_v, h_dom] at h₁
          | uint64 _ =>
              simp [hu_v, h_dom] at h₁
              simp [hu_v', hd'_eq'] at h₂
              obtain ⟨hw, hc1⟩ := h₁; obtain ⟨hw', hc2⟩ := h₂
              cases hw; cases hc1; cases hw'; cases hc2
              by_cases hi : (env.lookup (.there .here) : ℕ) = k
              · exact userKeyColAlignUpdate coreInv hmono k mf _ hu_v hi
                  h_dom hd'_eq hdomDF hdomDF' rfl rfl
                  (by simp [userColTranslator, RawSeriesValues.toRawValues,
                    RawDataFrame.colUInt64,
                    List.map_map])
                  (by simp [userColTranslator, RawSeriesValues.toRawValues,
                    RawDataFrame.colUInt64,
                    hpub_i, List.map_map])
                  (by simp [userColSeriesUnit, hi])
                  (by simp [userColSeriesBound, hi])
              · exact alignViewSidecarSeries coreInv .here .privDataFrame
                  (fun row => RawValue.uint64
                    (RawRow.colUInt64 (env.lookup (.there .here)) row))
                  rfl rfl
                  (by simp [RawSeriesValues.toRawValues, RawDataFrame.colUInt64,
                    List.map_map])
                  (by simp [RawSeriesValues.toRawValues, RawDataFrame.colUInt64,
                    hpub_i, List.map_map])
                  hmono
                  (userColNonKeySeriesViewMode (env.lookup .here) k mf
                    (env.lookup (.there .here)) hu_v _ rfl rfl hi)
          | nullableUInt64 _ => simp [hu_v, h_dom] at h₁
          | bool _ =>
              simp [hu_v, h_dom] at h₁
              simp [hu_v', hd'_eq'] at h₂
              obtain ⟨hw, hc1⟩ := h₁; obtain ⟨hw', hc2⟩ := h₂
              cases hw; cases hc1; cases hw'; cases hc2
              by_cases hi : (env.lookup (.there .here) : ℕ) = k
              · exact userKeyColAlignUpdate coreInv hmono k mf _ hu_v hi
                  h_dom hd'_eq hdomDF hdomDF' rfl rfl
                  (by simp [userColTranslator, RawSeriesValues.toRawValues,
                    RawDataFrame.colBool,
                    List.map_map])
                  (by simp [userColTranslator, RawSeriesValues.toRawValues,
                    RawDataFrame.colBool,
                    hpub_i, List.map_map])
                  (by simp [userColSeriesUnit, hi])
                  (by simp [userColSeriesBound, hi])
              · exact alignViewSidecarSeries coreInv .here .privDataFrame
                  (fun row => RawValue.bool
                    (RawRow.colBool (env.lookup (.there .here)) row))
                  rfl rfl
                  (by simp [RawSeriesValues.toRawValues, RawDataFrame.colBool,
                    List.map_map])
                  (by simp [RawSeriesValues.toRawValues, RawDataFrame.colBool,
                    hpub_i, List.map_map])
                  hmono
                  (userColNonKeySeriesViewMode (env.lookup .here) k mf
                    (env.lookup (.there .here)) hu_v _ rfl rfl hi)
          | nullableBool _ => simp [hu_v, h_dom] at h₁
          | string _ =>
              simp [hu_v, h_dom] at h₁
              simp [hu_v', hd'_eq'] at h₂
              obtain ⟨hw, hc1⟩ := h₁; obtain ⟨hw', hc2⟩ := h₂
              cases hw; cases hc1; cases hw'; cases hc2
              by_cases hi : (env.lookup (.there .here) : ℕ) = k
              · exact userKeyColAlignUpdate coreInv hmono k mf _ hu_v hi
                  h_dom hd'_eq hdomDF hdomDF' rfl rfl
                  (by simp [userColTranslator, RawSeriesValues.toRawValues,
                    RawDataFrame.colString,
                    List.map_map])
                  (by simp [userColTranslator, RawSeriesValues.toRawValues,
                    RawDataFrame.colString,
                    hpub_i, List.map_map])
                  (by simp [userColSeriesUnit, hi])
                  (by simp [userColSeriesBound, hi])
              · exact alignViewSidecarSeries coreInv .here .privDataFrame
                  (fun row => RawValue.string
                    (RawRow.colString (env.lookup (.there .here)) row))
                  rfl rfl
                  (by simp [RawSeriesValues.toRawValues, RawDataFrame.colString,
                    List.map_map])
                  (by simp [RawSeriesValues.toRawValues, RawDataFrame.colString,
                    hpub_i, List.map_map])
                  hmono
                  (userColNonKeySeriesViewMode (env.lookup .here) k mf
                    (env.lookup (.there .here)) hu_v _ rfl rfl hi)
          | nullableString _ => simp [hu_v, h_dom] at h₁
          | float64 _ =>
              simp [hu_v, h_dom] at h₁
              simp [hu_v', hd'_eq'] at h₂
              obtain ⟨hw, hc1⟩ := h₁; obtain ⟨hw', hc2⟩ := h₂
              cases hw; cases hc1; cases hw'; cases hc2
              by_cases hi : (env.lookup (.there .here) : ℕ) = k
              · exact userKeyColAlignUpdate coreInv hmono k mf _ hu_v hi
                  h_dom hd'_eq hdomDF hdomDF' rfl rfl
                  (by simp [userColTranslator, RawSeriesValues.toRawValues,
                    RawDataFrame.colFloat64,
                    List.map_map])
                  (by simp [userColTranslator, RawSeriesValues.toRawValues,
                    RawDataFrame.colFloat64,
                    hpub_i, List.map_map])
                  (by simp [userColSeriesUnit, hi])
                  (by simp [userColSeriesBound, hi])
              · exact alignViewSidecarSeries coreInv .here .privDataFrame
                  (fun row => RawValue.float64
                    (RawRow.colFloat64 (env.lookup (.there .here)) row))
                  rfl rfl
                  (by simp [RawSeriesValues.toRawValues, RawDataFrame.colFloat64,
                    List.map_map])
                  (by simp [RawSeriesValues.toRawValues, RawDataFrame.colFloat64,
                    hpub_i, List.map_map])
                  hmono
                  (userColNonKeySeriesViewMode (env.lookup .here) k mf
                    (env.lookup (.there .here)) hu_v _ rfl rfl hi)
          | nullableFloat64 _ => simp [hu_v, h_dom] at h₁)

end PrivJail
