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
import PrivJail.Rules.DataFrame.Impls.Mask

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

def maskDataFrameRuleSound :
    RuleSoundness maskDataFrameImpl :=
  .ofBoundLocalAlign
    (counter_sound := by
    intro env c
    dsimp only [maskDataFrameImpl, RuleImpl]
    cases hu : (env.lookup .here).unit with
    | user _ _ => simp
    | row =>
        cases h : (env.lookup (.there .here)).domain with
        | int64 _ => simp
        | nullableInt64 _ => simp
        | uint64 _ => simp
        | nullableUInt64 _ => simp
        | bool _ => simp; split <;> omega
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
    refine ⟨?_, ?_⟩
    · dsimp only [maskDataFrameImpl, RuleImpl]
      cases hu_v : (env.lookup .here).unit with
      | user k mf =>
          have hu_v' : (env'.lookup .here).unit = .user k mf := hu₁ ▸ hu_v
          simp [ hu_v']
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := hu₁ ▸ hu_v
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
                have hdom' : (env'.lookup (.there .here)).domain =
                    (env.lookup (.there .here)).domain := hd₂.symm
                simp [ hu_v', hdom, hdom']
            | nullableInt64 _ =>
                have hdom' : (env'.lookup (.there .here)).domain =
                    (env.lookup (.there .here)).domain := hd₂.symm
                simp [ hu_v', hdom, hdom']
            | uint64 _ =>
                have hdom' : (env'.lookup (.there .here)).domain =
                    (env.lookup (.there .here)).domain := hd₂.symm
                simp [ hu_v', hdom, hdom']
            | nullableUInt64 _ =>
                have hdom' : (env'.lookup (.there .here)).domain =
                    (env.lookup (.there .here)).domain := hd₂.symm
                simp [ hu_v', hdom, hdom']
            | nullableBool _ =>
                have hdom' : (env'.lookup (.there .here)).domain =
                    (env.lookup (.there .here)).domain := hd₂.symm
                simp [ hu_v', hdom, hdom']
            | string _ =>
                have hdom' : (env'.lookup (.there .here)).domain =
                    (env.lookup (.there .here)).domain := hd₂.symm
                simp [ hu_v', hdom, hdom']
            | nullableString _ =>
                have hdom' : (env'.lookup (.there .here)).domain =
                    (env.lookup (.there .here)).domain := hd₂.symm
                simp [ hu_v', hdom, hdom']
            | float64 _ =>
                have hdom' : (env'.lookup (.there .here)).domain =
                    (env.lookup (.there .here)).domain := hd₂.symm
                simp [ hu_v', hdom, hdom']
            | nullableFloat64 _ =>
                have hdom' : (env'.lookup (.there .here)).domain =
                    (env.lookup (.there .here)).domain := hd₂.symm
                simp [ hu_v', hdom, hdom']
    · dsimp only [maskDataFrameImpl, RuleImpl]
      cases hu_v : (env.lookup .here).unit with
      | user k mf =>
          have hu_v' : (env'.lookup .here).unit = .user k mf := hu₁ ▸ hu_v
          simp [ResultControlRel,  hu_v']
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := hu₁ ▸ hu_v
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
            | int64 s =>
                have hdom' : (env'.lookup (.there .here)).domain = ValueDomain.int64 s := by
                  rw [← hd₂]; exact hdom
                simp [ResultControlRel,  hu_v',  hdom']
            | nullableInt64 s =>
                have hdom' : (env'.lookup (.there .here)).domain = ValueDomain.nullableInt64 s := by
                  rw [← hd₂]; exact hdom
                simp [ResultControlRel,  hu_v',  hdom']
            | uint64 s =>
                have hdom' : (env'.lookup (.there .here)).domain = ValueDomain.uint64 s := by
                  rw [← hd₂]; exact hdom
                simp [ResultControlRel,  hu_v',  hdom']
            | nullableUInt64 s =>
                have hdom' : (env'.lookup (.there .here)).domain = ValueDomain.nullableUInt64 s := by
                  rw [← hd₂]; exact hdom
                simp [ResultControlRel,  hu_v',  hdom']
            | nullableBool s =>
                have hdom' : (env'.lookup (.there .here)).domain = ValueDomain.nullableBool s := by
                  rw [← hd₂]; exact hdom
                simp [ResultControlRel,  hu_v',  hdom']
            | string s =>
                have hdom' : (env'.lookup (.there .here)).domain = ValueDomain.string s := by
                  rw [← hd₂]; exact hdom
                simp [ResultControlRel,  hu_v',  hdom']
            | nullableString s =>
                have hdom' : (env'.lookup (.there .here)).domain = ValueDomain.nullableString s := by
                  rw [← hd₂]; exact hdom
                simp [ResultControlRel,  hu_v',  hdom']
            | float64 s =>
                have hdom' : (env'.lookup (.there .here)).domain = ValueDomain.float64 s := by
                  rw [← hd₂]; exact hdom
                simp [ResultControlRel,  hu_v',  hdom']
            | nullableFloat64 s =>
                have hdom' : (env'.lookup (.there .here)).domain = ValueDomain.nullableFloat64 s := by
                  rw [← hd₂]; exact hdom
                simp [ResultControlRel,  hu_v',  hdom'])
    (metadata_sound := by
    intro env w c c' envVal h_apply
    refine ⟨?_, ?_, ?_, ?_⟩
    · dsimp only [maskDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          cases hdom : (env.lookup (.there .here)).domain with
          | int64 s => simp [hu_v, hdom] at h_apply
          | nullableInt64 s => simp [hu_v, hdom] at h_apply
          | uint64 s => simp [hu_v, hdom] at h_apply
          | nullableUInt64 s => simp [hu_v, hdom] at h_apply
          | bool s =>
              simp [hu_v, hdom] at h_apply
              split at h_apply
              · simp at h_apply
                obtain ⟨hw, _⟩ := h_apply
                subst w
                exact RawDataFrame.maskRowsBySeries_indexValid _ _
                  (envVal.metadata .here).shape
              · simp at h_apply
          | nullableBool s => simp [hu_v, hdom] at h_apply
          | string s => simp [hu_v, hdom] at h_apply
          | nullableString s => simp [hu_v, hdom] at h_apply
          | float64 s => simp [hu_v, hdom] at h_apply
          | nullableFloat64 s => simp [hu_v, hdom] at h_apply
    · -- domain
      have hdomFn : ∀ {ty : CoreTy} (ref : Ref _ ty), MetadataComponent.DomainValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).domain
      dsimp only [maskDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          cases hdom : (env.lookup (.there .here)).domain with
          | bool s =>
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
      dsimp only [maskDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          cases hdom : (env.lookup (.there .here)).domain with
          | bool _ =>
              simp [hu_v, hdom] at h_apply
              split at h_apply
              · simp at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                -- MetadataComponent.SizeValid is now a conjunction
                -- (record cap + user-batch frequency cap). maskDataFrameRule
                -- preserves unit = .row, so the user-batch arm is trivial.
                refine ⟨?_, by trivial⟩
                have hSize := hSize.1
                change recordsCappedBy (env.lookup .here).maxRecords
                         (env.lookup .here).value.rows at hSize
                cases hMR : (env.lookup .here).maxRecords with
                | none => rw [hMR] at hSize; simp [recordsCappedBy]
                | some N =>
                    rw [hMR] at hSize
                    simp only [recordsCappedBy] at hSize ⊢
                    exact Nat.le_trans
                      (maskRowsBySeries_length_le _ _) hSize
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
    · -- finite: masked rows are a sub-multiset of the input rows.
      have hfinDF : ∀ row ∈ (env.lookup .here).value.rows, ∀ cell ∈ row,
          RawValue.FiniteCell cell := (envVal.metadata .here).finite
      dsimp only [maskDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          cases hdom : (env.lookup (.there .here)).domain with
          | bool s =>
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
      intro env env' w w' c c' hinv hrun hrun' hctrlOut
      have hctrl := hinv.control
      have coreInv := hinv.sourceAlign
      have h₁ := hrun
      have h₂ := hrun'
      obtain ⟨ha₁, _hd₁, _, _hc₁, hu₁, _⟩ := hctrl.lookup .here
      obtain ⟨ha₂, hd₂, _, _⟩ := hctrl.lookup (.there .here)
      dsimp only [maskDataFrameImpl, RuleImpl] at h₁ h₂
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h₁
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := hu₁ ▸ hu_v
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
                obtain ⟨hw, hc1⟩ := by simpa using h₁
                obtain ⟨hw', hc2⟩ := h₂
                subst w; subst c'; subst w'
                have hdv_mask := (hinv.valid.metadata (.there .here)).domain
                have hdv_mask' := (hinv.valid'.metadata (.there .here)).domain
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
                -- One lcs bound on the masked rows serves both the BoundRel
                -- and the fresh side-car's hdist.
                have hout : Metric.lcs.dist
                    ((env.lookup .here).value.maskRows bs).rows
                    ((env'.lookup .here).value.maskRows bs').rows
                    ≤ (env.lookup .here).bound := by
                  obtain ⟨σ, kind, xs, ys, proj_df, proj_mask,
                          hs₁D, hs₁D', hs₂D, hs₂D', hxsys, hkind,
                          _hne₁⟩ :=
                    coreInv.sharedSources.sourceAlignedViewOfRef
                      (.privDataFrame) (.privSeries) .here (.there .here)
                      (RecordCap.recordMetricMode_privDataFrame_row _ hu_v)
                      halign trivial
                  have h_projB_D :
                      xs.map (fun x => RawValue.toBool (proj_mask x)) = bs := by
                    calc xs.map (fun x => RawValue.toBool (proj_mask x))
                        = (xs.map proj_mask).map RawValue.toBool := by
                            rw [List.map_map]; rfl
                      _ = (env.lookup (.there .here)).value.toRawValues.map
                            RawValue.toBool := by rw [← hs₂D]
                      _ = (RawSeriesValues.bool bs).toRawValues.map
                            RawValue.toBool := by
                              simp [RawSeries.toRawValues, hmval]
                      _ = (bs.map RawValue.bool).map RawValue.toBool := rfl
                      _ = bs := by rw [List.map_map]; exact List.map_id bs
                  have h_projB_D' :
                      ys.map (fun x => RawValue.toBool (proj_mask x)) = bs' := by
                    calc ys.map (fun x => RawValue.toBool (proj_mask x))
                        = (ys.map proj_mask).map RawValue.toBool := by
                            rw [List.map_map]; rfl
                      _ = (env'.lookup (.there .here)).value.toRawValues.map
                            RawValue.toBool := by rw [← hs₂D']
                      _ = (RawSeriesValues.bool bs').toRawValues.map
                            RawValue.toBool := by
                              simp [RawSeries.toRawValues, hmval']
                      _ = (bs'.map RawValue.bool).map RawValue.toBool := rfl
                      _ = bs' := by rw [List.map_map]; exact List.map_id bs'
                  have hdf_D : (env.lookup .here).value.rows
                      = xs.map proj_df := hs₁D
                  have hdf_D' : (env'.lookup .here).value.rows
                      = ys.map proj_df := hs₁D'
                  rw [show ((env.lookup .here).value.maskRows bs).rows
                        = ((env.lookup .here).value.rows.zip bs).filterMap
                            (fun p => if p.2 then some p.1 else none)
                        from RawDataFrame.maskRows_rows _ _,
                      show ((env'.lookup .here).value.maskRows bs').rows
                        = ((env'.lookup .here).value.rows.zip bs').filterMap
                            (fun p => if p.2 then some p.1 else none)
                        from RawDataFrame.maskRows_rows _ _]
                  rw [hdf_D, hdf_D', ← h_projB_D, ← h_projB_D']
                  have hlam :
                      (fun (p : RawRow × Bool) =>
                        if p.2 = true then some p.1 else none)
                      = (fun (p : RawRow × Bool) =>
                        if p.2 then some p.1 else none) := by
                    funext p; cases p.2 <;> simp
                  rw [hlam, filter_map_source, filter_map_source]
                  change lcsDist _ _ ≤ _
                  have hxsys_lcs : lcsDist xs ys ≤ (env.lookup .here).bound :=
                    kind.lcs_bound_of_mode
                      (hkind.trans
                        (RecordCap.recordMetricMode_privDataFrame_row _ hu_v))
                      hxsys
                  exact (lcsDist_map_le _ _ _).trans
                    (Nat.le_trans (lcsDist_filter_le _ _ _) hxsys_lcs)
                have houtSeries : Metric.lcs.dist
                    ((env.lookup .here).value.maskRowsBySeries
                      (env.lookup (.there .here)).value).rows
                    ((env'.lookup .here).value.maskRowsBySeries
                      (env'.lookup (.there .here)).value).rows
                    ≤ (env.lookup .here).bound := by
                  rw [maskRowsBySeries_rows_eq_maskRows,
                    maskRowsBySeries_rows_eq_maskRows]
                  simpa [RawSeries.toBoolList, hmval, hmval'] using hout
                exact ⟨⟨PrivDataFrame.ControlRel.bound_eq hctrlOut, by
                    exact houtSeries⟩,
                  (fun _hmono => alignFresh coreInv .privDataFrame c rfl rfl (Nat.le_refl _)
                    (Nat.le_refl _)
                    (by simp)
                    (by simp)
                    (fun _hfin => by
                      dsimp [RecordCap.metricSpec, RecordCap.impl,
                        dataFrameRecordImpl, dataFrameRecordSpec, RecordCap.bound]
                      exact houtSeries))⟩
              · have halign' : ¬ ((env'.lookup .here).align
                    = (env'.lookup (.there .here)).align) := by
                  rw [← ha₁, ← ha₂]; exact halign
                simp [hu_v,  hdom,  halign] at h₁ h₂
            | int64 _ => simp [hu_v, hdom] at h₁
            | nullableInt64 _ => simp [hu_v, hdom] at h₁
            | uint64 _ => simp [hu_v, hdom] at h₁
            | nullableUInt64 _ => simp [hu_v, hdom] at h₁
            | nullableBool _ => simp [hu_v, hdom] at h₁
            | string _ => simp [hu_v, hdom] at h₁
            | nullableString _ => simp [hu_v, hdom] at h₁
            | float64 _ => simp [hu_v, hdom] at h₁
            | nullableFloat64 _ => simp [hu_v, hdom] at h₁)


end PrivJail
