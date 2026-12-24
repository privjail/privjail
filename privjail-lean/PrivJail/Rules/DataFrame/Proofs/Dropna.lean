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
import PrivJail.Rules.DataFrame.Impls.Dropna

noncomputable section

namespace PrivJail

private theorem RawDataFrame.not_missing_of_dropna_keep
    {row : RawRow} (hkeep : (! (RawDataFrame.rowHasMissing row)) = true)
    {i : ℕ} (hcell : row[i]? = some RawValue.missing) : False := by
  have hmem : RawValue.missing ∈ row := by
    rcases List.getElem?_eq_some_iff.mp hcell with ⟨hi, hget⟩
    exact hget ▸ List.getElem_mem hi
  have hhas : RawDataFrame.rowHasMissing row = true := by
    unfold RawDataFrame.rowHasMissing
    rw [List.any_eq_true]
    exact ⟨RawValue.missing, hmem, by simp⟩
  simp [hhas] at hkeep

private theorem ValueDomain.checkRawValue_nonNullable
    {d : ValueDomain} {cell : RawValue}
    (hcheck :
      match d, some cell with
      | .int64 s, some (.int64 n) => s.check n
      | .nullableInt64 s, some (.int64 n) => s.check n
      | .nullableInt64 _, some .missing => True
      | .uint64 s, some (.uint64 n) => s.check n
      | .nullableUInt64 s, some (.uint64 n) => s.check n
      | .nullableUInt64 _, some .missing => True
      | .bool s, some (.bool b) => s.check b
      | .nullableBool s, some (.bool b) => s.check b
      | .nullableBool _, some .missing => True
      | .string s, some (.string x) => s.check x
      | .nullableString s, some (.string x) => s.check x
      | .nullableString _, some .missing => True
      | .float64 s, some (.float64 b) => s.check b
      | .nullableFloat64 s, some (.float64 b) => s.check b
      | .nullableFloat64 _, some .missing => True
      | _, _ => False)
    (hnot_missing : cell ≠ RawValue.missing) :
    match d.nonNullable, some cell with
    | .int64 s, some (.int64 n) => s.check n
    | .nullableInt64 s, some (.int64 n) => s.check n
    | .nullableInt64 _, some .missing => True
    | .uint64 s, some (.uint64 n) => s.check n
    | .nullableUInt64 s, some (.uint64 n) => s.check n
    | .nullableUInt64 _, some .missing => True
    | .bool s, some (.bool b) => s.check b
    | .nullableBool s, some (.bool b) => s.check b
    | .nullableBool _, some .missing => True
    | .string s, some (.string x) => s.check x
    | .nullableString s, some (.string x) => s.check x
    | .nullableString _, some .missing => True
    | .float64 s, some (.float64 b) => s.check b
    | .nullableFloat64 s, some (.float64 b) => s.check b
    | .nullableFloat64 _, some .missing => True
    | _, _ => False := by
  cases d <;> cases cell <;> simp [ValueDomain.nonNullable] at hcheck ⊢
  all_goals
    first
    | exact hcheck
    | contradiction

theorem ProdDomain.checkDataFrame_dropnaDomain
    (pd : ProdDomain) (df : RawDataFrame)
    (hdc : ProdDomain.checkDataFrame pd df) :
    ProdDomain.checkDataFrame pd.dropnaDomain df.dropna := by
  refine ⟨?_, ?_⟩
  · intro row hrow
    simp only [RawDataFrame.dropna_rows, List.mem_filter] at hrow
    unfold ProdDomain.dropnaDomain
    rw [List.length_map]
    exact hdc.1 row hrow.1
  · intro i d hd row hrow
    simp only [RawDataFrame.dropna_rows, List.mem_filter] at hrow
    unfold ProdDomain.dropnaDomain at hd
    rw [List.getElem?_map] at hd
    cases hpd : pd[i]? with
    | none =>
        simp [hpd] at hd
    | some d0 =>
        simp [hpd] at hd
        subst d
        have hcheck := hdc.2 i d0 hpd row hrow.1
        cases hcell : row[i]? with
        | none =>
            have hrowlen : row.length = pd.length := hdc.1 row hrow.1
            have hn : row.length ≤ i := List.getElem?_eq_none_iff.mp hcell
            have hi : i < pd.length := (List.getElem?_eq_some_iff.mp hpd).1
            omega
        | some cell =>
            have hnot_missing : cell ≠ RawValue.missing := by
              intro hmissing
              have hmissing_cell : row[i]? = some RawValue.missing := by
                simpa [hmissing] using hcell
              exact RawDataFrame.not_missing_of_dropna_keep hrow.2 hmissing_cell
            rw [hcell] at hcheck
            simpa [hcell] using
              (ValueDomain.checkRawValue_nonNullable hcheck hnot_missing)

/-- Drop rows containing `RawValue.missing`.

    This is intentionally scoped to row-level DataFrames. The operation is a
    private-data-dependent filter, so the output receives a fresh alignment;
    the LCS bound is preserved by filter non-expansiveness. -/
def dropnaDataFrameRuleSound :
    RuleSoundness dropnaDataFrameImpl :=
  .ofBoundLocalAlign
    (counter_sound := by
      intro env c
      dsimp only [dropnaDataFrameImpl, RuleImpl]
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp
      | row => simp )
    (control_sound := by
      intro env env' c ctx
      obtain ⟨ha, hd, hb, hc, hu, hmr⟩ := ctx.control.lookup .here
      refine ⟨?_, ?_⟩
      · dsimp only [dropnaDataFrameImpl, RuleImpl]
        cases hu_v : (env.lookup .here).unit with
        | user k mf =>
            have hu_v' : (env'.lookup .here).unit = .user k mf := hu ▸ hu_v
            simp [ hu_v']
        | row =>
            have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
            simp [ hu_v']
      · dsimp only [dropnaDataFrameImpl, RuleImpl]
        cases hu_v : (env.lookup .here).unit with
        | user k mf =>
            have hu_v' : (env'.lookup .here).unit = .user k mf := hu ▸ hu_v
            simp [ResultControlRel,  hu_v']
        | row =>
            have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
            simp [ResultControlRel, ControlRel, PrivDataFrame.ControlRel,
              RawDataFrame.dropna_columns,  hu_v', hd, hb, hc,  hmr])
    (metadata_sound := by
      intro env w c c' envVal h_apply
      refine ⟨?_, ?_, ?_, ?_⟩
      · dsimp only [dropnaDataFrameImpl, RuleImpl] at h_apply
        cases hu_v : (env.lookup .here).unit with
        | user _ _ => simp [hu_v] at h_apply
        | row =>
            simp [hu_v] at h_apply
            obtain ⟨hw, _⟩ := h_apply
            subst hw
            exact RawDataFrame.dropna_indexValid _ (envVal.metadata .here).shape
      · have hdom : ProdDomain.checkDataFrame (env.lookup .here).domain
            (env.lookup .here).value := (envVal.metadata .here).domain
        dsimp only [dropnaDataFrameImpl, RuleImpl] at h_apply
        cases hu_v : (env.lookup .here).unit with
        | user _ _ => simp [hu_v] at h_apply
        | row =>
            simp [hu_v] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            exact ProdDomain.checkDataFrame_dropnaDomain
              (env.lookup .here).domain (env.lookup .here).value hdom
      · have hsize : MetadataComponent.SizeValid .privDataFrame
            (env.lookup .here) := (envVal.metadata .here).size
        dsimp only [dropnaDataFrameImpl, RuleImpl] at h_apply
        cases hu_v : (env.lookup .here).unit with
        | user _ _ => simp [hu_v] at h_apply
        | row =>
            simp [hu_v] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            refine ⟨?_, by trivial⟩
            have hcap := hsize.1
            change recordsCappedBy (env.lookup .here).maxRecords
              (env.lookup .here).value.rows at hcap
            cases hMR : (env.lookup .here).maxRecords with
            | none => simp [recordsCappedBy]
            | some N =>
                rw [hMR] at hcap
                simp only [recordsCappedBy] at hcap ⊢
                exact Nat.le_trans (List.length_filter_le _ _) hcap
      · have hfin : ∀ row ∈ (env.lookup .here).value.rows, ∀ cell ∈ row,
            RawValue.FiniteCell cell := (envVal.metadata .here).finite
        dsimp only [dropnaDataFrameImpl, RuleImpl] at h_apply
        cases hu_v : (env.lookup .here).unit with
        | user _ _ => simp [hu_v] at h_apply
        | row =>
            simp [hu_v] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            intro row hrow cell hcell
            simp only [RawDataFrame.dropna_rows, List.mem_filter] at hrow
            exact hfin row hrow.1 cell hcell)
    (sound := by
      intro env env' w w' c c' hinv hrun hrun' hctrlOut
      have h₁ := hrun
      have h₂ := hrun'
      obtain ⟨_ha, _hd, _hb, _hc, hu, _hmr⟩ := hinv.control.lookup .here
      dsimp only [dropnaDataFrameImpl, RuleImpl] at h₁ h₂
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h₁
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
          simp [hu_v] at h₁
          simp [hu_v'] at h₂
          obtain ⟨hw, hc⟩ := h₁
          obtain ⟨hw', hc'⟩ := h₂
          subst w; subst w'; subst c'
          obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
          rw [hu_v] at hdist
          change lcsDist (env.lookup .here).value.rows
              (env'.lookup .here).value.rows ≤ (env.lookup .here).bound at hdist
          have hout : Metric.lcs.dist
              (env.lookup .here).value.dropna.rows
              (env'.lookup .here).value.dropna.rows
              ≤ (env.lookup .here).bound := by
            simp only [RawDataFrame.dropna_rows]
            exact Nat.le_trans
              (lcsDist_filter_le (fun row => !RawDataFrame.rowHasMissing row)
                (env.lookup .here).value.rows (env'.lookup .here).value.rows)
              hdist
          exact ⟨⟨PrivDataFrame.ControlRel.bound_eq hctrlOut, hout⟩,
            fun _hmono => alignFresh hinv.sourceAlign .privDataFrame c rfl rfl (Nat.le_refl _)
              (Nat.le_refl _)
              (by simp)
              (by simp)
              (fun _hfin => by
                dsimp [RecordCap.metricSpec, RecordCap.impl,
                  dataFrameRecordImpl, dataFrameRecordSpec, RecordCap.bound]
                simpa [RawDataFrame.dropna_rows] using hout)⟩)


end PrivJail
