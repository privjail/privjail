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
import PrivJail.Rules.DataFrame.Impls.GroupBy

noncomputable section

namespace PrivJail

private theorem groupByDFPrivCounter_eq_add_length
    (targets : List RawValue) (c : ℕ) :
    groupByDFPrivCounter targets c = c + targets.length := by
  induction targets generalizing c with
  | nil => simp [groupByDFPrivCounter]
  | cons _ rest ih =>
      simp [groupByDFPrivCounter, ih, List.length_cons]
      omega

private theorem groupByDFPrivCounter_ge (targets : List RawValue) (c : ℕ) :
    c ≤ groupByDFPrivCounter targets c := by
  induction targets generalizing c with
  | nil => exact Nat.le_refl _
  | cons _ rest ih => exact Nat.le_trans (Nat.le_succ c) (ih (c + 1))

/-- The recursive output model agrees with the `List.mapIdx` expression
    used by the executable rule. This lets structural proofs recurse over
    `groupByDFPrivOutputs` while extraction uses a Python comprehension. -/
private theorem groupByDFPrivOutputs_eq_mapIdx
    (i : ℕ) (df : PrivDataFrame) (c : ℕ) (targets : List RawValue) :
    groupByDFPrivOutputs i df c targets
      = targets.mapIdx (fun j t => groupByDFPrivOutput i df (c + j) t) := by
  induction targets generalizing c with
  | nil => simp [groupByDFPrivOutputs]
  | cons t rest ih =>
      simp only [groupByDFPrivOutputs, List.mapIdx_cons, Nat.add_zero]
      refine congrArg _ ?_
      rw [ih]
      -- Now both sides are mapIdx over `rest` with shifted index;
      -- bridge the two indexing forms via List.mapIdx_eq_zipIdx_map.
      simp only [List.mapIdx_eq_zipIdx_map]
      apply List.map_congr_left
      intro p hp
      obtain ⟨t', j⟩ := p
      simp only
      congr 1
      omega

/-- Strict DB-free analog of `groupByDFPrivListBound`: given observed
    `lcs.dist v.value.rows v'.value.rows ≤ v.bound` (the `.row` arm of
    `PrivDataFrame.BoundRel`), derive `List.Forall₂ (BoundRel .privDataFrame)`
    on the partitioned outputs. Each filter is LCS-non-expansive. -/
private theorem groupByDFPrivListBoundStrict (i : ℕ)
    (v v' : PrivDataFrame)
    (hu : v.unit = .row) (hu' : v'.unit = .row)
    (hbound_eq : v.bound = v'.bound)
    (hdist : Metric.lcs.dist v.value.rows v'.value.rows ≤ v.bound) :
    ∀ (c : ℕ) (targets : List RawValue),
      List.Forall₂ (BoundRel .privDataFrame)
        (groupByDFPrivOutputs i v c targets) (groupByDFPrivOutputs i v' c targets)
  | _, [] => .nil
  | c, t :: rest => by
      refine .cons ?_
        (groupByDFPrivListBoundStrict i v v' hu hu' hbound_eq hdist (c + 1) rest)
      refine ⟨hbound_eq, ?_⟩
      -- output unit = .row for both → match reduces to .row arm.
      have hu_out : (groupByDFPrivOutput i v c t).unit = .row := hu
      have hu_out' : (groupByDFPrivOutput i v' c t).unit = .row := hu'
      show match (groupByDFPrivOutput i v c t).unit with
        | .row => Metric.lcs.dist _ _ ≤ _
        | .user _ _ => _
      rw [hu_out]
      change Metric.lcs.dist
        (RawDataFrame.filterRows v.value (RawDataFrame.rowEqValueAt i t)).rows
        (RawDataFrame.filterRows v'.value (RawDataFrame.rowEqValueAt i t)).rows
        ≤ v.bound
      rw [RawDataFrame.filterRows_rows, RawDataFrame.filterRows_rows]
      exact Nat.le_trans (lcsDist_filter_le _ _ _) hdist

private theorem groupByDFPrivListControl (i : ℕ) (v v' : PrivDataFrame)
    (h : ControlRel .privDataFrame v v') :
    ∀ (c : ℕ) (targets : List RawValue),
      List.Forall₂ (ControlRel .privDataFrame)
        (groupByDFPrivOutputs i v c targets) (groupByDFPrivOutputs i v' c targets)
  | _, [] => .nil
  | c, _ :: rest => by
      refine .cons ?_ (groupByDFPrivListControl i v v' h (c + 1) rest)
      obtain ⟨_, hdomain, hbound, hcolumns, hunit, hmr⟩ := h
      exact ⟨rfl, hdomain, hbound, hcolumns, hunit, hmr⟩

private theorem groupByDFPrivListDomain (i : ℕ) (v : PrivDataFrame)
    (hdom : MetadataComponent.DomainValid .privDataFrame v) :
    ∀ (c : ℕ) (targets : List RawValue),
      MetadataComponent.DomainValid.listForall (MetadataComponent.DomainValid .privDataFrame) (groupByDFPrivOutputs i v c targets)
  | _, [] => True.intro
  | c, t :: rest => by
      refine ⟨?_, groupByDFPrivListDomain i v hdom (c + 1) rest⟩
      show ProdDomain.checkDataFrame _ _
      refine ⟨?_, ?_⟩
      · intro row hrow
        have hrow_orig : row ∈ v.value.rows := by
          simp only [groupByDFPrivOutput, RawDataFrame.groupbyGetGroupByCol_rows,
            List.mem_filter] at hrow
          exact hrow.1
        exact hdom.1 row hrow_orig
      · intro k d hk row hrow
        have hrow_orig : row ∈ v.value.rows := by
          simp only [groupByDFPrivOutput, RawDataFrame.groupbyGetGroupByCol_rows,
            List.mem_filter] at hrow
          exact hrow.1
        exact hdom.2 k d hk row hrow_orig

private theorem groupByDFPrivListFinite (i : ℕ) (v : PrivDataFrame)
    (hfin : ∀ row ∈ v.value.rows, ∀ cell ∈ row, RawValue.FiniteCell cell) :
    ∀ (c : ℕ) (targets : List RawValue),
      MetadataComponent.FiniteValid.listForall (MetadataComponent.FiniteValid .privDataFrame)
        (groupByDFPrivOutputs i v c targets)
  | _, [] => True.intro
  | c, t :: rest => by
      refine ⟨?_, groupByDFPrivListFinite i v hfin (c + 1) rest⟩
      intro row hrow cell hcell
      have hrow_orig : row ∈ v.value.rows := by
        simp only [groupByDFPrivOutput, RawDataFrame.groupbyGetGroupByCol_rows,
          List.mem_filter] at hrow
        exact hrow.1
      exact hfin row hrow_orig cell hcell


private theorem groupByDFPrivListShape (i : ℕ) (v : PrivDataFrame)
    (hidx : RawDataFrame.IndexValid v.value) :
    ∀ (c : ℕ) (targets : List RawValue),
      MetadataComponent.ShapeValid.listForall (MetadataComponent.ShapeValid .privDataFrame) (groupByDFPrivOutputs i v c targets)
  | _, [] => True.intro
  | c, t :: rest => by
      refine ⟨?_, groupByDFPrivListShape i v hidx (c + 1) rest⟩
      change RawDataFrame.IndexValid
        (RawDataFrame.groupbyGetGroupByCol i t v.value)
      exact Or.inl (by simp [RawDataFrame.groupbyGetGroupByCol_index])

/-- every group-by partition preserves the input's
    `maxRecords` upper bound (filtering only drops rows). -/
private theorem groupByDFPrivOutput_sizeValid
    (i : ℕ) (v : PrivDataFrame) (c : ℕ) (t : RawValue)
    (hsz : MetadataComponent.SizeValid .privDataFrame v)
    (hu : v.unit = .row) :
    MetadataComponent.SizeValid .privDataFrame (groupByDFPrivOutput i v c t) := by
  -- MetadataComponent.SizeValid is now a 2-conjunction
  -- (record cap + user-batch frequency cap). groupByColumnDataFrameRule rejects
  -- non-`.row` inputs at apply time, so the user-batch arm is vacuous.
  obtain ⟨hszCap, _⟩ := hsz
  refine ⟨?_, ?_⟩
  · change recordsCappedBy v.maxRecords v.value.rows at hszCap
    cases hMR : v.maxRecords with
    | none => simp [groupByDFPrivOutput, hMR, recordsCappedBy]
    | some N =>
        simp only [groupByDFPrivOutput, hMR, recordsCappedBy] at hszCap ⊢
        refine Nat.le_trans ?_ hszCap
        show (RawDataFrame.filterRows v.value _).rows.length ≤ _
        rw [RawDataFrame.filterRows_rows]
        exact List.length_filter_le _ _
  · show match (groupByDFPrivOutput i v c t).unit with
         | .user key (some k) => _
         | _ => True
    simp only [groupByDFPrivOutput]
    rw [hu]; trivial

private theorem groupByDFPrivListSize (i : ℕ) (v : PrivDataFrame)
    (hsz : MetadataComponent.SizeValid .privDataFrame v)
    (hu : v.unit = .row) :
    ∀ (c : ℕ) (targets : List RawValue),
      MetadataComponent.SizeValid.listForall (MetadataComponent.SizeValid .privDataFrame) (groupByDFPrivOutputs i v c targets)
  | _, [] => True.intro
  | c, t :: rest =>
      ⟨groupByDFPrivOutput_sizeValid i v c t hsz hu,
       groupByDFPrivListSize i v hsz hu (c + 1) rest⟩

/-- `groupByColumnDataFrameRule i`: partition a `.privDataFrame` by the value at
    column `i`. Categories are read from the column's `ValueDomain`
    (must be `.categorical` of any supported kind). Output is a
    `.list .privDataFrame` of length equal to the number of categories. -/
private theorem groupByDFPrivOutputs_align_lt
    (i : ℕ) (df : PrivDataFrame) :
    ∀ (base : ℕ) (targets : List RawValue) (k : ℕ) (pv : PrivDataFrame),
      (groupByDFPrivOutputs i df base targets)[k]? = some pv →
      pv.align < base + targets.length
  | _base, [], k, _pv, h => by simp [groupByDFPrivOutputs] at h
  | base, t :: rest, 0, pv, h => by
      simp [groupByDFPrivOutputs] at h
      subst h
      simp [groupByDFPrivOutput, List.length_cons]
  | base, t :: rest, k + 1, pv, h => by
      simp [groupByDFPrivOutputs] at h
      have hlt := groupByDFPrivOutputs_align_lt i df (base + 1) rest k pv h
      have heq : base + (t :: rest).length = (base + 1) + rest.length := by
        simp [List.length_cons]; omega
      rw [heq]
      exact hlt

/-- Core env-update script for the groupBy partition list: per-target
    degenerate fresh sources chained by `listConsCore`. Counter in
    recursive `groupByDFPrivCounter` form so every step is
    definitionally aligned. -/
private noncomputable def groupByDFPrivFreshCoreScript
    {Γ : List CoreTy} {env env' : Env Γ}
    {base : ℕ} (coreInv : SourceAlignInv env env' base)
    (i : ℕ) (df df' : PrivDataFrame)
    (hu : df.unit = .row) (hu' : df'.unit = .row) :
    (targets : List RawValue) →
    List.Forall₂ (BoundRel .privDataFrame)
      (groupByDFPrivOutputs i df base targets)
      (groupByDFPrivOutputs i df' base targets) →
    AlignmentEvidence env env' base
      (groupByDFPrivCounter targets base)
      (.list .privDataFrame)
      (groupByDFPrivOutputs i df base targets)
      (groupByDFPrivOutputs i df' base targets)
  | [], _ => alignListNilCore
  | _t :: rest, hbnd => by
      have hheadUpdate : AlignmentEvidence env env' base (base + 1)
          .privDataFrame
          (groupByDFPrivOutput i df base _t)
          (groupByDFPrivOutput i df' base _t) := by
        refine alignFresh coreInv .privDataFrame base
          rfl rfl (Nat.le_refl _) (Nat.lt_succ_self base) ?_ ?_
          (fun _hfin => ?_)
        · simp [RecordCap.metricSpec,
            groupByDFPrivOutput, hu]
        · simp [RecordCap.metricSpec,
            groupByDFPrivOutput, hu]
        · -- hdist: head BoundRel gives the LCS distance on the filtered rows.
          have hb : BoundRel .privDataFrame
              (groupByDFPrivOutput i df base _t)
              (groupByDFPrivOutput i df' base _t) := by
            cases hbnd with | cons h _ => exact h
          have h := RecordCap.boundRel_records_dist RecordCap.privDataFrame hb
            trivial
          have hu_out : (groupByDFPrivOutput i df base _t).unit = .row := by
            simpa [groupByDFPrivOutput] using hu
          have hkind : RecordCap.privDataFrame.metricSpec
              (groupByDFPrivOutput i df base _t) = RecordMetricSpec.lcs := by
            simp [RecordCap.metricSpec, hu_out]
          rw [RecordCap.recordMetric_privDataFrame_row _ hu_out] at h
          show (RecordCap.privDataFrame.metricSpec
            (groupByDFPrivOutput i df base _t)).metric.dist _ _ ≤ _
          rw [hkind]
          exact h
      refine alignListConsCore ?_ ?_ hheadUpdate
        (groupByDFPrivFreshCoreScript (coreInv.weaken (Nat.le_succ base))
          i df df' hu hu' rest ?_)
      · cases hbnd with | cons h _ => exact h
      · cases hbnd with | cons _ h => exact h
      · cases hbnd with | cons _ h => exact h

/-- Update script for the groupBy partition list at the public
    `base + targets.length` counter. -/
private noncomputable def groupByDFPrivFreshListScript
    {Γ : List CoreTy} {env env' : Env Γ}
    (i : ℕ) (df df' : PrivDataFrame)
    (hu : df.unit = .row) (hu' : df'.unit = .row)
    (targets : List RawValue)
    {base : ℕ} (coreInv : SourceAlignInv env env' base)
    (hbnd : List.Forall₂ (BoundRel .privDataFrame)
      (groupByDFPrivOutputs i df base targets)
      (groupByDFPrivOutputs i df' base targets)) :
    AlignmentEvidence env env' base (base + targets.length)
      (.list .privDataFrame)
      (groupByDFPrivOutputs i df base targets)
      (groupByDFPrivOutputs i df' base targets) :=
  (groupByDFPrivCounter_eq_add_length targets base) ▸
    groupByDFPrivFreshCoreScript coreInv i df df' hu hu' targets hbnd

def groupByColumnDataFrameRuleSound :
    RuleSoundness groupByColumnDataFrameImpl :=
  .ofBoundLocalAlign
    (counter_sound := by
      intro env c
      dsimp only [groupByColumnDataFrameImpl, RuleImpl]
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp
      | row =>
          cases hT : (env.lookup .here).domain.categoricalAt
                       (env.lookup (.there .here) : ℕ) with
          | some targets => simp
          | none => simp)
    (control_sound := by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨_, hdom, _, _, hu₁, _⟩ := hctrl.lookup .here
    have hpub_i : (env.lookup (.there .here) : ℕ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    refine ⟨?_, ?_⟩
    · dsimp only [groupByColumnDataFrameImpl, RuleImpl]
      cases hu_v : (env.lookup .here).unit with
      | user k mf =>
          have hu_v' : (env'.lookup .here).unit = .user k mf := hu₁ ▸ hu_v
          simp [ hu_v']
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := hu₁ ▸ hu_v
          cases hT : (env.lookup .here).domain.categoricalAt
                       (env.lookup (.there .here) : ℕ) with
          | some targets =>
              have hT' : (env'.lookup .here).domain.categoricalAt
                          (env'.lookup (.there .here) : ℕ) = some targets := by
                rw [← hpub_i, ← hdom]; exact hT
              simp [ hu_v',  hT']
          | none =>
              have hT' : (env'.lookup .here).domain.categoricalAt
                          (env'.lookup (.there .here) : ℕ) = none := by
                rw [← hpub_i, ← hdom]; exact hT
              simp [ hu_v',  hT']
    · dsimp only [groupByColumnDataFrameImpl, RuleImpl]
      cases hu_v : (env.lookup .here).unit with
      | user k mf =>
          have hu_v' : (env'.lookup .here).unit = .user k mf := hu₁ ▸ hu_v
          simp [ResultControlRel,  hu_v']
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := hu₁ ▸ hu_v
          simp only [ResultControlRel,  hu_v', hdom, hpub_i]
          cases hT : (env'.lookup .here).domain.categoricalAt
                       (env'.lookup (.there .here) : ℕ) with
          | some targets =>
              simp [ ← groupByDFPrivOutputs_eq_mapIdx]
              exact groupByDFPrivListControl (env'.lookup (.there .here))
                (env.lookup .here) (env'.lookup .here)
                (hctrl.lookup .here) c targets
          | none => simp )
    (metadata_sound := by
    intro env w c c' envVal h_apply
    apply MetadataValid.mk
    · -- shape
      dsimp only [groupByColumnDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          cases hT : (env.lookup .here).domain.categoricalAt
                       (env.lookup (.there .here) : ℕ) with
          | some targets =>
              simp [hu_v, hT] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              rw [← groupByDFPrivOutputs_eq_mapIdx]
              exact groupByDFPrivListShape (env.lookup (.there .here))
                (env.lookup .here) (envVal.metadata .here).shape c targets
          | none => simp [hu_v, hT] at h_apply
    · -- domain
      have hdomFn : ∀ {ty : CoreTy} (ref : Ref _ ty), MetadataComponent.DomainValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).domain
      dsimp only [groupByColumnDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          cases hT : (env.lookup .here).domain.categoricalAt
                       (env.lookup (.there .here) : ℕ) with
          | some targets =>
              simp [hu_v, hT] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              rw [← groupByDFPrivOutputs_eq_mapIdx]
              exact groupByDFPrivListDomain (env.lookup (.there .here))
                (env.lookup .here) (hdomFn .here) c targets
          | none => simp [hu_v, hT] at h_apply
    · -- size
      have hsz : MetadataComponent.SizeValid .privDataFrame (env.lookup .here) := (envVal.metadata .here).size
      dsimp only [groupByColumnDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          cases hT : (env.lookup .here).domain.categoricalAt
                       (env.lookup (.there .here) : ℕ) with
          | some targets =>
              simp [hu_v, hT] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              rw [← groupByDFPrivOutputs_eq_mapIdx]
              exact groupByDFPrivListSize (env.lookup (.there .here))
                (env.lookup .here) hsz hu_v c targets
          | none => simp [hu_v, hT] at h_apply
    · -- finite: each partition's rows filter the input rows.
      dsimp only [groupByColumnDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          cases hT : (env.lookup .here).domain.categoricalAt
                       (env.lookup (.there .here) : ℕ) with
          | some targets =>
              simp [hu_v, hT] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              rw [← groupByDFPrivOutputs_eq_mapIdx]
              exact groupByDFPrivListFinite (env.lookup (.there .here))
                (env.lookup .here) ((envVal.metadata .here).finite) c targets
          | none => simp [hu_v, hT] at h_apply
    · -- provenance
      dsimp only [groupByColumnDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          cases hT : (env.lookup .here).domain.categoricalAt
                       (env.lookup (.there .here) : ℕ) with
          | some targets =>
              simp [hu_v, hT] at h_apply
              obtain ⟨hw, _⟩ := h_apply
              subst hw
              have hAllTrue :
                  ∀ xs : List PrivDataFrame,
                    MetadataComponent.ProvenanceValid.listForall
                      (fun _ : PrivDataFrame => True) xs := by
                intro xs
                induction xs with
                | nil =>
                    simp [MetadataComponent.ProvenanceValid.listForall]
                | cons _ rest ih =>
                    simp [MetadataComponent.ProvenanceValid.listForall, ih]
              exact hAllTrue _
          | none => simp [hu_v, hT] at h_apply)
    (sound := by
      intro env env' w w' c c' hinv hrun hrun' _hctrlOut
      have hctrl := hinv.control
      have h₁ := hrun
      have h₂ := hrun'
      obtain ⟨_, hdom, hbound_eq, _, hu₁, _⟩ := hctrl.lookup .here
      have hpub_i : (env.lookup (.there .here) : ℕ)
          = env'.lookup (.there .here) := hctrl.lookup (.there .here)
      dsimp only [groupByColumnDataFrameImpl, RuleImpl] at h₁ h₂
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h₁
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := hu₁ ▸ hu_v
          cases hT : (env.lookup .here).domain.categoricalAt
                       (env.lookup (.there .here) : ℕ) with
          | none => simp [hu_v, hT] at h₁
          | some targets =>
              have hT' : (env'.lookup .here).domain.categoricalAt
                          (env'.lookup (.there .here) : ℕ) = some targets := by
                rw [← hpub_i, ← hdom]; exact hT
              simp [hu_v, hT] at h₁
              simp [hu_v', hT'] at h₂
              obtain ⟨hw, hc⟩ := h₁; obtain ⟨hw', hc'⟩ := h₂
              cases hw; cases hc; cases hw'; cases hc'
              obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
              rw [hu_v] at hdist
              change Metric.lcs.dist (env.lookup .here).value.rows
                                     (env'.lookup .here).value.rows
                ≤ (env.lookup .here).bound at hdist
              -- One Forall₂ construction serves both the BoundRel and the
              -- per-target fresh list update.
              have hbnd_list := groupByDFPrivListBoundStrict
                (env.lookup (.there .here))
                (env.lookup .here) (env'.lookup .here)
                hu_v hu_v' hbound_eq hdist c targets
              refine ⟨?_, ?_⟩
              · show List.Forall₂ _ _ _
                rw [← hpub_i, ← groupByDFPrivOutputs_eq_mapIdx,
                    ← groupByDFPrivOutputs_eq_mapIdx]
                exact hbnd_list
              · intro _hmono
                rw [← hpub_i, ← groupByDFPrivOutputs_eq_mapIdx,
                    ← groupByDFPrivOutputs_eq_mapIdx]
                exact (groupByDFPrivFreshListScript (env.lookup (.there .here))
                  (env.lookup .here) (env'.lookup .here) hu_v hu_v'
                  targets hinv.sourceAlign hbnd_list))


end PrivJail
