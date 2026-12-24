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

import PrivJail.RecordSequence
import PrivJail.Alignment.Source
import PrivJail.Alignment.Factor
import PrivJail.Alignment.Cluster
import Mathlib.Data.List.Forall2

/-! # Alignment / Semantics — registry extensions

`SourceAlignRegistry` / `SourceAlignInv` extension lemmas consumed by
the update-script interpreter
(`OutputSourceUpdate.toSourceAlignInv`):

* `SourceAlignRegistry.extend_sem_provenance` / `_2View` /
  `freshViewSidecar` / `extendPatchCore` — metric-free registry
  extensions for the script's side-car constructors;
* `OutputLeafPatch.SimpleTop` — the patch shapes `patchCore` accepts;
* `SourceAlignInv.cons*` — the per-constructor invariant extensions
  pairing each registry extension with the new head's
  `MemberSourceEvidence` (vacuous for `bound = none` heads). -/

namespace PrivJail



/-- **Unary Series view-sidecar registry extension**: extends the
    metric-free `SourceAlignRegistry` with a new entry derived from a
    `SourceMapFactor`, without requiring a strong `OutputLeafPatch`.

    The cluster table is unchanged, align bounds are widened through
    `hle`, and the new head delegates old-env queries through `.there`.
    The caller supplies the records-view bridge because a factor's
    source-map view is not necessarily definitionally equal to the
    output records. -/
noncomputable def SourceAlignRegistry.extend_sem_provenance
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {ty : CoreTy} {w w' : CoreTy.denote ty}
    (coreInv : SourceAlignRegistry env env' c)
    (hle : c ≤ c')
    (records : OutputRecordsViewProvenance env env' w w') :
    SourceAlignRegistry (.cons w env) (.cons w' env') c' where
  -- No fresh cluster source registered (provenance-only path); cluster
  -- table unchanged, just lifted to the cons-extended env (definitionally
  -- the same `ℕ → Option ClusterSource` map).
  cluster := coreInv.cluster
  alignLtRef := fun {_leafTy} rref cap {_leaf} hp => by
    obtain ⟨rootTy, ref, path⟩ := rref
    cases ref with
    | here =>
        cases path with
        | fst _ => exact (nomatch records.capOut)
        | snd _ => exact (nomatch records.capOut)
        | listIdx _ _ => exact (nomatch records.capOut)
        | self =>
            have hw : w = _leaf := by
              simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hp
            obtain rfl : cap = records.capOut := RecordCap.unique _ _
            rw [← hw, records.h_align]
            exact Nat.lt_of_lt_of_le
              (coreInv.alignLtRef records.rrefIn records.capIn
                records.h_lookup) hle
    | there r =>
        have hp' : (RecordRef.mk rootTy r path).lookup? env = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact Nat.lt_of_lt_of_le
          (coreInv.alignLtRef ⟨rootTy, r, path⟩ cap hp') hle
  alignLtRef' := fun {_leafTy} rref cap {_leaf} hp => by
    obtain ⟨rootTy, ref, path⟩ := rref
    cases ref with
    | here =>
        cases path with
        | fst _ => exact (nomatch records.capOut)
        | snd _ => exact (nomatch records.capOut)
        | listIdx _ _ => exact (nomatch records.capOut)
        | self =>
            have hw : w' = _leaf := by
              simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hp
            obtain rfl : cap = records.capOut := RecordCap.unique _ _
            rw [← hw, records.h_align']
            exact Nat.lt_of_lt_of_le
              (coreInv.alignLtRef' records.rrefIn records.capIn
                records.h_lookup') hle
    | there r =>
        have hp' : (RecordRef.mk rootTy r path).lookup? env' = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact Nat.lt_of_lt_of_le
          (coreInv.alignLtRef' ⟨rootTy, r, path⟩ cap hp') hle
  -- Register a factor when the mode supplies one, keyed by output
  -- align (`records.capOut.align w`). Otherwise delegate to existing entries
  -- lifted via `.weaken`.

/-- Extend the registry with binary view provenance. The `.here` arm uses
    `RecordCap.unique` to identify the new head's capability with the
    provenance output capability. -/
noncomputable def SourceAlignRegistry.extend_sem_provenance2View
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {ty : CoreTy} {w w' : ty.denote}
    (coreInv : SourceAlignRegistry env env' c)
    (hle : c ≤ c')
    (z : OutputZip2ViewProvenance env env' w w') :
    SourceAlignRegistry (.cons w env) (.cons w' env') c' where
  cluster := coreInv.cluster
  alignLtRef := fun {_leafTy} rref cap {_leaf} hp => by
    obtain ⟨rootTy, ref, path⟩ := rref
    cases ref with
    | here =>
        cases path with
        | self =>
            have hw : w = _leaf := by
              simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hp
            obtain rfl : cap = z.capOut := RecordCap.unique _ _
            rw [← hw, z.h_align]
            exact Nat.lt_of_lt_of_le
              (coreInv.alignLtRef (RecordRef.ofRef z.refIn₁) z.capIn₁ rfl) hle
        | fst _ => exact (nomatch z.capOut)
        | snd _ => exact (nomatch z.capOut)
        | listIdx _ _ => exact (nomatch z.capOut)
    | there r =>
        have hp' : (RecordRef.mk rootTy r path).lookup? env = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact Nat.lt_of_lt_of_le
          (coreInv.alignLtRef ⟨rootTy, r, path⟩ cap hp') hle
  alignLtRef' := fun {_leafTy} rref cap {_leaf} hp => by
    obtain ⟨rootTy, ref, path⟩ := rref
    cases ref with
    | here =>
        cases path with
        | self =>
            have hw : w' = _leaf := by
              simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hp
            obtain rfl : cap = z.capOut := RecordCap.unique _ _
            rw [← hw, z.h_align']
            exact Nat.lt_of_lt_of_le
              (coreInv.alignLtRef' (RecordRef.ofRef z.refIn₁) z.capIn₁ rfl) hle
        | fst _ => exact (nomatch z.capOut)
        | snd _ => exact (nomatch z.capOut)
        | listIdx _ _ => exact (nomatch z.capOut)
    | there r =>
        have hp' : (RecordRef.mk rootTy r path).lookup? env' = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact Nat.lt_of_lt_of_le
          (coreInv.alignLtRef' ⟨rootTy, r, path⟩ cap hp') hle

/-- **Core fresh-source sidecar extension**: the metric-free part of
    `fromFreshSidecarSeries`. Registers a fresh cluster source at the
    output's fresh align id; `.there` delegations transport via
    `if_neg` because base align ids are `< c ≤ cfresh`. No
    nonexpansiveness or LCS-domination obligations live at this layer. -/
noncomputable def SourceAlignRegistry.freshViewSidecar
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {ty : CoreTy} {w w' : ty.denote}
    (oldInv : SourceAlignRegistry env env' c)
    (capOut : RecordCap ty)
    (cfresh : ℕ) (src : ClusterSource)
    (proj : src.σ → capOut.impl.Row)
    (h_align : capOut.align w = cfresh)
    (h_align' : capOut.align w' = cfresh)
    (h_fresh : c ≤ cfresh)
    (h_step : cfresh < c')
    (h_records : capOut.impl.records w = src.xs.map proj)
    (h_records' : capOut.impl.records w' = src.ys.map proj) :
    SourceAlignRegistry (.cons w env) (.cons w' env') c' where
    cluster := fun a =>
      if a = cfresh then some src else oldInv.cluster a
    alignLtRef := fun {_leafTy} rref cap {_leaf} hp => by
      obtain ⟨rootTy, ref, path⟩ := rref
      cases ref with
      | here =>
          cases path with
          | fst _ => exact (nomatch capOut)
          | snd _ => exact (nomatch capOut)
          | listIdx _ _ => exact (nomatch capOut)
          | self =>
              have hw : w = _leaf := by
                simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?]
                  using hp
              obtain rfl : cap = capOut := RecordCap.unique _ _
              rw [← hw, h_align]
              exact h_step
      | there r =>
          have hp' : (RecordRef.mk rootTy r path).lookup? env = some _leaf := by
            simpa [RecordRef.lookup?, Env.lookup] using hp
          exact Nat.lt_of_lt_of_le
            (oldInv.alignLtRef ⟨rootTy, r, path⟩ cap hp')
            (Nat.le_of_lt (Nat.lt_of_le_of_lt h_fresh h_step))
    alignLtRef' := fun {_leafTy} rref cap {_leaf} hp => by
      obtain ⟨rootTy, ref, path⟩ := rref
      cases ref with
      | here =>
          cases path with
          | fst _ => exact (nomatch capOut)
          | snd _ => exact (nomatch capOut)
          | listIdx _ _ => exact (nomatch capOut)
          | self =>
              have hw : w' = _leaf := by
                simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?]
                  using hp
              obtain rfl : cap = capOut := RecordCap.unique _ _
              rw [← hw, h_align']
              exact h_step
      | there r =>
          have hp' : (RecordRef.mk rootTy r path).lookup? env' = some _leaf := by
            simpa [RecordRef.lookup?, Env.lookup] using hp
          exact Nat.lt_of_lt_of_le
            (oldInv.alignLtRef' ⟨rootTy, r, path⟩ cap hp')
            (Nat.le_of_lt (Nat.lt_of_le_of_lt h_fresh h_step))


/-! ### `SourceAlignInv` per-constructor extensions

Each helper pairs the `SourceAlignRegistry` extension with the new
head's `MemberSourceEvidence`. Bound-none heads register vacuously;
LCS map/zip heads rebuild evidence from the input member's own gated
clauses (`lcsDist_map_le` + σ-level LCS domination + bound
monotonicity); fresh heads use the canonical self source. -/

/-- `extend_sem_provenance` keeps the cluster table unchanged. -/
@[simp] theorem SourceAlignRegistry.extend_sem_provenance_cluster
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {ty : CoreTy} {w w' : CoreTy.denote ty}
    (coreInv : SourceAlignRegistry env env' c)
    (hle : c ≤ c')
    (records : OutputRecordsViewProvenance env env' w w') :
    (SourceAlignRegistry.extend_sem_provenance coreInv hle
      records).cluster = coreInv.cluster := rfl

/-- `extend_sem_provenance2View` keeps the cluster table unchanged. -/
@[simp] theorem SourceAlignRegistry.extend_sem_provenance2View_cluster
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {ty : CoreTy} {w w' : ty.denote}
    (coreInv : SourceAlignRegistry env env' c)
    (hle : c ≤ c')
    (z : OutputZip2ViewProvenance env env' w w') :
    (SourceAlignRegistry.extend_sem_provenance2View coreInv hle
      z).cluster = coreInv.cluster := rfl

/-- `freshViewSidecar` overlays the cluster table at `cfresh`. -/
@[simp] theorem SourceAlignRegistry.freshViewSidecar_cluster
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {ty : CoreTy} {w w' : ty.denote}
    (oldInv : SourceAlignRegistry env env' c)
    (capOut : RecordCap ty) (cfresh : ℕ) (src : ClusterSource)
    (h_step : cfresh < c')
    (proj : src.σ → capOut.impl.Row)
    (h_align : capOut.align w = cfresh)
    (h_align' : capOut.align w' = cfresh)
    (h_fresh : c ≤ cfresh)
    (h_records : capOut.impl.records w = src.xs.map proj)
    (h_records' : capOut.impl.records w' = src.ys.map proj) :
    (oldInv.freshViewSidecar capOut cfresh src proj h_align h_align'
        h_fresh h_step h_records h_records').cluster
      = fun a => if a = cfresh then some src else oldInv.cluster a := rfl

namespace SourceAlignInv

/-- General (leaf-typed) view side-car extension: the central
    representation of a same-length row-wise derivation. The new
    member's gated evidence is rebuilt from the input member's clauses
    through the mode's kind/bound/nonexp materials. -/
noncomputable def consViewSidecar
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {ty : CoreTy} {w w' : ty.denote}
    (inv : SourceAlignInv env env' c)
    (hle : c ≤ c')
    (records : OutputRecordsViewProvenance env env' w w')
    (mode : ViewMetricMode records.capIn records.inLeaf records.capOut
      records.translator w) :
    SourceAlignInv (.cons w env) (.cons w' env') c' :=
  { core := SourceAlignRegistry.extend_sem_provenance inv.core hle
      records
    memberMetric := MemberSourceEvidence.consOf inv.memberMetric
      (fun {_} _ _ {_} _ => rfl)
      (by
        intro leafTy p cap leaf leaf' hl hl'
        cases p with
        | fst _ => exact (nomatch records.capOut)
        | snd _ => exact (nomatch records.capOut)
        | listIdx _ _ => exact (nomatch records.capOut)
        | self =>
            obtain rfl : w = leaf := by
              simpa [RecordPath.apply?] using hl
            obtain rfl : w' = leaf' := by
              simpa [RecordPath.apply?] using hl'
            obtain ⟨leafTyIn, rrefIn, capIn, inLeaf, inLeaf', h_lookup,
              h_lookup', capOut, translator, h_align, h_align',
              h_records, h_records'⟩ := records
            obtain rfl : cap = capOut := RecordCap.unique _ _
            obtain ⟨src, hcl, projIn, hxIn, hyIn, hcohIn, hmetaIn,
              hmetIn⟩ :=
              inv.memberMetric rrefIn capIn h_lookup h_lookup'
            obtain ⟨ValidIn, hvalidIn, hvalidIn', hcohIn⟩ := hcohIn
            refine ⟨src, ?_, fun s => translator (projIn s), ?_, ?_, ?_, ?_, ?_⟩
            · rw [h_align]; exact hcl
            · rw [h_records, hxIn, List.map_map]; rfl
            · rw [h_records', hyIn, List.map_map]; rfl
            · cases mode with
              | noSourceBound _ h_userMap_tr _ =>
                  exact ⟨ValidIn, hvalidIn, hvalidIn',
                    h_userMap_tr src.metricSpec projIn ValidIn hcohIn⟩
              | preserving _ _ _ _ h_userMap_tr _ =>
                  exact ⟨ValidIn, hvalidIn, hvalidIn',
                    h_userMap_tr src.metricSpec projIn ValidIn hcohIn⟩
              | scaledLcsMap _ _ h_mode_out _ _ _ =>
                  refine ⟨ValidIn, hvalidIn, hvalidIn', ?_⟩
                  unfold RecordMetricSpec.UserMapCoherentOn
                  rw [(cap.metricSpec w).userGrouping?_eq_none_of_mode_lcs
                    h_mode_out]
                  trivial
              | userMap _ _ _ _ h_userMap_tr _ =>
                  exact ⟨ValidIn, hvalidIn, hvalidIn',
                    h_userMap_tr src.metricSpec projIn ValidIn hcohIn⟩
            · cases mode with
              | noSourceBound _ _ h_userMetadata_tr =>
                  exact h_userMetadata_tr src.metricSpec hmetaIn
              | preserving _ _ _ _ _ h_userMetadata_tr =>
                  exact h_userMetadata_tr src.metricSpec hmetaIn
              | scaledLcsMap _ _ h_mode_out _ _ _ =>
                  unfold RecordMetricSpec.UserMetadataCoherent
                  rw [(cap.metricSpec w).userGrouping?_eq_none_of_mode_lcs
                    h_mode_out]
                  trivial
              | userMap _ _ _ _ _ h_userMetadata_tr =>
                  exact h_userMetadata_tr src.metricSpec hmetaIn
            · intro hfin_w
              cases mode with
              | noSourceBound h _ _ => exact absurd hfin_w h
              | preserving h_kind h_fin_in h_bound h_netr _ _ =>
                  let hmIn := hmetIn (h_fin_in hfin_w)
                  cases hmIn with
                  | sameKind hsm =>
                      apply MemberFiniteEvidence.ofSameKind
                      · exact hsm.sameKind.trans h_kind
                      · exact hsm.sourceBound.trans h_bound
                      · intro as bs
                        have e₁ : as.map (fun s => translator (projIn s))
                            = (as.map projIn).map translator := by
                          rw [List.map_map]; rfl
                        have e₂ : bs.map (fun s => translator (projIn s))
                          = (bs.map projIn).map translator := by
                          rw [List.map_map]; rfl
                        rw [e₁, e₂]
                        exact Nat.le_trans (h_netr _ _) (hsm.nonexp as bs)
                  | scaledLcs scale hs =>
                      apply MemberFiniteEvidence.scaledLcs scale
                      refine
                        { consumerKind := ?_
                          scale_eq := hs.scale_eq
                          sourceBound := hs.sourceBound.trans h_bound
                          nonexp := ?_ }
                      · rw [← h_kind]
                        exact hs.consumerKind
                      · intro as bs hvalid_as hvalid_bs
                        have e₁ : as.map (fun s => translator (projIn s))
                            = (as.map projIn).map translator := by
                          rw [List.map_map]; rfl
                        have e₂ : bs.map (fun s => translator (projIn s))
                            = (bs.map projIn).map translator := by
                          rw [List.map_map]; rfl
                        rw [e₁, e₂]
                        exact Nat.le_trans (h_netr _ _)
                          (hs.nonexp as bs hvalid_as hvalid_bs)
                  | userMap hu =>
                      exact MemberFiniteEvidence.userMap
                        { consumerMode := h_kind.symm.trans hu.consumerMode
                          sourceBound := hu.sourceBound.trans h_bound }
                  | conditionalUser hu =>
                      apply MemberFiniteEvidence.conditionalUser
                      refine
                        { consumerMode := h_kind.symm.trans hu.consumerMode
                          sourceBound := hu.sourceBound.trans h_bound
                          conditional := ?_ }
                      obtain ⟨Valid, hvalid, hne⟩ := hu.conditional
                      refine ⟨Valid, hvalid, ?_⟩
                      intro as bs hvalid_as hvalid_bs
                      have e₁ : as.map (fun s => translator (projIn s)) =
                          (as.map projIn).map translator := by
                        rw [List.map_map]
                        rfl
                      have e₂ : bs.map (fun s => translator (projIn s)) =
                          (bs.map projIn).map translator := by
                        rw [List.map_map]
                        rfl
                      rw [e₁, e₂]
                      exact Nat.le_trans (h_netr _ _)
                        (hne as bs hvalid_as hvalid_bs)
              | scaledLcsMap scale h_kind_in_ne_lcs h_kind_out h_fin_in
                  h_bound h_scale =>
                  let hmIn := hmetIn (h_fin_in hfin_w)
                  cases hmIn with
                  | scaledLcs _ hs =>
                      exact False.elim (h_kind_in_ne_lcs hs.consumerKind)
                  | userMap hu =>
                      apply MemberFiniteEvidence.scaledLcs scale
                      have hscale : src.metricSpec.scale? = some scale :=
                        h_scale src.metricSpec hmetaIn
                      refine
                        { consumerKind := h_kind_out
                          scale_eq := hscale
                          sourceBound := ?_
                          nonexp := ?_ }
                      · exact Nat.le_trans
                          (Nat.mul_le_mul_left scale hu.sourceBound) h_bound
                      · intro as bs hvalid_as hvalid_bs
                        rw [RecordCap.recordMetric_eq_lcs_of_mode _ _ h_kind_out]
                        exact Nat.le_trans
                          (lcsDist_map_le (fun s => translator (projIn s))
                            as bs)
                          (src.metricSpec.lcs_dist_le_scale_metric_of_scale
                            hscale hvalid_as hvalid_bs)
                  | conditionalUser hu =>
                      apply MemberFiniteEvidence.scaledLcs scale
                      have hscale : src.metricSpec.scale? = some scale :=
                        h_scale src.metricSpec hmetaIn
                      refine
                        { consumerKind := h_kind_out
                          scale_eq := hscale
                          sourceBound := ?_
                          nonexp := ?_ }
                      · exact Nat.le_trans
                          (Nat.mul_le_mul_left scale hu.sourceBound) h_bound
                      · intro as bs hvalid_as hvalid_bs
                        rw [RecordCap.recordMetric_eq_lcs_of_mode _ _ h_kind_out]
                        exact Nat.le_trans
                          (lcsDist_map_le (fun s => translator (projIn s))
                            as bs)
                          (src.metricSpec.lcs_dist_le_scale_metric_of_scale
                            hscale hvalid_as hvalid_bs)
                  | sameKind hsm =>
                      apply MemberFiniteEvidence.scaledLcs scale
                      have hscale : src.metricSpec.scale? = some scale :=
                        h_scale src.metricSpec hmetaIn
                      refine
                        { consumerKind := h_kind_out
                          scale_eq := hscale
                          sourceBound := ?_
                          nonexp := ?_ }
                      · exact Nat.le_trans
                          (Nat.mul_le_mul_left scale hsm.sourceBound) h_bound
                      · intro as bs hvalid_as hvalid_bs
                        rw [RecordCap.recordMetric_eq_lcs_of_mode _ _ h_kind_out]
                        exact Nat.le_trans
                          (lcsDist_map_le (fun s => translator (projIn s))
                            as bs)
                          (src.metricSpec.lcs_dist_le_scale_metric_of_scale
                            hscale hvalid_as hvalid_bs)
              | userMap h_mode_in h_mode_out h_fin_in h_bound _ _ =>
                  let hmIn := (hmetIn (h_fin_in hfin_w)).toUserMap h_mode_in
                  exact MemberFiniteEvidence.userMap
                    { consumerMode := h_mode_out
                      sourceBound := hmIn.sourceBound.trans h_bound }
      ) }

/-- Register a validity-conditioned `conditionalUser` member while preserving
    the input's canonical alignment/source. This paired interpreter is
    separate from `consViewSidecar` because correctness of a typed/defaulting
    accessor is established from both endpoint values, not from public
    one-run metadata alone. -/
noncomputable def consConditionalUserViewSidecar
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {ty : CoreTy} {w w' : ty.denote}
    (inv : SourceAlignInv env env' c)
    (hle : c ≤ c')
    (records : OutputRecordsViewProvenance env env' w w')
    (mode : ConditionalUserViewMetricMode records) :
    SourceAlignInv (.cons w env) (.cons w' env') c' :=
  { core := SourceAlignRegistry.extend_sem_provenance inv.core hle records
    memberMetric := MemberSourceEvidence.consOf inv.memberMetric
      (fun {_} _ _ {_} _ => rfl)
      (by
        intro leafTy p cap leaf leaf' hl hl'
        cases p with
        | fst _ => exact (nomatch records.capOut)
        | snd _ => exact (nomatch records.capOut)
        | listIdx _ _ => exact (nomatch records.capOut)
        | self =>
            obtain rfl : w = leaf := by
              simpa [RecordPath.apply?] using hl
            obtain rfl : w' = leaf' := by
              simpa [RecordPath.apply?] using hl'
            obtain ⟨leafTyIn, rrefIn, capIn, inLeaf, inLeaf', h_lookup,
              h_lookup', capOut, translator, h_align, h_align',
              h_records, h_records'⟩ := records
            obtain rfl : cap = capOut := RecordCap.unique _ _
            obtain ⟨src, hcl, projIn, hxIn, hyIn, hcohIn, hmetaIn,
              hmetIn⟩ :=
              inv.memberMetric rrefIn capIn h_lookup h_lookup'
            obtain ⟨ValidIn, hvalidIn, hvalidIn', hcohIn⟩ := hcohIn
            let ValidOut : src.σ → Prop :=
              fun s => ValidIn s ∧ mode.ValidRow (projIn s)
            refine ⟨src, ?_, fun s => translator (projIn s), ?_, ?_, ?_, ?_, ?_⟩
            · rw [h_align]
              exact hcl
            · rw [h_records, hxIn, List.map_map]
              rfl
            · rw [h_records', hyIn, List.map_map]
              rfl
            · refine ⟨ValidOut, ?_, ?_, ?_⟩
              · intro s hs
                exact ⟨hvalidIn s hs, mode.validLeft (projIn s) (by
                  rw [hxIn]
                  exact List.mem_map_of_mem hs)⟩
              · intro s hs
                exact ⟨hvalidIn' s hs, mode.validRight (projIn s) (by
                  rw [hyIn]
                  exact List.mem_map_of_mem hs)⟩
              · simpa [ValidOut, Function.comp_def] using
                  hcohIn.comp mode.userMapOn
            · exact hmetaIn.comp mode.userMetadata
            · intro hfin_w
              let hmIn := (hmetIn (mode.finiteInput hfin_w)).toUserMap
                mode.inputMode
              apply MemberFiniteEvidence.conditionalUser
              refine
                { consumerMode := mode.outputMode
                  sourceBound := hmIn.sourceBound.trans mode.boundMono
                  conditional := ⟨ValidOut, ?_, ?_⟩ }
              · constructor
                · intro s hs
                  exact ⟨hvalidIn s hs, mode.validLeft (projIn s) (by
                    rw [hxIn]
                    exact List.mem_map_of_mem hs)⟩
                · intro s hs
                  exact ⟨hvalidIn' s hs, mode.validRight (projIn s) (by
                    rw [hyIn]
                    exact List.mem_map_of_mem hs)⟩
              · intro as bs hvalid_as hvalid_bs
                have hvalid_as' : ∀ row ∈ as.map projIn, mode.ValidRow row := by
                  intro row hrow
                  obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hrow
                  exact (hvalid_as s hs).2
                have hvalid_bs' : ∀ row ∈ bs.map projIn, mode.ValidRow row := by
                  intro row hrow
                  obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hrow
                  exact (hvalid_bs s hs).2
                calc
                  (cap.recordMetric w).dist
                      (as.map (fun s => translator (projIn s)))
                      (bs.map (fun s => translator (projIn s)))
                      ≤ (capIn.recordMetric inLeaf).dist
                          (as.map projIn) (bs.map projIn) := by
                            simpa [List.map_map, Function.comp_def] using
                              mode.mapNonexp (as.map projIn) (bs.map projIn)
                                hvalid_as' hvalid_bs'
                  _ ≤ src.metricSpec.metric.dist as bs := by
                    cases hgroup : (capIn.metricSpec inLeaf).userGrouping? with
                    | none =>
                        have hmodeLcs : capIn.recordMetricMode inLeaf = .lcs := by
                          simp [RecordCap.recordMetricMode,
                            RecordMetricSpec.mode, hgroup]
                        have hmode := mode.inputMode
                        rw [hmodeLcs] at hmode
                        cases hmode
                    | some grouping =>
                        exact hcohIn.metric_nonexp hgroup
                          (fun row hrow => (hvalid_as row hrow).1)
                          (fun row hrow => (hvalid_bs row hrow).1)
      ) }

/-- Non-record head: both layers extend vacuously. -/
noncomputable def consNonRecord
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {ty : CoreTy} {w w' : ty.denote}
    (inv : SourceAlignInv env env' c)
    (hle : c ≤ c') (hNR : NonRecordTy ty) :
    SourceAlignInv (.cons w env) (.cons w' env') c' :=
  { core :=
      { cluster := inv.cluster
        alignLtRef := fun {_leafTy} rref cap {_leaf} hp => by
          obtain ⟨rootTy, ref, path⟩ := rref
          cases ref with
          | here =>
              exact False.elim ((nonRecord_of_path hNR path).noCap cap)
          | there r =>
              have hp' : (RecordRef.mk rootTy r path).lookup? env
                  = some _leaf := by
                simpa [RecordRef.lookup?, Env.lookup] using hp
              exact Nat.lt_of_lt_of_le
                (inv.alignLtRef ⟨rootTy, r, path⟩ cap hp') hle
        alignLtRef' := fun {_leafTy} rref cap {_leaf} hp => by
          obtain ⟨rootTy, ref, path⟩ := rref
          cases ref with
          | here =>
              exact False.elim ((nonRecord_of_path hNR path).noCap cap)
          | there r =>
              have hp' : (RecordRef.mk rootTy r path).lookup? env'
                  = some _leaf := by
                simpa [RecordRef.lookup?, Env.lookup] using hp
              exact Nat.lt_of_lt_of_le
                (inv.alignLtRef' ⟨rootTy, r, path⟩ cap hp') hle }
    memberMetric := MemberSourceEvidence.consOf inv.memberMetric
      (fun {_} _ _ {_} _ => rfl)
      (fun {_} p cap {_ _} _ _ => by
        exact False.elim ((nonRecord_of_path hNR p).noCap cap)) }

/-- Extend source alignment with a binary records view. The `lcsZip` arm uses
    its explicit output-mode evidence to identify the output metric as LCS. -/
noncomputable def consZip2ViewSidecar
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {ty : CoreTy} {w w' : ty.denote}
    (inv : SourceAlignInv env env' c)
    (hle : c ≤ c')
    (z : OutputZip2ViewProvenance env env' w w')
    (mode : Zip2ViewMetricMode z.capIn₁ (env.lookup z.refIn₁)
      z.capIn₂ (env.lookup z.refIn₂) z.capOut z.translator w) :
    SourceAlignInv (.cons w env) (.cons w' env') c' :=
  { core := SourceAlignRegistry.extend_sem_provenance2View inv.core hle
      z
    memberMetric := MemberSourceEvidence.consOf inv.memberMetric
      (fun {_} _ _ {_} _ => rfl)
      (by
        intro leafTy p cap leaf leaf' hl hl'
        cases p with
        | self =>
            obtain rfl : w = leaf := by
              simpa [RecordPath.apply?] using hl
            obtain rfl : w' = leaf' := by
              simpa [RecordPath.apply?] using hl'
            obtain rfl : cap = z.capOut := RecordCap.unique _ _
            obtain ⟨tyIn₁, tyIn₂, refIn₁, refIn₂, capIn₁, capIn₂, capOut,
              translator, h_align, h_align', h_align_in_env, h_records,
              h_records'⟩ := z
            obtain ⟨src₁, hcl₁, proj₁, hx₁, hy₁, hcoh₁, hmeta₁,
              hmet₁⟩ :=
              inv.memberMetric (RecordRef.ofRef refIn₁) capIn₁ rfl rfl
            obtain ⟨src₂, hcl₂, proj₂, hx₂, hy₂, _hcoh₂, _hmeta₂,
              _hmet₂⟩ :=
              inv.memberMetric (RecordRef.ofRef refIn₂) capIn₂ rfl rfl
            have hcl₁' := hcl₁
            rw [h_align_in_env] at hcl₁'
            obtain rfl : src₁ = src₂ := Option.some.inj (hcl₁'.symm.trans hcl₂)
            obtain ⟨Valid₁, hvalid₁, hvalid₁', hcoh₁⟩ := hcoh₁
            refine ⟨src₁, ?_, fun s => translator (proj₁ s) (proj₂ s),
              ?_, ?_, ?_, ?_, ?_⟩
            · rw [h_align]; exact hcl₁
            · rw [h_records, hx₁, hx₂, List.zipWith_map_same]
            · rw [h_records', hy₁, hy₂, List.zipWith_map_same]
            · cases mode with
              | noSourceBound _ h_userMap_tr _ =>
                  exact ⟨Valid₁, hvalid₁, hvalid₁',
                    h_userMap_tr src₁.metricSpec proj₁ proj₂ Valid₁ hcoh₁⟩
              | lcsZip _ h_kind_out _ _ =>
                  refine ⟨Valid₁, hvalid₁, hvalid₁', ?_⟩
                  unfold RecordMetricSpec.UserMapCoherentOn
                  rw [(capOut.metricSpec w).userGrouping?_eq_none_of_mode_lcs
                    h_kind_out]
                  trivial
              | userMap _ _ _ _ h_userMap_tr _ =>
                  exact ⟨Valid₁, hvalid₁, hvalid₁',
                    h_userMap_tr src₁.metricSpec proj₁ proj₂ Valid₁ hcoh₁⟩
            · cases mode with
              | noSourceBound _ _ h_userMetadata_tr =>
                  exact h_userMetadata_tr src₁.metricSpec hmeta₁
              | lcsZip _ h_kind_out _ _ =>
                  unfold RecordMetricSpec.UserMetadataCoherent
                  rw [(capOut.metricSpec w).userGrouping?_eq_none_of_mode_lcs
                    h_kind_out]
                  trivial
              | userMap _ _ _ _ _ h_userMetadata_tr =>
                  exact h_userMetadata_tr src₁.metricSpec hmeta₁
            · intro hfin_w
              cases mode with
              | noSourceBound h _ _ => exact absurd hfin_w h
              | lcsZip h_kind_in1 h_kind_out h_fin_in h_bound =>
                  let hm₁ := hmet₁ (h_fin_in hfin_w)
                  cases hm₁ with
                  | userMap hu =>
                      have hk := hu.consumerMode
                      rw [h_kind_in1] at hk
                      cases hk
                  | conditionalUser hu =>
                      have hk := hu.consumerMode
                      rw [h_kind_in1] at hk
                      cases hk
                  | sameKind hsm =>
                      have hlcs_dom : ∀ as bs : List src₁.σ,
                          (Metric.lcs (α := src₁.σ)).dist as bs ≤
                            src₁.metricSpec.metric.dist as bs :=
                        fun as bs =>
                          src₁.metricSpec.lcs_dist_le_metric_of_mode
                            (hsm.sameKind.trans h_kind_in1) as bs
                      apply MemberFiniteEvidence.ofSameKind
                      · exact hsm.sameKind.trans h_kind_in1 |>.trans
                          h_kind_out.symm
                      · exact hsm.sourceBound.trans h_bound
                      · intro as bs
                        rw [RecordCap.recordMetric_eq_lcs_of_mode _ _ h_kind_out]
                        exact Nat.le_trans (lcsDist_map_le _ as bs)
                          (hlcs_dom as bs)
                  | scaledLcs scale hs₁ =>
                      apply MemberFiniteEvidence.scaledLcs scale
                      refine
                        { consumerKind := h_kind_out
                          scale_eq := hs₁.scale_eq
                          sourceBound := hs₁.sourceBound.trans h_bound
                          nonexp := ?_ }
                      intro as bs hvalid_as hvalid_bs
                      rw [RecordCap.recordMetric_eq_lcs_of_mode _ _ h_kind_out]
                      exact Nat.le_trans (lcsDist_map_le _ as bs)
                        (src₁.metricSpec.lcs_dist_le_scale_metric_of_scale
                          hs₁.scale_eq hvalid_as hvalid_bs)
              | userMap h_mode_in1 h_mode_out h_fin_in h_bound _ _ =>
                  let hm₁ := (hmet₁ (h_fin_in hfin_w)).toUserMap h_mode_in1
                  exact MemberFiniteEvidence.userMap
                    { consumerMode := h_mode_out
                      sourceBound := hm₁.sourceBound.trans h_bound }
        | fst _ => exact (nomatch z.capOut)
        | snd _ => exact (nomatch z.capOut)
        | listIdx _ _ => exact (nomatch z.capOut)) }

/-- Fresh-source side-car extension (canonical self source). -/
noncomputable def consFresh
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {ty : CoreTy} {w w' : ty.denote}
    (inv : SourceAlignInv env env' c)
    (capOut : RecordCap ty) (cfresh : ℕ)
    (h_step : cfresh < c')
    (h_align : capOut.align w = cfresh)
    (h_align' : capOut.align w' = cfresh)
    (h_fresh : c ≤ cfresh)
    (hvalid : (capOut.metricSpec w).Valid (capOut.impl.records w))
    (hvalid' : (capOut.metricSpec w).Valid (capOut.impl.records w'))
    (hdist : capOut.HasSourceBound w →
      (capOut.metricSpec w).metric.dist
        (capOut.impl.records w) (capOut.impl.records w')
        ≤ capOut.impl.bound w) :
    SourceAlignInv (.cons w env) (.cons w' env') c' :=
  { core := inv.core.freshViewSidecar capOut cfresh
      ⟨capOut.impl.Row, capOut.metricSpec w,
        capOut.impl.records w, capOut.impl.records w',
        ⟨hvalid, hvalid'⟩⟩ id
      h_align h_align' h_fresh h_step
      (List.map_id _).symm (List.map_id _).symm
    memberMetric := MemberSourceEvidence.consOf inv.memberMetric
      (fun {_} rref cap {_} hl => by
        simp only [SourceAlignRegistry.freshViewSidecar_cluster]
        exact if_neg (Nat.ne_of_lt (Nat.lt_of_lt_of_le
          (inv.alignLtRef rref cap hl) h_fresh)))
      (by
        intro leafTy p cap leaf leaf' hl hl'
        cases p with
          | self =>
              obtain rfl : w = leaf := by
                simpa [RecordPath.apply?] using hl
              obtain rfl : w' = leaf' := by
                simpa [RecordPath.apply?] using hl'
              obtain rfl : cap = capOut := RecordCap.unique _ _
              refine ⟨⟨cap.impl.Row, cap.metricSpec w,
                  cap.impl.records w, cap.impl.records w',
                  ⟨hvalid, hvalid'⟩⟩, ?_, id,
                (List.map_id _).symm, (List.map_id _).symm, ?_, ?_, ?_⟩
              · simp only [SourceAlignRegistry.freshViewSidecar_cluster]
                rw [if_pos h_align]
              · refine ⟨fun _ => True, ?_, ?_, ?_⟩
                · simp
                · simp
                · exact (RecordMetricSpec.userMapCoherent_id
                    (cap.metricSpec w)).toOn _
              · exact RecordMetricSpec.userMetadataCoherent_id
                  (cap.metricSpec w)
              · intro hfin
                apply MemberFiniteEvidence.ofSameKind
                · rfl
                · exact hdist hfin
                · intro as bs
                  show (cap.recordMetric w).dist (as.map id) (bs.map id)
                    ≤ (cap.metricSpec w).metric.dist as bs
                  simp
          | fst _ => exact (nomatch capOut)
          | snd _ => exact (nomatch capOut)
          | listIdx _ _ => exact (nomatch capOut)) }

end SourceAlignInv

end PrivJail
