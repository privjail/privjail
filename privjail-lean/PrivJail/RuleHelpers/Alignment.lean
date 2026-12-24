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

import PrivJail.RuleInterface

/-! Generic alignment-update constructors used by rule soundness proofs. -/

namespace PrivJail

namespace AlignmentEvidence

/-- Lift a rule-local update through argument lookup. -/
@[inline] noncomputable def viaArgs
    {Γ Δ : List CoreTy} {args : Args Γ Δ} {env env' : Env Γ}
    {c c' : ℕ} {ty : CoreTy} {w w' : ty.denote}
    (script : AlignmentEvidence (args.lookupEnv env) (args.lookupEnv env')
      c c' ty w w') :
    AlignmentEvidence env env' c c' ty w w' :=
  fromOutputSourceUpdate (script.toOutputSourceUpdate.viaArgs args)

end AlignmentEvidence

/-- **Core bundle for non-record outputs**: the metric-free obligation
    for `.pub`-style outputs — vacuous align facts plus a
    `patchCore (.nonRecord _)` update. -/
@[inline] noncomputable def alignNonRecord
    {Γ : List CoreTy} {ty : CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {w w' : ty.denote}
    (hmono : c ≤ c')
    (hNR : NonRecordTy ty := by trivial) :
    AlignmentEvidence env env' c c' ty w w' :=
  AlignmentEvidence.fromOutputSourceUpdate (.nonRecord hmono hNR)

/-- Paired generic records-view update.

It preserves the input alignment while allowing the metric descriptor to
change through an explicit `ViewMetricMode` such as a scaled LCS map or a
user-key remap. -/
@[inline] noncomputable def alignViewSidecar
    {Γ : List CoreTy} {ty_i ty : CoreTy}
    {env env' : Env Γ} {c c' : ℕ}
    (_coreInv : SourceAlignInv env env' c)
    (refIn : Ref Γ ty_i)
    (capIn : RecordCap ty_i) (capOut : RecordCap ty)
    (translator : capIn.impl.Row → capOut.impl.Row)
    {w w' : ty.denote}
    (h_align : capOut.align w = capIn.align (env.lookup refIn))
    (h_align' : capOut.align w' = capIn.align (env'.lookup refIn))
    (h_records : capOut.impl.records w =
      (capIn.impl.records (env.lookup refIn)).map translator)
    (h_records' : capOut.impl.records w' =
      (capIn.impl.records (env'.lookup refIn)).map translator)
    (hle : c ≤ c')
    (mode : ViewMetricMode capIn (env.lookup refIn) capOut translator w) :
    AlignmentEvidence env env' c c' ty w w' :=
  AlignmentEvidence.fromOutputSourceUpdate <|
    .viewSidecar _ hle
      { leafTy := ty_i
        rrefIn := RecordRef.ofRef refIn
        capIn := capIn
        inLeaf := env.lookup refIn
        inLeaf' := env'.lookup refIn
        h_lookup := rfl
        h_lookup' := rfl
        capOut := capOut
        translator := translator
        h_align := h_align
        h_align' := h_align'
        h_records := h_records
        h_records' := h_records' }
      mode

/-- Paired helper for a validity-conditioned `conditionalUser` view.
    Its mode may use DomainValid facts from both executions, while records and
    source registration remain operation-neutral. -/
@[inline] noncomputable def alignUserBatchValuesViewSidecar
    {Γ : List CoreTy} {ty : CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {w w' : ty.denote}
    (_coreInv : SourceAlignInv env env' c)
    (hle : c ≤ c')
    (records : OutputRecordsViewProvenance env env' w w')
    (mode : ConditionalUserViewMetricMode records) :
    AlignmentEvidence env env' c c' ty w w' :=
  AlignmentEvidence.fromOutputSourceUpdate <|
    .conditionalUserViewSidecar _ hle records mode

/-- **Core bundle for preserved (record-preserving) outputs**: align
    facts via the input's `alignLtRef`, update via
    `patchCore (.preserved …)`. Same materials a metric-bearing rule's
    `align_sound` consumes. -/
@[inline] noncomputable def alignPreserved
    {Γ : List CoreTy} {ty_i ty : CoreTy} {env env' : Env Γ} {c c' : ℕ}
    (_coreInv : SourceAlignInv env env' c)
    {w w' : ty.denote}
    (refIn : Ref Γ ty_i)
    (capIn : RecordCap ty_i) (capOut : RecordCap ty)
    (translator : capIn.impl.Row → capOut.impl.Row)
    (h_align : capOut.align w = capIn.align (env.lookup refIn))
    (h_align' : capOut.align w' = capIn.align (env'.lookup refIn))
    (h_records : capOut.impl.records w =
      (capIn.impl.records (env.lookup refIn)).map translator)
    (h_records' : capOut.impl.records w' =
      (capIn.impl.records (env'.lookup refIn)).map translator)
    (h_bound : capIn.bound (env.lookup refIn) ≤ capOut.bound w)
    (h_mode : capIn.recordMetricMode (env.lookup refIn) =
      capOut.recordMetricMode w)
    (h_nonexp_tr : ∀ xs ys : List capIn.impl.Row,
      (capOut.recordMetric w).dist (xs.map translator) (ys.map translator)
        ≤ (capIn.recordMetric (env.lookup refIn)).dist xs ys)
    (h_userMap_tr : ∀ {σ : Type} (kind : RecordMetricSpec σ)
      (proj : σ → capIn.impl.Row) (Valid : σ → Prop),
      kind.UserMapCoherentOn (capIn.metricSpec (env.lookup refIn)) proj Valid →
      kind.UserMapCoherentOn (capOut.metricSpec w)
        (fun s => translator (proj s)) Valid)
    (h_userMetadata_tr : ∀ {σ : Type} (kind : RecordMetricSpec σ),
      kind.UserMetadataCoherent (capIn.metricSpec (env.lookup refIn)) →
      kind.UserMetadataCoherent (capOut.metricSpec w))
    (hle : c ≤ c')
    (_hfin : capIn.HasSourceBound (env.lookup refIn)) :
    AlignmentEvidence env env' c c' ty w w' :=
  let hb_impl : capIn.impl.bound (env.lookup refIn) ≤ capOut.impl.bound w :=
    h_bound
  AlignmentEvidence.fromOutputSourceUpdate <|
    .viewSidecar _ hle
      { leafTy := ty_i
        rrefIn := RecordRef.ofRef refIn
        capIn := capIn
        inLeaf := env.lookup refIn
        inLeaf' := env'.lookup refIn
        h_lookup := rfl
        h_lookup' := rfl
        capOut := capOut
        translator := translator
        h_align := h_align
        h_align' := h_align'
        h_records := h_records
        h_records' := h_records' }
    (.preserving h_mode (fun _ => _hfin) hb_impl h_nonexp_tr
      h_userMap_tr h_userMetadata_tr)

-- Callers with an optional input bound case-split explicitly: finite-bound
-- branches use `alignPreserved`, while unbounded branches preserve only the
-- source sidecar through `alignProvenanceSideCar` or its binary LCS variant.

/-- **Core bundle for fresh-source outputs** (final form): registers
    the degenerate fresh cluster source (source = output records under
    `id`) at a fresh align id via `freshViewSidecar` — view-only, no
    dist facts, no finite-bound witness. -/
@[inline] noncomputable def alignFresh
    {Γ : List CoreTy} {ty : CoreTy} {env env' : Env Γ} {c c' : ℕ}
    (_coreInv : SourceAlignInv env env' c)
    {w w' : ty.denote}
    (cap : RecordCap ty) (cfresh : ℕ)
    (h_align : cap.align w = cfresh) (h_align' : cap.align w' = cfresh)
    (h_fresh : c ≤ cfresh) (h_step : cfresh + 1 ≤ c')
    (hvalid : (cap.metricSpec w).Valid (cap.impl.records w))
    (hvalid' : (cap.metricSpec w).Valid (cap.impl.records w'))
    (hdist : cap.HasSourceBound w →
      (cap.metricSpec w).metric.dist
        (cap.impl.records w) (cap.impl.records w') ≤ cap.impl.bound w) :
    AlignmentEvidence env env' c c' ty w w' :=
  AlignmentEvidence.fromOutputSourceUpdate <|
    .freshViewSidecar _ cap cfresh h_step h_align h_align' h_fresh
      hvalid hvalid' hdist

/-- Sequential pair update for rule-local proofs.

Rule authors should compose local updates with this helper instead of
constructing `OutputSourceUpdate.pairSeqCore` directly. -/
@[inline] noncomputable def alignPairSeqCore
    {Γ : List CoreTy} {env env' : Env Γ} {c c₁ c₂ : ℕ}
    {a b : CoreTy}
    {pv₁ pv₁' : CoreTy.denote a} {pv₂ pv₂' : CoreTy.denote b}
    (hbnd₁ : BoundRel a pv₁ pv₁') (hbnd₂ : BoundRel b pv₂ pv₂')
    (lhs : AlignmentEvidence env env' c c₁ a pv₁ pv₁')
    (rhs : AlignmentEvidence env env' c₁ c₂ b pv₂ pv₂') :
    AlignmentEvidence env env' c c₂ (.pair a b)
      (pv₁, pv₂) (pv₁', pv₂') :=
  AlignmentEvidence.fromOutputSourceUpdate <|
    .pairSeqCore hbnd₁ hbnd₂ lhs.toOutputSourceUpdate rhs.toOutputSourceUpdate

/-- Variable alias update for program-local proofs. -/
@[inline] noncomputable def alignVarAlias
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ}
    {ty : CoreTy} (ref : Ref Γ ty) :
    AlignmentEvidence env env' c c ty (env.lookup ref) (env'.lookup ref) :=
  AlignmentEvidence.fromOutputSourceUpdate (.varAlias ref)

/-- First-projection update for program-local proofs. -/
@[inline] noncomputable def alignFstProjCore
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {a b : CoreTy}
    {pv : CoreTy.denote (.pair a b)} {pv' : CoreTy.denote (.pair a b)}
    (hbnd_pair : BoundRel (.pair a b) pv pv')
    (sub : AlignmentEvidence env env' c c' (.pair a b) pv pv') :
    AlignmentEvidence env env' c c' a pv.1 pv'.1 :=
  AlignmentEvidence.fromOutputSourceUpdate <|
    .fstProjCore hbnd_pair sub.toOutputSourceUpdate

/-- Second-projection update for program-local proofs. -/
@[inline] noncomputable def alignSndProjCore
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {a b : CoreTy}
    {pv : CoreTy.denote (.pair a b)} {pv' : CoreTy.denote (.pair a b)}
    (hbnd_pair : BoundRel (.pair a b) pv pv')
    (sub : AlignmentEvidence env env' c c' (.pair a b) pv pv') :
    AlignmentEvidence env env' c c' b pv.2 pv'.2 :=
  AlignmentEvidence.fromOutputSourceUpdate <|
    .sndProjCore hbnd_pair sub.toOutputSourceUpdate

/-- List-get projection update for program-local proofs. -/
@[inline] noncomputable def alignListGetProjCore
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {a : CoreTy}
    {pvs pvs' : CoreTy.denote (.list a)}
    {pv pv' : CoreTy.denote a} (i : ℕ)
    (hi : pvs[i]? = some pv) (hi' : pvs'[i]? = some pv')
    (hbnd_list : BoundRel (.list a) pvs pvs')
    (sub : AlignmentEvidence env env' c c' (.list a) pvs pvs') :
    AlignmentEvidence env env' c c' a pv pv' :=
  AlignmentEvidence.fromOutputSourceUpdate <|
    .listGetProjCore i hi hi' hbnd_list sub.toOutputSourceUpdate

/-- Empty list update for rule-local proofs. -/
@[inline] noncomputable def alignListNilCore
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ} {a : CoreTy} :
    AlignmentEvidence env env' c c (.list a) [] [] :=
  AlignmentEvidence.fromOutputSourceUpdate .listNilCore

/-- Sequential list-cons update for rule-local proofs. -/
@[inline] noncomputable def alignListConsCore
    {Γ : List CoreTy} {env env' : Env Γ} {c c₁ c₂ : ℕ}
    {a : CoreTy} {x x' : a.denote} {xs xs' : List a.denote}
    (hbnd_head : BoundRel a x x')
    (hbnd_tail : BoundRel (.list a) xs xs')
    (head : AlignmentEvidence env env' c c₁ a x x')
    (tail : AlignmentEvidence env env' c₁ c₂ (.list a) xs xs') :
    AlignmentEvidence env env' c c₂ (.list a) (x :: xs) (x' :: xs') :=
  AlignmentEvidence.fromOutputSourceUpdate <|
    .listConsCore hbnd_head hbnd_tail
      head.toOutputSourceUpdate tail.toOutputSourceUpdate

/-- Let-bind update composition for program-local proofs. -/
@[inline] noncomputable def alignLetBindCore
    {Γ : List CoreTy} {env env' : Env Γ} {c c₁ c₂ : ℕ}
    {tyM : CoreTy} {u u' : tyM.denote}
    {ty : CoreTy} {w w' : ty.denote}
    (hbnd_inner : BoundRel tyM u u')
    (inner : AlignmentEvidence env env' c c₁ tyM u u')
    (body : AlignmentEvidence (.cons u env) (.cons u' env')
      c₁ c₂ ty w w') :
    AlignmentEvidence env env' c c₂ ty w w' :=
  AlignmentEvidence.fromOutputSourceUpdate <|
    .letBindCore hbnd_inner inner.toOutputSourceUpdate body.toOutputSourceUpdate

/-- **Generic binary (zipWith) view side-car helper**: the
    output-cap-generic binary core bundle. Same-align elementwise rules
    and feature-axis concatenation specialize its generalized metric mode
    for their concrete record capabilities. -/
@[inline] noncomputable def alignBinaryViewSidecar
    {Γ : List CoreTy} {ty_i₁ ty_i₂ ty : CoreTy}
    {env env' : Env Γ} {c c' : ℕ}
    (_coreInv : SourceAlignInv env env' c)
    (refIn₁ : Ref Γ ty_i₁) (refIn₂ : Ref Γ ty_i₂)
    (capIn₁ : RecordCap ty_i₁) (capIn₂ : RecordCap ty_i₂)
    (capOut : RecordCap ty)
    (translator : capIn₁.impl.Row → capIn₂.impl.Row → capOut.impl.Row)
    {w w' : ty.denote}
    (h_align : capOut.align w = capIn₁.align (env.lookup refIn₁))
    (h_align' : capOut.align w' = capIn₁.align (env'.lookup refIn₁))
    (h_align_in_env : capIn₁.align (env.lookup refIn₁) =
      capIn₂.align (env.lookup refIn₂))
    (h_records : capOut.impl.records w =
      List.zipWith translator
        (capIn₁.impl.records (env.lookup refIn₁))
        (capIn₂.impl.records (env.lookup refIn₂)))
    (h_records' : capOut.impl.records w' =
      List.zipWith translator
        (capIn₁.impl.records (env'.lookup refIn₁))
        (capIn₂.impl.records (env'.lookup refIn₂)))
    (hle : c ≤ c')
    (mode : Zip2ViewMetricMode capIn₁ (env.lookup refIn₁)
      capIn₂ (env.lookup refIn₂) capOut translator w) :
    AlignmentEvidence env env' c c' ty w w' :=
  AlignmentEvidence.fromOutputSourceUpdate <|
    .binaryViewSidecar _ hle
      { ty_in₁ := ty_i₁
        ty_in₂ := ty_i₂
        refIn₁ := refIn₁
        refIn₂ := refIn₂
        capIn₁ := capIn₁
        capIn₂ := capIn₂
        capOut := capOut
        translator := translator
        h_align := h_align
        h_align' := h_align'
        h_align_in_env := h_align_in_env
        h_records := h_records
        h_records' := h_records' }
    mode

end PrivJail
