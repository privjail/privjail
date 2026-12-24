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

import PrivJail.Args

/-! # Alignment / UpdateScript - the source-update script and its interpreter

`OutputSourceUpdate` (the pure env-update recipe every rule's
`align_sound` returns inside `OutputAlignBundle`), its `Args`/cons
transports, the `SourceAlignInv` interpreter `toSourceAlignInv`, and
the provenance-structure transports they use are defined here. -/

namespace PrivJail

/-! ### Head-drop for letBind composition

A body-side patch over the cons-extended env that references only
`.there` slots is re-expressed over the base env by shifting every ref
down (lookups transport definitionally). Patches referencing `.here`
return `none` — those need origin resolution through the inner update
    instead (`composeSource?` / `resolveLeaf?`). -/

/-- Args lift for unary view-only records provenance: only the lookup
    proofs need transport. -/
noncomputable def OutputRecordsViewProvenance.viaArgs {Γ inTys : List CoreTy}
    (args : Args Γ inTys) {env env' : Env Γ} {ty : CoreTy} {w w' : ty.denote}
    (rec : OutputRecordsViewProvenance (args.lookupEnv env)
      (args.lookupEnv env') w w') :
    OutputRecordsViewProvenance env env' w w' where
  leafTy := rec.leafTy
  rrefIn := rec.rrefIn.viaArgs args
  capIn := rec.capIn
  inLeaf := rec.inLeaf
  inLeaf' := rec.inLeaf'
  h_lookup := by rw [RecordRef.lookup?_viaArgs]; exact rec.h_lookup
  h_lookup' := by rw [RecordRef.lookup?_viaArgs]; exact rec.h_lookup'
  capOut := rec.capOut
  translator := rec.translator
  h_align := rec.h_align
  h_align' := rec.h_align'
  h_records := rec.h_records
  h_records' := rec.h_records'

/-- Argument transport for the paired validity-conditioned
    `conditionalUser` view mode. The source/value equations and endpoint
    predicates are unchanged; only the input record reference is re-rooted. -/
noncomputable def ConditionalUserViewMetricMode.viaArgs
    {Γ inTys : List CoreTy} (args : Args Γ inTys)
    {env env' : Env Γ} {ty : CoreTy} {w w' : ty.denote}
    {records : OutputRecordsViewProvenance
      (args.lookupEnv env) (args.lookupEnv env') w w'}
    (mode : ConditionalUserViewMetricMode records) :
    ConditionalUserViewMetricMode (records.viaArgs args) := by
  exact
    { inputMode := mode.inputMode
      outputMode := mode.outputMode
      finiteInput := mode.finiteInput
      boundMono := mode.boundMono
      ValidRow := mode.ValidRow
      validLeft := mode.validLeft
      validRight := mode.validRight
      mapNonexp := mode.mapNonexp
      userMapOn := mode.userMapOn
      userMetadata := mode.userMetadata }

/-- Cons-head lift for unary view-only records provenance: refs shift
    `.there`; equations transport definitionally. -/
noncomputable def OutputRecordsViewProvenance.consWeaken
    {Γ : List CoreTy} {env env' : Env Γ}
    {tyH : CoreTy} (u : tyH.denote) (u' : tyH.denote)
    {ty : CoreTy} {w w' : ty.denote}
    (rec : OutputRecordsViewProvenance env env' w w') :
    OutputRecordsViewProvenance (.cons u env) (.cons u' env') w w' where
  leafTy := rec.leafTy
  rrefIn := ⟨rec.rrefIn.rootTy, .there rec.rrefIn.ref, rec.rrefIn.path⟩
  capIn := rec.capIn
  inLeaf := rec.inLeaf
  inLeaf' := rec.inLeaf'
  h_lookup := by
    simpa [RecordRef.lookup?, Env.lookup] using rec.h_lookup
  h_lookup' := by
    simpa [RecordRef.lookup?, Env.lookup] using rec.h_lookup'
  capOut := rec.capOut
  translator := rec.translator
  h_align := rec.h_align
  h_align' := rec.h_align'
  h_records := rec.h_records
  h_records' := rec.h_records'

/-- Args lift for generic binary view provenance. The output capability is
    unchanged; only input references and their lookup equations move. -/
noncomputable def OutputZip2ViewProvenance.viaArgs {Γ inTys : List CoreTy}
    (args : Args Γ inTys) {env env' : Env Γ} {ty : CoreTy} {w w' : ty.denote}
    (z : OutputZip2ViewProvenance (args.lookupEnv env)
      (args.lookupEnv env') w w') :
    OutputZip2ViewProvenance env env' w w' where
  ty_in₁ := z.ty_in₁
  ty_in₂ := z.ty_in₂
  refIn₁ := args.lookup z.refIn₁
  refIn₂ := args.lookup z.refIn₂
  capIn₁ := z.capIn₁
  capIn₂ := z.capIn₂
  capOut := z.capOut
  translator := z.translator
  h_align := by simpa [Args.lookupEnv_lookup] using z.h_align
  h_align' := by simpa [Args.lookupEnv_lookup] using z.h_align'
  h_align_in_env := by simpa [Args.lookupEnv_lookup] using z.h_align_in_env
  h_records := by simpa [Args.lookupEnv_lookup] using z.h_records
  h_records' := by simpa [Args.lookupEnv_lookup] using z.h_records'

/-- Cons-head lift for the generic binary view zip provenance. -/
noncomputable def OutputZip2ViewProvenance.consWeaken
    {Γ : List CoreTy} {env env' : Env Γ}
    {tyH : CoreTy} (u : tyH.denote) (u' : tyH.denote)
    {ty : CoreTy} {w w' : ty.denote}
    (z : OutputZip2ViewProvenance env env' w w') :
    OutputZip2ViewProvenance (.cons u env) (.cons u' env') w w' where
  ty_in₁ := z.ty_in₁
  ty_in₂ := z.ty_in₂
  refIn₁ := .there z.refIn₁
  refIn₂ := .there z.refIn₂
  capIn₁ := z.capIn₁
  capIn₂ := z.capIn₂
  capOut := z.capOut
  translator := z.translator
  h_align := z.h_align
  h_align' := z.h_align'
  h_align_in_env := z.h_align_in_env
  h_records := z.h_records
  h_records' := z.h_records'

/-- **Source-update script**: a pure, invariant-free update recipe. The
    interpreter `toCoreInv` takes the current invariant as an argument;
    `eval_sound` threads it. Counters chain through the type indices
    (`c → c'`), so sequential composition
    (`pairSeqCore`/`listConsCore`/`letBindCore`) needs no rebase or
    monotonicity plumbing. -/
inductive OutputSourceUpdate :
    {Γ : List CoreTy} → Env Γ → Env Γ → ℕ → ℕ → (ty : CoreTy) →
    ty.denote → ty.denote → Type 1 where
  /-- New env head aliases `env.lookup ref`. -/
  | varAlias
      {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ} {ty : CoreTy} (ref : Ref Γ ty) :
      OutputSourceUpdate env env' c c ty
        (env.lookup ref) (env'.lookup ref)
  /-- Series view side-car: inherited align/source, registered via the
      view-only records bridge (`extend_sem_provenance`). -/
  | viewSidecar
      {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ} (c' : ℕ)
      {ty : CoreTy} {w w' : ty.denote}
      (hle : c ≤ c')
      (records : OutputRecordsViewProvenance env env' w w')
      (mode : ViewMetricMode records.capIn records.inLeaf records.capOut
        records.translator w) :
      OutputSourceUpdate env env' c c' ty w w'
  /-- Validity-conditioned cross-kind view whose output record metric is
      `conditionalUser`. Kept separate from one-run `ViewMetricMode` because
      typed accessor validity is a relational endpoint fact. -/
  | conditionalUserViewSidecar
      {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ} (c' : ℕ)
      {ty : CoreTy} {w w' : ty.denote}
      (hle : c ≤ c')
      (records : OutputRecordsViewProvenance env env' w w')
      (mode : ConditionalUserViewMetricMode records) :
      OutputSourceUpdate env env' c c' ty w w'
  /-- **Generic binary (zipWith) view side-car**. Output-cap-generic
      constructor; the output cap lives inside
      `OutputZip2ViewProvenance.capOut`. -/
  | binaryViewSidecar
      {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ} (c' : ℕ)
      {ty : CoreTy} {w w' : ty.denote}
      (hle : c ≤ c')
      (z : OutputZip2ViewProvenance env env' w w')
      (mode : Zip2ViewMetricMode z.capIn₁ (env.lookup z.refIn₁)
        z.capIn₂ (env.lookup z.refIn₂) z.capOut z.translator w) :
      OutputSourceUpdate env env' c c' ty w w'
  /-- Fresh-source side-car: new cluster source at a fresh align id,
      view-only. -/
  | freshViewSidecar
      {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ} (c' : ℕ)
      {ty : CoreTy} (capOut : RecordCap ty)
      (cfresh : ℕ)
      {w w' : ty.denote}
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
      OutputSourceUpdate env env' c c' ty w w'
  /-- Raise the output counter. -/
  | weakenC
      {Γ : List CoreTy} {env env' : Env Γ} {c c₁ c₂ : ℕ} (h : c₁ ≤ c₂)
      {ty : CoreTy} {w w' : ty.denote}
      (sub : OutputSourceUpdate env env' c c₁ ty w w') :
      OutputSourceUpdate env env' c c₂ ty w w'
  /-- Output type contains no record leaves: the registries extend
      vacuously at the new head. -/
  | nonRecord
      {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ} {ty : CoreTy} {w w' : ty.denote}
      (hle : c ≤ c')
      (hNR : NonRecordTy ty) :
      OutputSourceUpdate env env' c c' ty w w'
  /-- Sequential pair: counters chain `c → c₁ → c₂` through the type. -/
  | pairSeqCore
      {Γ : List CoreTy} {env env' : Env Γ} {c c₁ c₂ : ℕ}
      {a b : CoreTy}
      {pv₁ pv₁' : CoreTy.denote a} {pv₂ pv₂' : CoreTy.denote b}
      (hbnd₁ : BoundRel a pv₁ pv₁') (hbnd₂ : BoundRel b pv₂ pv₂')
      (lhs : OutputSourceUpdate env env' c c₁ a pv₁ pv₁')
      (rhs : OutputSourceUpdate env env' c₁ c₂ b pv₂ pv₂') :
      OutputSourceUpdate env env' c c₂ (.pair a b)
        (pv₁, pv₂) (pv₁', pv₂')
  /-- First-projection of a pair update. -/
  | fstProjCore
      {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
      {a b : CoreTy}
      {pv : CoreTy.denote (.pair a b)} {pv' : CoreTy.denote (.pair a b)}
      (hbnd_pair : BoundRel (.pair a b) pv pv')
      (sub : OutputSourceUpdate env env' c c' (.pair a b) pv pv') :
      OutputSourceUpdate env env' c c' a pv.1 pv'.1
  /-- Second-projection of a pair update. -/
  | sndProjCore
      {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
      {a b : CoreTy}
      {pv : CoreTy.denote (.pair a b)} {pv' : CoreTy.denote (.pair a b)}
      (hbnd_pair : BoundRel (.pair a b) pv pv')
      (sub : OutputSourceUpdate env env' c c' (.pair a b) pv pv') :
      OutputSourceUpdate env env' c c' b pv.2 pv'.2
  /-- ListGet projection of a list update. -/
  | listGetProjCore
      {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
      {a : CoreTy}
      {pvs pvs' : CoreTy.denote (.list a)}
      {pv pv' : CoreTy.denote a} (i : ℕ)
      (hi : pvs[i]? = some pv) (hi' : pvs'[i]? = some pv')
      (hbnd_list : BoundRel (.list a) pvs pvs')
      (sub : OutputSourceUpdate env env' c c' (.list a) pvs pvs') :
      OutputSourceUpdate env env' c c' a pv pv'
  /-- Empty-list output: vacuous head. -/
  | listNilCore
      {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ} {a : CoreTy} :
      OutputSourceUpdate env env' c c (.list a) [] []
  /-- Sequential list-cons: element then tail, counters chained. -/
  | listConsCore
      {Γ : List CoreTy} {env env' : Env Γ} {c c₁ c₂ : ℕ}
      {a : CoreTy} {x x' : a.denote} {xs xs' : List a.denote}
      (hbnd_head : BoundRel a x x')
      (hbnd_tail : BoundRel (.list a) xs xs')
      (head : OutputSourceUpdate env env' c c₁ a x x')
      (tail : OutputSourceUpdate env env' c₁ c₂ (.list a) xs xs') :
      OutputSourceUpdate env env' c c₂ (.list a)
        (x :: xs) (x' :: xs')
  /-- letBind composition: inner registrations applied
      once; the body runs over the env where the bound value exists;
      the interpreter contracts the middle head via `dropMiddle`. -/
  | letBindCore
      {Γ : List CoreTy} {env env' : Env Γ} {c c₁ c₂ : ℕ}
      {tyM : CoreTy} {u u' : tyM.denote}
      {ty : CoreTy} {w w' : ty.denote}
      (hbnd_inner : BoundRel tyM u u')
      (inner : OutputSourceUpdate env env' c c₁ tyM u u')
      (body : OutputSourceUpdate (.cons u env) (.cons u' env')
        c₁ c₂ ty w w') :
      OutputSourceUpdate env env' c c₂ ty w w'

/-- Rule-local update shape shared by two successful runs.

This is the non-relational rule-facing skeleton. It is intentionally
independent of `env`, `env'`, `w`, and `w'`: those appear only in the
one-run evidence below. -/
inductive RuleLocalUpdateShape (Γ : List CoreTy) (ty : CoreTy) : Type 1 where
  | nonRecord (hNR : NonRecordTy ty)
  | view (shape : LocalRecordsViewShape Γ ty)
  | binaryView (shape : LocalZip2ViewShape Γ ty)
  | fresh (shape : LocalFreshShape Γ ty)

namespace LocalRecordsViewShape

/-- Lift a one-run records-view shape through an argument projection.

The operation changes only the environment reference. The leaf cap,
output cap, and translator are rule-local data and remain unchanged. -/
@[inline] noncomputable def viaArgs
    {Γ inTys : List CoreTy} {ty : CoreTy}
    (shape : LocalRecordsViewShape inTys ty)
    (args : Args Γ inTys) :
    LocalRecordsViewShape Γ ty where
  leafTy := shape.leafTy
  rrefIn := shape.rrefIn.viaArgs args
  capIn := shape.capIn
  capOut := shape.capOut
  translator := shape.translator

end LocalRecordsViewShape

namespace LocalRecordsViewProvenance

/-- Lift one-run records-view provenance through an argument projection. -/
@[inline] noncomputable def viaArgs
    {Γ inTys : List CoreTy} {ty : CoreTy}
    {shape : LocalRecordsViewShape inTys ty}
    {env : Env Γ} {w : ty.denote}
    (args : Args Γ inTys)
    (records : LocalRecordsViewProvenance shape (args.lookupEnv env) w) :
    LocalRecordsViewProvenance (shape.viaArgs args) env w where
  inLeaf := records.inLeaf
  h_lookup := by
    simpa [LocalRecordsViewShape.viaArgs] using
      (RecordRef.lookup?_viaArgs (rref := shape.rrefIn) (args := args) (env := env)
        ▸ records.h_lookup)
  h_align := records.h_align
  h_records := records.h_records

end LocalRecordsViewProvenance

namespace LocalZip2ViewShape

/-- Lift a one-run binary-view shape through an argument projection. -/
@[inline] noncomputable def viaArgs
    {Γ inTys : List CoreTy} {ty : CoreTy}
    (shape : LocalZip2ViewShape inTys ty)
    (args : Args Γ inTys) :
    LocalZip2ViewShape Γ ty where
  ty_in₁ := shape.ty_in₁
  ty_in₂ := shape.ty_in₂
  refIn₁ := args.lookup shape.refIn₁
  refIn₂ := args.lookup shape.refIn₂
  capIn₁ := shape.capIn₁
  capIn₂ := shape.capIn₂
  capOut := shape.capOut
  translator := shape.translator

end LocalZip2ViewShape

namespace LocalZip2ViewProvenance

/-- Lift one-run binary-view provenance through an argument projection. -/
@[inline] noncomputable def viaArgs
    {Γ inTys : List CoreTy} {ty : CoreTy}
    {shape : LocalZip2ViewShape inTys ty}
    {env : Env Γ} {w : ty.denote}
    (args : Args Γ inTys)
    (records : LocalZip2ViewProvenance shape (args.lookupEnv env) w) :
    LocalZip2ViewProvenance (shape.viaArgs args) env w where
  h_align := by simpa [Args.lookupEnv_lookup] using records.h_align
  h_align_in_env := by simpa [Args.lookupEnv_lookup] using records.h_align_in_env
  h_records := by simpa [Args.lookupEnv_lookup] using records.h_records

end LocalZip2ViewProvenance

namespace RuleLocalUpdateShape

/-- Lift a local update shape through an argument projection. -/
@[inline] noncomputable def viaArgs
    {Γ inTys : List CoreTy} {ty : CoreTy}
    (shape : RuleLocalUpdateShape inTys ty)
    (args : Args Γ inTys) :
    RuleLocalUpdateShape Γ ty :=
  match shape with
  | .nonRecord hNR => .nonRecord hNR
  | .view recordsShape => .view (recordsShape.viaArgs args)
  | .binaryView recordsShape => .binaryView (recordsShape.viaArgs args)
  | .fresh freshShape =>
      .fresh { capOut := freshShape.capOut, fresh := freshShape.fresh }

end RuleLocalUpdateShape

/-- One-run local output provenance for a fixed `RuleLocalUpdateShape`.

This is the direction `RuleSoundness.align_sound` should eventually
return. It contains no right-run environment and no threaded
`SourceAlignInv`; those belong to the paired interpreter. -/
inductive RuleLocalUpdate :
    {Γ : List CoreTy} → {ty : CoreTy} →
    RuleLocalUpdateShape Γ ty → Env Γ → ℕ → ℕ → ty.denote → Type 1 where
  | nonRecord
      {Γ : List CoreTy} {env : Env Γ} {c c' : ℕ}
      {ty : CoreTy} {w : ty.denote} {hNR : NonRecordTy ty}
      (hle : c ≤ c') :
      RuleLocalUpdate (.nonRecord hNR) env c c' w
  | viewSidecar
      {Γ : List CoreTy} {env : Env Γ} {c c' : ℕ}
      {ty : CoreTy} {w : ty.denote}
      {shape : LocalRecordsViewShape Γ ty}
      (hle : c ≤ c')
      (records : LocalRecordsViewProvenance shape env w)
      (mode : ViewMetricMode shape.capIn records.inLeaf shape.capOut
        shape.translator w) :
      RuleLocalUpdate (.view shape) env c c' w
  | binaryViewSidecar
      {Γ : List CoreTy} {env : Env Γ} {c c' : ℕ}
      {ty : CoreTy} {w : ty.denote}
      {shape : LocalZip2ViewShape Γ ty}
      (hle : c ≤ c')
      (records : LocalZip2ViewProvenance shape env w)
      (mode : Zip2ViewMetricMode shape.capIn₁ (env.lookup shape.refIn₁)
        shape.capIn₂ (env.lookup shape.refIn₂) shape.capOut
          shape.translator w) :
      RuleLocalUpdate (.binaryView shape) env c c' w
  | freshSidecar
      {Γ : List CoreTy} {env : Env Γ} {c c' : ℕ}
      {ty : CoreTy} {w : ty.denote}
      {shape : LocalFreshShape Γ ty}
      (h_step : shape.fresh c < c')
      (h_align : shape.capOut.align w = shape.fresh c)
      (h_fresh : c ≤ shape.fresh c)
      (hvalid :
        (shape.capOut.metricSpec w).Valid
          (shape.capOut.impl.records w))
      (hvalidPeer : ∀ {wPeer : ty.denote},
        (shape.capOut.metricSpec w).Valid
          (shape.capOut.impl.records wPeer)) :
      RuleLocalUpdate (.fresh shape) env c c' w

namespace RuleLocalUpdate

/-- `Zip2ViewMetricMode` transport for one-run local binary updates. -/
theorem zip2Mode_viaArgs
    {Γ inTys : List CoreTy} (args : Args Γ inTys) {env : Env Γ}
    {ty : CoreTy} {w : ty.denote}
    {shape : LocalZip2ViewShape inTys ty}
    (mode : Zip2ViewMetricMode shape.capIn₁
      ((args.lookupEnv env).lookup shape.refIn₁)
      shape.capIn₂ ((args.lookupEnv env).lookup shape.refIn₂)
      shape.capOut shape.translator w) :
    Zip2ViewMetricMode (shape.viaArgs args).capIn₁
      (env.lookup ((shape.viaArgs args).refIn₁))
      (shape.viaArgs args).capIn₂
      (env.lookup ((shape.viaArgs args).refIn₂))
      (shape.viaArgs args).capOut (shape.viaArgs args).translator w := by
  cases mode with
  | noSourceBound h hmap hmeta =>
      refine .noSourceBound h ?_ ?_
      · intro σ kind proj₁ proj₂ Valid hcoh
        exact hmap kind proj₁ proj₂ Valid (by
          simpa [LocalZip2ViewShape.viaArgs, Args.lookupEnv_lookup] using hcoh)
      · intro σ kind hcoh
        exact hmeta kind (by
          simpa [LocalZip2ViewShape.viaArgs, Args.lookupEnv_lookup] using hcoh)
  | lcsZip hk1 hko hf hb =>
      refine .lcsZip ?_ hko ?_ ?_
      · simpa [Args.lookupEnv_lookup] using hk1
      · simpa [Args.lookupEnv_lookup] using hf
      · simpa [Args.lookupEnv_lookup] using hb
  | userMap hk1 hko hf hb hmap hmeta =>
      refine .userMap ?_ hko ?_ ?_ ?_ ?_
      · simpa [Args.lookupEnv_lookup] using hk1
      · simpa [Args.lookupEnv_lookup] using hf
      · simpa [Args.lookupEnv_lookup] using hb
      · intro σ kind proj₁ proj₂ Valid hcoh
        exact hmap kind proj₁ proj₂ Valid (by
          simpa [LocalZip2ViewShape.viaArgs, Args.lookupEnv_lookup] using hcoh)
      · intro σ kind hcoh
        exact hmeta kind (by
          simpa [LocalZip2ViewShape.viaArgs, Args.lookupEnv_lookup] using hcoh)

/-- Lift a one-run local update through an argument projection. -/
@[inline] noncomputable def viaArgs
    {Γ inTys : List CoreTy} {ty : CoreTy}
    {shape : RuleLocalUpdateShape inTys ty}
    {env : Env Γ} {c c' : ℕ} {w : ty.denote}
    (args : Args Γ inTys)
    (update : RuleLocalUpdate shape (args.lookupEnv env) c c' w) :
    RuleLocalUpdate (shape.viaArgs args) env c c' w :=
  match shape, update with
  | .nonRecord _, .nonRecord hle =>
      .nonRecord hle
  | .view _, .viewSidecar hle records mode =>
      .viewSidecar hle (LocalRecordsViewProvenance.viaArgs args records) mode
  | .binaryView _, .binaryViewSidecar hle records mode =>
      .binaryViewSidecar hle (LocalZip2ViewProvenance.viaArgs args records)
        (zip2Mode_viaArgs args mode)
  | .fresh _, .freshSidecar h_step h_align h_fresh hvalid hvalidPeer =>
      .freshSidecar h_step h_align h_fresh hvalid hvalidPeer

end RuleLocalUpdate

/-- Interpret two one-run local updates with the same shape into the
    existing relational update script.

This is the proper boundary: the rule proves `RuleLocalUpdate` for each
run; the interpreter pairs them and constructs `OutputSourceUpdate`. -/
@[inline] noncomputable def RuleLocalUpdate.toOutputSourceUpdate
    {Γ : List CoreTy} {ty : CoreTy} {shape : RuleLocalUpdateShape Γ ty}
    {env env' : Env Γ} {c c' : ℕ} {w w' : ty.denote}
    (hbnd : BoundRel ty w w')
    (lhs : RuleLocalUpdate shape env c c' w)
    (rhs : RuleLocalUpdate shape env' c c' w') :
    OutputSourceUpdate env env' c c' ty w w' :=
  match shape, lhs, rhs with
  | .nonRecord hNR, .nonRecord hle, .nonRecord _ =>
      .nonRecord hle hNR
  | .view _, .viewSidecar hle lhsRecords mode, .viewSidecar _ rhsRecords _ =>
      .viewSidecar _ hle (lhsRecords.pair rhsRecords) mode
  | .binaryView _, .binaryViewSidecar hle lhsRecords mode,
      .binaryViewSidecar _ rhsRecords _ =>
      .binaryViewSidecar _ hle (lhsRecords.pair rhsRecords) mode
  | .fresh shape, .freshSidecar h_step h_align h_fresh hvalid hvalidPeer,
      .freshSidecar _ h_align' _ _ _ =>
      .freshViewSidecar _ shape.capOut (shape.fresh c)
        h_step h_align h_align' h_fresh hvalid hvalidPeer (fun hfin => by
          exact shape.capOut.boundRel_records_dist hbnd hfin)

/-- Program-level local update shape.

Primitive leaves use `RuleLocalUpdateShape`; structural nodes describe
how aliases, projections, and sequencing transform an output update.
Reference-normal `Program` cases instantiate these nodes from
`varAlias`; dynamic list lookup retains its public index `Ref` so the
paired interpreter can materialize one shared concrete index. The shape
remains independent of concrete outputs. -/
inductive ProgramLocalUpdateShape : List CoreTy → CoreTy → Type 1 where
  | primitive {Γ : List CoreTy} {ty : CoreTy}
      (shape : RuleLocalUpdateShape Γ ty) :
      ProgramLocalUpdateShape Γ ty
  | varAlias {Γ : List CoreTy} {ty : CoreTy}
      (ref : Ref Γ ty) :
      ProgramLocalUpdateShape Γ ty
  | pairSeq {Γ : List CoreTy} {a b : CoreTy}
      (left : ProgramLocalUpdateShape Γ a)
      (right : ProgramLocalUpdateShape Γ b) :
      ProgramLocalUpdateShape Γ (.pair a b)
  | fstProj {Γ : List CoreTy} {a b : CoreTy}
      (sub : ProgramLocalUpdateShape Γ (.pair a b)) :
      ProgramLocalUpdateShape Γ a
  | sndProj {Γ : List CoreTy} {a b : CoreTy}
      (sub : ProgramLocalUpdateShape Γ (.pair a b)) :
      ProgramLocalUpdateShape Γ b
  | listGet {Γ : List CoreTy} {a : CoreTy}
      (indexRef : Ref Γ (.pub Nat))
      (sub : ProgramLocalUpdateShape Γ (.list a)) :
      ProgramLocalUpdateShape Γ a
  | listNil {Γ : List CoreTy} (a : CoreTy) :
      ProgramLocalUpdateShape Γ (.list a)
  | listCons {Γ : List CoreTy} {a : CoreTy}
      (head : ProgramLocalUpdateShape Γ a)
      (tail : ProgramLocalUpdateShape Γ (.list a)) :
      ProgramLocalUpdateShape Γ (.list a)
  | letBind {Γ : List CoreTy} {tyM ty : CoreTy}
      (inner : ProgramLocalUpdateShape Γ tyM)
      (body : ProgramLocalUpdateShape (tyM :: Γ) ty) :
      ProgramLocalUpdateShape Γ ty
  | branch {Γ : List CoreTy} {ty : CoreTy}
      (cond : Ref Γ (.pub Bool))
      (thenShape elseShape : ProgramLocalUpdateShape Γ ty) :
      ProgramLocalUpdateShape Γ ty

/-- One-run local update script for program composition.

This is still local data: structural nodes carry only one run's
subscripts, outputs, lookups, and list-index facts. Relational
`BoundRel` witnesses needed by the existing `OutputSourceUpdate`
interpreter are supplied separately by `ProgramLocalUpdatePairFacts`. -/
inductive ProgramLocalUpdate :
    {Γ : List CoreTy} → {ty : CoreTy} →
    ProgramLocalUpdateShape Γ ty → Env Γ → ℕ → ℕ → ty.denote → Type 1 where
  | primitive
      {Γ : List CoreTy} {ty : CoreTy} {shape : RuleLocalUpdateShape Γ ty}
      {env : Env Γ} {c c' : ℕ} {w : ty.denote}
      (update : RuleLocalUpdate shape env c c' w) :
      ProgramLocalUpdate (.primitive shape) env c c' w
  | varAlias
      {Γ : List CoreTy} {ty : CoreTy} {env : Env Γ} {c : ℕ}
      (ref : Ref Γ ty) :
      ProgramLocalUpdate (.varAlias ref) env c c (env.lookup ref)
  | pairSeq
      {Γ : List CoreTy} {a b : CoreTy}
      {leftShape : ProgramLocalUpdateShape Γ a}
      {rightShape : ProgramLocalUpdateShape Γ b}
      {env : Env Γ} {c c₁ c₂ : ℕ}
      {x : a.denote} {y : b.denote}
      (left : ProgramLocalUpdate leftShape env c c₁ x)
      (right : ProgramLocalUpdate rightShape env c₁ c₂ y) :
      ProgramLocalUpdate (.pairSeq leftShape rightShape) env c c₂ (x, y)
  | fstProj
      {Γ : List CoreTy} {a b : CoreTy}
      {subShape : ProgramLocalUpdateShape Γ (.pair a b)}
      {env : Env Γ} {c c' : ℕ}
      {xy : (CoreTy.pair a b).denote}
      (sub : ProgramLocalUpdate subShape env c c' xy) :
      ProgramLocalUpdate (.fstProj subShape) env c c' xy.1
  | sndProj
      {Γ : List CoreTy} {a b : CoreTy}
      {subShape : ProgramLocalUpdateShape Γ (.pair a b)}
      {env : Env Γ} {c c' : ℕ}
      {xy : (CoreTy.pair a b).denote}
      (sub : ProgramLocalUpdate subShape env c c' xy) :
      ProgramLocalUpdate (.sndProj subShape) env c c' xy.2
  | listGet
      {Γ : List CoreTy} {a : CoreTy}
      {subShape : ProgramLocalUpdateShape Γ (.list a)}
      {env : Env Γ} {c c' : ℕ}
      {xs : (CoreTy.list a).denote} {x : a.denote}
      (indexRef : Ref Γ (.pub Nat))
      (hi : xs[env.lookup indexRef]? = some x)
      (sub : ProgramLocalUpdate subShape env c c' xs) :
      ProgramLocalUpdate (.listGet indexRef subShape) env c c' x
  | listNil
      {Γ : List CoreTy} {env : Env Γ} {c : ℕ} {a : CoreTy} :
      ProgramLocalUpdate (.listNil a) env c c ([] : (CoreTy.list a).denote)
  | listCons
      {Γ : List CoreTy} {a : CoreTy}
      {headShape : ProgramLocalUpdateShape Γ a}
      {tailShape : ProgramLocalUpdateShape Γ (.list a)}
      {env : Env Γ} {c c₁ c₂ : ℕ}
      {x : a.denote} {xs : (CoreTy.list a).denote}
      (head : ProgramLocalUpdate headShape env c c₁ x)
      (tail : ProgramLocalUpdate tailShape env c₁ c₂ xs) :
      ProgramLocalUpdate (.listCons headShape tailShape) env c c₂ (x :: xs)
  | letBind
      {Γ : List CoreTy} {tyM ty : CoreTy}
      {innerShape : ProgramLocalUpdateShape Γ tyM}
      {bodyShape : ProgramLocalUpdateShape (tyM :: Γ) ty}
      {env : Env Γ} {c c₁ c₂ : ℕ}
      {u : tyM.denote} {w : ty.denote}
      (inner : ProgramLocalUpdate innerShape env c c₁ u)
      (body : ProgramLocalUpdate bodyShape (.cons u env) c₁ c₂ w) :
      ProgramLocalUpdate (.letBind innerShape bodyShape) env c c₂ w
  | branchThen
      {Γ : List CoreTy} {ty : CoreTy}
      {thenShape elseShape : ProgramLocalUpdateShape Γ ty}
      {env : Env Γ} {c c' : ℕ} {w : ty.denote}
      (cond : Ref Γ (.pub Bool))
      (hcond : env.lookup cond = true)
      (sub : ProgramLocalUpdate thenShape env c c' w) :
      ProgramLocalUpdate (.branch cond thenShape elseShape) env c c' w
  | branchElse
      {Γ : List CoreTy} {ty : CoreTy}
      {thenShape elseShape : ProgramLocalUpdateShape Γ ty}
      {env : Env Γ} {c c' : ℕ} {w : ty.denote}
      (cond : Ref Γ (.pub Bool))
      (hcond : env.lookup cond = false)
      (sub : ProgramLocalUpdate elseShape env c c' w) :
      ProgramLocalUpdate (.branch cond thenShape elseShape) env c c' w

/-- Relational facts needed to interpret two compatible program-local
updates into the existing paired `OutputSourceUpdate`.

These witnesses are deliberately not part of `ProgramLocalUpdate`.
They are produced by the program interpreter while it is already
threading `BoundRel`; rule-local provenance remains one-run data. -/
inductive ProgramLocalUpdatePairFacts :
    {Γ : List CoreTy} → {ty : CoreTy} →
    {shape : ProgramLocalUpdateShape Γ ty} →
    {env env' : Env Γ} → {c c' : ℕ} →
    {w w' : ty.denote} →
    ProgramLocalUpdate shape env c c' w →
    ProgramLocalUpdate shape env' c c' w' → Type 1 where
  | primitive
      {Γ : List CoreTy} {ty : CoreTy} {shape : RuleLocalUpdateShape Γ ty}
      {env env' : Env Γ} {c c' : ℕ} {w w' : ty.denote}
      {lhs : RuleLocalUpdate shape env c c' w}
      {rhs : RuleLocalUpdate shape env' c c' w'}
      (hbnd : BoundRel ty w w') :
      ProgramLocalUpdatePairFacts
        (ProgramLocalUpdate.primitive lhs)
        (ProgramLocalUpdate.primitive rhs)
  | varAlias
      {Γ : List CoreTy} {ty : CoreTy} {env env' : Env Γ} {c : ℕ}
      (ref : Ref Γ ty) :
      ProgramLocalUpdatePairFacts
        (ProgramLocalUpdate.varAlias (env := env) (c := c) ref)
        (ProgramLocalUpdate.varAlias (env := env') (c := c) ref)
  | pairSeq
      {Γ : List CoreTy} {a b : CoreTy}
      {leftShape : ProgramLocalUpdateShape Γ a}
      {rightShape : ProgramLocalUpdateShape Γ b}
      {env env' : Env Γ} {c c₁ c₂ : ℕ}
      {x x' : a.denote} {y y' : b.denote}
      {left : ProgramLocalUpdate leftShape env c c₁ x}
      {left' : ProgramLocalUpdate leftShape env' c c₁ x'}
      {right : ProgramLocalUpdate rightShape env c₁ c₂ y}
      {right' : ProgramLocalUpdate rightShape env' c₁ c₂ y'}
      (hbnd_left : BoundRel a x x')
      (hbnd_right : BoundRel b y y')
      (leftFacts : ProgramLocalUpdatePairFacts left left')
      (rightFacts : ProgramLocalUpdatePairFacts right right') :
      ProgramLocalUpdatePairFacts
        (ProgramLocalUpdate.pairSeq left right)
        (ProgramLocalUpdate.pairSeq left' right')
  | fstProj
      {Γ : List CoreTy} {a b : CoreTy}
      {subShape : ProgramLocalUpdateShape Γ (.pair a b)}
      {env env' : Env Γ} {c c' : ℕ}
      {xy xy' : (CoreTy.pair a b).denote}
      {sub : ProgramLocalUpdate subShape env c c' xy}
      {sub' : ProgramLocalUpdate subShape env' c c' xy'}
      (hbnd_pair : BoundRel (.pair a b) xy xy')
      (subFacts : ProgramLocalUpdatePairFacts sub sub') :
      ProgramLocalUpdatePairFacts
        (ProgramLocalUpdate.fstProj sub)
        (ProgramLocalUpdate.fstProj sub')
  | sndProj
      {Γ : List CoreTy} {a b : CoreTy}
      {subShape : ProgramLocalUpdateShape Γ (.pair a b)}
      {env env' : Env Γ} {c c' : ℕ}
      {xy xy' : (CoreTy.pair a b).denote}
      {sub : ProgramLocalUpdate subShape env c c' xy}
      {sub' : ProgramLocalUpdate subShape env' c c' xy'}
      (hbnd_pair : BoundRel (.pair a b) xy xy')
      (subFacts : ProgramLocalUpdatePairFacts sub sub') :
      ProgramLocalUpdatePairFacts
        (ProgramLocalUpdate.sndProj sub)
        (ProgramLocalUpdate.sndProj sub')
  | listGet
      {Γ : List CoreTy} {a : CoreTy}
      {subShape : ProgramLocalUpdateShape Γ (.list a)}
      {env env' : Env Γ} {c c' : ℕ}
      {xs xs' : (CoreTy.list a).denote} {x x' : a.denote}
      {sub : ProgramLocalUpdate subShape env c c' xs}
      {sub' : ProgramLocalUpdate subShape env' c c' xs'}
      {indexRef : Ref Γ (.pub Nat)}
      {hi : xs[env.lookup indexRef]? = some x}
      {hi' : xs'[env'.lookup indexRef]? = some x'}
      (hindex : env.lookup indexRef = env'.lookup indexRef)
      (hbnd_list : BoundRel (.list a) xs xs')
      (subFacts : ProgramLocalUpdatePairFacts sub sub') :
      ProgramLocalUpdatePairFacts
        (ProgramLocalUpdate.listGet indexRef hi sub)
        (ProgramLocalUpdate.listGet indexRef hi' sub')
  | listNil
      {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ} {a : CoreTy} :
      ProgramLocalUpdatePairFacts
        (ProgramLocalUpdate.listNil (env := env) (c := c) (a := a))
        (ProgramLocalUpdate.listNil (env := env') (c := c) (a := a))
  | listCons
      {Γ : List CoreTy} {a : CoreTy}
      {headShape : ProgramLocalUpdateShape Γ a}
      {tailShape : ProgramLocalUpdateShape Γ (.list a)}
      {env env' : Env Γ} {c c₁ c₂ : ℕ}
      {x x' : a.denote} {xs xs' : (CoreTy.list a).denote}
      {head : ProgramLocalUpdate headShape env c c₁ x}
      {head' : ProgramLocalUpdate headShape env' c c₁ x'}
      {tail : ProgramLocalUpdate tailShape env c₁ c₂ xs}
      {tail' : ProgramLocalUpdate tailShape env' c₁ c₂ xs'}
      (hbnd_head : BoundRel a x x')
      (hbnd_tail : BoundRel (.list a) xs xs')
      (headFacts : ProgramLocalUpdatePairFacts head head')
      (tailFacts : ProgramLocalUpdatePairFacts tail tail') :
      ProgramLocalUpdatePairFacts
        (ProgramLocalUpdate.listCons head tail)
        (ProgramLocalUpdate.listCons head' tail')
  | letBind
      {Γ : List CoreTy} {tyM ty : CoreTy}
      {innerShape : ProgramLocalUpdateShape Γ tyM}
      {bodyShape : ProgramLocalUpdateShape (tyM :: Γ) ty}
      {env env' : Env Γ} {c c₁ c₂ : ℕ}
      {u u' : tyM.denote} {w w' : ty.denote}
      {inner : ProgramLocalUpdate innerShape env c c₁ u}
      {inner' : ProgramLocalUpdate innerShape env' c c₁ u'}
      {body : ProgramLocalUpdate bodyShape (.cons u env) c₁ c₂ w}
      {body' : ProgramLocalUpdate bodyShape (.cons u' env') c₁ c₂ w'}
      (hbnd_inner : BoundRel tyM u u')
      (innerFacts : ProgramLocalUpdatePairFacts inner inner')
      (bodyFacts : ProgramLocalUpdatePairFacts body body') :
      ProgramLocalUpdatePairFacts
        (ProgramLocalUpdate.letBind inner body)
        (ProgramLocalUpdate.letBind inner' body')
  | branchThen
      {Γ : List CoreTy} {ty : CoreTy}
      {thenShape elseShape : ProgramLocalUpdateShape Γ ty}
      {env env' : Env Γ} {c c' : ℕ} {w w' : ty.denote}
      {cond : Ref Γ (.pub Bool)}
      {hcond : env.lookup cond = true}
      {hcond' : env'.lookup cond = true}
      {sub : ProgramLocalUpdate thenShape env c c' w}
      {sub' : ProgramLocalUpdate thenShape env' c c' w'}
      (subFacts : ProgramLocalUpdatePairFacts sub sub') :
      ProgramLocalUpdatePairFacts
        (ProgramLocalUpdate.branchThen (elseShape := elseShape) cond hcond sub)
        (ProgramLocalUpdate.branchThen (elseShape := elseShape) cond hcond' sub')
  | branchElse
      {Γ : List CoreTy} {ty : CoreTy}
      {thenShape elseShape : ProgramLocalUpdateShape Γ ty}
      {env env' : Env Γ} {c c' : ℕ} {w w' : ty.denote}
      {cond : Ref Γ (.pub Bool)}
      {hcond : env.lookup cond = false}
      {hcond' : env'.lookup cond = false}
      {sub : ProgramLocalUpdate elseShape env c c' w}
      {sub' : ProgramLocalUpdate elseShape env' c c' w'}
      (subFacts : ProgramLocalUpdatePairFacts sub sub') :
      ProgramLocalUpdatePairFacts
        (ProgramLocalUpdate.branchElse (thenShape := thenShape) cond hcond sub)
        (ProgramLocalUpdate.branchElse (thenShape := thenShape) cond hcond' sub')

namespace ProgramLocalUpdatePairFacts

/-- Interpret paired program-local updates into the existing relational
update script using the separately threaded relational facts. -/
@[inline] noncomputable def toOutputSourceUpdate
    {Γ : List CoreTy} {ty : CoreTy}
    {shape : ProgramLocalUpdateShape Γ ty}
    {env env' : Env Γ} {c c' : ℕ}
    {w w' : ty.denote}
    {lhs : ProgramLocalUpdate shape env c c' w}
    {rhs : ProgramLocalUpdate shape env' c c' w'}
    (facts : ProgramLocalUpdatePairFacts lhs rhs) :
    OutputSourceUpdate env env' c c' ty w w' := by
  induction facts with
  | primitive =>
      rename_i _ _ _ _ _ _ _ _ _ lhsLocal rhsLocal hbnd
      exact RuleLocalUpdate.toOutputSourceUpdate hbnd lhsLocal rhsLocal
  | varAlias ref =>
      exact .varAlias ref
  | pairSeq hbnd_left hbnd_right _ _ leftIH rightIH =>
      exact .pairSeqCore hbnd_left hbnd_right leftIH rightIH
  | fstProj hbnd_pair _ subIH =>
      exact .fstProjCore hbnd_pair subIH
  | sndProj hbnd_pair _ subIH =>
      exact .sndProjCore hbnd_pair subIH
  | @listGet _ _ _ env env' _ _ _ _ _ _ _ _ indexRef hi hi' hindex
      hbnd_list _ subIH =>
      exact .listGetProjCore (env.lookup indexRef) hi
        (by simpa [hindex] using hi') hbnd_list subIH
  | listNil =>
      exact .listNilCore
  | listCons hbnd_head hbnd_tail _ _ headIH tailIH =>
      exact .listConsCore hbnd_head hbnd_tail headIH tailIH
  | letBind hbnd_inner _ _ innerIH bodyIH =>
      exact .letBindCore hbnd_inner innerIH bodyIH
  | branchThen _ subIH =>
      exact subIH
  | branchElse _ subIH =>
      exact subIH

end ProgramLocalUpdatePairFacts

/-- Rule-facing local alignment update description.

This is a one-run alias over the shape-indexed local update language.
The shared shape is supplied by `RuleSoundness`; the value contains no
right-run environment, no right-run output, and no relational closure. -/
abbrev RuleLocalSourceUpdate
    {Γ : List CoreTy} {ty : CoreTy}
    (shape : RuleLocalUpdateShape Γ ty)
    (env : Env Γ) (c c' : ℕ) (w : ty.denote) : Type 1 :=
  RuleLocalUpdate shape env c c' w

/-- Rule-local alignment evidence used by relational rule soundness.

The field exposes the corresponding paired `OutputSourceUpdate`, while
`RuleLocalSourceUpdate` describes a single execution. Rule proofs provide this
evidence when relating outputs from two adjacent executions. -/
structure AlignmentEvidence
    {Γ : List CoreTy} (env env' : Env Γ) (c c' : ℕ)
    (ty : CoreTy) (w w' : ty.denote) : Type 1 where
  toOutputSourceUpdate : OutputSourceUpdate env env' c c' ty w w'

namespace AlignmentEvidence

@[inline] def fromOutputSourceUpdate
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {ty : CoreTy} {w w' : ty.denote}
    (script : OutputSourceUpdate env env' c c' ty w w') :
    AlignmentEvidence env env' c c' ty w w' :=
  ⟨script⟩

end AlignmentEvidence

/-- Nesting depth — the termination measure for `toCoreInv` (sequential
    ctors interpret through cons-lifted/transported scripts, not
    syntactic subterms; the transports preserve `depth`). -/
noncomputable def OutputSourceUpdate.depth :
    {Γ : List CoreTy} → {env env' : Env Γ} → {c c' : ℕ} →
    {ty : CoreTy} → {w w' : ty.denote} →
    OutputSourceUpdate env env' c c' ty w w' → ℕ
  | _, _, _, _, _, _, _, _, .pairSeqCore _ _ lhs rhs => max lhs.depth rhs.depth + 1
  | _, _, _, _, _, _, _, _, .weakenC _ sub => sub.depth + 1
  | _, _, _, _, _, _, _, _, .fstProjCore _ sub => sub.depth + 1
  | _, _, _, _, _, _, _, _, .sndProjCore _ sub => sub.depth + 1
  | _, _, _, _, _, _, _, _, .listGetProjCore _ _ _ _ sub => sub.depth + 1
  | _, _, _, _, _, _, _, _, .listConsCore _ _ head tail =>
      max head.depth tail.depth + 1
  | _, _, _, _, _, _, _, _, .letBindCore _ inner body =>
      max inner.depth body.depth + 1
  | _, _, _, _, _, _, _, _, _ => 0

/-- `depth` is invariant under env-index casts (used by the `viaArgs`
    termination proof at the `letBindCore` arm). -/
@[simp] theorem OutputSourceUpdate.depth_cast
    {Γ : List CoreTy} {e₁ e₂ e₁' e₂' : Env Γ} {c c' : ℕ}
    {ty : CoreTy} {w w' : ty.denote}
    (h : e₁ = e₂) (h' : e₁' = e₂')
    (s : OutputSourceUpdate e₁ e₁' c c' ty w w') :
    (h ▸ h' ▸ s : OutputSourceUpdate e₂ e₂' c c' ty w w').depth
      = s.depth := by
  subst h; subst h'; rfl

/-- `depth` is invariant under output-value-index casts. -/
@[simp] theorem OutputSourceUpdate.depth_cast_w
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {ty : CoreTy} {w₁ w₂ : ty.denote} {w₁' w₂' : ty.denote}
    (h : w₁ = w₂) (h' : w₁' = w₂')
    (s : OutputSourceUpdate env env' c c' ty w₁ w₁') :
    (h ▸ h' ▸ s : OutputSourceUpdate env env' c c' ty w₂ w₂').depth
      = s.depth := by
  subst h; subst h'; rfl

/-- `Zip2ViewMetricMode` transport along `viaArgs`. Output cap is
    constant under the transport; only the looked-up input leaves
    shift. -/
theorem Zip2ViewMetricMode.transportViaArgs
    {Γ inTys : List CoreTy} (args : Args Γ inTys) {env env' : Env Γ}
    {ty : CoreTy} {w w' : ty.denote}
    {z : OutputZip2ViewProvenance (args.lookupEnv env)
      (args.lookupEnv env') w w'}
    (m : Zip2ViewMetricMode z.capIn₁
      ((args.lookupEnv env).lookup z.refIn₁)
      z.capIn₂ ((args.lookupEnv env).lookup z.refIn₂) z.capOut
        z.translator w) :
    Zip2ViewMetricMode (z.viaArgs args).capIn₁
      (env.lookup ((z.viaArgs args).refIn₁))
      (z.viaArgs args).capIn₂
      (env.lookup ((z.viaArgs args).refIn₂))
      (z.viaArgs args).capOut (z.viaArgs args).translator w := by
  cases m with
  | noSourceBound h hmap hmeta =>
      refine .noSourceBound h ?_ ?_
      · intro σ kind proj₁ proj₂ Valid hcoh
        exact hmap kind proj₁ proj₂ Valid (by
          simpa [OutputZip2ViewProvenance.viaArgs, Args.lookupEnv_lookup]
            using hcoh)
      · intro σ kind hcoh
        exact hmeta kind (by
          simpa [OutputZip2ViewProvenance.viaArgs, Args.lookupEnv_lookup]
            using hcoh)
  | lcsZip hk1 hko hf hb =>
      refine .lcsZip ?_ hko ?_ ?_
      · simpa [Args.lookupEnv_lookup] using hk1
      · simpa [Args.lookupEnv_lookup] using hf
      · simpa [Args.lookupEnv_lookup] using hb
  | userMap hk1 hko hf hb hmap hmeta =>
      refine .userMap ?_ hko ?_ ?_ ?_ ?_
      · simpa [Args.lookupEnv_lookup] using hk1
      · simpa [Args.lookupEnv_lookup] using hf
      · simpa [Args.lookupEnv_lookup] using hb
      · intro σ kind proj₁ proj₂ Valid hcoh
        exact hmap kind proj₁ proj₂ Valid (by
          simpa [OutputZip2ViewProvenance.viaArgs, Args.lookupEnv_lookup]
            using hcoh)
      · intro σ kind hcoh
        exact hmeta kind (by
          simpa [OutputZip2ViewProvenance.viaArgs, Args.lookupEnv_lookup]
            using hcoh)

/-- **Args lift for source-update scripts** (final form): pure syntax
    transport, no invariant parameter. The `letBindCore` body recurses
    with the head-extended `Args`. -/
noncomputable def OutputSourceUpdate.viaArgs :
    {Γ inTys : List CoreTy} → (args : Args Γ inTys) → {env env' : Env Γ} →
    {c c' : ℕ} → {ty : CoreTy} → {w w' : ty.denote} →
    OutputSourceUpdate (args.lookupEnv env) (args.lookupEnv env')
      c c' ty w w' →
    OutputSourceUpdate env env' c c' ty w w'
  | _, _, args, env, env', _, _, _, _, _, .varAlias ref =>
      (Args.lookupEnv_lookup args env ref).symm ▸
      (Args.lookupEnv_lookup args env' ref).symm ▸
      OutputSourceUpdate.varAlias (args.lookup ref)
  | _, _, args, _, _, _, _, _, _, _, .viewSidecar c' hle records mode =>
      .viewSidecar c' hle (records.viaArgs args) mode
  | _, _, args, _, _, _, _, _, _, _,
      .conditionalUserViewSidecar c' hle records mode =>
      .conditionalUserViewSidecar c' hle (records.viaArgs args)
        (mode.viaArgs args)
  | _, _, args, env, env', _, _, _, _, _, .binaryViewSidecar c' hle z mode =>
      .binaryViewSidecar c' hle (z.viaArgs args)
        (mode.transportViaArgs args)
  | _, _, _, _, _, _, _, _, _, _,
      .freshViewSidecar c' capOut cfresh h_step h_align h_align'
        h_fresh hvalid hvalid' hdist =>
      .freshViewSidecar c' capOut cfresh h_step h_align h_align'
        h_fresh hvalid hvalid' hdist
  | _, _, args, _, _, _, _, _, _, _, .weakenC h sub => .weakenC h (sub.viaArgs args)
  | _, _, _, _, _, _, _, _, _, _, .nonRecord hle hNR =>
      .nonRecord hle hNR
  | _, _, args, _, _, _, _, _, _, _, .pairSeqCore hbnd₁ hbnd₂ lhs rhs =>
      .pairSeqCore hbnd₁ hbnd₂ (lhs.viaArgs args) (rhs.viaArgs args)
  | _, _, args, _, _, _, _, _, _, _, .fstProjCore hb sub => .fstProjCore hb (sub.viaArgs args)
  | _, _, args, _, _, _, _, _, _, _, .sndProjCore hb sub => .sndProjCore hb (sub.viaArgs args)
  | _, _, args, _, _, _, _, _, _, _, .listGetProjCore i hi hi' hb sub =>
      .listGetProjCore i hi hi' hb (sub.viaArgs args)
  | _, _, args, _, _, _, _, _, _, _, .listNilCore => .listNilCore
  | _, _, args, _, _, _, _, _, _, _, .listConsCore hb hbt head tail =>
      .listConsCore hb hbt (head.viaArgs args) (tail.viaArgs args)
  | _, _, args, env, env', _, _, _, _, _, .letBindCore (tyM := tyM) (u := u) (u' := u') hbi inner body =>
      .letBindCore hbi (inner.viaArgs args)
        ((((Args.lookupEnv_extendHead args u env).symm ▸
           (Args.lookupEnv_extendHead args u' env').symm ▸ body :
            OutputSourceUpdate
              ((args.extendHead tyM).lookupEnv (.cons u env))
              ((args.extendHead tyM).lookupEnv (.cons u' env')) _ _ _ _ _)).viaArgs
          (args.extendHead tyM))
termination_by _ _ _ _ _ _ _ _ _ _ script => script.depth
decreasing_by
  all_goals simp only [OutputSourceUpdate.depth,
    OutputSourceUpdate.depth_cast]
  all_goals omega

/-- **Cons-lift for source-update scripts** (final form): add a fresh
    outer env head; pure syntax transport via `viaArgs` with the
    weakened identity `Args`. -/
noncomputable def OutputSourceUpdate.consWeaken {Γ : List CoreTy}
    {tyH : CoreTy} {u₀ : tyH.denote} {u₀' : tyH.denote} {env env' : Env Γ}
    {c c' : ℕ} {ty : CoreTy} {w w' : ty.denote}
    (script : OutputSourceUpdate env env' c c' ty w w') :
    OutputSourceUpdate (.cons u₀ env) (.cons u₀' env') c c' ty w w' :=
  (((show ((Args.identity Γ).weaken tyH).lookupEnv (.cons u₀ env) = env by
      simp).symm ▸
    (show ((Args.identity Γ).weaken tyH).lookupEnv (.cons u₀' env') = env' by
      simp).symm ▸ script :
     OutputSourceUpdate
       (((Args.identity Γ).weaken tyH).lookupEnv (.cons u₀ env))
       (((Args.identity Γ).weaken tyH).lookupEnv (.cons u₀' env')) _ _ _ _ _)).viaArgs
    ((Args.identity Γ).weaken tyH)

/-- `viaArgs` preserves `depth`. -/
theorem OutputSourceUpdate.viaArgs_depth :
    ∀ {Γ inTys : List CoreTy} (args : Args Γ inTys) {env env' : Env Γ}
      {c c' : ℕ} {ty : CoreTy} {w w' : ty.denote}
      (script : OutputSourceUpdate (args.lookupEnv env)
        (args.lookupEnv env') c c' ty w w'),
      (script.viaArgs args).depth = script.depth
  | _, _, args, env, env', _, _, _, _, _, .varAlias ref => by
      simp only [viaArgs, depth_cast_w, depth]
  | _, _, args, _, _, _, _, _, _, _, .viewSidecar .. => by
      simp only [viaArgs, depth]
  | _, _, args, _, _, _, _, _, _, _,
      .conditionalUserViewSidecar .. => by
      simp only [viaArgs, depth]
  | _, _, args, _, _, _, _, _, _, _, .binaryViewSidecar .. => by
      simp only [viaArgs, depth]
  | _, _, args, _, _, _, _, _, _, _,
      .freshViewSidecar c' capOut cfresh h_step h_align h_align'
        h_fresh hvalid hvalid' hdist => by
      simp only [viaArgs, depth]
  | _, _, args, _, _, _, _, _, _, _, .weakenC _ sub => by
      simp only [viaArgs, depth]
      exact congrArg (· + 1) (viaArgs_depth args sub)
  | _, _, args, _, _, _, _, _, _, _, .nonRecord .. => by
      simp only [viaArgs, depth]
  | _, _, args, _, _, _, _, _, _, _, .pairSeqCore _ _ lhs rhs => by
      simp only [viaArgs, depth]
      exact congrArg (· + 1) (congrArg₂ max (viaArgs_depth args lhs)
        (viaArgs_depth args rhs))
  | _, _, args, _, _, _, _, _, _, _, .fstProjCore _ sub => by
      simp only [viaArgs, depth]
      exact congrArg (· + 1) (viaArgs_depth args sub)
  | _, _, args, _, _, _, _, _, _, _, .sndProjCore _ sub => by
      simp only [viaArgs, depth]
      exact congrArg (· + 1) (viaArgs_depth args sub)
  | _, _, args, _, _, _, _, _, _, _, .listGetProjCore _ _ _ _ sub => by
      simp only [viaArgs, depth]
      exact congrArg (· + 1) (viaArgs_depth args sub)
  | _, _, args, _, _, _, _, _, _, _, .listNilCore => by
      simp only [viaArgs, depth]
  | _, _, args, _, _, _, _, _, _, _, .listConsCore _ _ head tail => by
      simp only [viaArgs, depth]
      exact congrArg (· + 1) (congrArg₂ max (viaArgs_depth args head)
        (viaArgs_depth args tail))
  | _, _, args, env, env', _, _, _, _, _,
      .letBindCore (tyM := tyM) (u := u) (u' := u') hbi inner body => by
      simp only [viaArgs, depth]
      refine congrArg (· + 1) (congrArg₂ max (viaArgs_depth args inner) ?_)
      rw [viaArgs_depth (args.extendHead tyM)]
      exact OutputSourceUpdate.depth_cast _ _ body
termination_by _ _ args _ _ _ _ _ _ _ script => script.depth
decreasing_by
  all_goals simp only [OutputSourceUpdate.depth,
    OutputSourceUpdate.depth_cast]
  all_goals omega

/-- `consWeaken` preserves `depth`. -/
theorem OutputSourceUpdate.consWeaken_depth {Γ : List CoreTy}
    {tyH : CoreTy} {u₀ : tyH.denote} {u₀' : tyH.denote} {env env' : Env Γ}
    {c c' : ℕ} {ty : CoreTy} {w w' : ty.denote}
    (script : OutputSourceUpdate env env' c c' ty w w') :
    (script.consWeaken (u₀ := u₀) (u₀' := u₀')).depth = script.depth := by
  unfold consWeaken
  rw [viaArgs_depth]
  exact OutputSourceUpdate.depth_cast _ _ script

/-- **Invariant interpreter**: extend `SourceAlignInv` along a
    source-update script. The output's `BoundRel` comes from
    `bound_sound` via `eval_sound` (it is not a rule premise);
    compound constructors carry the component `BoundRel`s. Structural
    arms delegate to the `SourceAlignInv` projection/fuse operations
    (RecordRef re-rooting keeps
    pack/project lossless); side-car arms register exactly one new
    member's evidence (vacuous for `bound = none` heads). -/
noncomputable def OutputSourceUpdate.toSourceAlignInv
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    {ty : CoreTy} {w w' : ty.denote}
    (script : OutputSourceUpdate env env' c c' ty w w')
    (hbnd : BoundRel ty w w')
    (base : SourceAlignInv env env' c) :
    SourceAlignInv (.cons w env) (.cons w' env') c' :=
  match script with
  | .varAlias ref => base.consAlias ref
  | .viewSidecar _ hle records mode =>
      base.consViewSidecar hle records mode
  | .conditionalUserViewSidecar _ hle records mode =>
      base.consConditionalUserViewSidecar hle records mode
  | .binaryViewSidecar _ hle z mode =>
      base.consZip2ViewSidecar hle z mode
  | .freshViewSidecar _ capOut cfresh h_step h_align h_align'
        h_fresh hvalid hvalid' hdist =>
      base.consFresh capOut cfresh h_step h_align h_align' h_fresh
        hvalid hvalid' hdist
  | .weakenC h sub => (sub.toSourceAlignInv hbnd base).weaken h
  | .nonRecord hle hNR => base.consNonRecord hle hNR
  | .pairSeqCore hbnd₁ hbnd₂ lhs rhs =>
      ((rhs.consWeaken).toSourceAlignInv hbnd₂
        (lhs.toSourceAlignInv hbnd₁ base)).fusePairProjection
  | .fstProjCore hbnd_pair sub =>
      (sub.toSourceAlignInv hbnd_pair base).fstProjection
  | .sndProjCore hbnd_pair sub =>
      (sub.toSourceAlignInv hbnd_pair base).sndProjection
  | .listGetProjCore i hi hi' hbnd_list sub =>
      (sub.toSourceAlignInv hbnd_list base).listGetProjection i hi hi'
  | .listNilCore => base.consNilList
  | .listConsCore hbnd_head hbnd_tail head tail =>
      ((tail.consWeaken).toSourceAlignInv hbnd_tail
        (head.toSourceAlignInv hbnd_head base)).fuseListConsProjection
  | .letBindCore hbnd_inner inner body =>
      (body.toSourceAlignInv hbnd
        (inner.toSourceAlignInv hbnd_inner base)).dropMiddle
termination_by script.depth
decreasing_by
  all_goals simp only [OutputSourceUpdate.depth,
    OutputSourceUpdate.consWeaken_depth]
  all_goals omega


end PrivJail
