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

import PrivJail.Alignment.Source

namespace PrivJail

/-! ## Alignment / Factor provenance

Typed record-view descriptors and source-map factor structures. These define
how an output value factors as the image of an input record sequence under
some function. They are
operation-neutral (no Bool/Int/predicate specifics) and consumed by
the update-script side-car constructors. -/

/-- Records and alignment equations for a unary projection. Metric evidence
    is carried separately by `ViewMetricMode`, so this provenance describes
    only how the output records factor through an input record sequence. -/
structure OutputRecordsViewProvenance
    {Γ : List CoreTy} {ty : CoreTy} (env env' : Env Γ)
    (w w' : ty.denote) : Type 1 where
  leafTy : CoreTy
  rrefIn : RecordRef Γ leafTy
  capIn : RecordCap leafTy
  inLeaf : leafTy.denote
  inLeaf' : leafTy.denote
  h_lookup : rrefIn.lookup? env = some inLeaf
  h_lookup' : rrefIn.lookup? env' = some inLeaf'
  capOut : RecordCap ty
  translator : capIn.impl.Row → capOut.impl.Row
  h_align : capOut.align w = capIn.align inLeaf
  h_align' : capOut.align w' = capIn.align inLeaf'
  h_records : capOut.impl.records w =
    (capIn.impl.records inLeaf).map translator
  h_records' : capOut.impl.records w' =
    (capIn.impl.records inLeaf').map translator

/-- Shape shared by the two one-run witnesses for a unary records view.

The shape is independent of either execution. This is the key
rule-facing split: a rule chooses the input leaf, output cap, and
translator once; each successful run proves only its own lookup,
alignment, and records equation. -/
structure LocalRecordsViewShape (Γ : List CoreTy) (ty : CoreTy) : Type 1 where
  leafTy : CoreTy
  rrefIn : RecordRef Γ leafTy
  capIn : RecordCap leafTy
  capOut : RecordCap ty
  translator : capIn.impl.Row → capOut.impl.Row

/-- One-run side of `OutputRecordsViewProvenance`.

This type intentionally mentions only one environment and one output.
It carries no `env'`, no `w'`, and no relational environment facts. -/
structure LocalRecordsViewProvenance
    {Γ : List CoreTy} {ty : CoreTy}
    (shape : LocalRecordsViewShape Γ ty)
    (env : Env Γ) (w : ty.denote) : Type 1 where
  inLeaf : shape.leafTy.denote
  h_lookup : shape.rrefIn.lookup? env = some inLeaf
  h_align : shape.capOut.align w = shape.capIn.align inLeaf
  h_records : shape.capOut.impl.records w =
    (shape.capIn.impl.records inLeaf).map shape.translator

/-- Pair two one-run unary records witnesses into the existing relational
    provenance consumed by `OutputSourceUpdate.viewSidecar`. -/
@[inline] noncomputable def LocalRecordsViewProvenance.pair
    {Γ : List CoreTy} {ty : CoreTy}
    {shape : LocalRecordsViewShape Γ ty}
    {env env' : Env Γ} {w w' : ty.denote}
    (lhs : LocalRecordsViewProvenance shape env w)
    (rhs : LocalRecordsViewProvenance shape env' w') :
    OutputRecordsViewProvenance env env' w w' :=
  { leafTy := shape.leafTy
    rrefIn := shape.rrefIn
    capIn := shape.capIn
    inLeaf := lhs.inLeaf
    inLeaf' := rhs.inLeaf
    h_lookup := lhs.h_lookup
    h_lookup' := rhs.h_lookup
    capOut := shape.capOut
    translator := shape.translator
    h_align := lhs.h_align
    h_align' := rhs.h_align
    h_records := lhs.h_records
    h_records' := rhs.h_records }

/-- **Metric-maintenance mode for a general (leaf-typed) view
    side-car**: either the output has no finite source bound (the
    metric layer is vacuous) or the view preserves its metric mode with a
    monotone bound and a translator nonexpansiveness witness — the
    interpreter rebuilds the new member's gated evidence from the
    input member's clauses through these. -/
inductive ViewMetricMode {tyIn tyOut : CoreTy} (capIn : RecordCap tyIn)
    (inLeaf : tyIn.denote) (capOut : RecordCap tyOut)
    (translator : capIn.impl.Row → capOut.impl.Row)
    (w : tyOut.denote) : Prop where
  | noSourceBound
      (h : ¬ capOut.HasSourceBound w)
      (h_userMap_tr : ∀ {σ : Type} (kind : RecordMetricSpec σ)
        (proj : σ → capIn.impl.Row) (Valid : σ → Prop),
        kind.UserMapCoherentOn (capIn.metricSpec inLeaf) proj Valid →
        kind.UserMapCoherentOn (capOut.metricSpec w)
          (fun s => translator (proj s)) Valid)
      (h_userMetadata_tr : ∀ {σ : Type} (kind : RecordMetricSpec σ),
        kind.UserMetadataCoherent (capIn.metricSpec inLeaf) →
        kind.UserMetadataCoherent (capOut.metricSpec w))
  | preserving
      (h_kind : capIn.recordMetricMode inLeaf = capOut.recordMetricMode w)
      (h_fin_in : capOut.HasSourceBound w → capIn.HasSourceBound inLeaf)
      (h_bound : capIn.impl.bound inLeaf ≤ capOut.impl.bound w)
      (h_nonexp_tr : ∀ xs ys : List capIn.impl.Row,
        (capOut.recordMetric w).dist (xs.map translator) (ys.map translator)
          ≤ (capIn.recordMetric inLeaf).dist xs ys)
      (h_userMap_tr : ∀ {σ : Type} (kind : RecordMetricSpec σ)
        (proj : σ → capIn.impl.Row) (Valid : σ → Prop),
        kind.UserMapCoherentOn (capIn.metricSpec inLeaf) proj Valid →
        kind.UserMapCoherentOn (capOut.metricSpec w)
          (fun s => translator (proj s)) Valid)
      (h_userMetadata_tr : ∀ {σ : Type} (kind : RecordMetricSpec σ),
        kind.UserMetadataCoherent (capIn.metricSpec inLeaf) →
        kind.UserMetadataCoherent (capOut.metricSpec w))
  | scaledLcsMap
      (scale : ℕ)
      (h_kind_in_ne_lcs : capIn.recordMetricMode inLeaf ≠ .lcs)
      (h_kind_out : capOut.recordMetricMode w = .lcs)
      (h_fin_in : capOut.HasSourceBound w → capIn.HasSourceBound inLeaf)
      (h_bound : scale * capIn.impl.bound inLeaf ≤ capOut.impl.bound w)
      (h_scale : ∀ {σ : Type} (kind : RecordMetricSpec σ),
        kind.UserMetadataCoherent (capIn.metricSpec inLeaf) →
        kind.scale? = some scale)
  | userMap
      (h_mode_in : capIn.recordMetricMode inLeaf = .user)
      (h_mode_out : capOut.recordMetricMode w = .user)
      (h_fin_in : capOut.HasSourceBound w → capIn.HasSourceBound inLeaf)
      (h_bound : capIn.impl.bound inLeaf ≤ capOut.impl.bound w)
      (h_userMap_tr : ∀ {σ : Type} (kind : RecordMetricSpec σ)
        (proj : σ → capIn.impl.Row) (Valid : σ → Prop),
        kind.UserMapCoherentOn (capIn.metricSpec inLeaf) proj Valid →
        kind.UserMapCoherentOn (capOut.metricSpec w)
          (fun s => translator (proj s)) Valid)
      (h_userMetadata_tr : ∀ {σ : Type} (kind : RecordMetricSpec σ),
        kind.UserMetadataCoherent (capIn.metricSpec inLeaf) →
        kind.UserMetadataCoherent (capOut.metricSpec w))

/-- Paired, validity-conditioned cross-user view.

    Some typed accessors are total by defaulting malformed records, so their
    metric correspondence cannot be asserted for every raw record. This mode
    keeps endpoint validity explicit and lets the alignment interpreter
    register a conditional member witness against the existing canonical
    source. User grouping and user-id projections come entirely from the metric
    descriptors. -/
structure ConditionalUserViewMetricMode
    {inTys : List CoreTy} {env env' : Env inTys}
    {tyOut : CoreTy} {w w' : tyOut.denote}
    (records : OutputRecordsViewProvenance env env' w w') : Type 1 where
  inputMode : records.capIn.recordMetricMode records.inLeaf = .user
  outputMode : records.capOut.recordMetricMode w = .user
  finiteInput : records.capOut.HasSourceBound w →
    records.capIn.HasSourceBound records.inLeaf
  boundMono : records.capIn.impl.bound records.inLeaf ≤
    records.capOut.impl.bound w
  ValidRow : records.capIn.impl.Row → Prop
  validLeft : ∀ row ∈ records.capIn.impl.records records.inLeaf,
    ValidRow row
  validRight : ∀ row ∈ records.capIn.impl.records records.inLeaf',
    ValidRow row
  mapNonexp : ∀ xs ys : List records.capIn.impl.Row,
    (∀ row ∈ xs, ValidRow row) →
    (∀ row ∈ ys, ValidRow row) →
    (records.capOut.recordMetric w).dist
        (xs.map records.translator) (ys.map records.translator) ≤
      (records.capIn.recordMetric records.inLeaf).dist xs ys
  userMapOn : (records.capIn.metricSpec records.inLeaf).UserMapCoherentOn
    (records.capOut.metricSpec w) records.translator ValidRow
  userMetadata : (records.capIn.metricSpec records.inLeaf).UserMetadataCoherent
    (records.capOut.metricSpec w)

/-- LCS-map smart constructor: when both sides are `.lcs`-kinded the
    translator nonexpansiveness is `lcsDist_map_le`. -/
noncomputable def ViewMetricMode.lcsMap
    {tyIn tyOut : CoreTy} {capIn : RecordCap tyIn}
    {inLeaf : tyIn.denote} {capOut : RecordCap tyOut}
    {translator : capIn.impl.Row → capOut.impl.Row} {w : tyOut.denote}
    (h_kind_in : capIn.recordMetricMode inLeaf = .lcs)
    (h_kind_out : capOut.recordMetricMode w = .lcs)
    (h_fin_in : capOut.HasSourceBound w → capIn.HasSourceBound inLeaf)
    (h_bound : capIn.impl.bound inLeaf ≤ capOut.impl.bound w) :
    ViewMetricMode capIn inLeaf capOut translator w :=
  .preserving (h_kind_in.trans h_kind_out.symm) h_fin_in h_bound
    (fun xs ys => by
      rw [RecordCap.recordMetric_eq_lcs_of_mode _ _ h_kind_out,
          RecordCap.recordMetric_eq_lcs_of_mode _ _ h_kind_in]
      exact lcsDist_map_le _ _ _)
    (fun kind proj Valid _hcoh => by
      unfold RecordMetricSpec.UserMapCoherentOn
      rw [(capOut.metricSpec w).userGrouping?_eq_none_of_mode_lcs
        h_kind_out]
      trivial)
    (fun kind _hmeta => by
      unfold RecordMetricSpec.UserMetadataCoherent
      rw [(capOut.metricSpec w).userGrouping?_eq_none_of_mode_lcs
        h_kind_out]
      trivial)

/-- A view with no source bound and an LCS output needs no metric-side
    evidence. User-map and metadata obligations are vacuous because an LCS
    descriptor has no user grouping. -/
noncomputable def ViewMetricMode.noSourceBoundLcs
    {tyIn tyOut : CoreTy} {capIn : RecordCap tyIn}
    {inLeaf : tyIn.denote} {capOut : RecordCap tyOut}
    {translator : capIn.impl.Row → capOut.impl.Row} {w : tyOut.denote}
    (h : ¬ capOut.HasSourceBound w)
    (h_kind_out : capOut.recordMetricMode w = .lcs) :
    ViewMetricMode capIn inLeaf capOut translator w :=
  .noSourceBound h (fun kind proj Valid _hcoh => by
    unfold RecordMetricSpec.UserMapCoherentOn
    rw [(capOut.metricSpec w).userGrouping?_eq_none_of_mode_lcs h_kind_out]
    trivial)
    (fun kind _hmeta => by
      unfold RecordMetricSpec.UserMetadataCoherent
      rw [(capOut.metricSpec w).userGrouping?_eq_none_of_mode_lcs h_kind_out]
      trivial)

/-! ### Binary view-only zip provenance

`OutputZip2ViewProvenance` describes a binary transformation between
arbitrary record sequences. -/

/-- **Generic binary view-only zip provenance** for an arbitrary output
    `RecordCap`. -/
structure OutputZip2ViewProvenance
    {Γ : List CoreTy} {ty : CoreTy} (env env' : Env Γ)
    (w w' : ty.denote) : Type 1 where
  ty_in₁ : CoreTy
  ty_in₂ : CoreTy
  refIn₁ : Ref Γ ty_in₁
  refIn₂ : Ref Γ ty_in₂
  capIn₁ : RecordCap ty_in₁
  capIn₂ : RecordCap ty_in₂
  capOut : RecordCap ty
  translator : capIn₁.impl.Row → capIn₂.impl.Row → capOut.impl.Row
  h_align : capOut.align w = capIn₁.align (env.lookup refIn₁)
  h_align' : capOut.align w' = capIn₁.align (env'.lookup refIn₁)
  h_align_in_env : capIn₁.align (env.lookup refIn₁) =
    capIn₂.align (env.lookup refIn₂)
  h_records : capOut.impl.records w =
    List.zipWith translator
      (capIn₁.impl.records (env.lookup refIn₁))
      (capIn₂.impl.records (env.lookup refIn₂))
  h_records' : capOut.impl.records w' =
    List.zipWith translator
      (capIn₁.impl.records (env'.lookup refIn₁))
      (capIn₂.impl.records (env'.lookup refIn₂))

/-- Shape shared by the two one-run witnesses for a binary records view. -/
structure LocalZip2ViewShape (Γ : List CoreTy) (ty : CoreTy) : Type 1 where
  ty_in₁ : CoreTy
  ty_in₂ : CoreTy
  refIn₁ : Ref Γ ty_in₁
  refIn₂ : Ref Γ ty_in₂
  capIn₁ : RecordCap ty_in₁
  capIn₂ : RecordCap ty_in₂
  capOut : RecordCap ty
  translator : capIn₁.impl.Row → capIn₂.impl.Row → capOut.impl.Row

/-- One-run side of `OutputZip2ViewProvenance`.

The same-source input alignment equation is local to this run. The
paired interpreter uses the left equation for the relational
constructor; the right equation records the corresponding local
same-source evidence. -/
structure LocalZip2ViewProvenance
    {Γ : List CoreTy} {ty : CoreTy}
    (shape : LocalZip2ViewShape Γ ty)
    (env : Env Γ) (w : ty.denote) : Type 1 where
  h_align : shape.capOut.align w =
    shape.capIn₁.align (env.lookup shape.refIn₁)
  h_align_in_env : shape.capIn₁.align (env.lookup shape.refIn₁) =
    shape.capIn₂.align (env.lookup shape.refIn₂)
  h_records : shape.capOut.impl.records w =
    List.zipWith shape.translator
      (shape.capIn₁.impl.records (env.lookup shape.refIn₁))
      (shape.capIn₂.impl.records (env.lookup shape.refIn₂))

/-- Pair two one-run binary records witnesses into the existing relational
    provenance consumed by `OutputSourceUpdate.binaryViewSidecar`. -/
@[inline] noncomputable def LocalZip2ViewProvenance.pair
    {Γ : List CoreTy} {ty : CoreTy}
    {shape : LocalZip2ViewShape Γ ty}
    {env env' : Env Γ} {w w' : ty.denote}
    (lhs : LocalZip2ViewProvenance shape env w)
    (rhs : LocalZip2ViewProvenance shape env' w') :
    OutputZip2ViewProvenance env env' w w' :=
  { ty_in₁ := shape.ty_in₁
    ty_in₂ := shape.ty_in₂
    refIn₁ := shape.refIn₁
    refIn₂ := shape.refIn₂
    capIn₁ := shape.capIn₁
    capIn₂ := shape.capIn₂
    capOut := shape.capOut
    translator := shape.translator
    h_align := lhs.h_align
    h_align' := rhs.h_align
    h_align_in_env := lhs.h_align_in_env
    h_records := lhs.h_records
    h_records' := rhs.h_records }

/-- Shape shared by two one-run witnesses for a fresh source.

The fresh align id may depend on the starting counter, but not on the
environment or output value. This keeps left/right compatibility in the
shape instead of asking rule proofs for a paired equality. -/
structure LocalFreshShape (Γ : List CoreTy) (ty : CoreTy) : Type 1 where
  capOut : RecordCap ty
  fresh : ℕ → ℕ

/-- Binary analogue of `ViewMetricMode`. The `lcsZip` arm records the output
    metric mode explicitly. Only the first input is the metric anchor; the
    second input may use a different record metric when provenance establishes
    the same canonical source. -/
inductive Zip2ViewMetricMode {tyIn₁ tyIn₂ tyOut : CoreTy}
    (capIn₁ : RecordCap tyIn₁) (inLeaf₁ : tyIn₁.denote)
    (capIn₂ : RecordCap tyIn₂) (inLeaf₂ : tyIn₂.denote)
    (capOut : RecordCap tyOut)
    (translator : capIn₁.impl.Row → capIn₂.impl.Row → capOut.impl.Row)
    (w : tyOut.denote) : Prop where
  | noSourceBound
      (h : ¬ capOut.HasSourceBound w)
      (h_userMap_tr : ∀ {σ : Type} (kind : RecordMetricSpec σ)
        (proj₁ : σ → capIn₁.impl.Row) (proj₂ : σ → capIn₂.impl.Row)
        (Valid : σ → Prop),
        kind.UserMapCoherentOn (capIn₁.metricSpec inLeaf₁) proj₁ Valid →
        kind.UserMapCoherentOn (capOut.metricSpec w)
          (fun s => translator (proj₁ s) (proj₂ s)) Valid)
      (h_userMetadata_tr : ∀ {σ : Type} (kind : RecordMetricSpec σ),
        kind.UserMetadataCoherent (capIn₁.metricSpec inLeaf₁) →
        kind.UserMetadataCoherent (capOut.metricSpec w))
  | lcsZip
      (h_kind_in1 : capIn₁.recordMetricMode inLeaf₁ = .lcs)
      (h_kind_out : capOut.recordMetricMode w = .lcs)
      (h_fin_in : capOut.HasSourceBound w →
        capIn₁.HasSourceBound inLeaf₁)
      (h_bound : capIn₁.impl.bound inLeaf₁ ≤
        capOut.impl.bound w)
  | userMap
      (h_mode_in1 : capIn₁.recordMetricMode inLeaf₁ = .user)
      (h_mode_out : capOut.recordMetricMode w = .user)
      (h_fin_in : capOut.HasSourceBound w →
        capIn₁.HasSourceBound inLeaf₁)
      (h_bound : capIn₁.impl.bound inLeaf₁ ≤ capOut.impl.bound w)
      (h_userMap_tr : ∀ {σ : Type} (kind : RecordMetricSpec σ)
        (proj₁ : σ → capIn₁.impl.Row) (proj₂ : σ → capIn₂.impl.Row)
        (Valid : σ → Prop),
        kind.UserMapCoherentOn (capIn₁.metricSpec inLeaf₁) proj₁ Valid →
        kind.UserMapCoherentOn (capOut.metricSpec w)
          (fun s => translator (proj₁ s) (proj₂ s)) Valid)
      (h_userMetadata_tr : ∀ {σ : Type} (kind : RecordMetricSpec σ),
        kind.UserMetadataCoherent (capIn₁.metricSpec inLeaf₁) →
        kind.UserMetadataCoherent (capOut.metricSpec w))

/-- A binary view with no source bound and an LCS output has vacuous
    user-map and metadata obligations. -/
noncomputable def Zip2ViewMetricMode.noSourceBoundLcs
    {tyIn₁ tyIn₂ tyOut : CoreTy}
    {capIn₁ : RecordCap tyIn₁} {inLeaf₁ : tyIn₁.denote}
    {capIn₂ : RecordCap tyIn₂} {inLeaf₂ : tyIn₂.denote}
    {capOut : RecordCap tyOut}
    {translator : capIn₁.impl.Row → capIn₂.impl.Row → capOut.impl.Row}
    {w : tyOut.denote}
    (h : ¬ capOut.HasSourceBound w)
    (h_kind_out : capOut.recordMetricMode w = .lcs) :
    Zip2ViewMetricMode capIn₁ inLeaf₁ capIn₂ inLeaf₂ capOut translator w :=
  .noSourceBound h (fun kind proj₁ proj₂ Valid _hcoh => by
    unfold RecordMetricSpec.UserMapCoherentOn
    rw [(capOut.metricSpec w).userGrouping?_eq_none_of_mode_lcs h_kind_out]
    trivial)
    (fun kind _hmeta => by
      unfold RecordMetricSpec.UserMetadataCoherent
      rw [(capOut.metricSpec w).userGrouping?_eq_none_of_mode_lcs h_kind_out]
      trivial)

theorem List.zipWith_map_same {α β γ δ : Type _}
    (f : β → γ → δ) (g : α → β) (h : α → γ) :
    ∀ (l : List α),
      List.zipWith f (l.map g) (l.map h) =
        l.map (fun x => f (g x) (h x))
  | [] => rfl
  | a :: as => by
      simp [List.map, List.zipWith_map_same f g h as]

end PrivJail
