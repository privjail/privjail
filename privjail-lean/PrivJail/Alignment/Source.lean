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
import Mathlib.Data.List.Forall2

/-- Head projection for `List.Forall₂` on a cons-cons input. -/
theorem _root_.List.Forall₂.head' {α β : Type _} {R : α → β → Prop}
    {a : α} {b : β} {l₁ : List α} {l₂ : List β}
    (h : List.Forall₂ R (a :: l₁) (b :: l₂)) : R a b :=
  match h with | .cons hd _ => hd

/-- Tail projection for `List.Forall₂` on a cons-cons input. -/
theorem _root_.List.Forall₂.tail' {α β : Type _} {R : α → β → Prop}
    {a : α} {b : β} {l₁ : List α} {l₂ : List β}
    (h : List.Forall₂ R (a :: l₁) (b :: l₂)) : List.Forall₂ R l₁ l₂ :=
  match h with | .cons _ tl => tl

namespace PrivJail

/-! ## Alignment source views -/

/-- Two record members observed through one bounded canonical source.

The source descriptor is open over its record type. Each member projection
is measured against the metric selected by its own canonical capability. -/
def BoundSharedSource {ty₁ ty₂ : CoreTy}
    (cap₁ : RecordCap ty₁) (cap₂ : RecordCap ty₂)
    (v₁ v₁' : CoreTy.denote ty₁) (v₂ v₂' : CoreTy.denote ty₂) : Prop :=
  ∃ (σ : Type) (metricSpec : RecordMetricSpec σ) (xs ys : List σ)
    (proj₁ : σ → cap₁.impl.Row) (proj₂ : σ → cap₂.impl.Row),
    cap₁.impl.records v₁ = xs.map proj₁ ∧
    cap₁.impl.records v₁' = ys.map proj₁ ∧
    cap₂.impl.records v₂ = xs.map proj₂ ∧
    cap₂.impl.records v₂' = ys.map proj₂ ∧
    metricSpec.metric.dist xs ys ≤ cap₁.bound v₁ ∧
    metricSpec.mode = cap₁.recordMetricMode v₁ ∧
    (∀ as bs : List σ,
      (cap₁.recordMetric v₁).dist (as.map proj₁) (bs.map proj₁) ≤
        metricSpec.metric.dist as bs) ∧
    (cap₂.HasSourceBound v₂ → ∀ as bs : List σ,
      (cap₂.recordMetric v₂).dist (as.map proj₂) (bs.map proj₂) ≤
        metricSpec.metric.dist as bs)

/-- Cross-mode provenance view anchored by the first member. -/
def SourceAlignedView {ty₁ ty₂ : CoreTy}
    (cap₁ : RecordCap ty₁) (cap₂ : RecordCap ty₂)
    (v₁ v₁' : CoreTy.denote ty₁) (v₂ v₂' : CoreTy.denote ty₂) : Prop :=
  ∃ (σ : Type) (metricSpec : RecordMetricSpec σ) (xs ys : List σ)
    (proj₁ : σ → cap₁.impl.Row) (proj₂ : σ → cap₂.impl.Row),
    cap₁.impl.records v₁ = xs.map proj₁ ∧
    cap₁.impl.records v₁' = ys.map proj₁ ∧
    cap₂.impl.records v₂ = xs.map proj₂ ∧
    cap₂.impl.records v₂' = ys.map proj₂ ∧
    metricSpec.metric.dist xs ys ≤ cap₁.bound v₁ ∧
    metricSpec.mode = cap₁.recordMetricMode v₁ ∧
    ∀ as bs : List σ,
      (cap₁.recordMetric v₁).dist (as.map proj₁) (bs.map proj₁) ≤
        metricSpec.metric.dist as bs

/-- User-level source view with generic canonical user-id coherence.

The descriptor validity predicate carries endpoint frequency constraints.
The user map may additionally require an operation-specific row predicate;
its two endpoint proofs are carried with the map, while public grouping
metadata coherence remains a separate clause. -/
def UserSourceAlignedView {ty₁ ty₂ : CoreTy}
    (cap₁ : RecordCap ty₁) (cap₂ : RecordCap ty₂)
    (v₁ v₁' : CoreTy.denote ty₁) (v₂ v₂' : CoreTy.denote ty₂) : Prop :=
  ∃ (σ : Type) (metricSpec : RecordMetricSpec σ) (xs ys : List σ)
    (proj₁ : σ → cap₁.impl.Row) (proj₂ : σ → cap₂.impl.Row),
    cap₁.impl.records v₁ = xs.map proj₁ ∧
    cap₁.impl.records v₁' = ys.map proj₁ ∧
    cap₂.impl.records v₂ = xs.map proj₂ ∧
    cap₂.impl.records v₂' = ys.map proj₂ ∧
    metricSpec.metric.dist xs ys ≤ cap₁.bound v₁ ∧
    ∃ Valid : σ → Prop,
      (∀ row ∈ xs, Valid row) ∧
      (∀ row ∈ ys, Valid row) ∧
      metricSpec.UserMapCoherentOn (cap₁.metricSpec v₁) proj₁ Valid ∧
      metricSpec.UserMetadataCoherent (cap₁.metricSpec v₁)

/-- Pairwise source queries derived from the alignment registry. -/
structure SharedRecordSources {Γ : List CoreTy} (env env' : Env Γ) : Prop where
  sharedSource :
    {leafTy₁ leafTy₂ : CoreTy} →
    (rref₁ : RecordRef Γ leafTy₁) → (cap₁ : RecordCap leafTy₁) →
    (rref₂ : RecordRef Γ leafTy₂) → (cap₂ : RecordCap leafTy₂) →
    {leaf₁ leaf₁' : leafTy₁.denote} → {leaf₂ leaf₂' : leafTy₂.denote} →
    rref₁.lookup? env = some leaf₁ → rref₁.lookup? env' = some leaf₁' →
    rref₂.lookup? env = some leaf₂ → rref₂.lookup? env' = some leaf₂' →
    cap₁.recordMetricMode leaf₁ = cap₂.recordMetricMode leaf₂ →
    cap₁.recordMetricMode leaf₁ = .lcs →
    cap₁.align leaf₁ = cap₂.align leaf₂ →
    cap₁.HasSourceBound leaf₁ →
    BoundSharedSource cap₁ cap₂ leaf₁ leaf₁' leaf₂ leaf₂'
  sourceAlignedView :
    {leafTy₁ leafTy₂ : CoreTy} →
    (rref₁ : RecordRef Γ leafTy₁) → (cap₁ : RecordCap leafTy₁) →
    (rref₂ : RecordRef Γ leafTy₂) → (cap₂ : RecordCap leafTy₂) →
    {leaf₁ leaf₁' : leafTy₁.denote} → {leaf₂ leaf₂' : leafTy₂.denote} →
    rref₁.lookup? env = some leaf₁ → rref₁.lookup? env' = some leaf₁' →
    rref₂.lookup? env = some leaf₂ → rref₂.lookup? env' = some leaf₂' →
    cap₁.recordMetricMode leaf₁ = .lcs →
    cap₁.align leaf₁ = cap₂.align leaf₂ →
    cap₁.HasSourceBound leaf₁ →
    SourceAlignedView cap₁ cap₂ leaf₁ leaf₁' leaf₂ leaf₂'
  userSourceAlignedView :
    {leafTy₁ leafTy₂ : CoreTy} →
    (rref₁ : RecordRef Γ leafTy₁) → (cap₁ : RecordCap leafTy₁) →
    (rref₂ : RecordRef Γ leafTy₂) → (cap₂ : RecordCap leafTy₂) →
    {leaf₁ leaf₁' : leafTy₁.denote} → {leaf₂ leaf₂' : leafTy₂.denote} →
    rref₁.lookup? env = some leaf₁ → rref₁.lookup? env' = some leaf₁' →
    rref₂.lookup? env = some leaf₂ → rref₂.lookup? env' = some leaf₂' →
    cap₁.IsUserLevel leaf₁ →
    cap₁.align leaf₁ = cap₂.align leaf₂ →
    cap₁.HasSourceBound leaf₁ →
    UserSourceAlignedView cap₁ cap₂ leaf₁ leaf₁' leaf₂ leaf₂'

noncomputable def SharedRecordSources.sharedSourceOfRef
    {Γ : List CoreTy} {env env' : Env Γ}
    (h : SharedRecordSources env env')
    {ty₁ ty₂ : CoreTy} (cap₁ : RecordCap ty₁) (cap₂ : RecordCap ty₂)
    (ref₁ : Ref Γ ty₁) (ref₂ : Ref Γ ty₂)
    (hmode : cap₁.recordMetricMode (env.lookup ref₁) =
      cap₂.recordMetricMode (env.lookup ref₂))
    (hlcs : cap₁.recordMetricMode (env.lookup ref₁) = .lcs)
    (halign : cap₁.align (env.lookup ref₁) = cap₂.align (env.lookup ref₂))
    (hbound : cap₁.HasSourceBound (env.lookup ref₁)) :
    BoundSharedSource cap₁ cap₂
      (env.lookup ref₁) (env'.lookup ref₁)
      (env.lookup ref₂) (env'.lookup ref₂) :=
  h.sharedSource (RecordRef.ofRef ref₁) cap₁ (RecordRef.ofRef ref₂) cap₂
    rfl rfl rfl rfl hmode hlcs halign hbound

noncomputable def SharedRecordSources.sourceAlignedViewOfRef
    {Γ : List CoreTy} {env env' : Env Γ}
    (h : SharedRecordSources env env')
    {ty₁ ty₂ : CoreTy} (cap₁ : RecordCap ty₁) (cap₂ : RecordCap ty₂)
    (ref₁ : Ref Γ ty₁) (ref₂ : Ref Γ ty₂)
    (hlcs : cap₁.recordMetricMode (env.lookup ref₁) = .lcs)
    (halign : cap₁.align (env.lookup ref₁) = cap₂.align (env.lookup ref₂))
    (hbound : cap₁.HasSourceBound (env.lookup ref₁)) :
    SourceAlignedView cap₁ cap₂
      (env.lookup ref₁) (env'.lookup ref₁)
      (env.lookup ref₂) (env'.lookup ref₂) :=
  h.sourceAlignedView (RecordRef.ofRef ref₁) cap₁
    (RecordRef.ofRef ref₂) cap₂ rfl rfl rfl rfl hlcs halign hbound

noncomputable def SharedRecordSources.userSourceAlignedViewOfRef
    {Γ : List CoreTy} {env env' : Env Γ}
    (h : SharedRecordSources env env')
    {ty₁ ty₂ : CoreTy} (cap₁ : RecordCap ty₁) (cap₂ : RecordCap ty₂)
    (ref₁ : Ref Γ ty₁) (ref₂ : Ref Γ ty₂)
    (huser : cap₁.IsUserLevel (env.lookup ref₁))
    (halign : cap₁.align (env.lookup ref₁) = cap₂.align (env.lookup ref₂))
    (hbound : cap₁.HasSourceBound (env.lookup ref₁)) :
    UserSourceAlignedView cap₁ cap₂
      (env.lookup ref₁) (env'.lookup ref₁)
      (env.lookup ref₂) (env'.lookup ref₂) :=
  h.userSourceAlignedView (RecordRef.ofRef ref₁) cap₁
    (RecordRef.ofRef ref₂) cap₂ rfl rfl rfl rfl huser halign hbound

/-- A record member shares its own canonical source. The construction uses
only capability fields and laws; no concrete term dispatch is needed. -/
noncomputable def BoundSharedSource.self {ty : CoreTy}
    (cap₁ cap₂ : RecordCap ty) {v v' : CoreTy.denote ty}
    (hboundRel : BoundRel ty v v')
    (hbound : cap₁.HasSourceBound v) :
    BoundSharedSource cap₁ cap₂ v v' v v' := by
  have hcap : cap₂ = cap₁ := RecordCap.unique cap₂ cap₁
  subst cap₂
  refine ⟨cap₁.impl.Row, cap₁.metricSpec v,
    cap₁.impl.records v, cap₁.impl.records v', id, id,
    (List.map_id _).symm, (List.map_id _).symm,
    (List.map_id _).symm, (List.map_id _).symm,
    cap₁.boundRel_records_dist hboundRel hbound, rfl, ?_, ?_⟩
  · intro as bs
    simp [List.map_id]
  · intro _ as bs
    simp [List.map_id]

/-- Re-root shared-source queries through an environment remap. -/
noncomputable def SharedRecordSources.ofRemap
    {Γ Γ' : List CoreTy} {env env' : Env Γ} {env₂ env₂' : Env Γ'}
    (old : SharedRecordSources env env')
    (f : ∀ {leafTy : CoreTy} (rref : RecordRef Γ' leafTy)
      (_cap : RecordCap leafTy) {leaf leaf' : leafTy.denote},
      rref.lookup? env₂ = some leaf → rref.lookup? env₂' = some leaf' →
      Σ' rref' : RecordRef Γ leafTy,
        rref'.lookup? env = some leaf ∧ rref'.lookup? env' = some leaf') :
    SharedRecordSources env₂ env₂' where
  sharedSource := by
    intro leafTy₁ leafTy₂ rref₁ cap₁ rref₂ cap₂ leaf₁ leaf₁' leaf₂ leaf₂'
      hl₁ hl₁' hl₂ hl₂' hmode hlcs halign hbound
    obtain ⟨rref₁', h₁, h₁'⟩ := f rref₁ cap₁ hl₁ hl₁'
    obtain ⟨rref₂', h₂, h₂'⟩ := f rref₂ cap₂ hl₂ hl₂'
    exact old.sharedSource rref₁' cap₁ rref₂' cap₂ h₁ h₁' h₂ h₂'
      hmode hlcs halign hbound
  sourceAlignedView := by
    intro leafTy₁ leafTy₂ rref₁ cap₁ rref₂ cap₂ leaf₁ leaf₁' leaf₂ leaf₂'
      hl₁ hl₁' hl₂ hl₂' hlcs halign hbound
    obtain ⟨rref₁', h₁, h₁'⟩ := f rref₁ cap₁ hl₁ hl₁'
    obtain ⟨rref₂', h₂, h₂'⟩ := f rref₂ cap₂ hl₂ hl₂'
    exact old.sourceAlignedView rref₁' cap₁ rref₂' cap₂ h₁ h₁' h₂ h₂'
      hlcs halign hbound
  userSourceAlignedView := by
    intro leafTy₁ leafTy₂ rref₁ cap₁ rref₂ cap₂ leaf₁ leaf₁' leaf₂ leaf₂'
      hl₁ hl₁' hl₂ hl₂' huser halign hbound
    obtain ⟨rref₁', h₁, h₁'⟩ := f rref₁ cap₁ hl₁ hl₁'
    obtain ⟨rref₂', h₂, h₂'⟩ := f rref₂ cap₂ hl₂ hl₂'
    exact old.userSourceAlignedView rref₁' cap₁ rref₂' cap₂ h₁ h₁' h₂ h₂'
      huser halign hbound

end PrivJail
