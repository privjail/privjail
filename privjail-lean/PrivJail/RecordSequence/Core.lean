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

import PrivJail.Semantics

namespace PrivJail

/-! ## Record sequence capability contract

This module contains only the fixed, term-independent contract. Concrete
`PrivNDArray`, `PrivSeries`, and `PrivDataFrame` implementations live in the
corresponding modules under `PrivJail.RecordSequence`.
-/

/-- Public description of user grouping for an arbitrary record type.

`userId` projects a record to its canonical user identifier. `none` is a
valid identifier and represents records whose concrete representation has no
user-id cell. `maxFreq` is public source-validity metadata; it is not part of
the metric itself. -/
structure UserGrouping (Row : Type) where
  userId : Row → Option RawValue
  maxFreq : Option ℕ

/-- Coarse, record-type-independent metric mode. Concrete user-id
representations are carried by `UserGrouping`, not by this tag. -/
inductive RecordMetricMode where
  | lcs
  | user
  deriving DecidableEq

/-- Algebraic descriptor for the metric carried by a record source.

The descriptor is open over `Row`: future record-capable terms provide the
same fields and laws without adding constructors to generic alignment code.
The optional user grouping distinguishes ordinary LCS sequences from
user-level sequences and carries the canonical user-id projection. -/
structure RecordMetricSpec (Row : Type) where
  metric : Metric (List Row)
  Valid : List Row → Prop
  filter_nonexp : Metric.FilterNonexp metric
  scale? : Option ℕ
  userGrouping? : Option (UserGrouping Row)
  metric_eq_lcs : userGrouping? = none → metric = Metric.lcs
  metric_eq_userBatchBy : ∀ {grouping : UserGrouping Row},
    userGrouping? = some grouping →
      metric = Metric.userBatchBy grouping.userId
  scale_eq_one : userGrouping? = none → scale? = some 1
  lcs_dist_le_scale_metric :
    ∀ {scale : ℕ}, scale? = some scale →
      ∀ {xs ys : List Row}, Valid xs → Valid ys →
        Metric.lcs.dist xs ys ≤ scale * metric.dist xs ys

namespace RecordMetricSpec

/-- Canonical ordinary-record descriptor. -/
@[reducible] noncomputable def lcs {Row : Type} : RecordMetricSpec Row where
  metric := Metric.lcs
  Valid := fun _ => True
  filter_nonexp := Metric.lcs_filter_nonexp
  scale? := some 1
  userGrouping? := none
  metric_eq_lcs := fun _ => rfl
  metric_eq_userBatchBy := by simp
  scale_eq_one := fun _ => rfl
  lcs_dist_le_scale_metric := by
    intro scale hscale xs ys _ _
    simp only [Option.some.injEq] at hscale
    subst scale
    simp

@[reducible] def mode {Row : Type}
    (spec : RecordMetricSpec Row) : RecordMetricMode :=
  match spec.userGrouping? with
  | none => .lcs
  | some _ => .user

theorem userGrouping?_eq_none_of_mode_lcs {Row : Type}
    (spec : RecordMetricSpec Row)
    (h : spec.mode = .lcs) :
    spec.userGrouping? = none := by
  cases hu : spec.userGrouping? with
  | none => rfl
  | some grouping => simp [mode, hu] at h

theorem userGrouping?_isSome_of_mode_user {Row : Type}
    (spec : RecordMetricSpec Row)
    (h : spec.mode = .user) :
    spec.userGrouping?.isSome := by
  cases hu : spec.userGrouping? with
  | none => simp [mode, hu] at h
  | some grouping => simp

theorem mode_eq_user_of_userGrouping?_isSome {Row : Type}
    (spec : RecordMetricSpec Row) (h : spec.userGrouping?.isSome) :
    spec.mode = .user := by
  cases hu : spec.userGrouping? with
  | none => simp [hu] at h
  | some grouping => simp [mode, hu]

/-- An LCS-kinded descriptor denotes the canonical LCS metric. -/
theorem metric_eq_lcs_of_mode {Row : Type} (spec : RecordMetricSpec Row)
    (h : spec.mode = .lcs) :
    spec.metric = Metric.lcs :=
  spec.metric_eq_lcs (spec.userGrouping?_eq_none_of_mode_lcs h)

theorem scale?_eq_some_one_of_mode_lcs {Row : Type}
    (spec : RecordMetricSpec Row) (h : spec.mode = .lcs) :
    spec.scale? = some 1 :=
  spec.scale_eq_one (spec.userGrouping?_eq_none_of_mode_lcs h)

theorem lcs_dist_le_scale_metric_of_scale {Row : Type}
    (spec : RecordMetricSpec Row) {scale : ℕ}
    (hscale : spec.scale? = some scale)
    {xs ys : List Row}
    (hvalid_xs : spec.Valid xs) (hvalid_ys : spec.Valid ys) :
    Metric.lcs.dist xs ys ≤ scale * spec.metric.dist xs ys :=
  spec.lcs_dist_le_scale_metric hscale hvalid_xs hvalid_ys

theorem lcs_map_dist_le_scale_metric_of_scale
    {Row Out : Type} (spec : RecordMetricSpec Row) {scale : ℕ}
    (hscale : spec.scale? = some scale) (proj : Row → Out)
    {xs ys : List Row}
    (hvalid_xs : spec.Valid xs) (hvalid_ys : spec.Valid ys) :
    Metric.lcs.dist (xs.map proj) (ys.map proj) ≤
      scale * spec.metric.dist xs ys :=
  Nat.le_trans (lcsDist_map_le proj xs ys)
    (spec.lcs_dist_le_scale_metric_of_scale hscale hvalid_xs hvalid_ys)

theorem lcs_dist_le_metric_of_mode {Row : Type}
    (spec : RecordMetricSpec Row)
    (hk : spec.mode = .lcs)
    (xs ys : List Row) :
    Metric.lcs.dist xs ys ≤ spec.metric.dist xs ys := by
  rw [spec.metric_eq_lcs_of_mode hk]

theorem lcs_bound_of_mode {Row : Type}
    (spec : RecordMetricSpec Row)
    (hk : spec.mode = .lcs)
    {xs ys : List Row} {B : ℕ}
    (hB : spec.metric.dist xs ys ≤ B) :
    Metric.lcs.dist xs ys ≤ B :=
  Nat.le_trans (spec.lcs_dist_le_metric_of_mode hk xs ys) hB

/-- Pointwise user-id preservation, without a metric or validity claim. -/
def UserIdMap {Src Dst : Type}
    (src : RecordMetricSpec Src) (dst : RecordMetricSpec Dst)
    (f : Src → Dst) : Prop :=
  match dst.userGrouping? with
  | none => True
  | some dstGrouping =>
      ∃ srcGrouping,
        src.userGrouping? = some srcGrouping ∧
        ∀ row, dstGrouping.userId (f row) = srcGrouping.userId row

/-- A coherent user map additionally preserves the selected user metric.

The obligation is vacuous for a non-user destination. Operation proofs
compose coherent maps rather than inspecting record representations. -/
def UserMapCoherent {Src Dst : Type}
    (src : RecordMetricSpec Src) (dst : RecordMetricSpec Dst)
    (f : Src → Dst) : Prop :=
  match dst.userGrouping? with
  | none => True
  | some dstGrouping =>
      ∃ srcGrouping,
        src.userGrouping? = some srcGrouping ∧
        (∀ row, dstGrouping.userId (f row) = srcGrouping.userId row) ∧
        ∀ xs ys,
          dst.metric.dist (xs.map f) (ys.map f) ≤ src.metric.dist xs ys

/-- Pointwise user-id preservation implies global metric coherence because
both user descriptors select the canonical user-batch metric. -/
theorem UserIdMap.toUserMapCoherent {Src Dst : Type}
    {src : RecordMetricSpec Src} {dst : RecordMetricSpec Dst}
    {f : Src → Dst} (h : src.UserIdMap dst f) :
    src.UserMapCoherent dst f := by
  unfold UserIdMap at h
  unfold UserMapCoherent
  cases hd : dst.userGrouping? with
  | none => trivial
  | some dstGrouping =>
      rw [hd] at h
      obtain ⟨srcGrouping, hs, huser⟩ := h
      refine ⟨srcGrouping, hs, huser, ?_⟩
      intro xs ys
      rw [src.metric_eq_userBatchBy hs, dst.metric_eq_userBatchBy hd]
      exact Metric.userBatchBy_map_le srcGrouping.userId dstGrouping.userId
        f huser xs ys

/-- User-map coherence restricted to records satisfying `Valid`.

This is the source-registry form used for total/defaulting accessors: the
map must preserve canonical user ids and be nonexpansive on every valid
subcollection, while the registered endpoints are proved valid separately.
For ordinary maps, `Valid := fun _ => True` recovers the global contract. -/
def UserMapCoherentOn {Src Dst : Type}
    (src : RecordMetricSpec Src) (dst : RecordMetricSpec Dst)
    (f : Src → Dst) (Valid : Src → Prop) : Prop :=
  match dst.userGrouping? with
  | none => True
  | some dstGrouping =>
      ∃ srcGrouping,
        src.userGrouping? = some srcGrouping ∧
        (∀ row, Valid row →
          dstGrouping.userId (f row) = srcGrouping.userId row) ∧
        ∀ xs ys,
          (∀ row ∈ xs, Valid row) →
          (∀ row ∈ ys, Valid row) →
          dst.metric.dist (xs.map f) (ys.map f) ≤ src.metric.dist xs ys

/-- Public user-group metadata correspondence, deliberately separate from
user-id preservation and metric nonexpansiveness. Besides preserving
`maxFreq`, it requires the canonical source to supply every LCS scale needed
by the destination descriptor. A destination with no scale requirement can
therefore remain coherent with a differently scaled representation. -/
def UserMetadataCoherent {Src Dst : Type}
    (src : RecordMetricSpec Src) (dst : RecordMetricSpec Dst) : Prop :=
  match dst.userGrouping? with
  | none => True
  | some dstGrouping =>
      ∃ srcGrouping,
        src.userGrouping? = some srcGrouping ∧
        srcGrouping.maxFreq = dstGrouping.maxFreq ∧
        ∀ scale, dst.scale? = some scale → src.scale? = some scale

theorem UserMapCoherent.toUserIdMap {Src Dst : Type}
    {src : RecordMetricSpec Src} {dst : RecordMetricSpec Dst}
    {f : Src → Dst} (h : src.UserMapCoherent dst f) :
    src.UserIdMap dst f := by
  unfold UserMapCoherent at h
  unfold UserIdMap
  cases hd : dst.userGrouping? with
  | none => trivial
  | some dstGrouping =>
      rw [hd] at h
      obtain ⟨srcGrouping, hs, hkey, _⟩ := h
      exact ⟨srcGrouping, hs, hkey⟩

theorem UserMapCoherent.toOn {Src Dst : Type}
    {src : RecordMetricSpec Src} {dst : RecordMetricSpec Dst}
    {f : Src → Dst} (h : src.UserMapCoherent dst f)
    (Valid : Src → Prop) :
    src.UserMapCoherentOn dst f Valid := by
  unfold UserMapCoherent at h
  unfold UserMapCoherentOn
  cases hd : dst.userGrouping? with
  | none => trivial
  | some dstGrouping =>
      rw [hd] at h
      obtain ⟨srcGrouping, hs, hkey, hmetric⟩ := h
      exact ⟨srcGrouping, hs, fun row _ => hkey row,
        fun xs ys _ _ => hmetric xs ys⟩

theorem UserMapCoherentOn.metric_nonexp {Src Dst : Type}
    {src : RecordMetricSpec Src} {dst : RecordMetricSpec Dst}
    {f : Src → Dst} {Valid : Src → Prop}
    (h : src.UserMapCoherentOn dst f Valid)
    {dstGrouping : UserGrouping Dst}
    (hdst : dst.userGrouping? = some dstGrouping)
    {xs ys : List Src}
    (hvalid : ∀ row ∈ xs, Valid row)
    (hvalid' : ∀ row ∈ ys, Valid row) :
    dst.metric.dist (xs.map f) (ys.map f) ≤ src.metric.dist xs ys := by
  unfold UserMapCoherentOn at h
  rw [hdst] at h
  exact h.choose_spec.2.2 xs ys hvalid hvalid'

/-- A validity-conditioned user-id-preserving map is nonexpansive for the
canonical user-batch metrics selected by both descriptors. -/
theorem userMapCoherentOn_of_userId {Src Dst : Type}
    {src : RecordMetricSpec Src} {dst : RecordMetricSpec Dst}
    {srcGrouping : UserGrouping Src} {dstGrouping : UserGrouping Dst}
    (hsrc : src.userGrouping? = some srcGrouping)
    (hdst : dst.userGrouping? = some dstGrouping)
    (f : Src → Dst) (Valid : Src → Prop)
    (huser : ∀ row, Valid row →
      dstGrouping.userId (f row) = srcGrouping.userId row) :
    src.UserMapCoherentOn dst f Valid := by
  unfold UserMapCoherentOn
  rw [hdst]
  refine ⟨srcGrouping, hsrc, huser, ?_⟩
  intro xs ys hvalid hvalid'
  rw [src.metric_eq_userBatchBy hsrc, dst.metric_eq_userBatchBy hdst]
  exact Metric.userBatchBy_map_le_of_valid srcGrouping.userId
    dstGrouping.userId f Valid huser xs ys hvalid hvalid'

theorem UserMapCoherentOn.comp {A B C : Type}
    {src : RecordMetricSpec A} {mid : RecordMetricSpec B}
    {dst : RecordMetricSpec C} {f : A → B} {g : B → C}
    {Valid₁ : A → Prop} {Valid₂ : B → Prop}
    (h₁ : src.UserMapCoherentOn mid f Valid₁)
    (h₂ : mid.UserMapCoherentOn dst g Valid₂) :
    src.UserMapCoherentOn dst (g ∘ f)
      (fun row => Valid₁ row ∧ Valid₂ (f row)) := by
  unfold UserMapCoherentOn at h₁ h₂ ⊢
  cases hd : dst.userGrouping? with
  | none => trivial
  | some dstGrouping =>
      rw [hd] at h₂
      obtain ⟨midGrouping, hm, hkey₂, hmetric₂⟩ := h₂
      rw [hm] at h₁
      obtain ⟨srcGrouping, hs, hkey₁, hmetric₁⟩ := h₁
      refine ⟨srcGrouping, hs, ?_, ?_⟩
      · intro row hvalid
        exact (hkey₂ (f row) hvalid.2).trans (hkey₁ row hvalid.1)
      · intro xs ys hvalid hvalid'
        have hvalid₁ : ∀ row ∈ xs, Valid₁ row :=
          fun row hrow => (hvalid row hrow).1
        have hvalid₁' : ∀ row ∈ ys, Valid₁ row :=
          fun row hrow => (hvalid' row hrow).1
        have hvalid₂ : ∀ row ∈ xs.map f, Valid₂ row := by
          intro row hrow
          obtain ⟨source, hsource, rfl⟩ := List.mem_map.mp hrow
          exact (hvalid source hsource).2
        have hvalid₂' : ∀ row ∈ ys.map f, Valid₂ row := by
          intro row hrow
          obtain ⟨source, hsource, rfl⟩ := List.mem_map.mp hrow
          exact (hvalid' source hsource).2
        simpa [List.map_map, Function.comp_def] using
          Nat.le_trans
            (hmetric₂ (xs.map f) (ys.map f) hvalid₂ hvalid₂')
            (hmetric₁ xs ys hvalid₁ hvalid₁')

theorem userMetadataCoherent_id {Row : Type}
    (spec : RecordMetricSpec Row) :
    spec.UserMetadataCoherent spec := by
  unfold UserMetadataCoherent
  cases hu : spec.userGrouping? with
  | none => trivial
  | some grouping => exact ⟨grouping, rfl, rfl, fun _ h => h⟩

theorem UserMetadataCoherent.comp {A B C : Type}
    {src : RecordMetricSpec A} {mid : RecordMetricSpec B}
    {dst : RecordMetricSpec C}
    (h₁ : src.UserMetadataCoherent mid)
    (h₂ : mid.UserMetadataCoherent dst) :
    src.UserMetadataCoherent dst := by
  unfold UserMetadataCoherent at h₁ h₂ ⊢
  cases hd : dst.userGrouping? with
  | none => trivial
  | some dstGrouping =>
      rw [hd] at h₂
      obtain ⟨midGrouping, hm, hmf₂, hscale₂⟩ := h₂
      rw [hm] at h₁
      obtain ⟨srcGrouping, hs, hmf₁, hscale₁⟩ := h₁
      exact ⟨srcGrouping, hs, hmf₁.trans hmf₂,
        fun scale h => hscale₁ scale (hscale₂ scale h)⟩

/-- A coherent user destination may use any LCS scale already supplied by
    its canonical source descriptor. -/
theorem UserMetadataCoherent.source_scale_of_user_destination
    {Src Dst : Type}
    {src : RecordMetricSpec Src} {dst : RecordMetricSpec Dst}
    (h : src.UserMetadataCoherent dst)
    {dstGrouping : UserGrouping Dst}
    (hgroup : dst.userGrouping? = some dstGrouping)
    {scale : ℕ} (hscale : dst.scale? = some scale) :
    src.scale? = some scale := by
  unfold UserMetadataCoherent at h
  rw [hgroup] at h
  exact h.choose_spec.2.2 scale hscale

theorem UserMapCoherent.metric_nonexp {Src Dst : Type}
    {src : RecordMetricSpec Src} {dst : RecordMetricSpec Dst}
    {f : Src → Dst} (h : src.UserMapCoherent dst f)
    {dstGrouping : UserGrouping Dst}
    (hdst : dst.userGrouping? = some dstGrouping)
    (xs ys : List Src) :
    dst.metric.dist (xs.map f) (ys.map f) ≤ src.metric.dist xs ys := by
  unfold UserMapCoherent at h
  rw [hdst] at h
  exact h.choose_spec.2.2 xs ys

theorem userMapCoherent_id {Row : Type} (spec : RecordMetricSpec Row) :
    spec.UserMapCoherent spec id := by
  unfold UserMapCoherent
  cases hu : spec.userGrouping? with
  | none => trivial
  | some grouping =>
      refine ⟨grouping, rfl, fun _ => rfl, ?_⟩
      intro xs ys
      simp

theorem UserMapCoherent.comp {A B C : Type}
    {src : RecordMetricSpec A} {mid : RecordMetricSpec B}
    {dst : RecordMetricSpec C} {f : A → B} {g : B → C}
    (h₁ : src.UserMapCoherent mid f)
    (h₂ : mid.UserMapCoherent dst g) :
    src.UserMapCoherent dst (g ∘ f) := by
  unfold UserMapCoherent at h₁ h₂ ⊢
  cases hd : dst.userGrouping? with
  | none => trivial
  | some dstGrouping =>
      rw [hd] at h₂
      obtain ⟨midGrouping, hm, hkey₂, hmetric₂⟩ := h₂
      rw [hm] at h₁
      obtain ⟨srcGrouping, hs, hkey₁, hmetric₁⟩ := h₁
      refine ⟨srcGrouping, hs, ?_, ?_⟩
      · intro row
        exact (hkey₂ (f row)).trans (hkey₁ row)
      · intro xs ys
        simpa [List.map_map, Function.comp_def] using
          Nat.le_trans (hmetric₂ (xs.map f) (ys.map f))
            (hmetric₁ xs ys)

end RecordMetricSpec

/-! ### Fixed capability interface -/

/-- Getter layer for one record-bearing private term. -/
structure RecordSequenceSpec (ty : CoreTy) where
  Row : Type
  records : CoreTy.denote ty → List Row
  align : CoreTy.denote ty → ℕ
  bound : CoreTy.denote ty → ℕ
  boundOpt : CoreTy.denote ty → Option ℕ
  metricSpec : CoreTy.denote ty → RecordMetricSpec Row
  hasSourceBound : CoreTy.denote ty → Prop

/-- Law layer connecting the record getters to the core semantic relations. -/
structure RecordSequenceImpl (ty : CoreTy) extends RecordSequenceSpec ty where
  control_align : ∀ {v v' : CoreTy.denote ty},
    ControlRel ty v v' → align v = align v'
  control_bound : ∀ {v v' : CoreTy.denote ty},
    ControlRel ty v v' → bound v = bound v'
  control_boundOpt : ∀ {v v' : CoreTy.denote ty},
    ControlRel ty v v' → boundOpt v = boundOpt v'
  bound_of_boundOpt : ∀ {v : CoreTy.denote ty} {n : ℕ},
    boundOpt v = some n → bound v = n
  control_metricSpec : ∀ {v v' : CoreTy.denote ty},
    ControlRel ty v v' → metricSpec v = metricSpec v'
  control_hasSourceBound : ∀ {v v' : CoreTy.denote ty},
    ControlRel ty v v' → (hasSourceBound v ↔ hasSourceBound v')
  metadata_metric_valid : ∀ {v : CoreTy.denote ty},
    MetadataValid ty v → (metricSpec v).Valid (records v)
  boundRel_records_dist : ∀ {v v' : CoreTy.denote ty},
    BoundRel ty v v' → hasSourceBound v →
      (metricSpec v).metric.dist (records v) (records v') ≤ bound v

/-- Explicit evidence that a `CoreTy` has its canonical record sequence.
The indexed constructors are closed, making the evidence unique. -/
inductive RecordCap : CoreTy → Type 1 where
  | privNDArray : RecordCap .privNDArray
  | privSeries : RecordCap .privSeries
  | privDataFrame : RecordCap .privDataFrame

/-- Canonical registry of record-bearing leaf types. This is the only
CoreTy-wide type dispatch for record capabilities. -/
def RecordCap.canonical? : (ty : CoreTy) → Option (RecordCap ty)
  | .privNat => none
  | .privInt => none
  | .privFloat => none
  | .privDimInt => none
  | .privNDArray => some .privNDArray
  | .privSeries => some .privSeries
  | .privDataFrame => some .privDataFrame
  | .privAggNDArray => none
  | .privAggSeries => none
  | .privAggDataFrame => none
  | .pub _ => none
  | .pair _ _ => none
  | .list _ => none

theorem RecordCap.unique {ty : CoreTy} (c₁ c₂ : RecordCap ty) : c₁ = c₂ := by
  cases c₁ <;> cases c₂ <;> rfl

end PrivJail
