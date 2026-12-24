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

import PrivJail.Alignment.Semantics

/-! # `Args`-based env projection lemmas

`Args` itself lives in `PrivJail/Semantics.lean` (so the alignment
infrastructure can reference it). This file collects the projection
lemmas that thread soundness premises from program-level env predicates
to rule-level ones. -/

namespace PrivJail

/-! ### Heterogeneous `Ref` matching and `Args.findInner`

Reverse lookup helper for `Args` projection: given an outer
`Ref Γ ty`, find an inner `Ref inTys ty` such that `args.lookup` of
the inner ref equals the outer one, if such an inner ref exists.

`CoreTy` carries arbitrary `pub α` arguments and is not decidably equal, so
the comparison goes through a heterogeneous `Ref` match that returns the type
equality and `HEq` witness on success. -/

/-- `EnvControlRel` survives `lookupEnv`: control-related metadata is
    preserved when we project two related program envs onto the same
    arg list. -/
theorem Args.lookupEnv_controlRel {Γ inTys : List CoreTy}
    (args : Args Γ inTys) {env env' : Env Γ} (hctrl : EnvControlRel env env') :
    EnvControlRel (args.lookupEnv env) (args.lookupEnv env') := by
  induction args with
  | nil => exact .nil
  | cons ref _ ih => exact .cons (hctrl.lookup ref) ih

/-- The `ref`-based `MetadataValid` predicate survives `lookupEnv`.
    Primary metadata projection for rule soundness obligations. -/
theorem Args.lookupEnv_metadataValid {Γ inTys : List CoreTy}
    (args : Args Γ inTys) {env : Env Γ}
    (hmd : ∀ {ty : CoreTy} (ref : Ref Γ ty), MetadataValid ty (env.lookup ref))
    {ty : CoreTy} (ref : Ref inTys ty) :
    MetadataValid ty ((args.lookupEnv env).lookup ref) := by
  induction args generalizing ty with
  | nil => cases ref
  | cons r _ ih =>
      cases ref with
      | here => exact hmd r
      | there ref' => exact ih ref'

/-- `EnvMetadataValid` survives `lookupEnv`. -/
theorem Args.lookupEnv_envMetadataValid {Γ inTys : List CoreTy}
    (args : Args Γ inTys) {env : Env Γ}
    (henv : EnvMetadataValid env) :
    EnvMetadataValid (args.lookupEnv env) where
  metadata := fun ref => args.lookupEnv_metadataValid henv.metadata ref

/-- `EnvControlInv` survives `lookupEnv`. -/
theorem Args.lookupEnv_envControlInv {Γ inTys : List CoreTy}
    (args : Args Γ inTys) {env env' : Env Γ}
    (hinv : EnvControlInv env env') :
    EnvControlInv (args.lookupEnv env) (args.lookupEnv env') where
  control := args.lookupEnv_controlRel hinv.control
  valid := args.lookupEnv_envMetadataValid hinv.valid
  valid' := args.lookupEnv_envMetadataValid hinv.valid'

/-- `EnvBoundRel` (DB-free) survives `lookupEnv`. -/
theorem Args.lookupEnv_envBoundRel {Γ inTys : List CoreTy}
    (args : Args Γ inTys) {env env' : Env Γ}
    (hbound : EnvBoundRel env env') :
    EnvBoundRel (args.lookupEnv env) (args.lookupEnv env') where
  bound := fun {ty} ref => by
    rw [Args.lookupEnv_lookup, Args.lookupEnv_lookup]
    exact hbound.boundRel (args.lookup ref)

/-- **Core Args restriction**: the metric-free core invariant survives
    the `Args` projection — this is the lift the full invariant cannot
    soundly provide for metric-bearing fields. Cluster table is
    env-independent; witnesses reinterpret through
    `args.lookupEnv_lookup`; factor entries transport, dropping those
    whose endpoints are out of scope. -/
noncomputable def Args.lookupEnv_sourceAlignRegistry
    {Γ inTys : List CoreTy} {counter : ℕ}
    (args : Args Γ inTys) {env env' : Env Γ}
    (hcore : SourceAlignRegistry env env' counter) :
    SourceAlignRegistry (args.lookupEnv env) (args.lookupEnv env') counter where
  cluster := hcore.cluster
  alignLtRef := fun {leafTy} rref cap {leaf} hp => by
    obtain ⟨rootTy, ref, path⟩ := rref
    have hp_outer : (RecordRef.mk rootTy (args.lookup ref) path).lookup? env
        = some leaf := by
      simpa [RecordRef.lookup?, Args.lookupEnv_lookup] using hp
    exact hcore.alignLtRef ⟨rootTy, args.lookup ref, path⟩ cap hp_outer
  alignLtRef' := fun {leafTy} rref cap {leaf} hp => by
    obtain ⟨rootTy, ref, path⟩ := rref
    have hp_outer : (RecordRef.mk rootTy (args.lookup ref) path).lookup? env'
        = some leaf := by
      simpa [RecordRef.lookup?, Args.lookupEnv_lookup] using hp
    exact hcore.alignLtRef' ⟨rootTy, args.lookup ref, path⟩ cap hp_outer

/-- `SourceAlignInv` survives the `Args` projection (core + metric
    layers both transport). -/
noncomputable def Args.lookupEnv_sourceAlignInv {Γ inTys : List CoreTy}
    {counter : ℕ} (args : Args Γ inTys) {env env' : Env Γ}
    (inv : SourceAlignInv env env' counter) :
    SourceAlignInv (args.lookupEnv env) (args.lookupEnv env') counter :=
  { core := args.lookupEnv_sourceAlignRegistry inv.core
    memberMetric := MemberSourceEvidence.ofRemap inv.memberMetric
      (f := by
        intro leafTy rref cap leaf leaf' hl hl'
        exact ⟨rref.viaArgs args,
          by rw [RecordRef.lookup?_viaArgs]; exact hl,
          by rw [RecordRef.lookup?_viaArgs]; exact hl'⟩) }

end PrivJail
