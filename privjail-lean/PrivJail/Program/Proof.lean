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

import PrivJail.Program.Core
import PrivJail.RuleHelpers
import Mathlib.Data.List.Forall2

/-! # `PrivJail/Program/Proof.lean`

Proof-only infrastructure for `PrivJail/Program/Core.lean`. The runtime
core stays free of theorems; this file carries the
`ProgramSound` inductive, metadata preservation, control stability,
DB-level output guarantee, and composed-rule lifts. -/

namespace PrivJail

/-! ### `ProgramSound`

Proof-only companion to `Program`. Mirrors the AST so each
`Rule`-application slot can carry its own `RuleSoundness`, without
forcing `Program` itself to be `noncomputable`. Runtime
(`Program.eval`, `DBProgram.eval`) ignores this; only the
`Program.sound_*` / `Program.eval_*` theorems consume it. The
`.branch` case has no `stable` premise — stability is automatic
because `cond` is a `Ref` to a `.pub Bool` slot and `EnvControlRel`
preserves public values exactly. -/
inductive ProgramSound : {Γ : List CoreTy} → {ty : CoreTy} →
    Program Γ ty → Type 1 where
  | var {Γ ty} (ref : Ref Γ ty) : ProgramSound (.var ref)
  | letBind {Γ ty₁ ty₂} {p : Program Γ ty₁}
      {body : Program (ty₁ :: Γ) ty₂} :
      ProgramSound p → ProgramSound body → ProgramSound (.letBind p body)
  | pair {Γ ty₁ ty₂} (left : Ref Γ ty₁) (right : Ref Γ ty₂) :
      ProgramSound (.pair left right)
  | fst {Γ ty₁ ty₂} (pairRef : Ref Γ (.pair ty₁ ty₂)) :
      ProgramSound (.fst pairRef)
  | snd {Γ ty₁ ty₂} (pairRef : Ref Γ (.pair ty₁ ty₂)) :
      ProgramSound (.snd pairRef)
  | listGet {Γ a} (indexRef : Ref Γ (.pub Nat))
      (listRef : Ref Γ (.list a)) :
      ProgramSound (.listGet indexRef listRef)
  | pubLit {Γ : List CoreTy} {α : Type} (v : α) :
      ProgramSound (.pubLit (Γ := Γ) v)
  | rule {Γ inTys outTy} {r : Rule inTys outTy} {args : Args Γ inTys} :
      RuleSoundness r.impl → ProgramSound (.rule r args)
  | branch {Γ ty} {cond : Ref Γ (.pub Bool)}
      {thenP elseP : Program Γ ty} :
      ProgramSound thenP → ProgramSound elseP →
      ProgramSound (.branch cond thenP elseP)

namespace Program

/-! ### Metadata validity (single-database invariant)

`Program.eval_control` uses this invariant for each successful subprogram
before applying a rule's `control_sound`, whose context includes the bundled
`MetadataValid` facts. -/

/-- Output metadata-validity preservation. Tracks `MetadataValid` (bundled
    shape, domain, size, finiteness, and provenance) through a successful
    program evaluation starting from an `EnvMetadataValid` env. The `rule`
    case delegates directly to `rsound.metadata_sound`; composite cases
    preserve all five components. -/
private theorem eval_metadataValid
    {Γ : List CoreTy} {ty : CoreTy}
    {p : Program Γ ty}
    (psound : ProgramSound p)
    {env : Env Γ} (counter : ℕ) (envVal : EnvMetadataValid env)
    {v : CoreTy.denote ty} {counter' : ℕ}
    (h_eval : p.eval env counter = (.ok v, counter')) :
    MetadataValid ty v := by
  induction psound generalizing counter counter' with
  | var ref =>
      simp [Program.eval] at h_eval
      obtain ⟨hv, _⟩ := h_eval; subst hv
      exact envVal.metadata ref
  | @letBind _ _ _ p _ _ _ ihp ihbody =>
      simp [Program.eval] at h_eval
      generalize hp : p.eval env counter = rp at h_eval
      obtain ⟨pv?, pc⟩ := rp
      cases pv? with
      | error e => simp at h_eval
      | ok pv =>
          simp at h_eval
          have hp_meta := ihp counter envVal hp
          exact ihbody pc (EnvMetadataValid.consMetadata hp_meta envVal) h_eval
  | pair left right =>
      simp [Program.eval] at h_eval
      obtain ⟨hv, _⟩ := h_eval; subst hv
      have hleft := envVal.metadata left
      have hright := envVal.metadata right
      exact MetadataValid.mk
        ⟨MetadataValid.shape hleft, MetadataValid.shape hright⟩
        ⟨MetadataValid.domain hleft, MetadataValid.domain hright⟩
        ⟨MetadataValid.size hleft, MetadataValid.size hright⟩
        ⟨MetadataValid.finite hleft, MetadataValid.finite hright⟩
        ⟨MetadataValid.provenance hleft, MetadataValid.provenance hright⟩
  | fst pairRef =>
      simp [Program.eval] at h_eval
      obtain ⟨hv, _⟩ := h_eval; subst hv
      have h := envVal.metadata pairRef
      exact MetadataValid.mk
        (MetadataValid.shape h).1
        (MetadataValid.domain h).1
        (MetadataValid.size h).1
        (MetadataValid.finite h).1
        (MetadataValid.provenance h).1
  | snd pairRef =>
      simp [Program.eval] at h_eval
      obtain ⟨hv, _⟩ := h_eval; subst hv
      have h := envVal.metadata pairRef
      exact MetadataValid.mk
        (MetadataValid.shape h).2
        (MetadataValid.domain h).2
        (MetadataValid.size h).2
        (MetadataValid.finite h).2
        (MetadataValid.provenance h).2
  | @listGet _ a indexRef listRef =>
      have hmeta := envVal.metadata listRef
      simp only [Program.eval] at h_eval
      cases hi : (env.lookup listRef)[env.lookup indexRef]? with
      | none => rw [hi] at h_eval; simp at h_eval
      | some pv =>
          rw [hi] at h_eval
          simp at h_eval
          obtain ⟨hv, _⟩ := h_eval; subst hv
          exact MetadataValid.mk
            (MetadataComponent.ShapeValid.list_get? (MetadataValid.shape hmeta) hi)
            (MetadataComponent.DomainValid.list_get? (MetadataValid.domain hmeta) hi)
            (MetadataComponent.SizeValid.list_get? (MetadataValid.size hmeta) hi)
            (MetadataComponent.FiniteValid.list_get? (MetadataValid.finite hmeta) hi)
            (MetadataComponent.ProvenanceValid.list_get? (MetadataValid.provenance hmeta) hi)
  | pubLit v =>
      simp [Program.eval] at h_eval
      obtain ⟨hv, _⟩ := h_eval; subst hv
      exact trivial
  | @rule _ _ _ _ args rsound =>
      simp [Program.eval] at h_eval
      have argsEnvVal := args.lookupEnv_envMetadataValid envVal
      exact rsound.metadata_sound argsEnvVal h_eval
  | @branch _ _ _ _ _ _ _ ih_then ih_else =>
      simp [Program.eval] at h_eval
      split at h_eval
      · exact ih_then counter envVal h_eval
      · exact ih_else counter envVal h_eval

/-- Unconditional single-run counter monotonicity for `Program.eval`.
    The rule case delegates directly to the final one-run
    `RuleSoundness.counter_sound` obligation. -/
theorem eval_counter_mono :
    ∀ {Γ : List CoreTy} {ty : CoreTy} {p : Program Γ ty}
      (_psound : ProgramSound p) (env : Env Γ) (k : ℕ),
      k ≤ (p.eval env k).2 := by
  intro Γ ty p _psound
  induction _psound with
  | var _ => intro _env _k; exact Nat.le_refl _
  | @letBind _ _ _ p _ psp _ ih_p ih_body =>
      intro env k
      simp only [Program.eval]
      have hp_mono := ih_p env k
      generalize hp_eval : p.eval env k = rp
      rw [hp_eval] at hp_mono
      obtain ⟨pv?, pc⟩ := rp
      cases pv? with
      | error _ => simp; exact hp_mono
      | ok pv =>
          simp only
          exact Nat.le_trans hp_mono
            (ih_body (.cons pv env) _)
  | pair _ _ => intro _env _k; exact Nat.le_refl _
  | fst _ => intro _env _k; exact Nat.le_refl _
  | snd _ => intro _env _k; exact Nat.le_refl _
  | listGet _ _ =>
      intro _env _k
      simp only [Program.eval]
      split <;> exact Nat.le_refl _
  | pubLit _v => intro _env _k; exact Nat.le_refl _
  | @rule _ _ _ _ args rsound =>
      intro env k
      simp only [Program.eval]
      exact rsound.counter_sound (args.lookupEnv env) k
  | @branch _ _ _ _ _ _ _ ih_then ih_else =>
      intro env k
      simp only [Program.eval]
      split
      · exact ih_then env k
      · exact ih_else env k



/-- Bundled metadata validity for the DB-derived initial value. The
    invariants are carried by `D.valid` (the `ValidInput` proof attached
    to the proof-carrying `Input` wrapper). The counter parameter `c`
    only affects the alignment slot, which `MetadataValid` does not
    constrain, so this works uniformly for every initial counter. -/
private theorem initMetadataValid {db : DBSpec} (D : db.Input) (c : ℕ) :
    MetadataValid db.initTy (db.initValue D c).fst := by
  cases db with
  | ndArray α ps maxRecords =>
      refine MetadataValid.mk ?_ ?_ ?_ trivial ?_
      · -- shape
        simp [DBSpec.initValue, DBSpec.initTy]
        cases α <;> exact ⟨D.valid.1, D.valid.2.1, D.valid.2.2.1, rfl⟩
      · -- domain
        simp only [DBSpec.initValue, DBSpec.initTy, MetadataComponent.DomainValid,
              PrivNDArray.DomainValid]
        intro rec hrec
        have hdt : rec.dtype = α := by
          rw [RawNDArrayValue.recordsAlongBottom_dtype ps
            (DBSpec.wrapNDArrayValue α D.value) rec hrec]
          cases α <;> rfl
        exact NDArrayDomain.checkRawRecord_top hdt
      · -- size
        simp only [DBSpec.initValue, DBSpec.initTy,
                   MetadataComponent.SizeValid, PrivNDArray.SizeValid]
        have hcap : recordsCappedBy maxRecords (D.value.recordsAlongBottom ps) :=
          D.valid.2.2.2
        cases α
        all_goals (
          simp only [DBSpec.wrapNDArrayValue]
          exact recordsCappedBy_of_length_eq hcap (List.length_map _))
      · -- provenance
        change True
        trivial
  | dataFrame unit columns schema maxRecords =>
      refine MetadataValid.mk ?_ ?_ ?_ D.valid.2.2.2.2.2.1 trivial
      · -- shape
        simp only [DBSpec.initValue, DBSpec.initTy,
                   MetadataComponent.ShapeValid, PrivDataFrame.ShapeValid]
        exact D.valid.2.2.2.2.2.2
      · -- domain
        simp [DBSpec.initValue, DBSpec.initTy, MetadataComponent.DomainValid,
              MetadataComponent.DomainValid,
              PrivDataFrame.DomainValid]
        exact D.valid.1
      · -- size
        simp only [DBSpec.initValue, DBSpec.initTy,
                   MetadataComponent.SizeValid, PrivDataFrame.SizeValid]
        refine ⟨D.valid.2.2.2.1, ?_⟩
        -- `db.ValidInput` rejects `.user _ (some _)` so the user-batch
        -- frequency arm of `MetadataComponent.SizeValid` is vacuous.
        have hunit := D.valid.2.2.2.2.1
        cases unit with
        | row => trivial
        | user key mf =>
            cases mf with
            | none => trivial
            | some _ => exact hunit.elim

/-- `EnvMetadataValid` on the singleton initial env built from `initMetadataValid`
    via `EnvMetadataValid.consMetadata`. Counter parameter `c` matches whatever
    counter the surrounding theorem threads through `db.initValue`. -/
private theorem initEnvMetadataValid {db : DBSpec} (D : db.Input) (c : ℕ) :
    EnvMetadataValid (.cons (db.initValue D c).fst (.nil : Env [])) :=
  EnvMetadataValid.consMetadata (initMetadataValid D c) EnvMetadataValid.nil

end Program

/-! ### Control-flow stability -/

private theorem Program.eval_control
    {Γ : List CoreTy} {ty : CoreTy}
    {p : Program Γ ty}
    (psound : ProgramSound p)
    {env env' : Env Γ} (counter : ℕ)
    (hinv : EnvControlInv env env') :
    EvalControlRel ty (p.eval env counter) (p.eval env' counter) := by
  induction psound generalizing counter with
  | var ref =>
      refine ⟨rfl, ?_⟩
      exact hinv.control.lookup ref
  | @letBind _ _ _ p _ psp _ ihp ihbody =>
      simp [Program.eval]
      generalize hp : p.eval env counter = rp
      generalize hp' : p.eval env' counter = rp'
      obtain ⟨pv?, pc⟩ := rp
      obtain ⟨pv'?, pc'⟩ := rp'
      have hctrl := ihp counter hinv
      rw [hp, hp'] at hctrl
      obtain ⟨hcounter, hmatch⟩ := hctrl
      cases pv? with
      | error e =>
          cases pv'? with
          | error e' =>
              subst hcounter
              refine ⟨rfl, ?_⟩
              show e = e'
              exact hmatch
          | ok pv' => exact hmatch.elim
      | ok pv =>
          cases pv'? with
          | error e => exact hmatch.elim
          | ok pv' =>
              subst hcounter
              have hp_meta :=
                Program.eval_metadataValid psp counter hinv.valid hp
              have hp_meta' :=
                Program.eval_metadataValid psp counter hinv.valid' hp'
              exact ihbody pc {
                control := .cons hmatch hinv.control
                valid := EnvMetadataValid.consMetadata hp_meta hinv.valid
                valid' := EnvMetadataValid.consMetadata hp_meta' hinv.valid'
              }
  | pair left right =>
      refine ⟨rfl, ?_⟩
      exact ⟨hinv.control.lookup left, hinv.control.lookup right⟩
  | fst pairRef =>
      refine ⟨rfl, ?_⟩
      exact (hinv.control.lookup pairRef).1
  | snd pairRef =>
      refine ⟨rfl, ?_⟩
      exact (hinv.control.lookup pairRef).2
  | @listGet _ a indexRef listRef =>
      have hindex : env.lookup indexRef = env'.lookup indexRef :=
        hinv.control.lookup indexRef
      have hctrlList : List.Forall₂ (ControlRel a)
          (env.lookup listRef) (env'.lookup listRef) := hinv.control.lookup listRef
      have hlen := List.Forall₂.length_eq hctrlList
      simp only [Program.eval]
      cases hi : (env.lookup listRef)[env.lookup indexRef]? with
      | none =>
          have hi' : (env'.lookup listRef)[env'.lookup indexRef]? = none := by
            rw [← hindex]
            rw [List.getElem?_eq_none_iff] at hi ⊢
            omega
          rw [hi']
          exact ⟨rfl, rfl⟩
      | some pv =>
          have ⟨pv', hi', hctrl_elt⟩ :=
            List.Forall₂.get?_rel hctrlList hi
          have hi'' : (env'.lookup listRef)[env'.lookup indexRef]? = some pv' := by
            rw [← hindex]
            exact hi'
          rw [hi'']
          exact ⟨rfl, hctrl_elt⟩
  | pubLit v =>
      simp [Program.eval, EvalControlRel, ResultControlRel, ControlRel]
  | @rule _ _ _ _ args rsound =>
      simp [Program.eval]
      exact rsound.control_sound (args.lookupEnv_envControlInv hinv)
  | @branch _ _ cond _ _ _ _ ih_then ih_else =>
      have hcond : env.lookup cond = env'.lookup cond := hinv.control.lookup cond
      cases h : env.lookup cond with
      | true =>
          have h' : env'.lookup cond = true := hcond ▸ h
          simp [Program.eval, h, h']
          exact ih_then counter hinv
      | false =>
          have h' : env'.lookup cond = false := hcond ▸ h
          simp [Program.eval, h, h']
          exact ih_else counter hinv

/-! ### Initial env invariants (DB → initial env)

For full `DBProgram`s the initial env is a singleton holding
`db.initValue D c .fst`. `Program.initMetadataValid` supports the
single-run counter proof; the helpers below establish the relational
control, bound, and source-alignment invariants used by paired execution. -/

/-- Initial env's `ControlRel` between the two DB-derived values.
    Constructed directly from the DB structure (public metadata only). -/
private theorem Program.initControlRel {db : DBSpec} (D D' : db.Input) :
    ControlRel db.initTy (db.initValue D 0).fst (db.initValue D' 0).fst := by
  cases db with
  | ndArray κ ps maxRecords =>
      show PrivNDArray.ControlRel _ _
      exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩
  | dataFrame unit columns schema maxRecords =>
      show PrivDataFrame.ControlRel _ _
      -- columns equality routed through ValidInput (D.columns = columns =
      -- D'.columns); other components are rfl since they come from the
      -- same `db` declaration.
      refine ⟨rfl, rfl, rfl, ?_, rfl, rfl⟩
      show D.value.columns = D'.value.columns
      rw [D.valid.2.2.1, D'.valid.2.2.1]

/-- Initial env's `BoundRel` on the DB-derived value, derived directly
    from DB adjacency. -/
noncomputable def Program.initBoundRel {db : DBSpec} (D D' : db.Input)
    (hAdj : db.metric.dist D D' ≤ 1) :
    BoundRel db.initTy (db.initValue D 0).fst (db.initValue D' 0).fst := by
  cases db with
  | ndArray κ ps maxRecords =>
      -- The dtype arms differ only in the dtype tag carried by
      -- `DBSpec.wrapNDArrayValue` and the corresponding
      -- `RawNDArrayValue.recordsAlongBottom_<dtype>` rewrite; neither
      -- is a semantic dtype branch. `cases κ <;>` factors them.
      show PrivNDArray.BoundRel _ _
      refine ⟨rfl, ?_⟩
      simp only [DBSpec.initValue]
      cases κ <;>
        (simp only [DBSpec.wrapNDArrayValue]
         exact Nat.le_trans (lcsDist_map_le _ _ _) hAdj)
  | dataFrame unit columns schema maxRecords =>
      show PrivDataFrame.BoundRel _ _
      refine ⟨rfl, ?_⟩
      cases unit with
      | row =>
          show Metric.lcs.dist D.value.rows D'.value.rows ≤ 1
          exact hAdj
      | user key mf =>
          show (Metric.userBatchRows key).dist D.value.rows D'.value.rows ≤ 1
          rw [← Metric.userBatch_eq_userBatchRows key D.value D'.value]
          exact hAdj

/-- Initial env's `EnvBoundRel` on the DB singleton env. -/
noncomputable def Program.initEnvBoundRel {db : DBSpec} (D D' : db.Input)
    (hAdj : db.metric.dist D D' ≤ 1) :
    EnvBoundRel (.cons (db.initValue D 0).fst (.nil : Env []))
                (.cons (db.initValue D' 0).fst .nil) where
  bound {ty} ref := by
    cases ref with
    | here => exact Program.initBoundRel D D' hAdj
    | there r => nomatch r

/-- Vacuous source invariant for the empty environment. -/
noncomputable def Program.emptySourceAlignInv :
    SourceAlignInv (.nil : Env []) .nil 0 where
  core :=
    { cluster := fun _ => none
      alignLtRef := by
        intro leafTy rref cap leaf hp
        obtain ⟨rootTy, ref, path⟩ := rref
        nomatch ref
      alignLtRef' := by
        intro leafTy rref cap leaf hp
        obtain ⟨rootTy, ref, path⟩ := rref
        nomatch ref }
  memberMetric := by
    intro leafTy rref cap leaf leaf' hp hp'
    obtain ⟨rootTy, ref, path⟩ := rref
    nomatch ref

/-- Initial env's source invariant. DB ingress chooses the canonical record
capability for the declared input term; all source construction and laws are
then supplied by the generic capability-backed fresh-source extension. -/
noncomputable def Program.initSourceAlignInv {db : DBSpec} (D D' : db.Input)
    (hAdj : db.metric.dist D D' ≤ 1) :
    SourceAlignInv (.cons (db.initValue D 0).fst (.nil : Env []))
                   (.cons (db.initValue D' 0).fst .nil)
                   (db.initValue D 0).snd := by
  have hbnd := Program.initBoundRel D D' hAdj
  have hvalid := Program.initMetadataValid D 0
  have hvalid' := Program.initMetadataValid D' 0
  cases db with
  | ndArray κ ps maxRecords =>
      simp only [DBSpec.initValue, DBSpec.initTy] at hbnd hvalid hvalid' ⊢
      exact Program.emptySourceAlignInv.consFresh RecordCap.privNDArray 0
        (by decide) rfl rfl (Nat.zero_le 0)
        (RecordCap.privNDArray.metadata_metric_valid hvalid)
        (RecordCap.privNDArray.metadata_metric_valid hvalid')
        (fun hfin => RecordCap.privNDArray.boundRel_records_dist hbnd hfin)
  | dataFrame unit columns schema maxRecords =>
      simp only [DBSpec.initValue, DBSpec.initTy] at hbnd hvalid hvalid' ⊢
      exact Program.emptySourceAlignInv.consFresh RecordCap.privDataFrame 0
        (by decide) rfl rfl (Nat.zero_le 0)
        (RecordCap.privDataFrame.metadata_metric_valid hvalid)
        (RecordCap.privDataFrame.metadata_metric_valid hvalid')
        (fun hfin => RecordCap.privDataFrame.boundRel_records_dist hbnd hfin)
theorem Program.eval_error_stable {db : DBSpec} {D D' : db.Input} {ty : CoreTy}
    (core : Program [db.initTy] ty)
    (psound : ProgramSound core)
    {e : PrivJailError}
    (h : (core.evalDB D).1 = .error e) :
    (core.evalDB D').1 = .error e := by
  have hCtrl : ControlRel db.initTy
      (db.initValue D 0).fst (db.initValue D' 0).fst := Program.initControlRel D D'
  have hcounter_eq : (db.initValue D 0).snd = (db.initValue D' 0).snd := by
    cases db <;> simp [DBSpec.initValue]
  simp only [Program.evalDB] at h ⊢
  have hctrl := Program.eval_control psound (db.initValue D 0).snd
      { control := .cons hCtrl .nil
        valid := Program.initEnvMetadataValid D 0
        valid' := Program.initEnvMetadataValid D' 0 }
  obtain ⟨_hc, hmatch⟩ := hctrl
  rw [h] at hmatch
  rw [← hcounter_eq]
  cases h' : (core.eval (Env.cons (db.initValue D' 0).fst .nil)
      (db.initValue D 0).snd).1 with
  | ok _ => rw [h'] at hmatch; exact hmatch.elim
  | error e' => rw [h'] at hmatch; rw [hmatch]

theorem Program.run_error_stable {db : DBSpec} {D D' : db.Input} {ty : CoreTy}
    (core : Program [db.initTy] ty)
    (psound : ProgramSound core)
    {e : PrivJailError}
    (h : core.runDB D = .error e) :
    core.runDB D' = .error e :=
  Program.eval_error_stable core psound h

-- `Program.output_guarantee` is stated in terms of `OutputRel` below.

/-! ### Component-wise output guarantee

`OutputRel` dispatches to **leaf-local** `OutputBounded` predicates
that live next to each `Priv*` structure. Public leaves are unconditional
equalities; private leaves are guarded by DB adjacency. There is **no
top-level adjacency wrapper** — public components inside a `pair`/`list`
remain unconditional even if the surrounding private components require
adjacency. -/

/-- User-observable output guarantee. `.pub α` components are equal
    across runs (no adjacency needed); private leaves require the
    adjacency premise `mDB.dist D D' ≤ 1`, after which the leaf's
    local `OutputBounded` predicate holds. Compound (`pair`/`list`)
    cases decompose, preserving the leaf-local guard so public
    components remain unconditional. -/
noncomputable def OutputRel {DB : Type} (mDB : Metric DB) (D D' : DB) :
    (ty : CoreTy) → CoreTy.denote ty → CoreTy.denote ty → Prop
  | .privNat, v, v' => mDB.dist D D' ≤ 1 → PrivNat.OutputBounded v v'
  | .privInt, v, v' => mDB.dist D D' ≤ 1 → PrivInt.OutputBounded v v'
  | .privFloat, v, v' => mDB.dist D D' ≤ 1 → PrivFloat.OutputBounded v v'
  | .privDimInt, v, v' => mDB.dist D D' ≤ 1 → PrivInt.OutputBounded v.base v'.base
  | .privNDArray, v, v' => mDB.dist D D' ≤ 1 → PrivNDArray.OutputBounded v v'
  | .privSeries, v, v' => mDB.dist D D' ≤ 1 → PrivSeries.OutputBounded v v'
  | .privDataFrame, v, v' => mDB.dist D D' ≤ 1 → PrivDataFrame.OutputBounded v v'
  | .privAggNDArray, v, v' => mDB.dist D D' ≤ 1 → PrivAggNDArray.OutputBounded v v'
  | .privAggSeries, v, v' => mDB.dist D D' ≤ 1 → PrivAggSeries.OutputBounded v v'
  | .privAggDataFrame, v, v' => mDB.dist D D' ≤ 1 → PrivAggDataFrame.OutputBounded v v'
  | .pub _, n, n' => n = n'
  | .pair a b, v, v' =>
      OutputRel mDB D D' a v.1 v'.1 ∧ OutputRel mDB D D' b v.2 v'.2
  | .list a, xs, ys => listForall₂ (OutputRel mDB D D' a) xs ys
where
  listForall₂ {α : Type} (R : α → α → Prop) : List α → List α → Prop
    | [], [] => True
    | x :: xs, y :: ys => R x y ∧ listForall₂ R xs ys
    | _, _ => False
/-! ### DB-free `BoundRel → OutputBounded` bridges.

`BoundRel` already carries the OutputBounded distance bound on the
observed values, so no adjacency witness is needed (the
`hAdj → OutputBounded` shape of `OutputRel` is satisfied by
ignoring `hAdj`). -/

private theorem PrivNat.boundRel_outputBounded {v v' : PrivNat}
    (hbnd : PrivNat.BoundRel v v') : PrivNat.OutputBounded v v' :=
  hbnd.2

private theorem PrivInt.boundRel_outputBounded {v v' : PrivInt}
    (hbnd : PrivInt.BoundRel v v') : PrivInt.OutputBounded v v' :=
  hbnd.2

private theorem PrivFloat.boundRel_outputBounded {v v' : PrivFloat}
    (hbnd : PrivFloat.BoundRel v v') : PrivFloat.OutputBounded v v' :=
  ⟨hbnd.1, hbnd.2.2⟩

private theorem PrivNDArray.boundRel_outputBounded {v v' : PrivNDArray}
    (hbnd : PrivNDArray.BoundRel v v') : PrivNDArray.OutputBounded v v' :=
  hbnd.2

private theorem PrivSeries.boundRel_outputBounded {v v' : PrivSeries}
    (hbnd : PrivSeries.BoundRel v v') : PrivSeries.OutputBounded v v' :=
  hbnd.2

private theorem PrivDataFrame.boundRel_outputBounded {v v' : PrivDataFrame}
    (hbnd : PrivDataFrame.BoundRel v v') : PrivDataFrame.OutputBounded v v' :=
  hbnd.2

private theorem PrivAggNDArray.boundRel_outputBounded {v v' : PrivAggNDArray}
    (hbnd : PrivAggNDArray.BoundRel v v') : PrivAggNDArray.OutputBounded v v' :=
  hbnd.2.2.2.2

private theorem PrivAggSeries.boundRel_outputBounded {v v' : PrivAggSeries}
    (hbnd : PrivAggSeries.BoundRel v v') : PrivAggSeries.OutputBounded v v' :=
  hbnd.2.2.2

private theorem PrivAggDataFrame.boundRel_outputBounded {v v' : PrivAggDataFrame}
    (hbnd : PrivAggDataFrame.BoundRel v v') : PrivAggDataFrame.OutputBounded v v' :=
  hbnd.2.2.2

namespace OutputRel

/-- Build an `OutputRel` from a `ControlRel` and an
    adjacency-conditional `BoundRel`. Private leaves consume `hAdj`
    when projecting `BoundRel` to its `OutputBounded` component;
    `.pub α` leaves are unconditional equalities; pair/list recurse. -/
private theorem ofControlRelAndBoundRelIfAdjacent {DB : Type}
    (mDB : Metric DB) (D D' : DB) :
    {ty : CoreTy} → {v v' : CoreTy.denote ty} →
    ControlRel ty v v' → (mDB.dist D D' ≤ 1 → BoundRel ty v v') →
    OutputRel mDB D D' ty v v'
  | .privNat, _, _, _, lazyBnd => fun hAdj =>
      PrivNat.boundRel_outputBounded (lazyBnd hAdj)
  | .privInt, _, _, _, lazyBnd => fun hAdj =>
      PrivInt.boundRel_outputBounded (lazyBnd hAdj)
  | .privFloat, _, _, _, lazyBnd => fun hAdj =>
      PrivFloat.boundRel_outputBounded (lazyBnd hAdj)
  | .privDimInt, _, _, _, lazyBnd => fun hAdj =>
      PrivInt.boundRel_outputBounded (lazyBnd hAdj).1
  | .privNDArray, _, _, _, lazyBnd => fun hAdj =>
      PrivNDArray.boundRel_outputBounded (lazyBnd hAdj)
  | .privSeries, _, _, _, lazyBnd => fun hAdj =>
      PrivSeries.boundRel_outputBounded (lazyBnd hAdj)
  | .privDataFrame, _, _, _, lazyBnd => fun hAdj =>
      PrivDataFrame.boundRel_outputBounded (lazyBnd hAdj)
  | .privAggNDArray, _, _, _, lazyBnd => fun hAdj =>
      PrivAggNDArray.boundRel_outputBounded (lazyBnd hAdj)
  | .privAggSeries, _, _, _, lazyBnd => fun hAdj =>
      PrivAggSeries.boundRel_outputBounded (lazyBnd hAdj)
  | .privAggDataFrame, _, _, _, lazyBnd => fun hAdj =>
      PrivAggDataFrame.boundRel_outputBounded (lazyBnd hAdj)
  | .pub _, _, _, hctrl, _ => hctrl
  | .pair _ _, _, _, hctrl, lazyBnd =>
      ⟨ofControlRelAndBoundRelIfAdjacent mDB D D' hctrl.1 (fun h => (lazyBnd h).1),
       ofControlRelAndBoundRelIfAdjacent mDB D D' hctrl.2 (fun h => (lazyBnd h).2)⟩
  | .list a, xs, ys, hctrl, lazyBnd => by
      show OutputRel.listForall₂ _ xs ys
      change List.Forall₂ (ControlRel a) xs ys at hctrl
      induction xs generalizing ys with
      | nil => cases hctrl; exact True.intro
      | cons x xs' ih =>
          cases ys with
          | nil => cases hctrl
          | cons y ys' =>
              obtain ⟨hch, hct⟩ := hctrl.cons_inversion
              have lazyBnd_head : mDB.dist D D' ≤ 1 → BoundRel a x y := fun h => by
                have := lazyBnd h
                change List.Forall₂ (BoundRel a) (x :: xs') (y :: ys') at this
                exact this.cons_inversion.1
              have lazyBnd_tail : mDB.dist D D' ≤ 1 → BoundRel (.list a) xs' ys' :=
                fun h => by
                  have := lazyBnd h
                  change List.Forall₂ (BoundRel a) (x :: xs') (y :: ys') at this
                  exact this.cons_inversion.2
              exact ⟨ofControlRelAndBoundRelIfAdjacent mDB D D' hch lazyBnd_head,
                     ih ys' lazyBnd_tail hct⟩

end OutputRel

/-! ### `Program.toImpl` / `ProgramSound.toRuleSoundness`:
    rule composition

Pack a closed-over `Program inTys outTy` (input env = `inTys`) as
a `(RuleImpl, RuleSoundness)` pair. A composed program presents the
same interface as a primitive rule, so it can be plugged into another
`Program.rule` slot. The runtime side (`toImpl`) is just
`apply env c := p.eval env c` and stays computable. The proof side
(`ProgramSound.toRuleSoundness`) is derived from `Program.eval_*` and
`Program.eval_sound`.

Composed and primitive rules share the same `Rule = (RuleImpl,
RuleSoundness)` boundary type. -/

/-! ### `Program.eval_sound` — the sole soundness recursion

Returns the output `BoundRel` together with a direct local alignment update
from the metric invariant `EnvMetricInv`. All
`Program.output_guarantee`, composed-program `toRuleSoundness`, and
rule-bundle lifts route through this function. -/

/-- Program soundness recursion over a shared input and output counter.
    Rule cases derive single-run counter monotonicity independently and pass
    it only to `RuleSoundness.align_sound`; the composed result carries the
    resulting local update directly. -/
private noncomputable def Program.eval_sound
    {Γ : List CoreTy} {ty : CoreTy}
    {env env' : Env Γ} {k : ℕ}
    (hinv : EnvMetricInv env env' k)
    {p : Program Γ ty}
    (psound : ProgramSound p)
    {v v' : CoreTy.denote ty} {k' : ℕ}
    (h_eval₁ : p.eval env k = (.ok v, k'))
    (h_eval₂ : p.eval env' k = (.ok v', k')) :
    PProd (BoundRel ty v v')
      (AlignmentEvidence env env' k k' ty v v') := by
  induction psound generalizing k k' with
  | @var _ ty ref =>
      simp [Program.eval] at h_eval₁ h_eval₂
      obtain ⟨hv₁, hc₁⟩ := h_eval₁; obtain ⟨hv₂, hc₂⟩ := h_eval₂
      subst hv₁; subst hv₂; subst hc₁
      refine ⟨hinv.bound.boundRel ref, ?_⟩
      exact alignVarAlias ref
  | @pubLit _ ty val =>
      simp [Program.eval] at h_eval₁ h_eval₂
      obtain ⟨hv₁, hc₁⟩ := h_eval₁; obtain ⟨hv₂, hc₂⟩ := h_eval₂
      subst hv₁; subst hv₂; subst hc₁
      exact ⟨trivial, alignNonRecord (Nat.le_refl _)⟩
  | @branch _ _ cond _ _ _ _ ih_then ih_else =>
      simp [Program.eval] at h_eval₁ h_eval₂
      have hcond : env.lookup cond = env'.lookup cond := hinv.control.lookup cond
      cases h : env.lookup cond with
      | true =>
          have h' : env'.lookup cond = true := hcond ▸ h
          rw [h] at h_eval₁; rw [h'] at h_eval₂
          simp at h_eval₁ h_eval₂
          exact ih_then hinv h_eval₁ h_eval₂
      | false =>
          have h' : env'.lookup cond = false := hcond ▸ h
          rw [h] at h_eval₁; rw [h'] at h_eval₂
          simp at h_eval₁ h_eval₂
          exact ih_else hinv h_eval₁ h_eval₂
  | pair left right =>
      simp [Program.eval] at h_eval₁ h_eval₂
      obtain ⟨hv, hc⟩ := h_eval₁
      obtain ⟨hv', hc'⟩ := h_eval₂
      subst hv; subst hv'; subst hc
      have hleft := hinv.bound.boundRel left
      have hright := hinv.bound.boundRel right
      refine ⟨⟨hleft, hright⟩, ?_⟩
      exact alignPairSeqCore hleft hright
        (alignVarAlias left) (alignVarAlias right)
  | fst pairRef =>
      simp [Program.eval] at h_eval₁ h_eval₂
      obtain ⟨hv, hc⟩ := h_eval₁
      obtain ⟨hv', hc'⟩ := h_eval₂
      subst hv; subst hv'; subst hc
      have hpair := hinv.bound.boundRel pairRef
      refine ⟨hpair.1, ?_⟩
      exact alignFstProjCore hpair (alignVarAlias pairRef)
  | snd pairRef =>
      simp [Program.eval] at h_eval₁ h_eval₂
      obtain ⟨hv, hc⟩ := h_eval₁
      obtain ⟨hv', hc'⟩ := h_eval₂
      subst hv; subst hv'; subst hc
      have hpair := hinv.bound.boundRel pairRef
      refine ⟨hpair.2, ?_⟩
      exact alignSndProjCore hpair (alignVarAlias pairRef)
  | @letBind _ ty₁ _ p _ psp _ ihp ihbody =>
      simp [Program.eval] at h_eval₁ h_eval₂
      generalize hp₁ : p.eval env k = rp₁ at h_eval₁
      generalize hp₁' : p.eval env' k = rp₁' at h_eval₂
      obtain ⟨pv₁?, pc₁⟩ := rp₁; obtain ⟨pv₁'?, pc₁'⟩ := rp₁'
      cases pv₁? with
      | error _ => simp at h_eval₁
      | ok pv₁ =>
          cases pv₁'? with
          | error _ => simp at h_eval₂
          | ok pv₁' =>
              simp at h_eval₁ h_eval₂
              have hpc_eq : pc₁ = pc₁' := by
                have hev := (Program.eval_control psp k hinv.toEnvControlInv).1
                rw [hp₁, hp₁'] at hev; exact hev
              subst hpc_eq
              have inner := ihp hinv hp₁ hp₁'
              have hbnd_p : BoundRel _ pv₁ pv₁' := inner.fst
              have innerUpdate := inner.snd
              have hctrl_p : ControlRel _ pv₁ pv₁' := by
                have hev := (Program.eval_control psp k hinv.toEnvControlInv).2
                rw [hp₁, hp₁'] at hev
                exact hev
              have hmd_p := Program.eval_metadataValid psp k hinv.valid hp₁
              have hmd_p' := Program.eval_metadataValid psp k hinv.valid' hp₁'
              have hinv_ext : EnvMetricInv (.cons pv₁ env) (.cons pv₁' env') pc₁ := {
                control := .cons hctrl_p hinv.control
                valid := EnvMetadataValid.consMetadata hmd_p hinv.valid
                valid' := EnvMetadataValid.consMetadata hmd_p' hinv.valid'
                bound := EnvBoundRel.cons hbnd_p hinv.bound
                sourceAlign := innerUpdate.toOutputSourceUpdate.toSourceAlignInv
                  hbnd_p hinv.sourceAlign
              }
              have body := ihbody hinv_ext h_eval₁ h_eval₂
              refine ⟨body.fst, ?_⟩
              exact alignLetBindCore inner.fst innerUpdate body.snd
  | @listGet _ a indexRef listRef =>
      have hindex : env.lookup indexRef = env'.lookup indexRef :=
        hinv.control.lookup indexRef
      simp only [Program.eval] at h_eval₁ h_eval₂
      cases hi : (env.lookup listRef)[env.lookup indexRef]? with
      | none => rw [hi] at h_eval₁; simp at h_eval₁
      | some pv =>
          have hiIndex : env'.lookup indexRef = env.lookup indexRef := hindex.symm
          rw [hiIndex] at h_eval₂
          cases hi' : (env'.lookup listRef)[env.lookup indexRef]? with
          | none => rw [hi'] at h_eval₂; simp at h_eval₂
          | some pv' =>
              rw [hi] at h_eval₁
              rw [hi'] at h_eval₂
              simp at h_eval₁ h_eval₂
              obtain ⟨hv, hc⟩ := h_eval₁
              obtain ⟨hv', hc'⟩ := h_eval₂
              subst hv; subst hv'; subst hc
              have hbndList : List.Forall₂ (BoundRel a)
                  (env.lookup listRef) (env'.lookup listRef) :=
                hinv.bound.boundRel listRef
              have hleft : env.lookup indexRef < (env.lookup listRef).length := by
                by_contra hge
                push Not at hge
                rw [List.getElem?_eq_none hge] at hi
                cases hi
              have hright : env.lookup indexRef < (env'.lookup listRef).length :=
                hbndList.length_eq ▸ hleft
              have hget := hbndList.get hleft hright
              have hiGet : (env.lookup listRef).get ⟨_, hleft⟩ = pv := by
                have hsome : (env.lookup listRef)[env.lookup indexRef]? =
                    some ((env.lookup listRef).get ⟨_, hleft⟩) := by
                  rw [List.getElem?_eq_getElem hleft]
                  rfl
                rw [hi] at hsome
                exact (Option.some.inj hsome).symm
              have hiGet' : (env'.lookup listRef).get ⟨_, hright⟩ = pv' := by
                have hsome : (env'.lookup listRef)[env.lookup indexRef]? =
                    some ((env'.lookup listRef).get ⟨_, hright⟩) := by
                  rw [List.getElem?_eq_getElem hright]
                  rfl
                rw [hi'] at hsome
                exact (Option.some.inj hsome).symm
              rw [hiGet, hiGet'] at hget
              refine ⟨hget, ?_⟩
              exact alignListGetProjCore (env.lookup indexRef) hi hi'
                hbndList (alignVarAlias listRef)
  | @rule _ _ _ r args rsound =>
      simp [Program.eval] at h_eval₁ h_eval₂
      have hmetricArgs := args.lookupEnv_envMetricInv hinv
      have hctrl_res :=
        (rsound.control_sound (k := k) hmetricArgs.toEnvControlInv).2
      have h1_fst : (r.impl (args.lookupEnv env) k).1 = .ok v := by rw [h_eval₁]
      have h2_fst : (r.impl (args.lookupEnv env') k).1 = .ok v' := by rw [h_eval₂]
      rw [h1_fst, h2_fst] at hctrl_res
      have hctrl_out : ControlRel _ v v' := hctrl_res
      have hbnd := rsound.bound_sound hmetricArgs h_eval₁ h_eval₂ hctrl_out
      have hmono : k ≤ k' := by
        have hmono := rsound.counter_sound (args.lookupEnv env) k
        rw [h_eval₁] at hmono
        exact hmono
      refine ⟨hbnd, ?_⟩
      exact (rsound.align_sound hmetricArgs h_eval₁ h_eval₂ hctrl_out hmono).viaArgs

/-- **Main theorem**: given one successful run on a valid DB, the other
    valid input also succeeds, and the two outputs satisfy
    `OutputRel`. Component-wise: `.pub α` outputs are equal
    unconditionally; private outputs are sensitivity-bounded under DB
    adjacency; pair/list outputs decompose.

    Combines `Program.eval_sound` (semantic paired-evaluation theorem)
    with `OutputRel.ofControlRelAndBoundRelIfAdjacent` to build
    the final user-observable guarantee. -/
theorem Program.output_guarantee {db : DBSpec} {D D' : db.Input} {ty : CoreTy}
    (core : Program [db.initTy] ty)
    (psound : ProgramSound core)
    {v : CoreTy.denote ty}
    (h : core.runDB D = .ok v) :
    ∃ v', core.runDB D' = .ok v' ∧ OutputRel db.metric D D' ty v v' := by
  simp only [Program.runDB] at h
  cases h' : (core.evalDB D').1 with
  | error e' =>
      have := Program.eval_error_stable core psound (D := D') (D' := D) h'
      rw [this] at h; nomatch h
  | ok v' =>
      refine ⟨v', by simp [Program.runDB, h'], ?_⟩
      have h_eval₁ : core.evalDB D = (.ok v, (core.evalDB D).2) := Prod.ext h rfl
      have h_eval₂ : core.evalDB D' = (.ok v', (core.evalDB D').2) := Prod.ext h' rfl
      have hcounter_eq : (db.initValue D 0).snd = (db.initValue D' 0).snd := by
        cases db <;> simp [DBSpec.initValue]
      simp only [Program.evalDB] at h_eval₁ h_eval₂
      rw [← hcounter_eq] at h_eval₂
      have hcontrol_env : EnvControlInv
          (.cons (db.initValue D 0).fst .nil)
          (.cons (db.initValue D' 0).fst .nil) := {
        control := .cons (Program.initControlRel D D') .nil
        valid := Program.initEnvMetadataValid D 0
        valid' := Program.initEnvMetadataValid D' 0
      }
      have hev := Program.eval_control psound (db.initValue D 0).snd
        hcontrol_env
      rw [h_eval₁, h_eval₂] at hev
      have hcounter_out := hev.1
      rw [← hcounter_out] at h_eval₂
      have hctrl_out : ControlRel ty v v' := hev.2
      have lazyBnd : db.metric.dist D D' ≤ 1 → BoundRel ty v v' := fun hAdj =>
        let hmetric_env : EnvMetricInv
            (.cons (db.initValue D 0).fst .nil)
            (.cons (db.initValue D' 0).fst .nil)
            (db.initValue D 0).snd := {
          toEnvControlInv := hcontrol_env
          bound := Program.initEnvBoundRel D D' hAdj
          sourceAlign := Program.initSourceAlignInv D D' hAdj
        }
        (Program.eval_sound hmetric_env psound h_eval₁ h_eval₂).fst
      exact OutputRel.ofControlRelAndBoundRelIfAdjacent
        db.metric D D' hctrl_out lazyBnd


/-- Derive `RuleSoundness` for the composed rule from `ProgramSound`. -/
noncomputable def ProgramSound.toRuleSoundness {inTys : List CoreTy} {outTy : CoreTy}
    {p : Program inTys outTy} (psound : ProgramSound p) :
    RuleSoundness p.toImpl where
  control_sound := fun hinv => Program.eval_control psound _ hinv
  counter_sound := fun env k => Program.eval_counter_mono psound env k
  metadata_sound := fun envVal h_eval =>
    Program.eval_metadataValid psound _ envVal h_eval
  bound_sound := fun hinv hrun hrun' _hout =>
    (Program.eval_sound hinv psound hrun hrun').fst
  align_sound := fun hinv hrun hrun' _hout _hmono =>
    (Program.eval_sound hinv psound hrun hrun').snd


/-! ### `Program.sound`: structural soundness derivation

The public `Program` inductive is constructed from verified pieces
(`Rule`, sub-`Program`s, env refs). Its soundness witness
`ProgramSound p` is recovered by structural recursion on `p`, with the
witness wrapped in `Nonempty` so it is `Prop`-erased at runtime. -/

namespace Program

theorem sound : {Γ : List CoreTy} → {ty : CoreTy} → (p : Program Γ ty) →
    Nonempty (ProgramSound p)
  | _, _, .var ref => ⟨.var ref⟩
  | _, _, .pubLit v => ⟨.pubLit v⟩
  | _, _, .rule r _args =>
      r.sound.elim fun rs => ⟨.rule rs⟩
  | _, _, .letBind p body =>
      (sound p).elim fun ps =>
      (sound body).elim fun bs =>
      ⟨.letBind ps bs⟩
  | _, _, .pair left right => ⟨.pair left right⟩
  | _, _, .fst pairRef => ⟨.fst pairRef⟩
  | _, _, .snd pairRef => ⟨.snd pairRef⟩
  | _, _, .listGet indexRef listRef => ⟨.listGet indexRef listRef⟩
  | _, _, .branch _cond thenP elseP =>
      (sound thenP).elim fun ts =>
      (sound elseP).elim fun es =>
      ⟨.branch ts es⟩

/-- Convenience constructor: bundle a `Program` directly into a `Rule`
    without requiring an explicit `ProgramSound` argument. The
    soundness witness is obtained from `Program.sound`. -/
def toRule {inTys : List CoreTy} {outTy : CoreTy}
    (p : Program inTys outTy) : Rule inTys outTy where
  impl := p.toImpl
  sound := p.sound.elim fun psound => ⟨psound.toRuleSoundness⟩

/-! ### Public DB-level final theorems

The two user-facing soundness theorems a `Program` provides at the
`DBProgram` boundary: success agreement (`output_guarantee_DB`) on the
`.ok` branch and error agreement (`run_error_stable_DB`) on the
`.error` branch. Both hide `ProgramSound` — the bundled `Program.sound`
witness is supplied internally — so callers only need DB validity. -/

/-- Public output-guarantee on success: if `p.runDB D` succeeds with
    value `v`, then `p.runDB D'` also succeeds, and the two outputs are
    related by `OutputRel` on the DB metric. -/
theorem output_guarantee_DB {db : DBSpec} {D D' : db.Input} {ty : CoreTy}
    (p : Program [db.initTy] ty)
    {v : CoreTy.denote ty}
    (h : p.runDB D = .ok v) :
    ∃ v', p.runDB D' = .ok v' ∧ OutputRel db.metric D D' ty v v' := by
  rcases p.sound with ⟨psound⟩
  exact Program.output_guarantee p psound h

/-- Public error-stability on failure: if `p.runDB D` errors with
    `e`, then `p.runDB D'` errors with the *same* `e`. Pairs with
    `output_guarantee_DB`: together they say `runDB` cannot leak
    information about `D` vs `D'` through which branch is taken. -/
theorem run_error_stable_DB {db : DBSpec} {D D' : db.Input} {ty : CoreTy}
    (p : Program [db.initTy] ty)
    {e : PrivJailError}
    (h : p.runDB D = .error e) :
    p.runDB D' = .error e := by
  rcases p.sound with ⟨psound⟩
  exact Program.run_error_stable p psound h

end Program

namespace DBProgram

variable {db : DBSpec} {D D' : db.Input} {ty : CoreTy}

/-! ### `DBProgram` final theorems

User-facing soundness statements. The bundled `program.sound` is
supplied internally, so callers pass only DB validity. The two cover
the `.ok` and `.error` branches respectively. -/

/-- DB-level output guarantee on success: thin wrapper around
    `Program.output_guarantee_DB`. -/
theorem output_guarantee
    (p : DBProgram db ty)
    {v : CoreTy.denote ty}
    (h : p.run D = .ok v) :
    ∃ v', p.run D' = .ok v' ∧ OutputRel db.metric D D' ty v v' :=
  p.program.output_guarantee_DB h

/-- DB-level error stability on failure: thin wrapper around
    `Program.run_error_stable_DB`. -/
theorem run_error_stable
    (p : DBProgram db ty)
    {e : PrivJailError}
    (h : p.run D = .error e) :
    p.run D' = .error e :=
  p.program.run_error_stable_DB h


end DBProgram

end PrivJail
