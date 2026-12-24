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

import PrivJail.Alignment.UpdateScript

namespace PrivJail

/-! ### Rule interface.

`Rule inTys outTy` is the single rule entry point. Its Python-side
signature has `inTys.length` *fixed* positional arguments. The
distinction is crucial:

  • `Rule [.privNDArray, .pub Nat] outTy`  — 2-arg API: `f(x, n)`
  • `Rule [.list .privNDArray] outTy`      — 1-arg API: `g(xs)`
                                              where `xs : list[NDArray]`

`CoreTy.list a` represents "one argument that is itself a list" and is
*not* a separate arity dimension. The recursive soundness for `.list a`
(via `List.Forall₂`) handles the variable-length payload of a single
list argument. -/

/-! ### Runtime / proof split

The rule interface is split into two structures so that runtime
evaluation never depends on `Type`-valued proof data:

- `RuleImpl` — pure runtime: the executable function and nothing
  else. Stays computable so `#eval` and Python extraction never touch
  proofs.
- `RuleSoundness r` — all soundness obligations relative to a fixed
  `RuleImpl r`. May be `noncomputable` (its `align_sound` returns a
  `Type`-valued `AlignmentEvidence`: rule-local provenance plus
  the interpreter boundary to the source-update script).

`Program.rule` takes a verified `Rule`; its runtime evaluator uses the
bundled `RuleImpl`, while `ProgramSound`'s `.rule` case carries the
matching `RuleSoundness`. `Program.toImpl` and
`ProgramSound.toRuleSoundness` produce exactly this pair from a composed
program, so composed and primitive rules share the same boundary type
`Rule = (RuleImpl, RuleSoundness)`. -/

/-- The executable rule implementation: the function `Env → ℕ →
    RuleResult` that a primitive rule is built from and that
    `Program.eval` invokes on each `.rule` constructor. -/
abbrev RuleImpl (inTys : List CoreTy) (outTy : CoreTy) : Type 1 :=
  Env inTys → ℕ → RuleResult (CoreTy.denote outTy)

/-- The metric invariant `M_{inTys,k}(env, env')`. In the I/M/A notation,
    `EnvControlInv` is `I`, this `EnvMetricInv` is `M`, and its embedded
    `SourceAlignInv env env' k` is `A`. `M` extends `I` with per-slot bounds
    and `A`; it is `Type`-valued because `A` carries Type-valued source
    evidence. -/
structure EnvMetricInv {inTys : List CoreTy} (env env' : Env inTys) (k : ℕ)
    extends EnvControlInv env env' where
  bound : EnvBoundRel env env'
  sourceAlign : SourceAlignInv env env' k

namespace Args

/-- The metric invariant survives projection to a rule's argument env. -/
noncomputable def lookupEnv_envMetricInv
    {Γ inTys : List CoreTy} {env env' : Env Γ} {k : ℕ}
    (args : Args Γ inTys) (hinv : EnvMetricInv env env' k) :
    EnvMetricInv (args.lookupEnv env) (args.lookupEnv env') k where
  toEnvControlInv := args.lookupEnv_envControlInv hinv.toEnvControlInv
  bound := args.lookupEnv_envBoundRel hinv.bound
  sourceAlign := args.lookupEnv_sourceAlignInv hinv.sourceAlign

end Args

structure RuleSoundness
    {inTys : List CoreTy} {outTy : CoreTy}
    (impl : RuleImpl inTys outTy) where
  /-- Indistinguishability on the observable deterministic projection:
      the two runs produce the same next counter, error at the same time with
      the same error kind, and on `.ok` the outputs agree in their
      `ControlRel`-visible parts.

      The `.ok` branch is not optional: it is the inductive
      strengthening that makes the error/public guarantees compose —
      step k+1's error timing and branch directions depend on step k's
      metadata, and the public-output equality of `output_guarantee`
      is its `.pub` instance. Conversely, only metadata that some rule
      can observe (error branches, `.pub` extraction, metric premises)
      belongs in `ControlRel`. -/
  control_sound :
    ∀ {env env' : Env inTys}
      {k : ℕ},
      EnvControlInv env env' →
      EvalControlRel outTy (impl env k) (impl env' k)

  /-- Unconditional one-run counter monotonicity. It depends only on the
      executable implementation, not on metadata validity or a paired run. -/
  counter_sound :
    ∀ (env : Env inTys) (k : ℕ),
      k ≤ (impl env k).2

  /-- Bundled one-run output-metadata obligation: when the rule
      succeeds, the output satisfies the shape, domain, size, finiteness,
      and provenance components bundled by `MetadataValid`. Consumers
      project individual components via `MetadataValid.shape`, `.domain`,
      `.size`, `.finite`, and `.provenance`. -/
  metadata_sound :
    ∀ {env : Env inTys}
      {w : CoreTy.denote outTy}
      {k k' : ℕ},
      EnvMetadataValid env →
      impl env k = (.ok w, k') →
      MetadataValid outTy w

  /-- Bound soundness derives the output `BoundRel` from the metric invariant,
      two successful runs at a shared output counter, and their explicit output
      `ControlRel`. Rules that need same-source metric transfer query the
      invariant's derived pairwise view
      (`sourceAlign.sharedSources.sharedSourceOfRef` /
      `.sourceAlignedViewOfRef`). -/
  bound_sound :
    ∀ {env env' : Env inTys}
      {w w' : CoreTy.denote outTy}
      {k k' : ℕ},
      EnvMetricInv env env' k →
      impl env k = (.ok w, k') →
      impl env' k = (.ok w', k') →
      ControlRel outTy w w' →
      BoundRel outTy w w'

  /-- **Alignment proof**: the rule-facing local update obligation.
      Rules expose an `AlignmentEvidence` instead of returning the
      final relational `OutputSourceUpdate` directly. Metric maintenance
      stays below the rule boundary in the interpreter
      (`OutputSourceUpdate.toSourceAlignInv`), never in rule proofs.

      The input `EnvMetricInv` carries `EnvBoundRel` for composed rules
      (`ProgramSound.toRuleSoundness` routes through `eval_sound`,
      whose interpreted update scripts embed component `BoundRel`s);
      primitive rules typically ignore it. -/
  align_sound :
    ∀ {env env' : Env inTys}
      {w w' : CoreTy.denote outTy}
      {k k' : ℕ},
      EnvMetricInv env env' k →
      impl env k = (.ok w, k') →
      impl env' k = (.ok w', k') →
      ControlRel outTy w w' →
      k ≤ k' →
      AlignmentEvidence env env' k k' outTy w w'

/-! ### `Rule`: extraction / API boundary

A `RuleImpl` paired with a `Nonempty`-erased `RuleSoundness` proof.
The `sound` field is a `Prop` (`Nonempty (RuleSoundness impl)`), so
Lean's compiler erases it from runtime values — meaning `Rule` itself
is computable as long as `impl` is, even though `RuleSoundness` is
`Type 1`. Public Python extraction (template `def_method` / `def_property`
/ `def_function` directives) targets `Rule`, statically guaranteeing
soundness while keeping the runtime projection `.impl` computable.

Layering:

  RuleImpl              — runtime only (light, used inside `Program`)
  RuleSoundness impl     — proof only (over a given `RuleImpl`)
  Rule                   — extraction / API boundary (implementation + erased sound)
-/

structure Rule (inTys : List CoreTy) (outTy : CoreTy) where
  impl : RuleImpl inTys outTy
  sound : Nonempty (RuleSoundness impl)

end PrivJail
