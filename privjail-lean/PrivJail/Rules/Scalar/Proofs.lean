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
import PrivJail.Rules.Scalar.Impls

noncomputable section

namespace PrivJail

-- IsBounded helpers for scalar operations (reused)
theorem int_add_bounded {DB : Type} {mDB : Metric DB}
    {f g : DB → ℤ} {fBound gBound : ℕ}
    (hf : IsBounded mDB Metric.int f fBound)
    (hg : IsBounded mDB Metric.int g gBound) :
    IsBounded mDB Metric.int (fun D => f D + g D) (fBound + gBound) := by
  intro D D' hN
  have hf' := hf D D' hN; have hg' := hg D D' hN
  dsimp [Metric.int] at hf' hg' ⊢
  rw [show f D + g D - (f D' + g D') = (f D - f D') + (g D - g D') by omega]
  exact Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add hf' hg')

theorem int_neg_bounded {DB : Type} {mDB : Metric DB}
    {f : DB → ℤ} {bound : ℕ}
    (hf : IsBounded mDB Metric.int f bound) :
    IsBounded mDB Metric.int (fun D => -f D) bound := by
  intro D D' hN; have hf' := hf D D' hN
  dsimp [Metric.int] at hf' ⊢
  rw [show -f D - -f D' = -(f D - f D') by omega, Int.natAbs_neg]; exact hf'

theorem int_sub_bounded {DB : Type} {mDB : Metric DB}
    {f g : DB → ℤ} {fBound gBound : ℕ}
    (hf : IsBounded mDB Metric.int f fBound)
    (hg : IsBounded mDB Metric.int g gBound) :
    IsBounded mDB Metric.int (fun D => f D - g D) (fBound + gBound) := by
  intro D D' hN
  have hf' := hf D D' hN; have hg' := hg D D' hN
  dsimp [Metric.int] at hf' hg' ⊢
  have hgNeg : (-(g D - g D')).natAbs ≤ gBound := by rwa [Int.natAbs_neg]
  rw [show f D - g D - (f D' - g D') = (f D - f D') + (-(g D - g D')) by omega]
  exact Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add hf' hgNeg)

theorem int_add_const_bounded {DB : Type} {mDB : Metric DB}
    {f : DB → ℤ} {bound : ℕ} (k : ℤ)
    (hf : IsBounded mDB Metric.int f bound) :
    IsBounded mDB Metric.int (fun D => f D + k) bound := by
  intro D D' hN; have hf' := hf D D' hN
  dsimp [Metric.int] at hf' ⊢; rwa [show f D + k - (f D' + k) = f D - f D' by omega]

theorem int_mul_const_bounded {DB : Type} {mDB : Metric DB}
    {f : DB → ℤ} {bound : ℕ} (k : ℤ)
    (hf : IsBounded mDB Metric.int f bound) :
    IsBounded mDB Metric.int (fun D => k * f D) (k.natAbs * bound) := by
  intro D D' hN; have hf' := hf D D' hN
  dsimp [Metric.int] at hf' ⊢
  rw [show k * f D - k * f D' = k * (f D - f D') by rw [Int.mul_sub], Int.natAbs_mul]
  exact Nat.mul_le_mul_left k.natAbs hf'

theorem nat_cast_int_bounded {DB : Type} {mDB : Metric DB}
    {f : DB → ℕ} {bound : ℕ}
    (hf : IsBounded mDB Metric.nat f bound) :
    IsBounded mDB Metric.int (fun D => (f D : ℤ)) bound := by
  intro D D' hN; have hf' := hf D D' hN
  dsimp [Metric.nat] at hf'; dsimp [Metric.int]
  by_cases h : f D ≥ f D'
  · rw [show ((f D : ℤ) - (f D' : ℤ)).natAbs = f D - f D' from by
      rw [← Int.ofNat_sub h]; exact Int.natAbs_natCast _]
    simpa [h] using hf'
  · rw [show (f D : ℤ) - (f D' : ℤ) = -((f D' : ℤ) - (f D : ℤ)) by omega, Int.natAbs_neg,
      show ((f D' : ℤ) - (f D : ℤ)).natAbs = f D' - f D from by
        rw [← Int.ofNat_sub (Nat.le_of_not_ge h)]; exact Int.natAbs_natCast _]
    simpa [h] using hf'

def natToIntRuleSound : RuleSoundness natToIntImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    simpa [ResultControlRel, ControlRel] using (ctx.control.lookup .here)
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    -- cast `Metric.nat.dist` ≤ bound to `Metric.int.dist` ≤ bound.
    intro env env' w w' c c' hinv hrun hrun' hout
    have happly₁ := hrun
    have happly₂ := hrun'
    simp only [natToIntImpl, Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
    cases hw; cases hw'
    have hbnd_v : BoundRel .privNat (env.lookup .here) (env'.lookup .here) :=
      hinv.bound.boundRel .here
    obtain ⟨_, hdist⟩ := hbnd_v
    refine ⟨hout, ?_⟩
    show Metric.int.dist ((env.lookup .here).value : ℤ) ((env'.lookup .here).value : ℤ) ≤ _
    -- `Metric.int.dist (a:ℤ) (b:ℤ) = Metric.nat.dist a b` for `a b : ℕ`.
    have hnat_dist : Metric.nat.dist (env.lookup .here).value (env'.lookup .here).value
                       ≤ (env.lookup .here).bound := hdist
    dsimp [Metric.nat] at hnat_dist; dsimp [Metric.int]
    by_cases h : (env.lookup .here).value ≥ (env'.lookup .here).value
    · rw [show ((env.lookup .here).value : ℤ) - ((env'.lookup .here).value : ℤ)
            = ((env.lookup .here).value - (env'.lookup .here).value : ℕ) from by
          rw [Int.ofNat_sub h]]
      simp; simpa [h] using hnat_dist
    · rw [show ((env.lookup .here).value : ℤ) - ((env'.lookup .here).value : ℤ)
            = -(((env'.lookup .here).value : ℤ) - ((env.lookup .here).value : ℤ)) by omega,
          Int.natAbs_neg,
          show ((env'.lookup .here).value : ℤ) - ((env.lookup .here).value : ℤ)
            = ((env'.lookup .here).value - (env.lookup .here).value : ℕ) from by
          rw [Int.ofNat_sub (Nat.le_of_not_ge h)]]
      simp; simpa [h] using hnat_dist
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

def addConstIntRuleSound : RuleSoundness addConstIntImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    have hpriv : ControlRel .privInt (env.lookup .here) (env'.lookup .here) :=
      ctx.control.lookup .here
    simpa [ResultControlRel, ControlRel] using hpriv
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    -- DB-free direct proof.
    intro env env' w w' c c' hinv hrun hrun' hout
    have happly₁ := hrun
    have happly₂ := hrun'
    simp only [addConstIntImpl, Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hw, hc⟩ := happly₁; obtain ⟨hw', hc'⟩ := happly₂
    cases hw; cases hc; cases hw'; cases hc'
    have hpub : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hinv.control.lookup (.there .here)
    have hbnd_v : BoundRel .privInt (env.lookup .here) (env'.lookup .here) :=
      hinv.bound.boundRel .here
    obtain ⟨_, hdist⟩ := hbnd_v
    refine ⟨hout, ?_⟩
    show Metric.int.dist
      ((env.lookup .here).value + (env.lookup (.there .here) : ℤ))
      ((env'.lookup .here).value + (env'.lookup (.there .here) : ℤ)) ≤ _
    rw [← hpub]
    show (((env.lookup .here).value + (env.lookup (.there .here) : ℤ)) -
          ((env'.lookup .here).value + (env.lookup (.there .here) : ℤ))).natAbs ≤ _
    have heq : ((env.lookup .here).value + (env.lookup (.there .here) : ℤ)) -
                ((env'.lookup .here).value + (env.lookup (.there .here) : ℤ))
              = (env.lookup .here).value - (env'.lookup .here).value := by ring
    rw [heq]
    exact hdist
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

def forgetDimIntRuleSound : RuleSoundness forgetDimIntImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    -- ControlRel .privDimInt v v' = base.bound = base'.bound ∧ align ∧ scale.
    obtain ⟨hbnd, _, _⟩ := ctx.control.lookup .here
    simpa [ResultControlRel, ControlRel] using hbnd
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have happly₁ := hrun
    have happly₂ := hrun'
    simp only [forgetDimIntImpl, Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
    cases hw; cases hw'
    obtain ⟨hbase, _, _⟩ := hinv.bound.boundRel .here
    refine ⟨hout, ?_⟩
    -- hbase : PrivInt.BoundRel base base'; second proj is the distance ≤ bound.
    exact hbase.2
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

def mulConstDimIntRuleSound : RuleSoundness mulConstDimIntImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [mulConstDimIntImpl, RuleImpl]
    split <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env k
    dsimp only [mulConstDimIntImpl, RuleImpl]
    split <;> rfl) (by
    intro env env' k ctx
    have hctrl_cs := ctx.control
    have h := hctrl_cs.lookup .here
    obtain ⟨hbnd, halgn, hsc⟩ := h
    have hpub : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    dsimp only [mulConstDimIntImpl, RuleImpl]
    rw [← hpub]
    split
    · simp [ResultControlRel]
    · simp [ResultControlRel, ControlRel, hbnd, halgn, hsc]
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' _hout
    have happly₁ := hrun
    have happly₂ := hrun'
    have hpub : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hinv.control.lookup (.there .here)
    dsimp only [mulConstDimIntImpl, RuleImpl] at happly₁ happly₂
    rw [← hpub] at happly₂
    obtain ⟨⟨hbnd_eq, hdist⟩, halgn, hsc⟩ := hinv.bound.boundRel .here
    by_cases hk : (env.lookup (.there .here) : ℤ) < 0
    · rw [if_pos hk] at happly₁ happly₂
      simp at happly₁
    · rw [if_neg hk] at happly₁ happly₂
      simp only [Prod.mk.injEq] at happly₁ happly₂
      obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
      cases hw; cases hw'
      refine ⟨⟨?_, ?_⟩, halgn, ?_⟩
      · -- bound eq
        show (env.lookup (.there .here) : ℤ).natAbs * (env.lookup .here).base.bound =
          (env.lookup (.there .here) : ℤ).natAbs * (env'.lookup .here).base.bound
        rw [hbnd_eq]
      · -- distance ≤ k * base.bound
        show Metric.int.dist
          ((env.lookup (.there .here) : ℤ) * (env.lookup .here).base.value)
          ((env.lookup (.there .here) : ℤ) * (env'.lookup .here).base.value)
          ≤ (env.lookup (.there .here) : ℤ).natAbs * (env.lookup .here).base.bound
        dsimp [Metric.int] at hdist ⊢
        rw [show (env.lookup (.there .here) : ℤ) * (env.lookup .here).base.value
              - (env.lookup (.there .here) : ℤ) * (env'.lookup .here).base.value
              = (env.lookup (.there .here) : ℤ) *
                  ((env.lookup .here).base.value - (env'.lookup .here).base.value) by ring,
            Int.natAbs_mul]
        exact Nat.mul_le_mul_left _ hdist
      · -- scale eq
        show (env.lookup (.there .here) : ℤ).natAbs * (env.lookup .here).scale =
          (env.lookup (.there .here) : ℤ).natAbs * (env'.lookup .here).scale
        rw [hsc]
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

def negIntRuleSound : RuleSoundness negIntImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    simpa [ResultControlRel, ControlRel] using (ctx.control.lookup .here)
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have happly₁ := hrun
    have happly₂ := hrun'
    simp only [negIntImpl, Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
    cases hw; cases hw'
    obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
    refine ⟨hout, ?_⟩
    -- Metric.int.dist (-a) (-b) = Metric.int.dist a b
    show Metric.int.dist (-(env.lookup .here).value) (-(env'.lookup .here).value) ≤ _
    dsimp [Metric.int] at hdist ⊢
    rw [show -(env.lookup .here).value - -(env'.lookup .here).value
          = -((env.lookup .here).value - (env'.lookup .here).value) by omega,
        Int.natAbs_neg]
    exact hdist
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

def mulConstIntRuleSound : RuleSoundness mulConstIntImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    have hctrl_cs := ctx.control
    have hpriv : (env.lookup .here).bound = (env'.lookup .here).bound :=
      hctrl_cs.lookup .here
    have hpub : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    simp [ResultControlRel, ControlRel, hpriv, hpub]
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have happly₁ := hrun
    have happly₂ := hrun'
    simp only [mulConstIntImpl, Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
    cases hw; cases hw'
    have hpub : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hinv.control.lookup (.there .here)
    obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
    refine ⟨hout, ?_⟩
    show Metric.int.dist
      ((env.lookup (.there .here) : ℤ) * (env.lookup .here).value)
      ((env'.lookup (.there .here) : ℤ) * (env'.lookup .here).value) ≤ _
    rw [← hpub]
    dsimp [Metric.int] at hdist ⊢
    rw [show (env.lookup (.there .here) : ℤ) * (env.lookup .here).value
          - (env.lookup (.there .here) : ℤ) * (env'.lookup .here).value
          = (env.lookup (.there .here) : ℤ) *
              ((env.lookup .here).value - (env'.lookup .here).value) by ring,
        Int.natAbs_mul]
    exact Nat.mul_le_mul_left _ hdist
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

def addIntRuleSound : RuleSoundness addIntImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    have hctrl_cs := ctx.control
    have h₁ : (env.lookup .here).bound = (env'.lookup .here).bound :=
      hctrl_cs.lookup .here
    have h₂ : (env.lookup (.there .here)).bound = (env'.lookup (.there .here)).bound :=
      hctrl_cs.lookup (.there .here)
    simp [ResultControlRel, ControlRel, h₁, h₂]
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have hbound := hinv.bound
    have happly₁ := hrun
    have happly₂ := hrun'
    simp only [addIntImpl, Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
    cases hw; cases hw'
    obtain ⟨_, hdist₁⟩ := hbound.boundRel .here
    obtain ⟨_, hdist₂⟩ := hbound.boundRel (.there .here)
    refine ⟨hout, ?_⟩
    dsimp [Metric.int] at hdist₁ hdist₂ ⊢
    have htri :
        ((env.lookup .here).value + (env.lookup (.there .here)).value
          - ((env'.lookup .here).value + (env'.lookup (.there .here)).value)).natAbs
        ≤ ((env.lookup .here).value - (env'.lookup .here).value).natAbs
          + ((env.lookup (.there .here)).value
              - (env'.lookup (.there .here)).value).natAbs := by
      have heq :
          (env.lookup .here).value + (env.lookup (.there .here)).value
            - ((env'.lookup .here).value + (env'.lookup (.there .here)).value)
          = ((env.lookup .here).value - (env'.lookup .here).value)
            + ((env.lookup (.there .here)).value - (env'.lookup (.there .here)).value) := by
        ring
      rw [heq]
      exact Int.natAbs_add_le _ _
    exact htri.trans (Nat.add_le_add hdist₁ hdist₂)
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

def subIntRuleSound : RuleSoundness subIntImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    have hctrl_cs := ctx.control
    have h₁ : (env.lookup .here).bound = (env'.lookup .here).bound :=
      hctrl_cs.lookup .here
    have h₂ : (env.lookup (.there .here)).bound = (env'.lookup (.there .here)).bound :=
      hctrl_cs.lookup (.there .here)
    simp [ResultControlRel, ControlRel, h₁, h₂]
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have hbound := hinv.bound
    have happly₁ := hrun
    have happly₂ := hrun'
    simp only [subIntImpl, Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
    cases hw; cases hw'
    obtain ⟨_, hdist₁⟩ := hbound.boundRel .here
    obtain ⟨_, hdist₂⟩ := hbound.boundRel (.there .here)
    refine ⟨hout, ?_⟩
    dsimp [Metric.int] at hdist₁ hdist₂ ⊢
    have htri :
        ((env.lookup .here).value - (env.lookup (.there .here)).value
          - ((env'.lookup .here).value - (env'.lookup (.there .here)).value)).natAbs
        ≤ ((env.lookup .here).value - (env'.lookup .here).value).natAbs
          + ((env.lookup (.there .here)).value
              - (env'.lookup (.there .here)).value).natAbs := by
      have heq :
          (env.lookup .here).value - (env.lookup (.there .here)).value
            - ((env'.lookup .here).value - (env'.lookup (.there .here)).value)
          = ((env.lookup .here).value - (env'.lookup .here).value)
            - ((env.lookup (.there .here)).value - (env'.lookup (.there .here)).value) := by
        ring
      rw [heq]
      exact Int.natAbs_sub_le _ _
    exact htri.trans (Nat.add_le_add hdist₁ hdist₂)
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

def privFloatScaleKRuleSound :
    RuleSoundness privFloatScaleKImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    exact (ctx.control.lookup .here).1
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

def addConstScaledFloatRuleSound :
    RuleSoundness addConstScaledFloatImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    have hctrl_cs := ctx.control
    obtain ⟨hk, hb⟩ := hctrl_cs.lookup .here
    have hz : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    simp [ResultControlRel, ControlRel, hk, hb]
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have happly₁ := hrun
    have happly₂ := hrun'
    simp only [addConstScaledFloatImpl, Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hw, _⟩ := happly₁
    obtain ⟨hw', _⟩ := happly₂
    cases hw; cases hw'
    obtain ⟨hk, hb, hdist⟩ := hinv.bound.boundRel .here
    have hz : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hinv.control.lookup (.there .here)
    refine ⟨?_, ?_, ?_⟩
    · exact hk
    · exact hb
    · rw [← hz]
      dsimp [Metric.int] at hdist ⊢
      have heq :
          ((env.lookup .here).valueInt + (env.lookup (.there .here) : ℤ)) -
              ((env'.lookup .here).valueInt + (env.lookup (.there .here) : ℤ))
            = (env.lookup .here).valueInt - (env'.lookup .here).valueInt := by ring
      rw [heq]
      exact hdist
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

def subConstScaledFloatRuleSound :
    RuleSoundness subConstScaledFloatImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    have hctrl_cs := ctx.control
    obtain ⟨hk, hb⟩ := hctrl_cs.lookup .here
    have hz : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    simp [ResultControlRel, ControlRel, hk, hb]
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have happly₁ := hrun
    have happly₂ := hrun'
    simp only [subConstScaledFloatImpl, Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hw, _⟩ := happly₁
    obtain ⟨hw', _⟩ := happly₂
    cases hw; cases hw'
    obtain ⟨hk, hb, hdist⟩ := hinv.bound.boundRel .here
    have hz : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hinv.control.lookup (.there .here)
    refine ⟨?_, ?_, ?_⟩
    · exact hk
    · exact hb
    · rw [← hz]
      dsimp [Metric.int] at hdist ⊢
      have heq :
          ((env.lookup .here).valueInt - (env.lookup (.there .here) : ℤ)) -
              ((env'.lookup .here).valueInt - (env.lookup (.there .here) : ℤ))
            = (env.lookup .here).valueInt - (env'.lookup .here).valueInt := by ring
      rw [heq]
      exact hdist
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

def mulConstScaledFloatRuleSound :
    RuleSoundness mulConstScaledFloatImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    have hctrl_cs := ctx.control
    obtain ⟨hk, hb⟩ := hctrl_cs.lookup .here
    have hz : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    have hscale : (env.lookup (.there (.there .here)) : ℕ) =
        env'.lookup (.there (.there .here)) :=
      hctrl_cs.lookup (.there (.there .here))
    simp [ResultControlRel, ControlRel, hk, hb, hz, hscale]
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have hctrl := hinv.control
    have happly₁ := hrun
    have happly₂ := hrun'
    simp only [mulConstScaledFloatImpl, Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hw, _⟩ := happly₁
    obtain ⟨hw', _⟩ := happly₂
    cases hw; cases hw'
    obtain ⟨hk, hb, hdist⟩ := hinv.bound.boundRel .here
    have hz : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    have hscale : (env.lookup (.there (.there .here)) : ℕ) =
        env'.lookup (.there (.there .here)) :=
      hctrl.lookup (.there (.there .here))
    refine ⟨?_, ?_, ?_⟩
    · rw [hk, hscale]
    · rw [hb, hz]
    · rw [← hz]
      dsimp [Metric.int] at hdist ⊢
      rw [show (env.lookup (.there .here) : ℤ) * (env.lookup .here).valueInt
            - (env.lookup (.there .here) : ℤ) * (env'.lookup .here).valueInt
            = (env.lookup (.there .here) : ℤ) *
                ((env.lookup .here).valueInt - (env'.lookup .here).valueInt) by ring,
          Int.natAbs_mul]
      exact Nat.mul_le_mul_left _ hdist
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

end PrivJail
