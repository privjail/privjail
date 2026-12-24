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
import PrivJail.Rules.AggNDArray.Impls

noncomputable section

namespace PrivJail

def aggNDArrayShapeRuleSound :
    RuleSoundness aggNDArrayShapeImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    exact PrivAggNDArray.ControlRel.shape_eq (ctx.control.lookup .here))
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def aggNDArrayLayoutRuleSound :
    RuleSoundness aggNDArrayLayoutImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    exact PrivAggNDArray.ControlRel.layout_eq (ctx.control.lookup .here))
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def aggNDArrayDomainRuleSound :
    RuleSoundness aggNDArrayDomainImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    exact PrivAggNDArray.ControlRel.domain_eq (ctx.control.lookup .here))
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def aggNDArrayBoundRuleSound :
    RuleSoundness aggNDArrayBoundImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    exact PrivAggNDArray.ControlRel.bound_eq (ctx.control.lookup .here))
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

private theorem NDArrayDomain.checkRawRecord_reshapeTo
    (dom : NDArrayDomain) (newShape : List Nat) (rec : RawNDArrayValue) :
    NDArrayDomain.checkRawRecord dom (rec.reshapeTo newShape) ↔
      NDArrayDomain.checkRawRecord dom rec := by
  cases dom <;> cases rec <;>
    simp [NDArrayDomain.checkRawRecord,
      RawNDArray.checkLinfLe, RawNDArray.checkL1Le, RawNDArray.checkL2SqLe,
      RawNDArray.l1Norm, RawNDArray.l2NormSq, RawNDArray.map]

private structure ReshapeInt64AggNDArrayCtx
    (env : Env [.privAggNDArray, .pub (List Nat)])
    (out : PrivAggNDArray) where
  newShape : List Nat
  linf? : Option Nat
  l1? : Option Nat
  l2? : Option Nat
  b : AggBound
  hnewShape : newShape = (env.lookup (.there .here) : List Nat)
  hsize : newShape.natProd = (env.lookup .here : PrivAggNDArray).shape.natProd
  hdomain : (env.lookup .here : PrivAggNDArray).domain =
    [.int64 linf? l1? l2?]
  hbound : (env.lookup .here : PrivAggNDArray).bound = [b]
  hout : out = {
    value := (env.lookup .here : PrivAggNDArray).value.reshapeTo newShape,
    shape := newShape,
    layout := .flat,
    domain := [.int64 linf? l1? l2?],
    bound := [b] }

private def reshapeInt64AggNDArray_ok_ctx
    {env : Env [.privAggNDArray, .pub (List Nat)]}
    {out : PrivAggNDArray} {c c' : Nat}
    (h : reshapeInt64AggNDArrayImpl env c = (.ok out, c')) :
    ReshapeInt64AggNDArrayCtx env out := by
  dsimp [reshapeInt64AggNDArrayImpl, RuleImpl] at h
  by_cases h_size :
      (env.lookup (.there .here) : List Nat).natProd =
        (env.lookup .here : PrivAggNDArray).shape.natProd
  · simp [h_size] at h
    cases hdom : (env.lookup .here : PrivAggNDArray).domain with
    | nil =>
        simp [hdom] at h
    | cons d ds =>
        cases d with
        | int64 linf? l1? l2? =>
          cases ds <;> try simp [hdom] at h
          cases hb : (env.lookup .here : PrivAggNDArray).bound with
          | nil =>
              simp [hb] at h
          | cons b bs =>
              cases bs <;> try simp [hb] at h
              refine {
                newShape := env.lookup (.there .here),
                linf? := linf?, l1? := l1?, l2? := l2?, b := b,
                hnewShape := rfl,
                hsize := h_size,
                hdomain := hdom,
                hbound := hb,
                hout := ?_ }
              exact h.1.symm
        | float64 finite linf? l1? l2? =>
            simp [hdom] at h
        | uint64 linf? =>
            simp [hdom] at h
  · simp [h_size] at h

def reshapeInt64AggNDArrayRuleSound :
    RuleSoundness reshapeInt64AggNDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp [reshapeInt64AggNDArrayImpl, RuleImpl]
    repeat (first | rfl | split | dsimp only))
  control_sound := control_sound_same_counter (by
    intro env k
    dsimp [reshapeInt64AggNDArrayImpl, RuleImpl]
    repeat (first | rfl | split | dsimp only)) (by
    intro env env' k ctx
    have hctrl := ctx.control
    have hv := hctrl.lookup (ty := .privAggNDArray) .here
    have hshape := PrivAggNDArray.ControlRel.shape_eq hv
    have hdomain := PrivAggNDArray.ControlRel.domain_eq hv
    have hbound := PrivAggNDArray.ControlRel.bound_eq hv
    have hnew : (env.lookup (.there .here) : List Nat) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    show ResultControlRel _ (reshapeInt64AggNDArrayImpl env k).1
      (reshapeInt64AggNDArrayImpl env' k).1
    dsimp [reshapeInt64AggNDArrayImpl, RuleImpl]
    have hsize_iff :
        ((env.lookup (.there .here) : List Nat).natProd =
          (env.lookup .here : PrivAggNDArray).shape.natProd) ↔
        ((env'.lookup (.there .here) : List Nat).natProd =
          (env'.lookup .here : PrivAggNDArray).shape.natProd) := by
      rw [hnew, hshape]
    by_cases h_size :
        (env.lookup (.there .here) : List Nat).natProd =
          (env.lookup .here : PrivAggNDArray).shape.natProd
    · simp [h_size, hsize_iff.mp h_size]
      rw [hdomain, hbound, ← hnew]
      cases hdom' : (env'.lookup .here : PrivAggNDArray).domain with
      | nil =>
          simp [ResultControlRel]
      | cons d ds =>
        cases d with
        | int64 linf? l1? l2? =>
          cases ds <;> try simp [ResultControlRel]
          cases hbound' : (env'.lookup .here : PrivAggNDArray).bound with
          | nil =>
              simp
          | cons b bs =>
            cases bs <;> try simp
            refine ⟨rfl, rfl, rfl, rfl, ?_⟩
            intro hz
            have hzin : (env.lookup .here : PrivAggNDArray).IsZeroBound := by
              simpa [PrivAggNDArray.IsZeroBound,
                PrivAggNDArray.isZeroBoundBool, hbound, hbound'] using hz
            have hvEq := PrivAggNDArray.ControlRel.zero_bound_value_eq hv hzin
            rw [hvEq]
        | float64 finite linf? l1? l2? =>
            simp [ResultControlRel]
        | uint64 linf? =>
            simp [ResultControlRel]
    · have h_size' :
          ¬ (env'.lookup (.there .here) : List Nat).natProd =
            (env'.lookup .here : PrivAggNDArray).shape.natProd := by
        exact fun h => h_size (hsize_iff.mpr h)
      simp [h_size, h_size', ResultControlRel]
  )
  metadata_sound := by
    intro env out c c' envVal happly
    obtain ctx := reshapeInt64AggNDArray_ok_ctx happly
    rw [ctx.hout]
    have hmd := envVal.metadata (ty := .privAggNDArray) .here
    obtain ⟨hvalue_shape, hvalue_valid, _hlayout_valid, hdtype⟩ := hmd.shape
    refine ⟨?shape, ?domain, ?size⟩
    · refine ⟨?shape_eq, ?valid, ?layout, ?dtype⟩
      · simp [RawNDArrayValue.reshapeTo]
      · apply RawNDArrayValue.reshape_valid hvalue_valid
        rw [hvalue_shape]
        exact ctx.hsize
      · simp [AggNDArrayLayout.validFor]
      · have hdtypeInt : (env.lookup .here : PrivAggNDArray).value.dtype = .int64 := by
          rw [ctx.hdomain] at hdtype
          simpa [NDArrayDomain.dtype] using hdtype
        simpa [RawNDArrayValue.reshapeTo, NDArrayDomain.dtype] using hdtypeInt
    · show PrivAggNDArray.DomainValid _
      change NDArrayDomain.checkRawRecord (.int64 ctx.linf? ctx.l1? ctx.l2?)
        ((env.lookup .here : PrivAggNDArray).value.reshapeTo ctx.newShape)
      have hdomIn : NDArrayDomain.checkRawRecord
          (.int64 ctx.linf? ctx.l1? ctx.l2?)
          (env.lookup .here : PrivAggNDArray).value := by
        have hdomMeta := hmd.domain
        change PrivAggNDArray.DomainValid (env.lookup .here) at hdomMeta
        simpa [PrivAggNDArray.DomainValid, ctx.hdomain] using hdomMeta
      exact (NDArrayDomain.checkRawRecord_reshapeTo
        (.int64 ctx.linf? ctx.l1? ctx.l2?) ctx.newShape
        (env.lookup .here : PrivAggNDArray).value).2 hdomIn
    · trivial
  bound_sound := by
    intro env env' out out' c c' hinv hrun hrun' hout
    have hctrl_out := hout
    obtain ctx := reshapeInt64AggNDArray_ok_ctx hrun
    obtain ctx' := reshapeInt64AggNDArray_ok_ctx hrun'
    change PrivAggNDArray.ControlRel out out' at hctrl_out
    rw [ctx.hout, ctx'.hout] at hctrl_out
    rw [ctx.hout, ctx'.hout]
    refine ⟨PrivAggNDArray.ControlRel.layout_eq hctrl_out,
      PrivAggNDArray.ControlRel.shape_eq hctrl_out,
      PrivAggNDArray.ControlRel.domain_eq hctrl_out,
      PrivAggNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
    have hbr := hinv.bound.boundRel (ty := .privAggNDArray) .here
    rcases hbr with ⟨_hlayout, _hshape, _hdomain, _hboundEq, hbody⟩
    rw [ctx.hbound] at hbody
    have hdt : (env.lookup .here : PrivAggNDArray).value.dtype = .int64 := by
      have hdtype := (hinv.valid.metadata (ty := .privAggNDArray) .here).shape.2.2.2
      rw [ctx.hdomain] at hdtype
      simpa [NDArrayDomain.dtype] using hdtype
    have hdt' : (env'.lookup .here : PrivAggNDArray).value.dtype = .int64 := by
      have hdtype := (hinv.valid'.metadata (ty := .privAggNDArray) .here).shape.2.2.2
      rw [ctx'.hdomain] at hdtype
      simpa [NDArrayDomain.dtype] using hdtype
    cases hv : (env.lookup .here : PrivAggNDArray).value with
    | float64 raw =>
        rw [hv] at hdt
        simp [RawNDArrayValue.dtype] at hdt
    | uint64 raw =>
        rw [hv] at hdt
        simp [RawNDArrayValue.dtype] at hdt
    | int64 raw =>
        rw [hv] at hdt
        simp [RawNDArrayValue.dtype] at hdt
        cases hv' : (env'.lookup .here : PrivAggNDArray).value with
        | float64 raw' =>
            rw [hv'] at hdt'
            simp [RawNDArrayValue.dtype] at hdt'
        | uint64 raw' =>
            rw [hv'] at hdt'
            simp [RawNDArrayValue.dtype] at hdt'
        | int64 raw' =>
            rw [hv'] at hdt'
            simp [RawNDArrayValue.dtype] at hdt'
            rw [hv, hv'] at hbody
            simp [PrivAggNDArray.BoundRelBody] at hbody ⊢
            exact hbody
  align_sound := by
    intro env env' out out' k k' _hinv _hrun _hrun' _hout hmono
    exact alignNonRecord hmono

theorem intListAbsLe_true {E : Nat} {xs : List ℤ}
    (h : intListAbsLe E xs = true) :
    ∀ x ∈ xs, x.natAbs ≤ E := by
  rw [intListAbsLe, List.all_eq_true] at h
  intro x hx
  exact of_decide_eq_true (h x hx)

def subScaledPublicAggNDArrayRuleSound :
    RuleSoundness subScaledPublicAggNDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp [subScaledPublicAggNDArrayImpl]
    repeat
      first
      | rfl
      | split)
  control_sound := control_sound_same_counter (by
    intro env k
    dsimp [subScaledPublicAggNDArrayImpl]
    repeat
      first
      | rfl
      | split) (by
    intro env env' k ctx
    have hctrl := ctx.control
    have hv := hctrl.lookup .here
    have hest : (env.lookup (.there .here) : List ℤ) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have hk : (env.lookup (.there (.there .here)) : ℕ) =
        env'.lookup (.there (.there .here)) :=
      hctrl.lookup (.there (.there .here))
    have hE : (env.lookup (.there (.there (.there .here))) : ℕ) =
        env'.lookup (.there (.there (.there .here))) :=
      hctrl.lookup (.there (.there (.there .here)))
    have hshape : (env.lookup .here).shape = (env'.lookup .here).shape := hv.2.1
    have hdomain : (env.lookup .here).domain = (env'.lookup .here).domain := hv.2.2.1
    have hbound : (env.lookup .here).bound = (env'.lookup .here).bound := hv.2.2.2.1
    show ResultControlRel _ _ _
    dsimp [subScaledPublicAggNDArrayImpl]
    rw [hest, hk, hE, hshape, hdomain, hbound]
    repeat
      first
      | rfl
      | split
      | simp [ResultControlRel, ControlRel, PrivAggNDArray.ControlRel,
          PrivAggNDArray.IsZeroBound, PrivAggNDArray.isZeroBoundBool,
          AggBoundScalar.isZero]
  )
  metadata_sound := by
    intro env out c c' hvalid happly
    dsimp [subScaledPublicAggNDArrayImpl] at happly
    by_cases hlen : (env.lookup (.there .here) : List ℤ).length ==
        (env.lookup .here : PrivAggNDArray).shape.natProd
    · rw [if_pos hlen] at happly
      by_cases habs : intListAbsLe
          (env.lookup (.there (.there (.there .here))) : ℕ)
          (env.lookup (.there .here) : List ℤ) = true
      · rw [if_pos habs] at happly
        cases hl : (env.lookup .here : PrivAggNDArray).layout
        cases hdom : (env.lookup .here : PrivAggNDArray).domain with
        | nil =>
            rw [hdom] at happly
            simp at happly
        | cons d rest =>
            rw [hdom] at happly
            cases d with
            | float64 _ _ _ _ =>
                simp at happly
            | uint64 _ =>
                simp at happly
            | int64 linf l1 l2 =>
                cases linf with
                | none =>
                    simp at happly
                | some C =>
                    cases hbds : (env.lookup .here : PrivAggNDArray).bound with
                    | nil =>
                        rw [hbds] at happly
                        simp at happly
                    | cons b brest =>
                        rw [hbds] at happly
                        cases hbl1 : b.l1 with
                        | none =>
                            simp [hbl1] at happly
                        | some s =>
                            cases s with
                            | float64 _ =>
                                simp [hbl1] at happly
                            | dyadic _ _ =>
                                simp [hbl1] at happly
                            | nat B =>
                                by_cases hkfit :
                                    (env.lookup (.there (.there .here)) : ℕ) ≤ 62
                                · by_cases hfit :
                                      (2 ^
                                        (env.lookup (.there (.there .here)) : ℕ)) *
                                          C +
                                        (env.lookup (.there (.there (.there .here))) : ℕ) ≤
                                          Int64.maxValue.toInt.natAbs
                                  · simp [hbl1, hkfit, hfit] at happly
                                    cases happly
                                    subst out
                                    let raw : RawNDArray Int64 :=
                                      (env.lookup .here : PrivAggNDArray).value.toInt64
                                    have hmd := hvalid.metadata
                                      (ty := .privAggNDArray) .here
                                    have hdt :
                                        (env.lookup .here : PrivAggNDArray).value.dtype =
                                          .int64 := by
                                      have hhead := hmd.shape.2.2.2
                                      rw [hl, hdom] at hhead
                                      simpa [NDArrayDomain.dtype] using hhead
                                    have hvraw :
                                        (env.lookup .here : PrivAggNDArray).value =
                                          .int64 raw :=
                                      RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt
                                    have hraw_shape : raw.shape =
                                        (env.lookup .here : PrivAggNDArray).shape := by
                                      have hshape := hmd.shape.1
                                      rw [hvraw] at hshape
                                      simpa [raw] using hshape
                                    have hraw_valid : raw.Valid := by
                                      have hv := hmd.shape.2.1
                                      rw [hvraw] at hv
                                      simpa [raw] using hv
                                    have hlenEq :
                                        (env.lookup (.there .here) : List ℤ).length =
                                          raw.data.length := by
                                      have hp :
                                          (env.lookup (.there .here) : List ℤ).length =
                                            (env.lookup .here : PrivAggNDArray).shape.natProd := by
                                        exact (Nat.beq_eq_true_eq _ _).mp hlen
                                      rw [hp, ← hraw_shape, hraw_valid]
                                    refine ⟨?shape, ?domain, trivial⟩
                                    · refine ⟨?shape_eq, ?valid, ?layout, ?dtype⟩
                                      · simpa [raw] using hraw_shape
                                      · simpa [raw] using
                                          RawNDArray.subScaledInt64Public_valid
                                            (x := raw)
                                            (k := (env.lookup (.there (.there .here)) : ℕ))
                                            (estimate := (env.lookup (.there .here) : List ℤ))
                                            hraw_valid hlenEq
                                      · exact ⟨rfl, rfl⟩
                                      · rfl
                                    · simp [PrivAggNDArray.DomainValid,
                                        NDArrayDomain.checkRawRecord]
                                  · simp [hbl1, hkfit, hfit] at happly
                                · simp [hbl1, hkfit] at happly
      · rw [if_neg habs] at happly
        simp at happly
    · rw [if_neg hlen] at happly
      simp at happly
  bound_sound := by
    intro env env' out out' c c' hinv hrun hrun' _hout
    have hctrl := hinv.control
    have hvalid := hinv.valid
    have hvalid' := hinv.valid'
    have happly := hrun
    have happly' := hrun'
    have hvctrl := hctrl.lookup .here
    have hest : (env.lookup (.there .here) : List ℤ) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have hk : (env.lookup (.there (.there .here)) : ℕ) =
        env'.lookup (.there (.there .here)) :=
      hctrl.lookup (.there (.there .here))
    have hE : (env.lookup (.there (.there (.there .here))) : ℕ) =
        env'.lookup (.there (.there (.there .here))) :=
      hctrl.lookup (.there (.there (.there .here)))
    have hshape : (env.lookup .here).shape = (env'.lookup .here).shape := hvctrl.2.1
    have hdomain : (env.lookup .here).domain = (env'.lookup .here).domain := hvctrl.2.2.1
    have hboundEq : (env.lookup .here).bound = (env'.lookup .here).bound := hvctrl.2.2.2.1
    have hlayout : (env.lookup .here).layout = (env'.lookup .here).layout := hvctrl.1
    dsimp [subScaledPublicAggNDArrayImpl] at happly happly'
    by_cases hlen : (env.lookup (.there .here) : List ℤ).length ==
        (env.lookup .here : PrivAggNDArray).shape.natProd
    · rw [if_pos hlen] at happly
      have hlen' : (env'.lookup (.there .here) : List ℤ).length ==
          (env'.lookup .here : PrivAggNDArray).shape.natProd := by
        rw [← hest, ← hshape]
        exact hlen
      rw [if_pos hlen'] at happly'
      by_cases habs : intListAbsLe
          (env.lookup (.there (.there (.there .here))) : ℕ)
          (env.lookup (.there .here) : List ℤ) = true
      · rw [if_pos habs] at happly
        have habs' : intListAbsLe
            (env'.lookup (.there (.there (.there .here))) : ℕ)
            (env'.lookup (.there .here) : List ℤ) = true := by
          rw [← hE, ← hest]
          exact habs
        rw [if_pos habs'] at happly'
        cases hl : (env.lookup .here : PrivAggNDArray).layout
        have hl' : (env'.lookup .here : PrivAggNDArray).layout = .flat :=
          hlayout ▸ hl
        cases hdom : (env.lookup .here : PrivAggNDArray).domain with
        | nil =>
            rw [hdom] at happly
            simp at happly
        | cons d rest =>
            have hdom' : (env'.lookup .here : PrivAggNDArray).domain =
                d :: rest := hdomain ▸ hdom
            rw [hdom] at happly
            rw [hdom'] at happly'
            cases d with
            | float64 _ _ _ _ =>
                simp at happly
            | uint64 _ =>
                simp at happly
            | int64 linf l1 l2 =>
                cases linf with
                | none =>
                    simp at happly
                | some C =>
                    cases hbds : (env.lookup .here : PrivAggNDArray).bound with
                    | nil =>
                        rw [hbds] at happly
                        simp at happly
                    | cons b brest =>
                        have hbds' : (env'.lookup .here : PrivAggNDArray).bound =
                            b :: brest := hboundEq ▸ hbds
                        rw [hbds] at happly
                        rw [hbds'] at happly'
                        cases hbl1 : b.l1 with
                        | none =>
                            simp [hbl1] at happly
                        | some s =>
                            cases s with
                            | float64 _ =>
                                simp [hbl1] at happly
                            | dyadic _ _ =>
                                simp [hbl1] at happly
                            | nat B =>
                                have hkfit :
                                    (env.lookup (.there (.there .here)) : ℕ) ≤ 62 := by
                                  by_contra hnot
                                  simp [hbl1, hnot] at happly
                                have hkfit' :
                                    (env'.lookup (.there (.there .here)) : ℕ) ≤ 62 := by
                                  rw [← hk]
                                  exact hkfit
                                have hfit :
                                    (2 ^
                                      (env.lookup (.there (.there .here)) : ℕ)) *
                                        C +
                                      (env.lookup (.there (.there (.there .here))) : ℕ) ≤
                                        Int64.maxValue.toInt.natAbs := by
                                  by_contra hnot
                                  simp [hbl1, hkfit, hnot] at happly
                                simp [hbl1, hkfit, hfit] at happly
                                focus
                                  have hfit' :
                                      (2 ^
                                        (env'.lookup (.there (.there .here)) : ℕ)) *
                                          C +
                                        (env'.lookup (.there (.there (.there .here))) : ℕ) ≤
                                          Int64.maxValue.toInt.natAbs := by
                                    rw [← hk, ← hE]
                                    exact hfit
                                  simp [hbl1, hkfit', hfit'] at happly'
                                  cases happly
                                  cases happly'
                                  subst out
                                  subst out'
                                  refine ⟨rfl, hshape, rfl, by simp [hk], ?_⟩
                                  rw [← hk, ← hest]
                                  let raw : RawNDArray Int64 :=
                                    (env.lookup .here : PrivAggNDArray).value.toInt64
                                  let raw' : RawNDArray Int64 :=
                                    (env'.lookup .here : PrivAggNDArray).value.toInt64
                                  let est : List ℤ := env.lookup (.there .here)
                                  let k0 : ℕ := env.lookup (.there (.there .here))
                                  let E0 : ℕ :=
                                    env.lookup (.there (.there (.there .here)))
                                  let scaleZ : ℤ := (2 : ℤ) ^ k0
                                  let scaleN : ℕ := 2 ^ k0
                                  have hdt :
                                      (env.lookup .here : PrivAggNDArray).value.dtype =
                                        .int64 := by
                                    have hhead :=
                                      (hvalid.metadata (ty := .privAggNDArray) .here).shape.2.2.2
                                    rw [hl, hdom] at hhead
                                    simpa [NDArrayDomain.dtype] using hhead
                                  have hdt' :
                                      (env'.lookup .here : PrivAggNDArray).value.dtype =
                                        .int64 := by
                                    have hhead :=
                                      (hvalid'.metadata (ty := .privAggNDArray) .here).shape.2.2.2
                                    rw [hl', hdom'] at hhead
                                    simpa [NDArrayDomain.dtype] using hhead
                                  have hvraw :
                                      (env.lookup .here : PrivAggNDArray).value =
                                        .int64 raw :=
                                    RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt
                                  have hvraw' :
                                      (env'.lookup .here : PrivAggNDArray).value =
                                        .int64 raw' :=
                                    RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt'
                                  have hraw_shape : raw.shape =
                                      (env.lookup .here : PrivAggNDArray).shape := by
                                    have hshape0 :=
                                      (hvalid.metadata (ty := .privAggNDArray) .here).shape.1
                                    rw [hvraw] at hshape0
                                    simpa [raw] using hshape0
                                  have hraw_shape' : raw'.shape =
                                      (env'.lookup .here : PrivAggNDArray).shape := by
                                    have hshape0 :=
                                      (hvalid'.metadata (ty := .privAggNDArray) .here).shape.1
                                    rw [hvraw'] at hshape0
                                    simpa [raw'] using hshape0
                                  have hraw_valid : raw.Valid := by
                                    have hv :=
                                      (hvalid.metadata (ty := .privAggNDArray) .here).shape.2.1
                                    rw [hvraw] at hv
                                    simpa [raw] using hv
                                  have hraw_valid' : raw'.Valid := by
                                    have hv :=
                                      (hvalid'.metadata (ty := .privAggNDArray) .here).shape.2.1
                                    rw [hvraw'] at hv
                                    simpa [raw'] using hv
                                  have hdomValid :
                                      NDArrayDomain.checkRawRecord
                                        (.int64 (some C) l1 l2)
                                        (env.lookup .here : PrivAggNDArray).value := by
                                    have hdomMeta :=
                                      (hvalid.metadata (ty := .privAggNDArray) .here).domain
                                    change PrivAggNDArray.DomainValid
                                      (env.lookup .here : PrivAggNDArray) at hdomMeta
                                    simpa [PrivAggNDArray.DomainValid, hl, hdom] using hdomMeta
                                  have hdomValid' :
                                      NDArrayDomain.checkRawRecord
                                        (.int64 (some C) l1 l2)
                                        (env'.lookup .here : PrivAggNDArray).value := by
                                    have hdomMeta :=
                                      (hvalid'.metadata (ty := .privAggNDArray) .here).domain
                                    change PrivAggNDArray.DomainValid
                                      (env'.lookup .here : PrivAggNDArray) at hdomMeta
                                    simpa [PrivAggNDArray.DomainValid, hl', hdom'] using hdomMeta
                                  have hlinf : RawNDArray.checkLinfLe C raw := by
                                    rw [hvraw] at hdomValid
                                    exact hdomValid.1 C rfl
                                  have hlinf' : RawNDArray.checkLinfLe C raw' := by
                                    rw [hvraw'] at hdomValid'
                                    exact hdomValid'.1 C rfl
                                  have hestBound : ∀ e ∈ est, e.natAbs ≤ E0 := by
                                    exact intListAbsLe_true (E := E0) (xs := est) habs
                                  have hxdata :
                                      (RawNDArray.subScaledInt64Public raw k0 est).data.map
                                          Int64.toInt =
                                        raw.data.zipWith
                                          (fun v e => ((2 : ℤ) ^ k0) * v.toInt - e)
                                          est := by
                                    exact RawNDArray.subScaledInt64Public_toInt_data_eq
                                      (x := raw) (k := k0) (C := C) (E := E0)
                                      (estimate := est) hlinf hestBound hfit
                                  have hydata :
                                      (RawNDArray.subScaledInt64Public raw' k0 est).data.map
                                          Int64.toInt =
                                        raw'.data.zipWith
                                          (fun v e => ((2 : ℤ) ^ k0) * v.toInt - e)
                                          est := by
                                    exact RawNDArray.subScaledInt64Public_toInt_data_eq
                                      (x := raw') (k := k0) (C := C) (E := E0)
                                      (estimate := est) hlinf' hestBound hfit
                                  obtain ⟨_, _, _, _, hbody⟩ :=
                                    hinv.bound.boundRel (ty := .privAggNDArray) .here
                                  rw [hl, hbds, hvraw, hvraw'] at hbody
                                  have hraw_l1 :
                                      Metric.l1Int64List.dist raw.data raw'.data ≤ B := by
                                    simpa [PrivAggNDArray.BoundRelBody, hbl1] using hbody.1
                                  have hestLenRaw :
                                      (raw.data.map Int64.toInt).length = est.length := by
                                    have hp :
                                        est.length =
                                          (env.lookup .here : PrivAggNDArray).shape.natProd := by
                                      exact (Nat.beq_eq_true_eq _ _).mp hlen
                                    simpa using
                                      (calc
                                        (raw.data.map Int64.toInt).length = raw.data.length := by
                                          simp
                                        _ = raw.shape.natProd := hraw_valid
                                        _ = (env.lookup .here : PrivAggNDArray).shape.natProd := by
                                          rw [hraw_shape]
                                        _ = est.length := hp.symm)
                                  have hestLenRaw' :
                                      (raw'.data.map Int64.toInt).length = est.length := by
                                    have hp :
                                        est.length =
                                          (env.lookup .here : PrivAggNDArray).shape.natProd := by
                                      exact (Nat.beq_eq_true_eq _ _).mp hlen
                                    simpa using
                                      (calc
                                        (raw'.data.map Int64.toInt).length = raw'.data.length := by
                                          simp
                                        _ = raw'.shape.natProd := hraw_valid'
                                        _ = (env'.lookup .here : PrivAggNDArray).shape.natProd := by
                                          rw [hraw_shape']
                                        _ = (env.lookup .here : PrivAggNDArray).shape.natProd := by
                                          rw [← hshape]
                                        _ = est.length := hp.symm)
                                  have hxy :
                                      (raw.data.map Int64.toInt).length =
                                        (raw'.data.map Int64.toInt).length := by
                                    rw [hestLenRaw, hestLenRaw']
                                  have hscaled0 :=
                                    ListIntL1.dist_zipWith_scaled_sub_right_le
                                      scaleZ
                                      (raw.data.map Int64.toInt)
                                      (raw'.data.map Int64.toInt)
                                      est hxy hestLenRaw
                                  have hscaleAbs : scaleZ.natAbs = scaleN := by
                                    dsimp [scaleZ, scaleN, k0]
                                    norm_num
                                  have hscaled :
                                      ListIntL1.dist
                                          (raw.data.zipWith
                                            (fun v e => ((2 : ℤ) ^ k0) * v.toInt - e)
                                            est)
                                          (raw'.data.zipWith
                                            (fun v e => ((2 : ℤ) ^ k0) * v.toInt - e)
                                            est)
                                        ≤ scaleN *
                                          Metric.l1Int64List.dist raw.data raw'.data := by
                                    simpa [scaleZ, scaleN, Metric.l1Int64List,
                                      hscaleAbs, List.zipWith_map_left] using hscaled0
                                  have hdist :
                                      ListIntL1.dist
                                          (raw.data.zipWith
                                            (fun v e => ((2 : ℤ) ^ k0) * v.toInt - e)
                                            est)
                                          (raw'.data.zipWith
                                            (fun v e => ((2 : ℤ) ^ k0) * v.toInt - e)
                                            est)
                                        ≤ scaleN * B :=
                                    hscaled.trans (Nat.mul_le_mul_left scaleN hraw_l1)
                                  dsimp [PrivAggNDArray.BoundRelBody,
                                    Metric.l1Int64List]
                                  rw [hxdata, hydata]
                                  simpa [scaleN, k0] using hdist
      · rw [if_neg habs] at happly
        simp at happly
    · rw [if_neg hlen] at happly
      simp at happly
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def l1NormInt64AggNDArrayRuleSound :
    RuleSoundness l1NormInt64AggNDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp [l1NormInt64AggNDArrayImpl]
    repeat
      first
      | rfl
      | split)
  control_sound := control_sound_same_counter (by
    intro env k
    dsimp [l1NormInt64AggNDArrayImpl]
    repeat
      first
      | rfl
      | split) (by
    intro env env' k ctx
    have hv := ctx.control.lookup .here
    have hdomain : (env.lookup .here).domain = (env'.lookup .here).domain := hv.2.2.1
    have hbound : (env.lookup .here).bound = (env'.lookup .here).bound := hv.2.2.2.1
    show ResultControlRel _ _ _
    dsimp [l1NormInt64AggNDArrayImpl]
    rw [hdomain, hbound]
    cases (env'.lookup .here).domain with
    | nil => simp [ResultControlRel]
    | cons d rest =>
        cases (env'.lookup .here).bound with
        | nil => cases d <;> simp [ResultControlRel]
        | cons b brest =>
            cases d <;> simp [ResultControlRel]
            next linf l1 l2 =>
              cases hb1 : b.l1 with
              | none => simp
              | some s =>
                  cases s with
                  | nat B => exact ⟨rfl, rfl⟩
                  | float64 _ => simp
                  | dyadic B k => exact ⟨rfl, rfl⟩
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' _hout
    have hvalid := hinv.valid
    have hvalid' := hinv.valid'
    have hboundRel := hinv.bound
    have happly₁ := hrun
    have happly₂ := hrun'
    have hvctrl := hinv.control.lookup .here
    have hlayout : (env.lookup .here).layout = (env'.lookup .here).layout := hvctrl.1
    have hdomain : (env.lookup .here).domain = (env'.lookup .here).domain := hvctrl.2.2.1
    have hboundEq : (env.lookup .here).bound = (env'.lookup .here).bound := hvctrl.2.2.2.1
    dsimp [l1NormInt64AggNDArrayImpl] at happly₁ happly₂
    cases hl : (env.lookup .here).layout
    · have hl' : (env'.lookup .here).layout = .flat := hlayout ▸ hl
      cases hdom : (env.lookup .here).domain with
      | nil =>
          rw [hdom] at happly₁
          simp at happly₁
      | cons d rest =>
          have hdom' : (env'.lookup .here).domain = d :: rest := hdomain ▸ hdom
          rw [hdom] at happly₁
          rw [hdom'] at happly₂
          cases d with
          | float64 _ _ _ _ =>
              simp at happly₁
          | uint64 _ =>
              simp at happly₁
          | int64 linf l1 l2 =>
              cases hbds : (env.lookup .here).bound with
              | nil =>
                  rw [hbds] at happly₁
                  simp at happly₁
              | cons b brest =>
                  have hbds' : (env'.lookup .here).bound = b :: brest :=
                    hboundEq ▸ hbds
                  rw [hbds] at happly₁
                  rw [hbds'] at happly₂
                  cases hbl1 : b.l1 with
                  | none =>
                      simp [hbl1] at happly₁
                  | some s =>
                      cases s with
                      | float64 _ =>
                          simp [hbl1] at happly₁
                      | nat B =>
                          simp [hbl1] at happly₁ happly₂
                          obtain ⟨hw, _⟩ := happly₁
                          obtain ⟨hw', _⟩ := happly₂
                          cases hw
                          cases hw'
                          refine ⟨rfl, rfl, ?_⟩
                          let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
                          let raw' : RawNDArray Int64 := (env'.lookup .here).value.toInt64
                          have hdt : (env.lookup .here).value.dtype = .int64 := by
                            have hhead := (hvalid.metadata .here).shape.2.2.2
                            rw [hl, hdom] at hhead
                            simpa [NDArrayDomain.dtype] using hhead
                          have hdt' : (env'.lookup .here).value.dtype = .int64 := by
                            have hhead := (hvalid'.metadata .here).shape.2.2.2
                            rw [hl', hdom'] at hhead
                            simpa [NDArrayDomain.dtype] using hhead
                          have hvraw :
                              (env.lookup .here).value = .int64 raw :=
                            RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt
                          have hvraw' :
                              (env'.lookup .here).value = .int64 raw' :=
                            RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt'
                          obtain ⟨_, _, _, _, hbody⟩ := hboundRel.boundRel .here
                          rw [hl, hbds, hvraw, hvraw'] at hbody
                          have hraw_l1 :
                              Metric.l1Int64List.dist raw.data raw'.data ≤ B := by
                            simpa [PrivAggNDArray.BoundRelBody, hbl1] using hbody.1
                          let xs : List ℤ := raw.data.map Int64.toInt
                          let ys : List ℤ := raw'.data.map Int64.toInt
                          have hfixed :
                              Metric.nat.dist (ListIntL1.dist xs []) (ListIntL1.dist ys [])
                                ≤ ListIntL1.dist xs ys :=
                            Metric.dist_to_fixed_le Metric.l1IntList xs ys []
                          have htotal :
                              Metric.nat.dist
                                ((raw.data.map (fun v => v.toInt.natAbs)).sum)
                                ((raw'.data.map (fun v => v.toInt.natAbs)).sum)
                                ≤ B := by
                            have hdist := hfixed.trans hraw_l1
                            simpa [xs, ys, Metric.l1Int64List,
                              ListIntL1.dist_nil_right_eq_sum_natAbs] using hdist
                          change Metric.int.dist
                              (((raw.data.map (fun v => v.toInt.natAbs)).sum : ℤ))
                              (((raw'.data.map (fun v => v.toInt.natAbs)).sum : ℤ))
                            ≤ B
                          rw [ListIntL1.sum_map_natCast_int
                              (fun v : Int64 => v.toInt.natAbs) raw.data,
                            ListIntL1.sum_map_natCast_int
                              (fun v : Int64 => v.toInt.natAbs) raw'.data]
                          rw [Metric.int_dist_natCast_eq_nat]
                          exact htotal
                      | dyadic B k =>
                          simp [hbl1] at happly₁ happly₂
                          obtain ⟨hw, _⟩ := happly₁
                          obtain ⟨hw', _⟩ := happly₂
                          cases hw
                          cases hw'
                          refine ⟨rfl, rfl, ?_⟩
                          let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
                          let raw' : RawNDArray Int64 := (env'.lookup .here).value.toInt64
                          have hdt : (env.lookup .here).value.dtype = .int64 := by
                            have hhead := (hvalid.metadata .here).shape.2.2.2
                            rw [hl, hdom] at hhead
                            simpa [NDArrayDomain.dtype] using hhead
                          have hdt' : (env'.lookup .here).value.dtype = .int64 := by
                            have hhead := (hvalid'.metadata .here).shape.2.2.2
                            rw [hl', hdom'] at hhead
                            simpa [NDArrayDomain.dtype] using hhead
                          have hvraw :
                              (env.lookup .here).value = .int64 raw :=
                            RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt
                          have hvraw' :
                              (env'.lookup .here).value = .int64 raw' :=
                            RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt'
                          obtain ⟨_, _, _, _, hbody⟩ := hboundRel.boundRel .here
                          rw [hl, hbds, hvraw, hvraw'] at hbody
                          have hraw_l1 :
                              Metric.l1Int64List.dist raw.data raw'.data ≤ B := by
                            simpa [PrivAggNDArray.BoundRelBody, hbl1] using hbody.1
                          let xs : List ℤ := raw.data.map Int64.toInt
                          let ys : List ℤ := raw'.data.map Int64.toInt
                          have hfixed :
                              Metric.nat.dist (ListIntL1.dist xs []) (ListIntL1.dist ys [])
                                ≤ ListIntL1.dist xs ys :=
                            Metric.dist_to_fixed_le Metric.l1IntList xs ys []
                          have htotal :
                              Metric.nat.dist
                                ((raw.data.map (fun v => v.toInt.natAbs)).sum)
                                ((raw'.data.map (fun v => v.toInt.natAbs)).sum)
                                ≤ B := by
                            have hdist := hfixed.trans hraw_l1
                            simpa [xs, ys, Metric.l1Int64List,
                              ListIntL1.dist_nil_right_eq_sum_natAbs] using hdist
                          change Metric.int.dist
                              (((raw.data.map (fun v => v.toInt.natAbs)).sum : ℤ))
                              (((raw'.data.map (fun v => v.toInt.natAbs)).sum : ℤ))
                            ≤ B
                          rw [ListIntL1.sum_map_natCast_int
                              (fun v : Int64 => v.toInt.natAbs) raw.data,
                            ListIntL1.sum_map_natCast_int
                              (fun v : Int64 => v.toInt.natAbs) raw'.data]
                          rw [Metric.int_dist_natCast_eq_nat]
                          exact htotal
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def zeroBoundAggNDArrayToPublicFloat64NDArrayRuleSound :
    RuleSoundness zeroBoundAggNDArrayToPublicFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [zeroBoundAggNDArrayToPublicFloat64NDArrayImpl, RuleImpl]
    split
    · split <;> rfl
    · rfl)
  control_sound := control_sound_same_counter (by
    intro env k
    dsimp only [zeroBoundAggNDArrayToPublicFloat64NDArrayImpl, RuleImpl]
    split
    · split <;> rfl
    · rfl) (by
    intro env env' k ctx
    have hctrl_v : PrivAggNDArray.ControlRel
        (env.lookup .here) (env'.lookup .here) := ctx.control.lookup .here
    show ResultControlRel _ _ _
    dsimp only [zeroBoundAggNDArrayToPublicFloat64NDArrayImpl, RuleImpl]
    have h_lay : (env.lookup .here).layout = (env'.lookup .here).layout :=
      hctrl_v.1
    have h_dom : (env.lookup .here).domain = (env'.lookup .here).domain :=
      hctrl_v.2.2.1
    have h_bd : (env.lookup .here).bound = (env'.lookup .here).bound :=
      hctrl_v.2.2.2.1
    have hzb_eq : (env.lookup .here).isZeroBoundBool =
                  (env'.lookup .here).isZeroBoundBool := by
      unfold PrivAggNDArray.isZeroBoundBool
      rw [h_bd]
    by_cases hzb : (env.lookup .here).isZeroBoundBool = true
    · -- true case: zero-bound, both runtime checks pass
      have hzb' : (env'.lookup .here).isZeroBoundBool = true := hzb_eq ▸ hzb
      simp only [hzb, hzb']
      have hzb_prop : (env.lookup .here).IsZeroBound :=
        PrivAggNDArray.isZeroBoundBool_eq_true_iff.mp hzb
      have hval := PrivAggNDArray.ControlRel.zero_bound_value_eq hctrl_v hzb_prop
      rw [← h_dom]
      cases hdomain : (env.lookup .here).domain with
      | nil => simp [ResultControlRel]
      | cons d rest =>
          cases d <;> cases rest <;> simp [ResultControlRel, hval]
    · -- false case: both runtime checks fail; both return error
      have hzb_false : (env.lookup .here).isZeroBoundBool = false := by
        cases h_bool : (env.lookup .here).isZeroBoundBool with
        | true => exact absurd h_bool hzb
        | false => rfl
      have hzb_false' : (env'.lookup .here).isZeroBoundBool = false := hzb_eq ▸ hzb_false
      simp only [hzb_false, hzb_false']
      simp [ResultControlRel]
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

/-! ### Dtype-eq helper for PrivAggNDArray.

    Given two `PrivAggNDArray` values with equal `domain` and valid
    metadata, their `value.dtype` matches. -/
theorem PrivAggNDArray.value_dtype_eq_of_domain_eq
    {v v' : PrivAggNDArray}
    (h_dom : v.domain = v'.domain)
    (h_md : PrivAggNDArray.MetadataValid v)
    (h_md' : PrivAggNDArray.MetadataValid v') :
    v.value.dtype = v'.value.dtype := by
  have h := h_md.shape.2.2.2
  have h' := h_md'.shape.2.2.2
  cases hl : v.layout with
  | flat =>
    cases hd : v.domain with
    | nil => rw [hl, hd] at h; exact absurd h id
    | cons d _ =>
      rw [hl, hd] at h
      cases hl' : v'.layout with
      | flat =>
        rw [hl'] at h'
        rw [← h_dom, hd] at h'
        rw [h, h']

theorem PrivAggNDArray.value_dtype_eq_domain_head_dtype
    {v : PrivAggNDArray} {d : NDArrayDomain} {rest : List NDArrayDomain}
    (h_md : PrivAggNDArray.MetadataValid v)
    (hd : v.domain = d :: rest) :
    v.value.dtype = d.dtype := by
  have h := h_md.shape.2.2.2
  cases hl : v.layout with
  | flat =>
      rw [hl, hd] at h
      exact h

def descaleInt64ToFloat64AggNDArrayRuleSound :
    RuleSoundness descaleInt64ToFloat64AggNDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp [descaleInt64ToFloat64AggNDArrayImpl]
    repeat
      first
      | rfl
      | split)
  control_sound := control_sound_same_counter (by
    intro env k
    dsimp [descaleInt64ToFloat64AggNDArrayImpl]
    repeat
      first
      | rfl
      | split) (by
    intro env env' k ctx
    have hctrl := ctx.control
    have h_v := hctrl.lookup .here
    have h_k : (env.lookup (.there .here) : Int) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have h_sh : (env.lookup .here).shape = (env'.lookup .here).shape :=
      h_v.2.1
    have h_bd : (env.lookup .here).bound = (env'.lookup .here).bound :=
      h_v.2.2.2.1
    show ResultControlRel _ _ _
    dsimp [descaleInt64ToFloat64AggNDArrayImpl]
    rw [h_k]
    by_cases h0 : (0 : Int) ≤ env'.lookup (.there .here)
    case neg =>
      simp [h0, ResultControlRel]
    case pos =>
      simp [h0]
      cases hdom : (env.lookup .here).domain with
      | nil =>
          have hdom' : (env'.lookup .here).domain = [] := h_v.2.2.1 ▸ hdom
          rw [hdom']
          simp [ResultControlRel]
      | cons d rest =>
          have hdom' : (env'.lookup .here).domain = d :: rest := h_v.2.2.1 ▸ hdom
          rw [hdom']
          cases d with
          | float64 finite linf l1 l2 =>
              simp [ResultControlRel]
          | uint64 linf =>
              simp [ResultControlRel]
          | int64 linf l1 l2 =>
              cases linf with
              | none =>
                  simp [ResultControlRel]
              | some linfC =>
                  by_cases hlinf : linfC ≤ exactBinary64IntBound
                  · simp [descaleDomainLinfOk, hlinf]
                    by_cases hk : (env'.lookup (.there .here) : Int) ≤ (descaleScaleMax : Int)
                    · rw [if_pos (by simpa [descaleScaleMax] using hk),
                          if_pos (by simpa [descaleScaleMax] using hk)]
                      cases hbd : (env.lookup .here).bound with
                      | nil =>
                          have hbd' : (env'.lookup .here).bound = [] := h_bd ▸ hbd
                          rw [hbd']
                          simp [ResultControlRel]
                      | cons b restb =>
                          have hbd' : (env'.lookup .here).bound = b :: restb := h_bd ▸ hbd
                          rw [hbd']
                          cases hdesc : AggBound.descaleToFloat64 b
                              (env'.lookup (.there .here) : Int).toNat with
                          | error e =>
                              simp [hdesc, ResultControlRel]
                          | ok bDescaled =>
                              simp [hdesc]
                              show PrivAggNDArray.ControlRel _ _
                              refine ⟨rfl, h_sh, rfl, rfl, ?_⟩
                              intro hzb
                              exfalso
                              have hl0 : bDescaled.l0 = none :=
                                AggBound.descaleToFloat64_l0_none hdesc
                              unfold PrivAggNDArray.IsZeroBound at hzb
                              simp [PrivAggNDArray.isZeroBoundBool, hl0, Option.elim] at hzb
                    · rw [if_neg (by simpa [descaleScaleMax] using hk),
                          if_neg (by simpa [descaleScaleMax] using hk)]
                      simp [ResultControlRel]
                  · simp [descaleDomainLinfOk, hlinf, ResultControlRel]
  )
  metadata_sound := by
    intro env w c c' hvalid happly
    dsimp [descaleInt64ToFloat64AggNDArrayImpl] at happly
    by_cases h0 : (0 : Int) ≤ env.lookup (.there .here)
    case neg =>
      rw [if_neg h0] at happly; exact absurd happly (by simp)
    case pos =>
      rw [if_pos h0] at happly
      cases hdom : (env.lookup .here).domain with
      | nil =>
          rw [hdom] at happly
          exact absurd happly (by simp)
      | cons d rest =>
          rw [hdom] at happly
          cases d with
          | float64 finite linf l1 l2 =>
              exact absurd happly (by simp)
          | uint64 linf =>
              exact absurd happly (by simp)
          | int64 linf l1 l2 =>
              cases linf with
              | none =>
                  exact absurd happly (by simp)
              | some linfC =>
                  by_cases hlinf : linfC ≤ exactBinary64IntBound
                  · simp [descaleDomainLinfOk, hlinf] at happly
                    by_cases hk : (env.lookup (.there .here) : Int) ≤ (descaleScaleMax : Int)
                    · rw [if_pos (by simpa [descaleScaleMax] using hk)] at happly
                      cases hbd : (env.lookup .here).bound with
                      | nil =>
                          rw [hbd] at happly
                          simp only at happly
                          exact absurd happly (by simp)
                      | cons b restb =>
                          rw [hbd] at happly
                          simp only at happly
                          cases hdesc : AggBound.descaleToFloat64 b
                              (env.lookup (.there .here) : Int).toNat with
                          | error e =>
                              rw [hdesc] at happly
                              exact absurd happly (by simp)
                          | ok bDescaled =>
                              rw [hdesc] at happly
                              injection happly with hres _
                              injection hres with hw
                              cases hw
                              have hShv := (hvalid.metadata .here).shape
                              have hdt : (env.lookup .here).value.dtype = .int64 := by
                                have hhead := PrivAggNDArray.value_dtype_eq_domain_head_dtype
                                  (hvalid.metadata .here) hdom
                                simpa [NDArrayDomain.dtype] using hhead
                              have hv0 := RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt
                              have hRawValid : (env.lookup .here).value.Valid := hShv.2.1
                              have hval_eq : (env.lookup .here).value.shape =
                                  (env.lookup .here).shape := hShv.1
                              rw [hv0] at hRawValid hval_eq
                              refine ⟨⟨?val_shape, ?val_valid, ?layout_valid, ?dt⟩, ?domain, trivial⟩
                              case domain =>
                                show PrivAggNDArray.DomainValid _
                                simp only [PrivAggNDArray.DomainValid]
                                exact NDArrayDomain.checkRawRecord_top_float64 rfl
                              case val_shape =>
                                show (RawNDArrayValue.float64
                                    (RawNDArray.descaleInt64ToFloat64
                                      (env.lookup .here).value.toInt64 _)).shape
                                  = (env.lookup .here).shape
                                rw [RawNDArrayValue.shape_float64,
                                    RawNDArray.descaleInt64ToFloat64_shape]
                                exact hval_eq
                              case val_valid =>
                                show (RawNDArrayValue.float64
                                    (RawNDArray.descaleInt64ToFloat64
                                      (env.lookup .here).value.toInt64 _)).Valid
                                exact RawNDArray.descaleInt64ToFloat64_valid hRawValid
                              case layout_valid => exact ⟨rfl, rfl⟩
                              case dt => rfl
                    · rw [if_neg (by simpa [descaleScaleMax] using hk)] at happly
                      exact absurd happly (by simp)
                  · exact absurd happly (by simp [descaleDomainLinfOk, hlinf])
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have hctrl := hinv.control
    have happly₁ := hrun
    have happly₂ := hrun'
    have hctrl_out := hout
    have h_v := hctrl.lookup .here
    have h_k : (env.lookup (.there .here) : Int) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have h_bd : (env.lookup .here).bound = (env'.lookup .here).bound :=
      h_v.2.2.2.1
    have hbody := (hinv.bound.boundRel .here).2.2.2.2
    have h_dom_eq : (env.lookup .here).domain = (env'.lookup .here).domain :=
      h_v.2.2.1
    dsimp [descaleInt64ToFloat64AggNDArrayImpl] at happly₁ happly₂
    by_cases h0 : (0 : Int) ≤ env.lookup (.there .here)
    case neg =>
      rw [if_neg h0] at happly₁; exact absurd happly₁ (by simp)
    case pos =>
      have h0' : (0 : Int) ≤ env'.lookup (.there .here) := h_k ▸ h0
      rw [if_pos h0] at happly₁
      rw [if_pos h0'] at happly₂
      cases hdom : (env.lookup .here).domain with
      | nil =>
          rw [hdom] at happly₁
          exact absurd happly₁ (by simp)
      | cons d rest =>
          have hdom' : (env'.lookup .here).domain = d :: rest := h_dom_eq ▸ hdom
          rw [hdom] at happly₁
          rw [hdom'] at happly₂
          cases d with
          | float64 finite linf l1 l2 =>
              exact absurd happly₁ (by simp)
          | uint64 linf =>
              exact absurd happly₁ (by simp)
          | int64 linf l1 l2 =>
              cases linf with
              | none =>
                  exact absurd happly₁ (by simp)
              | some linfC =>
                  by_cases hlinf : linfC ≤ exactBinary64IntBound
                  · simp [descaleDomainLinfOk, hlinf] at happly₁ happly₂
                    by_cases hk : (env.lookup (.there .here) : Int) ≤ (descaleScaleMax : Int)
                    · have hk' : (env'.lookup (.there .here) : Int) ≤ (descaleScaleMax : Int) :=
                        h_k ▸ hk
                      rw [if_pos (by simpa [descaleScaleMax] using hk)] at happly₁
                      rw [if_pos (by simpa [descaleScaleMax] using hk')] at happly₂
                      cases hbd : (env.lookup .here).bound with
                      | nil =>
                          rw [hbd] at happly₁
                          simp only at happly₁
                          exact absurd happly₁ (by simp)
                      | cons b restb =>
                          have hbd' : (env'.lookup .here).bound = b :: restb := h_bd ▸ hbd
                          rw [hbd] at happly₁
                          rw [hbd'] at happly₂
                          simp only at happly₁ happly₂
                          cases hdesc : AggBound.descaleToFloat64 b
                              (env.lookup (.there .here) : Int).toNat with
                          | error e =>
                              rw [hdesc] at happly₁
                              simp only at happly₁
                              exact absurd happly₁ (by simp)
                          | ok bDescaled =>
                              have hdesc' :
                                  AggBound.descaleToFloat64 b
                                      (env'.lookup (.there .here) : Int).toNat
                                    = .ok bDescaled := by rw [← h_k]; exact hdesc
                              rw [hdesc] at happly₁
                              rw [hdesc'] at happly₂
                              simp only at happly₁ happly₂
                              injection happly₁ with hres₁ _
                              injection happly₂ with hres₂ _
                              injection hres₁ with hw₁
                              injection hres₂ with hw₂
                              cases hw₁; cases hw₂
                              refine ⟨hctrl_out.1, hctrl_out.2.1, hctrl_out.2.2.1,
                                      hctrl_out.2.2.2.1, ?_⟩
                              have hl0 : bDescaled.l0 = none :=
                                AggBound.descaleToFloat64_l0_none hdesc
                              have hl1form := AggBound.descaleToFloat64_l1_match hdesc
                              have hl2form := AggBound.descaleToFloat64_l2_match hdesc
                              have hdt₁ : (env.lookup .here).value.dtype = .int64 := by
                                have hhead := PrivAggNDArray.value_dtype_eq_domain_head_dtype
                                  (hinv.valid.metadata .here) hdom
                                simpa [NDArrayDomain.dtype] using hhead
                              have hdt₂ : (env'.lookup .here).value.dtype = .int64 := by
                                have hhead := PrivAggNDArray.value_dtype_eq_domain_head_dtype
                                  (hinv.valid'.metadata .here) hdom'
                                simpa [NDArrayDomain.dtype] using hhead
                              have hv₁ := RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt₁
                              have hv₂ := RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt₂
                              rw [hbd, hv₁, hv₂] at hbody
                              show PrivAggNDArray.BoundRelBody .flat
                                [bDescaled]
                                (.float64 (RawNDArray.descaleInt64ToFloat64
                                  (env.lookup .here).value.toInt64 _))
                                (.float64 (RawNDArray.descaleInt64ToFloat64
                                  (env'.lookup .here).value.toInt64 _))
                              unfold PrivAggNDArray.BoundRelBody
                              have hcond_false :
                                  ((bDescaled.l0.elim false AggBoundScalar.isZero) &&
                                   (bDescaled.l1.elim false AggBoundScalar.isZero) &&
                                   (bDescaled.linf.elim false AggBoundScalar.isZero) &&
                                   (bDescaled.l2.elim false AggBoundScalar.isZero)) = false := by
                                rw [hl0]; simp [Option.elim]
                              simp only [hcond_false]
                              refine ⟨?l1w, ?l2w⟩
                              case l1w =>
                                cases hbl1 : b.l1 with
                                | none =>
                                    rw [hbl1] at hl1form
                                    simp [AggBoundScalar.descaleNatToFloat64] at hl1form
                                    rw [← hl1form]
                                    trivial
                                | some s =>
                                    cases s with
                                    | nat n =>
                                        rw [hbl1] at hl1form
                                        simp only [AggBoundScalar.descaleNatToFloat64] at hl1form
                                        by_cases hv2 :
                                            AggBoundScalar.isValidFloatBound
                                              (descaleNatBound n
                                                (env.lookup (.there .here) : Int).toNat) = true
                                        · rw [if_pos hv2] at hl1form
                                          injection hl1form with h_inj
                                          rw [← h_inj]
                                          have hbody_l1 := hbody.1
                                          rw [hbl1] at hbody_l1
                                          refine ⟨(env.lookup .here).value.toInt64,
                                                  (env'.lookup .here).value.toInt64,
                                                  rfl, ?_, hbody_l1⟩
                                          rw [h_k]
                                        · rw [if_neg hv2] at hl1form
                                          cases hl1form
                                    | float64 _ =>
                                        rw [hbl1] at hl1form
                                        simp [AggBoundScalar.descaleNatToFloat64] at hl1form
                                    | dyadic _ _ =>
                                        rw [hbl1] at hl1form
                                        simp [AggBoundScalar.descaleNatToFloat64] at hl1form
                              case l2w =>
                                cases hbl2 : b.l2 with
                                | none =>
                                    rw [hbl2] at hl2form
                                    simp [AggBoundScalar.descaleNatToFloat64] at hl2form
                                    rw [← hl2form]
                                    trivial
                                | some s =>
                                    cases s with
                                    | nat n =>
                                        rw [hbl2] at hl2form
                                        simp only [AggBoundScalar.descaleNatToFloat64] at hl2form
                                        by_cases hv2 :
                                            AggBoundScalar.isValidFloatBound
                                              (descaleNatBound n
                                                (env.lookup (.there .here) : Int).toNat) = true
                                        · rw [if_pos hv2] at hl2form
                                          injection hl2form with h_inj
                                          rw [← h_inj]
                                          have hbody_l2 := hbody.2
                                          rw [hbl2] at hbody_l2
                                          refine ⟨(env.lookup .here).value.toInt64,
                                                  (env'.lookup .here).value.toInt64,
                                                  rfl, ?_, hbody_l2⟩
                                          rw [h_k]
                                        · rw [if_neg hv2] at hl2form
                                          cases hl2form
                                    | float64 _ =>
                                        rw [hbl2] at hl2form
                                        simp [AggBoundScalar.descaleNatToFloat64] at hl2form
                                    | dyadic _ _ =>
                                        rw [hbl2] at hl2form
                                        simp [AggBoundScalar.descaleNatToFloat64] at hl2form
                    · rw [if_neg (by simpa [descaleScaleMax] using hk)] at happly₁
                      exact absurd happly₁ (by simp)
                  · exact absurd happly₁ (by simp [descaleDomainLinfOk, hlinf])
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)


def publicFloat64NDArrayToZeroBoundAggNDArrayRuleSound :
    RuleSoundness publicFloat64NDArrayToZeroBoundAggNDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [publicFloat64NDArrayToZeroBoundAggNDArrayImpl, RuleImpl]
    split <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env k
    dsimp only [publicFloat64NDArrayToZeroBoundAggNDArrayImpl, RuleImpl]
    split <;> rfl) (by
    intro env env' k ctx
    have hraw : (env.lookup .here : RawNDArray Float) = env'.lookup .here :=
      ctx.control.lookup .here
    show ResultControlRel _ _ _
    dsimp only [publicFloat64NDArrayToZeroBoundAggNDArrayImpl, RuleImpl]
    rw [hraw]
    split
    · exact ⟨rfl, rfl, rfl, rfl, fun _ => rfl⟩
    · simp [ResultControlRel]
  )
  metadata_sound := by
    intro env w c c' _ happly
    dsimp only [publicFloat64NDArrayToZeroBoundAggNDArrayImpl, RuleImpl] at happly
    split at happly
    · rename_i hvb
      injection happly with hres _
      injection hres with hw
      cases hw
      refine ⟨⟨?sh, ?val, ?layout, ?dt⟩, ?domain, trivial⟩
      case domain =>
        show PrivAggNDArray.DomainValid _
        simp only [PrivAggNDArray.DomainValid]
        exact NDArrayDomain.checkRawRecord_top_float64 rfl
      case sh => rw [RawNDArrayValue.shape_float64]
      case val =>
        change (env.lookup .here).Valid
        exact RawNDArray.validBool_eq_true_iff.mp hvb
      case layout => exact ⟨rfl, rfl⟩
      case dt => rfl
    · exact absurd happly (by simp)
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' _hout
    have happly₁ := hrun
    have hraw : (env.lookup .here : RawNDArray Float) = env'.lookup .here :=
      hinv.control.lookup .here
    have heq : publicFloat64NDArrayToZeroBoundAggNDArrayImpl env c =
               publicFloat64NDArrayToZeroBoundAggNDArrayImpl env' c := by
      dsimp only [publicFloat64NDArrayToZeroBoundAggNDArrayImpl, RuleImpl]; rw [hraw]
    have hww : w = w' := by
      have h := happly₁
      rw [heq, hrun'] at h
      injection h with hres _
      injection hres with h_inner
      exact h_inner.symm
    subst hww
    -- happly₁ now: publicFloat64NDArrayToZeroBoundAggNDArrayImpl env c = (.ok w, c').
    -- Extract w's structure for BoundRelBody.
    dsimp only [publicFloat64NDArrayToZeroBoundAggNDArrayImpl, RuleImpl] at happly₁
    split at happly₁
    · injection happly₁ with hres _
      injection hres with hw
      cases hw
      refine ⟨rfl, rfl, rfl, rfl, ?_⟩
      show PrivAggNDArray.BoundRelBody _ _ _ _
      simp [PrivAggNDArray.BoundRelBody, AggBound.uniform, AggBound.uniformNat,
            AggBoundScalar.isZero]
    · exact absurd happly₁ (by simp)
  align_sound := by
    intro env env' w w' k k' _hinv _hrun _hrun' _hout hmono
    exact alignNonRecord hmono

end PrivJail
