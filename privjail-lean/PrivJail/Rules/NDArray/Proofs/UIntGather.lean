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

import PrivJail.Rules.NDArray.Impls.UIntGather
import PrivJail.Rules.NDArray.Proofs.AggregateConversions

noncomputable section

namespace PrivJail

/-! NDArray uint64 clipping and public-table gather proofs. -/

/-! ### `clipUInt64NDArrayRule` range restriction

Separate range/domain restriction from `astype`. Takes a uint64
PrivNDArray and a public `K`, returns the
same NDArray with each cell clipped to `[0, K-1]` and the output
domain tightened to `.uint64 (some (K - 1))`.

For `K = 0`, every cell is clipped to `0` and the output domain
is conservatively `.uint64 (some 0)` (the K = 0 edge case is
benign — empty labels in practice).

The rule is the missing piece on the path
`labels.astype(uint64).clip(0, K - 1)` so that `pnp.eye(K)[labels]`
can find the `linf` fact gather demands. -/
-- `RawNDArray.clipUInt64` + `_shape` + `_valid` + `_cell_bound` live in
-- `PrivJail/Raw/Numpy/Derived.lean`; the one-op `clipUInt64Upper`
-- primitive lives in `PrivJail/Raw/Numpy/Primitive.lean`.

/-- Records bridge for clipUInt64: per-record clip of input. -/
theorem RawNDArrayValue.recordsAlongBottom_clipUInt64
    (ps : PrivShape) (x : RawNDArray UInt64) (K : ℕ) :
    (RawNDArrayValue.uint64 (RawNDArray.clipUInt64 x K)).recordsAlongBottom ps =
      ((RawNDArrayValue.uint64 x).recordsAlongBottom ps).map
        (fun rec => match rec with
          | .uint64 r => RawNDArrayValue.uint64 (RawNDArray.clipUInt64 r K)
          | _ => rec) := by
  rw [RawNDArrayValue.recordsAlongBottom_uint64,
      RawNDArrayValue.recordsAlongBottom_uint64,
      RawNDArray.clipUInt64_eq_map,
      RawNDArray.recordsAlongBottom_map, List.map_map, List.map_map]
  apply List.map_congr_left
  intro r _
  change RawNDArrayValue.uint64
      (RawNDArray.map
        (fun c => if c.toNat ≤ K - 1 then c else UInt64.ofNat (K - 1)) r) =
    RawNDArrayValue.uint64 (RawNDArray.clipUInt64 r K)
  rw [RawNDArray.clipUInt64_eq_map]

def clipUInt64NDArrayRuleSound :
    RuleSoundness clipUInt64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    simp only [clipUInt64NDArrayImpl]
    split <;> try rfl
    split <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env c
    simp only [clipUInt64NDArrayImpl]
    split <;> try rfl
    split <;> rfl) (by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨hps, hal, hdom, hbd, hmr⟩ := hctrl.lookup .here
    have h_K : (env.lookup (.there .here) : ℕ) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have h_dt : (env.lookup .here).value.dtype =
        (env'.lookup .here).value.dtype :=
      PrivNDArray.value_dtype_eq_of_domain_eq hdom (ctx.valid.metadata .here)
        (ctx.valid'.metadata .here)
    show ResultControlRel _ _ _
    simp only [clipUInt64NDArrayImpl]
    rw [← h_K]
    cases hv : (env.lookup .here).value with
    | uint64 raw =>
      cases hv' : (env'.lookup .here).value with
      | uint64 raw' =>
          by_cases hK : (env.lookup (.there .here) : Nat) ≤ 2 ^ 64
          · simp only [if_pos hK]
            exact ⟨hps, hal, rfl, hbd, hmr.1, trivial⟩
          · simp only [if_neg hK]
            rfl
      | int64 _ => rw [hv, hv'] at h_dt; simp [RawNDArrayValue.dtype] at h_dt
      | float64 _ => rw [hv, hv'] at h_dt; simp [RawNDArrayValue.dtype] at h_dt
    | int64 _ =>
      cases hv' : (env'.lookup .here).value with
      | uint64 _ => rw [hv, hv'] at h_dt; simp [RawNDArrayValue.dtype] at h_dt
      | int64 _ => rfl
      | float64 _ => rw [hv, hv'] at h_dt; simp [RawNDArrayValue.dtype] at h_dt
    | float64 _ =>
      cases hv' : (env'.lookup .here).value with
      | uint64 _ => rw [hv, hv'] at h_dt; simp [RawNDArrayValue.dtype] at h_dt
      | int64 _ => rw [hv, hv'] at h_dt; simp [RawNDArrayValue.dtype] at h_dt
      | float64 _ => rfl
    )
  metadata_sound := by
    intro env w c c' envVal happly
    simp only [clipUInt64NDArrayImpl] at happly
    cases hv : (env.lookup .here).value with
    | uint64 raw =>
      simp only [hv] at happly
      have hK : (env.lookup (.there .here) : Nat) ≤ 2 ^ 64 := by
        by_contra hK
        have hKbad : ¬ (env.lookup (.there .here) : Nat) ≤
            18446744073709551616 := by
          simpa only [show (2 ^ 64 : Nat) = 18446744073709551616 by norm_num]
            using hK
        simp [hKbad] at happly
      simp only [if_pos hK] at happly
      injection happly with hres _
      injection hres with hw
      cases hw
      refine ⟨⟨?valid, ?shape, ?one, ?dtype⟩, ?dom, ?size, ?prov⟩
      case valid =>
        have h_arr_val := (envVal.metadata .here).shape.1
        rw [hv] at h_arr_val
        change raw.Valid at h_arr_val
        exact RawNDArray.clipUInt64_valid h_arr_val
      case shape =>
        have h_arr_sh := (envVal.metadata .here).shape.2.1
        rw [hv] at h_arr_sh
        change shapeValid (env.lookup .here).pshape raw.shape at h_arr_sh
        show shapeValid (env.lookup .here).pshape
          (RawNDArrayValue.uint64
            (RawNDArray.clipUInt64 raw (env.lookup (.there .here)))).shape
        rw [RawNDArrayValue.shape_uint64, RawNDArray.clipUInt64_shape]
        exact h_arr_sh
      case one =>
        exact (envVal.metadata .here).shape.2.2.1
      case dtype =>
        rfl
      case dom =>
        intro rec hrec
        show NDArrayDomain.checkRawRecord
          (.uint64 (some (env.lookup (.there .here) - 1))) rec
        rw [RawNDArrayValue.recordsAlongBottom_uint64] at hrec
        obtain ⟨r, _hr_in, hr_eq⟩ := List.mem_map.mp hrec
        cases hr_eq
        simp only [NDArrayDomain.checkRawRecord]
        intro B hB; cases hB
        intro c hc
        have hc_in_clip : c ∈ (RawNDArray.clipUInt64 raw (env.lookup (.there .here))).data :=
          RawNDArray.recordsAlongBottom_cells_mem _
            (RawNDArray.clipUInt64 raw _) r _hr_in c hc
        exact RawNDArray.clipUInt64_cell_bound raw _ hc_in_clip
      case size =>
        have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
        have h_arr_sh := (envVal.metadata .here).shape.2.1
        unfold PrivNDArray.SizeValid at hsz ⊢
        rw [hv] at h_arr_sh hsz
        change shapeValid (env.lookup .here).pshape raw.shape at h_arr_sh
        show recordsCappedBy (env.lookup .here).maxRecords _
        apply recordsCappedBy_of_length_eq hsz
        change ((RawNDArrayValue.uint64 (RawNDArray.clipUInt64 raw _)).recordsAlongBottom
                  (env.lookup .here).pshape).length = _
        simp only [RawNDArrayValue.recordsAlongBottom_uint64, List.length_map]
        have hsh_out : shapeValid (env.lookup .here).pshape
            (RawNDArray.clipUInt64 raw (env.lookup (.there .here))).shape := by
          rw [RawNDArray.clipUInt64_shape]; exact h_arr_sh
        rw [RawNDArray.recordsAlongBottom_length _ _ hsh_out,
            RawNDArray.recordsAlongBottom_length _ _ h_arr_sh,
            RawNDArray.clipUInt64_shape]
      case prov =>
        simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
    | int64 _ => rw [hv] at happly; exact absurd happly (by simp)
    | float64 _ => rw [hv] at happly; exact absurd happly (by simp)
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
    have h_K : (env.lookup (.there .here) : ℕ) =
        env'.lookup (.there .here) := hinv.control.lookup (.there .here)
    simp only [clipUInt64NDArrayImpl] at happly₁ happly₂
    cases hv : (env.lookup .here).value with
    | uint64 raw =>
      simp only [hv] at happly₁
      have hK : (env.lookup (.there .here) : Nat) ≤ 2 ^ 64 := by
        by_contra hK
        have hKbad : ¬ (env.lookup (.there .here) : Nat) ≤
            18446744073709551616 := by
          simpa only [show (2 ^ 64 : Nat) = 18446744073709551616 by norm_num]
            using hK
        simp [hKbad] at happly₁
      simp only [if_pos hK] at happly₁
      injection happly₁ with hres₁ _
      injection hres₁ with hw₁
      cases hw₁
      cases hv' : (env'.lookup .here).value with
      | uint64 raw' =>
        simp only [hv'] at happly₂
        have hK' : (env'.lookup (.there .here) : Nat) ≤ 2 ^ 64 := by
          rw [← h_K]
          exact hK
        simp only [if_pos hK'] at happly₂
        injection happly₂ with hres₂ _
        injection hres₂ with hw₂
        cases hw₂
        obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
        have hrecords :
            (env.lookup .here).records =
              (env.lookup .here).value.recordsAlongBottom
                (env.lookup .here).pshape :=
          PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_uint64
            (env.lookup .here) (by rw [hv]; rfl)
        have hrecords' :
            (env'.lookup .here).records =
              (env'.lookup .here).value.recordsAlongBottom
                (env'.lookup .here).pshape :=
          PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_uint64
            (env'.lookup .here) (by rw [hv']; rfl)
        have hdist_value : Metric.lcs.dist
            (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
              (env.lookup .here).value)
            (RawNDArrayValue.recordsAlongBottom (env'.lookup .here).pshape
              (env'.lookup .here).value)
            ≤ (env.lookup .here).bound := by
          rw [← hrecords, ← hrecords']
          exact hdist
        rw [hv, hv'] at hdist_value
        show Metric.lcs.dist
            _ _ ≤ (env.lookup .here).bound
        simp only [PrivNDArray.records, PrivNDArrayStorage.records]
        rw [← h_K]
        rw [RawNDArrayValue.recordsAlongBottom_clipUInt64,
            RawNDArrayValue.recordsAlongBottom_clipUInt64]
        exact (lcsDist_map_le _ _ _).trans hdist_value
      | int64 _ => rw [hv'] at happly₂; exact absurd happly₂ (by simp)
      | float64 _ => rw [hv'] at happly₂; exact absurd happly₂ (by simp)
    | int64 _ => rw [hv] at happly₁; exact absurd happly₁ (by simp)
    | float64 _ => rw [hv] at happly₁; exact absurd happly₁ (by simp)
  align_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ _hctrl_out hmono
    simp only [clipUInt64NDArrayImpl] at happly₁ happly₂
    cases hv : (env.lookup .here).value with
    | uint64 raw =>
      simp only [hv] at happly₁
      have hK : (env.lookup (.there .here) : Nat) ≤ 2 ^ 64 := by
        by_contra hK
        have hKbad : ¬ (env.lookup (.there .here) : Nat) ≤
            18446744073709551616 := by
          simpa only [show (2 ^ 64 : Nat) = 18446744073709551616 by norm_num]
            using hK
        simp [hKbad] at happly₁
      simp only [if_pos hK] at happly₁
      injection happly₁ with hres₁ _
      injection hres₁ with hw₁
      cases hw₁
      cases hv' : (env'.lookup .here).value with
      | uint64 raw' =>
        simp only [hv'] at happly₂
        have hK' : (env'.lookup (.there .here) : Nat) ≤ 2 ^ 64 := by
          rw [← hinv.control.lookup (.there .here)]
          exact hK
        simp only [if_pos hK'] at happly₂
        injection happly₂ with hres₂ _
        injection hres₂ with hw₂
        cases hw₂
        let translator : RawNDArrayValue → RawNDArrayValue := fun rec =>
          match rec with
          | .uint64 r => RawNDArrayValue.uint64 (RawNDArray.clipUInt64 r
              (env.lookup (.there .here)))
          | _ => rec
        refine alignPreserved hinv.sourceAlign .here
          RecordCap.privNDArray RecordCap.privNDArray translator
          ?_h_align ?_h_align' ?_h_records ?_h_records'
          ?_h_bound rfl ?_h_nonexp
          (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
            simp [RecordMetricSpec.UserMapCoherentOn])
          (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
            simp [RecordMetricSpec.UserMetadataCoherent])
          hmono ?_h_finite
        case _h_align => rfl
        case _h_align' => rfl
        case _h_records =>
          have hrecords :
              (env.lookup .here).records =
                (env.lookup .here).value.recordsAlongBottom
                  (env.lookup .here).pshape :=
            PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_uint64
              (env.lookup .here) (by rw [hv]; rfl)
          change PrivNDArray.records
              { storage := .plain (RawNDArrayValue.uint64 (RawNDArray.clipUInt64 raw _))
                pshape := (env.lookup .here).pshape
                align := (env.lookup .here).align
                bound := (env.lookup .here).bound
                domain := .uint64 (some ((env.lookup (.there .here)) - 1))
                maxRecords := (env.lookup .here).maxRecords } =
            (env.lookup .here).records.map translator
          rw [hrecords, hv]
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          exact RawNDArrayValue.recordsAlongBottom_clipUInt64
            (env.lookup .here).pshape raw _
        case _h_records' =>
          -- The public clip bound agrees across the paired environments.
          have h_K : (env.lookup (.there .here) : ℕ) =
              env'.lookup (.there .here) := hinv.control.lookup (.there .here)
          have hrecords' :
              (env'.lookup .here).records =
                (env'.lookup .here).value.recordsAlongBottom
                  (env'.lookup .here).pshape :=
            PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_uint64
              (env'.lookup .here) (by rw [hv']; rfl)
          change PrivNDArray.records
              { storage := .plain (RawNDArrayValue.uint64 (RawNDArray.clipUInt64 raw' _))
                pshape := (env'.lookup .here).pshape
                align := (env'.lookup .here).align
                bound := (env'.lookup .here).bound
                domain := .uint64 (some ((env'.lookup (.there .here)) - 1))
                maxRecords := (env'.lookup .here).maxRecords } =
            (env'.lookup .here).records.map translator
          rw [hrecords', hv', ← h_K]
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          exact RawNDArrayValue.recordsAlongBottom_clipUInt64
            (env'.lookup .here).pshape raw' _
        case _h_bound =>
          show (env.lookup .here).bound ≤ _
          exact Nat.le_refl _
        case _h_nonexp =>
          intro xs ys
          exact lcsDist_map_le _ _ _
        case _h_finite =>
          trivial
      | int64 _ => rw [hv'] at happly₂; exact absurd happly₂ (by simp)
      | float64 _ => rw [hv'] at happly₂; exact absurd happly₂ (by simp)
    | int64 _ => rw [hv] at happly₁; exact absurd happly₁ (by simp)
    | float64 _ => rw [hv] at happly₁; exact absurd happly₁ (by simp)

def clipUInt64WithIntBoundsNDArrayRuleSound :
    RuleSoundness clipUInt64WithIntBoundsNDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    simp only [clipUInt64WithIntBoundsNDArrayImpl]
    split <;> try rfl
    split <;> try rfl
    split <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env c
    simp only [clipUInt64WithIntBoundsNDArrayImpl]
    split <;> try rfl
    split <;> try rfl
    split <;> rfl) (by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨hps, hal, hdom, hbd, hmr⟩ := hctrl.lookup .here
    have h_lo : (env.lookup (.there .here) : ℤ) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have h_hi : (env.lookup (.there (.there .here)) : ℤ) =
        env'.lookup (.there (.there .here)) :=
      hctrl.lookup (.there (.there .here))
    show ResultControlRel _ _ _
    simp only [clipUInt64WithIntBoundsNDArrayImpl]
    rw [← h_lo, ← h_hi]
    split
    · by_cases hK : (env.lookup (.there (.there .here)) : Int).toNat + 1 ≤ 2 ^ 64
      · simp only [if_pos hK]
        cases hdom0 : (env.lookup .here).domain with
        | uint64 linf =>
            have hdom0' : (env'.lookup .here).domain = .uint64 linf := by
              rw [← hdom]; exact hdom0
            simp only [hdom0']
            exact ⟨hps, hal, rfl, hbd, hmr.1, trivial⟩
        | int64 linf l1 l2 =>
            have hdom0' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
              rw [← hdom]; exact hdom0
            simp [hdom0', ResultControlRel]
        | float64 finite linf l1 l2 =>
            have hdom0' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
              rw [← hdom]; exact hdom0
            simp [hdom0', ResultControlRel]
      · simp only [if_neg hK]
        rfl
    · rfl
    )
  metadata_sound := by
    intro env w c c' envVal happly
    simp only [clipUInt64WithIntBoundsNDArrayImpl] at happly
    split at happly
    · rename_i hguard
      have hK : (env.lookup (.there (.there .here)) : Int).toNat + 1 ≤ 2 ^ 64 := by
        by_contra hK
        have hKbad : ¬ (env.lookup (.there (.there .here)) : Int) ≤
            18446744073709551615 := by
          have hKnum : ¬ (env.lookup (.there (.there .here)) : Int).toNat + 1 ≤
              18446744073709551616 := by
            simpa only [show (2 ^ 64 : Nat) = 18446744073709551616 by norm_num]
              using hK
          intro hhi
          apply hKnum
          have hhiInt : ((env.lookup (.there (.there .here)) : Int).toNat : Int) ≤
              18446744073709551615 := by
            rw [Int.toNat_of_nonneg hguard.2]
            exact hhi
          have hhiNat : (env.lookup (.there (.there .here)) : Int).toNat ≤
              18446744073709551615 := by
            exact_mod_cast hhiInt
          omega
        simp [hKbad] at happly
      simp only [if_pos hK] at happly
      have ⟨hvalid, hsh, hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | uint64 linf =>
          simp only [hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          let K : Nat := (env.lookup (.there (.there .here))).toNat + 1
          have hdt : (env.lookup .here).value.dtype = .uint64 := by
            rw [hdtc, hdom]; rfl
          refine ⟨⟨?valid, ?shape, hone, ?dtype⟩, ?dom, ?size, ?prov⟩
          case valid =>
            exact RawNDArrayValue.clipUInt64_valid hdt hvalid
          case shape =>
            rw [RawNDArrayValue.clipUInt64_shape_of_dtype K _ hdt]
            exact hsh
          case dtype =>
            rw [RawNDArrayValue.clipUInt64_dtype]
            rfl
          case dom =>
            intro rec hrec
            show NDArrayDomain.checkRawRecord (.uint64 (some (K - 1))) rec
            let raw : RawNDArray UInt64 := (env.lookup .here).value.toUInt64
            have hv : (env.lookup .here).value = .uint64 raw :=
              RawNDArrayValue.eq_uint64_toUInt64_of_dtype_uint64 hdt
            rw [hv] at hrec
            simp only [RawNDArrayValue.clipUInt64] at hrec
            obtain ⟨r, hr_in, hr_eq⟩ := List.mem_map.mp hrec
            cases hr_eq
            simp only [NDArrayDomain.checkRawRecord]
            intro B hB; cases hB
            intro c hc
            have hc_in_clip : c ∈ (RawNDArray.clipUInt64 raw K).data :=
              RawNDArray.recordsAlongBottom_cells_mem _
                (RawNDArray.clipUInt64 raw K) r hr_in c hc
            exact RawNDArray.clipUInt64_cell_bound raw K hc_in_clip
          case size =>
            have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
            have hv : (env.lookup .here).value = .uint64 (env.lookup .here).value.toUInt64 :=
              RawNDArrayValue.eq_uint64_toUInt64_of_dtype_uint64 hdt
            unfold PrivNDArray.SizeValid at hsz ⊢
            exact recordsCappedBy_of_length_eq hsz (by
              rw [hv]
              simp only [PrivNDArray.value, PrivNDArrayStorage.value]
              simp only [RawNDArrayValue.clipUInt64,
                RawNDArrayValue.recordsAlongBottom_uint64, List.length_map]
              have hsh_out : shapeValid (env.lookup .here).pshape
                  (RawNDArray.clipUInt64 (env.lookup .here).value.toUInt64 K).shape := by
                rw [RawNDArray.clipUInt64_shape]
                rw [hv] at hsh
                exact hsh
              rw [RawNDArray.recordsAlongBottom_length _ _ hsh_out]
              rw [RawNDArray.recordsAlongBottom_length _ _ (by
                rw [hv] at hsh
                exact hsh)]
              rw [RawNDArray.clipUInt64_shape])
          case prov =>
            simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
      | int64 _ _ _ => simp [hdom] at happly
      | float64 _ _ _ _ => simp [hdom] at happly
    · exact absurd happly (by simp)
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    obtain ⟨hps, _, hd, _, _⟩ := hctrl.lookup .here
    have h_lo : (env.lookup (.there .here) : ℤ) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have h_hi : (env.lookup (.there (.there .here)) : ℤ) =
        env'.lookup (.there (.there .here)) :=
      hctrl.lookup (.there (.there .here))
    dsimp only [clipUInt64WithIntBoundsNDArrayImpl, RuleImpl] at happly₁ happly₂
    split at happly₁
    · rename_i hguard
      have hguard' : env'.lookup (.there .here) = 0 ∧
          0 ≤ env'.lookup (.there (.there .here)) := by
        rw [← h_lo, ← h_hi]; exact hguard
      have hK : (env.lookup (.there (.there .here)) : Int).toNat + 1 ≤ 2 ^ 64 := by
        by_contra hK
        have hKbad : ¬ (env.lookup (.there (.there .here)) : Int) ≤
            18446744073709551615 := by
          have hKnum : ¬ (env.lookup (.there (.there .here)) : Int).toNat + 1 ≤
              18446744073709551616 := by
            simpa only [show (2 ^ 64 : Nat) = 18446744073709551616 by norm_num]
              using hK
          intro hhi
          apply hKnum
          have hhiInt : ((env.lookup (.there (.there .here)) : Int).toNat : Int) ≤
              18446744073709551615 := by
            rw [Int.toNat_of_nonneg hguard.2]
            exact hhi
          have hhiNat : (env.lookup (.there (.there .here)) : Int).toNat ≤
              18446744073709551615 := by
            exact_mod_cast hhiInt
          omega
        simp [hKbad] at happly₁
      have hK' : (env'.lookup (.there (.there .here)) : Int).toNat + 1 ≤ 2 ^ 64 := by
        rw [← h_hi]
        exact hK
      simp only [if_pos hK] at happly₁
      rw [if_pos hguard'] at happly₂
      simp only [if_pos hK'] at happly₂
      cases hdom : (env.lookup .here).domain with
      | uint64 linf =>
          have hdom' : (env'.lookup .here).domain = .uint64 linf := by
            rw [← hd]; exact hdom
          simp only [hdom, hdom', Prod.mk.injEq] at happly₁ happly₂
          obtain ⟨hw₁, _⟩ := happly₁
          obtain ⟨hw₂, _⟩ := happly₂
          cases hw₁; cases hw₂
          obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
          let K : Nat := (env.lookup (.there (.there .here))).toNat + 1
          let raw : RawNDArray UInt64 := (env.lookup .here).value.toUInt64
          let raw' : RawNDArray UInt64 := (env'.lookup .here).value.toUInt64
          have hv : (env.lookup .here).value = .uint64 raw :=
            RawNDArrayValue.eq_uint64_toUInt64_of_dtype_uint64 (by
              rw [hdtc, hdom]; rfl)
          have hv' : (env'.lookup .here).value = .uint64 raw' :=
            RawNDArrayValue.eq_uint64_toUInt64_of_dtype_uint64 (by
              rw [hdtc', hdom']; rfl)
          have hrecords :
              (env.lookup .here).records =
                (env.lookup .here).value.recordsAlongBottom
                  (env.lookup .here).pshape :=
            PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_uint64
              (env.lookup .here) (by rw [hv]; rfl)
          have hrecords' :
              (env'.lookup .here).records =
                (env'.lookup .here).value.recordsAlongBottom
                  (env'.lookup .here).pshape :=
            PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_uint64
              (env'.lookup .here) (by rw [hv']; rfl)
          have hdist_value : Metric.lcs.dist
              (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (env.lookup .here).value)
              (RawNDArrayValue.recordsAlongBottom (env'.lookup .here).pshape
                (env'.lookup .here).value)
              ≤ (env.lookup .here).bound := by
            rw [← hrecords, ← hrecords']
            exact hdist
          rw [hv, hv'] at hdist_value
          show Metric.lcs.dist _ _ ≤ (env.lookup .here).bound
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          simp only [RawNDArrayValue.clipUInt64]
          rw [← h_hi]
          rw [RawNDArrayValue.recordsAlongBottom_clipUInt64,
              RawNDArrayValue.recordsAlongBottom_clipUInt64]
          exact (lcsDist_map_le _ _ _).trans hdist_value
      | int64 _ _ _ => simp [hdom] at happly₁
      | float64 _ _ _ _ => simp [hdom] at happly₁
    · exact absurd happly₁ (by simp)
  align_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ _hctrl_out hmono
    have hctrl := hinv.control
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hctrlH := hctrl.lookup .here
    dsimp only [clipUInt64WithIntBoundsNDArrayImpl, RuleImpl] at happly₁ happly₂
    split at happly₁
    · rename_i hguard
      have h_lo : (env.lookup (.there .here) : ℤ) =
          env'.lookup (.there .here) := hctrl.lookup (.there .here)
      have h_hi : (env.lookup (.there (.there .here)) : ℤ) =
          env'.lookup (.there (.there .here)) :=
        hctrl.lookup (.there (.there .here))
      have hguard' : env'.lookup (.there .here) = 0 ∧
          0 ≤ env'.lookup (.there (.there .here)) := by
        rw [← h_lo, ← h_hi]; exact hguard
      have hK : (env.lookup (.there (.there .here)) : Int).toNat + 1 ≤ 2 ^ 64 := by
        by_contra hK
        have hKbad : ¬ (env.lookup (.there (.there .here)) : Int) ≤
            18446744073709551615 := by
          have hKnum : ¬ (env.lookup (.there (.there .here)) : Int).toNat + 1 ≤
              18446744073709551616 := by
            simpa only [show (2 ^ 64 : Nat) = 18446744073709551616 by norm_num]
              using hK
          intro hhi
          apply hKnum
          have hhiInt : ((env.lookup (.there (.there .here)) : Int).toNat : Int) ≤
              18446744073709551615 := by
            rw [Int.toNat_of_nonneg hguard.2]
            exact hhi
          have hhiNat : (env.lookup (.there (.there .here)) : Int).toNat ≤
              18446744073709551615 := by
            exact_mod_cast hhiInt
          omega
        simp [hKbad] at happly₁
      have hK' : (env'.lookup (.there (.there .here)) : Int).toNat + 1 ≤ 2 ^ 64 := by
        rw [← h_hi]
        exact hK
      simp only [if_pos hK] at happly₁
      rw [if_pos hguard'] at happly₂
      simp only [if_pos hK'] at happly₂
      cases hdom : (env.lookup .here).domain with
      | uint64 linf =>
          have hdom' : (env'.lookup .here).domain = .uint64 linf := by
            rw [← hctrlH.2.2.1]; exact hdom
          simp only [hdom, hdom', Prod.mk.injEq] at happly₁ happly₂
          obtain ⟨hw₁, hc₁⟩ := happly₁
          obtain ⟨hw₂, hc₂⟩ := happly₂
          cases hw₁; cases hc₁; cases hw₂; cases hc₂
          let raw : RawNDArray UInt64 := (env.lookup .here).value.toUInt64
          let raw' : RawNDArray UInt64 := (env'.lookup .here).value.toUInt64
          have hv : (env.lookup .here).value = .uint64 raw :=
            RawNDArrayValue.eq_uint64_toUInt64_of_dtype_uint64 (by
              rw [hdtc, hdom]; rfl)
          have hv' : (env'.lookup .here).value = .uint64 raw' :=
            RawNDArrayValue.eq_uint64_toUInt64_of_dtype_uint64 (by
              rw [hdtc', hdom']; rfl)
          let translator : RawNDArrayValue → RawNDArrayValue := fun rec =>
            match rec with
            | .uint64 r => RawNDArrayValue.uint64 (RawNDArray.clipUInt64 r
                ((env.lookup (.there (.there .here))).toNat + 1))
            | _ => rec
          refine alignPreserved hinv.sourceAlign .here
            RecordCap.privNDArray RecordCap.privNDArray translator
            ?_h_align ?_h_align' ?_h_records ?_h_records'
            ?_h_bound rfl ?_h_nonexp
            (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
              simp [RecordMetricSpec.UserMapCoherentOn])
            (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
              simp [RecordMetricSpec.UserMetadataCoherent])
            hmono ?_h_finite
          case _h_align => rfl
          case _h_align' => rfl
          case _h_records =>
            have hrecords :
                (env.lookup .here).records =
                  (env.lookup .here).value.recordsAlongBottom
                    (env.lookup .here).pshape :=
            PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_uint64
              (env.lookup .here) (by rw [hv]; rfl)
            change PrivNDArray.records
                { storage := .plain
                    (RawNDArrayValue.clipUInt64
                      ((env.lookup (.there (.there .here))).toNat + 1)
                      (env.lookup .here).value)
                  pshape := (env.lookup .here).pshape
                  align := (env.lookup .here).align
                  bound := (env.lookup .here).bound
                  domain := .uint64
                    (some (((env.lookup (.there (.there .here))).toNat + 1) - 1))
                  maxRecords := (env.lookup .here).maxRecords } =
              (env.lookup .here).records.map translator
            rw [hrecords, hv]
            simp only [PrivNDArray.records, PrivNDArrayStorage.records]
            exact RawNDArrayValue.recordsAlongBottom_clipUInt64
              (env.lookup .here).pshape raw _
          case _h_records' =>
            have hrecords' :
                (env'.lookup .here).records =
                  (env'.lookup .here).value.recordsAlongBottom
                    (env'.lookup .here).pshape :=
            PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_uint64
              (env'.lookup .here) (by rw [hv']; rfl)
            change PrivNDArray.records
                { storage := .plain
                    (RawNDArrayValue.clipUInt64
                      ((env'.lookup (.there (.there .here))).toNat + 1)
                      (env'.lookup .here).value)
                  pshape := (env'.lookup .here).pshape
                  align := (env'.lookup .here).align
                  bound := (env'.lookup .here).bound
                  domain := .uint64
                    (some (((env'.lookup (.there (.there .here))).toNat + 1) - 1))
                  maxRecords := (env'.lookup .here).maxRecords } =
              (env'.lookup .here).records.map translator
            rw [hrecords', hv', ← h_hi]
            simp only [PrivNDArray.records, PrivNDArrayStorage.records]
            exact RawNDArrayValue.recordsAlongBottom_clipUInt64
              (env'.lookup .here).pshape raw' _
          case _h_bound =>
            show (env.lookup .here).bound ≤ _
            exact Nat.le_refl _
          case _h_nonexp =>
            intro xs ys
            exact lcsDist_map_le _ _ _
          case _h_finite =>
            trivial
      | int64 _ _ _ => simp [hdom] at happly₁
      | float64 _ _ _ _ => simp [hdom] at happly₁
    · exact absurd happly₁ (by simp)

/-! ### Gather-rows raw kernel + helpers

Row-gather raw operation `result[i, :] = table[labels[i], :]` for
a rank-2 `float64` table indexed by a rank-1 `uint64` label
NDArray, plus the structural lemmas (`gatherRows_valid`,
`gatherRows_shape`, `gatherRows_splitAxis0`,
`rank1_splitAxis0_eq_map`, `rank1_cell_in_some_record`,
`liftGatherRow` translator) consumed by `gatherPublicFloat64NDArrayRule`
(the public-table gather rule). The composed
`zeroBoundAggNDArrayToPublicFloat64NDArrayRule` + `gatherPublicFloat64NDArrayRule` path keeps
zero-bound table exposure explicit before private-label gathering. -/

/-- For a rank-1 `RawNDArray` (shape `[n]`, with `n = data.length` via
    `Valid`), `splitAxis0` equals `data.map (fun c => ⟨[], [c]⟩)` —
    each cell becomes its own singleton record. Used by
    `gatherNDArrayRule.align_sound` to bridge `labels.records` to
    `data.map`. -/
theorem RawNDArray.rank1_splitAxis0_eq_map {α : Type} (x : RawNDArray α)
    (n : ℕ) (hshape : x.shape = [n]) (h_val : x.Valid) :
    x.splitAxis0 = x.data.map (fun c => (⟨[], [c]⟩ : RawNDArray α)) := by
  have h_len : x.data.length = n := by
    change x.data.length = x.shape.natProd at h_val
    rw [hshape] at h_val
    simpa [List.natProd] using h_val
  unfold RawNDArray.splitAxis0
  rw [hshape]
  -- splitAxis0 with shape [n] = ofFn n (fun i => ⟨[], take 1 (drop i data)⟩)
  apply List.ext_getElem
  · simp [List.length_ofFn, List.length_map, h_len]
  · intro i hi₁ hi₂
    rw [List.length_ofFn] at hi₁
    rw [List.getElem_ofFn, List.getElem_map]
    -- Goal: ⟨[], take [].natProd (drop (i * [].natProd) data)⟩ =
    --       ⟨[], [data[i]]⟩
    simp only [List.natProd, Nat.mul_one]
    congr 1
    -- (data.drop i).take 1 = [data[i]]
    have hi_lt : i < x.data.length := by rw [h_len]; exact hi₁
    have hdrop : x.data.drop i = x.data[i] :: x.data.drop (i + 1) :=
      List.drop_eq_getElem_cons hi_lt
    rw [hdrop, List.take_succ_cons, List.take_zero]

/-- For a rank-1 `RawNDArray` (shape `[n]`, n = data.length), every
    cell in the data lies in some record produced by `splitAxis0`
    (specifically: the i-th record `⟨[], [data[i]]⟩` contains
    `data[i]`). This is the converse direction of
    `recordsAlongBottom_cells_mem` for rank-1 inputs, used by
    `gatherNDArrayRule.metadata_sound.valid` to lift `linf`-bound facts
    from per-record checks to per-cell facts. -/
theorem RawNDArray.rank1_cell_in_some_record {α : Type} (x : RawNDArray α)
    (n : ℕ) (hshape : x.shape = [n]) (h_val : x.Valid)
    (idx : α) (hidx : idx ∈ x.data) :
    ∃ rec ∈ x.splitAxis0, idx ∈ rec.data := by
  have h_len : x.data.length = n := by
    change x.data.length = x.shape.natProd at h_val
    rw [hshape] at h_val
    simpa [List.natProd] using h_val
  obtain ⟨i, hi_lt, hi_eq⟩ := List.getElem_of_mem hidx
  refine ⟨⟨[], [idx]⟩, ?_, by simp⟩
  unfold RawNDArray.splitAxis0
  rw [hshape]
  apply List.mem_ofFn.mpr
  refine ⟨⟨i, by omega⟩, ?_⟩
  -- Goal: ⟨[], take [].natProd (drop (i * [].natProd) x.data)⟩ = ⟨[], [idx]⟩
  congr 1
  simp only [List.natProd, Nat.mul_one]
  -- (x.data.drop i).take 1 = [idx]
  rw [← hi_eq]
  have hdrop : x.data.drop i = x.data[i] :: x.data.drop (i + 1) :=
    List.drop_eq_getElem_cons hi_lt
  rw [hdrop, List.take_succ_cons, List.take_zero]

/-- Value-level lift of `gatherRow`: takes a single-cell `.uint64`
    record (rank-0 `⟨[], [idx]⟩` from `splitAxis0` on a rank-1 input)
    and produces the gathered row `.float64 ⟨[D], gatherRow table D idx⟩`.
    Junk arm for non-`.uint64` inputs (the rule's `metadata_sound`
    + dispatch tree never lets them in). Used by
    `gatherNDArrayRule.align_sound`'s `alignPreserved` translator. -/
@[reducible] def liftGatherRow (raw_table : RawNDArray Float) (D : ℕ) :
    RawNDArrayValue → RawNDArrayValue
  | .uint64 raw =>
      .float64 ⟨[D], RawNDArray.gatherRow raw_table D (raw.data.head?.getD 0)⟩
  | v => v

/-- splitAxis0 of the gathered rank-2 buffer: each row corresponds to
    one label cell, packaged as a `[D]`-shaped 1-D `RawNDArray`. The
    proof rewrites the `flatMap` to `(map _).flatten`, applies
    `splitAxis0_rank2`, then `ext_getElem` ∘ `flatten_block_extract`
    using the `gatherRow_length` block-size witness. -/
theorem RawNDArray.gatherRows_splitAxis0 (table : RawNDArray Float)
    (D K : ℕ) (labels : RawNDArray UInt64)
    (h_tbl : table.data.length = K * D)
    (h_lbl : ∀ idx ∈ labels.data, idx.toNat < K) :
    (RawNDArray.gatherRows table D labels).splitAxis0 =
      labels.data.map (fun idx =>
        (⟨[D], RawNDArray.gatherRow table D idx⟩ : RawNDArray Float)) := by
  have hper_block :
      ∀ b ∈ labels.data.map (RawNDArray.gatherRow table D), b.length = D := by
    intro b hb
    rw [List.mem_map] at hb
    obtain ⟨idx, hidx, rfl⟩ := hb
    have hlt : idx.toNat < K := h_lbl idx hidx
    have hbound : (idx.toNat + 1) * D ≤ table.data.length := by
      rw [h_tbl]; exact Nat.mul_le_mul_right D hlt
    exact RawNDArray.gatherRow_length table D idx hbound
  show (⟨[labels.data.length, D],
         labels.data.flatMap (RawNDArray.gatherRow table D)⟩
         : RawNDArray Float).splitAxis0 = _
  rw [show labels.data.flatMap (RawNDArray.gatherRow table D)
        = (labels.data.map (RawNDArray.gatherRow table D)).flatten from rfl]
  rw [RawNDArray.splitAxis0_rank2]
  apply List.ext_getElem
  · simp [List.length_ofFn, List.length_map]
  · intro i hi₁ hi₂
    rw [List.length_ofFn] at hi₁
    rw [List.length_map] at hi₂
    have hi_blocks :
        i < (labels.data.map (RawNDArray.gatherRow table D)).length := by
      rw [List.length_map]; exact hi₂
    have hext := flatten_block_extract
                    (labels.data.map (RawNDArray.gatherRow table D))
                    D hper_block i hi_blocks
    rw [List.getElem_ofFn, List.getElem_map]
    show (⟨[D],
        (((labels.data.map (RawNDArray.gatherRow table D)).flatten).drop (i * D)).take D⟩
          : RawNDArray Float) = _
    rw [hext]
    rw [List.get_eq_getElem, List.getElem_map]

/-- Validity: when every label index `< K` and the table buffer has
    size `K * D` (rank-2 validity), the gather output has data
    length `labels.length * D`, matching its declared shape. -/
theorem RawNDArray.gatherRows_valid (table : RawNDArray Float) (D K : ℕ)
    (labels : RawNDArray UInt64)
    (h_tbl : table.data.length = K * D)
    (h_lbl : ∀ idx ∈ labels.data, idx.toNat < K) :
    (RawNDArray.gatherRows table D labels).Valid := by
  show (labels.data.flatMap (RawNDArray.gatherRow table D)).length =
    [labels.data.length, D].natProd
  rw [List.length_flatMap, List.natProd]
  -- Reduce RHS: labels.length * (D * [].natProd) = labels.length * D
  simp only [List.natProd, Nat.mul_one]
  -- Goal: (labels.data.map (length ∘ gatherRow)).sum = labels.length * D
  -- Each row has length D, so sum = N * D.
  have heach : ∀ idx ∈ labels.data,
      (RawNDArray.gatherRow table D idx).length = D := by
    intro idx hidx
    have hlt : idx.toNat < K := h_lbl idx hidx
    have hbound : (idx.toNat + 1) * D ≤ table.data.length := by
      rw [h_tbl]
      exact Nat.mul_le_mul_right D hlt
    exact RawNDArray.gatherRow_length table D idx hbound
  -- (xs.map f).sum = xs.length * D when all images = D
  clear h_lbl
  generalize hxs : labels.data = xs at heach
  clear hxs
  induction xs with
  | nil => simp
  | cons x rest ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons]
      have hx : (RawNDArray.gatherRow table D x).length = D :=
        heach x (by simp)
      rw [hx, ih (fun idx hidx => heach idx (by simp [hidx]))]
      ring

/-! ### Public-table gather rule.

    `gatherPublicFloat64NDArrayRule` consumes a public raw float64 table
    (`.pub (RawNDArray Float)`) and a `.privNDArray` of uint64 labels,
    producing a record-axis `.privNDArray` gathered from the table.
    The table is `pub`, so its `ControlRel` is direct value equality
    across runs. Bound and alignment reasoning therefore only needs to
    track the private label vector.

    The explicit `K` input is dropped. `K` is recovered from the
    table shape `[K_rt, D]`; the label range check is
    `Bmax + 1 ≤ K_rt`. Composition with
    `zeroBoundAggNDArrayToPublicFloat64NDArrayRule` gives `PrivAggNDArray.__getitem__`
    its Python path. -/

structure PublicGatherNDArrayOk
    (env : Env [.pub (RawNDArray Float), .privNDArray])
    (c c' : ℕ) (w : PrivNDArray) where
  K_rt : ℕ
  D : ℕ
  Bmax : ℕ
  h_tbl_valid : (env.lookup .here : RawNDArray Float).Valid
  hshape_tbl : (env.lookup .here : RawNDArray Float).shape = [K_rt, D]
  hps_lbl : (env.lookup (.there .here)).pshape = [.record]
  hdom_lbl : (env.lookup (.there .here)).domain = .uint64 (some Bmax)
  hBmax : Bmax + 1 ≤ K_rt
  hw_value : w.value =
    (env.lookup (.there .here)).value.gatherRowsFloat (env.lookup .here) D
  hw_storage : w.storage =
    .plain ((env.lookup (.there .here)).value.gatherRowsFloat (env.lookup .here) D)
  hw_pshape : w.pshape = [.record, .fixed D]
  hw_align : w.align = (env.lookup (.there .here)).align
  hw_bound : w.bound = (env.lookup (.there .here)).bound
  hw_domain : w.domain = .float64 false none none none
  hw_maxRecords : w.maxRecords = (env.lookup (.there .here)).maxRecords
  hc' : c' = c

namespace PublicGatherNDArrayOk

@[reducible] def raw_labels
    {env : Env [.pub (RawNDArray Float), .privNDArray]}
    {c c' : ℕ} {w : PrivNDArray}
    (_ctx : PublicGatherNDArrayOk env c c' w) : RawNDArray UInt64 :=
  (env.lookup (.there .here)).value.toUInt64

theorem value_eq_uint64
    {env : Env [.pub (RawNDArray Float), .privNDArray]}
    {c c' : ℕ} {w : PrivNDArray}
    (ctx : PublicGatherNDArrayOk env c c' w)
    (hvalid : EnvMetadataValid env) :
    (env.lookup (.there .here)).value = .uint64 ctx.raw_labels := by
  exact RawNDArrayValue.eq_uint64_toUInt64_of_dtype_uint64 (by
    rw [(hvalid.metadata (ty := .privNDArray) (.there .here)).shape.2.2.2,
      ctx.hdom_lbl]
    rfl)

end PublicGatherNDArrayOk

theorem gatherPublicFloat64NDArrayImpl_error_domainMismatch
    {env : Env [.pub (RawNDArray Float), .privNDArray]} {c : ℕ}
    {e : PrivJailError}
    (h : (gatherPublicFloat64NDArrayImpl env c).1 = .error e) :
    e = .domainMismatch := by
  by_cases hvb : (env.lookup .here : RawNDArray Float).validBool = true
  · cases hshape : (env.lookup .here : RawNDArray Float).shape with
    | nil =>
      simp [gatherPublicFloat64NDArrayImpl, hshape, hvb] at h; exact h.symm
    | cons s0 rest_shape =>
      cases rest_shape with
      | nil =>
        simp [gatherPublicFloat64NDArrayImpl, hshape, hvb] at h; exact h.symm
      | cons s1 tail =>
        cases tail with
        | cons _ _ =>
          simp [gatherPublicFloat64NDArrayImpl, hshape, hvb] at h; exact h.symm
        | nil =>
          cases hp_lbl : (env.lookup (.there .here)).pshape with
          | nil =>
            simp [gatherPublicFloat64NDArrayImpl, hshape, hp_lbl, hvb] at h; exact h.symm
          | cons d0 rest_lbl =>
            cases d0 with
            | fixed _ =>
              simp [gatherPublicFloat64NDArrayImpl, hshape, hp_lbl, hvb] at h
              exact h.symm
            | record =>
              cases rest_lbl with
              | cons _ _ =>
                simp [gatherPublicFloat64NDArrayImpl, hshape, hp_lbl, hvb] at h
                exact h.symm
              | nil =>
                cases hdom : (env.lookup (.there .here)).domain with
                | int64 _ _ _ =>
                  simp [gatherPublicFloat64NDArrayImpl, hshape, hp_lbl, hdom,
                        hvb] at h
                  exact h.symm
                | float64 _ _ _ _ =>
                  simp [gatherPublicFloat64NDArrayImpl, hshape, hp_lbl, hdom,
                        hvb] at h
                  exact h.symm
                | uint64 linf? =>
                  cases linf? with
                  | none =>
                    simp [gatherPublicFloat64NDArrayImpl, hshape, hp_lbl, hdom,
                          hvb] at h
                    exact h.symm
                  | some Bmax =>
                    by_cases hBmax : Bmax + 1 ≤ s0
                    · simp [gatherPublicFloat64NDArrayImpl, hshape, hp_lbl, hdom,
                            hBmax, hvb] at h
                    · simp [gatherPublicFloat64NDArrayImpl, hshape, hp_lbl, hdom,
                            hBmax, hvb] at h
                      exact h.symm
  · have hvb' : (env.lookup .here : RawNDArray Float).validBool = false := by
      cases hb : (env.lookup .here : RawNDArray Float).validBool
      · rfl
      · exact absurd hb hvb
    simp [gatherPublicFloat64NDArrayImpl, hvb'] at h
    exact h.symm

def gatherPublicFloat64NDArrayImpl_ok_ctx
    {env : Env [.pub (RawNDArray Float), .privNDArray]}
    {c c' : ℕ} {w : PrivNDArray}
    (h : gatherPublicFloat64NDArrayImpl env c = (.ok w, c')) :
    PublicGatherNDArrayOk env c c' w := by
  by_cases hvb : (env.lookup .here : RawNDArray Float).validBool = true
  · have h_tbl_valid : (env.lookup .here : RawNDArray Float).Valid :=
      RawNDArray.validBool_eq_true_iff.mp hvb
    cases hshape : (env.lookup .here : RawNDArray Float).shape with
    | nil => simp [gatherPublicFloat64NDArrayImpl, hshape, hvb] at h
    | cons s0 rest_shape =>
      cases rest_shape with
      | nil => simp [gatherPublicFloat64NDArrayImpl, hshape, hvb] at h
      | cons s1 tail =>
        cases tail with
        | cons _ _ => simp [gatherPublicFloat64NDArrayImpl, hshape, hvb] at h
        | nil =>
          cases hp_lbl : (env.lookup (.there .here)).pshape with
          | nil => simp [gatherPublicFloat64NDArrayImpl, hshape, hp_lbl, hvb] at h
          | cons d0 rest_lbl =>
            cases d0 with
            | fixed _ =>
              simp [gatherPublicFloat64NDArrayImpl, hshape, hp_lbl, hvb] at h
            | record =>
              cases rest_lbl with
              | cons _ _ =>
                simp [gatherPublicFloat64NDArrayImpl, hshape, hp_lbl, hvb] at h
              | nil =>
                cases hdom : (env.lookup (.there .here)).domain with
                | int64 _ _ _ =>
                  simp [gatherPublicFloat64NDArrayImpl, hshape, hp_lbl, hdom,
                        hvb] at h
                | float64 _ _ _ _ =>
                  simp [gatherPublicFloat64NDArrayImpl, hshape, hp_lbl, hdom,
                        hvb] at h
                | uint64 linf? =>
                  cases linf? with
                  | none =>
                    simp [gatherPublicFloat64NDArrayImpl, hshape, hp_lbl, hdom,
                          hvb] at h
                  | some Bmax =>
                    by_cases hBmax : Bmax + 1 ≤ s0
                    · simp only [gatherPublicFloat64NDArrayImpl, hshape, hp_lbl,
                                 hdom, hBmax, hvb, if_pos, Prod.mk.injEq] at h
                      obtain ⟨hw, hc⟩ := h
                      cases hw
                      exact {
                        K_rt := s0
                        D := s1
                        Bmax := Bmax
                        h_tbl_valid := h_tbl_valid
                        hshape_tbl := hshape
                        hps_lbl := hp_lbl
                        hdom_lbl := hdom
                        hBmax := hBmax
                        hw_value := rfl
                        hw_storage := rfl
                        hw_pshape := rfl
                        hw_align := rfl
                        hw_bound := rfl
                        hw_domain := rfl
                        hw_maxRecords := rfl
                        hc' := hc.symm }
                    · simp [gatherPublicFloat64NDArrayImpl, hshape, hp_lbl, hdom,
                            hBmax, hvb] at h
  · have hvb' : (env.lookup .here : RawNDArray Float).validBool = false := by
      cases hb : (env.lookup .here : RawNDArray Float).validBool
      · rfl
      · exact absurd hb hvb
    simp [gatherPublicFloat64NDArrayImpl, hvb'] at h

def gatherPublicFloat64NDArrayRuleSound :
    RuleSoundness gatherPublicFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    simp only [gatherPublicFloat64NDArrayImpl]
    repeat (first | rfl | split))
  control_sound := control_sound_same_counter (by
    intro env c
    simp only [gatherPublicFloat64NDArrayImpl]
    repeat (first | rfl | split)) (by
    intro env env' c ctx
    have hctrl := ctx.control
    have h_tbl : (env.lookup .here : RawNDArray Float) = env'.lookup .here :=
      hctrl.lookup .here
    have h_lbl : PrivNDArray.ControlRel
        (env.lookup (.there .here)) (env'.lookup (.there .here)) :=
      hctrl.lookup (.there .here)
    obtain ⟨h_lbl_ps, h_lbl_al, h_lbl_dom, h_lbl_bd, h_lbl_mr⟩ := h_lbl
    have h_lbl_dt : (env.lookup (.there .here)).value.dtype =
        (env'.lookup (.there .here)).value.dtype :=
      PrivNDArray.value_dtype_eq_of_domain_eq h_lbl_dom
        (ctx.valid.metadata (.there .here)) (ctx.valid'.metadata (.there .here))
    show ResultControlRel _ (gatherPublicFloat64NDArrayImpl env c).1
      (gatherPublicFloat64NDArrayImpl env' c).1
    cases h_outcome : (gatherPublicFloat64NDArrayImpl env c).1 with
    | error e =>
      cases h_outcome' : (gatherPublicFloat64NDArrayImpl env' c).1 with
      | error e' =>
        have h_e : e = .domainMismatch :=
          gatherPublicFloat64NDArrayImpl_error_domainMismatch h_outcome
        have h_e' : e' = .domainMismatch :=
          gatherPublicFloat64NDArrayImpl_error_domainMismatch h_outcome'
        simp only [ResultControlRel, h_e, h_e']
      | ok w' =>
        exfalso
        have happly_env' :
            gatherPublicFloat64NDArrayImpl env' c = (.ok w', (gatherPublicFloat64NDArrayImpl env' c).2) := by
          rcases h_eval : gatherPublicFloat64NDArrayImpl env' c with ⟨res, c_new⟩
          rw [h_eval] at h_outcome'
          cases h_outcome'
          rfl
        obtain ctx' := gatherPublicFloat64NDArrayImpl_ok_ctx happly_env'
        have h_tbl_valid_env : (env.lookup .here : RawNDArray Float).Valid := by
          rw [h_tbl]; exact ctx'.h_tbl_valid
        have h_vb : (env.lookup .here : RawNDArray Float).validBool = true :=
          RawNDArray.validBool_eq_true_iff.mpr h_tbl_valid_env
        have h_shape : (env.lookup .here : RawNDArray Float).shape =
            [ctx'.K_rt, ctx'.D] := by
          rw [h_tbl]; exact ctx'.hshape_tbl
        have h_ps_lbl : (env.lookup (.there .here)).pshape = [.record] := by
          rw [h_lbl_ps]; exact ctx'.hps_lbl
        have h_dom_lbl : (env.lookup (.there .here)).domain =
            .uint64 (some ctx'.Bmax) := by
          rw [h_lbl_dom]; exact ctx'.hdom_lbl
        have happly_env_succ : (gatherPublicFloat64NDArrayImpl env c).1 = .ok
            { storage := .plain ((env.lookup (.there .here)).value.gatherRowsFloat
                (env.lookup .here) ctx'.D)
              pshape := [.record, .fixed ctx'.D]
              align := (env.lookup (.there .here)).align
              bound := (env.lookup (.there .here)).bound
              domain := .float64 false none none none
              maxRecords := (env.lookup (.there .here)).maxRecords } := by
          simp only [gatherPublicFloat64NDArrayImpl, h_vb, h_shape, h_ps_lbl,
                     h_dom_lbl, ctx'.hBmax, if_pos]
        rw [happly_env_succ] at h_outcome
        cases h_outcome
    | ok w_env =>
      have happly_env :
          gatherPublicFloat64NDArrayImpl env c = (.ok w_env, (gatherPublicFloat64NDArrayImpl env c).2) := by
        have := h_outcome
        rcases h_eval : gatherPublicFloat64NDArrayImpl env c with ⟨res, c_new⟩
        rw [h_eval] at this
        cases this
        rfl
      obtain ctx := gatherPublicFloat64NDArrayImpl_ok_ctx happly_env
      have h_tbl_valid_env' : (env'.lookup .here : RawNDArray Float).Valid := by
        rw [← h_tbl]; exact ctx.h_tbl_valid
      have h_vb' : (env'.lookup .here : RawNDArray Float).validBool = true :=
        RawNDArray.validBool_eq_true_iff.mpr h_tbl_valid_env'
      have h_shape' : (env'.lookup .here : RawNDArray Float).shape =
          [ctx.K_rt, ctx.D] := by
        rw [← h_tbl]; exact ctx.hshape_tbl
      have h_ps_lbl' : (env'.lookup (.there .here)).pshape = [.record] := by
        rw [← h_lbl_ps]; exact ctx.hps_lbl
      have h_dom_lbl' : (env'.lookup (.there .here)).domain =
          .uint64 (some ctx.Bmax) := by
        rw [← h_lbl_dom]; exact ctx.hdom_lbl
      have happly_env' : gatherPublicFloat64NDArrayImpl env' c = (.ok
          { storage := .plain ((env'.lookup (.there .here)).value.gatherRowsFloat
              (env'.lookup .here) ctx.D)
            pshape := [.record, .fixed ctx.D]
            align := (env'.lookup (.there .here)).align
            bound := (env'.lookup (.there .here)).bound
            domain := .float64 false none none none
            maxRecords := (env'.lookup (.there .here)).maxRecords },
          c) := by
        simp only [gatherPublicFloat64NDArrayImpl, h_vb', h_shape', h_ps_lbl',
                   h_dom_lbl', ctx.hBmax, if_pos]
      rw [happly_env']
      simp only [ResultControlRel]
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [ctx.hw_pshape]
      · rw [ctx.hw_align]; exact h_lbl_al
      · rw [ctx.hw_domain]
      · rw [ctx.hw_bound]; exact h_lbl_bd
      · rw [ctx.hw_maxRecords]; exact h_lbl_mr.1
      · rw [ctx.hw_storage]
        simp [PrivNDArrayStorage.ControlRel]
    )
  metadata_sound := by
    intro env w c c' envVal happly
    obtain ctx := gatherPublicFloat64NDArrayImpl_ok_ctx happly
    refine ⟨⟨?valid, ?shape, ?one, ?dtype⟩, ?dom, ?size, ?prov⟩
    case valid =>
      rw [ctx.hw_value]
      change (RawNDArray.gatherRows (env.lookup .here) ctx.D ctx.raw_labels).Valid
      have h_tbl_len : (env.lookup .here : RawNDArray Float).data.length =
          ctx.K_rt * ctx.D := by
        have h_tbl_val := ctx.h_tbl_valid
        change (env.lookup .here : RawNDArray Float).data.length =
          (env.lookup .here : RawNDArray Float).shape.natProd at h_tbl_val
        rw [h_tbl_val, ctx.hshape_tbl]
        simp [List.natProd]
      have h_lbl_lt : ∀ idx ∈ ctx.raw_labels.data, idx.toNat < ctx.K_rt := by
        intro idx hidx
        have h_lbl_md_shape := (envVal.metadata (.there .here)).shape
        obtain ⟨h_lbl_val_v, h_lbl_sh', _, _⟩ := h_lbl_md_shape
        rw [(ctx.value_eq_uint64 envVal)] at h_lbl_val_v h_lbl_sh'
        change ctx.raw_labels.Valid at h_lbl_val_v
        rw [RawNDArrayValue.shape_uint64, ctx.hps_lbl] at h_lbl_sh'
        have hshape_eq : ∃ n, ctx.raw_labels.shape = [n] := by
          cases hsh : ctx.raw_labels.shape with
          | nil => rw [hsh] at h_lbl_sh'; simp [shapeValid] at h_lbl_sh'
          | cons n rest =>
            cases rest with
            | nil => exact ⟨n, rfl⟩
            | cons _ _ => rw [hsh] at h_lbl_sh'; simp [shapeValid] at h_lbl_sh'
        obtain ⟨n, hshape⟩ := hshape_eq
        obtain ⟨rec, hrec_in, hidx_in_rec⟩ :=
          RawNDArray.rank1_cell_in_some_record ctx.raw_labels n hshape
            h_lbl_val_v idx hidx
        have h_lbl_dom := (envVal.metadata (.there .here)).domain
        change ∀ rec ∈ (env.lookup (.there .here)).value.recordsAlongBottom
          (env.lookup (.there .here)).pshape,
          NDArrayDomain.checkRawRecord (env.lookup (.there .here)).domain rec
          at h_lbl_dom
        rw [ctx.hdom_lbl,
            RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
              (κ := .uint64) (ctx.value_eq_uint64 envVal) ctx.hps_lbl] at h_lbl_dom
        have h_rec_check := h_lbl_dom _ (List.mem_map.mpr ⟨rec, hrec_in, rfl⟩)
        simp only [NDArrayDomain.checkRawRecord] at h_rec_check
        have hidx_le : idx.toNat ≤ ctx.Bmax :=
          h_rec_check ctx.Bmax rfl idx hidx_in_rec
        have hBmax_lt : ctx.Bmax + 1 ≤ ctx.K_rt := ctx.hBmax
        omega
      exact RawNDArray.gatherRows_valid (env.lookup .here) ctx.D ctx.K_rt
        ctx.raw_labels h_tbl_len h_lbl_lt
    case shape =>
      rw [ctx.hw_value, ctx.hw_pshape]
      simp [RawNDArrayValue.gatherRowsFloat, shapeValid, RawNDArrayValue.shape_float64]
    case one =>
      rw [ctx.hw_pshape]
      simp [hasOneRecordAxis]
    case dtype =>
      rw [ctx.hw_value, ctx.hw_domain]; rfl
    case dom =>
      change ∀ rec ∈ w.value.recordsAlongBottom w.pshape,
        NDArrayDomain.checkRawRecord w.domain rec
      rw [ctx.hw_value, ctx.hw_pshape, ctx.hw_domain]
      intro rec hrec
      rw [RawNDArrayValue.gatherRowsFloat,
          RawNDArrayValue.recordsAlongBottom_float64] at hrec
      obtain ⟨r, _, hr_eq⟩ := List.mem_map.mp hrec
      cases hr_eq
      simp [NDArrayDomain.checkRawRecord]
    case size =>
      -- size: output records count = labels.data.length = labels' records count;
      -- output.maxRecords = labels.maxRecords, so the cap transfers.
      have hsz_lbl : (env.lookup (.there .here)).SizeValid :=
        (envVal.metadata (.there .here)).size
      have h_lbl_md := (envVal.metadata (.there .here)).shape
      obtain ⟨h_lbl_val, h_lbl_sh, _, _⟩ := h_lbl_md
      rw [(ctx.value_eq_uint64 envVal)] at h_lbl_val h_lbl_sh
      change ctx.raw_labels.Valid at h_lbl_val
      rw [RawNDArrayValue.shape_uint64, ctx.hps_lbl] at h_lbl_sh
      have hshape_eq : ∃ n, ctx.raw_labels.shape = [n] := by
        cases hsh : ctx.raw_labels.shape with
        | nil => rw [hsh] at h_lbl_sh; simp [shapeValid] at h_lbl_sh
        | cons n rest =>
          cases rest with
          | nil => exact ⟨n, rfl⟩
          | cons _ _ => rw [hsh] at h_lbl_sh; simp [shapeValid] at h_lbl_sh
      obtain ⟨n_lbl, h_lbl_shape⟩ := hshape_eq
      have h_tbl_len : (env.lookup .here : RawNDArray Float).data.length =
          ctx.K_rt * ctx.D := by
        have h_tbl_val := ctx.h_tbl_valid
        change (env.lookup .here : RawNDArray Float).data.length =
          (env.lookup .here : RawNDArray Float).shape.natProd at h_tbl_val
        rw [h_tbl_val, ctx.hshape_tbl]
        simp [List.natProd]
      have h_lbl_lt : ∀ idx ∈ ctx.raw_labels.data, idx.toNat < ctx.K_rt := by
        intro idx hidx
        obtain ⟨rec, hrec_in, hidx_in_rec⟩ :=
          RawNDArray.rank1_cell_in_some_record ctx.raw_labels n_lbl h_lbl_shape
            h_lbl_val idx hidx
        have h_lbl_dom := (envVal.metadata (.there .here)).domain
        change ∀ rec ∈ (env.lookup (.there .here)).value.recordsAlongBottom
          (env.lookup (.there .here)).pshape,
          NDArrayDomain.checkRawRecord (env.lookup (.there .here)).domain rec
          at h_lbl_dom
        rw [ctx.hdom_lbl,
            RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
              (κ := .uint64) (ctx.value_eq_uint64 envVal) ctx.hps_lbl] at h_lbl_dom
        have h_rec_check := h_lbl_dom _ (List.mem_map.mpr ⟨rec, hrec_in, rfl⟩)
        simp only [NDArrayDomain.checkRawRecord] at h_rec_check
        have : idx.toNat ≤ ctx.Bmax := h_rec_check ctx.Bmax rfl idx hidx_in_rec
        have : ctx.Bmax + 1 ≤ ctx.K_rt := ctx.hBmax
        omega
      unfold PrivNDArray.SizeValid at hsz_lbl ⊢
      show recordsCappedBy w.maxRecords _
      rw [ctx.hw_maxRecords]
      apply recordsCappedBy_of_length_eq hsz_lbl
      -- output records = (gatherRows raw_table D raw_labels).recordsAlongBottom [.record, .fixed D]
      -- via gatherRows_splitAxis0, this is raw_labels.data.map (...)
      -- labels records = raw_labels.recordsAlongBottom [.record], length = raw_labels.data.length
      rw [ctx.hw_value, ctx.hw_pshape, RawNDArrayValue.gatherRowsFloat,
          (ctx.value_eq_uint64 envVal), ctx.hps_lbl,
          RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq (κ := .float64) rfl rfl,
          RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
            (κ := .uint64) rfl rfl,
          RawNDArray.gatherRows_splitAxis0 (env.lookup .here) ctx.D ctx.K_rt
            ctx.raw_labels h_tbl_len h_lbl_lt,
          RawNDArray.rank1_splitAxis0_eq_map ctx.raw_labels n_lbl
            h_lbl_shape h_lbl_val]
      simp [List.length_map]
    case prov =>
      simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid,
        ctx.hw_storage]
  bound_sound := by
    intro env env' w w' c c' hinv happly happly' hctrl_out
    have hvalid := hinv.valid
    have hvalid' := hinv.valid'
    obtain ctx := gatherPublicFloat64NDArrayImpl_ok_ctx happly
    obtain ctx' := gatherPublicFloat64NDArrayImpl_ok_ctx happly'
    have h_raw_tbl : (env.lookup .here : RawNDArray Float) = env'.lookup .here :=
      hinv.control.lookup .here
    refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
    change Metric.lcs.dist
        (PrivNDArrayStorage.records w.storage w.pshape)
        (PrivNDArrayStorage.records w'.storage w'.pshape) ≤ w.bound
    rw [ctx.hw_storage, ctx.hw_pshape, ctx'.hw_storage, ctx'.hw_pshape,
        ctx.hw_bound]
    simp only [PrivNDArrayStorage.records]
    -- raw_table validity from ctx.h_tbl_valid
    have h_tbl_len : (env.lookup .here : RawNDArray Float).data.length =
        ctx.K_rt * ctx.D := by
      have h_tbl_val := ctx.h_tbl_valid
      change (env.lookup .here : RawNDArray Float).data.length =
        (env.lookup .here : RawNDArray Float).shape.natProd at h_tbl_val
      rw [h_tbl_val, ctx.hshape_tbl]
      simp [List.natProd]
    -- env' side
    have h_tbl_len' : (env'.lookup .here : RawNDArray Float).data.length =
        ctx'.K_rt * ctx'.D := by
      have h_tbl_val' := ctx'.h_tbl_valid
      change (env'.lookup .here : RawNDArray Float).data.length =
        (env'.lookup .here : RawNDArray Float).shape.natProd at h_tbl_val'
      rw [h_tbl_val', ctx'.hshape_tbl]
      simp [List.natProd]
    -- K_rt and D agreement across env/env' (from h_raw_tbl + shape facts)
    have h_K_eq : ctx.K_rt = ctx'.K_rt ∧ ctx.D = ctx'.D := by
      have h_sh := ctx.hshape_tbl
      rw [h_raw_tbl, ctx'.hshape_tbl] at h_sh
      injection h_sh with hK rest
      injection rest with hD _
      exact ⟨hK.symm, hD.symm⟩
    obtain ⟨hKKrt, hDD⟩ := h_K_eq
    -- env-side labels' shape + Valid + range
    have h_lbl_md := (hvalid.metadata (.there .here)).shape
    obtain ⟨h_lbl_val, h_lbl_sh, _, _⟩ := h_lbl_md
    rw [(ctx.value_eq_uint64 hvalid)] at h_lbl_val h_lbl_sh
    change ctx.raw_labels.Valid at h_lbl_val
    rw [RawNDArrayValue.shape_uint64, ctx.hps_lbl] at h_lbl_sh
    have h_lbl_shape_eq : ∃ n, ctx.raw_labels.shape = [n] := by
      cases hsh : ctx.raw_labels.shape with
      | nil => rw [hsh] at h_lbl_sh; simp [shapeValid] at h_lbl_sh
      | cons n rest =>
        cases rest with
        | nil => exact ⟨n, rfl⟩
        | cons _ _ => rw [hsh] at h_lbl_sh; simp [shapeValid] at h_lbl_sh
    obtain ⟨n_lbl, h_lbl_shape⟩ := h_lbl_shape_eq
    have h_lbl_lt : ∀ idx ∈ ctx.raw_labels.data, idx.toNat < ctx.K_rt := by
      intro idx hidx
      obtain ⟨rec, hrec_in, hidx_in_rec⟩ :=
        RawNDArray.rank1_cell_in_some_record ctx.raw_labels n_lbl h_lbl_shape
          h_lbl_val idx hidx
      have h_lbl_dom := (hvalid.metadata (.there .here)).domain
      change ∀ rec ∈ (env.lookup (.there .here)).value.recordsAlongBottom
        (env.lookup (.there .here)).pshape,
        NDArrayDomain.checkRawRecord (env.lookup (.there .here)).domain rec
        at h_lbl_dom
      rw [ctx.hdom_lbl,
          RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
            (κ := .uint64) (ctx.value_eq_uint64 hvalid) ctx.hps_lbl] at h_lbl_dom
      have h_rec_check := h_lbl_dom _ (List.mem_map.mpr ⟨rec, hrec_in, rfl⟩)
      simp only [NDArrayDomain.checkRawRecord] at h_rec_check
      have : idx.toNat ≤ ctx.Bmax := h_rec_check ctx.Bmax rfl idx hidx_in_rec
      have : ctx.Bmax + 1 ≤ ctx.K_rt := ctx.hBmax
      omega
    -- env'-side labels
    have h_lbl_md' := (hvalid'.metadata (.there .here)).shape
    obtain ⟨h_lbl_val', h_lbl_sh', _, _⟩ := h_lbl_md'
    rw [(ctx'.value_eq_uint64 hvalid')] at h_lbl_val' h_lbl_sh'
    change ctx'.raw_labels.Valid at h_lbl_val'
    rw [RawNDArrayValue.shape_uint64, ctx'.hps_lbl] at h_lbl_sh'
    have h_lbl_shape_eq' : ∃ n, ctx'.raw_labels.shape = [n] := by
      cases hsh : ctx'.raw_labels.shape with
      | nil => rw [hsh] at h_lbl_sh'; simp [shapeValid] at h_lbl_sh'
      | cons n rest =>
        cases rest with
        | nil => exact ⟨n, rfl⟩
        | cons _ _ => rw [hsh] at h_lbl_sh'; simp [shapeValid] at h_lbl_sh'
    obtain ⟨n_lbl', h_lbl_shape'⟩ := h_lbl_shape_eq'
    have h_lbl_lt' : ∀ idx ∈ ctx'.raw_labels.data, idx.toNat < ctx'.K_rt := by
      intro idx hidx
      obtain ⟨rec, hrec_in, hidx_in_rec⟩ :=
        RawNDArray.rank1_cell_in_some_record ctx'.raw_labels n_lbl' h_lbl_shape'
          h_lbl_val' idx hidx
      have h_lbl_dom := (hvalid'.metadata (.there .here)).domain
      change ∀ rec ∈ (env'.lookup (.there .here)).value.recordsAlongBottom
        (env'.lookup (.there .here)).pshape,
        NDArrayDomain.checkRawRecord (env'.lookup (.there .here)).domain rec
        at h_lbl_dom
      rw [ctx'.hdom_lbl,
          RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
            (κ := .uint64) (ctx'.value_eq_uint64 hvalid') ctx'.hps_lbl] at h_lbl_dom
      have h_rec_check := h_lbl_dom _ (List.mem_map.mpr ⟨rec, hrec_in, rfl⟩)
      simp only [NDArrayDomain.checkRawRecord] at h_rec_check
      have : idx.toNat ≤ ctx'.Bmax := h_rec_check ctx'.Bmax rfl idx hidx_in_rec
      have : ctx'.Bmax + 1 ≤ ctx'.K_rt := ctx'.hBmax
      omega
    rw [RawNDArrayValue.gatherRowsFloat,
        RawNDArrayValue.gatherRowsFloat,
        RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
          (κ := .float64) rfl rfl,
        RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
          (κ := .float64) rfl rfl,
        RawNDArray.gatherRows_splitAxis0 (env.lookup .here) ctx.D ctx.K_rt
          ctx.raw_labels h_tbl_len h_lbl_lt,
        RawNDArray.gatherRows_splitAxis0 (env'.lookup .here) ctx'.D ctx'.K_rt
          ctx'.raw_labels h_tbl_len' h_lbl_lt']
    rw [← h_raw_tbl, ← hDD]
    refine (lcsDist_map_le _ _ _).trans ((lcsDist_map_le _ _ _).trans ?_)
    have h_lbl_records :
        (env.lookup (.there .here)).records =
          (env.lookup (.there .here)).value.recordsAlongBottom
            (env.lookup (.there .here)).pshape :=
      PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_uint64
        (env.lookup (.there .here)) (by
          rw [ctx.value_eq_uint64 hvalid]; rfl)
    have h_lbl_records' :
        (env'.lookup (.there .here)).records =
          (env'.lookup (.there .here)).value.recordsAlongBottom
            (env'.lookup (.there .here)).pshape :=
      PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_uint64
        (env'.lookup (.there .here)) (by
          rw [ctx'.value_eq_uint64 hvalid']; rfl)
    have h_lbl_bound_records : Metric.lcs.dist
        (env.lookup (.there .here)).records
        (env'.lookup (.there .here)).records ≤
        (env.lookup (.there .here)).bound := (hinv.bound.boundRel (.there .here)).2
    have h_lbl_bound : Metric.lcs.dist
        ((env.lookup (.there .here)).value.recordsAlongBottom
          (env.lookup (.there .here)).pshape)
        ((env'.lookup (.there .here)).value.recordsAlongBottom
          (env'.lookup (.there .here)).pshape) ≤
        (env.lookup (.there .here)).bound := by
      rw [← h_lbl_records, ← h_lbl_records']
      exact h_lbl_bound_records
    rw [RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
          (κ := .uint64) (ctx.value_eq_uint64 hvalid) ctx.hps_lbl,
        RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
          (κ := .uint64) (ctx'.value_eq_uint64 hvalid') ctx'.hps_lbl,
        RawNDArray.rank1_splitAxis0_eq_map ctx.raw_labels n_lbl
          h_lbl_shape h_lbl_val,
        RawNDArray.rank1_splitAxis0_eq_map ctx'.raw_labels n_lbl'
          h_lbl_shape' h_lbl_val'] at h_lbl_bound
    let unwrap : RawNDArrayValue → UInt64 := fun v => match v with
      | .uint64 r => r.data.head?.getD 0
      | _ => 0
    have h_unwrap_inv : ∀ data : List UInt64,
        (data.map (fun c => (RawNDArrayValue.uint64 ⟨[], [c]⟩))).map unwrap
        = data := by
      intro data
      rw [List.map_map]
      conv_rhs => rw [← List.map_id data]
      apply List.map_congr_left
      intro c _
      rfl
    rw [show ∀ (xs : List UInt64),
        (xs.map fun c => (⟨[], [c]⟩ : RawNDArray UInt64)).map RawNDArrayValue.uint64 =
        xs.map (fun c => (RawNDArrayValue.uint64 ⟨[], [c]⟩))
        from by intros; rw [List.map_map]; rfl,
        show ∀ (xs : List UInt64),
        (xs.map fun c => (⟨[], [c]⟩ : RawNDArray UInt64)).map RawNDArrayValue.uint64 =
        xs.map (fun c => (RawNDArrayValue.uint64 ⟨[], [c]⟩))
        from by intros; rw [List.map_map]; rfl] at h_lbl_bound
    have h_data_le : Metric.lcs.dist ctx.raw_labels.data ctx'.raw_labels.data ≤
        (env.lookup (.there .here)).bound := by
      have hcomp : Metric.lcs.dist
          ((ctx.raw_labels.data.map fun c => (RawNDArrayValue.uint64 ⟨[], [c]⟩)).map unwrap)
          ((ctx'.raw_labels.data.map fun c => (RawNDArrayValue.uint64 ⟨[], [c]⟩)).map unwrap)
          ≤ (env.lookup (.there .here)).bound :=
        (lcsDist_map_le _ _ _).trans h_lbl_bound
      rw [h_unwrap_inv, h_unwrap_inv] at hcomp
      exact hcomp
    exact h_data_le
  align_sound := by
    intro env env' w w' c c' hinv happly happly' _hctrl_out hmono
    have hvalid := hinv.valid
    have hvalid' := hinv.valid'
    obtain ctx := gatherPublicFloat64NDArrayImpl_ok_ctx happly
    obtain ctx' := gatherPublicFloat64NDArrayImpl_ok_ctx happly'
    have h_raw_tbl : (env.lookup .here : RawNDArray Float) = env'.lookup .here :=
      hinv.control.lookup .here
    refine alignPreserved hinv.sourceAlign (.there .here)
      RecordCap.privNDArray RecordCap.privNDArray
      (liftGatherRow (env.lookup .here) ctx.D)
      ?_h_align ?_h_align' ?_h_records ?_h_records'
      ?_h_bound rfl ?_h_nonexp
      (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
        simp [RecordMetricSpec.UserMapCoherentOn])
      (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
        simp [RecordMetricSpec.UserMetadataCoherent])
      hmono ?_h_finite
    case _h_align =>
      show w.align = (env.lookup (.there .here)).align
      exact ctx.hw_align
    case _h_align' =>
      show w'.align = (env'.lookup (.there .here)).align
      exact ctx'.hw_align
    case _h_bound =>
      show (env.lookup (.there .here)).bound ≤ w.bound
      exact le_of_eq ctx.hw_bound.symm
    case _h_records =>
      have h_tbl_len : (env.lookup .here : RawNDArray Float).data.length =
          ctx.K_rt * ctx.D := by
        have h_tbl_val := ctx.h_tbl_valid
        change (env.lookup .here : RawNDArray Float).data.length =
          (env.lookup .here : RawNDArray Float).shape.natProd at h_tbl_val
        rw [h_tbl_val, ctx.hshape_tbl]
        simp [List.natProd]
      have h_lbl_md := (hvalid.metadata (.there .here)).shape
      obtain ⟨h_lbl_val, h_lbl_sh, _, _⟩ := h_lbl_md
      rw [(ctx.value_eq_uint64 hvalid)] at h_lbl_val h_lbl_sh
      change ctx.raw_labels.Valid at h_lbl_val
      rw [RawNDArrayValue.shape_uint64, ctx.hps_lbl] at h_lbl_sh
      have h_lbl_shape_eq : ∃ n, ctx.raw_labels.shape = [n] := by
        cases hsh : ctx.raw_labels.shape with
        | nil => rw [hsh] at h_lbl_sh; simp [shapeValid] at h_lbl_sh
        | cons n rest =>
          cases rest with
          | nil => exact ⟨n, rfl⟩
          | cons _ _ => rw [hsh] at h_lbl_sh; simp [shapeValid] at h_lbl_sh
      obtain ⟨n_lbl, h_lbl_shape⟩ := h_lbl_shape_eq
      have h_lbl_lt : ∀ idx ∈ ctx.raw_labels.data, idx.toNat < ctx.K_rt := by
        intro idx hidx
        obtain ⟨rec, hrec_in, hidx_in_rec⟩ :=
          RawNDArray.rank1_cell_in_some_record ctx.raw_labels n_lbl h_lbl_shape
            h_lbl_val idx hidx
        have h_lbl_dom := (hvalid.metadata (.there .here)).domain
        change ∀ rec ∈ (env.lookup (.there .here)).value.recordsAlongBottom
          (env.lookup (.there .here)).pshape,
          NDArrayDomain.checkRawRecord (env.lookup (.there .here)).domain rec
          at h_lbl_dom
        rw [ctx.hdom_lbl,
            RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
              (κ := .uint64) (ctx.value_eq_uint64 hvalid) ctx.hps_lbl] at h_lbl_dom
        have h_rec_check := h_lbl_dom _ (List.mem_map.mpr ⟨rec, hrec_in, rfl⟩)
        simp only [NDArrayDomain.checkRawRecord] at h_rec_check
        have : idx.toNat ≤ ctx.Bmax := h_rec_check ctx.Bmax rfl idx hidx_in_rec
        have : ctx.Bmax + 1 ≤ ctx.K_rt := ctx.hBmax
        omega
      have h_lbl_records :
          (env.lookup (.there .here)).records =
            (env.lookup (.there .here)).value.recordsAlongBottom
              (env.lookup (.there .here)).pshape :=
        PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_uint64
          (env.lookup (.there .here)) (by
            rw [ctx.value_eq_uint64 hvalid]; rfl)
      change PrivNDArrayStorage.records w.storage w.pshape =
        (env.lookup (.there .here)).records.map
          (liftGatherRow (env.lookup .here) ctx.D)
      rw [ctx.hw_storage, ctx.hw_pshape, h_lbl_records]
      simp only [PrivNDArrayStorage.records]
      rw [RawNDArrayValue.gatherRowsFloat,
          RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
            (κ := .float64) rfl rfl,
          RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
            (κ := .uint64) (ctx.value_eq_uint64 hvalid) ctx.hps_lbl,
          RawNDArray.gatherRows_splitAxis0 (env.lookup .here) ctx.D ctx.K_rt
            ctx.raw_labels h_tbl_len h_lbl_lt,
          RawNDArray.rank1_splitAxis0_eq_map ctx.raw_labels n_lbl
            h_lbl_shape h_lbl_val]
      simp only [List.map_map]
      apply List.map_congr_left
      intro c _
      rfl
    case _h_records' =>
      have h_K_eq : ctx.K_rt = ctx'.K_rt ∧ ctx.D = ctx'.D := by
        have h_sh := ctx.hshape_tbl
        rw [h_raw_tbl, ctx'.hshape_tbl] at h_sh
        injection h_sh with hK rest
        injection rest with hD _
        exact ⟨hK.symm, hD.symm⟩
      obtain ⟨hKKrt, hDD⟩ := h_K_eq
      have h_tbl_len' : (env'.lookup .here : RawNDArray Float).data.length =
          ctx'.K_rt * ctx'.D := by
        have h_tbl_val' := ctx'.h_tbl_valid
        change (env'.lookup .here : RawNDArray Float).data.length =
          (env'.lookup .here : RawNDArray Float).shape.natProd at h_tbl_val'
        rw [h_tbl_val', ctx'.hshape_tbl]
        simp [List.natProd]
      have h_lbl_md' := (hvalid'.metadata (.there .here)).shape
      obtain ⟨h_lbl_val', h_lbl_sh', _, _⟩ := h_lbl_md'
      rw [(ctx'.value_eq_uint64 hvalid')] at h_lbl_val' h_lbl_sh'
      change ctx'.raw_labels.Valid at h_lbl_val'
      rw [RawNDArrayValue.shape_uint64, ctx'.hps_lbl] at h_lbl_sh'
      have h_lbl_shape_eq' : ∃ n, ctx'.raw_labels.shape = [n] := by
        cases hsh : ctx'.raw_labels.shape with
        | nil => rw [hsh] at h_lbl_sh'; simp [shapeValid] at h_lbl_sh'
        | cons n rest =>
          cases rest with
          | nil => exact ⟨n, rfl⟩
          | cons _ _ => rw [hsh] at h_lbl_sh'; simp [shapeValid] at h_lbl_sh'
      obtain ⟨n_lbl', h_lbl_shape'⟩ := h_lbl_shape_eq'
      have h_lbl_lt' : ∀ idx ∈ ctx'.raw_labels.data, idx.toNat < ctx'.K_rt := by
        intro idx hidx
        obtain ⟨rec, hrec_in, hidx_in_rec⟩ :=
          RawNDArray.rank1_cell_in_some_record ctx'.raw_labels n_lbl' h_lbl_shape'
            h_lbl_val' idx hidx
        have h_lbl_dom := (hvalid'.metadata (.there .here)).domain
        change ∀ rec ∈ (env'.lookup (.there .here)).value.recordsAlongBottom
          (env'.lookup (.there .here)).pshape,
          NDArrayDomain.checkRawRecord (env'.lookup (.there .here)).domain rec
          at h_lbl_dom
        rw [ctx'.hdom_lbl,
            RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
              (κ := .uint64) (ctx'.value_eq_uint64 hvalid') ctx'.hps_lbl] at h_lbl_dom
        have h_rec_check := h_lbl_dom _ (List.mem_map.mpr ⟨rec, hrec_in, rfl⟩)
        simp only [NDArrayDomain.checkRawRecord] at h_rec_check
        have : idx.toNat ≤ ctx'.Bmax := h_rec_check ctx'.Bmax rfl idx hidx_in_rec
        have : ctx'.Bmax + 1 ≤ ctx'.K_rt := ctx'.hBmax
        omega
      have h_lbl_records' :
          (env'.lookup (.there .here)).records =
            (env'.lookup (.there .here)).value.recordsAlongBottom
              (env'.lookup (.there .here)).pshape :=
        PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_uint64
          (env'.lookup (.there .here)) (by
            rw [ctx'.value_eq_uint64 hvalid']; rfl)
      change PrivNDArrayStorage.records w'.storage w'.pshape =
        (env'.lookup (.there .here)).records.map
          (liftGatherRow (env.lookup .here) ctx.D)
      rw [ctx'.hw_storage, ctx'.hw_pshape, h_lbl_records']
      simp only [PrivNDArrayStorage.records]
      rw [RawNDArrayValue.gatherRowsFloat,
          RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
            (κ := .float64) rfl rfl,
          RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
            (κ := .uint64) (ctx'.value_eq_uint64 hvalid') ctx'.hps_lbl,
          RawNDArray.gatherRows_splitAxis0 (env'.lookup .here) ctx'.D ctx'.K_rt
            ctx'.raw_labels h_tbl_len' h_lbl_lt',
          RawNDArray.rank1_splitAxis0_eq_map ctx'.raw_labels n_lbl'
            h_lbl_shape' h_lbl_val']
      simp only [List.map_map]
      apply List.map_congr_left
      intro c _
      rw [← h_raw_tbl, ← hDD]
      rfl
    case _h_nonexp =>
      intro xs ys
      exact lcsDist_map_le _ _ _
    case _h_finite =>
      trivial

end PrivJail
