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

import PrivJail.Rules.NDArray.Impls.Cellwise
import PrivJail.Rules.NDArray.Proofs.Quantize

noncomputable section

namespace PrivJail

/-! NDArray cellwise, broadcast, and concatenation rule proofs. -/

/-- Value-level lift of `singleRowBroadcastOuterAt`: per-record
    rank-2 outer product NOT flattened (output shape `[D, M]`). Used
    as the per-row translator in the records bridge for
    `broadcastMulRank3`. Junk first-input arm for
    non-`.float64` cases. -/
@[reducible] def liftBroadcastOuterFloat64 (D M : ℕ) :
    RawNDArrayValue → RawNDArrayValue → RawNDArrayValue
  | .float64 ra, .float64 rb =>
      .float64 (RawNDArray.singleRowBroadcastOuterAt D M ra rb)
  | v, _ => v

/-- Records bridge for `broadcastMulRank3` at the value level: under
    rank-3 record-head pshapes `[.record, .fixed D, .fixed 1]` /
    `[.record, .fixed 1, .fixed M]` with matching outer count, the
    output records list (under pshape `[.record, .fixed D, .fixed M]`)
    zips through `liftBroadcastOuterFloat64`. -/
theorem recordsAlongBottom_broadcastMulRank3_recordHead
    {B D M : ℕ} (a b : RawNDArray Float)
    (hash : a.shape = [B, D, 1]) (hbsh : b.shape = [B, 1, M]) :
    (RawNDArrayValue.float64
        (RawNDArray.broadcastMulRank3 a b)).recordsAlongBottom
        (.record :: [.fixed D, .fixed M])
      = List.zipWith (liftBroadcastOuterFloat64 D M)
          ((RawNDArrayValue.float64 a).recordsAlongBottom
              (.record :: [.fixed D, .fixed 1]))
          ((RawNDArrayValue.float64 b).recordsAlongBottom
              (.record :: [.fixed 1, .fixed M])) := by
  rw [RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.splitAxis0_broadcastMulRank3 hash hbsh]
  apply List.ext_getElem
  · simp [List.length_zipWith]
  · intro i hi _
    simp only [List.getElem_map, List.getElem_zipWith,
      liftBroadcastOuterFloat64]

@[reducible] def liftConcatFloat64 (D1 D2 : ℕ) :
    RawNDArrayValue → RawNDArrayValue → RawNDArrayValue
  | .float64 ra, .float64 rb => .float64 (RawNDArray.singleRowConcatAt D1 D2 ra rb)
  | v, _ => v

/-- Records bridge for `concatAxis1Float` at the value level: under
    record-head pshapes with matching outer count, the output records
    list zips through `liftConcatFloat64`. -/
theorem recordsAlongBottom_concatAxis1Float_recordHead
    {B D1 D2 : ℕ} (a b : RawNDArray Float)
    (hash : a.shape = [B, D1]) (hbsh : b.shape = [B, D2]) :
    (RawNDArrayValue.float64 (RawNDArray.concatAxis1Float a b)).recordsAlongBottom
        (.record :: [.fixed (D1 + D2)])
      = List.zipWith (liftConcatFloat64 D1 D2)
          ((RawNDArrayValue.float64 a).recordsAlongBottom (.record :: [.fixed D1]))
          ((RawNDArrayValue.float64 b).recordsAlongBottom (.record :: [.fixed D2])) := by
  rw [RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.splitAxis0_concatAxis1Float hash hbsh]
  apply List.ext_getElem
  · simp [List.length_zipWith]
  · intro i hi _
    simp only [List.getElem_map, List.getElem_zipWith, liftConcatFloat64]

/-- `clipFloat` as a `liftMapFloat64` cell map (records bridge). -/
theorem clipFloat_liftMap (lo hi : Float) (x : RawNDArray Float) :
    RawNDArrayValue.float64 (RawNDArray.clipFloat lo hi x)
      = liftMapFloat64
          (fun v => if v < lo then lo else if hi < v then hi else v)
          (.float64 x) := rfl

def clipFloat64NDArrayRuleSound :
    RuleSoundness clipFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    cases hdom : (env.lookup .here).domain <;>
      simp [clipFloat64NDArrayImpl, hdom] ;
      split_ifs <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env c
    cases hdom : (env.lookup .here).domain <;>
      simp [clipFloat64NDArrayImpl, hdom] ;
      split_ifs <;> rfl) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    obtain ⟨hps, ha, hd, hb, hmr⟩ := hctrl_cs.lookup .here
    have hlo : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    have hhi : (env.lookup (.there (.there .here)) : Float)
        = env'.lookup (.there (.there .here)) :=
      hctrl_cs.lookup (.there (.there .here))
    show ResultControlRel _ (clipFloat64NDArrayImpl env c).1 (clipFloat64NDArrayImpl env' c).1
    dsimp only [clipFloat64NDArrayImpl, RuleImpl]
    rw [← hlo, ← hhi]
    cases hdom : (env.lookup .here).domain with
    | float64 fin linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 fin linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        split_ifs with hg
        · exact ⟨hps, ha, rfl, hb, hmr.1, trivial⟩
        · simp [ResultControlRel]
    | int64 linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    | uint64 linf =>
        have hdom' : (env'.lookup .here).domain = .uint64 linf := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    )
  metadata_sound := by
    intro env w c c' envVal happly
    refine { shape := ?_, domain := ?_, size := ?_, provenance := ?_ }
    · -- shape
      have ⟨hvalid, hsh, hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | float64 fin linf l1 l2 =>
          simp only [clipFloat64NDArrayImpl, hdom] at happly
          split_ifs at happly with hg
          · simp only [Prod.mk.injEq] at happly
            obtain ⟨hw, _⟩ := happly; cases hw
            let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
            have hv : (env.lookup .here).value = .float64 raw :=
              RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
                rw [hdtc, hdom]; rfl)
            rw [hv] at hvalid hsh
            refine ⟨?_, ?_, hone, ?_⟩
            · rw [hv]
              exact RawNDArray.clipFloat_valid hvalid
            · rw [hv]
              change shapeValid (env.lookup .here).pshape
                (RawNDArray.clipFloat _ _ raw).shape
              rw [RawNDArray.clipFloat_shape]
              exact hsh
            · rw [RawNDArrayValue.clipFloat_dtype]
              rfl
          · simp at happly
      | int64 _ _ _ => simp [clipFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [clipFloat64NDArrayImpl, hdom] at happly
    · -- domain: finite claim preserved + declared linf (check = True)
      have ⟨_, _, _, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      have hdomIn := (envVal.metadata (ty := .privNDArray) .here).domain
      cases hdom : (env.lookup .here).domain with
      | float64 fin linf l1 l2 =>
          simp only [clipFloat64NDArrayImpl, hdom] at happly
          split_ifs at happly with hg
          · simp only [Prod.mk.injEq] at happly
            obtain ⟨hw, _⟩ := happly; cases hw
            let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
            have hv : (env.lookup .here).value = .float64 raw :=
              RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
                rw [hdtc, hdom]; rfl)
            intro rec hrec
            rw [hv] at hrec
            change rec ∈ (RawNDArrayValue.float64
                (RawNDArray.clipFloat (env.lookup (.there .here))
                  (env.lookup (.there (.there .here))) raw)).recordsAlongBottom
                (env.lookup .here).pshape at hrec
            rw [clipFloat_liftMap, liftMapFloat64_recordsAlongBottom] at hrec
            obtain ⟨rec₀, hrec₀, rfl⟩ := List.mem_map.mp hrec
            have hrec₀' : rec₀ ∈ (env.lookup .here).value.recordsAlongBottom
                (env.lookup .here).pshape := by rw [hv]; exact hrec₀
            have hcheck₀ := hdomIn rec₀ hrec₀'
            rw [hdom] at hcheck₀
            cases rec₀ with
            | int64 _ => exact hcheck₀.elim
            | uint64 _ => exact hcheck₀.elim
            | float64 r₀ =>
                show NDArrayDomain.checkRawRecord
                  (clipFloatOutDomain (NDArrayDomain.float64 fin linf l1 l2) _)
                  (.float64 (r₀.map _))
                intro hf cc hcc
                obtain ⟨vv, hvv, rfl⟩ := List.mem_map.mp hcc
                have hvfin : vv.isFinite = true := hcheck₀ hf vv hvv
                show (if vv < _ then _ else if _ < vv then _ else vv).isFinite = true
                split_ifs
                · exact hg.2.1
                · exact hg.2.2
                · exact hvfin
          · simp at happly
      | int64 _ _ _ => simp [clipFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [clipFloat64NDArrayImpl, hdom] at happly
    · -- size: clipFloat preserves shape (per-cell op)
      have ⟨_, _, _, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | float64 fin linf l1 l2 =>
          simp only [clipFloat64NDArrayImpl, hdom] at happly
          split_ifs at happly with hg
          · simp only [Prod.mk.injEq] at happly
            obtain ⟨hw, _⟩ := happly; cases hw
            have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
            let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
            have hv : (env.lookup .here).value = .float64 raw :=
              RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
                rw [hdtc, hdom]; rfl)
            unfold PrivNDArray.SizeValid at hsz ⊢
            rw [hv] at hsz
            simp only [RawNDArrayValue.recordsAlongBottom_float64] at hsz
            show recordsCappedBy (env.lookup .here).maxRecords
              ((RawNDArrayValue.float64 (RawNDArray.clipFloat _ _ raw)).recordsAlongBottom
                (env.lookup .here).pshape)
            rw [clipFloat_liftMap, liftMapFloat64_recordsAlongBottom]
            exact recordsCappedBy_of_length_eq hsz (by simp)
          · simp at happly
      | int64 _ _ _ => simp [clipFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [clipFloat64NDArrayImpl, hdom] at happly
    · -- provenance
      cases hdom : (env.lookup .here).domain with
      | float64 fin linf l1 l2 =>
          simp only [clipFloat64NDArrayImpl, hdom] at happly
          split_ifs at happly with hg
          · simp only [Prod.mk.injEq] at happly
            obtain ⟨hw, _⟩ := happly; cases hw
            simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
          · simp at happly
      | int64 _ _ _ => simp [clipFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [clipFloat64NDArrayImpl, hdom] at happly
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    obtain ⟨hps, _, hd, _, _⟩ := hctrl.lookup .here
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hlo : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    have hhi : (env.lookup (.there (.there .here)) : Float)
        = env'.lookup (.there (.there .here)) :=
      hctrl.lookup (.there (.there .here))
    dsimp only [clipFloat64NDArrayImpl, RuleImpl] at happly₁ happly₂
    rw [← hlo, ← hhi] at happly₂
    cases hdom : (env.lookup .here).domain with
    | float64 fin linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 fin linf l1 l2 := by
          rw [← hd]; exact hdom
        simp only [hdom, hdom'] at happly₁ happly₂
        by_cases hg : ClipFloatNDGuard (env.lookup (.there .here))
            (env.lookup (.there (.there .here)))
        · simp only [hg] at happly₁ happly₂
          cases happly₁
          cases happly₂
          obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
          refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
          let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
          let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
          have hv : (env.lookup .here).value = .float64 raw :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc, hdom]; rfl)
          have hv' : (env'.lookup .here).value = .float64 raw' :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc', hdom']; rfl)
          have hval :
              RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (.float64 raw) =
                (env.lookup .here).records.map
                  (env.lookup .here).storage.valueRecord := by
            rw [← hv]
            exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
              (env.lookup .here)
          have hvr :
              (env.lookup .here).storage.valueRecord =
                (env'.lookup .here).storage.valueRecord :=
            PrivNDArrayStorage.valueRecord_eq_of_controlRel
              (PrivNDArray.ControlRel.storage_eq (hctrl.lookup .here))
          have hval' :
              RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (.float64 raw') =
                (env'.lookup .here).records.map
                  (env.lookup .here).storage.valueRecord := by
            have hbase :=
              PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
                (env'.lookup .here)
            rw [← hps, hv'] at hbase
            rw [← hvr] at hbase
            exact hbase
          show lcsDist _ _ ≤ (env.lookup .here).bound
          rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hps.symm,
              hv, hv']
          simp only [RawNDArrayValue.clipFloat]
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [clipFloat_liftMap, clipFloat_liftMap,
              liftMapFloat64_recordsAlongBottom,
              liftMapFloat64_recordsAlongBottom,
              hval, hval', List.map_map, List.map_map]
          exact (lcsDist_map_le _ _ _).trans hdist
        · simp [hg] at happly₁
    | int64 _ _ _ =>
        rw [hdom] at happly₁
        simp at happly₁
    | uint64 _ =>
        rw [hdom] at happly₁
        simp at happly₁
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hctrl := hinv.control
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hctrlH := hctrl.lookup .here
    have hlo : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    have hhi : (env.lookup (.there (.there .here)) : Float)
        = env'.lookup (.there (.there .here)) :=
      hctrl.lookup (.there (.there .here))
    dsimp only [clipFloat64NDArrayImpl, RuleImpl] at h₁ h₂
    rw [← hlo, ← hhi] at h₂
    cases hdom : (env.lookup .here).domain with
    | float64 fin linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 fin linf l1 l2 := by
          rw [← hctrlH.2.2.1]; exact hdom
        simp only [hdom, hdom'] at h₁ h₂
        by_cases hg : ClipFloatNDGuard (env.lookup (.there .here))
            (env.lookup (.there (.there .here)))
        · simp only [hg] at h₁ h₂
          cases h₁
          cases h₂
          let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
          let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
          have hv : (env.lookup .here).value = .float64 raw :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc, hdom]; rfl)
          have hv' : (env'.lookup .here).value = .float64 raw' :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc', hdom']; rfl)
          refine alignPreserved hinv.sourceAlign .here
            .privNDArray .privNDArray
            (fun rec =>
              liftMapFloat64 (fun v =>
                if v < env.lookup (.there .here) then env.lookup (.there .here)
                else if env.lookup (.there (.there .here)) < v
                then env.lookup (.there (.there .here)) else v)
              ((env.lookup .here).storage.valueRecord rec))
            rfl rfl ?_hcr ?_hcr'
            (Nat.le_refl _) rfl
            (fun xs ys => lcsDist_map_le _ _ _)
            (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
              simp [RecordMetricSpec.UserMapCoherentOn])
            (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
              simp [RecordMetricSpec.UserMetadataCoherent])
            hmono trivial
          case _hcr =>
            have hval :
                RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                  (.float64 raw) =
                  (env.lookup .here).records.map
                    (env.lookup .here).storage.valueRecord := by
              rw [← hv]
              exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
                (env.lookup .here)
            simp only [PrivNDArray.records, PrivNDArrayStorage.records]
            rw [hv]
            simp only [RawNDArrayValue.clipFloat]
            rw [clipFloat_liftMap, liftMapFloat64_recordsAlongBottom,
                hval, List.map_map]
            rfl
          case _hcr' =>
            have hvr :
                (env.lookup .here).storage.valueRecord =
                  (env'.lookup .here).storage.valueRecord :=
              PrivNDArrayStorage.valueRecord_eq_of_controlRel
                (PrivNDArray.ControlRel.storage_eq hctrlH)
            have hval' :
                RawNDArrayValue.recordsAlongBottom (env'.lookup .here).pshape
                  (.float64 raw') =
                  (env'.lookup .here).records.map
                    (env.lookup .here).storage.valueRecord := by
              have hbase :=
                PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
                  (env'.lookup .here)
              rw [hv'] at hbase
              rw [← hvr] at hbase
              exact hbase
            simp only [PrivNDArray.records, PrivNDArrayStorage.records]
            rw [hv']
            simp only [RawNDArrayValue.clipFloat]
            rw [clipFloat_liftMap, liftMapFloat64_recordsAlongBottom,
                hval', List.map_map]
            rfl
        · simp [hg] at h₁
    | int64 _ _ _ =>
        rw [hdom] at h₁
        simp at h₁
    | uint64 _ =>
        rw [hdom] at h₁
        simp at h₁)

/-- `clipInt64Cells` as a `liftMapInt64` cell map (records bridge). -/
theorem clipInt64Cells_liftMap (lo hi : Int64) (x : RawNDArray Int64) :
    RawNDArrayValue.int64 (RawNDArray.clipInt64Cells lo hi x)
      = liftMapInt64
          (fun n => if n < lo then lo else if hi < n then hi else n)
          (.int64 x) := rfl

def clipInt64NDArrayRuleSound :
    RuleSoundness clipInt64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    cases hv : (env.lookup .here).value with
    | int64 raw =>
        simp only [clipInt64NDArrayImpl, hv]
        split_ifs <;> rfl
    | float64 _ => simp [clipInt64NDArrayImpl, hv]
    | uint64 _ => simp [clipInt64NDArrayImpl, hv])
  control_sound := control_sound_same_counter (by
    intro env c
    cases hv : (env.lookup .here).value with
    | int64 raw =>
        simp only [clipInt64NDArrayImpl, hv]
        split_ifs <;> rfl
    | float64 _ => simp [clipInt64NDArrayImpl, hv]
    | uint64 _ => simp [clipInt64NDArrayImpl, hv]) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    obtain ⟨hps, ha, hd, hb, hmr⟩ := hctrl_cs.lookup .here
    have hlo : (env.lookup (.there .here) : Int64) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    have hhi : (env.lookup (.there (.there .here)) : Int64)
        = env'.lookup (.there (.there .here)) :=
      hctrl_cs.lookup (.there (.there .here))
    have hdt : (env.lookup .here).value.dtype = (env'.lookup .here).value.dtype :=
      PrivNDArray.value_dtype_eq_of_domain_eq hd
        (ctx.valid.metadata .here) (ctx.valid'.metadata .here)
    show ResultControlRel _ (clipInt64NDArrayImpl env c).1 (clipInt64NDArrayImpl env' c).1
    dsimp only [clipInt64NDArrayImpl, RuleImpl]
    rw [← hlo, ← hhi]
    cases hv : (env.lookup .here).value with
    | int64 raw =>
        cases hv' : (env'.lookup .here).value with
        | int64 raw' =>
            split_ifs with hg
            · exact ⟨hps, ha, rfl, hb, hmr.1, trivial⟩
            · simp [ResultControlRel]
        | float64 _ =>
            rw [hv, hv'] at hdt
            simp [RawNDArrayValue.dtype] at hdt
        | uint64 _ =>
            rw [hv, hv'] at hdt
            simp [RawNDArrayValue.dtype] at hdt
    | float64 _ =>
        cases hv' : (env'.lookup .here).value with
        | int64 _ =>
            rw [hv, hv'] at hdt
            simp [RawNDArrayValue.dtype] at hdt
        | float64 _ => simp [ResultControlRel]
        | uint64 _ =>
            rw [hv, hv'] at hdt
            simp [RawNDArrayValue.dtype] at hdt
    | uint64 _ =>
        cases hv' : (env'.lookup .here).value with
        | int64 _ =>
            rw [hv, hv'] at hdt
            simp [RawNDArrayValue.dtype] at hdt
        | float64 _ =>
            rw [hv, hv'] at hdt
            simp [RawNDArrayValue.dtype] at hdt
        | uint64 _ => simp [ResultControlRel]
    )
  metadata_sound := by
    intro env w c c' envVal happly
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- shape
      have ⟨hvalid, hsh, hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hv : (env.lookup .here).value with
      | int64 raw =>
          rw [hv] at hvalid hsh
          simp only [clipInt64NDArrayImpl, hv] at happly
          split_ifs at happly with hg
          · simp only [Prod.mk.injEq] at happly
            obtain ⟨hw, _⟩ := happly; cases hw
            refine ⟨?_, ?_, hone, rfl⟩
            · show (RawNDArrayValue.int64 _).Valid
              rw [clipInt64Cells_liftMap]
              exact RawNDArray.map_valid hvalid
            · show shapeValid (env.lookup .here).pshape (RawNDArrayValue.int64 _).shape
              rw [clipInt64Cells_liftMap]
              exact hsh
          · simp at happly
      | float64 _ => simp [clipInt64NDArrayImpl, hv] at happly
      | uint64 _ => simp [clipInt64NDArrayImpl, hv] at happly
    · -- domain: proven linf from the per-cell clamp
      cases hv : (env.lookup .here).value with
      | int64 raw =>
          simp only [clipInt64NDArrayImpl, hv] at happly
          split_ifs at happly with hg
          · simp only [Prod.mk.injEq] at happly
            obtain ⟨hw, _⟩ := happly; cases hw
            intro rec hrec
            change rec ∈ (RawNDArrayValue.int64
                (RawNDArray.clipInt64Cells (env.lookup (.there .here))
                  (env.lookup (.there (.there .here))) raw)).recordsAlongBottom
                (env.lookup .here).pshape at hrec
            rw [clipInt64Cells_liftMap, liftMapInt64_recordsAlongBottom] at hrec
            obtain ⟨rec₀, hrec₀, rfl⟩ := List.mem_map.mp hrec
            cases rec₀ with
            | float64 _ | uint64 _ =>
                -- Impossible arms: records from the int64 branch are
                -- wrapped by `recordsAlongBottom_int64`.
                rw [RawNDArrayValue.recordsAlongBottom_int64] at hrec₀
                obtain ⟨_, _, h⟩ := List.mem_map.mp hrec₀
                cases h
            | int64 r₀ =>
                show NDArrayDomain.checkRawRecord
                  (.int64 (some (max (env.lookup (.there .here)).toInt.natAbs
                    (env.lookup (.there (.there .here))).toInt.natAbs)) none none)
                  (.int64 (r₀.map _))
                simp only [NDArrayDomain.checkRawRecord, Option.some.injEq]
                refine ⟨?_, ?_, ?_⟩
                · intro B hB
                  subst hB
                  intro cc hcc
                  obtain ⟨vv, _, rfl⟩ := List.mem_map.mp hcc
                  exact SeriesPrim.clipInt64_cell_natAbs_le hg
                · intro C' h
                  cases h
                · intro C' h
                  cases h
          · simp at happly
      | float64 _ => simp [clipInt64NDArrayImpl, hv] at happly
      | uint64 _ => simp [clipInt64NDArrayImpl, hv] at happly
    · -- size: clipInt64Cells preserves shape
      cases hv : (env.lookup .here).value with
      | int64 raw =>
          simp only [clipInt64NDArrayImpl, hv] at happly
          split_ifs at happly with hg
          · simp only [Prod.mk.injEq] at happly
            obtain ⟨hw, _⟩ := happly; cases hw
            have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
            simp only [PrivNDArray.SizeValid, hv,
                       RawNDArrayValue.recordsAlongBottom_int64] at hsz
            show recordsCappedBy (env.lookup .here).maxRecords
              ((RawNDArrayValue.int64 (RawNDArray.clipInt64Cells _ _ raw)).recordsAlongBottom
                (env.lookup .here).pshape)
            rw [clipInt64Cells_liftMap, liftMapInt64_recordsAlongBottom]
            exact recordsCappedBy_of_length_eq hsz (by simp)
          · simp at happly
      | float64 _ => simp [clipInt64NDArrayImpl, hv] at happly
      | uint64 _ => simp [clipInt64NDArrayImpl, hv] at happly
    · -- provenance
      cases hv : (env.lookup .here).value with
      | int64 raw =>
          simp only [clipInt64NDArrayImpl, hv] at happly
          split_ifs at happly with hg
          · simp only [Prod.mk.injEq] at happly
            obtain ⟨hw, _⟩ := happly; cases hw
            simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
          · simp at happly
      | float64 _ => simp [clipInt64NDArrayImpl, hv] at happly
      | uint64 _ => simp [clipInt64NDArrayImpl, hv] at happly
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    obtain ⟨hps, _, _, _, _⟩ := hctrl.lookup .here
    have hlo : (env.lookup (.there .here) : Int64) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    have hhi : (env.lookup (.there (.there .here)) : Int64)
        = env'.lookup (.there (.there .here)) :=
      hctrl.lookup (.there (.there .here))
    dsimp only [clipInt64NDArrayImpl, RuleImpl] at happly₁ happly₂
    rw [← hlo, ← hhi] at happly₂
    cases hv : (env.lookup .here).value with
    | int64 raw =>
        cases hv' : (env'.lookup .here).value with
        | int64 raw' =>
            simp only [hv] at happly₁
            simp only [hv'] at happly₂
            split_ifs at happly₁ happly₂ with hg
            · simp only [Prod.mk.injEq] at happly₁ happly₂
              obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
              cases hw; cases hw'
              obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
              have hrec :
                  (env.lookup .here).records =
                    RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                      (env.lookup .here).value :=
                PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
                  (env.lookup .here) (by rw [hv]; rfl)
              have hrec' :
                  (env'.lookup .here).records =
                    RawNDArrayValue.recordsAlongBottom (env'.lookup .here).pshape
                      (env'.lookup .here).value :=
                PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
                  (env'.lookup .here) (by rw [hv']; rfl)
              rw [hrec, hrec'] at hdist
              rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hps.symm]
                at hdist
              refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
              show lcsDist
                ((RawNDArrayValue.int64 (RawNDArray.clipInt64Cells
                    (env.lookup (.there .here))
                    (env.lookup (.there (.there .here))) raw)).recordsAlongBottom
                  (env.lookup .here).pshape)
                ((RawNDArrayValue.int64 (RawNDArray.clipInt64Cells
                    (env.lookup (.there .here))
                    (env.lookup (.there (.there .here))) raw')).recordsAlongBottom
                  (env'.lookup .here).pshape)
                ≤ (env.lookup .here).bound
              rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hps.symm,
                  clipInt64Cells_liftMap, clipInt64Cells_liftMap,
                  liftMapInt64_recordsAlongBottom,
                  liftMapInt64_recordsAlongBottom,
                  show (RawNDArrayValue.int64 raw) = (env.lookup .here).value from hv.symm,
                  show (RawNDArrayValue.int64 raw') = (env'.lookup .here).value from hv'.symm]
              exact (lcsDist_map_le _ _ _).trans hdist
            · simp at happly₁
        | float64 _ =>
            simp [hv'] at happly₂
        | uint64 _ =>
            simp [hv'] at happly₂
    | float64 _ =>
        simp [hv] at happly₁
    | uint64 _ =>
        simp [hv] at happly₁
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hctrl := hinv.control
    have hlo : (env.lookup (.there .here) : Int64) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    have hhi : (env.lookup (.there (.there .here)) : Int64)
        = env'.lookup (.there (.there .here)) :=
      hctrl.lookup (.there (.there .here))
    dsimp only [clipInt64NDArrayImpl, RuleImpl] at h₁ h₂
    rw [← hlo, ← hhi] at h₂
    cases hv : (env.lookup .here).value with
    | int64 raw =>
        cases hv' : (env'.lookup .here).value with
        | int64 raw' =>
            simp only [hv] at h₁
            simp only [hv'] at h₂
            split_ifs at h₁ h₂ with hg
            · simp only [Prod.mk.injEq] at h₁ h₂
              obtain ⟨hw, hc⟩ := h₁; obtain ⟨hw', hc'⟩ := h₂
              cases hw; cases hc; cases hw'; cases hc'
              refine alignPreserved hinv.sourceAlign .here
                .privNDArray .privNDArray
                (liftMapInt64 (fun n =>
                  if n < env.lookup (.there .here) then env.lookup (.there .here)
                  else if env.lookup (.there (.there .here)) < n
                  then env.lookup (.there (.there .here)) else n))
                rfl rfl ?_hcr ?_hcr'
                (Nat.le_refl _) rfl
                (fun xs ys => lcsDist_map_le _ _ _)
                (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
                  simp [RecordMetricSpec.UserMapCoherentOn])
                (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
                  simp [RecordMetricSpec.UserMetadataCoherent])
                hmono trivial
              case _hcr =>
                have hrec :
                    (env.lookup .here).records =
                      RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                        (env.lookup .here).value :=
                  PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
                    (env.lookup .here) (by rw [hv]; rfl)
                rw [hv] at hrec
                change RawNDArrayValue.recordsAlongBottom
                    (env.lookup .here).pshape
                    (RawNDArrayValue.int64
                      (RawNDArray.clipInt64Cells (env.lookup (.there .here))
                        (env.lookup (.there (.there .here))) raw)) =
                  (env.lookup .here).records.map
                    (liftMapInt64 (fun n =>
                      if n < env.lookup (.there .here) then env.lookup (.there .here)
                      else if env.lookup (.there (.there .here)) < n
                      then env.lookup (.there (.there .here)) else n))
                rw [clipInt64Cells_liftMap]
                rw [liftMapInt64_recordsAlongBottom, ← hrec]
              case _hcr' =>
                have hrec' :
                    (env'.lookup .here).records =
                      RawNDArrayValue.recordsAlongBottom (env'.lookup .here).pshape
                        (env'.lookup .here).value :=
                  PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
                    (env'.lookup .here) (by rw [hv']; rfl)
                rw [hv'] at hrec'
                change RawNDArrayValue.recordsAlongBottom
                    (env'.lookup .here).pshape
                    (RawNDArrayValue.int64
                      (RawNDArray.clipInt64Cells (env.lookup (.there .here))
                        (env.lookup (.there (.there .here))) raw')) =
                  (env'.lookup .here).records.map
                    (liftMapInt64 (fun n =>
                      if n < env.lookup (.there .here) then env.lookup (.there .here)
                      else if env.lookup (.there (.there .here)) < n
                      then env.lookup (.there (.there .here)) else n))
                rw [clipInt64Cells_liftMap]
                rw [liftMapInt64_recordsAlongBottom, ← hrec']
            · simp at h₁
        | float64 _ =>
            simp [hv'] at h₂
        | uint64 _ =>
            simp [hv'] at h₂
    | float64 _ =>
        simp [hv] at h₁
    | uint64 _ =>
        simp [hv] at h₁)

theorem clipValueInt64NDArrayImpl_eq_clipInt64NDArrayImpl
    {env : Env [.privNDArray, .pub Int64, .pub Int64]} {c : Nat}
    (hvalid : EnvMetadataValid env) :
    clipValueInt64NDArrayImpl env c = clipInt64NDArrayImpl env c := by
  have ⟨_, _, _, hdtc⟩ := (hvalid.metadata (ty := .privNDArray) .here).shape
  dsimp only [clipValueInt64NDArrayImpl, clipInt64NDArrayImpl, RuleImpl]
  cases hdom : (env.lookup .here).domain with
  | int64 linf l1 l2 =>
      have hv : (env.lookup .here).value =
          .int64 (env.lookup .here).value.toInt64 :=
        RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 (by
          rw [hdtc, hdom]; rfl)
      rw [hv]
      rfl
  | float64 finite linf l1 l2 =>
      have hv : (env.lookup .here).value =
          .float64 (env.lookup .here).value.toFloat64 :=
        RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
          rw [hdtc, hdom]; rfl)
      rw [hv]
  | uint64 linf =>
      have hv : (env.lookup .here).value =
          .uint64 (env.lookup .here).value.toUInt64 :=
        RawNDArrayValue.eq_uint64_toUInt64_of_dtype_uint64 (by
          rw [hdtc, hdom]; rfl)
      rw [hv]

def clipValueInt64NDArrayRuleSound :
    RuleSoundness clipValueInt64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [clipValueInt64NDArrayImpl, RuleImpl]
    cases (env.lookup .here).domain with
    | int64 _ _ _ => split_ifs <;> rfl
    | float64 _ _ _ _ => rfl
    | uint64 _ => rfl)
  control_sound := by
    intro env env' c ctx
    have hvalid := ctx.valid
    have hvalid' := ctx.valid'
    rw [clipValueInt64NDArrayImpl_eq_clipInt64NDArrayImpl hvalid,
      clipValueInt64NDArrayImpl_eq_clipInt64NDArrayImpl hvalid']
    exact clipInt64NDArrayRuleSound.control_sound {
      control := ctx.control
      valid := hvalid
      valid' := hvalid'
    }
  metadata_sound := by
    intro env w c c' envVal happly
    rw [clipValueInt64NDArrayImpl_eq_clipInt64NDArrayImpl envVal] at happly
    exact clipInt64NDArrayRuleSound.metadata_sound envVal happly
  bound_sound := by
    intro env env' w w' c c' hinv happly happly' hctrl_out
    have hvalid := hinv.valid
    have hvalid' := hinv.valid'
    rw [clipValueInt64NDArrayImpl_eq_clipInt64NDArrayImpl hvalid] at happly
    rw [clipValueInt64NDArrayImpl_eq_clipInt64NDArrayImpl hvalid'] at happly'
    exact clipInt64NDArrayRuleSound.bound_sound hinv happly happly' hctrl_out
  align_sound := by
    intro env env' w w' c c' hinv happly happly' hctrl_out hmono
    have hvalid := hinv.valid
    have hvalid' := hinv.valid'
    rw [clipValueInt64NDArrayImpl_eq_clipInt64NDArrayImpl hvalid] at happly
    rw [clipValueInt64NDArrayImpl_eq_clipInt64NDArrayImpl hvalid'] at happly'
    exact clipInt64NDArrayRuleSound.align_sound hinv happly happly' hctrl_out hmono

theorem mulConstFloat_liftMap (a : Float) (x : RawNDArray Float) :
    RawNDArrayValue.float64 (RawNDArray.mulConstFloat a x)
      = liftMapFloat64 (fun v => v * a) (.float64 x) := rfl

def mulConstFloat64NDArrayRuleSound :
    RuleSoundness mulConstFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    cases hdom : (env.lookup .here).domain <;>
      simp [mulConstFloat64NDArrayImpl, hdom])
  control_sound := control_sound_same_counter (by
    intro env c
    cases hdom : (env.lookup .here).domain <;>
      simp [mulConstFloat64NDArrayImpl, hdom]) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    obtain ⟨hps, ha, hd, hb, hmr⟩ := hctrl_cs.lookup .here
    have hA : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    show ResultControlRel _ (mulConstFloat64NDArrayImpl env c).1
      (mulConstFloat64NDArrayImpl env' c).1
    dsimp only [mulConstFloat64NDArrayImpl, RuleImpl]
    rw [← hA]
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        exact ⟨hps, ha, rfl, hb, hmr.1, trivial⟩
    | int64 linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    | uint64 linf =>
        have hdom' : (env'.lookup .here).domain = .uint64 linf := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    )
  metadata_sound := by
    intro env w c c' envVal happly
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- shape
      have ⟨hvalid, hsh, hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [mulConstFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          have hv : (env.lookup .here).value =
              .float64 (env.lookup .here).value.toFloat64 :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc, hdom]; rfl)
          rw [hv] at hvalid
          refine ⟨?_, ?_, hone, ?_⟩
          · rw [hv]
            exact RawNDArray.map_valid hvalid
          · rw [RawNDArrayValue.mulConstFloat_shape_of_dtype _ _ (by rw [hdtc, hdom]; rfl)]
            exact hsh
          · rw [RawNDArrayValue.mulConstFloat_dtype]
            rfl
      | int64 _ _ _ => simp [mulConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [mulConstFloat64NDArrayImpl, hdom] at happly
    · -- domain: claim-free output
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [mulConstFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          intro rec hrec
          exact NDArrayDomain.checkRawRecord_top_float64
            (RawNDArrayValue.recordsAlongBottom_dtype _ _ rec hrec)
      | int64 _ _ _ => simp [mulConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [mulConstFloat64NDArrayImpl, hdom] at happly
    · -- size: mulConstFloat preserves shape
      have ⟨_, hsh, _, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [mulConstFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
          have hv : (env.lookup .here).value =
              .float64 (env.lookup .here).value.toFloat64 :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc, hdom]; rfl)
          unfold PrivNDArray.SizeValid at hsz ⊢
          exact recordsCappedBy_of_length_eq hsz (by
            rw [hv]
            dsimp [PrivNDArray.records, PrivNDArrayStorage.records]
            change
              (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (RawNDArrayValue.float64
                  (RawNDArray.mulConstFloat (env.lookup (.there .here))
                    (env.lookup .here).value.toFloat64))).length =
              (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (RawNDArrayValue.float64 (env.lookup .here).value.toFloat64)).length
            rw [mulConstFloat_liftMap, liftMapFloat64_recordsAlongBottom]
            simp)
      | int64 _ _ _ => simp [mulConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [mulConstFloat64NDArrayImpl, hdom] at happly
    · -- provenance
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [mulConstFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
      | int64 _ _ _ => simp [mulConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [mulConstFloat64NDArrayImpl, hdom] at happly
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    obtain ⟨hps, _, hd, _, _⟩ := hctrl.lookup .here
    have hA : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [mulConstFloat64NDArrayImpl, RuleImpl] at happly₁ happly₂
    rw [← hA] at happly₂
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hd]; exact hdom
        simp only [hdom, hdom', Prod.mk.injEq] at happly₁ happly₂
        obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
        cases hw; cases hw'
        obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
        refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
        let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
        let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
        have hv : (env.lookup .here).value = .float64 raw :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc, hdom]; rfl)
        have hv' : (env'.lookup .here).value = .float64 raw' :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc', hdom']; rfl)
        have hval :
            RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
              (.float64 raw) =
              (env.lookup .here).records.map
                (env.lookup .here).storage.valueRecord := by
          rw [← hv]
          exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
            (env.lookup .here)
        have hvr :
            (env.lookup .here).storage.valueRecord =
              (env'.lookup .here).storage.valueRecord :=
          PrivNDArrayStorage.valueRecord_eq_of_controlRel
            (PrivNDArray.ControlRel.storage_eq (hctrl.lookup .here))
        have hval' :
            RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
              (.float64 raw') =
              (env'.lookup .here).records.map
                (env.lookup .here).storage.valueRecord := by
          have hbase :=
            PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
              (env'.lookup .here)
          rw [← hps, hv'] at hbase
          rw [← hvr] at hbase
          exact hbase
        show lcsDist _ _ ≤ (env.lookup .here).bound
        rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hps.symm,
            hv, hv']
        simp only [RawNDArrayValue.mulConstFloat]
        simp only [PrivNDArray.records, PrivNDArrayStorage.records]
        rw [mulConstFloat_liftMap, mulConstFloat_liftMap,
            liftMapFloat64_recordsAlongBottom,
            liftMapFloat64_recordsAlongBottom,
            hval, hval', List.map_map, List.map_map]
        exact (lcsDist_map_le _ _ _).trans hdist
    | int64 _ _ _ =>
        simp [hdom] at happly₁
    | uint64 _ =>
        simp [hdom] at happly₁
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hctrl := hinv.control
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hctrlH := hctrl.lookup .here
    have hA : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [mulConstFloat64NDArrayImpl, RuleImpl] at h₁ h₂
    rw [← hA] at h₂
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hctrlH.2.2.1]; exact hdom
        simp only [hdom, hdom', Prod.mk.injEq] at h₁ h₂
        obtain ⟨hw, hc⟩ := h₁; obtain ⟨hw', hc'⟩ := h₂
        cases hw; cases hc; cases hw'; cases hc'
        let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
        let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
        have hv : (env.lookup .here).value = .float64 raw :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc, hdom]; rfl)
        have hv' : (env'.lookup .here).value = .float64 raw' :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc', hdom']; rfl)
        refine alignPreserved hinv.sourceAlign .here
          .privNDArray .privNDArray
          (fun rec =>
            liftMapFloat64 (fun v => v * env.lookup (.there .here))
              ((env.lookup .here).storage.valueRecord rec))
          rfl rfl ?_hcr ?_hcr'
          (Nat.le_refl _) rfl
          (fun xs ys => lcsDist_map_le _ _ _)
          (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
            simp [RecordMetricSpec.UserMapCoherentOn])
          (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
            simp [RecordMetricSpec.UserMetadataCoherent])
          hmono trivial
        case _hcr =>
          have hval :
              RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (.float64 raw) =
                (env.lookup .here).records.map
                  (env.lookup .here).storage.valueRecord := by
            rw [← hv]
            exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
              (env.lookup .here)
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [hv]
          simp only [RawNDArrayValue.mulConstFloat]
          rw [mulConstFloat_liftMap, liftMapFloat64_recordsAlongBottom,
              hval, List.map_map]
          rfl
        case _hcr' =>
          have hvr :
              (env.lookup .here).storage.valueRecord =
                (env'.lookup .here).storage.valueRecord :=
            PrivNDArrayStorage.valueRecord_eq_of_controlRel
              (PrivNDArray.ControlRel.storage_eq hctrlH)
          have hval' :
              RawNDArrayValue.recordsAlongBottom (env'.lookup .here).pshape
                (.float64 raw') =
                (env'.lookup .here).records.map
                  (env.lookup .here).storage.valueRecord := by
            have hbase :=
              PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
                (env'.lookup .here)
            rw [hv'] at hbase
            rw [← hvr] at hbase
            exact hbase
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [hv']
          simp only [RawNDArrayValue.mulConstFloat]
          rw [mulConstFloat_liftMap, liftMapFloat64_recordsAlongBottom,
              hval', List.map_map]
          rfl
    | int64 _ _ _ =>
        simp [hdom] at h₁
    | uint64 _ =>
        simp [hdom] at h₁)

theorem RawNDArray.sanitizeFloat_eq_map (a : Float) (x : RawNDArray Float) :
    RawNDArray.sanitizeFloat a x =
      x.map (fun v => if v.isFinite then v else a) := by
  cases x with
  | mk shape data =>
      simp [RawNDArray.sanitizeFloat, RawNDArray.whereFloatConstElse,
        RawNDArray.isFiniteFloat, RawNDArray.map]
      induction data with
      | nil => simp
      | cons hd tl ih => simp [ih]

theorem sanitizeFloat_liftMap (a : Float) (x : RawNDArray Float) :
    RawNDArrayValue.float64 (RawNDArray.sanitizeFloat a x)
      = liftMapFloat64 (fun v => if v.isFinite then v else a) (.float64 x) := by
  rw [RawNDArray.sanitizeFloat_eq_map]

def sanitizeFloat64NDArrayRuleSound :
    RuleSoundness sanitizeFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    cases hdom : (env.lookup .here).domain <;>
      simp [sanitizeFloat64NDArrayImpl, hdom] ;
      split_ifs <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env c
    cases hdom : (env.lookup .here).domain <;>
      simp [sanitizeFloat64NDArrayImpl, hdom] ;
      split_ifs <;> rfl) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    obtain ⟨hps, ha, hd, hb, hmr⟩ := hctrl_cs.lookup .here
    have hA : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    show ResultControlRel _ (sanitizeFloat64NDArrayImpl env c).1
      (sanitizeFloat64NDArrayImpl env' c).1
    dsimp only [sanitizeFloat64NDArrayImpl, RuleImpl]
    rw [← hA]
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        split_ifs with hg
        · exact ⟨hps, ha, rfl, hb, hmr.1, trivial⟩
        · simp [ResultControlRel]
    | int64 linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    | uint64 linf =>
        have hdom' : (env'.lookup .here).domain = .uint64 linf := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    )
  metadata_sound := by
    intro env w c c' envVal happly
    refine { shape := ?_, domain := ?_, size := ?_, provenance := ?_ }
    · -- shape
      have ⟨hvalid, hsh, hone, hdtc⟩ :=
        (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [sanitizeFloat64NDArrayImpl, hdom] at happly
          split_ifs at happly with hg
          · simp only [Prod.mk.injEq] at happly
            obtain ⟨hw, _⟩ := happly; cases hw
            have hv : (env.lookup .here).value =
                .float64 (env.lookup .here).value.toFloat64 :=
              RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
                rw [hdtc, hdom]; rfl)
            rw [hv] at hvalid
            refine ⟨?_, ?_, hone, ?_⟩
            · rw [hv]
              exact RawNDArray.sanitizeFloat_valid hvalid
            · rw [RawNDArrayValue.sanitizeFloat_shape_of_dtype _ _ (by
                rw [hdtc, hdom]; rfl)]
              exact hsh
            · rw [RawNDArrayValue.sanitizeFloat_dtype]
              rfl
          · simp at happly
      | int64 _ _ _ => simp [sanitizeFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [sanitizeFloat64NDArrayImpl, hdom] at happly
    · -- domain: output cells are finite; norm fields remain declarations.
      have ⟨_, _, _, hdtc⟩ :=
        (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [sanitizeFloat64NDArrayImpl, hdom] at happly
          split_ifs at happly with hg
          · simp only [Prod.mk.injEq] at happly
            obtain ⟨hw, _⟩ := happly; cases hw
            let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
            have hv : (env.lookup .here).value = .float64 raw :=
              RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
                rw [hdtc, hdom]; rfl)
            have hfinA : (env.lookup (.there .here) : Float).isFinite = true := by
              simpa using hg
            intro rec hrec
            rw [hv] at hrec
            change rec ∈ (RawNDArrayValue.float64
                (RawNDArray.sanitizeFloat (env.lookup (.there .here)) raw)).recordsAlongBottom
                (env.lookup .here).pshape at hrec
            rw [sanitizeFloat_liftMap, liftMapFloat64_recordsAlongBottom] at hrec
            obtain ⟨rec₀, hrec₀, rfl⟩ := List.mem_map.mp hrec
            have hrec₀_dtype : rec₀.dtype = .float64 :=
              RawNDArrayValue.recordsAlongBottom_dtype
                (env.lookup .here).pshape
                (RawNDArrayValue.float64 raw) rec₀ hrec₀
            cases rec₀ with
            | int64 _ => simp [RawNDArrayValue.dtype] at hrec₀_dtype
            | uint64 _ => simp [RawNDArrayValue.dtype] at hrec₀_dtype
            | float64 r₀ =>
                show NDArrayDomain.checkRawRecord
                  (.float64 true linf l1 l2)
                  (.float64 (r₀.map (fun v => if v.isFinite then v else env.lookup (.there .here))))
                intro _hf cc hcc
                obtain ⟨vv, hvv, rfl⟩ := List.mem_map.mp hcc
                by_cases hvfin : vv.isFinite = true
                · simp [hvfin]
                · simp [hvfin, hfinA]
          · simp at happly
      | int64 _ _ _ => simp [sanitizeFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [sanitizeFloat64NDArrayImpl, hdom] at happly
    · -- size: sanitizeFloat preserves shape
      have ⟨_, _, _, hdtc⟩ :=
        (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [sanitizeFloat64NDArrayImpl, hdom] at happly
          split_ifs at happly with hg
          · simp only [Prod.mk.injEq] at happly
            obtain ⟨hw, _⟩ := happly; cases hw
            have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
            have hv : (env.lookup .here).value =
                .float64 (env.lookup .here).value.toFloat64 :=
              RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
                rw [hdtc, hdom]; rfl)
            unfold PrivNDArray.SizeValid at hsz ⊢
            exact recordsCappedBy_of_length_eq hsz (by
              rw [hv]
              change
                (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                  (RawNDArrayValue.float64
                    (RawNDArray.sanitizeFloat (env.lookup (.there .here))
                      (env.lookup .here).value.toFloat64))).length =
                (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                  (RawNDArrayValue.float64 (env.lookup .here).value.toFloat64)).length
              rw [sanitizeFloat_liftMap, liftMapFloat64_recordsAlongBottom]
              simp)
          · simp at happly
      | int64 _ _ _ => simp [sanitizeFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [sanitizeFloat64NDArrayImpl, hdom] at happly
    · -- provenance: arbitrary finite repair is not lattice-preserving.
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [sanitizeFloat64NDArrayImpl, hdom] at happly
          split_ifs at happly with hg
          · simp only [Prod.mk.injEq] at happly
            obtain ⟨hw, _⟩ := happly; cases hw
            simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
          · simp at happly
      | int64 _ _ _ => simp [sanitizeFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [sanitizeFloat64NDArrayImpl, hdom] at happly
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    obtain ⟨hps, _, hd, _, _⟩ := hctrl.lookup .here
    have hA : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [sanitizeFloat64NDArrayImpl, RuleImpl] at happly₁ happly₂
    rw [← hA] at happly₂
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hd]; exact hdom
        simp only [hdom, hdom'] at happly₁ happly₂
        by_cases hg : Float.isFinite (env.lookup (.there .here))
        · simp only [hg] at happly₁ happly₂
          cases happly₁
          cases happly₂
          obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
          refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
          let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
          let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
          have hv : (env.lookup .here).value = .float64 raw :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc, hdom]; rfl)
          have hv' : (env'.lookup .here).value = .float64 raw' :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc', hdom']; rfl)
          have hval :
              RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (.float64 raw) =
                (env.lookup .here).records.map
                  (env.lookup .here).storage.valueRecord := by
            rw [← hv]
            exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
              (env.lookup .here)
          have hvr :
              (env.lookup .here).storage.valueRecord =
                (env'.lookup .here).storage.valueRecord :=
            PrivNDArrayStorage.valueRecord_eq_of_controlRel
              (PrivNDArray.ControlRel.storage_eq (hctrl.lookup .here))
          have hval' :
              RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (.float64 raw') =
                (env'.lookup .here).records.map
                  (env.lookup .here).storage.valueRecord := by
            have hbase :=
              PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
                (env'.lookup .here)
            rw [← hps, hv'] at hbase
            rw [← hvr] at hbase
            exact hbase
          show lcsDist _ _ ≤ (env.lookup .here).bound
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hps.symm,
              hv, hv']
          simp only [RawNDArrayValue.sanitizeFloat]
          rw [sanitizeFloat_liftMap, sanitizeFloat_liftMap,
              liftMapFloat64_recordsAlongBottom,
              liftMapFloat64_recordsAlongBottom,
              hval, hval', List.map_map, List.map_map]
          exact (lcsDist_map_le _ _ _).trans hdist
        · simp [hg] at happly₁
    | int64 _ _ _ =>
        simp [hdom] at happly₁
    | uint64 _ =>
        simp [hdom] at happly₁
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hctrl := hinv.control
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hctrlH := hctrl.lookup .here
    have hA : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [sanitizeFloat64NDArrayImpl, RuleImpl] at h₁ h₂
    rw [← hA] at h₂
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hctrlH.2.2.1]; exact hdom
        simp only [hdom, hdom'] at h₁ h₂
        by_cases hg : Float.isFinite (env.lookup (.there .here))
        · simp only [hg] at h₁ h₂
          cases h₁
          cases h₂
          let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
          let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
          have hv : (env.lookup .here).value = .float64 raw :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc, hdom]; rfl)
          have hv' : (env'.lookup .here).value = .float64 raw' :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc', hdom']; rfl)
          refine alignPreserved hinv.sourceAlign .here
            .privNDArray .privNDArray
            (fun rec =>
              liftMapFloat64 (fun v =>
                if v.isFinite then v else env.lookup (.there .here))
              ((env.lookup .here).storage.valueRecord rec))
            rfl rfl ?_hcr ?_hcr'
            (Nat.le_refl _) rfl
            (fun xs ys => lcsDist_map_le _ _ _)
            (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
              simp [RecordMetricSpec.UserMapCoherentOn])
            (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
              simp [RecordMetricSpec.UserMetadataCoherent])
            hmono trivial
          case _hcr =>
            have hval :
                RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                  (.float64 raw) =
                  (env.lookup .here).records.map
                    (env.lookup .here).storage.valueRecord := by
              rw [← hv]
              exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
                (env.lookup .here)
            simp only [PrivNDArray.records, PrivNDArrayStorage.records]
            rw [hv]
            simp only [RawNDArrayValue.sanitizeFloat]
            rw [sanitizeFloat_liftMap, liftMapFloat64_recordsAlongBottom,
                hval, List.map_map]
            rfl
          case _hcr' =>
            have hvr :
                (env.lookup .here).storage.valueRecord =
                  (env'.lookup .here).storage.valueRecord :=
              PrivNDArrayStorage.valueRecord_eq_of_controlRel
                (PrivNDArray.ControlRel.storage_eq hctrlH)
            have hval' :
                RawNDArrayValue.recordsAlongBottom (env'.lookup .here).pshape
                  (.float64 raw') =
                  (env'.lookup .here).records.map
                    (env.lookup .here).storage.valueRecord := by
              have hbase :=
                PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
                  (env'.lookup .here)
              rw [hv'] at hbase
              rw [← hvr] at hbase
              exact hbase
            simp only [PrivNDArray.records, PrivNDArrayStorage.records]
            rw [hv']
            simp only [RawNDArrayValue.sanitizeFloat]
            rw [sanitizeFloat_liftMap, liftMapFloat64_recordsAlongBottom,
                hval', List.map_map]
            rfl
        · simp [hg] at h₁
    | int64 _ _ _ =>
        simp [hdom] at h₁
    | uint64 _ =>
        simp [hdom] at h₁)

theorem addConstFloat_liftMap (a : Float) (x : RawNDArray Float) :
    RawNDArrayValue.float64 (RawNDArray.addConstFloat a x)
      = liftMapFloat64 (fun v => v + a) (.float64 x) := rfl

def addConstFloat64NDArrayRuleSound :
    RuleSoundness addConstFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    cases hdom : (env.lookup .here).domain <;>
      simp [addConstFloat64NDArrayImpl, hdom])
  control_sound := control_sound_same_counter (by
    intro env c
    cases hdom : (env.lookup .here).domain <;>
      simp [addConstFloat64NDArrayImpl, hdom]) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    obtain ⟨hps, ha, hd, hb, hmr⟩ := hctrl_cs.lookup .here
    have hA : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    show ResultControlRel _ (addConstFloat64NDArrayImpl env c).1
      (addConstFloat64NDArrayImpl env' c).1
    dsimp only [addConstFloat64NDArrayImpl, RuleImpl]
    rw [← hA]
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        exact ⟨hps, ha, rfl, hb, hmr.1, trivial⟩
    | int64 linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    | uint64 linf =>
        have hdom' : (env'.lookup .here).domain = .uint64 linf := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    )
  metadata_sound := by
    intro env w c c' envVal happly
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- shape
      have ⟨hvalid, hsh, hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [addConstFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          have hv : (env.lookup .here).value =
              .float64 (env.lookup .here).value.toFloat64 :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc, hdom]; rfl)
          rw [hv] at hvalid
          refine ⟨?_, ?_, hone, ?_⟩
          · rw [hv]
            exact RawNDArray.map_valid hvalid
          · rw [RawNDArrayValue.addConstFloat_shape_of_dtype _ _ (by rw [hdtc, hdom]; rfl)]
            exact hsh
          · rw [RawNDArrayValue.addConstFloat_dtype]
            rfl
      | int64 _ _ _ => simp [addConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [addConstFloat64NDArrayImpl, hdom] at happly
    · -- domain: claim-free output
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [addConstFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          intro rec hrec
          exact NDArrayDomain.checkRawRecord_top_float64
            (RawNDArrayValue.recordsAlongBottom_dtype _ _ rec hrec)
      | int64 _ _ _ => simp [addConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [addConstFloat64NDArrayImpl, hdom] at happly
    · -- size: addConstFloat preserves shape
      have ⟨_, hsh, _, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [addConstFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
          have hv : (env.lookup .here).value =
              .float64 (env.lookup .here).value.toFloat64 :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc, hdom]; rfl)
          unfold PrivNDArray.SizeValid at hsz ⊢
          exact recordsCappedBy_of_length_eq hsz (by
            rw [hv]
            dsimp [PrivNDArray.records, PrivNDArrayStorage.records]
            change
              (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (RawNDArrayValue.float64
                  (RawNDArray.addConstFloat (env.lookup (.there .here))
                    (env.lookup .here).value.toFloat64))).length =
              (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (RawNDArrayValue.float64 (env.lookup .here).value.toFloat64)).length
            rw [addConstFloat_liftMap, liftMapFloat64_recordsAlongBottom]
            simp)
      | int64 _ _ _ => simp [addConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [addConstFloat64NDArrayImpl, hdom] at happly
    · -- provenance
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [addConstFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
      | int64 _ _ _ => simp [addConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [addConstFloat64NDArrayImpl, hdom] at happly
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    obtain ⟨hps, _, hd, _, _⟩ := hctrl.lookup .here
    have hA : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [addConstFloat64NDArrayImpl, RuleImpl] at happly₁ happly₂
    rw [← hA] at happly₂
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hd]; exact hdom
        simp only [hdom, hdom', Prod.mk.injEq] at happly₁ happly₂
        obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
        cases hw; cases hw'
        obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
        refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
        let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
        let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
        have hv : (env.lookup .here).value = .float64 raw :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc, hdom]; rfl)
        have hv' : (env'.lookup .here).value = .float64 raw' :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc', hdom']; rfl)
        have hval :
            RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
              (.float64 raw) =
              (env.lookup .here).records.map
                (env.lookup .here).storage.valueRecord := by
          rw [← hv]
          exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
            (env.lookup .here)
        have hvr :
            (env.lookup .here).storage.valueRecord =
              (env'.lookup .here).storage.valueRecord :=
          PrivNDArrayStorage.valueRecord_eq_of_controlRel
            (PrivNDArray.ControlRel.storage_eq (hctrl.lookup .here))
        have hval' :
            RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
              (.float64 raw') =
              (env'.lookup .here).records.map
                (env.lookup .here).storage.valueRecord := by
          have hbase :=
            PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
              (env'.lookup .here)
          rw [← hps, hv'] at hbase
          rw [← hvr] at hbase
          exact hbase
        show lcsDist _ _ ≤ (env.lookup .here).bound
        rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hps.symm,
            hv, hv']
        simp only [RawNDArrayValue.addConstFloat]
        simp only [PrivNDArray.records, PrivNDArrayStorage.records]
        rw [addConstFloat_liftMap, addConstFloat_liftMap,
            liftMapFloat64_recordsAlongBottom,
            liftMapFloat64_recordsAlongBottom,
            hval, hval', List.map_map, List.map_map]
        exact (lcsDist_map_le _ _ _).trans hdist
    | int64 _ _ _ =>
        simp [hdom] at happly₁
    | uint64 _ =>
        simp [hdom] at happly₁
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hctrl := hinv.control
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hctrlH := hctrl.lookup .here
    have hA : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [addConstFloat64NDArrayImpl, RuleImpl] at h₁ h₂
    rw [← hA] at h₂
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hctrlH.2.2.1]; exact hdom
        simp only [hdom, hdom', Prod.mk.injEq] at h₁ h₂
        obtain ⟨hw, hc⟩ := h₁; obtain ⟨hw', hc'⟩ := h₂
        cases hw; cases hc; cases hw'; cases hc'
        let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
        let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
        have hv : (env.lookup .here).value = .float64 raw :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc, hdom]; rfl)
        have hv' : (env'.lookup .here).value = .float64 raw' :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc', hdom']; rfl)
        refine alignPreserved hinv.sourceAlign .here
          .privNDArray .privNDArray
          (fun rec =>
            liftMapFloat64 (fun v => v + env.lookup (.there .here))
              ((env.lookup .here).storage.valueRecord rec))
          rfl rfl ?_hcr ?_hcr'
          (Nat.le_refl _) rfl
          (fun xs ys => lcsDist_map_le _ _ _)
          (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
            simp [RecordMetricSpec.UserMapCoherentOn])
          (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
            simp [RecordMetricSpec.UserMetadataCoherent])
          hmono trivial
        case _hcr =>
          have hval :
              RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (.float64 raw) =
                (env.lookup .here).records.map
                  (env.lookup .here).storage.valueRecord := by
            rw [← hv]
            exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
              (env.lookup .here)
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [hv]
          simp only [RawNDArrayValue.addConstFloat]
          rw [addConstFloat_liftMap, liftMapFloat64_recordsAlongBottom,
              hval, List.map_map]
          rfl
        case _hcr' =>
          have hvr :
              (env.lookup .here).storage.valueRecord =
                (env'.lookup .here).storage.valueRecord :=
            PrivNDArrayStorage.valueRecord_eq_of_controlRel
              (PrivNDArray.ControlRel.storage_eq hctrlH)
          have hval' :
              RawNDArrayValue.recordsAlongBottom (env'.lookup .here).pshape
                (.float64 raw') =
                (env'.lookup .here).records.map
                  (env.lookup .here).storage.valueRecord := by
            have hbase :=
              PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
                (env'.lookup .here)
            rw [hv'] at hbase
            rw [← hvr] at hbase
            exact hbase
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [hv']
          simp only [RawNDArrayValue.addConstFloat]
          rw [addConstFloat_liftMap, liftMapFloat64_recordsAlongBottom,
              hval', List.map_map]
          rfl
    | int64 _ _ _ =>
        simp [hdom] at h₁
    | uint64 _ =>
        simp [hdom] at h₁)

theorem divConstFloat_liftMap (a : Float) (x : RawNDArray Float) :
    RawNDArrayValue.float64 (RawNDArray.divScalarFloat x a)
      = liftMapFloat64 (fun v => v / a) (.float64 x) := rfl

def divConstFloat64NDArrayRuleSound :
    RuleSoundness divConstFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        simp [divConstFloat64NDArrayImpl, hdom]
        split <;> rfl
    | int64 _ _ _ =>
        simp [divConstFloat64NDArrayImpl, hdom]
    | uint64 _ =>
        simp [divConstFloat64NDArrayImpl, hdom])
  control_sound := control_sound_same_counter (by
    intro env c
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        simp [divConstFloat64NDArrayImpl, hdom]
        split <;> rfl
    | int64 _ _ _ =>
        simp [divConstFloat64NDArrayImpl, hdom]
    | uint64 _ =>
        simp [divConstFloat64NDArrayImpl, hdom]) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    obtain ⟨hps, ha, hd, hb, hmr⟩ := hctrl_cs.lookup .here
    have hA : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    show ResultControlRel _ (divConstFloat64NDArrayImpl env c).1
      (divConstFloat64NDArrayImpl env' c).1
    dsimp only [divConstFloat64NDArrayImpl, RuleImpl]
    rw [← hA]
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        by_cases hguard : DivConstFloatGuard (env.lookup (.there .here)) = true
        · simp [hguard, ResultControlRel, ControlRel, PrivNDArray.ControlRel,
            hps, ha, hb, hmr]
        · simp [hguard, ResultControlRel]
    | int64 linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    | uint64 linf =>
        have hdom' : (env'.lookup .here).domain = .uint64 linf := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    )
  metadata_sound := by
    intro env w c c' envVal happly
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- shape
      have ⟨hvalid, hsh, hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [divConstFloat64NDArrayImpl, hdom] at happly
          by_cases hguard : DivConstFloatGuard (env.lookup (.there .here)) = true
          · simp [hguard] at happly
            obtain ⟨hw, _⟩ := happly; cases hw
            have hv : (env.lookup .here).value =
                .float64 (env.lookup .here).value.toFloat64 :=
              RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
                rw [hdtc, hdom]; rfl)
            rw [hv] at hvalid
            refine ⟨?_, ?_, hone, ?_⟩
            · rw [hv]
              exact RawNDArray.map_valid hvalid
            · rw [RawNDArrayValue.divConstFloat_shape_of_dtype _ _ (by rw [hdtc, hdom]; rfl)]
              exact hsh
            · rw [RawNDArrayValue.divConstFloat_dtype]
              rfl
          · simp [hguard] at happly
      | int64 _ _ _ => simp [divConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [divConstFloat64NDArrayImpl, hdom] at happly
    · -- domain: claim-free output
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [divConstFloat64NDArrayImpl, hdom] at happly
          by_cases hguard : DivConstFloatGuard (env.lookup (.there .here)) = true
          · simp [hguard] at happly
            obtain ⟨hw, _⟩ := happly; cases hw
            intro rec hrec
            exact NDArrayDomain.checkRawRecord_top_float64
              (RawNDArrayValue.recordsAlongBottom_dtype _ _ rec hrec)
          · simp [hguard] at happly
      | int64 _ _ _ => simp [divConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [divConstFloat64NDArrayImpl, hdom] at happly
    · -- size: divConstFloat preserves shape
      have ⟨_, hsh, _, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [divConstFloat64NDArrayImpl, hdom] at happly
          by_cases hguard : DivConstFloatGuard (env.lookup (.there .here)) = true
          · simp [hguard] at happly
            obtain ⟨hw, _⟩ := happly; cases hw
            have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
            have hv : (env.lookup .here).value =
                .float64 (env.lookup .here).value.toFloat64 :=
              RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
                rw [hdtc, hdom]; rfl)
            unfold PrivNDArray.SizeValid at hsz ⊢
            exact recordsCappedBy_of_length_eq hsz (by
              rw [hv]
              change
                (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                  (RawNDArrayValue.float64
                    (RawNDArray.divScalarFloat
                      (env.lookup .here).value.toFloat64
                      (env.lookup (.there .here))))).length =
                (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                  (RawNDArrayValue.float64 (env.lookup .here).value.toFloat64)).length
              rw [divConstFloat_liftMap, liftMapFloat64_recordsAlongBottom]
              simp)
          · simp [hguard] at happly
      | int64 _ _ _ => simp [divConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [divConstFloat64NDArrayImpl, hdom] at happly
    · -- provenance
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [divConstFloat64NDArrayImpl, hdom] at happly
          by_cases hguard : DivConstFloatGuard (env.lookup (.there .here)) = true
          · simp [hguard] at happly
            obtain ⟨hw, _⟩ := happly; cases hw
            simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
          · simp [hguard] at happly
      | int64 _ _ _ => simp [divConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [divConstFloat64NDArrayImpl, hdom] at happly
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    obtain ⟨hps, _, hd, _, _⟩ := hctrl.lookup .here
    have hA : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [divConstFloat64NDArrayImpl, RuleImpl] at happly₁ happly₂
    rw [← hA] at happly₂
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hd]; exact hdom
        simp only [hdom, hdom'] at happly₁ happly₂
        by_cases hguard : DivConstFloatGuard (env.lookup (.there .here)) = true
        · simp [hguard] at happly₁ happly₂
          obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
          cases hw; cases hw'
          obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
          refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
          let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
          let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
          have hv : (env.lookup .here).value = .float64 raw :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc, hdom]; rfl)
          have hv' : (env'.lookup .here).value = .float64 raw' :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc', hdom']; rfl)
          have hval :
              RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (.float64 raw) =
                (env.lookup .here).records.map
                  (env.lookup .here).storage.valueRecord := by
            rw [← hv]
            exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
              (env.lookup .here)
          have hvr :
              (env.lookup .here).storage.valueRecord =
                (env'.lookup .here).storage.valueRecord :=
            PrivNDArrayStorage.valueRecord_eq_of_controlRel
              (PrivNDArray.ControlRel.storage_eq (hctrl.lookup .here))
          have hval' :
              RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (.float64 raw') =
                (env'.lookup .here).records.map
                  (env.lookup .here).storage.valueRecord := by
            have hbase :=
              PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
                (env'.lookup .here)
            rw [← hps, hv'] at hbase
            rw [← hvr] at hbase
            exact hbase
          show lcsDist _ _ ≤ (env.lookup .here).bound
          rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hps.symm,
              hv, hv']
          simp only [RawNDArrayValue.divConstFloat]
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [divConstFloat_liftMap, divConstFloat_liftMap,
              liftMapFloat64_recordsAlongBottom,
              liftMapFloat64_recordsAlongBottom,
              hval, hval', List.map_map, List.map_map]
          exact (lcsDist_map_le _ _ _).trans hdist
        · simp [hguard] at happly₁
    | int64 _ _ _ =>
        simp [hdom] at happly₁
    | uint64 _ =>
        simp [hdom] at happly₁
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hctrl := hinv.control
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hctrlH := hctrl.lookup .here
    have hA : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [divConstFloat64NDArrayImpl, RuleImpl] at h₁ h₂
    rw [← hA] at h₂
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hctrlH.2.2.1]; exact hdom
        simp only [hdom, hdom'] at h₁ h₂
        by_cases hguard : DivConstFloatGuard (env.lookup (.there .here)) = true
        · simp [hguard] at h₁ h₂
          obtain ⟨hw, hc⟩ := h₁; obtain ⟨hw', hc'⟩ := h₂
          cases hw; cases hc; cases hw'; cases hc'
          let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
          let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
          have hv : (env.lookup .here).value = .float64 raw :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc, hdom]; rfl)
          have hv' : (env'.lookup .here).value = .float64 raw' :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc', hdom']; rfl)
          refine alignPreserved hinv.sourceAlign .here
            .privNDArray .privNDArray
            (fun rec =>
              liftMapFloat64 (fun v => v / env.lookup (.there .here))
                ((env.lookup .here).storage.valueRecord rec))
            rfl rfl ?_hcr ?_hcr'
            (Nat.le_refl _) rfl
            (fun xs ys => lcsDist_map_le _ _ _)
            (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
              simp [RecordMetricSpec.UserMapCoherentOn])
            (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
              simp [RecordMetricSpec.UserMetadataCoherent])
            hmono trivial
          case _hcr =>
            have hval :
                RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                  (.float64 raw) =
                  (env.lookup .here).records.map
                    (env.lookup .here).storage.valueRecord := by
              rw [← hv]
              exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
                (env.lookup .here)
            simp only [PrivNDArray.records, PrivNDArrayStorage.records]
            rw [hv]
            simp only [RawNDArrayValue.divConstFloat]
            rw [divConstFloat_liftMap, liftMapFloat64_recordsAlongBottom,
                hval, List.map_map]
            rfl
          case _hcr' =>
            have hvr :
                (env.lookup .here).storage.valueRecord =
                  (env'.lookup .here).storage.valueRecord :=
              PrivNDArrayStorage.valueRecord_eq_of_controlRel
                (PrivNDArray.ControlRel.storage_eq hctrlH)
            have hval' :
                RawNDArrayValue.recordsAlongBottom (env'.lookup .here).pshape
                  (.float64 raw') =
                  (env'.lookup .here).records.map
                    (env.lookup .here).storage.valueRecord := by
              have hbase :=
                PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
                  (env'.lookup .here)
              rw [hv'] at hbase
              rw [← hvr] at hbase
              exact hbase
            simp only [PrivNDArray.records, PrivNDArrayStorage.records]
            rw [hv']
            simp only [RawNDArrayValue.divConstFloat]
            rw [divConstFloat_liftMap, liftMapFloat64_recordsAlongBottom,
                hval', List.map_map]
            rfl
        · simp [hguard] at h₁
    | int64 _ _ _ =>
        simp [hdom] at h₁
    | uint64 _ =>
        simp [hdom] at h₁)

/-! ## Success context for binaryCellwiseFloat

The struct, inversion lemma, and control helper below factor the successful
metadata branch of the parametric same-shape binary float rule. Keeping that
context explicit lets metadata, shape, alignment, and bound proofs reuse the
same witnesses without repeating the domain and guard case split. -/

/-- Success context for the generic binary cellwise float soundness proof.
    The `kernel` is not part of the structure (it only affects the output
    value), so the same context type is reused across every kernel
    instance, including sub and mul. -/
structure BinaryCellwiseFloatOk (v1 v2 : PrivNDArray) : Type where
  finite1 : Bool
  linf1 : Option Float
  l1_1 : Option Float
  l2_1 : Option Float
  hdom1 : v1.domain = .float64 finite1 linf1 l1_1 l2_1
  finite2 : Bool
  linf2 : Option Float
  l1_2 : Option Float
  l2_2 : Option Float
  hdom2 : v2.domain = .float64 finite2 linf2 l1_2 l2_2
  hp : v1.pshape = v2.pshape
  halign : v1.align = v2.align

namespace BinaryCellwiseFloatOk

/-- Raw left operand recovered from the value-level payload. Soundness
    branches establish this is the real float64 payload from metadata
    dtype coherence. -/
@[reducible] def raw1 {v1 v2 : PrivNDArray}
    (_ok : BinaryCellwiseFloatOk v1 v2) : RawNDArray Float :=
  v1.value.toFloat64

/-- Raw right operand recovered from the value-level payload. -/
@[reducible] def raw2 {v1 v2 : PrivNDArray}
    (_ok : BinaryCellwiseFloatOk v1 v2) : RawNDArray Float :=
  v2.value.toFloat64

/-- The output PrivNDArray determined by the success context and the
    specific kernel. -/
@[reducible] def output {v1 v2 : PrivNDArray}
    (_ok : BinaryCellwiseFloatOk v1 v2)
    (valueKernel : RawNDArrayValue → RawNDArrayValue → RawNDArrayValue)
    (_kernel : RawNDArray Float → RawNDArray Float → RawNDArray Float) :
    PrivNDArray :=
  { storage := .plain (valueKernel v1.value v2.value),
    pshape := v1.pshape,
    align := v1.align,
    bound := v1.bound,
    domain := .float64 false none none none,
    maxRecords := v1.maxRecords }

end BinaryCellwiseFloatOk

/-- Proof model for the inline dtype, shape, and alignment dispatch in
    `binaryCellwiseFloat64NDArrayImpl`. -/
@[reducible]
def binaryCellwiseFloatNDArrayResult
    (valueKernel : RawNDArrayValue → RawNDArrayValue → RawNDArrayValue)
    (_kernel : RawNDArray Float → RawNDArray Float → RawNDArray Float)
    (v1 v2 : PrivNDArray) : Result PrivJailError PrivNDArray :=
  match v1.domain, v2.domain with
  | .float64 _ _ _ _, .float64 _ _ _ _ =>
      if _h : v1.pshape = v2.pshape ∧ v1.align = v2.align then
        Result.ok {
          storage := .plain (valueKernel v1.value v2.value),
          pshape := v1.pshape,
          align := v1.align,
          bound := v1.bound,
          domain := .float64 false none none none,
          maxRecords := v1.maxRecords }
      else Result.error .alignmentMismatch
  | _, _ => Result.error .domainMismatch

/-- Inversion: extract the `BinaryCellwiseFloatOk` context from a
    successful result. Returns `PSigma` (Type-level) for use in
    both Prop and Type soundness targets. -/
def binaryCellwiseFloatNDArrayResult_ok_inv
    {valueKernel : RawNDArrayValue → RawNDArrayValue → RawNDArrayValue}
    {kernel : RawNDArray Float → RawNDArray Float → RawNDArray Float}
    {v1 v2 : PrivNDArray} {r : PrivNDArray}
    (h : binaryCellwiseFloatNDArrayResult valueKernel kernel v1 v2 = .ok r) :
    Σ' ok : BinaryCellwiseFloatOk v1 v2, PLift (r = ok.output valueKernel kernel) := by
  unfold binaryCellwiseFloatNDArrayResult at h
  cases hdom1 : v1.domain with
  | int64 _ _ _ => exact absurd (hdom1 ▸ h) (by simp)
  | uint64 _ => exact absurd (hdom1 ▸ h) (by simp)
  | float64 finite1 linf1 l1_1 l2_1 =>
      cases hdom2 : v2.domain with
      | int64 _ _ _ => exact absurd (by rw [hdom1, hdom2] at h; exact h) (by simp)
      | uint64 _ => exact absurd (by rw [hdom1, hdom2] at h; exact h) (by simp)
      | float64 finite2 linf2 l1_2 l2_2 =>
          by_cases hpsh_and_align : v1.pshape = v2.pshape ∧ v1.align = v2.align
          · simp only [hdom1, hdom2, dif_pos hpsh_and_align] at h
            refine ⟨{ finite1 := finite1, linf1 := linf1, l1_1 := l1_1,
                      l2_1 := l2_1, hdom1 := hdom1,
                      finite2 := finite2, linf2 := linf2, l1_2 := l1_2,
                      l2_2 := l2_2, hdom2 := hdom2,
                      hp := hpsh_and_align.1, halign := hpsh_and_align.2 },
                    PLift.up ?_⟩
            simp only [Result.ok.injEq] at h
            show r = _
            rw [← h]
          · exact absurd
              (by simp [hdom1, hdom2, dif_neg hpsh_and_align] at h) (False.elim)

/-- Control-relation congruence helper. Same dispatch tree as
    `concatAxis1FloatNDArrayResult_control` / `broadcastMulRank3-
    NDArrayResult_control` but parametric in `kernel`. -/
theorem binaryCellwiseFloatNDArrayResult_control
    (valueKernel : RawNDArrayValue → RawNDArrayValue → RawNDArrayValue)
    (kernel : RawNDArray Float → RawNDArray Float → RawNDArray Float)
    {v1 v2 v1' v2' : PrivNDArray}
    (hp1 : v1.pshape = v1'.pshape) (ha1 : v1.align = v1'.align)
    (hb1 : v1.bound = v1'.bound) (hmr1 : v1.maxRecords = v1'.maxRecords)
    (hp2 : v2.pshape = v2'.pshape) (ha2 : v2.align = v2'.align)
    (hd1 : v1.domain = v1'.domain)
    (hd2 : v2.domain = v2'.domain) :
    ResultControlRel .privNDArray
      (binaryCellwiseFloatNDArrayResult valueKernel kernel v1 v2)
      (binaryCellwiseFloatNDArrayResult valueKernel kernel v1' v2') := by
  unfold binaryCellwiseFloatNDArrayResult
  rw [← hd1, ← hd2]
  cases hdom1 : v1.domain <;> cases hdom2 : v2.domain <;>
    simp [ResultControlRel]
  by_cases hpa : v1.pshape = v2.pshape ∧ v1.align = v2.align
  · have hpa' : v1'.pshape = v2'.pshape ∧
                v1'.align = v2'.align := by
      refine ⟨?_, ?_⟩
      · rw [← hp1, hpa.1, hp2]
      · rw [← ha1, hpa.2, ha2]
    simp [hpa, hpa']
    refine ⟨hp2, ha2, rfl, hb1, hmr1, trivial⟩
  · have hpa' : ¬ (v1'.pshape = v2'.pshape ∧
                   v1'.align = v2'.align) := by
      intro ⟨hp', ha'⟩; apply hpa
      refine ⟨?_, ?_⟩
      · rw [hp1, hp', ← hp2]
      · rw [ha1, ha', ← ha2]
    simp [hpa, hpa']

private theorem binaryCellwiseFloat_records_eq
    (proj : Float → Float → Float)
    (valueKernel : RawNDArrayValue → RawNDArrayValue → RawNDArrayValue)
    (kernel : RawNDArray Float → RawNDArray Float → RawNDArray Float)
    (h_valueKernel_eq : ∀ a b,
       valueKernel (.float64 a) (.float64 b) = .float64 (kernel a b))
    (h_kernel_eq : ∀ {a b : RawNDArray Float},
       a.Valid → b.Valid → a.shape = b.shape →
       kernel a b = a.zipWith proj b)
    {v1 v2 : PrivNDArray}
    (ok : BinaryCellwiseFloatOk v1 v2)
    (hv1 : v1.value = .float64 ok.raw1)
    (hv2 : v2.value = .float64 ok.raw2)
    (h_valid1 : ok.raw1.Valid)
    (h_valid2 : ok.raw2.Valid)
    (h_shape : ok.raw1.shape = ok.raw2.shape) :
    (ok.output valueKernel kernel).records =
      List.zipWith
        (fun r1 r2 =>
          liftZipFloat64 proj (v1.storage.valueRecord r1)
            (v2.storage.valueRecord r2))
        v1.records v2.records := by
  change (valueKernel v1.value v2.value).recordsAlongBottom v1.pshape = _
  rw [hv1, hv2, h_valueKernel_eq, h_kernel_eq h_valid1 h_valid2 h_shape,
      recordsAlongBottom_liftZipFloat64 _ _ _ _ h_valid1 h_valid2 h_shape]
  have hrec1 := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord v1
  have hrec2 := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord v2
  rw [hv1] at hrec1
  rw [hv2, ← ok.hp] at hrec2
  rw [hrec1, hrec2, List.zipWith_map]

private def alignBinaryCellwiseFloatNDArray
    {env env' : Env [.privNDArray, .privNDArray]} {c c' : ℕ}
    (coreInv : SourceAlignInv env env' c)
    (proj : Float → Float → Float)
    (valueKernel : RawNDArrayValue → RawNDArrayValue → RawNDArrayValue)
    (kernel : RawNDArray Float → RawNDArray Float → RawNDArray Float)
    (h_valueKernel_eq : ∀ a b,
       valueKernel (.float64 a) (.float64 b) = .float64 (kernel a b))
    (h_kernel_eq : ∀ {a b : RawNDArray Float},
       a.Valid → b.Valid → a.shape = b.shape →
       kernel a b = a.zipWith proj b)
    (ok : BinaryCellwiseFloatOk (env.lookup .here)
      (env.lookup (.there .here)))
    (ok' : BinaryCellwiseFloatOk (env'.lookup .here)
      (env'.lookup (.there .here)))
    (hv1 : (env.lookup .here).value = .float64 ok.raw1)
    (hv2 : (env.lookup (.there .here)).value = .float64 ok.raw2)
    (hv1' : (env'.lookup .here).value = .float64 ok'.raw1)
    (hv2' : (env'.lookup (.there .here)).value = .float64 ok'.raw2)
    (hvrec1 : (env.lookup .here).storage.valueRecord =
      (env'.lookup .here).storage.valueRecord)
    (hvrec2 : (env.lookup (.there .here)).storage.valueRecord =
      (env'.lookup (.there .here)).storage.valueRecord)
    (h_valid1 : ok.raw1.Valid)
    (h_valid2 : ok.raw2.Valid)
    (h_valid1' : ok'.raw1.Valid)
    (h_valid2' : ok'.raw2.Valid)
    (h_shape : ok.raw1.shape = ok.raw2.shape)
    (h_shape' : ok'.raw1.shape = ok'.raw2.shape)
    (hmono : c ≤ c') :
    AlignmentEvidence env env' c c' .privNDArray
      (ok.output valueKernel kernel) (ok'.output valueKernel kernel) :=
  alignBinaryViewSidecar coreInv .here (.there .here)
    RecordCap.privNDArray RecordCap.privNDArray RecordCap.privNDArray
    (fun r1 r2 =>
      liftZipFloat64 proj ((env.lookup .here).storage.valueRecord r1)
        ((env.lookup (.there .here)).storage.valueRecord r2))
    rfl rfl ok.halign
    (binaryCellwiseFloat_records_eq proj valueKernel kernel h_valueKernel_eq
      h_kernel_eq ok hv1 hv2 h_valid1 h_valid2 h_shape)
    (by
      have h :=
        binaryCellwiseFloat_records_eq proj valueKernel kernel h_valueKernel_eq
          h_kernel_eq ok' hv1' hv2' h_valid1' h_valid2' h_shape'
      rw [← hvrec1, ← hvrec2] at h
      exact h)
    hmono
    (Zip2ViewMetricMode.lcsZip rfl rfl
      (fun _ => trivial)
      (Nat.le_refl _))

def binaryCellwiseFloat64NDArraySoundness
    (proj : Float → Float → Float)
    (valueKernel : RawNDArrayValue → RawNDArrayValue → RawNDArrayValue)
    (kernel : RawNDArray Float → RawNDArray Float → RawNDArray Float)
    (h_valueKernel_eq : ∀ a b,
       valueKernel (.float64 a) (.float64 b) = .float64 (kernel a b))
    (h_kernel_shape : ∀ a b, (kernel a b).shape = a.shape)
    (h_kernel_valid : ∀ a b, (kernel a b).Valid)
    (h_kernel_eq : ∀ {a b : RawNDArray Float},
       a.Valid → b.Valid → a.shape = b.shape →
       kernel a b = a.zipWith proj b) :
    RuleSoundness (binaryCellwiseFloat64NDArrayImpl valueKernel kernel) where
  counter_sound := counter_sound_same (by
    intro env c
    cases hv1 : (env.lookup .here).value <;>
      cases hv2 : (env.lookup (.there .here)).value <;>
      simp)
  control_sound := control_sound_same_counter (by
    intro env c
    cases hv1 : (env.lookup .here).value <;>
      cases hv2 : (env.lookup (.there .here)).value <;>
      simp) (by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨hp1, ha1, hd1, hb1, hmr1⟩ := hctrl.lookup .here
    obtain ⟨hp2, ha2, hd2, _, _⟩ := hctrl.lookup (.there .here)
    show ResultControlRel _ (binaryCellwiseFloat64NDArrayImpl valueKernel kernel env c).1
      (binaryCellwiseFloat64NDArrayImpl valueKernel kernel env' c).1
    -- The implementation unfolds to (Result, c); .1 is structurally equal to Result.
    change ResultControlRel .privNDArray
      (binaryCellwiseFloatNDArrayResult valueKernel kernel (env.lookup .here)
        (env.lookup (.there .here)))
      (binaryCellwiseFloatNDArrayResult valueKernel kernel (env'.lookup .here)
        (env'.lookup (.there .here)))
    exact binaryCellwiseFloatNDArrayResult_control valueKernel kernel hp1 ha1 hb1
      hmr1.1 hp2 ha2 hd1 hd2
    )
  metadata_sound := by
    intro env w c c' envVal happly
    dsimp only [binaryCellwiseFloat64NDArrayImpl, RuleImpl] at happly
    obtain ⟨hres, _⟩ := Prod.mk.inj happly
    -- Bridge inline-match → Result via definitional equality.
    change binaryCellwiseFloatNDArrayResult valueKernel kernel
      (env.lookup .here) (env.lookup (.there .here)) = .ok w at hres
    obtain ⟨ok, hw_pl⟩ := binaryCellwiseFloatNDArrayResult_ok_inv hres
    have hw : w = ok.output valueKernel kernel := hw_pl.down
    subst hw
    have hdtc1 := (envVal.metadata (ty := .privNDArray) .here).shape.2.2.2
    have hdtc2 := (envVal.metadata (ty := .privNDArray) (.there .here)).shape.2.2.2
    have hv1 : (env.lookup .here).value = .float64 ok.raw1 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1, ok.hdom1]; rfl)
    have hv2 : (env.lookup (.there .here)).value = .float64 ok.raw2 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2, ok.hdom2]; rfl)
    refine ⟨?_, ?_, ?_, ?_⟩
    · refine ⟨?_, ?_, ?_, ?_⟩
      · rw [BinaryCellwiseFloatOk.output, hv1, hv2, h_valueKernel_eq]
        exact h_kernel_valid ok.raw1 ok.raw2
      · show shapeValid (env.lookup .here).pshape
          (ok.output valueKernel kernel).value.shape
        rw [BinaryCellwiseFloatOk.output, hv1, hv2, h_valueKernel_eq,
            RawNDArrayValue.shape_float64, h_kernel_shape ok.raw1 ok.raw2]
        have hsh1 := (envVal.metadata (ty := .privNDArray) .here).shape.2.1
        rw [hv1] at hsh1
        exact hsh1
      · exact (envVal.metadata (ty := .privNDArray) .here).shape.2.2.1
      · rw [BinaryCellwiseFloatOk.output, hv1, hv2, h_valueKernel_eq]
        rfl
    · intro rec hrec
      have hdrec := RawNDArrayValue.recordsAlongBottom_dtype
        (ok.output valueKernel kernel).pshape
        (ok.output valueKernel kernel).value rec hrec
      rw [BinaryCellwiseFloatOk.output, hv1, hv2, h_valueKernel_eq] at hdrec
      exact NDArrayDomain.checkRawRecord_top_float64
        hdrec
    · -- size: binary kernel preserves shape
      have hsh1 := (envVal.metadata (ty := .privNDArray) .here).shape.2.1
      rw [hv1, RawNDArrayValue.shape_float64] at hsh1
      have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
      show PrivNDArray.SizeValid (ok.output valueKernel kernel)
      unfold PrivNDArray.SizeValid at hsz ⊢
      rw [hv1] at hsz
      show recordsCappedBy (env.lookup .here).maxRecords _
      apply recordsCappedBy_of_length_eq hsz
      -- show output records.length = input records.length
      rw [BinaryCellwiseFloatOk.output, hv1, hv2, h_valueKernel_eq]
      simp only [PrivNDArray.value, PrivNDArrayStorage.value]
      simp only [RawNDArrayValue.recordsAlongBottom_float64, List.length_map]
      rw [RawNDArray.recordsAlongBottom_length _ _ hsh1,
          RawNDArray.recordsAlongBottom_length _ (kernel ok.raw1 ok.raw2)
            (h_kernel_shape ok.raw1 ok.raw2 ▸ hsh1),
          h_kernel_shape]
    · rw [BinaryCellwiseFloatOk.output, hv1, hv2, h_valueKernel_eq]
      simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have hvalid_env := hinv.valid
    have hvalid_env' := hinv.valid'
    dsimp only [binaryCellwiseFloat64NDArrayImpl, RuleImpl] at happly₁ happly₂
    obtain ⟨hres₁, _⟩ := Prod.mk.inj happly₁
    obtain ⟨hres₂, _⟩ := Prod.mk.inj happly₂
    change binaryCellwiseFloatNDArrayResult valueKernel kernel
      (env.lookup .here) (env.lookup (.there .here)) = .ok w at hres₁
    change binaryCellwiseFloatNDArrayResult valueKernel kernel
      (env'.lookup .here) (env'.lookup (.there .here)) = .ok w' at hres₂
    obtain ⟨ok, hw_pl⟩ := binaryCellwiseFloatNDArrayResult_ok_inv hres₁
    obtain ⟨ok', hw_pl'⟩ := binaryCellwiseFloatNDArrayResult_ok_inv hres₂
    have hw : w = ok.output valueKernel kernel := hw_pl.down
    have hw' : w' = ok'.output valueKernel kernel := hw_pl'.down
    subst hw; subst hw'
    obtain ⟨hps1, ha1, _, _, _⟩ := hctrl.lookup .here
    obtain ⟨hps2, ha2, _, _, _⟩ := hctrl.lookup (.there .here)
    refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
    have ⟨hva1, hsh1, hone1, hdtc1⟩ :=
      (hvalid_env.metadata (ty := .privNDArray) .here).shape
    have ⟨hva2, hsh2, _, hdtc2⟩ :=
      (hvalid_env.metadata (ty := .privNDArray) (.there .here)).shape
    have ⟨hva1', hsh1', hone1', hdtc1'⟩ :=
      (hvalid_env'.metadata (ty := .privNDArray) .here).shape
    have ⟨hva2', hsh2', _, hdtc2'⟩ :=
      (hvalid_env'.metadata (ty := .privNDArray) (.there .here)).shape
    have hv1 : (env.lookup .here).value = .float64 ok.raw1 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1, ok.hdom1]; rfl)
    have hv2 : (env.lookup (.there .here)).value = .float64 ok.raw2 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2, ok.hdom2]; rfl)
    have hv1' : (env'.lookup .here).value = .float64 ok'.raw1 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1', ok'.hdom1]; rfl)
    have hv2' : (env'.lookup (.there .here)).value = .float64 ok'.raw2 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2', ok'.hdom2]; rfl)
    rw [hv1] at hva1 hsh1
    rw [hv2] at hva2 hsh2
    rw [hv1'] at hva1' hsh1'
    rw [hv2'] at hva2' hsh2'
    change ok.raw1.Valid at hva1
    change ok.raw2.Valid at hva2
    change ok'.raw1.Valid at hva1'
    change ok'.raw2.Valid at hva2'
    change shapeValid (env.lookup .here).pshape ok.raw1.shape at hsh1
    change shapeValid (env.lookup (.there .here)).pshape ok.raw2.shape at hsh2
    change shapeValid (env'.lookup .here).pshape ok'.raw1.shape at hsh1'
    change shapeValid (env'.lookup (.there .here)).pshape ok'.raw2.shape at hsh2'
    have hfin1 : RecordCap.privNDArray.HasSourceBound (env.lookup .here) :=
      trivial
    obtain ⟨σ, kind, xs, ys, proj₁, proj₂,
            h1xs, h1ys, h2xs, h2ys, hxsys, hkind, _, _⟩ :=
      hinv.sourceAlign.sharedSources.sharedSourceOfRef (.privNDArray) (.privNDArray)
        .here (.there .here) rfl rfl ok.halign hfin1
    have hsh2_v1 : shapeValid (env.lookup .here).pshape ok.raw2.shape := by
      rw [ok.hp]; exact hsh2
    have hsh2_v1' : shapeValid (env'.lookup .here).pshape ok'.raw2.shape := by
      rw [ok'.hp]; exact hsh2'
    -- Reuse the value-wrapper records lemma instead of duplicating the
    -- same `recordsAlongBottom_float64` length rewrite at each site.
    have llen_env_raw1 : (ok.raw1.recordsAlongBottom (env.lookup .here).pshape).length
        = xs.length :=
      PrivNDArray.records_length_eq_via_value_wrapRaw_eq (κ := .float64) hv1 h1xs rfl
    have llen_env_raw2 : (ok.raw2.recordsAlongBottom (env.lookup .here).pshape).length
        = xs.length :=
      PrivNDArray.records_length_eq_via_value_wrapRaw_eq (κ := .float64) hv2 h2xs ok.hp
    have hlen_env : recordCount (env.lookup .here).pshape ok.raw1.shape =
        recordCount (env.lookup .here).pshape ok.raw2.shape := by
      rw [← RawNDArray.recordsAlongBottom_length _ _ hsh1,
          ← RawNDArray.recordsAlongBottom_length _ _ hsh2_v1,
          llen_env_raw1, llen_env_raw2]
    have hshape_env : ok.raw1.shape = ok.raw2.shape :=
      shapeValid_unique_record_axis_eq _ hone1 hsh1 hsh2_v1 hlen_env
    have llen_env'_raw1 : (ok'.raw1.recordsAlongBottom (env'.lookup .here).pshape).length
        = ys.length :=
      PrivNDArray.records_length_eq_via_value_wrapRaw_eq (κ := .float64) hv1' h1ys rfl
    have llen_env'_raw2 : (ok'.raw2.recordsAlongBottom (env'.lookup .here).pshape).length
        = ys.length :=
      PrivNDArray.records_length_eq_via_value_wrapRaw_eq (κ := .float64) hv2' h2ys ok'.hp
    have hlen_env' : recordCount (env'.lookup .here).pshape ok'.raw1.shape =
        recordCount (env'.lookup .here).pshape ok'.raw2.shape := by
      rw [← RawNDArray.recordsAlongBottom_length _ _ hsh1',
          ← RawNDArray.recordsAlongBottom_length _ _ hsh2_v1',
          llen_env'_raw1, llen_env'_raw2]
    have hshape_env' : ok'.raw1.shape = ok'.raw2.shape :=
      shapeValid_unique_record_axis_eq _ hone1' hsh1' hsh2_v1' hlen_env'
    -- Goal: lcsDist over output records.
    show Metric.lcs.dist
      ((BinaryCellwiseFloatOk.output ok valueKernel kernel).value.recordsAlongBottom
        (env.lookup .here).pshape)
      ((BinaryCellwiseFloatOk.output ok' valueKernel kernel).value.recordsAlongBottom
        (env'.lookup .here).pshape) ≤
      (env.lookup .here).bound
    simp only [BinaryCellwiseFloatOk.output]
    rw [hv1, hv2, hv1', hv2', h_valueKernel_eq, h_valueKernel_eq,
        show (env'.lookup .here).pshape = (env.lookup .here).pshape from hps1.symm,
        h_kernel_eq hva1 hva2 hshape_env,
        h_kernel_eq hva1' hva2' hshape_env',
        recordsAlongBottom_liftZipFloat64 _ _ _ _ hva1 hva2 hshape_env,
        recordsAlongBottom_liftZipFloat64 _ _ _ _ hva1' hva2' hshape_env']
    have h1xs_f : (RawNDArrayValue.float64 ok.raw1).recordsAlongBottom
        (env.lookup .here).pshape =
          xs.map (fun x => (env.lookup .here).storage.valueRecord (proj₁ x)) := by
      have h1xs_records : (env.lookup .here).records = xs.map proj₁ := by
        simpa [RecordCap.privNDArray] using h1xs
      have hr := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env.lookup .here)
      rw [hv1, h1xs_records, List.map_map] at hr
      exact hr
    have h2xs_f : (RawNDArrayValue.float64 ok.raw2).recordsAlongBottom
        (env.lookup .here).pshape =
          xs.map (fun x =>
            (env.lookup (.there .here)).storage.valueRecord (proj₂ x)) := by
      have h2xs_records : (env.lookup (.there .here)).records = xs.map proj₂ := by
        simpa [RecordCap.privNDArray] using h2xs
      have hr := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env.lookup (.there .here))
      rw [hv2, ← ok.hp, h2xs_records, List.map_map] at hr
      exact hr
    have h1ys_f : (RawNDArrayValue.float64 ok'.raw1).recordsAlongBottom
        (env.lookup .here).pshape =
          ys.map (fun y => (env.lookup .here).storage.valueRecord (proj₁ y)) := by
      have h1ys_records : (env'.lookup .here).records = ys.map proj₁ := by
        simpa [RecordCap.privNDArray] using h1ys
      have hr := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env'.lookup .here)
      rw [hv1', ← hps1, h1ys_records, List.map_map] at hr
      rw [← PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq (hctrl.lookup .here))] at hr
      exact hr
    have h2ys_f : (RawNDArrayValue.float64 ok'.raw2).recordsAlongBottom
        (env.lookup .here).pshape =
          ys.map (fun y =>
            (env.lookup (.there .here)).storage.valueRecord (proj₂ y)) := by
      have h2ys_records : (env'.lookup (.there .here)).records =
          ys.map proj₂ := by
        simpa [RecordCap.privNDArray] using h2ys
      have hr := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env'.lookup (.there .here))
      rw [hv2', ← ok'.hp, ← hps1, h2ys_records, List.map_map] at hr
      rw [← PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq (hctrl.lookup (.there .here)))] at hr
      exact hr
    rw [h1xs_f, h2xs_f, h1ys_f, h2ys_f,
        List.zipWith_map_same, List.zipWith_map_same]
    change lcsDist (xs.map _) (ys.map _) ≤ _
    exact (lcsDist_map_le _ _ _).trans
      (kind.lcs_bound_of_mode (hkind.trans rfl) hxsys)
  align_sound := by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hctrl := hinv.control
    have hvalid := hinv.valid
    have hvalid' := hinv.valid'
    have coreInv := hinv.sourceAlign
    dsimp only [binaryCellwiseFloat64NDArrayImpl, RuleImpl] at h₁ h₂
    obtain ⟨hres₁, _⟩ := Prod.mk.inj h₁
    obtain ⟨hres₂, _⟩ := Prod.mk.inj h₂
    change binaryCellwiseFloatNDArrayResult valueKernel kernel
      (env.lookup .here) (env.lookup (.there .here)) = .ok w at hres₁
    change binaryCellwiseFloatNDArrayResult valueKernel kernel
      (env'.lookup .here) (env'.lookup (.there .here)) = .ok w' at hres₂
    obtain ⟨ok, hw_pl⟩ := binaryCellwiseFloatNDArrayResult_ok_inv hres₁
    obtain ⟨ok', hw_pl'⟩ := binaryCellwiseFloatNDArrayResult_ok_inv hres₂
    have hw : w = ok.output valueKernel kernel := hw_pl.down
    have hw' : w' = ok'.output valueKernel kernel := hw_pl'.down
    subst hw; subst hw'
    obtain ⟨hps1, ha1, _, _, _⟩ := hctrl.lookup .here
    obtain ⟨hps2, ha2, _, _, _⟩ := hctrl.lookup (.there .here)
    have ⟨hva1, hsh1, hone1, hdtc1⟩ :=
      (hvalid.metadata (ty := .privNDArray) .here).shape
    have ⟨hva2, hsh2, _, hdtc2⟩ :=
      (hvalid.metadata (ty := .privNDArray) (.there .here)).shape
    have ⟨hva1', hsh1', hone1', hdtc1'⟩ :=
      (hvalid'.metadata (ty := .privNDArray) .here).shape
    have ⟨hva2', hsh2', _, hdtc2'⟩ :=
      (hvalid'.metadata (ty := .privNDArray) (.there .here)).shape
    have hv1 : (env.lookup .here).value = .float64 ok.raw1 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1, ok.hdom1]; rfl)
    have hv2 : (env.lookup (.there .here)).value = .float64 ok.raw2 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2, ok.hdom2]; rfl)
    have hv1' : (env'.lookup .here).value = .float64 ok'.raw1 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1', ok'.hdom1]; rfl)
    have hv2' : (env'.lookup (.there .here)).value = .float64 ok'.raw2 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2', ok'.hdom2]; rfl)
    rw [hv1] at hva1 hsh1
    rw [hv2] at hva2 hsh2
    rw [hv1'] at hva1' hsh1'
    rw [hv2'] at hva2' hsh2'
    change ok.raw1.Valid at hva1
    change ok.raw2.Valid at hva2
    change ok'.raw1.Valid at hva1'
    change ok'.raw2.Valid at hva2'
    change shapeValid (env.lookup .here).pshape ok.raw1.shape at hsh1
    change shapeValid (env.lookup (.there .here)).pshape ok.raw2.shape at hsh2
    change shapeValid (env'.lookup .here).pshape ok'.raw1.shape at hsh1'
    change shapeValid (env'.lookup (.there .here)).pshape ok'.raw2.shape at hsh2'
    have hfin1 : RecordCap.privNDArray.HasSourceBound (env.lookup .here) :=
      trivial
    have hsh2_v1 : shapeValid (env.lookup .here).pshape ok.raw2.shape := by
      rw [ok.hp]; exact hsh2
    have hsh2_v1' : shapeValid (env'.lookup .here).pshape ok'.raw2.shape := by
      rw [ok'.hp]; exact hsh2'
    have hshape_env : ok.raw1.shape = ok.raw2.shape := by
      obtain ⟨_σ, _kind, xs, _ys, proj₁, proj₂,
              h1xs, _h1ys, h2xs, _h2ys, _, _, _, _⟩ :=
        coreInv.sharedSources.sharedSourceOfRef
          (.privNDArray) (.privNDArray) .here (.there .here)
          rfl rfl ok.halign hfin1
      have llen_raw1 : (ok.raw1.recordsAlongBottom
          (env.lookup .here).pshape).length = xs.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv1 h1xs rfl
      have llen_raw2 : (ok.raw2.recordsAlongBottom
          (env.lookup .here).pshape).length = xs.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv2 h2xs ok.hp
      have hlen : recordCount (env.lookup .here).pshape ok.raw1.shape =
          recordCount (env.lookup .here).pshape ok.raw2.shape := by
        rw [← RawNDArray.recordsAlongBottom_length _ _ hsh1,
            ← RawNDArray.recordsAlongBottom_length _ _ hsh2_v1,
            llen_raw1, llen_raw2]
      exact shapeValid_unique_record_axis_eq _ hone1 hsh1 hsh2_v1 hlen
    have hshape_env' : ok'.raw1.shape = ok'.raw2.shape := by
      obtain ⟨_σ, _kind, _xs, ys, proj₁, proj₂,
              _h1xs, h1ys, _h2xs, h2ys, _, _, _, _⟩ :=
        coreInv.sharedSources.sharedSourceOfRef
          (.privNDArray) (.privNDArray) .here (.there .here)
          rfl rfl ok.halign hfin1
      have llen_raw1 : (ok'.raw1.recordsAlongBottom
          (env'.lookup .here).pshape).length = ys.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv1' h1ys rfl
      have llen_raw2 : (ok'.raw2.recordsAlongBottom
          (env'.lookup .here).pshape).length = ys.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv2' h2ys ok'.hp
      have hlen : recordCount (env'.lookup .here).pshape ok'.raw1.shape =
          recordCount (env'.lookup .here).pshape ok'.raw2.shape := by
        rw [← RawNDArray.recordsAlongBottom_length _ _ hsh1',
            ← RawNDArray.recordsAlongBottom_length _ _ hsh2_v1',
            llen_raw1, llen_raw2]
      exact shapeValid_unique_record_axis_eq _ hone1' hsh1' hsh2_v1' hlen
    exact alignBinaryCellwiseFloatNDArray coreInv proj valueKernel kernel
      h_valueKernel_eq h_kernel_eq ok ok' hv1 hv2 hv1' hv2'
      (PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq (hctrl.lookup .here)))
      (PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq (hctrl.lookup (.there .here))))
      hva1 hva2 hva1' hva2' hshape_env hshape_env' hmono

def subFloat64NDArrayRuleSound : RuleSoundness subFloat64NDArrayImpl :=
  binaryCellwiseFloat64NDArraySoundness (· - ·) RawNDArrayValue.subFloat
    RawNDArray.subFloat (fun _ _ => rfl)
    RawNDArray.subFloat_shape RawNDArray.subFloat_valid
    (fun ha hb hsh => RawNDArray.subFloat_eq_zipWith ha hb hsh)

def mulFloat64NDArrayRuleSound : RuleSoundness mulFloat64NDArrayImpl :=
  binaryCellwiseFloat64NDArraySoundness (· * ·) RawNDArrayValue.mulFloat
    RawNDArray.mulFloat (fun _ _ => rfl)
    RawNDArray.mulFloat_shape RawNDArray.mulFloat_valid
    (fun ha hb hsh => RawNDArray.mulFloat_eq_zipWith ha hb hsh)

/-- Inversion: from `shape2DRecordOuterParams? v1 v2 = some (D, M)`
    extract the explicit pshape forms. -/
private theorem shape2DRecordOuterParams?_inv {v1 v2 : PrivNDArray}
    {D M : ℕ}
    (h : shape2DRecordOuterParams? v1 v2 = some (D, M)) :
    v1.pshape = [.record, .fixed D] ∧ v2.pshape = [.record, .fixed M] := by
  unfold shape2DRecordOuterParams? at h
  revert h
  cases v1.pshape with
  | nil => simp
  | cons d1 r1 =>
      cases d1 with
      | fixed _ => simp
      | record =>
          cases r1 with
          | nil => simp
          | cons d1' r1' =>
              cases d1' with
              | record => simp
              | fixed k1 =>
                  cases r1' with
                  | cons _ _ => simp
                  | nil =>
                      cases v2.pshape with
                      | nil => simp
                      | cons d2 r2 =>
                          cases d2 with
                          | fixed _ => simp
                          | record =>
                              cases r2 with
                              | nil => simp
                              | cons d2' r2' =>
                                  cases d2' with
                                  | record => simp
                                  | fixed k2 =>
                                      cases r2' with
                                      | cons _ _ => simp
                                      | nil =>
                                          intro hsm
                                          simp at hsm
                                          exact ⟨by rw [hsm.1], by rw [hsm.2]⟩

/-- Shape inversion: from `shapeValid [.record, .fixed D] sh` derive
    `Σ' n, sh = [n, D]`. -/
def shapeValid_record_fixed_inv {D : ℕ} {sh : List ℕ}
    (h : shapeValid [.record, .fixed D] sh) :
    Σ' n, sh = [n, D] :=
  match sh, h with
  | [], h => (by simp [shapeValid] at h)
  | [_], h => (by simp [shapeValid] at h)
  | [n, d], h =>
      have hh : D = d ∧ shapeValid [] [] := h
      ⟨n, by rw [hh.1]⟩
  | _ :: _ :: _ :: _, h => (by simp [shapeValid] at h)

/-- Shape inversion: from `shapeValid [.fixed D, .record] sh` derive
    `Σ' n, sh = [D, n]`. -/
def shapeValid_fixed_record_inv {D : ℕ} {sh : List ℕ}
    (h : shapeValid [.fixed D, .record] sh) :
    Σ' n, sh = [D, n] :=
  match sh, h with
  | [], h => (by simp [shapeValid] at h)
  | [_], h => (by simp [shapeValid] at h)
  | [d, n], h =>
      have hh : D = d ∧ shapeValid [.record] [n] := h
      ⟨n, by rw [hh.1]⟩
  | _ :: _ :: _ :: _, h => (by simp [shapeValid] at h)

/-- Inversion: from `shape3DBroadcastMulParams? v1 v2 = some (D, M)`
    extract the explicit pshape forms (with literal `1` recovered from
    the `e1 = 1 ∧ e2 = 1` guard). -/
private theorem shape3DBroadcastMulParams?_inv {v1 v2 : PrivNDArray}
    {D M : ℕ}
    (h : shape3DBroadcastMulParams? v1 v2 = some (D, M)) :
    v1.pshape = [.record, .fixed D, .fixed 1] ∧
      v2.pshape = [.record, .fixed 1, .fixed M] := by
  unfold shape3DBroadcastMulParams? at h
  revert h
  cases hp1 : v1.pshape with
  | nil => simp
  | cons d1 r1 =>
      cases d1 with
      | fixed _ => simp
      | record =>
          cases r1 with
          | nil => simp
          | cons d1' r1' =>
              cases d1' with
              | record => simp
              | fixed D' =>
                  cases r1' with
                  | nil => simp
                  | cons d1'' r1'' =>
                      cases d1'' with
                      | record => simp
                      | fixed e1 =>
                          cases r1'' with
                          | cons _ _ => simp
                          | nil =>
                              cases hp2 : v2.pshape with
                              | nil => simp
                              | cons d2 r2 =>
                                  cases d2 with
                                  | fixed _ => simp
                                  | record =>
                                      cases r2 with
                                      | nil => simp
                                      | cons d2' r2' =>
                                          cases d2' with
                                          | record => simp
                                          | fixed e2 =>
                                              cases r2' with
                                              | nil => simp
                                              | cons d2'' r2'' =>
                                                  cases d2'' with
                                                  | record => simp
                                                  | fixed M' =>
                                                      cases r2'' with
                                                      | cons _ _ => simp
                                                      | nil =>
                                                          intro hsm
                                                          simp only at hsm
                                                          by_cases hguard :
                                                            e1 = 1 ∧ e2 = 1
                                                          · rw [if_pos hguard] at hsm
                                                            simp at hsm
                                                            obtain ⟨hD, hM⟩ := hsm
                                                            obtain ⟨he1, he2⟩ := hguard
                                                            refine ⟨?_, ?_⟩
                                                            · rw [hD, he1]
                                                            · rw [hM, he2]
                                                          · rw [if_neg hguard] at hsm
                                                            cases hsm

/-- Shape inversion: from `shapeValid [.record, .fixed D, .fixed M] sh`
    derive `Σ' n, sh = [n, D, M]`. Rank-3 analog of
    `shapeValid_record_fixed_inv`. -/
private def shapeValid_record_fixed_fixed_inv {D M : ℕ} {sh : List ℕ}
    (h : shapeValid [.record, .fixed D, .fixed M] sh) :
    Σ' n, sh = [n, D, M] :=
  match sh, h with
  | [], h => (by simp [shapeValid] at h)
  | [_], h => (by simp [shapeValid] at h)
  | [_, _], h => (by simp [shapeValid] at h)
  | [n, d, m], h =>
      have hh : D = d ∧ (M = m ∧ shapeValid [] []) := h
      ⟨n, by rw [hh.1, hh.2.1]⟩
  | _ :: _ :: _ :: _ :: _, h => (by simp [shapeValid] at h)

/-- Control-relation congruence for the rank-3 broadcast-mul result.
    Given the metadata-only `EnvControlRel` facts (pshape/align/bound/
    maxRecords equalities) plus the dtype-equality derived from
    `domain` equality + validity, both evaluations produce
    `ResultControlRel`-related results. This is the only place where
    the dtype dispatch is case-analyzed; downstream `control_sound`
    consumes it in one line. -/
theorem broadcastMulRank3NDArrayResult_control
    {v1 v2 v1' v2' : PrivNDArray}
    (hp1 : v1.pshape = v1'.pshape) (ha1 : v1.align = v1'.align)
    (hb1 : v1.bound = v1'.bound) (hmr1 : v1.maxRecords = v1'.maxRecords)
    (hp2 : v2.pshape = v2'.pshape) (ha2 : v2.align = v2'.align)
    (hd1 : v1.domain = v1'.domain)
    (hd2 : v2.domain = v2'.domain) :
    ResultControlRel .privNDArray
      (broadcastMulRank3NDArrayResult v1 v2)
      (broadcastMulRank3NDArrayResult v1' v2') := by
  unfold broadcastMulRank3NDArrayResult
  rw [← hd1, ← hd2]
  cases hdom1 : v1.domain <;> cases hdom2 : v2.domain <;>
    simp [ResultControlRel]
  have hpms : shape3DBroadcastMulParams? v1 v2 =
      shape3DBroadcastMulParams? v1' v2' := by
    unfold shape3DBroadcastMulParams?
    rw [hp1, hp2]
  cases hps : shape3DBroadcastMulParams? v1 v2 with
  | none =>
      have hps' : shape3DBroadcastMulParams? v1' v2' = none := by
        rw [← hpms]; exact hps
      simp [hps']
  | some DM =>
      obtain ⟨D, M⟩ := DM
      have hps' : shape3DBroadcastMulParams? v1' v2' =
          some (D, M) := by rw [← hpms]; exact hps
      simp [hps']
      by_cases halign : v1.align = v2.align
      · have halign' : v1'.align = v2'.align := by
          rw [← ha1, halign, ha2]
        simp [halign, halign']
        refine ⟨rfl, ha2, rfl, hb1, hmr1, trivial⟩
      · have halign' : ¬ (v1'.align = v2'.align) := by
          intro h; apply halign
          rw [ha1, h, ← ha2]
        simp [halign, halign']

/-- Success context for the rank-3 broadcast-mul rule: every
    precondition needed to drive metadata/bound/align without
    re-case-splitting on dtype. Bundled with the explicit output
    pshape and the raw operands so downstream proofs reason from
    the witness, not from the inline match tree. -/
structure BroadcastMulRank3Ok (v1 v2 : PrivNDArray) : Type where
  D : ℕ
  M : ℕ
  finite1 : Bool
  linf1 : Option Float
  l1_1 : Option Float
  l2_1 : Option Float
  hdom1 : v1.domain = .float64 finite1 linf1 l1_1 l2_1
  finite2 : Bool
  linf2 : Option Float
  l1_2 : Option Float
  l2_2 : Option Float
  hdom2 : v2.domain = .float64 finite2 linf2 l1_2 l2_2
  hp1 : v1.pshape = [.record, .fixed D, .fixed 1]
  hp2 : v2.pshape = [.record, .fixed 1, .fixed M]
  halign : v1.align = v2.align

namespace BroadcastMulRank3Ok

/-- Raw left operand recovered from the value-level payload. -/
@[reducible] def raw1 {v1 v2 : PrivNDArray}
    (_ok : BroadcastMulRank3Ok v1 v2) : RawNDArray Float :=
  v1.value.toFloat64

/-- Raw right operand recovered from the value-level payload. -/
@[reducible] def raw2 {v1 v2 : PrivNDArray}
    (_ok : BroadcastMulRank3Ok v1 v2) : RawNDArray Float :=
  v2.value.toFloat64

/-- The output PrivNDArray determined by the success context. -/
@[reducible] def output {v1 v2 : PrivNDArray}
    (ok : BroadcastMulRank3Ok v1 v2) : PrivNDArray :=
  { storage := .plain (v1.value.broadcastMulRank3 v2.value),
    pshape := [.record, .fixed ok.D, .fixed ok.M],
    align := v1.align,
    bound := v1.bound,
    domain := .float64 false none none none,
    maxRecords := v1.maxRecords }

end BroadcastMulRank3Ok

/-- Inversion: from `broadcastMulRank3NDArrayResult v1 v2 = .ok r`,
    extract the success context + `r = ok.output`. Returns `PSigma`
    (Type-level) so it can be consumed by both Prop targets
    (bound_sound) and Type targets (align_sound). -/
def broadcastMulRank3NDArrayResult_ok_inv
    {v1 v2 : PrivNDArray} {r : PrivNDArray}
    (h : broadcastMulRank3NDArrayResult v1 v2 = .ok r) :
    Σ' ok : BroadcastMulRank3Ok v1 v2, PLift (r = ok.output) := by
  unfold broadcastMulRank3NDArrayResult at h
  cases hdom1 : v1.domain with
  | int64 _ _ _ => exact absurd (hdom1 ▸ h) (by simp)
  | uint64 _ => exact absurd (hdom1 ▸ h) (by simp)
  | float64 finite1 linf1 l1_1 l2_1 =>
      cases hdom2 : v2.domain with
      | int64 _ _ _ => exact absurd (by rw [hdom1, hdom2] at h; exact h) (by simp)
      | uint64 _ => exact absurd (by rw [hdom1, hdom2] at h; exact h) (by simp)
      | float64 finite2 linf2 l1_2 l2_2 =>
          cases hps : shape3DBroadcastMulParams? v1 v2 with
          | none => exact absurd (by rw [hdom1, hdom2, hps] at h; exact h) (by simp)
          | some DM =>
              obtain ⟨D, M⟩ := DM
              by_cases halign : v1.align = v2.align
              · simp only [hdom1, hdom2, hps, dif_pos halign] at h
                obtain ⟨hp1, hp2⟩ := shape3DBroadcastMulParams?_inv hps
                refine ⟨{ D := D, M := M,
                          finite1 := finite1, linf1 := linf1,
                          l1_1 := l1_1, l2_1 := l2_1, hdom1 := hdom1,
                          finite2 := finite2, linf2 := linf2,
                          l1_2 := l1_2, l2_2 := l2_2, hdom2 := hdom2,
                          hp1 := hp1, hp2 := hp2,
                          halign := halign }, PLift.up ?_⟩
                simp only [Result.ok.injEq] at h
                show r = _
                rw [← h]
              · exact absurd (by simp [hdom1, hdom2, hps, dif_neg halign] at h)
                  (False.elim)

def broadcastMulRank3Float64NDArrayRuleSound :
    RuleSoundness broadcastMulRank3Float64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    cases hv1 : (env.lookup .here).value <;>
      cases hv2 : (env.lookup (.there .here)).value <;>
      cases hps : shape3DBroadcastMulParams? (env.lookup .here)
                    (env.lookup (.there .here)) <;>
      simp)
  control_sound := control_sound_same_counter (by
    intro env c
    cases hv1 : (env.lookup .here).value <;>
      cases hv2 : (env.lookup (.there .here)).value <;>
      cases hps : shape3DBroadcastMulParams? (env.lookup .here)
                    (env.lookup (.there .here)) <;>
      simp) (by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨hp1, ha1, hd1, hb1, hmr1⟩ := hctrl.lookup .here
    obtain ⟨hp2, ha2, hd2, _, _⟩ := hctrl.lookup (.there .here)
    show ResultControlRel _ (broadcastMulRank3Float64NDArrayImpl env c).1
      (broadcastMulRank3Float64NDArrayImpl env' c).1
    exact broadcastMulRank3NDArrayResult_control hp1 ha1 hb1 hmr1.1
      hp2 ha2 hd1 hd2
    )
  metadata_sound := by
    intro env w c c' envVal happly
    dsimp only [broadcastMulRank3Float64NDArrayImpl, RuleImpl] at happly
    obtain ⟨hres, _⟩ := Prod.mk.inj happly
    obtain ⟨ok, hw_pl⟩ := broadcastMulRank3NDArrayResult_ok_inv hres
    have hw : w = ok.output := hw_pl.down
    subst hw
    have hdtc1 := (envVal.metadata (ty := .privNDArray) .here).shape.2.2.2
    have hdtc2 := (envVal.metadata (ty := .privNDArray) (.there .here)).shape.2.2.2
    have hv1 : (env.lookup .here).value = .float64 ok.raw1 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1, ok.hdom1]; rfl)
    have hv2 : (env.lookup (.there .here)).value = .float64 ok.raw2 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2, ok.hdom2]; rfl)
    refine ⟨?_, ?_, ?_, ?_⟩
    · refine ⟨?_, ?_, ?_, ?_⟩
      · rw [BroadcastMulRank3Ok.output, hv1, hv2, RawNDArrayValue.broadcastMulRank3]
        exact RawNDArray.broadcastMulRank3_valid ok.raw1 ok.raw2
      · show shapeValid [.record, .fixed ok.D, .fixed ok.M]
          ok.output.value.shape
        rw [BroadcastMulRank3Ok.output, hv1, hv2, RawNDArrayValue.broadcastMulRank3,
            RawNDArrayValue.shape_float64]
        have hsh1 := (envVal.metadata (ty := .privNDArray) .here).shape.2.1
        have hsh2 := (envVal.metadata (ty := .privNDArray)
                        (.there .here)).shape.2.1
        rw [hv1] at hsh1
        rw [hv2] at hsh2
        change shapeValid (env.lookup .here).pshape ok.raw1.shape at hsh1
        change shapeValid (env.lookup (.there .here)).pshape
          ok.raw2.shape at hsh2
        rw [ok.hp1] at hsh1
        rw [ok.hp2] at hsh2
        obtain ⟨n1, hraw1sh⟩ :=
          shapeValid_record_fixed_fixed_inv hsh1
        obtain ⟨n2, hraw2sh⟩ :=
          shapeValid_record_fixed_fixed_inv hsh2
        unfold RawNDArray.broadcastMulRank3
        rw [show (ok.raw1.shape[1]?).getD 0 = ok.D from by
              rw [hraw1sh]; rfl,
            show (ok.raw2.shape[2]?).getD 0 = ok.M from by
              rw [hraw2sh]; rfl]
        rw [RawNDArray.mapAxis0BinaryRank3_shape]
        show shapeValid [.record, .fixed ok.D, .fixed ok.M] [_, ok.D, ok.M]
        exact ⟨rfl, rfl, trivial⟩
      · show hasOneRecordAxis [.record, .fixed ok.D, .fixed ok.M]
        simp [hasOneRecordAxis]
      · rw [BroadcastMulRank3Ok.output, hv1, hv2, RawNDArrayValue.broadcastMulRank3]
        rfl
    · intro rec hrec
      have hdrec := RawNDArrayValue.recordsAlongBottom_dtype
        ok.output.pshape ok.output.value rec hrec
      rw [BroadcastMulRank3Ok.output, hv1, hv2,
          RawNDArrayValue.broadcastMulRank3] at hdrec
      exact NDArrayDomain.checkRawRecord_top_float64
        hdrec
    · -- size: broadcastMul output records.length = min(n1,n2) ≤ n1 = input1
      have hsh1 := (envVal.metadata (ty := .privNDArray) .here).shape.2.1
      rw [hv1, RawNDArrayValue.shape_float64] at hsh1
      have hsh1_rw : shapeValid [.record, .fixed ok.D, .fixed 1] ok.raw1.shape :=
        ok.hp1 ▸ hsh1
      obtain ⟨n1, hraw1sh⟩ := shapeValid_record_fixed_fixed_inv hsh1_rw
      have hsh2 := (envVal.metadata (ty := .privNDArray) (.there .here)).shape.2.1
      rw [hv2, RawNDArrayValue.shape_float64] at hsh2
      have hsh2_rw : shapeValid [.record, .fixed 1, .fixed ok.M] ok.raw2.shape :=
        ok.hp2 ▸ hsh2
      obtain ⟨_, hraw2sh⟩ := shapeValid_record_fixed_fixed_inv hsh2_rw
      have hsz1 : (env.lookup .here).SizeValid := (envVal.metadata .here).size
      unfold PrivNDArray.SizeValid at hsz1 ⊢
      rw [hv1] at hsz1
      show recordsCappedBy ok.output.maxRecords _
      change recordsCappedBy (env.lookup .here).maxRecords _
      apply recordsCappedBy_of_length_le hsz1
      have hsh_out : shapeValid [.record, .fixed ok.D, .fixed ok.M]
          (RawNDArray.broadcastMulRank3 ok.raw1 ok.raw2).shape := by
        unfold RawNDArray.broadcastMulRank3
        rw [show (ok.raw1.shape[1]?).getD 0 = ok.D from by rw [hraw1sh]; rfl,
            show (ok.raw2.shape[2]?).getD 0 = ok.M from by rw [hraw2sh]; rfl,
            RawNDArray.mapAxis0BinaryRank3_shape]
        exact ⟨rfl, rfl, trivial⟩
      rw [BroadcastMulRank3Ok.output, hv1, hv2, RawNDArrayValue.broadcastMulRank3]
      simp only [PrivNDArray.value, PrivNDArrayStorage.value]
      simp only [RawNDArrayValue.recordsAlongBottom_float64, List.length_map]
      rw [ok.hp1,
          RawNDArray.recordsAlongBottom_length _ _ hsh_out,
          RawNDArray.recordsAlongBottom_length _ _ hsh1_rw, hraw1sh]
      show ((RawNDArray.broadcastMulRank3 ok.raw1 ok.raw2).shape[0]?).getD 0 ≤ n1
      unfold RawNDArray.broadcastMulRank3
      rw [RawNDArray.mapAxis0BinaryRank3_shape, List.length_zipWith]
      show min ok.raw1.splitAxis0.length ok.raw2.splitAxis0.length ≤ n1
      have hsplit1 : ok.raw1.splitAxis0.length = n1 :=
        RawNDArray.splitAxis0_length hraw1sh
      omega
    · rw [BroadcastMulRank3Ok.output, hv1, hv2, RawNDArrayValue.broadcastMulRank3]
      simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have hvalid_env := hinv.valid
    have hvalid_env' := hinv.valid'
    dsimp only [broadcastMulRank3Float64NDArrayImpl, RuleImpl] at happly₁ happly₂
    obtain ⟨hres₁, _⟩ := Prod.mk.inj happly₁
    obtain ⟨hres₂, _⟩ := Prod.mk.inj happly₂
    obtain ⟨ok, hw_pl⟩ := broadcastMulRank3NDArrayResult_ok_inv hres₁
    obtain ⟨ok', hw_pl'⟩ := broadcastMulRank3NDArrayResult_ok_inv hres₂
    have hw : _ = ok.output := hw_pl.down
    have hw' : _ = ok'.output := hw_pl'.down
    subst hw; subst hw'
    obtain ⟨hps1, ha1, _, _, _⟩ := hctrl.lookup .here
    obtain ⟨hps2, ha2, _, _, _⟩ := hctrl.lookup (.there .here)
    -- Shape facts from validity
    have ⟨_hva1, hsh1, _, hdtc1⟩ :=
      (hvalid_env.metadata (ty := .privNDArray) .here).shape
    have ⟨_hva2, hsh2, _, hdtc2⟩ :=
      (hvalid_env.metadata (ty := .privNDArray) (.there .here)).shape
    have ⟨_hva1', hsh1', _, hdtc1'⟩ :=
      (hvalid_env'.metadata (ty := .privNDArray) .here).shape
    have ⟨_hva2', hsh2', _, hdtc2'⟩ :=
      (hvalid_env'.metadata (ty := .privNDArray) (.there .here)).shape
    have hv1 : (env.lookup .here).value = .float64 ok.raw1 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1, ok.hdom1]; rfl)
    have hv2 : (env.lookup (.there .here)).value = .float64 ok.raw2 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2, ok.hdom2]; rfl)
    have hv1' : (env'.lookup .here).value = .float64 ok'.raw1 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1', ok'.hdom1]; rfl)
    have hv2' : (env'.lookup (.there .here)).value = .float64 ok'.raw2 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2', ok'.hdom2]; rfl)
    rw [hv1] at hsh1; rw [hv2] at hsh2
    rw [hv1'] at hsh1'; rw [hv2'] at hsh2'
    change shapeValid (env.lookup .here).pshape ok.raw1.shape at hsh1
    change shapeValid (env.lookup (.there .here)).pshape
      ok.raw2.shape at hsh2
    change shapeValid (env'.lookup .here).pshape ok'.raw1.shape at hsh1'
    change shapeValid (env'.lookup (.there .here)).pshape
      ok'.raw2.shape at hsh2'
    rw [ok.hp1] at hsh1; rw [ok.hp2] at hsh2
    rw [ok'.hp1] at hsh1'; rw [ok'.hp2] at hsh2'
    obtain ⟨n1, hraw1sh⟩ := shapeValid_record_fixed_fixed_inv hsh1
    obtain ⟨n2, hraw2sh⟩ := shapeValid_record_fixed_fixed_inv hsh2
    obtain ⟨n1', hraw1sh'⟩ := shapeValid_record_fixed_fixed_inv hsh1'
    obtain ⟨n2', hraw2sh'⟩ := shapeValid_record_fixed_fixed_inv hsh2'
    refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
    -- D and M must agree between env and env' (via pshape control eq)
    have hD : ok.D = ok'.D := by
      have := hps1
      rw [ok.hp1, ok'.hp1] at this
      injection this with _ h
      injection h with hd _
      injection hd
    have hM : ok.M = ok'.M := by
      have := hps2
      rw [ok.hp2, ok'.hp2] at this
      injection this with _ h
      injection h with _ hm
      injection hm with hmi _
      injection hmi
    -- Same record count from shared source
    have halign : (env.lookup .here).align = (env.lookup (.there .here)).align :=
      ok.halign
    have hfin1 : RecordCap.privNDArray.HasSourceBound
        (env.lookup .here) :=
      trivial
    obtain ⟨σ, kind, xs, ys, proj₁, proj₂,
            h1xs, h1ys, h2xs, h2ys, hxsys, hkind, _, _⟩ :=
      hinv.sourceAlign.sharedSources.sharedSourceOfRef
        (.privNDArray) (.privNDArray) .here (.there .here)
        rfl rfl halign hfin1
    have hn_env : n1 = n2 := by
      have hl1 : (ok.raw1.recordsAlongBottom
          (env.lookup .here).pshape).length = xs.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv1 h1xs rfl
      have hl2 : (ok.raw2.recordsAlongBottom
          (env.lookup (.there .here)).pshape).length = xs.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv2 h2xs rfl
      rw [ok.hp1] at hl1; rw [ok.hp2] at hl2
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw1sh]; show shapeValid _ [n1, ok.D, 1];
            exact ⟨rfl, rfl, trivial⟩)] at hl1
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw2sh]; show shapeValid _ [n2, 1, ok.M];
            exact ⟨rfl, rfl, trivial⟩)] at hl2
      rw [hraw1sh] at hl1; rw [hraw2sh] at hl2
      rw [show (recordCount [.record, .fixed ok.D, .fixed 1]
          [n1, ok.D, 1]) = n1 from rfl] at hl1
      rw [show (recordCount [.record, .fixed 1, .fixed ok.M]
          [n2, 1, ok.M]) = n2 from rfl] at hl2
      rw [hl1, hl2]
    have hn_env' : n1' = n2' := by
      have hl1 : (ok'.raw1.recordsAlongBottom
          (env'.lookup .here).pshape).length = ys.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv1' h1ys rfl
      have hl2 : (ok'.raw2.recordsAlongBottom
          (env'.lookup (.there .here)).pshape).length = ys.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv2' h2ys rfl
      rw [ok'.hp1] at hl1; rw [ok'.hp2] at hl2
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw1sh']; show shapeValid _ [n1', ok'.D, 1];
            exact ⟨rfl, rfl, trivial⟩)] at hl1
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw2sh']; show shapeValid _ [n2', 1, ok'.M];
            exact ⟨rfl, rfl, trivial⟩)] at hl2
      rw [hraw1sh'] at hl1; rw [hraw2sh'] at hl2
      rw [show (recordCount [.record, .fixed ok'.D, .fixed 1]
          [n1', ok'.D, 1]) = n1' from rfl] at hl1
      rw [show (recordCount [.record, .fixed 1, .fixed ok'.M]
          [n2', 1, ok'.M]) = n2' from rfl] at hl2
      rw [hl1, hl2]
    subst hn_env; subst hn_env'
    have hraw1_n1 : ok.raw1.shape = [n1, ok.D, 1] := hraw1sh
    have hraw2_n1 : ok.raw2.shape = [n1, 1, ok.M] := hraw2sh
    have hraw1_n1' : ok'.raw1.shape = [n1', ok'.D, 1] := hraw1sh'
    have hraw2_n1' : ok'.raw2.shape = [n1', 1, ok'.M] := hraw2sh'
    -- Goal: lcsDist (output recs env) (output recs env') ≤ (env.lookup .here).bound
    show Metric.lcs.dist
      ((BroadcastMulRank3Ok.output ok).value.recordsAlongBottom
        [.record, .fixed ok.D, .fixed ok.M])
      ((BroadcastMulRank3Ok.output ok').value.recordsAlongBottom
        [.record, .fixed ok'.D, .fixed ok'.M]) ≤
      (env.lookup .here).bound
    simp only [BroadcastMulRank3Ok.output]
    rw [hv1, hv2, hv1', hv2']
    simp only [RawNDArrayValue.broadcastMulRank3]
    rw [
        recordsAlongBottom_broadcastMulRank3_recordHead _ _ hraw1_n1 hraw2_n1,
        recordsAlongBottom_broadcastMulRank3_recordHead _ _
          hraw1_n1' hraw2_n1']
    -- Substitute input records via shared source
    have h1xs_f : (RawNDArrayValue.float64 ok.raw1).recordsAlongBottom
        [.record, .fixed ok.D, .fixed 1] =
          xs.map (fun x => (env.lookup .here).storage.valueRecord (proj₁ x)) := by
      have h1xs_records : (env.lookup .here).records = xs.map proj₁ := by
        simpa [RecordCap.privNDArray] using h1xs
      have hr := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env.lookup .here)
      rw [hv1, ok.hp1, h1xs_records, List.map_map] at hr
      exact hr
    have h2xs_f : (RawNDArrayValue.float64 ok.raw2).recordsAlongBottom
        [.record, .fixed 1, .fixed ok.M] =
          xs.map (fun x =>
            (env.lookup (.there .here)).storage.valueRecord (proj₂ x)) := by
      have h2xs_records : (env.lookup (.there .here)).records = xs.map proj₂ := by
        simpa [RecordCap.privNDArray] using h2xs
      have hr := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env.lookup (.there .here))
      rw [hv2, ok.hp2, h2xs_records, List.map_map] at hr
      exact hr
    have h1ys_f : (RawNDArrayValue.float64 ok'.raw1).recordsAlongBottom
        [.record, .fixed ok'.D, .fixed 1] =
          ys.map (fun y => (env.lookup .here).storage.valueRecord (proj₁ y)) := by
      have h1ys_records : (env'.lookup .here).records = ys.map proj₁ := by
        simpa [RecordCap.privNDArray] using h1ys
      have hr := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env'.lookup .here)
      rw [hv1', ok'.hp1, h1ys_records, List.map_map] at hr
      rw [← PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq (hctrl.lookup .here))] at hr
      exact hr
    have h2ys_f : (RawNDArrayValue.float64 ok'.raw2).recordsAlongBottom
        [.record, .fixed 1, .fixed ok'.M] =
          ys.map (fun y =>
            (env.lookup (.there .here)).storage.valueRecord (proj₂ y)) := by
      have h2ys_records : (env'.lookup (.there .here)).records =
          ys.map proj₂ := by
        simpa [RecordCap.privNDArray] using h2ys
      have hr := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env'.lookup (.there .here))
      rw [hv2', ok'.hp2, h2ys_records, List.map_map] at hr
      rw [← PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq (hctrl.lookup (.there .here)))] at hr
      exact hr
    -- Bring ok.D / ok'.D and ok.M / ok'.M to common Ds/Ms via rw
    rw [← hD] at h1ys_f
    rw [← hM] at h2ys_f
    -- Goal still has ok'.D / ok'.M; rewrite via hD/hM
    rw [← hD, ← hM]
    rw [h1xs_f, h2xs_f, h1ys_f, h2ys_f,
        List.zipWith_map_same, List.zipWith_map_same]
    change lcsDist (xs.map _) (ys.map _) ≤ _
    exact (lcsDist_map_le _ _ _).trans
      (kind.lcs_bound_of_mode (hkind.trans rfl) hxsys)
  align_sound := by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hctrl := hinv.control
    have hvalid := hinv.valid
    have hvalid' := hinv.valid'
    have coreInv := hinv.sourceAlign
    dsimp only [broadcastMulRank3Float64NDArrayImpl, RuleImpl] at h₁ h₂
    obtain ⟨hres₁, _⟩ := Prod.mk.inj h₁
    obtain ⟨hres₂, _⟩ := Prod.mk.inj h₂
    obtain ⟨ok, hw_pl⟩ := broadcastMulRank3NDArrayResult_ok_inv hres₁
    obtain ⟨ok', hw_pl'⟩ := broadcastMulRank3NDArrayResult_ok_inv hres₂
    have hw : _ = ok.output := hw_pl.down
    have hw' : _ = ok'.output := hw_pl'.down
    subst hw; subst hw'
    obtain ⟨hps1, ha1, _, _, _⟩ := hctrl.lookup .here
    obtain ⟨hps2, ha2, _, _, _⟩ := hctrl.lookup (.there .here)
    have ⟨_hva1, hsh1, _, hdtc1⟩ :=
      (hvalid.metadata (ty := .privNDArray) .here).shape
    have ⟨_hva2, hsh2, _, hdtc2⟩ :=
      (hvalid.metadata (ty := .privNDArray) (.there .here)).shape
    have ⟨_hva1', hsh1', _, hdtc1'⟩ :=
      (hvalid'.metadata (ty := .privNDArray) .here).shape
    have ⟨_hva2', hsh2', _, hdtc2'⟩ :=
      (hvalid'.metadata (ty := .privNDArray) (.there .here)).shape
    have hv1 : (env.lookup .here).value = .float64 ok.raw1 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1, ok.hdom1]; rfl)
    have hv2 : (env.lookup (.there .here)).value = .float64 ok.raw2 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2, ok.hdom2]; rfl)
    have hv1' : (env'.lookup .here).value = .float64 ok'.raw1 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1', ok'.hdom1]; rfl)
    have hv2' : (env'.lookup (.there .here)).value = .float64 ok'.raw2 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2', ok'.hdom2]; rfl)
    rw [hv1] at hsh1; rw [hv2] at hsh2
    rw [hv1'] at hsh1'; rw [hv2'] at hsh2'
    change shapeValid (env.lookup .here).pshape ok.raw1.shape at hsh1
    change shapeValid (env.lookup (.there .here)).pshape
      ok.raw2.shape at hsh2
    change shapeValid (env'.lookup .here).pshape ok'.raw1.shape at hsh1'
    change shapeValid (env'.lookup (.there .here)).pshape
      ok'.raw2.shape at hsh2'
    rw [ok.hp1] at hsh1; rw [ok.hp2] at hsh2
    rw [ok'.hp1] at hsh1'; rw [ok'.hp2] at hsh2'
    obtain ⟨n1, hraw1sh⟩ := shapeValid_record_fixed_fixed_inv hsh1
    obtain ⟨n2, hraw2sh⟩ := shapeValid_record_fixed_fixed_inv hsh2
    obtain ⟨n1', hraw1sh'⟩ := shapeValid_record_fixed_fixed_inv hsh1'
    obtain ⟨n2', hraw2sh'⟩ := shapeValid_record_fixed_fixed_inv hsh2'
    have hD : ok.D = ok'.D := by
      have := hps1
      rw [ok.hp1, ok'.hp1] at this
      injection this with _ h
      injection h with hd _
      injection hd
    have hM : ok.M = ok'.M := by
      have := hps2
      rw [ok.hp2, ok'.hp2] at this
      injection this with _ h
      injection h with _ hm
      injection hm with hmi _
      injection hmi
    have halign : (env.lookup .here).align =
        (env.lookup (.there .here)).align := ok.halign
    have hfin1 : RecordCap.privNDArray.HasSourceBound
        (env.lookup .here) :=
      trivial
    have hn_env : n1 = n2 := by
      obtain ⟨_σ, _kind, xs, _ys, proj₁, proj₂,
              h1xs, _h1ys, h2xs, _h2ys, _, _, _, _⟩ :=
        coreInv.sharedSources.sharedSourceOfRef
          (.privNDArray) (.privNDArray) .here (.there .here)
          rfl rfl halign hfin1
      have hl1 : (ok.raw1.recordsAlongBottom
          (env.lookup .here).pshape).length = xs.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv1 h1xs rfl
      have hl2 : (ok.raw2.recordsAlongBottom
          (env.lookup (.there .here)).pshape).length = xs.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv2 h2xs rfl
      rw [ok.hp1] at hl1; rw [ok.hp2] at hl2
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw1sh]; show shapeValid _ [n1, ok.D, 1];
            exact ⟨rfl, rfl, trivial⟩)] at hl1
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw2sh]; show shapeValid _ [n2, 1, ok.M];
            exact ⟨rfl, rfl, trivial⟩)] at hl2
      rw [hraw1sh] at hl1; rw [hraw2sh] at hl2
      rw [show (recordCount [.record, .fixed ok.D, .fixed 1]
          [n1, ok.D, 1]) = n1 from rfl] at hl1
      rw [show (recordCount [.record, .fixed 1, .fixed ok.M]
          [n2, 1, ok.M]) = n2 from rfl] at hl2
      rw [hl1, hl2]
    have hn_env' : n1' = n2' := by
      obtain ⟨_σ, _kind, _xs, ys, proj₁, proj₂,
              _h1xs, h1ys, _h2xs, h2ys, _, _, _, _⟩ :=
        coreInv.sharedSources.sharedSourceOfRef
          (.privNDArray) (.privNDArray) .here (.there .here)
          rfl rfl halign hfin1
      have hl1 : (ok'.raw1.recordsAlongBottom
          (env'.lookup .here).pshape).length = ys.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv1' h1ys rfl
      have hl2 : (ok'.raw2.recordsAlongBottom
          (env'.lookup (.there .here)).pshape).length = ys.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv2' h2ys rfl
      rw [ok'.hp1] at hl1; rw [ok'.hp2] at hl2
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw1sh']; show shapeValid _ [n1', ok'.D, 1];
            exact ⟨rfl, rfl, trivial⟩)] at hl1
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw2sh']; show shapeValid _ [n2', 1, ok'.M];
            exact ⟨rfl, rfl, trivial⟩)] at hl2
      rw [hraw1sh'] at hl1; rw [hraw2sh'] at hl2
      rw [show (recordCount [.record, .fixed ok'.D, .fixed 1]
          [n1', ok'.D, 1]) = n1' from rfl] at hl1
      rw [show (recordCount [.record, .fixed 1, .fixed ok'.M]
          [n2', 1, ok'.M]) = n2' from rfl] at hl2
      rw [hl1, hl2]
    subst hn_env; subst hn_env'
    have hraw1_n1 : ok.raw1.shape = [n1, ok.D, 1] := hraw1sh
    have hraw2_n1 : ok.raw2.shape = [n1, 1, ok.M] := hraw2sh
    have hraw1_n1' : ok'.raw1.shape = [n1', ok'.D, 1] := hraw1sh'
    have hraw2_n1' : ok'.raw2.shape = [n1', 1, ok'.M] := hraw2sh'
    -- Use alignBinaryViewSidecar with liftBroadcastOuterFloat64
    refine alignBinaryViewSidecar coreInv .here (.there .here)
      RecordCap.privNDArray RecordCap.privNDArray RecordCap.privNDArray
      (fun r1 r2 =>
        liftBroadcastOuterFloat64 ok.D ok.M
          ((env.lookup .here).storage.valueRecord r1)
          ((env.lookup (.there .here)).storage.valueRecord r2))
      rfl rfl halign
      ?_h_records ?_h_records' hmono
      (Zip2ViewMetricMode.lcsZip rfl rfl
        (fun _ => trivial)
        (Nat.le_refl _))
    case _h_records =>
      dsimp [BroadcastMulRank3Ok.output, PrivNDArray.records,
        PrivNDArrayStorage.records]
      rw [hv1, hv2]
      simp only [RawNDArrayValue.broadcastMulRank3]
      rw [
          recordsAlongBottom_broadcastMulRank3_recordHead _ _
            hraw1_n1 hraw2_n1]
      have hrec1 := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env.lookup .here)
      have hrec2 := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env.lookup (.there .here))
      rw [hv1, ok.hp1] at hrec1
      rw [hv2, ok.hp2] at hrec2
      rw [hrec1, hrec2, List.zipWith_map]
    case _h_records' =>
      dsimp [BroadcastMulRank3Ok.output, PrivNDArray.records,
        PrivNDArrayStorage.records]
      rw [hv1', hv2', hD, hM]
      simp only [RawNDArrayValue.broadcastMulRank3]
      rw [
          recordsAlongBottom_broadcastMulRank3_recordHead _ _
            hraw1_n1' hraw2_n1']
      have hrec1 := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env'.lookup .here)
      have hrec2 := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env'.lookup (.there .here))
      rw [hv1', ok'.hp1] at hrec1
      rw [hv2', ok'.hp2] at hrec2
      rw [← PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq (hctrl.lookup .here))] at hrec1
      rw [← PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq (hctrl.lookup (.there .here)))] at hrec2
      rw [hrec1, hrec2, List.zipWith_map]

/-- Success context for `concatAxis1Float64NDArrayRule`. -/
structure ConcatAxis1Ok (v1 v2 : PrivNDArray) : Type where
  D : ℕ
  M : ℕ
  finite1 : Bool
  linf1 : Option Float
  l1_1 : Option Float
  l2_1 : Option Float
  finite2 : Bool
  linf2 : Option Float
  l1_2 : Option Float
  l2_2 : Option Float
  hdom1 : v1.domain = .float64 finite1 linf1 l1_1 l2_1
  hdom2 : v2.domain = .float64 finite2 linf2 l1_2 l2_2
  hp1 : v1.pshape = [.record, .fixed D]
  hp2 : v2.pshape = [.record, .fixed M]
  halign : v1.align = v2.align

namespace ConcatAxis1Ok

@[reducible] def raw1 {v1 v2 : PrivNDArray}
    (_ok : ConcatAxis1Ok v1 v2) : RawNDArray Float :=
  v1.value.toFloat64

@[reducible] def raw2 {v1 v2 : PrivNDArray}
    (_ok : ConcatAxis1Ok v1 v2) : RawNDArray Float :=
  v2.value.toFloat64

@[reducible] def output {v1 v2 : PrivNDArray}
    (ok : ConcatAxis1Ok v1 v2) : PrivNDArray :=
  { storage := .plain (v1.value.concatAxis1Float v2.value),
    pshape := [.record, .fixed (ok.D + ok.M)],
    align := v1.align,
    bound := v1.bound,
    domain := .float64 false none none none,
    maxRecords := v1.maxRecords }

end ConcatAxis1Ok

/-- Inversion: extract the `ConcatAxis1Ok` context from a successful
    result. Returns `PSigma` (Type-level) so consumable by both Prop
    and Type targets. -/
def concatAxis1FloatNDArrayResult_ok_inv
    {v1 v2 : PrivNDArray} {r : PrivNDArray}
    (h : concatAxis1FloatNDArrayResult v1 v2 = .ok r) :
    Σ' ok : ConcatAxis1Ok v1 v2, PLift (r = ok.output) := by
  unfold concatAxis1FloatNDArrayResult at h
  cases hdom1 : v1.domain with
  | int64 _ _ _ => exact absurd (hdom1 ▸ h) (by simp)
  | uint64 _ => exact absurd (hdom1 ▸ h) (by simp)
  | float64 finite1 linf1 l1_1 l2_1 =>
      cases hdom2 : v2.domain with
      | int64 _ _ _ =>
          exact absurd (by rw [hdom1, hdom2] at h; exact h) (by simp)
      | uint64 _ =>
          exact absurd (by rw [hdom1, hdom2] at h; exact h) (by simp)
      | float64 finite2 linf2 l1_2 l2_2 =>
          cases hps : shape2DRecordOuterParams? v1 v2 with
          | none => exact absurd (by rw [hdom1, hdom2, hps] at h; exact h) (by simp)
          | some DM =>
              obtain ⟨D, M⟩ := DM
              by_cases halign : v1.align = v2.align
              · simp only [hdom1, hdom2, hps, dif_pos halign] at h
                obtain ⟨hp1, hp2⟩ := shape2DRecordOuterParams?_inv hps
                refine ⟨{ D := D, M := M,
                          finite1 := finite1, linf1 := linf1,
                          l1_1 := l1_1, l2_1 := l2_1,
                          finite2 := finite2, linf2 := linf2,
                          l1_2 := l1_2, l2_2 := l2_2,
                          hdom1 := hdom1, hdom2 := hdom2,
                          hp1 := hp1, hp2 := hp2,
                          halign := halign }, PLift.up ?_⟩
                simp only [Result.ok.injEq] at h
                show r = _
                rw [← h]
              · exact absurd (by simp [hdom1, hdom2, hps, dif_neg halign] at h)
                  (False.elim)

/-- Control-relation congruence for `concatAxis1FloatNDArrayResult`.
    Mirror of `broadcastMulRank3NDArrayResult_control`. -/
theorem concatAxis1FloatNDArrayResult_control
    {v1 v2 v1' v2' : PrivNDArray}
    (hp1 : v1.pshape = v1'.pshape) (ha1 : v1.align = v1'.align)
    (hb1 : v1.bound = v1'.bound) (hmr1 : v1.maxRecords = v1'.maxRecords)
    (hp2 : v2.pshape = v2'.pshape) (ha2 : v2.align = v2'.align)
    (hd1 : v1.domain = v1'.domain) (hd2 : v2.domain = v2'.domain) :
    ResultControlRel .privNDArray
      (concatAxis1FloatNDArrayResult v1 v2)
      (concatAxis1FloatNDArrayResult v1' v2') := by
  unfold concatAxis1FloatNDArrayResult
  cases hdom1 : v1.domain with
  | int64 _ _ _ =>
      have hdom1' : v1'.domain = v1.domain := hd1.symm
      rw [hdom1] at hdom1'
      simp [hdom1', ResultControlRel]
  | uint64 _ =>
      have hdom1' : v1'.domain = v1.domain := hd1.symm
      rw [hdom1] at hdom1'
      simp [hdom1', ResultControlRel]
  | float64 finite1 linf1 l1_1 l2_1 =>
      have hdom1' : v1'.domain = .float64 finite1 linf1 l1_1 l2_1 := by
        rw [← hd1]; exact hdom1
      cases hdom2 : v2.domain with
      | int64 _ _ _ =>
          have hdom2' : v2'.domain = v2.domain := hd2.symm
          rw [hdom2] at hdom2'
          simp [hdom1', hdom2', ResultControlRel]
      | uint64 _ =>
          have hdom2' : v2'.domain = v2.domain := hd2.symm
          rw [hdom2] at hdom2'
          simp [hdom1', hdom2', ResultControlRel]
      | float64 finite2 linf2 l1_2 l2_2 =>
          have hdom2' : v2'.domain = .float64 finite2 linf2 l1_2 l2_2 := by
            rw [← hd2]; exact hdom2
          have hpms : shape2DRecordOuterParams? v1 v2 =
              shape2DRecordOuterParams? v1' v2' := by
            unfold shape2DRecordOuterParams?
            rw [hp1, hp2]
          cases hps : shape2DRecordOuterParams? v1 v2 with
          | none =>
              have hps' : shape2DRecordOuterParams? v1' v2' = none := by
                rw [← hpms]; exact hps
              simp [hdom1', hdom2', hps',
                ResultControlRel]
          | some DM =>
              obtain ⟨D, M⟩ := DM
              have hps' : shape2DRecordOuterParams? v1' v2' =
                  some (D, M) := by rw [← hpms]; exact hps
              simp only [hdom1', hdom2', hps']
              by_cases halign : v1.align = v2.align
              · have halign' : v1'.align = v2'.align := by
                  rw [← ha1, halign, ha2]
                rw [dif_pos halign, dif_pos halign']
                refine ⟨rfl, ha1, rfl, hb1, hmr1, trivial⟩
              · have halign' : ¬ (v1'.align = v2'.align) := by
                  intro h; apply halign
                  rw [ha1, h, ← ha2]
                rw [dif_neg halign, dif_neg halign']
                simp [ResultControlRel]

def concatAxis1Float64NDArrayRuleSound :
    RuleSoundness concatAxis1Float64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    cases hdom1 : (env.lookup .here).domain <;>
      cases hdom2 : (env.lookup (.there .here)).domain <;>
      cases hps : shape2DRecordOuterParams? (env.lookup .here)
                    (env.lookup (.there .here)) <;>
      simp)
  control_sound := control_sound_same_counter (by
    intro env c
    cases hdom1 : (env.lookup .here).domain <;>
      cases hdom2 : (env.lookup (.there .here)).domain <;>
      cases hps : shape2DRecordOuterParams? (env.lookup .here)
                    (env.lookup (.there .here)) <;>
      simp) (by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨hp1, ha1, hd1, hb1, hmr1⟩ := hctrl.lookup .here
    obtain ⟨hp2, ha2, hd2, _, _⟩ := hctrl.lookup (.there .here)
    show ResultControlRel _ (concatAxis1Float64NDArrayImpl env c).1
      (concatAxis1Float64NDArrayImpl env' c).1
    exact concatAxis1FloatNDArrayResult_control hp1 ha1 hb1 hmr1.1
      hp2 ha2 hd1 hd2
    )
  metadata_sound := by
    intro env w c c' envVal happly
    dsimp only [concatAxis1Float64NDArrayImpl, RuleImpl] at happly
    obtain ⟨hres, _⟩ := Prod.mk.inj happly
    obtain ⟨ok, hw_pl⟩ := concatAxis1FloatNDArrayResult_ok_inv hres
    have hw : w = ok.output := hw_pl.down
    subst hw
    have hdtc1 := (envVal.metadata (ty := .privNDArray) .here).shape.2.2.2
    have hdtc2 :=
      (envVal.metadata (ty := .privNDArray) (.there .here)).shape.2.2.2
    have hv1 : (env.lookup .here).value = .float64 ok.raw1 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1, ok.hdom1]; rfl)
    have hv2 : (env.lookup (.there .here)).value = .float64 ok.raw2 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2, ok.hdom2]; rfl)
    refine ⟨?_, ?_, ?_, ?_⟩
    · refine ⟨RawNDArray.concatAxis1Float_valid ok.raw1 ok.raw2,
              ?_, ?_, rfl⟩
      · show shapeValid [.record, .fixed (ok.D + ok.M)]
          (RawNDArray.concatAxis1Float ok.raw1 ok.raw2).shape
        have hsh1 := (envVal.metadata (ty := .privNDArray) .here).shape.2.1
        have hsh2 := (envVal.metadata (ty := .privNDArray)
                        (.there .here)).shape.2.1
        rw [hv1] at hsh1
        rw [hv2] at hsh2
        change shapeValid (env.lookup .here).pshape ok.raw1.shape at hsh1
        change shapeValid (env.lookup (.there .here)).pshape
          ok.raw2.shape at hsh2
        rw [ok.hp1] at hsh1
        rw [ok.hp2] at hsh2
        obtain ⟨n1, hraw1sh⟩ :=
          shapeValid_record_fixed_inv hsh1
        obtain ⟨n2, hraw2sh⟩ :=
          shapeValid_record_fixed_inv hsh2
        unfold RawNDArray.concatAxis1Float
        rw [show (ok.raw1.shape[1]?).getD 0 = ok.D from by
              rw [hraw1sh]; rfl,
            show (ok.raw2.shape[1]?).getD 0 = ok.M from by
              rw [hraw2sh]; rfl]
        rw [RawNDArray.mapAxis0Binary_shape]
        show shapeValid [.record, .fixed (ok.D + ok.M)] [_, ok.D + ok.M]
        exact ⟨rfl, trivial⟩
      · show hasOneRecordAxis [.record, .fixed (ok.D + ok.M)]
        simp [hasOneRecordAxis]
    · intro rec hrec
      exact NDArrayDomain.checkRawRecord_top_float64
        (RawNDArrayValue.recordsAlongBottom_dtype _ _ rec hrec)
    · -- size: concatAxis1 output records.length = min(n1, n2) ≤ n1 = input1 records
      have hsh1 := (envVal.metadata (ty := .privNDArray) .here).shape.2.1
      rw [hv1, RawNDArrayValue.shape_float64] at hsh1
      have hsh1_rw : shapeValid [.record, .fixed ok.D] ok.raw1.shape := ok.hp1 ▸ hsh1
      obtain ⟨n1, hraw1sh⟩ := shapeValid_record_fixed_inv hsh1_rw
      have hsz1 : (env.lookup .here).SizeValid := (envVal.metadata .here).size
      unfold PrivNDArray.SizeValid at hsz1 ⊢
      show recordsCappedBy ok.output.maxRecords _
      change recordsCappedBy (env.lookup .here).maxRecords _
      apply recordsCappedBy_of_length_le hsz1
      have hsh_out : shapeValid [.record, .fixed (ok.D + ok.M)]
          (RawNDArray.concatAxis1Float ok.raw1 ok.raw2).shape := by
        unfold RawNDArray.concatAxis1Float
        rw [show (ok.raw1.shape[1]?).getD 0 = ok.D from by rw [hraw1sh]; rfl,
            show (ok.raw2.shape[1]?).getD 0 = ok.M from by
              have hsh2 := (envVal.metadata (ty := .privNDArray)
                              (.there .here)).shape.2.1
              rw [hv2, RawNDArrayValue.shape_float64] at hsh2
              have hsh2_rw : shapeValid [.record, .fixed ok.M] ok.raw2.shape :=
                ok.hp2 ▸ hsh2
              obtain ⟨_, hraw2sh⟩ := shapeValid_record_fixed_inv hsh2_rw
              rw [hraw2sh]; rfl,
            RawNDArray.mapAxis0Binary_shape]
        exact ⟨rfl, trivial⟩
      change ((RawNDArrayValue.float64 (RawNDArray.concatAxis1Float
                ok.raw1 ok.raw2)).recordsAlongBottom [.record, .fixed (ok.D + ok.M)]).length ≤
             ((env.lookup .here).value.recordsAlongBottom (env.lookup .here).pshape).length
      simp only [RawNDArrayValue.recordsAlongBottom_float64, List.length_map]
      rw [hv1, ok.hp1,
          RawNDArrayValue.recordsAlongBottom_float64, List.length_map,
          RawNDArray.recordsAlongBottom_length _ _ hsh_out,
          RawNDArray.recordsAlongBottom_length _ _ hsh1_rw, hraw1sh]
      show ((RawNDArray.concatAxis1Float ok.raw1 ok.raw2).shape[0]?).getD 0 ≤ n1
      unfold RawNDArray.concatAxis1Float
      rw [RawNDArray.mapAxis0Binary_shape, List.length_zipWith]
      show min ok.raw1.splitAxis0.length ok.raw2.splitAxis0.length ≤ n1
      have hsplit1 : ok.raw1.splitAxis0.length = n1 :=
        RawNDArray.splitAxis0_length hraw1sh
      omega
    · simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have hvalid_env := hinv.valid
    have hvalid_env' := hinv.valid'
    dsimp only [concatAxis1Float64NDArrayImpl, RuleImpl] at happly₁ happly₂
    obtain ⟨hres₁, _⟩ := Prod.mk.inj happly₁
    obtain ⟨hres₂, _⟩ := Prod.mk.inj happly₂
    obtain ⟨ok, hw_pl⟩ := concatAxis1FloatNDArrayResult_ok_inv hres₁
    obtain ⟨ok', hw_pl'⟩ := concatAxis1FloatNDArrayResult_ok_inv hres₂
    have hw : w = ok.output := hw_pl.down
    have hw' : w' = ok'.output := hw_pl'.down
    subst hw; subst hw'
    obtain ⟨hps1, ha1, _, _, _⟩ := hctrl.lookup .here
    obtain ⟨hps2, ha2, _, _, _⟩ := hctrl.lookup (.there .here)
    have ⟨_hva1, hsh1, _, hdtc1⟩ :=
      (hvalid_env.metadata (ty := .privNDArray) .here).shape
    have ⟨_hva2, hsh2, _, hdtc2⟩ :=
      (hvalid_env.metadata (ty := .privNDArray) (.there .here)).shape
    have ⟨_hva1', hsh1', _, hdtc1'⟩ :=
      (hvalid_env'.metadata (ty := .privNDArray) .here).shape
    have ⟨_hva2', hsh2', _, hdtc2'⟩ :=
      (hvalid_env'.metadata (ty := .privNDArray) (.there .here)).shape
    have hv1 : (env.lookup .here).value = .float64 ok.raw1 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1, ok.hdom1]; rfl)
    have hv2 : (env.lookup (.there .here)).value = .float64 ok.raw2 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2, ok.hdom2]; rfl)
    have hv1' : (env'.lookup .here).value = .float64 ok'.raw1 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1', ok'.hdom1]; rfl)
    have hv2' : (env'.lookup (.there .here)).value = .float64 ok'.raw2 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2', ok'.hdom2]; rfl)
    rw [hv1] at hsh1; rw [hv2] at hsh2
    rw [hv1'] at hsh1'; rw [hv2'] at hsh2'
    change shapeValid (env.lookup .here).pshape ok.raw1.shape at hsh1
    change shapeValid (env.lookup (.there .here)).pshape
      ok.raw2.shape at hsh2
    change shapeValid (env'.lookup .here).pshape ok'.raw1.shape at hsh1'
    change shapeValid (env'.lookup (.there .here)).pshape
      ok'.raw2.shape at hsh2'
    rw [ok.hp1] at hsh1; rw [ok.hp2] at hsh2
    rw [ok'.hp1] at hsh1'; rw [ok'.hp2] at hsh2'
    obtain ⟨n1, hraw1sh⟩ := shapeValid_record_fixed_inv hsh1
    obtain ⟨n2, hraw2sh⟩ := shapeValid_record_fixed_inv hsh2
    obtain ⟨n1', hraw1sh'⟩ := shapeValid_record_fixed_inv hsh1'
    obtain ⟨n2', hraw2sh'⟩ := shapeValid_record_fixed_inv hsh2'
    refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
    have hD : ok.D = ok'.D := by
      have := hps1
      rw [ok.hp1, ok'.hp1] at this
      injection this with _ h
      injection h with hd _
      injection hd
    have hM : ok.M = ok'.M := by
      have := hps2
      rw [ok.hp2, ok'.hp2] at this
      injection this with _ h
      injection h with hm _
      injection hm
    have halign : (env.lookup .here).align = (env.lookup (.there .here)).align :=
      ok.halign
    have hfin1 : RecordCap.privNDArray.HasSourceBound
        (env.lookup .here) :=
      trivial
    obtain ⟨σ, kind, xs, ys, proj₁, proj₂,
            h1xs, h1ys, h2xs, h2ys, hxsys, hkind, _, _⟩ :=
      hinv.sourceAlign.sharedSources.sharedSourceOfRef
        (.privNDArray) (.privNDArray) .here (.there .here)
        rfl rfl halign hfin1
    have hn_env : n1 = n2 := by
      have hl1 : (ok.raw1.recordsAlongBottom
          (env.lookup .here).pshape).length = xs.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv1 h1xs rfl
      have hl2 : (ok.raw2.recordsAlongBottom
          (env.lookup (.there .here)).pshape).length = xs.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv2 h2xs rfl
      rw [ok.hp1] at hl1; rw [ok.hp2] at hl2
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw1sh]; show shapeValid _ [n1, ok.D];
            exact ⟨rfl, trivial⟩)] at hl1
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw2sh]; show shapeValid _ [n2, ok.M];
            exact ⟨rfl, trivial⟩)] at hl2
      rw [hraw1sh] at hl1; rw [hraw2sh] at hl2
      rw [show (recordCount [.record, .fixed ok.D]
          [n1, ok.D]) = n1 from rfl] at hl1
      rw [show (recordCount [.record, .fixed ok.M]
          [n2, ok.M]) = n2 from rfl] at hl2
      rw [hl1, hl2]
    have hn_env' : n1' = n2' := by
      have hl1 : (ok'.raw1.recordsAlongBottom
          (env'.lookup .here).pshape).length = ys.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv1' h1ys rfl
      have hl2 : (ok'.raw2.recordsAlongBottom
          (env'.lookup (.there .here)).pshape).length = ys.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv2' h2ys rfl
      rw [ok'.hp1] at hl1; rw [ok'.hp2] at hl2
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw1sh']; show shapeValid _ [n1', ok'.D];
            exact ⟨rfl, trivial⟩)] at hl1
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw2sh']; show shapeValid _ [n2', ok'.M];
            exact ⟨rfl, trivial⟩)] at hl2
      rw [hraw1sh'] at hl1; rw [hraw2sh'] at hl2
      rw [show (recordCount [.record, .fixed ok'.D]
          [n1', ok'.D]) = n1' from rfl] at hl1
      rw [show (recordCount [.record, .fixed ok'.M]
          [n2', ok'.M]) = n2' from rfl] at hl2
      rw [hl1, hl2]
    subst hn_env; subst hn_env'
    have hraw1_n1 : ok.raw1.shape = [n1, ok.D] := hraw1sh
    have hraw2_n1 : ok.raw2.shape = [n1, ok.M] := hraw2sh
    have hraw1_n1' : ok'.raw1.shape = [n1', ok'.D] := hraw1sh'
    have hraw2_n1' : ok'.raw2.shape = [n1', ok'.M] := hraw2sh'
    show Metric.lcs.dist
      ((ConcatAxis1Ok.output ok).value.recordsAlongBottom
        [.record, .fixed (ok.D + ok.M)])
      ((ConcatAxis1Ok.output ok').value.recordsAlongBottom
        [.record, .fixed (ok'.D + ok'.M)]) ≤
      (env.lookup .here).bound
    simp only [ConcatAxis1Ok.output]
    rw [hv1, hv2, hv1', hv2']
    simp only [RawNDArrayValue.concatAxis1Float]
    rw [recordsAlongBottom_concatAxis1Float_recordHead _ _ hraw1_n1 hraw2_n1,
        recordsAlongBottom_concatAxis1Float_recordHead _ _
          hraw1_n1' hraw2_n1']
    have h1xs_f : (RawNDArrayValue.float64 ok.raw1).recordsAlongBottom
        [.record, .fixed ok.D] =
          xs.map (fun x => (env.lookup .here).storage.valueRecord (proj₁ x)) := by
      have h1xs_records : (env.lookup .here).records = xs.map proj₁ := by
        simpa [RecordCap.privNDArray] using h1xs
      have hr := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env.lookup .here)
      rw [hv1, ok.hp1, h1xs_records, List.map_map] at hr
      exact hr
    have h2xs_f : (RawNDArrayValue.float64 ok.raw2).recordsAlongBottom
        [.record, .fixed ok.M] =
          xs.map (fun x =>
            (env.lookup (.there .here)).storage.valueRecord (proj₂ x)) := by
      have h2xs_records : (env.lookup (.there .here)).records = xs.map proj₂ := by
        simpa [RecordCap.privNDArray] using h2xs
      have hr := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env.lookup (.there .here))
      rw [hv2, ok.hp2, h2xs_records, List.map_map] at hr
      exact hr
    have h1ys_f : (RawNDArrayValue.float64 ok'.raw1).recordsAlongBottom
        [.record, .fixed ok'.D] =
          ys.map (fun y => (env.lookup .here).storage.valueRecord (proj₁ y)) := by
      have h1ys_records : (env'.lookup .here).records = ys.map proj₁ := by
        simpa [RecordCap.privNDArray] using h1ys
      have hr := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env'.lookup .here)
      rw [hv1', ok'.hp1, h1ys_records, List.map_map] at hr
      rw [← PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq (hctrl.lookup .here))] at hr
      exact hr
    have h2ys_f : (RawNDArrayValue.float64 ok'.raw2).recordsAlongBottom
        [.record, .fixed ok'.M] =
          ys.map (fun y =>
            (env.lookup (.there .here)).storage.valueRecord (proj₂ y)) := by
      have h2ys_records : (env'.lookup (.there .here)).records =
          ys.map proj₂ := by
        simpa [RecordCap.privNDArray] using h2ys
      have hr := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env'.lookup (.there .here))
      rw [hv2', ok'.hp2, h2ys_records, List.map_map] at hr
      rw [← PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq (hctrl.lookup (.there .here)))] at hr
      exact hr
    rw [← hD] at h1ys_f
    rw [← hM] at h2ys_f
    rw [← hD, ← hM]
    rw [h1xs_f, h2xs_f, h1ys_f, h2ys_f,
        List.zipWith_map_same, List.zipWith_map_same]
    change lcsDist (xs.map _) (ys.map _) ≤ _
    exact (lcsDist_map_le _ _ _).trans
      (kind.lcs_bound_of_mode (hkind.trans rfl) hxsys)
  align_sound := by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hctrl := hinv.control
    have hvalid := hinv.valid
    have hvalid' := hinv.valid'
    have coreInv := hinv.sourceAlign
    dsimp only [concatAxis1Float64NDArrayImpl, RuleImpl] at h₁ h₂
    obtain ⟨hres₁, _⟩ := Prod.mk.inj h₁
    obtain ⟨hres₂, _⟩ := Prod.mk.inj h₂
    obtain ⟨ok, hw_pl⟩ := concatAxis1FloatNDArrayResult_ok_inv hres₁
    obtain ⟨ok', hw_pl'⟩ := concatAxis1FloatNDArrayResult_ok_inv hres₂
    have hw : w = ok.output := hw_pl.down
    have hw' : w' = ok'.output := hw_pl'.down
    subst hw; subst hw'
    obtain ⟨hps1, ha1, _, _, _⟩ := hctrl.lookup .here
    obtain ⟨hps2, ha2, _, _, _⟩ := hctrl.lookup (.there .here)
    have ⟨_hva1, hsh1, _, hdtc1⟩ :=
      (hvalid.metadata (ty := .privNDArray) .here).shape
    have ⟨_hva2, hsh2, _, hdtc2⟩ :=
      (hvalid.metadata (ty := .privNDArray) (.there .here)).shape
    have ⟨_hva1', hsh1', _, hdtc1'⟩ :=
      (hvalid'.metadata (ty := .privNDArray) .here).shape
    have ⟨_hva2', hsh2', _, hdtc2'⟩ :=
      (hvalid'.metadata (ty := .privNDArray) (.there .here)).shape
    have hv1 : (env.lookup .here).value = .float64 ok.raw1 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1, ok.hdom1]; rfl)
    have hv2 : (env.lookup (.there .here)).value = .float64 ok.raw2 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2, ok.hdom2]; rfl)
    have hv1' : (env'.lookup .here).value = .float64 ok'.raw1 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1', ok'.hdom1]; rfl)
    have hv2' : (env'.lookup (.there .here)).value = .float64 ok'.raw2 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2', ok'.hdom2]; rfl)
    rw [hv1] at hsh1; rw [hv2] at hsh2
    rw [hv1'] at hsh1'; rw [hv2'] at hsh2'
    change shapeValid (env.lookup .here).pshape ok.raw1.shape at hsh1
    change shapeValid (env.lookup (.there .here)).pshape
      ok.raw2.shape at hsh2
    change shapeValid (env'.lookup .here).pshape ok'.raw1.shape at hsh1'
    change shapeValid (env'.lookup (.there .here)).pshape
      ok'.raw2.shape at hsh2'
    rw [ok.hp1] at hsh1; rw [ok.hp2] at hsh2
    rw [ok'.hp1] at hsh1'; rw [ok'.hp2] at hsh2'
    obtain ⟨n1, hraw1sh⟩ := shapeValid_record_fixed_inv hsh1
    obtain ⟨n2, hraw2sh⟩ := shapeValid_record_fixed_inv hsh2
    obtain ⟨n1', hraw1sh'⟩ := shapeValid_record_fixed_inv hsh1'
    obtain ⟨n2', hraw2sh'⟩ := shapeValid_record_fixed_inv hsh2'
    have hD : ok.D = ok'.D := by
      have := hps1
      rw [ok.hp1, ok'.hp1] at this
      injection this with _ h
      injection h with hd _
      injection hd
    have hM : ok.M = ok'.M := by
      have := hps2
      rw [ok.hp2, ok'.hp2] at this
      injection this with _ h
      injection h with hm _
      injection hm
    have halign : (env.lookup .here).align =
        (env.lookup (.there .here)).align := ok.halign
    have hfin1 : RecordCap.privNDArray.HasSourceBound
        (env.lookup .here) :=
      trivial
    have hn_env : n1 = n2 := by
      obtain ⟨_σ, _kind, xs, _ys, proj₁, proj₂,
              h1xs, _h1ys, h2xs, _h2ys, _, _, _, _⟩ :=
        coreInv.sharedSources.sharedSourceOfRef
          (.privNDArray) (.privNDArray) .here (.there .here)
          rfl rfl halign hfin1
      have hl1 : (ok.raw1.recordsAlongBottom
          (env.lookup .here).pshape).length = xs.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv1 h1xs rfl
      have hl2 : (ok.raw2.recordsAlongBottom
          (env.lookup (.there .here)).pshape).length = xs.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv2 h2xs rfl
      rw [ok.hp1] at hl1; rw [ok.hp2] at hl2
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw1sh]; show shapeValid _ [n1, ok.D];
            exact ⟨rfl, trivial⟩)] at hl1
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw2sh]; show shapeValid _ [n2, ok.M];
            exact ⟨rfl, trivial⟩)] at hl2
      rw [hraw1sh] at hl1; rw [hraw2sh] at hl2
      rw [show (recordCount [.record, .fixed ok.D]
          [n1, ok.D]) = n1 from rfl] at hl1
      rw [show (recordCount [.record, .fixed ok.M]
          [n2, ok.M]) = n2 from rfl] at hl2
      rw [hl1, hl2]
    have hn_env' : n1' = n2' := by
      obtain ⟨_σ, _kind, _xs, ys, proj₁, proj₂,
              _h1xs, h1ys, _h2xs, h2ys, _, _, _, _⟩ :=
        coreInv.sharedSources.sharedSourceOfRef
          (.privNDArray) (.privNDArray) .here (.there .here)
          rfl rfl halign hfin1
      have hl1 : (ok'.raw1.recordsAlongBottom
          (env'.lookup .here).pshape).length = ys.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv1' h1ys rfl
      have hl2 : (ok'.raw2.recordsAlongBottom
          (env'.lookup (.there .here)).pshape).length = ys.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv2' h2ys rfl
      rw [ok'.hp1] at hl1; rw [ok'.hp2] at hl2
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw1sh']; show shapeValid _ [n1', ok'.D];
            exact ⟨rfl, trivial⟩)] at hl1
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw2sh']; show shapeValid _ [n2', ok'.M];
            exact ⟨rfl, trivial⟩)] at hl2
      rw [hraw1sh'] at hl1; rw [hraw2sh'] at hl2
      rw [show (recordCount [.record, .fixed ok'.D]
          [n1', ok'.D]) = n1' from rfl] at hl1
      rw [show (recordCount [.record, .fixed ok'.M]
          [n2', ok'.M]) = n2' from rfl] at hl2
      rw [hl1, hl2]
    subst hn_env; subst hn_env'
    have hraw1_n1 : ok.raw1.shape = [n1, ok.D] := hraw1sh
    have hraw2_n1 : ok.raw2.shape = [n1, ok.M] := hraw2sh
    have hraw1_n1' : ok'.raw1.shape = [n1', ok'.D] := hraw1sh'
    have hraw2_n1' : ok'.raw2.shape = [n1', ok'.M] := hraw2sh'
    refine alignBinaryViewSidecar coreInv .here (.there .here)
      RecordCap.privNDArray RecordCap.privNDArray RecordCap.privNDArray
      (fun r1 r2 =>
        liftConcatFloat64 ok.D ok.M
          ((env.lookup .here).storage.valueRecord r1)
          ((env.lookup (.there .here)).storage.valueRecord r2))
      rfl rfl halign
      ?_h_records ?_h_records' hmono
      (Zip2ViewMetricMode.lcsZip rfl rfl
        (fun _ => trivial)
        (Nat.le_refl _))
    case _h_records =>
      dsimp [ConcatAxis1Ok.output, PrivNDArray.records,
        PrivNDArrayStorage.records]
      rw [hv1, hv2]
      simp only [RawNDArrayValue.concatAxis1Float]
      rw [
          recordsAlongBottom_concatAxis1Float_recordHead _ _
            hraw1_n1 hraw2_n1]
      have hrec1 := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env.lookup .here)
      have hrec2 := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env.lookup (.there .here))
      rw [hv1, ok.hp1] at hrec1
      rw [hv2, ok.hp2] at hrec2
      rw [hrec1, hrec2, List.zipWith_map]
    case _h_records' =>
      dsimp [ConcatAxis1Ok.output, PrivNDArray.records,
        PrivNDArrayStorage.records]
      rw [hv1', hv2', hD, hM]
      simp only [RawNDArrayValue.concatAxis1Float]
      rw [
          recordsAlongBottom_concatAxis1Float_recordHead _ _
            hraw1_n1' hraw2_n1']
      have hrec1 := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env'.lookup .here)
      have hrec2 := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env'.lookup (.there .here))
      rw [hv1', ok'.hp1] at hrec1
      rw [hv2', ok'.hp2] at hrec2
      rw [← PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq (hctrl.lookup .here))] at hrec1
      rw [← PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq (hctrl.lookup (.there .here)))] at hrec2
      rw [hrec1, hrec2, List.zipWith_map]

end PrivJail
