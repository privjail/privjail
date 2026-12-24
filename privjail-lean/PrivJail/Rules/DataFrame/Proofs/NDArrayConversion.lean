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
import PrivJail.Raw.Pandas.Proofs.Primitive
import PrivJail.Rules.DataFrame.Impls.NDArrayConversion
import PrivJail.PrivTerm.DataFrame
import PrivJail.PrivTerm.NDArray

noncomputable section

namespace PrivJail

/-! Domain lemmas for DataFrame-derived Int64 magnitude metadata. -/

theorem NDArrayDomain.checkRawRecord_int64_linf
    {r : RawNDArray Int64} {B : ℕ}
    (hlinf : ∀ c ∈ r.data, c.toInt.natAbs ≤ B) :
    NDArrayDomain.checkRawRecord (.int64 (some B) none none)
      (.int64 r) := by
  simp only [NDArrayDomain.checkRawRecord]
  constructor
  · intro B hB
    cases hB
    exact hlinf
  · constructor <;> simp

private theorem Int64.toInt_natAbs_le_machine (c : Int64) :
    c.toInt.natAbs ≤ 2 ^ 63 := by
  have hmin : -(2 ^ 63 : ℤ) ≤ c.toInt := by
    have h := Int64.minValue_le_toInt c
    rw [Int64.toInt_minValue] at h
    exact h
  have hmax : c.toInt ≤ (2 ^ 63 : ℤ) - 1 := by
    have h := Int64.toInt_le c
    rw [Int64.toInt_maxValue] at h
    exact h
  generalize hz : c.toInt = z at hmin hmax ⊢
  cases z <;> simp_all <;> omega

private theorem RawRow.cellInt_natAbs_le_machine (i : ℕ) (row : RawRow) :
    (RawRow.cellInt i row).natAbs ≤ 2 ^ 63 := by
  unfold RawRow.cellInt
  cases hcell : row[i]? with
  | none => simp
  | some cell =>
      cases cell with
      | int64 x => simpa using Int64.toInt_natAbs_le_machine x
      | uint64 _ => simp
      | bool _ => simp
      | string _ => simp
      | float64 _ => simp
      | missing => simp

private theorem ProdDomain.int64Linf_of_mem {pd : ProdDomain} {d : ValueDomain}
    (hd : d ∈ pd) : d.int64ColumnLinf ≤ pd.int64Linf := by
  induction pd with
  | nil => simp at hd
  | cons x xs ih =>
      simp only [ProdDomain.int64Linf]
      rcases List.mem_cons.mp hd with rfl | hd
      · exact Nat.le_max_left _ _
      · exact (ih hd).trans (Nat.le_max_right _ _)

private theorem cellInt_natAbs_le_int64Linf
    {pd : ProdDomain} {df : RawDataFrame} {i : Nat}
    (hdom : ProdDomain.checkDataFrame pd df)
    (hi : i < pd.length) :
    ∀ row ∈ df.rows, (RawRow.cellInt i row).natAbs ≤ pd.int64Linf := by
  intro row hrow
  let dom := pd[i]'hi
  have hpd : pd[i]? = some dom := List.getElem?_eq_getElem hi
  have hmem : dom ∈ pd := by
    dsimp [dom]
    exact List.getElem_mem _
  have hcol := ProdDomain.int64Linf_of_mem hmem
  have hmachine := RawRow.cellInt_natAbs_le_machine i row
  cases hmax : dom.intMaxAbs? with
  | none =>
      have hcol' : 2 ^ 63 ≤ pd.int64Linf := by
        simpa [ValueDomain.int64ColumnLinf, hmax] using hcol
      exact hmachine.trans hcol'
  | some C =>
      obtain ⟨d, hdomEq, hdmax⟩ := ValueDomain.intMaxAbs?_eq_some hmax
      have hpd' : pd[i]? = some (.int64 (.intRange d)) := by
        simpa [hdomEq] using hpd
      have hcell := hdom.2 i (.int64 (.intRange d)) hpd' row hrow
      have hdecl : (RawRow.cellInt i row).natAbs ≤ C := by
        unfold RawRow.cellInt
        cases hrowget : row[i]? with
        | none => simp [hrowget] at hcell
        | some cell =>
            cases cell with
            | int64 x =>
                simp [hrowget] at hcell
                exact IntDomain.contains_natAbs_le hdmax hcell
            | uint64 x => simp [hrowget] at hcell
            | bool b => simp [hrowget] at hcell
            | string s => simp [hrowget] at hcell
            | float64 b => simp [hrowget] at hcell
            | missing => simp [hrowget] at hcell
      have hcol' : min C (2 ^ 63) ≤ pd.int64Linf := by
        simpa [ValueDomain.int64ColumnLinf, hmax] using hcol
      exact (Nat.le_min.mpr ⟨hdecl, hmachine⟩).trans hcol'

/-! Record-view bridges for DataFrame-to-NDArray conversions. -/

/-- `RawDataFrame.toInt64NDArray ncols` viewed through
    `recordsAlongBottom [.record, .fixed ncols]` equals the row map. -/
theorem RawDataFrame.toInt64NDArray_recordsAlongBottom
    (df : RawDataFrame) (ncols : ℕ) :
    (df.toInt64NDArray ncols).recordsAlongBottom [.record, .fixed ncols] =
      df.rows.map (RawRow.toInt64NDArrayRow ncols) := by
  rw [RawNDArray.recordsAlongBottom_record_head]
  exact RawDataFrame.toInt64NDArray_splitAxis0 df ncols

/-- Float mirror of `RawDataFrame.toInt64NDArray_recordsAlongBottom`. -/
theorem RawDataFrame.toFloat64NDArray_recordsAlongBottom
    (df : RawDataFrame) (ncols : ℕ) :
    (df.toFloat64NDArray ncols).recordsAlongBottom [.record, .fixed ncols] =
      df.rows.map (RawRow.toFloat64NDArrayRow ncols) := by
  rw [RawNDArray.recordsAlongBottom_record_head]
  exact RawDataFrame.toFloat64NDArray_splitAxis0 df ncols

/-- Lift the int64 DataFrame conversion bridge through the runtime dtype
    wrapper. -/
theorem RawNDArrayValue.recordsAlongBottom_toInt64NDArray
    (df : RawDataFrame) (ncols : ℕ) :
    (RawNDArrayValue.int64 (df.toInt64NDArray ncols)).recordsAlongBottom
        [.record, .fixed ncols] =
      df.rows.map (fun row =>
        RawNDArrayValue.int64 (RawRow.toInt64NDArrayRow ncols row)) := by
  rw [RawNDArrayValue.recordsAlongBottom_int64,
      RawDataFrame.toInt64NDArray_recordsAlongBottom,
      List.map_map]
  rfl

/-- Lift the float64 DataFrame conversion bridge through the runtime dtype
    wrapper. -/
theorem RawNDArrayValue.recordsAlongBottom_toFloat64NDArray
    (df : RawDataFrame) (ncols : ℕ) :
    (RawNDArrayValue.float64 (df.toFloat64NDArray ncols)).recordsAlongBottom
        [.record, .fixed ncols] =
      df.rows.map (fun row =>
        RawNDArrayValue.float64 (RawRow.toFloat64NDArrayRow ncols row)) := by
  rw [RawNDArrayValue.recordsAlongBottom_float64,
      RawDataFrame.toFloat64NDArray_recordsAlongBottom,
      List.map_map]
  rfl

def dataFrameToInt64NDArrayRuleSound : RuleSoundness dataFrameToInt64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [dataFrameToInt64NDArrayImpl, RuleImpl]
    cases (env.lookup .here).unit with
    | row => split_ifs <;> rfl
    | user _ _ => rfl)
  control_sound := control_sound_same_counter (by
    intro env k
    dsimp only [dataFrameToInt64NDArrayImpl, RuleImpl]
    cases (env.lookup .here).unit with
    | row => split_ifs <;> rfl
    | user _ _ => rfl) (by
    intro env env' k ctx
    obtain ⟨ha, hdom, hb, _, hu, hmr⟩ := ctx.control.lookup .here
    dsimp only [dataFrameToInt64NDArrayImpl, RuleImpl]
    cases hu_v : (env.lookup .here).unit with
    | user k mf =>
        have hu_v' : (env'.lookup .here).unit = .user k mf := hu ▸ hu_v
        simp [ResultControlRel,  hu_v']
    | row =>
        have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
        by_cases hAll : (env.lookup .here).domain.allInt = true
        · have hAll' : (env'.lookup .here).domain.allInt = true := by rw [← hdom]; exact hAll
          simp [ResultControlRel,  hu_v',  hAll', ControlRel,
                 PrivNDArray.ControlRel, ha, hb, hdom, hmr]
        · have hAll' : ¬ ((env'.lookup .here).domain.allInt = true) := by rw [← hdom]; exact hAll
          simp [ResultControlRel,  hu_v', hAll, hAll'])
  metadata_sound := by
    intro env w c c' envVal h_apply
    refine { shape := ?_, domain := ?_, size := ?_, provenance := ?_ }
    · -- shape
      dsimp only [dataFrameToInt64NDArrayImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          by_cases hAll : (env.lookup .here).domain.allInt = true
          · simp [hu_v, hAll] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            refine ⟨?_, ?_, ?_, rfl⟩
            · show (RawNDArrayValue.int64
                      (RawDataFrame.toInt64NDArray (env.lookup .here).value
                                            (env.lookup .here).domain.length)).Valid
              exact RawDataFrame.toInt64NDArray_valid _ _
            · show shapeValid [.record, .fixed (env.lookup .here).domain.length]
                              [_, (env.lookup .here).domain.length]
              show shapeValid [.fixed (env.lookup .here).domain.length]
                              [(env.lookup .here).domain.length]
              exact ⟨rfl, trivial⟩
            · show hasOneRecordAxis [.record, .fixed (env.lookup .here).domain.length]
              simp [hasOneRecordAxis]
          · simp [hu_v, hAll] at h_apply
    · -- domain
      dsimp only [dataFrameToInt64NDArrayImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          by_cases hAll : (env.lookup .here).domain.allInt = true
          · simp [hu_v, hAll] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            show ∀ rec ∈ _, NDArrayDomain.checkRawRecord _ rec
            intro rec hrec
            have hdtype := RawNDArrayValue.recordsAlongBottom_dtype _ _ rec hrec
            cases rec with
            | int64 r =>
                apply NDArrayDomain.checkRawRecord_int64_linf
                intro c hc
                rw [RawNDArrayValue.recordsAlongBottom_toInt64NDArray] at hrec
                obtain ⟨row, hrow, hr⟩ := List.mem_map.mp hrec
                cases hr
                simp only [RawRow.toInt64NDArrayRow] at hc
                rw [RawRow.toInt64List] at hc
                obtain ⟨j, hj, hcj⟩ := List.mem_map.mp hc
                have hjlt : j < (env.lookup .here).domain.length :=
                  List.mem_range.mp hj
                cases hcj
                have hdom := (envVal.metadata .here).domain
                have hcell := cellInt_natAbs_le_int64Linf hdom hjlt row hrow
                cases hx : row[j]? with
                | none =>
                    simp [RawRow.cellInt, hx] at hcell ⊢
                | some cell =>
                    cases cell with
                    | int64 x =>
                        simp [RawRow.cellInt, hx] at hcell ⊢
                        exact hcell
                    | uint64 x => simp [RawRow.cellInt, hx] at hcell ⊢
                    | bool b => simp [RawRow.cellInt, hx] at hcell ⊢
                    | string s => simp [RawRow.cellInt, hx] at hcell ⊢
                    | float64 b => simp [RawRow.cellInt, hx] at hcell ⊢
                    | missing => simp [RawRow.cellInt, hx] at hcell ⊢
            | float64 _ => simp [RawNDArrayValue.dtype] at hdtype
            | uint64 _ => simp [RawNDArrayValue.dtype] at hdtype
          · simp [hu_v, hAll] at h_apply
    · -- size: the Int64 NDArray output has one record per DataFrame row
      have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
      simp only [PrivDataFrame.SizeValid] at hsz
      have hsz_rows : recordsCappedBy (env.lookup .here).maxRecords
          (env.lookup .here).value.rows := hsz.1
      dsimp only [dataFrameToInt64NDArrayImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          by_cases hAll : (env.lookup .here).domain.allInt = true
          · simp [hu_v, hAll] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            show recordsCappedBy (env.lookup .here).maxRecords
              ((RawNDArrayValue.int64 _).recordsAlongBottom _)
            rw [RawNDArrayValue.recordsAlongBottom_toInt64NDArray]
            exact recordsCappedBy_of_length_eq hsz_rows (by simp [List.length_map])
          · simp [hu_v, hAll] at h_apply
    · -- provenance
      dsimp only [dataFrameToInt64NDArrayImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          by_cases hAll : (env.lookup .here).domain.allInt = true
          · simp [hu_v, hAll] at h_apply
            obtain ⟨hw, _⟩ := h_apply
            subst hw
            simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
          · simp [hu_v, hAll] at h_apply
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have happly₁ := hrun
    have happly₂ := hrun'
    obtain ⟨_, hdom, _, _, hu, _⟩ := hinv.control.lookup .here
    dsimp only [dataFrameToInt64NDArrayImpl, RuleImpl] at happly₁ happly₂
    cases hu_v : (env.lookup .here).unit with
    | user _ _ => simp [hu_v] at happly₁
    | row =>
        have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
        by_cases hAll : (env.lookup .here).domain.allInt = true
        · have hAll' : (env'.lookup .here).domain.allInt = true := by
            rw [← hdom]; exact hAll
          simp [hu_v, hAll] at happly₁
          simp [hu_v', hAll'] at happly₂
          obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
          cases hw; cases hw'
          obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
          rw [hu_v] at hdist
          change lcsDist (env.lookup .here).value.rows
                         (env'.lookup .here).value.rows
                ≤ (env.lookup .here).bound at hdist
          refine ⟨PrivNDArray.ControlRel.bound_eq hout, ?_⟩
          have hlen : (env.lookup .here).domain.length
                    = (env'.lookup .here).domain.length := by rw [hdom]
          show lcsDist _ _ ≤ (env.lookup .here).bound
          dsimp [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [← RawNDArrayValue.recordsAlongBottom_int64,
              ← RawNDArrayValue.recordsAlongBottom_int64]
          rw [RawNDArrayValue.recordsAlongBottom_toInt64NDArray,
              RawNDArrayValue.recordsAlongBottom_toInt64NDArray,
              ← hlen]
          exact (lcsDist_map_le _ _ _).trans hdist
        · simp [hu_v, hAll] at happly₁
  align_sound := (by
    intro env env' w w' k k' hinv hrun hrun' _hout hmono
    have h₁ := hrun
    have h₂ := hrun'
    obtain ⟨_, hdom, _, _, hu, _⟩ := hinv.control.lookup .here
    dsimp only [dataFrameToInt64NDArrayImpl, RuleImpl] at h₁ h₂
    cases hu_v : (env.lookup .here).unit with
    | user _ _ => simp [hu_v] at h₁
    | row =>
    have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
    by_cases hAll : (env.lookup .here).domain.allInt = true
    · have hAll' : (env'.lookup .here).domain.allInt = true := by rw [← hdom]; exact hAll
      simp [hu_v, hAll] at h₁
      simp [hu_v', hAll'] at h₂
      obtain ⟨hw, hc⟩ := h₁; obtain ⟨hw', hc'⟩ := h₂
      cases hw; cases hc; cases hw'; cases hc'
      refine alignPreserved hinv.sourceAlign .here
        .privDataFrame .privNDArray
        (fun row => RawNDArrayValue.int64
                      (RawRow.toInt64NDArrayRow (env.lookup .here).domain.length row))
        rfl rfl ?_h_records ?_h_records'
        (Nat.le_refl _)
        (RecordCap.recordMetricMode_privDataFrame_row _ hu_v)
        (fun xs ys => by
          rw [RecordCap.recordMetric_privDataFrame_row _ hu_v]
          exact lcsDist_map_le _ _ _)
        (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
          simp [ RecordMetricSpec.UserMapCoherentOn])
        (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
          simp [ RecordMetricSpec.UserMetadataCoherent])
        hmono trivial
      case _h_records =>
        show (RawNDArrayValue.int64 (RawDataFrame.toInt64NDArray _ _)).recordsAlongBottom _ = _
        exact RawNDArrayValue.recordsAlongBottom_toInt64NDArray _ _
      case _h_records' =>
        show (RawNDArrayValue.int64 (RawDataFrame.toInt64NDArray _ _)).recordsAlongBottom _ = _
        rw [RawNDArrayValue.recordsAlongBottom_toInt64NDArray]
        have hlen : (env.lookup .here).domain.length = (env'.lookup .here).domain.length := by
          rw [hdom]
        rw [hlen]
    · simp [hu_v, hAll] at h₁)

def dataFrameToFloat64NDArrayRuleSound : RuleSoundness dataFrameToFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [dataFrameToFloat64NDArrayImpl, RuleImpl]
    cases (env.lookup .here).unit with
    | row => split_ifs <;> rfl
    | user _ _ => rfl)
  control_sound := control_sound_same_counter (by
    intro env k
    dsimp only [dataFrameToFloat64NDArrayImpl, RuleImpl]
    cases (env.lookup .here).unit with
    | row => split_ifs <;> rfl
    | user _ _ => rfl) (by
    intro env env' k ctx
    obtain ⟨ha, hdom, hb, _, hu, hmr⟩ := ctx.control.lookup .here
    dsimp only [dataFrameToFloat64NDArrayImpl, RuleImpl]
    cases hu_v : (env.lookup .here).unit with
    | user k mf =>
        have hu_v' : (env'.lookup .here).unit = .user k mf := hu ▸ hu_v
        simp [ResultControlRel,  hu_v']
    | row =>
        have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
        by_cases hAll : (env.lookup .here).domain.allFloat = true
        · have hAll' : (env'.lookup .here).domain.allFloat = true := by rw [← hdom]; exact hAll
          simp [ResultControlRel,  hu_v',  hAll', ControlRel,
                 PrivNDArray.ControlRel, ha, hb, hdom, hmr]
        · have hAll' : ¬ ((env'.lookup .here).domain.allFloat = true) := by rw [← hdom]; exact hAll
          simp [ResultControlRel,  hu_v', hAll, hAll'])
  metadata_sound := by
    intro env w c c' envVal h_apply
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- shape
      dsimp only [dataFrameToFloat64NDArrayImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          by_cases hAll : (env.lookup .here).domain.allFloat = true
          · simp [hu_v, hAll] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            refine ⟨?_, ?_, ?_, rfl⟩
            · show (RawNDArrayValue.float64
                      (RawDataFrame.toFloat64NDArray (env.lookup .here).value
                                            (env.lookup .here).domain.length)).Valid
              exact RawDataFrame.toFloat64NDArray_valid _ _
            · show shapeValid [.record, .fixed (env.lookup .here).domain.length]
                              [_, (env.lookup .here).domain.length]
              show shapeValid [.fixed (env.lookup .here).domain.length]
                              [(env.lookup .here).domain.length]
              exact ⟨rfl, trivial⟩
            · show hasOneRecordAxis [.record, .fixed (env.lookup .here).domain.length]
              simp [hasOneRecordAxis]
          · simp [hu_v, hAll] at h_apply
    · -- domain
      dsimp only [dataFrameToFloat64NDArrayImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          by_cases hAll : (env.lookup .here).domain.allFloat = true
          · simp [hu_v, hAll] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            show ∀ rec ∈ _, NDArrayDomain.checkRawRecord _ rec
            intro rec hrec
            exact NDArrayDomain.checkRawRecord_top_float64
              (RawNDArrayValue.recordsAlongBottom_dtype _ _ rec hrec)
          · simp [hu_v, hAll] at h_apply
    · -- size: the Float64 NDArray output has one record per DataFrame row
      have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
      simp only [PrivDataFrame.SizeValid] at hsz
      have hsz_rows : recordsCappedBy (env.lookup .here).maxRecords
          (env.lookup .here).value.rows := hsz.1
      dsimp only [dataFrameToFloat64NDArrayImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          by_cases hAll : (env.lookup .here).domain.allFloat = true
          · simp [hu_v, hAll] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            show recordsCappedBy (env.lookup .here).maxRecords
              ((RawNDArrayValue.float64 _).recordsAlongBottom _)
            rw [RawNDArrayValue.recordsAlongBottom_toFloat64NDArray]
            exact recordsCappedBy_of_length_eq hsz_rows (by simp [List.length_map])
          · simp [hu_v, hAll] at h_apply
    · -- provenance
      dsimp only [dataFrameToFloat64NDArrayImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          by_cases hAll : (env.lookup .here).domain.allFloat = true
          · simp [hu_v, hAll] at h_apply
            obtain ⟨hw, _⟩ := h_apply
            subst hw
            simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
          · simp [hu_v, hAll] at h_apply
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have happly₁ := hrun
    have happly₂ := hrun'
    obtain ⟨_, hdom, _, _, hu, _⟩ := hinv.control.lookup .here
    dsimp only [dataFrameToFloat64NDArrayImpl, RuleImpl] at happly₁ happly₂
    cases hu_v : (env.lookup .here).unit with
    | user _ _ => simp [hu_v] at happly₁
    | row =>
        have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
        by_cases hAll : (env.lookup .here).domain.allFloat = true
        · have hAll' : (env'.lookup .here).domain.allFloat = true := by
            rw [← hdom]; exact hAll
          simp [hu_v, hAll] at happly₁
          simp [hu_v', hAll'] at happly₂
          obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
          cases hw; cases hw'
          obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
          rw [hu_v] at hdist
          change lcsDist (env.lookup .here).value.rows
                         (env'.lookup .here).value.rows
                ≤ (env.lookup .here).bound at hdist
          refine ⟨PrivNDArray.ControlRel.bound_eq hout, ?_⟩
          have hlen : (env.lookup .here).domain.length
                    = (env'.lookup .here).domain.length := by rw [hdom]
          show lcsDist _ _ ≤ (env.lookup .here).bound
          dsimp [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [← RawNDArrayValue.recordsAlongBottom_float64,
              ← RawNDArrayValue.recordsAlongBottom_float64]
          rw [RawNDArrayValue.recordsAlongBottom_toFloat64NDArray,
              RawNDArrayValue.recordsAlongBottom_toFloat64NDArray,
              ← hlen]
          exact (lcsDist_map_le _ _ _).trans hdist
        · simp [hu_v, hAll] at happly₁
  align_sound := (by
    intro env env' w w' k k' hinv hrun hrun' _hout hmono
    have h₁ := hrun
    have h₂ := hrun'
    obtain ⟨_, hdom, _, _, hu, _⟩ := hinv.control.lookup .here
    dsimp only [dataFrameToFloat64NDArrayImpl, RuleImpl] at h₁ h₂
    cases hu_v : (env.lookup .here).unit with
    | user _ _ => simp [hu_v] at h₁
    | row =>
    have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
    by_cases hAll : (env.lookup .here).domain.allFloat = true
    · have hAll' : (env'.lookup .here).domain.allFloat = true := by rw [← hdom]; exact hAll
      simp [hu_v, hAll] at h₁
      simp [hu_v', hAll'] at h₂
      obtain ⟨hw, hc⟩ := h₁; obtain ⟨hw', hc'⟩ := h₂
      cases hw; cases hc; cases hw'; cases hc'
      refine alignPreserved hinv.sourceAlign .here
        .privDataFrame .privNDArray
        (fun row => RawNDArrayValue.float64
                      (RawRow.toFloat64NDArrayRow (env.lookup .here).domain.length row))
        rfl rfl ?_h_records ?_h_records'
        (Nat.le_refl _)
        (RecordCap.recordMetricMode_privDataFrame_row _ hu_v)
        (fun xs ys => by
          rw [RecordCap.recordMetric_privDataFrame_row _ hu_v]
          exact lcsDist_map_le _ _ _)
        (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
          simp [ RecordMetricSpec.UserMapCoherentOn])
        (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
          simp [ RecordMetricSpec.UserMetadataCoherent])
        hmono trivial
      case _h_records =>
        show (RawNDArrayValue.float64 (RawDataFrame.toFloat64NDArray _ _)).recordsAlongBottom _ = _
        exact RawNDArrayValue.recordsAlongBottom_toFloat64NDArray _ _
      case _h_records' =>
        show (RawNDArrayValue.float64 (RawDataFrame.toFloat64NDArray _ _)).recordsAlongBottom _ = _
        rw [RawNDArrayValue.recordsAlongBottom_toFloat64NDArray]
        have hlen : (env.lookup .here).domain.length = (env'.lookup .here).domain.length := by
          rw [hdom]
        rw [hlen]
    · simp [hu_v, hAll] at h₁)

end PrivJail
