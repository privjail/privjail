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

import PrivJail.RecordSequence.Core

namespace PrivJail

noncomputable section

/-! ## PrivDataFrame record capability -/

/-- Row user-batch semantics packaged as a record-metric descriptor. -/
@[reducible] noncomputable def RecordMetricSpec.userBatchRows
    (key : ℕ) (maxFreq : Option ℕ) : RecordMetricSpec RawRow where
  metric := Metric.userBatchRows key
  Valid rows :=
    match maxFreq with
    | some m => userBoundedBatch key m rows
    | none => True
  filter_nonexp := Metric.userBatchRows_filter_nonexp key
  scale? := maxFreq
  userGrouping? := some
    { userId := RawRow.userKey key, maxFreq := maxFreq }
  metric_eq_lcs := by simp
  metric_eq_userBatchBy := by
    intro grouping hgrouping
    simp only [Option.some.injEq] at hgrouping
    subst grouping
    rfl
  scale_eq_one := by simp
  lcs_dist_le_scale_metric := by
    intro scale hscale xs ys hvalid hvalid'
    cases maxFreq with
    | none => simp at hscale
    | some m =>
        simp only [Option.some.injEq] at hscale
        subst scale
        exact userBatchRows_lcs_bridge hvalid hvalid'

@[reducible] def dataFrameRecordSpec : RecordSequenceSpec .privDataFrame where
  Row := RawRow
  records v := v.value.rows
  align v := v.align
  bound v := v.bound
  boundOpt v := some v.bound
  metricSpec v :=
    match v.unit with
    | .row => .lcs
    | .user key maxFreq => .userBatchRows key maxFreq
  hasSourceBound _ := True

@[reducible] def dataFrameRecordImpl : RecordSequenceImpl .privDataFrame where
  toRecordSequenceSpec := dataFrameRecordSpec
  control_align := fun h => h.1
  control_bound := fun h => h.2.2.1
  control_boundOpt := fun h => congrArg some h.2.2.1
  bound_of_boundOpt := Option.some.inj
  control_metricSpec := fun {v v'} h => by
    cases hu : v.unit with
    | row =>
        have hu' : v'.unit = DFPrivacyUnit.row := by
          rw [← PrivDataFrame.ControlRel.unit_eq h, hu]
        simp [dataFrameRecordSpec, hu, hu']
    | user key maxFreq =>
        have hu' : v'.unit = DFPrivacyUnit.user key maxFreq := by
          rw [← PrivDataFrame.ControlRel.unit_eq h, hu]
        simp [dataFrameRecordSpec, hu, hu']
  control_hasSourceBound := fun _ => by simp
  metadata_metric_valid := fun {v} hvalid => by
    cases hu : v.unit with
    | row => simp [dataFrameRecordSpec, hu, RecordMetricSpec.lcs]
    | user key maxFreq =>
        cases maxFreq with
        | none =>
            simp [dataFrameRecordSpec, hu, RecordMetricSpec.userBatchRows]
        | some m =>
            exact (by
              simpa [dataFrameRecordSpec, hu,
                RecordMetricSpec.userBatchRows,
                PrivDataFrame.SizeValid] using hvalid.size.2)
  boundRel_records_dist := fun {v v'} hbnd _ => by
    obtain ⟨_, hdist⟩ := hbnd
    cases hu : v.unit with
    | row => simpa [dataFrameRecordSpec, hu] using hdist
    | user key maxFreq =>
        simpa [dataFrameRecordSpec, hu, RecordMetricSpec.userBatchRows]
          using hdist

@[simp] theorem dataFrame_records_eq (v : PrivDataFrame) :
    dataFrameRecordSpec.records v = v.value.rows := rfl

@[simp] theorem dataFrame_align_eq (v : PrivDataFrame) :
    dataFrameRecordSpec.align v = v.align := rfl

@[simp] theorem dataFrame_bound_eq (v : PrivDataFrame) :
    dataFrameRecordSpec.bound v = v.bound := rfl

@[simp] theorem dataFrame_boundOpt_eq (v : PrivDataFrame) :
    dataFrameRecordSpec.boundOpt v = some v.bound := rfl

end

end PrivJail
