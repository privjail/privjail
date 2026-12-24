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

/-! ## PrivSeries record capability -/

/-- Value-stream user-batch semantics packaged as a record-metric descriptor. -/
@[reducible] noncomputable def RecordMetricSpec.userBatchValues
    (maxFreq : Option ℕ) : RecordMetricSpec RawValue where
  metric := Metric.userBatchValues
  Valid _ := True
  filter_nonexp := Metric.userBatchValues_filter_nonexp
  scale? := none
  userGrouping? := some
    { userId := fun value => some value, maxFreq := maxFreq }
  metric_eq_lcs := by simp
  metric_eq_userBatchBy := by
    intro grouping hgrouping
    simp only [Option.some.injEq] at hgrouping
    subst grouping
    rfl
  scale_eq_one := by simp
  lcs_dist_le_scale_metric := by simp

@[reducible] def seriesRecordSpec : RecordSequenceSpec .privSeries where
  Row := RawValue
  records v := v.value.toRawValues
  align v := v.align
  bound v := v.bound.getD 0
  boundOpt v := v.boundOpt
  metricSpec v :=
    match v.unit with
    | .row => .lcs
    | .user maxFreq => .userBatchValues maxFreq
  hasSourceBound v :=
    match v.unit with
    | .row => v.boundOpt = some (v.bound.getD 0)
    | .user _ => v.bound = some (v.bound.getD 0)

@[reducible] def seriesRecordImpl : RecordSequenceImpl .privSeries where
  toRecordSequenceSpec := seriesRecordSpec
  control_align := PrivSeries.ControlRel.align_eq
  control_bound := fun h => congrArg (fun bound => bound.getD 0) h.bound_eq
  control_boundOpt := PrivSeries.ControlRel.boundOpt_eq
  bound_of_boundOpt := fun {v n} h => by
    cases hu : v.unit with
    | row =>
        have hb : v.bound = some n := by
          simpa [seriesRecordSpec, PrivSeries.boundOpt, hu] using h
        simp [hb]
    | user maxFreq =>
        simp [PrivSeries.boundOpt, hu] at h
  control_metricSpec := fun {v v'} h => by
    cases hu : v.unit with
    | row =>
        have hu' : v'.unit = SeriesPrivacyUnit.row := by
          rw [← h.unit_eq, hu]
        simp [seriesRecordSpec, hu, hu']
    | user maxFreq =>
        have hu' : v'.unit = SeriesPrivacyUnit.user maxFreq := by
          rw [← h.unit_eq, hu]
        simp [seriesRecordSpec, hu, hu']
  control_hasSourceBound := fun {v v'} h => by
    change (match v.unit with
      | .row => v.boundOpt = some (v.bound.getD 0)
      | .user _ => v.bound = some (v.bound.getD 0)) ↔
      (match v'.unit with
      | .row => v'.boundOpt = some (v'.bound.getD 0)
      | .user _ => v'.bound = some (v'.bound.getD 0))
    rw [h.unit_eq, h.bound_eq, h.boundOpt_eq]
  metadata_metric_valid := fun {v} _ => by
    cases hu : v.unit with
    | row => simp [seriesRecordSpec, hu, RecordMetricSpec.lcs]
    | user maxFreq =>
        simp [seriesRecordSpec, hu, RecordMetricSpec.userBatchValues]
  boundRel_records_dist := fun {v v'} hbnd hfin => by
    obtain ⟨_, hdist⟩ := hbnd
    cases hu : v.unit with
    | row =>
        have hn : v.bound = some (v.bound.getD 0) := by
          simpa [seriesRecordSpec, hu, PrivSeries.boundOpt] using hfin
        rw [hu, hn] at hdist
        simpa [seriesRecordSpec, hu] using hdist
    | user maxFreq =>
        have hn : v.bound = some (v.bound.getD 0) := by
          simpa [seriesRecordSpec, hu] using hfin
        rw [hu, hn] at hdist
        simpa [seriesRecordSpec, hu, RecordMetricSpec.userBatchValues]
          using hdist

@[simp] theorem series_records_eq (v : PrivSeries) :
    seriesRecordSpec.records v = v.value.toRawValues := rfl

@[simp] theorem series_align_eq (v : PrivSeries) :
    seriesRecordSpec.align v = v.align := rfl

@[simp] theorem series_bound_eq (v : PrivSeries) :
    seriesRecordSpec.bound v = v.bound.getD 0 := rfl

@[simp] theorem series_boundOpt_eq (v : PrivSeries) :
    seriesRecordSpec.boundOpt v = v.boundOpt := rfl

end

end PrivJail
