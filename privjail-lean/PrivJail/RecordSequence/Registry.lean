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

import PrivJail.RecordSequence.Path
import PrivJail.RecordSequence.NDArray
import PrivJail.RecordSequence.Series
import PrivJail.RecordSequence.DataFrame

namespace PrivJail

noncomputable section

/-! ## Canonical record-capability registry -/

/-- The sole dispatch from closed capability evidence to its concrete
implementation. Generic alignment and program code use only the returned
contract and its laws. -/
@[reducible] def RecordCap.impl : {ty : CoreTy} →
    RecordCap ty → RecordSequenceImpl ty
  | _, .privNDArray => ndArrayRecordImpl
  | _, .privSeries => seriesRecordImpl
  | _, .privDataFrame => dataFrameRecordImpl

namespace RecordCap

@[reducible] def align {ty : CoreTy} (cap : RecordCap ty) :
    CoreTy.denote ty → ℕ := cap.impl.align

@[reducible] def bound {ty : CoreTy} (cap : RecordCap ty) :
    CoreTy.denote ty → ℕ := cap.impl.bound

@[reducible] def boundOpt {ty : CoreTy} (cap : RecordCap ty) :
    CoreTy.denote ty → Option ℕ := cap.impl.boundOpt

@[reducible] def metricSpec {ty : CoreTy} (cap : RecordCap ty)
    (v : CoreTy.denote ty) : RecordMetricSpec cap.impl.Row :=
  cap.impl.metricSpec v

@[reducible] noncomputable def recordMetric {ty : CoreTy}
    (cap : RecordCap ty) (v : CoreTy.denote ty) :
    Metric (List cap.impl.Row) :=
  (cap.metricSpec v).metric

@[reducible] def recordMetricMode {ty : CoreTy} (cap : RecordCap ty)
    (v : CoreTy.denote ty) : RecordMetricMode :=
  (cap.metricSpec v).mode

@[reducible] def IsUserLevel {ty : CoreTy} (cap : RecordCap ty)
    (v : CoreTy.denote ty) : Prop :=
  (cap.metricSpec v).userGrouping?.isSome

@[reducible] def HasFiniteBound {ty : CoreTy} (cap : RecordCap ty)
    (v : CoreTy.denote ty) (n : ℕ) : Prop :=
  cap.boundOpt v = some n

@[reducible] def HasSourceBound {ty : CoreTy} (cap : RecordCap ty)
    (v : CoreTy.denote ty) : Prop :=
  cap.impl.hasSourceBound v

theorem align_controlRel {ty : CoreTy} (cap : RecordCap ty)
    {v v' : CoreTy.denote ty} (h : ControlRel ty v v') :
    cap.align v = cap.align v' :=
  cap.impl.control_align h

theorem bound_controlRel {ty : CoreTy} (cap : RecordCap ty)
    {v v' : CoreTy.denote ty} (h : ControlRel ty v v') :
    cap.bound v = cap.bound v' :=
  cap.impl.control_bound h

theorem boundOpt_controlRel {ty : CoreTy} (cap : RecordCap ty)
    {v v' : CoreTy.denote ty} (h : ControlRel ty v v') :
    cap.boundOpt v = cap.boundOpt v' :=
  cap.impl.control_boundOpt h

theorem metricSpec_controlRel {ty : CoreTy} (cap : RecordCap ty)
    {v v' : CoreTy.denote ty} (h : ControlRel ty v v') :
    cap.metricSpec v = cap.metricSpec v' :=
  cap.impl.control_metricSpec h

theorem hasSourceBound_controlRel {ty : CoreTy} (cap : RecordCap ty)
    {v v' : CoreTy.denote ty} (h : ControlRel ty v v') :
    cap.HasSourceBound v ↔ cap.HasSourceBound v' :=
  cap.impl.control_hasSourceBound h

theorem isUserLevel_controlRel {ty : CoreTy} (cap : RecordCap ty)
    {v v' : CoreTy.denote ty} (h : ControlRel ty v v') :
    cap.IsUserLevel v ↔ cap.IsUserLevel v' := by
  rw [IsUserLevel, IsUserLevel, cap.metricSpec_controlRel h]

theorem metadata_metric_valid {ty : CoreTy} (cap : RecordCap ty)
    {v : CoreTy.denote ty} (h : MetadataValid ty v) :
    (cap.metricSpec v).Valid (cap.impl.records v) :=
  cap.impl.metadata_metric_valid h

theorem boundRel_records_dist {ty : CoreTy} (cap : RecordCap ty)
    {v v' : CoreTy.denote ty} (h : BoundRel ty v v')
    (hbound : cap.HasSourceBound v) :
    (cap.recordMetric v).dist (cap.impl.records v) (cap.impl.records v') ≤
      cap.bound v :=
  cap.impl.boundRel_records_dist h hbound

theorem recordMetric_eq_lcs_of_mode {ty : CoreTy} (cap : RecordCap ty)
    (v : CoreTy.denote ty) (h : cap.recordMetricMode v = .lcs) :
    cap.recordMetric v = Metric.lcs :=
  (cap.metricSpec v).metric_eq_lcs_of_mode h

theorem recordMetric_privSeries (v : PrivSeries) :
    RecordCap.privSeries.recordMetric v =
      match v.unit with
      | .row => Metric.lcs
      | .user _ => Metric.userBatchValues := by
  cases h : v.unit <;>
    simp [recordMetric, metricSpec, RecordCap.impl, seriesRecordImpl,
      seriesRecordSpec, h, RecordMetricSpec.lcs,
      RecordMetricSpec.userBatchValues]

theorem recordMetric_privSeries_user (v : PrivSeries)
    (maxFreq : Option ℕ) (h : v.unit = .user maxFreq) :
    RecordCap.privSeries.recordMetric v = Metric.userBatchValues := by
  rw [recordMetric_privSeries, h]

theorem recordMetric_privDataFrame (v : PrivDataFrame) :
    RecordCap.privDataFrame.recordMetric v =
      match v.unit with
      | .row => Metric.lcs
      | .user key _ => Metric.userBatchRows key := by
  cases h : v.unit <;>
    simp [recordMetric, metricSpec, RecordCap.impl, dataFrameRecordImpl,
      dataFrameRecordSpec, h, RecordMetricSpec.lcs,
      RecordMetricSpec.userBatchRows]

@[simp] theorem recordMetric_privDataFrame_row (v : PrivDataFrame)
    (h : v.unit = .row) :
    RecordCap.privDataFrame.recordMetric v = Metric.lcs := by
  rw [recordMetric_privDataFrame, h]

theorem recordMetric_privDataFrame_user (v : PrivDataFrame)
    (key : ℕ) (maxFreq : Option ℕ) (h : v.unit = .user key maxFreq) :
    RecordCap.privDataFrame.recordMetric v = Metric.userBatchRows key := by
  rw [recordMetric_privDataFrame, h]

@[simp] theorem recordMetricMode_privSeries_row (v : PrivSeries)
    (h : v.unit = .row) :
    RecordCap.privSeries.recordMetricMode v = .lcs := by
  simp [recordMetricMode, metricSpec, RecordCap.impl, seriesRecordImpl,
    seriesRecordSpec, h, RecordMetricSpec.mode]

theorem recordMetricMode_privSeries_user (v : PrivSeries)
    (maxFreq : Option ℕ) (h : v.unit = .user maxFreq) :
    RecordCap.privSeries.recordMetricMode v = .user := by
  simp [recordMetricMode, metricSpec, RecordCap.impl, seriesRecordImpl,
    seriesRecordSpec, h, RecordMetricSpec.mode,
    RecordMetricSpec.userBatchValues]

@[simp] theorem recordMetricMode_privDataFrame_row (v : PrivDataFrame)
    (h : v.unit = .row) :
    RecordCap.privDataFrame.recordMetricMode v = .lcs := by
  simp [recordMetricMode, metricSpec, RecordCap.impl, dataFrameRecordImpl,
    dataFrameRecordSpec, h, RecordMetricSpec.mode]

theorem recordMetricMode_privDataFrame_user (v : PrivDataFrame)
    (key : ℕ) (maxFreq : Option ℕ) (h : v.unit = .user key maxFreq) :
    RecordCap.privDataFrame.recordMetricMode v = .user := by
  simp [recordMetricMode, metricSpec, RecordCap.impl, dataFrameRecordImpl,
    dataFrameRecordSpec, h, RecordMetricSpec.mode,
    RecordMetricSpec.userBatchRows]

theorem boundOpt_eq_some_bound_finite {ty : CoreTy} (cap : RecordCap ty)
    (v : CoreTy.denote ty)
    (h : ty = .privNDArray ∨ ty = .privDataFrame) :
    cap.boundOpt v = some (cap.bound v) := by
  cases cap with
  | privNDArray => rfl
  | privDataFrame => rfl
  | privSeries => cases h <;> contradiction

theorem HasFiniteBound.ofBound {ty : CoreTy} (cap : RecordCap ty)
    (v : CoreTy.denote ty)
    (h : ty = .privNDArray ∨ ty = .privDataFrame) :
    cap.HasFiniteBound v (cap.bound v) :=
  cap.boundOpt_eq_some_bound_finite v h

theorem HasFiniteBound.ofBoundSome (cap : RecordCap .privSeries)
    {v : PrivSeries} {n : ℕ} (h : v.boundOpt = some n) :
    cap.HasFiniteBound v n := by
  cases cap
  exact h

theorem HasFiniteBound.bound_eq {ty : CoreTy} (cap : RecordCap ty)
    {v : CoreTy.denote ty} {n : ℕ} (h : cap.HasFiniteBound v n) :
    cap.bound v = n :=
  cap.impl.bound_of_boundOpt h

theorem HasSourceBound.ofUserSeriesBoundSome
    (cap : RecordCap .privSeries) {v : PrivSeries}
    {maxFreq : Option ℕ} {n : ℕ}
    (hunit : v.unit = .user maxFreq) (hbound : v.bound = some n) :
  cap.HasSourceBound v := by
  cases cap
  simp [HasSourceBound, hunit, hbound]

theorem HasSourceBound.not_of_series_bound_none
    (cap : RecordCap .privSeries) {v : PrivSeries}
    (h : v.bound = none) : ¬ cap.HasSourceBound v := by
  cases cap
  cases hunit : v.unit with
  | row =>
      simp [HasSourceBound, PrivSeries.boundOpt, hunit, h]
  | user maxFreq =>
      simp [HasSourceBound, hunit, h]

end RecordCap

end

end PrivJail
