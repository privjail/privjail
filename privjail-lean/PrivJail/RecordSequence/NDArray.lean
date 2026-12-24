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

/-! ## PrivNDArray record capability -/

@[reducible] def ndArrayRecordSpec : RecordSequenceSpec .privNDArray where
  Row := RawNDArrayValue
  records v := v.records
  align v := v.align
  bound v := v.bound
  boundOpt v := some v.bound
  metricSpec _ := .lcs
  hasSourceBound _ := True

@[reducible] def ndArrayRecordImpl : RecordSequenceImpl .privNDArray where
  toRecordSequenceSpec := ndArrayRecordSpec
  control_align := fun h => h.2.1
  control_bound := fun h => h.2.2.2.1
  control_boundOpt := fun h => congrArg some h.2.2.2.1
  bound_of_boundOpt := Option.some.inj
  control_metricSpec := fun _ => rfl
  control_hasSourceBound := fun _ => by simp
  metadata_metric_valid := fun _ => trivial
  boundRel_records_dist := fun h _ => h.2

@[simp] theorem ndArray_records_eq (v : PrivNDArray) :
    ndArrayRecordSpec.records v = v.records := rfl

@[simp] theorem ndArray_align_eq (v : PrivNDArray) :
    ndArrayRecordSpec.align v = v.align := rfl

@[simp] theorem ndArray_bound_eq (v : PrivNDArray) :
    ndArrayRecordSpec.bound v = v.bound := rfl

@[simp] theorem ndArray_boundOpt_eq (v : PrivNDArray) :
    ndArrayRecordSpec.boundOpt v = some v.bound := rfl

end

end PrivJail
