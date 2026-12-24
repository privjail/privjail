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

import PrivJail.Raw.Pandas.Model

/-! Theorem-only companions for the pure RawDataFrame reference model. -/

namespace PrivJail

namespace RawSeries

@[simp] theorem toRawValues_length (s : RawSeries) :
    s.toRawValues.length = s.values.length := by
  cases s with
  | mk values index name =>
    cases values <;> simp [RawSeries.toRawValues, RawSeriesValues.toRawValues]

end RawSeries

namespace SeriesPrim

theorem cutIntBinsLabel_bound {nbins : Nat} {bins : List Int64}
    (hbins : bins.length = nbins + 1) (x : Int64) (y : UInt64)
    (hlabel : cutIntBinsLabel bins x = some y) :
    ∃ i, y = UInt64.ofNat i ∧ i < nbins := by
  unfold cutIntBinsLabel at hlabel
  have aux : ∀ (offset : Nat) (rest : List Int64),
      offset + rest.length ≤ nbins + 1 →
        cutIntBinsLabelFrom offset rest x = some y →
          ∃ i, y = UInt64.ofNat i ∧ i < nbins := by
    intro offset rest
    induction rest generalizing offset with
    | nil => simp [cutIntBinsLabelFrom]
    | cons left rest ih =>
        cases rest with
        | nil => simp [cutIntBinsLabelFrom]
        | cons right rest =>
            by_cases hcell : left ≤ x && x < right
            · simp [cutIntBinsLabelFrom, hcell]
              intro hbound hvalue
              exact ⟨offset, hvalue.symm, by omega⟩
            · simp [cutIntBinsLabelFrom, hcell]
              intro hbound hnext
              apply ih (offset + 1)
              · simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using hbound
              · exact hnext
  apply aux 0 bins
  · omega
  · exact hlabel

end SeriesPrim

end PrivJail
