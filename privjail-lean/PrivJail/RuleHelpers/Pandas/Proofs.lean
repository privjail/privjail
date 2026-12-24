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

import PrivJail.RuleHelpers.Pandas.Impls

noncomputable section

namespace PrivJail

theorem catHistInt64_mem_countValueDomain [DecidableEq α]
    (cats xs : List α) {N : ℕ} (hCap : xs.length ≤ N) (hFit : N < 2^63)
    {x : Int64} (hx : x ∈ catHistInt64 cats xs) :
    (countValueDomain N).checkInt64 x := by
  unfold countValueDomain ValueDomain.checkInt64 ValueDomainSpec.check
  simp only
  rw [IntDomain.contains_interval]
  unfold catHistInt64 at hx
  simp only [List.mem_map] at hx
  obtain ⟨n, hn, rfl⟩ := hx
  have hn_le_len : n ≤ xs.length := catHist_cells_le_length cats xs hn
  have hn_le_N : n ≤ N := Nat.le_trans hn_le_len hCap
  have hn_fit : n < 2^63 := Nat.lt_of_le_of_lt hn_le_N hFit
  rw [Int64.toInt_ofNat_of_lt hn_fit]
  constructor <;> omega

end PrivJail
