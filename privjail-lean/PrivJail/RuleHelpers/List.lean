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

import PrivJail.RuleInterface

noncomputable section

namespace PrivJail

theorem filter_map_source {σ α : Type} (source : List σ) (projData : σ → α)
    (projBool : σ → Bool) :
    ((source.map projData).zip (source.map projBool)).filterMap
      (fun (a, b) => if b then some a else none) =
    (source.filter projBool).map projData := by
  induction source with
  | nil => simp
  | cons x xs ih =>
      simp only [List.map, List.zip_cons_cons, List.filterMap_cons, List.filter_cons]
      by_cases hb : projBool x <;> simp [hb, ih]

theorem mem_fst_of_mem_zip {α β : Type} {a : α} {b : β} {l₁ : List α} {l₂ : List β}
    (h : (a, b) ∈ l₁.zip l₂) : a ∈ l₁ := by
  induction l₁ generalizing l₂ with
  | nil => simp at h
  | cons x xs ih =>
      cases l₂ with
      | nil => simp at h
      | cons y ys =>
          simp [List.zip_cons_cons] at h
          rcases h with ⟨rfl, rfl⟩ | hmem
          · exact List.mem_cons_self ..
          · exact List.mem_cons_of_mem _ (ih hmem)

end PrivJail
