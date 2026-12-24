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
import PrivJail.Rules.DataFrame.Impls.ColumnSelection

noncomputable section

namespace PrivJail

def colTranslator (i : ℕ) (d : ValueDomain) : RawRow → RawValue :=
  match d with
  | .int64 _ => fun row => RawValue.int64 (RawRow.colInt64 i row)
  | .nullableInt64 _ => fun row =>
      RawSeriesValues.nullableCell RawValue.int64 (RawRow.colNullableInt64 i row)
  | .uint64 _ => fun row => RawValue.uint64 (RawRow.colUInt64 i row)
  | .nullableUInt64 _ => fun row =>
      RawSeriesValues.nullableCell RawValue.uint64 (RawRow.colNullableUInt64 i row)
  | .bool _ => fun row => RawValue.bool (RawRow.colBool i row)
  | .nullableBool _ => fun row =>
      RawSeriesValues.nullableCell RawValue.bool (RawRow.colNullableBool i row)
  | .string _ => fun row => RawValue.string (RawRow.colString i row)
  | .nullableString _ => fun row =>
      RawSeriesValues.nullableCell RawValue.string (RawRow.colNullableString i row)
  | .float64 _ => fun row => RawValue.float64 (RawRow.colFloat64 i row)
  | .nullableFloat64 _ => fun row =>
      RawSeriesValues.nullableCell RawValue.float64 (RawRow.colNullableFloat64 i row)

@[reducible]
def columnByIndexDataFrameRuleSound : RuleSoundness columnByIndexDataFrameImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [columnByIndexDataFrameImpl, RuleImpl]
    cases (env.lookup .here).unit <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env c
    dsimp only [columnByIndexDataFrameImpl, RuleImpl]
    cases (env.lookup .here).unit <;> rfl) (by
    intro env env' c ctx
    have hctrl := ctx.control
    have hpdf := hctrl.lookup .here
    have hd := PrivDataFrame.ControlRel.domain_eq hpdf
    have hpub_i : (env.lookup (.there .here) : ℕ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [columnByIndexDataFrameImpl, RuleImpl]
    cases hu_v : (env.lookup .here).unit with
    | row =>
        have hu_v' := PrivDataFrame.ControlRel.row_of_left hpdf hu_v
        simp only [ResultControlRel, hd, hpub_i,  hu_v']
        cases h_dom : (env'.lookup .here).domain[env'.lookup (.there .here)]? with
        | none => simp_all [ControlRel]
        | some d =>
            cases d with
              | int64 s => simp_all [ControlRel, PrivSeries.ControlRel]
              | nullableInt64 s => simp_all [ControlRel, PrivSeries.ControlRel]
              | uint64 s => simp_all [ControlRel, PrivSeries.ControlRel]
              | nullableUInt64 s => simp_all [ControlRel, PrivSeries.ControlRel]
              | bool s => simp_all [ControlRel, PrivSeries.ControlRel]
              | nullableBool s => simp_all [ControlRel, PrivSeries.ControlRel]
              | string s => simp_all [ControlRel, PrivSeries.ControlRel]
              | nullableString s => simp_all [ControlRel, PrivSeries.ControlRel]
              | float64 s => simp_all [ControlRel, PrivSeries.ControlRel]
              | nullableFloat64 s => simp_all [ControlRel, PrivSeries.ControlRel]
    | user k mf =>
        have hu_v' := PrivDataFrame.ControlRel.user_of_left hpdf hu_v
        simp [ResultControlRel,  hu_v'])
  metadata_sound := by
    intro env w c c' envVal h_apply
    refine ⟨?_, ?_, ?_, ?_⟩
    · dsimp only [columnByIndexDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
          cases h_dom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
          | none => simp [hu_v, h_dom] at h_apply
          | some d =>
              cases d <;> simp [hu_v, h_dom] at h_apply
              all_goals
                obtain ⟨hw, _⟩ := h_apply
                subst hw
                unfold PrivSeries.ShapeValid RawSeries.Valid
                simp [RawDataFrame.colInt64Series, RawDataFrame.colNullableInt64Series,
                  RawDataFrame.colUInt64Series, RawDataFrame.colNullableUInt64Series,
                  RawDataFrame.colBoolSeries, RawDataFrame.colNullableBoolSeries,
                  RawDataFrame.colStringSeries, RawDataFrame.colNullableStringSeries,
                  RawDataFrame.colFloat64Series, RawDataFrame.colNullableFloat64Series,
                  RawDataFrame.colInt64, RawDataFrame.colNullableInt64,
                  RawDataFrame.colUInt64, RawDataFrame.colNullableUInt64,
                  RawDataFrame.colBool, RawDataFrame.colNullableBool,
                  RawDataFrame.colString, RawDataFrame.colNullableString,
                  RawDataFrame.colFloat64, RawDataFrame.colNullableFloat64,
                  (envVal.metadata .here).shape]
    -- domain
    · have hdomFn : ∀ {ty : CoreTy} (ref : Ref _ ty), MetadataComponent.DomainValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).domain
      dsimp only [columnByIndexDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
      cases h_dom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
      | none => simp [hu_v, h_dom] at h_apply
      | some d =>
          have hdvc_full : ProdDomain.checkDataFrame
              (env.lookup .here).domain (env.lookup .here).value := hdomFn .here
          have hdvc := hdvc_full.2
          cases d with
          | int64 s =>
              simp [hu_v, h_dom] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              show ValueDomain.checkColumn _ _
              unfold ValueDomain.checkColumn
              intro y hy
              simp only [RawDataFrame.colInt64,   List.mem_map] at hy
              obtain ⟨row, hrow_mem, hyeq⟩ := hy
              have hcheck := hdvc (env.lookup (.there .here)) _ h_dom row hrow_mem
              rw [← hyeq]
              unfold RawRow.colInt64
              cases h_row_i : row[(env.lookup (.there .here) : ℕ)]? with
              | none => rw [h_row_i] at hcheck; exact hcheck.elim
              | some rv =>
                  cases rv with
                  | int64 n => rw [h_row_i] at hcheck; exact hcheck
                    | uint64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | bool _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | string _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | float64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | missing => rw [h_row_i] at hcheck; exact hcheck.elim
          | nullableInt64 s =>
              simp [hu_v, h_dom] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              show ValueDomain.checkColumn _ _
              unfold ValueDomain.checkColumn
              intro x hx y hxy
              simp only [RawDataFrame.colNullableInt64, List.mem_map] at hx
              obtain ⟨row, hrow_mem, hxeq⟩ := hx
              have hcheck := hdvc (env.lookup (.there .here)) _ h_dom row hrow_mem
              cases h_row_i : row[(env.lookup (.there .here) : ℕ)]? with
              | none => rw [h_row_i] at hcheck; exact hcheck.elim
              | some rv =>
                  cases rv with
                  | int64 n =>
                      rw [h_row_i] at hcheck
                      simp [RawRow.colNullableInt64, h_row_i] at hxeq
                      rw [← hxeq] at hxy
                      cases hxy
                      exact hcheck
                    | uint64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | bool _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | string _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | float64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | missing =>
                        simp [RawRow.colNullableInt64, h_row_i] at hxeq
                        rw [← hxeq] at hxy
                        simp at hxy
          | uint64 s =>
              simp [hu_v, h_dom] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              show ValueDomain.checkColumn _ _
              unfold ValueDomain.checkColumn
              intro y hy
              simp only [ RawDataFrame.colUInt64,  List.mem_map] at hy
              obtain ⟨row, hrow_mem, hyeq⟩ := hy
              have hcheck := hdvc (env.lookup (.there .here)) _ h_dom row hrow_mem
              rw [← hyeq]
              unfold RawRow.colUInt64
              cases h_row_i : row[(env.lookup (.there .here) : ℕ)]? with
              | none => rw [h_row_i] at hcheck; exact hcheck.elim
              | some rv =>
                  cases rv with
                  | int64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | uint64 n => rw [h_row_i] at hcheck; exact hcheck
                    | bool _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | string _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | float64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | missing => rw [h_row_i] at hcheck; exact hcheck.elim
          | nullableUInt64 s =>
              simp [hu_v, h_dom] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              show ValueDomain.checkColumn _ _
              unfold ValueDomain.checkColumn
              intro x hx y hxy
              simp only [RawDataFrame.colNullableUInt64, List.mem_map] at hx
              obtain ⟨row, hrow_mem, hxeq⟩ := hx
              have hcheck := hdvc (env.lookup (.there .here)) _ h_dom row hrow_mem
              cases h_row_i : row[(env.lookup (.there .here) : ℕ)]? with
              | none => rw [h_row_i] at hcheck; exact hcheck.elim
              | some rv =>
                  cases rv with
                  | int64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | uint64 n =>
                        rw [h_row_i] at hcheck
                        simp [RawRow.colNullableUInt64, h_row_i] at hxeq
                        rw [← hxeq] at hxy
                        cases hxy
                        exact hcheck
                    | bool _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | string _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | float64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | missing =>
                        simp [RawRow.colNullableUInt64, h_row_i] at hxeq
                        rw [← hxeq] at hxy
                        simp at hxy
          | bool s =>
              simp [hu_v, h_dom] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              show ValueDomain.checkColumn _ _
              unfold ValueDomain.checkColumn
              intro y hy
              simp only [  RawDataFrame.colBool, List.mem_map] at hy
              obtain ⟨row, hrow_mem, hyeq⟩ := hy
              have hcheck := hdvc (env.lookup (.there .here)) _ h_dom row hrow_mem
              rw [← hyeq]
              unfold RawRow.colBool
              cases h_row_i : row[(env.lookup (.there .here) : ℕ)]? with
              | none => rw [h_row_i] at hcheck; exact hcheck.elim
              | some rv =>
                  cases rv with
                  | int64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | uint64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | bool b => rw [h_row_i] at hcheck; exact hcheck
                    | string _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | float64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | missing => rw [h_row_i] at hcheck; exact hcheck.elim
            | nullableBool s =>
                simp [hu_v, h_dom] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                show ValueDomain.checkColumn _ _
                unfold ValueDomain.checkColumn
                intro x hx y hxy
                simp only [RawDataFrame.colNullableBool, List.mem_map] at hx
                obtain ⟨row, hrow_mem, hxeq⟩ := hx
                have hcheck := hdvc (env.lookup (.there .here)) _ h_dom row hrow_mem
                cases h_row_i : row[(env.lookup (.there .here) : ℕ)]? with
                | none => rw [h_row_i] at hcheck; exact hcheck.elim
                | some rv =>
                    cases rv with
                    | int64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | uint64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | bool b =>
                        rw [h_row_i] at hcheck
                        simp [RawRow.colNullableBool, h_row_i] at hxeq
                        rw [← hxeq] at hxy
                        cases hxy
                        exact hcheck
                    | string _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | float64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | missing =>
                        simp [RawRow.colNullableBool, h_row_i] at hxeq
                        rw [← hxeq] at hxy
                        simp at hxy
            | string s =>
                simp [hu_v, h_dom] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                show ValueDomain.checkColumn _ _
                unfold ValueDomain.checkColumn
                intro y hy
                simp only [RawDataFrame.colString, List.mem_map] at hy
                obtain ⟨row, hrow_mem, hyeq⟩ := hy
                have hcheck := hdvc (env.lookup (.there .here)) _ h_dom row hrow_mem
                rw [← hyeq]
                unfold RawRow.colString
                cases h_row_i : row[(env.lookup (.there .here) : ℕ)]? with
                | none => rw [h_row_i] at hcheck; exact hcheck.elim
                | some rv =>
                    cases rv with
                    | int64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | uint64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | bool _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | string b => rw [h_row_i] at hcheck; exact hcheck
                    | float64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | missing => rw [h_row_i] at hcheck; exact hcheck.elim
            | nullableString s =>
                simp [hu_v, h_dom] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                show ValueDomain.checkColumn _ _
                unfold ValueDomain.checkColumn
                intro x hx y hxy
                simp only [RawDataFrame.colNullableString, List.mem_map] at hx
                obtain ⟨row, hrow_mem, hxeq⟩ := hx
                have hcheck := hdvc (env.lookup (.there .here)) _ h_dom row hrow_mem
                cases h_row_i : row[(env.lookup (.there .here) : ℕ)]? with
                | none => rw [h_row_i] at hcheck; exact hcheck.elim
                | some rv =>
                    cases rv with
                    | int64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | uint64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | bool _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | string b =>
                        rw [h_row_i] at hcheck
                        simp [RawRow.colNullableString, h_row_i] at hxeq
                        rw [← hxeq] at hxy
                        cases hxy
                        exact hcheck
                    | float64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | missing =>
                        simp [RawRow.colNullableString, h_row_i] at hxeq
                        rw [← hxeq] at hxy
                        simp at hxy
            | float64 s =>
              simp [hu_v, h_dom] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              show ValueDomain.checkColumn _ _
              unfold ValueDomain.checkColumn
              intro y hy
              simp only [RawDataFrame.colFloat64, List.mem_map] at hy
              obtain ⟨row, hrow_mem, hyeq⟩ := hy
              have hcheck := hdvc (env.lookup (.there .here)) _ h_dom row hrow_mem
              rw [← hyeq]
              unfold RawRow.colFloat64
              cases h_row_i : row[(env.lookup (.there .here) : ℕ)]? with
              | none => rw [h_row_i] at hcheck; exact hcheck.elim
              | some rv =>
                  cases rv with
                  | int64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | uint64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | bool _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | string _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | float64 b => rw [h_row_i] at hcheck; exact hcheck
                    | missing => rw [h_row_i] at hcheck; exact hcheck.elim
          | nullableFloat64 s =>
              simp [hu_v, h_dom] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              show ValueDomain.checkColumn _ _
              unfold ValueDomain.checkColumn
              intro x hx y hxy
              simp only [RawDataFrame.colNullableFloat64, List.mem_map] at hx
              obtain ⟨row, hrow_mem, hxeq⟩ := hx
              have hcheck := hdvc (env.lookup (.there .here)) _ h_dom row hrow_mem
              cases h_row_i : row[(env.lookup (.there .here) : ℕ)]? with
              | none => rw [h_row_i] at hcheck; exact hcheck.elim
              | some rv =>
                  cases rv with
                  | int64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | uint64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | bool _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | string _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | float64 b =>
                      rw [h_row_i] at hcheck
                      simp [RawRow.colNullableFloat64, h_row_i] at hxeq
                      rw [← hxeq] at hxy
                      cases hxy
                      exact hcheck
                    | missing =>
                        simp [RawRow.colNullableFloat64, h_row_i] at hxeq
                        rw [← hxeq] at hxy
                        simp at hxy
    -- size
    · have hszFull : MetadataComponent.SizeValid .privDataFrame (env.lookup .here) := (envVal.metadata .here).size
      -- PrivDataFrame.SizeValid now has two
      -- conjuncts (record cap + user-batch frequency cap). columnByIndexDataFrameRule's
      -- size proof only needs the record cap.
      have hsz := hszFull.1
      -- columnByIndexDataFrameRule: output.maxRecords = input.maxRecords (DataFrame's),
      -- and the projected column has the same length as the row list. Discharge
      -- via length_map + the input's `recordsCappedBy`.
      change recordsCappedBy (env.lookup .here).maxRecords _ at hsz
      dsimp only [columnByIndexDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
        | row =>
            cases hd : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
            | none => simp [hu_v, hd] at h_apply
            | some d =>
                cases d <;>
                  simp only [hu_v, hd, Prod.mk.injEq, Result.ok.injEq] at h_apply <;>
                  obtain ⟨hw, _⟩ := h_apply <;> subst hw <;>
                  show recordsCappedBy _ _ <;>
                  cases hM : (env.lookup .here).maxRecords with
                  | none => simp [recordsCappedBy]
                  | some N =>
                      rw [hM] at hsz
                      simp only [recordsCappedBy] at hsz ⊢
                      simp [RawSeries.toRawValues_eq, RawSeriesValues.toRawValues,
                            RawDataFrame.colInt64Series, RawDataFrame.colInt64,
                            RawDataFrame.colNullableInt64Series, RawDataFrame.colNullableInt64,
                            RawDataFrame.colUInt64Series, RawDataFrame.colUInt64,
                            RawDataFrame.colNullableUInt64Series, RawDataFrame.colNullableUInt64,
                            RawDataFrame.colBoolSeries, RawDataFrame.colBool,
                            RawDataFrame.colNullableBoolSeries, RawDataFrame.colNullableBool,
                            RawDataFrame.colStringSeries, RawDataFrame.colString,
                            RawDataFrame.colNullableStringSeries, RawDataFrame.colNullableString,
                            RawDataFrame.colFloat64Series, RawDataFrame.colFloat64,
                            RawDataFrame.colNullableFloat64Series, RawDataFrame.colNullableFloat64,
                            List.length_map] at *
                      exact hsz
    · -- finite
      have hdomFn : ∀ {ty : CoreTy} (ref : Ref _ ty), MetadataComponent.DomainValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).domain
      have hfinDF : ∀ row ∈ (env.lookup .here).value.rows, ∀ cell ∈ row,
          RawValue.FiniteCell cell := (envVal.metadata .here).finite
      dsimp only [columnByIndexDataFrameImpl, RuleImpl] at h_apply
      cases hu_v : (env.lookup .here).unit with
      | user _ _ => simp [hu_v] at h_apply
      | row =>
      cases h_dom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
      | none => simp [hu_v, h_dom] at h_apply
      | some d =>
            have hdvc_full : ProdDomain.checkDataFrame
                (env.lookup .here).domain (env.lookup .here).value := hdomFn .here
            have hdvc := hdvc_full.2
            cases d with
            | int64 _ =>
                simp [hu_v, h_dom] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                trivial
            | nullableInt64 _ =>
                simp [hu_v, h_dom] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                trivial
            | uint64 _ =>
                simp [hu_v, h_dom] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                trivial
            | nullableUInt64 _ =>
                simp [hu_v, h_dom] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                trivial
            | bool _ =>
                simp [hu_v, h_dom] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                trivial
            | nullableBool _ =>
                simp [hu_v, h_dom] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                trivial
            | string _ =>
                simp [hu_v, h_dom] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                trivial
            | nullableString _ =>
                simp [hu_v, h_dom] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                trivial
            | float64 _ =>
                simp [hu_v, h_dom] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                show RawSeriesValues.AllFinite _
                intro y hy
                simp only [RawDataFrame.colFloat64, List.mem_map] at hy
                obtain ⟨row, hrow_mem, hyeq⟩ := hy
                have hcheck := hdvc (env.lookup (.there .here)) _ h_dom row hrow_mem
                rw [← hyeq]
                unfold RawRow.colFloat64
                cases h_row_i : row[(env.lookup (.there .here) : ℕ)]? with
                | none => rw [h_row_i] at hcheck; exact hcheck.elim
                | some rv =>
                    cases rv with
                    | int64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | uint64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | bool _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | string _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | float64 b =>
                        exact hfinDF row hrow_mem _ (List.mem_of_getElem? h_row_i)
                    | missing => rw [h_row_i] at hcheck; exact hcheck.elim
            | nullableFloat64 _ =>
                simp [hu_v, h_dom] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                show RawSeriesValues.AllFinite _
                intro x hx y hxy
                simp only [RawDataFrame.colNullableFloat64, List.mem_map] at hx
                obtain ⟨row, hrow_mem, hxeq⟩ := hx
                have hcheck := hdvc (env.lookup (.there .here)) _ h_dom row hrow_mem
                cases h_row_i : row[(env.lookup (.there .here) : ℕ)]? with
                | none => rw [h_row_i] at hcheck; exact hcheck.elim
                | some rv =>
                    cases rv with
                    | int64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | uint64 _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | bool _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | string _ => rw [h_row_i] at hcheck; exact hcheck.elim
                    | float64 b =>
                        have hcell : RawValue.FiniteCell (.float64 b) :=
                          hfinDF row hrow_mem _ (List.mem_of_getElem? h_row_i)
                        simp [RawRow.colNullableFloat64, h_row_i] at hxeq
                        rw [← hxeq] at hxy
                        cases hxy
                        exact hcell
                    | missing =>
                        simp [RawRow.colNullableFloat64, h_row_i] at hxeq
                        rw [← hxeq] at hxy
                        simp at hxy
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have hctrl := hinv.control
    have happly₁ := hrun
    have happly₂ := hrun'
    obtain ⟨_ha, hd, _, _hc, hu, _⟩ := hctrl.lookup .here
    have hpub_i : (env.lookup (.there .here) : ℕ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [columnByIndexDataFrameImpl, RuleImpl] at happly₁ happly₂
    cases hu_v : (env.lookup .here).unit with
    | user _ _ => simp [hu_v] at happly₁
    | row =>
        have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
        obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
        rw [hu_v] at hdist
        change lcsDist (env.lookup .here).value.rows
                       (env'.lookup .here).value.rows
              ≤ (env.lookup .here).bound at hdist
        cases h_dom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
        | none => simp [hu_v, h_dom] at happly₁
          | some d =>
              have hd'_eq : (env'.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? = some d := by
                rw [← hd]; exact h_dom
              have hd'_eq' : (env'.lookup .here).domain[(env'.lookup (.there .here) : ℕ)]? = some d := by
                rw [← hpub_i]; exact hd'_eq
              let tr := colTranslator (env.lookup (.there .here)) d
              cases d <;>
                simp [hu_v, h_dom] at happly₁ <;>
                simp [hu_v', hd'_eq'] at happly₂ <;>
                obtain ⟨hw, _⟩ := happly₁ <;> obtain ⟨hw', _⟩ := happly₂ <;>
                cases hw <;> cases hw' <;>
                refine ⟨PrivSeries.ControlRel.bound_eq hout, ?_⟩ <;>
                show lcsDist _ _ ≤ (env.lookup .here).bound <;>
                simp [RawSeries.toRawValues_eq, RawSeriesValues.toRawValues,
                      RawDataFrame.colInt64Series, RawDataFrame.colInt64,
                      RawDataFrame.colNullableInt64Series, RawDataFrame.colNullableInt64,
                      RawDataFrame.colUInt64Series, RawDataFrame.colUInt64,
                      RawDataFrame.colNullableUInt64Series, RawDataFrame.colNullableUInt64,
                      RawDataFrame.colBoolSeries, RawDataFrame.colBool,
                      RawDataFrame.colNullableBoolSeries, RawDataFrame.colNullableBool,
                      RawDataFrame.colStringSeries, RawDataFrame.colString,
                      RawDataFrame.colNullableStringSeries, RawDataFrame.colNullableString,
                      RawDataFrame.colFloat64Series, RawDataFrame.colFloat64,
                      RawDataFrame.colNullableFloat64Series, RawDataFrame.colNullableFloat64,
                        List.map_map, ← hpub_i, Function.comp_def] <;>
                exact (lcsDist_map_le tr _ _).trans hdist
  align_sound := (by
    intro env env' w w' c c' hinv hrun hrun' _hout hmono
    have hctrl := hinv.control
    have h₁ := hrun
    have h₂ := hrun'
    obtain ⟨_ha, hd, _hb, _hc, hu, _⟩ := hctrl.lookup .here
    have hpub_i : (env.lookup (.there .here) : ℕ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [columnByIndexDataFrameImpl, RuleImpl] at h₁ h₂
    cases hu_v : (env.lookup .here).unit with
    | user _ _ => simp [hu_v] at h₁
    | row =>
      have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
      cases h_dom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
        | none => simp [hu_v, h_dom] at h₁
        | some d =>
            have hd'_eq' : (env'.lookup .here).domain[(env'.lookup (.there .here) : ℕ)]? = some d := by
              rw [← hpub_i, ← hd]; exact h_dom
            let tr := colTranslator (env.lookup (.there .here)) d
            cases d <;>
              simp [hu_v, h_dom] at h₁ <;>
              simp [hu_v', hd'_eq'] at h₂ <;>
              obtain ⟨hw, hc1⟩ := h₁ <;> obtain ⟨hw', hc2⟩ := h₂ <;>
              cases hw <;> cases hc1 <;> cases hw' <;> cases hc2 <;>
              refine alignPreserved hinv.sourceAlign .here
                .privDataFrame .privSeries
                tr
                rfl rfl ?_ ?_
                (Nat.le_refl _)
                (RecordCap.recordMetricMode_privDataFrame_row _ hu_v)
                (fun xs ys => by
                  rw [RecordCap.recordMetric_privDataFrame_row _ hu_v]
                  exact lcsDist_map_le _ _ _)
                (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
                  simp [ RecordMetricSpec.UserMapCoherentOn])
                (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
                  simp [
                    RecordMetricSpec.UserMetadataCoherent])
                hmono (_hfin := trivial) <;>
              simp [tr, colTranslator, RawSeriesValues.toRawValues,
                    RawDataFrame.colInt64, RawDataFrame.colNullableInt64,
                    RawDataFrame.colUInt64, RawDataFrame.colNullableUInt64,
                    RawDataFrame.colBool, RawDataFrame.colNullableBool,
                    RawDataFrame.colString, RawDataFrame.colNullableString,
                    RawDataFrame.colFloat64, RawDataFrame.colNullableFloat64,
                    hpub_i, List.map_map]
            )

def columnIndexByNameDataFrameRuleSound : RuleSoundness columnIndexByNameDataFrameImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [columnIndexByNameDataFrameImpl, RuleImpl]
    split <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env c
    dsimp only [columnIndexByNameDataFrameImpl, RuleImpl]
    split <;> rfl) (by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨_, _, _, hcols, _, _⟩ := hctrl.lookup .here
    have hname : (env.lookup (.there .here) : String) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [columnIndexByNameDataFrameImpl, RuleImpl]
    -- colNameToIndex depends only on columns + name. Both equal across runs.
    simp only [ResultControlRel, hcols, hname]
    cases colNameToIndex (env'.lookup .here).value.columns (env'.lookup (.there .here)) with
    | none => simp []
    | some _ => simp [ControlRel])
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    -- Output type is `.pub ℕ`; strict `BoundRel (.pub _) _ _` is `True`.
    intros; trivial
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

/-- Resolve a `String` column name to its `Nat` index. Internal-only;
    the Python-facing API is the composed `columnByNameDataFrameRule` below (which
    bundles this with `columnByIndexDataFrameRule`), so this rule's `.pub ℕ` output never
    leaks across the Python boundary. -/
def hasColumnByNameDataFrameRuleSound :
    RuleSoundness hasColumnByNameDataFrameImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [hasColumnByNameDataFrameImpl, RuleImpl])
  control_sound := control_sound_same_counter (by
    intro env c
    dsimp only [hasColumnByNameDataFrameImpl, RuleImpl]) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    obtain ⟨_, _, _, hcols, _, _⟩ := hctrl_cs.lookup .here
    have hname : (env.lookup (.there .here) : String) =
        env'.lookup (.there .here) := hctrl_cs.lookup (.there .here)
    dsimp only [hasColumnByNameDataFrameImpl, RuleImpl]
    simp only [ResultControlRel, hcols, hname])
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono => alignNonRecord hmono
@[simp] theorem allIndicesLt_nil (n : ℕ) :
    allIndicesLt [] n = true := rfl

@[simp] theorem allIndicesLt_cons (j : ℕ) (js : List ℕ) (n : ℕ) :
    allIndicesLt (j :: js) n = (decide (j < n) && allIndicesLt js n) := rfl

private theorem lt_of_allIndicesLt {cols : List ℕ} {n : ℕ}
    (h : allIndicesLt cols n = true) :
    ∀ j, j ∈ cols → j < n := by
  intro j hj
  unfold allIndicesLt at h
  rw [List.all_eq_true] at h
  exact of_decide_eq_true (h j hj)

/-- First output position occupied by the input user-key column. The
    generic extractor lowers `List.findIdx?` directly. -/
private theorem selectedKeyPosition_getElem?
    {cols : List ℕ} {key newKey : ℕ}
    (h : selectedKeyPosition cols key = some newKey) :
    cols[newKey]? = some key := by
  have hfind := (List.findIdx?_eq_some_iff_findIdx_eq.mp h)
  have hp := (List.findIdx_eq (p := fun j => decide (j = key))
    (xs := cols) hfind.1).mp hfind.2 |>.1
  exact List.getElem?_eq_some_iff.mpr
    ⟨hfind.1, of_decide_eq_true hp⟩

private theorem RawRow.userKey_selectRowByIndices
    {cols : List ℕ} {key newKey : ℕ} {row : RawRow}
    (hpos : selectedKeyPosition cols key = some newKey)
    (hkey : key < row.length) :
    RawRow.userKey newKey (selectRowByIndices cols row) =
      RawRow.userKey key row := by
  unfold RawRow.userKey selectRowByIndices
  rw [List.getElem?_map, selectedKeyPosition_getElem? hpos]
  simp [List.getElem?_eq_getElem hkey]

private theorem RawRow.userKey_selectRowByIndicesGuarded
    {cols : List ℕ} {key newKey : ℕ}
    (hpos : selectedKeyPosition cols key = some newKey) (row : RawRow) :
    RawRow.userKey newKey
        (if key < row.length then selectRowByIndices cols row else []) =
      RawRow.userKey key row := by
  by_cases hkey : key < row.length
  · simpa [hkey] using RawRow.userKey_selectRowByIndices hpos hkey
  · have hnone : row[key]? = none :=
      List.getElem?_eq_none_iff.mpr (Nat.le_of_not_gt hkey)
    simp [hkey, RawRow.userKey]

private theorem selectedKey_lt_of_allIndicesLt
    {cols : List ℕ} {key newKey n : ℕ}
    (hpos : selectedKeyPosition cols key = some newKey)
    (hall : allIndicesLt cols n = true) : key < n := by
  apply lt_of_allIndicesLt hall key
  exact List.mem_of_getElem? (selectedKeyPosition_getElem? hpos)

private theorem selectColumns_rows_eq_guardedMap
    {cols : List ℕ} {pd : ProdDomain} {df : RawDataFrame}
    {key : ℕ}
    (hdom : ProdDomain.checkDataFrame pd df)
    (hkey : key < pd.length) :
    (df.selectColumns cols).rows =
      df.rows.map (fun row =>
        if key < row.length then selectRowByIndices cols row else []) := by
  change df.rows.map (selectRowByIndices cols) = _
  apply List.map_congr_left
  intro row hrow
  have hrowLen : row.length = pd.length := hdom.1 row hrow
  have hkrow : key < row.length := by rwa [hrowLen]
  simp [hkrow]

private theorem userBoundedBatch_selectColumns
    {cols : List ℕ} {pd : ProdDomain} {df : RawDataFrame}
    {srcKey dstKey k : ℕ}
    (hdom : ProdDomain.checkDataFrame pd df)
    (hsrcKey : srcKey < pd.length)
    (hpos : selectedKeyPosition cols srcKey = some dstKey)
    (hbd : userBoundedBatch srcKey k df.rows) :
    userBoundedBatch dstKey (k := k) (df.selectColumns cols).rows := by
  rw [selectColumns_rows_eq_guardedMap hdom hsrcKey]
  exact userBoundedBatch_map_srcKey srcKey dstKey k _
    (RawRow.userKey_selectRowByIndicesGuarded hpos) hbd

private theorem selectColumnsDomain_checkDataFrame
    (cols : List ℕ) (pd : ProdDomain) (df : RawDataFrame)
    (hdc : ProdDomain.checkDataFrame pd df)
    (hcols : ∀ j, j ∈ cols → j < pd.length) :
    ProdDomain.checkDataFrame (selectColumnsDomain cols pd) (df.selectColumns cols) := by
  refine ⟨?_, ?_⟩
  · intro row hrow
    simp only [RawDataFrame.selectColumns, List.mem_map] at hrow
    obtain ⟨_src, _hsrc, rfl⟩ := hrow
    simp [selectColumnsDomain]
  · intro i d hd row hrow
    simp only [RawDataFrame.selectColumns, List.mem_map] at hrow
    obtain ⟨src, hsrc, rfl⟩ := hrow
    unfold selectColumnsDomain at hd
    rw [List.getElem?_map] at hd
    cases hci : cols[i]? with
    | none =>
        simp [hci] at hd
    | some j =>
        simp [hci] at hd
        have hmem : j ∈ cols := by
          rcases (List.getElem?_eq_some_iff.mp hci) with ⟨hi, rfl⟩
          exact List.getElem_mem hi
        have hjlt : j < pd.length := hcols j hmem
        have hpd : pd[j]? = some d := by
          cases hpj : pd[j]? with
          | none =>
              have hn : pd.length ≤ j := List.getElem?_eq_none_iff.mp hpj
              omega
          | some d' =>
              simp [columnDomainAt, hpj] at hd
              exact congrArg some hd
        have hcheck := hdc.2 j d hpd src hsrc
        rw [List.getElem?_map]
        simp [hci]
        cases hrowj : src[j]? with
        | none =>
            have hrowlen : src.length = pd.length := hdc.1 src hsrc
            have hn : src.length ≤ j := List.getElem?_eq_none_iff.mp hrowj
            omega
        | some _rv =>
            rw [hrowj] at hcheck
            exact hcheck

def selectColumnsDataFrameRuleSound :
    RuleSoundness selectColumnsDataFrameImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [selectColumnsDataFrameImpl, RuleImpl]
    split <;> try rfl
    split <;> try rfl
    split <;> try rfl
    split <;> try rfl
    split <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env c
    dsimp only [selectColumnsDataFrameImpl, RuleImpl]
    split <;> try rfl
    split <;> try rfl
    split <;> try rfl
    split <;> try rfl
    split <;> rfl) (by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨ha, hd, hb, hcols_df, hu, hmr⟩ := hctrl.lookup .here
    have hcols_arg :
        (env.lookup (.there .here) : List ℕ) =
          env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [selectColumnsDataFrameImpl, RuleImpl]
    have hColCheck :
        allIndicesLt (env.lookup (.there .here) : List ℕ)
            (env.lookup .here).value.columns.length =
          allIndicesLt (env'.lookup (.there .here) : List ℕ)
            (env'.lookup .here).value.columns.length := by
      rw [hcols_arg, hcols_df]
    have hDomCheck :
        allIndicesLt (env.lookup (.there .here) : List ℕ)
            (env.lookup .here).domain.length =
          allIndicesLt (env'.lookup (.there .here) : List ℕ)
            (env'.lookup .here).domain.length := by
      rw [hcols_arg, hd]
    by_cases hCol :
        allIndicesLt (env.lookup (.there .here) : List ℕ)
          (env.lookup .here).value.columns.length = true
    · have hCol' :
          allIndicesLt (env'.lookup (.there .here) : List ℕ)
            (env'.lookup .here).value.columns.length = true := by
        rw [← hColCheck]; exact hCol
      by_cases hDom :
          allIndicesLt (env.lookup (.there .here) : List ℕ)
            (env.lookup .here).domain.length = true
      · have hDom' :
            allIndicesLt (env'.lookup (.there .here) : List ℕ)
              (env'.lookup .here).domain.length = true := by
          rw [← hDomCheck]; exact hDom
        cases hu_v : (env.lookup .here).unit with
        | row =>
            have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
            simp [ResultControlRel,  hu_v',  hCol',
              hDom', ControlRel, PrivDataFrame.ControlRel, ha, hd, hb,
              hcols_df, hmr, hcols_arg]
        | user key mf =>
            have hu_v' : (env'.lookup .here).unit = .user key mf := hu ▸ hu_v
            have hposEq :
                selectedKeyPosition
                    (env.lookup (.there .here) : List ℕ) key =
                  selectedKeyPosition
                    (env'.lookup (.there .here) : List ℕ) key := by
              rw [hcols_arg]
            cases hpos : selectedKeyPosition
                (env.lookup (.there .here) : List ℕ) key with
            | some newKey =>
                have hpos' : selectedKeyPosition
                    (env'.lookup (.there .here) : List ℕ) key =
                    some newKey := by rw [← hposEq, hpos]
                simp [ResultControlRel,  hu_v',  hCol',
                  hDom',  hpos', ControlRel, PrivDataFrame.ControlRel,
                  ha, hd, hb, hcols_df, hmr, hcols_arg]
            | none =>
                have hpos' : selectedKeyPosition
                    (env'.lookup (.there .here) : List ℕ) key = none := by
                  rw [← hposEq, hpos]
                cases mf with
                | none =>
                    simp [ResultControlRel,  hu_v', hCol, hCol', hDom,
                      hDom', hpos, hpos']
                | some m =>
                    simp [ResultControlRel,  hu_v',  hCol',
                      hDom',  hpos', ControlRel,
                      PrivDataFrame.ControlRel, ha, hd, hb, hcols_df, hmr,
                      hcols_arg]
      · have hDom' :
            ¬ (allIndicesLt (env'.lookup (.there .here) : List ℕ)
              (env'.lookup .here).domain.length = true) := by
          rw [← hDomCheck]; exact hDom
        simp [ResultControlRel, hCol, hCol', hDom, hDom']
    · have hCol' :
          ¬ (allIndicesLt (env'.lookup (.there .here) : List ℕ)
            (env'.lookup .here).value.columns.length = true) := by
        rw [← hColCheck]; exact hCol
      have hlenCols :
          (env.lookup .here).value.columns.length =
            (env'.lookup .here).value.columns.length := by
        rw [hcols_df]
      have hCol_mixed :
          ¬ (allIndicesLt (env.lookup (.there .here) : List ℕ)
            (env'.lookup .here).value.columns.length = true) := by
        rw [← hlenCols]
        exact hCol
      simp [ResultControlRel,  hCol', hCol_mixed, hlenCols])
  metadata_sound := by
    intro env w c c' envVal h_apply
    refine { shape := ?_, domain := ?_, size := ?_, finite := ?_ }
    · dsimp only [selectColumnsDataFrameImpl, RuleImpl] at h_apply
      by_cases hCol :
          allIndicesLt (env.lookup (.there .here) : List ℕ)
            (env.lookup .here).value.columns.length = true
      · by_cases hDom :
            allIndicesLt (env.lookup (.there .here) : List ℕ)
              (env.lookup .here).domain.length = true
        · cases hu_v : (env.lookup .here).unit with
          | row =>
              simp [hCol, hDom, hu_v] at h_apply
              obtain ⟨hw, _⟩ := h_apply
              subst w
              exact RawDataFrame.selectColumns_indexValid _ _
                (envVal.metadata .here).shape
          | user key mf =>
              cases hpos : selectedKeyPosition
                  (env.lookup (.there .here) : List ℕ) key with
              | some newKey =>
                  simp [hCol, hDom, hu_v, hpos] at h_apply
                  obtain ⟨hw, _⟩ := h_apply
                  subst w
                  exact RawDataFrame.selectColumns_indexValid _ _
                    (envVal.metadata .here).shape
              | none =>
                  cases mf with
                  | none => simp [hCol, hDom, hu_v, hpos] at h_apply
                  | some m =>
                      simp [hCol, hDom, hu_v, hpos] at h_apply
                      obtain ⟨hw, _⟩ := h_apply
                      subst w
                      exact RawDataFrame.selectColumns_indexValid _ _
                        (envVal.metadata .here).shape
        · simp [hCol, hDom] at h_apply
      · simp [hCol] at h_apply
    · have hdomFn : ∀ {ty : CoreTy} (ref : Ref _ ty),
          MetadataComponent.DomainValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).domain
      dsimp only [selectColumnsDataFrameImpl, RuleImpl] at h_apply
      by_cases hCol :
          allIndicesLt (env.lookup (.there .here) : List ℕ)
            (env.lookup .here).value.columns.length = true
      · by_cases hDom :
            allIndicesLt (env.lookup (.there .here) : List ℕ)
              (env.lookup .here).domain.length = true
        · have hOutDom := selectColumnsDomain_checkDataFrame
              (env.lookup (.there .here) : List ℕ)
              (env.lookup .here).domain (env.lookup .here).value
              (hdomFn .here) (lt_of_allIndicesLt hDom)
          cases hu_v : (env.lookup .here).unit with
          | row =>
              simp [hCol, hDom, hu_v] at h_apply
              obtain ⟨hw, _⟩ := h_apply
              subst hw
              exact hOutDom
          | user key mf =>
              cases hpos : selectedKeyPosition
                  (env.lookup (.there .here) : List ℕ) key with
              | some newKey =>
                  simp [hCol, hDom, hu_v, hpos] at h_apply
                  obtain ⟨hw, _⟩ := h_apply
                  subst hw
                  exact hOutDom
              | none =>
                  cases mf with
                  | none => simp [hCol, hDom, hu_v, hpos] at h_apply
                  | some m =>
                      simp [hCol, hDom, hu_v, hpos] at h_apply
                      obtain ⟨hw, _⟩ := h_apply
                      subst hw
                      exact hOutDom
        · simp [hCol, hDom] at h_apply
      · simp [hCol] at h_apply
    · have hSize : MetadataComponent.SizeValid .privDataFrame (env.lookup .here) :=
        (envVal.metadata .here).size
      have hdomDF : ProdDomain.checkDataFrame (env.lookup .here).domain
          (env.lookup .here).value := (envVal.metadata .here).domain
      dsimp only [selectColumnsDataFrameImpl, RuleImpl] at h_apply
      by_cases hCol :
          allIndicesLt (env.lookup (.there .here) : List ℕ)
            (env.lookup .here).value.columns.length = true
      · by_cases hDom :
            allIndicesLt (env.lookup (.there .here) : List ℕ)
              (env.lookup .here).domain.length = true
        · have hCapOut : recordsCappedBy (env.lookup .here).maxRecords
              ((env.lookup .here).value.selectColumns
                (env.lookup (.there .here) : List ℕ)).rows := by
            obtain ⟨hCap, _⟩ := hSize
            change recordsCappedBy (env.lookup .here).maxRecords
              (env.lookup .here).value.rows at hCap
            cases hMR : (env.lookup .here).maxRecords with
            | none => simp [recordsCappedBy]
            | some N =>
                rw [hMR] at hCap
                simp only [recordsCappedBy] at hCap ⊢
                simpa [RawDataFrame.selectColumns_rows_length] using hCap
          cases hu_v : (env.lookup .here).unit with
          | row =>
              simp [hCol, hDom, hu_v] at h_apply
              obtain ⟨hw, _⟩ := h_apply
              subst hw
              exact ⟨hCapOut, trivial⟩
          | user key mf =>
              cases hpos : selectedKeyPosition
                  (env.lookup (.there .here) : List ℕ) key with
              | some newKey =>
                  simp [hCol, hDom, hu_v, hpos] at h_apply
                  obtain ⟨hw, _⟩ := h_apply
                  subst hw
                  refine ⟨hCapOut, ?_⟩
                  cases mf with
                  | none => trivial
                  | some k =>
                      have hbd : userBoundedBatch key k
                          (env.lookup .here).value.rows := by
                        simpa [PrivDataFrame.SizeValid, hu_v] using hSize.2
                      exact userBoundedBatch_selectColumns hdomDF
                        (selectedKey_lt_of_allIndicesLt hpos hDom) hpos hbd
              | none =>
                  cases mf with
                  | none => simp [hCol, hDom, hu_v, hpos] at h_apply
                  | some m =>
                      simp [hCol, hDom, hu_v, hpos] at h_apply
                      obtain ⟨hw, _⟩ := h_apply
                      subst hw
                      exact ⟨hCapOut, trivial⟩
        · simp [hCol, hDom] at h_apply
      · simp [hCol] at h_apply
    · -- finite: every output cell is an input cell (or the int64 0
      -- fill for OOB indices, excluded by the hCol guard but finite
      -- regardless).
      have hfinDF : ∀ row ∈ (env.lookup .here).value.rows, ∀ cell ∈ row,
          RawValue.FiniteCell cell := (envVal.metadata .here).finite
      have hOutFin : ∀ row' ∈
          ((env.lookup .here).value.selectColumns
            (env.lookup (.there .here) : List ℕ)).rows,
          ∀ cell ∈ row', RawValue.FiniteCell cell := by
        intro row' hrow' cell hcell
        simp only [RawDataFrame.selectColumns, List.mem_map] at hrow'
        obtain ⟨row, hrow_mem, hroweq⟩ := hrow'
        subst hroweq
        simp only [List.mem_map] at hcell
        obtain ⟨j, _, hcelleq⟩ := hcell
        subst hcelleq
        cases h_rj : row[j]? with
        | none => trivial
        | some v => exact hfinDF row hrow_mem v (List.mem_of_getElem? h_rj)
      dsimp only [selectColumnsDataFrameImpl, RuleImpl] at h_apply
      by_cases hCol :
          allIndicesLt (env.lookup (.there .here) : List ℕ)
            (env.lookup .here).value.columns.length = true
      · by_cases hDom :
            allIndicesLt (env.lookup (.there .here) : List ℕ)
              (env.lookup .here).domain.length = true
        · cases hu_v : (env.lookup .here).unit with
          | row =>
              simp [hCol, hDom, hu_v] at h_apply
              obtain ⟨hw, _⟩ := h_apply
              subst hw
              exact hOutFin
          | user key mf =>
              cases hpos : selectedKeyPosition
                  (env.lookup (.there .here) : List ℕ) key with
              | some newKey =>
                  simp [hCol, hDom, hu_v, hpos] at h_apply
                  obtain ⟨hw, _⟩ := h_apply
                  subst hw
                  exact hOutFin
              | none =>
                  cases mf with
                  | none => simp [hCol, hDom, hu_v, hpos] at h_apply
                  | some m =>
                      simp [hCol, hDom, hu_v, hpos] at h_apply
                      obtain ⟨hw, _⟩ := h_apply
                      subst hw
                      exact hOutFin
        · simp [hCol, hDom] at h_apply
      · simp [hCol] at h_apply
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have hctrl := hinv.control
    have hvalid := hinv.valid
    have hvalid' := hinv.valid'
    have hbound := hinv.bound
    have happly₁ := hrun
    have happly₂ := hrun'
    have hctrl_out := hout
    obtain ⟨_, hd, _, hcols_df, hu, _⟩ := hctrl.lookup .here
    have hcols_arg :
        (env.lookup (.there .here) : List ℕ) =
          env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    have hColCheck :
        allIndicesLt (env.lookup (.there .here) : List ℕ)
            (env.lookup .here).value.columns.length =
          allIndicesLt (env'.lookup (.there .here) : List ℕ)
            (env'.lookup .here).value.columns.length := by
      rw [hcols_arg, hcols_df]
    have hDomCheck :
        allIndicesLt (env.lookup (.there .here) : List ℕ)
            (env.lookup .here).domain.length =
          allIndicesLt (env'.lookup (.there .here) : List ℕ)
            (env'.lookup .here).domain.length := by
      rw [hcols_arg, hd]
    dsimp only [selectColumnsDataFrameImpl, RuleImpl] at happly₁ happly₂
    by_cases hCol :
        allIndicesLt (env.lookup (.there .here) : List ℕ)
          (env.lookup .here).value.columns.length = true
    · have hCol' :
          allIndicesLt (env'.lookup (.there .here) : List ℕ)
            (env'.lookup .here).value.columns.length = true := by
        rw [← hColCheck]; exact hCol
      by_cases hDom :
          allIndicesLt (env.lookup (.there .here) : List ℕ)
            (env.lookup .here).domain.length = true
      · have hDom' :
            allIndicesLt (env'.lookup (.there .here) : List ℕ)
              (env'.lookup .here).domain.length = true := by
          rw [← hDomCheck]; exact hDom
        cases hu_v : (env.lookup .here).unit with
        | row =>
            have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
            obtain ⟨_, hdist⟩ := hbound.boundRel .here
            rw [hu_v] at hdist
            simp [hu_v, hCol, hDom] at happly₁
            simp [hu_v', hCol', hDom'] at happly₂
            obtain ⟨hw, _⟩ := happly₁
            obtain ⟨hw', _⟩ := happly₂
            cases hw; cases hw'
            refine ⟨PrivDataFrame.ControlRel.bound_eq hctrl_out, ?_⟩
            change Metric.lcs.dist
                ((env.lookup .here).value.rows.map
                  (selectRowByIndices
                    (env.lookup (.there .here) : List ℕ)))
                ((env'.lookup .here).value.rows.map
                  (selectRowByIndices
                    (env'.lookup (.there .here) : List ℕ))) ≤ _
            rw [← hcols_arg]
            exact (lcsDist_map_le _ _ _).trans hdist
        | user key mf =>
            have hu_v' : (env'.lookup .here).unit = .user key mf := hu ▸ hu_v
            obtain ⟨_, hdist⟩ := hbound.boundRel .here
            rw [hu_v] at hdist
            have hposEq : selectedKeyPosition
                (env.lookup (.there .here) : List ℕ) key =
              selectedKeyPosition
                (env'.lookup (.there .here) : List ℕ) key := by
              rw [hcols_arg]
            cases hpos : selectedKeyPosition
                (env.lookup (.there .here) : List ℕ) key with
            | some newKey =>
                have hpos' : selectedKeyPosition
                    (env'.lookup (.there .here) : List ℕ) key =
                    some newKey := by rw [← hposEq, hpos]
                simp [hu_v, hCol, hDom, hpos] at happly₁
                simp [hu_v', hCol', hDom', hpos'] at happly₂
                obtain ⟨hw, _⟩ := happly₁
                obtain ⟨hw', _⟩ := happly₂
                cases hw; cases hw'
                refine ⟨PrivDataFrame.ControlRel.bound_eq hctrl_out, ?_⟩
                have hdomDF : ProdDomain.checkDataFrame
                    (env.lookup .here).domain (env.lookup .here).value :=
                  (hvalid.metadata .here).domain
                have hdomDF' : ProdDomain.checkDataFrame
                    (env'.lookup .here).domain (env'.lookup .here).value :=
                  (hvalid'.metadata .here).domain
                have hkey := selectedKey_lt_of_allIndicesLt hpos hDom
                have hkey' := selectedKey_lt_of_allIndicesLt hpos' hDom'
                rw [selectColumns_rows_eq_guardedMap hdomDF hkey,
                  selectColumns_rows_eq_guardedMap hdomDF' hkey',
                  ← hcols_arg]
                exact (PrivJail.userBatchRows_map_srcKey_le key newKey
                  (fun row =>
                    if key < row.length then
                      selectRowByIndices
                        (env.lookup (.there .here) : List ℕ) row
                    else [])
                  (RawRow.userKey_selectRowByIndicesGuarded hpos)
                  (env.lookup .here).value.rows
                  (env'.lookup .here).value.rows).trans hdist
            | none =>
                have hpos' : selectedKeyPosition
                    (env'.lookup (.there .here) : List ℕ) key = none := by
                  rw [← hposEq, hpos]
                cases mf with
                | none => simp [hu_v, hCol, hDom, hpos] at happly₁
                | some m =>
                    simp [hu_v, hCol, hDom, hpos] at happly₁
                    simp [hu_v', hCol', hDom', hpos'] at happly₂
                    obtain ⟨hw, _⟩ := happly₁
                    obtain ⟨hw', _⟩ := happly₂
                    cases hw; cases hw'
                    refine ⟨PrivDataFrame.ControlRel.bound_eq hctrl_out, ?_⟩
                    have hSize := (hvalid.metadata
                      (ty := .privDataFrame) .here).size
                    have hSize' := (hvalid'.metadata
                      (ty := .privDataFrame) .here).size
                    simp only [MetadataComponent.SizeValid,
                      PrivDataFrame.SizeValid, hu_v, hu_v'] at hSize hSize'
                    change Metric.lcs.dist
                        ((env.lookup .here).value.rows.map
                          (selectRowByIndices
                            (env.lookup (.there .here) : List ℕ)))
                        ((env'.lookup .here).value.rows.map
                          (selectRowByIndices
                            (env'.lookup (.there .here) : List ℕ))) ≤ _
                    rw [← hcols_arg]
                    exact (lcsDist_map_le _ _ _).trans
                      ((userBatchRows_lcs_bridge hSize.2 hSize'.2).trans
                        (Nat.mul_le_mul_left m hdist))
      · simp [hCol, hDom] at happly₁
    · simp [hCol] at happly₁
  align_sound := (by
    intro env env' w w' c c' hinv hrun hrun' _hout hmono
    have hctrl := hinv.control
    have coreInv := hinv.sourceAlign
    have h₁ := hrun
    have h₂ := hrun'
    obtain ⟨ha, hd, _, hcols_df, hu, _⟩ := hctrl.lookup .here
    have hcols_arg :
        (env.lookup (.there .here) : List ℕ) =
          env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    have hColCheck :
        allIndicesLt (env.lookup (.there .here) : List ℕ)
            (env.lookup .here).value.columns.length =
          allIndicesLt (env'.lookup (.there .here) : List ℕ)
            (env'.lookup .here).value.columns.length := by
      rw [hcols_arg, hcols_df]
    have hDomCheck :
        allIndicesLt (env.lookup (.there .here) : List ℕ)
            (env.lookup .here).domain.length =
          allIndicesLt (env'.lookup (.there .here) : List ℕ)
            (env'.lookup .here).domain.length := by
      rw [hcols_arg, hd]
    dsimp only [selectColumnsDataFrameImpl, RuleImpl] at h₁ h₂
    by_cases hCol :
        allIndicesLt (env.lookup (.there .here) : List ℕ)
          (env.lookup .here).value.columns.length = true
    · have hCol' :
          allIndicesLt (env'.lookup (.there .here) : List ℕ)
            (env'.lookup .here).value.columns.length = true := by
        rw [← hColCheck]; exact hCol
      by_cases hDom :
          allIndicesLt (env.lookup (.there .here) : List ℕ)
            (env.lookup .here).domain.length = true
      · have hDom' :
            allIndicesLt (env'.lookup (.there .here) : List ℕ)
              (env'.lookup .here).domain.length = true := by
          rw [← hDomCheck]; exact hDom
        cases hu_v : (env.lookup .here).unit with
        | row =>
            have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
            simp [hu_v, hCol, hDom] at h₁
            simp [hu_v', hCol', hDom'] at h₂
            obtain ⟨hw, hc1⟩ := h₁
            obtain ⟨hw', hc2⟩ := h₂
            cases hw; cases hc1; cases hw'; cases hc2
            refine alignViewSidecar coreInv .here .privDataFrame
              .privDataFrame
              (selectRowByIndices
                (env.lookup (.there .here) : List ℕ))
              rfl rfl ?_ ?_ hmono
              (.lcsMap
                (RecordCap.recordMetricMode_privDataFrame_row _ hu_v)
                (RecordCap.recordMetricMode_privDataFrame_row _ rfl)
                (fun _ => trivial)
                (Nat.le_refl _))
            · rfl
            · rw [← hcols_arg]
              rfl
        | user key mf =>
            have hu_v' : (env'.lookup .here).unit = .user key mf := hu ▸ hu_v
            have hposEq : selectedKeyPosition
                (env.lookup (.there .here) : List ℕ) key =
              selectedKeyPosition
                (env'.lookup (.there .here) : List ℕ) key := by
              rw [hcols_arg]
            cases hpos : selectedKeyPosition
                (env.lookup (.there .here) : List ℕ) key with
            | some newKey =>
                have hpos' : selectedKeyPosition
                    (env'.lookup (.there .here) : List ℕ) key =
                    some newKey := by rw [← hposEq, hpos]
                simp [hu_v, hCol, hDom, hpos] at h₁
                simp [hu_v', hCol', hDom', hpos'] at h₂
                obtain ⟨hw, hc1⟩ := h₁
                obtain ⟨hw', hc2⟩ := h₂
                cases hw; cases hc1; cases hw'; cases hc2
                have hdomDF : ProdDomain.checkDataFrame
                    (env.lookup .here).domain (env.lookup .here).value :=
                  (hinv.valid.metadata .here).domain
                have hdomDF' : ProdDomain.checkDataFrame
                    (env'.lookup .here).domain (env'.lookup .here).value :=
                  (hinv.valid'.metadata .here).domain
                have hkey := selectedKey_lt_of_allIndicesLt hpos hDom
                have hkey' := selectedKey_lt_of_allIndicesLt hpos' hDom'
                refine alignViewSidecar coreInv .here .privDataFrame
                  .privDataFrame
                  (fun row =>
                    if key < row.length then
                      selectRowByIndices
                        (env.lookup (.there .here) : List ℕ) row
                    else [])
                  rfl rfl ?_ ?_ hmono
                  (.userMap
                    (RecordCap.recordMetricMode_privDataFrame_user
                      _ key mf hu_v)
                    (RecordCap.recordMetricMode_privDataFrame_user
                      _ newKey mf rfl)
                    (fun _ => trivial)
                    (Nat.le_refl _)
                    (by
                      intro σ kind proj Valid hcoh
                      simp only [RecordMetricSpec.UserMapCoherentOn,
                        RecordCap.metricSpec, RecordCap.impl,
                        dataFrameRecordImpl, dataFrameRecordSpec, hu_v,
                        RecordMetricSpec.userBatchRows] at hcoh ⊢
                      obtain ⟨srcGrouping, hsrc, hkeyCoh, hmetric⟩ := hcoh
                      refine ⟨srcGrouping, hsrc, ?_, ?_⟩
                      · intro row hvalid
                        exact (RawRow.userKey_selectRowByIndicesGuarded
                          hpos (proj row)).trans (hkeyCoh row hvalid)
                      · intro xs ys hvalid hvalid'
                        exact (by
                          simpa [List.map_map, Function.comp_def] using
                            (Nat.le_trans
                              (userBatchRows_map_srcKey_le key newKey
                                (fun row => if key < row.length then
                                  selectRowByIndices
                                    (env.lookup (.there .here) : List ℕ) row
                                else [])
                                (RawRow.userKey_selectRowByIndicesGuarded hpos)
                                (xs.map proj) (ys.map proj))
                              (hmetric xs ys hvalid hvalid'))))
                    (by
                      intro σ kind hmeta
                      simpa [RecordCap.metricSpec, RecordCap.impl,
                        dataFrameRecordImpl, dataFrameRecordSpec, hu_v,
                        RecordMetricSpec.userBatchRows,
                        RecordMetricSpec.UserMetadataCoherent] using hmeta))
                · exact selectColumns_rows_eq_guardedMap hdomDF hkey
                · rw [← hcols_arg]
                  exact selectColumns_rows_eq_guardedMap hdomDF' hkey'
            | none =>
                have hpos' : selectedKeyPosition
                    (env'.lookup (.there .here) : List ℕ) key = none := by
                  rw [← hposEq, hpos]
                cases mf with
                | none => simp [hu_v, hCol, hDom, hpos] at h₁
                | some m =>
                    simp [hu_v, hCol, hDom, hpos] at h₁
                    simp [hu_v', hCol', hDom', hpos'] at h₂
                    obtain ⟨hw, hc1⟩ := h₁
                    obtain ⟨hw', hc2⟩ := h₂
                    cases hw; cases hc1; cases hw'; cases hc2
                    refine alignViewSidecar coreInv .here .privDataFrame
                      .privDataFrame
                      (selectRowByIndices
                        (env.lookup (.there .here) : List ℕ))
                      rfl rfl ?_ ?_ hmono
                      (.scaledLcsMap m ?_ ?_ ?_ ?_ ?_)
                    · rfl
                    · rw [← hcols_arg]
                      rfl
                    · intro hkind
                      have hk := RecordCap.recordMetricMode_privDataFrame_user
                        (env.lookup .here) key (some m) hu_v
                      rw [hk] at hkind
                      cases hkind
                    · exact RecordCap.recordMetricMode_privDataFrame_row _ rfl
                    · intro _
                      trivial
                    · exact Nat.le_refl _
                    · intro σ kind hmeta
                      exact hmeta.source_scale_of_user_destination
                        (dstGrouping :=
                          { userId := RawRow.userKey key, maxFreq := some m })
                        (by simp [RecordCap.metricSpec, RecordCap.impl,
                          dataFrameRecordImpl, dataFrameRecordSpec, hu_v,
                          RecordMetricSpec.userBatchRows])
                        (by simp [RecordCap.metricSpec, RecordCap.impl,
                          dataFrameRecordImpl, dataFrameRecordSpec, hu_v,
                          RecordMetricSpec.userBatchRows])
      · simp [hCol, hDom] at h₁
    · simp [hCol] at h₁)

def columnIndicesByNameDataFrameRuleSound :
    RuleSoundness columnIndicesByNameDataFrameImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [columnIndicesByNameDataFrameImpl, RuleImpl]
    split <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env c
    dsimp only [columnIndicesByNameDataFrameImpl, RuleImpl]
    split <;> rfl) (by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨_, _, _, hcols, _, _⟩ := hctrl.lookup .here
    have hnames : (env.lookup (.there .here) : List String) =
                  env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [columnIndicesByNameDataFrameImpl, RuleImpl]
    -- Resolution depends only on columns + names, both equal across runs.
    simp only [ResultControlRel, hcols, hnames]
    cases (env'.lookup (.there .here) : List String).mapM
            (colNameToIndex (env'.lookup .here).value.columns) with
    | none => simp
    | some _ => simp [ControlRel])
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intros
    -- Output type is `.pub (List ℕ)`; `BoundRel` is vacuously `True`.
    trivial
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)


end PrivJail
