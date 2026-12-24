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
import PrivJail.Rules.DataFrame.Impls.Assignment

noncomputable section

namespace PrivJail

def setColumnDomain (i : ℕ) (pd : ProdDomain) (d : ValueDomain) :
    ProdDomain :=
  pd.set i d

private theorem ValueDomain.checkRawValue_of_checkColumn
    {d : ValueDomain} {values : RawSeriesValues} {v : RawValue}
    (hcheck : ValueDomain.checkColumn d values)
    (hmem : v ∈ values.toRawValues) :
    match d, v with
    | .int64 s, .int64 n => s.check n
    | .nullableInt64 s, .int64 n => s.check n
    | .nullableInt64 _, .missing => True
    | .uint64 s, .uint64 n => s.check n
    | .nullableUInt64 s, .uint64 n => s.check n
    | .nullableUInt64 _, .missing => True
    | .bool s, .bool b => s.check b
    | .nullableBool s, .bool b => s.check b
    | .nullableBool _, .missing => True
    | .string s, .string x => s.check x
    | .nullableString s, .string x => s.check x
    | .nullableString _, .missing => True
    | .float64 s, .float64 b => s.check b
    | .nullableFloat64 s, .float64 b => s.check b
    | .nullableFloat64 _, .missing => True
    | _, _ => False := by
  cases d <;> cases values <;> cases v <;>
    simp only [ValueDomain.checkColumn, RawSeriesValues.toRawValues,
      RawSeriesValues.nullableCell, List.mem_map] at hcheck hmem ⊢ <;>
    try aesop (config := { warnOnNonterminal := false })
  all_goals
    first
    | cases a_1
      · exact left hmem
      · exact right hmem
    | cases x_1
      · exact (hcheck (some false) left).1 rfl
      · exact (hcheck (some true) left).2 rfl

private theorem RawValue.finiteCell_of_series_allFinite
    {values : RawSeriesValues} {v : RawValue}
    (hfin : RawSeriesValues.AllFinite values)
    (hmem : v ∈ values.toRawValues) :
    RawValue.FiniteCell v := by
  cases values <;> cases v <;>
    simp [RawSeriesValues.AllFinite, RawSeriesValues.toRawValues,
      RawSeriesValues.nullableCell, RawValue.FiniteCell, List.mem_map] at hfin hmem ⊢ <;>
    aesop

private theorem mem_snd_of_mem_zip {α β : Type} {a : α} {b : β}
    {l₁ : List α} {l₂ : List β}
    (h : (a, b) ∈ l₁.zip l₂) : b ∈ l₂ := by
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

private theorem mem_fst_of_mem_assignment_zip
    {df : RawDataFrame} {series : RawSeries} {k : ℕ}
    {r : RawRow} {v : RawValue}
    (h : (r, v) ∈
      (df.headRows k).rows.zip (series.takeRows k).toRawValues) :
    r ∈ df.rows := by
  apply List.mem_of_mem_take
  simpa [RawDataFrame.headRows_rows] using mem_fst_of_mem_zip h

private theorem mem_snd_of_mem_assignment_zip
    {df : RawDataFrame} {series : RawSeries} {k : ℕ}
    {r : RawRow} {v : RawValue}
    (h : (r, v) ∈
      (df.headRows k).rows.zip (series.takeRows k).toRawValues) :
    v ∈ series.toRawValues := by
  apply List.mem_of_mem_take
  have hs := mem_snd_of_mem_zip h
  cases hv : series.values <;>
    simp [RawSeries.takeRows, RawSeries.takeValues, RawSeriesValues.toRawValues,
      hv, List.map_take] at hs ⊢
  all_goals assumption

private theorem userBoundedBatch_take
    (key k n : ℕ) (rows : List RawRow)
    (hrows : userBoundedBatch key k rows) :
    userBoundedBatch key k (rows.take n) := by
  intro u
  have hsub : (rows.take n).Sublist rows := List.take_sublist n rows
  have hfilter := hsub.filter (RawRow.hasUserKey key u)
  exact (List.Sublist.length_le hfilter).trans (hrows u)


private theorem mem_of_mem_set_of_ne {α : Type} {x a : α} {xs : List α} {i : ℕ}
    (hmem : x ∈ xs.set i a) (hne : x ≠ a) : x ∈ xs := by
  induction xs generalizing i with
  | nil =>
      cases i <;> simp at hmem
  | cons y ys ih =>
      cases i with
      | zero =>
          simp at hmem ⊢
          exact Or.inr (Or.resolve_left hmem hne)
      | succ i =>
          simp at hmem ⊢
          rcases hmem with hmem | hmem
          · exact Or.inl hmem
          · exact Or.inr (ih hmem)

private theorem ProdDomain.checkDataFrame_setColumnByIndex
    {pd : ProdDomain} {df : RawDataFrame} {d : ValueDomain}
    {series : RawSeries} {i : ℕ}
    (hdf : ProdDomain.checkDataFrame pd df)
    (hs : ValueDomain.checkColumn d series.values)
    (hi : i < pd.length) :
    ProdDomain.checkDataFrame (setColumnDomain i pd d) (df.setColumnByIndex i series) := by
  unfold setColumnDomain
  refine ⟨?_, ?_⟩
  · intro row hrow
    simp only [RawDataFrame.setColumnByIndex_rows, List.mem_map] at hrow
    obtain ⟨p, hp, rfl⟩ := hrow
    rcases p with ⟨r, _v⟩
    rw [List.length_set, List.length_set]
    exact hdf.1 r (mem_fst_of_mem_assignment_zip hp)
  · intro j dj hdj row hrow
    simp only [RawDataFrame.setColumnByIndex_rows, List.mem_map] at hrow
    obtain ⟨p, hp, rfl⟩ := hrow
    rcases p with ⟨r, v⟩
    by_cases hji : j = i
    · subst j
      have hdj' : d = dj := by
        have hset := List.getElem?_set_self (l := pd) (i := i) (a := d) hi
        rw [hset] at hdj
        cases hdj
        rfl
      subst dj
      have hlen : i < r.length := by
        rw [hdf.1 r (mem_fst_of_mem_assignment_zip hp)]
        exact hi
      rw [List.getElem?_set_self hlen]
      have hv := ValueDomain.checkRawValue_of_checkColumn hs (mem_snd_of_mem_assignment_zip hp)
      cases d <;> cases v <;> exact hv
    · have hpdj : pd[j]? = some dj := by
        have hset := List.getElem?_set_ne
          (l := pd) (i := i) (j := j) (a := d) (by
            intro hij; exact hji hij.symm)
        rw [hset] at hdj
        exact hdj
      rw [List.getElem?_set_ne (l := r) (i := i) (j := j) (a := v) (by
        intro hij; exact hji hij.symm)]
      exact hdf.2 j dj hpdj r (mem_fst_of_mem_assignment_zip hp)

private theorem PrivDataFrame.finiteValid_setColumnByIndex
    {df : RawDataFrame} {series : RawSeries} {i : ℕ}
    (hdf : ∀ row ∈ df.rows, ∀ cell ∈ row, RawValue.FiniteCell cell)
    (hs : RawSeriesValues.AllFinite series.values) :
    ∀ row ∈ (df.setColumnByIndex i series).rows, ∀ cell ∈ row,
      RawValue.FiniteCell cell := by
  intro row hrow cell hcell
  simp only [RawDataFrame.setColumnByIndex_rows, List.mem_map] at hrow
  obtain ⟨p, hp, rfl⟩ := hrow
  rcases p with ⟨r, v⟩
  by_cases hcv : cell = v
  · subst cell
    exact RawValue.finiteCell_of_series_allFinite hs (mem_snd_of_mem_assignment_zip hp)
  · have hcellOld : cell ∈ r := mem_of_mem_set_of_ne hcell hcv
    exact hdf r (mem_fst_of_mem_assignment_zip hp) cell hcellOld

private theorem RawRow.userKey_set_ne {row : RawRow} {i key : ℕ}
    {v : RawValue} (hne : i ≠ key) :
    RawRow.userKey key (row.set i v) = RawRow.userKey key row := by
  unfold RawRow.userKey
  rw [List.getElem?_set_ne (l := row) (i := i) (j := key) (a := v) hne]

private theorem RawRow.userKey_append_left {row : RawRow} {key : ℕ}
    {v : RawValue} (hkey : key < row.length) :
    RawRow.userKey key (row ++ [v]) = RawRow.userKey key row := by
  unfold RawRow.userKey
  rw [List.getElem?_append_left hkey]

private theorem userMapCoherentOn_setColumnByIndex
    {σ : Type} (kind : RecordMetricSpec σ)
    (projDF : σ → RawRow) (projSeries : σ → RawValue)
    (Valid : σ → Prop) (key index : ℕ) (maxFreq : Option ℕ)
    (hne : index ≠ key)
    (hcoh : kind.UserMapCoherentOn
      (RecordMetricSpec.userBatchRows key maxFreq) projDF Valid) :
    kind.UserMapCoherentOn (RecordMetricSpec.userBatchRows key maxFreq)
      (fun row => (projDF row).set index (projSeries row)) Valid := by
  unfold RecordMetricSpec.UserMapCoherentOn at hcoh
  simp only  at hcoh
  obtain ⟨srcGrouping, hsrc, huser, _⟩ := hcoh
  exact RecordMetricSpec.userMapCoherentOn_of_userId hsrc rfl _ Valid
    (fun row hvalid =>
      (RawRow.userKey_set_ne hne).trans (huser row hvalid))

private theorem userMapCoherentOn_appendColumnByName
    {σ : Type} (kind : RecordMetricSpec σ)
    (projDF : σ → RawRow) (projSeries : σ → RawValue)
    (Valid : σ → Prop) (key : ℕ) (maxFreq : Option ℕ)
    (hcoh : kind.UserMapCoherentOn
      (RecordMetricSpec.userBatchRows key maxFreq) projDF Valid) :
    kind.UserMapCoherentOn (RecordMetricSpec.userBatchRows key maxFreq)
      (fun row =>
        if key < (projDF row).length then
          projDF row ++ [projSeries row]
        else projDF row) Valid := by
  unfold RecordMetricSpec.UserMapCoherentOn at hcoh
  simp only  at hcoh
  obtain ⟨srcGrouping, hsrc, huser, _⟩ := hcoh
  exact RecordMetricSpec.userMapCoherentOn_of_userId hsrc rfl _ Valid
    (fun row hvalid => by
      by_cases hkey : key < (projDF row).length
      · simpa [hkey] using
          (RawRow.userKey_append_left
            (v := projSeries row) hkey).trans (huser row hvalid)
      · simp [hkey, huser row hvalid])

private theorem map_zip_eq_zipWith {A B C : Type}
    (f : A → B → C) (xs : List A) (ys : List B) :
    (xs.zip ys).map (fun p => f p.1 p.2) = List.zipWith f xs ys := by
  induction xs generalizing ys with
  | nil => simp [List.zipWith]
  | cons x xs ih =>
      cases ys with
      | nil => simp [List.zipWith]
      | cons y ys => simp [List.zipWith, ih]

private theorem userBoundedBatch_zip_map_key_preserving
    (key k : ℕ) (rows : List RawRow) (values : List RawValue)
    (f : RawRow → RawValue → RawRow)
    (hkey : ∀ row value, RawRow.userKey key (f row value) =
      RawRow.userKey key row)
    (hrows : userBoundedBatch key k rows) :
    userBoundedBatch key k ((rows.zip values).map (fun p => f p.1 p.2)) := by
  intro u
  have hle :
      (((rows.zip values).map (fun p => f p.1 p.2)).filter
          (RawRow.hasUserKey key u)).length ≤
        (rows.filter (RawRow.hasUserKey key u)).length := by
    clear hrows k
    induction rows generalizing values with
    | nil => simp
    | cons row rows ih =>
        cases values with
        | nil => simp
        | cons value values =>
            have ihU := ih values
            have hhead : RawRow.hasUserKey key u (f row value) =
                RawRow.hasUserKey key u row := by
              unfold RawRow.hasUserKey
              rw [hkey row value]
            by_cases h : RawRow.hasUserKey key u row
            · simpa [hhead, h] using ihU
            · simpa [hhead, h] using ihU
  exact Nat.le_trans hle (hrows u)

private theorem userBoundedBatch_assignment_zip
    (key k : ℕ) (df : RawDataFrame) (series : RawSeries) (n : ℕ)
    (f : RawRow → RawValue → RawRow)
    (hkey : ∀ row value, RawRow.userKey key (f row value) =
      RawRow.userKey key row)
    (hrows : userBoundedBatch key k df.rows) :
    userBoundedBatch key k
      (((df.headRows n).rows.zip (series.takeRows n).toRawValues).map
        (fun p => f p.1 p.2)) := by
  cases hv : series.values <;>
    simpa [RawDataFrame.headRows_rows, RawSeries.takeRows, RawSeries.takeValues,
      RawSeriesValues.toRawValues, hv, List.map_take] using
      (userBoundedBatch_zip_map_key_preserving key k (df.rows.take n)
        (series.toRawValues.take n) f hkey
        (userBoundedBatch_take key k n df.rows hrows))

private theorem map_take_zip_eq_zipWith {A B C : Type}
    (f : A → B → C) (xs : List A) (ys : List B) :
    ((xs.take (min xs.length ys.length)).zip
      (ys.take (min xs.length ys.length))).map
        (fun p => f p.1 p.2) = List.zipWith f xs ys := by
  induction xs generalizing ys with
  | nil => simp [List.zipWith]
  | cons x xs ih =>
      cases ys with
      | nil => simp [List.zipWith]
      | cons y ys =>
          simp [List.zipWith, ih]

private theorem takeRows_toRawValues (k : ℕ) (s : RawSeries) :
    (s.takeRows k).toRawValues = s.toRawValues.take k := by
  cases hv : s.values <;>
    simp [RawSeries.takeRows, RawSeries.takeValues,
      RawSeriesValues.toRawValues, hv, List.map_take]

private theorem toRawValues_length (s : RawSeries) :
    s.toRawValues.length = s.values.length := by
  cases s with
  | mk vals _ _ =>
      cases vals <;>
        simp [RawSeries.toRawValues_eq, RawSeriesValues.toRawValues,
          RawSeriesValues.length]

private theorem setColumnByIndex_rows_zip (i : ℕ) (df : RawDataFrame)
    (s : RawSeries) :
    (df.setColumnByIndex i s).rows =
      List.zipWith (fun row value => row.set i value) df.rows s.toRawValues := by
  rw [RawDataFrame.setColumnByIndex_rows]
  simpa [RawDataFrame.headRows_rows, takeRows_toRawValues,
    toRawValues_length] using
    (map_take_zip_eq_zipWith (fun row value => row.set i value)
      df.rows s.toRawValues)

private theorem appendColumnByName_rows_zip (name : String) (df : RawDataFrame)
    (s : RawSeries) :
    (df.appendColumnByName name s).rows =
      List.zipWith (fun row value => row ++ [value]) df.rows s.toRawValues := by
  rw [RawDataFrame.appendColumnByName_rows]
  simpa [RawDataFrame.headRows_rows, takeRows_toRawValues,
    toRawValues_length] using
    (map_take_zip_eq_zipWith (fun row value => row ++ [value])
      df.rows s.toRawValues)

private theorem appendColumnByName_rows_zip_if
    {pd : ProdDomain} (name : String) (key : ℕ) (df : RawDataFrame) (s : RawSeries)
    (hdf : ProdDomain.checkDataFrame pd df)
    (hkey : key < pd.length) :
    (df.appendColumnByName name s).rows =
      List.zipWith (fun row value =>
        if key < row.length then row ++ [value] else row)
        df.rows s.toRawValues := by
  rw [appendColumnByName_rows_zip]
  rw [← map_zip_eq_zipWith
    (fun row value => row ++ [value]) df.rows s.toRawValues]
  rw [← map_zip_eq_zipWith
    (fun row value => if key < row.length then row ++ [value] else row)
    df.rows s.toRawValues]
  apply List.map_congr_left
  intro p hp
  rcases p with ⟨row, value⟩
  have hlen : row.length = pd.length := hdf.1 row (mem_fst_of_mem_zip hp)
  have hkrow : key < row.length := by rw [hlen]; exact hkey
  simp [hkrow]

private theorem take_map_at_map_length {α β : Type} (f : α → β) (xs : List α) :
    (xs.map f).take xs.length = xs.map f := by
  rw [List.take_eq_self_iff]
  simp

private theorem userBoundedBatch_appendColumnByName
    {pd : ProdDomain} (key k : ℕ) (name : String)
    (df : RawDataFrame) (s : RawSeries)
    (hdf : ProdDomain.checkDataFrame pd df)
    (hkey : key < pd.length)
    (hrows : userBoundedBatch key k df.rows) :
    userBoundedBatch key k (df.appendColumnByName name s).rows := by
  have hconditional := userBoundedBatch_assignment_zip key k df s
    (min df.rows.length s.values.length)
    (fun row value => if key < row.length then row ++ [value] else row)
    (fun row value => by
      by_cases hkrow : key < row.length
      · simp [hkrow, RawRow.userKey_append_left hkrow]
      · simp [hkrow]) hrows
  rw [RawDataFrame.appendColumnByName_rows]
  have heq :
      ((df.headRows (min df.rows.length s.values.length)).rows.zip
        (s.takeRows (min df.rows.length s.values.length)).toRawValues).map
          (fun p => p.1 ++ [p.2]) =
        ((df.headRows (min df.rows.length s.values.length)).rows.zip
          (s.takeRows (min df.rows.length s.values.length)).toRawValues).map
            (fun p => if key < p.1.length then p.1 ++ [p.2] else p.1) := by
    apply List.map_congr_left
    intro p hp
    rcases p with ⟨row, value⟩
    have hrow : row ∈ df.rows := by
      apply List.mem_of_mem_take
      simpa [RawDataFrame.headRows_rows] using mem_fst_of_mem_zip hp
    have hlen := hdf.1 row hrow
    have hkrow : key < row.length := by rw [hlen]; exact hkey
    simp [hkrow]
  rw [heq]
  exact hconditional

private theorem ProdDomain.checkDataFrame_appendColumnByName
    {pd : ProdDomain} {df : RawDataFrame} {d : ValueDomain}
    {series : RawSeries} {name : String}
    (hdf : ProdDomain.checkDataFrame pd df)
    (hs : ValueDomain.checkColumn d series.values) :
    ProdDomain.checkDataFrame
      (appendColumnDomain pd d) (df.appendColumnByName name series) := by
  unfold appendColumnDomain
  refine ⟨?_, ?_⟩
  · intro row hrow
    simp only [RawDataFrame.appendColumnByName_rows, List.mem_map] at hrow
    obtain ⟨p, hp, rfl⟩ := hrow
    rcases p with ⟨r, _v⟩
    rw [List.length_append, List.length_singleton]
    simp [hdf.1 r (mem_fst_of_mem_assignment_zip hp)]
  · intro j dj hdj row hrow
    simp only [RawDataFrame.appendColumnByName_rows, List.mem_map] at hrow
    obtain ⟨p, hp, rfl⟩ := hrow
    rcases p with ⟨r, v⟩
    by_cases hj : j < pd.length
    · have hpdj : pd[j]? = some dj := by
        simpa [List.getElem?_append_left hj] using hdj
      have hrj : (r ++ [v])[j]? = r[j]? := by
        rw [List.getElem?_append_left]
        rw [hdf.1 r (mem_fst_of_mem_assignment_zip hp)]
        exact hj
      rw [hrj]
      exact hdf.2 j dj hpdj r (mem_fst_of_mem_assignment_zip hp)
    · have hjle : pd.length ≤ j := Nat.le_of_not_gt hj
      have hjlt : j < pd.length + 1 := by
        have hsome := List.getElem?_eq_some_iff.mp hdj
        simpa [List.length_append, List.length_singleton] using hsome.1
      have hjEq : j = pd.length := by omega
      subst j
      have hdj' : d = dj := by
        rw [List.getElem?_append_right (Nat.le_refl pd.length)] at hdj
        simpa using hdj
      subst dj
      have hcell : (r ++ [v])[pd.length]? = some v := by
        have hrowlen : r.length = pd.length := hdf.1 r (mem_fst_of_mem_assignment_zip hp)
        rw [← hrowlen]
        simp
      rw [hcell]
      have hv := ValueDomain.checkRawValue_of_checkColumn hs (mem_snd_of_mem_assignment_zip hp)
      cases d <;> cases v <;> exact hv

private theorem PrivDataFrame.finiteValid_appendColumnByName
    {df : RawDataFrame} {series : RawSeries} {name : String}
    (hdf : ∀ row ∈ df.rows, ∀ cell ∈ row, RawValue.FiniteCell cell)
    (hs : RawSeriesValues.AllFinite series.values) :
    ∀ row ∈ (df.appendColumnByName name series).rows, ∀ cell ∈ row,
      RawValue.FiniteCell cell := by
  intro row hrow cell hcell
  simp only [RawDataFrame.appendColumnByName_rows, List.mem_map] at hrow
  obtain ⟨p, hp, rfl⟩ := hrow
  rcases p with ⟨r, v⟩
  rcases List.mem_append.mp hcell with hcellOld | hcellNew
  · exact hdf r (mem_fst_of_mem_assignment_zip hp) cell hcellOld
  · simp at hcellNew
    subst cell
    exact RawValue.finiteCell_of_series_allFinite hs (mem_snd_of_mem_assignment_zip hp)

def setColumnByIndexDataFrameRuleSound :
    RuleSoundness setColumnByIndexDataFrameImpl :=
  .ofBoundLocalAlign
    (counter_sound := counter_sound_same (by
      intro env c
      dsimp only [setColumnByIndexDataFrameImpl, RuleImpl]
      repeat (first | split | rfl)))
    (control_sound := by
      intro env env' c ctx
      have hcounter : ∀ env c, (setColumnByIndexDataFrameImpl env c).2 = c := by
        intro env c
        dsimp only [setColumnByIndexDataFrameImpl, RuleImpl]
        repeat (first | split | rfl)
      refine ⟨by rw [hcounter env c, hcounter env' c], ?_⟩
      have hctrl := ctx.control
      obtain ⟨haDF, hdDF, hbDF, hcDF, huDF, hmrDF⟩ := hctrl.lookup .here
      obtain hidx := hctrl.lookup (.there .here)
      obtain ⟨haS, hdS, hbS, hmrS⟩ := hctrl.lookup (.there (.there .here))
      dsimp only [setColumnByIndexDataFrameImpl, RuleImpl]
      cases hu_v : (env.lookup .here).unit with
      | user k mf =>
          have hu_v' : (env'.lookup .here).unit = .user k mf := huDF ▸ hu_v
          have hdoms : (env'.lookup .here).domain[env'.lookup (.there .here)]? =
              (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? := by
            rw [← hdDF, ← hidx]
          cases hdom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
          | none =>
              have hdom' : (env'.lookup .here).domain[env'.lookup (.there .here)]? = none := by
                rw [hdoms, hdom]
              simp [ResultControlRel,    hdom']
          | some d =>
              have hdom' : (env'.lookup .here).domain[env'.lookup (.there .here)]? =
                  some d := by
                rw [hdoms, hdom]
              by_cases hkey : (env.lookup (.there .here) : ℕ) = k
              · have hkey' : (env'.lookup (.there .here) : ℕ) = k := by
                  rw [← hidx]; exact hkey
                have hdomKey' : (env'.lookup .here).domain[k]? = some d := by
                  rw [← hkey']; exact hdom'
                simp [ResultControlRel,  hu_v',
                  hdomKey', hidx,  hkey']
              · have hkey' : ¬ ((env'.lookup (.there .here) : ℕ) = k) := by
                  intro hk
                  exact hkey (by rw [hidx]; exact hk)
                by_cases halign :
                    (env.lookup .here).align =
                      (env.lookup (.there (.there .here))).align
                · have halign' :
                      (env'.lookup .here).align =
                        (env'.lookup (.there (.there .here))).align := by
                    rw [← haDF, ← haS]; exact halign
                  simpa [ResultControlRel, ControlRel, PrivDataFrame.ControlRel,
                    RawDataFrame.setColumnByIndex_columns, hu_v, hu_v', hdom,
                    hdom', hidx, hdDF, hdS, hbDF, hcDF, huDF, hmrDF, hkey,
                    hkey', halign, halign']
                · have halign' : ¬ ((env'.lookup .here).align =
                        (env'.lookup (.there (.there .here))).align) := by
                    rw [← haDF, ← haS]; exact halign
                  simp [ResultControlRel,  hu_v',  hdom', hkey,
                    hkey', halign, halign']
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := huDF ▸ hu_v
          have hdoms : (env'.lookup .here).domain[env'.lookup (.there .here)]? =
              (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? := by
            rw [← hdDF, ← hidx]
          cases hdom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
          | none =>
              have hdom' : (env'.lookup .here).domain[env'.lookup (.there .here)]? = none := by
                rw [hdoms, hdom]
              simp [ResultControlRel,    hdom']
          | some d =>
              have hdom' : (env'.lookup .here).domain[env'.lookup (.there .here)]? =
                  some d := by
                rw [hdoms, hdom]
              by_cases halign :
                  (env.lookup .here).align =
                    (env.lookup (.there (.there .here))).align
              · have halign' :
                    (env'.lookup .here).align =
                      (env'.lookup (.there (.there .here))).align := by
                  rw [← haDF, ← haS]; exact halign
                simpa [ResultControlRel, ControlRel, PrivDataFrame.ControlRel,
                  RawDataFrame.setColumnByIndex_columns, hu_v, hu_v', hdom,
                  hdom', hidx, hdDF, hdS, hbDF, hcDF, huDF, hmrDF, halign,
                  halign']
              · have halign' : ¬ ((env'.lookup .here).align =
                      (env'.lookup (.there (.there .here))).align) := by
                  rw [← haDF, ← haS]; exact halign
                simp [ResultControlRel,  hu_v',  hdom', halign,
                  halign'])
    (metadata_sound := by
      intro env w c c' envVal h_apply
      refine ⟨?_, ?_, ?_, ?_⟩
      · dsimp only [setColumnByIndexDataFrameImpl, RuleImpl] at h_apply
        cases hu_v : (env.lookup .here).unit with
        | user key mf =>
            cases hdom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
            | none => simp [hdom] at h_apply
            | some _ =>
                simp [hu_v, hdom] at h_apply
                by_cases hkey : (env.lookup (.there .here) : ℕ) = key
                · simp [hkey] at h_apply
                · simp [hkey] at h_apply
                  split at h_apply
                  · simp at h_apply
                    obtain ⟨hw, _⟩ := h_apply
                    subst w
                    have hi : (env.lookup (.there .here) : ℕ) <
                        (env.lookup .here).domain.length :=
                      (List.getElem?_eq_some_iff.mp hdom).1
                    exact RawDataFrame.setColumnByIndex_indexValid _ _ _
                      (envVal.metadata .here).shape
                  · simp at h_apply
        | row =>
            cases hdom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
            | none => simp [hdom] at h_apply
            | some _ =>
                simp [hu_v, hdom] at h_apply
                split at h_apply
                · simp at h_apply
                  obtain ⟨hw, _⟩ := h_apply
                  subst w
                  exact RawDataFrame.setColumnByIndex_indexValid _ _ _
                    (envVal.metadata .here).shape
                · simp at h_apply
      · have hdomDF : ProdDomain.checkDataFrame (env.lookup .here).domain
            (env.lookup .here).value := (envVal.metadata .here).domain
        have hdomS : ValueDomain.checkColumn
            (env.lookup (.there (.there .here))).domain
            (env.lookup (.there (.there .here))).value.values :=
          (envVal.metadata (.there (.there .here))).domain
        dsimp only [setColumnByIndexDataFrameImpl, RuleImpl] at h_apply
        cases hu_v : (env.lookup .here).unit with
        | user key mf =>
            cases hdom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
            | none => simp [ hdom] at h_apply
            | some _ =>
                simp [hu_v, hdom] at h_apply
                by_cases hkey : (env.lookup (.there .here) : ℕ) = key
                · simp [hkey] at h_apply
                · simp [hkey] at h_apply
                  split at h_apply
                  · simp at h_apply
                    obtain ⟨hw, _⟩ := h_apply; subst hw
                    have hi : (env.lookup (.there .here) : ℕ) <
                        (env.lookup .here).domain.length :=
                      (List.getElem?_eq_some_iff.mp hdom).1
                    exact ProdDomain.checkDataFrame_setColumnByIndex hdomDF hdomS
                      hi
                  · simp at h_apply
        | row =>
            cases hdom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
            | none => simp [ hdom] at h_apply
            | some _ =>
                simp [hu_v, hdom] at h_apply
                split at h_apply
                · simp at h_apply
                  obtain ⟨hw, _⟩ := h_apply; subst hw
                  have hi : (env.lookup (.there .here) : ℕ) <
                      (env.lookup .here).domain.length :=
                    (List.getElem?_eq_some_iff.mp hdom).1
                  exact ProdDomain.checkDataFrame_setColumnByIndex hdomDF hdomS
                    hi
                · simp at h_apply
      · have hsize : MetadataComponent.SizeValid .privDataFrame (env.lookup .here) :=
          (envVal.metadata .here).size
        dsimp only [setColumnByIndexDataFrameImpl, RuleImpl] at h_apply
        cases hu_v : (env.lookup .here).unit with
        | user key mf =>
            cases hdom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
            | none => simp [ hdom] at h_apply
            | some _ =>
                simp [hu_v, hdom] at h_apply
                by_cases hkey : (env.lookup (.there .here) : ℕ) = key
                · simp [hkey] at h_apply
                · simp [hkey] at h_apply
                  split at h_apply
                  · simp at h_apply
                    obtain ⟨hw, _⟩ := h_apply; subst hw
                    refine ⟨?_, ?_⟩
                    · exact recordsCappedBy_of_length_le hsize.1 (by
                        simp [RawDataFrame.setColumnByIndex_rows,
                          List.length_zip])
                    · cases mf with
                      | none => trivial
                      | some kmax =>
                          have huser : userBoundedBatch key kmax
                              (env.lookup .here).value.rows := by
                            simpa [hu_v] using hsize.2
                          exact userBoundedBatch_assignment_zip
                            key kmax (env.lookup .here).value
                            (env.lookup (.there (.there .here))).value
                            (min (env.lookup .here).value.rows.length
                              (env.lookup (.there (.there .here))).value.values.length)
                            (fun row value => row.set (env.lookup (.there .here)) value)
                            (fun row value => RawRow.userKey_set_ne hkey)
                            huser
                  · simp at h_apply
        | row =>
            cases hdom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
            | none => simp [ hdom] at h_apply
            | some _ =>
                simp [hu_v, hdom] at h_apply
                split at h_apply
                · simp at h_apply
                  obtain ⟨hw, _⟩ := h_apply; subst hw
                  refine ⟨?_, by trivial⟩
                  cases hMR : (env.lookup .here).maxRecords with
                  | none => simp [recordsCappedBy]
                  | some N =>
                        have hcap := hsize.1
                        rw [hMR] at hcap
                        simp [recordsCappedBy] at hcap ⊢
                        exact Or.inl hcap
                · simp at h_apply
      · have hfinDF : ∀ row ∈ (env.lookup .here).value.rows, ∀ cell ∈ row,
            RawValue.FiniteCell cell := (envVal.metadata .here).finite
        have hfinS : RawSeriesValues.AllFinite
            (env.lookup (.there (.there .here))).value.values :=
          (envVal.metadata (.there (.there .here))).finite
        dsimp only [setColumnByIndexDataFrameImpl, RuleImpl] at h_apply
        cases hu_v : (env.lookup .here).unit with
        | user key mf =>
            cases hdom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
            | none => simp [ hdom] at h_apply
            | some _ =>
                simp [hu_v, hdom] at h_apply
                by_cases hkey : (env.lookup (.there .here) : ℕ) = key
                · simp [hkey] at h_apply
                · simp [hkey] at h_apply
                  split at h_apply
                  · simp at h_apply
                    obtain ⟨hw, _⟩ := h_apply; subst hw
                    exact PrivDataFrame.finiteValid_setColumnByIndex hfinDF hfinS
                  · simp at h_apply
        | row =>
            cases hdom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
            | none => simp [ hdom] at h_apply
            | some _ =>
                simp [hu_v, hdom] at h_apply
                split at h_apply
                · simp at h_apply
                  obtain ⟨hw, _⟩ := h_apply; subst hw
                  exact PrivDataFrame.finiteValid_setColumnByIndex hfinDF hfinS
                · simp at h_apply)
    (sound := by
      intro env env' w w' c c' hinv h₁ h₂ hctrl_out
      have hctrl := hinv.control
      have coreInv := hinv.sourceAlign
      obtain ⟨haDF, hdDF, _hbDF, _hcDF, huDF, _hmrDF⟩ := hctrl.lookup .here
      obtain hidx := hctrl.lookup (.there .here)
      obtain ⟨haS, _hdS, _hbS, _hmrS⟩ := hctrl.lookup (.there (.there .here))
      dsimp only [setColumnByIndexDataFrameImpl, RuleImpl] at h₁ h₂
      cases hu_v : (env.lookup .here).unit with
      | user key mf =>
          have hu_v' : (env'.lookup .here).unit = .user key mf := huDF ▸ hu_v
          have hdoms : (env'.lookup .here).domain[env'.lookup (.there .here)]? =
              (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? := by
            rw [← (PrivDataFrame.ControlRel.domain_eq (hctrl.lookup .here)), ← hidx]
          cases hdom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
          | none =>
              simp [ hdom] at h₁
          | some d =>
              have hdom' : (env'.lookup .here).domain[env'.lookup (.there .here)]? =
                  some d := by
                rw [hdoms, hdom]
              by_cases hkey : (env.lookup (.there .here) : ℕ) = key
              · have hdomKey : (env.lookup .here).domain[key]? = some d := by
                  rw [← hkey]; exact hdom
                simp [hu_v, hdomKey, hkey] at h₁
              · have hkey' : ¬ ((env'.lookup (.there .here) : ℕ) = key) := by
                  intro hk
                  exact hkey (by rw [hidx]; exact hk)
                by_cases halign :
                    (env.lookup .here).align =
                      (env.lookup (.there (.there .here))).align
                · have halign' :
                      (env'.lookup .here).align =
                        (env'.lookup (.there (.there .here))).align := by
                    rw [← haDF, ← haS]; exact halign
                  simp [hu_v, hdom, hkey, halign] at h₁
                  simp [hu_v', hdom', hkey', halign'] at h₂
                  obtain ⟨hw, hc1⟩ := h₁
                  obtain ⟨hw', hc2⟩ := h₂
                  subst w; subst c'; subst w'
                  have hout : (Metric.userBatchRows key).dist
                      ((env.lookup .here).value.setColumnByIndex
                        (env.lookup (.there .here))
                        (env.lookup (.there (.there .here))).value).rows
                      ((env'.lookup .here).value.setColumnByIndex
                        (env'.lookup (.there .here))
                        (env'.lookup (.there (.there .here))).value).rows
                      ≤ (env.lookup .here).bound := by
                    obtain ⟨σ, kind, xs, ys, proj_df, proj_s,
                            hs₁D, hs₁D', hs₂D, hs₂D', hxsys,
                            Valid, hvalidXs, hvalidYs, hcoh, _hmeta⟩ :=
                      coreInv.sharedSources.userSourceAlignedViewOfRef
                        (.privDataFrame) (.privSeries) .here
                        (.there (.there .here))
                        (by
                          simp [RecordCap.IsUserLevel, RecordCap.metricSpec,
                            RecordCap.impl, dataFrameRecordImpl,
                            dataFrameRecordSpec, hu_v,
                            RecordMetricSpec.userBatchRows])
                        halign trivial
                    have hdf_D : (env.lookup .here).value.rows =
                        xs.map proj_df := by
                      simpa [RecordCap.impl, dataFrameRecordImpl,
                        dataFrameRecordSpec] using hs₁D
                    have hdf_D' : (env'.lookup .here).value.rows =
                        ys.map proj_df := by
                      simpa [RecordCap.impl, dataFrameRecordImpl,
                        dataFrameRecordSpec] using hs₁D'
                    have hs_D : (env.lookup (.there (.there .here))).value.toRawValues =
                        xs.map proj_s := by
                      simpa [RecordCap.impl, seriesRecordImpl, seriesRecordSpec]
                        using hs₂D
                    have hs_D' : (env'.lookup (.there (.there .here))).value.toRawValues =
                        ys.map proj_s := by
                      simpa [RecordCap.impl, seriesRecordImpl, seriesRecordSpec]
                        using hs₂D'
                    have hs_len : (env.lookup (.there (.there .here))).value.values.length =
                        xs.length := by
                      calc
                        _ = (env.lookup (.there (.there .here))).value.toRawValues.length :=
                          (toRawValues_length _).symm
                        _ = _ := by simpa using congrArg List.length hs_D
                    have hs_len' : (env'.lookup (.there (.there .here))).value.values.length =
                        ys.length := by
                      calc
                        _ = (env'.lookup (.there (.there .here))).value.toRawValues.length :=
                          (toRawValues_length _).symm
                        _ = _ := by simpa using congrArg List.length hs_D'
                    rw [RawDataFrame.setColumnByIndex_rows,
                      RawDataFrame.setColumnByIndex_rows]
                    simp only [RawDataFrame.headRows_rows, takeRows_toRawValues]
                    rw [hdf_D, hdf_D', hs_D, hs_D']
                    simp [List.length_map, hs_len, hs_len',
                      take_map_at_map_length]
                    change (Metric.userBatchRows key).dist
                      ((List.zip (xs.map proj_df) (xs.map proj_s)).map
                        (fun p => p.1.set (env.lookup (.there .here)) p.2))
                      ((List.zip (ys.map proj_df) (ys.map proj_s)).map
                        (fun p => p.1.set (env'.lookup (.there .here)) p.2))
                      ≤ (env.lookup .here).bound
                    rw [show List.zip (xs.map proj_df) (xs.map proj_s) =
                        xs.map (fun x => (proj_df x, proj_s x)) by
                          change List.zipWith Prod.mk (xs.map proj_df) (xs.map proj_s) =
                            xs.map (fun x => (proj_df x, proj_s x))
                          rw [PrivJail.List.zipWith_map_same],
                      show List.zip (ys.map proj_df) (ys.map proj_s) =
                        ys.map (fun y => (proj_df y, proj_s y)) by
                          change List.zipWith Prod.mk (ys.map proj_df) (ys.map proj_s) =
                            ys.map (fun y => (proj_df y, proj_s y))
                          rw [PrivJail.List.zipWith_map_same]]
                    rw [← hidx]
                    have hcohInput : kind.UserMapCoherentOn
                        (RecordMetricSpec.userBatchRows key mf) proj_df Valid := by
                      simpa [RecordCap.metricSpec, RecordCap.impl,
                        dataFrameRecordImpl, dataFrameRecordSpec, hu_v] using hcoh
                    have hcohOut := userMapCoherentOn_setColumnByIndex
                      kind proj_df proj_s Valid key
                        (env.lookup (.there .here)) mf hkey hcohInput
                    simpa [List.map_map] using
                      (hcohOut.metric_nonexp rfl hvalidXs hvalidYs).trans hxsys
                  exact ⟨⟨PrivDataFrame.ControlRel.bound_eq hctrl_out, hout⟩,
                    (fun _hmono => alignBinaryViewSidecar coreInv .here
                      (.there (.there .here)) .privDataFrame .privSeries
                      .privDataFrame
                      (fun row value => row.set
                        (env.lookup (.there .here)) value)
                      halign.symm halign'.symm halign
                      (by
                        simpa [RecordCap.impl, dataFrameRecordImpl,
                          dataFrameRecordSpec] using
                          (setColumnByIndex_rows_zip
                            (env.lookup (.there .here))
                            (env.lookup .here).value
                            (env.lookup (.there (.there .here))).value))
                      (by
                        rw [← hidx]
                        simpa [RecordCap.impl, dataFrameRecordImpl,
                          dataFrameRecordSpec] using
                          (setColumnByIndex_rows_zip
                            (env.lookup (.there .here))
                            (env'.lookup .here).value
                            (env'.lookup (.there (.there .here))).value))
                      (Nat.le_refl _)
                      (.userMap
                        (RecordCap.recordMetricMode_privDataFrame_user
                          _ key mf hu_v)
                        (RecordCap.recordMetricMode_privDataFrame_user
                          _ key mf rfl)
                        (fun _ => trivial)
                        (Nat.le_refl _)
                        (by
                          intro σ kind proj_df proj_s Valid hcoh
                          have hcohInput : kind.UserMapCoherentOn
                              (RecordMetricSpec.userBatchRows key mf)
                              proj_df Valid := by
                            simpa [RecordCap.metricSpec, RecordCap.impl,
                              dataFrameRecordImpl, dataFrameRecordSpec,
                              hu_v] using hcoh
                          simpa [RecordCap.metricSpec, RecordCap.impl,
                            dataFrameRecordImpl, dataFrameRecordSpec, hu_v] using
                            (userMapCoherentOn_setColumnByIndex kind proj_df
                              proj_s Valid key (env.lookup (.there .here)) mf
                              hkey hcohInput))
                        (by
                          intro σ kind hmeta
                          simpa [RecordCap.metricSpec, RecordCap.impl,
                            dataFrameRecordImpl, dataFrameRecordSpec, hu_v]
                            using hmeta)))⟩
                · have halign' : ¬ ((env'.lookup .here).align =
                      (env'.lookup (.there (.there .here))).align) := by
                    rw [← haDF, ← haS]; exact halign
                  simp [hu_v,  hdom,  hkey,  halign] at h₁ h₂
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := huDF ▸ hu_v
          have hdoms : (env'.lookup .here).domain[env'.lookup (.there .here)]? =
              (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? := by
            rw [← (PrivDataFrame.ControlRel.domain_eq (hctrl.lookup .here)), ← hidx]
          cases hdom : (env.lookup .here).domain[(env.lookup (.there .here) : ℕ)]? with
          | none =>
              simp [ hdom] at h₁
          | some d =>
              have hdom' : (env'.lookup .here).domain[env'.lookup (.there .here)]? =
                  some d := by
                rw [hdoms, hdom]
              by_cases halign :
                  (env.lookup .here).align =
                    (env.lookup (.there (.there .here))).align
              · have halign' :
                    (env'.lookup .here).align =
                      (env'.lookup (.there (.there .here))).align := by
                  rw [← haDF, ← haS]; exact halign
                simp [hu_v, hdom, halign] at h₁
                simp [hu_v', hdom', halign'] at h₂
                obtain ⟨hw, hc1⟩ := h₁
                obtain ⟨hw', hc2⟩ := h₂
                subst w; subst c'; subst w'
                have hout : Metric.lcs.dist
                    ((env.lookup .here).value.setColumnByIndex
                      (env.lookup (.there .here))
                      (env.lookup (.there (.there .here))).value).rows
                    ((env'.lookup .here).value.setColumnByIndex
                      (env'.lookup (.there .here))
                      (env'.lookup (.there (.there .here))).value).rows
                    ≤ (env.lookup .here).bound := by
                  obtain ⟨σ, kind, xs, ys, proj_df, proj_s,
                          hs₁D, hs₁D', hs₂D, hs₂D', hxsys, hkind,
                          _hne₁⟩ :=
                    coreInv.sharedSources.sourceAlignedViewOfRef
                      (.privDataFrame) (.privSeries) .here (.there (.there .here))
                      (RecordCap.recordMetricMode_privDataFrame_row _ hu_v)
                      halign
                      trivial
                  have hdf_D : (env.lookup .here).value.rows = xs.map proj_df := hs₁D
                  have hdf_D' : (env'.lookup .here).value.rows = ys.map proj_df := hs₁D'
                  have hs_D : (env.lookup (.there (.there .here))).value.toRawValues
                      = xs.map proj_s := hs₂D
                  have hs_D' : (env'.lookup (.there (.there .here))).value.toRawValues
                      = ys.map proj_s := hs₂D'
                  have hs_len : (env.lookup (.there (.there .here))).value.values.length =
                      xs.length := by
                    calc
                      _ = (env.lookup (.there (.there .here))).value.toRawValues.length :=
                        (toRawValues_length _).symm
                      _ = _ := by simpa using congrArg List.length hs_D
                  have hs_len' : (env'.lookup (.there (.there .here))).value.values.length =
                      ys.length := by
                    calc
                      _ = (env'.lookup (.there (.there .here))).value.toRawValues.length :=
                        (toRawValues_length _).symm
                      _ = _ := by simpa using congrArg List.length hs_D'
                  rw [RawDataFrame.setColumnByIndex_rows,
                    RawDataFrame.setColumnByIndex_rows]
                  simp only [RawDataFrame.headRows_rows, takeRows_toRawValues]
                  rw [hdf_D, hdf_D', hs_D, hs_D']
                  simp [List.length_map, hs_len, hs_len',
                    take_map_at_map_length]
                  change lcsDist
                    ((List.zip (xs.map proj_df) (xs.map proj_s)).map
                      (fun p => p.1.set (env.lookup (.there .here)) p.2))
                    ((List.zip (ys.map proj_df) (ys.map proj_s)).map
                      (fun p => p.1.set (env'.lookup (.there .here)) p.2))
                    ≤ (env.lookup .here).bound
                  rw [show List.zip (xs.map proj_df) (xs.map proj_s) =
                      xs.map (fun x => (proj_df x, proj_s x)) by
                        change List.zipWith Prod.mk (xs.map proj_df) (xs.map proj_s) =
                          xs.map (fun x => (proj_df x, proj_s x))
                        rw [PrivJail.List.zipWith_map_same],
                    show List.zip (ys.map proj_df) (ys.map proj_s) =
                      ys.map (fun y => (proj_df y, proj_s y)) by
                        change List.zipWith Prod.mk (ys.map proj_df) (ys.map proj_s) =
                          ys.map (fun y => (proj_df y, proj_s y))
                        rw [PrivJail.List.zipWith_map_same]]
                  rw [← hidx]
                  exact (lcsDist_map_le _ _ _).trans
                    ((lcsDist_map_le (fun x => (proj_df x, proj_s x)) xs ys).trans
                      (kind.lcs_bound_of_mode
                        (hkind.trans
                          (RecordCap.recordMetricMode_privDataFrame_row _ hu_v))
                        hxsys))
                exact ⟨⟨PrivDataFrame.ControlRel.bound_eq hctrl_out, hout⟩,
                  (fun _hmono => alignBinaryViewSidecar coreInv .here
                    (.there (.there .here)) .privDataFrame .privSeries
                    .privDataFrame
                        (fun row value => row.set
                          (env.lookup (.there .here)) value)
                        halign.symm halign'.symm halign
                        (by
                          simpa [RecordCap.impl, dataFrameRecordImpl,
                            dataFrameRecordSpec] using
                            (setColumnByIndex_rows_zip
                              (env.lookup (.there .here))
                              (env.lookup .here).value
                              (env.lookup (.there (.there .here))).value))
                      (by
                        rw [← hidx]
                        simpa [RecordCap.impl, dataFrameRecordImpl,
                          dataFrameRecordSpec] using
                          (setColumnByIndex_rows_zip
                            (env.lookup (.there .here))
                            (env'.lookup .here).value
                            (env'.lookup (.there (.there .here))).value))
                    (Nat.le_refl _)
                    (.lcsZip
                      (RecordCap.recordMetricMode_privDataFrame_row _ hu_v)
                      (RecordCap.recordMetricMode_privDataFrame_row _ rfl)
                      (fun _ => trivial)
                      (Nat.le_refl _)))⟩
              · have halign' : ¬ ((env'.lookup .here).align =
                    (env'.lookup (.there (.there .here))).align) := by
                  rw [← haDF, ← haS]; exact halign
                simp [hu_v,  hdom,  halign] at h₁ h₂)

def appendColumnByNameDataFrameRuleSound :
    RuleSoundness appendColumnByNameDataFrameImpl :=
  .ofBoundLocalAlign
    (counter_sound := counter_sound_same (by
      intro env c
      dsimp only [appendColumnByNameDataFrameImpl, RuleImpl]
      repeat (first | split | rfl)))
    (control_sound := by
      intro env env' c ctx
      have hcounter : ∀ env c, (appendColumnByNameDataFrameImpl env c).2 = c := by
        intro env c
        dsimp only [appendColumnByNameDataFrameImpl, RuleImpl]
        repeat (first | split | rfl)
      refine ⟨by rw [hcounter env c, hcounter env' c], ?_⟩
      have hctrl := ctx.control
      obtain ⟨haDF, hdDF, hbDF, hcDF, huDF, hmrDF⟩ := hctrl.lookup .here
      obtain hname := hctrl.lookup (.there .here)
      obtain ⟨haS, hdS, hbS, hmrS⟩ := hctrl.lookup (.there (.there .here))
      dsimp only [appendColumnByNameDataFrameImpl, RuleImpl]
      cases hu_v : (env.lookup .here).unit with
      | user k mf =>
          have hu_v' : (env'.lookup .here).unit = .user k mf := huDF ▸ hu_v
          have hcol' :
              colNameToIndex (env'.lookup .here).value.columns
                  (env'.lookup (.there .here)) =
                colNameToIndex (env.lookup .here).value.columns
                  (env.lookup (.there .here)) := by
            rw [← hcDF, ← hname]
          cases hcol : colNameToIndex (env.lookup .here).value.columns
              (env.lookup (.there .here)) with
          | some i =>
              have hcolSome :
                  colNameToIndex (env'.lookup .here).value.columns
                      (env'.lookup (.there .here)) = some i := by
                rw [hcol', hcol]
              simp [ResultControlRel, hcolSome, hname]
          | none =>
              have hcolNone :
                  colNameToIndex (env'.lookup .here).value.columns
                      (env'.lookup (.there .here)) = none := by
                rw [hcol', hcol]
              by_cases hkey : k < (env.lookup .here).domain.length
              · have hkey' : k < (env'.lookup .here).domain.length := by
                  rwa [← hdDF]
                by_cases halign :
                    (env.lookup .here).align =
                      (env.lookup (.there (.there .here))).align
                · have halign' :
                      (env'.lookup .here).align =
                        (env'.lookup (.there (.there .here))).align := by
                    rw [← haDF, ← haS]; exact halign
                  simpa [ResultControlRel, ControlRel, PrivDataFrame.ControlRel,
                    RawDataFrame.appendColumnByName_columns, appendColumnDomain,
                    hu_v, hu_v', hcol, hcolNone, hkey, hkey', hdDF, hdS,
                    hbDF, hcDF, hname, huDF, hmrDF, halign, halign']
                · have halign' : ¬ ((env'.lookup .here).align =
                        (env'.lookup (.there (.there .here))).align) := by
                    rw [← haDF, ← haS]; exact halign
                  simp [ResultControlRel,  hu_v',  hcolNone,
                    hkey, hkey', halign, halign']
              · have hkey' : ¬ k < (env'.lookup .here).domain.length := by
                  rwa [← hdDF]
                simp [ResultControlRel,  hu_v',  hcolNone, hkey,
                  hkey']
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := huDF ▸ hu_v
          have hcol' :
              colNameToIndex (env'.lookup .here).value.columns
                  (env'.lookup (.there .here)) =
                colNameToIndex (env.lookup .here).value.columns
                  (env.lookup (.there .here)) := by
            rw [← hcDF, ← hname]
          cases hcol : colNameToIndex (env.lookup .here).value.columns
              (env.lookup (.there .here)) with
          | some i =>
              have hcolSome :
                  colNameToIndex (env'.lookup .here).value.columns
                      (env'.lookup (.there .here)) = some i := by
                rw [hcol', hcol]
              simp [ResultControlRel, hcolSome, hname]
          | none =>
              have hcolNone :
                  colNameToIndex (env'.lookup .here).value.columns
                      (env'.lookup (.there .here)) = none := by
                rw [hcol', hcol]
              by_cases halign :
                  (env.lookup .here).align =
                    (env.lookup (.there (.there .here))).align
              · have halign' :
                    (env'.lookup .here).align =
                      (env'.lookup (.there (.there .here))).align := by
                  rw [← haDF, ← haS]; exact halign
                simpa [ResultControlRel, ControlRel, PrivDataFrame.ControlRel,
                  RawDataFrame.appendColumnByName_columns, appendColumnDomain,
                  hu_v, hu_v', hcol, hcolNone, hdDF, hdS, hbDF, hcDF, hname,
                  huDF, hmrDF, halign, halign']
              · have halign' : ¬ ((env'.lookup .here).align =
                      (env'.lookup (.there (.there .here))).align) := by
                  rw [← haDF, ← haS]; exact halign
                simp [ResultControlRel,  hu_v',  hcolNone, halign,
                  halign'])
    (metadata_sound := by
      intro env w c c' envVal h_apply
      refine ⟨?_, ?_, ?_, ?_⟩
      · dsimp only [appendColumnByNameDataFrameImpl, RuleImpl] at h_apply
        cases hu_v : (env.lookup .here).unit with
        | user key mf =>
            cases hcol : colNameToIndex (env.lookup .here).value.columns
                (env.lookup (.there .here)) with
            | some _ => simp [hcol] at h_apply
            | none =>
                simp [hu_v, hcol] at h_apply
                by_cases hkey : key < (env.lookup .here).domain.length
                · simp [hkey] at h_apply
                  split at h_apply
                  · simp at h_apply
                    obtain ⟨hw, _⟩ := h_apply
                    subst w
                    exact RawDataFrame.appendColumnByName_indexValid _ _ _
                      (envVal.metadata .here).shape
                  · simp at h_apply
                · simp [hkey] at h_apply
        | row =>
            cases hcol : colNameToIndex (env.lookup .here).value.columns
                (env.lookup (.there .here)) with
            | some _ => simp [hcol] at h_apply
            | none =>
                simp [hu_v, hcol] at h_apply
                split at h_apply
                · simp at h_apply
                  obtain ⟨hw, _⟩ := h_apply
                  subst w
                  exact RawDataFrame.appendColumnByName_indexValid _ _ _
                    (envVal.metadata .here).shape
                · simp at h_apply
      · have hdomDF : ProdDomain.checkDataFrame (env.lookup .here).domain
            (env.lookup .here).value := (envVal.metadata .here).domain
        have hdomS : ValueDomain.checkColumn
            (env.lookup (.there (.there .here))).domain
            (env.lookup (.there (.there .here))).value.values :=
          (envVal.metadata (.there (.there .here))).domain
        dsimp only [appendColumnByNameDataFrameImpl, RuleImpl] at h_apply
        cases hu_v : (env.lookup .here).unit with
        | user key mf =>
            cases hcol : colNameToIndex (env.lookup .here).value.columns
                (env.lookup (.there .here)) with
            | some _ => simp [ hcol] at h_apply
            | none =>
                simp [hu_v, hcol] at h_apply
                by_cases hkey : key < (env.lookup .here).domain.length
                · simp [hkey] at h_apply
                  split at h_apply
                  · simp at h_apply
                    obtain ⟨hw, _⟩ := h_apply; subst hw
                    exact ProdDomain.checkDataFrame_appendColumnByName hdomDF hdomS
                  · simp at h_apply
                · simp [hkey] at h_apply
        | row =>
            cases hcol : colNameToIndex (env.lookup .here).value.columns
                (env.lookup (.there .here)) with
            | some _ => simp [ hcol] at h_apply
            | none =>
                simp [hu_v, hcol] at h_apply
                split at h_apply
                · simp at h_apply
                  obtain ⟨hw, _⟩ := h_apply; subst hw
                  exact ProdDomain.checkDataFrame_appendColumnByName hdomDF hdomS
                · simp at h_apply
      · have hsize : MetadataComponent.SizeValid .privDataFrame (env.lookup .here) :=
          (envVal.metadata .here).size
        have hdomDF : ProdDomain.checkDataFrame (env.lookup .here).domain
            (env.lookup .here).value := (envVal.metadata .here).domain
        dsimp only [appendColumnByNameDataFrameImpl, RuleImpl] at h_apply
        cases hu_v : (env.lookup .here).unit with
        | user key mf =>
            cases hcol : colNameToIndex (env.lookup .here).value.columns
                (env.lookup (.there .here)) with
            | some _ => simp [ hcol] at h_apply
            | none =>
                simp [hu_v, hcol] at h_apply
                by_cases hkey : key < (env.lookup .here).domain.length
                · simp [hkey] at h_apply
                  split at h_apply
                  · simp at h_apply
                    obtain ⟨hw, _⟩ := h_apply; subst hw
                    refine ⟨?_, ?_⟩
                    · exact recordsCappedBy_of_length_le hsize.1 (by
                        simp [RawDataFrame.appendColumnByName_rows,
                          List.length_zip])
                    · cases mf with
                      | none => trivial
                      | some kmax =>
                          have huser : userBoundedBatch key kmax
                              (env.lookup .here).value.rows := by
                            simpa [hu_v] using hsize.2
                          exact userBoundedBatch_appendColumnByName key kmax
                            (env.lookup (.there .here))
                            (env.lookup .here).value
                            (env.lookup (.there (.there .here))).value
                            hdomDF (by simpa using hkey) huser
                  · simp at h_apply
                · simp [hkey] at h_apply
        | row =>
            cases hcol : colNameToIndex (env.lookup .here).value.columns
                (env.lookup (.there .here)) with
            | some _ => simp [ hcol] at h_apply
            | none =>
                simp [hu_v, hcol] at h_apply
                split at h_apply
                · simp at h_apply
                  obtain ⟨hw, _⟩ := h_apply; subst hw
                  refine ⟨?_, by trivial⟩
                  cases hMR : (env.lookup .here).maxRecords with
                  | none => simp [recordsCappedBy]
                  | some N =>
                      have hcap := hsize.1
                      rw [hMR] at hcap
                      simp [recordsCappedBy] at hcap ⊢
                      exact Or.inl hcap
                · simp at h_apply
      · have hfinDF : ∀ row ∈ (env.lookup .here).value.rows, ∀ cell ∈ row,
            RawValue.FiniteCell cell := (envVal.metadata .here).finite
        have hfinS : RawSeriesValues.AllFinite
            (env.lookup (.there (.there .here))).value.values :=
          (envVal.metadata (.there (.there .here))).finite
        dsimp only [appendColumnByNameDataFrameImpl, RuleImpl] at h_apply
        cases hu_v : (env.lookup .here).unit with
        | user key mf =>
            cases hcol : colNameToIndex (env.lookup .here).value.columns
                (env.lookup (.there .here)) with
            | some _ => simp [ hcol] at h_apply
            | none =>
                simp [hu_v, hcol] at h_apply
                by_cases hkey : key < (env.lookup .here).domain.length
                · simp [hkey] at h_apply
                  split at h_apply
                  · simp at h_apply
                    obtain ⟨hw, _⟩ := h_apply; subst hw
                    exact PrivDataFrame.finiteValid_appendColumnByName hfinDF hfinS
                  · simp at h_apply
                · simp [hkey] at h_apply
        | row =>
            cases hcol : colNameToIndex (env.lookup .here).value.columns
                (env.lookup (.there .here)) with
            | some _ => simp [ hcol] at h_apply
            | none =>
                simp [hu_v, hcol] at h_apply
                split at h_apply
                · simp at h_apply
                  obtain ⟨hw, _⟩ := h_apply; subst hw
                  exact PrivDataFrame.finiteValid_appendColumnByName hfinDF hfinS
                · simp at h_apply)
    (sound := by
      intro env env' w w' c c' hinv h₁ h₂ hctrl_out
      have hctrl := hinv.control
      have hvalid := hinv.valid
      have hvalid' := hinv.valid'
      have coreInv := hinv.sourceAlign
      obtain ⟨haDF, hdDF, _hbDF, _hcDF, huDF, _hmrDF⟩ := hctrl.lookup .here
      obtain hname := hctrl.lookup (.there .here)
      obtain ⟨haS, _hdS, _hbS, _hmrS⟩ := hctrl.lookup (.there (.there .here))
      dsimp only [appendColumnByNameDataFrameImpl, RuleImpl] at h₁ h₂
      cases hu_v : (env.lookup .here).unit with
      | user key mf =>
          have hu_v' : (env'.lookup .here).unit = .user key mf := huDF ▸ hu_v
          have hcol' :
              colNameToIndex (env'.lookup .here).value.columns
                  (env'.lookup (.there .here)) =
                colNameToIndex (env.lookup .here).value.columns
                  (env.lookup (.there .here)) := by
            rw [← (PrivDataFrame.ControlRel.columns_eq (hctrl.lookup .here)),
              ← hname]
          cases hcol : colNameToIndex (env.lookup .here).value.columns
              (env.lookup (.there .here)) with
          | some i =>
              simp [ hcol] at h₁
          | none =>
              have hcolNone :
                  colNameToIndex (env'.lookup .here).value.columns
                      (env'.lookup (.there .here)) = none := by
                rw [hcol', hcol]
              by_cases hkey : key < (env.lookup .here).domain.length
              · have hkey' : key < (env'.lookup .here).domain.length := by
                  rwa [← hdDF]
                by_cases halign :
                    (env.lookup .here).align =
                      (env.lookup (.there (.there .here))).align
                · have halign' :
                      (env'.lookup .here).align =
                        (env'.lookup (.there (.there .here))).align := by
                    rw [← haDF, ← haS]; exact halign
                  simp [hu_v, hcol, hkey, halign] at h₁
                  simp [hu_v', hcolNone, hkey', halign'] at h₂
                  obtain ⟨hw, hc1⟩ := h₁
                  obtain ⟨hw', hc2⟩ := h₂
                  subst w; subst c'; subst w'
                  have hout : (Metric.userBatchRows key).dist
                      ((env.lookup .here).value.appendColumnByName
                        (env.lookup (.there .here))
                        (env.lookup (.there (.there .here))).value).rows
                      ((env'.lookup .here).value.appendColumnByName
                        (env'.lookup (.there .here))
                        (env'.lookup (.there (.there .here))).value).rows
                      ≤ (env.lookup .here).bound := by
                    have hdomDF : ProdDomain.checkDataFrame (env.lookup .here).domain
                        (env.lookup .here).value := (hvalid.metadata .here).domain
                    have hdomDF' : ProdDomain.checkDataFrame (env'.lookup .here).domain
                        (env'.lookup .here).value := (hvalid'.metadata .here).domain
                    obtain ⟨σ, kind, xs, ys, proj_df, proj_s,
                            hs₁D, hs₁D', hs₂D, hs₂D', hxsys,
                            Valid, hvalidXs, hvalidYs, hcoh, _hmeta⟩ :=
                      coreInv.sharedSources.userSourceAlignedViewOfRef
                        (.privDataFrame) (.privSeries) .here
                        (.there (.there .here))
                        (by
                          simp [RecordCap.IsUserLevel, RecordCap.metricSpec,
                            RecordCap.impl, dataFrameRecordImpl,
                            dataFrameRecordSpec, hu_v,
                            RecordMetricSpec.userBatchRows])
                        halign trivial
                    have hdf_D : (env.lookup .here).value.rows =
                        xs.map proj_df := by
                      simpa [RecordCap.impl, dataFrameRecordImpl,
                        dataFrameRecordSpec] using hs₁D
                    have hdf_D' : (env'.lookup .here).value.rows =
                        ys.map proj_df := by
                      simpa [RecordCap.impl, dataFrameRecordImpl,
                        dataFrameRecordSpec] using hs₁D'
                    have hs_D : (env.lookup (.there (.there .here))).value.toRawValues =
                        xs.map proj_s := by
                      simpa [RecordCap.impl, seriesRecordImpl, seriesRecordSpec]
                        using hs₂D
                    have hs_D' : (env'.lookup (.there (.there .here))).value.toRawValues =
                        ys.map proj_s := by
                      simpa [RecordCap.impl, seriesRecordImpl, seriesRecordSpec]
                        using hs₂D'
                    have hs_len : (env.lookup (.there (.there .here))).value.values.length =
                        xs.length := by
                      calc
                        _ = (env.lookup (.there (.there .here))).value.toRawValues.length :=
                          (toRawValues_length _).symm
                        _ = _ := by simpa using congrArg List.length hs_D
                    have hs_len' : (env'.lookup (.there (.there .here))).value.values.length =
                        ys.length := by
                      calc
                        _ = (env'.lookup (.there (.there .here))).value.toRawValues.length :=
                          (toRawValues_length _).symm
                        _ = _ := by simpa using congrArg List.length hs_D'
                    rw [RawDataFrame.appendColumnByName_rows,
                      RawDataFrame.appendColumnByName_rows]
                    simp only [RawDataFrame.headRows_rows, takeRows_toRawValues]
                    rw [hdf_D, hdf_D', hs_D, hs_D']
                    simp [List.length_map, hs_len, hs_len',
                      take_map_at_map_length]
                    change (Metric.userBatchRows key).dist
                      ((List.zip (xs.map proj_df) (xs.map proj_s)).map
                        (fun p => p.1 ++ [p.2]))
                      ((List.zip (ys.map proj_df) (ys.map proj_s)).map
                        (fun p => p.1 ++ [p.2]))
                      ≤ (env.lookup .here).bound
                    rw [show List.zip (xs.map proj_df) (xs.map proj_s) =
                        xs.map (fun x => (proj_df x, proj_s x)) by
                          change List.zipWith Prod.mk (xs.map proj_df) (xs.map proj_s) =
                            xs.map (fun x => (proj_df x, proj_s x))
                          rw [PrivJail.List.zipWith_map_same],
                      show List.zip (ys.map proj_df) (ys.map proj_s) =
                        ys.map (fun y => (proj_df y, proj_s y)) by
                          change List.zipWith Prod.mk (ys.map proj_df) (ys.map proj_s) =
                            ys.map (fun y => (proj_df y, proj_s y))
                          rw [PrivJail.List.zipWith_map_same]]
                    have hxsMap :
                        (xs.map (fun x => proj_df x ++ [proj_s x])) =
                          xs.map (fun x =>
                            if key < (proj_df x).length then
                              proj_df x ++ [proj_s x]
                            else proj_df x) := by
                      apply List.map_congr_left
                      intro x hx
                      have hmem : proj_df x ∈ (env.lookup .here).value.rows := by
                        rw [hdf_D]
                        exact List.mem_map_of_mem hx
                      have hlen : (proj_df x).length =
                          (env.lookup .here).domain.length := hdomDF.1 (proj_df x) hmem
                      have hkrow : key < (proj_df x).length := by
                        rw [hlen]; exact hkey
                      simp [hkrow]
                    have hysMap :
                        (ys.map (fun y => proj_df y ++ [proj_s y])) =
                          ys.map (fun y =>
                            if key < (proj_df y).length then
                              proj_df y ++ [proj_s y]
                            else proj_df y) := by
                      apply List.map_congr_left
                      intro y hy
                      have hmem : proj_df y ∈ (env'.lookup .here).value.rows := by
                        rw [hdf_D']
                        exact List.mem_map_of_mem hy
                      have hlen : (proj_df y).length =
                          (env'.lookup .here).domain.length := hdomDF'.1 (proj_df y) hmem
                      have hkrow : key < (proj_df y).length := by
                        rw [hlen]; exact hkey'
                      simp [hkrow]
                    rw [List.map_map, List.map_map]
                    simp only
                    change (Metric.userBatchRows key).dist
                      (xs.map (fun x => proj_df x ++ [proj_s x]))
                      (ys.map (fun y => proj_df y ++ [proj_s y]))
                      ≤ (env.lookup .here).bound
                    rw [hxsMap, hysMap]
                    have hcohInput : kind.UserMapCoherentOn
                        (RecordMetricSpec.userBatchRows key mf) proj_df Valid := by
                      simpa [RecordCap.metricSpec, RecordCap.impl,
                        dataFrameRecordImpl, dataFrameRecordSpec, hu_v] using hcoh
                    have hcohOut := userMapCoherentOn_appendColumnByName
                      kind proj_df proj_s Valid key mf hcohInput
                    simpa [List.map_map] using
                      (hcohOut.metric_nonexp rfl hvalidXs hvalidYs).trans hxsys
                  have hdomDF : ProdDomain.checkDataFrame
                      (env.lookup .here).domain (env.lookup .here).value :=
                    (hvalid.metadata .here).domain
                  have hdomDF' : ProdDomain.checkDataFrame
                      (env'.lookup .here).domain (env'.lookup .here).value :=
                    (hvalid'.metadata .here).domain
                  exact ⟨⟨PrivDataFrame.ControlRel.bound_eq hctrl_out, hout⟩,
                    (fun _hmono => alignBinaryViewSidecar coreInv .here
                      (.there (.there .here)) .privDataFrame .privSeries
                      .privDataFrame
                      (fun row value =>
                        if key < row.length then row ++ [value] else row)
                      halign.symm halign'.symm halign
                      (by
                        simpa [RecordCap.impl, dataFrameRecordImpl,
                          dataFrameRecordSpec] using
                          (appendColumnByName_rows_zip_if
                            (pd := (env.lookup .here).domain)
                            (name := env.lookup (.there .here))
                            (key := key)
                            (env.lookup .here).value
                            (env.lookup (.there (.there .here))).value
                            hdomDF hkey))
                      (by
                        simpa [RecordCap.impl, dataFrameRecordImpl,
                          dataFrameRecordSpec] using
                          (appendColumnByName_rows_zip_if
                            (pd := (env'.lookup .here).domain)
                            (name := env.lookup (.there .here))
                            (key := key)
                            (env'.lookup .here).value
                            (env'.lookup (.there (.there .here))).value
                            hdomDF' hkey'))
                      (Nat.le_refl _)
                      (.userMap
                        (RecordCap.recordMetricMode_privDataFrame_user
                          _ key mf hu_v)
                        (RecordCap.recordMetricMode_privDataFrame_user
                          _ key mf rfl)
                        (fun _ => trivial)
                        (Nat.le_refl _)
                        (by
                          intro σ kind proj_df proj_s Valid hcoh
                          have hcohInput : kind.UserMapCoherentOn
                              (RecordMetricSpec.userBatchRows key mf)
                              proj_df Valid := by
                            simpa [RecordCap.metricSpec, RecordCap.impl,
                              dataFrameRecordImpl, dataFrameRecordSpec,
                              hu_v] using hcoh
                          simpa [RecordCap.metricSpec, RecordCap.impl,
                            dataFrameRecordImpl, dataFrameRecordSpec, hu_v] using
                            (userMapCoherentOn_appendColumnByName kind proj_df
                              proj_s Valid key mf hcohInput))
                        (by
                          intro σ kind hmeta
                          simpa [RecordCap.metricSpec, RecordCap.impl,
                            dataFrameRecordImpl, dataFrameRecordSpec, hu_v]
                            using hmeta)))⟩
                · have halign' : ¬ ((env'.lookup .here).align =
                      (env'.lookup (.there (.there .here))).align) := by
                    rw [← haDF, ← haS]; exact halign
                  simp [hu_v,  hcol,  hkey,  halign] at h₁ h₂
              · simp [hu_v, hcol, hkey] at h₁
      | row =>
          have hu_v' : (env'.lookup .here).unit = .row := huDF ▸ hu_v
          have hcol' :
              colNameToIndex (env'.lookup .here).value.columns
                  (env'.lookup (.there .here)) =
                colNameToIndex (env.lookup .here).value.columns
                  (env.lookup (.there .here)) := by
            rw [← (PrivDataFrame.ControlRel.columns_eq (hctrl.lookup .here)),
              ← hname]
          cases hcol : colNameToIndex (env.lookup .here).value.columns
              (env.lookup (.there .here)) with
          | some i =>
              simp [ hcol] at h₁
          | none =>
              have hcolNone :
                  colNameToIndex (env'.lookup .here).value.columns
                      (env'.lookup (.there .here)) = none := by
                rw [hcol', hcol]
              by_cases halign :
                  (env.lookup .here).align =
                    (env.lookup (.there (.there .here))).align
              · have halign' :
                    (env'.lookup .here).align =
                      (env'.lookup (.there (.there .here))).align := by
                  rw [← haDF, ← haS]; exact halign
                simp [hu_v, hcol, halign] at h₁
                simp [hu_v', hcolNone, halign'] at h₂
                obtain ⟨hw, hc1⟩ := h₁
                obtain ⟨hw', hc2⟩ := h₂
                subst w; subst c'; subst w'
                have hout : Metric.lcs.dist
                    ((env.lookup .here).value.appendColumnByName
                      (env.lookup (.there .here))
                      (env.lookup (.there (.there .here))).value).rows
                    ((env'.lookup .here).value.appendColumnByName
                      (env'.lookup (.there .here))
                      (env'.lookup (.there (.there .here))).value).rows
                    ≤ (env.lookup .here).bound := by
                  obtain ⟨σ, kind, xs, ys, proj_df, proj_s,
                          hs₁D, hs₁D', hs₂D, hs₂D', hxsys, hkind,
                          _hne₁⟩ :=
                    coreInv.sharedSources.sourceAlignedViewOfRef
                      (.privDataFrame) (.privSeries) .here (.there (.there .here))
                      (RecordCap.recordMetricMode_privDataFrame_row _ hu_v)
                      halign
                      trivial
                  have hdf_D : (env.lookup .here).value.rows = xs.map proj_df := hs₁D
                  have hdf_D' : (env'.lookup .here).value.rows = ys.map proj_df := hs₁D'
                  have hs_D : (env.lookup (.there (.there .here))).value.toRawValues
                      = xs.map proj_s := hs₂D
                  have hs_D' : (env'.lookup (.there (.there .here))).value.toRawValues
                      = ys.map proj_s := hs₂D'
                  have hs_len : (env.lookup (.there (.there .here))).value.values.length =
                      xs.length := by
                    calc
                      _ = (env.lookup (.there (.there .here))).value.toRawValues.length :=
                        (toRawValues_length _).symm
                      _ = _ := by simpa using congrArg List.length hs_D
                  have hs_len' : (env'.lookup (.there (.there .here))).value.values.length =
                      ys.length := by
                    calc
                      _ = (env'.lookup (.there (.there .here))).value.toRawValues.length :=
                        (toRawValues_length _).symm
                      _ = _ := by simpa using congrArg List.length hs_D'
                  rw [RawDataFrame.appendColumnByName_rows,
                    RawDataFrame.appendColumnByName_rows]
                  simp only [RawDataFrame.headRows_rows, takeRows_toRawValues]
                  rw [hdf_D, hdf_D', hs_D, hs_D']
                  simp [List.length_map, hs_len, hs_len',
                    take_map_at_map_length]
                  change lcsDist
                    ((List.zip (xs.map proj_df) (xs.map proj_s)).map
                      (fun p => p.1 ++ [p.2]))
                    ((List.zip (ys.map proj_df) (ys.map proj_s)).map
                      (fun p => p.1 ++ [p.2]))
                    ≤ (env.lookup .here).bound
                  rw [show List.zip (xs.map proj_df) (xs.map proj_s) =
                      xs.map (fun x => (proj_df x, proj_s x)) by
                        change List.zipWith Prod.mk (xs.map proj_df) (xs.map proj_s) =
                          xs.map (fun x => (proj_df x, proj_s x))
                        rw [PrivJail.List.zipWith_map_same],
                    show List.zip (ys.map proj_df) (ys.map proj_s) =
                      ys.map (fun y => (proj_df y, proj_s y)) by
                        change List.zipWith Prod.mk (ys.map proj_df) (ys.map proj_s) =
                          ys.map (fun y => (proj_df y, proj_s y))
                        rw [PrivJail.List.zipWith_map_same]]
                  exact (lcsDist_map_le _ _ _).trans
                    ((lcsDist_map_le (fun x => (proj_df x, proj_s x)) xs ys).trans
                      (kind.lcs_bound_of_mode
                        (hkind.trans
                          (RecordCap.recordMetricMode_privDataFrame_row _ hu_v))
                        hxsys))
                exact ⟨⟨PrivDataFrame.ControlRel.bound_eq hctrl_out, hout⟩,
                  (fun _hmono => alignBinaryViewSidecar coreInv .here
                    (.there (.there .here)) .privDataFrame .privSeries
                    .privDataFrame (fun row value => row ++ [value])
                      halign.symm halign'.symm halign
                      (by
                        simpa [RecordCap.impl, dataFrameRecordImpl,
                          dataFrameRecordSpec] using
                          (appendColumnByName_rows_zip
                            (env.lookup (.there .here))
                            (env.lookup .here).value
                            (env.lookup (.there (.there .here))).value))
                    (by
                      simpa [RecordCap.impl, dataFrameRecordImpl,
                        dataFrameRecordSpec] using
                        (appendColumnByName_rows_zip
                          (env'.lookup (.there .here))
                          (env'.lookup .here).value
                          (env'.lookup (.there (.there .here))).value))
                    (Nat.le_refl _)
                    (.lcsZip
                      (RecordCap.recordMetricMode_privDataFrame_row _ hu_v)
                      (RecordCap.recordMetricMode_privDataFrame_row _ rfl)
                      (fun _ => trivial)
                      (Nat.le_refl _)))⟩
              · have halign' : ¬ ((env'.lookup .here).align =
                    (env'.lookup (.there (.there .here))).align) := by
                  rw [← haDF, ← haS]; exact halign
                simp [hu_v,  hcol,  halign] at h₁ h₂)


end PrivJail
