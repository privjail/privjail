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
import PrivJail.Raw.Pandas
import PrivJail.Extractor.Attributes

namespace PrivJail

@[reducible] def columnByIndexDataFrameImpl : RuleImpl [.privDataFrame, .pub ℕ] (.privSeries) :=
  fun env c =>
    let v := env.lookup .here
    let i : ℕ := env.lookup (.there .here)
    -- Column projection has a separate user-level rule because its
    -- sensitivity and Series unit differ from row-level projection.
    match v.unit with
    | .row =>
        ((match v.domain[i]? with
          | none =>
              Result.error (.indexError (some s!"column {i} out of bounds (width {v.domain.length})"))
          | some d =>
              match d with
              | .int64 s =>
                  Result.ok { value := v.value.colInt64Series i,
                              domain := .int64 s,
                              align := v.align,
                              bound := some v.bound,
                              maxRecords := v.maxRecords }
              | .nullableInt64 s =>
                  Result.ok { value := v.value.colNullableInt64Series i,
                              domain := .nullableInt64 s,
                              align := v.align,
                              bound := some v.bound,
                              maxRecords := v.maxRecords }
              | .uint64 s =>
                  Result.ok { value := v.value.colUInt64Series i,
                              domain := .uint64 s,
                              align := v.align,
                              bound := some v.bound,
                              maxRecords := v.maxRecords }
              | .nullableUInt64 s =>
                  Result.ok { value := v.value.colNullableUInt64Series i,
                              domain := .nullableUInt64 s,
                              align := v.align,
                              bound := some v.bound,
                              maxRecords := v.maxRecords }
              | .bool s =>
                  Result.ok { value := v.value.colBoolSeries i,
                              domain := .bool s,
                              align := v.align,
                              bound := some v.bound,
                              maxRecords := v.maxRecords }
              | .nullableBool s =>
                  Result.ok { value := v.value.colNullableBoolSeries i,
                              domain := .nullableBool s,
                              align := v.align,
                              bound := some v.bound,
                              maxRecords := v.maxRecords }
              | .string s =>
                  Result.ok { value := v.value.colStringSeries i,
                              domain := .string s,
                              align := v.align,
                              bound := some v.bound,
                              maxRecords := v.maxRecords }
              | .nullableString s =>
                  Result.ok { value := v.value.colNullableStringSeries i,
                              domain := .nullableString s,
                              align := v.align,
                              bound := some v.bound,
                              maxRecords := v.maxRecords }
              | .float64 s =>
                  Result.ok { value := v.value.colFloat64Series i,
                              domain := .float64 s,
                              align := v.align,
                              bound := some v.bound,
                              maxRecords := v.maxRecords }
              | .nullableFloat64 s =>
                  Result.ok { value := v.value.colNullableFloat64Series i,
                              domain := .nullableFloat64 s,
                              align := v.align,
                              bound := some v.bound,
                              maxRecords := v.maxRecords }), c)
    | .user _ _ =>
        (Result.error (.domainMismatch
          (some "columnByIndexDataFrameRule requires row-level DataFrame; use userToRowDataFrameRule first")), c)

@[python_helper]
def colNameToIndex (columns : List String) (name : String) : Option ℕ :=
  columns.findIdx? (· = name)

@[reducible] def columnIndexByNameDataFrameImpl : RuleImpl [.privDataFrame, .pub String] (.pub ℕ) :=
  fun env c =>
    let df := env.lookup .here
    let name : String := env.lookup (.there .here)
    match colNameToIndex df.value.columns name with
    | some i => (.ok i, c)
    | none => (.error (.indexError
        (some s!"column {name} not found")), c)

@[reducible] def hasColumnByNameDataFrameImpl :
    RuleImpl [.privDataFrame, .pub String] (.pub Bool) :=
  fun env c =>
    let df := env.lookup .here
    let name : String := env.lookup (.there .here)
    (.ok (colNameToIndex df.value.columns name).isSome, c)

@[python_unfold]
def allIndicesLt (cols : List ℕ) (n : ℕ) : Bool :=
  cols.all (fun j => decide (j < n))

@[python_helper]
def selectedKeyPosition (cols : List ℕ) (key : ℕ) : Option ℕ :=
  cols.findIdx? (fun j => j = key)

@[reducible] def selectRowByIndices
    (cols : List ℕ) (row : RawRow) : RawRow :=
  cols.map (fun j => match row[j]? with
    | some v => v
    | none => RawValue.int64 0)

@[python_helper]
def columnDomainAt (pd : ProdDomain) (j : ℕ) : ValueDomain :=
  match pd[j]? with
  | some d => d
  | none => .int64 .any

@[python_helper]
def selectColumnsDomain (cols : List ℕ) (pd : ProdDomain) :
    ProdDomain :=
  cols.map (columnDomainAt pd)

@[reducible] def selectColumnsDataFrameImpl :
    RuleImpl [.privDataFrame, .pub (List ℕ)] (.privDataFrame) :=
  fun env c =>
    let df := env.lookup .here
    let cols : List ℕ := env.lookup (.there .here)
    if allIndicesLt cols df.value.columns.length then
      if allIndicesLt cols df.domain.length then
        match df.unit with
        | .row =>
            (.ok { value := df.value.selectColumns cols,
                   domain := selectColumnsDomain cols df.domain,
                   unit := .row,
                   maxRecords := df.maxRecords,
                   align := df.align,
                   bound := df.bound }, c)
        | .user key mf =>
            match selectedKeyPosition cols key with
            | some newKey =>
                (.ok { value := df.value.selectColumns cols,
                       domain := selectColumnsDomain cols df.domain,
                       unit := .user newKey mf,
                       maxRecords := df.maxRecords,
                       align := df.align,
                       bound := df.bound }, c)
            | none =>
                match mf with
                | none => (.error .domainUnbounded, c)
                | some m =>
                    (.ok { value := df.value.selectColumns cols,
                           domain := selectColumnsDomain cols df.domain,
                           unit := .row,
                           maxRecords := df.maxRecords,
                           align := df.align,
                           bound := m * df.bound }, c)
      else
        (.error (.domainMismatch
          (some "selectColumnsDataFrameRule requires selected columns to exist in the tracked domain")), c)
    else
      (.error (.indexError
        (some s!"selectColumnsDataFrameRule column out of bounds (width {df.value.columns.length})")), c)

@[reducible] def columnIndicesByNameDataFrameImpl :
    RuleImpl [.privDataFrame, .pub (List String)] (.pub (List ℕ)) :=
  fun env c =>
    let df := env.lookup .here
    let names : List String := env.lookup (.there .here)
    match names.mapM (colNameToIndex df.value.columns) with
    | some idxs => (.ok idxs, c)
    | none =>
        (.error (.indexError
          (some "column not found")), c)

end PrivJail
