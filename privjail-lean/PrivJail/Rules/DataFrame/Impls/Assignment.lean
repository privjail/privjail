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
import PrivJail.Rules.DataFrame.Impls.ColumnSelection

namespace PrivJail

@[reducible, python_unfold]
def appendColumnDomain (pd : ProdDomain) (d : ValueDomain) :
    ProdDomain :=
  pd ++ [d]

@[reducible] def setColumnByIndexDataFrameImpl :
    RuleImpl [.privDataFrame, .pub ℕ, .privSeries] (.privDataFrame) :=
  fun env c =>
    let df := env.lookup .here
    let i : ℕ := env.lookup (.there .here)
    let series := env.lookup (.there (.there .here))
    match df.domain[i]? with
    | none => (.error .domainMismatch, c)
    | some _ =>
        match df.unit with
        | .user key _ =>
            if i = key then
              (.error .domainMismatch, c)
            else if df.align = series.align then
              (.ok { value := df.value.setColumnByIndex i series.value,
                     domain := df.domain.set i series.domain,
                     unit := df.unit,
                     maxRecords := df.maxRecords,
                     align := df.align,
                     bound := df.bound }, c)
            else
              (.error .alignmentMismatch, c)
        | .row =>
            if df.align = series.align then
              (.ok { value := df.value.setColumnByIndex i series.value,
                     domain := df.domain.set i series.domain,
                     unit := df.unit,
                     maxRecords := df.maxRecords,
                     align := df.align,
                     bound := df.bound }, c)
            else
              (.error .alignmentMismatch, c)

@[reducible] def appendColumnByNameDataFrameImpl :
    RuleImpl [.privDataFrame, .pub String, .privSeries] (.privDataFrame) :=
  fun env c =>
    let df := env.lookup .here
    let name : String := env.lookup (.there .here)
    let series := env.lookup (.there (.there .here))
    match colNameToIndex df.value.columns name with
    | some _ =>
        (.error (.indexError
          (some s!"column {name} already exists")), c)
    | none =>
        match df.unit with
        | .user key _ =>
            if key < df.domain.length then
              if df.align = series.align then
                (.ok { value := df.value.appendColumnByName name series.value,
                       domain := appendColumnDomain df.domain series.domain,
                       unit := df.unit,
                       maxRecords := df.maxRecords,
                       align := df.align,
                       bound := df.bound }, c)
              else
                (.error .alignmentMismatch, c)
            else
              (.error .domainMismatch, c)
        | .row =>
            if df.align = series.align then
              (.ok { value := df.value.appendColumnByName name series.value,
                     domain := appendColumnDomain df.domain series.domain,
                     unit := df.unit,
                     maxRecords := df.maxRecords,
                     align := df.align,
                     bound := df.bound }, c)
            else
              (.error .alignmentMismatch, c)


end PrivJail
