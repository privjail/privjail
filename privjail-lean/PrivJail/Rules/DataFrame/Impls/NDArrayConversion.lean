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
import PrivJail.Raw.Pandas.Primitive
import PrivJail.Extractor.Attributes

namespace PrivJail

@[python_helper]
def ProdDomain.allInt (pd : ProdDomain) : Bool :=
  pd.all (fun d => match d with | .int64 _ => true | _ => false)

/-! General Int64 magnitude metadata for DataFrame-to-NDArray conversion. -/

/-- Tight magnitude bound for values represented by one Int64 column.
    A finite declared range tightens the Int64 machine envelope; unbounded
    and non-range specifications retain the full envelope. -/
@[python_helper]
def ValueDomain.int64ColumnLinf (d : ValueDomain) : ℕ :=
  match d.intMaxAbs? with
  | some C => min C (2 ^ 63)
  | none => 2 ^ 63

/-- Tight common magnitude bound for an all-Int64 product domain. -/
@[python_helper]
def ProdDomain.int64Linf (pd : ProdDomain) : ℕ :=
  (pd.map ValueDomain.int64ColumnLinf).foldr max 0

/-- `dataFrameToInt64NDArrayRule`: convert an all-int row-level `.privDataFrame` into
    a rank-2 `.privNDArray`. The output carries the tight common magnitude
    bound derivable from the declared column domains and Int64 representation.
    Its record-LCS distance under `Metric.lcs` equals the input's row-LCS, so
    the privacy bound is preserved. -/
@[reducible] def dataFrameToInt64NDArrayImpl :
    RuleImpl [.privDataFrame] (.privNDArray) :=
  fun env c =>
    let df := env.lookup .here
    -- User-level conversion is explicit because changing the source metric
    -- from user batches to row LCS changes the public sensitivity bound.
    match df.unit with
    | .user _ _ => (.error .domainMismatch, c)
    | .row =>
        if df.domain.allInt then
          let ncols := df.domain.length
          (.ok {
            storage := .plain (.int64 (RawDataFrame.toInt64NDArray df.value ncols)),
            pshape := [.record, .fixed ncols],
            align := df.align,
            bound := df.bound,
            domain := .int64 (some df.domain.int64Linf) none none,
            maxRecords := df.maxRecords }, c)
        else
          (.error .domainMismatch, c)

@[python_helper]
def ProdDomain.allFloat (pd : ProdDomain) : Bool :=
  pd.all (fun d => match d with | .float64 _ => true | _ => false)

@[reducible] def dataFrameToFloat64NDArrayImpl :
    RuleImpl [.privDataFrame] (.privNDArray) :=
  fun env c =>
    let df := env.lookup .here
    -- User-level conversion is explicit because changing the source metric
    -- from user batches to row LCS changes the public sensitivity bound.
    match df.unit with
    | .user _ _ => (.error .domainMismatch, c)
    | .row =>
        if df.domain.allFloat then
          let ncols := df.domain.length
          (.ok {
            storage := .plain (.float64 (RawDataFrame.toFloat64NDArray df.value ncols)),
            pshape := [.record, .fixed ncols],
            align := df.align,
            bound := df.bound,
            domain := .float64 false none none none,
            maxRecords := df.maxRecords }, c)
        else
          (.error .domainMismatch, c)

end PrivJail
