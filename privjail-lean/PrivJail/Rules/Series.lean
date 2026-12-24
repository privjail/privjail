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

import PrivJail.Rules.Series.Impls.Cut
import PrivJail.Rules.Series.Impls.Crosstab
import PrivJail.Rules.Series.Impls.Elementwise
import PrivJail.Rules.Series.Impls.Quantize
import PrivJail.Rules.Series.Proofs
import PrivJail.Rules.Series.Proofs.Cut
import PrivJail.Rules.Series.Proofs.Crosstab
import PrivJail.Rules.Series.Proofs.Elementwise
import PrivJail.Rules.Series.Proofs.Quantize

namespace PrivJail

/-! Verified rules whose receiver or primary private input is `PrivSeries`.

The registry includes Series operations that cross an aggregation
boundary; operations on the resulting `PrivAggSeries` live in the
separate `AggSeries` registry. -/

def crosstabSeriesRule : Rule [.privSeries, .privSeries] .privAggDataFrame where
  impl := crosstabSeriesImpl
  sound := ⟨crosstabSeriesRuleSound⟩

def quantizeFloat64SeriesRule :
    Rule [.privSeries, .pub Float, .pub Float, .pub ℤ] (.privSeries) where
  impl := quantizeFloat64SeriesImpl
  sound := ⟨quantizeFloat64SeriesRuleSound⟩

/-- Pandas-compatible integer cut with missing values outside the bins. -/
def cutNullableInt64SeriesRule :
    Rule [.privSeries, .pub Int64, .pub Int64, .pub Int] (.privSeries) where
  impl := cutNullableInt64SeriesImpl
  sound := ⟨cutNullableInt64SeriesRuleSound⟩

/-- Pandas-compatible integer cut with public Float labels. -/
def cutNullableInt64WithFloat64LabelsSeriesRule :
    Rule [.privSeries, .pub Int64, .pub Int64, .pub Int, .pub (List Float)]
      (.privSeries) where
  impl := cutNullableInt64WithFloat64LabelsSeriesImpl
  sound := ⟨cutNullableInt64WithFloat64LabelsSeriesRuleSound⟩

def seriesDomainRule :
    Rule [.privSeries] (.pub ValueDomain) where
  impl := seriesDomainImpl
  sound := ⟨seriesDomainRuleSound⟩

def seriesAlignRule :
    Rule [.privSeries] (.pub AlignTag) where
  impl := seriesAlignImpl
  sound := ⟨seriesAlignRuleSound⟩

def seriesBoundRule :
    Rule [.privSeries] (.pub (Option Nat)) where
  impl := seriesBoundImpl
  sound := ⟨seriesBoundRuleSound⟩

def seriesMaxRecordsRule :
    Rule [.privSeries] (.pub (Option Nat)) where
  impl := seriesMaxRecordsImpl
  sound := ⟨seriesMaxRecordsRuleSound⟩

/-! ### `Series.size`

`Series.shape` is a Python tuple view over this verified scalar.  The
row count is private because it changes under row insert/delete
adjacency; its sensitivity is the Series standalone LCS bound.
-/

def seriesSizeRule :
    Rule [.privSeries] .privNat where
  impl := seriesSizeImpl
  sound := ⟨seriesSizeRuleSound⟩

def gtConstFloat64SeriesRule : Rule [.privSeries, .pub Float] (.privSeries) where
  impl := gtConstFloat64SeriesImpl
  sound := ⟨gtConstFloat64SeriesRuleSound⟩

def ltConstFloat64SeriesRule : Rule [.privSeries, .pub Float] (.privSeries) where
  impl := ltConstFloat64SeriesImpl
  sound := ⟨ltConstFloat64SeriesRuleSound⟩

def geConstFloat64SeriesRule : Rule [.privSeries, .pub Float] (.privSeries) where
  impl := geConstFloat64SeriesImpl
  sound := ⟨geConstFloat64SeriesRuleSound⟩

def leConstFloat64SeriesRule : Rule [.privSeries, .pub Float] (.privSeries) where
  impl := leConstFloat64SeriesImpl
  sound := ⟨leConstFloat64SeriesRuleSound⟩

def clipFloat64SeriesRule : Rule [.privSeries, .pub Float, .pub Float] (.privSeries) where
  impl := clipFloat64SeriesImpl
  sound := ⟨clipFloat64SeriesRuleSound⟩

def gtConstInt64SeriesRule : Rule [.privSeries, .pub Int64] (.privSeries) where
  impl := gtConstInt64SeriesImpl
  sound := ⟨gtConstInt64SeriesRuleSound⟩

def ltConstInt64SeriesRule : Rule [.privSeries, .pub Int64] (.privSeries) where
  impl := ltConstInt64SeriesImpl
  sound := ⟨ltConstInt64SeriesRuleSound⟩

def geConstInt64SeriesRule : Rule [.privSeries, .pub Int64] (.privSeries) where
  impl := geConstInt64SeriesImpl
  sound := ⟨geConstInt64SeriesRuleSound⟩

def leConstInt64SeriesRule : Rule [.privSeries, .pub Int64] (.privSeries) where
  impl := leConstInt64SeriesImpl
  sound := ⟨leConstInt64SeriesRuleSound⟩

def eqConstInt64SeriesRule : Rule [.privSeries, .pub Int64] (.privSeries) where
  impl := eqConstInt64SeriesImpl
  sound := ⟨eqConstInt64SeriesRuleSound⟩

def neConstInt64SeriesRule : Rule [.privSeries, .pub Int64] (.privSeries) where
  impl := neConstInt64SeriesImpl
  sound := ⟨neConstInt64SeriesRuleSound⟩

def gtConstUInt64SeriesRule : Rule [.privSeries, .pub UInt64] (.privSeries) where
  impl := gtConstUInt64SeriesImpl
  sound := ⟨gtConstUInt64SeriesRuleSound⟩

def ltConstUInt64SeriesRule : Rule [.privSeries, .pub UInt64] (.privSeries) where
  impl := ltConstUInt64SeriesImpl
  sound := ⟨ltConstUInt64SeriesRuleSound⟩

def geConstUInt64SeriesRule : Rule [.privSeries, .pub UInt64] (.privSeries) where
  impl := geConstUInt64SeriesImpl
  sound := ⟨geConstUInt64SeriesRuleSound⟩

def leConstUInt64SeriesRule : Rule [.privSeries, .pub UInt64] (.privSeries) where
  impl := leConstUInt64SeriesImpl
  sound := ⟨leConstUInt64SeriesRuleSound⟩

def eqConstUInt64SeriesRule : Rule [.privSeries, .pub UInt64] (.privSeries) where
  impl := eqConstUInt64SeriesImpl
  sound := ⟨eqConstUInt64SeriesRuleSound⟩

def neConstUInt64SeriesRule : Rule [.privSeries, .pub UInt64] (.privSeries) where
  impl := neConstUInt64SeriesImpl
  sound := ⟨neConstUInt64SeriesRuleSound⟩

def eqConstBoolSeriesRule : Rule [.privSeries, .pub Bool] (.privSeries) where
  impl := eqConstBoolSeriesImpl
  sound := ⟨eqConstBoolSeriesRuleSound⟩

def neConstBoolSeriesRule : Rule [.privSeries, .pub Bool] (.privSeries) where
  impl := neConstBoolSeriesImpl
  sound := ⟨neConstBoolSeriesRuleSound⟩

def eqConstStringSeriesRule : Rule [.privSeries, .pub String] (.privSeries) where
  impl := eqConstStringSeriesImpl
  sound := ⟨eqConstStringSeriesRuleSound⟩

def neConstStringSeriesRule : Rule [.privSeries, .pub String] (.privSeries) where
  impl := neConstStringSeriesImpl
  sound := ⟨neConstStringSeriesRuleSound⟩

def andConstBoolSeriesRule : Rule [.privSeries, .pub Bool] (.privSeries) where
  impl := andConstBoolSeriesImpl
  sound := ⟨andConstBoolSeriesRuleSound⟩

def orConstBoolSeriesRule : Rule [.privSeries, .pub Bool] (.privSeries) where
  impl := orConstBoolSeriesImpl
  sound := ⟨orConstBoolSeriesRuleSound⟩

def notBoolSeriesRule : Rule [.privSeries] (.privSeries) where
  impl := notBoolSeriesImpl
  sound := ⟨notBoolSeriesRuleSound⟩

def addConstInt64SeriesRule : Rule [.privSeries, .pub Int64] (.privSeries) where
  impl := addConstInt64SeriesImpl
  sound := ⟨addConstInt64SeriesRuleSound⟩

def subConstInt64SeriesRule : Rule [.privSeries, .pub Int64] (.privSeries) where
  impl := subConstInt64SeriesImpl
  sound := ⟨subConstInt64SeriesRuleSound⟩

def mulConstInt64SeriesRule : Rule [.privSeries, .pub Int64] (.privSeries) where
  impl := mulConstInt64SeriesImpl
  sound := ⟨mulConstInt64SeriesRuleSound⟩

def absInt64SeriesRule : Rule [.privSeries] (.privSeries) where
  impl := absInt64SeriesImpl
  sound := ⟨absInt64SeriesRuleSound⟩

def negInt64SeriesRule : Rule [.privSeries] (.privSeries) where
  impl := negInt64SeriesImpl
  sound := ⟨negInt64SeriesRuleSound⟩

def castUInt64ToInt64SeriesRule : Rule [.privSeries] (.privSeries) where
  impl := castUInt64ToInt64SeriesImpl
  sound := ⟨castUInt64ToInt64SeriesRuleSound⟩

def castBoolToInt64SeriesRule : Rule [.privSeries] (.privSeries) where
  impl := castBoolToInt64SeriesImpl
  sound := ⟨castBoolToInt64SeriesRuleSound⟩

def addInt64SeriesRule : Rule [.privSeries, .privSeries] (.privSeries) where
  impl := addInt64SeriesImpl
  sound := ⟨addInt64SeriesRuleSound⟩

def subInt64SeriesRule : Rule [.privSeries, .privSeries] (.privSeries) where
  impl := subInt64SeriesImpl
  sound := ⟨subInt64SeriesRuleSound⟩

def mulInt64SeriesRule : Rule [.privSeries, .privSeries] (.privSeries) where
  impl := mulInt64SeriesImpl
  sound := ⟨mulInt64SeriesRuleSound⟩

def ltInt64SeriesRule : Rule [.privSeries, .privSeries] (.privSeries) where
  impl := ltInt64SeriesImpl
  sound := ⟨ltInt64SeriesRuleSound⟩

def leInt64SeriesRule : Rule [.privSeries, .privSeries] (.privSeries) where
  impl := leInt64SeriesImpl
  sound := ⟨leInt64SeriesRuleSound⟩

def gtInt64SeriesRule : Rule [.privSeries, .privSeries] (.privSeries) where
  impl := gtInt64SeriesImpl
  sound := ⟨gtInt64SeriesRuleSound⟩

def geInt64SeriesRule : Rule [.privSeries, .privSeries] (.privSeries) where
  impl := geInt64SeriesImpl
  sound := ⟨geInt64SeriesRuleSound⟩

def eqInt64SeriesRule : Rule [.privSeries, .privSeries] (.privSeries) where
  impl := eqInt64SeriesImpl
  sound := ⟨eqInt64SeriesRuleSound⟩

def neInt64SeriesRule : Rule [.privSeries, .privSeries] (.privSeries) where
  impl := neInt64SeriesImpl
  sound := ⟨neInt64SeriesRuleSound⟩

def andBoolSeriesRule : Rule [.privSeries, .privSeries] (.privSeries) where
  impl := andBoolSeriesImpl
  sound := ⟨andBoolSeriesRuleSound⟩

def orBoolSeriesRule : Rule [.privSeries, .privSeries] (.privSeries) where
  impl := orBoolSeriesImpl
  sound := ⟨orBoolSeriesRuleSound⟩

def clipInt64SeriesRule : Rule [.privSeries, .pub Int64, .pub Int64] (.privSeries) where
  impl := clipInt64SeriesImpl
  sound := ⟨clipInt64SeriesRuleSound⟩

def betweenInt64SeriesRule : Rule [.privSeries, .pub Int64, .pub Int64] (.privSeries) where
  impl := betweenInt64SeriesImpl
  sound := ⟨betweenInt64SeriesRuleSound⟩

def mapUInt64LabelsToFloat64SeriesRule : Rule [.privSeries, .pub (List Float)] (.privSeries) where
  impl := mapUInt64LabelsToFloat64SeriesImpl
  sound := ⟨mapUInt64LabelsToFloat64SeriesRuleSound⟩

def mapNullableUInt64LabelsToFloat64SeriesRule :
    Rule [.privSeries, .pub (List Float)] (.privSeries) where
  impl := mapNullableUInt64LabelsToFloat64SeriesImpl
  sound := ⟨mapNullableUInt64LabelsToFloat64SeriesRuleSound⟩

/-- Sum every element of an int-kind series with bounded `intRange`
    domain. The output is a `.privInt` whose bound is
    `v.bound * d.maxAbs?`. Requires:

    * `v.maxRecords = some N` (a public record-count upper bound), and
    * `v.domain.intMaxAbs? = some C` (a per-element abs bound), and
    * `N * C ≤ Int64.maxValue.toNatClampNeg` (so every partial Int64 sum
      stays in signed-64-bit range — no fixed-width overflow during
      pandas/numpy reduction).

    On success the runtime computes `SeriesPrim.fastSumInt64` of the
    underlying `List Int64` payload. The Python extraction of
    `fastSumInt64` uses pandas `Int64` reduction and casts the result
    to a Python `int` for the private scalar value.

    Missing metadata produces `.domainUnbounded`; a failed Int64-fit
    guard produces `.valueError`. -/
def sumInt64SeriesRule : Rule [.privSeries] .privInt where
  impl := sumInt64SeriesImpl
  sound := ⟨sumInt64SeriesRuleSound⟩

def valueCountsSeriesRule : Rule [.privSeries] .privAggSeries where
  impl := valueCountsSeriesImpl
  sound := ⟨valueCountsSeriesRuleSound⟩

-- Python method binding is provided by the generated template directives.

end PrivJail
