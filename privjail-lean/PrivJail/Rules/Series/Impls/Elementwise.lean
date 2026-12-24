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

import PrivJail.Rules.Series.Impls

namespace PrivJail

@[reducible] def gtConstFloat64SeriesImpl : RuleImpl [.privSeries, .pub Float] (.privSeries) :=
  mapSeriesWithPubPrimImpl .float64 .bool Float
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.gtConstFloat)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.gtConstFloat a (RawSeries.materializeFloat64 s))

@[reducible] def ltConstFloat64SeriesImpl : RuleImpl [.privSeries, .pub Float] (.privSeries) :=
  mapSeriesWithPubPrimImpl .float64 .bool Float
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.ltConstFloat)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.ltConstFloat a (RawSeries.materializeFloat64 s))

@[reducible] def geConstFloat64SeriesImpl : RuleImpl [.privSeries, .pub Float] (.privSeries) :=
  mapSeriesWithPubPrimImpl .float64 .bool Float
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.geConstFloat)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.geConstFloat a (RawSeries.materializeFloat64 s))

@[reducible] def leConstFloat64SeriesImpl : RuleImpl [.privSeries, .pub Float] (.privSeries) :=
  mapSeriesWithPubPrimImpl .float64 .bool Float
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.leConstFloat)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.leConstFloat a (RawSeries.materializeFloat64 s))

@[reducible] def clipFloat64SeriesImpl : RuleImpl [.privSeries, .pub Float, .pub Float] (.privSeries) :=
  mapSeriesWithPub2PrimImpl .float64 .float64 Float Float
    (guard := ClipFloatGuard)
    (err := .valueError)
    (raw := fun (lo hi : Float) (xs : List UInt64) =>
      SeriesPrim.clipFloat lo hi xs)
    (outDomain := fun lo hi _ _ => .floatRange (FloatDomain.interval lo hi))
    (rawSeries := fun lo hi s => RawSeries.clipFloat lo hi (RawSeries.materializeFloat64 s))

@[reducible] def gtConstInt64SeriesImpl : RuleImpl [.privSeries, .pub Int64] (.privSeries) :=
  mapSeriesWithPubPrimImpl .int64 .bool Int64
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.gtConstInt)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.gtConstInt a (RawSeries.materializeInt64 s))

@[reducible] def ltConstInt64SeriesImpl : RuleImpl [.privSeries, .pub Int64] (.privSeries) :=
  mapSeriesWithPubPrimImpl .int64 .bool Int64
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.ltConstInt)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.ltConstInt a (RawSeries.materializeInt64 s))

@[reducible] def geConstInt64SeriesImpl : RuleImpl [.privSeries, .pub Int64] (.privSeries) :=
  mapSeriesWithPubPrimImpl .int64 .bool Int64
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.geConstInt)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.geConstInt a (RawSeries.materializeInt64 s))

@[reducible] def leConstInt64SeriesImpl : RuleImpl [.privSeries, .pub Int64] (.privSeries) :=
  mapSeriesWithPubPrimImpl .int64 .bool Int64
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.leConstInt)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.leConstInt a (RawSeries.materializeInt64 s))

@[reducible] def eqConstInt64SeriesImpl : RuleImpl [.privSeries, .pub Int64] (.privSeries) :=
  mapSeriesWithPubPrimImpl .int64 .bool Int64
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.eqConstInt)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.eqConstInt a (RawSeries.materializeInt64 s))

@[reducible] def neConstInt64SeriesImpl : RuleImpl [.privSeries, .pub Int64] (.privSeries) :=
  mapSeriesWithPubPrimImpl .int64 .bool Int64
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.neConstInt)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.neConstInt a (RawSeries.materializeInt64 s))

@[reducible] def gtConstUInt64SeriesImpl : RuleImpl [.privSeries, .pub UInt64] (.privSeries) :=
  mapSeriesWithPubPrimImpl .uint64 .bool UInt64
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.gtConstUInt64)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.gtConstUInt64 a (RawSeries.materializeUInt64 s))

@[reducible] def ltConstUInt64SeriesImpl : RuleImpl [.privSeries, .pub UInt64] (.privSeries) :=
  mapSeriesWithPubPrimImpl .uint64 .bool UInt64
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.ltConstUInt64)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.ltConstUInt64 a (RawSeries.materializeUInt64 s))

@[reducible] def geConstUInt64SeriesImpl : RuleImpl [.privSeries, .pub UInt64] (.privSeries) :=
  mapSeriesWithPubPrimImpl .uint64 .bool UInt64
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.geConstUInt64)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.geConstUInt64 a (RawSeries.materializeUInt64 s))

@[reducible] def leConstUInt64SeriesImpl : RuleImpl [.privSeries, .pub UInt64] (.privSeries) :=
  mapSeriesWithPubPrimImpl .uint64 .bool UInt64
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.leConstUInt64)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.leConstUInt64 a (RawSeries.materializeUInt64 s))

@[reducible] def eqConstUInt64SeriesImpl : RuleImpl [.privSeries, .pub UInt64] (.privSeries) :=
  mapSeriesWithPubPrimImpl .uint64 .bool UInt64
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.eqConstUInt64)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.eqConstUInt64 a (RawSeries.materializeUInt64 s))

@[reducible] def neConstUInt64SeriesImpl : RuleImpl [.privSeries, .pub UInt64] (.privSeries) :=
  mapSeriesWithPubPrimImpl .uint64 .bool UInt64
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.neConstUInt64)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.neConstUInt64 a (RawSeries.materializeUInt64 s))

@[reducible] def eqConstBoolSeriesImpl : RuleImpl [.privSeries, .pub Bool] (.privSeries) :=
  mapSeriesWithPubPrimImpl .bool .bool Bool
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.eqConstBool)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.eqConstBool a (RawSeries.materializeBool s))

@[reducible] def neConstBoolSeriesImpl : RuleImpl [.privSeries, .pub Bool] (.privSeries) :=
  mapSeriesWithPubPrimImpl .bool .bool Bool
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.neConstBool)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.neConstBool a (RawSeries.materializeBool s))

@[reducible] def eqConstStringSeriesImpl : RuleImpl [.privSeries, .pub String] (.privSeries) :=
  mapSeriesWithPubPrimImpl .string .bool String
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.eqConstString)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := RawSeries.eqConstString)

@[reducible] def neConstStringSeriesImpl : RuleImpl [.privSeries, .pub String] (.privSeries) :=
  mapSeriesWithPubPrimImpl .string .bool String
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.neConstString)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := RawSeries.neConstString)

@[reducible] def andConstBoolSeriesImpl : RuleImpl [.privSeries, .pub Bool] (.privSeries) :=
  mapSeriesWithPubPrimImpl .bool .bool Bool
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.andConstBool)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.andConstBool a (RawSeries.materializeBool s))

@[reducible] def orConstBoolSeriesImpl : RuleImpl [.privSeries, .pub Bool] (.privSeries) :=
  mapSeriesWithPubPrimImpl .bool .bool Bool
    (guard := fun _ => True)
    (err := .valueError)
    (raw := SeriesPrim.orConstBool)
    (outDomain := fun _ _ _ => boolCatSpec)
    (rawSeries := fun a s => RawSeries.orConstBool a (RawSeries.materializeBool s))

@[reducible] def notBoolSeriesImpl : RuleImpl [.privSeries] (.privSeries) :=
  mapSeriesPrimImpl .bool .bool
    (raw := SeriesPrim.notBool)
    (outDomain := fun _ => boolCatSpec)
    (rawSeries := fun s => RawSeries.notBool (RawSeries.materializeBool s))

@[reducible] def addConstInt64SeriesImpl : RuleImpl [.privSeries, .pub Int64] (.privSeries) :=
  mapInt64SeriesWithPubInt64DomainPrimImpl
    (raw := SeriesPrim.addConstInt)
    (outSpec := addConstInt64OutSpec)
    (rawSeries := fun a s => RawSeries.addConstInt a (RawSeries.materializeInt64 s))

@[reducible] def subConstInt64SeriesImpl : RuleImpl [.privSeries, .pub Int64] (.privSeries) :=
  mapInt64SeriesWithPubInt64DomainPrimImpl
    (raw := SeriesPrim.subConstInt)
    (outSpec := subConstInt64OutSpec)
    (rawSeries := fun a s => RawSeries.subConstInt a (RawSeries.materializeInt64 s))

@[reducible] def mulConstInt64SeriesImpl : RuleImpl [.privSeries, .pub Int64] (.privSeries) :=
  mapInt64SeriesWithPubInt64DomainPrimImpl
    (raw := SeriesPrim.mulConstInt)
    (outSpec := mulConstInt64OutSpec)
    (rawSeries := fun a s => RawSeries.mulConstInt a (RawSeries.materializeInt64 s))

@[reducible] def absInt64SeriesImpl : RuleImpl [.privSeries] (.privSeries) :=
  mapSeriesPrimImpl .int64 .int64
    (raw := SeriesPrim.absInt)
    (outDomain := fun _ => .any)
    (rawSeries := fun s => RawSeries.absInt (RawSeries.materializeInt64 s))

@[reducible] def negInt64SeriesImpl : RuleImpl [.privSeries] (.privSeries) :=
  mapSeriesPrimImpl .int64 .int64
    (raw := SeriesPrim.negInt)
    (outDomain := fun s => s.negateInt)
    (rawSeries := fun s => RawSeries.negInt (RawSeries.materializeInt64 s))

@[reducible] def castUInt64ToInt64SeriesImpl : RuleImpl [.privSeries] (.privSeries) :=
  mapSeriesPrimImpl .uint64 .int64
    (raw := SeriesPrim.natToInt)
    (outDomain := fun _ => .any)
    (rawSeries := RawSeries.astypeInt64FromUInt64)

@[reducible] def castBoolToInt64SeriesImpl : RuleImpl [.privSeries] (.privSeries) :=
  mapSeriesPrimImpl .bool .int64
    (raw := SeriesPrim.boolToInt)
    (outDomain := fun _ => .any)
    (rawSeries := RawSeries.astypeInt64FromBool)

@[reducible] def addInt64SeriesImpl : RuleImpl [.privSeries, .privSeries] (.privSeries) :=
  zipWithSeriesPrimImpl .int64 .int64 .int64
    (raw := SeriesPrim.addIntSeries)
    (outDomain := fun _ _ => .any)
    (rawSeries := RawSeries.addIntSeries)

@[reducible] def subInt64SeriesImpl : RuleImpl [.privSeries, .privSeries] (.privSeries) :=
  zipWithSeriesPrimImpl .int64 .int64 .int64
    (raw := SeriesPrim.subIntSeries)
    (outDomain := fun _ _ => .any)
    (rawSeries := RawSeries.subIntSeries)

@[reducible] def mulInt64SeriesImpl : RuleImpl [.privSeries, .privSeries] (.privSeries) :=
  zipWithSeriesPrimImpl .int64 .int64 .int64
    (raw := SeriesPrim.mulIntSeries)
    (outDomain := fun _ _ => .any)
    (rawSeries := RawSeries.mulIntSeries)

@[reducible] def ltInt64SeriesImpl : RuleImpl [.privSeries, .privSeries] (.privSeries) :=
  zipWithSeriesPrimImpl .int64 .int64 .bool
    (raw := SeriesPrim.ltIntSeries)
    (outDomain := fun _ _ => boolCatSpec)
    (rawSeries := RawSeries.ltIntSeries)

@[reducible] def leInt64SeriesImpl : RuleImpl [.privSeries, .privSeries] (.privSeries) :=
  zipWithSeriesPrimImpl .int64 .int64 .bool
    (raw := SeriesPrim.leIntSeries)
    (outDomain := fun _ _ => boolCatSpec)
    (rawSeries := RawSeries.leIntSeries)

@[reducible] def gtInt64SeriesImpl : RuleImpl [.privSeries, .privSeries] (.privSeries) :=
  zipWithSeriesPrimImpl .int64 .int64 .bool
    (raw := SeriesPrim.gtIntSeries)
    (outDomain := fun _ _ => boolCatSpec)
    (rawSeries := RawSeries.gtIntSeries)

@[reducible] def geInt64SeriesImpl : RuleImpl [.privSeries, .privSeries] (.privSeries) :=
  zipWithSeriesPrimImpl .int64 .int64 .bool
    (raw := SeriesPrim.geIntSeries)
    (outDomain := fun _ _ => boolCatSpec)
    (rawSeries := RawSeries.geIntSeries)

@[reducible] def eqInt64SeriesImpl : RuleImpl [.privSeries, .privSeries] (.privSeries) :=
  zipWithSeriesPrimImpl .int64 .int64 .bool
    (raw := SeriesPrim.eqIntSeries)
    (outDomain := fun _ _ => boolCatSpec)
    (rawSeries := RawSeries.eqIntSeries)

@[reducible] def neInt64SeriesImpl : RuleImpl [.privSeries, .privSeries] (.privSeries) :=
  zipWithSeriesPrimImpl .int64 .int64 .bool
    (raw := SeriesPrim.neIntSeries)
    (outDomain := fun _ _ => boolCatSpec)
    (rawSeries := RawSeries.neIntSeries)

@[reducible] def andBoolSeriesImpl : RuleImpl [.privSeries, .privSeries] (.privSeries) :=
  zipWithSeriesPrimImpl .bool .bool .bool
    (raw := SeriesPrim.andBoolSeries)
    (outDomain := fun _ _ => boolCatSpec)
    (rawSeries := RawSeries.andBoolSeries)

@[reducible] def orBoolSeriesImpl : RuleImpl [.privSeries, .privSeries] (.privSeries) :=
  zipWithSeriesPrimImpl .bool .bool .bool
    (raw := SeriesPrim.orBoolSeries)
    (outDomain := fun _ _ => boolCatSpec)
    (rawSeries := RawSeries.orBoolSeries)

@[reducible] def clipInt64SeriesImpl : RuleImpl [.privSeries, .pub Int64, .pub Int64] (.privSeries) :=
  mapSeriesWithPub2PrimImpl .int64 .int64 Int64 Int64
    (guard := ClipInt64Guard)
    (err := .valueError)
    (raw := fun (lo hi : Int64) (xs : List Int64) =>
      SeriesPrim.clipInt64 lo hi xs)
    (outDomain := fun lo hi h _ =>
      .intRange (.interval lo.toInt hi.toInt (Int64.le_iff_toInt_le.mp h)))
    (rawSeries := fun lo hi s => RawSeries.clipInt lo hi (RawSeries.materializeInt64 s))

@[reducible] def betweenInt64SeriesImpl : RuleImpl [.privSeries, .pub Int64, .pub Int64] (.privSeries) :=
  mapSeriesWithPub2PrimImpl .int64 .bool Int64 Int64
    (guard := fun (lo hi : Int64) => lo ≤ hi)
    (err := .valueError)
    (raw := fun (lo hi : Int64) (xs : List Int64) =>
      xs.map (fun n => decide (lo ≤ n) && decide (n ≤ hi)))
    (outDomain := fun _ _ _ _ => boolCatSpec)
    (rawSeries := fun lo hi s => RawSeries.betweenInt lo hi (RawSeries.materializeInt64 s))

@[reducible] def mapUInt64LabelsToFloat64SeriesImpl : RuleImpl [.privSeries, .pub (List Float)] (.privSeries) :=
  mapSeriesWithPubPrimImpl .uint64 .float64 (List Float)
    (guard := FloatLabelsGuard)
    (err := .valueError)
    (raw := fun labels xs => xs.map (SeriesPrim.labelFloatBits labels))
    (outDomain := fun labels hlabels _ =>
      .categorical { categories := labels.map floatBits, nodup := hlabels.nodup })
    (rawSeries := fun labels s =>
      RawSeries.mapUInt64ToFloatLabels labels (RawSeries.materializeUInt64 s))

end PrivJail
