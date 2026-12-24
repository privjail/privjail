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

import PrivJail.Extractor.PrimitiveTests.Core

open Lean

namespace PrivJail.Extractor.PrimitiveTests.Profiles.Pandas

open PrivJail.Extractor.PrimitiveTests.Core

/-! Pandas DataFrame/Series boundary cases and ordered coverage slices. -/

def columnProjectionCase : Json :=
  let source : RawDataFrame := {
    rows := [[intCell 1], [intCell 2]]
    columns := ["a"]
    index := [.string "r1", .string "r0"]
  }
  let result := source.colInt64Series 0
  obj [
    ("id", "dataframe_column_projection"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawDataFrame.colInt64Series"),
    ("args", toJson [
      literal (toJson (0 : Nat)),
      obj [
        ("kind", "dataframe"),
        ("values", toJson (intRows source.rows)),
        ("columns", toJson source.columns),
        ("dtypes", toJson (["int64"] : List String)),
        ("index", indexJson source.index),
        ("index_dtype", "object"),
        ("index_name", "row")
      ]
    ]),
    ("expected", ok (obj [
      ("kind", "series"),
      ("values", toJson (result.values.toInt64List.map Int64.toInt)),
      ("dtype", "int64"),
      ("shape", toJson [result.values.length]),
      ("index", indexJson result.index),
      ("index_dtype", "object"),
      ("index_name", "row"),
      ("name", toJson result.name),
      ("nullable", false)
    ]))
  ]

def duplicateColumnProjectionCase : Json :=
  let source : RawDataFrame := {
    rows := [[intCell 1, intCell 10], [intCell 2, intCell 20]]
    columns := ["dup", "dup"]
    index := [.string "r1", .string "r0"]
  }
  let result := source.colInt64Series 1
  obj [
    ("id", "dataframe_duplicate_column_positional_projection"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawDataFrame.colInt64Series"),
    ("args", toJson [
      literal (toJson (1 : Nat)),
      obj [
        ("kind", "dataframe"),
        ("values", rowsJson source.rows),
        ("columns", toJson source.columns),
        ("dtypes", toJson (["int64", "int64"] : List String)),
        ("index", indexJson source.index),
        ("index_dtype", "object"),
        ("index_name", "row")
      ]
    ]),
    ("expected", ok (obj [
      ("kind", "series"),
      ("values", toJson (result.values.toInt64List.map Int64.toInt)),
      ("dtype", "int64"),
      ("shape", toJson [result.values.length]),
      ("index", indexJson result.index),
      ("index_dtype", "object"),
      ("index_name", "row"),
      ("name", toJson result.name),
      ("nullable", false)
    ]))
  ]

def renameCase : Json :=
  let source := RawSeries.ofValuesWithIndex
    (.nullableString [some "b", none, some "a"])
    [.string "r2", .string "r0", .string "r1"]
    (some "old")
  let result := RawSeries.rename "renamed" source
  let values := result.values.toNullableStringList
  obj [
    ("id", "rename_nullable_category"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawSeries.rename"),
    ("args", toJson [
      literal "renamed",
      obj [
        ("kind", "series"),
        ("values", toJson source.values.toNullableStringList),
        ("dtype", "category"),
        ("categories", toJson (["a", "b"] : List String)),
        ("category_ordered", false),
        ("index", indexJson source.index),
        ("index_dtype", "object"),
        ("index_name", "row"),
        ("name", toJson source.name)
      ]
    ]),
    ("expected", ok (obj [
      ("kind", "series"),
      ("values", toJson values),
      ("dtype", "category"),
      ("shape", toJson [values.length]),
      ("index", indexJson result.index),
      ("index_dtype", "object"),
      ("index_name", "row"),
      ("name", toJson result.name),
      ("nullable", true),
      ("categories", toJson (["a", "b"] : List String)),
      ("category_ordered", false)
    ]))
  ]

def seriesSetAxisFromCase : Json :=
  let payload := RawSeries.ofValuesWithIndex
    (.nullableString [some "high", some "low", some "high"])
    [.string "old-0", .string "old-1", .string "old-2"]
    (some "payload")
  let source := RawSeries.ofValuesWithIndex (.int64 [9, 8, 7])
    [.string "b", .string "a", .string "b"] (some "source")
  let result := payload.setAxisFrom source
  obj [
    ("id", "series_set_axis_from_categorical_duplicate_index"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawSeries.setAxisFrom"),
    ("args", toJson [
      obj [
        ("kind", "series"),
        ("values", toJson payload.values.toNullableStringList),
        ("dtype", "category"),
        ("categories", toJson (["low", "high", "unused"] : List String)),
        ("category_ordered", true),
        ("index", indexJson payload.index),
        ("index_dtype", "object"),
        ("index_name", "old-axis"),
        ("name", toJson payload.name)
      ],
      obj [
        ("kind", "series"),
        ("values", toJson (source.values.toInt64List.map Int64.toInt)),
        ("dtype", "int64"),
        ("index", indexJson source.index),
        ("index_dtype", "category"),
        ("index_categories", toJson (["b", "a", "unused"] : List String)),
        ("index_category_ordered", true),
        ("index_name", "source-axis"),
        ("name", toJson source.name)
      ]
    ]),
    ("expected", ok (obj [
      ("kind", "series"),
      ("values", toJson result.values.toNullableStringList),
      ("dtype", "category"),
      ("shape", toJson [result.values.length]),
      ("name", toJson result.name),
      ("nullable", false),
      ("index", indexJson result.index),
      ("index_dtype", "category"),
      ("index_type", "CategoricalIndex"),
      ("index_name", "source-axis"),
      ("index_categories", toJson (["b", "a", "unused"] : List String)),
      ("index_category_ordered", true),
      ("categories", toJson (["low", "high", "unused"] : List String)),
      ("category_ordered", true)
    ]))
  ]

def seriesResetIndexCase : Json :=
  let source := RawSeries.ofValuesWithIndex
    (.nullableString [some "high", some "low", some "high"])
    [.string "b", .string "a", .string "b"] (some "payload")
  let result := source.resetIndex
  obj [
    ("id", "series_reset_index_preserves_categorical_payload"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawSeries.resetIndex"),
    ("args", toJson [obj [
      ("kind", "series"),
      ("values", toJson source.values.toNullableStringList),
      ("dtype", "category"),
      ("categories", toJson (["low", "high", "unused"] : List String)),
      ("category_ordered", true),
      ("index", indexJson source.index),
      ("index_dtype", "category"),
      ("index_categories", toJson (["b", "a", "unused"] : List String)),
      ("index_category_ordered", true),
      ("index_name", "source-axis"),
      ("name", toJson source.name)
    ]]),
    ("expected", ok (obj [
      ("kind", "series"),
      ("values", toJson result.values.toNullableStringList),
      ("dtype", "category"),
      ("shape", toJson [result.values.length]),
      ("name", toJson result.name),
      ("nullable", false),
      ("index", indexJson result.index),
      ("index_dtype", "int64"),
      ("index_type", "RangeIndex"),
      ("index_name", Json.null),
      ("categories", toJson (["low", "high", "unused"] : List String)),
      ("category_ordered", true)
    ]))
  ]

def resetIndexCase : Json :=
  let source : RawDataFrame := {
    rows := [
      [intCell 1, intCell 2],
      [intCell 3, intCell 4]
    ]
    columns := ["a", "b"]
    index := [.string "x", .string "y"]
  }
  let result := source.resetIndex
  obj [
    ("id", "reset_dataframe_index"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawDataFrame.resetIndex"),
    ("args", toJson [obj [
      ("kind", "dataframe"),
      ("values", toJson (intRows source.rows)),
      ("columns", toJson source.columns),
      ("dtypes", toJson (["int64", "int64"] : List String)),
      ("columns_name", "fields"),
      ("index", indexJson source.index),
      ("index_dtype", "object"),
      ("index_name", "row")
    ]]),
    ("expected", ok (obj [
      ("kind", "dataframe"),
      ("values", toJson (intRows result.rows)),
      ("dtypes", toJson (["int64", "int64"] : List String)),
      ("shape", toJson [result.rows.length, result.columns.length]),
      ("columns", toJson result.columns),
      ("columns_dtype", "object"),
      ("columns_name", "fields"),
      ("index", indexJson result.index),
      ("index_dtype", "int64"),
      ("index_name", Json.null),
      ("nullable", toJson ([false, false] : List Bool)),
      ("categories", obj [])
    ]))
  ]

def implicitIndexHeadCase : Json :=
  let source : RawDataFrame := {
    rows := [[intCell 10], [intCell 20], [intCell 30]]
    columns := ["value"]
    index := []
  }
  let result := source.headRows 2
  obj [
    ("id", "implicit_index_head_keeps_sentinel"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawDataFrame.headRows"),
    ("args", toJson [
      literal (toJson (2 : Nat)),
      obj [
        ("kind", "dataframe"),
        ("values", rowsJson source.rows),
        ("columns", toJson source.columns),
        ("dtypes", toJson (["int64"] : List String)),
        ("index", indexJson source.index),
        ("index_dtype", "int64"),
        ("index_name", Json.null)
      ]
    ]),
    ("expected", ok (obj [
      ("kind", "dataframe"),
      ("values", rowsJson result.rows),
      ("dtypes", toJson (["int64"] : List String)),
      ("shape", toJson [result.rows.length, result.columns.length]),
      ("columns", toJson result.columns),
      ("columns_dtype", "object"),
      ("columns_name", Json.null),
      ("index", indexJson result.index),
      ("index_dtype", "int64"),
      ("index_name", Json.null),
      ("nullable", toJson ([false] : List Bool)),
      ("categories", obj [])
    ]))
  ]

def implicitIndexMismatchedMaskCase : Json :=
  let source : RawDataFrame := {
    rows := [[intCell 10], [intCell 20], [intCell 30], [intCell 40]]
    columns := ["value"]
    index := []
  }
  let mask := RawSeries.ofValuesWithIndex (.bool [false, true, true])
    [.string "other", .string "labels", .string "only"] (some "keep")
  let result := source.maskRowsBySeries mask
  obj [
    ("id", "implicit_index_nonprefix_mask_materializes_labels"),
    ("admitted", toJson true),
    ("inputs", toJson [
      obj [
        ("kind", "dataframe"),
        ("values", rowsJson source.rows),
        ("columns", toJson source.columns),
        ("dtypes", toJson (["int64"] : List String)),
        ("index", indexJson source.index),
        ("index_dtype", "int64"),
        ("index_name", Json.null)
      ],
      obj [
        ("kind", "series"),
        ("values", toJson mask.values.toBoolList),
        ("dtype", "bool"),
        ("index", indexJson mask.index),
        ("index_dtype", "object"),
        ("index_name", "mask-row"),
        ("name", toJson mask.name)
      ]
    ]),
    ("steps", toJson [
      obj [
        ("declaration", "PrivJail.RawDataFrame.headRows"),
        ("args", toJson [literal (toJson (3 : Nat)), obj [("input", toJson (0 : Nat))]]),
        ("bind", "frame")
      ],
      obj [
        ("declaration", "PrivJail.RawSeries.takeRows"),
        ("args", toJson [literal (toJson (3 : Nat)), obj [("input", toJson (1 : Nat))]]),
        ("bind", "mask")
      ],
      obj [
        ("declaration", "PrivJail.RawDataFrame.maskRowsBySeriesCore"),
        ("args", toJson [obj [("binding", "frame")], obj [("binding", "mask")]])
      ]
    ]),
    ("expected", ok (obj [
      ("kind", "dataframe"),
      ("values", rowsJson result.rows),
      ("dtypes", toJson (["int64"] : List String)),
      ("shape", toJson [result.rows.length, result.columns.length]),
      ("columns", toJson result.columns),
      ("columns_dtype", "object"),
      ("columns_name", Json.null),
      ("index", indexJson result.index),
      ("index_dtype", "int64"),
      ("index_name", Json.null),
      ("nullable", toJson ([false] : List Bool)),
      ("categories", obj [])
    ]))
  ]

def intSeriesArg (values : List Int64) (index : RawIndex)
    (name : Option String) : Json :=
  obj [
    ("kind", "series"),
    ("values", toJson (values.map Int64.toInt)),
    ("dtype", "int64"),
    ("index", indexJson index),
    ("index_dtype", "object"),
    ("index_name", "row"),
    ("name", toJson name)
  ]

def floatSeriesArg (bits : List Nat) (index : RawIndex)
    (name : Option String) : Json :=
  obj [
    ("kind", "series"),
    ("value_bits", toJson bits),
    ("dtype", "float64"),
    ("index", indexJson index),
    ("index_dtype", "object"),
    ("index_name", "row"),
    ("name", toJson name)
  ]

def intSeriesResult (series : RawSeries) (indexName : Json := "row") : Json :=
  let values := series.values.toInt64List.map Int64.toInt
  obj [
    ("kind", "series"),
    ("values", toJson values),
    ("dtype", "int64"),
    ("shape", toJson [values.length]),
    ("index", indexJson series.index),
    ("index_dtype", "object"),
    ("index_name", indexName),
    ("name", toJson series.name),
    ("nullable", false)
  ]

def intMultiIndexSeriesResult (series : RawSeries)
    (indexNames : List String) : Json :=
  let values := series.values.toInt64List.map Int64.toInt
  obj [
    ("kind", "series"),
    ("values", toJson values),
    ("dtype", "int64"),
    ("shape", toJson [values.length]),
    ("index", indexJson series.index),
    ("index_dtype", "object"),
    ("index_names", toJson indexNames),
    ("name", toJson series.name),
    ("nullable", false)
  ]

def boolSeriesResult (series : RawSeries) (indexName : Json := "row") : Json :=
  let values := series.values.toBoolList
  obj [
    ("kind", "series"),
    ("values", toJson values),
    ("dtype", "bool"),
    ("shape", toJson [values.length]),
    ("index", indexJson series.index),
    ("index_dtype", "object"),
    ("index_name", indexName),
    ("name", toJson series.name),
    ("nullable", false)
  ]

def floatSeriesResult (series : RawSeries) (indexName : Json := "row") : Json :=
  let bits := series.values.toFloat64List
  obj [
    ("kind", "series"),
    ("values", toJson (bits.map fun value =>
      let decoded := Float.ofBits value
      if decoded.isNaN = true then Json.null else toJson decoded)),
    ("value_bits", toJson (bits.map UInt64.toNat)),
    ("dtype", "float64"),
    ("shape", toJson [bits.length]),
    ("index", indexJson series.index),
    ("index_dtype", "object"),
    ("index_name", indexName),
    ("name", toJson series.name),
    ("nullable", true)
  ]

def dataFrameArg (frame : RawDataFrame) (dtypes : List String)
    (indexDtype : String := "object") (indexName : Json := Json.null)
    (columnsName : Json := Json.null) : Json :=
  obj [
    ("kind", "dataframe"),
    ("values", rowsJson frame.rows),
    ("columns", toJson frame.columns),
    ("dtypes", toJson dtypes),
    ("columns_name", columnsName),
    ("index", indexJson frame.index),
    ("index_dtype", toJson indexDtype),
    ("index_name", indexName)
  ]

def dataFrameResult (frame : RawDataFrame) (dtypes : List String)
    (nullable : List Bool) (indexDtype : String := "object")
    (indexName : Json := Json.null) (columnsName : Json := Json.null) : Json :=
  obj [
    ("kind", "dataframe"),
    ("values", rowsJson frame.rows),
    ("dtypes", toJson dtypes),
    ("shape", toJson [frame.rows.length, frame.columns.length]),
    ("columns", toJson frame.columns),
    ("columns_dtype", "object"),
    ("columns_name", columnsName),
    ("index", indexJson frame.index),
    ("index_dtype", toJson indexDtype),
    ("index_name", indexName),
    ("nullable", toJson nullable),
    ("categories", obj [])
  ]

def nullableStringSeriesArg (series : RawSeries) : Json :=
  obj [
    ("kind", "series"),
    ("values", toJson series.values.toNullableStringList),
    ("dtype", "string"),
    ("index", indexJson series.index),
    ("index_dtype", "object"),
    ("index_name", "row"),
    ("name", toJson series.name)
  ]

def categoryStringSeriesArg (series : RawSeries) (categories : List String) : Json :=
  obj [
    ("kind", "series"),
    ("values", toJson series.values.toNullableStringList),
    ("dtype", "category"),
    ("categories", toJson categories),
    ("category_ordered", false),
    ("index", indexJson series.index),
    ("index_dtype", "object"),
    ("index_name", "row"),
    ("name", toJson series.name)
  ]

def nullableUIntSeriesResult (series : RawSeries) : Json :=
  let values := series.values.toNullableUInt64List.map
    (Option.map UInt64.toNat)
  obj [
    ("kind", "series"),
    ("values", toJson values),
    ("dtype", "UInt64"),
    ("shape", toJson [values.length]),
    ("index", indexJson series.index),
    ("index_dtype", "object"),
    ("index_name", "row"),
    ("name", toJson series.name),
    ("nullable", toJson (values.any Option.isNone))
  ]

def categoricalFloatSeriesResult
    (series : RawSeries) (labels : List Float) : Json :=
  let values := series.values.toNullableFloat64List.map
    (Option.map (fun bits => Float.ofBits bits))
  obj [
    ("kind", "series"),
    ("values", toJson values),
    ("dtype", "category"),
    ("shape", toJson [values.length]),
    ("index", indexJson series.index),
    ("index_dtype", "object"),
    ("index_name", "row"),
    ("name", toJson series.name),
    ("nullable", toJson (values.any Option.isNone)),
    ("categories", toJson labels),
    -- pandas `cut` creates an ordered categorical unless told otherwise.
    ("category_ordered", true)
  ]

def appendColumnByNameCoreCase : Json :=
  let frame : RawDataFrame := {
    rows := [[intCell 1], [intCell 2]]
    columns := ["a"]
    index := [.string "r1", .string "r0"]
  }
  let series := RawSeries.ofValuesWithIndex (.int64 [9, 8])
    [.string "other", .string "labels"] (some "replacement")
  let result := frame.appendColumnByNameCore "b" series
  obj [
    ("id", "append_column_by_name_core_execution"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawDataFrame.appendColumnByNameCore"),
    ("args", toJson [
      literal "b",
      dataFrameArg frame ["int64"] "object" "row" "fields",
      intSeriesArg series.values.toInt64List series.index series.name
    ]),
    ("expected", ok (dataFrameResult result ["int64", "int64"]
      [false, false] "object" "row" "fields"))
  ]

def groupbySumObservedCase : Json :=
  let frame : RawDataFrame := {
    rows := [
      [intCell 2, intCell 1, intCell 10],
      [intCell 1, intCell 3, intCell 30],
      [intCell 2, intCell 4, intCell 40]
    ]
    columns := ["key", "x", "y"]
    index := [.string "r0", .string "r1", .string "r2"]
  }
  let result := frame.groupbySumObserved 0
  obj [
    ("id", "groupby_sum_observed_execution"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawDataFrame.groupbySumObserved"),
    ("args", toJson [
      literal (toJson (0 : Nat)),
      dataFrameArg frame ["int64", "int64", "int64"] "object" "row"
    ]),
    ("expected", ok (dataFrameResult result ["int64", "int64"]
      [false, false] "int64" "key"))
  ]

def sumDuplicateColumnsCase : Json :=
  let source : RawDataFrame := {
    rows := [[intCell 1, intCell 10], [intCell 2, intCell 20]]
    columns := ["dup", "dup"]
    index := [.string "r1", .string "r0"]
  }
  let result := source.sumInt64Series
  obj [
    ("id", "sum_int64_duplicate_column_index"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawDataFrame.sumInt64Series"),
    ("args", toJson [dataFrameArg source ["int64", "int64"] "object" "row"]),
    ("expected", ok (intSeriesResult result Json.null))
  ]

def seriesClipFloatSignedZeroPayloadCase : Json :=
  let bits : List Nat := [
    0x7ff8000000000042,
    0x8000000000000000,
    0x0000000000000000,
    0xbff0000000000000,
    0x3ff0000000000000
  ]
  let source := RawSeries.ofValuesWithIndex
    (.float64 (bits.map UInt64.ofNat))
    [.string "right", .string "left", .string "left", .string "zero", .string "top"]
    (some "measure")
  let result := source.clipFloat (-0.0) 0.0
  obj [
    ("id", "series_float_clip_signed_zero_nan_payload"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawSeries.clipFloat"),
    ("args", toJson [
      float64BitsScalar 0x8000000000000000,
      float64BitsScalar 0x0000000000000000,
      floatSeriesArg bits source.index source.name
    ]),
    ("expected", ok (floatSeriesResult result))
  ]

def seriesClipFloatSignedZeroPayloadReverseCase : Json :=
  let bits : List Nat := [
    0x7ff8000000000042,
    0x8000000000000000,
    0x0000000000000000,
    0xbff0000000000000,
    0x3ff0000000000000
  ]
  let source := RawSeries.ofValuesWithIndex
    (.float64 (bits.map UInt64.ofNat))
    [.string "right", .string "left", .string "left", .string "zero", .string "top"]
    (some "measure")
  let result := source.clipFloat 0.0 (-0.0)
  obj [
    ("id", "series_float_clip_signed_zero_nan_payload_reverse_bounds"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawSeries.clipFloat"),
    ("args", toJson [
      float64BitsScalar 0x0000000000000000,
      float64BitsScalar 0x8000000000000000,
      floatSeriesArg bits source.index source.name
    ]),
    ("expected", ok (floatSeriesResult result))
  ]

def crosstabEitherSideMissingCase : Json :=
  let rows := RawSeries.ofValuesWithIndex
    (.nullableString [some "r2", none, some "r1", some "r2", some "r1"])
    [.string "dup", .string "dup", .string "other", .string "dup", .string "other"]
    (some "rows")
  let columns := RawSeries.ofValuesWithIndex
    (.nullableString [some "c2", some "c1", some "c1", none, some "c2"])
    [.string "other", .string "dup", .string "dup", .string "other", .string "dup"]
    (some "columns")
  let result := RawSeries.crosstabObservedStringColumnsCore
    rows.toRawValues columns.toRawValues (by native_decide)
  obj [
    ("id", "crosstab_either_side_missing_dropped"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawSeries.crosstabObservedStringColumnsCore"),
    ("inputs", toJson [
      categoryStringSeriesArg rows ["r1", "r2", "unused"],
      categoryStringSeriesArg columns ["c1", "c2", "unused"]
    ]),
    ("steps", toJson [
      step "PrivJail.RawSeries.toPositionalValues" [inputRef 0] (some "index_values"),
      step "PrivJail.RawSeries.toPositionalValues" [inputRef 1] (some "column_values"),
      step "PrivJail.RawSeries.crosstabObservedStringColumnsCore"
        [bindingRef "index_values", bindingRef "column_values"]
    ]),
    ("expected", ok (dataFrameResult result ["int64", "int64"] [false, false]
      "object" "row_0" "col_0"))
  ]

def groupbyGetGroupCase : Json :=
  let source : RawDataFrame := {
    rows := [
      [.string "b", intCell 1],
      [.string "a", intCell 2],
      [.string "b", intCell 3]
    ]
    columns := ["key", "value"]
    index := [.string "r2", .string "r0", .string "r1"]
  }
  let result := source.groupbyGetGroup 0 (.string "b")
  obj [
    ("id", "groupby_get_group_positional_selection"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawDataFrame.groupbyGetGroup"),
    ("args", toJson [
      literal (toJson (0 : Nat)),
      literal "b",
      dataFrameArg source ["string", "int64"] "object" "row"
    ]),
    ("expected", ok (dataFrameResult result ["string", "int64"] [false, false]
      "object" "row"))
  ]

def groupbyHeadMissingKeyCase : Json :=
  let source : RawDataFrame := {
    rows := [
      [.string "a", intCell 1],
      [.missing, intCell 2],
      [.string "a", intCell 3],
      [.missing, intCell 4]
    ]
    columns := ["key", "value"]
    index := [.string "r0", .string "r1", .string "r2", .string "r3"]
  }
  let result := source.groupbyHeadK 0 1
  obj [
    ("id", "groupby_head_missing_key_is_group"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawDataFrame.groupbyHeadK"),
    ("args", toJson [
      literal (toJson (0 : Nat)),
      literal (toJson (1 : Nat)),
      dataFrameArg source ["string", "int64"] "object" "row"
    ]),
    ("expected", ok (dataFrameResult result ["string", "int64"] [true, false]
      "object" "row"))
  ]

def duplicateLabelSortRejectedCase : Json :=
  let source : RawDataFrame := {
    rows := [[intCell 2, intCell 20], [intCell 1, intCell 10]]
    columns := ["dup", "dup"]
    index := [.string "r0", .string "r1"]
  }
  let admitted := (uniqueColNameToIndex source.columns "dup").isSome
  obj [
    ("id", "sort_duplicate_label_rejected"),
    ("mode", "backend_error"),
    ("admitted", toJson admitted),
    ("declaration", "PrivJail.RawDataFrame.sortValuesByInt64Targets"),
    ("args", toJson [
      literal (toJson ([1, 2] : List Int)),
      literal "dup",
      dataFrameArg source ["int64", "int64"] "object" "row"
    ]),
    ("expected", expectedError "ValueError")
  ]

def cutAboveBinary64ExactRejectedCase : Json :=
  let lo := Int64.ofInt ((2 ^ 53 : Int) + 1)
  let width : Int64 := 1
  let nbins : Int := 2
  let source := RawSeries.ofValuesWithIndex (.int64 [lo]) [.string "r0"] (some "x")
  let admitted := cutInt64BinsFloat64Safe lo width nbins
  obj [
    ("id", "cut_above_binary64_exact_rejected"),
    ("mode", "contract_rejection"),
    ("admitted", toJson admitted),
    ("declaration", "PrivJail.RawSeries.cutIntNullableBins"),
    ("args", toJson [
      literal (toJson [lo.toInt, (lo + width).toInt, (lo + width * 2).toInt]),
      intSeriesArg source.values.toInt64List source.index source.name
    ])
  ]

def cutIntNullableCase : Json :=
  let lo : Int64 := 0
  let width : Int64 := 2
  let nbins : Int := 2
  let source := RawSeries.ofValuesWithIndex (.int64 [-1, 0, 1, 2, 3, 4])
    [.string "r0", .string "r1", .string "r2", .string "r3", .string "r4",
      .string "r5"]
    (some "x")
  let result := source.cutIntNullable lo width nbins
  obj [
    ("id", "cut_int_nullable_execution"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawSeries.cutIntNullableBins"),
    ("args", toJson [
      literal (toJson [lo.toInt, (lo + width).toInt, (lo + width * 2).toInt]),
      intSeriesArg source.values.toInt64List source.index source.name
    ]),
    ("expected", ok (nullableUIntSeriesResult result))
  ]

def cutIntNullableFloatLabelsCase : Json :=
  let lo : Int64 := 0
  let width : Int64 := 2
  let nbins : Int := 2
  let labels : List Float := [0.5, 1.5]
  let source := RawSeries.ofValuesWithIndex (.int64 [-1, 0, 1, 2, 3, 4])
    [.string "r0", .string "r1", .string "r2", .string "r3", .string "r4",
      .string "r5"]
    (some "x")
  let result := source.cutIntNullableFloatLabels lo width nbins labels
  obj [
    ("id", "cut_int_nullable_float_labels_execution"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawSeries.cutIntNullableFloatLabelsBins"),
    ("args", toJson [
      literal (toJson [lo.toInt, (lo + width).toInt, (lo + width * 2).toInt]),
      literal (toJson labels),
      intSeriesArg source.values.toInt64List source.index source.name
    ]),
    ("expected", ok (categoricalFloatSeriesResult result labels))
  ]

def positionalMismatchedSeriesCase : Json :=
  let left := RawSeries.ofValuesWithIndex (.int64 [10, 20, 30])
    [.string "x", .string "x", .string "y"] (some "left")
  let right := RawSeries.ofValuesWithIndex (.int64 [1, 2])
    [.string "y", .string "x"] (some "right")
  let n := min left.values.length right.values.length
  let result := left.addIntSeries right
  obj [
    ("id", "series_mismatch_positional_duplicate_labels"),
    ("admitted", toJson true),
    ("inputs", toJson [
      intSeriesArg left.values.toInt64List left.index left.name,
      intSeriesArg right.values.toInt64List right.index right.name
    ]),
    ("steps", toJson [
      step "PrivJail.RawSeries.takeRows" [literal (toJson n), inputRef 0] (some "left"),
      step "PrivJail.RawSeries.takeRows" [literal (toJson n), inputRef 1] (some "right"),
      step "PrivJail.RawSeries.addIntSeriesArray"
        [bindingRef "left", bindingRef "right"] (some "values"),
      step "PrivJail.RawSeries.withInt64Values"
        [bindingRef "left", bindingRef "values"]
    ]),
    ("expected", ok (intSeriesResult result))
  ]

def assignmentTruncationCase : Json :=
  let frame : RawDataFrame := {
    rows := [
      [intCell 1, intCell 10],
      [intCell 2, intCell 20],
      [intCell 3, intCell 30]
    ]
    columns := ["a", "b"]
    index := [.string "r2", .string "r0", .string "r1"]
  }
  let series := RawSeries.ofValuesWithIndex (.int64 [9, 8])
    [.string "other", .string "labels"] (some "replacement")
  let n := min frame.rows.length series.values.length
  let result := frame.setColumnByIndex 1 series
  obj [
    ("id", "assignment_truncates_before_positional_isetitem"),
    ("admitted", toJson true),
    ("inputs", toJson [
      obj [
        ("kind", "dataframe"),
        ("values", rowsJson frame.rows),
        ("columns", toJson frame.columns),
        ("dtypes", toJson (["int64", "int64"] : List String)),
        ("columns_name", "fields"),
        ("index", indexJson frame.index),
        ("index_dtype", "object"),
        ("index_name", "row")
      ],
      intSeriesArg series.values.toInt64List series.index series.name
    ]),
    ("steps", toJson [
      step "PrivJail.RawDataFrame.headRows" [literal (toJson n), inputRef 0] (some "frame"),
      step "PrivJail.RawSeries.takeRows" [literal (toJson n), inputRef 1] (some "series"),
      step "PrivJail.RawDataFrame.setColumnByIndexCore"
        [literal (toJson (1 : Nat)), bindingRef "frame", bindingRef "series"]
    ]),
    ("expected", ok (obj [
      ("kind", "dataframe"),
      ("values", rowsJson result.rows),
      ("dtypes", toJson (["int64", "int64"] : List String)),
      ("shape", toJson [result.rows.length, result.columns.length]),
      ("columns", toJson result.columns),
      ("columns_dtype", "object"),
      ("columns_name", "fields"),
      ("index", indexJson result.index),
      ("index_dtype", "object"),
      ("index_name", "row"),
      ("nullable", toJson ([false, false] : List Bool)),
      ("categories", obj [])
    ]))
  ]

def valueCountsNullableCategoryCase : Json :=
  let source := RawSeries.ofValuesWithIndex
    (.nullableString [some "a", some "b", some "a", none])
    [.string "r3", .string "r2", .string "r0", .string "r1"] (some "letters")
  let result := source.valueCounts
  let values := result.values.toInt64List.map Int64.toInt
  obj [
    ("id", "value_counts_nullable_category"),
    ("admitted", toJson true),
    ("inputs", toJson [obj [
      ("kind", "series"),
      ("values", toJson source.values.toNullableStringList),
      ("dtype", "category"),
      ("categories", toJson (["a", "b"] : List String)),
      ("category_ordered", false),
      ("index", indexJson source.index),
      ("index_dtype", "object"),
      ("index_name", "row"),
      ("name", toJson source.name)
    ]]),
    ("steps", toJson [
      step "PrivJail.RawSeries.forgetCategories" [inputRef 0] (some "object_series"),
      step "PrivJail.RawSeries.valueCountsObserved" [bindingRef "object_series"]
    ]),
    ("expected", ok (obj [
      ("kind", "series"),
      ("values", toJson values),
      ("dtype", "int64"),
      ("shape", toJson [values.length]),
      ("index", indexJson result.index),
      ("index_dtype", "object"),
      -- pandas names the value-count index after the source Series.
      ("index_name", toJson source.name),
      ("name", toJson result.name),
      ("nullable", false)
    ]))
  ]

def categoricalGroupbyObservedCase : Json :=
  let source : RawDataFrame := {
    rows := [
      [.string "b", intCell 1],
      [.string "a", intCell 2],
      [.string "b", intCell 3],
      [.missing, intCell 4]
    ]
    columns := ["k", "v"]
    index := [.string "r3", .string "r2", .string "r0", .string "r1"]
  }
  let result := source.groupbySizeObserved 0
  let values := result.values.toInt64List.map Int64.toInt
  obj [
    ("id", "groupby_observed_nullable_category"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawDataFrame.groupbySizeObserved"),
    ("args", toJson [
      literal (toJson (0 : Nat)),
      obj [
        ("kind", "dataframe"),
        ("values", rowsJson source.rows),
        ("columns", toJson source.columns),
        ("dtypes", toJson (["category", "int64"] : List String)),
        ("column_categories", obj [
          ("0", obj [
            ("categories", toJson (["a", "b"] : List String)),
            ("ordered", false)
          ])
        ]),
        ("index", indexJson source.index),
        ("index_dtype", "object"),
        ("index_name", "row")
      ]
    ]),
    ("expected", ok (obj [
      ("kind", "series"),
      ("values", toJson values),
      ("dtype", "int64"),
      ("shape", toJson [values.length]),
      ("index", indexJson result.index),
      ("index_dtype", "category"),
      ("index_name", "k"),
      ("name", toJson result.name),
      ("nullable", false),
      ("index_categories", toJson (["a", "b"] : List String)),
      ("index_category_ordered", false)
    ]))
  ]

def strictMultiIndexResult (index : RawIndex)
    (indexNames : List String) : Json :=
  let levels := (List.range indexNames.length).map fun level => obj [
    ("type", "Index"),
    ("dtype", "object"),
    ("name", toJson (indexNames[level]?.getD "")),
    ("values", indexTupleLevelJson level index)
  ]
  obj [
    ("kind", "index"),
    ("index", indexJson index),
    ("index_dtype", "object"),
    ("index_type", "MultiIndex"),
    ("index_names", toJson indexNames),
    ("index_levels", .arr levels.toArray)
  ]

def groupbySizeByCols2Case : Json :=
  let targets₁ : List RawValue := [.string "a", .string "b"]
  let targets₂ : List RawValue := [.string "x", .string "y"]
  let source : RawDataFrame := {
    rows := [
      [.string "a", .string "x"],
      [.string "a", .string "y"],
      [.string "b", .string "x"]
    ]
    columns := ["left", "right"]
    index := [.string "r0", .string "r1", .string "r2"]
  }
  let result := source.groupbySizeByCols2 0 1 targets₁ targets₂
  let name₁ := source.columns[0]?.getD ""
  let name₂ := source.columns[1]?.getD ""
  obj [
    ("id", "groupby_size_by_two_columns_execution"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawDataFrame.groupbySizeByCols2Terminal"),
    ("inputs", toJson [
      obj [
        ("kind", "dataframe"),
        ("values", rowsJson source.rows),
        ("columns", toJson source.columns),
        ("dtypes", toJson (["category", "category"] : List String)),
        ("column_categories", obj [
          ("0", obj [
            ("categories", toJson (["a", "b"] : List String)),
            ("ordered", false)
          ]),
          ("1", obj [
            ("categories", toJson (["x", "y"] : List String)),
            ("ordered", false)
          ])
        ]),
        ("index", indexJson source.index),
        ("index_dtype", "object"),
        ("index_name", "row")
      ]
    ]),
    ("steps", toJson [
      step "PrivJail.RawDataFrame.groupbySizeByCols2Terminal"
        [literal (toJson (0 : Nat)), literal (toJson (1 : Nat)), inputRef 0]
        (some "observed"),
      step "PrivJail.RawIndex.multiIndexFromProduct"
        [literal (.arr (targets₁.map rawValueJson).toArray),
         literal (.arr (targets₂.map rawValueJson).toArray),
         literal name₁, literal name₂]
        (some "target_index"),
      step "PrivJail.RawSeries.reindexByRawIndex"
        [bindingRef "target_index", literal (toJson (0 : Int)), bindingRef "observed"]
        (some "reindexed"),
      step "PrivJail.RawSeries.rename" [literal "size", bindingRef "reindexed"]
    ]),
    ("expected", ok (intMultiIndexSeriesResult result [name₁, name₂]))
  ]

def multiIndexFromProductDirectCase : Json :=
  let targets₁ : List RawValue := [.string "a", .string "b"]
  let targets₂ : List RawValue := [.string "x", .string "y"]
  let name₁ := "left"
  let name₂ := "right"
  let result := RawIndex.multiIndexFromProduct targets₁ targets₂ name₁ name₂
  obj [
    ("id", "multiindex_from_product_direct"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawIndex.multiIndexFromProduct"),
    ("args", toJson [
      literal (.arr (targets₁.map rawValueJson).toArray),
      literal (.arr (targets₂.map rawValueJson).toArray),
      literal name₁, literal name₂
    ]),
    ("expected", ok (strictMultiIndexResult result [name₁, name₂]))
  ]

def astypeBoolToInt64Case : Json :=
  let source := RawSeries.ofValuesWithIndex (.bool [true, false, true])
    [.string "r2", .string "r0", .string "r1"] (some "flag")
  let result := source.astypeInt64FromBool
  obj [
    ("id", "astype_bool_to_int64"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawSeries.astypeInt64FromBool"),
    ("args", toJson [obj [
      ("kind", "series"),
      ("values", toJson source.values.toBoolList),
      ("dtype", "bool"),
      ("index", indexJson source.index),
      ("index_dtype", "object"),
      ("index_name", "row"),
      ("name", toJson source.name)
    ]]),
    ("expected", ok (intSeriesResult result))
  ]

def categoricalIntOperationCase : Json :=
  let source := RawSeries.ofValuesWithIndex (.int64 [1, 3, 1])
    [.string "r2", .string "r0", .string "r1"] (some "integer-category")
  let result := (source.materializeInt64).addConstInt 5
  obj [
    ("id", "categorical_int_materialize_then_add"),
    ("admitted", toJson true),
    ("inputs", toJson [obj [
      ("kind", "series"),
      ("values", toJson (source.values.toInt64List.map Int64.toInt)),
      ("dtype", "category"),
      ("categories", toJson ([1, 3, 5] : List Int)),
      ("category_ordered", false),
      ("index", indexJson source.index),
      ("index_dtype", "object"),
      ("index_name", "row"),
      ("name", toJson source.name)
    ]]),
    ("steps", toJson [
      step "PrivJail.RawSeries.materializeInt64" [inputRef 0] (some "dense"),
      step "PrivJail.RawSeries.addConstInt"
        [literal (toJson (5 : Int)), bindingRef "dense"]
    ]),
    ("expected", ok (intSeriesResult result))
  ]

def categoricalUIntOperationCase : Json :=
  let source := RawSeries.ofValuesWithIndex (.uint64 [0, 4, 9])
    [.string "r2", .string "r0", .string "r1"] (some "uint-category")
  let result := (source.materializeUInt64).geConstUInt64 4
  obj [
    ("id", "categorical_uint_materialize_then_compare"),
    ("admitted", toJson true),
    ("inputs", toJson [obj [
      ("kind", "series"),
      ("values", toJson (source.values.toUInt64List.map UInt64.toNat)),
      ("dtype", "category"),
      ("categories", toJson ([0, 4, 9] : List Nat)),
      ("category_ordered", false),
      ("index", indexJson source.index),
      ("index_dtype", "object"),
      ("index_name", "row"),
      ("name", toJson source.name)
    ]]),
    ("steps", toJson [
      step "PrivJail.RawSeries.materializeUInt64" [inputRef 0] (some "dense"),
      step "PrivJail.RawSeries.geConstUInt64"
        [literal (toJson (4 : Nat)), bindingRef "dense"]
    ]),
    ("expected", ok (boolSeriesResult result))
  ]

def categoricalBoolOperationCase : Json :=
  let source := RawSeries.ofValuesWithIndex (.bool [true, false, true])
    [.string "r2", .string "r0", .string "r1"] (some "bool-category")
  let result := (source.materializeBool).notBool
  obj [
    ("id", "categorical_bool_materialize_then_not"),
    ("admitted", toJson true),
    ("inputs", toJson [obj [
      ("kind", "series"),
      ("values", toJson source.values.toBoolList),
      ("dtype", "category"),
      ("categories", toJson ([false, true] : List Bool)),
      ("category_ordered", false),
      ("index", indexJson source.index),
      ("index_dtype", "object"),
      ("index_name", "row"),
      ("name", toJson source.name)
    ]]),
    ("steps", toJson [
      step "PrivJail.RawSeries.materializeBool" [inputRef 0] (some "dense"),
      step "PrivJail.RawSeries.notBool" [bindingRef "dense"]
    ]),
    ("expected", ok (boolSeriesResult result))
  ]

def astypeNullableRejectedCase : Json :=
  let source := RawSeries.ofValuesWithIndex
    (.nullableInt64 [some 1, none]) [.string "r0", .string "r1"] (some "maybe")
  let admitted := match source.values with
    | .int64 _ | .uint64 _ | .bool _ => true
    | _ => false
  obj [
    ("id", "astype_nullable_rejected_by_contract"),
    ("mode", "backend_error"),
    ("admitted", toJson admitted),
    ("declaration", "PrivJail.RawSeries.astypeInt64FromInt64"),
    ("args", toJson [obj [
      ("kind", "series"),
      ("values", toJson ([some (1 : Int), none] : List (Option Int))),
      ("dtype", "Int64"),
      ("index", indexJson source.index),
      ("index_dtype", "object"),
      ("index_name", "row"),
      ("name", toJson source.name)
    ]]),
    -- This is backend error coverage for a Lean-rejected input, not parity.
    ("expected", expectedError "ValueError")
  ]

def seriesFloorDivSignedCase : Json :=
  let left := RawSeries.ofValuesWithIndex (.int64 [-3, 3, 4])
    [.string "x", .string "x", .string "y"] (some "left")
  let right := RawSeries.ofValuesWithIndex (.int64 [2, -2, 2])
    [.string "y", .string "x", .string "x"] (some "right")
  have hden : ∀ d ∈ right.values.toInt64List, d ≠ 0 := by native_decide
  let result := left.floorDivIntSeriesArray right hden
  obj [
    ("id", "series_floor_div_signed_positional"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawSeries.floorDivIntSeriesArray"),
    ("args", toJson [
      intSeriesArg left.values.toInt64List left.index left.name,
      intSeriesArg right.values.toInt64List right.index right.name
    ]),
    ("expected", ok (obj [
      ("kind", "scalar"),
      ("value", toJson (result.map Int64.toInt)),
      ("python_type", "list")
    ]))
  ]

def seriesFloorDivZeroRejectedCase : Json :=
  let left := RawSeries.ofValuesWithIndex (.int64 [4]) [.string "x"] (some "left")
  let right := RawSeries.ofValuesWithIndex (.int64 [0]) [.string "x"] (some "right")
  let admitted := right.values.toInt64List.all (fun value => value != 0)
  obj [
    ("id", "series_floor_div_zero_rejected"),
    ("mode", "contract_rejection"),
    ("admitted", toJson admitted),
    ("declaration", "PrivJail.RawSeries.floorDivIntSeriesArray"),
    ("args", toJson [
      intSeriesArg left.values.toInt64List left.index left.name,
      intSeriesArg right.values.toInt64List right.index right.name
    ])
  ]

/-! ### Fail-closed profile coverage

These cases are intentionally direct: the expected payload of every case is
computed by applying the named Lean boundary to the same admitted input that
is encoded for Python.  The helpers below only translate that result into the
canonical comparison format used by `test/primitive_parity.py`. The admission
marker is an explicit review assertion about each concrete fixture input; the
contract manifest names the Lean guard or producer that justifies it.
-/

def dataFrameCoverageCases : List Json :=
  let index : RawIndex := [.string "r2", .string "r0", .string "r1"]
  let ints : RawDataFrame := {
    rows := [
      [intCell 2, intCell (-1)],
      [intCell 1, intCell 3],
      [intCell 2, intCell 4]
    ]
    columns := ["key", "value"]
    index := index
  }
  have intCells : ∀ row, row ∈ ints.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n := by
    simp [ints, intCell]
  have intColumns : ints.columns ≠ [] := by native_decide
  let floats : RawDataFrame := {
    rows := [
      [.float64 0x3ff0000000000000, .float64 0xc000000000000000],
      [.float64 0x3fe0000000000000, .float64 0x4008000000000000]
    ]
    columns := ["left", "right"]
    index := [.string "f1", .string "f0"]
  }
  let bools : RawDataFrame := {
    rows := [[.bool true, .bool false], [.bool false, .bool true]]
    columns := ["left", "right"]
    index := [.string "b1", .string "b0"]
  }
  let nullableStrings : RawDataFrame := {
    rows := [[.string "keep"], [.missing], [.string "also-keep"]]
    columns := ["label"]
    index := [.string "s2", .string "s0", .string "s1"]
  }
  let typedColumns : RawDataFrame := {
    rows := [
      [intCell (-2), .uint64 0, .uint64 2, .bool true, .bool true,
        .string "alpha", .string "first", .float64 0x3ff0000000000000,
        .float64 0x3ff8000000000000],
      [.missing, .uint64 7, .missing, .bool false, .missing,
        .string "beta", .missing, .float64 0x4000000000000000, .missing],
      [intCell 5, .uint64 9, .uint64 11, .bool true, .bool false,
        .string "alpha", .string "last", .float64 0xc008000000000000,
        .float64 0xc000000000000000]
    ]
    columns := ["nullable-int", "uint", "nullable-uint", "bool",
      "nullable-bool", "string", "nullable-string", "float",
      "nullable-float"]
    index := [.string "dup", .string "dup", .string "last"]
  }
  let typedDtypes : List String := ["Int64", "uint64", "UInt64", "bool",
    "boolean", "object", "string", "float64", "Float64"]
  let nullableIntColumn := typedColumns.colNullableInt64Series 0
  let uintColumn := typedColumns.colUInt64Series 1
  let nullableUIntColumn := typedColumns.colNullableUInt64Series 2
  let boolColumn := typedColumns.colBoolSeries 3
  let nullableBoolColumn := typedColumns.colNullableBoolSeries 4
  let stringColumn := typedColumns.colStringSeries 5
  let nullableStringColumn := typedColumns.colNullableStringSeries 6
  let floatColumn := typedColumns.colFloat64Series 7
  let nullableFloatColumn := typedColumns.colNullableFloat64Series 8
  let groupFrame : RawDataFrame := {
    rows := [
      [.string "a", .string "x"],
      [.string "a", .string "y"],
      [.string "b", .string "x"]
    ]
    columns := ["left", "right"]
    index := [.string "g2", .string "g0", .string "g1"]
  }
  let groupedByTwo := groupFrame.groupbySizeByCols2Terminal 0 1
  let rowTargets : List RawValue := [.string "r1", .string "missing", .string "r2"]
  let columnTargets := ["value", "missing", "key"]
  have indexUnique : RawDataFrame.IndexUnique ints := by native_decide
  have columnsUnique : RawDataFrame.ColumnsUnique ints := by native_decide
  let intArray := ints.toInt64NDArray 2
  let floatArray := floats.toFloat64NDArray 2
  let squared := ints.squareInt intCells
  let rowSums := ints.sumRowsInt64 intColumns intCells
  let dropped := nullableStrings.dropna
  let casted := bools.astypeInt64
  let sorted := ints.sortValuesByInt64Targets [-1, 1, 2, 3, 4] "value"
  let tailed := ints.tailRows 2
  let rowsReindexed := ints.reindexRowsByRawValues rowTargets (-7) indexUnique
  let columnsReindexed := ints.reindexColumnsByStrings columnTargets (-9) columnsUnique
  let selected := ints.selectColumns [1, 0]
  [
    parityCase "coverage_dataframe_to_int64_ndarray"
      "PrivJail.RawDataFrame.toInt64NDArray"
      [dataFrameArg ints ["int64", "int64"] "object" "row", literal (toJson (2 : Nat))]
      (int64NDArrayResult intArray),
    parityCase "coverage_dataframe_to_float64_ndarray"
      "PrivJail.RawDataFrame.toFloat64NDArray"
      [runtimeDataFrameArg floats ["float64", "float64"], literal (toJson (2 : Nat))]
      (float64BitsNDArrayResult floatArray),
    parityCase "coverage_dataframe_astype_int64"
      "PrivJail.RawDataFrame.astypeInt64"
      [dataFrameArg bools ["bool", "bool"] "object" "row"]
      (dataFrameResult casted ["int64", "int64"] [false, false] "object" "row"),
    parityCase "coverage_dataframe_column_names"
      "PrivJail.rawDataFrameColumnNames"
      [dataFrameArg ints ["int64", "int64"] "object" "row"]
      (listResult (toJson (rawDataFrameColumnNames ints))),
    parityCase "coverage_dataframe_dropna"
      "PrivJail.RawDataFrame.dropna"
      [dataFrameArg nullableStrings ["string"] "object" "row"]
      (dataFrameResult dropped ["string"] [false] "object" "row"),
    parityCase "coverage_dataframe_sum_rows_int64"
      "PrivJail.RawDataFrame.sumRowsInt64"
      [dataFrameArg ints ["int64", "int64"] "object" "row"]
      (intSeriesResult rowSums),
    parityCase "coverage_dataframe_square_int64"
      "PrivJail.RawDataFrame.squareInt"
      [dataFrameArg ints ["int64", "int64"] "object" "row"]
      (dataFrameResult squared ["int64", "int64"] [false, false] "object" "row"),
    parityCase "coverage_dataframe_select_columns"
      "PrivJail.RawDataFrame.selectColumns"
      [literal (toJson ([1, 0] : List Nat)),
        dataFrameArg ints ["int64", "int64"] "object" "row"]
      (dataFrameResult selected ["int64", "int64"] [false, false] "object" "row"),
    parityCase "coverage_dataframe_nrows"
      "PrivJail.RawDataFrame.nrows"
      [dataFrameArg ints ["int64", "int64"] "object" "row"]
      (scalarResult (toJson ints.nrows) "int"),
    parityCase "coverage_dataframe_stable_sort"
      "PrivJail.RawDataFrame.sortValuesByInt64Targets"
      [literal (toJson ([-1, 1, 2, 3, 4] : List Int)), literal "value",
        dataFrameArg ints ["int64", "int64"] "object" "row"]
      (dataFrameResult sorted ["int64", "int64"] [false, false] "object" "row"),
    parityCase "coverage_dataframe_tail"
      "PrivJail.RawDataFrame.tailRows"
      [literal (toJson (2 : Nat)),
        dataFrameArg ints ["int64", "int64"] "object" "row"]
      (dataFrameResult tailed ["int64", "int64"] [false, false] "object" "row"),
    parityCase "coverage_dataframe_reindex_columns"
      "PrivJail.RawDataFrame.reindexColumnsByStrings"
      [literal (toJson columnTargets), literal (toJson (-9 : Int)),
        dataFrameArg ints ["int64", "int64"] "object" "row"]
      (dataFrameResult columnsReindexed ["int64", "int64", "int64"]
        [false, false, false] "object" "row"),
    parityCase "coverage_dataframe_reindex_rows"
      "PrivJail.RawDataFrame.reindexRowsByRawValues"
      [literal (toJson (["r1", "missing", "r2"] : List String)),
        literal (toJson (-7 : Int)),
        dataFrameArg ints ["int64", "int64"] "object" "row"]
      (dataFrameResult rowsReindexed ["int64", "int64"] [false, false]
        "object" "row"),
    parityCase "coverage_dataframe_column_nullable_int64"
      "PrivJail.RawDataFrame.colNullableInt64Series"
      [literal (toJson (0 : Nat)), runtimeDataFrameArg typedColumns typedDtypes]
      (strictNullableIntSeriesResult nullableIntColumn),
    parityCase "coverage_dataframe_column_uint64"
      "PrivJail.RawDataFrame.colUInt64Series"
      [literal (toJson (1 : Nat)), runtimeDataFrameArg typedColumns typedDtypes]
      (strictUIntSeriesResult uintColumn),
    parityCase "coverage_dataframe_column_nullable_uint64"
      "PrivJail.RawDataFrame.colNullableUInt64Series"
      [literal (toJson (2 : Nat)), runtimeDataFrameArg typedColumns typedDtypes]
      (strictNullableUIntSeriesResult nullableUIntColumn),
    parityCase "coverage_dataframe_column_bool"
      "PrivJail.RawDataFrame.colBoolSeries"
      [literal (toJson (3 : Nat)), runtimeDataFrameArg typedColumns typedDtypes]
      (strictBoolSeriesResult boolColumn),
    parityCase "coverage_dataframe_column_nullable_bool"
      "PrivJail.RawDataFrame.colNullableBoolSeries"
      [literal (toJson (4 : Nat)), runtimeDataFrameArg typedColumns typedDtypes]
      (strictNullableBoolSeriesResult nullableBoolColumn),
    parityCase "coverage_dataframe_column_string"
      "PrivJail.RawDataFrame.colStringSeries"
      [literal (toJson (5 : Nat)), runtimeDataFrameArg typedColumns typedDtypes]
      (strictStringSeriesResult stringColumn),
    parityCase "coverage_dataframe_column_nullable_string"
      "PrivJail.RawDataFrame.colNullableStringSeries"
      [literal (toJson (6 : Nat)), runtimeDataFrameArg typedColumns typedDtypes]
      (strictNullableStringSeriesResult nullableStringColumn),
    parityCase "coverage_dataframe_column_float64"
      "PrivJail.RawDataFrame.colFloat64Series"
      [literal (toJson (7 : Nat)), runtimeDataFrameArg typedColumns typedDtypes]
      (strictFloatSeriesResult floatColumn),
    parityCase "coverage_dataframe_column_nullable_float64"
      "PrivJail.RawDataFrame.colNullableFloat64Series"
      [literal (toJson (8 : Nat)), runtimeDataFrameArg typedColumns typedDtypes]
      (strictNullableFloatSeriesResult nullableFloatColumn),
    parityCase "coverage_dataframe_groupby_size_two_key_terminal"
      "PrivJail.RawDataFrame.groupbySizeByCols2Terminal"
      [literal (toJson (0 : Nat)), literal (toJson (1 : Nat)),
        runtimeDataFrameArg groupFrame ["object", "object"]]
      (strictIntMultiIndexSeriesResult groupedByTwo ["left", "right"])
  ]


def seriesCoverageCases : List Json :=
  let leftIndex : RawIndex := [.string "dup", .string "dup", .string "last"]
  let rightIndex : RawIndex := [.string "last", .string "dup", .string "dup"]
  let ints := RawSeries.ofValuesWithIndex (.int64 [-3, 0, 5])
    leftIndex (some "measure")
  let intsRight := RawSeries.ofValuesWithIndex (.int64 [2, -1, 5])
    rightIndex (some "other")
  let uints := RawSeries.ofValuesWithIndex (.uint64 [0, 7, 9])
    leftIndex (some "unsigned")
  let bools := RawSeries.ofValuesWithIndex (.bool [true, false, true])
    leftIndex (some "flags")
  let boolsRight := RawSeries.ofValuesWithIndex (.bool [false, true, true])
    rightIndex (some "other-flags")
  let strings := RawSeries.ofValuesWithIndex (.string ["a", "b", "a"])
    leftIndex (some "labels")
  let floatBitsValues : List UInt64 :=
    [0x3ff8000000000000, 0xc000000000000000, 0x4008000000000000]
  let floats := RawSeries.ofValuesWithIndex (.float64 floatBitsValues)
    leftIndex (some "weights")
  let unique := RawSeries.ofValuesWithIndex (.int64 [10, 20, 30])
    [.string "r2", .string "r0", .string "r1"] (some "unique")
  have uniqueIndex : RawSeries.IndexUnique unique := by native_decide
  let targetValues : List RawValue :=
    [.string "r1", .string "missing", .string "r2"]
  let condition := RawSeries.ofValuesWithIndex (.bool [true, false, true])
    leftIndex (some "keep")
  let identityCast := ints.astypeInt64FromInt64
  let uintCast := uints.astypeInt64FromUInt64
  let boolEqual := bools.eqConstBool true
  let floatFloor := floats.floorFloat
  let floatAdded := floats.addConstFloat 0.5
  let floatMultiplied := floats.mulConstFloat 2.0
  let floatCompared := floats.geConstFloat 0.0
  let floatMaterialized := floats.materializeFloat64
  let intClipped := ints.clipInt (-1) 3
  let intCompared := ints.eqConstInt 0
  let intSum := ints.sumInt64
  let intMax := ints.maxInt64
  let intSubtracted := ints.subIntSeriesArray intsRight
  let intMultiplied := ints.mulIntSeriesArray intsRight
  let intLess := ints.ltIntSeriesArray intsRight
  let intLessEqual := ints.leIntSeriesArray intsRight
  let intGreater := ints.gtIntSeriesArray intsRight
  let intGreaterEqual := ints.geIntSeriesArray intsRight
  let intEqual := ints.eqIntSeriesArray intsRight
  let intNotEqual := ints.neIntSeriesArray intsRight
  let boolAnd := bools.andBoolSeriesArray boolsRight
  let boolOr := bools.orBoolSeriesArray boolsRight
  let boolReplaced := ints.withBoolValues [false, true, false]
  let stringEqual := strings.eqConstString "a"
  let reindexed := unique.reindexByRawValues targetValues (-9) uniqueIndex
  let whereResult := RawSeries.whereConstInt condition (-7) ints
  let absoluteIntDirect := ints.absInt
  let negatedIntDirect := ints.negInt
  let greaterIntDirect := ints.gtConstInt 0
  let lessIntDirect := ints.ltConstInt 0
  let greaterEqualIntDirect := ints.geConstInt 0
  let lessEqualIntDirect := ints.leConstInt 0
  let notEqualIntDirect := ints.neConstInt 0
  let subtractedConstIntDirect := ints.subConstInt 2
  let multipliedConstIntDirect := ints.mulConstInt 2
  let betweenIntDirect := ints.betweenInt (-1) 3
  let greaterFloatDirect := floats.gtConstFloat 0.0
  let lessFloatDirect := floats.ltConstFloat 0.0
  let lessEqualFloatDirect := floats.leConstFloat 0.0
  let greaterUIntDirect := uints.gtConstUInt64 7
  let lessUIntDirect := uints.ltConstUInt64 7
  let lessEqualUIntDirect := uints.leConstUInt64 7
  let equalUIntDirect := uints.eqConstUInt64 7
  let notEqualUIntDirect := uints.neConstUInt64 7
  let notEqualBoolDirect := bools.neConstBool true
  let andBoolConstDirect := bools.andConstBool false
  let orBoolConstDirect := bools.orConstBool false
  let notEqualStringDirect := strings.neConstString "a"
  let addedIntSeriesDirect := ints.addIntSeriesArray intsRight
  let takenDirect := ints.takeRows 2
  let positionalDirect := ints.toPositionalValues
  let rawIndexTarget : RawIndex :=
    [.string "r1", .string "missing", .string "r2"]
  let rawIndexReindexed := unique.reindexByRawIndex rawIndexTarget (-9) uniqueIndex
  let materializedIntDirect := ints.materializeInt64
  let materializedUIntDirect := uints.materializeUInt64
  let materializedBoolDirect := bools.materializeBool
  let categoryStrings := RawSeries.ofValuesWithIndex
    (.string ["a", "b", "a"])
    leftIndex (some "category-labels")
  let categoriesForgotten := categoryStrings.forgetCategories
  let categoryFloatArg := obj [
    ("kind", "series"),
    ("values", toJson (floatBitsValues.map floatOfBits)),
    ("dtype", "category"),
    ("categories", toJson ([-2.0, 1.5, 3.0] : List Float)),
    ("category_ordered", false),
    ("index", indexJson floats.index),
    ("index_dtype", "object"),
    ("index_name", "row"),
    ("name", toJson floats.name)
  ]
  let categoryIntArg := obj [
    ("kind", "series"),
    ("values", toJson (ints.values.toInt64List.map Int64.toInt)),
    ("dtype", "category"),
    ("categories", toJson ([-3, 0, 5] : List Int)),
    ("category_ordered", false),
    ("index", indexJson ints.index),
    ("index_dtype", "object"),
    ("index_name", "row"),
    ("name", toJson ints.name)
  ]
  let categoryUIntArg := obj [
    ("kind", "series"),
    ("values", toJson (uints.values.toUInt64List.map UInt64.toNat)),
    ("dtype", "category"),
    ("categories", toJson ([0, 7, 9] : List Nat)),
    ("category_ordered", false),
    ("index", indexJson uints.index),
    ("index_dtype", "object"),
    ("index_name", "row"),
    ("name", toJson uints.name)
  ]
  let categoryBoolArg := obj [
    ("kind", "series"),
    ("values", toJson bools.values.toBoolList),
    ("dtype", "category"),
    ("categories", toJson ([false, true] : List Bool)),
    ("category_ordered", false),
    ("index", indexJson bools.index),
    ("index_dtype", "object"),
    ("index_name", "row"),
    ("name", toJson bools.name)
  ]
  [
    parityCase "coverage_series_astype_int64_identity"
      "PrivJail.RawSeries.astypeInt64FromInt64"
      [intSeriesArg ints.values.toInt64List ints.index ints.name]
      (intSeriesResult identityCast),
    parityCase "coverage_series_astype_uint64_to_int64"
      "PrivJail.RawSeries.astypeInt64FromUInt64"
      [uintSeriesArg uints.values.toUInt64List uints.index uints.name]
      (intSeriesResult uintCast),
    parityCase "coverage_series_bool_scalar_equality"
      "PrivJail.RawSeries.eqConstBool"
      [literal (toJson true), boolSeriesArg bools.values.toBoolList bools.index bools.name]
      (boolSeriesResult boolEqual),
    parityCase "coverage_series_floor_float"
      "PrivJail.RawSeries.floorFloat"
      [floatSeriesArg (floatBitsValues.map UInt64.toNat) floats.index floats.name]
      (finiteFloatSeriesResult floatFloor),
    parityCase "coverage_series_add_const_float"
      "PrivJail.RawSeries.addConstFloat"
      [float64BitsScalar (0.5).toBits.toNat,
        floatSeriesArg (floatBitsValues.map UInt64.toNat) floats.index floats.name]
      (finiteFloatSeriesResult floatAdded),
    parityCase "coverage_series_mul_const_float"
      "PrivJail.RawSeries.mulConstFloat"
      [float64BitsScalar (2.0).toBits.toNat,
        floatSeriesArg (floatBitsValues.map UInt64.toNat) floats.index floats.name]
      (finiteFloatSeriesResult floatMultiplied),
    parityCase "coverage_series_float_scalar_comparison"
      "PrivJail.RawSeries.geConstFloat"
      [float64BitsScalar (0.0).toBits.toNat,
        floatSeriesArg (floatBitsValues.map UInt64.toNat) floats.index floats.name]
      (boolSeriesResult floatCompared),
    parityCase "coverage_series_materialize_float64"
      "PrivJail.RawSeries.materializeFloat64"
      [categoryFloatArg] (finiteFloatSeriesResult floatMaterialized),
    parityCase "coverage_series_clip_int64"
      "PrivJail.RawSeries.clipInt"
      [literal (toJson (-1 : Int)), literal (toJson (3 : Int)),
        intSeriesArg ints.values.toInt64List ints.index ints.name]
      (intSeriesResult intClipped),
    parityCase "coverage_series_int64_scalar_comparison"
      "PrivJail.RawSeries.eqConstInt"
      [literal (toJson (0 : Int)),
        intSeriesArg ints.values.toInt64List ints.index ints.name]
      (boolSeriesResult intCompared),
    parityCase "coverage_series_sum_int64"
      "PrivJail.RawSeries.sumInt64"
      [intSeriesArg ints.values.toInt64List ints.index ints.name]
      (scalarResult (toJson intSum) "int"),
    parityCase "coverage_series_max_int64"
      "PrivJail.RawSeries.maxInt64"
      [intSeriesArg ints.values.toInt64List ints.index ints.name]
      (scalarResult (toJson intMax) "int"),
    parityCase "coverage_series_positional_sub_int64"
      "PrivJail.RawSeries.subIntSeriesArray"
      [intSeriesArg ints.values.toInt64List ints.index ints.name,
        intSeriesArg intsRight.values.toInt64List intsRight.index intsRight.name]
      (listResult (toJson (intSubtracted.map Int64.toInt))),
    parityCase "coverage_series_positional_mul_int64"
      "PrivJail.RawSeries.mulIntSeriesArray"
      [intSeriesArg ints.values.toInt64List ints.index ints.name,
        intSeriesArg intsRight.values.toInt64List intsRight.index intsRight.name]
      (listResult (toJson (intMultiplied.map Int64.toInt))),
    parityCase "coverage_series_positional_lt_int64"
      "PrivJail.RawSeries.ltIntSeriesArray"
      [intSeriesArg ints.values.toInt64List ints.index ints.name,
        intSeriesArg intsRight.values.toInt64List intsRight.index intsRight.name]
      (listResult (toJson intLess)),
    parityCase "coverage_series_positional_le_int64"
      "PrivJail.RawSeries.leIntSeriesArray"
      [intSeriesArg ints.values.toInt64List ints.index ints.name,
        intSeriesArg intsRight.values.toInt64List intsRight.index intsRight.name]
      (listResult (toJson intLessEqual)),
    parityCase "coverage_series_positional_gt_int64"
      "PrivJail.RawSeries.gtIntSeriesArray"
      [intSeriesArg ints.values.toInt64List ints.index ints.name,
        intSeriesArg intsRight.values.toInt64List intsRight.index intsRight.name]
      (listResult (toJson intGreater)),
    parityCase "coverage_series_positional_ge_int64"
      "PrivJail.RawSeries.geIntSeriesArray"
      [intSeriesArg ints.values.toInt64List ints.index ints.name,
        intSeriesArg intsRight.values.toInt64List intsRight.index intsRight.name]
      (listResult (toJson intGreaterEqual)),
    parityCase "coverage_series_positional_eq_int64"
      "PrivJail.RawSeries.eqIntSeriesArray"
      [intSeriesArg ints.values.toInt64List ints.index ints.name,
        intSeriesArg intsRight.values.toInt64List intsRight.index intsRight.name]
      (listResult (toJson intEqual)),
    parityCase "coverage_series_positional_ne_int64"
      "PrivJail.RawSeries.neIntSeriesArray"
      [intSeriesArg ints.values.toInt64List ints.index ints.name,
        intSeriesArg intsRight.values.toInt64List intsRight.index intsRight.name]
      (listResult (toJson intNotEqual)),
    parityCase "coverage_series_positional_and_bool"
      "PrivJail.RawSeries.andBoolSeriesArray"
      [boolSeriesArg bools.values.toBoolList bools.index bools.name,
        boolSeriesArg boolsRight.values.toBoolList boolsRight.index boolsRight.name]
      (listResult (toJson boolAnd)),
    parityCase "coverage_series_positional_or_bool"
      "PrivJail.RawSeries.orBoolSeriesArray"
      [boolSeriesArg bools.values.toBoolList bools.index bools.name,
        boolSeriesArg boolsRight.values.toBoolList boolsRight.index boolsRight.name]
      (listResult (toJson boolOr)),
    parityCase "coverage_series_replace_bool_payload"
      "PrivJail.RawSeries.withBoolValues"
      [intSeriesArg ints.values.toInt64List ints.index ints.name,
        literal (toJson ([false, true, false] : List Bool))]
      (boolSeriesResult boolReplaced),
    parityCase "coverage_series_string_scalar_equality"
      "PrivJail.RawSeries.eqConstString"
      [literal "a", stringSeriesArg strings.values.toStringList strings.index strings.name]
      (boolSeriesResult stringEqual),
    parityCase "coverage_series_unique_index_reindex"
      "PrivJail.RawSeries.reindexByRawValues"
      [literal (toJson (["r1", "missing", "r2"] : List String)),
        literal (toJson (-9 : Int)),
        intSeriesArg unique.values.toInt64List unique.index unique.name]
      (intSeriesResult reindexed),
    parityCase "coverage_series_where_int64"
      "PrivJail.RawSeries.whereConstInt"
      [boolSeriesArg condition.values.toBoolList condition.index condition.name,
        literal (toJson (-7 : Int)),
        intSeriesArg ints.values.toInt64List ints.index ints.name]
      (intSeriesResult whereResult),
    parityCase "coverage_series_abs_int_direct"
      "PrivJail.RawSeries.absInt"
      [intSeriesArg ints.values.toInt64List ints.index ints.name]
      (strictIntSeriesResult absoluteIntDirect),
    parityCase "coverage_series_neg_int_direct"
      "PrivJail.RawSeries.negInt"
      [intSeriesArg ints.values.toInt64List ints.index ints.name]
      (strictIntSeriesResult negatedIntDirect),
    parityCase "coverage_series_gt_const_int_direct"
      "PrivJail.RawSeries.gtConstInt"
      [literal (toJson (0 : Int)),
        intSeriesArg ints.values.toInt64List ints.index ints.name]
      (strictBoolSeriesResult greaterIntDirect),
    parityCase "coverage_series_lt_const_int_direct"
      "PrivJail.RawSeries.ltConstInt"
      [literal (toJson (0 : Int)),
        intSeriesArg ints.values.toInt64List ints.index ints.name]
      (strictBoolSeriesResult lessIntDirect),
    parityCase "coverage_series_ge_const_int_direct"
      "PrivJail.RawSeries.geConstInt"
      [literal (toJson (0 : Int)),
        intSeriesArg ints.values.toInt64List ints.index ints.name]
      (strictBoolSeriesResult greaterEqualIntDirect),
    parityCase "coverage_series_le_const_int_direct"
      "PrivJail.RawSeries.leConstInt"
      [literal (toJson (0 : Int)),
        intSeriesArg ints.values.toInt64List ints.index ints.name]
      (strictBoolSeriesResult lessEqualIntDirect),
    parityCase "coverage_series_ne_const_int_direct"
      "PrivJail.RawSeries.neConstInt"
      [literal (toJson (0 : Int)),
        intSeriesArg ints.values.toInt64List ints.index ints.name]
      (strictBoolSeriesResult notEqualIntDirect),
    parityCase "coverage_series_sub_const_int_direct"
      "PrivJail.RawSeries.subConstInt"
      [literal (toJson (2 : Int)),
        intSeriesArg ints.values.toInt64List ints.index ints.name]
      (strictIntSeriesResult subtractedConstIntDirect),
    parityCase "coverage_series_mul_const_int_direct"
      "PrivJail.RawSeries.mulConstInt"
      [literal (toJson (2 : Int)),
        intSeriesArg ints.values.toInt64List ints.index ints.name]
      (strictIntSeriesResult multipliedConstIntDirect),
    parityCase "coverage_series_between_int_direct"
      "PrivJail.RawSeries.betweenInt"
      [literal (toJson (-1 : Int)), literal (toJson (3 : Int)),
        intSeriesArg ints.values.toInt64List ints.index ints.name]
      (strictBoolSeriesResult betweenIntDirect),
    parityCase "coverage_series_gt_const_float_direct"
      "PrivJail.RawSeries.gtConstFloat"
      [float64BitsScalar (0.0).toBits.toNat,
        floatSeriesArg (floatBitsValues.map UInt64.toNat) floats.index floats.name]
      (strictBoolSeriesResult greaterFloatDirect),
    parityCase "coverage_series_lt_const_float_direct"
      "PrivJail.RawSeries.ltConstFloat"
      [float64BitsScalar (0.0).toBits.toNat,
        floatSeriesArg (floatBitsValues.map UInt64.toNat) floats.index floats.name]
      (strictBoolSeriesResult lessFloatDirect),
    parityCase "coverage_series_le_const_float_direct"
      "PrivJail.RawSeries.leConstFloat"
      [float64BitsScalar (0.0).toBits.toNat,
        floatSeriesArg (floatBitsValues.map UInt64.toNat) floats.index floats.name]
      (strictBoolSeriesResult lessEqualFloatDirect),
    parityCase "coverage_series_gt_const_uint64_direct"
      "PrivJail.RawSeries.gtConstUInt64"
      [literal (toJson (7 : Nat)),
        uintSeriesArg uints.values.toUInt64List uints.index uints.name]
      (strictBoolSeriesResult greaterUIntDirect),
    parityCase "coverage_series_lt_const_uint64_direct"
      "PrivJail.RawSeries.ltConstUInt64"
      [literal (toJson (7 : Nat)),
        uintSeriesArg uints.values.toUInt64List uints.index uints.name]
      (strictBoolSeriesResult lessUIntDirect),
    parityCase "coverage_series_le_const_uint64_direct"
      "PrivJail.RawSeries.leConstUInt64"
      [literal (toJson (7 : Nat)),
        uintSeriesArg uints.values.toUInt64List uints.index uints.name]
      (strictBoolSeriesResult lessEqualUIntDirect),
    parityCase "coverage_series_eq_const_uint64_direct"
      "PrivJail.RawSeries.eqConstUInt64"
      [literal (toJson (7 : Nat)),
        uintSeriesArg uints.values.toUInt64List uints.index uints.name]
      (strictBoolSeriesResult equalUIntDirect),
    parityCase "coverage_series_ne_const_uint64_direct"
      "PrivJail.RawSeries.neConstUInt64"
      [literal (toJson (7 : Nat)),
        uintSeriesArg uints.values.toUInt64List uints.index uints.name]
      (strictBoolSeriesResult notEqualUIntDirect),
    parityCase "coverage_series_ne_const_bool_direct"
      "PrivJail.RawSeries.neConstBool"
      [literal (toJson true),
        boolSeriesArg bools.values.toBoolList bools.index bools.name]
      (strictBoolSeriesResult notEqualBoolDirect),
    parityCase "coverage_series_and_const_bool_direct"
      "PrivJail.RawSeries.andConstBool"
      [literal (toJson false),
        boolSeriesArg bools.values.toBoolList bools.index bools.name]
      (strictBoolSeriesResult andBoolConstDirect),
    parityCase "coverage_series_or_const_bool_direct"
      "PrivJail.RawSeries.orConstBool"
      [literal (toJson false),
        boolSeriesArg bools.values.toBoolList bools.index bools.name]
      (strictBoolSeriesResult orBoolConstDirect),
    parityCase "coverage_series_ne_const_string_direct"
      "PrivJail.RawSeries.neConstString"
      [literal "a",
        stringSeriesArg strings.values.toStringList strings.index strings.name]
      (strictBoolSeriesResult notEqualStringDirect),
    parityCase "coverage_series_add_positional_int_direct"
      "PrivJail.RawSeries.addIntSeriesArray"
      [intSeriesArg ints.values.toInt64List ints.index ints.name,
        intSeriesArg intsRight.values.toInt64List intsRight.index intsRight.name]
      (listResult (toJson (addedIntSeriesDirect.map Int64.toInt))),
    parityCase "coverage_series_take_rows_direct"
      "PrivJail.RawSeries.takeRows"
      [literal (toJson (2 : Nat)),
        intSeriesArg ints.values.toInt64List ints.index ints.name]
      (strictIntSeriesResult takenDirect),
    parityCase "coverage_series_to_positional_values_direct"
      "PrivJail.RawSeries.toPositionalValues"
      [intSeriesArg ints.values.toInt64List ints.index ints.name]
      (rawValuesNDArrayResult positionalDirect "int64"),
    parityCase "coverage_series_reindex_by_raw_index_direct"
      "PrivJail.RawSeries.reindexByRawIndex"
      [literal (indexJson rawIndexTarget), literal (toJson (-9 : Int)),
        intSeriesArg unique.values.toInt64List unique.index unique.name]
      (strictIntSeriesResult rawIndexReindexed),
    parityCase "coverage_series_materialize_int64_direct"
      "PrivJail.RawSeries.materializeInt64"
      [categoryIntArg] (strictIntSeriesResult materializedIntDirect),
    parityCase "coverage_series_materialize_uint64_direct"
      "PrivJail.RawSeries.materializeUInt64"
      [categoryUIntArg] (strictUIntSeriesResult materializedUIntDirect),
    parityCase "coverage_series_materialize_bool_direct"
      "PrivJail.RawSeries.materializeBool"
      [categoryBoolArg] (strictBoolSeriesResult materializedBoolDirect),
    parityCase "coverage_series_forget_categories_direct"
      "PrivJail.RawSeries.forgetCategories"
      [categoryStringSeriesArg categoryStrings ["a", "b"]]
     (strictStringSeriesResult categoriesForgotten)
 ]



/- These slices preserve the historical fixture order around the final NDArray
rejection case while keeping concrete pandas cases in this module. -/
def initialCases : List Json := [
  columnProjectionCase,
  duplicateColumnProjectionCase,
  sumDuplicateColumnsCase,
  renameCase,
  seriesSetAxisFromCase,
  seriesResetIndexCase,
  resetIndexCase,
  implicitIndexHeadCase,
  implicitIndexMismatchedMaskCase,
  appendColumnByNameCoreCase,
  groupbySumObservedCase,
  crosstabEitherSideMissingCase,
  groupbyGetGroupCase,
  groupbyHeadMissingKeyCase,
  duplicateLabelSortRejectedCase,
  positionalMismatchedSeriesCase,
  assignmentTruncationCase,
  valueCountsNullableCategoryCase,
  categoricalGroupbyObservedCase,
  groupbySizeByCols2Case,
  multiIndexFromProductDirectCase,
  astypeBoolToInt64Case,
  categoricalIntOperationCase,
  categoricalUIntOperationCase,
  categoricalBoolOperationCase,
  astypeNullableRejectedCase,
  cutIntNullableCase,
  cutIntNullableFloatLabelsCase,
  cutAboveBinary64ExactRejectedCase
]

def trailingCases : List Json := [
  seriesFloorDivSignedCase,
  seriesFloorDivZeroRejectedCase
]

def clipCases : List Json := [
  seriesClipFloatSignedZeroPayloadCase,
  seriesClipFloatSignedZeroPayloadReverseCase
]

/-! pandas representation and positional bridge registrations. -/
def representationCoverageCases : List Json :=
  let bits : List UInt64 := [0x3ff8000000000000, 0xc000000000000000,
    0x4008000000000000]
  let floats := bits.map floatOfBits
  let viewClipped := SeriesPrim.clipFloatView (-1.0) 2.0 floats
  let viewScaled := SeriesPrim.mulConstFloatView 2.0 floats
  let viewInts := SeriesPrim.floatViewToInt64 floats
  let viewMaterialized := SeriesPrim.toFloatView bits
  let intPayload : RawSeriesValues := .int64 [-3, 0, 7]
  let uintPayload : RawSeriesValues :=
    .uint64 [0, 7, UInt64.ofNat (UInt64.size - 1)]
  let boolPayload : RawSeriesValues := .bool [true, false, true]
  let stringPayload : RawSeriesValues := .string ["alpha", "beta"]
  let floatPayload : RawSeriesValues := .float64 bits
  let objectSeries := RawSeries.ofValuesWithIndex
    (.nullableInt64 [some 4, none, some (-2)])
    [.string "r2", .string "r0", .string "r1"] (some "cells")
  let objectCells := objectSeries.toRawValues
  let floatInput := Float.ofBits 0x8000000000000000
  let floatBitsResult := floatBits floatInput
  let floatOfBitsResult := floatOfBits 0x3ff8000000000000
  let payloadLength := intPayload.length
  [
    parityCase "coverage_series_values_length"
      "PrivJail.RawSeriesValues.length"
      [int64Array (intPayload.toInt64List.map Int64.toInt)
        [intPayload.toInt64List.length]]
      (scalarResult (toJson payloadLength) "int"),
    parityCase "coverage_float_bits_erasure"
      "PrivJail.floatBits"
      [float64BitsScalar floatInput.toBits.toNat]
      (float64ScalarResult (floatOfBits floatBitsResult)),
    parityCase "coverage_float_of_bits_erasure"
      "PrivJail.floatOfBits"
      [float64BitsScalar 0x3ff8000000000000]
      (float64ScalarResult floatOfBitsResult),
    parityCase "coverage_float_view_clip"
      "PrivJail.SeriesPrim.clipFloatView"
      [float64BitsScalar (-1.0).toBits.toNat,
        float64BitsScalar (2.0).toBits.toNat,
        float64BitsArray (bits.map UInt64.toNat) [bits.length]]
      (float64BitsNDArrayExpected
        (viewClipped.map fun value => value.toBits.toNat) [viewClipped.length]),
    parityCase "coverage_float_view_multiply"
      "PrivJail.SeriesPrim.mulConstFloatView"
      [float64BitsScalar (2.0).toBits.toNat,
        float64BitsArray (bits.map UInt64.toNat) [bits.length]]
      (float64BitsNDArrayExpected
        (viewScaled.map fun value => value.toBits.toNat) [viewScaled.length]),
    parityCase "coverage_float_view_to_int64"
      "PrivJail.SeriesPrim.floatViewToInt64"
      [float64BitsArray (bits.map UInt64.toNat) [bits.length]]
      (int64NDArrayResult { shape := [viewInts.length], data := viewInts }),
    parityCase "coverage_float_view_materialization"
      "PrivJail.SeriesPrim.toFloatView"
      [float64BitsArray (bits.map UInt64.toNat) [bits.length]]
      (float64BitsNDArrayExpected
        (viewMaterialized.map fun value => value.toBits.toNat) [viewMaterialized.length]),
    parityCase "coverage_pandas_missing_value"
      "PrivJail.RawValue.missing" []
      (scalarResult (rawValueJson RawValue.missing) "NoneType"),
    parityCase "coverage_raw_series_object_cells"
      "PrivJail.RawSeries.toRawValues"
      [seriesArg (toJson ([some (4 : Int), none, some (-2)] : List (Option Int)))
        "Int64" objectSeries.index objectSeries.name]
      (listResult (.arr (objectCells.map rawValueJson).toArray)),
    parityCase "coverage_series_values_int64_payload"
      "PrivJail.RawSeriesValues.toInt64List"
      [literal (toJson (intPayload.toInt64List.map Int64.toInt))]
      (listResult (toJson (intPayload.toInt64List.map Int64.toInt))),
    parityCase "coverage_series_values_uint64_payload"
      "PrivJail.RawSeriesValues.toUInt64List"
      [literal (toJson (uintPayload.toUInt64List.map UInt64.toNat))]
      (listResult (toJson (uintPayload.toUInt64List.map UInt64.toNat))),
    parityCase "coverage_series_values_bool_payload"
      "PrivJail.RawSeriesValues.toBoolList"
      [literal (toJson boolPayload.toBoolList)]
      (listResult (toJson boolPayload.toBoolList)),
    parityCase "coverage_series_values_string_payload"
      "PrivJail.RawSeriesValues.toStringList"
      [literal (toJson stringPayload.toStringList)]
      (listResult (toJson stringPayload.toStringList)),
    parityCase "coverage_series_values_float_payload"
      "PrivJail.RawSeriesValues.toFloat64List"
      [literal (toJson (floatPayload.toFloat64List.map floatOfBits))]
      (listResult (toJson (floatPayload.toFloat64List.map floatOfBits)))
  ]

end PrivJail.Extractor.PrimitiveTests.Profiles.Pandas
