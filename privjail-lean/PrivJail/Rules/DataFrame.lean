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

import PrivJail.Program.Builder
import PrivJail.Program.Proof
import PrivJail.Rules.DataFrame.Proofs

namespace PrivJail

/-! Verified `PrivDataFrame` receiver rules.

The registry owns DataFrame operations by their primary private input,
including group-by and sum operations whose results are aggregate
objects. -/

def dataFrameColumnsRule :
    Rule [.privDataFrame] (.pub (List String)) where
  impl := dataFrameColumnsImpl
  sound := ⟨dataFrameColumnsRuleSound⟩

def dataFrameDomainRule :
    Rule [.privDataFrame] (.pub ProdDomain) where
  impl := dataFrameDomainImpl
  sound := ⟨dataFrameDomainRuleSound⟩

def dataFrameAlignRule :
    Rule [.privDataFrame] (.pub AlignTag) where
  impl := dataFrameAlignImpl
  sound := ⟨dataFrameAlignRuleSound⟩

def dataFrameBoundRule :
    Rule [.privDataFrame] (.pub Nat) where
  impl := dataFrameBoundImpl
  sound := ⟨dataFrameBoundRuleSound⟩

def dataFrameUnitRule :
    Rule [.privDataFrame] (.pub DFPrivacyUnit) where
  impl := dataFrameUnitImpl
  sound := ⟨dataFrameUnitRuleSound⟩

def dataFrameMaxRecordsRule :
    Rule [.privDataFrame] (.pub (Option Nat)) where
  impl := dataFrameMaxRecordsImpl
  sound := ⟨dataFrameMaxRecordsRuleSound⟩


/-! ### Generic column-projection rule `columnByIndexDataFrameRule`

`columnByIndexDataFrameRule` produces a `privSeries` for any supported kind (int / nat /
bool). The index `i : ℕ` is supplied as a `.pub ℕ` env entry rather
than a Lean-level parameter, so the extracted Python is a single
`columnByIndexDataFrameRule(df, i)` function rather than one per index value. The kind is
taken from `df.domain[i]?` and the column value is materialised
row-wise so that the output's record view (`value.toRawValues`)
matches `df.rows.map (extract)`. -/

def columnByIndexDataFrameRule : Rule [.privDataFrame, .pub ℕ] (.privSeries) where
  impl := columnByIndexDataFrameImpl
  sound := ⟨columnByIndexDataFrameRuleSound⟩

/-! ### Resolve column name → index

`columnIndexByNameDataFrameRule (df, name) → i` returns the position of `name` in
`df.columns` as a `.pub ℕ`. With this and `columnByIndexDataFrameRule (df, i) → series`,
a composed `getColByName` rule reads a column by string key. Both
inputs and the output are public-ish (the dataframe carries public
columns metadata, the name is `.pub String`, and the resolved index
is `.pub ℕ`), so the rule is sensitivity-trivial: BoundRel is
literally `i = i'` and align_sound is `.nonRecord`. -/

/-- Resolve a column name to its index. The extractor auto-unfolds
    this through the generic `List.findIdx?` lowering in
    `pyExprIR`; no annotation needed. -/
def columnIndexByNameDataFrameRule : Rule [.privDataFrame, .pub String] (.pub ℕ) where
  impl := columnIndexByNameDataFrameImpl
  sound := ⟨columnIndexByNameDataFrameRuleSound⟩

/-! ### Public column-name membership

`hasColumnByNameDataFrameRule` is an internal dispatch rule for composed operations.
It reads only the DataFrame's public column labels and therefore returns the
same Bool in related executions. No Python-facing method is generated for
this rule. -/

def hasColumnByNameDataFrameRule :
    Rule [.privDataFrame, .pub String] (.pub Bool) where
  impl := hasColumnByNameDataFrameImpl
  sound := ⟨hasColumnByNameDataFrameRuleSound⟩

/-! ### `columnByNameDataFrameRule`: composed `name → column` lookup

Python users say `df[name]`; that should hit a single verified rule
rather than two layered calls. `columnByNameDataFrameRule` is the Program-level
composition of `columnIndexByNameDataFrameRule` (string → index, internal `.pub ℕ`
output) and `columnByIndexDataFrameRule` (index → series). The `.pub ℕ` boundary lives
entirely inside the composed program so the Python-facing signature
is `Rule [.privDataFrame, .pub String] (.privSeries)`. -/

@[reducible] def columnByNameDataFrameProgram : Program [.privDataFrame, .pub String] .privSeries :=
  Program.Builder.bindRule columnIndexByNameDataFrameRule
    (.cons .here (.cons (.there .here) .nil)) fun index outer =>
      .rule columnByIndexDataFrameRule (.cons (outer .here) (.cons index .nil))

/-- Composed `df[name] : PrivSeries`. Soundness witness derived from
    `Program.sound` (Nonempty-erased), so this is `def` rather than
    `noncomputable`. Marked `@[reducible]` so the Python extractor's
    `whnf` can unfold `Rule.impl → Program.toImpl → Program.eval`
    down to the underlying `letBind`/`rule` constructors. -/
@[reducible] def columnByNameDataFrameRule : Rule [.privDataFrame, .pub String] .privSeries :=
  columnByNameDataFrameProgram.toRule

/-! ### Select DataFrame columns

`selectColumnsDataFrameRule(df, cols)` projects a DataFrame onto the requested
column indices. Row-level inputs preserve their unit and bound. For a
user-level input, the first selected occurrence of the user key becomes
the output key; excluding the key weakens the result to row-level and
scales the bound by the public max-frequency metadata. Alignment and the
public record cap are preserved in every successful branch. The runtime
guard is stricter than the raw primitive: invalid column indices are
rejected before `RawDataFrame.selectColumns` can take its fallback path. -/

/-- `selectColumnsDataFrameImpl` uses `cols.all (decide (· < n))`, allowing the
    extractor's generic `List.all` lowering to handle the index guard.
    `lt_of_allIndicesLt` recovers each pointwise bound through
    `List.all_eq_true`. -/
def selectColumnsDataFrameRule :
    Rule [.privDataFrame, .pub (List ℕ)] (.privDataFrame) where
  impl := selectColumnsDataFrameImpl
  sound := ⟨selectColumnsDataFrameRuleSound⟩

/-! ### Row-level `head` / `tail`

`PrivDataFrame.head` / `.tail` are row-level only and conservatively
double the LCS distance. A single insertion before the truncation boundary can
replace the last retained row, so the raw `take`/suffix operations are
2-Lipschitz under row LCS. -/

def headRowsDataFrameRule : Rule [.privDataFrame, .pub ℕ] .privDataFrame where
  impl := headRowsDataFrameImpl
  sound := ⟨headRowsDataFrameRuleSound⟩

def tailRowsDataFrameRule : Rule [.privDataFrame, .pub ℕ] .privDataFrame where
  impl := tailRowsDataFrameImpl
  sound := ⟨tailRowsDataFrameRuleSound⟩

/-! ### Row-level stable `sort_values` by bounded int64 column

The raw model is a bucket-stable sort over a public finite int64 interval
for the key column.  This preserves row LCS distance: one source edit can
affect at most one key bucket, so the sorted rows remain 1-Lipschitz.
The output alignment is fresh because the row order depends on private
values, but the privacy bound is preserved. -/

def sortValuesByNameDataFrameRule : Rule [.privDataFrame, .pub String] .privDataFrame where
  impl := sortValuesByNameDataFrameImpl
  sound := ⟨sortValuesByNameDataFrameRuleSound⟩

/-! ### `columnIndicesByNameDataFrameRule`: resolve `List String` → `List ℕ`

Verified resolver: takes a row-level `PrivDataFrame` and a list of
column names, returns the list of corresponding column indices.  Fails
with `.indexError` if any name is not in the DataFrame's columns.

Used as the head of the composed `selectColumnsByNameDataFrameRule` so the
public `df[["a", "b"]]` API can take string keys. -/

def columnIndicesByNameDataFrameRule :
    Rule [.privDataFrame, .pub (List String)] (.pub (List ℕ)) where
  impl := columnIndicesByNameDataFrameImpl
  sound := ⟨columnIndicesByNameDataFrameRuleSound⟩

/-! ### `selectColumnsByNameDataFrameRule`: composed string-keyed selectColumns

Public API surface for `df[["a", "b"]]` / `df.select_columns(["a", "b"])`.
Composes `columnIndicesByNameDataFrameRule` (resolve names) with `selectColumnsDataFrameRule`
(project on the resolved indices) via the `Program` builder. -/

@[reducible] def selectColumnsByNameDataFrameProgram :
    Program [.privDataFrame, .pub (List String)] .privDataFrame :=
  Program.Builder.bindRule columnIndicesByNameDataFrameRule
    (.cons .here (.cons (.there .here) .nil)) fun indices outer =>
      .rule selectColumnsDataFrameRule (.cons (outer .here) (.cons indices .nil))

@[reducible] def selectColumnsByNameDataFrameRule :
    Rule [.privDataFrame, .pub (List String)] .privDataFrame :=
  selectColumnsByNameDataFrameProgram.toRule

/-! ### Existing-column assignment -/

@[reducible]
def setColumnByIndexDataFrameRule :
    Rule [.privDataFrame, .pub ℕ, .privSeries] (.privDataFrame) where
  impl := setColumnByIndexDataFrameImpl
  sound := ⟨setColumnByIndexDataFrameRuleSound⟩

def appendColumnByNameDataFrameRule :
    Rule [.privDataFrame, .pub String, .privSeries] (.privDataFrame) where
  impl := appendColumnByNameDataFrameImpl
  sound := ⟨appendColumnByNameDataFrameRuleSound⟩

/-! ### Unified name-based column assignment

The index-based replacement and name-based append rules above remain internal
building blocks. `assignColumnByNameDataFrameRule` first resolves public name membership
on the server, then executes exactly one of those verified paths. This keeps the
replace-versus-append decision inside the extracted egrpc method. -/

@[reducible] def assignColumnByNameDataFrameProgram :
    Program [.privDataFrame, .pub String, .privSeries] .privDataFrame :=
  Program.Builder.branch
    (.rule hasColumnByNameDataFrameRule
      (.cons .here (.cons (.there .here) .nil)))
    (Program.Builder.bindRule columnIndexByNameDataFrameRule
      (.cons .here (.cons (.there .here) .nil)) fun index outer =>
        .rule setColumnByIndexDataFrameRule
          (.cons (outer .here)
            (.cons index (.cons (outer (.there (.there .here))) .nil))))
    (.rule appendColumnByNameDataFrameRule
      (.cons .here
        (.cons (.there .here) (.cons (.there (.there .here)) .nil))))

@[reducible] def assignColumnByNameDataFrameRule :
    Rule [.privDataFrame, .pub String, .privSeries] .privDataFrame :=
  assignColumnByNameDataFrameProgram.toRule

/-! ### Row-mask rule on `privDataFrame`

Filter the rows of a DataFrame by a bool-kind Series whose elements are
the per-row mask. The output is a fresh-aligned DataFrame; bound and
schema (domain) are preserved. -/

/-- `maskDataFrameRule`: takes a `.privDataFrame` and a bool-kind
    `.privSeries` mask sharing the same alignment, returns a fresh
    `.privDataFrame` whose rows are exactly the rows of the input
    DataFrame paired with `true` in the mask. -/
def maskDataFrameRule : Rule [.privDataFrame, .privSeries] (.privDataFrame) where
  impl := maskDataFrameImpl
  sound := ⟨maskDataFrameRuleSound⟩

/-! ### Row-level `dropna` -/

def dropnaDataFrameRule : Rule [.privDataFrame] .privDataFrame where
  impl := dropnaDataFrameImpl
  sound := ⟨dropnaDataFrameRuleSound⟩

/-! ### groupBy on `privDataFrame` driven by the column's categorical domain

`groupByColumnDataFrameRule i` partitions a `.privDataFrame` by the value at
column `i`. Categories are read from the column's `ValueDomain`: only
`.int64 (.categorical _)`, `.uint64 (.categorical _)`, `.bool (.categorical _)`
columns are supported (others return `.error .domainMismatch`).

Each output partition keeps the rows whose `i`-th column equals the
corresponding category, with bound and schema preserved and a fresh
alignment id (`c + idx` for the `idx`-th category). Cross-group shared
source is not exposed — same `.fresh per group` design as the privSeq
variant. -/

/-- Single group output: filter df by rows matching `target` at column i,
    fresh alignment `c`. Calls the raw operation
    `RawDataFrame.groupbyGetGroupByCol` (alias of `filterByValue`); the
    privacy metadata is attached here in the rule layer. -/
def groupByColumnDataFrameRule :
    Rule [.privDataFrame, .pub ℕ] (.list .privDataFrame) where
  impl := groupByColumnDataFrameImpl
  sound := ⟨groupByColumnDataFrameRuleSound⟩

/-! ### `groupByColumnByNameDataFrameRule`: name-keyed partitioning

`df.groupby(name).groups()` should map a column name to the verified
partition list rather than expose the internal `.pub ℕ` index.
Compose `columnIndexByNameDataFrameRule` (string → index) with `groupByColumnDataFrameRule`
(index → list of dataframes) so the Python-facing signature is
`Rule [.privDataFrame, .pub String] (.list .privDataFrame)`. The
public pandas-style API uses column names rather than exposing `.pub
Nat` index arguments. -/

@[reducible] def groupByColumnByNameDataFrameProgram :
    Program [.privDataFrame, .pub String] (.list .privDataFrame) :=
  Program.Builder.bindRule columnIndexByNameDataFrameRule
    (.cons .here (.cons (.there .here) .nil)) fun index outer =>
      .rule groupByColumnDataFrameRule (.cons (outer .here) (.cons index .nil))

@[reducible] def groupByColumnByNameDataFrameRule :
    Rule [.privDataFrame, .pub String] (.list .privDataFrame) :=
  groupByColumnByNameDataFrameProgram.toRule

/-! ### `shapeDataFrameRule`: `(rows, cols)` as a pair

Returns `df.shape = (nrows : privNat, ncols : pub ℕ)` as a single
`.pair`-typed output. `nrows` is sensitivity-tracked (it varies with
the DB, with `bound = df.bound` under LCS); `ncols` is public (derived
from the schema `df.domain.length`). Users decompose with `.fst` / `.snd`
as needed. -/

/-- Row-level-only shape rule. Rejects `.user _ _` inputs with
    `.domainMismatch`. The public `shapeDataFrameRule` dispatches between this
    rule and `shapeUserDataFrameRule` using public unit metadata. -/
def shapeRowDataFrameRule : Rule [.privDataFrame] (.pair .privNat (.pub Int)) where
  impl := shapeRowDataFrameImpl
  sound := ⟨shapeRowDataFrameRuleSound⟩

/-! ### DataFrame → NDArray (all-int columns)

`dataFrameToInt64NDArrayRule` produces a `.privNDArray` of shape
`[nrows, ncols]` from a `.privDataFrame` whose schema has every column
declared `.int64`. The output's record axis is axis 0 (one record =
one row), so its record-LCS distance under `Metric.lcs` is exactly the
original DataFrame's row-LCS distance — preserved by mapping rows to
fixed-width int64 slices. -/

/-- All-int check on a `ProdDomain`: every entry is an `.int` kind.
    Auto-unfolds at extraction time so the Python renderer sees the
    pure `List.all` + ctor-match form (which it already lowers
    generically) rather than an opaque private const. -/
def dataFrameToInt64NDArrayRule : Rule [.privDataFrame] (.privNDArray) where
  impl := dataFrameToInt64NDArrayImpl
  sound := ⟨dataFrameToInt64NDArrayRuleSound⟩

/-! ### DataFrame → NDArray (all-float64 columns)

Float mirror of `dataFrameToInt64NDArrayRule`: converts a `.privDataFrame`
whose schema is all-float64 into a `.privNDArray (.any .float64)` with
shape `[nrows, ncols]` and record axis 0. -/

/-- All-float64 check on a `ProdDomain`. -/
def dataFrameToFloat64NDArrayRule : Rule [.privDataFrame] (.privNDArray) where
  impl := dataFrameToFloat64NDArrayImpl
  sound := ⟨dataFrameToFloat64NDArrayRuleSound⟩


def headByUserDataFrameRule : Rule [.privDataFrame, .pub ℕ, .pub ℤ] .privDataFrame where
  impl := headByUserDataFrameImpl
  sound := ⟨headByUserDataFrameRuleSound⟩

/-! ### `userToRowDataFrameRule`: user-level → row-level

`userToRowDataFrameRule (df)` converts a `.user key (some k)` DataFrame
back to a `.row` DataFrame. The output has the same value (rows pass
through unchanged); the unit changes; and the bound is multiplied by
`k` via the bridge theorem
`lcs.dist xs ys ≤ k * userBatchDist key xs ys` (proven in
`PrivJail/Metric/UserBatch.lean` as `userBatchDist_lcs_bridge`).
The operation keeps the existing alignment and registers the identity row
projection as a scaled LCS view, so it does not allocate a fresh source id.

Rejects:
- `.row` input: `.domainMismatch`.
- `.user _ none`: `.domainUnbounded` (no max-frequency bound claimed,
  but the rule requires one to apply the bridge).

The universal-D `userBoundedBatch` invariant of `.user key (some k)`
is what makes the bridge applicable to arbitrary adjacent
DB pairs — `IsBounded` quantifies over all adjacent DBs, so the
per-DB user-bound must hold universally, not just at the observed
`D` and `D'`. -/

def userToRowDataFrameRule : Rule [.privDataFrame] .privDataFrame where
  impl := userToRowDataFrameImpl
  sound := ⟨userToRowDataFrameRuleSound⟩

/-! ### `isRowDataFrameRule`: public `.row?` predicate

Reads `.unit` and returns `.pub Bool` (`true` for `.row`, `false` for
`.user _ _`). Composed rules use it with `Program.Builder.branch` to
dispatch on public metadata. The builder lowers this to a core
`letBind` and `Program.branch`; paired runs select the same branch
because `ControlRel` makes public metadata equal.

The result is `.pub Bool`, so its `ControlRel` and `BoundRel` both
reduce to equality — and `ControlRel .privDataFrame` already forces
`unit` equality on the input, so the output Bool is automatically
equal across both runs. -/

def isRowDataFrameRule : Rule [.privDataFrame] (.pub Bool) where
  impl := isRowDataFrameImpl
  sound := ⟨isRowDataFrameRuleSound⟩

/-! ### `shapeDataFrameRule`: user-level-aware lift of `shapeRowDataFrameRule`

`shapeRowDataFrameRule` accepts only `.row` inputs. The public `shapeDataFrameRule`
dispatches directly to `shapeUserDataFrameRule` for user-level inputs, avoiding
the value materialization and fresh alignment that `userToRowDataFrameRule`
would introduce.

  - `.row` → `shapeRowDataFrameRule df`
  - `.user _ (some _)` → `shapeUserDataFrameRule df`
  - `.user _ none` → `shapeUserDataFrameRule` returns `.domainUnbounded`

Composition pattern: public metadata `isRowDataFrameRule` returns the
branch condition as `.pub Bool`. `Program.Builder.branch` evaluates and
binds that condition before emitting the reference-only core branch.
`EnvControlRel.lookup` makes the condition equal in paired runs, so
both select the same branch. -/

/-! ### `shapeUserDataFrameRule`: direct user-level shape

Counting rows must not materialize a row-level view: `userToRowDataFrameRule`
allocates a fresh align id and bumps the counter, which `shape` has no
business doing. The direct rule reads `nrows` off the user-level
DataFrame and bounds its sensitivity by `k * df.bound` via the same
`userBatchRows_lcs_bridge` chain `userToRowDataFrameRule` uses (composed with
`length_dist_le_lcsDist`). `.user key none` is rejected with
`.domainUnbounded` (no finite max-frequency bridge — same policy as
`to_row`); `.row` inputs use `shapeRowDataFrameRule` via the dispatch program
below. Counter and align registry are untouched. -/

def shapeUserDataFrameRule : Rule [.privDataFrame] (.pair .privNat (.pub Int)) where
  impl := shapeUserDataFrameImpl
  sound := ⟨shapeUserDataFrameRuleSound⟩

/-- Verified composed program for `shapeDataFrameRule`. Written with the
    `Program` builder surface so the soundness proof tree is filled
    automatically: every `.rule` slot takes a `Rule` (whose `sound`
    field is supplied internally) and the `.branch .here` reads a
    `.pub Bool` env entry whose stability is discharged by
    `EnvControlRel.lookup`. -/

def shapeDataFrameProgram :
    Program [.privDataFrame] (.pair .privNat (.pub Int)) :=
  Program.Builder.branch
    (.rule isRowDataFrameRule (.cons .here .nil))
    (.rule shapeRowDataFrameRule (.cons .here .nil))
    -- User arm: direct user-level shape — no userToRowDataFrameRule
    -- materialization, no counter/align effect.
    (.rule shapeUserDataFrameRule (.cons .here .nil))

/-- The canonical public shape rule. Tagged for Python extraction.
    Computable: `Program.toRule` derives the soundness witness
    automatically from `Program.sound` (which is `Nonempty`-erased). -/
-- Python method binding lives in the generated template directives.

def shapeDataFrameRule :
    Rule [.privDataFrame] (.pair .privNat (.pub Int)) :=
  shapeDataFrameProgram.toRule

/-! ### `maskUserDataFrameRule`: user-level row-mask via same-source predicate

User-level analogue of `maskDataFrameRule` (`Rules/DataFrame.lean`).
Accepts `.user key mf` input (both `none` and `some k` cases) plus a
`.privSeries` bool mask sharing alignment with the dataframe.  Rejects
`.row` inputs (use `maskDataFrameRule` for those).

**Output unit** is preserved (`.user key mf`).  **Output `bound`** is
preserved (1-Lipschitz on the user-batch metric, via
`userBatchRows_maskRows_le_same_source`).

**Same-source mask provenance** is the precondition: the mask must be
derived from the same dataframe by a row-wise predicate, so both runs
see masks that correspond row-by-row. `bound_sound` discharges this
via `hsources.sharedSources.sourceAlignedView`: it returns a σ-source
aligning the user-DF
(`.userBatch key`) and the bool Series (`.lcs`). The source metric
descriptor supplies the filter-nonexpansiveness theorem used by
`userBatchRows_maskRows_source_le`, so producers only carry provenance,
not operation-specific metric clauses. -/

def maskUserDataFrameRule : Rule [.privDataFrame, .privSeries] .privDataFrame where
  impl := maskUserDataFrameImpl
  sound := ⟨maskUserDataFrameRuleSound⟩

/-! ### `dropnaUserDataFrameRule`: user-level `dropna`

User-level analogue of `dropnaDataFrameRule`. Dropping rows is a
private-data-dependent filter, so the output receives a fresh alignment.
The privacy unit, `bound`, and `maxRecords` are preserved; the domain is
made non-nullable with `ProdDomain.dropnaDomain`, matching the row-level
rule. -/

def dropnaUserDataFrameRule : Rule [.privDataFrame] .privDataFrame where
  impl := dropnaUserDataFrameImpl
  sound := ⟨dropnaUserDataFrameRuleSound⟩

/-! ### `dropnaAnyUnitDataFrameRule`: public `dropna`

The Python surface should expose one pandas-style `dropna()` method.
The unit dispatch is public metadata, so keep the branch inside a
verified `Program`: row-level inputs use the row rule from
`Rules/DataFrame.lean`, and user-level inputs use the user-batch rule
above. -/

@[reducible] def dropnaAnyUnitDataFrameProgram :
    Program [.privDataFrame] .privDataFrame :=
  Program.Builder.branch
    (.rule isRowDataFrameRule (.cons .here .nil))
    (.rule dropnaDataFrameRule (.cons .here .nil))
    (.rule dropnaUserDataFrameRule (.cons .here .nil))

@[reducible] def dropnaAnyUnitDataFrameRule :
    Rule [.privDataFrame] .privDataFrame :=
  dropnaAnyUnitDataFrameProgram.toRule

/-! ### `headByUserByNameDataFrameRule`: composed `(df, name, k) → head-by-user`

Public Python `df.head_by_user(name, k)` takes a column name rather
than a `.pub ℕ` index. Compose `columnIndexByNameDataFrameRule` (string → index) with
`headByUserDataFrameRule`. The `.pub ℕ` index argument is internal and never
leaks past the Python boundary. -/

@[reducible] def headByUserByNameDataFrameProgram :
    Program [.privDataFrame, .pub String, .pub ℤ] .privDataFrame :=
  -- `k` is `.pub ℤ` (signed Python `int`); the inner `headByUserDataFrameRule`
  -- checks `0 ≤ k` and converts to Nat.
  Program.Builder.bindRule columnIndexByNameDataFrameRule
    (.cons .here (.cons (.there .here) .nil)) fun index outer =>
      .rule headByUserDataFrameRule
        (.cons (outer .here)
          (.cons index (.cons (outer (.there (.there .here))) .nil)))

@[reducible] def headByUserByNameDataFrameRule :
    Rule [.privDataFrame, .pub String, .pub ℤ] .privDataFrame :=
  headByUserByNameDataFrameProgram.toRule

/-! ### `columnByIndexUserDataFrameRule`: user-level column projection

`user_df["col"]` without converting to row-level. Mirrors `columnByIndexDataFrameRule`'s
column extraction but accepts only `.user`-unit DataFrames. This rule
tags the projected Series as either the user-key value stream or an
ordinary row stream. Non-key row streams get a finite row-LCS bound
when the DataFrame carries finite max-frequency metadata; key streams
remain user-level Series and carry the DataFrame's user-batch bound under
the `userBatchValues` metric. `PrivSeries.boundOpt` remains row-only, so
this key bound cannot be consumed as an LCS bound.

The output keeps `align := df.align` (same record list, element-wise
projection). Non-key projections register the existing scaled-LCS view;
key projections register a validity-conditioned `userBatchValues` member
against the same canonical source. -/

def columnByIndexUserDataFrameRule : Rule [.privDataFrame, .pub ℕ] (.privSeries) where
  impl := columnByIndexUserDataFrameImpl
  sound := ⟨columnByIndexUserDataFrameRuleSound⟩

/-! ### `columnByNameUserDataFrameRule`: composed `user_df[name] → column`

Mirror of `columnByNameDataFrameRule` for user-level DataFrames: compose
`columnIndexByNameDataFrameRule` (string → index, internal `.pub ℕ`) with `columnByIndexUserDataFrameRule`
(index → provenance-only Series). The Python-facing signature is
`Rule [.privDataFrame, .pub String] (.privSeries)`. -/

@[reducible] def columnByNameUserDataFrameProgram :
    Program [.privDataFrame, .pub String] .privSeries :=
  Program.Builder.bindRule columnIndexByNameDataFrameRule
    (.cons .here (.cons (.there .here) .nil)) fun index outer =>
      .rule columnByIndexUserDataFrameRule (.cons (outer .here) (.cons index .nil))

@[reducible] def columnByNameUserDataFrameRule :
    Rule [.privDataFrame, .pub String] .privSeries :=
  columnByNameUserDataFrameProgram.toRule

/-! ### `groupByColumnByNameAnyUnitDataFrameRule`: public group partitioning

`groupByColumnByNameDataFrameRule` is row-level. For a user-level DataFrame the
public `groups()` surface should not require callers to materialize
`to_row()` themselves; the verified composite converts through
`userToRowDataFrameRule`, which multiplies the row-level bound by the public
per-user frequency cap. -/

@[reducible] def groupByColumnByNameAnyUnitDataFrameProgram :
    Program [.privDataFrame, .pub String] (.list .privDataFrame) :=
  Program.Builder.branch
    (.rule isRowDataFrameRule (.cons .here .nil))
    (Program.Builder.bindRule columnIndexByNameDataFrameRule
      (.cons .here (.cons (.there .here) .nil)) fun index outer =>
        .rule groupByColumnDataFrameRule (.cons (outer .here) (.cons index .nil)))
    (Program.Builder.bindRule userToRowDataFrameRule (.cons .here .nil) fun row outer =>
      Program.Builder.bindRule columnIndexByNameDataFrameRule
        (.cons row (.cons (outer (.there .here)) .nil)) fun index lift =>
          .rule groupByColumnDataFrameRule (.cons (lift row) (.cons index .nil)))

@[reducible] def groupByColumnByNameAnyUnitDataFrameRule :
    Rule [.privDataFrame, .pub String] (.list .privDataFrame) :=
  groupByColumnByNameAnyUnitDataFrameProgram.toRule

def groupBySizeDataFrameRule : Rule [.privDataFrame, .pub ℕ] .privAggSeries where
  impl := groupBySizeDataFrameImpl
  sound := ⟨groupBySizeDataFrameRuleSound⟩

def groupBySizeTwoColumnsDataFrameRule : Rule [.privDataFrame, .pub ℕ, .pub ℕ] .privAggSeries where
  impl := groupBySizeTwoColumnsDataFrameImpl
  sound := ⟨groupBySizeTwoColumnsDataFrameRuleSound⟩

def groupBySumDataFrameRule : Rule [.privDataFrame, .pub ℕ] .privAggDataFrame where
  impl := groupBySumDataFrameImpl
  sound := ⟨groupBySumDataFrameRuleSound⟩

/-! ### `sumDataFrameRule`: row-level DataFrame column sums -/

def sumDataFrameRule : Rule [.privDataFrame] .privAggSeries where
  impl := sumDataFrameImpl
  sound := ⟨sumDataFrameRuleSound⟩

/-! ### Name-based group-by rules: composed via `columnIndexByNameDataFrameRule`

Python users say `df.groupby(name).size()` / `df.groupby(name).sum()`;
those should hit a single verified rule rather than two layered calls.
`groupBySizeByNameDataFrameRule` and `groupBySumByNameDataFrameRule` are the Program-level
compositions of `columnIndexByNameDataFrameRule` (string → index, internal `.pub ℕ`
output) and the corresponding index-based aggregate rule. The `.pub ℕ`
boundary lives entirely inside the composed program so the
Python-facing signatures take `.pub String` keys. -/

@[reducible] def groupBySizeByNameDataFrameProgram :
    Program [.privDataFrame, .pub String] .privAggSeries :=
  Program.Builder.branch
    (.rule isRowDataFrameRule (.cons .here .nil))
    (Program.Builder.bindRule columnIndexByNameDataFrameRule
      (.cons .here (.cons (.there .here) .nil)) fun index outer =>
        .rule groupBySizeDataFrameRule (.cons (outer .here) (.cons index .nil)))
    (Program.Builder.bindRule userToRowDataFrameRule (.cons .here .nil) fun row outer =>
      Program.Builder.bindRule columnIndexByNameDataFrameRule
        (.cons row (.cons (outer (.there .here)) .nil)) fun index lift =>
          .rule groupBySizeDataFrameRule (.cons (lift row) (.cons index .nil)))

/-- Composed `df.groupby(name).size() : PrivAggSeries`. Soundness derived
    from `Program.sound`. Marked `@[reducible]` so the Python extractor
    can unfold `Rule.impl → Program.toImpl → Program.eval` down to the
    underlying `letBind`/`rule` constructors. -/

@[reducible] def groupBySizeByNameDataFrameRule :
    Rule [.privDataFrame, .pub String] .privAggSeries :=
  groupBySizeByNameDataFrameProgram.toRule

@[reducible] def groupBySizeByTwoNamesDataFrameProgram :
    Program [.privDataFrame, .pub String, .pub String] .privAggSeries :=
  Program.Builder.branch
    (.rule isRowDataFrameRule (.cons .here .nil))
    (Program.Builder.bindRule columnIndexByNameDataFrameRule
      (.cons .here (.cons (.there .here) .nil)) fun index₁ outer =>
        Program.Builder.bindRule columnIndexByNameDataFrameRule
          (.cons (outer .here)
            (.cons (outer (.there (.there .here))) .nil)) fun index₂ lift =>
              .rule groupBySizeTwoColumnsDataFrameRule
                (.cons (lift (outer .here))
                  (.cons (lift index₁) (.cons index₂ .nil))))
    (Program.Builder.bindRule userToRowDataFrameRule (.cons .here .nil) fun row outer =>
      Program.Builder.bindRule columnIndexByNameDataFrameRule
        (.cons row (.cons (outer (.there .here)) .nil)) fun index₁ lift₁ =>
          Program.Builder.bindRule columnIndexByNameDataFrameRule
            (.cons (lift₁ row)
              (.cons (lift₁ (outer (.there (.there .here)))) .nil))
              fun index₂ lift₂ =>
                .rule groupBySizeTwoColumnsDataFrameRule
                  (.cons (lift₂ (lift₁ row))
                    (.cons (lift₂ index₁) (.cons index₂ .nil))))

/-- Composed `df.groupby([name1, name2]).size() : PrivAggSeries`. -/

@[reducible] def groupBySizeByTwoNamesDataFrameRule :
    Rule [.privDataFrame, .pub String, .pub String] .privAggSeries :=
  groupBySizeByTwoNamesDataFrameProgram.toRule

@[reducible] def groupBySumByNameDataFrameProgram :
    Program [.privDataFrame, .pub String] .privAggDataFrame :=
  Program.Builder.branch
    (.rule isRowDataFrameRule (.cons .here .nil))
    (Program.Builder.bindRule columnIndexByNameDataFrameRule
      (.cons .here (.cons (.there .here) .nil)) fun index outer =>
        .rule groupBySumDataFrameRule (.cons (outer .here) (.cons index .nil)))
    (Program.Builder.bindRule userToRowDataFrameRule (.cons .here .nil) fun row outer =>
      Program.Builder.bindRule columnIndexByNameDataFrameRule
        (.cons row (.cons (outer (.there .here)) .nil)) fun index lift =>
          .rule groupBySumDataFrameRule (.cons (lift row) (.cons index .nil)))

/-- Composed `df.groupby(name).sum() : PrivAggDataFrame`. Same shape as
    `groupBySizeByNameDataFrameRule`, dispatching to `groupBySumDataFrameRule`. -/

@[reducible] def groupBySumByNameDataFrameRule :
    Rule [.privDataFrame, .pub String] .privAggDataFrame :=
  groupBySumByNameDataFrameProgram.toRule

end PrivJail
