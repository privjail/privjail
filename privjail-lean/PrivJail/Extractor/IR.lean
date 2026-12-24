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

import Lean
import PrivJail.Extractor.Util

/-!
# Common extraction IR

A small statement-oriented IR that both `RuleImpl` lowering (current
`pyStmtPair` / `pyStmtResult`) and `Program.toRule` lowering (current
`pyProgramStmt`) should target. A single pretty-printer turns IR into
Python source; the lowering layers don't manipulate Python strings
directly.

The IR is intentionally narrow:

* it represents only the Python constructs the extractor is willing
  to emit (assignment, return, raise, `if`/`else`, `match`/`case`,
  calls, literals, scoped lambdas/comprehensions, and small nested
  function definitions used to lift expression lets);
* it is NOT a generic Python AST — there are no imports, classes,
  decorators, exception handlers, or arbitrary syntax nodes;
* it is NOT a Python API planner — call-site naming and method-vs-
  function selection happen above this layer.

Lowering should hard-error on unsupported Lean constructs before
producing IR; the printer is total on any IR value.

This file defines the IR data type and the printer shared by the
rule/program lowering paths.
-/

namespace PrivJail.Extractor.IR

mutual

/-- A simple Python expression form containing every compositional construct
    emitted by the extractor. `.raw` is reserved for validated leaves such as
    literals, slices, and inline primitive templates. -/
inductive PyExpr where
  /-- A bare identifier (variable name or constant). -/
  | var (name : String) : PyExpr
  /-- A pre-rendered fragment. Use sparingly — values flowing through
      `.raw` are opaque to subsequent IR transforms. New lowering
      should prefer structured nodes (`.ternary`, `.isInstance`,
      `.list`, `.boolLit`, `.noneLit`, `.kwCall`, `.ctorFields`) over
      `.raw`. -/
  | raw (src : String) : PyExpr
  /-- Function call `fn(args, …)`. -/
  | call (fn : String) (args : Array PyExpr) : PyExpr
  /-- Call to a `@[python_helper]` declaration. The fully-qualified Lean
      name is retained as provenance so template extraction can collect
      helper dependencies without scanning rendered Python text. -/
  | helperCall (declName : Lean.Name) (pythonName : String)
      (args : Array PyExpr) : PyExpr
  /-- A validated `@[python_prim_inline]` template with structured arguments.
      The trusted template is substituted only by the printer; analyses and
      capture-avoiding transforms recurse through `args`. -/
  | inlineTemplate (template : String) (args : Array PyExpr) : PyExpr
  /-- Application of an expression-valued function `(fn)(args, …)`.
      Unlike `.call`, the callee remains structured, which permits
      capture-avoiding substitution through lambda applications. -/
  | app (fn : PyExpr) (args : Array PyExpr) : PyExpr
  /-- Constructor literal `Ctor(args, …)`. Same surface as `.call`
      but kept distinct so the printer can choose ctor-specific
      formatting later. -/
  | ctor (name : String) (args : Array PyExpr) : PyExpr
  /-- Field-aware constructor literal — like `.ctor` but carries the
      ctor's public field names so smart projection (`mkProj`) can
      collapse `Ctor(x).f` to `x` when `f` is the ctor's single
      public field. Used for `_Tagged`-style wrappers (`int64(x)`,
      `some(x)`, `ok(x)`, …) and any other field-aware shape that
      a downstream projection should be able to peephole. -/
  | ctorFields (name : String) (fields : Array String)
      (args : Array PyExpr) : PyExpr
  /-- Function call with keyword arguments: `fn(pos…, k1=v1, k2=v2, …)`.
      Used by `pd.Series(..., index=…, name=…)` etc. where `.call`'s
      positional-only shape would force `.raw` formatting. -/
  | kwCall (fn : String) (pos : Array PyExpr)
      (kwargs : Array (String × PyExpr)) : PyExpr
  /-- Binary infix application `(lhs op rhs)`. -/
  | infix (op : String) (lhs rhs : PyExpr) : PyExpr
  /-- Unary prefix application `(op v)`. Used for negation `(-v)`
      and logical not `(not v)`. -/
  | prefixOp (op : String) (v : PyExpr) : PyExpr
  /-- Method call `receiver.name(args, …)`. Used by
      `@[python_prim_method]` lowering so the receiver and the
      argument list both stay structured. -/
  | methodCall (receiver : PyExpr) (name : String) (args : Array PyExpr) : PyExpr
  /-- Attribute access `target.attr`. Use `mkProj` instead of the
      bare constructor when collapse of `Ctor(x).f → x` is desired. -/
  | proj (target : PyExpr) (attr : String) : PyExpr
  /-- Tuple literal `(e₀, e₁, …)`. -/
  | tuple (parts : Array PyExpr) : PyExpr
  /-- List literal `[e₀, e₁, …]`. -/
  | list (parts : Array PyExpr) : PyExpr
  /-- `(then if cond else else)` ternary. Use `mkTernary` instead of
      the bare constructor when constant-folding on `cond` is
      desired. -/
  | ternary (cond thenE elseE : PyExpr) : PyExpr
  /-- `isinstance(target, className)`. Kept structured so
      `mkIsInstance` can fold `isinstance(some(x), some) = True` and
      `isinstance(none(), some) = False`. -/
  | isInstance (target : PyExpr) (className : String) : PyExpr
  /-- `True` / `False` literal. -/
  | boolLit (b : Bool) : PyExpr
  /-- Python `None` literal. -/
  | noneLit : PyExpr
  /-- `lambda params: body`. -/
  | lambdaE (params : Array String) (body : PyExpr) : PyExpr
  /-- Subscript `target[index]`. The index may be a raw slice
      fragment (e.g. `1:`). -/
  | subscript (target index : PyExpr) : PyExpr
  /-- Comprehension: `[body for binder in iter if cond]` when `isList`,
      else the generator form `(body for binder in iter if cond)`.
      `binder` is the raw binder pattern (possibly a tuple pattern like
      `_j, _t`); `cond?` is the optional trailing `if` filter clause. -/
  | comp (isList : Bool) (body : PyExpr) (binder : String)
      (iter : PyExpr) (cond? : Option PyExpr) : PyExpr
  /-- Expression-position let binding: `name := value` then evaluates
      to `body`. The default printer renders as the walrus-tuple
      `((name := value), body)[-1]` (keeps the original surface) but
      statement-level contexts (`.ret`, `.assign`) lift it to a
      preceding `name = value` statement.
      Lifting through `lambdaE` / `comp` is **not** done — those are
      Python scope barriers. -/
  | letIn (name : String) (value : PyExpr) (body : PyExpr) : PyExpr
  deriving Inhabited

/-- A simple Python statement form. Tree of nested blocks; the
    pretty-printer flattens it into indented source. -/
inductive PyStmt where
  /-- Sequencing: emit one statement then the next. `.skip` is the
      empty sequence; use `.seq` for two-or-more chains. -/
  | skip : PyStmt
  /-- Compose two statements. Equivalent to two consecutive lines at
      the same indent. -/
  | seq (first second : PyStmt) : PyStmt
  /-- `name = value`. -/
  | assign (name : String) (value : PyExpr) : PyStmt
  /-- `return value`. -/
  | ret (value : PyExpr) : PyStmt
  /-- `raise <cls>(<msg>)` or `raise <cls>()` when `msg` is `none`.
      Lean lowering maps each `PrivJailError` variant to a Python
      exception class (custom subclass of `PrivJailError` for
      PrivJail-specific kinds; built-in `IndexError` / `ValueError` /
      `NotImplementedError` for the standard kinds). -/
  | raiseExc (cls : String) (msg : Option PyExpr) : PyStmt
  /-- `raise <expr>` — raise an already-constructed Python exception
      value. Used when the `Result.error` payload binder holds an
      exception value produced inline (via the expression-position
      `PrivJailError.<variant>` lowering in `pyExprIR`). -/
  | raiseValue (e : PyExpr) : PyStmt
  /-- `privjail.counter = new`. Counter updates are first-class so
      lowering can decide whether to emit them based on whether the
      counter actually changed. -/
  | counterSet (new : PyExpr) : PyStmt
  /-- `if cond: then else: else`. The `else` branch may be `.skip`
      to omit the `else:` block entirely. -/
  | ifElse (cond : PyExpr) (thenS elseS : PyStmt) : PyStmt
  /-- `match scrut: case <pat>[ if <guard>]: <body> …`. Each case is
      a pre-rendered pattern string, an optional structured guard
      expression, and its body block. (The pattern syntax is too
      varied to encode here; lowering emits the pattern string after
      consulting the matcher equations.)

      Guards are used when a discriminand position is a class-object
      enum tag that Python `match` cannot pattern-match for identity
      — the lowering emits a binder pattern + an `is`-test guard. -/
  | matchCase
      (scrut : PyExpr)
      (cases : Array (String × Option PyExpr × PyStmt)) : PyStmt
  /-- `def name(params): body` — nested function definition. When a
      `.assign n (.lambdaE …)` lambda body contains liftable `.letIn`
      chains, the printer emits the lambda as a nested `def` so the
      lets can be inlined as statement-level assigns instead of
      walrus-tuple chains. -/
  | funcDef (name : String) (params : Array String) (body : PyStmt) : PyStmt
  deriving Inhabited

end

/-- Sequence two statements, dropping `.skip`s to keep the tree
    shallow when one side is empty. -/
def PyStmt.then (a b : PyStmt) : PyStmt :=
  match a, b with
  | .skip, b => b
  | a, .skip => a
  | a, b     => .seq a b

/-! ### Smart constructors

These collapse wrap/unwrap patterns at IR construction time so the
printer never sees them. Use these instead of the bare inductive
constructors when the input might match one of the collapse cases. -/

/-- Structural equality on `PyExpr`. `.raw` payloads compare by exact
    text, so this only underapproximates semantic equality — safe for
    peepholes that fire on `true`. -/
partial def PyExpr.structEq : PyExpr → PyExpr → Bool
  | .raw a, .raw b => a == b
  | .var a, .var b => a == b
  | .boolLit a, .boolLit b => a == b
  | .noneLit, .noneLit => true
  | .call f a, .call g b =>
      f == g && a.size == b.size && (a.zip b).all fun (x, y) => x.structEq y
  | .helperCall n f a, .helperCall n' g b =>
      n == n' && f == g && a.size == b.size &&
        (a.zip b).all fun (x, y) => x.structEq y
  | .inlineTemplate t a, .inlineTemplate t' b =>
      t == t' && a.size == b.size &&
        (a.zip b).all fun (x, y) => x.structEq y
  | .app f a, .app g b =>
      f.structEq g && a.size == b.size && (a.zip b).all fun (x, y) => x.structEq y
  | .ctor f a, .ctor g b =>
      f == g && a.size == b.size && (a.zip b).all fun (x, y) => x.structEq y
  | .ctorFields f fs a, .ctorFields g gs b =>
      f == g && fs == gs && a.size == b.size
        && (a.zip b).all fun (x, y) => x.structEq y
  | .kwCall f p kw, .kwCall g q kw' =>
      f == g && p.size == q.size && kw.size == kw'.size
        && ((p.zip q).all fun (x, y) => x.structEq y)
        && ((kw.zip kw').all fun ((k, v), (k', v')) => k == k' && v.structEq v')
  | .infix o a b, .infix o' a' b' =>
      o == o' && a.structEq a' && b.structEq b'
  | .prefixOp o a, .prefixOp o' a' => o == o' && a.structEq a'
  | .methodCall r n a, .methodCall r' n' a' =>
      n == n' && r.structEq r' && a.size == a'.size
        && (a.zip a').all fun (x, y) => x.structEq y
  | .proj t a, .proj t' a' => a == a' && t.structEq t'
  | .tuple a, .tuple b =>
      a.size == b.size && (a.zip b).all fun (x, y) => x.structEq y
  | .list a, .list b =>
      a.size == b.size && (a.zip b).all fun (x, y) => x.structEq y
  | .ternary c t e, .ternary c' t' e' =>
      c.structEq c' && t.structEq t' && e.structEq e'
  | .isInstance t c, .isInstance t' c' => c == c' && t.structEq t'
  | .lambdaE p b, .lambdaE p' b' => p == p' && b.structEq b'
  | .subscript t i, .subscript t' i' => t.structEq t' && i.structEq i'
  | .comp il b v it c?, .comp il' b' v' it' c?' =>
      il == il' && v == v' && b.structEq b' && it.structEq it'
        && match c?, c?' with
           | none, none => true
           | some c, some c' => c.structEq c'
           | _, _ => false
  | .letIn n v b, .letIn n' v' b' =>
      n == n' && v.structEq v' && b.structEq b'
  | _, _ => false

/-- Smart ternary: folds `True ? t : _ → t`,  `False ? _ : e → e`,
    `cond ? True : False → cond`, `cond ? False : True → not cond`,
    flips `not cond ? t : e → cond ? e : t`, and decides inner
    ternaries on the *same* condition as the outer one (the branch only
    runs when the condition's truth is known, so e.g.
    `(x if c else y) if c else z → x if c else z` — kills the dead
    `else None` arms left behind by Option-bridge lowerings). -/
partial def PyExpr.mkTernary (cond thenE elseE : PyExpr) : PyExpr :=
  match cond, thenE, elseE with
  | .boolLit true,  t, _ => t
  | .boolLit false, _, e => e
  | c, .boolLit true,  .boolLit false => c
  | c, .boolLit false, .boolLit true => .prefixOp "not " c
  | .prefixOp "not " c, t, e => mkTernary c e t
  | c, t, e =>
      let t' := match t with
        | .ternary c' tt _ => if structEq c' c then tt else t
        | _ => t
      let e' := match e with
        | .ternary c' _ ee => if structEq c' c then ee else e
        | _ => e
      .ternary c t' e'

/-- Smart projection.

    * `ctorFields _ [f] [x] . f → x` (`_Tagged`-style single-field
      wrappers like `some(x) . payload → x`).
    * Distributes through `ternary`. When the false-arm is a
      fields-less ctor (`none()`-shaped), its `.attr` projection is
      unreachable under the surrounding `isinstance(_, some)` guard
      but `none().attr` reads like a real AttributeError-risk to
      anyone scanning the generated Python; collapse it to Python
      `None` instead so the unreachable branch carries no false
      threat. -/
partial def PyExpr.mkProj (target : PyExpr) (attr : String) : PyExpr :=
  match target with
  | .ctorFields _ fields args =>
      match fields.toList, args.toList with
      | [field], [arg] =>
          if field == attr then arg else .proj target attr
      | _, _ => .proj target attr
  | .ternary c t e =>
      let eProj :=
        match e with
        | .ctorFields _ #[] #[] => .noneLit
        | _ => mkProj e attr
      mkTernary c (mkProj t attr) eProj
  | _ => .proj target attr

/-- Smart infix: collapse the boolean identities `x == True → x`
    and `True == x → x` (and similarly for `False`). This kills the
    `(d.lo is not None == True)` chained-comparison bug that arises
    when the smart `mkIsInstance` reduces an `isinstance(…)` to a
    raw chained comparison and a surrounding rule then equality-
    compares it against `True` — without this collapse the
    generated Python parses as `(d.lo is not None) and (None ==
    True)` and is silently always-false. -/
def PyExpr.mkInfix (op : String) (lhs rhs : PyExpr) : PyExpr :=
  match op, lhs, rhs with
  | "==", a, .boolLit true  => a
  | "==", .boolLit true,  b => b
  | "!=", a, .boolLit false => a
  | "!=", .boolLit false, b => b
  | _, _, _ => .infix op lhs rhs

/-- Smart isinstance:
    * folds `isinstance(Ctor(...), Ctor) = True` and
      `isinstance(OtherCtor(...), Ctor) = False` when the target is
      a (field-aware) ctor whose class name is known statically;
    * distributes through `ternary` so e.g.
      `isinstance((some(x) if c else none()), some)` collapses via
      the inner folds to `(True if c else False) = c`. -/
partial def PyExpr.mkIsInstance (target : PyExpr) (className : String) : PyExpr :=
  match target with
  | .ctorFields cn _ _ =>
      if cn == className then .boolLit true else .boolLit false
  | .ctor cn _ =>
      if cn == className then .boolLit true else .boolLit false
  | .ternary c t e =>
      mkTernary c (mkIsInstance t className) (mkIsInstance e className)
  | _ => .isInstance target className

/-! ### Guarded-context assumptions

When pyExprIR / pyStmt* lowers an `if cond: …` block, expressions
inside the then-branch can rely on `cond` being true; the same goes
for `else`-branches and the negated cond. The smart constructors
collapse a lot of wrap/unwrap noise already, but they can't see the
*surrounding* guard — `(d.lo if d.lo is not None else None)` stays
verbatim even when the enclosing block has just proved
`d.lo is not None`.

`Assumption` is a small ADT of facts the lowering may carry through
contextual recursion. `Γ : Std.HashSet Assumption` collects the
facts in scope. Smart constructors threaded through `Γ`
(`mkTernaryΓ`, `mkProjΓ`, `mkIsInstanceΓ`) consult `Γ` and collapse
ternaries whose condition is already known true / false.

The assumption set is a lexical parameter, never threaded through
`vars`, so a branch-local assumption cannot escape its `if`/`else`
scope. -/

/-- A normalized stable form for the small set of expressions we
    want to compare for equality inside `Γ`. Generic `PyExpr` has
    no useful structural equality (because of `.raw`); this normal
    form covers the predicates the lowering layer actually
    generates as guards: `x is not None`, `isinstance(x, Cls)`,
    `bool x`, and their negations. -/
inductive AssumptionKey where
  | rawExpr   (src : String)
  | proj      (rk : AssumptionKey) (attr : String)
  | varName   (name : String)
  deriving BEq, Hashable, Inhabited

/-- Reduce a `PyExpr` to an `AssumptionKey` whenever the shape is
    one of the small set of expressions that may appear inside a
    guard condition we want to track. Returns `none` for shapes the
    assumption layer doesn't model. -/
partial def PyExpr.toKey? : PyExpr → Option AssumptionKey
  | .var n          => some (.varName n)
  | .raw s          => some (.rawExpr s)
  | .proj t a       => match t.toKey? with
      | some k => some (.proj k a)
      | none   => none
  | _ => none

/-- One assumption ('this expression is currently known to be …'). -/
inductive Assumption where
  /-- `x is not None`. -/
  | notNone (k : AssumptionKey)
  /-- `isinstance(x, cls)`. -/
  | isCtor  (k : AssumptionKey) (cls : String)
  /-- `x` is statically truthy (e.g. `boolLit true`). -/
  | truth   (k : AssumptionKey)
  /-- `x` is statically falsy (`not x`). -/
  | falsity (k : AssumptionKey)
  deriving BEq, Hashable, Inhabited

abbrev AssumptionSet := Std.HashSet Assumption

namespace AssumptionSet

/-- The empty assumption set. Use this when calling lowering
    callbacks that ignore Γ. -/
def empty : AssumptionSet := {}

/-- Walk a known-true condition and pull out every fact we can
    record. Conjunctions split into both halves; `is not None` /
    `isinstance` recognize the structured constructors that the
    extractor uses for guards. Unrecognized shapes are skipped
    silently — `Γ` only ever underapproximates the truth, so
    forgetting a fact just leaves a redundant collapse on the
    table, never a wrong one. -/
partial def assumeTrue (cond : PyExpr) (Γ : AssumptionSet) : AssumptionSet :=
  match cond with
  | .infix "and" l r => assumeTrue r (assumeTrue l Γ)
  | .infix "is not" e (.noneLit) =>
      match e.toKey? with
      | some k => Γ.insert (.notNone k)
      | none   => Γ
  | .isInstance e cls =>
      match e.toKey? with
      | some k => Γ.insert (.isCtor k cls)
      | none   => Γ
  | .boolLit true =>
      -- nothing to learn from a literal True cond (already folds away)
      Γ
  | _ =>
      match cond.toKey? with
      | some k => Γ.insert (.truth k)
      | none   => Γ

/-- Walk a known-false condition. The negation of conjunction is
    disjunction which we can't split, so we record the whole
    condition's falsity by key. -/
partial def assumeFalse (cond : PyExpr) (Γ : AssumptionSet) : AssumptionSet :=
  match cond with
  | .isInstance _ _ =>
      -- We could record `not isinstance(x, cls)`, but no current
      -- collapse uses that side. Conservative: skip.
      Γ
  | .infix "is not" e (.noneLit) =>
      match e.toKey? with
      | some _ =>
          -- `not (x is not None)` = `x is None`; again, no collapse
          -- pattern uses it today. Skip rather than introduce a
          -- new assumption kind we never read.
          Γ
      | none => Γ
  | .boolLit false => Γ
  | _ =>
      match cond.toKey? with
      | some k => Γ.insert (.falsity k)
      | none   => Γ

/-- Decide whether `Γ` already proves `cond`. Returns `true` for
    facts already collected via `assumeTrue`; returns `false` for
    everything else (including facts that just aren't covered by
    the small `Assumption` ADT today). -/
partial def proves (Γ : AssumptionSet) (cond : PyExpr) : Bool :=
  match cond with
  | .boolLit true => true
  | .boolLit false => false
  | .infix "and" l r => Γ.proves l && Γ.proves r
  | .infix "is not" e (.noneLit) =>
      match e.toKey? with
      | some k => Γ.contains (.notNone k)
      | none   => false
  | .isInstance e cls =>
      match e.toKey? with
      | some k => Γ.contains (.isCtor k cls)
      | none   => false
  | _ =>
      match cond.toKey? with
      | some k => Γ.contains (.truth k)
      | none   => false

/-- Decide whether `Γ` already disproves `cond`. -/
partial def refutes (Γ : AssumptionSet) (cond : PyExpr) : Bool :=
  match cond with
  | .boolLit false => true
  | .boolLit true => false
  | _ =>
      match cond.toKey? with
      | some k => Γ.contains (.falsity k)
      | none   => false

end AssumptionSet

/-! Γ-aware smart constructors. Same algebra as `mkTernary` /
    `mkProj` / `mkIsInstance`, plus a leading `proves`/`refutes`
    check against the surrounding `Γ` so a guard that already
    matches an enclosing `if cond:` block collapses away.

    These do **not** replace the non-Γ smart constructors —
    pyExprIR lowering threads `Γ` explicitly at call sites that have
    it; sites without a Γ (e.g. inside a smart constructor's own
    recursion) keep using `mkTernary` etc. -/

partial def PyExpr.mkTernaryΓ
    (Γ : AssumptionSet) (cond thenE elseE : PyExpr) : PyExpr :=
  if Γ.proves cond then thenE
  else if Γ.refutes cond then elseE
  else mkTernary cond thenE elseE

partial def PyExpr.mkProjΓ
    (Γ : AssumptionSet) (target : PyExpr) (attr : String) : PyExpr :=
  match target with
  | .ternary c t e =>
      let eProj :=
        match e with
        | .ctorFields _ #[] #[] => .noneLit
        | _ => mkProjΓ Γ e attr
      mkTernaryΓ Γ c (mkProjΓ Γ t attr) eProj
  | _ => mkProj target attr

partial def PyExpr.mkIsInstanceΓ
    (Γ : AssumptionSet) (target : PyExpr) (className : String) : PyExpr :=
  match target with
  | .ternary c t e =>
      mkTernaryΓ Γ c
        (mkIsInstanceΓ Γ t className) (mkIsInstanceΓ Γ e className)
  | _ => mkIsInstance target className

namespace Print

/-- Replace expression-position lets by lexically scoped lambda applications.

Python forbids assignment expressions anywhere inside the iterable expression
of a comprehension, including inside a nested comprehension used to compute
that iterable.  The ordinary printer keeps `.letIn` readable as a walrus tuple,
but comprehension iterables must use this equivalent scoped form. -/
private partial def scopeLets : PyExpr → PyExpr
  | .var n => .var n
  | .raw s => .raw s
  | .call fn args => .call fn (args.map scopeLets)
  | .helperCall declName pythonName args =>
      .helperCall declName pythonName (args.map scopeLets)
  | .inlineTemplate template args =>
      .inlineTemplate template (args.map scopeLets)
  | .app fn args => .app (scopeLets fn) (args.map scopeLets)
  | .ctor name args => .ctor name (args.map scopeLets)
  | .ctorFields name fields args =>
      .ctorFields name fields (args.map scopeLets)
  | .kwCall fn pos kwargs =>
      .kwCall fn (pos.map scopeLets) (kwargs.map fun (key, value) =>
        (key, scopeLets value))
  | .infix op lhs rhs => .infix op (scopeLets lhs) (scopeLets rhs)
  | .prefixOp op value => .prefixOp op (scopeLets value)
  | .methodCall receiver name args =>
      .methodCall (scopeLets receiver) name (args.map scopeLets)
  | .proj target attr => .proj (scopeLets target) attr
  | .tuple parts => .tuple (parts.map scopeLets)
  | .list parts => .list (parts.map scopeLets)
  | .ternary cond thenE elseE =>
      .ternary (scopeLets cond) (scopeLets thenE) (scopeLets elseE)
  | .isInstance target className => .isInstance (scopeLets target) className
  | .boolLit value => .boolLit value
  | .noneLit => .noneLit
  | .lambdaE params body => .lambdaE params (scopeLets body)
  | .subscript target index => .subscript (scopeLets target) (scopeLets index)
  | .comp isList body binder iter cond? =>
      .comp isList (scopeLets body) binder (scopeLets iter) (cond?.map scopeLets)
  | .letIn name value body =>
      .app (.lambdaE #[name] (scopeLets body)) #[scopeLets value]

/-- Render a `PyExpr` to a Python expression string. -/
partial def expr : PyExpr → String
  | .var n          => n
  | .raw s          => s
  | .call fn args   =>
      s!"{fn}(" ++ String.intercalate ", " (args.toList.map expr) ++ ")"
  | .helperCall _ fn args =>
      s!"{fn}(" ++ String.intercalate ", " (args.toList.map expr) ++ ")"
  | .inlineTemplate template args =>
      match PrivJail.Extractor.Util.substituteInline template (args.map expr) with
      | .ok rendered => rendered
      | .error message => panic! s!"invalid validated inline template: {message}"
  | .app fn args    =>
      s!"({expr fn})(" ++ String.intercalate ", " (args.toList.map expr) ++ ")"
  | .ctor name args =>
      s!"{name}(" ++ String.intercalate ", " (args.toList.map expr) ++ ")"
  | .ctorFields name _ args =>
      s!"{name}(" ++ String.intercalate ", " (args.toList.map expr) ++ ")"
  | .kwCall fn pos kwargs =>
      let posS := pos.toList.map expr
      let kwS  := kwargs.toList.map fun (k, v) => s!"{k}={expr v}"
      s!"{fn}(" ++ String.intercalate ", " (posS ++ kwS) ++ ")"
  | .infix op l r   => s!"({expr l} {op} {expr r})"
  | .prefixOp op v  => s!"({op}{expr v})"
  | .methodCall r n args =>
      s!"{expr r}.{n}(" ++ String.intercalate ", " (args.toList.map expr) ++ ")"
  | .proj t a       => s!"{expr t}.{a}"
  | .tuple ps       =>
      "(" ++ String.intercalate ", " (ps.toList.map expr) ++ ")"
  | .list ps        =>
      "[" ++ String.intercalate ", " (ps.toList.map expr) ++ "]"
  | .ternary c t e  => s!"({expr t} if {expr c} else {expr e})"
  | .isInstance t c => s!"isinstance({expr t}, {c})"
  | .boolLit true   => "True"
  | .boolLit false  => "False"
  | .noneLit        => "None"
  | .lambdaE ps body =>
      s!"(lambda {String.intercalate ", " ps.toList}: {expr body})"
  | .subscript t i  => s!"{expr t}[{expr i}]"
  | .comp true b v it none        =>
      s!"[{expr b} for {v} in {expr (scopeLets it)}]"
  | .comp false b v it none       =>
      s!"({expr b} for {v} in {expr (scopeLets it)})"
  | .comp true b v it (some c)    =>
      s!"[{expr b} for {v} in {expr (scopeLets it)} if {expr c}]"
  | .comp false b v it (some c)   =>
      s!"({expr b} for {v} in {expr (scopeLets it)} if {expr c})"
  | .letIn n v b    => s!"(({n} := {expr v}), {expr b})[-1]"

/-! ### Expression-position let lifting

`collectOuterLets` strips only a leading lexical `.letIn` chain. It does not
descend into structural children: two sibling expressions may deliberately
reuse the same generated local name, and hoisting both into their parent
scope would make one sibling capture the other. Nested lets that are not on
the leading chain remain scoped walrus expressions in the rendered child. -/
partial def collectOuterLets : PyExpr → Array (String × PyExpr) × PyExpr
  | .letIn n v b =>
      let (vLifts, vBody) := collectOuterLets v
      let (bLifts, bBody) := collectOuterLets b
      (vLifts ++ #[(n, vBody)] ++ bLifts, bBody)
  | e => (#[], e)

mutual

/-- Render a `PyStmt` at the given indent. Returns the rendered block
    as a newline-separated string. `.skip` renders to the empty
    string — useful when one branch of an `if`/`else` is dropped. -/
partial def stmt (indent : String) : PyStmt → String
  | .skip            => ""
  | .seq a b         =>
      let sa := stmt indent a
      let sb := stmt indent b
      if sa.isEmpty then sb
      else if sb.isEmpty then sa
      else sa ++ "\n" ++ sb
  | .assign n v      =>
      let (lets, body) := collectOuterLets v
      let letLines := renderLetLines indent lets
      let tail := renderAssignOrFuncDef indent n body
      if letLines.isEmpty then tail
      else String.intercalate "\n" (letLines ++ [tail])
  | .ret v           =>
      let (lets, body) := collectOuterLets v
      let letLines := renderLetLines indent lets
      if letLines.isEmpty then s!"{indent}return {expr body}"
      else String.intercalate "\n"
        (letLines ++ [s!"{indent}return {expr body}"])
  | .raiseExc cls m  =>
      match m with
      | some e => s!"{indent}raise {cls}({expr e})"
      | none   => s!"{indent}raise {cls}()"
  | .raiseValue e    => s!"{indent}raise {expr e}"
  | .counterSet n    => s!"{indent}privjail.counter = {expr n}"
  | .ifElse c t e    =>
      let armI := indent ++ "    "
      let tS := stmt armI t
      let eS := stmt armI e
      let head := s!"{indent}if {expr c}:"
      match e with
      | .skip => s!"{head}\n{tS}"
      | _     => s!"{head}\n{tS}\n{indent}else:\n{eS}"
  | .matchCase s cs  =>
      let armI := indent ++ "        "
      let head := s!"{indent}match {expr s}:"
      let caseLines := cs.toList.map fun (pat, guard?, body) =>
        let guardSuffix := match guard? with
          | some g => s!" if {expr g}"
          | none   => ""
        let armHead := s!"{indent}    case {pat}{guardSuffix}:"
        let armBody := stmt armI body
        armHead ++ "\n" ++ armBody
      head ++ "\n" ++ String.intercalate "\n" caseLines
  | .funcDef n params body =>
      let armI := indent ++ "    "
      let paramsS := String.intercalate ", " params.toList
      let head := s!"{indent}def {n}({paramsS}):"
      head ++ "\n" ++ stmt armI body

/-- Render an assignment-or-`def` line: if the value is a lambda whose
    body contains liftable lets, emit a nested `def n(params):` so the
    inner walrus chain can unroll to plain assigns (Python lambdas
    can't host assignment statements). Otherwise emit a plain assign.
    Shared by `.assign` and by the lifted-let line emission in
    `.assign` / `.ret`. -/
partial def renderAssignOrFuncDef (indent : String) (n : String)
    (v : PyExpr) : String :=
  match v with
  | .lambdaE params lamBody =>
      let (innerLets, innerBody) := collectOuterLets lamBody
      if innerLets.isEmpty then s!"{indent}{n} = {expr v}"
      else
        let armI := indent ++ "    "
        let paramsS := String.intercalate ", " params.toList
        let head := s!"{indent}def {n}({paramsS}):"
        let bodyStmt :=
          innerLets.foldr (init := PyStmt.ret innerBody)
            fun (ln, lv) acc => .seq (.assign ln lv) acc
        head ++ "\n" ++ stmt armI bodyStmt
  | _ => s!"{indent}{n} = {expr v}"

/-- Render lifted `(name, value)` pairs as individual statement lines.
    Each line goes through `renderAssignOrFuncDef` so a lambda-valued
    let becomes a nested `def`. -/
partial def renderLetLines (indent : String)
    (lets : Array (String × PyExpr)) : List String :=
  lets.toList.map fun (ln, lv) => renderAssignOrFuncDef indent ln lv

end

end Print

/-- Convenience: render a top-level `PyStmt` block at zero indent. -/
def PyStmt.render (s : PyStmt) : String :=
  Print.stmt "" s

/-- Whether `name` occurs as a free structured variable reference. Opaque
    `.raw` leaves are deliberately not parsed; lowerers must keep any live
    Lean variable represented as `.var` (or as a structured child) when
    constructing trusted raw leaves. -/
partial def PyExpr.referencesVar (e : PyExpr) (name : String) : Bool :=
  match e with
  | .var n => n == name
  | .raw _ | .boolLit _ | .noneLit => false
  | .call _ args | .helperCall _ _ args | .inlineTemplate _ args
      | .ctor _ args =>
      args.any (·.referencesVar name)
  | .app fn args => fn.referencesVar name || args.any (·.referencesVar name)
  | .ctorFields _ _ args => args.any (·.referencesVar name)
  | .kwCall _ pos kw =>
      pos.any (·.referencesVar name) || kw.any (·.2.referencesVar name)
  | .infix _ a b => a.referencesVar name || b.referencesVar name
  | .prefixOp _ a => a.referencesVar name
  | .methodCall r _ args =>
      r.referencesVar name || args.any (·.referencesVar name)
  | .proj t _ => t.referencesVar name
  | .tuple parts | .list parts => parts.any (·.referencesVar name)
  | .ternary c t f =>
      c.referencesVar name || t.referencesVar name || f.referencesVar name
  | .isInstance t _ => t.referencesVar name
  | .lambdaE params body =>
      !params.contains name && body.referencesVar name
  | .subscript t i => t.referencesVar name || i.referencesVar name
  | .comp _ body binder iter cond? =>
      let bound := (binder.splitOn ", ").map String.trimAsciiStart
      iter.referencesVar name ||
        (!bound.contains name &&
          (body.referencesVar name ||
            (cond?.map (·.referencesVar name)).getD false))
  | .letIn binder value body =>
      value.referencesVar name ||
        (!(binder == name) && body.referencesVar name)

/-- Collect fully-qualified Lean declarations referenced through structured
    `helperCall` nodes. Duplicates are harmless and are removed by the
    template-level dependency closure. -/
partial def PyExpr.helperCalls : PyExpr → Array Lean.Name
  | .helperCall declName _ args =>
      args.foldl (fun acc arg => acc ++ arg.helperCalls) #[declName]
  | .inlineTemplate _ args =>
      args.foldl (fun acc arg => acc ++ arg.helperCalls) #[]
  | .call _ args | .ctor _ args =>
      args.foldl (fun acc arg => acc ++ arg.helperCalls) #[]
  | .app fn args =>
      args.foldl (fun acc arg => acc ++ arg.helperCalls) fn.helperCalls
  | .ctorFields _ _ args =>
      args.foldl (fun acc arg => acc ++ arg.helperCalls) #[]
  | .kwCall _ pos kw =>
      let fromPos := pos.foldl (fun acc arg => acc ++ arg.helperCalls) #[]
      kw.foldl (fun acc (_, arg) => acc ++ arg.helperCalls) fromPos
  | .infix _ a b => a.helperCalls ++ b.helperCalls
  | .prefixOp _ a => a.helperCalls
  | .methodCall r _ args =>
      args.foldl (fun acc arg => acc ++ arg.helperCalls) r.helperCalls
  | .proj t _ => t.helperCalls
  | .tuple parts | .list parts =>
      parts.foldl (fun acc arg => acc ++ arg.helperCalls) #[]
  | .ternary c t f => c.helperCalls ++ t.helperCalls ++ f.helperCalls
  | .isInstance t _ => t.helperCalls
  | .lambdaE _ body => body.helperCalls
  | .subscript t i => t.helperCalls ++ i.helperCalls
  | .comp _ body _ iter cond? =>
      body.helperCalls ++ iter.helperCalls ++
        (cond?.map (·.helperCalls)).getD #[]
  | .letIn _ value body => value.helperCalls ++ body.helperCalls
  | .var _ | .raw _ | .boolLit _ | .noneLit => #[]

/-- Structured free-variable query for statements. Function parameters and
    expression binders are respected; Python pattern binders live only in
    case bodies generated from distinct Lean fvars, so the queried rule
    counter cannot be shadowed by a case pattern. -/
partial def PyStmt.referencesVar : PyStmt → String → Bool
  | .skip, _ => false
  | .seq first second, name =>
      first.referencesVar name || second.referencesVar name
  | .assign _ value, name => value.referencesVar name
  | .ret value, name => value.referencesVar name
  | .raiseExc _ message, name =>
      (message.map (·.referencesVar name)).getD false
  | .raiseValue value, name => value.referencesVar name
  | .counterSet value, name => value.referencesVar name
  | .ifElse cond thenS elseS, name =>
      cond.referencesVar name || thenS.referencesVar name || elseS.referencesVar name
  | .matchCase scrut cases, name =>
      scrut.referencesVar name || cases.any fun (_, guard?, body) =>
        (guard?.map (·.referencesVar name)).getD false || body.referencesVar name
  | .funcDef _ params body, name =>
      !params.contains name && body.referencesVar name

/-- Collect helper calls from every structured statement position. -/
partial def PyStmt.helperCalls : PyStmt → Array Lean.Name
  | .skip => #[]
  | .seq first second => first.helperCalls ++ second.helperCalls
  | .assign _ value | .ret value | .raiseValue value | .counterSet value =>
      value.helperCalls
  | .raiseExc _ message => (message.map (·.helperCalls)).getD #[]
  | .ifElse cond thenS elseS =>
      cond.helperCalls ++ thenS.helperCalls ++ elseS.helperCalls
  | .matchCase scrut cases =>
      cases.foldl (fun acc (_, guard?, body) =>
        acc ++ (guard?.map (·.helperCalls)).getD #[] ++ body.helperCalls)
        scrut.helperCalls
  | .funcDef _ _ body => body.helperCalls

/-- Substitute a free variable through an expression with no nested Python
    binders.  Refusing lambda/comprehension/let bodies keeps this peephole
    capture-free without alpha-renaming; the caller retains lexical
    application whenever a scope barrier is present. -/
private partial def PyExpr.substituteBinderFree?
    (e : PyExpr) (target : String) (replacement : PyExpr) : Option PyExpr := do
  match e with
  | .var name => return if name == target then replacement else e
  | .raw _ | .boolLit _ | .noneLit => return e
  | .call fn args => return .call fn (← args.mapM (·.substituteBinderFree? target replacement))
  | .helperCall declName pythonName args =>
      return .helperCall declName pythonName
        (← args.mapM (·.substituteBinderFree? target replacement))
  | .inlineTemplate template args =>
      return .inlineTemplate template
        (← args.mapM (·.substituteBinderFree? target replacement))
  | .app fn args =>
      return .app (← fn.substituteBinderFree? target replacement)
        (← args.mapM (·.substituteBinderFree? target replacement))
  | .ctor name args =>
      return .ctor name (← args.mapM (·.substituteBinderFree? target replacement))
  | .ctorFields name fields args =>
      return .ctorFields name fields
        (← args.mapM (·.substituteBinderFree? target replacement))
  | .kwCall fn pos kwargs =>
      let kwargs ← kwargs.mapM fun (name, value) => do
        return (name, ← value.substituteBinderFree? target replacement)
      return .kwCall fn (← pos.mapM (·.substituteBinderFree? target replacement)) kwargs
  | .infix op lhs rhs =>
      return .infix op (← lhs.substituteBinderFree? target replacement)
        (← rhs.substituteBinderFree? target replacement)
  | .prefixOp op value =>
      return .prefixOp op (← value.substituteBinderFree? target replacement)
  | .methodCall receiver name args =>
      return .methodCall (← receiver.substituteBinderFree? target replacement) name
        (← args.mapM (·.substituteBinderFree? target replacement))
  | .proj value attr =>
      return .proj (← value.substituteBinderFree? target replacement) attr
  | .tuple parts =>
      return .tuple (← parts.mapM (·.substituteBinderFree? target replacement))
  | .list parts =>
      return .list (← parts.mapM (·.substituteBinderFree? target replacement))
  | .ternary cond thenE elseE =>
      return .ternary (← cond.substituteBinderFree? target replacement)
        (← thenE.substituteBinderFree? target replacement)
        (← elseE.substituteBinderFree? target replacement)
  | .isInstance value className =>
      return .isInstance (← value.substituteBinderFree? target replacement) className
  | .subscript value index =>
      return .subscript (← value.substituteBinderFree? target replacement)
        (← index.substituteBinderFree? target replacement)
  | .lambdaE _ _ | .comp _ _ _ _ _ | .letIn _ _ _ => none

/-- Apply one argument to a structured Python function. A single-argument
    binder-free lambda is beta-reduced in IR; expressions containing nested
    binders remain lexical applications so substitution cannot capture the
    argument's free variables. -/
def PyExpr.applyOne (fn arg : PyExpr) : PyExpr :=
  match fn with
  | .var name => .call name #[arg]
  | .helperCall declName pythonName args =>
      .helperCall declName pythonName (args.push arg)
  | .lambdaE #[param] body =>
      (body.substituteBinderFree? param arg).getD (.app fn #[arg])
  | _ => .app fn #[arg]

end PrivJail.Extractor.IR
