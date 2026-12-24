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

import PrivJail.Rules.NDArray.Impls.MetadataReshape
import PrivJail.Rules.NDArray.Proofs.FloatOps

noncomputable section

namespace PrivJail

/-! NDArray public metadata access and reshape proofs. -/
theorem shape2DFixedRecordParams?_some {v : PrivNDArray} {M : Nat}
    (h : shape2DFixedRecordParams? v = some M) :
    v.pshape = [.fixed M, .record] := by
  cases hps : v.pshape with
  | nil => simp [shape2DFixedRecordParams?, hps] at h
  | cons hd rest =>
      cases hd with
      | record => simp [shape2DFixedRecordParams?, hps] at h
      | fixed n =>
          cases rest with
          | nil => simp [shape2DFixedRecordParams?, hps] at h
          | cons hd' rest' =>
              cases hd' with
              | fixed _ => simp [shape2DFixedRecordParams?, hps] at h
              | record =>
                  cases rest' with
                  | cons _ _ => simp [shape2DFixedRecordParams?, hps] at h
                  | nil =>
                      simp [shape2DFixedRecordParams?, hps] at h
                      cases h; rfl

theorem shape2DFixedRecordParams?_eq_of_controlRel
    {v v' : PrivNDArray}
    (hc : ControlRel .privNDArray v v') :
    shape2DFixedRecordParams? v = shape2DFixedRecordParams? v' := by
  unfold shape2DFixedRecordParams?
  rw [hc.1]



def shape2DFixedRecordNDArrayRuleSound :
    RuleSoundness shape2DFixedRecordNDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [shape2DFixedRecordNDArrayImpl, RuleImpl]
    cases shape2DFixedRecordParams? (env.lookup .here) <;> rfl)
  control_sound := by
    intro env env' c ctx
    have hcounter : ∀ env c, (shape2DFixedRecordNDArrayImpl env c).2 = c := by
      intro env c
      dsimp only [shape2DFixedRecordNDArrayImpl, RuleImpl]
      cases shape2DFixedRecordParams? (env.lookup .here) <;> rfl
    refine ⟨by rw [hcounter env c, hcounter env' c], ?_⟩
    have hc := ctx.control.lookup .here
    have hPeq := shape2DFixedRecordParams?_eq_of_controlRel hc
    dsimp only [shape2DFixedRecordNDArrayImpl, RuleImpl, ResultControlRel]
    cases hP : shape2DFixedRecordParams? (env.lookup .here) with
    | none =>
        rw [hPeq] at hP; rw [hP]
    | some M =>
        have hP' : shape2DFixedRecordParams? (env'.lookup .here) = some M := hPeq ▸ hP
        rw [hP']
        exact ⟨rfl, hc.2.2.2.1⟩
  metadata_sound := fun _ _ => ⟨trivial, trivial⟩
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ _hctrl_out
    dsimp only [shape2DFixedRecordNDArrayImpl, RuleImpl] at happly₁ happly₂
    cases hP : shape2DFixedRecordParams? (env.lookup .here) with
    | none => rw [hP] at happly₁; simp at happly₁
    | some M =>
        have hPeq := shape2DFixedRecordParams?_eq_of_controlRel (hinv.control.lookup .here)
        have hP' : shape2DFixedRecordParams? (env'.lookup .here) = some M := hPeq ▸ hP
        rw [hP] at happly₁; rw [hP'] at happly₂
        simp only [Prod.mk.injEq] at happly₁ happly₂
        obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
        cases hw; cases hw'
        obtain ⟨hb, hdist⟩ := hinv.bound.boundRel .here
        have hPS  : (env.lookup  .here).pshape = [.fixed M, .record] :=
          shape2DFixedRecordParams?_some hP
        have hPS' : (env'.lookup .here).pshape = [.fixed M, .record] :=
          shape2DFixedRecordParams?_some hP'
        have hlen_records :
            (RawNDArrayValue.recordsAlongBottom [.fixed M, .record]
              (env.lookup .here).value).length =
              (env.lookup .here).records.length := by
          have h :=
            PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
              (env.lookup .here)
          rw [hPS] at h
          rw [h, List.length_map]
        have hlen_records' :
            (RawNDArrayValue.recordsAlongBottom [.fixed M, .record]
              (env'.lookup .here).value).length =
              (env'.lookup .here).records.length := by
          have h :=
            PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
              (env'.lookup .here)
          rw [hPS'] at h
          rw [h, List.length_map]
        refine ⟨trivial, ?_⟩
        refine ⟨hb, ?_⟩
        -- Convert the rule body's `value.shape[1]?.getD 0` form back to
        -- `(value.recordsAlongBottom [.fixed M, .record]).length` so
        -- the existing LCS-distance bound applies.  The conversion is
        -- local to the proof; the rule implementation itself stays in the
        -- extractor-friendly shape form.
        show Metric.nat.dist
            (((env.lookup .here).value.shape[1]?).getD 0)
            (((env'.lookup .here).value.shape[1]?).getD 0)
            ≤ (env.lookup .here).bound
        rw [← RawNDArrayValue.recordsAlongBottom_length_fixed_record M
              (env.lookup .here).value,
            ← RawNDArrayValue.recordsAlongBottom_length_fixed_record M
              (env'.lookup .here).value,
            hlen_records, hlen_records']
        exact Nat.le_trans (length_dist_le_lcsDist _ _) hdist
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def ndArrayBoundRuleSound :
    RuleSoundness ndArrayBoundImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := by
    intro env env' c ctx
    exact ⟨rfl, PrivNDArray.ControlRel.bound_eq (ctx.control.lookup .here)⟩
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    -- Output type is `.pub Nat`; strict `BoundRel (.pub _) _ _` is `True`.
    intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def ndArrayPShapeRuleSound :
    RuleSoundness ndArrayPShapeImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := by
    intro env env' c ctx
    exact ⟨rfl, PrivNDArray.ControlRel.pshape_eq (ctx.control.lookup .here)⟩
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def ndArrayAlignRuleSound :
    RuleSoundness ndArrayAlignImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := by
    intro env env' c ctx
    exact ⟨rfl, PrivNDArray.ControlRel.align_eq (ctx.control.lookup .here)⟩
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def ndArrayDomainRuleSound :
    RuleSoundness ndArrayDomainImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := by
    intro env env' c ctx
    exact ⟨rfl, PrivNDArray.ControlRel.domain_eq (ctx.control.lookup .here)⟩
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def ndArrayMaxRecordsRuleSound :
    RuleSoundness ndArrayMaxRecordsImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := by
    intro env env' c ctx
    exact ⟨rfl, PrivNDArray.ControlRel.maxRecords_eq (ctx.control.lookup .here)⟩
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def ndArrayPublicShapeRuleSound :
    RuleSoundness ndArrayPublicShapeImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := by
    intro env env' c ctx
    refine ⟨rfl, ?_⟩
    obtain ⟨hps, _, _, _, _⟩ := ctx.control.lookup .here
    -- pshape equality across runs ⇒ the per-axis map agrees.
    dsimp only [ndArrayPublicShapeImpl, RuleImpl, ResultControlRel,
                ControlRel]
    rw [hps]
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    -- Output type is `.pub _`; strict `BoundRel (.pub _) _ _` is `True`.
    intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

theorem recordAxisIdxFlat_eq_recordAxisIdx (ps : PrivShape) :
    recordAxisIdxFlat ps = recordAxisIdx ps := by
  induction ps with
  | nil => rfl
  | cons d rest ih =>
    cases d with
    | record =>
      unfold recordAxisIdxFlat
      rw [List.findIdx?_cons]
      rfl
    | fixed n =>
      unfold recordAxisIdxFlat
      rw [List.findIdx?_cons]
      show (if (false : Bool) = true then some 0
            else Option.map (· + 1)
              (rest.findIdx? (fun d => match d with | .record => true | _ => false))) =
            (recordAxisIdx rest).map (· + 1)
      rw [if_neg (by decide)]
      show Option.map (· + 1) (recordAxisIdxFlat rest) =
            (recordAxisIdx rest).map (· + 1)
      rw [ih]

def ndArrayRecordAxisSizeRuleSound :
    RuleSoundness ndArrayRecordAxisSizeImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [ndArrayRecordAxisSizeImpl, RuleImpl]
    split <;> rfl)
  control_sound := by
    intro env env' c ctx
    have hcounter : ∀ env c, (ndArrayRecordAxisSizeImpl env c).2 = c := by
      intro env c
      dsimp only [ndArrayRecordAxisSizeImpl, RuleImpl]
      split <;> rfl
    refine ⟨by rw [hcounter env c, hcounter env' c], ?_⟩
    obtain ⟨hps, halgn, _, hbnd, _⟩ := ctx.control.lookup .here
    dsimp only [ndArrayRecordAxisSizeImpl, RuleImpl]
    rw [hps]
    cases hRA : recordAxisIdxFlat (env'.lookup .here).pshape with
    | none =>
        simp [ResultControlRel]
    | some idx =>
        -- Both runs produce `.ok ⟨⟨n, bound⟩, align, 1⟩`;
        -- `ControlRel .privDimInt` is `bound = bound' ∧ align = align' ∧ scale = scale'`.
        simp [ResultControlRel, ControlRel, hbnd, halgn]
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ _hctrl_out
    obtain ⟨hps, halgn, _, hbnd_eq, _⟩ := hinv.control.lookup .here
    dsimp only [ndArrayRecordAxisSizeImpl, RuleImpl] at happly₁ happly₂
    cases hRA : recordAxisIdxFlat (env.lookup .here).pshape with
    | none =>
        rw [hRA] at happly₁; simp at happly₁
    | some idx =>
        have hRA' : recordAxisIdxFlat (env'.lookup .here).pshape = some idx := hps ▸ hRA
        rw [hRA] at happly₁; rw [hRA'] at happly₂
        simp only [Prod.mk.injEq] at happly₁ happly₂
        obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
        cases hw; cases hw'
        obtain ⟨hb, hdist⟩ := hinv.bound.boundRel .here
        -- Output BoundRel is `PrivInt.BoundRel base base' ∧ align = align' ∧ scale = scale'`.
        refine ⟨⟨hb, ?_⟩, halgn, rfl⟩
        -- Goal: Metric.int.dist (Int.ofNat n) (Int.ofNat n') ≤ v.bound
        -- where n = (v.value.shape[idx]?).getD 0 etc.
        --
        -- Step 1: bridge `value.shape[idx]?.getD 0` to
        -- `(value.recordsAlongBottom pshape).length` via the new
        -- general lemma, leveraging `shapeValid` from `ctx.valid`.
        have hRecIdx  : recordAxisIdx (env.lookup .here).pshape  = some idx := by
          rw [← recordAxisIdxFlat_eq_recordAxisIdx]; exact hRA
        have hRecIdx' : recordAxisIdx (env'.lookup .here).pshape = some idx := by
          rw [← recordAxisIdxFlat_eq_recordAxisIdx]; exact hRA'
        have hsh  : shapeValid (env.lookup .here).pshape  (env.lookup .here).value.shape :=
          ((hinv.valid.metadata (ty := .privNDArray) .here).shape).2.1
        have hsh' : shapeValid (env'.lookup .here).pshape (env'.lookup .here).value.shape :=
          ((hinv.valid'.metadata (ty := .privNDArray) .here).shape).2.1
        have hlen :
            ((env.lookup .here).value.recordsAlongBottom (env.lookup .here).pshape).length
              = ((env.lookup .here).value.shape[idx]?).getD 0 := by
          rw [RawNDArrayValue.recordsAlongBottom_length_eq_shape_at_recordAxisIdx
                  _ _ hsh, hRecIdx]; simp
        have hlen' :
            ((env'.lookup .here).value.recordsAlongBottom (env'.lookup .here).pshape).length
              = ((env'.lookup .here).value.shape[idx]?).getD 0 := by
          rw [RawNDArrayValue.recordsAlongBottom_length_eq_shape_at_recordAxisIdx
                  _ _ hsh', hRecIdx']; simp
        have hrecords_len :
            (env.lookup .here).records.length =
              ((env.lookup .here).value.shape[idx]?).getD 0 := by
          have hbridge :
              ((env.lookup .here).value.recordsAlongBottom
                (env.lookup .here).pshape).length =
                (env.lookup .here).records.length := by
            have h :=
              PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
                (env.lookup .here)
            rw [h, List.length_map]
          exact hbridge.symm.trans hlen
        have hrecords_len' :
            (env'.lookup .here).records.length =
              ((env'.lookup .here).value.shape[idx]?).getD 0 := by
          have hbridge :
              ((env'.lookup .here).value.recordsAlongBottom
                (env'.lookup .here).pshape).length =
                (env'.lookup .here).records.length := by
            have h :=
              PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
                (env'.lookup .here)
            rw [h, List.length_map]
          exact hbridge.symm.trans hlen'
        -- Step 2: lcsDist on storage-dispatched records bounds the length dist.
        have hlen_dist :
            Metric.nat.dist
              (((env.lookup .here).value.shape[idx]?).getD 0)
              (((env'.lookup .here).value.shape[idx]?).getD 0)
              ≤ (env.lookup .here).bound := by
          rw [← hrecords_len, ← hrecords_len']
          exact Nat.le_trans (length_dist_le_lcsDist _ _) hdist
        -- Step 3: Int.ofNat is Metric.nat → Metric.int isometry on ℕ.
        show Metric.int.dist
              (Int.ofNat (((env.lookup .here).value.shape[idx]?).getD 0))
              (Int.ofNat (((env'.lookup .here).value.shape[idx]?).getD 0))
              ≤ (env.lookup .here).bound
        -- Same `ofNat → Int` distance step used by `natToIntRule`.
        set a := (((env.lookup .here).value.shape[idx]?).getD 0)
        set b := (((env'.lookup .here).value.shape[idx]?).getD 0)
        dsimp [Metric.int, Metric.nat] at hlen_dist ⊢
        by_cases h : (a : ℕ) ≥ b
        · rw [show ((a : ℤ) - (b : ℤ)) = ((a - b : ℕ) : ℤ) from by
              rw [Int.ofNat_sub h]]
          simp; simpa [h] using hlen_dist
        · rw [show ((a : ℤ) - (b : ℤ)) = -(((b : ℤ)) - (a : ℤ)) from by omega,
              Int.natAbs_neg,
              show ((b : ℤ) - (a : ℤ)) = ((b - a : ℕ) : ℤ) from by
                rw [Int.ofNat_sub (Nat.le_of_not_ge h)]]
          simp; simpa [h] using hlen_dist
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

/-- Congruence: equal inputs give equal outputs. Named for readability
    in `control_sound`. -/
theorem reshapeInferSuffix_congr {per per' : ℕ} {dims dims' : List ℤ}
    (hp : per = per') (hd : dims = dims') :
    reshapeInferSuffix per dims = reshapeInferSuffix per' dims' := by
  rw [hp, hd]

/-- Per-record size is metadata-invariant under `PrivNDArray.ControlRel`
    when the input has the `.record :: t` pshape pattern (i.e. the
    reshape rule's success arm). -/
private theorem ndArrayPerRecordSize_eq_of_control_record_head
    {v v' : PrivNDArray} {t : PrivShape}
    (hctrl : PrivNDArray.ControlRel v v')
    (hvalid : PrivNDArray.MetadataValid v)
    (hvalid' : PrivNDArray.MetadataValid v')
    (hp : v.pshape = .record :: t) :
    ndArrayPerRecordSize v = ndArrayPerRecordSize v' := by
  obtain ⟨hps, _, _, _, _⟩ := hctrl
  have hp' : v'.pshape = .record :: t := hps ▸ hp
  have hsh : shapeValid v.pshape v.value.shape := hvalid.shape.2.1
  have hsh' : shapeValid v'.pshape v'.value.shape := hvalid'.shape.2.1
  have hone : hasOneRecordAxis v.pshape := hvalid.shape.2.2.1
  have hone_t : t.all (· matches .fixed _) := by
    rw [hp] at hone; exact hone
  rw [hp] at hsh
  rw [hp'] at hsh'
  unfold ndArrayPerRecordSize
  cases hshc : v.value.shape with
  | nil => rw [hshc] at hsh; simp [shapeValid] at hsh
  | cons _ tail_v =>
      cases hshc' : v'.value.shape with
      | nil => rw [hshc'] at hsh'; simp [shapeValid] at hsh'
      | cons _ tail_v' =>
          rw [hshc] at hsh
          rw [hshc'] at hsh'
          have htail : shapeValid t tail_v := hsh
          have htail' : shapeValid t tail_v' := hsh'
          have heq : tail_v = tail_v' :=
            shapeValid_all_fixed_eq t hone_t htail htail'
          simp [RawNDArrayValue.shapeTailNatProd, hshc, hshc', heq]

/-- Decompose a one-record-axis pshape + matching shape into
    `(preIn, postIn, B)` such that the pshape equals
    `mkGeneralPShape preIn postIn` and the shape equals
    `preIn ++ B :: postIn`. PSigma form so we can destructure in
    Type-context (`ReshapeGeneralCtx` builder). Proven by induction
    on the pshape. -/
private def decompose_one_record_axis :
    ∀ {ps : PrivShape} {sh : List ℕ},
      hasOneRecordAxis ps → shapeValid ps sh →
      Σ' (preIn : List ℕ) (postIn : List ℕ) (B : ℕ),
        ps = mkGeneralPShape preIn postIn ∧
        sh = preIn ++ B :: postIn
  | [], _, hone, _ => (hone.elim : _)
  | .record :: rest, sh, hone, hsh => by
      have hall : rest.all (· matches .fixed _) := hone
      cases sh with
      | nil => exact hsh.elim
      | cons B restSh =>
          have htail : shapeValid rest restSh := hsh
          have hrest_eq : rest = restSh.map .fixed :=
            shapeValid_all_fixed_eq_map_fixed hall htail
          refine ⟨[], restSh, B, ?_, ?_⟩
          · show PrivDim.record :: rest = mkGeneralPShape [] restSh
            unfold mkGeneralPShape
            simp [hrest_eq]
          · rfl
  | .fixed n :: rest, sh, hone, hsh => by
      cases sh with
      | nil => exact hsh.elim
      | cons n' restSh =>
          obtain ⟨hn, hrest⟩ : n = n' ∧ shapeValid rest restSh := hsh
          have hone' : hasOneRecordAxis rest := hone
          obtain ⟨preIn', postIn', B, hps_eq, hsh_eq⟩ :=
            decompose_one_record_axis hone' hrest
          refine ⟨n :: preIn', postIn', B, ?_, ?_⟩
          · show PrivDim.fixed n :: rest =
              mkGeneralPShape (n :: preIn') postIn'
            unfold mkGeneralPShape
            simp [hps_eq]
            rfl
          · show n' :: restSh = (n :: preIn') ++ B :: postIn'
            rw [← hn]
            show n :: restSh = n :: (preIn' ++ B :: postIn')
            rw [hsh_eq]

/-- Bundled success-arm preamble for `reshapeNDArrayGeneralImpl`.
    This is the general-record-axis version of `ReshapeHeadCtx`. The
    input is decomposed as `preIn ++ B :: postIn` with input pshape
    `mkGeneralPShape preIn postIn`. The output struct uses the same
    `B` and the user-supplied `pre` / `post`. -/
private structure ReshapeGeneralCtx
    (env : Env [.privNDArray, .list (.pub ℕ), .privDimInt, .list (.pub ℕ)])
    (w : PrivNDArray) where
  preIn : List ℕ
  postIn : List ℕ
  B : ℕ
  hshape : (env.lookup .here).value.shape = preIn ++ B :: postIn
  hpshape : (env.lookup .here).pshape =
    mkGeneralPShape preIn postIn
  h_pre : preIn.natProd =
    (env.lookup (.there .here) : List ℕ).natProd
  h_post : postIn.natProd =
    (env.lookup (.there (.there (.there .here))) : List ℕ).natProd
  hw : w = {
    storage := (env.lookup .here).storage.reshape
      ((env.lookup (.there .here) : List ℕ) ++
        B :: (env.lookup (.there (.there (.there .here))) : List ℕ)),
    pshape := mkGeneralPShape (env.lookup (.there .here))
      (env.lookup (.there (.there (.there .here)))),
    align := (env.lookup .here).align,
    bound := (env.lookup .here).bound,
    domain := (env.lookup .here).domain,
    maxRecords := (env.lookup .here).maxRecords }

/-- `recordAxisIdxFlat` for `mkGeneralPShape pre post` returns
    `some pre.length` — the record axis sits right after `pre`. -/
private theorem recordAxisIdxFlat_mkGeneralPShape (pre post : List ℕ) :
    recordAxisIdxFlat (mkGeneralPShape pre post) = some pre.length := by
  unfold mkGeneralPShape recordAxisIdxFlat
  induction pre with
  | nil =>
      simp only [List.map_nil, List.nil_append, List.length_nil]
      rw [List.findIdx?_cons]
      rfl
  | cons _ rest ih =>
      simp only [List.map_cons, List.cons_append]
      rw [List.findIdx?_cons]
      show (if (false : Bool) = true then some 0
            else Option.map (· + 1) (List.findIdx? _ _)) =
        some (rest.length + 1)
      rw [if_neg (by decide)]
      show Option.map (· + 1) (List.findIdx? _ (rest.map _ ++ _)) = some (rest.length + 1)
      exact congrArg (Option.map (· + 1)) ih

/-- Inversion theorem for `reshapeNDArrayGeneralImpl`. -/
private def reshapeNDArray_general_ok_ctx
    {env : Env [.privNDArray, .list (.pub ℕ), .privDimInt, .list (.pub ℕ)]}
    {w : PrivNDArray} {c c' : ℕ}
    (envVal : EnvMetadataValid env)
    (h : reshapeNDArrayGeneralImpl env c = (.ok w, c')) :
    ReshapeGeneralCtx env w := by
  dsimp only [reshapeNDArrayGeneralImpl, RuleImpl] at h
  have hvmeta := envVal.metadata (ty := .privNDArray) .here
  obtain ⟨_hva, hsh, hone, _hdtype⟩ := hvmeta.shape
  by_cases h_align :
      (env.lookup (.there (.there .here))).align = (env.lookup .here).align
  · rw [dif_pos h_align] at h
    by_cases h_scale : (env.lookup (.there (.there .here))).scale = 1
    · rw [dif_pos h_scale] at h
      by_cases h_pre :
          (env.lookup (.there .here) : List ℕ).natProd =
            ((env.lookup .here).value.shape.take
              ((recordAxisIdxFlat (env.lookup .here).pshape).getD 0)).natProd
      · rw [dif_pos h_pre] at h
        by_cases h_post :
            (env.lookup (.there (.there (.there .here))) : List ℕ).natProd =
              ((env.lookup .here).value.shape.drop
                ((recordAxisIdxFlat (env.lookup .here).pshape).getD 0 + 1)).natProd
        · rw [dif_pos h_post] at h
          obtain ⟨preIn, postIn, B, hps_eq, hsh_eq⟩ :=
            decompose_one_record_axis hone hsh
          have h_ok : Result.ok _ = (Result.ok w :
              Result PrivJailError PrivNDArray) := congrArg Prod.fst h
          have hw : _ = w := Result.ok.inj h_ok
          -- recAxisIdx = preIn.length via decompose + idxFlat_mkGeneralPShape
          have hidx : recordAxisIdxFlat (env.lookup .here).pshape = some preIn.length := by
            rw [hps_eq, recordAxisIdxFlat_mkGeneralPShape]
          -- shape.take preIn.length = preIn (since shape = preIn ++ B :: postIn)
          have htake : (env.lookup .here).value.shape.take preIn.length = preIn := by
            rw [hsh_eq]; exact List.take_left
          -- shape.drop (preIn.length + 1) = postIn
          have hdrop : (env.lookup .here).value.shape.drop (preIn.length + 1) = postIn := by
            rw [hsh_eq]
            show ((preIn ++ B :: postIn).drop (preIn.length + 1)) = postIn
            rw [show preIn ++ B :: postIn = (preIn ++ [B]) ++ postIn from by simp,
                show preIn.length + 1 = (preIn ++ [B]).length from by simp,
                List.drop_left]
          -- Bridge h_pre / h_post to ctx fields.
          have hpre_eq : preIn.natProd =
              (env.lookup (.there .here) : List ℕ).natProd := by
            rw [h_pre, hidx]; show preIn.natProd =
              ((env.lookup .here).value.shape.take preIn.length).natProd
            rw [htake]
          have hpost_eq : postIn.natProd =
              (env.lookup (.there (.there (.there .here))) : List ℕ).natProd := by
            rw [h_post, hidx]; show postIn.natProd =
              ((env.lookup .here).value.shape.drop (preIn.length + 1)).natProd
            rw [hdrop]
          -- Bridge `ndArrayInputRecordAxisCount v = B` via decomposition.
          have hrac : reshapeNDArrayGeneralImpl.ndArrayInputRecordAxisCount
              (env.lookup .here) = B := by
            unfold reshapeNDArrayGeneralImpl.ndArrayInputRecordAxisCount
            rw [hidx, hsh_eq]
            show ((preIn ++ B :: postIn)[preIn.length]?).getD 0 = B
            rw [List.getElem?_append_right (Nat.le_refl _)]
            simp
          refine
            { preIn := preIn, postIn := postIn, B := B,
              hshape := hsh_eq,
              hpshape := hps_eq,
              h_pre := hpre_eq,
              h_post := hpost_eq,
              hw := ?_ }
          rw [← hw, hrac]
        · rw [dif_neg h_post] at h; simp at h
      · rw [dif_neg h_pre] at h; simp at h
    · rw [dif_neg h_scale] at h; simp at h
  · rw [dif_neg h_align] at h; simp at h

/-! ### `reshapeNDArrayRule` sound proof helpers -/

private theorem foldr_mul_eq_natProd (l : List ℕ) :
    l.foldr (· * ·) 1 = l.natProd := by
  induction l with
  | nil => rfl
  | cons _ t ih => simp [List.natProd, ih]

private theorem shapeValid_fixed_map_id : ∀ l : List ℕ,
    shapeValid (l.map PrivDim.fixed) l
  | [] => trivial
  | _ :: rest => ⟨rfl, shapeValid_fixed_map_id rest⟩

private theorem hasOneRecordAxis_record_fixed_map : ∀ l : List ℕ,
    hasOneRecordAxis (PrivDim.record :: l.map PrivDim.fixed) := by
  intro l
  change (l.map PrivDim.fixed).all (· matches .fixed _) = true
  induction l with
  | nil => rfl
  | cons _ rest ih => simp [List.all_cons, ih]

/-- `List.map PrivDim.fixed` is injective on the Nat list. -/
private theorem map_fixed_inj {xs ys : List ℕ}
    (h : xs.map PrivDim.fixed = ys.map PrivDim.fixed) : xs = ys := by
  induction xs generalizing ys with
  | nil => cases ys with
    | nil => rfl
    | cons _ _ => simp at h
  | cons x xs ih =>
    cases ys with
    | nil => simp at h
    | cons y ys =>
      simp only [List.map_cons, List.cons.injEq] at h
      obtain ⟨hxy, htail⟩ := h
      injection hxy with hxy
      cases hxy
      exact congrArg (List.cons x) (ih htail)

/-- Bundled success-arm preamble for `reshapeNDArrayImpl`.

    Carries the resolved Nat `suffix` from `reshapeInferSuffix`, plus
    the inference equation. Downstream sound proofs only ever see
    `ctx.suffix`, never the raw Int input. -/
private structure ReshapeHeadCtx
    (env : Env [.privNDArray, .privDimInt, .list (.pub ℤ)])
    (w : PrivNDArray) where
  B : ℕ
  oldSuffix : List ℕ
  suffix : List ℕ
  hshape : (env.lookup .here).value.shape = B :: oldSuffix
  hpshape : (env.lookup .here).pshape =
    .record :: oldSuffix.map PrivDim.fixed
  hinfer : reshapeInferSuffix
    (ndArrayPerRecordSize (env.lookup .here))
    (env.lookup (.there (.there .here)) : List ℤ) = some suffix
  hprod : oldSuffix.natProd = suffix.natProd
  hw : w = {
    storage := (env.lookup .here).storage.reshape (B :: suffix),
    pshape := .record :: suffix.map PrivDim.fixed,
    align := (env.lookup .here).align,
    bound := (env.lookup .here).bound,
    domain := (env.lookup .here).domain,
    maxRecords := (env.lookup .here).maxRecords }

/-- Inversion: any success result of `reshapeNDArrayImpl` builds a
    `ReshapeHeadCtx`. The success path goes through
    `pshape = .record :: t` and then
    `reshapeInferSuffix = some suffix`. -/
private def reshapeNDArray_ok_ctx
    {env : Env [.privNDArray, .privDimInt, .list (.pub ℤ)]}
    {w : PrivNDArray} {c c' : ℕ}
    (envVal : EnvMetadataValid env)
    (h : reshapeNDArrayImpl env c = (.ok w, c')) :
    ReshapeHeadCtx env w := by
  dsimp only [reshapeNDArrayImpl, RuleImpl] at h
  have hvmeta := envVal.metadata (ty := .privNDArray) .here
  obtain ⟨_hva, hsh, hone, _hdtype⟩ := hvmeta.shape
  by_cases h_align :
      (env.lookup (.there .here)).align = (env.lookup .here).align
  · rw [dif_pos h_align] at h
    by_cases h_scale : (env.lookup (.there .here)).scale = 1
    · rw [dif_pos h_scale] at h
      cases hp : (env.lookup .here).pshape with
      | nil => rw [hp] at h; simp at h
      | cons hh t =>
          cases hh with
          | record =>
              rw [hp] at h
              -- After `.record :: _` match, split on `reshapeInferSuffix`.
              cases hinf : reshapeInferSuffix
                  (ndArrayPerRecordSize (env.lookup .here))
                  (env.lookup (.there (.there .here)) : List ℤ) with
              | none => rw [hinf] at h; simp at h
              | some suffix =>
                  rw [hinf] at h
                  dsimp only at h
                  by_cases h_size :
                      suffix.natProd =
                        ndArrayPerRecordSize (env.lookup .here)
                  · rw [dif_pos h_size] at h
                    rw [hp] at hsh hone
                    cases hshc : (env.lookup .here).value.shape with
                    | nil => rw [hshc] at hsh; simp [shapeValid] at hsh
                    | cons B oldSuffix =>
                        rw [hshc] at hsh
                        have htail : shapeValid t oldSuffix := hsh
                        have hone_t : t.all (· matches .fixed _) := hone
                        have ht_eq : t = oldSuffix.map PrivDim.fixed :=
                          shapeValid_all_fixed_eq_map_fixed hone_t htail
                        have hprs : ndArrayPerRecordSize (env.lookup .here) = oldSuffix.natProd := by
                          unfold ndArrayPerRecordSize
                          simp [RawNDArrayValue.shapeTailNatProd, hshc]
                        have hprod : oldSuffix.natProd = suffix.natProd := by
                          rw [← hprs, ← h_size]
                        have hhead : (env.lookup .here).value.shapeAtGetD 0 = B := by
                          simp [RawNDArrayValue.shapeAtGetD, hshc]
                        rw [hhead] at h
                        refine
                          { B := B, oldSuffix := oldSuffix,
                            suffix := suffix,
                            hshape := hshc,
                            hpshape := by rw [hp, ht_eq],
                            hinfer := hinf,
                            hprod := hprod,
                            hw := ?_ }
                        have h_ok : Result.ok _ = (Result.ok w :
                            Result PrivJailError PrivNDArray) := congrArg Prod.fst h
                        exact (Result.ok.inj h_ok).symm
                  · rw [dif_neg h_size] at h; simp at h
          | fixed _ => rw [hp] at h; simp at h
    · rw [dif_neg h_scale] at h; simp at h
  · rw [dif_neg h_align] at h; simp at h

/-- Both runs share the same resolved Nat suffix when both succeed.

    Derives `ctx.suffix = ctx'.suffix` from:
    1. `ctx.hpshape` + ControlRel pshape equality → `oldSuffix = oldSuffix'`
    2. `oldSuffix` equality + `hshape` → per-record-size equality
    3. `reshapeInferSuffix_congr` + `ctx.hinfer` + `ctx'.hinfer` → suffix equality. -/
private theorem reshape_ctx_suffix_eq
    {env env' : Env [.privNDArray, .privDimInt, .list (.pub ℤ)]}
    {w w' : PrivNDArray}
    (hctrl : EnvControlRel env env')
    (ctx : ReshapeHeadCtx env w) (ctx' : ReshapeHeadCtx env' w') :
    ctx.suffix = ctx'.suffix := by
  obtain ⟨hps, _, _, _, _⟩ := hctrl.lookup .here
  -- hpshape equality + map_fixed_inj → oldSuffix equality
  have hp_eq : (env.lookup .here).pshape = (env'.lookup .here).pshape := hps
  have hpp : (.record :: ctx.oldSuffix.map PrivDim.fixed : PrivShape) =
             .record :: ctx'.oldSuffix.map PrivDim.fixed := by
    rw [← ctx.hpshape, ← ctx'.hpshape]; exact hp_eq
  have hOld_eq : ctx.oldSuffix = ctx'.oldSuffix := by
    have : ctx.oldSuffix.map PrivDim.fixed = ctx'.oldSuffix.map PrivDim.fixed := by
      injection hpp
    exact map_fixed_inj this
  -- per_record_size equality from oldSuffix equality + hshape
  have hprs : ndArrayPerRecordSize (env.lookup .here)
            = ndArrayPerRecordSize (env'.lookup .here) := by
    unfold ndArrayPerRecordSize
    simp [RawNDArrayValue.shapeTailNatProd, ctx.hshape, ctx'.hshape, hOld_eq]
  -- Input dims equality from List ℤ ControlRel
  have hdims : (env.lookup (.there (.there .here)) : List ℤ) =
      env'.lookup (.there (.there .here)) := by
    have h : List.Forall₂ (· = ·) (env.lookup (.there (.there .here)) : List ℤ)
        (env'.lookup (.there (.there .here))) := hctrl.lookup (.there (.there .here))
    generalize (env.lookup (.there (.there .here)) : List ℤ) = L at h
    generalize (env'.lookup (.there (.there .here)) : List ℤ) = R at h
    induction h with
    | nil => rfl
    | cons hh _ ih => rw [hh, ih]
  -- Congruence of inference → equal `some` payloads
  have h1 := ctx.hinfer
  have h2 := ctx'.hinfer
  rw [reshapeInferSuffix_congr hprs hdims] at h1
  rw [h1] at h2
  exact Option.some.inj h2

def reshapeNDArrayRuleSound :
    RuleSoundness reshapeNDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [reshapeNDArrayImpl, RuleImpl]
    -- All branches preserve `c` (nested `match` + `if-then-else`).
    )
  control_sound := by
    intro env env' c ctx
    have hcounter : ∀ env c, (reshapeNDArrayImpl env c).2 = c := by
      intro env c
      dsimp only [reshapeNDArrayImpl, RuleImpl]
    refine ⟨(hcounter env c).trans (hcounter env' c).symm, ?_⟩
    have hctrl_cs := ctx.control
    obtain ⟨hps, ha, hd, hb, hmr, hstorage⟩ := hctrl_cs.lookup .here
    obtain ⟨_hbnd_d, halgn_d, hsc_d⟩ : ControlRel .privDimInt
        (env.lookup (.there .here)) (env'.lookup (.there .here)) :=
      hctrl_cs.lookup (.there .here)
    -- The input suffix list is `List ℤ` because Python reshape accepts
    -- `-1` inference.
    have hdims : (env.lookup (.there (.there .here)) : List ℤ) =
        env'.lookup (.there (.there .here)) := by
      have h : List.Forall₂ (· = ·) (env.lookup (.there (.there .here)) : List ℤ)
          (env'.lookup (.there (.there .here))) :=
        hctrl_cs.lookup (.there (.there .here))
      generalize (env.lookup (.there (.there .here)) : List ℤ) = L at h
      generalize (env'.lookup (.there (.there .here)) : List ℤ) = R at h
      induction h with
      | nil => rfl
      | cons hh _ ih => rw [hh, ih]
    show ResultControlRel _ (reshapeNDArrayImpl env c).1 (reshapeNDArrayImpl env' c).1
    dsimp only [reshapeNDArrayImpl, RuleImpl]
    have halgn_iff : ((env.lookup (.there .here)).align = (env.lookup .here).align)
        ↔ ((env'.lookup (.there .here)).align = (env'.lookup .here).align) := by
      rw [halgn_d, ha]
    by_cases h_align : (env.lookup (.there .here)).align = (env.lookup .here).align
    · rw [dif_pos h_align, dif_pos (halgn_iff.mp h_align)]
      have hsc_iff : ((env.lookup (.there .here)).scale = 1)
          ↔ ((env'.lookup (.there .here)).scale = 1) := by
        rw [hsc_d]
      by_cases h_scale : (env.lookup (.there .here)).scale = 1
      · rw [dif_pos h_scale, dif_pos (hsc_iff.mp h_scale)]
        rw [hps]
        cases hp : (env'.lookup .here).pshape with
        | nil => simp [ResultControlRel]
        | cons hh t =>
            cases hh with
            | record =>
                -- The inferSuffix split lives inside the `.record :: _`
                -- arm. Use the extracted lemma to show per-record-size
                -- equality, then `_congr` to transport inferSuffix
                -- outcomes.
                have hp_env : (env.lookup .here).pshape = .record :: t :=
                  hps.trans hp
                have hprs_eq :=
                  ndArrayPerRecordSize_eq_of_control_record_head
                    (hctrl_cs.lookup .here)
                    (ctx.valid.metadata (ty := .privNDArray) .here)
                    (ctx.valid'.metadata (ty := .privNDArray) .here)
                    hp_env
                have hinf_eq := reshapeInferSuffix_congr hprs_eq hdims
                cases hinf : reshapeInferSuffix
                    (ndArrayPerRecordSize (env.lookup .here))
                    (env.lookup (.there (.there .here)) : List ℤ) with
                | none =>
                    have hinf' : reshapeInferSuffix
                        (ndArrayPerRecordSize (env'.lookup .here))
                        (env'.lookup (.there (.there .here)) : List ℤ) = none := by
                      rw [← hinf_eq]; exact hinf
                    rw [hinf']
                    simp [ResultControlRel]
                | some suffix =>
                    have hinf' : reshapeInferSuffix
                        (ndArrayPerRecordSize (env'.lookup .here))
                        (env'.lookup (.there (.there .here)) : List ℤ) = some suffix := by
                      rw [← hinf_eq]; exact hinf
                    rw [hinf']
                    dsimp only
                    by_cases h_size : suffix.natProd =
                        ndArrayPerRecordSize (env.lookup .here)
                    · rw [dif_pos h_size, dif_pos (h_size.trans hprs_eq)]
                      refine ⟨rfl, ha, hd, hb, hmr,
                        PrivNDArrayStorage.reshape_controlRel _ _ hstorage⟩
                    · rw [dif_neg h_size]
                      rw [dif_neg (fun h => h_size (h.trans hprs_eq.symm))]
                      simp [ResultControlRel]
            | fixed _ => simp [ResultControlRel]
      · rw [dif_neg h_scale, dif_neg (by rwa [← hsc_iff])]
        simp [ResultControlRel]
    · rw [dif_neg h_align, dif_neg (by rwa [← halgn_iff])]
      simp [ResultControlRel]
  metadata_sound := by
    intro env w c c' envVal happly
    obtain ctx := reshapeNDArray_ok_ctx envVal happly
    rw [ctx.hw]
    refine ⟨⟨?_, ?_, ?_, ?_⟩, ?_, ?_, ?_⟩
    · -- Valid
      have hva : (env.lookup .here).value.Valid :=
        ((envVal.metadata (ty := .privNDArray) .here).shape).1
      have hreshape := PrivNDArrayStorage.reshape_value
        (env.lookup .here).storage (ctx.B :: ctx.suffix)
      change ((env.lookup .here).storage.reshape (ctx.B :: ctx.suffix)).value.Valid
      rw [hreshape]
      apply RawNDArrayValue.reshape_valid hva
      rw [ctx.hshape]
      show (ctx.B :: ctx.suffix).natProd = (ctx.B :: ctx.oldSuffix).natProd
      show ctx.B * ctx.suffix.natProd = ctx.B * ctx.oldSuffix.natProd
      rw [ctx.hprod]
    · -- shapeValid
      have hreshape := PrivNDArrayStorage.reshape_value
        (env.lookup .here).storage (ctx.B :: ctx.suffix)
      change shapeValid (.record :: ctx.suffix.map .fixed)
        ((env.lookup .here).storage.reshape (ctx.B :: ctx.suffix)).value.shape
      rw [hreshape]
      rw [RawNDArrayValue.reshape_shape]
      show shapeValid (ctx.suffix.map .fixed) ctx.suffix
      exact shapeValid_fixed_map_id _
    · -- hasOneRecordAxis
      exact hasOneRecordAxis_record_fixed_map _
    · -- dtype coherence
      have hreshape := PrivNDArrayStorage.reshape_value
        (env.lookup .here).storage (ctx.B :: ctx.suffix)
      change ((env.lookup .here).storage.reshape (ctx.B :: ctx.suffix)).value.dtype =
        (env.lookup .here).domain.dtype
      rw [hreshape]
      rw [RawNDArrayValue.reshape_dtype]
      exact ((envVal.metadata (ty := .privNDArray) .here).shape).2.2.2
    · -- domain
      intro rec hrec
      have hreshape := PrivNDArrayStorage.reshape_value
        (env.lookup .here).storage (ctx.B :: ctx.suffix)
      change rec ∈
        ((env.lookup .here).storage.reshape (ctx.B :: ctx.suffix)).value.recordsAlongBottom
          (.record :: ctx.suffix.map .fixed) at hrec
      rw [hreshape] at hrec
      have hdom_in := (envVal.metadata (ty := .privNDArray) .here).domain
      rw [recordsAlongBottom_reshape_recordHead
            (suffix_old := ctx.oldSuffix) ctx.hshape ctx.hprod] at hrec
      obtain ⟨rec0, hrec0, rfl⟩ := List.mem_map.mp hrec
      rw [← ctx.hpshape] at hrec0
      exact (NDArrayDomain.checkRawRecord_liftReshapeRecord
        (env.lookup .here).domain ctx.suffix rec0).2 (hdom_in rec0 hrec0)
    · -- size: reshape preserves the record-axis count (B :: oldSuffix → B :: suffix)
      have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
      unfold PrivNDArray.SizeValid at hsz ⊢
      have hreshape := PrivNDArrayStorage.reshape_value
        (env.lookup .here).storage (ctx.B :: ctx.suffix)
      change recordsCappedBy (env.lookup .here).maxRecords
        (((env.lookup .here).storage.reshape (ctx.B :: ctx.suffix)).value.recordsAlongBottom
          (.record :: ctx.suffix.map .fixed))
      rw [hreshape]
      show recordsCappedBy (env.lookup .here).maxRecords _
      apply recordsCappedBy_of_length_eq hsz
      rw [recordsAlongBottom_reshape_recordHead
            (suffix_old := ctx.oldSuffix) ctx.hshape ctx.hprod,
          ← ctx.hpshape, List.length_map]
    · -- provenance
      have hstor : (env.lookup .here).ProvenanceValid :=
        (envVal.metadata .here).provenance
      unfold PrivNDArray.ProvenanceValid PrivNDArray.StorageValid at hstor ⊢
      cases hs : (env.lookup .here).storage with
      | plain raw =>
          simp
      | latticeFloat64 raw p =>
          rw [hs] at hstor
          have hraw_shape : raw.shape = ctx.B :: ctx.oldSuffix := by
            have h := ctx.hshape
            change (env.lookup .here).storage.value.shape = ctx.B :: ctx.oldSuffix at h
            rw [hs] at h
            simpa [PrivNDArrayStorage.value] using h
          simp at hstor ⊢
          intro rec hrec
          rw [RawNDArray.recordsAlongBottom_record_head,
              RawNDArray.reshape_splitAxis0 hraw_shape ctx.hprod] at hrec
          obtain ⟨rec0, hrec0, hrec_eq⟩ := List.mem_map.mp hrec
          subst hrec_eq
          rw [ctx.hpshape, RawNDArray.recordsAlongBottom_record_head] at hstor
          exact (NDArrayDomain.checkRawRecord_liftReshapeRecord
            (.int64 p.linf? p.l1? p.l2?) ctx.suffix
            (RawNDArrayValue.int64 rec0)).2
            (hstor rec0 hrec0)
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hctrl_out
    obtain ctx := reshapeNDArray_ok_ctx hinv.valid hrun
    obtain ctx' := reshapeNDArray_ok_ctx hinv.valid' hrun'
    have hctx_suffix : ctx.suffix = ctx'.suffix :=
      reshape_ctx_suffix_eq hinv.control ctx ctx'
    refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
    rw [ctx.hw, ctx'.hw]
    obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
    change lcsDist
        (((env.lookup .here).storage.reshape (ctx.B :: ctx.suffix)).records
          (.record :: ctx.suffix.map .fixed))
        (((env'.lookup .here).storage.reshape (ctx'.B :: ctx'.suffix)).records
          (.record :: ctx'.suffix.map .fixed)) ≤
      (env.lookup .here).bound
    rw [PrivNDArrayStorage.records_reshape_recordHead
          (storage := (env.lookup .here).storage) ctx.hshape ctx.hprod,
        PrivNDArrayStorage.records_reshape_recordHead
          (storage := (env'.lookup .here).storage) ctx'.hshape ctx'.hprod,
        ← hctx_suffix, ← ctx.hpshape, ← ctx'.hpshape]
    exact (lcsDist_map_le _ _ _).trans hdist
  align_sound := by
    intro env env' w w' c c' hinv hrun hrun' _hctrl_out hmono
    obtain ctx := reshapeNDArray_ok_ctx hinv.valid hrun
    obtain ctx' := reshapeNDArray_ok_ctx hinv.valid' hrun'
    have hctx_suffix : ctx.suffix = ctx'.suffix :=
      reshape_ctx_suffix_eq hinv.control ctx ctx'
    rw [ctx.hw, ctx'.hw]
    refine alignPreserved hinv.sourceAlign .here
      .privNDArray .privNDArray
      (liftReshapeRecord ctx.suffix)
      rfl rfl ?_h_records ?_h_records'
      (Nat.le_refl _) rfl
      (fun _ _ => lcsDist_map_le _ _ _)
      (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
        simp [RecordMetricSpec.UserMapCoherentOn])
      (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
        simp [RecordMetricSpec.UserMetadataCoherent])
      hmono trivial
    case _h_records =>
      change
        (((env.lookup .here).storage.reshape (ctx.B :: ctx.suffix)).records
          (.record :: ctx.suffix.map .fixed)) =
        (env.lookup .here).records.map
          (liftReshapeRecord ctx.suffix)
      rw [PrivNDArrayStorage.records_reshape_recordHead
        (storage := (env.lookup .here).storage) ctx.hshape ctx.hprod,
        ← ctx.hpshape]
    case _h_records' =>
      change
        (((env'.lookup .here).storage.reshape (ctx'.B :: ctx'.suffix)).records
          (.record :: ctx'.suffix.map .fixed)) =
        (env'.lookup .here).records.map
          (liftReshapeRecord ctx.suffix)
      rw [← hctx_suffix,
        PrivNDArrayStorage.records_reshape_recordHead
          (storage := (env'.lookup .here).storage)
          ctx'.hshape (hctx_suffix ▸ ctx'.hprod),
        ← ctx'.hpshape]

end PrivJail
