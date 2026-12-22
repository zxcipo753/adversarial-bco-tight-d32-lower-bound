module

public import ML2BCOLean.FrameStepBounds

/-!
# Section 6.2 (Part 1): Trajectory Identities and Predictable Bernstein Martingales

This module builds the algebraic and martingale engine for Section 6.2 (`sec:uniform`) of `main.tex`:
1. **Trajectory accessors**: `trajQ`, `trajMu`, `trajS`, `trajActive`, `trajVirt`, population
   smoothed gradients/Hessians `trueG` / `trueM`, cumulative middle matrix `midMat`, and depth
   potential `trajPhi`.
2. **Population properties**: `trueM` is symmetric PSD, satisfies `⟪v, S_t trueM_t S_t v⟫ ≤ (10^6 / G) ‖v‖ ‖S_t v‖`
   (no precision stop), and has deterministic operator/norm bounds.
3. **Trajectory-to-play bijection (`frameSum_eq_playSum`)**: reduces any step sum over `t < j`
   whose summand vanishes on virtual/frozen steps to a canonical `Fin P.nFrame` play sum.
4. **Exact 1-step identities**:
   - `quad_step_diff`: `⟪v, Q_{t+1} v⟫ - ⟪v, Q_t v⟫ = β ⟪S_t v, M̂_t (S_t v)⟫`
   - `phi_step_expand`: `Φ_{t+1}(v) - Φ_t(v) = -α ⟪ĝ_t, x_t⟫ + (β/2) ⟪x_t, M̂_t x_t⟫ + rem` with `0 ≤ rem ≤ α^2 ‖ĝ_t‖^2`
   - `log_det_trace_bound`: `β ∑_{t < j} tr M̂_t ≤ d log(2 H_0 / d) + β^2 ∑_{t < j} matFrobSq M̂_t`
5. **Unified predictable Bernstein engine**: `frame_play_bernstein_lin`, `frame_play_bernstein_quad`,
   `frame_play_bernstein_tr` connecting `frameRunKernel` directly to `canMeasure_bernstein_subexp`
   and `frameStep_subexp_moments` + `frameStep_clip_bias`.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology Set
open scoped BigOperators RealInnerProductSpace ENNReal NNReal MatrixOrder Matrix

namespace ML2BCO

/-! ### Part 1: Trajectory Accessors and Population Smooth Operators -/
section TrajectoryAccessors

variable {d : ℕ}

lemma matSqrtSafe_isHermitian (Q : Matrix (Fin d) (Fin d) ℝ) :
    (matSqrtSafe Q).IsHermitian := by
  classical
  unfold matSqrtSafe
  split_ifs
  · exact matSqrt_isHermitian Q
  · exact Matrix.isHermitian_zero

/-- Final state of `frameRunKernel P` on transcript `τ`. -/
noncomputable def frameFinalState (P : StageParams d) (τ : Transcript d P.nFrame) :
    FrameState d P.nFrame :=
  (frameRunKernel P).sm.runState ((frameRunKernel P).init ()) τ

/-- Trajectory precision matrix `Q_i` at index `i : Fin (P.nFrame + 1)`. -/
noncomputable def trajQ (P : StageParams d) (τ : Transcript d P.nFrame) (i : Fin (P.nFrame + 1)) :
    Matrix (Fin d) (Fin d) ℝ :=
  ((frameFinalState P τ).2.2 i).1

/-- Trajectory mean vector `μ_i` at index `i : Fin (P.nFrame + 1)`. -/
noncomputable def trajMu (P : StageParams d) (τ : Transcript d P.nFrame) (i : Fin (P.nFrame + 1)) :
    EuclideanSpace ℝ (Fin d) :=
  ((frameFinalState P τ).2.2 i).2.1

/-- Trajectory matrix square root `S_i = Q_i^{1/2}` at index `i : Fin (P.nFrame + 1)`. -/
noncomputable def trajS (P : StageParams d) (τ : Transcript d P.nFrame) (i : Fin (P.nFrame + 1)) :
    Matrix (Fin d) (Fin d) ℝ :=
  matSqrtSafe (trajQ P τ i)

/-- Whether iteration `i` was actively stepped before stopping. -/
noncomputable def trajActive (P : StageParams d) (τ : Transcript d P.nFrame) (i : Fin (P.nFrame + 1)) : Bool :=
  ((frameFinalState P τ).2.2 i).2.2.1

/-- Whether iteration `i` was a deterministic virtual step (`penMean > 1`). -/
noncomputable def trajVirt (P : StageParams d) (τ : Transcript d P.nFrame) (i : Fin (P.nFrame + 1)) : Bool :=
  ((frameFinalState P τ).2.2 i).2.2.2

/-- Local coordinates `x_i(v) = S_i (μ_i - v)`. -/
noncomputable def trajX (P : StageParams d) (τ : Transcript d P.nFrame)
    (i : Fin (P.nFrame + 1)) (v : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  matApply (trajS P τ i) (trajMu P τ i - v)

/-- Depth potential `Φ_i(v) = ‖S_i (μ_i - v)‖^2 / 2`. -/
noncomputable def trajPhi (P : StageParams d) (τ : Transcript d P.nFrame)
    (i : Fin (P.nFrame + 1)) (v : EuclideanSpace ℝ (Fin d)) : ℝ :=
  (1 / 2 : ℝ) * ‖trajX P τ i v‖ ^ 2

/-- True population smoothed gradient `g_t` at step `t : Fin P.nFrame` (zero if frozen). -/
noncomputable def trueG (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (τ : Transcript d P.nFrame) (t : Fin P.nFrame) : EuclideanSpace ℝ (Fin d) :=
  let t0 : Fin (P.nFrame + 1) := ⟨t.1, Nat.lt_succ_of_lt t.2⟩
  let Q := trajQ P τ t0
  let μ := trajMu P τ t0
  if trajActive P τ t0 = false then 0
  else if trajVirt P τ t0 = true then
    (penMean P.G Q μ)⁻¹ • penGrad P.G Q μ
  else
    gaussGrad (fun w => radExt f P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) 0

/-- True population smoothed Hessian `M_t` at step `t : Fin P.nFrame` (zero if frozen). -/
noncomputable def trueM (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (τ : Transcript d P.nFrame) (t : Fin P.nFrame) : Matrix (Fin d) (Fin d) ℝ :=
  let t0 : Fin (P.nFrame + 1) := ⟨t.1, Nat.lt_succ_of_lt t.2⟩
  let Q := trajQ P τ t0
  let μ := trajMu P τ t0
  if trajActive P τ t0 = false then 0
  else if trajVirt P τ t0 = true then
    (penMean P.G Q μ)⁻¹ • penHess P.G Q μ
  else
    gaussHessMat (fun w => radExt f P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) 0

/-- Cumulative middle matrix `d I + β ∑_{t < j} S_t M_t S_t` from `eq:matrix`. -/
noncomputable def midMat (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (τ : Transcript d P.nFrame) (j : Fin (P.nFrame + 1)) : Matrix (Fin d) (Fin d) ℝ :=
  (d : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ) +
    P.β • ∑ t : Fin P.nFrame,
      if t.1 < j.1 then
        let t0 : Fin (P.nFrame + 1) := ⟨t.1, Nat.lt_succ_of_lt t.2⟩
        trajS P τ t0 * trueM P f τ t * trajS P τ t0
      else 0

lemma trajQ_zero (P : StageParams d) (τ : Transcript d P.nFrame) :
    trajQ P τ ⟨0, Nat.succ_pos _⟩ = (d : ℝ) • 1 :=
  (frameRunKernel_trajectory_spec P τ).1.2.1

lemma trajMu_zero (P : StageParams d) (τ : Transcript d P.nFrame) :
    trajMu P τ ⟨0, Nat.succ_pos _⟩ = 0 :=
  (frameRunKernel_trajectory_spec P τ).1.2.2.1

lemma trajActive_iff_lt_stopIdx (P : StageParams d) (τ : Transcript d P.nFrame) (t : Fin P.nFrame) :
    trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true ↔ t.1 < (frameFinalState P τ).1 := by
  have hinv := (frameRunKernel_trajectory_spec P τ).1
  constructor
  · intro hact
    by_contra hge
    push Not at hge
    have hf := (hinv.2.2.2.1 ⟨t.1, Nat.lt_succ_of_lt t.2⟩ hge).2.2
    exact Bool.false_ne_true (hf.symm.trans hact)
  · intro hlt
    exact (hinv.2.2.2.2.1 t hlt).1

lemma trajActive_eq_false_iff_ge_stopIdx (P : StageParams d) (τ : Transcript d P.nFrame) (t : Fin P.nFrame) :
    trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false ↔ (frameFinalState P τ).1 ≤ t.1 := by
  cases h : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩
  · simp only [true_iff]
    by_contra hlt; push Not at hlt
    exact Bool.false_ne_true (h.symm.trans ((trajActive_iff_lt_stopIdx P τ t).mpr hlt))
  · simp only [Bool.true_eq_false, false_iff, not_le]
    exact (trajActive_iff_lt_stopIdx P τ t).mp h

/-- For every `i : Fin (P.nFrame + 1)`, assuming `C₀ ≥ C₀_step`, `trajQ P τ i` is symmetric PD
with `trajQ P τ i ⪯ (3/2) H_0 I` and `trajS P τ i = matSqrt (trajQ P τ i)`. -/
lemma trajQ_posDef_and_le_two_H0 {C₀_step : ℝ}
    (hdet : ∀ {d : ℕ} (P : StageParams d), C₀_step ≤ P.C₀ →
      ∀ {Q : Matrix (Fin d) (Fin d) ℝ} {μ : EuclideanSpace ℝ (Fin d)}, frameActiveProp P Q μ →
        (1 < penMean P.G Q μ →
          let p := penMean P.G Q μ
          let qm := frameUpdateQM P Q μ (p⁻¹ • penGrad P.G Q μ) (p⁻¹ • penHess P.G Q μ)
          qm.1.PosDef ∧ MatLe ((1 / 2 : ℝ) • Q) qm.1 ∧ MatLe qm.1 ((3 / 2 : ℝ) • Q)) ∧
        (penMean P.G Q μ ≤ 1 → ∀ W bit,
          let qm := frameUpdateQM P Q μ (frameRealGHat P Q μ W bit) (frameRealMHat P Q μ W bit)
          qm.1.PosDef ∧ MatLe ((1 / 2 : ℝ) • Q) qm.1 ∧ MatLe qm.1 ((3 / 2 : ℝ) • Q)))
    (P : StageParams d) (hC₀ : C₀_step ≤ P.C₀) (τ : Transcript d P.nFrame)
    (i : Fin (P.nFrame + 1)) :
    (trajQ P τ i).PosDef ∧
    trajS P τ i = matSqrt (trajQ P τ i) ∧
    MatLe (trajQ P τ i) ((2 * P.H0) • (1 : Matrix (Fin d) (Fin d) ℝ)) ∧
    MatLe (((d : ℝ) / 4) • (1 : Matrix (Fin d) (Fin d) ℝ)) (trajQ P τ i) := by
  have hspec := frameRunKernel_trajectory_spec P τ
  have hinv := hspec.1
  have hhd_le_H0 : (d : ℝ) ≤ P.H0 := by
    have hd1 := P.d_ge_one
    have hL1 := P.L_ge_one
    have hG1 := P.hG1
    have hG0 := P.hG0
    unfold StageParams.H0
    have h1 : (d : ℝ) ≤ (d : ℝ) / P.G := by
      rw [le_div_iff₀ hG0]; nlinarith
    have hdG1 : (1 : ℝ) ≤ (d : ℝ) / P.G := le_trans hd1 h1
    have h2 : (d : ℝ) / P.G ≤ ((d : ℝ) / P.G) ^ 10 := by
      calc (d : ℝ) / P.G = ((d : ℝ) / P.G) ^ 1 := (pow_one _).symm
        _ ≤ ((d : ℝ) / P.G) ^ 10 := pow_le_pow_right₀ hdG1 (by norm_num)
    have h3 : (1 : ℝ) ≤ P.L ^ 100 := one_le_pow₀ hL1
    nlinarith [pow_nonneg (by positivity : (0 : ℝ) ≤ (d : ℝ) / P.G) 10]
  have hstep_pd : ∀ (s : FrameState d P.nFrame), s = frameFinalState P τ →
      (trajQ P τ ⟨min s.1 P.nFrame, Nat.lt_succ_of_le (Nat.min_le_right _ _)⟩).PosDef ∧
      MatLe (trajQ P τ ⟨min s.1 P.nFrame, Nat.lt_succ_of_le (Nat.min_le_right _ _)⟩)
        ((2 * P.H0) • (1 : Matrix (Fin d) (Fin d) ℝ)) ∧
      MatLe (((d : ℝ) / 4) • (1 : Matrix (Fin d) (Fin d) ℝ))
        (trajQ P τ ⟨min s.1 P.nFrame, Nat.lt_succ_of_le (Nat.min_le_right _ _)⟩) := by
    intro s hs; subst hs
    have hle_n : (frameFinalState P τ).1 ≤ P.nFrame := hinv.1
    have hmin_fin : (⟨min (frameFinalState P τ).1 P.nFrame, Nat.lt_succ_of_le (Nat.min_le_right _ _)⟩ : Fin (P.nFrame + 1)) =
        ⟨(frameFinalState P τ).1, Nat.lt_succ_of_le hle_n⟩ := Fin.ext (Nat.min_eq_left hle_n)
    rw [hmin_fin]
    by_cases h0 : (frameFinalState P τ).1 = 0
    · have heq : trajQ P τ ⟨(frameFinalState P τ).1, Nat.lt_succ_of_le hle_n⟩ = (d : ℝ) • 1 := by
        have hfin : (⟨(frameFinalState P τ).1, Nat.lt_succ_of_le hle_n⟩ : Fin (P.nFrame + 1)) = ⟨0, Nat.succ_pos _⟩ :=
          Fin.ext h0
        rw [hfin]; exact trajQ_zero P τ
      rw [heq]
      refine ⟨Matrix.PosDef.one.smul P.d_pos, ?_, ?_⟩
      · rw [matLe_iff_quad (Matrix.PosDef.one.smul P.d_pos).1
          ((Matrix.PosSemidef.one.smul (by have := P.H0_pos; positivity)).1)]
        intro v
        rw [matApply_mat_smul, matApply_mat_smul, matApply_one, inner_smul_right, inner_smul_right,
          real_inner_self_eq_norm_sq]
        nlinarith [sq_nonneg ‖v‖, P.H0_pos]
      · rw [matLe_iff_quad ((Matrix.PosSemidef.one.smul (by have := P.d_pos; positivity)).1)
          (Matrix.PosDef.one.smul P.d_pos).1]
        intro v
        rw [matApply_mat_smul, matApply_mat_smul, matApply_one, inner_smul_right, inner_smul_right,
          real_inner_self_eq_norm_sq]
        nlinarith [sq_nonneg ‖v‖, P.d_pos]
    · have hpos : 0 < (frameFinalState P τ).1 := Nat.pos_of_ne_zero h0
      let t : Fin P.nFrame := ⟨(frameFinalState P τ).1 - 1, by omega⟩
      have ht_lt : t.1 < (frameFinalState P τ).1 := by dsimp [t]; omega
      have hpre_t := hinv.2.2.2.2.1 t ht_lt
      have hact_t := hpre_t.2.1
      have hfin_eq : (⟨(frameFinalState P τ).1, Nat.lt_succ_of_le hle_n⟩ : Fin (P.nFrame + 1)) =
          ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ := Fin.ext (by dsimp [t]; omega)
      rw [hfin_eq]
      have hhi_trans : ∀ {Q1 : Matrix (Fin d) (Fin d) ℝ},
          MatLe Q1 ((3 / 2 : ℝ) • trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) →
          MatLe Q1 ((2 * P.H0) • (1 : Matrix (Fin d) (Fin d) ℝ)) := fun h1 => by
        have h2 := matLe_smul (by norm_num : (0 : ℝ) ≤ 3 / 2) hact_t.2.2.1
        have h3 : MatLe ((3 / 2 : ℝ) • (P.H0 • (1 : Matrix (Fin d) (Fin d) ℝ)))
            ((2 * P.H0) • (1 : Matrix (Fin d) (Fin d) ℝ)) := by
          rw [smul_smul, matLe_iff_quad ((Matrix.PosSemidef.one.smul (by have := P.H0_pos; positivity)).1)
            ((Matrix.PosSemidef.one.smul (by have := P.H0_pos; positivity)).1)]
          intro v; rw [matApply_mat_smul, matApply_mat_smul, matApply_one, inner_smul_right, inner_smul_right,
            real_inner_self_eq_norm_sq]; nlinarith [sq_nonneg ‖v‖, P.H0_pos]
        exact matLe_trans h1 (matLe_trans h2 h3)
      have hlo_trans : ∀ {Q1 : Matrix (Fin d) (Fin d) ℝ},
          MatLe ((1 / 2 : ℝ) • trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) Q1 →
          MatLe (((d : ℝ) / 4) • (1 : Matrix (Fin d) (Fin d) ℝ)) Q1 := fun h1 => by
        have h2 := matLe_smul (by norm_num : (0 : ℝ) ≤ 1 / 2) hact_t.2.1
        rw [smul_smul, show (1 / 2 : ℝ) * ((d : ℝ) / 2) = (d : ℝ) / 4 by ring] at h2
        exact matLe_trans h2 h1
      cases hv : trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩
      · obtain ⟨m, ⟨hm_nd, hm_it⟩, _⟩ := hspec.2.2.2 t ht_lt hv
        have hm_spec := (hspec.2.2.1 m).2 hm_nd
        have hQ_eq : trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = frameCurrQ ((frameRunKernel P).stateAt () m.1 m.2.le τ) := by
          have hfi : (⟨t.1, Nat.lt_succ_of_lt t.2⟩ : Fin (P.nFrame + 1)) =
              ⟨((frameRunKernel P).stateAt () m.1 m.2.le τ).1, Nat.lt_succ_of_lt ((frameIsDone_eq_false_iff P _).mp hm_nd).2⟩ :=
            Fin.ext hm_it.symm
          rw [hfi]; exact hm_spec.2.2.1
        have hQ1_eq : trajQ P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ =
            (frameUpdateQM P (frameCurrQ ((frameRunKernel P).stateAt () m.1 m.2.le τ))
              (frameCurrMu ((frameRunKernel P).stateAt () m.1 m.2.le τ))
              (frameRealGHat P (frameCurrQ ((frameRunKernel P).stateAt () m.1 m.2.le τ))
                (frameCurrMu ((frameRunKernel P).stateAt () m.1 m.2.le τ)) ((τ m).1.1 0) (τ m).2)
              (frameRealMHat P (frameCurrQ ((frameRunKernel P).stateAt () m.1 m.2.le τ))
                (frameCurrMu ((frameRunKernel P).stateAt () m.1 m.2.le τ)) ((τ m).1.1 0) (τ m).2)).1 := by
          have hfi : (⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ : Fin (P.nFrame + 1)) =
              ⟨((frameRunKernel P).stateAt () m.1 m.2.le τ).1 + 1, Nat.succ_lt_succ ((frameIsDone_eq_false_iff P _).mp hm_nd).2⟩ :=
            Fin.ext (congrArg (· + 1) hm_it.symm)
          rw [hfi]; exact hm_spec.2.2.2.2.2.1
        have hd_m := (hdet P hC₀ hm_spec.1).2 hm_spec.2.1 ((τ m).1.1 0) (τ m).2
        rw [hQ1_eq]
        exact ⟨hd_m.1, hhi_trans (by rw [hQ_eq]; exact hd_m.2.2), hlo_trans (by rw [hQ_eq]; exact hd_m.2.1)⟩
      · obtain ⟨hgt, hQ1_eq, _⟩ := hpre_t.2.2.1 hv
        have hd_v := (hdet P hC₀ hact_t).1 hgt
        change trajQ P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ = _ at hQ1_eq
        rw [hQ1_eq]
        exact ⟨hd_v.1, hhi_trans hd_v.2.2, hlo_trans hd_v.2.1⟩
  by_cases hi : i.1 < (frameFinalState P τ).1
  · have hact_i := (hinv.2.2.2.2.1 ⟨i.1, lt_of_lt_of_le hi hinv.1⟩ hi).2.1
    have ⟨hpd, hS_eq, _, _, _, _⟩ := frameActive_matrix_bounds P hact_i
    have hhi : MatLe (trajQ P τ i) ((2 * P.H0) • (1 : Matrix (Fin d) (Fin d) ℝ)) := by
      refine matLe_trans hact_i.2.2.1 ?_
      rw [matLe_iff_quad ((Matrix.PosSemidef.one.smul P.H0_pos.le).1)
        ((Matrix.PosSemidef.one.smul (by have := P.H0_pos; positivity)).1)]
      intro v; rw [matApply_mat_smul, matApply_mat_smul, matApply_one, inner_smul_right, inner_smul_right,
        real_inner_self_eq_norm_sq]; nlinarith [sq_nonneg ‖v‖, P.H0_pos]
    have hlo : MatLe (((d : ℝ) / 4) • (1 : Matrix (Fin d) (Fin d) ℝ)) (trajQ P τ i) := by
      refine matLe_trans ?_ hact_i.2.1
      rw [matLe_iff_quad ((Matrix.PosSemidef.one.smul (by have := P.d_pos; positivity)).1)
        ((Matrix.PosSemidef.one.smul (by have := P.d_pos; positivity)).1)]
      intro v; rw [matApply_mat_smul, matApply_mat_smul, matApply_one, inner_smul_right, inner_smul_right,
        real_inner_self_eq_norm_sq]; nlinarith [sq_nonneg ‖v‖, P.d_pos]
    exact ⟨hpd, hS_eq, hhi, hlo⟩
  · push Not at hi
    have hsuf := (hinv.2.2.2.1 i hi).1
    have hcurr_eq : trajQ P τ i = trajQ P τ ⟨min (frameFinalState P τ).1 P.nFrame, Nat.lt_succ_of_le (Nat.min_le_right _ _)⟩ := hsuf
    obtain ⟨hpd, hhi, hlo⟩ := hstep_pd (frameFinalState P τ) rfl
    dsimp only [trajS]
    rw [hcurr_eq]
    exact ⟨hpd, matSqrtSafe_eq_of_posSemidef hpd.posSemidef, hhi, hlo⟩

/-- Population Hessian `trueM P f τ t` is symmetric PSD for every step `t`! -/
lemma trueM_posSemidef (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (τ : Transcript d P.nFrame) (t : Fin P.nFrame) :
    (trueM P f τ t).PosSemidef := by
  unfold trueM
  dsimp only
  set t0 : Fin (P.nFrame + 1) := ⟨t.1, Nat.lt_succ_of_lt t.2⟩
  set Q := trajQ P τ t0
  set μ := trajMu P τ t0
  split_ifs with hact hvirt
  · exact Matrix.PosSemidef.zero
  · have hlt := (trajActive_iff_lt_stopIdx P τ t).mp (by cases h : trajActive P τ t0 <;> [exact absurd h hact; rfl])
    have hpre := (frameRunKernel_trajectory_spec P τ).1.2.2.2.2.1 t hlt
    have hgt : 1 < penMean P.G Q μ := (hpre.2.2.1 hvirt).1
    have hpos : 0 ≤ (penMean P.G Q μ)⁻¹ := inv_nonneg.mpr (by linarith)
    refine (Matrix.PosSemidef.smul ?_ hpos)
    rw [penHess_eq_gaussHessMat]
    let A := (matSqrtSafe Q)⁻¹
    have hlip : ∀ x y, |radPenalty P.G (μ + matApply A x) - radPenalty P.G (μ + matApply A y)| ≤
        ((2 / (radBase P.G * radDelta P.G)) * matOpNorm A) * ‖x - y‖ := fun x y => by
      calc _ ≤ (2 / (radBase P.G * radDelta P.G)) * ‖(μ + matApply A x) - (μ + matApply A y)‖ :=
            radPenalty_lipschitz P.hG0 P.hG1 _ _
        _ ≤ (2 / (radBase P.G * radDelta P.G)) * (matOpNorm A * ‖x - y‖) := by
            rw [add_sub_add_left_eq_sub, ← matApply_sub]
            exact mul_le_mul_of_nonneg_left (norm_matApply_le A _)
              (div_nonneg (by norm_num) (mul_nonneg (radBase_pos P.hG1).le (radDelta_pos P.hG0).le))
        _ = _ := by ring
    have hpoly := hasPolyGrowth_of_lipschitz (K := (2 / (radBase P.G * radDelta P.G)) * matOpNorm A)
      (mul_nonneg (div_nonneg (by norm_num) (mul_nonneg (radBase_pos P.hG1).le (radDelta_pos P.hG0).le)) (matOpNorm_nonneg A)) hlip
    have hconv : ConvexOn ℝ Set.univ (fun w => radPenalty P.G (μ + matApply A w)) := by
      refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
      have hμ : a • μ + b • μ = μ := by rw [← add_smul, hab, one_smul]
      have hc : μ + matApply A (a • x + b • y) = a • (μ + matApply A x) + b • (μ + matApply A y) := by
        calc μ + matApply A (a • x + b • y) = (a • μ + b • μ) + (a • matApply A x + b • matApply A y) := by
              rw [hμ, matApply_add, matApply_smul, matApply_smul]
          _ = a • (μ + matApply A x) + b • (μ + matApply A y) := by rw [smul_add, smul_add]; abel
      dsimp only; rw [hc]
      exact (radPenalty_convexOn P.hG0 P.hG1).2 (Set.mem_univ _) (Set.mem_univ _) ha hb hab
    have hH := gaussHessMat_isHermitian (fun w => radPenalty P.G (μ + matApply A w)) 0
    have hle := (matLe_iff_quad Matrix.isHermitian_zero hH).mpr fun v => by
      rw [matApply_zero_mat, inner_zero_right, inner_matApply_gaussHessMat hpoly 0 v v]
      exact gaussHessBilin_nonneg_of_convex hpoly hconv 0 v
    simpa [MatLe, sub_zero] using hle
  · let A := (matSqrtSafe Q)⁻¹
    have hlip : ∀ x y, |radExt f P.G (μ + matApply A x) - radExt f P.G (μ + matApply A y)| ≤
        ((10 / radDelta P.G) * matOpNorm A) * ‖x - y‖ := fun x y => by
      calc _ ≤ (10 / radDelta P.G) * ‖(μ + matApply A x) - (μ + matApply A y)‖ :=
            radExt_lipschitz hf P.hG0 P.hG1 _ _
        _ ≤ (10 / radDelta P.G) * (matOpNorm A * ‖x - y‖) := by
            rw [add_sub_add_left_eq_sub, ← matApply_sub]
            exact mul_le_mul_of_nonneg_left (norm_matApply_le A _) (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
        _ = _ := by ring
    have hpoly := hasPolyGrowth_of_lipschitz (K := (10 / radDelta P.G) * matOpNorm A)
      (mul_nonneg (div_nonneg (by norm_num) (radDelta_pos P.hG0).le) (matOpNorm_nonneg A)) hlip
    have hconv : ConvexOn ℝ Set.univ (fun w => radExt f P.G (μ + matApply A w)) := by
      refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
      have hμ : a • μ + b • μ = μ := by rw [← add_smul, hab, one_smul]
      have hc : μ + matApply A (a • x + b • y) = a • (μ + matApply A x) + b • (μ + matApply A y) := by
        calc μ + matApply A (a • x + b • y) = (a • μ + b • μ) + (a • matApply A x + b • matApply A y) := by
              rw [hμ, matApply_add, matApply_smul, matApply_smul]
          _ = a • (μ + matApply A x) + b • (μ + matApply A y) := by rw [smul_add, smul_add]; abel
      dsimp only; rw [hc]
      exact (radExt_convexOn hf P.hG0 P.hG1).2 (Set.mem_univ _) (Set.mem_univ _) ha hb hab
    have hH := gaussHessMat_isHermitian (fun w => radExt f P.G (μ + matApply A w)) 0
    have hle := (matLe_iff_quad Matrix.isHermitian_zero hH).mpr fun v => by
      rw [matApply_zero_mat, inner_zero_right, inner_matApply_gaussHessMat hpoly 0 v v]
      exact gaussHessBilin_nonneg_of_convex hpoly hconv 0 v
    simpa [MatLe, sub_zero] using hle

/-- Directional Lipschitz upper bound on `vᵀ S_t M_t S_t v` for BOTH real and virtual steps!
Used to prove NO upper precision stop (`H < H_0 / 2`) in Section 6.2! -/
lemma trueM_quad_S_le (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (τ : Transcript d P.nFrame) (t : Fin P.nFrame) (v : EuclideanSpace ℝ (Fin d)) :
    let t0 : Fin (P.nFrame + 1) := ⟨t.1, Nat.lt_succ_of_lt t.2⟩
    0 ≤ inner ℝ v (matApply (trajS P τ t0 * trueM P f τ t * trajS P τ t0) v) ∧
    inner ℝ v (matApply (trajS P τ t0 * trueM P f τ t * trajS P τ t0) v) ≤
      (10 ^ 6 / P.G) * ‖v‖ * ‖matApply (trajS P τ t0) v‖ := by
  dsimp only
  set t0 : Fin (P.nFrame + 1) := ⟨t.1, Nat.lt_succ_of_lt t.2⟩
  set Q := trajQ P τ t0
  set μ := trajMu P τ t0
  set S := trajS P τ t0
  have hS_H : S.IsHermitian := matSqrtSafe_isHermitian Q
  have hST : Sᵀ = S := by
    ext i j; have := congrFun (congrFun hS_H i) j
    simpa [Matrix.conjTranspose_apply, star_trivial] using this
  have hnn : 0 ≤ inner ℝ v (matApply (S * trueM P f τ t * S) v) := by
    have hpsd := trueM_posSemidef P hf τ t
    have hc : MatLe (0 : Matrix (Fin d) (Fin d) ℝ) (Sᵀ * trueM P f τ t * S) := by
      have h0 : MatLe (0 : Matrix (Fin d) (Fin d) ℝ) (trueM P f τ t) := by simpa [MatLe, sub_zero] using hpsd
      simpa using matLe_conj h0 S
    rw [hST] at hc
    have hq := (matLe_iff_quad Matrix.isHermitian_zero (by
      have := hpsd.1; exact (by
        ext i j; simp only [Matrix.conjTranspose_apply, star_trivial]
        have := congrFun (congrFun hc.1 i) j
        simpa [Matrix.conjTranspose_apply, star_trivial, sub_zero] using this))).mp hc v
    simpa [matApply_zero_mat] using hq
  refine ⟨hnn, ?_⟩
  unfold trueM
  dsimp only
  split_ifs with hact hvirt
  · simp [matApply_zero_mat]; have := P.hG0; positivity
  · have hact_t_eq : trajActive P τ t0 = true := by cases h : trajActive P τ t0 <;> [exact absurd h hact; rfl]
    have hlt := (trajActive_iff_lt_stopIdx P τ t).mp hact_t_eq
    have hpre := (frameRunKernel_trajectory_spec P τ).1.2.2.2.2.1 t hlt
    have hact_prop : frameActiveProp P Q μ := hpre.2.1
    have ⟨_, hS_eq, _, hSpd, _, _⟩ := frameActive_matrix_bounds P hact_prop
    have hgt : 1 < penMean P.G Q μ := (hpre.2.2.1 hvirt).1
    have hinv1 : (penMean P.G Q μ)⁻¹ ≤ 1 := (inv_le_one_iff₀.mpr (Or.inr hgt.le))
    have hS_def : matSqrtSafe Q = S := rfl
    have hS_pd : S.PosDef := by rw [← hS_def, hS_eq]; exact hSpd
    have hK_le : 2 / (radBase P.G * radDelta P.G) ≤ 10 ^ 6 / P.G := by
      have hb := radBase_ge_half P.hG1
      have hδ : radDelta P.G = P.G / 100000 := rfl
      have hG0 := P.hG0
      rw [div_le_div_iff₀ (mul_pos (radBase_pos P.hG1) (radDelta_pos hG0)) hG0, hδ]
      nlinarith
    have hbd := quad_S_gaussHessMat_S_le (φ := radPenalty P.G)
      (K := 2 / (radBase P.G * radDelta P.G))
      (div_nonneg (by norm_num) (mul_nonneg (radBase_pos P.hG1).le (radDelta_pos P.hG0).le))
      (radPenalty_lipschitz P.hG0 P.hG1) hS_pd μ v
    have hrew : S * ((penMean P.G Q μ)⁻¹ • penHess P.G Q μ) * S =
        (penMean P.G Q μ)⁻¹ • (S * gaussHessMat (fun w => radPenalty P.G (μ + matApply S⁻¹ w)) 0 * S) := by
      rw [Matrix.mul_smul, Matrix.smul_mul, penHess_eq_gaussHessMat, hS_def]
    rw [hrew, matApply_mat_smul, inner_smul_right]
    have hle1 := (abs_le.mp hbd).2
    have htrueM_eq : trueM P f τ t = (penMean P.G Q μ)⁻¹ • penHess P.G Q μ := by
      unfold trueM; dsimp only; simp only [hact, hvirt, Bool.true_eq_false, ↓reduceIte]; rfl
    have hnn' : 0 ≤ (penMean P.G Q μ)⁻¹ * inner ℝ v (matApply (S * gaussHessMat (fun w => radPenalty P.G (μ + matApply S⁻¹ w)) 0 * S) v) := by
      rw [htrueM_eq, hrew, matApply_mat_smul, inner_smul_right] at hnn
      exact hnn
    have hnn_q : 0 ≤ inner ℝ v (matApply (S * gaussHessMat (fun w => radPenalty P.G (μ + matApply S⁻¹ w)) 0 * S) v) := by
      have hpos_inv : 0 < (penMean P.G Q μ)⁻¹ := inv_pos.mpr (by linarith)
      by_contra hlt0; push Not at hlt0
      have := mul_neg_of_pos_of_neg hpos_inv hlt0
      linarith
    calc (penMean P.G Q μ)⁻¹ * inner ℝ v (matApply (S * gaussHessMat (fun w => radPenalty P.G (μ + matApply S⁻¹ w)) 0 * S) v)
        ≤ 1 * ((2 / (radBase P.G * radDelta P.G)) * ‖v‖ * ‖matApply S v‖) :=
          mul_le_mul hinv1 hle1 hnn_q zero_le_one
      _ ≤ (10 ^ 6 / P.G) * ‖v‖ * ‖matApply S v‖ := by
          rw [one_mul]; exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hK_le (norm_nonneg v)) (norm_nonneg _)
  · have hact_t_eq : trajActive P τ t0 = true := by cases h : trajActive P τ t0 <;> [exact absurd h hact; rfl]
    have hlt := (trajActive_iff_lt_stopIdx P τ t).mp hact_t_eq
    have hpre := (frameRunKernel_trajectory_spec P τ).1.2.2.2.2.1 t hlt
    have hact_prop : frameActiveProp P Q μ := hpre.2.1
    have ⟨_, hS_eq, _, hSpd, _, _⟩ := frameActive_matrix_bounds P hact_prop
    have hS_def : matSqrtSafe Q = S := rfl
    have hS_pd : S.PosDef := by rw [← hS_def, hS_eq]; exact hSpd
    have hK_eq : 10 / radDelta P.G = 10 ^ 6 / P.G := by unfold radDelta; field_simp [P.hG0.ne']; ring
    have hbd := quad_S_gaussHessMat_S_le (φ := radExt f P.G)
      (K := 10 / radDelta P.G) (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
      (radExt_lipschitz hf P.hG0 P.hG1) hS_pd μ v
    rw [← hK_eq, hS_def]
    exact (abs_le.mp hbd).2

/-- `midMat` is monotone in `j` in the Loewner order (`i ≤ j → midMat i ⪯ midMat j`). -/
lemma midMat_mono (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (τ : Transcript d P.nFrame) {i j : Fin (P.nFrame + 1)} (hij : i.1 ≤ j.1) :
    MatLe (midMat P f τ i) (midMat P f τ j) := by
  unfold midMat MatLe
  have hsub : ((d : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ) +
        P.β • ∑ t : Fin P.nFrame, if t.1 < j.1 then trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * trueM P f τ t * trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ else 0) -
      ((d : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ) +
        P.β • ∑ t : Fin P.nFrame, if t.1 < i.1 then trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * trueM P f τ t * trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ else 0) =
      P.β • ∑ t : Fin P.nFrame, if i.1 ≤ t.1 ∧ t.1 < j.1 then
        trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * trueM P f τ t * trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ else 0 := by
    rw [add_sub_add_left_eq_sub, ← smul_sub, ← Finset.sum_sub_distrib]
    congr 1
    refine Finset.sum_congr rfl fun t _ => ?_
    by_cases h1 : t.1 < i.1
    · have h2 : t.1 < j.1 := lt_of_lt_of_le h1 hij
      simp [h1, h2]
    · by_cases h2 : t.1 < j.1
      · have h3 : i.1 ≤ t.1 ∧ t.1 < j.1 := ⟨by omega, h2⟩
        simp [h1, h2, h3]
      · simp [h1, h2]
  rw [hsub]
  refine Matrix.PosSemidef.smul ?_ P.β_pos.le
  have hterm : ∀ t : Fin P.nFrame, (if i.1 ≤ t.1 ∧ t.1 < j.1 then
      trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * trueM P f τ t * trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ else 0).PosSemidef := fun t => by
    split_ifs
    · have hpsd := trueM_posSemidef P hf τ t
      have hS_H := matSqrtSafe_isHermitian (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)
      have hST : (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)ᵀ = trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ := by
        ext a b; have := congrFun (congrFun hS_H a) b
        simpa [trajS, Matrix.conjTranspose_apply, star_trivial] using this
      have hc := matLe_conj (by simpa [MatLe, sub_zero] using hpsd : MatLe 0 (trueM P f τ t)) (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)
      rw [hST] at hc; simpa [MatLe, sub_zero] using hc
    · exact Matrix.PosSemidef.zero
  classical
  refine Finset.induction_on (Finset.univ : Finset (Fin P.nFrame)) (by simp [Matrix.PosSemidef.zero]) fun t s hts ih => ?_
  rw [Finset.sum_insert hts]
  exact Matrix.PosSemidef.add (hterm t) ih

/-- **Trajectory-to-Play Bijection**: any sum over steps `t < j` whose summand vanishes on frozen
and virtual steps equals the sum over oracle plays `m : Fin P.nFrame` gated by
`frameIsDone P sm = false ∧ sm.1 < j.1`! -/
lemma frameSum_eq_playSum (P : StageParams d) (τ : Transcript d P.nFrame) (j : Fin (P.nFrame + 1))
    (F_step : Fin P.nFrame → ℝ)
    (F_play : Fin P.nFrame → ℝ)
    (hvanish : ∀ t : Fin P.nFrame, t.1 < j.1 →
      (trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false ∨ trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true) →
      F_step t = 0)
    (hmatch : ∀ m : Fin P.nFrame,
      let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      ∀ hnd : frameIsDone P sm = false, sm.1 < j.1 →
        F_step ⟨sm.1, ((frameIsDone_eq_false_iff P sm).mp hnd).2⟩ = F_play m) :
    ∑ t : Fin P.nFrame, (if t.1 < j.1 then F_step t else 0) =
      ∑ m : Fin P.nFrame,
        (if frameIsDone P ((frameRunKernel P).stateAt () m.1 m.2.le τ) = false ∧
            ((frameRunKernel P).stateAt () m.1 m.2.le τ).1 < j.1 then F_play m else 0) := by
  have hspec := frameRunKernel_trajectory_spec P τ
  let S_t : Finset (Fin P.nFrame) := Finset.univ.filter fun t =>
    t.1 < j.1 ∧ trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true ∧ trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false
  let S_m : Finset (Fin P.nFrame) := Finset.univ.filter fun m =>
    frameIsDone P ((frameRunKernel P).stateAt () m.1 m.2.le τ) = false ∧
      ((frameRunKernel P).stateAt () m.1 m.2.le τ).1 < j.1
  have hL : ∑ t : Fin P.nFrame, (if t.1 < j.1 then F_step t else 0) = ∑ t ∈ S_t, F_step t := by
    rw [Finset.sum_filter]
    refine Finset.sum_congr rfl fun t _ => ?_
    by_cases h1 : t.1 < j.1
    · by_cases h2 : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true ∧ trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false
      · simp [h1, h2.1, h2.2]
      · simp only [h1, true_and, h2, ↓reduceIte]
        refine hvanish t h1 ?_
        cases ha : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩
        · exact Or.inl rfl
        · cases hv : trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩
          · exact absurd ⟨ha, hv⟩ h2
          · exact Or.inr rfl
    · simp [h1]
  have hR : ∑ m : Fin P.nFrame,
      (if frameIsDone P ((frameRunKernel P).stateAt () m.1 m.2.le τ) = false ∧
          ((frameRunKernel P).stateAt () m.1 m.2.le τ).1 < j.1 then F_play m else 0) =
      ∑ m ∈ S_m, F_play m := by
    rw [Finset.sum_filter]
  rw [hL, hR]
  symm
  refine Finset.sum_nbij'
    (fun m => if hnd : frameIsDone P ((frameRunKernel P).stateAt () m.1 m.2.le τ) = false
      then ⟨((frameRunKernel P).stateAt () m.1 m.2.le τ).1, ((frameIsDone_eq_false_iff P _).mp hnd).2⟩
      else ⟨0, P.nFrame_pos⟩)
    (fun t => if ht : t.1 < (frameFinalState P τ).1 ∧ trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false
      then Classical.choose (hspec.2.2.2 t ht.1 ht.2)
      else ⟨0, P.nFrame_pos⟩)
    ?_ ?_ ?_ ?_ ?_
  · intro m hm
    simp only [S_m, Finset.mem_filter, Finset.mem_univ, true_and] at hm
    simp only [hm.1, ↓reduceDIte, S_t, Finset.mem_filter, Finset.mem_univ, true_and]
    have hms := (hspec.2.2.1 m).2 hm.1
    exact ⟨hm.2, congrArg Prod.fst hms.2.2.2.2.1, congrArg Prod.snd hms.2.2.2.2.1⟩
  · intro t ht
    simp only [S_t, Finset.mem_filter, Finset.mem_univ, true_and] at ht
    have hlt : t.1 < (frameFinalState P τ).1 := (trajActive_iff_lt_stopIdx P τ t).mp ht.2.1
    have hcond : t.1 < (frameFinalState P τ).1 ∧ trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false := ⟨hlt, ht.2.2⟩
    simp only [hcond, ↓reduceDIte, S_m, Finset.mem_filter, Finset.mem_univ, true_and]
    have hch := (Classical.choose_spec (hspec.2.2.2 t hlt ht.2.2)).1
    exact ⟨hch.1, by rw [hch.2]; exact ht.1⟩
  · intro m hm
    simp only [S_m, Finset.mem_filter, Finset.mem_univ, true_and] at hm
    have hms := (hspec.2.2.1 m).2 hm.1
    let t : Fin P.nFrame := ⟨((frameRunKernel P).stateAt () m.1 m.2.le τ).1, ((frameIsDone_eq_false_iff P _).mp hm.1).2⟩
    have hact_t : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true := congrArg Prod.fst hms.2.2.2.2.1
    have hvirt_t : trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false := congrArg Prod.snd hms.2.2.2.2.1
    have hlt_t : t.1 < (frameFinalState P τ).1 := (trajActive_iff_lt_stopIdx P τ t).mp hact_t
    have hcond : t.1 < (frameFinalState P τ).1 ∧ trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false := ⟨hlt_t, hvirt_t⟩
    simp only [hm.1, ↓reduceDIte]
    change (if ht : t.1 < (frameFinalState P τ).1 ∧ trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false
      then Classical.choose (hspec.2.2.2 t ht.1 ht.2) else ⟨0, P.nFrame_pos⟩) = m
    simp only [hcond]
    exact ((Classical.choose_spec (hspec.2.2.2 t hlt_t hvirt_t)).2 m ⟨hm.1, rfl⟩).symm
  · intro t ht
    simp only [S_t, Finset.mem_filter, Finset.mem_univ, true_and] at ht
    have hlt : t.1 < (frameFinalState P τ).1 := (trajActive_iff_lt_stopIdx P τ t).mp ht.2.1
    have hcond : t.1 < (frameFinalState P τ).1 ∧ trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false := ⟨hlt, ht.2.2⟩
    simp only [hcond, and_self, ↓reduceDIte]
    have hch := (Classical.choose_spec (hspec.2.2.2 t hlt ht.2.2)).1
    have hch1 : frameIsDone P ((frameRunKernel P).stateAt () (Classical.choose (hspec.2.2.2 t hlt ht.2.2)).1
        (Classical.choose (hspec.2.2.2 t hlt ht.2.2)).2.le τ) = false := hch.1
    simp only [hch1, ↓reduceDIte]
    exact Fin.ext hch.2
  · intro m hm
    simp only [S_m, Finset.mem_filter, Finset.mem_univ, true_and] at hm
    simp only [hm.1, ↓reduceDIte]
    exact (hmatch m hm.1 hm.2).symm

end TrajectoryAccessors

/-! ### Part 2: Exact One-Step Algebraic Identities (Quadratic Form, Depth, Log-Det) -/
section OneStepAlgebra

variable {d : ℕ}

/-- Exact quadratic-form update identity:
`vᵀ Q_+ v - vᵀ Q v = β (S v)ᵀ M̂ (S v)` for `Q_+ = S (I + β M̂) S`. -/
lemma quad_step_diff (P : StageParams d) {Q MHat : Matrix (Fin d) (Fin d) ℝ}
    {μ gHat v : EuclideanSpace ℝ (Fin d)} (hQpd : Q.PosDef) :
    let qm := frameUpdateQM P Q μ gHat MHat
    let S := matSqrtSafe Q
    inner ℝ v (matApply qm.1 v) - inner ℝ v (matApply Q v) =
      P.β * inner ℝ (matApply S v) (matApply MHat (matApply S v)) := by
  dsimp only [frameUpdateQM]
  have hS_eq : matSqrtSafe Q = matSqrt Q := matSqrtSafe_eq_of_posSemidef hQpd.posSemidef
  have hS_H : (matSqrt Q).IsHermitian := matSqrt_isHermitian Q
  have hST : (matSqrt Q)ᵀ = matSqrt Q := by
    ext i j; have := congrFun (congrFun hS_H i) j
    simpa [Matrix.conjTranspose_apply, star_trivial] using this
  have hS_sq : matSqrt Q * matSqrt Q = Q := matSqrt_mul_self hQpd.posSemidef
  rw [hS_eq]
  have hmul : matSqrt Q * (1 + P.β • MHat) * matSqrt Q = Q + P.β • (matSqrt Q * MHat * matSqrt Q) := by
    rw [Matrix.mul_add, Matrix.mul_one, Matrix.add_mul, hS_sq, Matrix.mul_smul, Matrix.smul_mul]
  rw [hmul, matApply_mat_add, matApply_mat_smul, inner_add_right, inner_smul_right, add_sub_cancel_left]
  congr 1
  rw [matApply_mul, matApply_mul, inner_matApply_transpose (matSqrt Q), hST]

/-- Exact depth-potential expansion (`eq:depth` single step):
`Φ_+(v) - Φ(v) = -α ⟪ĝ, x⟫ + (β/2) ⟪x, M̂ x⟫ + rem`, with `0 ≤ rem ≤ α^2 ‖ĝ‖^2`! -/
lemma phi_step_expand (P : StageParams d) {Q MHat : Matrix (Fin d) (Fin d) ℝ}
    {μ gHat v : EuclideanSpace ℝ (Fin d)}
    (hQpd : Q.PosDef) (_hMH : MHat.IsHermitian)
    (hlo : MatLe ((1 / 2 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ)) (1 + P.β • MHat)) :
    let qm := frameUpdateQM P Q μ gHat MHat
    let S := matSqrtSafe Q
    let x := matApply S (μ - v)
    let Φ := (1 / 2 : ℝ) * ‖x‖ ^ 2
    let Φ_next := (1 / 2 : ℝ) * ‖matApply (matSqrtSafe qm.1) (qm.2 - v)‖ ^ 2
    0 ≤ Φ_next - Φ - (-P.α * inner ℝ gHat x + (P.β / 2) * inner ℝ x (matApply MHat x)) ∧
    Φ_next - Φ - (-P.α * inner ℝ gHat x + (P.β / 2) * inner ℝ x (matApply MHat x)) ≤ P.α ^ 2 * ‖gHat‖ ^ 2 := by
  dsimp only
  have hS_eq : matSqrtSafe Q = matSqrt Q := matSqrtSafe_eq_of_posSemidef hQpd.posSemidef
  have hS_pd : (matSqrt Q).PosDef := matSqrt_posDef hQpd
  have hST : (matSqrt Q)ᵀ = matSqrt Q := by
    ext i j; have := congrFun (congrFun (matSqrt_isHermitian Q) i) j
    simpa [Matrix.conjTranspose_apply, star_trivial] using this
  have h1M_pd : (1 + P.β • MHat).PosDef := posDef_of_matLe_smul_one (by norm_num : (0 : ℝ) < 1 / 2) hlo
  have hQnext_pd : (frameUpdateQM P Q μ gHat MHat).1.PosDef := by
    dsimp [frameUpdateQM]; rw [hS_eq]
    have hbase : MatLe ((1 / 2 : ℝ) • Q) (matSqrt Q * (1 + P.β • MHat) * matSqrt Q) := by
      have hc := matLe_conj hlo (matSqrt Q)
      rw [hST, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, matSqrt_mul_self hQpd.posSemidef] at hc
      exact hc
    have h1 : ((1 / 2 : ℝ) • Q).PosDef := hQpd.smul (by norm_num : (0 : ℝ) < 1 / 2)
    have heq : matSqrt Q * (1 + P.β • MHat) * matSqrt Q =
        (1 / 2 : ℝ) • Q + (matSqrt Q * (1 + P.β • MHat) * matSqrt Q - (1 / 2 : ℝ) • Q) := by abel
    rw [heq]
    exact h1.add_posSemidef hbase
  -- Express `‖S_+ u‖^2 = ⟪u, Q_+ u⟫`!
  set Qp := (frameUpdateQM P Q μ gHat MHat).1
  set μp := (frameUpdateQM P Q μ gHat MHat).2
  set S := matSqrt Q
  have hnorm_Qp : ∀ w : EuclideanSpace ℝ (Fin d), ‖matApply (matSqrtSafe Qp) w‖ ^ 2 = inner ℝ w (matApply Qp w) := fun w => by
    have hTp : (matSqrt Qp)ᵀ = matSqrt Qp := by
      ext i j; have := congrFun (congrFun (matSqrt_isHermitian Qp) i) j
      simpa [Matrix.conjTranspose_apply, star_trivial] using this
    calc ‖matApply (matSqrtSafe Qp) w‖ ^ 2
        = inner ℝ (matApply (matSqrt Qp) w) (matApply (matSqrt Qp) w) := by
          rw [matSqrtSafe_eq_of_posSemidef hQnext_pd.posSemidef, real_inner_self_eq_norm_sq]
      _ = inner ℝ w (matApply (matSqrt Qp * matSqrt Qp) w) := by
          rw [matApply_mul, inner_matApply_transpose (matSqrt Qp), hTp, real_inner_comm]
      _ = inner ℝ w (matApply Qp w) := by
          rw [matSqrt_mul_self hQnext_pd.posSemidef]
  have hQp_H : Qp.IsHermitian := hQnext_pd.1
  have hQp_T : Qpᵀ = Qp := by
    ext i j; have := congrFun (congrFun hQp_H i) j
    simpa [Matrix.conjTranspose_apply, star_trivial] using this
  have hQp_inv_mul : Qp * Qp⁻¹ = 1 := Matrix.mul_nonsing_inv Qp (isUnit_iff_ne_zero.mpr (ne_of_gt hQnext_pd.det_pos))
  -- Expand `μp - v = (μ - v) - α • z` where `z = Qp⁻¹ * S * gHat`:
  let z : EuclideanSpace ℝ (Fin d) := matApply (Qp⁻¹ * S) gHat
  have hQp_z : matApply Qp z = matApply S gHat := by
    dsimp [z]; rw [← matApply_mul, ← Matrix.mul_assoc, hQp_inv_mul, Matrix.one_mul]
  have hμp_sub : μp - v = (μ - v) - P.α • z := by
    have hQp_def : Qp = S * (1 + P.β • MHat) * S := by dsimp [Qp, frameUpdateQM]; rw [hS_eq]
    dsimp [μp, frameUpdateQM, z]; rw [hS_eq, ← hQp_def]; abel
  have hquad_exp : inner ℝ (μp - v) (matApply Qp (μp - v)) =
      inner ℝ (μ - v) (matApply Qp (μ - v)) - 2 * P.α * inner ℝ (matApply S (μ - v)) gHat +
        P.α ^ 2 * inner ℝ z (matApply S gHat) := by
    rw [hμp_sub, matApply_sub, matApply_smul, hQp_z,
      inner_sub_left, inner_sub_right, inner_sub_right,
      inner_smul_left, inner_smul_right, inner_smul_left, inner_smul_right]
    simp only [conj_trivial]
    have hsym : inner ℝ z (matApply Qp (μ - v)) = inner ℝ (μ - v) (matApply S gHat) := by
      rw [inner_matApply_transpose Qp, hQp_T, hQp_z, real_inner_comm]
    have hSg : inner ℝ (μ - v) (matApply S gHat) = inner ℝ (matApply S (μ - v)) gHat := by
      rw [inner_matApply_transpose S, hST]
    rw [hsym, hSg]; ring
  have hQp_term : inner ℝ (μ - v) (matApply Qp (μ - v)) =
      ‖matApply S (μ - v)‖ ^ 2 + P.β * inner ℝ (matApply S (μ - v)) (matApply MHat (matApply S (μ - v))) := by
    have hQp_def : Qp = S * (1 + P.β • MHat) * S := by dsimp [Qp, frameUpdateQM]; rw [hS_eq]
    rw [hQp_def, matApply_mul, matApply_mul, inner_matApply_transpose S, hST,
      matApply_mat_add, matApply_one, matApply_mat_smul, inner_add_right, inner_smul_right,
      real_inner_self_eq_norm_sq]
  -- Now bound `0 ≤ ⟪z, S ĝ⟫ ≤ 2 ‖ĝ‖^2` using `1 + β M̂ ⪰ (1/2) I`!
  have hSz_eq : matApply (1 + P.β • MHat) (matApply S z) = gHat := by
    have h1 : matApply S (matApply (1 + P.β • MHat) (matApply S z)) = matApply S gHat := by
      rw [← matApply_mul, ← matApply_mul]
      have hQp_def : Qp = S * (1 + P.β • MHat) * S := by dsimp [Qp, frameUpdateQM]; rw [hS_eq]
      rw [← hQp_def]; exact hQp_z
    have hS_inv : S⁻¹ * S = 1 := Matrix.nonsing_inv_mul S (isUnit_iff_ne_zero.mpr (ne_of_gt hS_pd.det_pos))
    have h2 := congrArg (matApply S⁻¹) h1
    rw [← matApply_mul S⁻¹ S, hS_inv, matApply_one, ← matApply_mul S⁻¹ S, hS_inv, matApply_one] at h2
    exact h2
  have hSz_inner : inner ℝ z (matApply S gHat) = inner ℝ (matApply S z) gHat := by
    rw [inner_matApply_transpose S, hST]
  have hSz_lb : (1 / 2 : ℝ) * ‖matApply S z‖ ^ 2 ≤ inner ℝ (matApply S z) gHat := by
    have hq := (matLe_iff_quad (by
      ext i j; simp [Matrix.conjTranspose_apply, star_trivial, Matrix.one_apply, eq_comm]) h1M_pd.1).mp hlo (matApply S z)
    rw [matApply_mat_smul, matApply_one, inner_smul_right, real_inner_self_eq_norm_sq, hSz_eq] at hq
    exact hq
  have hrem_nn : 0 ≤ inner ℝ z (matApply S gHat) := by
    rw [hSz_inner]; linarith [sq_nonneg ‖matApply S z‖]
  have hrem_ub : inner ℝ z (matApply S gHat) ≤ 2 * ‖gHat‖ ^ 2 := by
    rw [hSz_inner]
    have hcs : inner ℝ (matApply S z) gHat ≤ ‖matApply S z‖ * ‖gHat‖ := real_inner_le_norm _ _
    have hnorm : ‖matApply S z‖ ≤ 2 * ‖gHat‖ := by
      by_cases h0 : ‖matApply S z‖ = 0
      · rw [h0]; positivity
      · have hpos : 0 < ‖matApply S z‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm h0)
        nlinarith
    nlinarith [norm_nonneg gHat]
  have hdiff_eq : (1 / 2 : ℝ) * ‖matApply (matSqrtSafe Qp) (μp - v)‖ ^ 2 -
      (1 / 2 : ℝ) * ‖matApply (matSqrtSafe Q) (μ - v)‖ ^ 2 -
      (-P.α * inner ℝ gHat (matApply (matSqrtSafe Q) (μ - v)) +
        P.β / 2 * inner ℝ (matApply (matSqrtSafe Q) (μ - v)) (matApply MHat (matApply (matSqrtSafe Q) (μ - v)))) =
      (P.α ^ 2 / 2) * inner ℝ z (matApply S gHat) := by
    rw [hnorm_Qp, hS_eq, hquad_exp, hQp_term, real_inner_comm gHat (matApply S (μ - v))]
    ring
  rw [hdiff_eq]
  constructor
  · exact mul_nonneg (by positivity) hrem_nn
  · have := mul_le_mul_of_nonneg_left hrem_ub (show 0 ≤ P.α ^ 2 / 2 by positivity)
    linarith

/-- Deterministic log-det trace bound along any prefix `j : Fin (P.nFrame + 1)`:
`β ∑_{t < j} tr M̂_t ≤ d log(2 H_0 / d) + β^2 ∑_{t < j} matFrobSq M̂_t`! -/
lemma log_det_step_bound (P : StageParams d) {Q MHat : Matrix (Fin d) (Fin d) ℝ}
    {μ gHat : EuclideanSpace ℝ (Fin d)}
    (hQpd : Q.PosDef) (hMH : MHat.IsHermitian) (hβM : P.β * matOpNorm MHat ≤ 1 / 4) :
    let Qp := (frameUpdateQM P Q μ gHat MHat).1
    P.β * MHat.trace - P.β ^ 2 * matFrobSq MHat ≤ Real.log Qp.det - Real.log Q.det := by
  dsimp only [frameUpdateQM]
  have hS_eq : matSqrtSafe Q = matSqrt Q := matSqrtSafe_eq_of_posSemidef hQpd.posSemidef
  rw [hS_eq]
  have hM_op : matOpNorm (P.β • MHat) ≤ 1 / 2 := by
    rw [matOpNorm_smul, abs_of_pos P.β_pos]; linarith
  have hβM_H : (P.β • MHat).IsHermitian := by
    ext i j; have := congrFun (congrFun hMH i) j
    simpa [Matrix.conjTranspose_apply, star_trivial, Matrix.smul_apply] using congrArg (P.β * ·) this
  obtain ⟨h1M_pd, hld⟩ := log_det_one_add_ge hβM_H hM_op
  have hdet_eq : (matSqrt Q * (1 + P.β • MHat) * matSqrt Q).det = Q.det * (1 + P.β • MHat).det := by
    rw [Matrix.det_mul, Matrix.det_mul, mul_right_comm, ← Matrix.det_mul, matSqrt_mul_self hQpd.posSemidef]
  have hlog_eq : Real.log (matSqrt Q * (1 + P.β • MHat) * matSqrt Q).det - Real.log Q.det =
      Real.log (1 + P.β • MHat).det := by
    rw [hdet_eq, Real.log_mul hQpd.det_pos.ne' h1M_pd.det_pos.ne', add_sub_cancel_left]
  rw [hlog_eq]
  have htr1 : (P.β • MHat).trace = P.β * MHat.trace := by
    simp [Matrix.trace, Finset.mul_sum]
  have htr2 : ((P.β • MHat) * (P.β • MHat)).trace = P.β ^ 2 * matFrobSq MHat := by
    unfold matFrobSq
    simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hji : MHat j i = MHat i j := by
      have := congrFun (congrFun hMH i) j
      simpa [Matrix.conjTranspose_apply, star_trivial] using this
    rw [hji]; ring
  rw [htr1, htr2] at hld
  exact hld

end OneStepAlgebra

/-! ### Part 3: Unified Predictable Bernstein Martingale Engine for `frameRunKernel` -/
section PredictableBernstein

variable {d : ℕ}

/-- Pad a length-`k` transcript to length `N` (used to pull `frameRunKernel_trajectory_spec`
back to any prefix `τ₁ : Transcript d k`). -/
def padTranscript {k N : ℕ} (_hk : k ≤ N) (τ₁ : Transcript d k) : Transcript d N :=
  fun i => if h : i.1 < k then τ₁ ⟨i.1, h⟩ else (((fun _ => 0), (fun _ => 0), 0), false)

lemma takeTranscript_padTranscript {k N : ℕ} (hk : k ≤ N) (τ₁ : Transcript d k) :
    takeTranscript k hk (padTranscript hk τ₁) = τ₁ := by
  funext i
  simp [takeTranscript, padTranscript, i.2]

/-- On any reachable non-done prefix `τ₁ : Transcript d k` (`k < P.nFrame`), the current state
of `frameRunSM P` is active and has `penMean ≤ 1`, and `toBM.choose` matches `radProj`! -/
lemma frameRun_prefix_ready (P : StageParams d) {k : ℕ} (hk : k < P.nFrame)
    (τ₁ : Transcript d k) :
    let sm := (frameRunSM P).runState (frameInitState P) τ₁
    FrameStateInv P sm ∧
    (frameIsDone P sm = false →
      frameActiveProp P (frameCurrQ sm) (frameCurrMu sm) ∧
      penMean P.G (frameCurrQ sm) (frameCurrMu sm) ≤ 1 ∧
      ∀ c : StepCoin d, ((frameRunKernel P).toBM ()).choose ⟨k, hk⟩ τ₁ c =
        radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0))) := by
  let τ : Transcript d P.nFrame := padTranscript hk.le τ₁
  have hst : (frameRunSM P).runState (frameInitState P) τ₁ =
      (frameRunKernel P).stateAt () k hk.le τ := by
    dsimp [HaltingKernel.stateAt, frameRunKernel, τ]
    rw [takeTranscript_padTranscript]
  have hsp := (frameRunKernel_trajectory_spec P τ).2.2.1 ⟨k, hk⟩
  rw [← hst] at hsp
  refine ⟨hsp.1, fun hnd => ?_⟩
  have ⟨hact, hp, _⟩ := hsp.2 hnd
  refine ⟨hact, hp, fun c => ?_⟩
  set sm := (frameRunSM P).runState (frameInitState P) τ₁
  change (if frameIsDone P sm = true then 0 else radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0))) = _
  rw [hnd]
  simp

/-- Helper: measurable centering of a bounded step observable on `FrameState d P.nFrame`. -/
noncomputable def frameStepCondMean (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (X : FrameState d P.nFrame → StepCoin d → Bool → ℝ) (s : FrameState d P.nFrame) : ℝ :=
  ∫ c, (let p := f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)))
    p * X s c true + (1 - p) * X s c false) ∂stepCoinLaw d

private lemma measurable_frameStepCondMean (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f)
    {X : FrameState d P.nFrame → StepCoin d → Bool → ℝ}
    (hX_meas : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => X q.1 q.2.1 q.2.2)) :
    Measurable (frameStepCondMean P f X) := by
  have hW : Measurable (fun p : FrameState d P.nFrame × StepCoin d => p.2.1 0) :=
    (measurable_pi_apply 0).comp (measurable_fst.comp measurable_snd)
  have hA : Measurable (fun p : FrameState d P.nFrame × StepCoin d => (matSqrtSafe (frameCurrQ p.1))⁻¹) :=
    (measurable_matInv d).comp ((measurable_matSqrtSafe d).comp (measurable_frameCurrQ.comp measurable_fst))
  have hp : Measurable (fun p : FrameState d P.nFrame × StepCoin d =>
      f (radProj P.G (frameCurrMu p.1 + matApply (matSqrtSafe (frameCurrQ p.1))⁻¹ (p.2.1 0)))) :=
    hf.1.comp (continuous_radProj.measurable.comp
      ((measurable_frameCurrMu.comp measurable_fst).add (measurable_matApply_pair.comp (hA.prodMk hW))))
  have hXt : Measurable (fun p : FrameState d P.nFrame × StepCoin d => X p.1 p.2 true) :=
    hX_meas.comp (measurable_fst.prodMk (measurable_snd.prodMk measurable_const))
  have hXf : Measurable (fun p : FrameState d P.nFrame × StepCoin d => X p.1 p.2 false) :=
    hX_meas.comp (measurable_fst.prodMk (measurable_snd.prodMk measurable_const))
  have hjoint : Measurable (Function.uncurry fun (s : FrameState d P.nFrame) (c : StepCoin d) =>
      f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0))) * X s c true +
      (1 - f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)))) * X s c false) :=
    (hp.mul hXt).add ((measurable_const.sub hp).mul hXf)
  exact (hjoint.stronglyMeasurable.integral_prod_right (ν := stepCoinLaw d)).measurable

/-- Helper: general predictable Bernstein wrapper for `frameRunKernel P` given pointwise bound `C`
and conditional centered `k`-th moment bound `k! b^k` on active states. -/
lemma frame_play_bernstein_core (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f)
    (X : FrameState d P.nFrame → StepCoin d → Bool → ℝ)
    (hX_meas : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => X q.1 q.2.1 q.2.2))
    (hX_done : ∀ s c bit, frameIsDone P s = true → X s c bit = 0)
    {C b : ℝ} (hC : 0 ≤ C) (hb : 0 < b)
    (hX_bd : ∀ s c bit, frameActiveProp P (frameCurrQ s) (frameCurrMu s) →
      penMean P.G (frameCurrQ s) (frameCurrMu s) ≤ 1 → |X s c bit| ≤ C)
    (hX_mom : ∀ s, frameActiveProp P (frameCurrQ s) (frameCurrMu s) →
      penMean P.G (frameCurrQ s) (frameCurrMu s) ≤ 1 →
      ∀ m : ℕ, 2 ≤ m →
        let μ := frameStepCondMean P f X s
        ∫ c, (let p := f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)))
          p * |X s c true - μ| ^ m + (1 - p) * |X s c false - μ| ^ m) ∂stepCoinLaw d ≤
          (Nat.factorial m : ℝ) * b ^ m)
    {u : ℝ} (hu : 0 ≤ u) :
    ((canMeasure ((frameRunKernel P).toBM ()) f)
      {τ | 4 * b * (Real.sqrt ((P.nFrame : ℝ) * u) + u) ≤
        |∑ m : Fin P.nFrame,
          let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
          (X sm (τ m).1 (τ m).2 - frameStepCondMean P f X sm)|}).toReal ≤
      2 * Real.exp (-u) := by
  let g : ∀ k : ℕ, k < P.nFrame → Transcript d k → StepCoin d → Bool → ℝ :=
    fun k _ τ₁ c bit =>
      let sm := (frameRunSM P).runState (frameInitState P) τ₁
      if frameIsDone P sm = true then 0 else X sm c bit - frameStepCondMean P f X sm
  have hsm_meas : ∀ k, Measurable (fun τ₁ : Transcript d k => (frameRunSM P).runState (frameInitState P) τ₁) :=
    fun k => ((frameRunSM P).measurable_runState k).comp (measurable_const.prodMk measurable_id)
  have hμ_meas := measurable_frameStepCondMean P hf hX_meas
  have hg_meas : ∀ k (hk : k < P.nFrame),
      Measurable (fun p : Transcript d k × StepCoin d × Bool => g k hk p.1 p.2.1 p.2.2) := fun k hk => by
    dsimp [g]
    have hsm : Measurable (fun p : Transcript d k × StepCoin d × Bool =>
        (frameRunSM P).runState (frameInitState P) p.1) := (hsm_meas k).comp measurable_fst
    exact Measurable.ite (((measurable_frameIsDone P).comp hsm) (measurableSet_singleton true))
      measurable_const
      ((hX_meas.comp (hsm.prodMk measurable_snd)).sub (hμ_meas.comp hsm))
  have hg_bd : ∀ k (hk : k < P.nFrame), ∃ C_k : ℝ, ∀ τ₁ c bit, |g k hk τ₁ c bit| ≤ C_k := fun k hk => by
    refine ⟨2 * C, fun τ₁ c bit => ?_⟩
    dsimp [g]
    set sm := (frameRunSM P).runState (frameInitState P) τ₁
    by_cases hd : frameIsDone P sm = true
    · simp only [hd, ↓reduceIte, abs_zero]; positivity
    · have hnd : frameIsDone P sm = false := by cases h : frameIsDone P sm <;> [rfl; exact absurd h hd]
      simp only [hnd, Bool.false_eq_true, ↓reduceIte]
      obtain ⟨hact, hp, _⟩ := (frameRun_prefix_ready P hk τ₁).2 hnd
      have h1 : |X sm c bit| ≤ C := hX_bd sm c bit hact hp
      have h2 : |frameStepCondMean P f X sm| ≤ C := by
        dsimp [frameStepCondMean]
        calc |∫ c' : StepCoin d,
              (f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c'.1 0))) * X sm c' true +
                (1 - f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c'.1 0)))) * X sm c' false) ∂stepCoinLaw d|
            ≤ ∫ c' : StepCoin d,
              |f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c'.1 0))) * X sm c' true +
                (1 - f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c'.1 0)))) * X sm c' false| ∂stepCoinLaw d :=
              abs_integral_le_integral_abs
          _ ≤ ∫ _c' : StepCoin d, C ∂stepCoinLaw d :=
              integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
                (integrable_const C) (Filter.Eventually.of_forall fun c' => by
                  set x' := radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c'.1 0))
                  have hpb := hf.2.2 x' (radProj_mem_unitBall P.hG0 P.hG1 _)
                  calc |f x' * X sm c' true + (1 - f x') * X sm c' false|
                      ≤ |f x' * X sm c' true| + |(1 - f x') * X sm c' false| := abs_add_le _ _
                    _ = f x' * |X sm c' true| + (1 - f x') * |X sm c' false| := by
                        rw [abs_mul, abs_mul, abs_of_nonneg hpb.1, abs_of_nonneg (sub_nonneg.mpr hpb.2)]
                    _ ≤ f x' * C + (1 - f x') * C :=
                        add_le_add (mul_le_mul_of_nonneg_left (hX_bd sm c' true hact hp) hpb.1)
                          (mul_le_mul_of_nonneg_left (hX_bd sm c' false hact hp) (by linarith))
                    _ = C := by ring)
          _ = C := by rw [integral_const, probReal_univ, one_smul]
      linarith [abs_sub (X sm c bit) (frameStepCondMean P f X sm)]
  have hzero : ∀ k (hk : k < P.nFrame) (τ₁ : Transcript d k),
      ∫ c, (f (((frameRunKernel P).toBM ()).choose ⟨k, hk⟩ τ₁ c) * g k hk τ₁ c true +
        (1 - f (((frameRunKernel P).toBM ()).choose ⟨k, hk⟩ τ₁ c)) * g k hk τ₁ c false) ∂stepCoinLaw d = 0 := by
    intro k hk τ₁
    set sm := (frameRunSM P).runState (frameInitState P) τ₁
    by_cases hd : frameIsDone P sm = true
    · simp [g, sm, hd]
    · have hnd : frameIsDone P sm = false := by cases h : frameIsDone P sm <;> [rfl; exact absurd h hd]
      obtain ⟨hact, hp, hch⟩ := (frameRun_prefix_ready P hk τ₁).2 hnd
      have hrew : (fun c : StepCoin d =>
          f (((frameRunKernel P).toBM ()).choose ⟨k, hk⟩ τ₁ c) * g k hk τ₁ c true +
          (1 - f (((frameRunKernel P).toBM ()).choose ⟨k, hk⟩ τ₁ c)) * g k hk τ₁ c false) =
          fun c => (f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0))) * X sm c true +
            (1 - f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0)))) * X sm c false) -
            frameStepCondMean P f X sm := by
        funext c; dsimp only [g]
        rw [hch c, show (frameRunSM P).runState (frameInitState P) τ₁ = sm from rfl, hnd]
        simp only [Bool.false_eq_true, ↓reduceIte]; ring
      rw [hrew]
      have hW_meas : Measurable (fun c : StepCoin d => c.1 0) :=
        (measurable_pi_apply 0).comp measurable_fst
      have hp_meas : Measurable (fun c : StepCoin d =>
          f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0)))) :=
        hf.1.comp (continuous_radProj.measurable.comp
          ((continuous_const.add (continuous_matApply _)).measurable.comp hW_meas))
      have hint1 : Integrable (fun c : StepCoin d =>
          f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0))) * X sm c true +
          (1 - f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0)))) * X sm c false)
          (stepCoinLaw d) :=
        Integrable.of_bound
          ((hp_meas.mul (hX_meas.comp (measurable_const.prodMk (measurable_id.prodMk measurable_const)))).add
            ((measurable_const.sub hp_meas).mul (hX_meas.comp (measurable_const.prodMk (measurable_id.prodMk measurable_const))))).aestronglyMeasurable
          C (Filter.Eventually.of_forall fun c => by
            set x := radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0))
            have hpb := hf.2.2 x (radProj_mem_unitBall P.hG0 P.hG1 _)
            rw [Real.norm_eq_abs]
            calc |f x * X sm c true + (1 - f x) * X sm c false|
                ≤ f x * |X sm c true| + (1 - f x) * |X sm c false| := by
                  calc |f x * X sm c true + (1 - f x) * X sm c false|
                      ≤ |f x * X sm c true| + |(1 - f x) * X sm c false| := abs_add_le _ _
                    _ = _ := by rw [abs_mul, abs_mul, abs_of_nonneg hpb.1, abs_of_nonneg (sub_nonneg.mpr hpb.2)]
              _ ≤ f x * C + (1 - f x) * C := add_le_add (mul_le_mul_of_nonneg_left (hX_bd sm c true hact hp) hpb.1)
                  (mul_le_mul_of_nonneg_left (hX_bd sm c false hact hp) (by linarith))
              _ = C := by ring)
      rw [integral_sub hint1 (integrable_const _), integral_const, probReal_univ, one_smul]
      exact sub_self _
  have hmom : ∀ k (hk : k < P.nFrame) (m : ℕ), 2 ≤ m → ∀ τ₁ : Transcript d k,
      ∫ c, (f (((frameRunKernel P).toBM ()).choose ⟨k, hk⟩ τ₁ c) * |g k hk τ₁ c true| ^ m +
        (1 - f (((frameRunKernel P).toBM ()).choose ⟨k, hk⟩ τ₁ c)) * |g k hk τ₁ c false| ^ m) ∂stepCoinLaw d ≤
        (Nat.factorial m : ℝ) * b ^ m := by
    intro k hk m hm τ₁
    set sm := (frameRunSM P).runState (frameInitState P) τ₁
    by_cases hd : frameIsDone P sm = true
    · simp only [g, sm, hd, ↓reduceIte, abs_zero, zero_pow (by omega : m ≠ 0), mul_zero, add_zero, integral_zero]
      positivity
    · have hnd : frameIsDone P sm = false := by cases h : frameIsDone P sm <;> [rfl; exact absurd h hd]
      obtain ⟨hact, hp, hch⟩ := (frameRun_prefix_ready P hk τ₁).2 hnd
      have hrew : (fun c : StepCoin d =>
          f (((frameRunKernel P).toBM ()).choose ⟨k, hk⟩ τ₁ c) * |g k hk τ₁ c true| ^ m +
          (1 - f (((frameRunKernel P).toBM ()).choose ⟨k, hk⟩ τ₁ c)) * |g k hk τ₁ c false| ^ m) =
          fun c => f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0))) *
            |X sm c true - frameStepCondMean P f X sm| ^ m +
          (1 - f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0)))) *
            |X sm c false - frameStepCondMean P f X sm| ^ m := by
        funext c; dsimp only [g]
        rw [hch c, show (frameRunSM P).runState (frameInitState P) τ₁ = sm from rfl, hnd]
        simp only [Bool.false_eq_true, ↓reduceIte]
      rw [hrew]
      exact hX_mom sm hact hp m hm
  have hbern := canMeasure_bernstein_subexp ((frameRunKernel P).toBM ()) hf P.nFrame le_rfl
    g hg_meas hb hg_bd hzero hmom hu
  have hset_eq : {τ : Transcript d P.nFrame | 4 * b * (Real.sqrt ((P.nFrame : ℝ) * u) + u) ≤
      |∑ m : Fin P.nFrame,
        let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
        (X sm (τ m).1 (τ m).2 - frameStepCondMean P f X sm)|} =
      {τ | 4 * b * (Real.sqrt ((P.nFrame : ℝ) * u) + u) ≤
        |∑ k : Fin P.nFrame, g k.1 k.2 (takeTranscript k.1 k.2.le τ) (τ k).1 (τ k).2|} := by
    ext τ
    have hsum : (∑ m : Fin P.nFrame,
        let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
        (X sm (τ m).1 (τ m).2 - frameStepCondMean P f X sm)) =
        ∑ k : Fin P.nFrame, g k.1 k.2 (takeTranscript k.1 k.2.le τ) (τ k).1 (τ k).2 := by
      refine Finset.sum_congr rfl fun k _ => ?_
      dsimp only [g, HaltingKernel.stateAt, frameRunKernel]
      set sm := (frameRunSM P).runState (frameInitState P) (takeTranscript k.1 k.2.le τ)
      by_cases hd : frameIsDone P sm = true
      · simp only [hd, ↓reduceIte, hX_done sm _ _ hd]
        have hcm0 : frameStepCondMean P f X sm = 0 := by
          unfold frameStepCondMean; simp [hX_done sm _ _ hd]
        rw [hcm0, sub_zero]
      · have hnd : frameIsDone P sm = false := by cases h : frameIsDone P sm <;> [rfl; exact absurd h hd]
        simp only [hnd, Bool.false_eq_true, ↓reduceIte]
    simp only [Set.mem_ofPred_eq, hsum]
  rwa [hset_eq]

/-- **Predictable Bernstein Bound — Linear Estimator**:
for any predictable weight `w : FrameState d P.nFrame → ℝ` with `|w s| ≤ B_w` (and `w s = 0` when
`frameIsDone P s = true`) and unit direction `dir : FrameState d P.nFrame → ℝ^d` (`‖dir s‖ ≤ 1`),
the centered clipped linear noise sum has sub-exponential tail with scale `640 B_w L`! -/
theorem frame_play_bernstein_lin (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f)
    {w : FrameState d P.nFrame → ℝ} {dir : FrameState d P.nFrame → EuclideanSpace ℝ (Fin d)}
    (hw_meas : Measurable w) (hdir_meas : Measurable dir)
    (hw_done : ∀ s, frameIsDone P s = true → w s = 0)
    {B_w : ℝ} (hBw : 0 < B_w) (hw_bd : ∀ s, |w s| ≤ B_w)
    (hdir_bd : ∀ s, ‖dir s‖ ≤ 1)
    {u : ℝ} (hu : 0 ≤ u) :
    let X : FrameState d P.nFrame → StepCoin d → Bool → ℝ := fun s c bit =>
      w s * ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
        radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
        (if bit then 1 else 0) * inner ℝ (dir s) (c.1 0))
    ((canMeasure ((frameRunKernel P).toBM ()) f)
      {τ | 4 * (640 * B_w * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u) ≤
        |∑ m : Fin P.nFrame,
          let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
          (X sm (τ m).1 (τ m).2 - frameStepCondMean P f X sm)|}).toReal ≤
      2 * Real.exp (-u) := by
  intro X
  have hW : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => q.2.1.1 0) :=
    (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_fst.comp measurable_snd))
  have hQ : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => frameCurrQ q.1) :=
    measurable_frameCurrQ.comp measurable_fst
  have hμ : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => frameCurrMu q.1) :=
    measurable_frameCurrMu.comp measurable_fst
  have hX_meas : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => X q.1 q.2.1 q.2.2) := by
    have hclip : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool =>
        if ‖q.2.1.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) :=
      Measurable.ite (measurableSet_le (continuous_norm.measurable.comp hW) measurable_const) measurable_const measurable_const
    have hrX : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool =>
        radScale P.G (frameCurrMu q.1 + matApply (matSqrtSafe (frameCurrQ q.1))⁻¹ (q.2.1.1 0))) :=
      continuous_radScale.measurable.comp (hμ.add (measurable_matApply_pair.comp
        (((measurable_matInv d).comp ((measurable_matSqrtSafe d).comp hQ)).prodMk hW)))
    have hZ : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => if q.2.2 = true then (1 : ℝ) else 0) :=
      Measurable.ite ((measurable_snd.comp measurable_snd) (measurableSet_singleton true)) measurable_const measurable_const
    have hinn : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => inner ℝ (dir q.1) (q.2.1.1 0)) :=
      continuous_inner.measurable.comp ((hdir_meas.comp measurable_fst).prodMk hW)
    exact (hw_meas.comp measurable_fst).mul (((hclip.mul hrX).mul hZ).mul hinn)
  have hL0 := P.L_pos
  have hd0 := P.d_pos
  refine frame_play_bernstein_core P hf X hX_meas
    (fun s c bit hd => by dsimp [X]; rw [hw_done s hd, zero_mul])
    (C := B_w * (20 * Real.sqrt d * P.L ^ 2)) (b := 640 * B_w * P.L)
    (by positivity) (by positivity)
    (fun s c bit hact hp => by
      dsimp [X]; rw [abs_mul]
      refine mul_le_mul (hw_bd s) ?_ (abs_nonneg _) hBw.le
      by_cases hw : ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L
      · have h1 := radScale_le_ten_L_of_clip P hact hp hw
        have h2 : |inner ℝ (dir s) (c.1 0)| ≤ 2 * Real.sqrt d * P.L := by
          have := abs_real_inner_le_norm (dir s) (c.1 0); have := hdir_bd s; nlinarith [norm_nonneg (c.1 0)]
        cases bit
        · simp [hw]; positivity
        · simp only [hw, ↓reduceIte, one_mul, mul_one]
          rw [abs_mul, abs_of_pos (radScale_pos _ _)]
          calc _ ≤ (10 * P.L) * (2 * Real.sqrt d * P.L) := mul_le_mul h1 h2 (abs_nonneg _) (by positivity)
            _ = 20 * Real.sqrt d * P.L ^ 2 := by ring
      · simp [hw]; positivity)
    (fun s hact hp m hm => by
      have hmom := (frameStep_subexp_moments P hf hact hp (hdir_bd s) hm).1
      dsimp only at hmom ⊢
      have hcm_eq : frameStepCondMean P f X s =
          w s * ∫ c, (f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0))) *
              ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
                (if true then 1 else 0) * inner ℝ (dir s) (c.1 0)) +
            (1 - f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)))) *
              ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
                (if false then 1 else 0) * inner ℝ (dir s) (c.1 0))) ∂stepCoinLaw d := by
        unfold frameStepCondMean
        rw [← integral_const_mul]
        refine integral_congr_ae (Filter.Eventually.of_forall fun c => by dsimp [X]; ring)
      set m0 := ∫ c, (f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0))) *
            ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
              radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
              (if true then 1 else 0) * inner ℝ (dir s) (c.1 0)) +
          (1 - f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)))) *
            ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
              radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
              (if false then 1 else 0) * inner ℝ (dir s) (c.1 0))) ∂stepCoinLaw d
      have hfactor : ∀ c : StepCoin d,
          let p := f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)))
          p * |X s c true - frameStepCondMean P f X s| ^ m + (1 - p) * |X s c false - frameStepCondMean P f X s| ^ m =
          |w s| ^ m * (p * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
                (if true then 1 else 0) * inner ℝ (dir s) (c.1 0) - m0| ^ m +
            (1 - p) * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
                (if false then 1 else 0) * inner ℝ (dir s) (c.1 0) - m0| ^ m) := fun c => by
        dsimp only [X]; rw [hcm_eq]
        have h1 : ∀ a : ℝ, |w s * a - w s * m0| ^ m = |w s| ^ m * |a - m0| ^ m := fun a => by
          rw [← mul_sub, abs_mul, mul_pow]
        rw [h1, h1]; ring
      calc _ = |w s| ^ m * ∫ c, (let p := f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)))
            p * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
                (if true then 1 else 0) * inner ℝ (dir s) (c.1 0) - m0| ^ m +
            (1 - p) * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
                (if false then 1 else 0) * inner ℝ (dir s) (c.1 0) - m0| ^ m) ∂stepCoinLaw d := by
            rw [← integral_const_mul]; exact integral_congr_ae (Filter.Eventually.of_forall hfactor)
        _ ≤ B_w ^ m * ((Nat.factorial m : ℝ) * (640 * P.L) ^ m) :=
            mul_le_mul (pow_le_pow_left₀ (abs_nonneg _) (hw_bd s) m) hmom
              (integral_nonneg fun c => by
                dsimp only [Pi.zero_apply]
                have hc := hf.2.2 (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)))
                  (radProj_mem_unitBall P.hG0 P.hG1 _)
                exact add_nonneg (mul_nonneg hc.1 (pow_nonneg (abs_nonneg _) m))
                  (mul_nonneg (by linarith) (pow_nonneg (abs_nonneg _) m))) (pow_nonneg hBw.le m)
        _ = (Nat.factorial m : ℝ) * (640 * B_w * P.L) ^ m := by
            have h640 : (640 * B_w * P.L) ^ m = B_w ^ m * (640 * P.L) ^ m := by
              rw [← mul_pow]; congr 1; ring
            rw [h640]; ring) hu

/-- **Predictable Bernstein Bound — Quadratic Estimator**:
for any predictable weight `|w s| ≤ B_w` (`w s = 0` when done) and unit direction `‖dir s‖ ≤ 1`,
the centered clipped quadratic noise sum has sub-exponential tail with scale `640 B_w L`! -/
theorem frame_play_bernstein_quad (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f)
    {w : FrameState d P.nFrame → ℝ} {dir : FrameState d P.nFrame → EuclideanSpace ℝ (Fin d)}
    (hw_meas : Measurable w) (hdir_meas : Measurable dir)
    (hw_done : ∀ s, frameIsDone P s = true → w s = 0)
    {B_w : ℝ} (hBw : 0 < B_w) (hw_bd : ∀ s, |w s| ≤ B_w)
    (hdir_bd : ∀ s, ‖dir s‖ ≤ 1)
    {u : ℝ} (hu : 0 ≤ u) :
    let X : FrameState d P.nFrame → StepCoin d → Bool → ℝ := fun s c bit =>
      w s * ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
        radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
        (if bit then 1 else 0) * ((inner ℝ (dir s) (c.1 0)) ^ 2 - 1))
    ((canMeasure ((frameRunKernel P).toBM ()) f)
      {τ | 4 * (640 * B_w * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u) ≤
        |∑ m : Fin P.nFrame,
          let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
          (X sm (τ m).1 (τ m).2 - frameStepCondMean P f X sm)|}).toReal ≤
      2 * Real.exp (-u) := by
  intro X
  have hW : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => q.2.1.1 0) :=
    (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_fst.comp measurable_snd))
  have hQ : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => frameCurrQ q.1) :=
    measurable_frameCurrQ.comp measurable_fst
  have hμ : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => frameCurrMu q.1) :=
    measurable_frameCurrMu.comp measurable_fst
  have hX_meas : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => X q.1 q.2.1 q.2.2) := by
    have hclip : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool =>
        if ‖q.2.1.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) :=
      Measurable.ite (measurableSet_le (continuous_norm.measurable.comp hW) measurable_const) measurable_const measurable_const
    have hrX : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool =>
        radScale P.G (frameCurrMu q.1 + matApply (matSqrtSafe (frameCurrQ q.1))⁻¹ (q.2.1.1 0))) :=
      continuous_radScale.measurable.comp (hμ.add (measurable_matApply_pair.comp
        (((measurable_matInv d).comp ((measurable_matSqrtSafe d).comp hQ)).prodMk hW)))
    have hZ : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => if q.2.2 = true then (1 : ℝ) else 0) :=
      Measurable.ite ((measurable_snd.comp measurable_snd) (measurableSet_singleton true)) measurable_const measurable_const
    have hq : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => (inner ℝ (dir q.1) (q.2.1.1 0)) ^ 2 - 1) :=
      ((continuous_inner.measurable.comp ((hdir_meas.comp measurable_fst).prodMk hW)).pow_const 2).sub measurable_const
    exact (hw_meas.comp measurable_fst).mul (((hclip.mul hrX).mul hZ).mul hq)
  have hL0 := P.L_pos
  have hd0 := P.d_pos
  refine frame_play_bernstein_core P hf X hX_meas
    (fun s c bit hd => by dsimp [X]; rw [hw_done s hd, zero_mul])
    (C := B_w * (50 * (d : ℝ) * P.L ^ 3)) (b := 640 * B_w * P.L)
    (by positivity) (by positivity)
    (fun s c bit hact hp => by
      dsimp [X]; rw [abs_mul]
      refine mul_le_mul (hw_bd s) ?_ (abs_nonneg _) hBw.le
      by_cases hw : ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L
      · have h1 := radScale_le_ten_L_of_clip P hact hp hw
        have h2 : |(inner ℝ (dir s) (c.1 0)) ^ 2 - 1| ≤ 5 * (d : ℝ) * P.L ^ 2 := by
          have h3 : (inner ℝ (dir s) (c.1 0)) ^ 2 ≤ 4 * (d : ℝ) * P.L ^ 2 := by
            rw [← sq_abs]
            calc |inner ℝ (dir s) (c.1 0)| ^ 2 ≤ (2 * Real.sqrt d * P.L) ^ 2 :=
                  pow_le_pow_left₀ (abs_nonneg _) (by
                    have := abs_real_inner_le_norm (dir s) (c.1 0); have := hdir_bd s; nlinarith [norm_nonneg (c.1 0)]) 2
              _ = 4 * (d : ℝ) * P.L ^ 2 := by rw [mul_pow, mul_pow, Real.sq_sqrt hd0.le]; ring
          have hdL : (1 : ℝ) ≤ (d : ℝ) * P.L ^ 2 := by
            have := one_le_pow₀ P.L_ge_one (n := 2); nlinarith [P.d_ge_one]
          rw [abs_le]; constructor <;> nlinarith [sq_nonneg (inner ℝ (dir s) (c.1 0))]
        cases bit
        · simp [hw]; positivity
        · simp only [hw, ↓reduceIte, one_mul, mul_one]
          rw [abs_mul, abs_of_pos (radScale_pos _ _)]
          calc _ ≤ (10 * P.L) * (5 * (d : ℝ) * P.L ^ 2) := mul_le_mul h1 h2 (abs_nonneg _) (by positivity)
            _ = 50 * (d : ℝ) * P.L ^ 3 := by ring
      · simp [hw]; positivity)
    (fun s hact hp m hm => by
      have hmom := (frameStep_subexp_moments P hf hact hp (hdir_bd s) hm).2.1
      dsimp only at hmom ⊢
      have hcm_eq : frameStepCondMean P f X s =
          w s * ∫ c, (f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0))) *
              ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
                (if true then 1 else 0) * ((inner ℝ (dir s) (c.1 0)) ^ 2 - 1)) +
            (1 - f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)))) *
              ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
                (if false then 1 else 0) * ((inner ℝ (dir s) (c.1 0)) ^ 2 - 1))) ∂stepCoinLaw d := by
        unfold frameStepCondMean; rw [← integral_const_mul]
        refine integral_congr_ae (Filter.Eventually.of_forall fun c => by dsimp [X]; ring)
      set m0 := ∫ c, (f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0))) *
            ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
              radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
              (if true then 1 else 0) * ((inner ℝ (dir s) (c.1 0)) ^ 2 - 1)) +
          (1 - f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)))) *
            ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
              radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
              (if false then 1 else 0) * ((inner ℝ (dir s) (c.1 0)) ^ 2 - 1))) ∂stepCoinLaw d
      have hfactor : ∀ c : StepCoin d,
          let p := f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)))
          p * |X s c true - frameStepCondMean P f X s| ^ m + (1 - p) * |X s c false - frameStepCondMean P f X s| ^ m =
          |w s| ^ m * (p * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
                (if true then 1 else 0) * ((inner ℝ (dir s) (c.1 0)) ^ 2 - 1) - m0| ^ m +
            (1 - p) * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
                (if false then 1 else 0) * ((inner ℝ (dir s) (c.1 0)) ^ 2 - 1) - m0| ^ m) := fun c => by
        dsimp only [X]; rw [hcm_eq]
        have h1 : ∀ a : ℝ, |w s * a - w s * m0| ^ m = |w s| ^ m * |a - m0| ^ m := fun a => by
          rw [← mul_sub, abs_mul, mul_pow]
        rw [h1, h1]; ring
      calc _ = |w s| ^ m * ∫ c, (let p := f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)))
            p * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
                (if true then 1 else 0) * ((inner ℝ (dir s) (c.1 0)) ^ 2 - 1) - m0| ^ m +
            (1 - p) * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
                (if false then 1 else 0) * ((inner ℝ (dir s) (c.1 0)) ^ 2 - 1) - m0| ^ m) ∂stepCoinLaw d := by
            rw [← integral_const_mul]; exact integral_congr_ae (Filter.Eventually.of_forall hfactor)
        _ ≤ B_w ^ m * ((Nat.factorial m : ℝ) * (640 * P.L) ^ m) :=
            mul_le_mul (pow_le_pow_left₀ (abs_nonneg _) (hw_bd s) m) hmom
              (integral_nonneg fun c => by
                dsimp only [Pi.zero_apply]
                have hc := hf.2.2 (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)))
                  (radProj_mem_unitBall P.hG0 P.hG1 _)
                exact add_nonneg (mul_nonneg hc.1 (pow_nonneg (abs_nonneg _) m))
                  (mul_nonneg (by linarith) (pow_nonneg (abs_nonneg _) m))) (pow_nonneg hBw.le m)
        _ = (Nat.factorial m : ℝ) * (640 * B_w * P.L) ^ m := by
            have h640 : (640 * B_w * P.L) ^ m = B_w ^ m * (640 * P.L) ^ m := by
              rw [← mul_pow]; congr 1; ring
            rw [h640]; ring) hu

/-- **Predictable Bernstein Bound — Trace Estimator**:
for any predictable indicator/weight `|w s| ≤ B_w` (`w s = 0` when done), the centered clipped
trace noise sum `∑ w(s) clip * radScale * Z * (‖W‖^2 - d)` has sub-exponential tail with scale
`640 B_w d L`! -/
theorem frame_play_bernstein_tr (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f)
    {w : FrameState d P.nFrame → ℝ} (hw_meas : Measurable w)
    (hw_done : ∀ s, frameIsDone P s = true → w s = 0)
    {B_w : ℝ} (hBw : 0 < B_w) (hw_bd : ∀ s, |w s| ≤ B_w)
    {u : ℝ} (hu : 0 ≤ u) :
    let X : FrameState d P.nFrame → StepCoin d → Bool → ℝ := fun s c bit =>
      w s * ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
        radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
        (if bit then 1 else 0) * (‖c.1 0‖ ^ 2 - (d : ℝ)))
    ((canMeasure ((frameRunKernel P).toBM ()) f)
      {τ | 4 * (640 * B_w * (d : ℝ) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u) ≤
        |∑ m : Fin P.nFrame,
          let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
          (X sm (τ m).1 (τ m).2 - frameStepCondMean P f X sm)|}).toReal ≤
      2 * Real.exp (-u) := by
  intro X
  have hW : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => q.2.1.1 0) :=
    (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_fst.comp measurable_snd))
  have hQ : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => frameCurrQ q.1) :=
    measurable_frameCurrQ.comp measurable_fst
  have hμ : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => frameCurrMu q.1) :=
    measurable_frameCurrMu.comp measurable_fst
  have hX_meas : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => X q.1 q.2.1 q.2.2) := by
    have hclip : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool =>
        if ‖q.2.1.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) :=
      Measurable.ite (measurableSet_le (continuous_norm.measurable.comp hW) measurable_const) measurable_const measurable_const
    have hrX : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool =>
        radScale P.G (frameCurrMu q.1 + matApply (matSqrtSafe (frameCurrQ q.1))⁻¹ (q.2.1.1 0))) :=
      continuous_radScale.measurable.comp (hμ.add (measurable_matApply_pair.comp
        (((measurable_matInv d).comp ((measurable_matSqrtSafe d).comp hQ)).prodMk hW)))
    have hZ : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => if q.2.2 = true then (1 : ℝ) else 0) :=
      Measurable.ite ((measurable_snd.comp measurable_snd) (measurableSet_singleton true)) measurable_const measurable_const
    have htr : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => ‖q.2.1.1 0‖ ^ 2 - (d : ℝ)) :=
      ((continuous_norm.pow 2).sub continuous_const).measurable.comp hW
    exact (hw_meas.comp measurable_fst).mul (((hclip.mul hrX).mul hZ).mul htr)
  have hL0 := P.L_pos
  have hd0 := P.d_pos
  refine frame_play_bernstein_core P hf X hX_meas
    (fun s c bit hd => by dsimp [X]; rw [hw_done s hd, zero_mul])
    (C := B_w * (50 * (d : ℝ) * P.L ^ 3)) (b := 640 * B_w * (d : ℝ) * P.L)
    (by positivity) (by positivity)
    (fun s c bit hact hp => by
      dsimp [X]; rw [abs_mul]
      refine mul_le_mul (hw_bd s) ?_ (abs_nonneg _) hBw.le
      by_cases hw : ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L
      · have h1 := radScale_le_ten_L_of_clip P hact hp hw
        have h2 : |‖c.1 0‖ ^ 2 - (d : ℝ)| ≤ 5 * (d : ℝ) * P.L ^ 2 := by
          have h3 : ‖c.1 0‖ ^ 2 ≤ 4 * (d : ℝ) * P.L ^ 2 := by
            calc ‖c.1 0‖ ^ 2 ≤ (2 * Real.sqrt d * P.L) ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hw 2
              _ = 4 * (d : ℝ) * P.L ^ 2 := by rw [mul_pow, mul_pow, Real.sq_sqrt hd0.le]; ring
          have hL2 : (1 : ℝ) ≤ P.L ^ 2 := one_le_pow₀ P.L_ge_one
          have hdL : (d : ℝ) ≤ (d : ℝ) * P.L ^ 2 := by nlinarith
          rw [abs_le]; constructor <;> nlinarith [sq_nonneg ‖c.1 0‖]
        cases bit
        · simp [hw]; positivity
        · simp only [hw, ↓reduceIte, one_mul, mul_one]
          rw [abs_mul, abs_of_pos (radScale_pos _ _)]
          calc _ ≤ (10 * P.L) * (5 * (d : ℝ) * P.L ^ 2) := mul_le_mul h1 h2 (abs_nonneg _) (by positivity)
            _ = 50 * (d : ℝ) * P.L ^ 3 := by ring
      · simp [hw]; positivity)
    (fun s hact hp m hm => by
      have hmom := (frameStep_subexp_moments P hf hact hp (u := 0) (by simp) hm).2.2
      dsimp only at hmom ⊢
      have hcm_eq : frameStepCondMean P f X s =
          w s * ∫ c, (f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0))) *
              ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
                (if true then 1 else 0) * (‖c.1 0‖ ^ 2 - (d : ℝ))) +
            (1 - f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)))) *
              ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
                (if false then 1 else 0) * (‖c.1 0‖ ^ 2 - (d : ℝ)))) ∂stepCoinLaw d := by
        unfold frameStepCondMean; rw [← integral_const_mul]
        refine integral_congr_ae (Filter.Eventually.of_forall fun c => by dsimp [X]; ring)
      set m0 := ∫ c, (f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0))) *
            ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
              radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
              (if true then 1 else 0) * (‖c.1 0‖ ^ 2 - (d : ℝ))) +
          (1 - f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)))) *
            ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
              radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
              (if false then 1 else 0) * (‖c.1 0‖ ^ 2 - (d : ℝ)))) ∂stepCoinLaw d
      have hfactor : ∀ c : StepCoin d,
          let p := f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)))
          p * |X s c true - frameStepCondMean P f X s| ^ m + (1 - p) * |X s c false - frameStepCondMean P f X s| ^ m =
          |w s| ^ m * (p * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
                (if true then 1 else 0) * (‖c.1 0‖ ^ 2 - (d : ℝ)) - m0| ^ m +
            (1 - p) * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
                (if false then 1 else 0) * (‖c.1 0‖ ^ 2 - (d : ℝ)) - m0| ^ m) := fun c => by
        dsimp only [X]; rw [hcm_eq]
        have h1 : ∀ a : ℝ, |w s * a - w s * m0| ^ m = |w s| ^ m * |a - m0| ^ m := fun a => by
          rw [← mul_sub, abs_mul, mul_pow]
        rw [h1, h1]; ring
      calc _ = |w s| ^ m * ∫ c, (let p := f (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)))
            p * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
                (if true then 1 else 0) * (‖c.1 0‖ ^ 2 - (d : ℝ)) - m0| ^ m +
            (1 - p) * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
                (if false then 1 else 0) * (‖c.1 0‖ ^ 2 - (d : ℝ)) - m0| ^ m) ∂stepCoinLaw d := by
            rw [← integral_const_mul]; exact integral_congr_ae (Filter.Eventually.of_forall hfactor)
        _ ≤ B_w ^ m * ((Nat.factorial m : ℝ) * (640 * (d : ℝ) * P.L) ^ m) :=
            mul_le_mul (pow_le_pow_left₀ (abs_nonneg _) (hw_bd s) m) hmom
              (integral_nonneg fun c => by
                dsimp only [Pi.zero_apply]
                have hc := hf.2.2 (radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)))
                  (radProj_mem_unitBall P.hG0 P.hG1 _)
                exact add_nonneg (mul_nonneg hc.1 (pow_nonneg (abs_nonneg _) m))
                  (mul_nonneg (by linarith) (pow_nonneg (abs_nonneg _) m))) (pow_nonneg hBw.le m)
        _ = (Nat.factorial m : ℝ) * (640 * B_w * (d : ℝ) * P.L) ^ m := by
            have h640 : (640 * B_w * (d : ℝ) * P.L) ^ m = B_w ^ m * (640 * (d : ℝ) * P.L) ^ m := by
              rw [← mul_pow]; congr 1; ring
            rw [h640]; ring) hu

/-- Exact connection between `frameStepCondMean` on `stepCoinLaw d` and the `stdGauss d` clipping-bias
integrals of `frameStep_clip_bias`, for linear, quadratic (`‖u‖ = 1`), and trace observables! -/
lemma frameStepCondMean_bias_bounds (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {Q : Matrix (Fin d) (Fin d) ℝ} {μ : EuclideanSpace ℝ (Fin d)}
    (hact : frameActiveProp P Q μ) (hp : penMean P.G Q μ ≤ 1) (hL2 : 2 ≤ P.L) :
    let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)
    (∀ u : EuclideanSpace ℝ (Fin d), ‖u‖ ≤ 1 →
      |inner ℝ (penGrad P.G Q μ) u +
        ∫ c, (f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0))) *
          ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
            radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if true then 1 else 0) * inner ℝ u (c.1 0)) +
          (1 - f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)))) *
          ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
            radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if false then 1 else 0) * inner ℝ u (c.1 0))) ∂stepCoinLaw d -
        inner ℝ (gaussGrad l 0) u| ≤ 1024 * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4)) ∧
    (∀ u : EuclideanSpace ℝ (Fin d), ‖u‖ = 1 →
      |inner ℝ u (matApply (penHess P.G Q μ) u) +
        ∫ c, (f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0))) *
          ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
            radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if true then 1 else 0) * ((inner ℝ u (c.1 0)) ^ 2 - 1)) +
          (1 - f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)))) *
          ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
            radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if false then 1 else 0) * ((inner ℝ u (c.1 0)) ^ 2 - 1))) ∂stepCoinLaw d -
        inner ℝ u (matApply (gaussHessMat l 0) u)| ≤ 16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) ∧
    (|(penHess P.G Q μ).trace +
        ∫ c, (f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0))) *
          ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
            radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if true then 1 else 0) * (‖c.1 0‖ ^ 2 - (d : ℝ))) +
          (1 - f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)))) *
          ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
            radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if false then 1 else 0) * (‖c.1 0‖ ^ 2 - (d : ℝ)))) ∂stepCoinLaw d -
        (gaussHessMat l 0).trace| ≤ (d : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4))) := by
  intro l
  have hW_mp : MeasurePreserving (fun c : StepCoin d => c.1 0) (stepCoinLaw d) (stdGauss d) :=
    (_root_.measurePreserving_eval_infinitePi (fun _ : ℕ => stdGauss d) 0).comp
      (MeasureTheory.measurePreserving_fst (μ := Measure.infinitePi fun _ : ℕ => stdGauss d)
        (ν := (Measure.infinitePi fun _ : ℕ => unif01).prod (ballCoinLaw d)))
  have hpush : ∀ (F : EuclideanSpace ℝ (Fin d) → ℝ), Measurable F →
      ∫ c, F (c.1 0) ∂stepCoinLaw d = ∫ w, F w ∂stdGauss d := fun F hF => by
    have hmap := hW_mp.map_eq
    have := MeasureTheory.integral_map hW_mp.measurable.aemeasurable (by rw [hmap]; exact hF.aestronglyMeasurable)
    simpa [hmap] using this.symm
  have hbase_meas : Measurable (fun w : EuclideanSpace ℝ (Fin d) =>
      f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) *
        ((if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) * radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w))) :=
    (hf.1.comp (continuous_radProj.measurable.comp (continuous_const.add (continuous_matApply _)).measurable)).mul
      ((Measurable.ite (measurableSet_le continuous_norm.measurable measurable_const) measurable_const measurable_const).mul
        (continuous_radScale.measurable.comp (continuous_const.add (continuous_matApply _)).measurable))
  have hl_poly : HasPolyGrowth l := by
    let A := (matSqrtSafe Q)⁻¹
    refine hasPolyGrowth_of_lipschitz (K := (10 / radDelta P.G) * matOpNorm A)
      (mul_nonneg (div_nonneg (by norm_num) (radDelta_pos P.hG0).le) (matOpNorm_nonneg A)) (fun x y => by
        calc _ ≤ (10 / radDelta P.G) * ‖(μ + matApply A x) - (μ + matApply A y)‖ := radExt_lipschitz hf P.hG0 P.hG1 _ _
          _ ≤ (10 / radDelta P.G) * (matOpNorm A * ‖x - y‖) := by
              rw [add_sub_add_left_eq_sub, ← matApply_sub]
              exact mul_le_mul_of_nonneg_left (norm_matApply_le A _) (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
          _ = _ := by ring)
  have h1 : ∀ u : EuclideanSpace ℝ (Fin d), ‖u‖ ≤ 1 →
      |inner ℝ (penGrad P.G Q μ) u +
        ∫ c, (f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0))) *
          ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
            radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if true then 1 else 0) * inner ℝ u (c.1 0)) +
          (1 - f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)))) *
          ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
            radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if false then 1 else 0) * inner ℝ u (c.1 0))) ∂stepCoinLaw d -
        inner ℝ (gaussGrad l 0) u| ≤ 1024 * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4) := fun u hu => by
    have hcb := (frameStep_clip_bias P hf hact hp hu hL2).1
    have hint_eq : ∫ c, (f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0))) *
          ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
            radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if true then 1 else 0) * inner ℝ u (c.1 0)) +
          (1 - f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)))) *
          ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
            radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if false then 1 else 0) * inner ℝ u (c.1 0))) ∂stepCoinLaw d =
        ∫ w, ((if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w) *
          f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) * inner ℝ u w) ∂stdGauss d := by
      rw [← hpush (fun w => (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w) *
          f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) * inner ℝ u w)
        (by
          have heq : (fun w => (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
              radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w) *
              f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) * inner ℝ u w) =
              fun w => (f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) *
                ((if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) * radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w))) *
                inner ℝ u w := by funext w; ring
          rw [heq]; exact hbase_meas.mul (innerSL ℝ u).continuous.measurable)]
      refine integral_congr_ae (Filter.Eventually.of_forall fun c => by
        simp only [↓reduceIte, Bool.false_eq_true, mul_one, mul_zero, zero_mul, add_zero]; ring)
    have hadd_eq : inner ℝ (penGrad P.G Q μ) u +
        ∫ w, ((if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w) *
          f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) * inner ℝ u w) ∂stdGauss d =
        ∫ w, (inner ℝ (penGrad P.G Q μ) u +
          (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w) *
          f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) * inner ℝ u w) ∂stdGauss d := by
      have hint_w : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
          (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w) *
          f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) * inner ℝ u w) (stdGauss d) :=
        Integrable.of_bound
          (by
            have heq : (fun w => (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w) *
                f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) * inner ℝ u w) =
                fun w => (f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) *
                  ((if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) * radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w))) *
                  inner ℝ u w := by funext w; ring
            rw [heq]; exact (hbase_meas.mul (innerSL ℝ u).continuous.measurable).aestronglyMeasurable)
          (20 * Real.sqrt d * P.L ^ 2) (Filter.Eventually.of_forall fun w => by
            rw [Real.norm_eq_abs]
            by_cases hw : ‖w‖ ≤ 2 * Real.sqrt d * P.L
            · have h1 := radScale_le_ten_L_of_clip P hact hp hw
              have hfb := hf.2.2 (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) (radProj_mem_unitBall P.hG0 P.hG1 _)
              have h2 : |inner ℝ u w| ≤ 2 * Real.sqrt d * P.L := by
                have := abs_real_inner_le_norm u w; nlinarith [norm_nonneg w]
              simp only [hw, ↓reduceIte, one_mul]
              rw [abs_mul, abs_mul, abs_of_pos (radScale_pos _ _), abs_of_nonneg hfb.1]
              calc radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w) * f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) * |inner ℝ u w|
                  ≤ (10 * P.L * 1) * (2 * Real.sqrt d * P.L) :=
                    mul_le_mul (mul_le_mul h1 hfb.2 hfb.1 (by have := P.L_pos; positivity)) h2 (abs_nonneg _) (by have := P.L_pos; positivity)
                _ = 20 * Real.sqrt d * P.L ^ 2 := by ring
            · simp [hw]; have := P.L_pos; positivity)
      rw [integral_add (integrable_const _) hint_w, integral_const, probReal_univ, one_smul]
    rw [hint_eq, hadd_eq]
    exact hcb
  have h2 : ∀ u : EuclideanSpace ℝ (Fin d), ‖u‖ = 1 →
      |inner ℝ u (matApply (penHess P.G Q μ) u) +
        ∫ c, (f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0))) *
          ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
            radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if true then 1 else 0) * ((inner ℝ u (c.1 0)) ^ 2 - 1)) +
          (1 - f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)))) *
          ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
            radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if false then 1 else 0) * ((inner ℝ u (c.1 0)) ^ 2 - 1))) ∂stepCoinLaw d -
        inner ℝ u (matApply (gaussHessMat l 0) u)| ≤ 16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4) := fun u hu1 => by
    have hcb := (frameStep_clip_bias P hf hact hp hu1.le hL2).2
    rw [inner_matApply_gaussHessMat hl_poly 0 u u]
    have hq_meas : Measurable (fun w : EuclideanSpace ℝ (Fin d) =>
        (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
        radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w) *
        f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) * ((inner ℝ u w) ^ 2 - 1)) := by
      have heq : (fun w => (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w) *
          f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) * ((inner ℝ u w) ^ 2 - 1)) =
          fun w => (f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) *
            ((if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) * radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w))) *
            ((inner ℝ u w) ^ 2 - 1) := by funext w; ring
      rw [heq]; exact hbase_meas.mul (((innerSL ℝ u).continuous.pow 2).sub continuous_const).measurable
    have hint_eq : ∫ c, (f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0))) *
          ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
            radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if true then 1 else 0) * ((inner ℝ u (c.1 0)) ^ 2 - 1)) +
          (1 - f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)))) *
          ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
            radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if false then 1 else 0) * ((inner ℝ u (c.1 0)) ^ 2 - 1))) ∂stepCoinLaw d =
        ∫ w, ((if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w) *
          f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) * ((inner ℝ u w) ^ 2 - 1)) ∂stdGauss d := by
      rw [← hpush _ hq_meas]
      refine integral_congr_ae (Filter.Eventually.of_forall fun c => by
        simp only [↓reduceIte, Bool.false_eq_true, mul_one, mul_zero, zero_mul, add_zero]; ring)
    have hint_w : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
        radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w) *
        f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) * ((inner ℝ u w) ^ 2 - 1)) (stdGauss d) :=
      Integrable.of_bound hq_meas.aestronglyMeasurable (50 * (d : ℝ) * P.L ^ 3)
        (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs]
          by_cases hw : ‖w‖ ≤ 2 * Real.sqrt d * P.L
          · have h1 := radScale_le_ten_L_of_clip P hact hp hw
            have hfb := hf.2.2 (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) (radProj_mem_unitBall P.hG0 P.hG1 _)
            have h2 : |(inner ℝ u w) ^ 2 - 1| ≤ 5 * (d : ℝ) * P.L ^ 2 := by
              have h3 : (inner ℝ u w) ^ 2 ≤ 4 * (d : ℝ) * P.L ^ 2 := by
                rw [← sq_abs]
                calc |inner ℝ u w| ^ 2 ≤ (2 * Real.sqrt d * P.L) ^ 2 :=
                      pow_le_pow_left₀ (abs_nonneg _) (by have := abs_real_inner_le_norm u w; rw [hu1, one_mul] at this; linarith) 2
                  _ = 4 * (d : ℝ) * P.L ^ 2 := by rw [mul_pow, mul_pow, Real.sq_sqrt P.d_pos.le]; ring
              have hdL : (1 : ℝ) ≤ (d : ℝ) * P.L ^ 2 := by have := one_le_pow₀ P.L_ge_one (n := 2); nlinarith [P.d_ge_one]
              rw [abs_le]; constructor <;> nlinarith [sq_nonneg (inner ℝ u w)]
            simp only [hw, ↓reduceIte, one_mul]
            rw [abs_mul, abs_mul, abs_of_pos (radScale_pos _ _), abs_of_nonneg hfb.1]
            calc radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w) * f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) * |(inner ℝ u w) ^ 2 - 1|
                ≤ (10 * P.L * 1) * (5 * (d : ℝ) * P.L ^ 2) :=
                  mul_le_mul (mul_le_mul h1 hfb.2 hfb.1 (by have := P.L_pos; positivity)) h2 (abs_nonneg _) (by have := P.L_pos; positivity)
              _ = 50 * (d : ℝ) * P.L ^ 3 := by ring
          · simp [hw]; have := P.L_pos; have := P.d_pos; positivity)
    have hadd_eq : inner ℝ u (matApply (penHess P.G Q μ) u) +
        ∫ w, ((if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w) *
          f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) * ((inner ℝ u w) ^ 2 - 1)) ∂stdGauss d =
        ∫ w, (inner ℝ u (matApply (penHess P.G Q μ) u) +
          (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w) *
          f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) * ((inner ℝ u w) ^ 2 - ‖u‖ ^ 2)) ∂stdGauss d := by
      rw [hu1, one_pow, integral_add (integrable_const _) hint_w, integral_const, probReal_univ, one_smul]
    rw [hint_eq, hadd_eq]
    exact hcb
  refine ⟨h1, h2, ?_⟩
  -- Trace bias by summing `h2 (EuclideanSpace.single i 1)` over `i : Fin d`:
  have htr_mat : ∀ M : Matrix (Fin d) (Fin d) ℝ,
      M.trace = ∑ i : Fin d, inner ℝ (EuclideanSpace.single i (1 : ℝ)) (matApply M (EuclideanSpace.single i (1 : ℝ))) := fun M => by
    simp only [Matrix.trace, Matrix.diag_apply]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [EuclideanSpace.inner_single_left, matApply_apply]
    simp
  have hW_meas : Measurable (fun c : StepCoin d => c.1 0) := hW_mp.measurable
  have hint_ci : ∀ i : Fin d, Integrable (fun c : StepCoin d =>
      f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0))) *
        ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if true then 1 else 0) *
          ((inner ℝ (EuclideanSpace.single i (1 : ℝ)) (c.1 0)) ^ 2 - 1)) +
      (1 - f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)))) *
        ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if false then 1 else 0) *
          ((inner ℝ (EuclideanSpace.single i (1 : ℝ)) (c.1 0)) ^ 2 - 1))) (stepCoinLaw d) := fun i =>
    Integrable.of_bound
      (by
        have hrew : (fun c : StepCoin d =>
            f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0))) *
              ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if true then 1 else 0) *
                ((inner ℝ (EuclideanSpace.single i (1 : ℝ)) (c.1 0)) ^ 2 - 1)) +
            (1 - f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)))) *
              ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if false then 1 else 0) *
                ((inner ℝ (EuclideanSpace.single i (1 : ℝ)) (c.1 0)) ^ 2 - 1))) =
            fun c => (f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0))) *
              ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) * radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)))) *
              ((inner ℝ (EuclideanSpace.single i (1 : ℝ)) (c.1 0)) ^ 2 - 1) := by
          funext c; simp only [↓reduceIte, Bool.false_eq_true, mul_one, mul_zero, zero_mul, add_zero]; ring
        rw [hrew]
        exact ((hbase_meas.comp hW_meas).mul
          ((((innerSL ℝ (EuclideanSpace.single i (1 : ℝ))).continuous.pow 2).sub continuous_const).measurable.comp hW_meas)).aestronglyMeasurable)
      (50 * (d : ℝ) * P.L ^ 3) (Filter.Eventually.of_forall fun c => by
        simp only [↓reduceIte, Bool.false_eq_true, mul_one, mul_zero, zero_mul, add_zero, Real.norm_eq_abs]
        by_cases hw : ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L
        · have h1 := radScale_le_ten_L_of_clip P hact hp hw
          have hfb := hf.2.2 (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0))) (radProj_mem_unitBall P.hG0 P.hG1 _)
          have h2 : |(inner ℝ (EuclideanSpace.single i (1 : ℝ)) (c.1 0)) ^ 2 - 1| ≤ 5 * (d : ℝ) * P.L ^ 2 := by
            have h3 : (inner ℝ (EuclideanSpace.single i (1 : ℝ)) (c.1 0)) ^ 2 ≤ 4 * (d : ℝ) * P.L ^ 2 := by
              rw [← sq_abs]
              calc _ ≤ (2 * Real.sqrt d * P.L) ^ 2 :=
                    pow_le_pow_left₀ (abs_nonneg _) (by
                      have := abs_real_inner_le_norm (EuclideanSpace.single i (1 : ℝ)) (c.1 0)
                      simp at this; linarith) 2
                _ = 4 * (d : ℝ) * P.L ^ 2 := by rw [mul_pow, mul_pow, Real.sq_sqrt P.d_pos.le]; ring
            have hdL : (1 : ℝ) ≤ (d : ℝ) * P.L ^ 2 := by have := one_le_pow₀ P.L_ge_one (n := 2); nlinarith [P.d_ge_one]
            rw [abs_le]; constructor <;> nlinarith [sq_nonneg (inner ℝ (EuclideanSpace.single i (1 : ℝ)) (c.1 0))]
          simp only [hw, ↓reduceIte, one_mul]
          rw [abs_mul, abs_mul, abs_of_nonneg hfb.1, abs_of_pos (radScale_pos _ _)]
          calc f _ * (radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * |(inner ℝ (EuclideanSpace.single i (1 : ℝ)) (c.1 0)) ^ 2 - 1|)
              ≤ 1 * ((10 * P.L) * (5 * (d : ℝ) * P.L ^ 2)) :=
                mul_le_mul hfb.2 (mul_le_mul h1 h2 (abs_nonneg _) (by have := P.L_pos; positivity))
                  (mul_nonneg (radScale_pos _ _).le (abs_nonneg _)) zero_le_one
            _ = 50 * (d : ℝ) * P.L ^ 3 := by ring
        · simp [hw]; have := P.L_pos; have := P.d_pos; positivity)
  have hsum_int : ∫ c, (f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0))) *
        ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if true then 1 else 0) * (‖c.1 0‖ ^ 2 - (d : ℝ))) +
        (1 - f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)))) *
        ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if false then 1 else 0) * (‖c.1 0‖ ^ 2 - (d : ℝ)))) ∂stepCoinLaw d =
      ∑ i : Fin d, ∫ c, (f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0))) *
        ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if true then 1 else 0) *
          ((inner ℝ (EuclideanSpace.single i (1 : ℝ)) (c.1 0)) ^ 2 - 1)) +
        (1 - f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)))) *
        ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if false then 1 else 0) *
          ((inner ℝ (EuclideanSpace.single i (1 : ℝ)) (c.1 0)) ^ 2 - 1))) ∂stepCoinLaw d := by
    rw [← integral_finsetSum Finset.univ fun i _ => hint_ci i]
    refine integral_congr_ae (Filter.Eventually.of_forall fun c => ?_)
    have hnorm_sum : ‖c.1 0‖ ^ 2 - (d : ℝ) = ∑ i : Fin d, ((inner ℝ (EuclideanSpace.single i (1 : ℝ)) (c.1 0)) ^ 2 - 1) := by
      rw [EuclideanSpace.norm_sq_eq, Finset.sum_sub_distrib]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
      congr 1; exact Finset.sum_congr rfl fun i _ => by
        rw [EuclideanSpace.inner_single_left, Real.norm_eq_abs, sq_abs]; simp
    simp only [↓reduceIte, Bool.false_eq_true, mul_one, mul_zero, zero_mul, add_zero, hnorm_sum, Finset.mul_sum, Finset.sum_const_zero]
  rw [htr_mat (penHess P.G Q μ), htr_mat (gaussHessMat l 0), hsum_int, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  calc |∑ i : Fin d, _| ≤ ∑ i : Fin d, |_| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i : Fin d, (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) :=
        Finset.sum_le_sum fun i _ => h2 (EuclideanSpace.single i (1 : ℝ)) (by simp)
    _ = (d : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) := by simp

end PredictableBernstein

end ML2BCO
