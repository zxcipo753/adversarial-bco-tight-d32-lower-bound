module

public import ML2BCOLean.FrameMartingale

/-!
# Section 6.2 (Part 2): Uniform Concentration Along the Frame Run (`eq:matrix`, `eq:depth`)

Proves the uniform high-probability event `FrameGoodEvent P f τ` (`sec:uniform` of `main.tex`):
for every prefix `j : Fin (P.nFrame + 1)`:
1. `Q_i ⪯ 2 Q_j` for all `i ≤ j`;
2. `(1/2) Q_j ⪯ midMat_j ⪯ 2 Q_j`;
3. `(3/4) d I ⪯ Q_j ⪯ (H_0 / 2) I` (no precision stop occurs!);
4. `β ∑_{t < j} tr M_t ≤ 200 d L`;
5. Uniformly for `‖v‖ ≤ 3` with `∀ t < j, ‖x_t(v)‖ ≤ 10 D`:
   `|Φ_j(v) - Φ_0(v) - ∑_{t < j} (-α ⟪g_t, x_t⟫ + (β/2) ⟪x_t, M_t x_t⟫)| ≤ 10^6 d^2 L^4`.

Main theorem (`frameGoodEvent_exists` & `frameGoodEvent_prob`):
there exists a universal constant `C₀_conc ≥ 1000` such that for all `P.C₀ ≥ C₀_conc` and every
`IsConvexBoundedLoss f`, there is a **measurable** event `E ⊆ {τ | FrameGoodEvent P f τ}` with
`ℙ(Eᶜ) ≤ exp(-2 L)`.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology Set
open scoped BigOperators RealInnerProductSpace ENNReal NNReal MatrixOrder Matrix

namespace ML2BCO

/-! ### Part 1: Uniform Trajectory Bounds & `FrameGoodEvent` Definition -/
section TrajectoryBounds

variable {d : ℕ}

private lemma isHermitian_smul_real (c : ℝ) {A : Matrix (Fin d) (Fin d) ℝ} (hA : A.IsHermitian) :
    (c • A).IsHermitian := by
  ext i j
  have := congrFun (congrFun hA i) j
  simpa [Matrix.conjTranspose_apply, star_trivial, Matrix.smul_apply] using congrArg (c * ·) this

private lemma matOpNorm_zero_mat : matOpNorm (0 : Matrix (Fin d) (Fin d) ℝ) = 0 := by
  refine le_antisymm ?_ (matOpNorm_nonneg _)
  rw [matOpNorm_le_iff le_rfl]
  intro v; simp [matApply_zero_mat]

private lemma inner_matApply_rankOne (x y z : EuclideanSpace ℝ (Fin d)) :
    inner ℝ z (matApply (rankOneMat x y) z) = inner ℝ z x * inner ℝ y z := by
  rw [PiLp.inner_apply, PiLp.inner_apply, PiLp.inner_apply]
  simp only [matApply_apply, rankOneMat, RCLike.inner_apply, conj_trivial]
  calc ∑ i : Fin d, (∑ j : Fin d, x i * y j * z j) * z i
      = ∑ i : Fin d, (x i * z i) * (∑ j : Fin d, z j * y j) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.mul_sum, Finset.sum_mul]
          refine Finset.sum_congr rfl fun j _ => by ring
    _ = (∑ i : Fin d, x i * z i) * (∑ j : Fin d, z j * y j) := (Finset.sum_mul _ _ _).symm

private lemma trajQ_posDef_bounds :
    ∃ C₀_pd : ℝ, 1000 ≤ C₀_pd ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_pd ≤ P.C₀ →
        ∀ (τ : Transcript d P.nFrame) (i : Fin (P.nFrame + 1)),
          (trajQ P τ i).PosDef ∧
          trajS P τ i = matSqrt (trajQ P τ i) ∧
          MatLe (trajQ P τ i) ((2 * P.H0) • (1 : Matrix (Fin d) (Fin d) ℝ)) ∧
          MatLe (((d : ℝ) / 4) • (1 : Matrix (Fin d) (Fin d) ℝ)) (trajQ P τ i) := by
  obtain ⟨C₀_step, hC, hdet⟩ := frameStep_deterministic_bounds
  refine ⟨C₀_step, hC, fun {d} P hC₀ τ i => ?_⟩
  exact trajQ_posDef_and_le_two_H0 (C₀_step := C₀_step)
    (fun {d'} P' hC' {Q'} {μ'} hact => ⟨fun hgt => let h := (hdet P' hC' hact).1 hgt; h.2.2.2.2.2.2,
      fun hle W bit => let h := (hdet P' hC' hact).2 hle W bit; h.2.2.2.2.2.2⟩)
    P hC₀ τ i

private lemma measurable_frameStepCondMean_aux (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {X : FrameState d P.nFrame → StepCoin d → Bool → ℝ}
    (hX_meas : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => X q.1 q.2.1 q.2.2)) :
    Measurable (frameStepCondMean P f X) := by
  unfold frameStepCondMean
  have hW : Measurable (fun p : FrameState d P.nFrame × StepCoin d => p.2.1 0) :=
    (measurable_pi_apply 0).comp (measurable_fst.comp measurable_snd)
  have hA : Measurable (fun p : FrameState d P.nFrame × StepCoin d => (matSqrtSafe (frameCurrQ p.1))⁻¹) :=
    (measurable_matInv d).comp ((measurable_matSqrtSafe d).comp (measurable_frameCurrQ.comp measurable_fst))
  have hpt : Measurable (fun p : FrameState d P.nFrame × StepCoin d =>
      f (radProj P.G (frameCurrMu p.1 + matApply (matSqrtSafe (frameCurrQ p.1))⁻¹ (p.2.1 0)))) :=
    hf.1.comp (continuous_radProj.measurable.comp
      ((measurable_frameCurrMu.comp measurable_fst).add (measurable_matApply_pair.comp (hA.prodMk hW))))
  have hXt : Measurable (fun p : FrameState d P.nFrame × StepCoin d => X p.1 p.2 true) :=
    hX_meas.comp (measurable_fst.prodMk (measurable_snd.prodMk measurable_const))
  have hXf : Measurable (fun p : FrameState d P.nFrame × StepCoin d => X p.1 p.2 false) :=
    hX_meas.comp (measurable_fst.prodMk (measurable_snd.prodMk measurable_const))
  exact ((hpt.mul hXt).add ((measurable_const.sub hpt).mul hXf)).stronglyMeasurable.integral_prod_right.measurable

/-- **Section 6.2 Uniform Good Event (`eq:matrix`, no precision stop, `eq:depth`)**. -/
def FrameGoodEvent (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (τ : Transcript d P.nFrame) : Prop :=
  ∀ j : Fin (P.nFrame + 1),
    (∀ i : Fin (P.nFrame + 1), i.1 ≤ j.1 → MatLe (trajQ P τ i) ((2 : ℝ) • trajQ P τ j)) ∧
    MatLe ((1 / 2 : ℝ) • trajQ P τ j) (midMat P f τ j) ∧
    MatLe (midMat P f τ j) ((2 : ℝ) • trajQ P τ j) ∧
    MatLe (((3 / 4 : ℝ) * (d : ℝ)) • (1 : Matrix (Fin d) (Fin d) ℝ)) (trajQ P τ j) ∧
    MatLe (trajQ P τ j) ((P.H0 / 2) • (1 : Matrix (Fin d) (Fin d) ℝ)) ∧
    P.β * ∑ t : Fin P.nFrame, (if t.1 < j.1 then (trueM P f τ t).trace else 0) ≤ 200 * (d : ℝ) * P.L ∧
    (∀ v : EuclideanSpace ℝ (Fin d), ‖v‖ ≤ 3 →
      (∀ t : Fin P.nFrame, t.1 < j.1 → ‖trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v‖ ≤ 10 * P.D) →
      |trajPhi P τ j v - trajPhi P τ ⟨0, Nat.succ_pos _⟩ v -
        ∑ t : Fin P.nFrame, if t.1 < j.1 then
          (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) +
            (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
              (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)))
        else 0| ≤ 10 ^ 6 * (d : ℝ) ^ 2 * P.L ^ 4)

/-- Along any run (with `C₀ ≥ C₀_step`), every recorded mean `μ_i` satisfies `‖μ_i‖ ≤ 5 D`. -/
lemma trajMu_norm_le_five_D :
    ∃ C₀_mu : ℝ, 1000 ≤ C₀_mu ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_mu ≤ P.C₀ →
        ∀ (τ : Transcript d P.nFrame) (i : Fin (P.nFrame + 1)),
          ‖trajMu P τ i‖ ≤ 5 * P.D := by
  obtain ⟨C₀_step, hC_ge, hdet⟩ := frameStep_deterministic_bounds
  refine ⟨C₀_step, hC_ge, fun {d} P hC₀ τ i => ?_⟩
  have hspec := frameRunKernel_trajectory_spec P τ
  have hinv := hspec.1
  have hL_ge : 1000 ≤ P.L := le_trans (le_trans hC_ge hC₀) P.L_ge_C0
  have hd1 := P.d_ge_one
  have hL1 := P.L_ge_one
  have hD_ge1 : (1 : ℝ) ≤ P.D := by
    unfold StageParams.D
    have := one_le_pow₀ hL1 (n := 6); nlinarith
  have hstep_norm : ∀ {Q MHat : Matrix (Fin d) (Fin d) ℝ} {μ gHat : EuclideanSpace ℝ (Fin d)},
      frameActiveProp P Q μ →
      ‖gHat‖ ≤ 22 * Real.sqrt d * P.L ^ 2 →
      MatLe ((1 / 2 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ)) (1 + P.β • MHat) →
      (frameUpdateQM P Q μ gHat MHat).1.PosDef →
      ‖(frameUpdateQM P Q μ gHat MHat).2‖ ≤ 5 * P.D := fun {Q MHat μ gHat} hact hg hlo hQp_pd => by
    have ⟨_, hS_eq, _, hS_pd, hS_inv_op, _⟩ := frameActive_matrix_bounds P hact
    have h1M_pd : (1 + P.β • MHat).PosDef := posDef_of_matLe_smul_one (by norm_num : (0 : ℝ) < 1 / 2) hlo
    set S := matSqrt Q
    set Qp := (frameUpdateQM P Q μ gHat MHat).1
    have hQp_def : Qp = S * (1 + P.β • MHat) * S := by dsimp [Qp, frameUpdateQM]; rw [hS_eq]
    set z := matApply (Qp⁻¹ * S) gHat
    have hQp_inv_mul : Qp * Qp⁻¹ = 1 := Matrix.mul_nonsing_inv Qp (isUnit_iff_ne_zero.mpr (ne_of_gt hQp_pd.det_pos))
    have hQp_z : matApply Qp z = matApply S gHat := by
      dsimp [z]; rw [← matApply_mul, ← Matrix.mul_assoc, hQp_inv_mul, Matrix.one_mul]
    have hS_inv : S⁻¹ * S = 1 := Matrix.nonsing_inv_mul S (isUnit_iff_ne_zero.mpr (ne_of_gt hS_pd.det_pos))
    have hSz_eq : matApply (1 + P.β • MHat) (matApply S z) = gHat := by
      have h1 : matApply S (matApply (1 + P.β • MHat) (matApply S z)) = matApply S gHat := by
        rw [← matApply_mul, ← matApply_mul, ← hQp_def]; exact hQp_z
      have h2 := congrArg (matApply S⁻¹) h1
      rw [← matApply_mul S⁻¹ S, hS_inv, matApply_one, ← matApply_mul S⁻¹ S, hS_inv, matApply_one] at h2
      exact h2
    have hSz_lb : (1 / 2 : ℝ) * ‖matApply S z‖ ^ 2 ≤ inner ℝ (matApply S z) gHat := by
      have hq := (matLe_iff_quad (isHermitian_smul_real _ Matrix.isHermitian_one) h1M_pd.1).mp hlo (matApply S z)
      rw [matApply_mat_smul, matApply_one, inner_smul_right, real_inner_self_eq_norm_sq, hSz_eq] at hq
      exact hq
    have hSz_norm : ‖matApply S z‖ ≤ 2 * ‖gHat‖ := by
      have hcs := real_inner_le_norm (matApply S z) gHat
      by_cases h0 : ‖matApply S z‖ = 0
      · rw [h0]; positivity
      · have hpos : 0 < ‖matApply S z‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm h0)
        nlinarith
    have hz_norm : ‖z‖ ≤ 100 * P.L ^ 2 := by
      have hz_eq : z = matApply S⁻¹ (matApply S z) := by rw [← matApply_mul, hS_inv, matApply_one]
      rw [hz_eq]
      have hsqrt_cancel : Real.sqrt (2 / (d : ℝ)) * Real.sqrt d = Real.sqrt 2 := by
        rw [← Real.sqrt_mul (by positivity : (0 : ℝ) ≤ 2 / (d : ℝ))]
        congr 1; field_simp [P.d_pos.ne']
      have hsqrt2 : Real.sqrt 2 ≤ 2 := by
        calc Real.sqrt 2 ≤ Real.sqrt 4 := Real.sqrt_le_sqrt (by norm_num)
          _ = 2 := by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
      calc ‖matApply S⁻¹ (matApply S z)‖
          ≤ matOpNorm S⁻¹ * ‖matApply S z‖ := norm_matApply_le S⁻¹ _
        _ ≤ Real.sqrt (2 / (d : ℝ)) * (2 * (22 * Real.sqrt d * P.L ^ 2)) :=
            mul_le_mul hS_inv_op (by linarith) (norm_nonneg _) (Real.sqrt_nonneg _)
        _ = 44 * (Real.sqrt (2 / (d : ℝ)) * Real.sqrt d) * P.L ^ 2 := by ring
        _ = 44 * Real.sqrt 2 * P.L ^ 2 := by rw [hsqrt_cancel]
        _ ≤ 100 * P.L ^ 2 := by nlinarith [sq_nonneg P.L]
    have hαz : P.α * ‖z‖ ≤ 1 := by
      have hα_le : P.α ≤ 1 / (100 * P.L ^ 2) := by
        have h1 := P.α_le
        have hh := P.h_le_cent
        have hL23 : P.L ^ 2 ≤ (d : ℝ) * P.L ^ 23 := by
          have : P.L ^ 2 ≤ P.L ^ 23 := pow_le_pow_right₀ hL1 (by norm_num)
          nlinarith [sq_nonneg P.L]
        calc P.α ≤ P.h / ((d : ℝ) * P.L ^ 23) := h1
          _ ≤ (1 / 100) / (P.L ^ 2) := by
              rw [div_le_div_iff₀ (by positivity) (by positivity)]
              nlinarith [sq_nonneg P.L]
          _ = 1 / (100 * P.L ^ 2) := by ring
      calc P.α * ‖z‖ ≤ (1 / (100 * P.L ^ 2)) * (100 * P.L ^ 2) :=
            mul_le_mul hα_le hz_norm (norm_nonneg z) (by positivity)
        _ = 1 := by field_simp [P.L_pos.ne']
    have hμ_next : (frameUpdateQM P Q μ gHat MHat).2 = μ - P.α • z := by
      dsimp [frameUpdateQM, z]; rw [hS_eq, ← hQp_def]
    rw [hμ_next]
    calc ‖μ - P.α • z‖ ≤ ‖μ‖ + ‖P.α • z‖ := norm_sub_le _ _
      _ = ‖μ‖ + P.α * ‖z‖ := by rw [norm_smul, Real.norm_of_nonneg P.α_pos.le]
      _ ≤ 4 * P.D + 1 := add_le_add hact.2.2.2 hαz
      _ ≤ 5 * P.D := by linarith
  by_cases hi : i.1 < (frameFinalState P τ).1
  · have hact_i := (hinv.2.2.2.2.1 ⟨i.1, lt_of_lt_of_le hi hinv.1⟩ hi).2.1
    have hle : ‖trajMu P τ i‖ ≤ 4 * P.D := hact_i.2.2.2
    linarith
  · push Not at hi
    have hle_n : (frameFinalState P τ).1 ≤ P.nFrame := hinv.1
    have hcurr_eq : trajMu P τ i = trajMu P τ ⟨(frameFinalState P τ).1, Nat.lt_succ_of_le hle_n⟩ := by
      have h1 := (hinv.2.2.2.1 i hi).2.1
      have hmin : (⟨min ((frameRunKernel P).sm.runState ((frameRunKernel P).init ()) τ).1 P.nFrame,
          Nat.lt_succ_of_le (Nat.min_le_right _ _)⟩ : Fin (P.nFrame + 1)) =
          ⟨((frameRunKernel P).sm.runState ((frameRunKernel P).init ()) τ).1, Nat.lt_succ_of_le hle_n⟩ :=
        Fin.ext (Nat.min_eq_left hle_n)
      change (((frameRunKernel P).sm.runState ((frameRunKernel P).init ()) τ).2.2 i).2.1 =
        (((frameRunKernel P).sm.runState ((frameRunKernel P).init ()) τ).2.2
          ⟨((frameRunKernel P).sm.runState ((frameRunKernel P).init ()) τ).1, Nat.lt_succ_of_le hle_n⟩).2.1
      rw [← hmin]; exact h1
    rw [hcurr_eq]
    by_cases h0 : (frameFinalState P τ).1 = 0
    · have hfin : (⟨(frameFinalState P τ).1, Nat.lt_succ_of_le hle_n⟩ : Fin (P.nFrame + 1)) = ⟨0, Nat.succ_pos _⟩ :=
        Fin.ext h0
      rw [hfin, trajMu_zero, norm_zero]; linarith
    · have hpos : 0 < (frameFinalState P τ).1 := Nat.pos_of_ne_zero h0
      let t : Fin P.nFrame := ⟨(frameFinalState P τ).1 - 1, by omega⟩
      have ht_lt : t.1 < (frameFinalState P τ).1 := by dsimp [t]; omega
      have hpre_t := hinv.2.2.2.2.1 t ht_lt
      have hact_t := hpre_t.2.1
      have hfin_eq : (⟨(frameFinalState P τ).1, Nat.lt_succ_of_le hle_n⟩ : Fin (P.nFrame + 1)) =
          ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ := Fin.ext (by dsimp [t]; omega)
      rw [hfin_eq]
      cases hv : trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩
      · obtain ⟨m, ⟨hm_nd, hm_it⟩, _⟩ := hspec.2.2.2 t ht_lt hv
        have hm_spec := (hspec.2.2.1 m).2 hm_nd
        have hμ1_eq : trajMu P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ =
            (frameUpdateQM P (frameCurrQ ((frameRunKernel P).stateAt () m.1 m.2.le τ))
              (frameCurrMu ((frameRunKernel P).stateAt () m.1 m.2.le τ))
              (frameRealGHat P (frameCurrQ ((frameRunKernel P).stateAt () m.1 m.2.le τ))
                (frameCurrMu ((frameRunKernel P).stateAt () m.1 m.2.le τ)) ((τ m).1.1 0) (τ m).2)
              (frameRealMHat P (frameCurrQ ((frameRunKernel P).stateAt () m.1 m.2.le τ))
                (frameCurrMu ((frameRunKernel P).stateAt () m.1 m.2.le τ)) ((τ m).1.1 0) (τ m).2)).2 := by
          have hfi : (⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ : Fin (P.nFrame + 1)) =
              ⟨((frameRunKernel P).stateAt () m.1 m.2.le τ).1 + 1, Nat.succ_lt_succ ((frameIsDone_eq_false_iff P _).mp hm_nd).2⟩ :=
            Fin.ext (congrArg (· + 1) hm_it.symm)
          rw [hfi]; exact hm_spec.2.2.2.2.2.2
        have hd_m := (hdet P hC₀ hm_spec.1).2 hm_spec.2.1 ((τ m).1.1 0) (τ m).2
        rw [hμ1_eq]
        exact hstep_norm hm_spec.1 hd_m.1 hd_m.2.2.2.2.1 hd_m.2.2.2.2.2.2.1
      · obtain ⟨hgt, _, hμ1_eq⟩ := hpre_t.2.2.1 hv
        have hd_v := (hdet P hC₀ hact_t).1 hgt
        change trajMu P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ = _ at hμ1_eq
        rw [hμ1_eq]
        exact hstep_norm hact_t hd_v.1 hd_v.2.2.2.2.1 hd_v.2.2.2.2.2.2.1

/-- Uniform Lipschitz bound on `trueG` and `trueM` at every step `t`. -/
lemma trueG_and_trueM_norm_le (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (τ : Transcript d P.nFrame) (t : Fin P.nFrame) :
    ‖trueG P f τ t‖ ≤ 2 * 10 ^ 6 / P.G ∧
    matOpNorm (trueM P f τ t) ≤ 2 * 10 ^ 6 / P.G := by
  have hG0 := P.hG0
  have hG1 := P.hG1
  have hd1 := P.d_ge_one
  have hsqrt_le : Real.sqrt (2 / (d : ℝ)) ≤ 2 := by
    calc Real.sqrt (2 / (d : ℝ)) ≤ Real.sqrt 2 := Real.sqrt_le_sqrt (div_le_self (by norm_num) hd1)
      _ ≤ Real.sqrt 4 := Real.sqrt_le_sqrt (by norm_num)
      _ = 2 := by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  unfold trueG trueM
  dsimp only
  set t0 : Fin (P.nFrame + 1) := ⟨t.1, Nat.lt_succ_of_lt t.2⟩
  set Q := trajQ P τ t0
  set μ := trajMu P τ t0
  split_ifs with hact hvirt
  · refine ⟨by rw [norm_zero]; positivity, by rw [matOpNorm_zero_mat]; positivity⟩
  · have hact_eq : trajActive P τ t0 = true := by cases h : trajActive P τ t0 <;> [exact absurd h hact; rfl]
    have hlt := (trajActive_iff_lt_stopIdx P τ t).mp hact_eq
    have hpre := (frameRunKernel_trajectory_spec P τ).1.2.2.2.2.1 t hlt
    have hact_prop : frameActiveProp P Q μ := hpre.2.1
    have ⟨_, hS_eq, _, _, hA_op, _⟩ := frameActive_matrix_bounds P hact_prop
    have hgt : 1 < penMean P.G Q μ := (hpre.2.2.1 hvirt).1
    have hinv_nn : 0 ≤ (penMean P.G Q μ)⁻¹ := inv_nonneg.mpr (by linarith)
    have hinv_le1 : (penMean P.G Q μ)⁻¹ ≤ 1 := inv_le_one_iff₀.mpr (Or.inr hgt.le)
    let K : ℝ := (2 / (radBase P.G * radDelta P.G)) * matOpNorm (matSqrtSafe Q)⁻¹
    have hK_nn : 0 ≤ K := mul_nonneg (div_nonneg (by norm_num) (mul_nonneg (radBase_pos hG1).le (radDelta_pos hG0).le)) (matOpNorm_nonneg _)
    have hK_le : K ≤ 2 * 10 ^ 6 / P.G := by
      have h1 : 2 / (radBase P.G * radDelta P.G) ≤ 10 ^ 6 / P.G := by
        have hb := radBase_ge_half hG1
        have hδ : radDelta P.G = P.G / 100000 := rfl
        rw [div_le_div_iff₀ (mul_pos (radBase_pos hG1) (radDelta_pos hG0)) hG0, hδ]; nlinarith
      have h2 : matOpNorm (matSqrtSafe Q)⁻¹ ≤ 2 := by rw [hS_eq]; exact le_trans hA_op hsqrt_le
      calc K ≤ (10 ^ 6 / P.G) * 2 := mul_le_mul h1 h2 (matOpNorm_nonneg _) (by positivity)
        _ = 2 * 10 ^ 6 / P.G := by ring
    have hlip : ∀ x y, |radPenalty P.G (μ + matApply (matSqrtSafe Q)⁻¹ x) - radPenalty P.G (μ + matApply (matSqrtSafe Q)⁻¹ y)| ≤ K * ‖x - y‖ := fun x y => by
      calc |radPenalty P.G (μ + matApply (matSqrtSafe Q)⁻¹ x) - radPenalty P.G (μ + matApply (matSqrtSafe Q)⁻¹ y)|
          ≤ (2 / (radBase P.G * radDelta P.G)) * ‖(μ + matApply (matSqrtSafe Q)⁻¹ x) - (μ + matApply (matSqrtSafe Q)⁻¹ y)‖ :=
            radPenalty_lipschitz hG0 hG1 _ _
        _ ≤ (2 / (radBase P.G * radDelta P.G)) * (matOpNorm (matSqrtSafe Q)⁻¹ * ‖x - y‖) := by
            rw [add_sub_add_left_eq_sub, ← matApply_sub]
            exact mul_le_mul_of_nonneg_left (norm_matApply_le (matSqrtSafe Q)⁻¹ (x - y))
              (div_nonneg (by norm_num) (mul_nonneg (radBase_pos hG1).le (radDelta_pos hG0).le))
        _ = K * ‖x - y‖ := by dsimp [K]; ring
    have hpoly := hasPolyGrowth_of_lipschitz hK_nn hlip
    constructor
    · rw [penGrad_eq_gaussGrad, norm_smul, Real.norm_of_nonneg hinv_nn]
      calc (penMean P.G Q μ)⁻¹ * ‖gaussGrad (fun w => radPenalty P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) 0‖
          ≤ 1 * K := mul_le_mul hinv_le1 (norm_gaussGrad_le_of_lipschitz hK_nn hlip 0) (norm_nonneg _) zero_le_one
        _ ≤ 2 * 10 ^ 6 / P.G := by linarith
    · rw [penHess_eq_gaussHessMat, matOpNorm_smul, abs_of_nonneg hinv_nn]
      have hM_op : matOpNorm (gaussHessMat (fun w => radPenalty P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) 0) ≤ K := by
        refine matOpNorm_le_of_quad_le (gaussHessMat_isHermitian _ 0) hK_nn fun v => ?_
        rw [inner_matApply_gaussHessMat hpoly 0 v v]
        have := abs_gaussHessBilin_le_of_lipschitz hK_nn hlip 0 v v; nlinarith
      calc (penMean P.G Q μ)⁻¹ * matOpNorm (gaussHessMat (fun w => radPenalty P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) 0)
          ≤ 1 * K := mul_le_mul hinv_le1 hM_op (matOpNorm_nonneg _) zero_le_one
        _ ≤ 2 * 10 ^ 6 / P.G := by linarith
  · have hact_eq : trajActive P τ t0 = true := by cases h : trajActive P τ t0 <;> [exact absurd h hact; rfl]
    have hlt := (trajActive_iff_lt_stopIdx P τ t).mp hact_eq
    have hpre := (frameRunKernel_trajectory_spec P τ).1.2.2.2.2.1 t hlt
    have hact_prop : frameActiveProp P Q μ := hpre.2.1
    have ⟨_, hS_eq, _, _, hA_op, _⟩ := frameActive_matrix_bounds P hact_prop
    let K : ℝ := (10 / radDelta P.G) * matOpNorm (matSqrtSafe Q)⁻¹
    have hK_nn : 0 ≤ K := mul_nonneg (div_nonneg (by norm_num) (radDelta_pos hG0).le) (matOpNorm_nonneg _)
    have hK_le : K ≤ 2 * 10 ^ 6 / P.G := by
      have h1 : 10 / radDelta P.G = 10 ^ 6 / P.G := by unfold radDelta; field_simp [hG0.ne']; ring
      have h2 : matOpNorm (matSqrtSafe Q)⁻¹ ≤ 2 := by rw [hS_eq]; exact le_trans hA_op hsqrt_le
      calc K = (10 ^ 6 / P.G) * matOpNorm (matSqrtSafe Q)⁻¹ := by dsimp [K]; rw [h1]
        _ ≤ (10 ^ 6 / P.G) * 2 := mul_le_mul_of_nonneg_left h2 (by positivity)
        _ = 2 * 10 ^ 6 / P.G := by ring
    have hlip : ∀ x y, |radExt f P.G (μ + matApply (matSqrtSafe Q)⁻¹ x) - radExt f P.G (μ + matApply (matSqrtSafe Q)⁻¹ y)| ≤ K * ‖x - y‖ := fun x y => by
      calc |radExt f P.G (μ + matApply (matSqrtSafe Q)⁻¹ x) - radExt f P.G (μ + matApply (matSqrtSafe Q)⁻¹ y)|
          ≤ (10 / radDelta P.G) * ‖(μ + matApply (matSqrtSafe Q)⁻¹ x) - (μ + matApply (matSqrtSafe Q)⁻¹ y)‖ :=
            radExt_lipschitz hf hG0 hG1 _ _
        _ ≤ (10 / radDelta P.G) * (matOpNorm (matSqrtSafe Q)⁻¹ * ‖x - y‖) := by
            rw [add_sub_add_left_eq_sub, ← matApply_sub]
            exact mul_le_mul_of_nonneg_left (norm_matApply_le (matSqrtSafe Q)⁻¹ (x - y))
              (div_nonneg (by norm_num) (radDelta_pos hG0).le)
        _ = K * ‖x - y‖ := by dsimp [K]; ring
    have hpoly := hasPolyGrowth_of_lipschitz hK_nn hlip
    constructor
    · exact le_trans (norm_gaussGrad_le_of_lipschitz hK_nn hlip 0) hK_le
    · refine le_trans (matOpNorm_le_of_quad_le (gaussHessMat_isHermitian _ 0) hK_nn fun v => ?_) hK_le
      rw [inner_matApply_gaussHessMat hpoly 0 v v]
      have := abs_gaussHessBilin_le_of_lipschitz hK_nn hlip 0 v v; nlinarith

/-- Operator norm bound on `midMat P f τ j` (for sphere-net Lipschitz comparison). -/
lemma midMat_opNorm_le :
    ∃ C₀_mid : ℝ, 1000 ≤ C₀_mid ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_mid ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ (τ : Transcript d P.nFrame) (j : Fin (P.nFrame + 1)),
            matOpNorm (midMat P f τ j) ≤ (d : ℝ) + P.β * (P.nFrame : ℝ) * (10 ^ 6 / P.G) * Real.sqrt (2 * P.H0) := by
  obtain ⟨C₀_step, hC_ge, hpd_all⟩ := trajQ_posDef_bounds
  refine ⟨C₀_step, hC_ge, fun {d} P hC₀ {f} hf τ j => ?_⟩
  have hmid_psd : (midMat P f τ j).PosSemidef := by
    have hmono := midMat_mono P hf τ (i := ⟨0, Nat.succ_pos _⟩) (j := j) (Nat.zero_le j.1)
    have h0 : midMat P f τ ⟨0, Nat.succ_pos _⟩ = (d : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ) := by
      unfold midMat; simp
    have hpos : ((d : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ)).PosSemidef := Matrix.PosSemidef.one.smul P.d_pos.le
    rw [h0] at hmono
    have heq : midMat P f τ j = (d : ℝ) • 1 + (midMat P f τ j - (d : ℝ) • 1) := by abel
    rw [heq]; exact hpos.add hmono
  have hbound : (0 : ℝ) ≤ (d : ℝ) + P.β * (P.nFrame : ℝ) * (10 ^ 6 / P.G) * Real.sqrt (2 * P.H0) := by
    have := P.d_pos; have := P.β_pos; have := P.hG0; positivity
  refine matOpNorm_le_of_quad_le hmid_psd.1 hbound fun v => ?_
  have hnn : 0 ≤ inner ℝ v (matApply (midMat P f τ j) v) :=
    (posSemidef_iff_isHermitian_and_quad _).mp hmid_psd |>.2 v
  rw [abs_of_nonneg hnn]
  unfold midMat
  rw [matApply_mat_add, matApply_mat_smul, matApply_one, matApply_mat_smul, inner_add_right,
    inner_smul_right, inner_smul_right, real_inner_self_eq_norm_sq]
  have hsum_apply : inner ℝ v (matApply (∑ t : Fin P.nFrame,
      if t.1 < j.1 then trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * trueM P f τ t * trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ else 0) v) =
      ∑ t : Fin P.nFrame, if t.1 < j.1 then
        inner ℝ v (matApply (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * trueM P f τ t * trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) v) else 0 := by
    have hlin : ∀ (s : Finset (Fin P.nFrame)) (F : Fin P.nFrame → Matrix (Fin d) (Fin d) ℝ),
        inner ℝ v (matApply (∑ t ∈ s, F t) v) = ∑ t ∈ s, inner ℝ v (matApply (F t) v) := fun s F => by
      classical
      induction s using Finset.induction_on with
      | empty => simp [matApply_zero_mat]
      | insert a s ha ih => rw [Finset.sum_insert ha, Finset.sum_insert ha, matApply_mat_add, inner_add_right, ih]
    rw [hlin]
    refine Finset.sum_congr rfl fun t _ => ?_
    split_ifs <;> simp [matApply_zero_mat]
  rw [hsum_apply]
  have hterm : ∀ t : Fin P.nFrame,
      (if t.1 < j.1 then inner ℝ v (matApply (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * trueM P f τ t * trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) v) else 0) ≤
      (10 ^ 6 / P.G) * Real.sqrt (2 * P.H0) * ‖v‖ ^ 2 := fun t => by
    split_ifs
    · have ⟨_, hle⟩ := trueM_quad_S_le P hf τ t v
      have ⟨hQpd, hS_eq, hQhi, _⟩ := hpd_all P hC₀ τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩
      have hS_op : matOpNorm (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) ≤ Real.sqrt (2 * P.H0) := by
        rw [hS_eq]
        exact le_trans (matOpNorm_matSqrt_le hQpd.posSemidef)
          (Real.sqrt_le_sqrt (matOpNorm_le_of_posSemidef_matLe hQpd.posSemidef (by have := P.H0_pos; positivity) hQhi))
      have hSv : ‖matApply (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) v‖ ≤ Real.sqrt (2 * P.H0) * ‖v‖ :=
        le_trans (norm_matApply_le _ v) (mul_le_mul_of_nonneg_right hS_op (norm_nonneg v))
      calc inner ℝ v (matApply (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * trueM P f τ t * trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) v)
          ≤ (10 ^ 6 / P.G) * ‖v‖ * (Real.sqrt (2 * P.H0) * ‖v‖) :=
            le_trans hle (mul_le_mul_of_nonneg_left hSv (by have := P.hG0; positivity))
        _ = (10 ^ 6 / P.G) * Real.sqrt (2 * P.H0) * ‖v‖ ^ 2 := by ring
    · have := P.hG0; positivity
  have hsum_le : (∑ t : Fin P.nFrame, if t.1 < j.1 then
        inner ℝ v (matApply (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * trueM P f τ t * trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) v) else 0) ≤
      (P.nFrame : ℝ) * ((10 ^ 6 / P.G) * Real.sqrt (2 * P.H0) * ‖v‖ ^ 2) := by
    calc _ ≤ ∑ _t : Fin P.nFrame, ((10 ^ 6 / P.G) * Real.sqrt (2 * P.H0) * ‖v‖ ^ 2) := Finset.sum_le_sum fun t _ => hterm t
      _ = _ := by simp
  have hβ_le := mul_le_mul_of_nonneg_left hsum_le P.β_pos.le
  linarith

end TrajectoryBounds

/-! ### Part 2: Telescoping Identities Connecting Trajectory Differences to Play Sums -/
section Telescoping

variable {d : ℕ}

/-- Helper: finite telescoping sum `a_j - a_0 = ∑_{t < j} (a_{t+1} - a_t)` for `j : Fin (N + 1)`. -/
lemma fin_telescope {N : ℕ} (a : Fin (N + 1) → ℝ) (j : Fin (N + 1)) :
    a j - a ⟨0, Nat.succ_pos N⟩ =
      ∑ t : Fin N, if t.1 < j.1 then (a ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ - a ⟨t.1, Nat.lt_succ_of_lt t.2⟩) else 0 := by
  rcases j with ⟨k, hk⟩
  induction k with
  | zero => simp
  | succ k ih =>
    have hk_lt : k < N := Nat.lt_of_succ_lt_succ hk
    have hsplit : (∑ t : Fin N, if t.1 < k + 1 then (a ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ - a ⟨t.1, Nat.lt_succ_of_lt t.2⟩) else 0) =
        (∑ t : Fin N, if t.1 < k then (a ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ - a ⟨t.1, Nat.lt_succ_of_lt t.2⟩) else 0) +
        (a ⟨k + 1, hk⟩ - a ⟨k, Nat.lt_succ_of_lt hk_lt⟩) := by
      have hterm : ∀ t : Fin N,
          (if t.1 < k + 1 then (a ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ - a ⟨t.1, Nat.lt_succ_of_lt t.2⟩) else 0) =
          (if t.1 < k then (a ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ - a ⟨t.1, Nat.lt_succ_of_lt t.2⟩) else 0) +
          (if t = ⟨k, hk_lt⟩ then (a ⟨k + 1, hk⟩ - a ⟨k, Nat.lt_succ_of_lt hk_lt⟩) else 0) := fun t => by
        by_cases h1 : t.1 < k
        · have h2 : t.1 < k + 1 := Nat.lt_succ_of_lt h1
          have h3 : t ≠ ⟨k, hk_lt⟩ := fun h => by have := congrArg Fin.val h; dsimp at this; omega
          simp [h1, h2, h3]
        · by_cases h2 : t.1 = k
          · have h3 : t = ⟨k, hk_lt⟩ := Fin.ext h2
            subst h3
            simp
          · have h3 : ¬(t.1 < k + 1) := by omega
            have h4 : t ≠ ⟨k, hk_lt⟩ := fun h => h2 (congrArg Fin.val h)
            simp [h1, h3, h4]
      simp only [hterm, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    have hih := ih (Nat.lt_succ_of_lt hk_lt)
    dsimp only at hih ⊢
    rw [hsplit, ← hih]
    ring

/-- Predictable unit-vector normalization helper (measurable on `ℝ^d`). -/
noncomputable def unitDir (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  if ‖x‖ = 0 then 0 else (‖x‖)⁻¹ • x

lemma norm_unitDir_le_one (x : EuclideanSpace ℝ (Fin d)) : ‖unitDir x‖ ≤ 1 := by
  unfold unitDir
  split_ifs with h0
  · rw [norm_zero]; exact zero_le_one
  · rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr (norm_nonneg x)), inv_mul_cancel₀ h0]

lemma norm_unitDir_eq_one {x : EuclideanSpace ℝ (Fin d)} (hx : x ≠ 0) : ‖unitDir x‖ = 1 := by
  unfold unitDir
  have h0 : ‖x‖ ≠ 0 := norm_ne_zero_iff.mpr hx
  simp only [h0, ↓reduceIte, norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr (norm_nonneg x)), inv_mul_cancel₀ h0]

lemma measurable_unitDir : Measurable (unitDir (d := d)) := by
  unfold unitDir
  exact Measurable.ite (continuous_norm.measurable (measurableSet_singleton (0 : ℝ)))
    measurable_const ((continuous_norm.measurable.inv).smul measurable_id)

lemma quad_rankOne_sub_one_eq_unitDir (x W : EuclideanSpace ℝ (Fin d)) :
    inner ℝ x (matApply (rankOneMat W W - 1) x) = ‖x‖ ^ 2 * ((inner ℝ (unitDir x) W) ^ 2 - 1) := by
  rw [matApply_mat_sub, matApply_one, inner_sub_right, real_inner_self_eq_norm_sq, inner_matApply_rankOne]
  unfold unitDir
  by_cases h0 : ‖x‖ = 0
  · have hx0 : x = 0 := norm_eq_zero.mp h0
    subst hx0; simp
  · simp only [h0, ↓reduceIte, real_inner_smul_left, real_inner_comm x W]
    field_simp [h0]

/-- Predictable quadratic-form weight for unit `v₀`, prefix `j`, dyadic gate `a`. -/
noncomputable def quadGateWeight (P : StageParams d) (j : Fin (P.nFrame + 1)) (a : ℝ)
    (v₀ : EuclideanSpace ℝ (Fin d)) (s : FrameState d P.nFrame) : ℝ :=
  let q := inner ℝ v₀ (matApply (frameCurrQ s) v₀)
  if frameIsDone P s = false ∧ s.1 < j.1 ∧ 0 ≤ q ∧ q ≤ a then q else 0

/-- Predictable direction `S v₀ / ‖S v₀‖` for quadratic-form concentration. -/
noncomputable def quadGateDir (P : StageParams d) (v₀ : EuclideanSpace ℝ (Fin d))
    (s : FrameState d P.nFrame) : EuclideanSpace ℝ (Fin d) :=
  unitDir (matApply (matSqrtSafe (frameCurrQ s)) v₀)

/-- Predictable quadratic-form observable on oracle plays. -/
noncomputable def quadGateObs (P : StageParams d) (j : Fin (P.nFrame + 1)) (a : ℝ)
    (v₀ : EuclideanSpace ℝ (Fin d)) (s : FrameState d P.nFrame) (c : StepCoin d) (bit : Bool) : ℝ :=
  quadGateWeight P j a v₀ s * ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
    radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
    (if bit then 1 else 0) * ((inner ℝ (quadGateDir P v₀ s) (c.1 0)) ^ 2 - 1))

/-- **Quadratic-Form Telescoping Identity**: if `v₀` is a unit vector and `q_i(v₀) ≤ a` for all `i ≤ j`,
then `|⟪v₀, Q_j v₀⟫ - ⟪v₀, midMat_j v₀⟫|` is bounded by `β` times the gated play noise sum plus tiny bias! -/
lemma quad_diff_le_of_gate (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (hL2 : 2 ≤ P.L) (τ : Transcript d P.nFrame)
    (j : Fin (P.nFrame + 1)) {a : ℝ} (ha : 0 < a) {v₀ : EuclideanSpace ℝ (Fin d)} (hv₀ : ‖v₀‖ = 1)
    (hgate : ∀ i : Fin (P.nFrame + 1), i.1 ≤ j.1 → inner ℝ v₀ (matApply (trajQ P τ i) v₀) ≤ a) :
    |inner ℝ v₀ (matApply (trajQ P τ j) v₀) - inner ℝ v₀ (matApply (midMat P f τ j) v₀)| ≤
      P.β * |∑ m : Fin P.nFrame,
        let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
        (quadGateObs P j a v₀ sm (τ m).1 (τ m).2 - frameStepCondMean P f (quadGateObs P j a v₀) sm)| +
      P.β * (P.nFrame : ℝ) * a * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) := by
  have hspec := frameRunKernel_trajectory_spec P τ
  have hinv := hspec.1
  -- Step 1: Telescope `⟪v₀, Q_j v₀⟫ - ⟪v₀, midMat_j v₀⟫` into a step sum over `t < j`!
  have htel : inner ℝ v₀ (matApply (trajQ P τ j) v₀) - inner ℝ v₀ (matApply (midMat P f τ j) v₀) =
      ∑ t : Fin P.nFrame, if t.1 < j.1 then
        (inner ℝ v₀ (matApply (trajQ P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩) v₀) -
          inner ℝ v₀ (matApply (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) v₀) -
          P.β * inner ℝ v₀ (matApply (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * trueM P f τ t *
            trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) v₀)) else 0 := by
    have h1 := fin_telescope (fun i => inner ℝ v₀ (matApply (trajQ P τ i) v₀)) j
    have h0 : inner ℝ v₀ (matApply (trajQ P τ ⟨0, Nat.succ_pos _⟩) v₀) = (d : ℝ) := by
      rw [trajQ_zero, matApply_mat_smul, matApply_one, inner_smul_right, real_inner_self_eq_norm_sq, hv₀]; ring
    have hmid_val : inner ℝ v₀ (matApply (midMat P f τ j) v₀) =
        (d : ℝ) + P.β * ∑ t : Fin P.nFrame, if t.1 < j.1 then
          inner ℝ v₀ (matApply (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * trueM P f τ t *
            trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) v₀) else 0 := by
      unfold midMat
      rw [matApply_mat_add, matApply_mat_smul, matApply_one, matApply_mat_smul, inner_add_right,
        inner_smul_right, inner_smul_right, real_inner_self_eq_norm_sq, hv₀, one_pow, mul_one]
      congr 2
      have hlin : ∀ (s : Finset (Fin P.nFrame)) (F : Fin P.nFrame → Matrix (Fin d) (Fin d) ℝ),
          inner ℝ v₀ (matApply (∑ t ∈ s, F t) v₀) = ∑ t ∈ s, inner ℝ v₀ (matApply (F t) v₀) := fun s F => by
        classical
        induction s using Finset.induction_on with
        | empty => simp [matApply_zero_mat]
        | insert a s ha ih => rw [Finset.sum_insert ha, Finset.sum_insert ha, matApply_mat_add, inner_add_right, ih]
      rw [hlin]
      refine Finset.sum_congr rfl fun t _ => ?_
      split_ifs <;> simp [matApply_zero_mat]
    set S_mid := ∑ t : Fin P.nFrame, if t.1 < j.1 then
      inner ℝ v₀ (matApply (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * trueM P f τ t *
        trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) v₀) else 0
    rw [hmid_val, show inner ℝ v₀ (matApply (trajQ P τ j) v₀) - ((d : ℝ) + P.β * S_mid) =
        (inner ℝ v₀ (matApply (trajQ P τ j) v₀) - (d : ℝ)) - P.β * S_mid by ring, ← h0, h1]
    dsimp only [S_mid]
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun t _ => ?_
    split_ifs <;> ring
  -- Step 2: Vanishing on frozen and virtual steps, and match on real plays via `frameSum_eq_playSum`!
  let F_step : Fin P.nFrame → ℝ := fun t =>
    inner ℝ v₀ (matApply (trajQ P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩) v₀) -
      inner ℝ v₀ (matApply (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) v₀) -
      P.β * inner ℝ v₀ (matApply (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * trueM P f τ t *
        trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) v₀)
  let F_play : Fin P.nFrame → ℝ := fun m =>
    let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
    let Q := frameCurrQ sm
    let μ := frameCurrMu sm
    let S := matSqrtSafe Q
    let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μ + matApply S⁻¹ w)
    P.β * inner ℝ (matApply S v₀) (matApply (frameRealMHat P Q μ ((τ m).1.1 0) (τ m).2 - gaussHessMat l 0) (matApply S v₀))
  have hvanish : ∀ t : Fin P.nFrame, t.1 < j.1 →
      trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false ∨ trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true →
      F_step t = 0 := fun t _ hor => by
    dsimp only [F_step]
    rcases hor with hfa | hvt
    · have hge : ((frameRunKernel P).sm.runState ((frameRunKernel P).init ()) τ).1 ≤ t.1 := by
        by_contra hlt; push Not at hlt
        have := (trajActive_iff_lt_stopIdx P τ t).mpr hlt; rw [hfa] at this; exact Bool.false_ne_true this
      have hq1 := (hinv.2.2.2.1 ⟨t.1, Nat.lt_succ_of_lt t.2⟩ hge).1
      have hq2 := (hinv.2.2.2.1 ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ (Nat.le_succ_of_le hge)).1
      have hq_eq : trajQ P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ = trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ := hq2.trans hq1.symm
      have hM0 : trueM P f τ t = 0 := by unfold trueM; dsimp only; simp only [hfa, ↓reduceIte]
      rw [hq_eq, hM0, Matrix.mul_zero, Matrix.zero_mul, matApply_zero_mat, inner_zero_right]; ring
    · by_cases hfa : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false
      · have hge : ((frameRunKernel P).sm.runState ((frameRunKernel P).init ()) τ).1 ≤ t.1 := by
          by_contra hlt; push Not at hlt
          have := (trajActive_iff_lt_stopIdx P τ t).mpr hlt; rw [hfa] at this; exact Bool.false_ne_true this
        have hq1 := (hinv.2.2.2.1 ⟨t.1, Nat.lt_succ_of_lt t.2⟩ hge).1
        have hq2 := (hinv.2.2.2.1 ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ (Nat.le_succ_of_le hge)).1
        have hq_eq : trajQ P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ = trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ := hq2.trans hq1.symm
        have hM0 : trueM P f τ t = 0 := by unfold trueM; dsimp only; simp only [hfa, ↓reduceIte]
        rw [hq_eq, hM0, Matrix.mul_zero, Matrix.zero_mul, matApply_zero_mat, inner_zero_right]; ring
      · have hact_eq : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true := by
          cases h : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ <;> [exact absurd h hfa; rfl]
        have hlt := (trajActive_iff_lt_stopIdx P τ t).mp hact_eq
        have hpre := hinv.2.2.2.2.1 t hlt
        have hact_prop : frameActiveProp P (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) := hpre.2.1
        have ⟨hQpd, _, _, _, _, _⟩ := frameActive_matrix_bounds P hact_prop
        obtain ⟨_, hQ1_eq, _⟩ := hpre.2.2.1 hvt
        have hQ1_eq' : trajQ P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ =
            (frameUpdateQM P (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)
              ((penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹ •
                penGrad P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))
              ((penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹ •
                penHess P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))).1 := hQ1_eq
        have hqd := quad_step_diff P (Q := trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)
          (μ := trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)
          (gHat := (penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹ •
            penGrad P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))
          (MHat := (penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹ •
            penHess P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))
          (v := v₀) hQpd
        dsimp only at hqd
        have htrueM : trueM P f τ t = (penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹ •
            penHess P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) := by
          unfold trueM; dsimp only; simp only [hfa, hvt, Bool.true_eq_false, ↓reduceIte]
        have hS_H := matSqrtSafe_isHermitian (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)
        have hST : (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)ᵀ = trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ := by
          ext a b; have := congrFun (congrFun hS_H a) b; simpa [trajS, Matrix.conjTranspose_apply, star_trivial] using this
        rw [hQ1_eq', hqd, htrueM, matApply_mul, matApply_mul, inner_matApply_transpose (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩), hST]
        dsimp only [trajS]; ring
  have hmatch : ∀ m : Fin P.nFrame,
      let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      ∀ (hnd : frameIsDone P sm = false), sm.1 < j.1 →
        F_step ⟨sm.1, ((frameIsDone_eq_false_iff P sm).mp hnd).2⟩ = F_play m := fun m hnd _ => by
    set sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
    have hm_spec := (hspec.2.2.1 m).2 hnd
    have hsm_lt := ((frameIsDone_eq_false_iff P sm).mp hnd).2
    have ⟨hQpd, _, _, _, _, _⟩ := frameActive_matrix_bounds P hm_spec.1
    have hQ_eq : trajQ P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = frameCurrQ sm := hm_spec.2.2.1
    have hμ_eq : trajMu P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = frameCurrMu sm := hm_spec.2.2.2.1
    have hact_eq : trajActive P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = true := congrArg Prod.fst hm_spec.2.2.2.2.1
    have hvirt_eq : trajVirt P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = false := congrArg Prod.snd hm_spec.2.2.2.2.1
    have hQ1_eq : trajQ P τ ⟨sm.1 + 1, Nat.succ_lt_succ hsm_lt⟩ =
        (frameUpdateQM P (frameCurrQ sm) (frameCurrMu sm)
          (frameRealGHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)
          (frameRealMHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)).1 := hm_spec.2.2.2.2.2.1
    have hqd := quad_step_diff P (Q := frameCurrQ sm) (μ := frameCurrMu sm)
      (gHat := frameRealGHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)
      (MHat := frameRealMHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)
      (v := v₀) hQpd
    dsimp only at hqd
    have htrueM : trueM P f τ ⟨sm.1, hsm_lt⟩ =
        gaussHessMat (fun w => radExt f P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ w)) 0 := by
      unfold trueM; dsimp only
      simp only [hact_eq, hvirt_eq, Bool.true_eq_false, Bool.false_eq_true, ↓reduceIte, hQ_eq, hμ_eq]
    have hS_H := matSqrtSafe_isHermitian (frameCurrQ sm)
    have hST : (matSqrtSafe (frameCurrQ sm))ᵀ = matSqrtSafe (frameCurrQ sm) := by
      ext a b; have := congrFun (congrFun hS_H a) b; simpa [Matrix.conjTranspose_apply, star_trivial] using this
    dsimp only [F_step, F_play, trajS]
    rw [hQ1_eq, hQ_eq, hqd, htrueM, matApply_mul, matApply_mul,
      inner_matApply_transpose (matSqrtSafe (frameCurrQ sm)), hST,
      matApply_mat_sub, inner_sub_right]
    ring
  have hbij := frameSum_eq_playSum P τ j F_step F_play hvanish hmatch
  rw [htel, hbij]
  -- Step 3: Split each play term into `β * (X - condMean) + β * bias`!
  have hsplit : (∑ m : Fin P.nFrame,
      if frameIsDone P ((frameRunKernel P).stateAt () m.1 m.2.le τ) = false ∧
        ((frameRunKernel P).stateAt () m.1 m.2.le τ).1 < j.1 then F_play m else 0) =
      P.β * (∑ m : Fin P.nFrame,
        let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
        (quadGateObs P j a v₀ sm (τ m).1 (τ m).2 - frameStepCondMean P f (quadGateObs P j a v₀) sm)) +
      P.β * (∑ m : Fin P.nFrame,
        let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
        if frameIsDone P sm = false ∧ sm.1 < j.1 then
          let Q := frameCurrQ sm
          let μ := frameCurrMu sm
          let S := matSqrtSafe Q
          let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μ + matApply S⁻¹ w)
          inner ℝ (matApply S v₀) (matApply (penHess P.G Q μ) (matApply S v₀)) +
            frameStepCondMean P f (quadGateObs P j a v₀) sm -
            inner ℝ (matApply S v₀) (matApply (gaussHessMat l 0) (matApply S v₀))
        else 0) := by
    rw [← mul_add, ← Finset.sum_add_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun m _ => ?_
    set sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
    by_cases hcond : frameIsDone P sm = false ∧ sm.1 < j.1
    · have hm_spec := (hspec.2.2.1 m).2 hcond.1
      have hsm_lt := ((frameIsDone_eq_false_iff P sm).mp hcond.1).2
      have hQ_eq : trajQ P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = frameCurrQ sm := hm_spec.2.2.1
      have ⟨hQpd, hS_eq, hS_sq, _, _, _⟩ := frameActive_matrix_bounds P hm_spec.1
      have hS_H := matSqrt_isHermitian (frameCurrQ sm)
      have hST : (matSqrt (frameCurrQ sm))ᵀ = matSqrt (frameCurrQ sm) := by
        ext r c; have := congrFun (congrFun hS_H r) c; simpa [Matrix.conjTranspose_apply, star_trivial] using this
      have hq_eq : inner ℝ v₀ (matApply (frameCurrQ sm) v₀) = ‖matApply (matSqrtSafe (frameCurrQ sm)) v₀‖ ^ 2 := by
        calc inner ℝ v₀ (matApply (frameCurrQ sm) v₀)
            = inner ℝ v₀ (matApply (matSqrt (frameCurrQ sm) * matSqrt (frameCurrQ sm)) v₀) := by rw [hS_sq]
          _ = ‖matApply (matSqrtSafe (frameCurrQ sm)) v₀‖ ^ 2 := by
              rw [hS_eq, matApply_mul, inner_matApply_transpose (matSqrt (frameCurrQ sm)), hST, real_inner_self_eq_norm_sq]
      have hq_nn : 0 ≤ inner ℝ v₀ (matApply (frameCurrQ sm) v₀) := by rw [hq_eq]; exact sq_nonneg _
      have hq_le : inner ℝ v₀ (matApply (frameCurrQ sm) v₀) ≤ a := by
        rw [← hQ_eq]; exact hgate ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ (Nat.le_of_lt hcond.2)
      have hw_eq : quadGateWeight P j a v₀ sm = ‖matApply (matSqrtSafe (frameCurrQ sm)) v₀‖ ^ 2 := by
        unfold quadGateWeight; dsimp only
        have hall : frameIsDone P sm = false ∧ sm.1 < j.1 ∧
            0 ≤ inner ℝ v₀ (matApply (frameCurrQ sm) v₀) ∧ inner ℝ v₀ (matApply (frameCurrQ sm) v₀) ≤ a :=
          ⟨hcond.1, hcond.2, hq_nn, hq_le⟩
        rw [ite_eq_left_iff.mpr fun hn => absurd hall hn, hq_eq]
      have hobs_eq : quadGateObs P j a v₀ sm (τ m).1 (τ m).2 =
          ((if ‖(τ m).1.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
            radScale P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ ((τ m).1.1 0)) *
            (if (τ m).2 then 1 else 0)) *
          inner ℝ (matApply (matSqrtSafe (frameCurrQ sm)) v₀)
            (matApply (rankOneMat ((τ m).1.1 0) ((τ m).1.1 0) - 1) (matApply (matSqrtSafe (frameCurrQ sm)) v₀)) := by
        unfold quadGateObs quadGateDir
        rw [hw_eq, quad_rankOne_sub_one_eq_unitDir]; ring
      simp only [hcond, and_self, ↓reduceIte]
      dsimp only [F_play, frameRealMHat]
      rw [matApply_mat_sub, matApply_mat_add, matApply_mat_smul, inner_sub_right, inner_add_right, inner_smul_right, hobs_eq]
      ring
    · have hw0 : quadGateWeight P j a v₀ sm = 0 := by
        unfold quadGateWeight; dsimp only
        have hnot : ¬(frameIsDone P sm = false ∧ sm.1 < j.1 ∧
            0 ≤ inner ℝ v₀ (matApply (frameCurrQ sm) v₀) ∧ inner ℝ v₀ (matApply (frameCurrQ sm) v₀) ≤ a) :=
          fun h => hcond ⟨h.1, h.2.1⟩
        simp only [hnot, ↓reduceIte]
      have hobs0 : ∀ c bit, quadGateObs P j a v₀ sm c bit = 0 := fun c bit => by
        unfold quadGateObs; rw [hw0, zero_mul]
      have hcm0 : frameStepCondMean P f (quadGateObs P j a v₀) sm = 0 := by
        unfold frameStepCondMean; simp [hobs0]
      simp only [hcond, ↓reduceIte, hobs0, hcm0, sub_self, add_zero, mul_zero]
  rw [hsplit]
  -- Step 4: Bound the bias sum using `frameStepCondMean_bias_bounds`!
  have hbias : |∑ m : Fin P.nFrame,
      let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      if frameIsDone P sm = false ∧ sm.1 < j.1 then
        let Q := frameCurrQ sm
        let μ := frameCurrMu sm
        let S := matSqrtSafe Q
        let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μ + matApply S⁻¹ w)
        inner ℝ (matApply S v₀) (matApply (penHess P.G Q μ) (matApply S v₀)) +
          frameStepCondMean P f (quadGateObs P j a v₀) sm -
          inner ℝ (matApply S v₀) (matApply (gaussHessMat l 0) (matApply S v₀))
      else 0| ≤
      (P.nFrame : ℝ) * a * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) := by
    calc |∑ m : Fin P.nFrame, _|
        ≤ ∑ m : Fin P.nFrame, |_| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _m : Fin P.nFrame, (a * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4))) := by
          refine Finset.sum_le_sum fun m _ => ?_
          set sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
          by_cases hcond : frameIsDone P sm = false ∧ sm.1 < j.1
          · simp only [hcond, and_self, ↓reduceIte]
            have hm_spec := (hspec.2.2.1 m).2 hcond.1
            have hsm_lt := ((frameIsDone_eq_false_iff P sm).mp hcond.1).2
            have hQ_eq : trajQ P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = frameCurrQ sm := hm_spec.2.2.1
            have ⟨hQpd, hS_eq, hS_sq, hSpd, _, _⟩ := frameActive_matrix_bounds P hm_spec.1
            have hS_H := matSqrt_isHermitian (frameCurrQ sm)
            have hST : (matSqrt (frameCurrQ sm))ᵀ = matSqrt (frameCurrQ sm) := by
              ext r c; have := congrFun (congrFun hS_H r) c; simpa [Matrix.conjTranspose_apply, star_trivial] using this
            have hq_eq : inner ℝ v₀ (matApply (frameCurrQ sm) v₀) = ‖matApply (matSqrtSafe (frameCurrQ sm)) v₀‖ ^ 2 := by
              calc inner ℝ v₀ (matApply (frameCurrQ sm) v₀)
                  = inner ℝ v₀ (matApply (matSqrt (frameCurrQ sm) * matSqrt (frameCurrQ sm)) v₀) := by rw [hS_sq]
                _ = ‖matApply (matSqrtSafe (frameCurrQ sm)) v₀‖ ^ 2 := by
                    rw [hS_eq, matApply_mul, inner_matApply_transpose (matSqrt (frameCurrQ sm)), hST, real_inner_self_eq_norm_sq]
            have hq_le : ‖matApply (matSqrtSafe (frameCurrQ sm)) v₀‖ ^ 2 ≤ a := by
              rw [← hq_eq, ← hQ_eq]; exact hgate ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ (Nat.le_of_lt hcond.2)
            have hSv_ne : matApply (matSqrtSafe (frameCurrQ sm)) v₀ ≠ 0 := by
              intro h0
              have hq0 : inner ℝ v₀ (matApply (frameCurrQ sm) v₀) = 0 := by rw [hq_eq, h0, norm_zero, zero_pow two_ne_zero]
              have hpos := (matLe_iff_quad (isHermitian_smul_real _ Matrix.isHermitian_one) hQpd.1).mp hm_spec.1.2.1 v₀
              rw [matApply_mat_smul, matApply_one, inner_smul_right, real_inner_self_eq_norm_sq, hv₀, one_pow, mul_one] at hpos
              have := P.d_pos; linarith
            set u := quadGateDir P v₀ sm
            have hu1 : ‖u‖ = 1 := norm_unitDir_eq_one hSv_ne
            have hSv_eq : matApply (matSqrtSafe (frameCurrQ sm)) v₀ = ‖matApply (matSqrtSafe (frameCurrQ sm)) v₀‖ • u := by
              dsimp only [u, quadGateDir, unitDir]
              have hne : ‖matApply (matSqrtSafe (frameCurrQ sm)) v₀‖ ≠ 0 := norm_ne_zero_iff.mpr hSv_ne
              simp only [hne, ↓reduceIte, smul_smul, mul_inv_cancel₀ hne, one_smul]
            have hw_eq : quadGateWeight P j a v₀ sm = ‖matApply (matSqrtSafe (frameCurrQ sm)) v₀‖ ^ 2 := by
              unfold quadGateWeight; dsimp only
              have hall : frameIsDone P sm = false ∧ sm.1 < j.1 ∧
                  0 ≤ inner ℝ v₀ (matApply (frameCurrQ sm) v₀) ∧ inner ℝ v₀ (matApply (frameCurrQ sm) v₀) ≤ a :=
                ⟨hcond.1, hcond.2, by rw [hq_eq]; exact sq_nonneg _, by rw [hq_eq]; exact hq_le⟩
              rw [ite_eq_left_iff.mpr fun hn => absurd hall hn, hq_eq]
            have hcm_factor : frameStepCondMean P f (quadGateObs P j a v₀) sm =
                ‖matApply (matSqrtSafe (frameCurrQ sm)) v₀‖ ^ 2 *
                ∫ c, (f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0))) *
                  ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                    radScale P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0)) * (if true then 1 else 0) *
                    ((inner ℝ u (c.1 0)) ^ 2 - 1)) +
                  (1 - f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0)))) *
                  ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                    radScale P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0)) * (if false then 1 else 0) *
                    ((inner ℝ u (c.1 0)) ^ 2 - 1))) ∂stepCoinLaw d := by
              unfold frameStepCondMean; rw [← integral_const_mul]
              refine integral_congr_ae (Filter.Eventually.of_forall fun c => by
                dsimp only [quadGateObs]; rw [hw_eq]; ring)
            have hscale_mat : ∀ M : Matrix (Fin d) (Fin d) ℝ,
                inner ℝ (matApply (matSqrtSafe (frameCurrQ sm)) v₀) (matApply M (matApply (matSqrtSafe (frameCurrQ sm)) v₀)) =
                ‖matApply (matSqrtSafe (frameCurrQ sm)) v₀‖ ^ 2 * inner ℝ u (matApply M u) := fun M => by
              conv_lhs => rw [hSv_eq]
              rw [matApply_smul, inner_smul_left, inner_smul_right]; simp only [conj_trivial]; ring
            rw [hscale_mat, hscale_mat, hcm_factor, ← mul_add, ← mul_sub, abs_mul, abs_of_nonneg (sq_nonneg _)]
            have hcb := (frameStepCondMean_bias_bounds P hf hm_spec.1 hm_spec.2.1 hL2).2.1 u hu1
            exact mul_le_mul hq_le hcb (abs_nonneg _) ha.le
          · simp only [hcond, ↓reduceIte, abs_zero]; positivity
      _ = _ := by simp [mul_assoc]
  set S_noise := ∑ m : Fin P.nFrame,
      let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      (quadGateObs P j a v₀ sm (τ m).1 (τ m).2 - frameStepCondMean P f (quadGateObs P j a v₀) sm)
  set S_bias := ∑ m : Fin P.nFrame,
      let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      if frameIsDone P sm = false ∧ sm.1 < j.1 then
        let Q := frameCurrQ sm
        let μ := frameCurrMu sm
        let S := matSqrtSafe Q
        let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μ + matApply S⁻¹ w)
        inner ℝ (matApply S v₀) (matApply (penHess P.G Q μ) (matApply S v₀)) +
          frameStepCondMean P f (quadGateObs P j a v₀) sm -
          inner ℝ (matApply S v₀) (matApply (gaussHessMat l 0) (matApply S v₀))
      else 0
  calc |P.β * S_noise + P.β * S_bias|
      ≤ |P.β * S_noise| + |P.β * S_bias| := abs_add_le _ _
    _ = P.β * |S_noise| + P.β * |S_bias| := by rw [abs_mul, abs_mul, abs_of_pos P.β_pos]
    _ ≤ P.β * |S_noise| + P.β * ((P.nFrame : ℝ) * a * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4))) :=
        add_le_add le_rfl (mul_le_mul_of_nonneg_left hbias P.β_pos.le)
    _ = _ := by ring

/-- Predictable trace weight for prefix `j`. -/
noncomputable def traceGateWeight (P : StageParams d) (j : Fin (P.nFrame + 1))
    (s : FrameState d P.nFrame) : ℝ :=
  if frameIsDone P s = false ∧ s.1 < j.1 then 1 else 0

/-- Predictable trace observable on oracle plays. -/
noncomputable def traceGateObs (P : StageParams d) (j : Fin (P.nFrame + 1))
    (s : FrameState d P.nFrame) (c : StepCoin d) (bit : Bool) : ℝ :=
  traceGateWeight P j s * ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
    radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
    (if bit then 1 else 0) * (‖c.1 0‖ ^ 2 - (d : ℝ)))

/-- **Cumulative Trace Bound from Log-Det + Trace Noise** (`eq:matrix` line 3). -/
lemma trace_sum_le_of_noise :
    ∃ C₀_tr : ℝ, 1000 ≤ C₀_tr ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_tr ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ (τ : Transcript d P.nFrame) (j : Fin (P.nFrame + 1)),
            P.β * ∑ t : Fin P.nFrame, (if t.1 < j.1 then (trueM P f τ t).trace else 0) ≤
              (d : ℝ) * Real.log (2 * P.H0 / (d : ℝ)) +
              P.β ^ 2 * (P.nFrame : ℝ) * (6000 * (d : ℝ) ^ 2 * P.L ^ 6) +
              P.β * |∑ m : Fin P.nFrame,
                let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
                (traceGateObs P j sm (τ m).1 (τ m).2 - frameStepCondMean P f (traceGateObs P j) sm)| +
              P.β * (P.nFrame : ℝ) * (d : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) := by
  obtain ⟨C₀_step, hC1, hdet⟩ := frameStep_deterministic_bounds
  obtain ⟨C₀_pd, hC2, hpd_all⟩ := trajQ_posDef_bounds
  refine ⟨max C₀_step C₀_pd, le_trans hC1 (le_max_left _ _), fun {d} P hC₀ {f} hf τ j => ?_⟩
  have hC1' : C₀_step ≤ P.C₀ := le_trans (le_max_left _ _) hC₀
  have hC2' : C₀_pd ≤ P.C₀ := le_trans (le_max_right _ _) hC₀
  have hL2 : 2 ≤ P.L := le_trans (by norm_num : (2 : ℝ) ≤ 1000) (le_trans (le_trans hC1 hC1') P.L_ge_C0)
  have hspec := frameRunKernel_trajectory_spec P τ
  have hinv := hspec.1
  -- Step 1: Log-det telescope gives `∑_{t < j} (β tr M̂_t - β^2 ‖M̂_t‖_F^2) ≤ log det Q_j - log det Q_0 ≤ d log(2 H_0 / d)`.
  have hlog_ub : Real.log (trajQ P τ j).det - Real.log (trajQ P τ ⟨0, Nat.succ_pos _⟩).det ≤
      (d : ℝ) * Real.log (2 * P.H0 / (d : ℝ)) := by
    have ⟨hQpd_j, _, hQhi_j, _⟩ := hpd_all P hC2' τ j
    have h1 := log_det_le_of_matLe_smul_one hQpd_j (by have := P.H0_pos; positivity) hQhi_j
    have h0 : Real.log (trajQ P τ ⟨0, Nat.succ_pos _⟩).det = (d : ℝ) * Real.log (d : ℝ) := by
      rw [trajQ_zero, Matrix.det_smul, Matrix.det_one, mul_one, Fintype.card_fin, Real.log_pow]
    rw [h0, Real.log_div (by have := P.H0_pos; positivity) P.d_pos.ne']
    linarith
  -- Step 2: Compare `β ∑_{t < j} tr trueM_t` against `log det Q_j - log det Q_0 + β^2 n * 6000 d^2 L^6`!
  let F_step : Fin P.nFrame → ℝ := fun t =>
    P.β * (trueM P f τ t).trace -
      (Real.log (trajQ P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩).det - Real.log (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩).det) -
      P.β ^ 2 * (6000 * (d : ℝ) ^ 2 * P.L ^ 6)
  let diffStep : Fin P.nFrame → ℝ := fun t =>
    if trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false ∨ trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true then 0
    else
      P.β * (trueM P f τ t).trace -
        (Real.log (trajQ P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩).det - Real.log (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩).det) -
        P.β ^ 2 * (6000 * (d : ℝ) ^ 2 * P.L ^ 6)
  have hF_le_diff : ∀ t : Fin P.nFrame, t.1 < j.1 → F_step t ≤ diffStep t := fun t _ => by
    dsimp only [F_step, diffStep]
    split_ifs with hfv
    · rcases hfv with hfa | hvt
      · have hge : ((frameRunKernel P).sm.runState ((frameRunKernel P).init ()) τ).1 ≤ t.1 := by
          by_contra hlt; push Not at hlt
          have := (trajActive_iff_lt_stopIdx P τ t).mpr hlt; rw [hfa] at this; exact Bool.false_ne_true this
        have hq1 := (hinv.2.2.2.1 ⟨t.1, Nat.lt_succ_of_lt t.2⟩ hge).1
        have hq2 := (hinv.2.2.2.1 ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ (Nat.le_succ_of_le hge)).1
        have hq_eq : trajQ P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ = trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ := hq2.trans hq1.symm
        have hM0 : trueM P f τ t = 0 := by unfold trueM; dsimp only; simp only [hfa, ↓reduceIte]
        rw [hq_eq, hM0, Matrix.trace_zero, sub_self, mul_zero, sub_zero]
        have : 0 ≤ P.β ^ 2 * (6000 * (d : ℝ) ^ 2 * P.L ^ 6) := by positivity
        linarith
      · by_cases hfa : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false
        · have hge : ((frameRunKernel P).sm.runState ((frameRunKernel P).init ()) τ).1 ≤ t.1 := by
            by_contra hlt; push Not at hlt
            have := (trajActive_iff_lt_stopIdx P τ t).mpr hlt; rw [hfa] at this; exact Bool.false_ne_true this
          have hq1 := (hinv.2.2.2.1 ⟨t.1, Nat.lt_succ_of_lt t.2⟩ hge).1
          have hq2 := (hinv.2.2.2.1 ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ (Nat.le_succ_of_le hge)).1
          have hq_eq : trajQ P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ = trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ := hq2.trans hq1.symm
          have hM0 : trueM P f τ t = 0 := by unfold trueM; dsimp only; simp only [hfa, ↓reduceIte]
          rw [hq_eq, hM0, Matrix.trace_zero, sub_self, mul_zero, sub_zero]
          have : 0 ≤ P.β ^ 2 * (6000 * (d : ℝ) ^ 2 * P.L ^ 6) := by positivity
          linarith
        · have hact_eq : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true := by
            cases h : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ <;> [exact absurd h hfa; rfl]
          have hlt := (trajActive_iff_lt_stopIdx P τ t).mp hact_eq
          have hpre := hinv.2.2.2.2.1 t hlt
          have hact_prop : frameActiveProp P (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) := hpre.2.1
          have ⟨hQpd, _, _, _, _, _⟩ := frameActive_matrix_bounds P hact_prop
          obtain ⟨hgt, hQ1_eq, _⟩ := hpre.2.2.1 hvt
          have hQ1_eq' : trajQ P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ =
              (frameUpdateQM P (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)
                ((penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹ •
                  penGrad P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))
                ((penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹ •
                  penHess P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))).1 := hQ1_eq
          have hd_v := (hdet P hC1' hact_prop).1 hgt
          have hMH := isHermitian_smul_real (penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹
            (penHess_isHermitian P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))
          have hld := log_det_step_bound P hQpd hMH hd_v.2.2.2.1
            (μ := trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)
            (gHat := (penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹ •
              penGrad P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))
          dsimp only at hld
          have htrueM : trueM P f τ t = (penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹ •
              penHess P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) := by
            unfold trueM; dsimp only; simp only [hfa, hvt, Bool.true_eq_false, ↓reduceIte]
          rw [hQ1_eq', htrueM]
          have hF := mul_le_mul_of_nonneg_left hd_v.2.2.1 (sq_nonneg P.β)
          linarith
    · exact le_rfl
  -- Step 3: On every real play `m`, `diffStep ≤ β * (tr trueM - tr M̂)`!
  let G_play : Fin P.nFrame → ℝ := fun m =>
    let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
    let Q := frameCurrQ sm
    let μ := frameCurrMu sm
    let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)
    P.β * ((gaussHessMat l 0).trace - (frameRealMHat P Q μ ((τ m).1.1 0) (τ m).2).trace)
  have hreal_bound : (∑ t : Fin P.nFrame, if t.1 < j.1 then diffStep t else 0) ≤
      ∑ m : Fin P.nFrame, if frameIsDone P ((frameRunKernel P).stateAt () m.1 m.2.le τ) = false ∧
        ((frameRunKernel P).stateAt () m.1 m.2.le τ).1 < j.1 then G_play m else 0 := by
    let F_play_exact : Fin P.nFrame → ℝ := fun m =>
      let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      if hnd : frameIsDone P sm = false then diffStep ⟨sm.1, ((frameIsDone_eq_false_iff P sm).mp hnd).2⟩ else 0
    have hbij := frameSum_eq_playSum P τ j diffStep F_play_exact
      (fun t _ hor => by dsimp only [diffStep]; simp only [hor, ↓reduceIte])
      (fun m hnd _ => by dsimp only [F_play_exact]; simp only [hnd, ↓reduceDIte])
    rw [hbij]
    refine Finset.sum_le_sum fun m _ => ?_
    set sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
    by_cases hcond : frameIsDone P sm = false ∧ sm.1 < j.1
    · simp only [hcond, and_self, ↓reduceIte]
      change (if hnd : frameIsDone P sm = false then diffStep ⟨sm.1, ((frameIsDone_eq_false_iff P sm).mp hnd).2⟩ else 0) ≤ G_play m
      split_ifs with hnd'
      swap; · exact absurd hcond.1 hnd'
      have hm_spec := (hspec.2.2.1 m).2 hcond.1
      have hsm_lt := ((frameIsDone_eq_false_iff P sm).mp hcond.1).2
      have ⟨hQpd, _, _, _, _, _⟩ := frameActive_matrix_bounds P hm_spec.1
      have hQ_eq : trajQ P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = frameCurrQ sm := hm_spec.2.2.1
      have hμ_eq : trajMu P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = frameCurrMu sm := hm_spec.2.2.2.1
      have hact_eq : trajActive P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = true := congrArg Prod.fst hm_spec.2.2.2.2.1
      have hvirt_eq : trajVirt P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = false := congrArg Prod.snd hm_spec.2.2.2.2.1
      have hQ1_eq : trajQ P τ ⟨sm.1 + 1, Nat.succ_lt_succ hsm_lt⟩ =
          (frameUpdateQM P (frameCurrQ sm) (frameCurrMu sm)
            (frameRealGHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)
            (frameRealMHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)).1 := hm_spec.2.2.2.2.2.1
      have hd_m := (hdet P hC1' hm_spec.1).2 hm_spec.2.1 ((τ m).1.1 0) (τ m).2
      have hMH : (frameRealMHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2).IsHermitian := by
        unfold frameRealMHat
        refine Matrix.IsHermitian.add (penHess_isHermitian _ _ _) (isHermitian_smul_real _ ?_)
        refine Matrix.IsHermitian.sub ?_ Matrix.isHermitian_one
        ext a b; simp [rankOneMat, Matrix.conjTranspose_apply, mul_comm]
      have hld := log_det_step_bound P hQpd hMH hd_m.2.2.2.1
        (μ := frameCurrMu sm) (gHat := frameRealGHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)
      dsimp only at hld
      have htrueM : trueM P f τ ⟨sm.1, hsm_lt⟩ =
          gaussHessMat (fun w => radExt f P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ w)) 0 := by
        unfold trueM; dsimp only
        simp only [hact_eq, hvirt_eq, Bool.true_eq_false, Bool.false_eq_true, ↓reduceIte, hQ_eq, hμ_eq]
      dsimp only [diffStep, G_play]
      simp only [hact_eq, hvirt_eq, Bool.true_eq_false, Bool.false_eq_true, or_self, ↓reduceIte]
      rw [hQ1_eq, hQ_eq, htrueM]
      have hF := mul_le_mul_of_nonneg_left hd_m.2.2.1 (sq_nonneg P.β)
      linarith
    · simp only [hcond, ↓reduceIte, le_rfl]
  -- Step 4: Bound `∑_{m active < j} G_play m` using centered trace play sum + trace bias!
  have htr_rankOne : ∀ W : EuclideanSpace ℝ (Fin d), (rankOneMat W W - 1).trace = ‖W‖ ^ 2 - (d : ℝ) := fun W => by
    rw [Matrix.trace_sub, Matrix.trace_one, Fintype.card_fin]
    congr 1
    rw [Matrix.trace, EuclideanSpace.norm_sq_eq]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [rankOneMat, Real.norm_eq_abs, sq]
  have hG_play_bound : (∑ m : Fin P.nFrame, if frameIsDone P ((frameRunKernel P).stateAt () m.1 m.2.le τ) = false ∧
        ((frameRunKernel P).stateAt () m.1 m.2.le τ).1 < j.1 then G_play m else 0) ≤
      P.β * |∑ m : Fin P.nFrame,
        let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
        (traceGateObs P j sm (τ m).1 (τ m).2 - frameStepCondMean P f (traceGateObs P j) sm)| +
      P.β * (P.nFrame : ℝ) * (d : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) := by
    have hsplit : (∑ m : Fin P.nFrame, if frameIsDone P ((frameRunKernel P).stateAt () m.1 m.2.le τ) = false ∧
          ((frameRunKernel P).stateAt () m.1 m.2.le τ).1 < j.1 then G_play m else 0) =
        -P.β * (∑ m : Fin P.nFrame,
          let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
          (traceGateObs P j sm (τ m).1 (τ m).2 - frameStepCondMean P f (traceGateObs P j) sm)) +
        P.β * (∑ m : Fin P.nFrame,
          let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
          if frameIsDone P sm = false ∧ sm.1 < j.1 then
            let Q := frameCurrQ sm
            let μ := frameCurrMu sm
            let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)
            (gaussHessMat l 0).trace - ((penHess P.G Q μ).trace + frameStepCondMean P f (traceGateObs P j) sm)
          else 0) := by
      rw [neg_mul, ← sub_eq_neg_add, ← mul_sub, ← Finset.sum_sub_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl fun m _ => ?_
      set sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      by_cases hcond : frameIsDone P sm = false ∧ sm.1 < j.1
      · simp only [hcond, and_self, ↓reduceIte]
        have hw1 : traceGateWeight P j sm = 1 := by unfold traceGateWeight; simp [hcond]
        dsimp only [G_play, frameRealMHat, traceGateObs]
        rw [Matrix.trace_add, Matrix.trace_smul, smul_eq_mul, htr_rankOne, hw1, one_mul]
        ring
      · have hw0 : traceGateWeight P j sm = 0 := by unfold traceGateWeight; simp [hcond]
        have hobs0 : ∀ c bit, traceGateObs P j sm c bit = 0 := fun c bit => by unfold traceGateObs; rw [hw0, zero_mul]
        have hcm0 : frameStepCondMean P f (traceGateObs P j) sm = 0 := by unfold frameStepCondMean; simp [hobs0]
        simp only [hcond, ↓reduceIte, hobs0, hcm0, sub_self, mul_zero]
    rw [hsplit]
    have hbias : |∑ m : Fin P.nFrame,
        let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
        if frameIsDone P sm = false ∧ sm.1 < j.1 then
          let Q := frameCurrQ sm
          let μ := frameCurrMu sm
          let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)
          (gaussHessMat l 0).trace - ((penHess P.G Q μ).trace + frameStepCondMean P f (traceGateObs P j) sm)
        else 0| ≤ (P.nFrame : ℝ) * (d : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) := by
      calc |∑ m : Fin P.nFrame, _| ≤ ∑ m : Fin P.nFrame, |_| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ _m : Fin P.nFrame, ((d : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4))) := by
            refine Finset.sum_le_sum fun m _ => ?_
            set sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
            by_cases hcond : frameIsDone P sm = false ∧ sm.1 < j.1
            · simp only [hcond, and_self, ↓reduceIte]
              have hm_spec := (hspec.2.2.1 m).2 hcond.1
              have hw1 : traceGateWeight P j sm = 1 := by unfold traceGateWeight; simp [hcond]
              have hcm_eq : frameStepCondMean P f (traceGateObs P j) sm =
                  ∫ c, (f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0))) *
                    ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                      radScale P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0)) * (if true then 1 else 0) *
                      (‖c.1 0‖ ^ 2 - (d : ℝ))) +
                    (1 - f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0)))) *
                    ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                      radScale P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0)) * (if false then 1 else 0) *
                      (‖c.1 0‖ ^ 2 - (d : ℝ)))) ∂stepCoinLaw d := by
                unfold frameStepCondMean; refine integral_congr_ae (Filter.Eventually.of_forall fun c => by
                  dsimp only [traceGateObs]; rw [hw1, one_mul, one_mul])
              rw [hcm_eq, abs_sub_comm]
              exact (frameStepCondMean_bias_bounds P hf hm_spec.1 hm_spec.2.1 hL2).2.2
            · simp only [hcond, ↓reduceIte, abs_zero]; positivity
        _ = _ := by simp [mul_assoc]
    have h1 := neg_le_abs (∑ m : Fin P.nFrame,
      let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      (traceGateObs P j sm (τ m).1 (τ m).2 - frameStepCondMean P f (traceGateObs P j) sm))
    have h2 := le_abs_self (∑ m : Fin P.nFrame,
      let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      if frameIsDone P sm = false ∧ sm.1 < j.1 then
        let Q := frameCurrQ sm
        let μ := frameCurrMu sm
        let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)
        (gaussHessMat l 0).trace - ((penHess P.G Q μ).trace + frameStepCondMean P f (traceGateObs P j) sm)
      else 0)
    have hβ1 := mul_le_mul_of_nonneg_left h1 P.β_pos.le
    have hβ2 := mul_le_mul_of_nonneg_left (le_trans h2 hbias) P.β_pos.le
    linarith
  -- Combine Steps 1–4!
  have hsum_F : ∑ t : Fin P.nFrame, (if t.1 < j.1 then F_step t else 0) =
      P.β * ∑ t : Fin P.nFrame, (if t.1 < j.1 then (trueM P f τ t).trace else 0) -
      (Real.log (trajQ P τ j).det - Real.log (trajQ P τ ⟨0, Nat.succ_pos _⟩).det) -
      (∑ t : Fin P.nFrame, if t.1 < j.1 then P.β ^ 2 * (6000 * (d : ℝ) ^ 2 * P.L ^ 6) else 0) := by
    rw [fin_telescope (fun i => Real.log (trajQ P τ i).det) j, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun t _ => ?_
    dsimp only [F_step]; split_ifs <;> ring
  have hFrob_le : (∑ t : Fin P.nFrame, if t.1 < j.1 then P.β ^ 2 * (6000 * (d : ℝ) ^ 2 * P.L ^ 6) else 0) ≤
      P.β ^ 2 * (P.nFrame : ℝ) * (6000 * (d : ℝ) ^ 2 * P.L ^ 6) := by
    calc _ ≤ ∑ _t : Fin P.nFrame, (P.β ^ 2 * (6000 * (d : ℝ) ^ 2 * P.L ^ 6)) :=
          Finset.sum_le_sum fun t _ => by split_ifs; exact le_rfl; positivity
      _ = _ := by simp [mul_assoc, mul_left_comm]
  have hcomb : ∑ t : Fin P.nFrame, (if t.1 < j.1 then F_step t else 0) ≤
      ∑ t : Fin P.nFrame, (if t.1 < j.1 then diffStep t else 0) :=
    Finset.sum_le_sum fun t _ => by split_ifs with hlt; exact hF_le_diff t hlt; exact le_rfl
  linarith

/-- Predictable linear-depth weight at net point `v₀` and prefix `j` with gate `‖x_t(v₀)‖ ≤ 11 D`. -/
noncomputable def depthLinWeight (P : StageParams d) (j : Fin (P.nFrame + 1))
    (v₀ : EuclideanSpace ℝ (Fin d)) (s : FrameState d P.nFrame) : ℝ :=
  let x := matApply (matSqrtSafe (frameCurrQ s)) (frameCurrMu s - v₀)
  if frameIsDone P s = false ∧ s.1 < j.1 ∧ ‖x‖ ≤ 11 * P.D then ‖x‖ else 0

/-- Predictable quadratic-depth weight at net point `v₀` and prefix `j` with gate `‖x_t(v₀)‖ ≤ 11 D`. -/
noncomputable def depthQuadWeight (P : StageParams d) (j : Fin (P.nFrame + 1))
    (v₀ : EuclideanSpace ℝ (Fin d)) (s : FrameState d P.nFrame) : ℝ :=
  let x := matApply (matSqrtSafe (frameCurrQ s)) (frameCurrMu s - v₀)
  if frameIsDone P s = false ∧ s.1 < j.1 ∧ ‖x‖ ≤ 11 * P.D then ‖x‖ ^ 2 else 0

/-- Predictable unit direction `x(s, v₀) / ‖x(s, v₀)‖` for depth concentration. -/
noncomputable def depthDir (P : StageParams d) (v₀ : EuclideanSpace ℝ (Fin d))
    (s : FrameState d P.nFrame) : EuclideanSpace ℝ (Fin d) :=
  unitDir (matApply (matSqrtSafe (frameCurrQ s)) (frameCurrMu s - v₀))

/-- Predictable linear-depth observable on oracle plays. -/
noncomputable def depthLinObs (P : StageParams d) (j : Fin (P.nFrame + 1))
    (v₀ : EuclideanSpace ℝ (Fin d)) (s : FrameState d P.nFrame) (c : StepCoin d) (bit : Bool) : ℝ :=
  depthLinWeight P j v₀ s * ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
    radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
    (if bit then 1 else 0) * inner ℝ (depthDir P v₀ s) (c.1 0))

/-- Predictable quadratic-depth observable on oracle plays. -/
noncomputable def depthQuadObs (P : StageParams d) (j : Fin (P.nFrame + 1))
    (v₀ : EuclideanSpace ℝ (Fin d)) (s : FrameState d P.nFrame) (c : StepCoin d) (bit : Bool) : ℝ :=
  depthQuadWeight P j v₀ s * ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
    radScale P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0)) *
    (if bit then 1 else 0) * ((inner ℝ (depthDir P v₀ s) (c.1 0)) ^ 2 - 1))

/-- **Depth-Potential Expansion Bound from Linear & Quadratic Play Noise (`eq:depth`)** at a net point `v₀`. -/
lemma phi_diff_le_of_noise :
    ∃ C₀_phi : ℝ, 1000 ≤ C₀_phi ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_phi ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ (τ : Transcript d P.nFrame) (j : Fin (P.nFrame + 1)) (v₀ : EuclideanSpace ℝ (Fin d)),
            (∀ t : Fin P.nFrame, t.1 < j.1 → ‖trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀‖ ≤ 11 * P.D) →
            |trajPhi P τ j v₀ - trajPhi P τ ⟨0, Nat.succ_pos _⟩ v₀ -
              ∑ t : Fin P.nFrame, if t.1 < j.1 then
                (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀) +
                  (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀)
                    (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀)))
              else 0| ≤
              P.α ^ 2 * (P.nFrame : ℝ) * (22 * Real.sqrt d * P.L ^ 2) ^ 2 +
              P.α * |∑ m : Fin P.nFrame,
                let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
                (depthLinObs P j v₀ sm (τ m).1 (τ m).2 - frameStepCondMean P f (depthLinObs P j v₀) sm)| +
              (P.β / 2) * |∑ m : Fin P.nFrame,
                let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
                (depthQuadObs P j v₀ sm (τ m).1 (τ m).2 - frameStepCondMean P f (depthQuadObs P j v₀) sm)| +
              P.α * (P.nFrame : ℝ) * (11 * P.D) * (1024 * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4)) +
              (P.β / 2) * (P.nFrame : ℝ) * (121 * P.D ^ 2) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) := by
  obtain ⟨C₀_step, hC_ge, hdet⟩ := frameStep_deterministic_bounds
  refine ⟨C₀_step, hC_ge, fun {d} P hC₀ {f} hf τ j v₀ hgate => ?_⟩
  have hL2 : 2 ≤ P.L := le_trans (by norm_num : (2 : ℝ) ≤ 1000) (le_trans (le_trans hC_ge hC₀) P.L_ge_C0)
  have hspec := frameRunKernel_trajectory_spec P τ
  have hinv := hspec.1
  -- Step 1: Telescope `trajPhi j v₀ - trajPhi 0 v₀` and decompose each active step using `phi_step_expand`!
  let stepErr : Fin P.nFrame → ℝ := fun t =>
    (trajPhi P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ v₀ - trajPhi P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀) -
    (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀) +
      (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀)
        (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀)))
  have htel : trajPhi P τ j v₀ - trajPhi P τ ⟨0, Nat.succ_pos _⟩ v₀ -
      ∑ t : Fin P.nFrame, (if t.1 < j.1 then
        (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀) +
          (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀)
            (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀))) else 0) =
      ∑ t : Fin P.nFrame, if t.1 < j.1 then stepErr t else 0 := by
    rw [fin_telescope (fun i => trajPhi P τ i v₀) j, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun t _ => ?_
    dsimp only [stepErr]; split_ifs <;> ring
  -- Split `stepErr t` into `remStep t + realDiffStep t`:
  -- On frozen steps: both = 0.
  -- On virtual steps: `realDiffStep t = 0`, `0 ≤ remStep t ≤ α^2 (22 √d L^2)^2`.
  -- On real steps (play `m`): `0 ≤ remStep t ≤ α^2 (22 √d L^2)^2`, and `realDiffStep t = -α ⟪ĝ - trueG, x⟫ + (β/2) ⟪x, (M̂ - trueM) x⟫`.
  let realDiffPlay : Fin P.nFrame → ℝ := fun m =>
    let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
    let Q := frameCurrQ sm
    let μ := frameCurrMu sm
    let S := matSqrtSafe Q
    let x := matApply S (μ - v₀)
    let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μ + matApply S⁻¹ w)
    (-P.α) * inner ℝ (frameRealGHat P Q μ ((τ m).1.1 0) (τ m).2 - gaussGrad l 0) x +
      (P.β / 2) * inner ℝ x (matApply (frameRealMHat P Q μ ((τ m).1.1 0) (τ m).2 - gaussHessMat l 0) x)
  let realDiffStep : Fin P.nFrame → ℝ := fun t =>
    if hcond : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true ∧ trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false then
      let hlt := (trajActive_iff_lt_stopIdx P τ t).mp hcond.1
      realDiffPlay (Classical.choose (hspec.2.2.2 t hlt hcond.2))
    else 0
  have hrem_bd : ∀ t : Fin P.nFrame, |stepErr t - realDiffStep t| ≤ P.α ^ 2 * (22 * Real.sqrt d * P.L ^ 2) ^ 2 := fun t => by
    by_cases hfa : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false
    · have hge : ((frameRunKernel P).sm.runState ((frameRunKernel P).init ()) τ).1 ≤ t.1 := by
        by_contra hlt; push Not at hlt
        have := (trajActive_iff_lt_stopIdx P τ t).mpr hlt; rw [hfa] at this; exact Bool.false_ne_true this
      have h1 := hinv.2.2.2.1 ⟨t.1, Nat.lt_succ_of_lt t.2⟩ hge
      have h2 := hinv.2.2.2.1 ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ (Nat.le_succ_of_le hge)
      have hq_eq : trajQ P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ = trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ := h2.1.trans h1.1.symm
      have hμ_eq : trajMu P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ = trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ := h2.2.1.trans h1.2.1.symm
      have hphi_eq : trajPhi P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ v₀ = trajPhi P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀ := by
        unfold trajPhi trajX trajS; rw [hq_eq, hμ_eq]
      have hg0 : trueG P f τ t = 0 := by unfold trueG; dsimp only; simp only [hfa, ↓reduceIte]
      have hM0 : trueM P f τ t = 0 := by unfold trueM; dsimp only; simp only [hfa, ↓reduceIte]
      have hr0 : realDiffStep t = 0 := by dsimp only [realDiffStep]; simp [hfa]
      dsimp only [stepErr]; rw [hphi_eq, hg0, hM0, hr0, matApply_zero_mat, inner_zero_left, inner_zero_right]
      simp; positivity
    · have hact_eq : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true := by
        cases h : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ <;> [exact absurd h hfa; rfl]
      have hlt := (trajActive_iff_lt_stopIdx P τ t).mp hact_eq
      have hpre := hinv.2.2.2.2.1 t hlt
      have hact_prop : frameActiveProp P (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) := hpre.2.1
      have ⟨hQpd, _, _, _, _, _⟩ := frameActive_matrix_bounds P hact_prop
      cases hvt : trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩
      · -- Real step!
        have hcond : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true ∧ trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false := ⟨hact_eq, hvt⟩
        set m := Classical.choose (hspec.2.2.2 t hlt hvt)
        have hm_prop := (Classical.choose_spec (hspec.2.2.2 t hlt hvt)).1
        have hm_spec := (hspec.2.2.1 m).2 hm_prop.1
        set sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
        have hsm_lt := ((frameIsDone_eq_false_iff P sm).mp hm_prop.1).2
        have hfi0 : (⟨t.1, Nat.lt_succ_of_lt t.2⟩ : Fin (P.nFrame + 1)) = ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ :=
          Fin.ext hm_prop.2.symm
        have hfi1 : (⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ : Fin (P.nFrame + 1)) = ⟨sm.1 + 1, Nat.succ_lt_succ hsm_lt⟩ :=
          Fin.ext (congrArg (· + 1) hm_prop.2.symm)
        have hQ_eq : trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = frameCurrQ sm := by rw [hfi0]; exact hm_spec.2.2.1
        have hμ_eq : trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = frameCurrMu sm := by rw [hfi0]; exact hm_spec.2.2.2.1
        have hQ1_eq : trajQ P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ =
            (frameUpdateQM P (frameCurrQ sm) (frameCurrMu sm)
              (frameRealGHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)
              (frameRealMHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)).1 := by
          rw [hfi1]; exact hm_spec.2.2.2.2.2.1
        have hμ1_eq : trajMu P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ =
            (frameUpdateQM P (frameCurrQ sm) (frameCurrMu sm)
              (frameRealGHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)
              (frameRealMHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)).2 := by
          rw [hfi1]; exact hm_spec.2.2.2.2.2.2
        have hd_m := (hdet P hC₀ hm_spec.1).2 hm_spec.2.1 ((τ m).1.1 0) (τ m).2
        have hMH : (frameRealMHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2).IsHermitian := by
          unfold frameRealMHat
          refine Matrix.IsHermitian.add (penHess_isHermitian _ _ _) (isHermitian_smul_real _ ?_)
          refine Matrix.IsHermitian.sub ?_ Matrix.isHermitian_one
          ext a b; simp [rankOneMat, Matrix.conjTranspose_apply, mul_comm]
        have hQpd_sm : (frameCurrQ sm).PosDef := by rw [← hQ_eq]; exact hQpd
        have hexp := phi_step_expand P (Q := frameCurrQ sm) (μ := frameCurrMu sm)
          (gHat := frameRealGHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)
          (MHat := frameRealMHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)
          (v := v₀) hQpd_sm hMH hd_m.2.2.2.2.1
        dsimp only at hexp
        have htrueG : trueG P f τ t =
            gaussGrad (fun w => radExt f P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ w)) 0 := by
          unfold trueG; dsimp only; simp only [hfa, hvt, Bool.true_eq_false, Bool.false_eq_true, ↓reduceIte, hQ_eq, hμ_eq]
        have htrueM : trueM P f τ t =
            gaussHessMat (fun w => radExt f P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ w)) 0 := by
          unfold trueM; dsimp only; simp only [hfa, hvt, Bool.true_eq_false, Bool.false_eq_true, ↓reduceIte, hQ_eq, hμ_eq]
        have hdiff_eq : stepErr t - realDiffStep t =
            (1 / 2 : ℝ) * ‖matApply (matSqrtSafe (frameUpdateQM P (frameCurrQ sm) (frameCurrMu sm)
              (frameRealGHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)
              (frameRealMHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)).1)
              ((frameUpdateQM P (frameCurrQ sm) (frameCurrMu sm)
                (frameRealGHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)
                (frameRealMHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)).2 - v₀)‖ ^ 2 -
            (1 / 2 : ℝ) * ‖matApply (matSqrtSafe (frameCurrQ sm)) (frameCurrMu sm - v₀)‖ ^ 2 -
            (-P.α * inner ℝ (frameRealGHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)
                (matApply (matSqrtSafe (frameCurrQ sm)) (frameCurrMu sm - v₀)) +
              P.β / 2 * inner ℝ (matApply (matSqrtSafe (frameCurrQ sm)) (frameCurrMu sm - v₀))
                (matApply (frameRealMHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)
                  (matApply (matSqrtSafe (frameCurrQ sm)) (frameCurrMu sm - v₀)))) := by
          dsimp only [stepErr, realDiffStep]
          simp only [hcond, and_self, ↓reduceDIte]
          dsimp only [realDiffPlay, trajPhi, trajX, trajS]
          rw [hQ1_eq, hμ1_eq, hQ_eq, hμ_eq, htrueG, htrueM, inner_sub_left, matApply_mat_sub, inner_sub_right]
          ring
        rw [hdiff_eq, abs_of_nonneg hexp.1]
        exact le_trans hexp.2 (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) hd_m.1 2) (sq_nonneg P.α))
      · -- Virtual step!
        have hr0 : realDiffStep t = 0 := by dsimp only [realDiffStep]; simp [hvt]
        obtain ⟨hgt, hQ1_eq, hμ1_eq⟩ := hpre.2.2.1 hvt
        have hQ1_eq' : trajQ P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ =
            (frameUpdateQM P (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)
              ((penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹ •
                penGrad P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))
              ((penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹ •
                penHess P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))).1 := hQ1_eq
        have hμ1_eq' : trajMu P τ ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ =
            (frameUpdateQM P (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)
              ((penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹ •
                penGrad P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))
              ((penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹ •
                penHess P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))).2 := hμ1_eq
        have hd_v := (hdet P hC₀ hact_prop).1 hgt
        have hMH := isHermitian_smul_real (penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹
          (penHess_isHermitian P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))
        have hexp := phi_step_expand P (Q := trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)
          (μ := trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)
          (gHat := (penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹ •
            penGrad P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))
          (MHat := (penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹ •
            penHess P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))
          (v := v₀) hQpd hMH hd_v.2.2.2.2.1
        dsimp only at hexp
        have htrueG : trueG P f τ t = (penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹ •
            penGrad P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) := by
          unfold trueG; dsimp only; simp only [hfa, hvt, Bool.true_eq_false, ↓reduceIte]
        have htrueM : trueM P f τ t = (penMean P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))⁻¹ •
            penHess P.G (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) (trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) := by
          unfold trueM; dsimp only; simp only [hfa, hvt, Bool.true_eq_false, ↓reduceIte]
        rw [hr0, sub_zero]
        dsimp only [stepErr, trajPhi, trajX, trajS]
        rw [hQ1_eq', hμ1_eq', htrueG, htrueM, abs_of_nonneg hexp.1]
        exact le_trans hexp.2 (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) hd_v.1 2) (sq_nonneg P.α))
  -- Step 2: Convert `∑_{t < j} realDiffStep t` to `∑_{m active < j} realDiffPlay m` via `frameSum_eq_playSum`!
  have hbij := frameSum_eq_playSum P τ j realDiffStep realDiffPlay
    (fun t _ hor => by
      dsimp only [realDiffStep]
      rcases hor with hfa | hvt
      · simp [hfa]
      · simp [hvt])
    (fun m hnd _ => by
      set sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      have hm_spec := (hspec.2.2.1 m).2 hnd
      have hsm_lt := ((frameIsDone_eq_false_iff P sm).mp hnd).2
      have hact_eq : trajActive P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = true := congrArg Prod.fst hm_spec.2.2.2.2.1
      have hvirt_eq : trajVirt P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = false := congrArg Prod.snd hm_spec.2.2.2.2.1
      have hcond : trajActive P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = true ∧ trajVirt P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = false :=
        ⟨hact_eq, hvirt_eq⟩
      change (if hcond' : trajActive P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = true ∧ trajVirt P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = false then
        realDiffPlay (Classical.choose (hspec.2.2.2 ⟨sm.1, hsm_lt⟩ ((trajActive_iff_lt_stopIdx P τ ⟨sm.1, hsm_lt⟩).mp hcond'.1) hcond'.2)) else 0) =
        realDiffPlay m
      rw [dite_eq_left hcond]
      have hlt := (trajActive_iff_lt_stopIdx P τ ⟨sm.1, hsm_lt⟩).mp hact_eq
      have huniq := ((Classical.choose_spec (hspec.2.2.2 ⟨sm.1, hsm_lt⟩ hlt hvirt_eq)).2 m ⟨hnd, rfl⟩).symm
      rw [huniq])
  -- Step 3: Split `∑_{m active < j} realDiffPlay m` into `-α (linNoise + linBias) + (β/2) (quadNoise + quadBias)`!
  have hsplit_play : (∑ m : Fin P.nFrame,
      if frameIsDone P ((frameRunKernel P).stateAt () m.1 m.2.le τ) = false ∧
        ((frameRunKernel P).stateAt () m.1 m.2.le τ).1 < j.1 then realDiffPlay m else 0) =
      -P.α * (∑ m : Fin P.nFrame,
        let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
        (depthLinObs P j v₀ sm (τ m).1 (τ m).2 - frameStepCondMean P f (depthLinObs P j v₀) sm)) +
      (P.β / 2) * (∑ m : Fin P.nFrame,
        let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
        (depthQuadObs P j v₀ sm (τ m).1 (τ m).2 - frameStepCondMean P f (depthQuadObs P j v₀) sm)) +
      (-P.α * (∑ m : Fin P.nFrame,
        let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
        if frameIsDone P sm = false ∧ sm.1 < j.1 then
          let Q := frameCurrQ sm
          let μ := frameCurrMu sm
          let S := matSqrtSafe Q
          let x := matApply S (μ - v₀)
          let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μ + matApply S⁻¹ w)
          inner ℝ (penGrad P.G Q μ) x + frameStepCondMean P f (depthLinObs P j v₀) sm - inner ℝ (gaussGrad l 0) x
        else 0) +
      (P.β / 2) * (∑ m : Fin P.nFrame,
        let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
        if frameIsDone P sm = false ∧ sm.1 < j.1 then
          let Q := frameCurrQ sm
          let μ := frameCurrMu sm
          let S := matSqrtSafe Q
          let x := matApply S (μ - v₀)
          let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μ + matApply S⁻¹ w)
          inner ℝ x (matApply (penHess P.G Q μ) x) + frameStepCondMean P f (depthQuadObs P j v₀) sm -
            inner ℝ x (matApply (gaussHessMat l 0) x)
        else 0)) := by
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun m _ => ?_
    set sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
    by_cases hcond : frameIsDone P sm = false ∧ sm.1 < j.1
    · have hm_spec := (hspec.2.2.1 m).2 hcond.1
      have hsm_lt := ((frameIsDone_eq_false_iff P sm).mp hcond.1).2
      have hQ_eq : trajQ P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = frameCurrQ sm := hm_spec.2.2.1
      have hμ_eq : trajMu P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = frameCurrMu sm := hm_spec.2.2.2.1
      set x := matApply (matSqrtSafe (frameCurrQ sm)) (frameCurrMu sm - v₀)
      have hx_le : ‖x‖ ≤ 11 * P.D := by
        have hx_eq : trajX P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ v₀ = x := by
          unfold trajX trajS; rw [hQ_eq, hμ_eq]
        rw [← hx_eq]; exact hgate ⟨sm.1, hsm_lt⟩ hcond.2
      have hwl : depthLinWeight P j v₀ sm = ‖x‖ := by
        unfold depthLinWeight; dsimp only
        exact ite_eq_left_iff.mpr fun hn => absurd ⟨hcond.1, hcond.2, hx_le⟩ hn
      have hwq : depthQuadWeight P j v₀ sm = ‖x‖ ^ 2 := by
        unfold depthQuadWeight; dsimp only
        exact ite_eq_left_iff.mpr fun hn => absurd ⟨hcond.1, hcond.2, hx_le⟩ hn
      have hlin_id : ‖x‖ * inner ℝ (unitDir x) ((τ m).1.1 0) = inner ℝ ((τ m).1.1 0) x := by
        unfold unitDir
        by_cases h0 : ‖x‖ = 0
        · have hx0 : x = 0 := norm_eq_zero.mp h0; rw [hx0]; simp
        · simp only [h0, ↓reduceIte, real_inner_smul_left, real_inner_comm x ((τ m).1.1 0)]
          field_simp [h0]
      have hobs_l : depthLinObs P j v₀ sm (τ m).1 (τ m).2 =
          ((if ‖(τ m).1.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
            radScale P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ ((τ m).1.1 0)) *
            (if (τ m).2 then 1 else 0)) * inner ℝ ((τ m).1.1 0) x := by
        unfold depthLinObs depthDir; rw [hwl]
        calc ‖x‖ * ((if ‖(τ m).1.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
              radScale P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ ((τ m).1.1 0)) *
              (if (τ m).2 then 1 else 0) * inner ℝ (unitDir x) ((τ m).1.1 0))
            = ((if ‖(τ m).1.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
              radScale P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ ((τ m).1.1 0)) *
              (if (τ m).2 then 1 else 0)) * (‖x‖ * inner ℝ (unitDir x) ((τ m).1.1 0)) := by ring
          _ = _ := by rw [hlin_id]
      have hobs_q : depthQuadObs P j v₀ sm (τ m).1 (τ m).2 =
          ((if ‖(τ m).1.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
            radScale P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ ((τ m).1.1 0)) *
            (if (τ m).2 then 1 else 0)) * inner ℝ x (matApply (rankOneMat ((τ m).1.1 0) ((τ m).1.1 0) - 1) x) := by
        unfold depthQuadObs depthDir; rw [hwq, quad_rankOne_sub_one_eq_unitDir]; ring
      simp only [hcond, and_self, ↓reduceIte]
      dsimp only [realDiffPlay, frameRealGHat, frameRealMHat]
      rw [inner_sub_left, inner_add_left, inner_smul_left, matApply_mat_sub, matApply_mat_add, matApply_mat_smul,
        inner_sub_right, inner_add_right, inner_smul_right, hobs_l, hobs_q]
      simp only [conj_trivial]; ring
    · have hwl0 : depthLinWeight P j v₀ sm = 0 := by
        unfold depthLinWeight; dsimp only
        have hnot : ¬(frameIsDone P sm = false ∧ sm.1 < j.1 ∧ ‖matApply (matSqrtSafe (frameCurrQ sm)) (frameCurrMu sm - v₀)‖ ≤ 11 * P.D) :=
          fun h => hcond ⟨h.1, h.2.1⟩
        simp only [hnot, ↓reduceIte]
      have hwq0 : depthQuadWeight P j v₀ sm = 0 := by
        unfold depthQuadWeight; dsimp only
        have hnot : ¬(frameIsDone P sm = false ∧ sm.1 < j.1 ∧ ‖matApply (matSqrtSafe (frameCurrQ sm)) (frameCurrMu sm - v₀)‖ ≤ 11 * P.D) :=
          fun h => hcond ⟨h.1, h.2.1⟩
        simp only [hnot, ↓reduceIte]
      have hl0 : ∀ c bit, depthLinObs P j v₀ sm c bit = 0 := fun c bit => by unfold depthLinObs; rw [hwl0, zero_mul]
      have hq0 : ∀ c bit, depthQuadObs P j v₀ sm c bit = 0 := fun c bit => by unfold depthQuadObs; rw [hwq0, zero_mul]
      have hcml0 : frameStepCondMean P f (depthLinObs P j v₀) sm = 0 := by unfold frameStepCondMean; simp [hl0]
      have hcmq0 : frameStepCondMean P f (depthQuadObs P j v₀) sm = 0 := by unfold frameStepCondMean; simp [hq0]
      simp only [hcond, ↓reduceIte, hl0, hq0, hcml0, hcmq0, sub_self, mul_zero, add_zero]
  -- Step 4: Bound the linear and quadratic bias sums via `frameStepCondMean_bias_bounds`!
  have hbias_lin : |∑ m : Fin P.nFrame,
      let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      if frameIsDone P sm = false ∧ sm.1 < j.1 then
        let Q := frameCurrQ sm
        let μ := frameCurrMu sm
        let S := matSqrtSafe Q
        let x := matApply S (μ - v₀)
        let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μ + matApply S⁻¹ w)
        inner ℝ (penGrad P.G Q μ) x + frameStepCondMean P f (depthLinObs P j v₀) sm - inner ℝ (gaussGrad l 0) x
      else 0| ≤ (P.nFrame : ℝ) * (11 * P.D) * (1024 * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4)) := by
    calc |∑ m : Fin P.nFrame, _| ≤ ∑ m : Fin P.nFrame, |_| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _m : Fin P.nFrame, ((11 * P.D) * (1024 * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4))) := by
          refine Finset.sum_le_sum fun m _ => ?_
          set sm : FrameState d P.nFrame := (frameRunKernel P).stateAt () m.1 m.2.le τ
          by_cases hcond : frameIsDone P sm = false ∧ sm.1 < j.1
          · simp only [hcond, and_self, ↓reduceIte]
            have hm_spec := (hspec.2.2.1 m).2 hcond.1
            have hsm_lt := ((frameIsDone_eq_false_iff P sm).mp hcond.1).2
            have hQ_eq : trajQ P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = frameCurrQ sm := hm_spec.2.2.1
            have hμ_eq : trajMu P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = frameCurrMu sm := hm_spec.2.2.2.1
            set x := matApply (matSqrtSafe (frameCurrQ sm)) (frameCurrMu sm - v₀)
            have hx_le : ‖x‖ ≤ 11 * P.D := by
              have : trajX P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ v₀ = x := by unfold trajX trajS; rw [hQ_eq, hμ_eq]
              rw [← this]; exact hgate ⟨sm.1, hsm_lt⟩ hcond.2
            have hwl : depthLinWeight P j v₀ sm = ‖x‖ := by
              unfold depthLinWeight; dsimp only
              exact ite_eq_left_iff.mpr fun hn => absurd ⟨hcond.1, hcond.2, hx_le⟩ hn
            by_cases hx0 : x = 0
            · have hcm0 : frameStepCondMean P f (depthLinObs P j v₀) sm = 0 := by
                unfold frameStepCondMean; simp [depthLinObs, hwl, hx0]
              change |inner ℝ (penGrad P.G (frameCurrQ sm) (frameCurrMu sm)) x + frameStepCondMean P f (depthLinObs P j v₀) sm -
                  inner ℝ (gaussGrad (fun w => radExt f P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ w)) 0) x| ≤ _
              rw [hx0, hcm0]; simp; have := P.D_pos; positivity
            · set u := depthDir P v₀ sm
              have hu1 : ‖u‖ ≤ 1 := norm_unitDir_le_one x
              have hx_eq : x = ‖x‖ • u := by
                change x = ‖x‖ • unitDir x
                unfold unitDir
                have hne : ‖x‖ ≠ 0 := norm_ne_zero_iff.mpr hx0
                simp only [hne, ↓reduceIte, smul_smul, mul_inv_cancel₀ hne, one_smul]
              have hcm_factor : frameStepCondMean P f (depthLinObs P j v₀) sm =
                  ‖x‖ * ∫ c, (f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0))) *
                    ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                      radScale P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0)) * (if true then 1 else 0) *
                      inner ℝ u (c.1 0)) +
                    (1 - f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0)))) *
                    ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                      radScale P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0)) * (if false then 1 else 0) *
                      inner ℝ u (c.1 0))) ∂stepCoinLaw d := by
                unfold frameStepCondMean; rw [← integral_const_mul]
                refine integral_congr_ae (Filter.Eventually.of_forall fun c => by dsimp only [depthLinObs]; rw [hwl]; ring)
              have hsc : ∀ g : EuclideanSpace ℝ (Fin d), inner ℝ g x = ‖x‖ * inner ℝ g u := fun g => by
                conv_lhs => rw [hx_eq]
                rw [inner_smul_right]
              rw [hsc, hsc, hcm_factor, ← mul_add, ← mul_sub, abs_mul, abs_of_nonneg (norm_nonneg x)]
              exact mul_le_mul hx_le ((frameStepCondMean_bias_bounds P hf hm_spec.1 hm_spec.2.1 hL2).1 u hu1)
                (abs_nonneg _) (by have := P.D_pos; positivity)
          · simp only [hcond, ↓reduceIte, abs_zero]; have := P.D_pos; positivity
      _ = _ := by simp [mul_assoc]
  have hbias_quad : |∑ m : Fin P.nFrame,
      let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      if frameIsDone P sm = false ∧ sm.1 < j.1 then
        let Q := frameCurrQ sm
        let μ := frameCurrMu sm
        let S := matSqrtSafe Q
        let x := matApply S (μ - v₀)
        let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μ + matApply S⁻¹ w)
        inner ℝ x (matApply (penHess P.G Q μ) x) + frameStepCondMean P f (depthQuadObs P j v₀) sm -
          inner ℝ x (matApply (gaussHessMat l 0) x)
      else 0| ≤ (P.nFrame : ℝ) * (121 * P.D ^ 2) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) := by
    calc |∑ m : Fin P.nFrame, _| ≤ ∑ m : Fin P.nFrame, |_| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _m : Fin P.nFrame, ((121 * P.D ^ 2) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4))) := by
          refine Finset.sum_le_sum fun m _ => ?_
          set sm : FrameState d P.nFrame := (frameRunKernel P).stateAt () m.1 m.2.le τ
          by_cases hcond : frameIsDone P sm = false ∧ sm.1 < j.1
          · simp only [hcond, and_self, ↓reduceIte]
            have hm_spec := (hspec.2.2.1 m).2 hcond.1
            have hsm_lt := ((frameIsDone_eq_false_iff P sm).mp hcond.1).2
            have hQ_eq : trajQ P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = frameCurrQ sm := hm_spec.2.2.1
            have hμ_eq : trajMu P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = frameCurrMu sm := hm_spec.2.2.2.1
            set x := matApply (matSqrtSafe (frameCurrQ sm)) (frameCurrMu sm - v₀)
            have hx_le : ‖x‖ ≤ 11 * P.D := by
              have : trajX P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ v₀ = x := by unfold trajX trajS; rw [hQ_eq, hμ_eq]
              rw [← this]; exact hgate ⟨sm.1, hsm_lt⟩ hcond.2
            have hxsq_le : ‖x‖ ^ 2 ≤ 121 * P.D ^ 2 := by
              calc ‖x‖ ^ 2 ≤ (11 * P.D) ^ 2 := pow_le_pow_left₀ (norm_nonneg x) hx_le 2
                _ = 121 * P.D ^ 2 := by ring
            have hwq : depthQuadWeight P j v₀ sm = ‖x‖ ^ 2 := by
              unfold depthQuadWeight; dsimp only
              exact ite_eq_left_iff.mpr fun hn => absurd ⟨hcond.1, hcond.2, hx_le⟩ hn
            by_cases hx0 : x = 0
            · have hcm0 : frameStepCondMean P f (depthQuadObs P j v₀) sm = 0 := by
                unfold frameStepCondMean; simp [depthQuadObs, hwq, hx0]
              change |inner ℝ x (matApply (penHess P.G (frameCurrQ sm) (frameCurrMu sm)) x) + frameStepCondMean P f (depthQuadObs P j v₀) sm -
                  inner ℝ x (matApply (gaussHessMat (fun w => radExt f P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ w)) 0) x)| ≤ _
              rw [hx0, hcm0]; simp; positivity
            · set u := depthDir P v₀ sm
              have hu1 : ‖u‖ = 1 := norm_unitDir_eq_one hx0
              have hx_eq : x = ‖x‖ • u := by
                change x = ‖x‖ • unitDir x
                unfold unitDir
                have hne : ‖x‖ ≠ 0 := norm_ne_zero_iff.mpr hx0
                simp only [hne, ↓reduceIte, smul_smul, mul_inv_cancel₀ hne, one_smul]
              have hcm_factor : frameStepCondMean P f (depthQuadObs P j v₀) sm =
                  ‖x‖ ^ 2 * ∫ c, (f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0))) *
                    ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                      radScale P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0)) * (if true then 1 else 0) *
                      ((inner ℝ u (c.1 0)) ^ 2 - 1)) +
                    (1 - f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0)))) *
                    ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                      radScale P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0)) * (if false then 1 else 0) *
                      ((inner ℝ u (c.1 0)) ^ 2 - 1))) ∂stepCoinLaw d := by
                unfold frameStepCondMean; rw [← integral_const_mul]
                refine integral_congr_ae (Filter.Eventually.of_forall fun c => by dsimp only [depthQuadObs]; rw [hwq]; ring)
              have hsc : ∀ M : Matrix (Fin d) (Fin d) ℝ, inner ℝ x (matApply M x) = ‖x‖ ^ 2 * inner ℝ u (matApply M u) := fun M => by
                conv_lhs => rw [hx_eq]
                rw [matApply_smul, inner_smul_left, inner_smul_right]; simp only [conj_trivial]; ring
              rw [hsc, hsc, hcm_factor, ← mul_add, ← mul_sub, abs_mul, abs_of_nonneg (sq_nonneg _)]
              exact mul_le_mul hxsq_le ((frameStepCondMean_bias_bounds P hf hm_spec.1 hm_spec.2.1 hL2).2.1 u hu1)
                (abs_nonneg _) (by positivity)
          · simp only [hcond, ↓reduceIte, abs_zero]; positivity
      _ = _ := by simp [mul_assoc]
  -- Combine Steps 1–4 by triangle inequality!
  have hsum_split : (∑ t : Fin P.nFrame, if t.1 < j.1 then stepErr t else 0) =
      (∑ t : Fin P.nFrame, if t.1 < j.1 then (stepErr t - realDiffStep t) else 0) +
      (∑ t : Fin P.nFrame, if t.1 < j.1 then realDiffStep t else 0) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun t _ => by split_ifs <;> ring
  have hrem_sum : |∑ t : Fin P.nFrame, if t.1 < j.1 then (stepErr t - realDiffStep t) else 0| ≤
      P.α ^ 2 * (P.nFrame : ℝ) * (22 * Real.sqrt d * P.L ^ 2) ^ 2 := by
    calc |∑ t : Fin P.nFrame, _| ≤ ∑ t : Fin P.nFrame, |_| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _t : Fin P.nFrame, (P.α ^ 2 * (22 * Real.sqrt d * P.L ^ 2) ^ 2) :=
          Finset.sum_le_sum fun t _ => by split_ifs; exact hrem_bd t; rw [abs_zero]; positivity
      _ = _ := by simp [mul_assoc, mul_left_comm]
  rw [htel, hsum_split, hbij, hsplit_play]
  set S_rem := ∑ t : Fin P.nFrame, if t.1 < j.1 then (stepErr t - realDiffStep t) else 0
  set SL_n := ∑ m : Fin P.nFrame,
      let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      (depthLinObs P j v₀ sm (τ m).1 (τ m).2 - frameStepCondMean P f (depthLinObs P j v₀) sm)
  set SQ_n := ∑ m : Fin P.nFrame,
      let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      (depthQuadObs P j v₀ sm (τ m).1 (τ m).2 - frameStepCondMean P f (depthQuadObs P j v₀) sm)
  set SL_b := ∑ m : Fin P.nFrame,
      let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      if frameIsDone P sm = false ∧ sm.1 < j.1 then
        let Q := frameCurrQ sm
        let μ := frameCurrMu sm
        let S := matSqrtSafe Q
        let x := matApply S (μ - v₀)
        let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μ + matApply S⁻¹ w)
        inner ℝ (penGrad P.G Q μ) x + frameStepCondMean P f (depthLinObs P j v₀) sm - inner ℝ (gaussGrad l 0) x
      else 0
  set SQ_b := ∑ m : Fin P.nFrame,
      let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      if frameIsDone P sm = false ∧ sm.1 < j.1 then
        let Q := frameCurrQ sm
        let μ := frameCurrMu sm
        let S := matSqrtSafe Q
        let x := matApply S (μ - v₀)
        let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μ + matApply S⁻¹ w)
        inner ℝ x (matApply (penHess P.G Q μ) x) + frameStepCondMean P f (depthQuadObs P j v₀) sm -
          inner ℝ x (matApply (gaussHessMat l 0) x)
      else 0
  have htri := abs_add_le S_rem ((-P.α * SL_n + (P.β / 2) * SQ_n) + (-P.α * SL_b + (P.β / 2) * SQ_b))
  have htri1 := abs_add_le (-P.α * SL_n + (P.β / 2) * SQ_n) (-P.α * SL_b + (P.β / 2) * SQ_b)
  have htri2 := abs_add_le (-P.α * SL_n) ((P.β / 2) * SQ_n)
  have htri3 := abs_add_le (-P.α * SL_b) ((P.β / 2) * SQ_b)
  rw [abs_mul, abs_neg, abs_of_pos P.α_pos, abs_mul, abs_of_pos (half_pos P.β_pos)] at htri2 htri3
  have hbl := mul_le_mul_of_nonneg_left hbias_lin P.α_pos.le
  have hbq := mul_le_mul_of_nonneg_left hbias_quad (half_pos P.β_pos).le
  linarith

end Telescoping

/-! ### Part 3: Deterministic Deduction of `FrameGoodEvent` from Finite Net Events -/
section DeterministicNetDeduction

variable {d : ℕ}

/-- Uniform Euclidean net mesh `ε = (G / d)^40 * L^(-250)`. -/
noncomputable def frameNetEps (P : StageParams d) : ℝ :=
  (P.G / (d : ℝ)) ^ 40 * P.L ^ (-250 : ℤ)

lemma frameNetEps_pos (P : StageParams d) : 0 < frameNetEps P := by
  unfold frameNetEps
  have := P.hG0; have := P.d_pos; have := P.L_pos; positivity

/-- Number of dyadic gates `a_r = 2^r * d` covering `[d, 4 H_0]`. -/
noncomputable def frameNumGates (P : StageParams d) : ℕ :=
  Nat.ceil (400 * P.L) + 1

/-- Scale `a_r = 2^r * d` of dyadic gate `r`. -/
noncomputable def frameGateVal (_P : StageParams d) (r : ℕ) : ℝ :=
  (2 : ℝ) ^ r * (d : ℝ)

lemma frameGateVal_pos (P : StageParams d) (r : ℕ) : 0 < frameGateVal P r := by
  unfold frameGateVal; have := P.d_pos; positivity

private structure FrameScaleBase {d : ℕ} (P : StageParams d) : Prop where
  hL_ge : 500000 ≤ P.L
  hdG1 : (1 : ℝ) ≤ (d : ℝ) / P.G
  hdG0 : (0 : ℝ) < (d : ℝ) / P.G
  hL_pow_ge : ∀ (k m : ℕ), k ≤ m → (10 : ℝ) ^ k ≤ P.L ^ m
  hlogL : 250 * Real.log P.L ≤ P.L
  hlog_dG_small : 40 * Real.log ((d : ℝ) / P.G) ≤ P.L
  hn_le_dG : (P.nFrame : ℝ) ≤ 20000 * P.L ^ 34 * ((d : ℝ) / P.G) ^ 3
  hβn_le : P.β * (P.nFrame : ℝ) ≤ 100 * P.L ^ 3 * ((d : ℝ) / P.G)
  hαn_le : P.α * (P.nFrame : ℝ) ≤ 200 * P.L ^ 11 * ((d : ℝ) / P.G) ^ 2
  hsqrt_nu : Real.sqrt ((P.nFrame : ℝ) * (400 * (d : ℝ) * P.L)) =
    20 * Real.sqrt P.L * Real.sqrt ((P.nFrame : ℝ) * (d : ℝ))
  hsqrtL_le : Real.sqrt P.L ≤ P.L
  hd_le_dG : (d : ℝ) ≤ (d : ℝ) / P.G
  hd1_le : (d : ℝ) + 1 ≤ 2 * ((d : ℝ) / P.G)
  hkill_exp : ∀ (a b : ℕ), a ≤ 60 → b ≤ 20 →
    P.L ^ a * ((d : ℝ) / P.G) ^ b * Real.exp (-P.L ^ 2 / 4) ≤ 1 / 10 ^ 15
  hkill_eps : ∀ (a b : ℕ), a ≤ 200 → b ≤ 40 →
    P.L ^ a * ((d : ℝ) / P.G) ^ b * frameNetEps P ≤ 1 / 10 ^ 20
  hsqrtH0 : Real.sqrt (2 * P.H0) ≤ 2 * P.L ^ 50 * ((d : ℝ) / P.G) ^ 5
  hinvG_le : 1 / P.G ≤ (d : ℝ) / P.G
  hunion_master : P.L ^ 40 * ((d : ℝ) / P.G) ^ 10 * Real.exp (-P.L) ≤ 1 / 10 ^ 6

private lemma frameConc_scale_base :
    ∃ C₀_sc : ℝ, 500000 ≤ C₀_sc ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_sc ≤ P.C₀ → FrameScaleBase P := by
  obtain ⟨C_bias1, hC_b1, hbias1⟩ := poly_mul_exp_neg_L_sq_le (c := 1 / 4) (ε := 1 / 10 ^ 15) (by norm_num) (by norm_num) 60 20
  obtain ⟨C_union, hC_u, hunion⟩ := poly_mul_exp_neg_L_le (c := 1) (ε := 1 / 10 ^ 6) (by norm_num) (by norm_num) 40 10
  let C₀_sc : ℝ := max 500000 (max C_bias1 C_union)
  refine ⟨C₀_sc, le_max_left _ _, fun {d} P hC₀ => ?_⟩
  have hC_500k : 500000 ≤ P.C₀ := le_trans (le_max_left _ _) hC₀
  have hC_b1' : C_bias1 ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hC₀
  have hC_u' : C_union ≤ P.C₀ := le_trans (le_trans (le_max_right _ _) (le_max_right _ _)) hC₀
  have hd1 := P.d_ge_one
  have hd0 := P.d_pos
  have hL_ge : 500000 ≤ P.L := le_trans hC_500k P.L_ge_C0
  have hL1 := P.L_ge_one
  have hL0 := P.L_pos
  have hG0 := P.hG0
  have hG1 := P.hG1
  have hh0 := P.h_pos
  have hdG1 : (1 : ℝ) ≤ (d : ℝ) / P.G := by rw [one_le_div hG0]; linarith only [hd1, hG1]
  have hdG0 : (0 : ℝ) < (d : ℝ) / P.G := div_pos hd0 hG0
  have hL_pow_ge : ∀ (k m : ℕ), k ≤ m → (10 : ℝ) ^ k ≤ P.L ^ m := fun k m hkm =>
    le_trans (pow_le_pow_left₀ (by norm_num) (by linarith only [hL_ge] : (10 : ℝ) ≤ P.L) k) (pow_le_pow_right₀ hL1 hkm)
  have hlogL : 250 * Real.log P.L ≤ P.L := by
    have hsq : Real.log P.L = 2 * Real.log (Real.sqrt P.L) := by
      rw [show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num, ← Real.log_pow, Real.sq_sqrt hL0.le]
    have hle : Real.log (Real.sqrt P.L) ≤ Real.sqrt P.L - 1 :=
      Real.log_le_sub_one_of_pos (Real.sqrt_pos.mpr hL0)
    have h500 : (500 : ℝ) ≤ Real.sqrt P.L := by
      calc (500 : ℝ) = Real.sqrt (500 ^ 2) := (Real.sqrt_sq (by norm_num)).symm
        _ ≤ Real.sqrt P.L := Real.sqrt_le_sqrt (by linarith only [hL_ge])
    have hsq_eq : Real.sqrt P.L * Real.sqrt P.L = P.L := Real.mul_self_sqrt hL0.le
    have hmul := mul_le_mul_of_nonneg_right h500 (Real.sqrt_nonneg P.L)
    linarith only [hsq, hle, hmul, hsq_eq]
  have hlog_dG : Real.log ((d : ℝ) / P.G) ≤ P.L / P.C₀ := by
    have h1 : (d : ℝ) / P.G ≤ Real.exp 1 * (d : ℝ) / P.G := by
      have he : (1 : ℝ) ≤ Real.exp 1 := Real.one_le_exp zero_le_one
      rw [div_le_div_iff_of_pos_right hG0]
      exact le_mul_of_one_le_left hd0.le he
    have h2 : Real.log ((d : ℝ) / P.G) ≤ Real.log (Real.exp 1 * (d : ℝ) / P.G) := Real.log_le_log hdG0 h1
    have hL_eq : P.L = P.C₀ * Real.log (Real.exp 1 * (d : ℝ) / P.G) := rfl
    rw [le_div_iff₀ (by linarith only [hC_500k] : (0 : ℝ) < P.C₀), mul_comm, hL_eq]
    exact mul_le_mul_of_nonneg_left h2 (by linarith only [hC_500k])
  have hlog_dG_small : 40 * Real.log ((d : ℝ) / P.G) ≤ P.L := by
    have hC40 : (40 : ℝ) ≤ P.C₀ := by linarith only [hC_500k]
    have h1 : 40 * (P.L / P.C₀) ≤ P.L := by
      rw [mul_div_assoc', div_le_iff₀ (by linarith only [hC_500k] : (0 : ℝ) < P.C₀), mul_comm 40]
      exact mul_le_mul_of_nonneg_left hC40 hL0.le
    linarith only [hlog_dG, h1]
  have hn_le_dG : (P.nFrame : ℝ) ≤ 20000 * P.L ^ 34 * ((d : ℝ) / P.G) ^ 3 := by
    have h1 := P.nFrame_le
    have hh_sq : (P.G / 100) ^ 2 ≤ P.h ^ 2 := pow_le_pow_left₀ (by positivity) P.h_ge_G_div_100 2
    have h2 : (d : ℝ) ^ 3 * P.L ^ 34 / P.h ^ 2 ≤ (d : ℝ) ^ 3 * P.L ^ 34 / (P.G / 100) ^ 2 :=
      div_le_div_of_nonneg_left (by positivity) (by positivity) hh_sq
    have h3 : 2 * ((d : ℝ) ^ 3 * P.L ^ 34 / (P.G / 100) ^ 2) = 20000 * P.L ^ 34 * ((d : ℝ) ^ 3 / P.G ^ 2) := by ring
    have h4 : (d : ℝ) ^ 3 / P.G ^ 2 ≤ ((d : ℝ) / P.G) ^ 3 := by
      rw [div_pow, div_le_div_iff₀ (sq_pos_of_pos hG0) (pow_pos hG0 3)]
      have hG32 : P.G ^ 3 ≤ P.G ^ 2 := by
        rw [pow_succ]; exact mul_le_of_le_one_right (sq_nonneg P.G) hG1
      exact mul_le_mul_of_nonneg_left hG32 (pow_nonneg hd0.le 3)
    calc (P.nFrame : ℝ) ≤ 2 * ((d : ℝ) ^ 3 * P.L ^ 34 / (P.G / 100) ^ 2) := by linarith only [h1, h2]
      _ = 20000 * P.L ^ 34 * ((d : ℝ) ^ 3 / P.G ^ 2) := h3
      _ ≤ 20000 * P.L ^ 34 * ((d : ℝ) / P.G) ^ 3 := mul_le_mul_of_nonneg_left h4 (by positivity)
  have hβn_le : P.β * (P.nFrame : ℝ) ≤ 100 * P.L ^ 3 * ((d : ℝ) / P.G) := by
    have h1 := P.β_mul_n_le
    have h2 : (d : ℝ) * P.L ^ 3 / P.h ≤ (d : ℝ) * P.L ^ 3 / (P.G / 100) :=
      div_le_div_of_nonneg_left (by positivity) (by positivity) P.h_ge_G_div_100
    have h3 : (d : ℝ) * P.L ^ 3 / (P.G / 100) = 100 * P.L ^ 3 * ((d : ℝ) / P.G) := by ring
    linarith only [h1, h2, h3]
  have hαn_le : P.α * (P.nFrame : ℝ) ≤ 200 * P.L ^ 11 * ((d : ℝ) / P.G) ^ 2 := by
    have h1 := P.α_mul_n_mul_h_le
    have h2 : P.α * (P.nFrame : ℝ) ≤ 2 * (d : ℝ) ^ 2 * P.L ^ 11 / P.h := (le_div_iff₀ hh0).mpr h1
    have h3 : 2 * (d : ℝ) ^ 2 * P.L ^ 11 / P.h ≤ 2 * (d : ℝ) ^ 2 * P.L ^ 11 / (P.G / 100) :=
      div_le_div_of_nonneg_left (by positivity) (by positivity) P.h_ge_G_div_100
    have h4 : 2 * (d : ℝ) ^ 2 * P.L ^ 11 / (P.G / 100) = 200 * P.L ^ 11 * ((d : ℝ) ^ 2 / P.G) := by ring
    have h5 : (d : ℝ) ^ 2 / P.G ≤ ((d : ℝ) / P.G) ^ 2 := by
      rw [div_pow, div_le_div_iff₀ hG0 (sq_pos_of_pos hG0)]
      have hGsq : P.G ^ 2 ≤ P.G := by
        rw [sq]; exact mul_le_of_le_one_right hG0.le hG1
      exact mul_le_mul_of_nonneg_left hGsq (sq_nonneg (d : ℝ))
    calc P.α * (P.nFrame : ℝ) ≤ 200 * P.L ^ 11 * ((d : ℝ) ^ 2 / P.G) := by linarith only [h2, h3, h4]
      _ ≤ 200 * P.L ^ 11 * ((d : ℝ) / P.G) ^ 2 := mul_le_mul_of_nonneg_left h5 (by positivity)
  have hsqrt_nu : Real.sqrt ((P.nFrame : ℝ) * (400 * (d : ℝ) * P.L)) =
      20 * Real.sqrt P.L * Real.sqrt ((P.nFrame : ℝ) * (d : ℝ)) := by
    have h1 : (P.nFrame : ℝ) * (400 * (d : ℝ) * P.L) = (20 ^ 2 * P.L) * ((P.nFrame : ℝ) * (d : ℝ)) := by ring
    rw [h1, Real.sqrt_mul (by positivity), Real.sqrt_mul (by positivity), Real.sqrt_sq (by norm_num)]
  have hsqrtL_le : Real.sqrt P.L ≤ P.L := by
    calc Real.sqrt P.L ≤ Real.sqrt (P.L ^ 2) := Real.sqrt_le_sqrt (by rw [sq]; exact le_mul_of_one_le_right hL0.le hL1)
      _ = P.L := Real.sqrt_sq hL0.le
  have hbias_master : P.L ^ 60 * ((d : ℝ) / P.G) ^ 20 * Real.exp (-P.L ^ 2 / 4) ≤ 1 / 10 ^ 15 := by
    have h := hbias1 P.C₀ hC_b1' d P.hd P.G hG0 hG1
    have heq : -(1 / 4 : ℝ) * P.L ^ 2 = -P.L ^ 2 / 4 := by ring
    rw [← heq]; exact h
  have hd_le_dG : (d : ℝ) ≤ (d : ℝ) / P.G := by
    rw [le_div_iff₀ hG0]; exact mul_le_of_le_one_right hd0.le hG1
  have hd1_le : (d : ℝ) + 1 ≤ 2 * ((d : ℝ) / P.G) := by linarith only [hd_le_dG, hdG1]
  have hkill_exp : ∀ (a b : ℕ), a ≤ 60 → b ≤ 20 →
      P.L ^ a * ((d : ℝ) / P.G) ^ b * Real.exp (-P.L ^ 2 / 4) ≤ 1 / 10 ^ 15 := fun a b ha hb => by
    have h1 : P.L ^ a ≤ P.L ^ 60 := pow_le_pow_right₀ hL1 ha
    have h2 : ((d : ℝ) / P.G) ^ b ≤ ((d : ℝ) / P.G) ^ 20 := pow_le_pow_right₀ hdG1 hb
    have h3 : P.L ^ a * ((d : ℝ) / P.G) ^ b ≤ P.L ^ 60 * ((d : ℝ) / P.G) ^ 20 :=
      mul_le_mul h1 h2 (by positivity) (by positivity)
    exact le_trans (mul_le_mul_of_nonneg_right h3 (Real.exp_pos _).le) hbias_master
  have hkill_eps : ∀ (a b : ℕ), a ≤ 200 → b ≤ 40 →
      P.L ^ a * ((d : ℝ) / P.G) ^ b * frameNetEps P ≤ 1 / 10 ^ 20 := fun a b ha hb => by
    unfold frameNetEps
    have hL250 : P.L ^ (-250 : ℤ) = (P.L ^ 250)⁻¹ := by rw [zpow_neg]; norm_cast
    rw [hL250]
    have h1 : ((d : ℝ) / P.G) ^ b * (P.G / (d : ℝ)) ^ 40 ≤ 1 := by
      have hle : ((d : ℝ) / P.G) ^ b ≤ ((d : ℝ) / P.G) ^ 40 := pow_le_pow_right₀ hdG1 hb
      calc ((d : ℝ) / P.G) ^ b * (P.G / (d : ℝ)) ^ 40
          ≤ ((d : ℝ) / P.G) ^ 40 * (P.G / (d : ℝ)) ^ 40 := mul_le_mul_of_nonneg_right hle (by positivity)
        _ = (((d : ℝ) / P.G) * (P.G / (d : ℝ))) ^ 40 := (mul_pow _ _ 40).symm
        _ = 1 := by rw [show (d : ℝ) / P.G * (P.G / (d : ℝ)) = 1 by field_simp [hG0.ne', hd0.ne'], one_pow]
    have h2 : P.L ^ a * (P.L ^ 250)⁻¹ ≤ 1 / 10 ^ 20 := by
      have ha' : P.L ^ a ≤ P.L ^ 200 := pow_le_pow_right₀ hL1 ha
      have h50 : (10 : ℝ) ^ 20 ≤ P.L ^ 50 := hL_pow_ge 20 50 (by omega)
      rw [← div_eq_mul_inv, div_le_div_iff₀ (pow_pos hL0 250) (by norm_num)]
      have h250 : P.L ^ 250 = P.L ^ 200 * P.L ^ 50 := by rw [← pow_add]
      rw [h250, one_mul]
      exact mul_le_mul ha' h50 (by positivity) (pow_nonneg hL0.le 200)
    calc P.L ^ a * ((d : ℝ) / P.G) ^ b * ((P.G / (d : ℝ)) ^ 40 * (P.L ^ 250)⁻¹)
        = (P.L ^ a * (P.L ^ 250)⁻¹) * (((d : ℝ) / P.G) ^ b * (P.G / (d : ℝ)) ^ 40) := by ring
      _ ≤ (1 / 10 ^ 20) * 1 := mul_le_mul h2 h1 (by positivity) (by norm_num)
      _ = 1 / 10 ^ 20 := mul_one _
  have hsqrtH0 : Real.sqrt (2 * P.H0) ≤ 2 * P.L ^ 50 * ((d : ℝ) / P.G) ^ 5 := by
    have hsq : 2 * P.H0 ≤ (2 * P.L ^ 50 * ((d : ℝ) / P.G) ^ 5) ^ 2 := by
      unfold StageParams.H0
      have h1 : (2 * P.L ^ 50 * ((d : ℝ) / P.G) ^ 5) ^ 2 = 4 * (P.L ^ 100 * ((d : ℝ) / P.G) ^ 10) := by ring
      have hnn : 0 ≤ P.L ^ 100 * ((d : ℝ) / P.G) ^ 10 := by positivity
      rw [h1]; linarith only [hnn]
    calc Real.sqrt (2 * P.H0) ≤ Real.sqrt ((2 * P.L ^ 50 * ((d : ℝ) / P.G) ^ 5) ^ 2) := Real.sqrt_le_sqrt hsq
      _ = 2 * P.L ^ 50 * ((d : ℝ) / P.G) ^ 5 := Real.sqrt_sq (by positivity)
  have hinvG_le : 1 / P.G ≤ (d : ℝ) / P.G := div_le_div_of_nonneg_right hd1 hG0.le
  have hunion_master : P.L ^ 40 * ((d : ℝ) / P.G) ^ 10 * Real.exp (-P.L) ≤ 1 / 10 ^ 6 := by
    have h := hunion P.C₀ hC_u' d P.hd P.G hG0 hG1
    simpa [StageParams.L, neg_one_mul] using h
  exact ⟨hL_ge, hdG1, hdG0, hL_pow_ge, hlogL, hlog_dG_small, hn_le_dG, hβn_le, hαn_le,
    hsqrt_nu, hsqrtL_le, hd_le_dG, hd1_le, hkill_exp, hkill_eps, hsqrtH0, hinvG_le, hunion_master⟩

private lemma frameConc_scale_1to5 {d : ℕ} (P : StageParams d) (B : FrameScaleBase P) :
    let u := 400 * (d : ℝ) * P.L
    let ε := frameNetEps P
    (P.β * (4 * (640 * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u)) +
      P.β * (P.nFrame : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) ≤ 1 / 20) ∧
    (2 * (2 * P.H0) * ε ≤ (d : ℝ) / 100 ∧
      2 * ((d : ℝ) + P.β * (P.nFrame : ℝ) * (10 ^ 6 / P.G) * Real.sqrt (2 * P.H0)) * ε ≤ (d : ℝ) / 100) ∧
    (2 * P.H0 ≤ frameGateVal P (frameNumGates P - 1)) ∧
    (2 * (d : ℝ) + 2 * (P.β * (P.nFrame : ℝ) * (10 ^ 6 / P.G)) ^ 2 ≤ P.H0 / 2) ∧
    ((d : ℝ) * Real.log (2 * P.H0 / (d : ℝ)) +
      P.β ^ 2 * (P.nFrame : ℝ) * (6000 * (d : ℝ) ^ 2 * P.L ^ 6) +
      P.β * (4 * (640 * (d : ℝ) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u)) +
      P.β * (P.nFrame : ℝ) * (d : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) ≤
        200 * (d : ℝ) * P.L) := by
  dsimp only
  have hd1 := P.d_ge_one; have hd0 := P.d_pos; have hL1 := P.L_ge_one; have hL0 := P.L_pos
  have hG0 := P.hG0; have hh1 := P.h_le_cent; have hβ0 := P.β_pos; have hH00 := P.H0_pos
  have hL_ge := B.hL_ge; have hdG1 := B.hdG1; have hdG0 := B.hdG0
  have hL_pow_ge := B.hL_pow_ge; have hlogL := B.hlogL; have hlog_dG_small := B.hlog_dG_small
  have hβn_le := B.hβn_le; have hsqrt_nu := B.hsqrt_nu; have hsqrtL_le := B.hsqrtL_le
  have hd_le_dG := B.hd_le_dG; have hd1_le := B.hd1_le
  have hkill_exp := B.hkill_exp; have hkill_eps := B.hkill_eps
  have hsqrtH0 := B.hsqrtH0; have hinvG_le := B.hinvG_le
  clear B
  -- (1) Quadratic-form martingale + bias ≤ 1 / 20:
  have hpart1 : P.β * (4 * (640 * P.L) * (Real.sqrt ((P.nFrame : ℝ) * (400 * (d : ℝ) * P.L)) + 400 * (d : ℝ) * P.L)) +
      P.β * (P.nFrame : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) ≤ 1 / 20 := by
    rw [hsqrt_nu]
    have hterm1 : P.β * (4 * (640 * P.L) * (20 * Real.sqrt P.L * Real.sqrt ((P.nFrame : ℝ) * (d : ℝ)))) ≤ 1 / 100 := by
      have heq : P.β * (4 * (640 * P.L) * (20 * Real.sqrt P.L * Real.sqrt ((P.nFrame : ℝ) * (d : ℝ)))) =
          51200 * P.L * Real.sqrt P.L * (P.β * Real.sqrt ((P.nFrame : ℝ) * (d : ℝ))) := by ring
      rw [heq, P.β_mul_sqrt_nd]
      have hL2_le : P.L * Real.sqrt P.L ≤ P.L ^ 2 := by
        calc P.L * Real.sqrt P.L ≤ P.L * P.L := mul_le_mul_of_nonneg_left hsqrtL_le hL0.le
          _ = P.L ^ 2 := (sq P.L).symm
      have hL12 : (5120000 : ℝ) ≤ P.L ^ 12 := le_trans (by norm_num : (5120000 : ℝ) ≤ 10 ^ 7) (hL_pow_ge 7 12 (by omega))
      have h14 : P.L ^ 14 = P.L ^ 2 * P.L ^ 12 := by rw [← pow_add]
      rw [mul_one_div, div_le_iff₀ (by positivity), h14]
      have h1 : 51200 * P.L * Real.sqrt P.L ≤ 51200 * P.L ^ 2 := by
        have := mul_le_mul_of_nonneg_left hL2_le (by norm_num : (0 : ℝ) ≤ 51200); linarith
      have h2 : 51200 * P.L ^ 2 ≤ (1 / 100) * (8 * (P.L ^ 2 * P.L ^ 12)) := by
        have hmul := mul_le_mul_of_nonneg_left hL12 (sq_nonneg P.L)
        have hsq := sq_nonneg P.L
        linarith only [hmul, hsq]
      linarith only [h1, h2]
    have hterm2 : P.β * (4 * (640 * P.L) * (400 * (d : ℝ) * P.L)) ≤ 1 / 100 := by
      have hβ_s : P.β ≤ 1 / (800 * (d : ℝ) ^ 2 * P.L ^ 31) := by
        calc P.β ≤ P.h / (8 * (d : ℝ) ^ 2 * P.L ^ 31) := P.β_le
          _ ≤ (1 / 100) / (8 * (d : ℝ) ^ 2 * P.L ^ 31) := div_le_div_of_nonneg_right hh1 (by positivity)
          _ = 1 / (800 * (d : ℝ) ^ 2 * P.L ^ 31) := by ring
      have hL29 : (10 ^ 6 : ℝ) ≤ P.L ^ 29 := hL_pow_ge 6 29 (by omega)
      calc P.β * (4 * (640 * P.L) * (400 * (d : ℝ) * P.L))
          ≤ (1 / (800 * (d : ℝ) ^ 2 * P.L ^ 31)) * (1024000 * (d : ℝ) * P.L ^ 2) := by
            have := mul_le_mul_of_nonneg_right hβ_s (show 0 ≤ 4 * (640 * P.L) * (400 * (d : ℝ) * P.L) by positivity)
            linarith
        _ ≤ 1 / 100 := by
            rw [one_div_mul_eq_div, div_le_iff₀ (by positivity)]
            have h31 : P.L ^ 31 = P.L ^ 2 * P.L ^ 29 := by rw [← pow_add]
            have hd2 : (d : ℝ) ≤ (d : ℝ) ^ 2 := by rw [sq]; exact le_mul_of_one_le_right hd0.le hd1
            have hprod : (d : ℝ) * (P.L ^ 2 * 10 ^ 6) ≤ (d : ℝ) ^ 2 * (P.L ^ 2 * P.L ^ 29) :=
              mul_le_mul hd2 (mul_le_mul_of_nonneg_left hL29 (sq_nonneg P.L)) (by positivity) (sq_nonneg _)
            rw [h31]
            have hnn : 0 ≤ (d : ℝ) * P.L ^ 2 := mul_nonneg hd0.le (sq_nonneg P.L)
            linarith only [hprod, hnn]
    have hterm3 : P.β * (P.nFrame : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) ≤ 1 / 100 := by
      have hd3 : ((d : ℝ) + 1) ^ 3 ≤ 8 * ((d : ℝ) / P.G) ^ 3 := by
        calc ((d : ℝ) + 1) ^ 3 ≤ (2 * ((d : ℝ) / P.G)) ^ 3 := pow_le_pow_left₀ (by positivity) hd1_le 3
          _ = 8 * ((d : ℝ) / P.G) ^ 3 := by ring
      have hprod : P.β * (P.nFrame : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3) ≤ 10 ^ 8 * (P.L ^ 3 * ((d : ℝ) / P.G) ^ 4) := by
        calc P.β * (P.nFrame : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3)
            ≤ (100 * P.L ^ 3 * ((d : ℝ) / P.G)) * (16384 * (8 * ((d : ℝ) / P.G) ^ 3)) :=
              mul_le_mul hβn_le (mul_le_mul_of_nonneg_left hd3 (by norm_num)) (by positivity) (by positivity)
          _ ≤ 10 ^ 8 * (P.L ^ 3 * ((d : ℝ) / P.G) ^ 4) := by
              have : (100 * P.L ^ 3 * ((d : ℝ) / P.G)) * (16384 * (8 * ((d : ℝ) / P.G) ^ 3)) =
                  13107200 * (P.L ^ 3 * ((d : ℝ) / P.G) ^ 4) := by ring
              rw [this]; exact mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
      calc P.β * (P.nFrame : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4))
          = (P.β * (P.nFrame : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3)) * Real.exp (-P.L ^ 2 / 4) := by ring
        _ ≤ 10 ^ 8 * (P.L ^ 3 * ((d : ℝ) / P.G) ^ 4 * Real.exp (-P.L ^ 2 / 4)) := by
            simpa [mul_assoc] using mul_le_mul_of_nonneg_right hprod (Real.exp_pos (-P.L ^ 2 / 4)).le
        _ ≤ 10 ^ 8 * (1 / 10 ^ 15) := mul_le_mul_of_nonneg_left (hkill_exp 3 4 (by omega) (by omega)) (by norm_num)
        _ ≤ 1 / 100 := by norm_num
    linarith
  -- (2) Sphere net perturbations ≤ d / 100:
  have hpart2a : 2 * (2 * P.H0) * frameNetEps P ≤ (d : ℝ) / 100 := by
    have hk := hkill_eps 100 10 (by omega) (by omega)
    have h1 : 2 * (2 * P.H0) * frameNetEps P = 4 * (P.L ^ 100 * ((d : ℝ) / P.G) ^ 10 * frameNetEps P) := by
      unfold StageParams.H0; ring
    rw [h1]; linarith
  have hpart2b : 2 * ((d : ℝ) + P.β * (P.nFrame : ℝ) * (10 ^ 6 / P.G) * Real.sqrt (2 * P.H0)) * frameNetEps P ≤ (d : ℝ) / 100 := by
    have h1 : (d : ℝ) * frameNetEps P ≤ 1 / 10 ^ 20 := by
      have hk := hkill_eps 0 1 (by omega) (by omega)
      simp only [pow_zero, one_mul, pow_one] at hk
      exact le_trans (mul_le_mul_of_nonneg_right hd_le_dG (frameNetEps_pos P).le) hk
    have h2 : P.β * (P.nFrame : ℝ) * (10 ^ 6 / P.G) * Real.sqrt (2 * P.H0) ≤
        2 * 10 ^ 8 * (P.L ^ 53 * ((d : ℝ) / P.G) ^ 7) := by
      have h10G : 10 ^ 6 / P.G ≤ 10 ^ 6 * ((d : ℝ) / P.G) := by
        rw [show (10 : ℝ) ^ 6 / P.G = 10 ^ 6 * (1 / P.G) by ring]
        exact mul_le_mul_of_nonneg_left hinvG_le (by positivity)
      calc P.β * (P.nFrame : ℝ) * (10 ^ 6 / P.G) * Real.sqrt (2 * P.H0)
          ≤ (100 * P.L ^ 3 * ((d : ℝ) / P.G)) * (10 ^ 6 * ((d : ℝ) / P.G)) * (2 * P.L ^ 50 * ((d : ℝ) / P.G) ^ 5) :=
            mul_le_mul (mul_le_mul hβn_le h10G (by positivity) (by positivity)) hsqrtH0 (Real.sqrt_nonneg _) (by positivity)
        _ = 2 * 10 ^ 8 * (P.L ^ 53 * ((d : ℝ) / P.G) ^ 7) := by ring
    have h3 : P.β * (P.nFrame : ℝ) * (10 ^ 6 / P.G) * Real.sqrt (2 * P.H0) * frameNetEps P ≤ 2 * 10 ^ 8 * (1 / 10 ^ 20) := by
      calc _ ≤ (2 * 10 ^ 8 * (P.L ^ 53 * ((d : ℝ) / P.G) ^ 7)) * frameNetEps P :=
            mul_le_mul_of_nonneg_right h2 (frameNetEps_pos P).le
        _ = 2 * 10 ^ 8 * (P.L ^ 53 * ((d : ℝ) / P.G) ^ 7 * frameNetEps P) := by ring
        _ ≤ 2 * 10 ^ 8 * (1 / 10 ^ 20) := mul_le_mul_of_nonneg_left (hkill_eps 53 7 (by omega) (by omega)) (by positivity)
    linarith
  -- (3) Dyadic top gate beats `2 H_0`:
  have hpart3 : 2 * P.H0 ≤ frameGateVal P (frameNumGates P - 1) := by
    unfold frameGateVal frameNumGates
    simp only [add_tsub_cancel_right]
    set k := Nat.ceil (400 * P.L)
    have hk_ge : 400 * P.L ≤ (k : ℝ) := Nat.le_ceil _
    have hlog2 : (1 / 2 : ℝ) ≤ Real.log 2 := by have := Real.log_two_gt_d9; linarith
    have h2pow : Real.exp (200 * P.L) ≤ (2 : ℝ) ^ k := by
      rw [← Real.exp_log (show (0 : ℝ) < (2 : ℝ) ^ k by positivity), Real.log_pow]
      refine Real.exp_le_exp.mpr ?_
      have hmul := mul_le_mul hk_ge hlog2 (by norm_num) (Nat.cast_nonneg k)
      linarith only [hmul]
    have hlog_H0 : Real.log (2 * P.H0) ≤ 200 * P.L := by
      unfold StageParams.H0
      rw [Real.log_mul (by norm_num) (by positivity), Real.log_mul (by positivity) (by positivity),
        Real.log_pow, Real.log_pow]
      have hlog2_le : Real.log 2 ≤ 1 := by
        have := Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 2); linarith
      have h100L : 100 * Real.log P.L ≤ P.L := by
        have : 0 ≤ Real.log P.L := Real.log_nonneg hL1; linarith
      have h10dG : 10 * Real.log ((d : ℝ) / P.G) ≤ P.L := by
        have : 0 ≤ Real.log ((d : ℝ) / P.G) := Real.log_nonneg hdG1; linarith
      push_cast; linarith
    have hH0_le_exp : 2 * P.H0 ≤ Real.exp (200 * P.L) := by
      rw [← Real.exp_log (show (0 : ℝ) < 2 * P.H0 by have := P.H0_pos; positivity)]
      exact Real.exp_le_exp.mpr hlog_H0
    calc 2 * P.H0 ≤ Real.exp (200 * P.L) := hH0_le_exp
      _ ≤ (2 : ℝ) ^ k := h2pow
      _ ≤ (2 : ℝ) ^ k * (d : ℝ) := le_mul_of_one_le_right (by positivity) hd1
  -- (4) No upper precision stop: `2 d + 2 (β n 10^6 / G)^2 ≤ H_0 / 2`:
  have hpart4 : 2 * (d : ℝ) + 2 * (P.β * (P.nFrame : ℝ) * (10 ^ 6 / P.G)) ^ 2 ≤ P.H0 / 2 := by
    have h1 : P.β * (P.nFrame : ℝ) * (10 ^ 6 / P.G) ≤ 10 ^ 8 * P.L ^ 3 * ((d : ℝ) / P.G) ^ 2 := by
      have h10G : 10 ^ 6 / P.G ≤ 10 ^ 6 * ((d : ℝ) / P.G) := by
        rw [show (10 : ℝ) ^ 6 / P.G = 10 ^ 6 * (1 / P.G) by ring]
        exact mul_le_mul_of_nonneg_left hinvG_le (by positivity)
      calc _ ≤ (100 * P.L ^ 3 * ((d : ℝ) / P.G)) * (10 ^ 6 * ((d : ℝ) / P.G)) :=
            mul_le_mul hβn_le h10G (by positivity) (by positivity)
        _ = 10 ^ 8 * P.L ^ 3 * ((d : ℝ) / P.G) ^ 2 := by ring
    have h2 : 2 * (P.β * (P.nFrame : ℝ) * (10 ^ 6 / P.G)) ^ 2 ≤ 2 * 10 ^ 16 * P.L ^ 6 * ((d : ℝ) / P.G) ^ 4 := by
      calc _ ≤ 2 * (10 ^ 8 * P.L ^ 3 * ((d : ℝ) / P.G) ^ 2) ^ 2 :=
            mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by have := P.β_pos; positivity) h1 2) (by norm_num)
        _ = 2 * 10 ^ 16 * P.L ^ 6 * ((d : ℝ) / P.G) ^ 4 := by ring
    have hL94 : (10 ^ 18 : ℝ) ≤ P.L ^ 94 := hL_pow_ge 18 94 (by omega)
    have hdG4 : ((d : ℝ) / P.G) ^ 4 ≤ ((d : ℝ) / P.G) ^ 10 := pow_le_pow_right₀ hdG1 (by norm_num)
    have hdG1_10 : (d : ℝ) ≤ ((d : ℝ) / P.G) ^ 10 := le_trans hd_le_dG (by
      calc (d : ℝ) / P.G = ((d : ℝ) / P.G) ^ 1 := (pow_one _).symm
        _ ≤ ((d : ℝ) / P.G) ^ 10 := pow_le_pow_right₀ hdG1 (by norm_num))
    have hH0_eq : P.H0 = P.L ^ 6 * P.L ^ 94 * ((d : ℝ) / P.G) ^ 10 := by
      unfold StageParams.H0; rw [← pow_add]
    have hL6_ge1 : (1 : ℝ) ≤ P.L ^ 6 := one_le_pow₀ hL1
    have hprod_ge : 10 ^ 18 * P.L ^ 6 * ((d : ℝ) / P.G) ^ 4 ≤ P.H0 := by
      rw [hH0_eq]
      calc 10 ^ 18 * P.L ^ 6 * ((d : ℝ) / P.G) ^ 4
          = (P.L ^ 6 * 10 ^ 18) * ((d : ℝ) / P.G) ^ 4 := by ring
        _ ≤ (P.L ^ 6 * P.L ^ 94) * ((d : ℝ) / P.G) ^ 10 :=
            mul_le_mul (mul_le_mul_of_nonneg_left hL94 (by positivity)) hdG4 (by positivity) (by positivity)
    have h2d_le : 2 * (d : ℝ) ≤ P.H0 / 4 := by
      rw [hH0_eq]
      have h10 : 10 ^ 18 * (d : ℝ) ≤ P.L ^ 6 * P.L ^ 94 * ((d : ℝ) / P.G) ^ 10 := by
        have h94 : (10 ^ 18 : ℝ) ≤ P.L ^ 6 * P.L ^ 94 := le_trans hL94 (le_mul_of_one_le_left (by positivity) hL6_ge1)
        exact mul_le_mul h94 hdG1_10 hd0.le (by positivity)
      linarith
    linarith
  -- (5) Trace total bound ≤ 200 d L:
  have hpart5 : (d : ℝ) * Real.log (2 * P.H0 / (d : ℝ)) +
      P.β ^ 2 * (P.nFrame : ℝ) * (6000 * (d : ℝ) ^ 2 * P.L ^ 6) +
      P.β * (4 * (640 * (d : ℝ) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * (400 * (d : ℝ) * P.L)) + 400 * (d : ℝ) * P.L)) +
      P.β * (P.nFrame : ℝ) * (d : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) ≤
      200 * (d : ℝ) * P.L := by
    have hlog_bd : Real.log (2 * P.H0 / (d : ℝ)) ≤ 10 * P.L := by
      have h1 : 2 * P.H0 / (d : ℝ) ≤ 2 * P.H0 := div_le_self (by have := P.H0_pos; positivity) hd1
      have h2 : Real.log (2 * P.H0 / (d : ℝ)) ≤ Real.log (2 * P.H0) :=
        Real.log_le_log (by have := P.H0_pos; positivity) h1
      have h3 : Real.log (2 * P.H0) ≤ 10 * P.L := by
        unfold StageParams.H0
        rw [Real.log_mul (by norm_num) (by positivity), Real.log_mul (by positivity) (by positivity),
          Real.log_pow, Real.log_pow]
        have hlog2_le : Real.log 2 ≤ 1 := by
          have := Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 2); linarith
        have h100L : 100 * Real.log P.L ≤ P.L := by have := Real.log_nonneg hL1; linarith
        have h10dG : 10 * Real.log ((d : ℝ) / P.G) ≤ P.L := by have := Real.log_nonneg hdG1; linarith
        push_cast; linarith
      linarith
    have hterm_log : (d : ℝ) * Real.log (2 * P.H0 / (d : ℝ)) ≤ 10 * (d : ℝ) * P.L := by
      have := mul_le_mul_of_nonneg_left hlog_bd hd0.le; linarith
    have hterm_frob : P.β ^ 2 * (P.nFrame : ℝ) * (6000 * (d : ℝ) ^ 2 * P.L ^ 6) ≤ (d : ℝ) := by
      have hβ2nd : P.β ^ 2 * ((P.nFrame : ℝ) * (d : ℝ)) = 1 / (64 * P.L ^ 28) := by
        have h1 := congrArg (· ^ 2) P.β_mul_sqrt_nd
        rw [mul_pow, Real.sq_sqrt (by positivity), div_pow, one_pow, mul_pow, ← pow_mul] at h1
        simpa [show (8 : ℝ) ^ 2 = 64 by norm_num] using h1
      have heq : P.β ^ 2 * (P.nFrame : ℝ) * (6000 * (d : ℝ) ^ 2 * P.L ^ 6) =
          (P.β ^ 2 * ((P.nFrame : ℝ) * (d : ℝ))) * (6000 * (d : ℝ) * P.L ^ 6) := by ring
      rw [heq, hβ2nd]
      have hL22 : (6000 : ℝ) ≤ P.L ^ 22 := le_trans (by norm_num : (6000 : ℝ) ≤ 10 ^ 4) (hL_pow_ge 4 22 (by omega))
      have h28 : P.L ^ 28 = P.L ^ 6 * P.L ^ 22 := by rw [← pow_add]
      rw [one_div_mul_eq_div, div_le_iff₀ (by positivity), h28]
      have hmul := mul_le_mul_of_nonneg_left hL22 (show 0 ≤ (d : ℝ) * P.L ^ 6 by positivity)
      have hnn : 0 ≤ (d : ℝ) * P.L ^ 6 := by positivity
      linarith only [hmul, hnn]
    have hterm_mart_bias : P.β * (4 * (640 * (d : ℝ) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * (400 * (d : ℝ) * P.L)) + 400 * (d : ℝ) * P.L)) +
        P.β * (P.nFrame : ℝ) * (d : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) ≤ (d : ℝ) / 20 := by
      have heq : P.β * (4 * (640 * (d : ℝ) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * (400 * (d : ℝ) * P.L)) + 400 * (d : ℝ) * P.L)) +
          P.β * (P.nFrame : ℝ) * (d : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) =
          (d : ℝ) * (P.β * (4 * (640 * P.L) * (Real.sqrt ((P.nFrame : ℝ) * (400 * (d : ℝ) * P.L)) + 400 * (d : ℝ) * P.L)) +
            P.β * (P.nFrame : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4))) := by ring
      rw [heq]
      have := mul_le_mul_of_nonneg_left hpart1 hd0.le; linarith
    have hd_le_dL : (d : ℝ) ≤ (d : ℝ) * P.L := le_mul_of_one_le_right hd0.le hL1
    linarith only [hterm_log, hterm_frob, hterm_mart_bias, hd_le_dL, hd0]
  exact ⟨hpart1, ⟨hpart2a, hpart2b⟩, hpart3, hpart4, hpart5⟩

private lemma frameConc_scale_6 {d : ℕ} (P : StageParams d) (B : FrameScaleBase P) :
    let u := 400 * (d : ℝ) * P.L
    let ε := frameNetEps P
    Real.sqrt (2 * P.H0) * ε ≤ 1 ∧
      P.α ^ 2 * (P.nFrame : ℝ) * (22 * Real.sqrt d * P.L ^ 2) ^ 2 +
      P.α * (4 * (640 * (11 * P.D) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u)) +
      (P.β / 2) * (4 * (640 * (121 * P.D ^ 2) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u)) +
      P.α * (P.nFrame : ℝ) * (11 * P.D) * (1024 * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4)) +
      (P.β / 2) * (P.nFrame : ℝ) * (121 * P.D ^ 2) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) +
      40 * P.H0 * P.D * ε +
      P.α * (P.nFrame : ℝ) * (2 * 10 ^ 6 / P.G) * (Real.sqrt (2 * P.H0) * ε) +
      (P.β / 2) * (P.nFrame : ℝ) * (2 * 10 ^ 6 / P.G) * (22 * P.D) * (Real.sqrt (2 * P.H0) * ε) ≤
        10 ^ 6 * (d : ℝ) ^ 2 * P.L ^ 4 := by
  dsimp only
  have hd1 := P.d_ge_one; have hd0 := P.d_pos; have hL1 := P.L_ge_one; have hL0 := P.L_pos
  have hG0 := P.hG0; have hh1 := P.h_le_cent
  have hD0 := P.D_pos; have hα0 := P.α_pos; have hβ0 := P.β_pos; have hH00 := P.H0_pos
  have hdG0 := B.hdG0; have hL_pow_ge := B.hL_pow_ge
  have hβn_le := B.hβn_le; have hαn_le := B.hαn_le
  have hsqrt_nu := B.hsqrt_nu; have hsqrtL_le := B.hsqrtL_le
  have hd_le_dG := B.hd_le_dG; have hd1_le := B.hd1_le
  have hkill_exp := B.hkill_exp; have hkill_eps := B.hkill_eps
  have hsqrtH0 := B.hsqrtH0; have hinvG_le := B.hinvG_le
  clear B
  -- (6) Depth-potential total bound ≤ 10^6 d^2 L^4, and `√(2 H_0) ε ≤ 1`:
  have hsqrtH0_eps : Real.sqrt (2 * P.H0) * frameNetEps P ≤ 2 / 10 ^ 20 := by
    calc Real.sqrt (2 * P.H0) * frameNetEps P
        ≤ (2 * P.L ^ 50 * ((d : ℝ) / P.G) ^ 5) * frameNetEps P := mul_le_mul_of_nonneg_right hsqrtH0 (frameNetEps_pos P).le
      _ = 2 * (P.L ^ 50 * ((d : ℝ) / P.G) ^ 5 * frameNetEps P) := by ring
      _ ≤ 2 * (1 / 10 ^ 20) := mul_le_mul_of_nonneg_left (hkill_eps 50 5 (by omega) (by omega)) (by norm_num)
      _ = 2 / 10 ^ 20 := by ring
  have hpart6a : Real.sqrt (2 * P.H0) * frameNetEps P ≤ 1 := by linarith
  have hpart6b : P.α ^ 2 * (P.nFrame : ℝ) * (22 * Real.sqrt d * P.L ^ 2) ^ 2 +
      P.α * (4 * (640 * (11 * P.D) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * (400 * (d : ℝ) * P.L)) + 400 * (d : ℝ) * P.L)) +
      (P.β / 2) * (4 * (640 * (121 * P.D ^ 2) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * (400 * (d : ℝ) * P.L)) + 400 * (d : ℝ) * P.L)) +
      P.α * (P.nFrame : ℝ) * (11 * P.D) * (1024 * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4)) +
      (P.β / 2) * (P.nFrame : ℝ) * (121 * P.D ^ 2) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) +
      40 * P.H0 * P.D * frameNetEps P +
      P.α * (P.nFrame : ℝ) * (2 * 10 ^ 6 / P.G) * (Real.sqrt (2 * P.H0) * frameNetEps P) +
      (P.β / 2) * (P.nFrame : ℝ) * (2 * 10 ^ 6 / P.G) * (22 * P.D) * (Real.sqrt (2 * P.H0) * frameNetEps P) ≤
      10 ^ 6 * (d : ℝ) ^ 2 * P.L ^ 4 := by
    have hd2L4_ge1 : (1 : ℝ) ≤ (d : ℝ) ^ 2 * P.L ^ 4 :=
      one_le_mul_of_one_le_of_one_le (one_le_pow₀ hd1) (one_le_pow₀ hL1)
    -- T1: remainder `α^2 n (22 √d L^2)^2 = 484 d^2 / L^8 ≤ d^2 L^4`
    have hT1 : P.α ^ 2 * (P.nFrame : ℝ) * (22 * Real.sqrt d * P.L ^ 2) ^ 2 ≤ (d : ℝ) ^ 2 * P.L ^ 4 := by
      rw [P.α_sq_mul_n]
      have hsq : (22 * Real.sqrt d * P.L ^ 2) ^ 2 = 484 * (d : ℝ) * P.L ^ 4 := by
        rw [mul_pow, mul_pow, Real.sq_sqrt hd0.le]; ring
      rw [hsq]
      have hL12 : (484 : ℝ) ≤ P.L ^ 12 := le_trans (by norm_num : (484 : ℝ) ≤ 10 ^ 3) (hL_pow_ge 3 12 (by omega))
      rw [div_mul_eq_mul_div, div_le_iff₀ (pow_pos hL0 12)]
      have hmul := mul_le_mul_of_nonneg_left hL12 (show 0 ≤ (d : ℝ) ^ 2 * P.L ^ 4 by positivity)
      linarith only [hmul]
    -- T2: linear martingale ≤ 6 * 10^5 d^2 L^4
    have hT2 : P.α * (4 * (640 * (11 * P.D) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * (400 * (d : ℝ) * P.L)) + 400 * (d : ℝ) * P.L)) ≤
        6 * 10 ^ 5 * (d : ℝ) ^ 2 * P.L ^ 4 := by
      rw [hsqrt_nu]
      have hT2a : P.α * (4 * (640 * (11 * P.D) * P.L) * (20 * Real.sqrt P.L * Real.sqrt ((P.nFrame : ℝ) * (d : ℝ)))) ≤
          570000 * (d : ℝ) ^ 2 * P.L ^ 4 := by
        have heq : P.α * (4 * (640 * (11 * P.D) * P.L) * (20 * Real.sqrt P.L * Real.sqrt ((P.nFrame : ℝ) * (d : ℝ)))) =
            563200 * P.D * P.L * Real.sqrt P.L * (P.α * Real.sqrt ((P.nFrame : ℝ) * (d : ℝ))) := by ring
        rw [heq, P.α_mul_sqrt_nd]
        unfold StageParams.D
        have hcancel : 563200 * ((d : ℝ) * P.L ^ 6) * P.L * Real.sqrt P.L * ((d : ℝ) / P.L ^ 6) =
            563200 * (d : ℝ) ^ 2 * (P.L * Real.sqrt P.L) := by field_simp [hL0.ne']
        rw [hcancel]
        have hL_cmp : P.L * Real.sqrt P.L ≤ P.L ^ 4 := by
          have h2 : P.L * Real.sqrt P.L ≤ P.L ^ 2 := by rw [sq]; exact mul_le_mul_of_nonneg_left hsqrtL_le hL0.le
          have h4 : P.L ^ 2 ≤ P.L ^ 4 := pow_le_pow_right₀ hL1 (by norm_num)
          linarith only [h2, h4]
        have h1 := mul_le_mul_of_nonneg_left hL_cmp (show 0 ≤ 563200 * (d : ℝ) ^ 2 by positivity)
        have h2 : 0 ≤ (d : ℝ) ^ 2 * P.L ^ 4 := by positivity
        linarith only [h1, h2]
      have hT2b : P.α * (4 * (640 * (11 * P.D) * P.L) * (400 * (d : ℝ) * P.L)) ≤ (d : ℝ) ^ 2 * P.L ^ 4 := by
        have hαs : P.α ≤ 1 / (100 * (d : ℝ) * P.L ^ 23) := by
          calc P.α ≤ P.h / ((d : ℝ) * P.L ^ 23) := P.α_le
            _ ≤ (1 / 100) / ((d : ℝ) * P.L ^ 23) := div_le_div_of_nonneg_right hh1 (by positivity)
            _ = 1 / (100 * (d : ℝ) * P.L ^ 23) := by ring
        unfold StageParams.D
        calc P.α * (4 * (640 * (11 * ((d : ℝ) * P.L ^ 6)) * P.L) * (400 * (d : ℝ) * P.L))
            ≤ (1 / (100 * (d : ℝ) * P.L ^ 23)) * (11264000 * (d : ℝ) ^ 2 * P.L ^ 8) := by
              have hmul := mul_le_mul_of_nonneg_right hαs (show 0 ≤ 4 * (640 * (11 * ((d : ℝ) * P.L ^ 6)) * P.L) * (400 * (d : ℝ) * P.L) by positivity)
              linarith only [hmul]
          _ ≤ (d : ℝ) ^ 2 * P.L ^ 4 := by
              rw [one_div_mul_eq_div, div_le_iff₀ (by positivity)]
              have hL19 : (112640 : ℝ) ≤ P.L ^ 19 := le_trans (by norm_num : (112640 : ℝ) ≤ 10 ^ 6) (hL_pow_ge 6 19 (by omega))
              have h27 : P.L ^ 23 * P.L ^ 4 = P.L ^ 8 * P.L ^ 19 := by rw [← pow_add, ← pow_add]
              have hd3 : (d : ℝ) ^ 2 ≤ (d : ℝ) ^ 2 * (d : ℝ) := le_mul_of_one_le_right (sq_nonneg _) hd1
              have hbase : 112640 * P.L ^ 8 ≤ P.L ^ 23 * P.L ^ 4 := by
                rw [h27, mul_comm (P.L ^ 8)]; exact mul_le_mul_of_nonneg_right hL19 (pow_nonneg hL0.le 8)
              have hscale := mul_le_mul hbase hd3 (sq_nonneg _) (by positivity)
              linarith only [hscale]
      linarith only [hT2a, hT2b, hd2L4_ge1]
    -- T3: quadratic martingale
    have hT3 : (P.β / 2) * (4 * (640 * (121 * P.D ^ 2) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * (400 * (d : ℝ) * P.L)) + 400 * (d : ℝ) * P.L)) ≤
        10 ^ 5 * (d : ℝ) ^ 2 * P.L ^ 4 := by
      rw [hsqrt_nu]
      unfold StageParams.D
      have hT3a : (P.β / 2) * (4 * (640 * (121 * ((d : ℝ) * P.L ^ 6) ^ 2) * P.L) * (20 * Real.sqrt P.L * Real.sqrt ((P.nFrame : ℝ) * (d : ℝ)))) ≤
          5 * 10 ^ 4 * (d : ℝ) ^ 2 * P.L ^ 4 := by
        have heq : (P.β / 2) * (4 * (640 * (121 * ((d : ℝ) * P.L ^ 6) ^ 2) * P.L) * (20 * Real.sqrt P.L * Real.sqrt ((P.nFrame : ℝ) * (d : ℝ)))) =
            3097600 * (d : ℝ) ^ 2 * P.L ^ 13 * Real.sqrt P.L * (P.β * Real.sqrt ((P.nFrame : ℝ) * (d : ℝ))) := by ring
        rw [heq, P.β_mul_sqrt_nd]
        have hcancel : 3097600 * (d : ℝ) ^ 2 * P.L ^ 13 * Real.sqrt P.L * (1 / (8 * P.L ^ 14)) =
            387200 * (d : ℝ) ^ 2 * (Real.sqrt P.L / P.L) := by
          have h14 : P.L ^ 14 = P.L ^ 13 * P.L := by rw [← pow_succ]
          rw [h14]; field_simp [hL0.ne']; ring
        rw [hcancel]
        have h1 : Real.sqrt P.L / P.L ≤ 1 := (div_le_one hL0).mpr hsqrtL_le
        have hL4 : (10 : ℝ) ≤ P.L ^ 4 := by simpa using hL_pow_ge 1 4 (by omega)
        have ha := mul_le_mul_of_nonneg_left h1 (show 0 ≤ 387200 * (d : ℝ) ^ 2 by positivity)
        have hb := mul_le_mul_of_nonneg_left hL4 (show 0 ≤ 5 * 10 ^ 4 * (d : ℝ) ^ 2 by positivity)
        have hd2nn : 0 ≤ (d : ℝ) ^ 2 := sq_nonneg _
        linarith only [ha, hb, hd2nn]
      have hT3b : (P.β / 2) * (4 * (640 * (121 * ((d : ℝ) * P.L ^ 6) ^ 2) * P.L) * (400 * (d : ℝ) * P.L)) ≤ (d : ℝ) ^ 2 * P.L ^ 4 := by
        have hβ_s : P.β ≤ 1 / (800 * (d : ℝ) ^ 2 * P.L ^ 31) := by
          calc P.β ≤ P.h / (8 * (d : ℝ) ^ 2 * P.L ^ 31) := P.β_le
            _ ≤ (1 / 100) / (8 * (d : ℝ) ^ 2 * P.L ^ 31) := div_le_div_of_nonneg_right hh1 (by positivity)
            _ = 1 / (800 * (d : ℝ) ^ 2 * P.L ^ 31) := by ring
        calc (P.β / 2) * (4 * (640 * (121 * ((d : ℝ) * P.L ^ 6) ^ 2) * P.L) * (400 * (d : ℝ) * P.L))
            ≤ (1 / (1600 * (d : ℝ) ^ 2 * P.L ^ 31)) * (123904000 * (d : ℝ) ^ 3 * P.L ^ 14) := by
              have hβ2 : P.β / 2 ≤ 1 / (1600 * (d : ℝ) ^ 2 * P.L ^ 31) := by
                have h := div_le_div_of_nonneg_right hβ_s (by norm_num : (0 : ℝ) ≤ 2)
                have heq : 1 / (800 * (d : ℝ) ^ 2 * P.L ^ 31) / 2 = 1 / (1600 * (d : ℝ) ^ 2 * P.L ^ 31) := by ring
                rwa [heq] at h
              have hmul := mul_le_mul_of_nonneg_right hβ2 (show 0 ≤ 4 * (640 * (121 * ((d : ℝ) * P.L ^ 6) ^ 2) * P.L) * (400 * (d : ℝ) * P.L) by positivity)
              linarith only [hmul]
          _ ≤ (d : ℝ) ^ 2 * P.L ^ 4 := by
              rw [one_div_mul_eq_div, div_le_iff₀ (by positivity)]
              have hL21 : (77440 : ℝ) ≤ P.L ^ 21 := le_trans (by norm_num : (77440 : ℝ) ≤ 10 ^ 5) (hL_pow_ge 5 21 (by omega))
              have h35 : P.L ^ 31 * P.L ^ 4 = P.L ^ 14 * P.L ^ 21 := by rw [← pow_add, ← pow_add]
              have hd4 : (d : ℝ) ^ 3 ≤ (d : ℝ) ^ 2 * (d : ℝ) ^ 2 := by
                have : (d : ℝ) ^ 3 = (d : ℝ) ^ 2 * (d : ℝ) := by ring
                have hd12 : (d : ℝ) ≤ (d : ℝ) ^ 2 := by rw [sq]; exact le_mul_of_one_le_right hd0.le hd1
                rw [this]; exact mul_le_mul_of_nonneg_left hd12 (sq_nonneg _)
              have hbase : 77440 * P.L ^ 14 ≤ P.L ^ 31 * P.L ^ 4 := by
                rw [h35, mul_comm (P.L ^ 14)]; exact mul_le_mul_of_nonneg_right hL21 (pow_nonneg hL0.le 14)
              have hscale := mul_le_mul hbase hd4 (by positivity) (by positivity)
              linarith only [hscale]
      linarith only [hT3a, hT3b, hd2L4_ge1]
    -- T4: linear bias ≤ 1
    have hT4 : P.α * (P.nFrame : ℝ) * (11 * P.D) * (1024 * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4)) ≤ 1 := by
      have hd2 : ((d : ℝ) + 1) ^ 2 ≤ 4 * ((d : ℝ) / P.G) ^ 2 := by
        calc ((d : ℝ) + 1) ^ 2 ≤ (2 * ((d : ℝ) / P.G)) ^ 2 := pow_le_pow_left₀ (by positivity) hd1_le 2
          _ = 4 * ((d : ℝ) / P.G) ^ 2 := by ring
      have hD_le : P.D ≤ P.L ^ 6 * ((d : ℝ) / P.G) := by
        unfold StageParams.D; rw [mul_comm]; exact mul_le_mul_of_nonneg_left hd_le_dG (pow_nonneg hL0.le 6)
      have hprod : P.α * (P.nFrame : ℝ) * (11 * P.D) * (1024 * ((d : ℝ) + 1) ^ 2) ≤ 10 ^ 8 * (P.L ^ 17 * ((d : ℝ) / P.G) ^ 5) := by
        calc _ ≤ (200 * P.L ^ 11 * ((d : ℝ) / P.G) ^ 2) * (11 * (P.L ^ 6 * ((d : ℝ) / P.G))) * (1024 * (4 * ((d : ℝ) / P.G) ^ 2)) :=
              mul_le_mul (mul_le_mul hαn_le (mul_le_mul_of_nonneg_left hD_le (by norm_num)) (by positivity) (by positivity))
                (mul_le_mul_of_nonneg_left hd2 (by norm_num)) (by positivity) (by positivity)
          _ = 9011200 * (P.L ^ 17 * ((d : ℝ) / P.G) ^ 5) := by ring
          _ ≤ 10 ^ 8 * (P.L ^ 17 * ((d : ℝ) / P.G) ^ 5) := mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
      calc P.α * (P.nFrame : ℝ) * (11 * P.D) * (1024 * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4))
          = (P.α * (P.nFrame : ℝ) * (11 * P.D) * (1024 * ((d : ℝ) + 1) ^ 2)) * Real.exp (-P.L ^ 2 / 4) := by ring
        _ ≤ 10 ^ 8 * (P.L ^ 17 * ((d : ℝ) / P.G) ^ 5 * Real.exp (-P.L ^ 2 / 4)) := by
            simpa [mul_assoc] using mul_le_mul_of_nonneg_right hprod (Real.exp_pos (-P.L ^ 2 / 4)).le
        _ ≤ 10 ^ 8 * (1 / 10 ^ 15) := mul_le_mul_of_nonneg_left (hkill_exp 17 5 (by omega) (by omega)) (by norm_num)
        _ ≤ 1 := by norm_num
    -- T5: quadratic bias ≤ 1
    have hT5 : (P.β / 2) * (P.nFrame : ℝ) * (121 * P.D ^ 2) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) ≤ 1 := by
      have hd3 : ((d : ℝ) + 1) ^ 3 ≤ 8 * ((d : ℝ) / P.G) ^ 3 := by
        calc ((d : ℝ) + 1) ^ 3 ≤ (2 * ((d : ℝ) / P.G)) ^ 3 := pow_le_pow_left₀ (by positivity) hd1_le 3
          _ = 8 * ((d : ℝ) / P.G) ^ 3 := by ring
      have hD2 : P.D ^ 2 ≤ P.L ^ 12 * ((d : ℝ) / P.G) ^ 2 := by
        unfold StageParams.D
        have h1 : (d : ℝ) ^ 2 ≤ ((d : ℝ) / P.G) ^ 2 := pow_le_pow_left₀ hd0.le hd_le_dG 2
        calc ((d : ℝ) * P.L ^ 6) ^ 2 = P.L ^ 12 * (d : ℝ) ^ 2 := by ring
          _ ≤ P.L ^ 12 * ((d : ℝ) / P.G) ^ 2 := mul_le_mul_of_nonneg_left h1 (by positivity)
      have hprod : (P.β / 2) * (P.nFrame : ℝ) * (121 * P.D ^ 2) * (16384 * ((d : ℝ) + 1) ^ 3) ≤
          10 ^ 10 * (P.L ^ 15 * ((d : ℝ) / P.G) ^ 6) := by
        have hβn2 : (P.β / 2) * (P.nFrame : ℝ) ≤ 50 * P.L ^ 3 * ((d : ℝ) / P.G) := by linarith only [hβn_le]
        calc _ ≤ (50 * P.L ^ 3 * ((d : ℝ) / P.G)) * (121 * (P.L ^ 12 * ((d : ℝ) / P.G) ^ 2)) * (16384 * (8 * ((d : ℝ) / P.G) ^ 3)) :=
              mul_le_mul (mul_le_mul hβn2 (mul_le_mul_of_nonneg_left hD2 (by norm_num)) (by positivity) (by positivity))
                (mul_le_mul_of_nonneg_left hd3 (by norm_num)) (by positivity) (by positivity)
          _ = 792985600 * (P.L ^ 15 * ((d : ℝ) / P.G) ^ 6) := by ring
          _ ≤ 10 ^ 10 * (P.L ^ 15 * ((d : ℝ) / P.G) ^ 6) := mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
      calc (P.β / 2) * (P.nFrame : ℝ) * (121 * P.D ^ 2) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4))
          = ((P.β / 2) * (P.nFrame : ℝ) * (121 * P.D ^ 2) * (16384 * ((d : ℝ) + 1) ^ 3)) * Real.exp (-P.L ^ 2 / 4) := by ring
        _ ≤ 10 ^ 10 * (P.L ^ 15 * ((d : ℝ) / P.G) ^ 6 * Real.exp (-P.L ^ 2 / 4)) := by
            simpa [mul_assoc] using mul_le_mul_of_nonneg_right hprod (Real.exp_pos (-P.L ^ 2 / 4)).le
        _ ≤ 10 ^ 10 * (1 / 10 ^ 15) := mul_le_mul_of_nonneg_left (hkill_exp 15 6 (by omega) (by omega)) (by norm_num)
        _ ≤ 1 := by norm_num
    -- T6, T7, T8: net perturbation terms, each ≤ 1
    have hT6 : 40 * P.H0 * P.D * frameNetEps P ≤ 1 := by
      have hD_le : P.D ≤ P.L ^ 6 * ((d : ℝ) / P.G) := by
        unfold StageParams.D; rw [mul_comm]; exact mul_le_mul_of_nonneg_left hd_le_dG (pow_nonneg hL0.le 6)
      have h1 : 40 * P.H0 * P.D ≤ 40 * (P.L ^ 106 * ((d : ℝ) / P.G) ^ 11) := by
        unfold StageParams.H0
        calc 40 * (P.L ^ 100 * ((d : ℝ) / P.G) ^ 10) * P.D
            ≤ 40 * (P.L ^ 100 * ((d : ℝ) / P.G) ^ 10) * (P.L ^ 6 * ((d : ℝ) / P.G)) :=
              mul_le_mul_of_nonneg_left hD_le (by positivity)
          _ = 40 * (P.L ^ 106 * ((d : ℝ) / P.G) ^ 11) := by ring
      calc 40 * P.H0 * P.D * frameNetEps P
          ≤ 40 * (P.L ^ 106 * ((d : ℝ) / P.G) ^ 11 * frameNetEps P) := by
            simpa [mul_assoc] using mul_le_mul_of_nonneg_right h1 (frameNetEps_pos P).le
        _ ≤ 40 * (1 / 10 ^ 20) := mul_le_mul_of_nonneg_left (hkill_eps 106 11 (by omega) (by omega)) (by norm_num)
        _ ≤ 1 := by norm_num
    have hT7 : P.α * (P.nFrame : ℝ) * (2 * 10 ^ 6 / P.G) * (Real.sqrt (2 * P.H0) * frameNetEps P) ≤ 1 := by
      have h2G : 2 * 10 ^ 6 / P.G ≤ 2 * 10 ^ 6 * ((d : ℝ) / P.G) := by
        rw [show 2 * (10 : ℝ) ^ 6 / P.G = 2 * 10 ^ 6 * (1 / P.G) by ring]
        exact mul_le_mul_of_nonneg_left hinvG_le (by positivity)
      have h1 : P.α * (P.nFrame : ℝ) * (2 * 10 ^ 6 / P.G) * Real.sqrt (2 * P.H0) ≤
          8 * 10 ^ 8 * (P.L ^ 61 * ((d : ℝ) / P.G) ^ 8) := by
        calc _ ≤ (200 * P.L ^ 11 * ((d : ℝ) / P.G) ^ 2) * (2 * 10 ^ 6 * ((d : ℝ) / P.G)) * (2 * P.L ^ 50 * ((d : ℝ) / P.G) ^ 5) :=
              mul_le_mul (mul_le_mul hαn_le h2G (by positivity) (by positivity)) hsqrtH0 (Real.sqrt_nonneg _) (by positivity)
          _ = 8 * 10 ^ 8 * (P.L ^ 61 * ((d : ℝ) / P.G) ^ 8) := by ring
      calc P.α * (P.nFrame : ℝ) * (2 * 10 ^ 6 / P.G) * (Real.sqrt (2 * P.H0) * frameNetEps P)
          = (P.α * (P.nFrame : ℝ) * (2 * 10 ^ 6 / P.G) * Real.sqrt (2 * P.H0)) * frameNetEps P := by ring
        _ ≤ 8 * 10 ^ 8 * (P.L ^ 61 * ((d : ℝ) / P.G) ^ 8 * frameNetEps P) := by
            simpa [mul_assoc] using mul_le_mul_of_nonneg_right h1 (frameNetEps_pos P).le
        _ ≤ 8 * 10 ^ 8 * (1 / 10 ^ 20) := mul_le_mul_of_nonneg_left (hkill_eps 61 8 (by omega) (by omega)) (by positivity)
        _ ≤ 1 := by norm_num
    have hT8 : (P.β / 2) * (P.nFrame : ℝ) * (2 * 10 ^ 6 / P.G) * (22 * P.D) * (Real.sqrt (2 * P.H0) * frameNetEps P) ≤ 1 := by
      have h2G : 2 * 10 ^ 6 / P.G ≤ 2 * 10 ^ 6 * ((d : ℝ) / P.G) := by
        rw [show 2 * (10 : ℝ) ^ 6 / P.G = 2 * 10 ^ 6 * (1 / P.G) by ring]
        exact mul_le_mul_of_nonneg_left hinvG_le (by positivity)
      have hD_le : P.D ≤ P.L ^ 6 * ((d : ℝ) / P.G) := by
        unfold StageParams.D; rw [mul_comm]; exact mul_le_mul_of_nonneg_left hd_le_dG (pow_nonneg hL0.le 6)
      have hβn2 : (P.β / 2) * (P.nFrame : ℝ) ≤ 50 * P.L ^ 3 * ((d : ℝ) / P.G) := by linarith only [hβn_le]
      have h1 : (P.β / 2) * (P.nFrame : ℝ) * (2 * 10 ^ 6 / P.G) * (22 * P.D) * Real.sqrt (2 * P.H0) ≤
          5 * 10 ^ 9 * (P.L ^ 59 * ((d : ℝ) / P.G) ^ 8) := by
        calc _ ≤ (50 * P.L ^ 3 * ((d : ℝ) / P.G)) * (2 * 10 ^ 6 * ((d : ℝ) / P.G)) * (22 * (P.L ^ 6 * ((d : ℝ) / P.G))) *
                (2 * P.L ^ 50 * ((d : ℝ) / P.G) ^ 5) :=
              mul_le_mul (mul_le_mul (mul_le_mul hβn2 h2G (by positivity) (by positivity))
                (mul_le_mul_of_nonneg_left hD_le (by norm_num)) (by positivity) (by positivity))
                hsqrtH0 (Real.sqrt_nonneg _) (by positivity)
          _ = 44 * 10 ^ 8 * (P.L ^ 59 * ((d : ℝ) / P.G) ^ 8) := by ring
          _ ≤ 5 * 10 ^ 9 * (P.L ^ 59 * ((d : ℝ) / P.G) ^ 8) := mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
      calc (P.β / 2) * (P.nFrame : ℝ) * (2 * 10 ^ 6 / P.G) * (22 * P.D) * (Real.sqrt (2 * P.H0) * frameNetEps P)
          = ((P.β / 2) * (P.nFrame : ℝ) * (2 * 10 ^ 6 / P.G) * (22 * P.D) * Real.sqrt (2 * P.H0)) * frameNetEps P := by ring
        _ ≤ 5 * 10 ^ 9 * (P.L ^ 59 * ((d : ℝ) / P.G) ^ 8 * frameNetEps P) := by
            simpa [mul_assoc] using mul_le_mul_of_nonneg_right h1 (frameNetEps_pos P).le
        _ ≤ 5 * 10 ^ 9 * (1 / 10 ^ 20) := mul_le_mul_of_nonneg_left (hkill_eps 59 8 (by omega) (by omega)) (by positivity)
        _ ≤ 1 := by norm_num
    linarith only [hT1, hT2, hT3, hT4, hT5, hT6, hT7, hT8, hd2L4_ge1]
  exact ⟨hpart6a, hpart6b⟩

private lemma frameConc_scale_7 {d : ℕ} (P : StageParams d) (B : FrameScaleBase P) :
    let ε := frameNetEps P
    (P.nFrame + 1 : ℝ) ≤ Real.exp ((d : ℝ) * P.L) ∧
      (frameNumGates P : ℝ) ≤ Real.exp ((d : ℝ) * P.L) ∧
      (1 + 2 * (3 : ℝ) / ε) ^ d ≤ Real.exp (3 * (d : ℝ) * P.L) := by
  dsimp only
  have hd1 := P.d_ge_one; have hd0 := P.d_pos; have hL1 := P.L_ge_one; have hL0 := P.L_pos
  have hG0 := P.hG0
  have hL_ge := B.hL_ge; have hdG1 := B.hdG1; have hdG0 := B.hdG0
  have hlogL := B.hlogL; have hlog_dG_small := B.hlog_dG_small
  have hn_le_dG := B.hn_le_dG; have hunion_master := B.hunion_master
  clear B
  -- (7) Union-bound cardinality factors:
  have hpart7a : (P.nFrame + 1 : ℝ) ≤ Real.exp ((d : ℝ) * P.L) := by
    have h1 : (P.nFrame : ℝ) + 1 ≤ 30000 * P.L ^ 34 * ((d : ℝ) / P.G) ^ 3 := by
      have hge : (1 : ℝ) ≤ P.L ^ 34 * ((d : ℝ) / P.G) ^ 3 :=
        one_le_mul_of_one_le_of_one_le (one_le_pow₀ hL1) (one_le_pow₀ hdG1)
      linarith only [hn_le_dG, hge]
    have h2 : P.L ^ 34 * ((d : ℝ) / P.G) ^ 3 ≤ Real.exp P.L / 10 ^ 6 := by
      have hpow : P.L ^ 34 * ((d : ℝ) / P.G) ^ 3 ≤ P.L ^ 40 * ((d : ℝ) / P.G) ^ 10 :=
        mul_le_mul (pow_le_pow_right₀ hL1 (by omega)) (pow_le_pow_right₀ hdG1 (by omega)) (by positivity) (by positivity)
      have hmul := le_trans (mul_le_mul_of_nonneg_right hpow (Real.exp_pos (-P.L)).le) hunion_master
      have h3 := mul_le_mul_of_nonneg_right hmul (Real.exp_pos P.L).le
      rw [mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, mul_one] at h3
      linarith only [h3]
    have h3 : Real.exp P.L ≤ Real.exp ((d : ℝ) * P.L) :=
      Real.exp_le_exp.mpr (le_mul_of_one_le_left hL0.le hd1)
    have hexp_nn : 0 ≤ Real.exp P.L := (Real.exp_pos P.L).le
    linarith only [h1, h2, h3, hexp_nn]
  have hpart7b : (frameNumGates P : ℝ) ≤ Real.exp ((d : ℝ) * P.L) := by
    unfold frameNumGates
    have hceil : (Nat.ceil (400 * P.L) : ℝ) < 400 * P.L + 1 := Nat.ceil_lt_add_one (by positivity)
    have h1 : (Nat.ceil (400 * P.L) + 1 : ℝ) ≤ 401 * P.L := by linarith only [hceil, hL_ge]
    have h2 : 401 * P.L ≤ Real.exp P.L := by
      have hpow : P.L ≤ P.L ^ 40 * ((d : ℝ) / P.G) ^ 10 := by
        have hL40 : P.L ≤ P.L ^ 40 := by
          calc P.L = P.L ^ 1 := (pow_one _).symm
            _ ≤ P.L ^ 40 := pow_le_pow_right₀ hL1 (by norm_num)
        exact le_mul_of_one_le_right hL0.le (one_le_pow₀ hdG1) |>.trans (mul_le_mul_of_nonneg_right hL40 (by positivity))
      have hmul := le_trans (mul_le_mul_of_nonneg_right hpow (Real.exp_pos (-P.L)).le) hunion_master
      have h3 := mul_le_mul_of_nonneg_right hmul (Real.exp_pos P.L).le
      rw [mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, mul_one] at h3
      have hexp_nn : 0 ≤ Real.exp P.L := (Real.exp_pos P.L).le
      linarith only [h3, hexp_nn]
    have h3 : Real.exp P.L ≤ Real.exp ((d : ℝ) * P.L) :=
      Real.exp_le_exp.mpr (le_mul_of_one_le_left hL0.le hd1)
    push_cast; linarith only [h1, h2, h3]
  have hpart7c : (1 + 2 * (3 : ℝ) / frameNetEps P) ^ d ≤ Real.exp (3 * (d : ℝ) * P.L) := by
    have hinv_eps : 1 / frameNetEps P = ((d : ℝ) / P.G) ^ 40 * P.L ^ 250 := by
      unfold frameNetEps
      rw [one_div, zpow_neg, mul_inv, inv_inv, ← inv_pow, inv_div]; norm_cast
    have hbase : 1 + 2 * (3 : ℝ) / frameNetEps P ≤ 7 * ((d : ℝ) / P.G) ^ 40 * P.L ^ 250 := by
      have hge1 : (1 : ℝ) ≤ ((d : ℝ) / P.G) ^ 40 * P.L ^ 250 :=
        one_le_mul_of_one_le_of_one_le (one_le_pow₀ hdG1) (one_le_pow₀ hL1)
      have heq : 2 * (3 : ℝ) / frameNetEps P = 6 * (1 / frameNetEps P) := by ring
      rw [heq, hinv_eps]; linarith only [hge1]
    have hlog_base : Real.log (7 * ((d : ℝ) / P.G) ^ 40 * P.L ^ 250) ≤ 3 * P.L := by
      rw [Real.log_mul (by positivity) (by positivity), Real.log_mul (by norm_num) (by positivity),
        Real.log_pow, Real.log_pow]
      have hlog7 : Real.log 7 ≤ 7 := by
        have h := Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 7); linarith only [h]
      push_cast; linarith only [hlog7, hlog_dG_small, hlogL, hL_ge]
    have hbase_le_exp : 1 + 2 * (3 : ℝ) / frameNetEps P ≤ Real.exp (3 * P.L) := by
      calc 1 + 2 * (3 : ℝ) / frameNetEps P ≤ 7 * ((d : ℝ) / P.G) ^ 40 * P.L ^ 250 := hbase
        _ = Real.exp (Real.log (7 * ((d : ℝ) / P.G) ^ 40 * P.L ^ 250)) := (Real.exp_log (by positivity)).symm
        _ ≤ Real.exp (3 * P.L) := Real.exp_le_exp.mpr hlog_base
    calc (1 + 2 * (3 : ℝ) / frameNetEps P) ^ d
        ≤ (Real.exp (3 * P.L)) ^ d := pow_le_pow_left₀ (by have := frameNetEps_pos P; positivity) hbase_le_exp d
      _ = Real.exp (3 * (d : ℝ) * P.L) := by rw [← Real.exp_nat_mul]; congr 1; ring
  exact ⟨hpart7a, hpart7b, hpart7c⟩

/-- Useful `C₀`-uniform scale inequalities for Section 6.2 (`log L`, `nFrame`, `H0`, `netEps`, biases). -/
lemma frameConc_scale_bounds :
    ∃ C₀_sc : ℝ, 500000 ≤ C₀_sc ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_sc ≤ P.C₀ →
        let u := 400 * (d : ℝ) * P.L
        let ε := frameNetEps P
        (P.β * (4 * (640 * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u)) +
          P.β * (P.nFrame : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) ≤ 1 / 20) ∧
        (2 * (2 * P.H0) * ε ≤ (d : ℝ) / 100 ∧
          2 * ((d : ℝ) + P.β * (P.nFrame : ℝ) * (10 ^ 6 / P.G) * Real.sqrt (2 * P.H0)) * ε ≤ (d : ℝ) / 100) ∧
        (2 * P.H0 ≤ frameGateVal P (frameNumGates P - 1)) ∧
        (2 * (d : ℝ) + 2 * (P.β * (P.nFrame : ℝ) * (10 ^ 6 / P.G)) ^ 2 ≤ P.H0 / 2) ∧
        ((d : ℝ) * Real.log (2 * P.H0 / (d : ℝ)) +
          P.β ^ 2 * (P.nFrame : ℝ) * (6000 * (d : ℝ) ^ 2 * P.L ^ 6) +
          P.β * (4 * (640 * (d : ℝ) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u)) +
          P.β * (P.nFrame : ℝ) * (d : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) ≤
            200 * (d : ℝ) * P.L) ∧
        (Real.sqrt (2 * P.H0) * ε ≤ 1 ∧
          P.α ^ 2 * (P.nFrame : ℝ) * (22 * Real.sqrt d * P.L ^ 2) ^ 2 +
          P.α * (4 * (640 * (11 * P.D) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u)) +
          (P.β / 2) * (4 * (640 * (121 * P.D ^ 2) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u)) +
          P.α * (P.nFrame : ℝ) * (11 * P.D) * (1024 * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4)) +
          (P.β / 2) * (P.nFrame : ℝ) * (121 * P.D ^ 2) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) +
          40 * P.H0 * P.D * ε +
          P.α * (P.nFrame : ℝ) * (2 * 10 ^ 6 / P.G) * (Real.sqrt (2 * P.H0) * ε) +
          (P.β / 2) * (P.nFrame : ℝ) * (2 * 10 ^ 6 / P.G) * (22 * P.D) * (Real.sqrt (2 * P.H0) * ε) ≤
            10 ^ 6 * (d : ℝ) ^ 2 * P.L ^ 4) ∧
        ((P.nFrame + 1 : ℝ) ≤ Real.exp ((d : ℝ) * P.L) ∧
          (frameNumGates P : ℝ) ≤ Real.exp ((d : ℝ) * P.L) ∧
          (1 + 2 * (3 : ℝ) / ε) ^ d ≤ Real.exp (3 * (d : ℝ) * P.L)) := by
  obtain ⟨C₀_sc, hC, hbase⟩ := frameConc_scale_base
  refine ⟨C₀_sc, hC, fun {d} P hC₀ => ?_⟩
  have B := hbase P hC₀
  have ⟨h1, h2, h3, h4, h5⟩ := frameConc_scale_1to5 P B
  exact ⟨h1, h2, h3, h4, h5, frameConc_scale_6 P B, frameConc_scale_7 P B⟩

set_option maxHeartbeats 400000 in
/-- **Deterministic Net-to-Continuous Deduction**: if all 4 finite families of Bernstein bounds hold
on a `frameNetEps P`-net `N_sphere` of the unit sphere and a `frameNetEps P`-net `N_ball` of the
radius-3 ball, then `FrameGoodEvent P f τ` holds uniformly for ALL vectors and ALL prefixes! -/
lemma frameGoodEvent_of_net_events :
    ∃ C₀_det : ℝ, 500000 ≤ C₀_det ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_det ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ (N_sphere N_ball : Finset (EuclideanSpace ℝ (Fin d))),
            (∀ v₀ ∈ N_sphere, ‖v₀‖ = 1) →
            (∀ v : EuclideanSpace ℝ (Fin d), ‖v‖ = 1 → ∃ v₀ ∈ N_sphere, ‖v - v₀‖ ≤ frameNetEps P) →
            (∀ v₀ ∈ N_ball, ‖v₀‖ ≤ 3) →
            (∀ v : EuclideanSpace ℝ (Fin d), ‖v‖ ≤ 3 → ∃ v₀ ∈ N_ball, ‖v - v₀‖ ≤ frameNetEps P) →
            ∀ τ : Transcript d P.nFrame,
              let u := 400 * (d : ℝ) * P.L
              -- (A) Quad-gate events on `Fin (n+1) × Fin (numGates) × N_sphere`
              (∀ (j : Fin (P.nFrame + 1)) (r : Fin (frameNumGates P)), ∀ v₀ ∈ N_sphere,
                |∑ m : Fin P.nFrame,
                  let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
                  (quadGateObs P j (frameGateVal P r.1) v₀ sm (τ m).1 (τ m).2 -
                    frameStepCondMean P f (quadGateObs P j (frameGateVal P r.1) v₀) sm)| ≤
                  4 * (640 * frameGateVal P r.1 * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u)) →
              -- (B) Trace events on `Fin (n+1)`
              (∀ j : Fin (P.nFrame + 1),
                |∑ m : Fin P.nFrame,
                  let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
                  (traceGateObs P j sm (τ m).1 (τ m).2 - frameStepCondMean P f (traceGateObs P j) sm)| ≤
                  4 * (640 * (d : ℝ) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u)) →
              -- (C) Depth linear events on `Fin (n+1) × N_ball`
              (∀ j : Fin (P.nFrame + 1), ∀ v₀ ∈ N_ball,
                |∑ m : Fin P.nFrame,
                  let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
                  (depthLinObs P j v₀ sm (τ m).1 (τ m).2 - frameStepCondMean P f (depthLinObs P j v₀) sm)| ≤
                  4 * (640 * (11 * P.D) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u)) →
              -- (D) Depth quadratic events on `Fin (n+1) × N_ball`
              (∀ j : Fin (P.nFrame + 1), ∀ v₀ ∈ N_ball,
                |∑ m : Fin P.nFrame,
                  let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
                  (depthQuadObs P j v₀ sm (τ m).1 (τ m).2 - frameStepCondMean P f (depthQuadObs P j v₀) sm)| ≤
                  4 * (640 * (121 * P.D ^ 2) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u)) →
              FrameGoodEvent P f τ := by
  obtain ⟨C₀_sc, hC_sc, hsc⟩ := frameConc_scale_bounds
  obtain ⟨C₀_pd, _, hpd_all⟩ := trajQ_posDef_bounds
  obtain ⟨C₀_mu, _, hmu_all⟩ := trajMu_norm_le_five_D
  obtain ⟨C₀_mid, _, hmid_all⟩ := midMat_opNorm_le
  obtain ⟨C₀_tr, _, htr_all⟩ := trace_sum_le_of_noise
  obtain ⟨C₀_phi, _, hphi_all⟩ := phi_diff_le_of_noise
  let C₀_det : ℝ := max C₀_sc (max C₀_pd (max C₀_mu (max C₀_mid (max C₀_tr C₀_phi))))
  refine ⟨C₀_det, le_trans hC_sc (le_max_left _ _),
    fun {d} P hC₀ {f} hf N_sphere N_ball hNs_unit hNs_cov _hNb_rad hNb_cov τ hA hB hC hD => ?_⟩
  have hC_sc' : C₀_sc ≤ P.C₀ := le_trans (le_max_left _ _) hC₀
  have hC_pd' : C₀_pd ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hC₀
  have hC_mu' : C₀_mu ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_trans (le_max_right _ _) (le_max_right _ _))) hC₀
  have hC_mid' : C₀_mid ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_trans (le_max_right _ _) (le_trans (le_max_right _ _) (le_max_right _ _)))) hC₀
  have hC_tr' : C₀_tr ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_trans (le_max_right _ _) (le_trans (le_max_right _ _) (le_trans (le_max_right _ _) (le_max_right _ _))))) hC₀
  have hC_phi' : C₀_phi ≤ P.C₀ := le_trans (le_trans (le_max_right _ _) (le_trans (le_max_right _ _) (le_trans (le_max_right _ _) (le_trans (le_max_right _ _) (le_max_right _ _))))) hC₀
  have hL2 : 2 ≤ P.L := le_trans (by norm_num : (2 : ℝ) ≤ 500000) (le_trans (le_trans hC_sc hC_sc') P.L_ge_C0)
  have ⟨hS1, ⟨hS2a, hS2b⟩, hS3, hS4, hS5, ⟨hS6a, hS6b⟩, _⟩ := hsc P hC_sc'
  clear hsc
  -- Step 1: Uniform quadratic-form error `|⟪v, Q_j v⟫ - ⟪v, midMat_j v⟫| ≤ (1/8) max_{i ≤ j} ⟪v, Q_i v⟫` for ALL unit `v` and ALL `j`!
  have hquad_unif : ∀ (j : Fin (P.nFrame + 1)) (v : EuclideanSpace ℝ (Fin d)), ‖v‖ = 1 →
      ∃ M : ℝ, (∀ i : Fin (P.nFrame + 1), i.1 ≤ j.1 → inner ℝ v (matApply (trajQ P τ i) v) ≤ M) ∧
        (∃ i₀ : Fin (P.nFrame + 1), i₀.1 ≤ j.1 ∧ inner ℝ v (matApply (trajQ P τ i₀) v) = M) ∧
        (d : ℝ) ≤ M ∧
        |inner ℝ v (matApply (trajQ P τ j) v) - inner ℝ v (matApply (midMat P f τ j) v)| ≤ (1 / 8 : ℝ) * M := by
    intro j v hv1
    let S_idx : Finset (Fin (P.nFrame + 1)) := Finset.univ.filter fun i => i.1 ≤ j.1
    have hS_ne : S_idx.Nonempty := ⟨⟨0, Nat.succ_pos _⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, Nat.zero_le _⟩⟩
    obtain ⟨i₀, hi₀_mem, hi₀_max⟩ := Finset.exists_max_image S_idx (fun i => inner ℝ v (matApply (trajQ P τ i) v)) hS_ne
    set M := inner ℝ v (matApply (trajQ P τ i₀) v)
    have hM_ge : ∀ i : Fin (P.nFrame + 1), i.1 ≤ j.1 → inner ℝ v (matApply (trajQ P τ i) v) ≤ M :=
      fun i hi => hi₀_max i (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hi⟩)
    have hM_d : (d : ℝ) ≤ M := by
      have h0 := hM_ge ⟨0, Nat.succ_pos _⟩ (Nat.zero_le _)
      rw [trajQ_zero, matApply_mat_smul, matApply_one, inner_smul_right, real_inner_self_eq_norm_sq, hv1] at h0
      linarith
    -- Pick nearest net point `v₀ ∈ N_sphere`:
    obtain ⟨v₀, hv₀_mem, hv₀_dist⟩ := hNs_cov v hv1
    have hv₀_1 : ‖v₀‖ = 1 := hNs_unit v₀ hv₀_mem
    -- Quadratic-form Lipschitz perturbation helper for any symmetric matrix `A`:
    have hquad_lip : ∀ {A : Matrix (Fin d) (Fin d) ℝ}, A.IsHermitian →
        |inner ℝ v (matApply A v) - inner ℝ v₀ (matApply A v₀)| ≤ 2 * matOpNorm A * frameNetEps P := fun {A} hAH => by
      have hAT : Aᵀ = A := by ext r c; have := congrFun (congrFun hAH r) c; simpa [Matrix.conjTranspose_apply, star_trivial] using this
      have hdiff : inner ℝ v (matApply A v) - inner ℝ v₀ (matApply A v₀) =
          inner ℝ (v - v₀) (matApply A v) + inner ℝ (matApply A v₀) (v - v₀) := by
        rw [inner_sub_left, inner_sub_right]
        have hsym : inner ℝ v₀ (matApply A v) = inner ℝ (matApply A v₀) v := by
          rw [inner_matApply_transpose A, hAT]
        have hsym2 : inner ℝ (matApply A v₀) v₀ = inner ℝ v₀ (matApply A v₀) := real_inner_comm _ _
        linarith
      rw [hdiff]
      calc |inner ℝ (v - v₀) (matApply A v) + inner ℝ (matApply A v₀) (v - v₀)|
          ≤ |inner ℝ (v - v₀) (matApply A v)| + |inner ℝ (matApply A v₀) (v - v₀)| := abs_add_le _ _
        _ ≤ ‖v - v₀‖ * ‖matApply A v‖ + ‖matApply A v₀‖ * ‖v - v₀‖ :=
            add_le_add (abs_real_inner_le_norm _ _) (abs_real_inner_le_norm _ _)
        _ ≤ frameNetEps P * (matOpNorm A * 1) + (matOpNorm A * 1) * frameNetEps P :=
            add_le_add
              (mul_le_mul hv₀_dist (by rw [← hv1]; exact norm_matApply_le A v) (norm_nonneg _) (frameNetEps_pos P).le)
              (mul_le_mul (by rw [← hv₀_1]; exact norm_matApply_le A v₀) hv₀_dist (norm_nonneg _) (by have := matOpNorm_nonneg A; positivity))
        _ = 2 * matOpNorm A * frameNetEps P := by ring
    -- Bound `M₀ := max_{i ≤ j} ⟪v₀, Q_i v₀⟫`:
    obtain ⟨i₁, hi₁_mem, hi₁_max⟩ := Finset.exists_max_image S_idx (fun i => inner ℝ v₀ (matApply (trajQ P τ i) v₀)) hS_ne
    set M₀ := inner ℝ v₀ (matApply (trajQ P τ i₁) v₀)
    have hM₀_ge : ∀ i : Fin (P.nFrame + 1), i.1 ≤ j.1 → inner ℝ v₀ (matApply (trajQ P τ i) v₀) ≤ M₀ :=
      fun i hi => hi₁_max i (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hi⟩)
    have hM₀_d : (d : ℝ) ≤ M₀ := by
      have h0 := hM₀_ge ⟨0, Nat.succ_pos _⟩ (Nat.zero_le _)
      rw [trajQ_zero, matApply_mat_smul, matApply_one, inner_smul_right, real_inner_self_eq_norm_sq, hv₀_1] at h0
      linarith
    have hQ_op : ∀ i : Fin (P.nFrame + 1), matOpNorm (trajQ P τ i) ≤ 2 * P.H0 := fun i => by
      have ⟨hQpd, _, hQhi, _⟩ := hpd_all P hC_pd' τ i
      exact matOpNorm_le_of_posSemidef_matLe hQpd.posSemidef (by have := P.H0_pos; positivity) hQhi
    have hM₀_le_2H0 : M₀ ≤ 2 * P.H0 := by
      have ⟨hQpd, _, hQhi, _⟩ := hpd_all P hC_pd' τ i₁
      have h := (matLe_iff_quad hQpd.1 (isHermitian_smul_real _ Matrix.isHermitian_one)).mp hQhi v₀
      rw [matApply_mat_smul, matApply_one, inner_smul_right, real_inner_self_eq_norm_sq, hv₀_1] at h
      linarith
    have hM₀_close : M₀ ≤ M + (d : ℝ) / 100 := by
      have hi₁_le : i₁.1 ≤ j.1 := (Finset.mem_filter.mp hi₁_mem).2
      have h1 := hquad_lip (hpd_all P hC_pd' τ i₁).1.1
      have h2 : 2 * matOpNorm (trajQ P τ i₁) * frameNetEps P ≤ (d : ℝ) / 100 :=
        le_trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hQ_op i₁) (by norm_num)) (frameNetEps_pos P).le) hS2a
      have h3 := (abs_le.mp (le_trans h1 h2)).1
      have h4 := hM_ge i₁ hi₁_le
      linarith
    -- Pick smallest dyadic gate `r < frameNumGates P` with `M₀ ≤ 2^r * d`:
    have hex_r : ∃ r : ℕ, r < frameNumGates P ∧ M₀ ≤ frameGateVal P r :=
      ⟨frameNumGates P - 1, Nat.sub_lt (by unfold frameNumGates; omega) Nat.one_pos, le_trans hM₀_le_2H0 hS3⟩
    classical
    let r := Nat.find hex_r
    have hr_spec := Nat.find_spec hex_r
    have hr_lt : r < frameNumGates P := hr_spec.1
    have hM₀_le_a : M₀ ≤ frameGateVal P r := hr_spec.2
    have ha_le_2M₀ : frameGateVal P r ≤ 2 * M₀ := by
      by_cases hr0 : r = 0
      · rw [hr0]; unfold frameGateVal; simp; linarith
      · have hprev_not := Nat.find_min hex_r (show r - 1 < r by omega)
        have hprev_gt : frameGateVal P (r - 1) < M₀ := by
          by_contra hle; push Not at hle
          exact hprev_not ⟨by omega, hle⟩
        have h2 : frameGateVal P r = 2 * frameGateVal P (r - 1) := by
          unfold frameGateVal
          have : r = (r - 1) + 1 := by omega
          conv_lhs => rw [this, pow_succ]
          ring
        linarith
    -- Apply `quad_diff_le_of_gate` at `(j, r, v₀)` and Event (A)!
    have hq_v0 := quad_diff_le_of_gate P hf hL2 τ j (frameGateVal_pos P r) hv₀_1
      (fun i hi => le_trans (hM₀_ge i hi) hM₀_le_a)
    have hA_inst := hA j ⟨r, hr_lt⟩ v₀ hv₀_mem
    have hdiff_v0 : |inner ℝ v₀ (matApply (trajQ P τ j) v₀) - inner ℝ v₀ (matApply (midMat P f τ j) v₀)| ≤
        (1 / 20 : ℝ) * frameGateVal P r := by
      have hfac : P.β * (4 * (640 * frameGateVal P r * P.L) *
            (Real.sqrt ((P.nFrame : ℝ) * (400 * (d : ℝ) * P.L)) + 400 * (d : ℝ) * P.L)) +
          P.β * (P.nFrame : ℝ) * frameGateVal P r * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) =
          frameGateVal P r * (P.β * (4 * (640 * P.L) * (Real.sqrt ((P.nFrame : ℝ) * (400 * (d : ℝ) * P.L)) + 400 * (d : ℝ) * P.L)) +
            P.β * (P.nFrame : ℝ) * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4))) := by ring
      calc |inner ℝ v₀ (matApply (trajQ P τ j) v₀) - inner ℝ v₀ (matApply (midMat P f τ j) v₀)|
          ≤ P.β * (4 * (640 * frameGateVal P r * P.L) *
              (Real.sqrt ((P.nFrame : ℝ) * (400 * (d : ℝ) * P.L)) + 400 * (d : ℝ) * P.L)) +
            P.β * (P.nFrame : ℝ) * frameGateVal P r * (16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) := by
              linarith [mul_le_mul_of_nonneg_left hA_inst P.β_pos.le]
        _ = frameGateVal P r * _ := hfac
        _ ≤ frameGateVal P r * (1 / 20) := mul_le_mul_of_nonneg_left hS1 (frameGateVal_pos P r).le
        _ = (1 / 20 : ℝ) * frameGateVal P r := by ring
    -- Lift from `v₀` to `v` via `hquad_lip` on `trajQ j` and `midMat j`:
    have hmid_H : (midMat P f τ j).IsHermitian := by
      have hmono := midMat_mono P hf τ (i := ⟨0, Nat.succ_pos _⟩) (j := j) (Nat.zero_le j.1)
      have h0 : midMat P f τ ⟨0, Nat.succ_pos _⟩ = (d : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ) := by unfold midMat; simp
      rw [h0] at hmono
      have heq : midMat P f τ j = (d : ℝ) • 1 + (midMat P f τ j - (d : ℝ) • 1) := by abel
      rw [heq]; exact ((Matrix.PosSemidef.one.smul P.d_pos.le).add hmono).1
    have hpert_Q : |inner ℝ v (matApply (trajQ P τ j) v) - inner ℝ v₀ (matApply (trajQ P τ j) v₀)| ≤ (d : ℝ) / 100 :=
      le_trans (hquad_lip (hpd_all P hC_pd' τ j).1.1)
        (le_trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hQ_op j) (by norm_num)) (frameNetEps_pos P).le) hS2a)
    have hpert_M : |inner ℝ v (matApply (midMat P f τ j) v) - inner ℝ v₀ (matApply (midMat P f τ j) v₀)| ≤ (d : ℝ) / 100 :=
      le_trans (hquad_lip hmid_H)
        (le_trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hmid_all P hC_mid' hf τ j) (by norm_num)) (frameNetEps_pos P).le) hS2b)
    have htri : |inner ℝ v (matApply (trajQ P τ j) v) - inner ℝ v (matApply (midMat P f τ j) v)| ≤
        |inner ℝ v (matApply (trajQ P τ j) v) - inner ℝ v₀ (matApply (trajQ P τ j) v₀)| +
        |inner ℝ v₀ (matApply (trajQ P τ j) v₀) - inner ℝ v₀ (matApply (midMat P f τ j) v₀)| +
        |inner ℝ v (matApply (midMat P f τ j) v) - inner ℝ v₀ (matApply (midMat P f τ j) v₀)| := by
      set a1 := inner ℝ v (matApply (trajQ P τ j) v) - inner ℝ v₀ (matApply (trajQ P τ j) v₀)
      set a2 := inner ℝ v₀ (matApply (trajQ P τ j) v₀) - inner ℝ v₀ (matApply (midMat P f τ j) v₀)
      set a3 := inner ℝ v (matApply (midMat P f τ j) v) - inner ℝ v₀ (matApply (midMat P f τ j) v₀)
      have heq : inner ℝ v (matApply (trajQ P τ j) v) - inner ℝ v (matApply (midMat P f τ j) v) = (a1 + a2) - a3 := by
        dsimp only [a1, a2, a3]; ring
      rw [heq]
      linarith [abs_sub (a1 + a2) a3, abs_add_le a1 a2]
    refine ⟨M, hM_ge, ⟨i₀, (Finset.mem_filter.mp hi₀_mem).2, rfl⟩, hM_d, ?_⟩
    linarith
  -- Step 2: Deduce all 5 matrix inequalities + trace + depth for every prefix `j : Fin (P.nFrame + 1)`!
  intro j
  have hQ_H : ∀ i : Fin (P.nFrame + 1), (trajQ P τ i).IsHermitian := fun i => (hpd_all P hC_pd' τ i).1.1
  have hmid_H : (midMat P f τ j).IsHermitian := by
    have hmono := midMat_mono P hf τ (i := ⟨0, Nat.succ_pos _⟩) (j := j) (Nat.zero_le j.1)
    have h0 : midMat P f τ ⟨0, Nat.succ_pos _⟩ = (d : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ) := by unfold midMat; simp
    rw [h0] at hmono
    have heq : midMat P f τ j = (d : ℝ) • 1 + (midMat P f τ j - (d : ℝ) • 1) := by abel
    rw [heq]; exact ((Matrix.PosSemidef.one.smul P.d_pos.le).add hmono).1
  -- Key unit-vector comparison at prefix `j` (simultaneously proves 1, 2, 3, 4, 5 for unit `v`!):
  have hunit_props : ∀ v : EuclideanSpace ℝ (Fin d), ‖v‖ = 1 →
      (∀ i : Fin (P.nFrame + 1), i.1 ≤ j.1 → inner ℝ v (matApply (trajQ P τ i) v) ≤ 2 * inner ℝ v (matApply (trajQ P τ j) v)) ∧
      (1 / 2 : ℝ) * inner ℝ v (matApply (trajQ P τ j) v) ≤ inner ℝ v (matApply (midMat P f τ j) v) ∧
      inner ℝ v (matApply (midMat P f τ j) v) ≤ 2 * inner ℝ v (matApply (trajQ P τ j) v) ∧
      (3 / 4 : ℝ) * (d : ℝ) ≤ inner ℝ v (matApply (trajQ P τ j) v) ∧
      inner ℝ v (matApply (trajQ P τ j) v) ≤ P.H0 / 2 := fun v hv1 => by
    obtain ⟨M, hM_ge, ⟨i₀, hi₀_le, hi₀_eq⟩, hM_d, herr_j⟩ := hquad_unif j v hv1
    obtain ⟨M_i0, hMi0_ge, ⟨k₀, hk₀_le, hk₀_eq⟩, _, herr_i0⟩ := hquad_unif i₀ v hv1
    have hMi0_le_M : M_i0 ≤ M := by rw [← hk₀_eq]; exact hM_ge k₀ (le_trans hk₀_le hi₀_le)
    have hmid_i0_lb : (7 / 8 : ℝ) * M ≤ inner ℝ v (matApply (midMat P f τ i₀) v) := by
      have h1 := (abs_le.mp herr_i0).2
      rw [hi₀_eq] at h1; linarith
    have hmid_mono : inner ℝ v (matApply (midMat P f τ i₀) v) ≤ inner ℝ v (matApply (midMat P f τ j) v) := by
      have hmid_i0_H : (midMat P f τ i₀).IsHermitian := by
        have hm := midMat_mono P hf τ (i := ⟨0, Nat.succ_pos _⟩) (j := i₀) (Nat.zero_le i₀.1)
        have h0 : midMat P f τ ⟨0, Nat.succ_pos _⟩ = (d : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ) := by unfold midMat; simp
        rw [h0] at hm
        have heq : midMat P f τ i₀ = (d : ℝ) • 1 + (midMat P f τ i₀ - (d : ℝ) • 1) := by abel
        rw [heq]; exact ((Matrix.PosSemidef.one.smul P.d_pos.le).add hm).1
      exact (matLe_iff_quad hmid_i0_H hmid_H).mp (midMat_mono P hf τ hi₀_le) v
    have hqj_lb : (3 / 4 : ℝ) * M ≤ inner ℝ v (matApply (trajQ P τ j) v) := by
      have h1 := (abs_le.mp herr_j).1; linarith
    -- No upper precision stop via `trueM_quad_S_le` at `i₀`!
    have hmid_i0_ub : inner ℝ v (matApply (midMat P f τ i₀) v) ≤ (d : ℝ) + P.β * (P.nFrame : ℝ) * (10 ^ 6 / P.G) * Real.sqrt M := by
      unfold midMat
      rw [matApply_mat_add, matApply_mat_smul, matApply_one, matApply_mat_smul, inner_add_right,
        inner_smul_right, inner_smul_right, real_inner_self_eq_norm_sq, hv1, one_pow, mul_one]
      have hlin : ∀ (s : Finset (Fin P.nFrame)) (F : Fin P.nFrame → Matrix (Fin d) (Fin d) ℝ),
          inner ℝ v (matApply (∑ t ∈ s, F t) v) = ∑ t ∈ s, inner ℝ v (matApply (F t) v) := fun s F => by
        classical
        induction s using Finset.induction_on with
        | empty => simp [matApply_zero_mat]
        | insert a s ha ih => rw [Finset.sum_insert ha, Finset.sum_insert ha, matApply_mat_add, inner_add_right, ih]
      rw [hlin]
      have hsum_le : (∑ t : Fin P.nFrame, inner ℝ v (matApply (if t.1 < i₀.1 then
            trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * trueM P f τ t * trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ else 0) v)) ≤
          (P.nFrame : ℝ) * ((10 ^ 6 / P.G) * Real.sqrt M) := by
        calc _ ≤ ∑ _t : Fin P.nFrame, ((10 ^ 6 / P.G) * Real.sqrt M) := by
              refine Finset.sum_le_sum fun t _ => ?_
              split_ifs with ht
              · have ⟨_, hle⟩ := trueM_quad_S_le P hf τ t v
                rw [hv1, mul_one] at hle
                have ⟨hQpd_t, hS_eq_t, _, _⟩ := hpd_all P hC_pd' τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩
                have hST_t : (matSqrt (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩))ᵀ = matSqrt (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) := by
                  ext r c
                  have := congrFun (congrFun (matSqrt_isHermitian (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)) r) c
                  simpa [Matrix.conjTranspose_apply, star_trivial] using this
                have hSv_sq : ‖matApply (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) v‖ ^ 2 = inner ℝ v (matApply (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) v) := by
                  calc ‖matApply (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) v‖ ^ 2
                      = inner ℝ (matApply (matSqrt (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)) v)
                          (matApply (matSqrt (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)) v) := by
                        rw [hS_eq_t, real_inner_self_eq_norm_sq]
                    _ = inner ℝ v (matApply (matSqrt (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) *
                          matSqrt (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)) v) := by
                        rw [matApply_mul, inner_matApply_transpose (matSqrt (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)), hST_t, real_inner_comm]
                    _ = inner ℝ v (matApply (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) v) := by
                        rw [matSqrt_mul_self hQpd_t.posSemidef]
                have hSv_le : ‖matApply (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) v‖ ≤ Real.sqrt M := by
                  calc _ = Real.sqrt (‖matApply (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩) v‖ ^ 2) := (Real.sqrt_sq (norm_nonneg _)).symm
                    _ ≤ Real.sqrt M := Real.sqrt_le_sqrt (by rw [hSv_sq]; exact hM_ge ⟨t.1, Nat.lt_succ_of_lt t.2⟩ (le_trans (Nat.le_of_lt ht) hi₀_le))
                exact le_trans hle (mul_le_mul_of_nonneg_left hSv_le (by have := P.hG0; positivity))
              · rw [matApply_zero_mat, inner_zero_right]; have := P.hG0; positivity
          _ = _ := by simp
      have := mul_le_mul_of_nonneg_left hsum_le P.β_pos.le; linarith
    have hM_le_H0 : M ≤ P.H0 / 2 := by
      set c := P.β * (P.nFrame : ℝ) * (10 ^ 6 / P.G)
      have hM_nn : 0 ≤ M := le_trans P.d_pos.le hM_d
      have ham : c * Real.sqrt M ≤ c ^ 2 + M / 4 := by
        have hsq : 0 ≤ (c - Real.sqrt M / 2) ^ 2 := sq_nonneg _
        have hmsq : Real.sqrt M ^ 2 = M := Real.sq_sqrt hM_nn
        have hexp : (c - Real.sqrt M / 2) ^ 2 = c ^ 2 - c * Real.sqrt M + Real.sqrt M ^ 2 / 4 := by ring
        rw [hmsq] at hexp
        linarith
      linarith
    have hqj_le_M : inner ℝ v (matApply (trajQ P τ j) v) ≤ M := hM_ge j le_rfl
    have hmid_lb := (abs_le.mp herr_j).2
    have hmid_ub := (abs_le.mp herr_j).1
    refine ⟨fun i hi => by have := hM_ge i hi; linarith, by linarith, by linarith, by linarith, by linarith⟩
  -- Helper: lift unit-vector quadratic inequality to arbitrary `v : EuclideanSpace ℝ (Fin d)` by homogeneity!
  have hlift : ∀ {A B : Matrix (Fin d) (Fin d) ℝ}, A.IsHermitian → B.IsHermitian →
      (∀ u : EuclideanSpace ℝ (Fin d), ‖u‖ = 1 → inner ℝ u (matApply A u) ≤ inner ℝ u (matApply B u)) →
      MatLe A B := fun {A B} hA hB hu => by
    rw [matLe_iff_quad hA hB]
    intro v
    by_cases hv0 : v = 0
    · subst hv0; simp [inner_zero_left]
    · set u := unitDir v
      have hu1 : ‖u‖ = 1 := norm_unitDir_eq_one hv0
      have hv_eq : v = ‖v‖ • u := by
        dsimp only [u, unitDir]
        have hne : ‖v‖ ≠ 0 := norm_ne_zero_iff.mpr hv0
        simp only [hne, ↓reduceIte, smul_smul, mul_inv_cancel₀ hne, one_smul]
      have hsc : ∀ M : Matrix (Fin d) (Fin d) ℝ, inner ℝ v (matApply M v) = ‖v‖ ^ 2 * inner ℝ u (matApply M u) := fun M => by
        conv_lhs => rw [hv_eq]
        rw [matApply_smul, inner_smul_left, inner_smul_right]; simp only [conj_trivial]; ring
      rw [hsc, hsc]
      exact mul_le_mul_of_nonneg_left (hu u hu1) (sq_nonneg _)
  refine ⟨fun i hi => hlift (hQ_H i) (isHermitian_smul_real _ (hQ_H j)) fun u hu1 => by
      rw [matApply_mat_smul, inner_smul_right]; exact (hunit_props u hu1).1 i hi,
    hlift (isHermitian_smul_real _ (hQ_H j)) hmid_H fun u hu1 => by
      rw [matApply_mat_smul, inner_smul_right]; exact (hunit_props u hu1).2.1,
    hlift hmid_H (isHermitian_smul_real _ (hQ_H j)) fun u hu1 => by
      rw [matApply_mat_smul, inner_smul_right]; exact (hunit_props u hu1).2.2.1,
    hlift (isHermitian_smul_real _ Matrix.isHermitian_one) (hQ_H j) fun u hu1 => by
      rw [matApply_mat_smul, matApply_one, inner_smul_right, real_inner_self_eq_norm_sq, hu1, one_pow, mul_one]
      exact (hunit_props u hu1).2.2.2.1,
    hlift (hQ_H j) (isHermitian_smul_real _ Matrix.isHermitian_one) fun u hu1 => by
      rw [matApply_mat_smul, matApply_one, inner_smul_right, real_inner_self_eq_norm_sq, hu1, one_pow, mul_one]
      exact (hunit_props u hu1).2.2.2.2,
    ?_, ?_⟩
  · -- Trace bound (`eq:matrix` line 3) from `trace_sum_le_of_noise` + Event (B) + `hS5`:
    have htr := htr_all P hC_tr' hf τ j
    have hB_inst := hB j
    have := mul_le_mul_of_nonneg_left hB_inst P.β_pos.le
    linarith
  · -- Depth-potential expansion (`eq:depth`) for ALL `‖v‖ ≤ 3` with `∀ t < j, ‖x_t(v)‖ ≤ 10 D`:
    intro v hv3 hxv_bd
    obtain ⟨v₀, hv₀_mem, hv₀_dist⟩ := hNb_cov v hv3
    have hS_op : ∀ i : Fin (P.nFrame + 1), matOpNorm (trajS P τ i) ≤ Real.sqrt (2 * P.H0) := fun i => by
      have ⟨hQpd, hS_eq, hQhi, _⟩ := hpd_all P hC_pd' τ i
      rw [hS_eq]
      exact le_trans (matOpNorm_matSqrt_le hQpd.posSemidef)
        (Real.sqrt_le_sqrt (matOpNorm_le_of_posSemidef_matLe hQpd.posSemidef (by have := P.H0_pos; positivity) hQhi))
    have hx_diff : ∀ i : Fin (P.nFrame + 1), ‖trajX P τ i v - trajX P τ i v₀‖ ≤ Real.sqrt (2 * P.H0) * frameNetEps P := fun i => by
      unfold trajX
      have hneg : matApply (trajS P τ i) (-(v - v₀)) = -matApply (trajS P τ i) (v - v₀) := by
        rw [← neg_one_smul ℝ (v - v₀), matApply_smul, neg_one_smul]
      rw [← matApply_sub, show (trajMu P τ i - v) - (trajMu P τ i - v₀) = -(v - v₀) by abel, hneg, norm_neg]
      exact le_trans (norm_matApply_le _ _) (mul_le_mul (hS_op i) hv₀_dist (norm_nonneg _) (Real.sqrt_nonneg _))
    have hD_ge1 : (1 : ℝ) ≤ P.D := by
      unfold StageParams.D
      exact one_le_mul_of_one_le_of_one_le P.d_ge_one (one_le_pow₀ P.L_ge_one)
    have hgate_v0 : ∀ t : Fin P.nFrame, t.1 < j.1 → ‖trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀‖ ≤ 11 * P.D := fun t ht => by
      have h1 := hxv_bd t ht
      have h2 := hx_diff ⟨t.1, Nat.lt_succ_of_lt t.2⟩
      have h3 : ‖trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀‖ ≤
          ‖trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v‖ + ‖trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v - trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀‖ := by
        have := norm_sub_le (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v - trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀)
        simpa [sub_sub_cancel] using this
      linarith
    have hphi_v0 := hphi_all P hC_phi' hf τ j v₀ hgate_v0
    have hC_inst := hC j v₀ hv₀_mem
    have hD_inst := hD j v₀ hv₀_mem
    -- Bound net perturbation `|Phi_i(v) - Phi_i(v₀)| ≤ 20 H_0 D ε` for `i = j` and `i = 0`:
    have hphi_pert : ∀ i : Fin (P.nFrame + 1), |trajPhi P τ i v - trajPhi P τ i v₀| ≤ 20 * P.H0 * P.D * frameNetEps P := fun i => by
      unfold trajPhi
      have hμi : ‖trajMu P τ i‖ ≤ 5 * P.D := hmu_all P hC_mu' τ i
      have hv0_rad : ‖v₀‖ ≤ 3 := _hNb_rad v₀ hv₀_mem
      have hx_ub : ∀ w : EuclideanSpace ℝ (Fin d), ‖w‖ ≤ 3 → ‖trajX P τ i w‖ ≤ 8 * Real.sqrt (2 * P.H0) * P.D := fun w hw => by
        unfold trajX
        calc ‖matApply (trajS P τ i) (trajMu P τ i - w)‖
            ≤ matOpNorm (trajS P τ i) * ‖trajMu P τ i - w‖ := norm_matApply_le _ _
          _ ≤ Real.sqrt (2 * P.H0) * (5 * P.D + 3) :=
              mul_le_mul (hS_op i) (le_trans (norm_sub_le _ _) (add_le_add hμi hw)) (norm_nonneg _) (Real.sqrt_nonneg _)
          _ ≤ 8 * Real.sqrt (2 * P.H0) * P.D := by
              have h53 : 5 * P.D + 3 ≤ 8 * P.D := by linarith
              have := mul_le_mul_of_nonneg_left h53 (Real.sqrt_nonneg (2 * P.H0))
              linarith
      have hsq_diff : |(1 / 2 : ℝ) * ‖trajX P τ i v‖ ^ 2 - (1 / 2 : ℝ) * ‖trajX P τ i v₀‖ ^ 2| =
          (1 / 2 : ℝ) * |‖trajX P τ i v‖ - ‖trajX P τ i v₀‖| * (‖trajX P τ i v‖ + ‖trajX P τ i v₀‖) := by
        have h1 : (1 / 2 : ℝ) * ‖trajX P τ i v‖ ^ 2 - (1 / 2 : ℝ) * ‖trajX P τ i v₀‖ ^ 2 =
            (1 / 2 : ℝ) * (‖trajX P τ i v‖ - ‖trajX P τ i v₀‖) * (‖trajX P τ i v‖ + ‖trajX P τ i v₀‖) := by ring
        rw [h1, abs_mul, abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2),
          abs_of_nonneg (add_nonneg (norm_nonneg (trajX P τ i v)) (norm_nonneg (trajX P τ i v₀)))]
      rw [hsq_diff]
      have hsum_norm : ‖trajX P τ i v‖ + ‖trajX P τ i v₀‖ ≤ 16 * Real.sqrt (2 * P.H0) * P.D := by
        linarith [hx_ub v hv3, hx_ub v₀ hv0_rad]
      have hdiff_norm : |‖trajX P τ i v‖ - ‖trajX P τ i v₀‖| ≤ Real.sqrt (2 * P.H0) * frameNetEps P :=
        le_trans (abs_norm_sub_norm_le _ _) (hx_diff i)
      calc (1 / 2 : ℝ) * |‖trajX P τ i v‖ - ‖trajX P τ i v₀‖| * (‖trajX P τ i v‖ + ‖trajX P τ i v₀‖)
          ≤ (1 / 2 : ℝ) * (Real.sqrt (2 * P.H0) * frameNetEps P) * (16 * Real.sqrt (2 * P.H0) * P.D) :=
            mul_le_mul (mul_le_mul_of_nonneg_left hdiff_norm (by norm_num)) hsum_norm (by positivity) (by have := frameNetEps_pos P; positivity)
        _ = 8 * (Real.sqrt (2 * P.H0) ^ 2) * P.D * frameNetEps P := by ring
        _ = 16 * P.H0 * P.D * frameNetEps P := by rw [Real.sq_sqrt (by have := P.H0_pos; positivity)]; ring
        _ ≤ 20 * P.H0 * P.D * frameNetEps P := by
            have hnn : 0 ≤ P.H0 * P.D * frameNetEps P :=
              mul_nonneg (mul_nonneg P.H0_pos.le P.D_pos.le) (frameNetEps_pos P).le
            linarith
    -- Bound net perturbation on the linear + quadratic step sum over `t < j`:
    have hsum_pert : |∑ t : Fin P.nFrame, (if t.1 < j.1 then
          (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) +
            (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v))) else 0) -
        ∑ t : Fin P.nFrame, (if t.1 < j.1 then
          (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀) +
            (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀) (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀))) else 0)| ≤
        P.α * (P.nFrame : ℝ) * (2 * 10 ^ 6 / P.G) * (Real.sqrt (2 * P.H0) * frameNetEps P) +
        (P.β / 2) * (P.nFrame : ℝ) * (2 * 10 ^ 6 / P.G) * (22 * P.D) * (Real.sqrt (2 * P.H0) * frameNetEps P) := by
      rw [← Finset.sum_sub_distrib]
      calc |∑ t : Fin P.nFrame, _| ≤ ∑ t : Fin P.nFrame, |_| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ _t : Fin P.nFrame, (P.α * (2 * 10 ^ 6 / P.G) * (Real.sqrt (2 * P.H0) * frameNetEps P) +
              (P.β / 2) * (2 * 10 ^ 6 / P.G) * (22 * P.D) * (Real.sqrt (2 * P.H0) * frameNetEps P)) := by
            refine Finset.sum_le_sum fun t _ => ?_
            split_ifs with ht
            · have ⟨hg_bd, hM_bd⟩ := trueG_and_trueM_norm_le P hf τ t
              have hMT : (trueM P f τ t)ᵀ = trueM P f τ t := by
                ext r c; have := congrFun (congrFun (trueM_posSemidef P hf τ t).1 r) c
                simpa [Matrix.conjTranspose_apply, star_trivial] using this
              set xv := trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v
              set xv0 := trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀
              have hlin_d : |inner ℝ (trueG P f τ t) xv - inner ℝ (trueG P f τ t) xv0| ≤
                  (2 * 10 ^ 6 / P.G) * (Real.sqrt (2 * P.H0) * frameNetEps P) := by
                rw [← inner_sub_right]
                exact le_trans (abs_real_inner_le_norm _ _) (mul_le_mul hg_bd (hx_diff _) (norm_nonneg _) (by have := P.hG0; positivity))
              have hquad_d : |inner ℝ xv (matApply (trueM P f τ t) xv) - inner ℝ xv0 (matApply (trueM P f τ t) xv0)| ≤
                  (2 * 10 ^ 6 / P.G) * (22 * P.D) * (Real.sqrt (2 * P.H0) * frameNetEps P) := by
                have hdiff : inner ℝ xv (matApply (trueM P f τ t) xv) - inner ℝ xv0 (matApply (trueM P f τ t) xv0) =
                    inner ℝ (xv - xv0) (matApply (trueM P f τ t) xv) + inner ℝ (matApply (trueM P f τ t) xv0) (xv - xv0) := by
                  rw [inner_sub_left, inner_sub_right]
                  have h1 : inner ℝ xv0 (matApply (trueM P f τ t) xv) = inner ℝ (matApply (trueM P f τ t) xv0) xv := by
                    rw [inner_matApply_transpose (trueM P f τ t), hMT]
                  have h2 : inner ℝ (matApply (trueM P f τ t) xv0) xv0 = inner ℝ xv0 (matApply (trueM P f τ t) xv0) :=
                    real_inner_comm _ _
                  linarith
                rw [hdiff]
                have hxv_le : ‖xv‖ ≤ 10 * P.D := hxv_bd t ht
                have hxv0_le : ‖xv0‖ ≤ 11 * P.D := hgate_v0 t ht
                calc |inner ℝ (xv - xv0) (matApply (trueM P f τ t) xv) + inner ℝ (matApply (trueM P f τ t) xv0) (xv - xv0)|
                    ≤ ‖xv - xv0‖ * ‖matApply (trueM P f τ t) xv‖ + ‖matApply (trueM P f τ t) xv0‖ * ‖xv - xv0‖ :=
                      le_trans (abs_add_le _ _) (add_le_add (abs_real_inner_le_norm _ _) (abs_real_inner_le_norm _ _))
                  _ ≤ (Real.sqrt (2 * P.H0) * frameNetEps P) * ((2 * 10 ^ 6 / P.G) * (10 * P.D)) +
                      ((2 * 10 ^ 6 / P.G) * (11 * P.D)) * (Real.sqrt (2 * P.H0) * frameNetEps P) :=
                      add_le_add
                        (mul_le_mul (hx_diff _) (le_trans (norm_matApply_le _ _) (mul_le_mul hM_bd hxv_le (norm_nonneg _) (by have := P.hG0; positivity))) (norm_nonneg _) (by have := frameNetEps_pos P; positivity))
                        (mul_le_mul (le_trans (norm_matApply_le _ _) (mul_le_mul hM_bd hxv0_le (norm_nonneg _) (by have := P.hG0; positivity))) (hx_diff _) (norm_nonneg _) (by have := P.hG0; have := P.D_pos; positivity))
                  _ ≤ (2 * 10 ^ 6 / P.G) * (22 * P.D) * (Real.sqrt (2 * P.H0) * frameNetEps P) := by
                      have : 0 ≤ (2 * 10 ^ 6 / P.G) * P.D * (Real.sqrt (2 * P.H0) * frameNetEps P) := by
                        have := P.hG0; have := P.D_pos; have := frameNetEps_pos P; positivity
                      linarith
              have hrew : (-P.α * inner ℝ (trueG P f τ t) xv + (P.β / 2) * inner ℝ xv (matApply (trueM P f τ t) xv)) -
                  (-P.α * inner ℝ (trueG P f τ t) xv0 + (P.β / 2) * inner ℝ xv0 (matApply (trueM P f τ t) xv0)) =
                  -P.α * (inner ℝ (trueG P f τ t) xv - inner ℝ (trueG P f τ t) xv0) +
                  (P.β / 2) * (inner ℝ xv (matApply (trueM P f τ t) xv) - inner ℝ xv0 (matApply (trueM P f τ t) xv0)) := by ring
              rw [hrew]
              have htri := abs_add_le (-P.α * (inner ℝ (trueG P f τ t) xv - inner ℝ (trueG P f τ t) xv0))
                ((P.β / 2) * (inner ℝ xv (matApply (trueM P f τ t) xv) - inner ℝ xv0 (matApply (trueM P f τ t) xv0)))
              rw [abs_mul, abs_neg, abs_of_pos P.α_pos, abs_mul, abs_of_pos (half_pos P.β_pos)] at htri
              have := mul_le_mul_of_nonneg_left hlin_d P.α_pos.le
              have := mul_le_mul_of_nonneg_left hquad_d (half_pos P.β_pos).le
              linarith
            · rw [sub_self, abs_zero]
              have := P.α_pos; have := P.β_pos; have := P.hG0; have := P.D_pos; have := frameNetEps_pos P; positivity
        _ = _ := by simp [Finset.sum_const, nsmul_eq_mul]; ring
    have hfinal_tri : |trajPhi P τ j v - trajPhi P τ ⟨0, Nat.succ_pos _⟩ v -
        ∑ t : Fin P.nFrame, (if t.1 < j.1 then
          (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) +
            (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v))) else 0)| ≤
        |trajPhi P τ j v₀ - trajPhi P τ ⟨0, Nat.succ_pos _⟩ v₀ -
          ∑ t : Fin P.nFrame, (if t.1 < j.1 then
            (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀) +
              (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀) (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀))) else 0)| +
        |trajPhi P τ j v - trajPhi P τ j v₀| +
        |trajPhi P τ ⟨0, Nat.succ_pos _⟩ v - trajPhi P τ ⟨0, Nat.succ_pos _⟩ v₀| +
        |∑ t : Fin P.nFrame, (if t.1 < j.1 then
            (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) +
              (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v))) else 0) -
          ∑ t : Fin P.nFrame, (if t.1 < j.1 then
            (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀) +
              (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀) (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀))) else 0)| := by
      have h1 := abs_sub_le
        (trajPhi P τ j v - trajPhi P τ ⟨0, Nat.succ_pos _⟩ v - ∑ t : Fin P.nFrame, if t.1 < j.1 then
          (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) +
            (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v))) else 0)
        (trajPhi P τ j v₀ - trajPhi P τ ⟨0, Nat.succ_pos _⟩ v₀ - ∑ t : Fin P.nFrame, if t.1 < j.1 then
          (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀) +
            (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀) (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀))) else 0) 0
      rw [sub_zero, sub_zero] at h1
      set a1 := trajPhi P τ j v - trajPhi P τ j v₀
      set a2 := trajPhi P τ ⟨0, Nat.succ_pos _⟩ v - trajPhi P τ ⟨0, Nat.succ_pos _⟩ v₀
      set a3 := (∑ t : Fin P.nFrame, if t.1 < j.1 then
          (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) +
            (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v))) else 0) -
        (∑ t : Fin P.nFrame, if t.1 < j.1 then
          (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀) +
            (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀) (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀))) else 0)
      have heq : (trajPhi P τ j v - trajPhi P τ ⟨0, Nat.succ_pos _⟩ v - ∑ t : Fin P.nFrame, if t.1 < j.1 then
          (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) +
            (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v))) else 0) -
          (trajPhi P τ j v₀ - trajPhi P τ ⟨0, Nat.succ_pos _⟩ v₀ - ∑ t : Fin P.nFrame, if t.1 < j.1 then
          (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀) +
            (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀) (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v₀))) else 0) =
          a1 - a2 - a3 := by dsimp only [a1, a2, a3]; ring
      rw [heq] at h1
      have h2 := abs_sub (a1 - a2) a3
      have h3 := abs_sub a1 a2
      linarith only [h1, h2, h3]
    have hαC := mul_le_mul_of_nonneg_left hC_inst P.α_pos.le
    have hβD := mul_le_mul_of_nonneg_left hD_inst (half_pos P.β_pos).le
    have hpj := hphi_pert j
    have hp0 := hphi_pert ⟨0, Nat.succ_pos _⟩
    refine le_trans hfinal_tri (le_trans ?_ hS6b)
    have hcomb := add_le_add (add_le_add (add_le_add hphi_v0 hpj) hp0) hsum_pert
    linarith only [hcomb, hαC, hβD]

end DeterministicNetDeduction

/-! ### Part 4: Measurable Union Bound & Master Concentration Theorem (`frameGoodEvent_prob`) -/
section UnionBound

variable {d : ℕ}

/-- Finite union bound in `.toReal` for any probability measure. -/
lemma measure_biUnion_toReal_le {α ι : Type*} [MeasurableSpace α] (μ : Measure α) [IsProbabilityMeasure μ]
    (s : Finset ι) (E : ι → Set α) :
    (μ (⋃ i ∈ s, E i)).toReal ≤ ∑ i ∈ s, (μ (E i)).toReal := by
  have h1 : μ (⋃ i ∈ s, E i) ≤ ∑ i ∈ s, μ (E i) := measure_biUnion_finset_le s E
  have hne : (∑ i ∈ s, μ (E i)) ≠ ⊤ := ENNReal.sum_ne_top.mpr fun i _ => measure_ne_top μ (E i)
  calc (μ (⋃ i ∈ s, E i)).toReal ≤ (∑ i ∈ s, μ (E i)).toReal := ENNReal.toReal_mono hne h1
    _ = ∑ i ∈ s, (μ (E i)).toReal := ENNReal.toReal_sum fun i _ => measure_ne_top μ (E i)

/-- Measurability of predictable weights and directions for the 4 Bernstein families. -/
lemma measurable_quadGateWeight (P : StageParams d) (j : Fin (P.nFrame + 1)) (a : ℝ)
    (v₀ : EuclideanSpace ℝ (Fin d)) : Measurable (quadGateWeight P j a v₀) := by
  unfold quadGateWeight
  have hq : Measurable (fun s : FrameState d P.nFrame => inner ℝ v₀ (matApply (frameCurrQ s) v₀)) :=
    (innerSL ℝ v₀).continuous.measurable.comp (measurable_matApply_pair.comp (measurable_frameCurrQ.prodMk measurable_const))
  have hs1 : MeasurableSet {s : FrameState d P.nFrame | frameIsDone P s = false} :=
    (measurable_frameIsDone P) (measurableSet_singleton false)
  have hs2 : MeasurableSet {s : FrameState d P.nFrame | s.1 < j.1} :=
    measurableSet_lt measurable_fst measurable_const
  have hs3 : MeasurableSet {s : FrameState d P.nFrame | 0 ≤ inner ℝ v₀ (matApply (frameCurrQ s) v₀)} :=
    measurableSet_le measurable_const hq
  have hs4 : MeasurableSet {s : FrameState d P.nFrame | inner ℝ v₀ (matApply (frameCurrQ s) v₀) ≤ a} :=
    measurableSet_le hq measurable_const
  have hset : MeasurableSet {s : FrameState d P.nFrame | frameIsDone P s = false ∧ s.1 < j.1 ∧
      0 ≤ inner ℝ v₀ (matApply (frameCurrQ s) v₀) ∧ inner ℝ v₀ (matApply (frameCurrQ s) v₀) ≤ a} :=
    hs1.inter (hs2.inter (hs3.inter hs4))
  exact Measurable.ite hset hq measurable_const

lemma measurable_quadGateDir (P : StageParams d) (v₀ : EuclideanSpace ℝ (Fin d)) :
    Measurable (quadGateDir P v₀) :=
  measurable_unitDir.comp (measurable_matApply_pair.comp
    (((measurable_matSqrtSafe d).comp measurable_frameCurrQ).prodMk measurable_const))

lemma measurable_traceGateWeight (P : StageParams d) (j : Fin (P.nFrame + 1)) :
    Measurable (traceGateWeight P j) := by
  unfold traceGateWeight
  have hs1 : MeasurableSet {s : FrameState d P.nFrame | frameIsDone P s = false} :=
    (measurable_frameIsDone P) (measurableSet_singleton false)
  have hs2 : MeasurableSet {s : FrameState d P.nFrame | s.1 < j.1} :=
    measurableSet_lt measurable_fst measurable_const
  exact Measurable.ite (hs1.inter hs2) measurable_const measurable_const

lemma measurable_depthLinWeight (P : StageParams d) (j : Fin (P.nFrame + 1))
    (v₀ : EuclideanSpace ℝ (Fin d)) : Measurable (depthLinWeight P j v₀) := by
  unfold depthLinWeight
  have hx : Measurable (fun s : FrameState d P.nFrame => ‖matApply (matSqrtSafe (frameCurrQ s)) (frameCurrMu s - v₀)‖) :=
    continuous_norm.measurable.comp (measurable_matApply_pair.comp
      (((measurable_matSqrtSafe d).comp measurable_frameCurrQ).prodMk (measurable_frameCurrMu.sub measurable_const)))
  have hs1 : MeasurableSet {s : FrameState d P.nFrame | frameIsDone P s = false} :=
    (measurable_frameIsDone P) (measurableSet_singleton false)
  have hs2 : MeasurableSet {s : FrameState d P.nFrame | s.1 < j.1} :=
    measurableSet_lt measurable_fst measurable_const
  have hs3 : MeasurableSet {s : FrameState d P.nFrame | ‖matApply (matSqrtSafe (frameCurrQ s)) (frameCurrMu s - v₀)‖ ≤ 11 * P.D} :=
    measurableSet_le hx measurable_const
  exact Measurable.ite (hs1.inter (hs2.inter hs3)) hx measurable_const

lemma measurable_depthQuadWeight (P : StageParams d) (j : Fin (P.nFrame + 1))
    (v₀ : EuclideanSpace ℝ (Fin d)) : Measurable (depthQuadWeight P j v₀) := by
  unfold depthQuadWeight
  have hx : Measurable (fun s : FrameState d P.nFrame => ‖matApply (matSqrtSafe (frameCurrQ s)) (frameCurrMu s - v₀)‖) :=
    continuous_norm.measurable.comp (measurable_matApply_pair.comp
      (((measurable_matSqrtSafe d).comp measurable_frameCurrQ).prodMk (measurable_frameCurrMu.sub measurable_const)))
  have hs1 : MeasurableSet {s : FrameState d P.nFrame | frameIsDone P s = false} :=
    (measurable_frameIsDone P) (measurableSet_singleton false)
  have hs2 : MeasurableSet {s : FrameState d P.nFrame | s.1 < j.1} :=
    measurableSet_lt measurable_fst measurable_const
  have hs3 : MeasurableSet {s : FrameState d P.nFrame | ‖matApply (matSqrtSafe (frameCurrQ s)) (frameCurrMu s - v₀)‖ ≤ 11 * P.D} :=
    measurableSet_le hx measurable_const
  exact Measurable.ite (hs1.inter (hs2.inter hs3)) (hx.pow_const 2) measurable_const

lemma measurable_depthDir (P : StageParams d) (v₀ : EuclideanSpace ℝ (Fin d)) :
    Measurable (depthDir P v₀) :=
  measurable_unitDir.comp (measurable_matApply_pair.comp
    (((measurable_matSqrtSafe d).comp measurable_frameCurrQ).prodMk (measurable_frameCurrMu.sub measurable_const)))

/-- Measurability of any centered play-sum tail event `{τ | B < |∑ m, (X sm (τ m).1 (τ m).2 - condMean sm)|}`. -/
lemma measurableSet_playSum_gt (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (X : FrameState d P.nFrame → StepCoin d → Bool → ℝ)
    (hX_meas : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => X q.1 q.2.1 q.2.2))
    (B : ℝ) :
    MeasurableSet {τ : Transcript d P.nFrame |
      B < |∑ m : Fin P.nFrame,
        let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
        (X sm (τ m).1 (τ m).2 - frameStepCondMean P f X sm)|} := by
  have hcm := measurable_frameStepCondMean_aux P hf hX_meas
  have hterm : ∀ m : Fin P.nFrame, Measurable (fun τ : Transcript d P.nFrame =>
      let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      (X sm (τ m).1 (τ m).2 - frameStepCondMean P f X sm)) := fun m => by
    have hsm : Measurable (fun τ : Transcript d P.nFrame => (frameRunKernel P).stateAt () m.1 m.2.le τ) :=
      ((frameRunSM P).measurable_runState m.1).comp
        (measurable_const.prodMk (measurable_takeTranscript m.1 m.2.le))
    have hτm : Measurable (fun τ : Transcript d P.nFrame => τ m) := measurable_pi_apply m
    exact (hX_meas.comp (hsm.prodMk hτm)).sub (hcm.comp hsm)
  have hsum : Measurable (fun τ : Transcript d P.nFrame =>
      |∑ m : Fin P.nFrame,
        let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
        (X sm (τ m).1 (τ m).2 - frameStepCondMean P f X sm)|) :=
    continuous_abs.measurable.comp (Finset.measurable_sum Finset.univ fun m _ => hterm m)
  exact measurableSet_lt measurable_const hsum

/-- **Master Theorem of Section 6.2 (`frameGoodEvent_exists`)**:
for all sufficiently large `C₀` and any `IsConvexBoundedLoss f`, there is a **measurable** event
`E ⊆ {τ | FrameGoodEvent P f τ}` whose failure probability under `frameRunKernel P` is at most
`exp(-2 L)`! -/
theorem frameGoodEvent_exists :
    ∃ C₀_conc : ℝ, 500000 ≤ C₀_conc ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_conc ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∃ E : Set (Transcript d P.nFrame),
            MeasurableSet E ∧
            (∀ τ ∈ E, FrameGoodEvent P f τ) ∧
            ((canMeasure ((frameRunKernel P).toBM ()) f) Eᶜ).toReal ≤ Real.exp (-2 * P.L) := by
  obtain ⟨C₀_det, hC_det, hdet_net⟩ := frameGoodEvent_of_net_events
  obtain ⟨C₀_sc, _, hsc⟩ := frameConc_scale_bounds
  refine ⟨max C₀_det C₀_sc, le_trans hC_det (le_max_left _ _), fun {d} P hC₀ {f} hf => ?_⟩
  have hC_det' : C₀_det ≤ P.C₀ := le_trans (le_max_left _ _) hC₀
  have hC_sc' : C₀_sc ≤ P.C₀ := le_trans (le_max_right _ _) hC₀
  have hL_ge : 500000 ≤ P.L := le_trans (le_trans hC_det hC_det') P.L_ge_C0
  have hd1 := P.d_ge_one
  have ⟨_, _, _, _, _, _, ⟨hcard_n, hcard_g, hcard_net⟩⟩ := hsc P hC_sc'
  -- Step 1: Build finite `frameNetEps P`-nets `N_sphere` (unit sphere) and `N_ball` (closedBall 0 3)!
  obtain ⟨N_sphere, hNs_sub, hNs_cov, hNs_card⟩ :=
    exists_eps_net_of_subset_closedBall (d := d) (S := {v : EuclideanSpace ℝ (Fin d) | ‖v‖ = 1})
      (b := 1) (ε := frameNetEps P) (by norm_num) (frameNetEps_pos P)
      (fun v hv => by simp only [Metric.mem_closedBall, dist_zero_right, Set.mem_ofPred_eq] at hv ⊢; linarith)
  obtain ⟨N_ball, hNb_sub, hNb_cov, hNb_card⟩ :=
    exists_eps_net_of_subset_closedBall (d := d) (S := Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 3)
      (b := 3) (ε := frameNetEps P) (by norm_num) (frameNetEps_pos P) subset_rfl
  have hNs_card_le : (N_sphere.card : ℝ) ≤ Real.exp (3 * (d : ℝ) * P.L) := by
    have h1 : (1 + 2 * (1 : ℝ) / frameNetEps P) ^ d ≤ (1 + 2 * (3 : ℝ) / frameNetEps P) ^ d :=
      pow_le_pow_left₀ (by have := frameNetEps_pos P; positivity) (by
        have := div_le_div_of_nonneg_right (by norm_num : (2 : ℝ) * 1 ≤ 2 * 3) (frameNetEps_pos P).le; linarith) d
    exact le_trans hNs_card (le_trans h1 hcard_net)
  have hNb_card_le : (N_ball.card : ℝ) ≤ Real.exp (3 * (d : ℝ) * P.L) := le_trans hNb_card hcard_net
  set μ := canMeasure ((frameRunKernel P).toBM ()) f
  have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure _ hf
  set u := 400 * (d : ℝ) * P.L
  have hu : 0 ≤ u := by have := P.d_pos; have := P.L_pos; positivity
  -- Step 2: Define the 4 finite measurable bad-event unions!
  let badA : Fin (P.nFrame + 1) × Fin (frameNumGates P) × EuclideanSpace ℝ (Fin d) → Set (Transcript d P.nFrame) :=
    fun p => {τ | 4 * (640 * frameGateVal P p.2.1.1 * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u) <
      |∑ m : Fin P.nFrame,
        let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
        (quadGateObs P p.1 (frameGateVal P p.2.1.1) p.2.2 sm (τ m).1 (τ m).2 -
          frameStepCondMean P f (quadGateObs P p.1 (frameGateVal P p.2.1.1) p.2.2) sm)|}
  let badB : Fin (P.nFrame + 1) → Set (Transcript d P.nFrame) :=
    fun j => {τ | 4 * (640 * (d : ℝ) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u) <
      |∑ m : Fin P.nFrame,
        let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
        (traceGateObs P j sm (τ m).1 (τ m).2 - frameStepCondMean P f (traceGateObs P j) sm)|}
  let badC : Fin (P.nFrame + 1) × EuclideanSpace ℝ (Fin d) → Set (Transcript d P.nFrame) :=
    fun p => {τ | 4 * (640 * (11 * P.D) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u) <
      |∑ m : Fin P.nFrame,
        let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
        (depthLinObs P p.1 p.2 sm (τ m).1 (τ m).2 - frameStepCondMean P f (depthLinObs P p.1 p.2) sm)|}
  let badD : Fin (P.nFrame + 1) × EuclideanSpace ℝ (Fin d) → Set (Transcript d P.nFrame) :=
    fun p => {τ | 4 * (640 * (121 * P.D ^ 2) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u) <
      |∑ m : Fin P.nFrame,
        let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
        (depthQuadObs P p.1 p.2 sm (τ m).1 (τ m).2 - frameStepCondMean P f (depthQuadObs P p.1 p.2) sm)|}
  let idxA := (Finset.univ : Finset (Fin (P.nFrame + 1))) ×ˢ ((Finset.univ : Finset (Fin (frameNumGates P))) ×ˢ N_sphere)
  let idxB := (Finset.univ : Finset (Fin (P.nFrame + 1)))
  let idxC := (Finset.univ : Finset (Fin (P.nFrame + 1))) ×ˢ N_ball
  let BadA := ⋃ p ∈ idxA, badA p
  let BadB := ⋃ j ∈ idxB, badB j
  let BadC := ⋃ p ∈ idxC, badC p
  let BadD := ⋃ p ∈ idxC, badD p
  let Bad := (BadA ∪ BadB) ∪ (BadC ∪ BadD)
  -- Measurability helper for our 4 observables:
  have hW_q : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => q.2.1.1 0) :=
    (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_fst.comp measurable_snd))
  have hQ_q : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => frameCurrQ q.1) :=
    measurable_frameCurrQ.comp measurable_fst
  have hμ_q : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool => frameCurrMu q.1) :=
    measurable_frameCurrMu.comp measurable_fst
  have hbase_q : Measurable (fun q : FrameState d P.nFrame × StepCoin d × Bool =>
      (if ‖q.2.1.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
      radScale P.G (frameCurrMu q.1 + matApply (matSqrtSafe (frameCurrQ q.1))⁻¹ (q.2.1.1 0)) *
      (if q.2.2 = true then (1 : ℝ) else 0)) :=
    ((Measurable.ite (measurableSet_le (continuous_norm.measurable.comp hW_q) measurable_const) measurable_const measurable_const).mul
      (continuous_radScale.measurable.comp (hμ_q.add (measurable_matApply_pair.comp
        (((measurable_matInv d).comp ((measurable_matSqrtSafe d).comp hQ_q)).prodMk hW_q))))).mul
      (Measurable.ite ((measurable_snd.comp measurable_snd) (measurableSet_singleton true)) measurable_const measurable_const)
  have hBad_meas : MeasurableSet Bad := by
    refine (MeasurableSet.union (Finset.measurableSet_biUnion idxA fun p _ => ?_)
      (Finset.measurableSet_biUnion idxB fun j _ => ?_)).union
      (MeasurableSet.union (Finset.measurableSet_biUnion idxC fun p _ => ?_)
        (Finset.measurableSet_biUnion idxC fun p _ => ?_))
    · refine measurableSet_playSum_gt P hf (quadGateObs P p.1 (frameGateVal P p.2.1.1) p.2.2) ?_ _
      exact ((measurable_quadGateWeight P p.1 (frameGateVal P p.2.1.1) p.2.2).comp measurable_fst).mul
        (hbase_q.mul (((continuous_inner.measurable.comp (((measurable_quadGateDir P p.2.2).comp measurable_fst).prodMk hW_q)).pow_const 2).sub measurable_const))
    · refine measurableSet_playSum_gt P hf (traceGateObs P j) ?_ _
      exact ((measurable_traceGateWeight P j).comp measurable_fst).mul
        (hbase_q.mul (((continuous_norm.pow 2).sub continuous_const).measurable.comp hW_q))
    · refine measurableSet_playSum_gt P hf (depthLinObs P p.1 p.2) ?_ _
      exact ((measurable_depthLinWeight P p.1 p.2).comp measurable_fst).mul
        (hbase_q.mul (continuous_inner.measurable.comp (((measurable_depthDir P p.2).comp measurable_fst).prodMk hW_q)))
    · refine measurableSet_playSum_gt P hf (depthQuadObs P p.1 p.2) ?_ _
      exact ((measurable_depthQuadWeight P p.1 p.2).comp measurable_fst).mul
        (hbase_q.mul (((continuous_inner.measurable.comp (((measurable_depthDir P p.2).comp measurable_fst).prodMk hW_q)).pow_const 2).sub measurable_const))
  -- Step 3: Set `E := Badᶜ` and verify `∀ τ ∈ E, FrameGoodEvent P f τ`!
  refine ⟨Badᶜ, hBad_meas.compl, fun τ hτ => ?_, ?_⟩
  · have hnot : τ ∉ Bad := hτ
    refine hdet_net P hC_det' hf N_sphere N_ball
      (fun v₀ hv₀ => hNs_sub hv₀)
      (fun v hv => hNs_cov v hv)
      (fun v₀ hv₀ => by have h := hNb_sub hv₀; simpa [Metric.mem_closedBall, dist_zero_right] using h)
      (fun v hv => hNb_cov v (by simpa [Metric.mem_closedBall, dist_zero_right] using hv))
      τ ?_ ?_ ?_ ?_
    · intro j r v₀ hv₀
      by_contra hgt; push Not at hgt
      have hmem : (j, r, v₀) ∈ idxA := Finset.mem_product.mpr ⟨Finset.mem_univ j, Finset.mem_product.mpr ⟨Finset.mem_univ r, hv₀⟩⟩
      exact hnot (Or.inl (Or.inl (Set.mem_biUnion (x := (j, r, v₀)) hmem (show τ ∈ badA (j, r, v₀) from hgt))))
    · intro j
      by_contra hgt; push Not at hgt
      exact hnot (Or.inl (Or.inr (Set.mem_biUnion (x := j) (Finset.mem_univ j) (show τ ∈ badB j from hgt))))
    · intro j v₀ hv₀
      by_contra hgt; push Not at hgt
      have hmem : (j, v₀) ∈ idxC := Finset.mem_product.mpr ⟨Finset.mem_univ j, hv₀⟩
      exact hnot (Or.inr (Or.inl (Set.mem_biUnion (x := (j, v₀)) hmem (show τ ∈ badC (j, v₀) from hgt))))
    · intro j v₀ hv₀
      by_contra hgt; push Not at hgt
      have hmem : (j, v₀) ∈ idxC := Finset.mem_product.mpr ⟨Finset.mem_univ j, hv₀⟩
      exact hnot (Or.inr (Or.inr (Set.mem_biUnion (x := (j, v₀)) hmem (show τ ∈ badD (j, v₀) from hgt))))
  -- Step 4: Bound `(μ Badᶜᶜ).toReal = (μ Bad).toReal ≤ exp(-2 L)` using the 4 Bernstein bounds!
  rw [compl_compl]
  have hlt_le : ∀ {S₁ S₂ : Set (Transcript d P.nFrame)}, S₁ ⊆ S₂ → (μ S₁).toReal ≤ (μ S₂).toReal :=
    fun h => ENNReal.toReal_mono (measure_ne_top μ _) (measure_mono h)
  have hμ_A : (μ BadA).toReal ≤ (idxA.card : ℝ) * (2 * Real.exp (-u)) := by
    refine le_trans (measure_biUnion_toReal_le μ idxA badA) ?_
    calc ∑ p ∈ idxA, (μ (badA p)).toReal
        ≤ ∑ _p ∈ idxA, (2 * Real.exp (-u)) := Finset.sum_le_sum fun p _ => by
          have hb := frame_play_bernstein_quad P hf
            (measurable_quadGateWeight P p.1 (frameGateVal P p.2.1.1) p.2.2)
            (measurable_quadGateDir P p.2.2)
            (fun s hd => by unfold quadGateWeight; simp [hd])
            (frameGateVal_pos P p.2.1.1)
            (fun s => by
              unfold quadGateWeight; dsimp only; split_ifs with h
              · rw [abs_of_nonneg h.2.2.1]; exact h.2.2.2
              · rw [abs_zero]; exact (frameGateVal_pos P p.2.1.1).le)
            (fun s => norm_unitDir_le_one _) hu
          have hsub : badA p ⊆ {τ | 4 * (640 * frameGateVal P p.2.1.1 * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u) ≤
              |∑ m : Fin P.nFrame,
                let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
                (quadGateObs P p.1 (frameGateVal P p.2.1.1) p.2.2 sm (τ m).1 (τ m).2 -
                  frameStepCondMean P f (quadGateObs P p.1 (frameGateVal P p.2.1.1) p.2.2) sm)|} :=
            fun τ hτ => Set.mem_ofPred_eq.mpr (le_of_lt (Set.mem_ofPred_eq.mp hτ))
          exact le_trans (hlt_le hsub) hb
      _ = (idxA.card : ℝ) * (2 * Real.exp (-u)) := by simp
  have hμ_B : (μ BadB).toReal ≤ (idxB.card : ℝ) * (2 * Real.exp (-u)) := by
    refine le_trans (measure_biUnion_toReal_le μ idxB badB) ?_
    calc ∑ j ∈ idxB, (μ (badB j)).toReal
        ≤ ∑ _j ∈ idxB, (2 * Real.exp (-u)) := Finset.sum_le_sum fun j _ => by
          have hb := frame_play_bernstein_tr P hf (measurable_traceGateWeight P j)
            (fun s hd => by unfold traceGateWeight; simp [hd])
            zero_lt_one (fun s => by unfold traceGateWeight; split_ifs <;> norm_num) hu
          have h1 : 4 * (640 * (1 : ℝ) * (d : ℝ) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u) =
              4 * (640 * (d : ℝ) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u) := by ring
          rw [h1] at hb
          have hsub : badB j ⊆ {τ | 4 * (640 * (d : ℝ) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u) ≤
              |∑ m : Fin P.nFrame,
                let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
                (traceGateObs P j sm (τ m).1 (τ m).2 - frameStepCondMean P f (traceGateObs P j) sm)|} :=
            fun τ hτ => Set.mem_ofPred_eq.mpr (le_of_lt (Set.mem_ofPred_eq.mp hτ))
          exact le_trans (hlt_le hsub) hb
      _ = (idxB.card : ℝ) * (2 * Real.exp (-u)) := by simp
  have hμ_C : (μ BadC).toReal ≤ (idxC.card : ℝ) * (2 * Real.exp (-u)) := by
    refine le_trans (measure_biUnion_toReal_le μ idxC badC) ?_
    calc ∑ p ∈ idxC, (μ (badC p)).toReal
        ≤ ∑ _p ∈ idxC, (2 * Real.exp (-u)) := Finset.sum_le_sum fun p _ => by
          have hb := frame_play_bernstein_lin P hf
            (measurable_depthLinWeight P p.1 p.2) (measurable_depthDir P p.2)
            (fun s hd => by unfold depthLinWeight; simp [hd])
            (by have := P.D_pos; positivity : (0 : ℝ) < 11 * P.D)
            (fun s => by
              unfold depthLinWeight; dsimp only; split_ifs with h
              · rw [abs_of_nonneg (norm_nonneg _)]; exact h.2.2
              · rw [abs_zero]; have := P.D_pos; positivity)
            (fun s => norm_unitDir_le_one _) hu
          have hsub : badC p ⊆ {τ | 4 * (640 * (11 * P.D) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u) ≤
              |∑ m : Fin P.nFrame,
                let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
                (depthLinObs P p.1 p.2 sm (τ m).1 (τ m).2 - frameStepCondMean P f (depthLinObs P p.1 p.2) sm)|} :=
            fun τ hτ => Set.mem_ofPred_eq.mpr (le_of_lt (Set.mem_ofPred_eq.mp hτ))
          exact le_trans (hlt_le hsub) hb
      _ = (idxC.card : ℝ) * (2 * Real.exp (-u)) := by simp
  have hμ_D : (μ BadD).toReal ≤ (idxC.card : ℝ) * (2 * Real.exp (-u)) := by
    refine le_trans (measure_biUnion_toReal_le μ idxC badD) ?_
    calc ∑ p ∈ idxC, (μ (badD p)).toReal
        ≤ ∑ _p ∈ idxC, (2 * Real.exp (-u)) := Finset.sum_le_sum fun p _ => by
          have hb := frame_play_bernstein_quad P hf
            (measurable_depthQuadWeight P p.1 p.2) (measurable_depthDir P p.2)
            (fun s hd => by unfold depthQuadWeight; simp [hd])
            (by have := P.D_pos; positivity : (0 : ℝ) < 121 * P.D ^ 2)
            (fun s => by
              unfold depthQuadWeight; dsimp only; split_ifs with h
              · rw [abs_of_nonneg (sq_nonneg _)]
                calc _ ≤ (11 * P.D) ^ 2 := pow_le_pow_left₀ (norm_nonneg _) h.2.2 2
                  _ = 121 * P.D ^ 2 := by ring
              · rw [abs_zero]; positivity)
            (fun s => norm_unitDir_le_one _) hu
          have hsub : badD p ⊆ {τ | 4 * (640 * (121 * P.D ^ 2) * P.L) * (Real.sqrt ((P.nFrame : ℝ) * u) + u) ≤
              |∑ m : Fin P.nFrame,
                let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
                (depthQuadObs P p.1 p.2 sm (τ m).1 (τ m).2 - frameStepCondMean P f (depthQuadObs P p.1 p.2) sm)|} :=
            fun τ hτ => Set.mem_ofPred_eq.mpr (le_of_lt (Set.mem_ofPred_eq.mp hτ))
          exact le_trans (hlt_le hsub) hb
      _ = (idxC.card : ℝ) * (2 * Real.exp (-u)) := by simp
  have hunion4 : (μ Bad).toReal ≤ (μ BadA).toReal + (μ BadB).toReal + (μ BadC).toReal + (μ BadD).toReal := by
    have h1 : μ Bad ≤ μ BadA + μ BadB + (μ BadC + μ BadD) :=
      le_trans (measure_union_le _ _) (add_le_add (measure_union_le _ _) (measure_union_le _ _))
    have hneAB : μ BadA + μ BadB ≠ ⊤ := ENNReal.add_ne_top.mpr ⟨measure_ne_top _ _, measure_ne_top _ _⟩
    have hneCD : μ BadC + μ BadD ≠ ⊤ := ENNReal.add_ne_top.mpr ⟨measure_ne_top _ _, measure_ne_top _ _⟩
    have h2 := ENNReal.toReal_mono (ENNReal.add_ne_top.mpr ⟨hneAB, hneCD⟩) h1
    rw [ENNReal.toReal_add hneAB hneCD,
      ENNReal.toReal_add (measure_ne_top _ _) (measure_ne_top _ _),
      ENNReal.toReal_add (measure_ne_top _ _) (measure_ne_top _ _)] at h2
    linarith
  -- Cardinality bounds: every `idx*.card ≤ exp(5 d L)`:
  have hdL_nn : 0 ≤ (d : ℝ) * P.L := mul_nonneg P.d_pos.le P.L_pos.le
  have hcardA : (idxA.card : ℝ) ≤ Real.exp (5 * (d : ℝ) * P.L) := by
    have h1 : (idxA.card : ℝ) = ((P.nFrame + 1 : ℝ)) * ((frameNumGates P : ℝ) * (N_sphere.card : ℝ)) := by
      dsimp only [idxA]; rw [Finset.card_product, Finset.card_product, Finset.card_univ, Finset.card_univ,
        Fintype.card_fin, Fintype.card_fin]; push_cast; ring
    rw [h1]
    calc ((P.nFrame + 1 : ℝ)) * ((frameNumGates P : ℝ) * (N_sphere.card : ℝ))
        ≤ Real.exp ((d : ℝ) * P.L) * (Real.exp ((d : ℝ) * P.L) * Real.exp (3 * (d : ℝ) * P.L)) :=
          mul_le_mul hcard_n (mul_le_mul hcard_g hNs_card_le (Nat.cast_nonneg _) (Real.exp_pos _).le)
            (by positivity) (Real.exp_pos _).le
      _ = Real.exp (5 * (d : ℝ) * P.L) := by rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
  have hcardB : (idxB.card : ℝ) ≤ Real.exp (5 * (d : ℝ) * P.L) := by
    have h1 : (idxB.card : ℝ) = (P.nFrame + 1 : ℝ) := by dsimp only [idxB]; simp
    rw [h1]
    exact le_trans hcard_n (Real.exp_le_exp.mpr (by linarith))
  have hcardC : (idxC.card : ℝ) ≤ Real.exp (5 * (d : ℝ) * P.L) := by
    have h1 : (idxC.card : ℝ) = (P.nFrame + 1 : ℝ) * (N_ball.card : ℝ) := by
      dsimp only [idxC]; rw [Finset.card_product, Finset.card_univ, Fintype.card_fin]; push_cast; ring
    rw [h1]
    calc (P.nFrame + 1 : ℝ) * (N_ball.card : ℝ)
        ≤ Real.exp ((d : ℝ) * P.L) * Real.exp (3 * (d : ℝ) * P.L) :=
          mul_le_mul hcard_n hNb_card_le (Nat.cast_nonneg _) (Real.exp_pos _).le
      _ = Real.exp (4 * (d : ℝ) * P.L) := by rw [← Real.exp_add]; congr 1; ring
      _ ≤ Real.exp (5 * (d : ℝ) * P.L) := Real.exp_le_exp.mpr (by linarith)
  -- Final exponential domination: `8 * exp(5 d L) * exp(-400 d L) = 8 * exp(-395 d L) ≤ exp(-2 L)`!
  have hexp_final : 8 * Real.exp (5 * (d : ℝ) * P.L) * Real.exp (-u) ≤ Real.exp (-2 * P.L) := by
    have h8 : (8 : ℝ) ≤ Real.exp (3 * P.L) := by
      have h1 := Real.add_one_le_exp (3 * P.L); linarith
    have hprod : 8 * Real.exp (5 * (d : ℝ) * P.L) * Real.exp (-u) ≤
        Real.exp (3 * P.L) * Real.exp (5 * (d : ℝ) * P.L) * Real.exp (-400 * (d : ℝ) * P.L) := by
      have : -u = -400 * (d : ℝ) * P.L := by dsimp [u]; ring
      rw [this]
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right h8 (Real.exp_pos _).le) (Real.exp_pos _).le
    refine le_trans hprod ?_
    rw [← Real.exp_add, ← Real.exp_add]
    have hdL : P.L ≤ (d : ℝ) * P.L := le_mul_of_one_le_left P.L_pos.le hd1
    exact Real.exp_le_exp.mpr (by linarith)
  have hsum4 : (idxA.card : ℝ) * (2 * Real.exp (-u)) + (idxB.card : ℝ) * (2 * Real.exp (-u)) +
      (idxC.card : ℝ) * (2 * Real.exp (-u)) + (idxC.card : ℝ) * (2 * Real.exp (-u)) ≤
      8 * Real.exp (5 * (d : ℝ) * P.L) * Real.exp (-u) := by
    have hpos : 0 ≤ 2 * Real.exp (-u) := by positivity
    have h1 := mul_le_mul_of_nonneg_right hcardA hpos
    have h2 := mul_le_mul_of_nonneg_right hcardB hpos
    have h3 := mul_le_mul_of_nonneg_right hcardC hpos
    linarith
  linarith

/-- Corollary: `ℙ(¬FrameGoodEvent P f τ) ≤ exp(-2 L)`. -/
theorem frameGoodEvent_prob :
    ∃ C₀_conc : ℝ, 500000 ≤ C₀_conc ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_conc ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ((canMeasure ((frameRunKernel P).toBM ()) f) {τ | ¬FrameGoodEvent P f τ}).toReal ≤
            Real.exp (-2 * P.L) := by
  obtain ⟨C₀_conc, hC, hex⟩ := frameGoodEvent_exists
  refine ⟨C₀_conc, hC, fun {d} P hC₀ {f} hf => ?_⟩
  obtain ⟨E, _, hE_sub, hE_prob⟩ := hex P hC₀ hf
  have : IsProbabilityMeasure (canMeasure ((frameRunKernel P).toBM ()) f) := isProbabilityMeasure_canMeasure _ hf
  have hsub : {τ | ¬FrameGoodEvent P f τ} ⊆ Eᶜ := fun τ hτ hmem => hτ (hE_sub τ hmem)
  exact le_trans (ENNReal.toReal_mono (measure_ne_top _ _) (measure_mono hsub)) hE_prob

end UnionBound

end ML2BCO

