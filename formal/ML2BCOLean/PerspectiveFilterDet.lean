module

public import ML2BCOLean.PotentialSampler

/-!
# Section 8.1–8.2: Comparison Set, Reference Estimator, Deterministic Perspective Filter, and Measurable Cone Projection

Formalizes the deterministic and reference-estimation halves of Section 8 (`sec:filter`) of `main.tex`:
1. **Comparison set & `eq:start`** (`sec:set`, lines 1695–1728):
   - Target `u` and warm-start `ξ₀` in scaled frame coordinates, `J(u) ≤ 0.001`, `J(ξ₀) ≤ 1.01`,
   - Reference estimator kernel `refEstKernel P` (`⌈L⁶/h²⌉` truncated reads, `P(|f_r - F_{1/2}(0)| > h/4) ≤ exp(-L²)`,
     expected active cost `≤ 4 L⁶ / h`),
   - Known compact convex domain `E = {w | ‖w‖ ≤ K ∧ P_{1/2}(w) ≤ 1}`, unknown convex `ψ(w) = (F_{1/2}(w) - f_r)/h`,
     `S₀ = {w ∈ E | ψ(w) ≤ 3}`, `u/2 ∈ E`, `ψ(u/2) ≤ 2`, and `gaussWidth S₀ ≤ √d L⁶`.
2. **Deterministic perspective filter** (`sec:exactfilter`, lines 1730–1835):
   - Constants `b = 10⁻⁶`, `ω = 10⁻²²`, `ρ_U = 10⁻²²/K²`, `r₀ = 1/K`, `σ_q = K⁻³`, `H_c = L⁴/h`, `m_p`,
   - Penalty `P(q) = q²/2 + q^{m_p}` and convex conjugate `χ(s) = max_{0 ≤ q ≤ 2} (q(s - 2) - P(q))`,
   - Existence & uniqueness of saddle point `x* = (p*, r*, q*)` minimizing `eq:prox`, exact output `v = p*_⊥ + a_U`,
   - `eq:normfilter` (`‖v‖ < 4000`, `‖x* - x₀‖_s < B_*/4`), `eq:lead` (`⟨a - v, w⟩ ≤ 2·10⁻⁶`),
     `eq:alignment` (`⟨g, v⟩ ≥ ‖v‖² - (5 + 1000) ε / K`), and strong monotonicity `eq:strong` (`⟨F(x), x - x*⟩ ≥ ω ‖x - x*‖_s²`).
3. **Measurable cone projection** (`main.tex` lines 1850–1864 & 1978–1984):
   - Countable rational density of `fltCone` when `P_{1/2}(0) < 1`,
   - Jointly measurable weighted metric projection `fltFeasProj`, nonexpansiveness in `‖·‖_s`, and radial bound `eq:radial`.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology Set
open scoped BigOperators RealInnerProductSpace ENNReal NNReal MatrixOrder Matrix

namespace ML2BCO

/-! ### Part 1: Comparison Set, `eq:start`, and Reference Estimator `refEstKernel` -/

section ComparisonSetAndRef

variable {d : ℕ}

/-- Known compact convex domain `E = {w | ‖w‖ ≤ K ∧ P_{1/2}(w) ≤ 1}` (`main.tex` line 1717). -/
def filterDom (P : StageParams d) (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) :
    Set (EuclideanSpace ℝ (Fin d)) :=
  {w | ‖w‖ ≤ (P.K : ℝ) ∧ scaledP P m A (1 / 2) w ≤ 1}

/-- Unknown scaled objective `ψ(w) = (F_{1/2}(w) - f_r) / h` (`main.tex` line 1718). -/
noncomputable def filterPsi (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ)
    (w : EuclideanSpace ℝ (Fin d)) : ℝ :=
  (scaledF P f m A (1 / 2) w - f_r) / P.h

/-- Exact gradient `∇ ψ(w) = h⁻¹ • ∇ F_{1/2}(w)`. -/
noncomputable def filterPsiGrad (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    (w : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  (P.h)⁻¹ • scaledFGrad P f m A (1 / 2) w

/-- Comparison set `S₀ = {w ∈ E | ψ(w) ≤ 3}` (`l = 2`, `main.tex` line 1719). -/
def filterS0 (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ) :
    Set (EuclideanSpace ℝ (Fin d)) :=
  {w ∈ filterDom P m A | filterPsi P f m A f_r w ≤ 3}

/-- Good reference estimate event: `|f_r - F_{1/2}(0)| ≤ h / 4` (`main.tex` line 1710). -/
def GoodRef (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ) : Prop :=
  |f_r - scaledF P f m A (1 / 2) 0| ≤ P.h / 4

/-- Target point `u = (1 - 1/κ) A⁻¹ (x_∘ - m) / R` (`main.tex` line 1699). -/
noncomputable def stageTargetU (P : StageParams d) (x₀ m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) : EuclideanSpace ℝ (Fin d) :=
  ((1 - 1 / P.κ) / P.R) • matApply A⁻¹ (x₀ - m)

/-- Starting point `ξ₀ = (1 - 1/κ) A⁻¹ (b₀ c - m) / R` (`main.tex` line 1700). -/
noncomputable def stageStartXi0 (P : StageParams d) (c m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) : EuclideanSpace ℝ (Fin d) :=
  ((1 - 1 / P.κ) / P.R) • matApply A⁻¹ (radBase P.G • c - m)

lemma stageK_ge_D_div_R (P : StageParams d) : P.D / P.R ≤ (P.K : ℝ) :=
  Nat.le_ceil _

lemma stageR_mul_K_le_two_D (P : StageParams d) : P.R * (P.K : ℝ) ≤ 2 * P.D := by
  have hR0 : 0 < P.R := P.R_pos
  have h1 : (P.K : ℝ) ≤ P.D / P.R + 1 := (Nat.ceil_lt_add_one (div_nonneg P.D_pos.le hR0.le)).le
  have hDR : P.R ≤ P.D := by
    unfold StageParams.R StageParams.D
    have hd1 : (1 : ℝ) ≤ d := P.d_ge_one
    have hsq : Real.sqrt (d : ℝ) ≤ (d : ℝ) := Real.sqrt_le_iff.mpr ⟨by positivity, by nlinarith⟩
    have hL6 : 1 ≤ P.L ^ 6 := one_le_pow₀ P.L_ge_one
    nlinarith
  calc P.R * (P.K : ℝ) ≤ P.R * (P.D / P.R + 1) := mul_le_mul_of_nonneg_left h1 hR0.le
    _ = P.D + P.R := by field_simp [hR0.ne']
    _ ≤ 2 * P.D := by linarith

lemma stage_h_div_kappa_eq (P : StageParams d) : P.h / P.κ = P.G / 100000 := by
  unfold StageParams.h StageParams.κ
  have hd0 : (0 : ℝ) < d := P.d_pos
  have hrp : (d : ℝ) ^ ((1 / 6 : ℝ)) ≠ 0 := (Real.rpow_pos_of_pos hd0 _).ne'
  field_simp [hrp]; ring

/-- Helper to compose measurability without unfolding big joint-measurability lemmas in `whnf`. -/
lemma meas_comp_eq_pf {α β γ : Type*} [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    {f : α → β} {g : β → γ} {h : α → γ} (hg : Measurable g) (hf : Measurable f)
    (heq : ∀ a, h a = g (f a)) : Measurable h :=
  (show h = g ∘ f from funext heq) ▸ hg.comp hf

/-- First-order subgradient inequality for a globally smooth convex function on `ℝ^d`. -/
lemma convex_hasFDerivAt_subgrad {g : EuclideanSpace ℝ (Fin d) → ℝ}
    {dg : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)}
    (hconv : ConvexOn ℝ Set.univ g)
    (hfd : ∀ z, HasFDerivAt g (innerSL ℝ (dg z)) z)
    (x y : EuclideanSpace ℝ (Fin d)) :
    g x + inner ℝ (dg x) (y - x) ≤ g y := by
  have hline : HasDerivAt (fun t : ℝ => g (x + t • (y - x))) (inner ℝ (dg x) (y - x)) 0 := by
    have hlin : HasDerivAt (fun t : ℝ => x + t • (y - x)) (y - x) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (y - x)).const_add x
    have h1 := (hfd (x + (0 : ℝ) • (y - x))).comp_hasDerivAt 0 hlin
    simpa [Function.comp_def, innerSL_apply_apply] using h1
  have hle_slope : ∀ᶠ t in nhdsWithin (0 : ℝ) (Set.Ioi 0),
      t⁻¹ • (g (x + ((0 : ℝ) + t) • (y - x)) - g (x + (0 : ℝ) • (y - x))) ≤ g y - g x := by
    filter_upwards [Ioo_mem_nhdsGT (by norm_num : (0 : ℝ) < 1)] with t ⟨ht0, ht1⟩
    rw [zero_add, zero_smul, add_zero, smul_eq_mul, inv_mul_le_iff₀ ht0]
    have hcomb : x + t • (y - x) = (1 - t) • x + t • y := by module
    have hc := hconv.2 (Set.mem_univ x) (Set.mem_univ y) (show (0 : ℝ) ≤ 1 - t by linarith) ht0.le (by ring)
    simp only [smul_eq_mul] at hc; rw [hcomb]; linarith
  have hlim := le_of_tendsto hline.tendsto_slope_zero_right hle_slope
  linarith

lemma scaledF_integrable (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    (σ : ℝ) (z : EuclideanSpace ℝ (Fin d)) :
    Integrable (fun w => radExt f P.G (m + matApply A (P.R • z + σ • w))) (stdGauss d) := by
  have hL_nn : 0 ≤ (10 / radDelta P.G) * (matOpNorm A * |σ|) :=
    mul_nonneg (div_nonneg (by norm_num) (radDelta_pos P.hG0).le) (mul_nonneg (matOpNorm_nonneg A) (abs_nonneg σ))
  have hlip : ∀ x y, |radExt f P.G (m + matApply A (P.R • z + σ • x)) -
      radExt f P.G (m + matApply A (P.R • z + σ • y))| ≤ ((10 / radDelta P.G) * (matOpNorm A * |σ|)) * ‖x - y‖ := fun x y => by
    calc _ ≤ (10 / radDelta P.G) * ‖(m + matApply A (P.R • z + σ • x)) - (m + matApply A (P.R • z + σ • y))‖ :=
          radExt_lipschitz hf P.hG0 P.hG1 _ _
      _ = (10 / radDelta P.G) * ‖matApply A (σ • (x - y))‖ := by
          rw [add_sub_add_left_eq_sub, ← matApply_sub, add_sub_add_left_eq_sub, smul_sub]
      _ ≤ (10 / radDelta P.G) * (matOpNorm A * ‖σ • (x - y)‖) :=
          mul_le_mul_of_nonneg_left (norm_matApply_le A _) (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
      _ = ((10 / radDelta P.G) * (matOpNorm A * |σ|)) * ‖x - y‖ := by
          rw [norm_smul, Real.norm_eq_abs]; ring
  have hcont : Continuous (fun w => radExt f P.G (m + matApply A (P.R • z + σ • w))) := by
    rw [Metric.continuous_iff]; intro u ε hε
    refine ⟨ε / ((10 / radDelta P.G) * (matOpNorm A * |σ|) + 1), by positivity, fun v hv => ?_⟩
    rw [Real.dist_eq]; rw [dist_eq_norm] at hv
    have h1 := hlip v u
    have h2 : ((10 / radDelta P.G) * (matOpNorm A * |σ|)) * ‖v - u‖ <
        ((10 / radDelta P.G) * (matOpNorm A * |σ|) + 1) * (ε / ((10 / radDelta P.G) * (matOpNorm A * |σ|) + 1)) := by
      nlinarith [norm_nonneg (v - u)]
    rw [mul_div_cancel₀ ε (by positivity)] at h2; linarith
  have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
    (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
  refine Integrable.mono'
    ((integrable_const |radExt f P.G (m + matApply A (P.R • z + σ • 0))|).add
      (hn1.const_mul ((10 / radDelta P.G) * (matOpNorm A * |σ|))))
    hcont.aestronglyMeasurable (Filter.Eventually.of_forall fun w => ?_)
  dsimp only [Pi.add_apply]; rw [Real.norm_eq_abs]
  have h1 := hlip w 0; rw [sub_zero] at h1
  have h2 := abs_add_le (radExt f P.G (m + matApply A (P.R • z + σ • 0)))
    (radExt f P.G (m + matApply A (P.R • z + σ • w)) - radExt f P.G (m + matApply A (P.R • z + σ • 0)))
  rw [add_sub_cancel] at h2; linarith

lemma scaledP_integrable (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (σ : ℝ) (z : EuclideanSpace ℝ (Fin d)) :
    Integrable (fun w => radPenalty P.G (m + matApply A (P.R • z + σ • w))) (stdGauss d) := by
  set C_lip : ℝ := (2 / (radBase P.G * radDelta P.G)) * (matOpNorm A * |σ|)
  have hL_nn : 0 ≤ C_lip :=
    mul_nonneg (div_nonneg (by norm_num) (mul_nonneg (radBase_pos P.hG1).le (radDelta_pos P.hG0).le))
      (mul_nonneg (matOpNorm_nonneg A) (abs_nonneg σ))
  have hlip : ∀ x y, |radPenalty P.G (m + matApply A (P.R • z + σ • x)) -
      radPenalty P.G (m + matApply A (P.R • z + σ • y))| ≤ C_lip * ‖x - y‖ := fun x y => by
    calc _ ≤ (2 / (radBase P.G * radDelta P.G)) * ‖(m + matApply A (P.R • z + σ • x)) - (m + matApply A (P.R • z + σ • y))‖ :=
          radPenalty_lipschitz P.hG0 P.hG1 _ _
      _ = (2 / (radBase P.G * radDelta P.G)) * ‖matApply A (σ • (x - y))‖ := by
          rw [add_sub_add_left_eq_sub, ← matApply_sub, add_sub_add_left_eq_sub, smul_sub]
      _ ≤ (2 / (radBase P.G * radDelta P.G)) * (matOpNorm A * ‖σ • (x - y)‖) :=
          mul_le_mul_of_nonneg_left (norm_matApply_le A _)
            (div_nonneg (by norm_num) (mul_nonneg (radBase_pos P.hG1).le (radDelta_pos P.hG0).le))
      _ = C_lip * ‖x - y‖ := by
          dsimp [C_lip]; rw [norm_smul, Real.norm_eq_abs]; ring
  have hcont : Continuous (fun w => radPenalty P.G (m + matApply A (P.R • z + σ • w))) := by
    rw [Metric.continuous_iff]; intro u ε hε
    refine ⟨ε / (C_lip + 1), by positivity, fun v hv => ?_⟩
    rw [Real.dist_eq]; rw [dist_eq_norm] at hv
    have h1 := hlip v u
    have h2 : C_lip * ‖v - u‖ < (C_lip + 1) * (ε / (C_lip + 1)) := by
      nlinarith [norm_nonneg (v - u)]
    rw [mul_div_cancel₀ ε (by positivity)] at h2; linarith
  have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
    (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
  refine Integrable.mono'
    ((integrable_const |radPenalty P.G (m + matApply A (P.R • z + σ • 0))|).add (hn1.const_mul C_lip))
    hcont.aestronglyMeasurable (Filter.Eventually.of_forall fun w => ?_)
  dsimp only [Pi.add_apply]; rw [Real.norm_eq_abs]
  have h1 := hlip w 0; rw [sub_zero] at h1
  have h2 := abs_add_le (radPenalty P.G (m + matApply A (P.R • z + σ • 0)))
    (radPenalty P.G (m + matApply A (P.R • z + σ • w)) - radPenalty P.G (m + matApply A (P.R • z + σ • 0)))
  rw [add_sub_cancel] at h2; linarith

lemma measurePreserving_stepCoin_gauss0 (d : ℕ) :
    MeasurePreserving (fun c : StepCoin d => c.1 0) (stepCoinLaw d) (stdGauss d) :=
  (_root_.measurePreserving_eval_infinitePi (fun _ : ℕ => stdGauss d) 0).comp
    (MeasureTheory.measurePreserving_fst (μ := Measure.infinitePi fun _ : ℕ => stdGauss d)
      (ν := (Measure.infinitePi fun _ : ℕ => unif01).prod (ballCoinLaw d)))

lemma measurePreserving_stepCoin_unif0 (d : ℕ) :
    MeasurePreserving (fun c : StepCoin d => c.2.1 0) (stepCoinLaw d) unif01 :=
  (_root_.measurePreserving_eval_infinitePi (fun _ : ℕ => unif01) 0).comp
    ((MeasureTheory.measurePreserving_fst (μ := Measure.infinitePi fun _ : ℕ => unif01)
      (ν := ballCoinLaw d)).comp
      (MeasureTheory.measurePreserving_snd (μ := Measure.infinitePi fun _ : ℕ => stdGauss d)
        (ν := (Measure.infinitePi fun _ : ℕ => unif01).prod (ballCoinLaw d))))

lemma scaledF_hasFDeriv_and_convex (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    {σ : ℝ} (hσ : 0 < σ) :
    (∀ z, HasFDerivAt (scaledF P f m A σ) (innerSL ℝ (scaledFGrad P f m A σ z)) z) ∧
    ConvexOn ℝ Set.univ (scaledF P f m A σ) ∧
    Continuous (scaledF P f m A σ) ∧
    Continuous (scaledFGrad P f m A σ) := by
  refine ⟨fun z => hasFDerivAt_scaledF P hf m A hσ.ne' z, scaledF_convexOn P hf m A σ, ?_, ?_⟩
  · exact continuous_iff_continuousAt.mpr fun z => (hasFDerivAt_scaledF P hf m A hσ.ne' z).continuousAt
  · exact continuous_scaledFGrad P hf m A hσ.ne'

lemma filterPsi_hasFDeriv_and_convex (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ) :
    (∀ w, HasFDerivAt (filterPsi P f m A f_r) (innerSL ℝ (filterPsiGrad P f m A w)) w) ∧
    ConvexOn ℝ Set.univ (filterPsi P f m A f_r) ∧
    Continuous (filterPsi P f m A f_r) ∧
    Continuous (filterPsiGrad P f m A) := by
  have ⟨hfd, hconv, hcont, hgcont⟩ := scaledF_hasFDeriv_and_convex P hf m A (by norm_num : (0 : ℝ) < 1 / 2)
  have hh0 : 0 < P.h := P.h_pos
  refine ⟨fun w => ?_, ?_, (hcont.sub continuous_const).div_const P.h, (continuous_const_smul P.h⁻¹).comp hgcont⟩
  · have heq : filterPsi P f m A f_r = fun x => (scaledF P f m A (1 / 2) x - f_r) * (P.h)⁻¹ :=
      funext fun x => by unfold filterPsi; rw [div_eq_mul_inv]
    rw [heq]
    refine (((hfd w).sub (hasFDerivAt_const f_r w)).mul_const (P.h)⁻¹).congr_fderiv ?_
    ext v; unfold filterPsiGrad
    simp only [smul_apply, sub_zero, innerSL_apply_apply, real_inner_smul_left, smul_eq_mul]
  · refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    unfold filterPsi
    have h1 := hconv.2 (Set.mem_univ x) (Set.mem_univ y) ha hb hab
    simp only [smul_eq_mul] at h1 ⊢
    rw [div_le_iff₀ hh0]
    have h2 : (a * ((scaledF P f m A (1 / 2) x - f_r) / P.h) +
        b * ((scaledF P f m A (1 / 2) y - f_r) / P.h)) * P.h =
        a * scaledF P f m A (1 / 2) x + b * scaledF P f m A (1 / 2) y - (a + b) * f_r := by
      field_simp [hh0.ne']; ring
    rw [h2, hab, one_mul]; linarith

lemma filterDom_convex_compact (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) :
    Convex ℝ (filterDom P m A) ∧ IsCompact (filterDom P m A) := by
  have hP_conv : ConvexOn ℝ Set.univ (scaledP P m A (1 / 2)) := scaledP_convexOn P m A (1 / 2)
  have hP_cont : Continuous (scaledP P m A (1 / 2)) :=
    continuous_iff_continuousAt.mpr fun z => (hasFDerivAt_scaledP P m A (by norm_num : (1 / 2 : ℝ) ≠ 0) z).continuousAt
  refine ⟨?_, ?_⟩
  · intro x hx y hy a b ha hb hab
    refine ⟨?_, ?_⟩
    · calc ‖a • x + b • y‖ ≤ ‖a • x‖ + ‖b • y‖ := norm_add_le _ _
        _ = a * ‖x‖ + b * ‖y‖ := by rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
            abs_of_nonneg ha, abs_of_nonneg hb]
        _ ≤ a * (P.K : ℝ) + b * (P.K : ℝ) :=
            add_le_add (mul_le_mul_of_nonneg_left hx.1 ha) (mul_le_mul_of_nonneg_left hy.1 hb)
        _ = (P.K : ℝ) := by rw [← add_mul, hab, one_mul]
    · have h1 := hP_conv.2 (Set.mem_univ x) (Set.mem_univ y) ha hb hab
      simp only [smul_eq_mul] at h1
      nlinarith [hx.2, hy.2]
  · refine (isCompact_closedBall (0 : EuclideanSpace ℝ (Fin d)) (P.K : ℝ)).of_isClosed_subset ?_
      (fun w hw => by simpa [Metric.mem_closedBall, dist_zero_right] using hw.1)
    exact (isClosed_le continuous_norm continuous_const).inter (isClosed_le hP_cont continuous_const)

/-- Jensen inequality for a globally convex, globally Lipschitz function under `stdGauss d`:
`g(x) ≤ ∫ w, g(x + L(w)) ∂stdGauss d` for any continuous linear map `L`! -/
lemma convex_lip_le_stdGauss_integral {g : EuclideanSpace ℝ (Fin d) → ℝ} {C_lip : ℝ}
    (hconv : ConvexOn ℝ Set.univ g) (hlip : ∀ x y, |g x - g y| ≤ C_lip * ‖x - y‖)
    (x : EuclideanSpace ℝ (Fin d)) (M : Matrix (Fin d) (Fin d) ℝ) :
    g x ≤ ∫ w, g (x + matApply M w) ∂stdGauss d := by
  -- Use symmetry `W ~ -W` under `stdGauss d`: `g(x) ≤ (g(x + M w) + g(x - M w)) / 2`!
  have hneg : (stdGauss d).map (fun w : EuclideanSpace ℝ (Fin d) => -w) = stdGauss d :=
    stdGauss_map_linearIsometryEquiv (LinearIsometryEquiv.neg ℝ (E := EuclideanSpace ℝ (Fin d)))
  have hcont_g : Continuous g := by
    rw [Metric.continuous_iff]; intro u ε hε
    refine ⟨ε / (max C_lip 0 + 1), by positivity, fun v hv => ?_⟩
    rw [Real.dist_eq]; rw [dist_eq_norm] at hv
    calc |g v - g u| ≤ C_lip * ‖v - u‖ := hlip v u
      _ ≤ max C_lip 0 * ‖v - u‖ := mul_le_mul_of_nonneg_right (le_max_left _ _) (norm_nonneg _)
      _ < (max C_lip 0 + 1) * (ε / (max C_lip 0 + 1)) := by nlinarith [norm_nonneg (v - u), le_max_right C_lip 0]
      _ = ε := mul_div_cancel₀ ε (by positivity)
  have hM_cont : Continuous (fun w : EuclideanSpace ℝ (Fin d) => matApply M w) :=
    (matCLM M).continuous
  have hint : Integrable (fun w => g (x + matApply M w)) (stdGauss d) := by
    have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
      (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
    refine Integrable.mono' ((integrable_const |g x|).add (hn1.const_mul (max C_lip 0 * matOpNorm M)))
      (hcont_g.comp (continuous_const.add hM_cont)).aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => ?_)
    rw [Real.norm_eq_abs]
    have h1 := hlip (x + matApply M w) x
    rw [add_sub_cancel_left] at h1
    have h2 : ‖matApply M w‖ ≤ matOpNorm M * ‖w‖ := norm_matApply_le M w
    have h3 : C_lip * ‖matApply M w‖ ≤ max C_lip 0 * (matOpNorm M * ‖w‖) :=
      le_trans (mul_le_mul_of_nonneg_right (le_max_left _ _) (norm_nonneg _))
        (mul_le_mul_of_nonneg_left h2 (le_max_right _ _))
    have h4 : |g (x + matApply M w)| ≤ |g x| + |g (x + matApply M w) - g x| := by
      have := abs_add_le (g x) (g (x + matApply M w) - g x); rwa [add_sub_cancel] at this
    dsimp only [Pi.add_apply]; linarith [h1, h3, h4]
  have hint_neg : Integrable (fun w => g (x + matApply M (-w))) (stdGauss d) :=
    (MeasureTheory.integrable_map_measure (by rw [hneg]; exact hint.aestronglyMeasurable)
      continuous_neg.measurable.aemeasurable).mp (by rwa [hneg])
  have hsym : ∫ w, g (x + matApply M (-w)) ∂stdGauss d = ∫ w, g (x + matApply M w) ∂stdGauss d := by
    have hmap := MeasureTheory.integral_map (μ := stdGauss d) continuous_neg.measurable.aemeasurable
      (by rw [hneg]; exact hint.aestronglyMeasurable) (f := fun w => g (x + matApply M w))
    rw [hneg] at hmap; exact hmap.symm
  have hmid : ∀ w, g x ≤ (1 / 2 : ℝ) * g (x + matApply M w) + (1 / 2 : ℝ) * g (x + matApply M (-w)) := fun w => by
    have h1 := hconv.2 (Set.mem_univ (x + matApply M w)) (Set.mem_univ (x + matApply M (-w)))
      (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
    simp only [smul_eq_mul] at h1
    have hlin : (1 / 2 : ℝ) • (x + matApply M w) + (1 / 2 : ℝ) • (x + matApply M (-w)) = x := by
      have hneg_m : matApply M (-w) = -matApply M w := map_neg (matCLM M) w
      rw [hneg_m]; module
    rwa [hlin] at h1
  have hmono := integral_mono (integrable_const (g x)) ((hint.const_mul (1 / 2)).add (hint_neg.const_mul (1 / 2))) hmid
  change ∫ _w, g x ∂stdGauss d ≤ ∫ w, ((1 / 2 : ℝ) * g (x + matApply M w) + (1 / 2 : ℝ) * g (x + matApply M (-w))) ∂stdGauss d at hmono
  rw [integral_const, probReal_univ, one_smul,
    integral_add (hint.const_mul _) (hint_neg.const_mul _),
    integral_const_mul, integral_const_mul, hsym] at hmono
  linarith

/-- Monotonicity of Gaussian smoothing in scale: for convex Lipschitz `g`, `σ ∈ [0, 1]`,
`∫ w, g(x + M (σ w)) ≤ ∫ w, g(x + M w)`! -/
lemma convex_lip_stdGauss_scale_le {g : EuclideanSpace ℝ (Fin d) → ℝ} {C_lip : ℝ}
    (hconv : ConvexOn ℝ Set.univ g) (hlip : ∀ x y, |g x - g y| ≤ C_lip * ‖x - y‖)
    (x : EuclideanSpace ℝ (Fin d)) (M : Matrix (Fin d) (Fin d) ℝ) {σ : ℝ} (hσ0 : 0 ≤ σ) (hσ1 : σ ≤ 1) :
    ∫ w, g (x + matApply M (σ • w)) ∂stdGauss d ≤ ∫ w, g (x + matApply M w) ∂stdGauss d := by
  have hneg : (stdGauss d).map (fun w : EuclideanSpace ℝ (Fin d) => -w) = stdGauss d :=
    stdGauss_map_linearIsometryEquiv (LinearIsometryEquiv.neg ℝ (E := EuclideanSpace ℝ (Fin d)))
  have hM_cont : Continuous (fun w : EuclideanSpace ℝ (Fin d) => matApply M w) := (matCLM M).continuous
  have hcont_g : Continuous g := by
    rw [Metric.continuous_iff]; intro u ε hε
    refine ⟨ε / (max C_lip 0 + 1), by positivity, fun v hv => ?_⟩
    rw [Real.dist_eq]; rw [dist_eq_norm] at hv
    calc |g v - g u| ≤ C_lip * ‖v - u‖ := hlip v u
      _ ≤ max C_lip 0 * ‖v - u‖ := mul_le_mul_of_nonneg_right (le_max_left _ _) (norm_nonneg _)
      _ < (max C_lip 0 + 1) * (ε / (max C_lip 0 + 1)) := by nlinarith [norm_nonneg (v - u), le_max_right C_lip 0]
      _ = ε := mul_div_cancel₀ ε (by positivity)
  have hint_sc : ∀ s : ℝ, Integrable (fun w => g (x + matApply M (s • w))) (stdGauss d) := fun s => by
    have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
      (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
    refine Integrable.mono' ((integrable_const |g x|).add (hn1.const_mul (max C_lip 0 * (matOpNorm M * |s|))))
      (hcont_g.comp (continuous_const.add (hM_cont.comp (continuous_const_smul s)))).aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => ?_)
    rw [Real.norm_eq_abs]
    have h1 := hlip (x + matApply M (s • w)) x; rw [add_sub_cancel_left] at h1
    have h2 : ‖matApply M (s • w)‖ ≤ matOpNorm M * (|s| * ‖w‖) := by
      calc _ ≤ matOpNorm M * ‖s • w‖ := norm_matApply_le M (s • w)
        _ = matOpNorm M * (|s| * ‖w‖) := by rw [norm_smul, Real.norm_eq_abs]
    have h3 : C_lip * ‖matApply M (s • w)‖ ≤ max C_lip 0 * (matOpNorm M * |s|) * ‖w‖ := by
      calc C_lip * ‖matApply M (s • w)‖ ≤ max C_lip 0 * ‖matApply M (s • w)‖ :=
            mul_le_mul_of_nonneg_right (le_max_left _ _) (norm_nonneg _)
        _ ≤ max C_lip 0 * (matOpNorm M * (|s| * ‖w‖)) := mul_le_mul_of_nonneg_left h2 (le_max_right _ _)
        _ = max C_lip 0 * (matOpNorm M * |s|) * ‖w‖ := by ring
    have h4 : |g (x + matApply M (s • w))| ≤ |g x| + |g (x + matApply M (s • w)) - g x| := by
      have := abs_add_le (g x) (g (x + matApply M (s • w)) - g x); rwa [add_sub_cancel] at this
    dsimp only [Pi.add_apply]; linarith [h1, h3, h4]
  have hpt : ∀ w, g (x + matApply M (σ • w)) ≤
      ((1 + σ) / 2) * g (x + matApply M w) + ((1 - σ) / 2) * g (x + matApply M (-w)) := fun w => by
    have h1 := hconv.2 (Set.mem_univ (x + matApply M w)) (Set.mem_univ (x + matApply M (-w)))
      (show (0 : ℝ) ≤ (1 + σ) / 2 by linarith) (show (0 : ℝ) ≤ (1 - σ) / 2 by linarith) (by ring)
    simp only [smul_eq_mul] at h1
    have hlin : ((1 + σ) / 2) • (x + matApply M w) + ((1 - σ) / 2) • (x + matApply M (-w)) =
        x + matApply M (σ • w) := by
      have hneg_m : matApply M (-w) = -matApply M w := map_neg (matCLM M) w
      have hsm_m : matApply M (σ • w) = σ • matApply M w := map_smul (matCLM M) σ w
      rw [hneg_m, hsm_m]; module
    rwa [hlin] at h1
  have h1 := hint_sc 1
  have h1' : Integrable (fun w => g (x + matApply M w)) (stdGauss d) := by simpa using h1
  have h1n : Integrable (fun w => g (x + matApply M (-w))) (stdGauss d) :=
    (MeasureTheory.integrable_map_measure (by rw [hneg]; exact h1'.aestronglyMeasurable)
      continuous_neg.measurable.aemeasurable).mp (by rwa [hneg])
  have hsym : ∫ w, g (x + matApply M (-w)) ∂stdGauss d = ∫ w, g (x + matApply M w) ∂stdGauss d := by
    have hmap := MeasureTheory.integral_map (μ := stdGauss d) continuous_neg.measurable.aemeasurable
      (by rw [hneg]; exact h1'.aestronglyMeasurable) (f := fun w => g (x + matApply M w))
    rw [hneg] at hmap; exact hmap.symm
  have hmono := integral_mono (hint_sc σ) ((h1'.const_mul ((1 + σ) / 2)).add (h1n.const_mul ((1 - σ) / 2))) hpt
  change ∫ w, g (x + matApply M (σ • w)) ∂stdGauss d ≤
    ∫ w, (((1 + σ) / 2) * g (x + matApply M w) + ((1 - σ) / 2) * g (x + matApply M (-w))) ∂stdGauss d at hmono
  rw [integral_add (h1'.const_mul _) (h1n.const_mul _), integral_const_mul, integral_const_mul, hsym] at hmono
  linarith

/-- Gaussian width bound `gaussWidth S₀ ≤ √d L⁶` factored out for clean heartbeats. -/
private lemma filterS0_gaussWidth_le (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (hgf : GoodFrame P f c m A) {f_r : ℝ}
    (h0_S0 : (0 : EuclideanSpace ℝ (Fin d)) ∈ filterS0 P f m A f_r)
    (hfr_hi : f_r - radMin f P.G ≤ 5 * P.h / 4)
    (hEm_le : radExt f P.G m ≤ radMin f P.G + P.h) :
    gaussWidth (filterS0 P f m A f_r) ≤ Real.sqrt (d : ℝ) * P.L ^ 6 := by
  have hG0 := P.hG0; have hG1 := P.hG1; have hh0 := P.h_pos; have hR0 := P.R_pos
  let Hset : Set (EuclideanSpace ℝ (Fin d)) :=
    {v | ‖v‖ ≤ 2 * P.D ∧ radExt f P.G (m + matApply A v) ≤ radMin f P.G + 6 * P.h}
  have h0H : (0 : EuclideanSpace ℝ (Fin d)) ∈ Hset := by
    refine ⟨?_, ?_⟩
    · rw [norm_zero]; linarith [P.D_pos]
    · have hz : matApply A (0 : EuclideanSpace ℝ (Fin d)) = 0 := map_zero (matCLM A)
      rw [hz, add_zero]; linarith [hEm_le, hh0]
  have hsub : (fun w => P.R • w) '' filterS0 P f m A f_r ⊆ Hset := by
    rintro _ ⟨w, ⟨⟨hwK, _⟩, hw3⟩, rfl⟩
    refine ⟨?_, ?_⟩
    · rw [norm_smul, Real.norm_eq_abs, abs_of_pos hR0]
      exact le_trans (mul_le_mul_of_nonneg_left hwK hR0.le) (stageR_mul_K_le_two_D P)
    · have hjen := convex_lip_le_stdGauss_integral (radExt_convexOn hf hG0 hG1)
        (fun x y => radExt_lipschitz hf hG0 hG1 x y) (m + matApply A (P.R • w)) ((1 / 2 : ℝ) • A)
      have heq : ∫ z, radExt f P.G (m + matApply A (P.R • w) + matApply ((1 / 2 : ℝ) • A) z) ∂stdGauss d =
          scaledF P f m A (1 / 2) w := by
        unfold scaledF
        refine integral_congr_ae (Filter.Eventually.of_forall fun z => ?_)
        have hm1 : matApply ((1 / 2 : ℝ) • A) z = matApply A ((1 / 2 : ℝ) • z) := by
          ext i; simp [matApply, Matrix.mulVec, dotProduct]; ring_nf
        exact congrArg (radExt f P.G) (by rw [hm1, add_assoc, ← matApply_add])
      rw [heq] at hjen
      unfold filterPsi at hw3
      have hF_le : scaledF P f m A (1 / 2) w ≤ f_r + 3 * P.h := by
        have := (div_le_iff₀ hh0).mp hw3; linarith
      linarith
  have hsupp_scale : ∀ g : EuclideanSpace ℝ (Fin d),
      P.R * suppFunc (filterS0 P f m A f_r) g ≤ suppFunc Hset g := fun g => by
    have hH_bdd : BddAbove ((fun v => inner ℝ g v) '' Hset) :=
      ⟨‖g‖ * (2 * P.D), by
        rintro _ ⟨v, hv, rfl⟩
        exact le_trans (real_inner_le_norm g v) (mul_le_mul_of_nonneg_left hv.1 (norm_nonneg g))⟩
    have hS_ne : ((fun v => inner ℝ g v) '' filterS0 P f m A f_r).Nonempty := ⟨0, 0, h0_S0, by simp⟩
    have h1 : suppFunc (filterS0 P f m A f_r) g ≤ (P.R)⁻¹ * suppFunc Hset g := by
      unfold suppFunc; refine csSup_le hS_ne ?_
      rintro _ ⟨w, hw, rfl⟩
      have hmem : P.R • w ∈ Hset := hsub ⟨w, hw, rfl⟩
      have hle : inner ℝ g (P.R • w) ≤ sSup ((fun v => inner ℝ g v) '' Hset) :=
        le_csSup hH_bdd ⟨P.R • w, hmem, rfl⟩
      rw [real_inner_smul_right] at hle
      exact (le_inv_mul_iff₀ hR0).mpr hle
    have := mul_le_mul_of_nonneg_left h1 hR0.le
    rwa [← mul_assoc, mul_inv_cancel₀ hR0.ne', one_mul] at this
  have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
    (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
  have hsupp_S0_int : Integrable (fun g => suppFunc (filterS0 P f m A f_r) g) (stdGauss d) := by
    have hS_bd : ∀ v ∈ filterS0 P f m A f_r, ‖v‖ ≤ (P.K : ℝ) := fun v hv => hv.1.1
    have hcont : Continuous (suppFunc (filterS0 P f m A f_r)) := by
      rw [Metric.continuous_iff]; intro x ε hε
      refine ⟨ε / ((P.K : ℝ) + 1), by positivity, fun y hy => ?_⟩
      rw [Real.dist_eq]; rw [dist_eq_norm] at hy
      have hlip := suppFunc_lipschitz ⟨0, h0_S0⟩ hS_bd y x
      calc |suppFunc (filterS0 P f m A f_r) y - suppFunc (filterS0 P f m A f_r) x|
          ≤ (P.K : ℝ) * ‖y - x‖ := hlip
        _ < ((P.K : ℝ) + 1) * (ε / ((P.K : ℝ) + 1)) := by nlinarith [norm_nonneg (y - x), Nat.cast_nonneg (α := ℝ) P.K]
        _ = ε := mul_div_cancel₀ ε (by positivity)
    refine Integrable.mono' (hn1.const_mul (P.K : ℝ)) hcont.aestronglyMeasurable
      (Filter.Eventually.of_forall fun g => ?_)
    have hnn : 0 ≤ suppFunc (filterS0 P f m A f_r) g :=
      le_trans (by simp : (0 : ℝ) ≤ inner ℝ g 0)
        (le_csSup ⟨‖g‖ * (P.K : ℝ), by
          rintro _ ⟨v, hv, rfl⟩
          exact le_trans (real_inner_le_norm g v) (mul_le_mul_of_nonneg_left (hS_bd v hv) (norm_nonneg g))⟩
          ⟨0, h0_S0, rfl⟩)
    rw [Real.norm_eq_abs, abs_of_nonneg hnn]
    refine csSup_le ⟨0, 0, h0_S0, by simp⟩ ?_
    rintro _ ⟨v, hv, rfl⟩
    exact le_trans (real_inner_le_norm g v) (by rw [mul_comm]; exact mul_le_mul_of_nonneg_right (hS_bd v hv) (norm_nonneg g))
  have hsupp_H_int : Integrable (fun g => suppFunc Hset g) (stdGauss d) := by
    have hH_bd : ∀ v ∈ Hset, ‖v‖ ≤ 2 * P.D := fun v hv => hv.1
    have hcont : Continuous (suppFunc Hset) := by
      rw [Metric.continuous_iff]; intro x ε hε
      refine ⟨ε / (2 * P.D + 1), div_pos hε (by linarith [P.D_pos]), fun y hy => ?_⟩
      rw [Real.dist_eq]; rw [dist_eq_norm] at hy
      calc |suppFunc Hset y - suppFunc Hset x| ≤ (2 * P.D) * ‖y - x‖ := suppFunc_lipschitz ⟨0, h0H⟩ hH_bd y x
        _ < (2 * P.D + 1) * (ε / (2 * P.D + 1)) := by nlinarith [norm_nonneg (y - x), P.D_pos]
        _ = ε := mul_div_cancel₀ ε (by linarith [P.D_pos])
    refine Integrable.mono' (hn1.const_mul (2 * P.D)) hcont.aestronglyMeasurable
      (Filter.Eventually.of_forall fun g => ?_)
    have hnn : 0 ≤ suppFunc Hset g :=
      le_trans (by simp : (0 : ℝ) ≤ inner ℝ g 0)
        (le_csSup ⟨‖g‖ * (2 * P.D), by
          rintro _ ⟨v, hv, rfl⟩
          exact le_trans (real_inner_le_norm g v) (mul_le_mul_of_nonneg_left hv.1 (norm_nonneg g))⟩
          ⟨0, h0H, rfl⟩)
    rw [Real.norm_eq_abs, abs_of_nonneg hnn]
    refine csSup_le ⟨0, 0, h0H, by simp⟩ ?_
    rintro _ ⟨v, hv, rfl⟩
    exact le_trans (real_inner_le_norm g v) (by rw [mul_comm]; exact mul_le_mul_of_nonneg_right hv.1 (norm_nonneg g))
  have hgw_mul : P.R * gaussWidth (filterS0 P f m A f_r) ≤ gaussWidth Hset := by
    unfold gaussWidth; rw [← integral_const_mul]
    exact integral_mono (hsupp_S0_int.const_mul P.R) hsupp_H_int hsupp_scale
  have hw_H : gaussWidth Hset ≤ (d : ℝ) * P.L ^ 6 := hgf.width_le
  have hR_eq : P.R = Real.sqrt (d : ℝ) := rfl
  have hd_sq : (d : ℝ) = Real.sqrt (d : ℝ) * Real.sqrt (d : ℝ) := (Real.mul_self_sqrt P.d_pos.le).symm
  have hfin : Real.sqrt (d : ℝ) * gaussWidth (filterS0 P f m A f_r) ≤ Real.sqrt (d : ℝ) * (Real.sqrt (d : ℝ) * P.L ^ 6) := by
    have : Real.sqrt (d : ℝ) * (Real.sqrt (d : ℝ) * P.L ^ 6) = (d : ℝ) * P.L ^ 6 := by
      rw [← mul_assoc, ← hd_sq]
    rw [this]; rw [hR_eq] at hgw_mul; linarith
  exact le_of_mul_le_mul_left hfin (Real.sqrt_pos.mpr P.d_pos)

/-- **Section 8.1 Comparison-Set & `eq:start` Master Lemma (`main.tex` lines 1697–1728)**:
On any `GoodFrame P f c m A` with `c ∈ UnitBall d`, `f c ≤ f_* + G`, minimizer `x₀ ∈ b₀ B` (`f x₀ = f₀`),
and `GoodRef P f m A f_r`:
1. `‖u‖ ≤ K` and `‖ξ₀‖ ≤ K`,
2. `J(u) ≤ 0.001` and `J(ξ₀) ≤ 1.01` (`eq:start`),
3. `P_{1/2}(0) < 1`, `0 ∈ E`, `0 ∈ S₀`, `|ψ(0)| ≤ 1/4`, `-h/4 ≤ f_r - f₀ ≤ 5h/4`, `|f_r| ≤ 3`,
4. `u/2 ∈ E` and `ψ(u/2) ≤ 2`,
5. `gaussWidth S₀ ≤ √d L⁶`. -/
theorem comparison_set_properties :
    ∃ C₀_cs : ℝ, 500000 ≤ C₀_cs ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_cs ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ},
            GoodFrame P f c m A →
            c ∈ UnitBall d → f c ≤ (⨅ x : UnitBall d, f x.1) + P.G →
            ∀ {x₀ : EuclideanSpace ℝ (Fin d)},
              x₀ ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase P.G) →
              f x₀ = radMin f P.G →
              ∀ {f_r : ℝ}, GoodRef P f m A f_r →
                let u := stageTargetU P x₀ m A
                let ξ₀ := stageStartXi0 P c m A
                let H₁ := cutoffH1 P f m A
                let θ := potTheta P
                ‖u‖ ≤ (P.K : ℝ) ∧ ‖ξ₀‖ ≤ (P.K : ℝ) ∧
                potJ H₁ θ u ≤ 0.001 ∧ potJ H₁ θ ξ₀ ≤ 1.01 ∧
                scaledP P m A (1 / 2) 0 < 1 ∧
                (0 : EuclideanSpace ℝ (Fin d)) ∈ filterDom P m A ∧
                (0 : EuclideanSpace ℝ (Fin d)) ∈ filterS0 P f m A f_r ∧
                |filterPsi P f m A f_r 0| ≤ 1 / 4 ∧
                -P.h / 4 ≤ f_r - radMin f P.G ∧ f_r - radMin f P.G ≤ 5 * P.h / 4 ∧ |f_r| ≤ 3 ∧
                (1 / 2 : ℝ) • u ∈ filterDom P m A ∧
                filterPsi P f m A f_r ((1 / 2 : ℝ) • u) ≤ 2 ∧
                gaussWidth (filterS0 P f m A f_r) ≤ Real.sqrt (d : ℝ) * P.L ^ 6 := by
  obtain ⟨C₀_cut, hC_cut5, hcut⟩ := cutoffH_properties
  refine ⟨C₀_cut, hC_cut5, fun {d} P hC₀ {f} hf {c m} {A} hgf hc_ball hfc {x₀} hx₀_ball hx₀_min {f_r} href => ?_⟩
  intro u ξ₀ H₁ θ
  have hL500 : 500000 ≤ P.L := le_trans (le_trans hC_cut5 hC₀) P.L_ge_C0
  have hG0 := P.hG0; have hG1 := P.hG1
  have hh0 := P.h_pos; have hh1 := P.h_le_cent
  have hR0 := P.R_pos; have hκ1000 := P.κ_ge_1000
  have hκ0 : 0 < P.κ := lt_of_lt_of_le (by norm_num) hκ1000
  have h1κ0 : 0 < 1 - 1 / P.κ := by
    have : 1 / P.κ ≤ 1 / 1000 := one_div_le_one_div_of_le (by norm_num) hκ1000
    linarith
  have h1κ1 : 1 - 1 / P.κ ≤ 1 := by linarith [div_pos zero_lt_one hκ0]
  have ⟨hH_eq_F, _, _, _, _, hf0, hfd, hconv, hgn, hgl⟩ := hcut P hC₀ hf hgf
  have hObj := cutoffH1_smoothConvexObj P hf0 hfd hconv hgn hgl
  have hA_inv : ∀ v : EuclideanSpace ℝ (Fin d), matApply A (matApply A⁻¹ v) = v := fun v => by
    have hdet : IsUnit A.det := isUnit_iff_ne_zero.mpr hgf.A_posDef.det_pos.ne'
    ext i
    change (A.mulVec (A⁻¹.mulVec v)) i = v i
    rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv A hdet, Matrix.one_mulVec]
  -- (1) Norm bounds `‖u‖ ≤ K` and `‖ξ₀‖ ≤ K`:
  have hu_norm : ‖u‖ ≤ (P.K : ℝ) := by
    dsimp [u]; unfold stageTargetU
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (div_pos h1κ0 hR0)]
    calc ((1 - 1 / P.κ) / P.R) * ‖matApply A⁻¹ (x₀ - m)‖
        ≤ (1 / P.R) * P.D := mul_le_mul (div_le_div_of_nonneg_right h1κ1 hR0.le) (hgf.depth_x0 x₀ hx₀_ball hx₀_min) (norm_nonneg _) (by positivity)
      _ = P.D / P.R := by ring
      _ ≤ (P.K : ℝ) := stageK_ge_D_div_R P
  have hξ_norm : ‖ξ₀‖ ≤ (P.K : ℝ) := by
    dsimp [ξ₀]; unfold stageStartXi0
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (div_pos h1κ0 hR0)]
    calc ((1 - 1 / P.κ) / P.R) * ‖matApply A⁻¹ (radBase P.G • c - m)‖
        ≤ (1 / P.R) * P.D := mul_le_mul (div_le_div_of_nonneg_right h1κ1 hR0.le) hgf.depth_c' (norm_nonneg _) (by positivity)
      _ = P.D / P.R := by ring
      _ ≤ (P.K : ℝ) := stageK_ge_D_div_R P
  -- Helper: fine-cloud convex combination for any `x ∈ b₀ B`!
  have hfine_comb : ∀ (x : EuclideanSpace ℝ (Fin d)),
      x ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase P.G) →
      let z := ((1 - 1 / P.κ) / P.R) • matApply A⁻¹ (x - m)
      scaledF P f m A (fineSigma P) z ≤ (1 - 1 / P.κ) * f x + (1 / P.κ) * (radMin f P.G + P.h) ∧
      scaledP P m A (fineSigma P) z ≤ P.h / P.κ := fun x hx => by
    intro z
    have hpx0 : radPenalty P.G x = 0 := by
      have hx_n : ‖x‖ ≤ radBase P.G := by simpa [Metric.mem_closedBall, dist_zero_right] using hx
      have hsc : radScale P.G x = 1 := by
        unfold radScale; exact max_eq_left ((div_le_one (radBase_pos hG1)).mpr hx_n)
      unfold radPenalty; rw [hsc]; ring
    have hex_eq : radExt f P.G x = f x := by
      have hx_n : ‖x‖ ≤ radBase P.G := by simpa [Metric.mem_closedBall, dist_zero_right] using hx
      have hsc : radScale P.G x = 1 := by
        unfold radScale; exact max_eq_left ((div_le_one (radBase_pos hG1)).mpr hx_n)
      unfold radExt radProj; rw [hsc, hpx0]; simp
    have hcomb_pt : ∀ w : EuclideanSpace ℝ (Fin d),
        m + matApply A (P.R • z + fineSigma P • w) =
          (1 - 1 / P.κ) • x + (1 / P.κ) • (m + matApply A w) := fun w => by
      dsimp [z]; unfold fineSigma
      rw [matApply_add, matApply_smul, matApply_smul,
        smul_smul, mul_div_cancel₀ _ hR0.ne', matApply_smul, hA_inv (x - m)]
      module
    have he_int : Integrable (fun w => radExt f P.G (m + matApply A w)) (stdGauss d) := by
      have := scaledF_integrable P hf m A (1 : ℝ) 0
      simpa [smul_zero, zero_add, one_smul] using this
    have hp_int : Integrable (fun w => radPenalty P.G (m + matApply A w)) (stdGauss d) := by
      have := scaledP_integrable P m A (1 : ℝ) 0
      simpa [smul_zero, zero_add, one_smul] using this
    have hp_mean : ∫ w, radPenalty P.G (m + matApply A w) ∂stdGauss d ≤ P.h := by
      have hpt : ∀ w, radPenalty P.G (m + matApply A w) ≤ radExt f P.G (m + matApply A w) - radMin f P.G := fun w => by
        linarith [radMin_add_penalty_le_radExt hf hG0 hG1 (m + matApply A w)]
      have h1 := integral_mono hp_int (he_int.sub (integrable_const _)) hpt
      change ∫ w, radPenalty P.G (m + matApply A w) ∂stdGauss d ≤
        ∫ w, (radExt f P.G (m + matApply A w) - radMin f P.G) ∂stdGauss d at h1
      rw [integral_sub he_int (integrable_const _), integral_const, probReal_univ, one_smul] at h1
      linarith [hgf.mean_le]
    refine ⟨?_, ?_⟩
    · unfold scaledF; simp_rw [hcomb_pt]
      have hpt : ∀ w, radExt f P.G ((1 - 1 / P.κ) • x + (1 / P.κ) • (m + matApply A w)) ≤
          (1 - 1 / P.κ) * f x + (1 / P.κ) * radExt f P.G (m + matApply A w) := fun w => by
        have h1 := (radExt_convexOn hf hG0 hG1).2 (Set.mem_univ x) (Set.mem_univ (m + matApply A w))
          h1κ0.le (show (0 : ℝ) ≤ 1 / P.κ by positivity) (by ring)
        simp only [smul_eq_mul] at h1; rwa [hex_eq] at h1
      have hint_lhs : Integrable (fun w => radExt f P.G ((1 - 1 / P.κ) • x + (1 / P.κ) • (m + matApply A w))) (stdGauss d) := by
        simp_rw [← hcomb_pt]; exact scaledF_integrable P hf m A (fineSigma P) z
      calc ∫ w, radExt f P.G ((1 - 1 / P.κ) • x + (1 / P.κ) • (m + matApply A w)) ∂stdGauss d
          ≤ ∫ w, ((1 - 1 / P.κ) * f x + (1 / P.κ) * radExt f P.G (m + matApply A w)) ∂stdGauss d :=
            integral_mono hint_lhs ((integrable_const _).add (he_int.const_mul _)) hpt
        _ = (1 - 1 / P.κ) * f x + (1 / P.κ) * ∫ w, radExt f P.G (m + matApply A w) ∂stdGauss d := by
            rw [integral_add (integrable_const _) (he_int.const_mul _), integral_const, probReal_univ, one_smul, integral_const_mul]
        _ ≤ (1 - 1 / P.κ) * f x + (1 / P.κ) * (radMin f P.G + P.h) :=
            add_le_add le_rfl (mul_le_mul_of_nonneg_left hgf.mean_le (by positivity))
    · unfold scaledP; simp_rw [hcomb_pt]
      have hpt : ∀ w, radPenalty P.G ((1 - 1 / P.κ) • x + (1 / P.κ) • (m + matApply A w)) ≤
          (1 / P.κ) * radPenalty P.G (m + matApply A w) := fun w => by
        have h1 := (radPenalty_convexOn hG0 hG1).2 (Set.mem_univ x) (Set.mem_univ (m + matApply A w))
          h1κ0.le (show (0 : ℝ) ≤ 1 / P.κ by positivity) (by ring)
        simp only [smul_eq_mul] at h1; rw [hpx0, mul_zero, zero_add] at h1; exact h1
      have hint_lhs : Integrable (fun w => radPenalty P.G ((1 - 1 / P.κ) • x + (1 / P.κ) • (m + matApply A w))) (stdGauss d) := by
        simp_rw [← hcomb_pt]; exact scaledP_integrable P m A (fineSigma P) z
      calc ∫ w, radPenalty P.G ((1 - 1 / P.κ) • x + (1 / P.κ) • (m + matApply A w)) ∂stdGauss d
          ≤ ∫ w, (1 / P.κ) * radPenalty P.G (m + matApply A w) ∂stdGauss d :=
            integral_mono hint_lhs (hp_int.const_mul _) hpt
        _ = (1 / P.κ) * ∫ w, radPenalty P.G (m + matApply A w) ∂stdGauss d := integral_const_mul _ _
        _ ≤ (1 / P.κ) * P.h := mul_le_mul_of_nonneg_left hp_mean (by positivity)
        _ = P.h / P.κ := by ring
  -- Tiny `potJ - H₁` gap bound (`≤ 0.0005` via `potJ_le_obj_add`):
  have hJ_gap : ∀ z : EuclideanSpace ℝ (Fin d), potJ H₁ θ z ≤ H₁ z + 0.0005 := fun z => by
    have h1 := potJ_le_obj_add hObj (potTheta_pos P) P.L_pos.le z
    have hd0 : (0 : ℝ) < d := P.d_pos
    have ht1 : θ * (d : ℝ) * P.L ≤ 0.0002 := by
      have heq : θ * (d : ℝ) * P.L = 1 / P.L ^ 99 := by
        dsimp [θ]; unfold potTheta; field_simp [hd0.ne', P.L_pos.ne']
      rw [heq, div_le_iff₀ (by positivity)]
      have hL99 : (500000 : ℝ) ≤ P.L ^ 99 := le_trans hL500 (le_self_pow₀ P.L_ge_one (by norm_num))
      linarith
    have ht2 : (20 * fineA P * P.L / P.G) * Real.exp (-P.L) * Real.sqrt ((d : ℝ) * θ) ≤ 0.0002 := by
      have hsq : Real.sqrt ((d : ℝ) * θ) = 1 / P.L ^ 50 := by
        dsimp [θ]; unfold potTheta
        have heq : (d : ℝ) * (1 / ((d : ℝ) * P.L ^ 100)) = 1 / P.L ^ 100 := by field_simp [hd0.ne']
        rw [heq, Real.sqrt_div zero_le_one, Real.sqrt_one, show P.L ^ 100 = (P.L ^ 50) ^ 2 by ring,
          Real.sqrt_sq (pow_nonneg P.L_pos.le 50)]
      have hA_le := fineA_le_1000_d P
      have ⟨hdG_exp, _, _, _⟩ := stageL_exp_dom P hL500
      have h1' : (20 * fineA P * P.L / P.G) * Real.exp (-P.L) ≤ 20000 * P.L := by
        have hfa : 20 * fineA P * P.L / P.G ≤ 20000 * ((d : ℝ) / P.G) * P.L := by
          have := div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_left hA_le (by norm_num : (0 : ℝ) ≤ 20)) P.L_pos.le) hG0.le
          linarith [show 20 * (1000 * (d : ℝ)) * P.L / P.G = 20000 * ((d : ℝ) / P.G) * P.L by ring]
        calc (20 * fineA P * P.L / P.G) * Real.exp (-P.L)
            ≤ (20000 * ((d : ℝ) / P.G) * P.L) * Real.exp (-P.L) := mul_le_mul_of_nonneg_right hfa (Real.exp_pos _).le
          _ ≤ (20000 * Real.exp P.L * P.L) * Real.exp (-P.L) := by
              refine mul_le_mul_of_nonneg_right ?_ (Real.exp_pos _).le
              exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hdG_exp (by norm_num)) P.L_pos.le
          _ = 20000 * P.L * (Real.exp P.L * Real.exp (-P.L)) := by ring
          _ = 20000 * P.L := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero, mul_one]
      rw [hsq]
      calc _ ≤ (20000 * P.L) * (1 / P.L ^ 50) := mul_le_mul_of_nonneg_right h1' (by positivity)
        _ = 20000 / P.L ^ 49 := by field_simp [P.L_pos.ne']
        _ ≤ 0.0002 := by
            rw [div_le_iff₀ (by positivity)]
            have hL49 : (500000 : ℝ) ^ 2 ≤ P.L ^ 49 :=
              le_trans (pow_le_pow_left₀ (by norm_num) hL500 2) (pow_le_pow_right₀ P.L_ge_one (by norm_num))
            nlinarith [show (500000 : ℝ) ^ 2 = 25 * 10 ^ 10 by norm_num]
    linarith
  have hhκ_le1 : P.h / P.κ ≤ 1 := by rw [stage_h_div_kappa_eq]; linarith
  -- (2) `J(u) ≤ 0.001` and `J(ξ₀) ≤ 1.01`:
  have hJu : potJ H₁ θ u ≤ 0.001 := by
    have ⟨hFu, hPu⟩ := hfine_comb x₀ hx₀_ball
    change scaledF P f m A (fineSigma P) u ≤ (1 - 1 / P.κ) * f x₀ + (1 / P.κ) * (radMin f P.G + P.h) at hFu
    change scaledP P m A (fineSigma P) u ≤ P.h / P.κ at hPu
    rw [hx₀_min] at hFu
    have hHu : cutoffH P f m A u = scaledF P f m A (fineSigma P) u := hH_eq_F u (le_trans hPu hhκ_le1)
    have hH1u : H₁ u ≤ 0.0001 := by
      dsimp [H₁]; unfold cutoffH1; rw [hHu, div_le_iff₀ hG0]
      have : (1 - 1 / P.κ) * radMin f P.G + (1 / P.κ) * (radMin f P.G + P.h) = radMin f P.G + P.h / P.κ := by ring
      rw [this, stage_h_div_kappa_eq] at hFu
      linarith
    linarith [hJ_gap u]
  have hJξ : potJ H₁ θ ξ₀ ≤ 1.01 := by
    have hc'_ball : radBase P.G • c ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase P.G) := by
      simp only [Metric.mem_closedBall, dist_zero_right, norm_smul, Real.norm_eq_abs, abs_of_pos (radBase_pos hG1)]
      have hc1 : ‖c‖ ≤ 1 := by simpa [UnitBall, Metric.mem_closedBall, dist_zero_right] using hc_ball
      exact mul_le_of_le_one_right (radBase_pos hG1).le hc1
    have hfc' : f (radBase P.G • c) ≤ radMin f P.G + P.G + radDelta P.G := by
      have hconv_f := hf.2.1.2 hc_ball zero_mem_unitBall
        (radBase_pos hG1).le (show (0 : ℝ) ≤ 1 - radBase P.G by unfold radBase; linarith [radDelta_pos hG0]) (by ring)
      simp only [smul_zero, add_zero, smul_eq_mul] at hconv_f
      have hfc01 := hf.2.2 c hc_ball
      have hf001 := hf.2.2 0 zero_mem_unitBall
      have h1 : radBase P.G * f c + (1 - radBase P.G) * f 0 ≤ f c + radDelta P.G := by
        unfold radBase at *; nlinarith [radDelta_pos hG0]
      have hinf_le : (⨅ x : UnitBall d, f x.1) ≤ radMin f P.G := (radMin_bounds hf hG0 hG1).2.1
      linarith
    have ⟨hFξ, hPξ⟩ := hfine_comb (radBase P.G • c) hc'_ball
    change scaledF P f m A (fineSigma P) ξ₀ ≤ (1 - 1 / P.κ) * f (radBase P.G • c) + (1 / P.κ) * (radMin f P.G + P.h) at hFξ
    change scaledP P m A (fineSigma P) ξ₀ ≤ P.h / P.κ at hPξ
    have hHξ : cutoffH P f m A ξ₀ = scaledF P f m A (fineSigma P) ξ₀ := hH_eq_F ξ₀ (le_trans hPξ hhκ_le1)
    have hH1ξ : H₁ ξ₀ ≤ 1.001 := by
      dsimp [H₁]; unfold cutoffH1; rw [hHξ, div_le_iff₀ hG0]
      have h1 : (1 - 1 / P.κ) * (radMin f P.G + P.G + radDelta P.G) + (1 / P.κ) * (radMin f P.G + P.h) =
          radMin f P.G + (1 - 1 / P.κ) * (P.G + radDelta P.G) + P.h / P.κ := by ring
      have h2 : (1 - 1 / P.κ) * f (radBase P.G • c) ≤ (1 - 1 / P.κ) * (radMin f P.G + P.G + radDelta P.G) :=
        mul_le_mul_of_nonneg_left hfc' h1κ0.le
      have h3 : (1 - 1 / P.κ) * (P.G + radDelta P.G) ≤ P.G + P.G / 100000 := by
        have hnn : 0 ≤ P.G + radDelta P.G := add_nonneg hG0.le (radDelta_pos hG0).le
        have hle := mul_le_of_le_one_left hnn h1κ1
        exact le_trans hle (by unfold radDelta; linarith)
      rw [stage_h_div_kappa_eq] at h1
      linarith [hFξ, h1, h2, h3, hG0]
    linarith [hJ_gap ξ₀]
  -- (3) Scale-1/2 bounds at `0`: `radMin ≤ F_{1/2}(0) ≤ radMin + h`, `P_{1/2}(0) ≤ h < 1`!
  have hF_half_0_le : scaledF P f m A (1 / 2) 0 ≤ radMin f P.G + P.h := by
    have h1 := convex_lip_stdGauss_scale_le (radExt_convexOn hf hG0 hG1)
      (fun x y => radExt_lipschitz hf hG0 hG1 x y) m A (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
    have hsc : scaledF P f m A (1 / 2) 0 = ∫ w, radExt f P.G (m + matApply A ((1 / 2 : ℝ) • w)) ∂stdGauss d := by
      unfold scaledF; simp
    rw [hsc]; exact le_trans h1 hgf.mean_le
  have hF_half_0_ge : radMin f P.G ≤ scaledF P f m A (1 / 2) 0 := by
    unfold scaledF
    calc radMin f P.G = ∫ _w, radMin f P.G ∂stdGauss d := by simp
      _ ≤ ∫ w, radExt f P.G (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w)) ∂stdGauss d :=
          integral_mono (integrable_const _) (scaledF_integrable P hf m A (1 / 2) 0)
            fun w => by linarith [radMin_add_penalty_le_radExt hf hG0 hG1 (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w)),
              radPenalty_nonneg hG0 (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w))]
  have hP_half_0_le : scaledP P m A (1 / 2) 0 ≤ P.h := by
    have h1 := integral_mono (scaledP_integrable P m A (1 / 2) 0)
      ((scaledF_integrable P hf m A (1 / 2) 0).sub (integrable_const _))
      fun w => show radPenalty P.G (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w)) ≤
          radExt f P.G (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w)) - radMin f P.G by
        linarith [radMin_add_penalty_le_radExt hf hG0 hG1 (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w))]
    change ∫ w, radPenalty P.G (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w)) ∂stdGauss d ≤
      ∫ w, (radExt f P.G (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w)) - radMin f P.G) ∂stdGauss d at h1
    rw [integral_sub (scaledF_integrable P hf m A (1 / 2) 0) (integrable_const _), integral_const, probReal_univ, one_smul] at h1
    change scaledP P m A (1 / 2) 0 ≤ scaledF P f m A (1 / 2) 0 - radMin f P.G at h1
    linarith
  have hP_half_0_lt1 : scaledP P m A (1 / 2) 0 < 1 := by linarith
  have h0_dom : (0 : EuclideanSpace ℝ (Fin d)) ∈ filterDom P m A :=
    ⟨by rw [norm_zero]; exact Nat.cast_nonneg _, hP_half_0_lt1.le⟩
  have hpsi_0 : |filterPsi P f m A f_r 0| ≤ 1 / 4 := by
    unfold filterPsi
    rw [abs_div, abs_of_pos hh0, div_le_iff₀ hh0, abs_sub_comm]
    unfold GoodRef at href; linarith
  have h0_S0 : (0 : EuclideanSpace ℝ (Fin d)) ∈ filterS0 P f m A f_r :=
    ⟨h0_dom, by linarith [(abs_le.mp hpsi_0).2]⟩
  have hfr_lo : -P.h / 4 ≤ f_r - radMin f P.G := by linarith [(abs_le.mp href).1]
  have hfr_hi : f_r - radMin f P.G ≤ 5 * P.h / 4 := by linarith [(abs_le.mp href).2]
  have hfr_abs : |f_r| ≤ 3 := by
    have hmin_bd := radMin_bounds hf hG0 hG1
    have hmin0 : 0 ≤ radMin f P.G := by
      have : 0 ≤ ⨅ x : UnitBall d, f x.1 := Real.iInf_nonneg fun x => (hf.2.2 x.1 x.2).1
      linarith [hmin_bd.2.1]
    have hmin1 : radMin f P.G ≤ 2 := by
      have hbdd : BddBelow (Set.range fun x : UnitBall d => f x.1) := ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
      have hinf1 : ⨅ x : UnitBall d, f x.1 ≤ 1 := le_trans (ciInf_le hbdd ⟨0, zero_mem_unitBall⟩) (hf.2.2 0 zero_mem_unitBall).2
      unfold radDelta at hmin_bd; linarith [hmin_bd.2.2]
    rw [abs_le]; constructor <;> linarith
  -- (4) `u / 2 ∈ E` and `ψ(u / 2) ≤ 2` (`main.tex` lines 1723–1725):
  have hEm_le : radExt f P.G m ≤ radMin f P.G + P.h :=
    le_trans (convex_lip_le_stdGauss_integral (radExt_convexOn hf hG0 hG1)
      (fun x y => radExt_lipschitz hf hG0 hG1 x y) m A) hgf.mean_le
  have hPm_le : radPenalty P.G m ≤ P.h := by
    linarith [radMin_add_penalty_le_radExt hf hG0 hG1 m]
  have hARu : m + matApply A (P.R • u) = (1 - 1 / P.κ) • x₀ + (1 / P.κ) • m := by
    dsimp [u]; unfold stageTargetU
    rw [smul_smul, mul_div_cancel₀ _ hR0.ne', matApply_smul, hA_inv (x₀ - m)]
    module
  have hEx_u : radExt f P.G (m + matApply A (P.R • u)) ≤ radMin f P.G + P.h / P.κ := by
    rw [hARu]
    have h1 := (radExt_convexOn hf hG0 hG1).2 (Set.mem_univ x₀) (Set.mem_univ m)
      h1κ0.le (show (0 : ℝ) ≤ 1 / P.κ by positivity) (by ring)
    simp only [smul_eq_mul] at h1
    have hx_n : ‖x₀‖ ≤ radBase P.G := by simpa [Metric.mem_closedBall, dist_zero_right] using hx₀_ball
    have hsc : radScale P.G x₀ = 1 := by unfold radScale; exact max_eq_left ((div_le_one (radBase_pos hG1)).mpr hx_n)
    have hex0 : radExt f P.G x₀ = radMin f P.G := by
      unfold radExt radProj radPenalty; rw [hsc]; simp [hx₀_min]
    rw [hex0] at h1
    have h2 := mul_le_mul_of_nonneg_left hEm_le (by positivity : (0 : ℝ) ≤ 1 / P.κ)
    linarith [show (1 - 1 / P.κ) * radMin f P.G + (1 / P.κ) * (radMin f P.G + P.h) = radMin f P.G + P.h / P.κ by ring]
  have hPx_u : radPenalty P.G (m + matApply A (P.R • u)) ≤ P.h / P.κ := by
    rw [hARu]
    have h1 := (radPenalty_convexOn hG0 hG1).2 (Set.mem_univ x₀) (Set.mem_univ m)
      h1κ0.le (show (0 : ℝ) ≤ 1 / P.κ by positivity) (by ring)
    simp only [smul_eq_mul] at h1
    have hx_n : ‖x₀‖ ≤ radBase P.G := by simpa [Metric.mem_closedBall, dist_zero_right] using hx₀_ball
    have hsc : radScale P.G x₀ = 1 := by unfold radScale; exact max_eq_left ((div_le_one (radBase_pos hG1)).mpr hx_n)
    have hpx0 : radPenalty P.G x₀ = 0 := by unfold radPenalty; rw [hsc]; ring
    rw [hpx0, mul_zero, zero_add] at h1
    calc radPenalty P.G ((1 - 1 / P.κ) • x₀ + (1 / P.κ) • m) ≤ (1 / P.κ) * P.h :=
          le_trans h1 (mul_le_mul_of_nonneg_left hPm_le (by positivity))
      _ = P.h / P.κ := by ring
  have hmid_pt : ∀ w : EuclideanSpace ℝ (Fin d),
      m + matApply A (P.R • ((1 / 2 : ℝ) • u) + (1 / 2 : ℝ) • w) =
        (1 / 2 : ℝ) • (m + matApply A (P.R • u)) + (1 / 2 : ℝ) • (m + matApply A w) := fun w => by
    rw [smul_comm P.R (1 / 2 : ℝ) u, ← smul_add, matApply_smul, matApply_add]
    module
  have he_int : Integrable (fun w => radExt f P.G (m + matApply A w)) (stdGauss d) := by
    have := scaledF_integrable P hf m A (1 : ℝ) 0; simpa [smul_zero, zero_add, one_smul] using this
  have hp_int : Integrable (fun w => radPenalty P.G (m + matApply A w)) (stdGauss d) := by
    have := scaledP_integrable P m A (1 : ℝ) 0; simpa [smul_zero, zero_add, one_smul] using this
  have hp_mean : ∫ w, radPenalty P.G (m + matApply A w) ∂stdGauss d ≤ P.h := by
    have h1 := integral_mono hp_int (he_int.sub (integrable_const _))
      fun w => show radPenalty P.G (m + matApply A w) ≤ radExt f P.G (m + matApply A w) - radMin f P.G by
        linarith [radMin_add_penalty_le_radExt hf hG0 hG1 (m + matApply A w)]
    change ∫ w, radPenalty P.G (m + matApply A w) ∂stdGauss d ≤
      ∫ w, (radExt f P.G (m + matApply A w) - radMin f P.G) ∂stdGauss d at h1
    rw [integral_sub he_int (integrable_const _), integral_const, probReal_univ, one_smul] at h1
    linarith [hgf.mean_le]
  have hu2_dom : (1 / 2 : ℝ) • u ∈ filterDom P m A := by
    refine ⟨?_, ?_⟩
    · rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]; linarith [norm_nonneg u]
    · unfold scaledP; simp_rw [hmid_pt]
      have hpt : ∀ w, radPenalty P.G ((1 / 2 : ℝ) • (m + matApply A (P.R • u)) + (1 / 2 : ℝ) • (m + matApply A w)) ≤
          (1 / 2 : ℝ) * (P.h / P.κ) + (1 / 2 : ℝ) * radPenalty P.G (m + matApply A w) := fun w => by
        have h1 := (radPenalty_convexOn hG0 hG1).2 (Set.mem_univ (m + matApply A (P.R • u)))
          (Set.mem_univ (m + matApply A w)) (show (0 : ℝ) ≤ 1 / 2 by norm_num) (show (0 : ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
        simp only [smul_eq_mul] at h1; linarith
      have hint_l : Integrable (fun w => radPenalty P.G ((1 / 2 : ℝ) • (m + matApply A (P.R • u)) + (1 / 2 : ℝ) • (m + matApply A w))) (stdGauss d) := by
        simp_rw [← hmid_pt]; exact scaledP_integrable P m A (1 / 2) ((1 / 2 : ℝ) • u)
      calc _ ≤ ∫ w, ((1 / 2 : ℝ) * (P.h / P.κ) + (1 / 2 : ℝ) * radPenalty P.G (m + matApply A w)) ∂stdGauss d :=
            integral_mono hint_l ((integrable_const _).add (hp_int.const_mul _)) hpt
        _ = (1 / 2 : ℝ) * (P.h / P.κ) + (1 / 2 : ℝ) * ∫ w, radPenalty P.G (m + matApply A w) ∂stdGauss d := by
            rw [integral_add (integrable_const _) (hp_int.const_mul _), integral_const, probReal_univ, one_smul, integral_const_mul]
        _ ≤ (1 / 2 : ℝ) * (P.h / P.κ) + (1 / 2 : ℝ) * P.h := by linarith
        _ ≤ 1 := by linarith [hh1, hhκ_le1]
  have hu2_psi : filterPsi P f m A f_r ((1 / 2 : ℝ) • u) ≤ 2 := by
    have hF_u2 : scaledF P f m A (1 / 2) ((1 / 2 : ℝ) • u) ≤ radMin f P.G + ((1 + 1 / P.κ) / 2) * P.h := by
      unfold scaledF; simp_rw [hmid_pt]
      have hpt : ∀ w, radExt f P.G ((1 / 2 : ℝ) • (m + matApply A (P.R • u)) + (1 / 2 : ℝ) • (m + matApply A w)) ≤
          (1 / 2 : ℝ) * (radMin f P.G + P.h / P.κ) + (1 / 2 : ℝ) * radExt f P.G (m + matApply A w) := fun w => by
        have h1 := (radExt_convexOn hf hG0 hG1).2 (Set.mem_univ (m + matApply A (P.R • u)))
          (Set.mem_univ (m + matApply A w)) (show (0 : ℝ) ≤ 1 / 2 by norm_num) (show (0 : ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
        simp only [smul_eq_mul] at h1; linarith
      have hint_l : Integrable (fun w => radExt f P.G ((1 / 2 : ℝ) • (m + matApply A (P.R • u)) + (1 / 2 : ℝ) • (m + matApply A w))) (stdGauss d) := by
        simp_rw [← hmid_pt]; exact scaledF_integrable P hf m A (1 / 2) ((1 / 2 : ℝ) • u)
      calc _ ≤ ∫ w, ((1 / 2 : ℝ) * (radMin f P.G + P.h / P.κ) + (1 / 2 : ℝ) * radExt f P.G (m + matApply A w)) ∂stdGauss d :=
            integral_mono hint_l ((integrable_const _).add (he_int.const_mul _)) hpt
        _ = (1 / 2 : ℝ) * (radMin f P.G + P.h / P.κ) + (1 / 2 : ℝ) * ∫ w, radExt f P.G (m + matApply A w) ∂stdGauss d := by
            rw [integral_add (integrable_const _) (he_int.const_mul _), integral_const, probReal_univ, one_smul, integral_const_mul]
        _ ≤ (1 / 2 : ℝ) * (radMin f P.G + P.h / P.κ) + (1 / 2 : ℝ) * (radMin f P.G + P.h) := by linarith [hgf.mean_le]
        _ = radMin f P.G + ((1 + 1 / P.κ) / 2) * P.h := by ring
    unfold filterPsi; rw [div_le_iff₀ hh0]
    have hκ_inv : 1 / P.κ ≤ 1 := by rw [div_le_one hκ0]; linarith
    nlinarith [hF_u2, hfr_lo, hh0]
  -- (5) Gaussian width bound `gaussWidth S₀ ≤ √d L⁶` via `filterS0_gaussWidth_le`!
  have hw_S0 : gaussWidth (filterS0 P f m A f_r) ≤ Real.sqrt (d : ℝ) * P.L ^ 6 :=
    filterS0_gaussWidth_le P hf hgf h0_S0 hfr_hi hEm_le
  exact ⟨hu_norm, hξ_norm, hJu, hJξ, hP_half_0_lt1, h0_dom, h0_S0, hpsi_0, hfr_lo, hfr_hi, hfr_abs, hu2_dom, hu2_psi, hw_S0⟩

/-! #### Reference Estimator Kernel `refEstKernel` (`main.tex` lines 1710–1713) -/

/-- Number of reads for reference estimation `n_r = ⌈L⁶ / h²⌉`. -/
noncomputable def refSteps (P : StageParams d) : ℕ :=
  Nat.ceil (P.L ^ 6 / P.h ^ 2)

lemma refSteps_pos (P : StageParams d) : 0 < refSteps P :=
  Nat.ceil_pos.mpr (div_pos (pow_pos P.L_pos 6) (sq_pos_of_pos P.h_pos))

lemma refSteps_ge (P : StageParams d) : P.L ^ 6 / P.h ^ 2 ≤ (refSteps P : ℝ) :=
  Nat.le_ceil _

lemma refSteps_le (P : StageParams d) : (refSteps P : ℝ) ≤ 2 * P.L ^ 6 / P.h ^ 2 := by
  have h1 : (refSteps P : ℝ) ≤ P.L ^ 6 / P.h ^ 2 + 1 := (Nat.ceil_lt_add_one (by positivity)).le
  have hge1 : 1 ≤ P.L ^ 6 / P.h ^ 2 := by
    rw [one_le_div (sq_pos_of_pos P.h_pos)]
    have hL6 : 1 ≤ P.L ^ 6 := one_le_pow₀ P.L_ge_one
    have hh2 : P.h ^ 2 ≤ 1 := by nlinarith [P.h_pos, P.h_le_cent]
    linarith
  linarith [show 2 * P.L ^ 6 / P.h ^ 2 = P.L ^ 6 / P.h ^ 2 + P.L ^ 6 / P.h ^ 2 by ring]

/-- Lightweight 1-play Gaussian-step machine builder that compiles cleanly into a `HaltingKernel d 1 S S`
with zero active plays whenever `¬active s` (via `isDone s := s.2` on `S × Bool`). -/
structure GaussStepMachine (d : ℕ) (S : Type) [MeasurableSpace S] where
  act : S → EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)
  active : S → Prop
  upd : S → EuclideanSpace ℝ (Fin d) → Bool → S
  act_mem : ∀ s W, act s W ∈ UnitBall d
  act_meas : Measurable (fun p : S × EuclideanSpace ℝ (Fin d) => act p.1 p.2)
  active_meas : MeasurableSet {s : S | active s}
  upd_meas : Measurable (fun p : (S × EuclideanSpace ℝ (Fin d)) × Bool => upd p.1.1 p.1.2 p.2)

/-- Compile a `GaussStepMachine d S` into a `HaltingKernel d 1 S S`.
When `active s` holds, takes 1 active play with `act s (c.1 0)` and outputs `upd s (c.1 0) b`.
When `¬active s` holds, starts already `isDone = true`, uses `0` active plays, and outputs `s`. -/
noncomputable def GaussStepMachine.toHaltingKernel {S : Type} [MeasurableSpace S]
    (sm : GaussStepMachine d S) : HaltingKernel d 1 S S where
  State := S × Bool
  measState := inferInstance
  sm :=
    { act := fun s c => sm.act s.1 (c.1 0)
      act_mem := fun s c => sm.act_mem s.1 (c.1 0)
      act_meas := sm.act_meas.comp
        ((measurable_fst.comp measurable_fst).prodMk ((measurable_pi_apply 0).comp (measurable_fst.comp measurable_snd)))
      next := fun s c b => if s.2 = true then s else (sm.upd s.1 (c.1 0) b, true)
      next_meas := by
        have hdone : Measurable (fun p : (S × Bool) × StepCoin d × Bool => p.1.2) :=
          measurable_snd.comp measurable_fst
        have harg : Measurable (fun p : (S × Bool) × StepCoin d × Bool => ((p.1.1, p.2.1.1 0), p.2.2)) :=
          ((measurable_fst.comp measurable_fst).prodMk
            ((measurable_pi_apply 0).comp (measurable_fst.comp (measurable_fst.comp measurable_snd)))).prodMk
            (measurable_snd.comp measurable_snd)
        have hupd : Measurable (fun p : (S × Bool) × StepCoin d × Bool => sm.upd p.1.1 (p.2.1.1 0) p.2.2) :=
          meas_comp_eq_pf sm.upd_meas harg (fun _ => rfl)
        exact Measurable.ite (hdone (measurableSet_singleton true)) measurable_fst (hupd.prodMk measurable_const) }
  init := fun s => (s, !@decide (sm.active s) (Classical.propDecidable _))
  init_meas := by
    classical
    have hd : Measurable (fun s : S => !@decide (sm.active s) (Classical.propDecidable _)) := by
      have heq : (fun s : S => !@decide (sm.active s) (Classical.propDecidable _)) =
          fun s => if sm.active s then false else true :=
        funext fun s => by by_cases h : sm.active s <;> simp [h]
      rw [heq]; exact Measurable.ite sm.active_meas measurable_const measurable_const
    exact measurable_id.prodMk hd
  isDone := Prod.snd
  isDone_meas := measurable_snd
  isDone_absorbing := fun s c b h => by simp [h]
  done_at_N := fun s τ => by
    dsimp only [StateMachine.runState]
    by_cases h : sm.active s
    · have hdec : (!@decide (sm.active s) (Classical.propDecidable _)) = false := by
        rw [@decide_eq_true (sm.active s) (Classical.propDecidable _) h]; rfl
      rw [hdec]; rfl
    · have hdec : (!@decide (sm.active s) (Classical.propDecidable _)) = true := by
        rw [@decide_eq_false (sm.active s) (Classical.propDecidable _) h]; rfl
      rw [hdec]; rfl
  out := Prod.fst
  out_meas := measurable_fst

lemma GaussStepMachine.toHaltingKernel_output_active {S : Type} [MeasurableSpace S]
    (sm : GaussStepMachine d S) {s : S} (hact : sm.active s) (τ : Transcript d 1) :
    sm.toHaltingKernel.output s τ = sm.upd s ((τ 0).1.1 0) (τ 0).2 := by
  unfold HaltingKernel.output GaussStepMachine.toHaltingKernel StateMachine.runState
  dsimp only
  have hdec : (!@decide (sm.active s) (Classical.propDecidable _)) = false := by
    rw [@decide_eq_true (sm.active s) (Classical.propDecidable _) hact]; rfl
  rw [hdec]; rfl

lemma GaussStepMachine.toHaltingKernel_output_inactive {S : Type} [MeasurableSpace S]
    (sm : GaussStepMachine d S) {s : S} (hnot : ¬sm.active s) (τ : Transcript d 1) :
    sm.toHaltingKernel.output s τ = s := by
  unfold HaltingKernel.output GaussStepMachine.toHaltingKernel StateMachine.runState
  dsimp only
  have hdec : (!@decide (sm.active s) (Classical.propDecidable _)) = true := by
    rw [@decide_eq_false (sm.active s) (Classical.propDecidable _) hnot]; rfl
  rw [hdec]; rfl

lemma GaussStepMachine.toHaltingKernel_activeCost_active {S : Type} [MeasurableSpace S]
    (sm : GaussStepMachine d S) {s : S} (hact : sm.active s)
    (f : EuclideanSpace ℝ (Fin d) → ℝ) (τ : Transcript d 1) :
    sm.toHaltingKernel.activeCost s f τ = f (sm.act s ((τ 0).1.1 0)) - ⨅ x : UnitBall d, f x.1 := by
  unfold HaltingKernel.activeCost
  rw [Fin.sum_univ_one]
  unfold GaussStepMachine.toHaltingKernel HaltingKernel.stateAt HaltingKernel.toBM StateMachine.toBinarizedMachine machineAction
  dsimp only [StateMachine.runState]
  have hdec : (!@decide (sm.active s) (Classical.propDecidable _)) = false := by
    rw [@decide_eq_true (sm.active s) (Classical.propDecidable _) hact]; rfl
  simp only [hdec, Bool.false_eq_true, ↓reduceIte]

lemma GaussStepMachine.toHaltingKernel_activeCost_inactive {S : Type} [MeasurableSpace S]
    (sm : GaussStepMachine d S) {s : S} (hnot : ¬sm.active s)
    (f : EuclideanSpace ℝ (Fin d) → ℝ) (τ : Transcript d 1) :
    sm.toHaltingKernel.activeCost s f τ = 0 := by
  unfold HaltingKernel.activeCost
  rw [Fin.sum_univ_one]
  unfold GaussStepMachine.toHaltingKernel HaltingKernel.stateAt
  dsimp only [StateMachine.runState]
  have hdec : (!@decide (sm.active s) (Classical.propDecidable _)) = true := by
    rw [@decide_eq_false (sm.active s) (Classical.propDecidable _) hnot]; rfl
  simp only [hdec, ↓reduceIte]

lemma GaussStepMachine.toHaltingKernel_integral_of_integrable {S : Type} [MeasurableSpace S]
    (sm : GaussStepMachine d S) (s : S) {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {g : EuclideanSpace ℝ (Fin d) → Bool → ℝ} (hg_meas : Measurable (Function.uncurry g))
    (hg_int : Integrable (fun W : EuclideanSpace ℝ (Fin d) => |g W true| + |g W false|) (stdGauss d)) :
    ∫ τ, g ((τ 0).1.1 0) (τ 0).2 ∂canMeasure (sm.toHaltingKernel.toBM s) f =
      ∫ W, (f (sm.act s W) * g W true + (1 - f (sm.act s W)) * g W false) ∂stdGauss d := by
  let M := sm.toHaltingKernel.toBM s
  have hmp := measurePreserving_stepCoin_gauss0 d
  have hdomW_m : Measurable (fun W : EuclideanSpace ℝ (Fin d) => |g W true| + |g W false|) :=
    (continuous_abs.measurable.comp (hg_meas.comp (measurable_id.prodMk measurable_const))).add
      (continuous_abs.measurable.comp (hg_meas.comp (measurable_id.prodMk measurable_const)))
  have hbase_int : Integrable (fun τ : Transcript d 1 => canDensity M f τ * g ((τ 0).1.1 0) (τ 0).2)
      (baseMeasure d 1) := by
    have hdom_c : Integrable (fun c : StepCoin d => |g (c.1 0) true| + |g (c.1 0) false|) (stepCoinLaw d) := by
      have h1 := (MeasureTheory.integrable_map_measure (μ := stepCoinLaw d) (f := fun c : StepCoin d => c.1 0)
        (g := fun W : EuclideanSpace ℝ (Fin d) => |g W true| + |g W false|)
        (by rw [hmp.map_eq]; exact hg_int.aestronglyMeasurable) hmp.measurable.aemeasurable).mp
        (by rwa [hmp.map_eq])
      exact h1
    have hdom_base : Integrable (fun τ : Transcript d 1 => |g ((τ 0).1.1 0) true| + |g ((τ 0).1.1 0) false|)
        (baseMeasure d 1) := by
      let e : Transcript d 1 ≃ᵐ StepCoin d × Bool :=
        MeasurableEquiv.piUnique (fun _ : Fin 1 => StepCoin d × Bool)
      have he_mp : MeasurePreserving e (baseMeasure d 1)
          ((stepCoinLaw d).prod (Measure.count : Measure Bool)) :=
        MeasureTheory.measurePreserving_piUnique
          (fun _ : Fin 1 => (stepCoinLaw d).prod (Measure.count : Measure Bool))
      have hprod_int : Integrable (fun p : StepCoin d × Bool => |g (p.1.1 0) true| + |g (p.1.1 0) false|)
          ((stepCoinLaw d).prod (Measure.count : Measure Bool)) :=
        hdom_c.comp_fst (Measure.count : Measure Bool)
      have hcomp := (he_mp.integrable_comp_emb e.measurableEmbedding (g := fun p : StepCoin d × Bool =>
        |g (p.1.1 0) true| + |g (p.1.1 0) false|)).mpr hprod_int
      exact hcomp
    have hmul_m : Measurable (fun τ : Transcript d 1 => canDensity M f τ * g ((τ 0).1.1 0) (τ 0).2) := by
      have harg : Measurable (fun τ : Transcript d 1 => ((τ 0).1.1 0, (τ 0).2)) :=
        ((measurable_pi_apply (0 : ℕ)).comp (measurable_fst.comp (measurable_fst.comp (measurable_pi_apply (0 : Fin 1))))).prodMk
          (measurable_snd.comp (measurable_pi_apply (0 : Fin 1)))
      exact (canDensity_measurable M hf).mul (meas_comp_eq_pf hg_meas harg (fun _ => rfl))
    refine hdom_base.mono' hmul_m.aestronglyMeasurable (Filter.Eventually.of_forall fun τ => ?_)
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (canDensity_nonneg M hf τ)]
    have h1 := canDensity_le_one M hf τ
    cases hb : (τ 0).2
    · exact le_trans (mul_le_of_le_one_left (abs_nonneg _) h1) (by linarith [abs_nonneg (g ((τ 0).1.1 0) true)])
    · exact le_trans (mul_le_of_le_one_left (abs_nonneg _) h1) (by linarith [abs_nonneg (g ((τ 0).1.1 0) false)])
  rw [integral_canMeasure_eq M hf, integral_baseMeasure_one _ hbase_int]
  have hrew : ∀ c : StepCoin d,
      canDensity M f (fun _ => (c, true)) * g (c.1 0) true + canDensity M f (fun _ => (c, false)) * g (c.1 0) false =
      f (sm.act s (c.1 0)) * g (c.1 0) true + (1 - f (sm.act s (c.1 0))) * g (c.1 0) false := fun c => by
    have h0 : ∀ b : Bool, takeTranscript (0 : ℕ) (by omega : 0 ≤ 1) (fun _ : Fin 1 => (c, b)) = Fin.elim0 :=
      fun _ => funext fun i => Fin.elim0 i
    have hact : M.choose 0 Fin.elim0 c = sm.act s (c.1 0) := by
      dsimp [M, HaltingKernel.toBM, StateMachine.toBinarizedMachine, GaussStepMachine.toHaltingKernel, StateMachine.runState]
    simp [canDensity, machineAction, bernFactor, h0, hact]
  simp_rw [hrew]
  have hfm : Measurable (fun W : EuclideanSpace ℝ (Fin d) =>
      f (sm.act s W) * g W true + (1 - f (sm.act s W)) * g W false) :=
    ((hf.1.comp (sm.act_meas.comp (measurable_const.prodMk measurable_id))).mul
      (hg_meas.comp (measurable_id.prodMk measurable_const))).add
      ((measurable_const.sub (hf.1.comp (sm.act_meas.comp (measurable_const.prodMk measurable_id)))).mul
        (hg_meas.comp (measurable_id.prodMk measurable_const)))
  have hmap := MeasureTheory.integral_map (μ := stepCoinLaw d)
    hmp.measurable.aemeasurable (by rw [hmp.map_eq]; exact hfm.aestronglyMeasurable)
  rw [hmp.map_eq] at hmap
  exact hmap.symm

lemma GaussStepMachine.toHaltingKernel_integral {S : Type} [MeasurableSpace S]
    (sm : GaussStepMachine d S) (s : S) {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {g : EuclideanSpace ℝ (Fin d) → Bool → ℝ} (hg_meas : Measurable (Function.uncurry g))
    {C : ℝ} (hg_bd : ∀ W b, |g W b| ≤ C) :
    ∫ τ, g ((τ 0).1.1 0) (τ 0).2 ∂canMeasure (sm.toHaltingKernel.toBM s) f =
      ∫ W, (f (sm.act s W) * g W true + (1 - f (sm.act s W)) * g W false) ∂stdGauss d := by
  refine sm.toHaltingKernel_integral_of_integrable s hf hg_meas ?_
  have hm : Measurable (fun W : EuclideanSpace ℝ (Fin d) => |g W true| + |g W false|) :=
    (continuous_abs.measurable.comp (hg_meas.comp (measurable_id.prodMk measurable_const))).add
      (continuous_abs.measurable.comp (hg_meas.comp (measurable_id.prodMk measurable_const)))
  exact Integrable.of_bound hm.aestronglyMeasurable (2 * max C 0) (Filter.Eventually.of_forall fun W => by
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    linarith [hg_bd W true, hg_bd W false, le_max_left C 0])

/-- Single-play reference read state machine (`1` active play when `P_{1/2}(0) ≤ 1`, `0` otherwise). -/
noncomputable def refStepSM (P : StageParams d) :
    GaussStepMachine d ((EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ) × ℝ) where
  act s w :=
    if scaledP P s.1.1 s.1.2 (1 / 2) 0 ≤ 1 then
      radProj P.G (s.1.1 + matApply s.1.2 ((1 / 2 : ℝ) • w))
    else 0
  active s := scaledP P s.1.1 s.1.2 (1 / 2) 0 ≤ 1
  upd s w b :=
    if scaledP P s.1.1 s.1.2 (1 / 2) 0 ≤ 1 then
      let x := s.1.1 + matApply s.1.2 ((1 / 2 : ℝ) • w)
      let u := if ‖w‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L then
        min (8 * P.L) (radScale P.G x * (if b then (1 : ℝ) else 0)) else 0
      (s.1, s.2 + u)
    else s
  act_mem s w := by
    by_cases h : scaledP P s.1.1 s.1.2 (1 / 2) 0 ≤ 1
    · simp only [h, ↓reduceIte]; exact radProj_mem_unitBall P.hG0 P.hG1 _
    · simp only [h, ↓reduceIte]; exact zero_mem_unitBall
  act_meas := by
    have hP0 : Measurable (fun p : ((EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ) × ℝ) × EuclideanSpace ℝ (Fin d) =>
        scaledP P p.1.1.1 p.1.1.2 (1 / 2) 0) :=
      meas_comp_eq_pf (measurable_scaledP_joint P (1 / 2))
        ((measurable_fst.comp (measurable_fst.comp measurable_fst)).prodMk
          ((measurable_snd.comp (measurable_fst.comp measurable_fst)).prodMk measurable_const))
        (fun _ => rfl)
    have hx : Measurable (fun p : ((EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ) × ℝ) × EuclideanSpace ℝ (Fin d) =>
        p.1.1.1 + matApply p.1.1.2 ((1 / 2 : ℝ) • p.2)) :=
      (measurable_fst.comp (measurable_fst.comp measurable_fst)).add
        (measurable_matApply_pair.comp
          ((measurable_snd.comp (measurable_fst.comp measurable_fst)).prodMk
            (measurable_snd.const_smul (1 / 2 : ℝ))))
    exact Measurable.ite (measurableSet_le hP0 measurable_const)
      (continuous_radProj.measurable.comp hx) measurable_const
  active_meas := by
    have hP0 : Measurable (fun s : (EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ) × ℝ =>
        scaledP P s.1.1 s.1.2 (1 / 2) 0) :=
      meas_comp_eq_pf (measurable_scaledP_joint P (1 / 2))
        ((measurable_fst.comp measurable_fst).prodMk
          ((measurable_snd.comp measurable_fst).prodMk measurable_const))
        (fun _ => rfl)
    exact measurableSet_le hP0 measurable_const
  upd_meas := by
    have hP0 : Measurable (fun p : (((EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ) × ℝ) × EuclideanSpace ℝ (Fin d)) × Bool =>
        scaledP P p.1.1.1.1 p.1.1.1.2 (1 / 2) 0) :=
      meas_comp_eq_pf (measurable_scaledP_joint P (1 / 2))
        ((measurable_fst.comp (measurable_fst.comp (measurable_fst.comp measurable_fst))).prodMk
          ((measurable_snd.comp (measurable_fst.comp (measurable_fst.comp measurable_fst))).prodMk measurable_const))
        (fun _ => rfl)
    have hx : Measurable (fun p : (((EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ) × ℝ) × EuclideanSpace ℝ (Fin d)) × Bool =>
        p.1.1.1.1 + matApply p.1.1.1.2 ((1 / 2 : ℝ) • p.1.2)) :=
      (measurable_fst.comp (measurable_fst.comp (measurable_fst.comp measurable_fst))).add
        (measurable_matApply_pair.comp
          ((measurable_snd.comp (measurable_fst.comp (measurable_fst.comp measurable_fst))).prodMk
            ((measurable_snd.comp measurable_fst).const_smul (1 / 2 : ℝ))))
    have hb : Measurable (fun p : (((EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ) × ℝ) × EuclideanSpace ℝ (Fin d)) × Bool =>
        if p.2 then (1 : ℝ) else 0) :=
      Measurable.ite (measurable_snd (measurableSet_singleton true)) measurable_const measurable_const
    have hrad : Measurable (fun p : (((EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ) × ℝ) × EuclideanSpace ℝ (Fin d)) × Bool =>
        radScale P.G (p.1.1.1.1 + matApply p.1.1.1.2 ((1 / 2 : ℝ) • p.1.2))) :=
      (measurable_const.max (hx.norm.div_const (radBase P.G)))
    have hu : Measurable (fun p : (((EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ) × ℝ) × EuclideanSpace ℝ (Fin d)) × Bool =>
        if ‖p.1.2‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L then
          min (8 * P.L) (radScale P.G (p.1.1.1.1 + matApply p.1.1.1.2 ((1 / 2 : ℝ) • p.1.2)) * (if p.2 then (1 : ℝ) else 0))
        else 0) :=
      Measurable.ite (measurableSet_le (measurable_snd.comp measurable_fst).norm measurable_const)
        (measurable_const.min (hrad.mul hb)) measurable_const
    exact Measurable.ite (measurableSet_le hP0 measurable_const)
      ((measurable_fst.comp (measurable_fst.comp measurable_fst)).prodMk
        ((measurable_snd.comp (measurable_fst.comp measurable_fst)).add hu))
      (measurable_fst.comp measurable_fst)

/-- Single-step reference read halting kernel (`1` play). -/
noncomputable def refStepKernel (P : StageParams d) :
    HaltingKernel d 1
      ((EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ) × ℝ)
      ((EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ) × ℝ) :=
  (refStepSM P).toHaltingKernel

/-- Full reference estimator kernel (`refSteps P = ⌈L⁶ / h²⌉` reads):
takes `(m, A)` and outputs `f_r ≈ F_{1/2}(0)` (`main.tex` lines 1710–1713). -/
noncomputable def refEstKernel (P : StageParams d) :
    HaltingKernel d (1 * refSteps P) (EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ) ℝ :=
  ((iterKernel (refStepKernel P) (refSteps P)).comapIn
    (fun p : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ => (p, (0 : ℝ)))
    (measurable_id.prodMk measurable_const)).mapOut
    (fun st => (refSteps P : ℝ)⁻¹ * st.2 + scaledP P st.1.1 st.1.2 (1 / 2) 0)
    ((measurable_snd.const_mul _).add
      (meas_comp_eq_pf (measurable_scaledP_joint P (1 / 2))
        ((measurable_fst.comp measurable_fst).prodMk ((measurable_snd.comp measurable_fst).prodMk measurable_const))
        (fun _ => rfl)))

/-- **Reference Estimator Specification (`refEstKernel_spec`, `main.tex` lines 1710–1713)**:
On any `GoodFrame P f c m A` (`500000 ≤ P.L`):
1. `P(¬GoodRef P f m A f_r) ≤ exp(-L²)` (i.e. `|f_r - F_{1/2}(0)| ≤ h / 4` w.p. `≥ 1 - exp(-L²)`),
2. Expected active play cost `≤ 4 L⁶ / h`. -/
theorem refEstKernel_spec (P : StageParams d) (hL500 : 500000 ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (hgf : GoodFrame P f c m A) :
    let μ := canMeasure ((refEstKernel P).toBM (m, A)) f
    (μ {τ | ¬GoodRef P f m A ((refEstKernel P).output (m, A) τ)}).toReal ≤ Real.exp (-P.L ^ 2) ∧
    ∫ τ, (refEstKernel P).activeCost (m, A) f τ ∂μ ≤ 4 * P.L ^ 6 / P.h := by
  intro μ
  have hd0 := P.d_pos; have hL0 := P.L_pos; have hG0 := P.hG0; have hG1 := P.hG1
  have hh0 := P.h_pos; have hh1 := P.h_le_cent
  let nr := refSteps P
  have hnr_pos : (0 : ℝ) < nr := Nat.cast_pos.mpr (refSteps_pos P)
  -- `F_{1/2}(0) ≤ f₀ + h` and `P_{1/2}(0) ≤ h < 1` and `‖m‖ ≤ 2`:
  have hF_le : scaledF P f m A (1 / 2) 0 ≤ radMin f P.G + P.h := by
    have h1 := convex_lip_stdGauss_scale_le (radExt_convexOn hf hG0 hG1)
      (fun x y => radExt_lipschitz hf hG0 hG1 x y) m A (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
    have hsc : scaledF P f m A (1 / 2) 0 = ∫ w, radExt f P.G (m + matApply A ((1 / 2 : ℝ) • w)) ∂stdGauss d := by
      unfold scaledF; simp
    rw [hsc]; exact le_trans h1 hgf.mean_le
  have hP0_le : scaledP P m A (1 / 2) 0 ≤ 1 := by
    have h1 := integral_mono (scaledP_integrable P m A (1 / 2) 0)
      ((scaledF_integrable P hf m A (1 / 2) 0).sub (integrable_const _))
      fun w => by dsimp only [Pi.sub_apply]; linarith [radMin_add_penalty_le_radExt hf hG0 hG1 (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w))]
    change ∫ w, radPenalty P.G (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w)) ∂stdGauss d ≤
      ∫ w, (radExt f P.G (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w)) - radMin f P.G) ∂stdGauss d at h1
    rw [integral_sub (scaledF_integrable P hf m A (1 / 2) 0) (integrable_const _), integral_const, probReal_univ, one_smul] at h1
    change scaledP P m A (1 / 2) 0 ≤ scaledF P f m A (1 / 2) 0 - radMin f P.G at h1
    linarith
  have hm_norm : ‖m‖ ≤ 2 := by
    have hEm := le_trans (convex_lip_le_stdGauss_integral (radExt_convexOn hf hG0 hG1)
      (fun x y => radExt_lipschitz hf hG0 hG1 x y) m A) hgf.mean_le
    have hPm : radPenalty P.G m ≤ 10 := by linarith [radMin_add_penalty_le_radExt hf hG0 hG1 m]
    exact norm_le_two_of_radPenalty_le hG0 hG1 hPm
  -- Single-read unknown variable `uRead w b` and its exact conditional mean `μ_u`:
  let uRead : EuclideanSpace ℝ (Fin d) → Bool → ℝ := fun w b =>
    if ‖w‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L then
      min (8 * P.L) (radScale P.G (m + matApply A ((1 / 2 : ℝ) • w)) * (if b then (1 : ℝ) else 0))
    else 0
  have huRead_bd : ∀ w b, 0 ≤ uRead w b ∧ uRead w b ≤ 8 * P.L := fun w b => by
    dsimp [uRead]; by_cases hw : ‖w‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L
    · simp only [hw, ↓reduceIte]
      refine ⟨le_min (by positivity) (mul_nonneg (radScale_pos P.G _).le (by cases b <;> norm_num)), min_le_left _ _⟩
    · simp only [hw, ↓reduceIte]; exact ⟨le_rfl, by positivity⟩
  have hrad_on_trunc : ∀ w : EuclideanSpace ℝ (Fin d), ‖w‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L →
      radScale P.G (m + matApply A ((1 / 2 : ℝ) • w)) ≤ 8 * P.L := fun w hw => by
    have hAw : ‖matApply A ((1 / 2 : ℝ) • w)‖ ≤ 2 * P.L := by
      calc ‖matApply A ((1 / 2 : ℝ) • w)‖ ≤ matOpNorm A * ‖(1 / 2 : ℝ) • w‖ := norm_matApply_le A _
        _ ≤ (2 / Real.sqrt (d : ℝ)) * ((1 / 2 : ℝ) * (2 * Real.sqrt (d : ℝ) * P.L)) := by
            rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
            exact mul_le_mul hgf.opNorm_le (mul_le_mul_of_nonneg_left hw (by norm_num)) (by positivity) (by positivity)
        _ = 2 * P.L := by field_simp [(Real.sqrt_pos.mpr hd0).ne']
    have hxn : ‖m + matApply A ((1 / 2 : ℝ) • w)‖ ≤ 2 + 2 * P.L :=
      le_trans (norm_add_le _ _) (add_le_add hm_norm hAw)
    unfold radScale; refine max_le (by linarith) ?_
    rw [div_le_iff₀ (radBase_pos hG1)]
    have hb := radBase_ge_half hG1
    nlinarith
  -- Single-step expectation of `uRead` and `activeCost` under `refStepKernel P`:
  let μ_u : ℝ := ∫ w, (if ‖w‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L then
      radScale P.G (m + matApply A ((1 / 2 : ℝ) • w)) * f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w)))
    else 0) ∂stdGauss d
  have hstep_eval : ∀ r : ℝ,
      let μ1 := canMeasure ((refStepKernel P).toBM ((m, A), r)) f
      (∀ τ : Transcript d 1, ((refStepKernel P).output ((m, A), r) τ).1 = (m, A) ∧
        ((refStepKernel P).output ((m, A), r) τ).2 = r + uRead ((τ 0).1.1 0) (τ 0).2) ∧
      (∫ τ, (((refStepKernel P).output ((m, A), r) τ).2 - r) ∂μ1 = μ_u) ∧
      (∫ τ, (refStepKernel P).activeCost ((m, A), r) f τ ∂μ1 ≤ 2 * P.h) := fun r => by
    intro μ1
    have hout : ∀ τ : Transcript d 1,
        ((refStepKernel P).output ((m, A), r) τ).1 = (m, A) ∧
        ((refStepKernel P).output ((m, A), r) τ).2 = r + uRead ((τ 0).1.1 0) (τ 0).2 := fun τ => by
      have h1 := (refStepSM P).toHaltingKernel_output_active (s := ((m, A), r)) hP0_le τ
      change (refStepKernel P).output ((m, A), r) τ = (refStepSM P).upd ((m, A), r) ((τ 0).1.1 0) (τ 0).2 at h1
      rw [h1]; simp only [refStepSM, uRead, hP0_le, ↓reduceIte, and_self]
    have hmean : ∫ τ, (((refStepKernel P).output ((m, A), r) τ).2 - r) ∂μ1 = μ_u := by
      have hrew : (fun τ : Transcript d 1 => ((refStepKernel P).output ((m, A), r) τ).2 - r) =
          fun τ => uRead ((τ 0).1.1 0) (τ 0).2 := funext fun τ => by rw [(hout τ).2]; ring
      rw [hrew]
      have hu_meas : Measurable (Function.uncurry uRead) := by
        have hrad : Measurable (fun p : EuclideanSpace ℝ (Fin d) × Bool =>
            radScale P.G (m + matApply A ((1 / 2 : ℝ) • p.1))) :=
          measurable_const.max (((measurable_const.add ((matCLM A).continuous.measurable.comp
            (measurable_fst.const_smul (1 / 2 : ℝ)))).norm).div_const (radBase P.G))
        have hb : Measurable (fun p : EuclideanSpace ℝ (Fin d) × Bool => if p.2 then (1 : ℝ) else 0) :=
          Measurable.ite (measurable_snd (measurableSet_singleton true)) measurable_const measurable_const
        exact Measurable.ite (measurableSet_le measurable_fst.norm measurable_const)
          (measurable_const.min (hrad.mul hb)) measurable_const
      have h1 := (refStepSM P).toHaltingKernel_integral ((m, A), r) hf hu_meas (C := 8 * P.L)
        (fun w b => by rw [abs_of_nonneg (huRead_bd w b).1]; exact (huRead_bd w b).2)
      change ∫ τ, uRead ((τ 0).1.1 0) (τ 0).2 ∂μ1 = _ at h1
      rw [h1]
      refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      have hact0 : (refStepSM P).act ((m, A), r) w = radProj P.G (m + matApply A ((1 / 2 : ℝ) • w)) := by
        simp only [refStepSM, hP0_le, ↓reduceIte]
      dsimp only; rw [hact0]; dsimp only [uRead]
      by_cases hw : ‖w‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L
      · simp only [hw, ↓reduceIte, Bool.false_eq_true, mul_one, mul_zero,
          min_eq_right (by positivity : (0 : ℝ) ≤ 8 * P.L), add_zero]
        rw [min_eq_right (hrad_on_trunc w hw)]; ring
      · simp [hw]
    have hcost : ∫ τ, (refStepKernel P).activeCost ((m, A), r) f τ ∂μ1 ≤ 2 * P.h := by
      have hc_eq : ∀ τ : Transcript d 1, (refStepKernel P).activeCost ((m, A), r) f τ =
          f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • ((τ 0).1.1 0)))) - ⨅ x : UnitBall d, f x.1 := fun τ => by
        have h1 := (refStepSM P).toHaltingKernel_activeCost_active (s := ((m, A), r)) hP0_le f τ
        change (refStepKernel P).activeCost ((m, A), r) f τ = _ at h1
        rw [h1]; simp only [refStepSM, hP0_le, ↓reduceIte]
      simp_rw [hc_eq]
      have hgm : Measurable (Function.uncurry fun (w : EuclideanSpace ℝ (Fin d)) (_ : Bool) =>
          f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w))) - ⨅ x : UnitBall d, f x.1) :=
        (hf.1.comp (continuous_radProj.measurable.comp
          (measurable_const.add ((matCLM A).continuous.measurable.comp
            (measurable_fst.const_smul (1 / 2 : ℝ)))))).sub measurable_const
      have hgb : ∀ (w : EuclideanSpace ℝ (Fin d)) (_ : Bool),
          |f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w))) - ⨅ x : UnitBall d, f x.1| ≤ 2 := fun w _ => by
        have hfb := hf.2.2 _ (radProj_mem_unitBall hG0 hG1 (m + matApply A ((1 / 2 : ℝ) • w)))
        have hbdd : BddBelow (Set.range fun x : UnitBall d => f x.1) := ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
        have hinf0 : 0 ≤ ⨅ x : UnitBall d, f x.1 := Real.iInf_nonneg fun x => (hf.2.2 x.1 x.2).1
        have hinf1 : ⨅ x : UnitBall d, f x.1 ≤ 1 := le_trans (ciInf_le hbdd ⟨0, zero_mem_unitBall⟩) (hf.2.2 0 zero_mem_unitBall).2
        rw [abs_le]; constructor <;> linarith [hfb.1, hfb.2, hinf0, hinf1]
      have h1 := (refStepSM P).toHaltingKernel_integral ((m, A), r) hf hgm hgb
      change ∫ τ, (f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • ((τ 0).1.1 0)))) - ⨅ x : UnitBall d, f x.1) ∂μ1 = _ at h1
      rw [h1]
      have hsimpl : ∀ w, f ((refStepSM P).act ((m, A), r) w) *
            (f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w))) - ⨅ x : UnitBall d, f x.1) +
            (1 - f ((refStepSM P).act ((m, A), r) w)) *
            (f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w))) - ⨅ x : UnitBall d, f x.1) =
          f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w))) - ⨅ x : UnitBall d, f x.1 := fun w => by ring
      simp_rw [hsimpl]
      have hpt : ∀ w, f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w))) - (⨅ x : UnitBall d, f x.1) ≤
          radExt f P.G (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w)) - (⨅ x : UnitBall d, f x.1) := fun w => by
        simp only [smul_zero, zero_add]
        linarith [f_radProj_le_radExt hf hG0 hG1 (m + matApply A ((1 / 2 : ℝ) • w))]
      have hfm : Measurable (fun w : EuclideanSpace ℝ (Fin d) =>
          f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w))) - ⨅ x : UnitBall d, f x.1) :=
        (hf.1.comp (continuous_radProj.measurable.comp
          (measurable_const.add ((matCLM A).continuous.measurable.comp (continuous_const_smul (1 / 2 : ℝ)).measurable)))).sub
          measurable_const
      have hf_int : Integrable (fun w => f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w))) - ⨅ x : UnitBall d, f x.1) (stdGauss d) :=
        Integrable.of_bound hfm.aestronglyMeasurable 2 (Filter.Eventually.of_forall fun w => by
          have hfb := hf.2.2 _ (radProj_mem_unitBall hG0 hG1 (m + matApply A ((1 / 2 : ℝ) • w)))
          have hbdd : BddBelow (Set.range fun x : UnitBall d => f x.1) := ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
          have hinf0 : 0 ≤ ⨅ x : UnitBall d, f x.1 := Real.iInf_nonneg fun x => (hf.2.2 x.1 x.2).1
          have hinf1 : ⨅ x : UnitBall d, f x.1 ≤ 1 := le_trans (ciInf_le hbdd ⟨0, zero_mem_unitBall⟩) (hf.2.2 0 zero_mem_unitBall).2
          rw [Real.norm_eq_abs, abs_le]; constructor <;> linarith [hfb.1, hfb.2, hinf0, hinf1])
      have hmono := integral_mono hf_int ((scaledF_integrable P hf m A (1 / 2) 0).sub (integrable_const _)) hpt
      change ∫ w, (f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w))) - ⨅ x : UnitBall d, f x.1) ∂stdGauss d ≤
        ∫ w, (radExt f P.G (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w)) - ⨅ x : UnitBall d, f x.1) ∂stdGauss d at hmono
      rw [integral_sub (scaledF_integrable P hf m A (1 / 2) 0) (integrable_const _), integral_const, probReal_univ, one_smul] at hmono
      have hrad_gap := (radMin_bounds hf hG0 hG1).2.2
      have hδh : radDelta P.G ≤ P.h := by unfold radDelta; linarith [P.h_ge_G_div_100]
      change ∫ w, (f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w))) - ⨅ x : UnitBall d, f x.1) ∂stdGauss d ≤
        scaledF P f m A (1 / 2) 0 - ⨅ x : UnitBall d, f x.1 at hmono
      linarith
    exact ⟨hout, hmean, hcost⟩
  -- Truncation bias `|μ_u - scaledU P f m A (1/2) 0| ≤ P.h / 8`:
  have hbias_u : |μ_u - scaledU P f m A (1 / 2) 0| ≤ P.h / 8 := by
    have hU_eq : scaledU P f m A (1 / 2) 0 =
        ∫ w, radScale P.G (m + matApply A ((1 / 2 : ℝ) • w)) *
          f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w))) ∂stdGauss d := by
      unfold scaledU scaledF scaledP
      rw [← integral_sub (scaledF_integrable P hf m A (1 / 2) 0) (scaledP_integrable P m A (1 / 2) 0)]
      refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      simp [radExt]
    have hU_int : Integrable (fun w => radScale P.G (m + matApply A ((1 / 2 : ℝ) • w)) *
        f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w)))) (stdGauss d) := by
      have h1 := (scaledF_integrable P hf m A (1 / 2) 0).sub (scaledP_integrable P m A (1 / 2) 0)
      exact h1.congr (Filter.Eventually.of_forall fun w => by simp [radExt])
    have hμ_int : Integrable (fun w => if ‖w‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L then
        radScale P.G (m + matApply A ((1 / 2 : ℝ) • w)) * f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w)))
      else 0) (stdGauss d) := by
      have hms : MeasurableSet {w : EuclideanSpace ℝ (Fin d) | ‖w‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L} :=
        measurableSet_le continuous_norm.measurable measurable_const
      refine (hU_int.indicator hms).congr (Filter.Eventually.of_forall fun w => ?_)
      by_cases h : ‖w‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L
      · simp [Set.indicator, h]
      · simp [Set.indicator, h]
    rw [hU_eq, show μ_u - ∫ w, radScale P.G (m + matApply A ((1 / 2 : ℝ) • w)) *
        f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w))) ∂stdGauss d =
        -(∫ w, (if 2 * Real.sqrt (d : ℝ) * P.L < ‖w‖ then
          radScale P.G (m + matApply A ((1 / 2 : ℝ) • w)) * f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w)))
        else 0) ∂stdGauss d) by
      rw [← integral_sub hμ_int hU_int, ← integral_neg]
      refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      by_cases h : ‖w‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L
      · simp [h, not_lt.mpr h]
      · simp [h, not_le.mp h]]
    rw [abs_neg]
    -- Bound tail integral using `‖w‖ > 2 √d L` => `radScale ≤ 4 + 2 ‖w‖ / √d` and `exp(-L²/8)` tail:
    have htail_pt : ∀ w : EuclideanSpace ℝ (Fin d),
        (if 2 * Real.sqrt (d : ℝ) * P.L < ‖w‖ then
          radScale P.G (m + matApply A ((1 / 2 : ℝ) • w)) * f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w)))
        else 0) ≤
        if 2 * Real.sqrt (d : ℝ) * P.L < ‖w‖ then 4 + 2 * ‖w‖ / Real.sqrt (d : ℝ) else 0 := fun w => by
      split_ifs with hw
      · have hfb := (hf.2.2 _ (radProj_mem_unitBall hG0 hG1 (m + matApply A ((1 / 2 : ℝ) • w)))).2
        have hAw : ‖matApply A ((1 / 2 : ℝ) • w)‖ ≤ ‖w‖ / Real.sqrt (d : ℝ) := by
          calc ‖matApply A ((1 / 2 : ℝ) • w)‖ ≤ matOpNorm A * ‖(1 / 2 : ℝ) • w‖ := norm_matApply_le A _
            _ ≤ (2 / Real.sqrt (d : ℝ)) * ((1 / 2 : ℝ) * ‖w‖) := by
                rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
                exact mul_le_mul_of_nonneg_right hgf.opNorm_le (by positivity)
            _ = ‖w‖ / Real.sqrt (d : ℝ) := by ring
        have hrad : radScale P.G (m + matApply A ((1 / 2 : ℝ) • w)) ≤ 4 + 2 * ‖w‖ / Real.sqrt (d : ℝ) := by
          unfold radScale
          have hnn_term : 0 ≤ 2 * ‖w‖ / Real.sqrt (d : ℝ) := by positivity
          refine max_le (by linarith) ?_
          rw [div_le_iff₀ (radBase_pos hG1)]
          have hb := radBase_ge_half hG1
          have hxn : ‖m + matApply A ((1 / 2 : ℝ) • w)‖ ≤ 2 + ‖w‖ / Real.sqrt (d : ℝ) :=
            le_trans (norm_add_le _ _) (add_le_add hm_norm hAw)
          have hmul := mul_le_mul_of_nonneg_left hb
            (by positivity : (0 : ℝ) ≤ 4 + 2 * ‖w‖ / Real.sqrt (d : ℝ))
          have hhalf : (4 + 2 * ‖w‖ / Real.sqrt (d : ℝ)) * (1 / 2) = 2 + ‖w‖ / Real.sqrt (d : ℝ) := by ring
          linarith
        exact le_trans (mul_le_of_le_one_right (radScale_pos P.G _).le hfb) hrad
      · exact le_rfl
    have hnn_int : 0 ≤ ∫ w, (if 2 * Real.sqrt (d : ℝ) * P.L < ‖w‖ then
        radScale P.G (m + matApply A ((1 / 2 : ℝ) • w)) * f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w)))
      else 0) ∂stdGauss d :=
      integral_nonneg fun w => by
        split_ifs
        · exact mul_nonneg (radScale_pos P.G _).le (hf.2.2 _ (radProj_mem_unitBall hG0 hG1 _)).1
        · exact le_rfl
    rw [abs_of_nonneg hnn_int]
    -- Use Cauchy–Schwarz on `1_{‖w‖ > 2 √d L} * (4 + 2 ‖w‖ / √d)` with `stdGauss_prob_norm_ge_two_sqrt_d`!
    have hE_tail := stdGauss_prob_norm_ge_two_sqrt_d (d := d) (L := P.L) P.L_pos.le
    have hP_tail : (stdGauss d {w : EuclideanSpace ℝ (Fin d) | 2 * Real.sqrt (d : ℝ) * P.L < ‖w‖}).toReal ≤
        Real.exp (-P.L ^ 2 / 2) := by
      have hsub : {w : EuclideanSpace ℝ (Fin d) | 2 * Real.sqrt (d : ℝ) * P.L < ‖w‖} ⊆
          {w : EuclideanSpace ℝ (Fin d) | 2 * Real.sqrt (d : ℝ) * P.L ≤ ‖w‖} := by
        intro w hw; exact le_of_lt (Set.mem_ofPred_eq.mp hw)
      have h1 := le_trans (ENNReal.toReal_mono (measure_ne_top _ _) (measure_mono hsub)) hE_tail
      have hd1 : (1 : ℝ) ≤ (d : ℝ) := P.d_ge_one
      have hL2 : (1 : ℝ) ≤ P.L ^ 2 / 2 := by nlinarith [hL500]
      have h3 : -(d : ℝ) * (P.L ^ 2 - 1) ≤ -P.L ^ 2 / 2 := by
        have hpos : 0 ≤ P.L ^ 2 - 1 := by linarith
        have hmul := mul_le_mul_of_nonneg_right hd1 hpos
        linarith
      exact le_trans h1 (Real.exp_le_exp.mpr h3)
    have htail_bd : ∫ w, (if 2 * Real.sqrt (d : ℝ) * P.L < ‖w‖ then 4 + 2 * ‖w‖ / Real.sqrt (d : ℝ) else 0) ∂stdGauss d ≤
        7 * Real.exp (-P.L ^ 2 / 4) := by
      let Aset : Set (EuclideanSpace ℝ (Fin d)) := {w | 2 * Real.sqrt (d : ℝ) * P.L < ‖w‖}
      have hAm : MeasurableSet Aset := measurableSet_lt measurable_const continuous_norm.measurable
      set t_am : ℝ := 7 / Real.exp (-P.L ^ 2 / 4)
      have ht_pos : 0 < t_am := div_pos (by norm_num) (Real.exp_pos _)
      have hpt_am : ∀ w : EuclideanSpace ℝ (Fin d),
          (if 2 * Real.sqrt (d : ℝ) * P.L < ‖w‖ then 4 + 2 * ‖w‖ / Real.sqrt (d : ℝ) else 0) ≤
          (t_am / 2) * Aset.indicator (fun _ => (1 : ℝ)) w +
            (1 / (2 * t_am)) * (32 + (8 / (d : ℝ)) * ‖w‖ ^ 2) := fun w => by
        have hsq2 : (4 + 2 * ‖w‖ / Real.sqrt (d : ℝ)) ^ 2 ≤ 32 + (8 / (d : ℝ)) * ‖w‖ ^ 2 := by
          have hsq : (2 * ‖w‖ / Real.sqrt (d : ℝ)) ^ 2 = 4 * ‖w‖ ^ 2 / (d : ℝ) := by
            rw [div_pow, mul_pow, Real.sq_sqrt hd0.le]; ring
          have h8 : 8 / (d : ℝ) * ‖w‖ ^ 2 = 2 * (4 * ‖w‖ ^ 2 / (d : ℝ)) := by ring
          nlinarith [sq_nonneg (4 - 2 * ‖w‖ / Real.sqrt (d : ℝ)), hsq, h8]
        have hnn_rhs : 0 ≤ (1 / (2 * t_am)) * (32 + (8 / (d : ℝ)) * ‖w‖ ^ 2) := by positivity
        by_cases hw : 2 * Real.sqrt (d : ℝ) * P.L < ‖w‖
        · have hwA : w ∈ Aset := hw
          simp only [hw, ↓reduceIte, Set.indicator_of_mem hwA, mul_one]
          have ham : 4 + 2 * ‖w‖ / Real.sqrt (d : ℝ) ≤ t_am / 2 + (4 + 2 * ‖w‖ / Real.sqrt (d : ℝ)) ^ 2 / (2 * t_am) := by
            have h0 : 0 ≤ (t_am - (4 + 2 * ‖w‖ / Real.sqrt (d : ℝ))) ^ 2 := sq_nonneg _
            have hdiv := div_nonneg h0 (by positivity : (0 : ℝ) ≤ 2 * t_am)
            have heq : (t_am - (4 + 2 * ‖w‖ / Real.sqrt (d : ℝ))) ^ 2 / (2 * t_am) =
                t_am / 2 + (4 + 2 * ‖w‖ / Real.sqrt (d : ℝ)) ^ 2 / (2 * t_am) - (4 + 2 * ‖w‖ / Real.sqrt (d : ℝ)) := by
              field_simp [ht_pos.ne']; ring
            linarith
          have hmul := mul_le_mul_of_nonneg_left hsq2 (by positivity : (0 : ℝ) ≤ 1 / (2 * t_am))
          linarith [show (1 / (2 * t_am)) * (4 + 2 * ‖w‖ / Real.sqrt (d : ℝ)) ^ 2 =
            (4 + 2 * ‖w‖ / Real.sqrt (d : ℝ)) ^ 2 / (2 * t_am) by ring]
        · have hwA : w ∉ Aset := hw
          simp only [hw, ↓reduceIte, Set.indicator_of_notMem hwA, mul_zero, zero_add]
          exact hnn_rhs
      have hi1 : Integrable (fun w => (t_am / 2) * Aset.indicator (fun _ => (1 : ℝ)) w) (stdGauss d) :=
        ((integrable_const (1 : ℝ)).indicator hAm).const_mul (t_am / 2)
      have hi2 : Integrable (fun w => (1 / (2 * t_am)) * (32 + (8 / (d : ℝ)) * ‖w‖ ^ 2)) (stdGauss d) :=
        ((integrable_const (32 : ℝ)).add ((stdGauss_integrable_norm_pow d 2).const_mul (8 / (d : ℝ)))).const_mul (1 / (2 * t_am))
      have hmono_am := integral_mono_of_nonneg
        (Filter.Eventually.of_forall fun w => by split_ifs; positivity; exact le_rfl)
        (hi1.add hi2) (Filter.Eventually.of_forall hpt_am)
      dsimp only [Pi.add_apply] at hmono_am
      rw [integral_add hi1 hi2, integral_const_mul, integral_indicator_const (1 : ℝ) hAm,
        smul_eq_mul, mul_one, integral_const_mul,
        integral_add (integrable_const (32 : ℝ)) ((stdGauss_integrable_norm_pow d 2).const_mul (8 / (d : ℝ))),
        integral_const, probReal_univ, one_smul, integral_const_mul, stdGauss_integral_norm_sq d] at hmono_am
      have h40 : 32 + 8 / (d : ℝ) * (d : ℝ) = 40 := by field_simp [hd0.ne']; ring
      rw [h40, Measure.real_def] at hmono_am
      have ht1 : (t_am / 2) * (stdGauss d Aset).toReal ≤ (7 / 2) * Real.exp (-P.L ^ 2 / 4) := by
        have h1 := mul_le_mul_of_nonneg_left hP_tail (by positivity : (0 : ℝ) ≤ t_am / 2)
        have h2 : (t_am / 2) * Real.exp (-P.L ^ 2 / 2) = (7 / 2) * Real.exp (-P.L ^ 2 / 4) := by
          dsimp [t_am]
          have hex : Real.exp (-P.L ^ 2 / 2) = Real.exp (-P.L ^ 2 / 4) * Real.exp (-P.L ^ 2 / 4) := by
            rw [← Real.exp_add]; congr 1; ring
          rw [hex]; field_simp [(Real.exp_pos _).ne']
        linarith
      have ht2 : (1 / (2 * t_am)) * 40 ≤ (7 / 2) * Real.exp (-P.L ^ 2 / 4) := by
        have h2 : (1 / (2 * t_am)) * 40 = (20 / 7) * Real.exp (-P.L ^ 2 / 4) := by
          dsimp [t_am]; field_simp [(Real.exp_pos _).ne']; ring
        rw [h2]; nlinarith [Real.exp_pos (-P.L ^ 2 / 4)]
      linarith
    have hdom_int : Integrable (fun w => if 2 * Real.sqrt (d : ℝ) * P.L < ‖w‖ then 4 + 2 * ‖w‖ / Real.sqrt (d : ℝ) else 0) (stdGauss d) := by
      have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
        (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
      refine Integrable.mono' ((integrable_const (4 : ℝ)).add (hn1.const_mul (2 / Real.sqrt (d : ℝ)))) ?_ ?_
      · exact (Measurable.ite (measurableSet_lt measurable_const continuous_norm.measurable)
          (measurable_const.add ((continuous_norm.measurable.const_mul 2).div_const _)) measurable_const).aestronglyMeasurable
      · filter_upwards with w
        dsimp only [Pi.add_apply]
        split_ifs
        · rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]; linarith [show 2 / Real.sqrt (d : ℝ) * ‖w‖ = 2 * ‖w‖ / Real.sqrt (d : ℝ) by ring]
        · rw [norm_zero]; positivity
    have htail_int : Integrable (fun w => if 2 * Real.sqrt (d : ℝ) * P.L < ‖w‖ then
        radScale P.G (m + matApply A ((1 / 2 : ℝ) • w)) * f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w))) else 0) (stdGauss d) := by
      have hms : MeasurableSet {w : EuclideanSpace ℝ (Fin d) | 2 * Real.sqrt (d : ℝ) * P.L < ‖w‖} :=
        measurableSet_lt measurable_const continuous_norm.measurable
      refine (hU_int.indicator hms).congr (Filter.Eventually.of_forall fun w => ?_)
      by_cases h : 2 * Real.sqrt (d : ℝ) * P.L < ‖w‖ <;> simp [Set.indicator, h]
    have hle7 : ∫ w, (if 2 * Real.sqrt (d : ℝ) * P.L < ‖w‖ then
        radScale P.G (m + matApply A ((1 / 2 : ℝ) • w)) * f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w))) else 0) ∂stdGauss d ≤
        7 * Real.exp (-P.L ^ 2 / 4) := le_trans (integral_mono htail_int hdom_int htail_pt) htail_bd
    have h7_le : 7 * Real.exp (-P.L ^ 2 / 4) ≤ P.h / 8 := by
      have ⟨hdG_exp, _, _, _⟩ := stageL_exp_dom P hL500
      have hh_ge : P.G / 100 ≤ P.h := P.h_ge_G_div_100
      have hG_ge : 1 / Real.exp P.L ≤ P.G := by
        rw [div_le_iff₀ (Real.exp_pos _)]
        have hd1 : (1 : ℝ) ≤ (d : ℝ) := P.d_ge_one
        have := (div_le_iff₀ hG0).mp hdG_exp
        linarith
      have h56 : (5600 : ℝ) * Real.exp (-P.L ^ 2 / 4) ≤ Real.exp (-P.L) := by
        have h1 : (5600 : ℝ) ≤ Real.exp P.L := by linarith [Real.add_one_le_exp P.L]
        calc 5600 * Real.exp (-P.L ^ 2 / 4) ≤ Real.exp P.L * Real.exp (-P.L ^ 2 / 4) :=
              mul_le_mul_of_nonneg_right h1 (Real.exp_pos _).le
          _ = Real.exp (P.L - P.L ^ 2 / 4) := by rw [← Real.exp_add]; ring_nf
          _ ≤ Real.exp (-P.L) := Real.exp_le_exp.mpr (by nlinarith)
      rw [Real.exp_neg, ← one_div] at h56
      linarith
    exact le_trans hle7 h7_le
  -- Martingale Hoeffding concentration + expected active cost on `iterKernel (refStepKernel P) nr`:
  let S : ℕ → Set ((EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ) × ℝ) := fun _ => {st | st.1 = (m, A)}
  have hS0 : ((m, A), (0 : ℝ)) ∈ S 0 := rfl
  have hS_pres : ∀ k, ∀ st ∈ S k, ∀ τ : Transcript d 1, (refStepKernel P).output st τ ∈ S (k + 1) := fun k st hst τ => by
    have hst_eq : st = ((m, A), st.2) := Prod.ext hst rfl
    rw [hst_eq]; exact (hstep_eval st.2).1 τ |>.1
  have htoBM : (refEstKernel P).toBM (m, A) = (iterKernel (refStepKernel P) nr).toBM ((m, A), 0) := by
    unfold refEstKernel; rw [HaltingKernel.toBM_mapOut, HaltingKernel.toBM_comapIn]
  have hout_eq : ∀ τ, (refEstKernel P).output (m, A) τ =
      (nr : ℝ)⁻¹ * ((iterKernel (refStepKernel P) nr).output ((m, A), 0) τ).2 + scaledP P m A (1 / 2) 0 := fun τ => by
    unfold refEstKernel; rw [HaltingKernel.output_mapOut, HaltingKernel.output_comapIn]
    have hst := iterKernel_preserves_indexed (refStepKernel P) S hS_pres nr ((m, A), 0) hS0 τ
    change (nr : ℝ)⁻¹ * ((iterKernel (refStepKernel P) nr).output ((m, A), 0) τ).2 +
      scaledP P ((iterKernel (refStepKernel P) nr).output ((m, A), 0) τ).1.1
        ((iterKernel (refStepKernel P) nr).output ((m, A), 0) τ).1.2 (1 / 2) 0 = _
    rw [hst]
  have hcost_eq : ∀ τ, (refEstKernel P).activeCost (m, A) f τ =
      (iterKernel (refStepKernel P) nr).activeCost ((m, A), 0) f τ := fun τ => by
    unfold refEstKernel; rw [HaltingKernel.activeCost_mapOut, HaltingKernel.activeCost_comapIn]
  refine ⟨?_, ?_⟩
  · -- Two-sided Hoeffding on `Φ±(k, st) = ±(st.2 - k * μ_u) / nr`:
    have hone_side : ∀ sg : ℝ, |sg| = 1 →
        ((canMeasure ((iterKernel (refStepKernel P) nr).toBM ((m, A), 0)) f)
          {τ | P.h / 8 ≤ sg * ((nr : ℝ)⁻¹ * ((iterKernel (refStepKernel P) nr).output ((m, A), 0) τ).2 - μ_u)}).toReal ≤
          Real.exp (-P.L ^ 4 / 8192) := fun sg hsg => by
      let Φ : ℕ → ((EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ) × ℝ) → ℝ :=
        fun k st => sg * ((nr : ℝ)⁻¹ * (st.2 - (k : ℝ) * μ_u))
      have hΦ_m : ∀ k, Measurable (Φ k) := fun k =>
        ((measurable_snd.sub measurable_const).const_mul _).const_mul _
      let b : ℕ → ℝ := fun _ => 8 * P.L / (nr : ℝ)
      have hb_nn : ∀ k, 0 ≤ b k := fun _ => by dsimp [b]; positivity
      have hμ_u_bd : 0 ≤ μ_u ∧ μ_u ≤ 8 * P.L := by
        have hnn_u : ∀ w : EuclideanSpace ℝ (Fin d), 0 ≤ if ‖w‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L then
            radScale P.G (m + matApply A ((1 / 2 : ℝ) • w)) * f (radProj P.G (m + matApply A ((1 / 2 : ℝ) • w)))
          else 0 := fun w => by
          split_ifs
          · exact mul_nonneg (radScale_pos P.G _).le (hf.2.2 _ (radProj_mem_unitBall hG0 hG1 _)).1
          · exact le_rfl
        refine ⟨integral_nonneg hnn_u, ?_⟩
        calc μ_u ≤ ∫ _w, 8 * P.L ∂stdGauss d := integral_mono_of_nonneg
              (Filter.Eventually.of_forall hnn_u)
              (integrable_const _) (Filter.Eventually.of_forall fun w => by
                by_cases hw : ‖w‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L
                · simp only [hw, ↓reduceIte]
                  exact le_trans (mul_le_of_le_one_right (radScale_pos P.G _).le (hf.2.2 _ (radProj_mem_unitBall hG0 hG1 _)).2) (hrad_on_trunc w hw)
                · simp only [hw, ↓reduceIte]; positivity)
          _ = 8 * P.L := by simp
      have hbd : ∀ k < nr, ∀ st ∈ S k, ∀ τ : Transcript d 1, |Φ (k + 1) ((refStepKernel P).output st τ) - Φ k st| ≤ b k := fun k _ st hst τ => by
        have hst_eq : st = ((m, A), st.2) := Prod.ext hst rfl
        have h2 := (hstep_eval st.2).1 τ |>.2
        rw [hst_eq]
        have hdiff : Φ (k + 1) ((refStepKernel P).output ((m, A), st.2) τ) - Φ k ((m, A), st.2) =
            sg * ((nr : ℝ)⁻¹ * (uRead ((τ 0).1.1 0) (τ 0).2 - μ_u)) := by
          dsimp [Φ]; rw [h2]; push_cast; ring
        rw [hdiff, abs_mul, hsg, one_mul, abs_mul, abs_of_pos (inv_pos.mpr hnr_pos), inv_mul_eq_div]
        refine div_le_div_of_nonneg_right ?_ hnr_pos.le
        have ⟨hu0, hu8⟩ := huRead_bd ((τ 0).1.1 0) (τ 0).2
        rw [abs_le]; constructor <;> linarith
      have hzero : ∀ k < nr, ∀ st ∈ S k,
          ∫ τ, (Φ (k + 1) ((refStepKernel P).output st τ) - Φ k st) ∂canMeasure ((refStepKernel P).toBM st) f = 0 := fun k _ st hst => by
        have hst_eq : st = ((m, A), st.2) := Prod.ext hst rfl
        rw [hst_eq]
        have : IsProbabilityMeasure (canMeasure ((refStepKernel P).toBM ((m, A), st.2)) f) :=
          isProbabilityMeasure_canMeasure _ hf
        have hrew : (fun τ => Φ (k + 1) ((refStepKernel P).output ((m, A), st.2) τ) - Φ k ((m, A), st.2)) =
            fun τ => sg * (nr : ℝ)⁻¹ * ((((refStepKernel P).output ((m, A), st.2) τ).2 - st.2) - μ_u) := by
          funext τ; dsimp [Φ]; push_cast; ring
        rw [hrew, integral_const_mul]
        have hint : Integrable (fun τ => ((refStepKernel P).output ((m, A), st.2) τ).2 - st.2)
            (canMeasure ((refStepKernel P).toBM ((m, A), st.2)) f) := by
          refine Integrable.of_bound ((measurable_snd.comp ((refStepKernel P).measurable_output_at _)).sub measurable_const).aestronglyMeasurable
            (8 * P.L) (Filter.Eventually.of_forall fun τ => ?_)
          rw [(hstep_eval st.2).1 τ |>.2, add_sub_cancel_left, Real.norm_eq_abs]
          have ⟨hu0, hu8⟩ := huRead_bd ((τ 0).1.1 0) (τ 0).2
          rw [abs_of_nonneg hu0]; exact hu8
        rw [integral_sub hint (integrable_const _), integral_const, probReal_univ, one_smul,
          (hstep_eval st.2).2.1, sub_self, mul_zero]
      have hV : ∑ k ∈ Finset.range nr, (b k) ^ 2 ≤ 64 * P.h ^ 2 / P.L ^ 4 := by
        dsimp only [b]
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
        have h1 : (nr : ℝ) * (8 * P.L / (nr : ℝ)) ^ 2 = 64 * P.L ^ 2 / (nr : ℝ) := by field_simp [hnr_pos.ne']; ring
        rw [h1]
        calc 64 * P.L ^ 2 / (nr : ℝ) ≤ 64 * P.L ^ 2 / (P.L ^ 6 / P.h ^ 2) :=
              div_le_div_of_nonneg_left (by positivity) (by positivity) (refSteps_ge P)
          _ = 64 * P.h ^ 2 / P.L ^ 4 := by field_simp [P.L_pos.ne', hh0.ne']
      have ht := iterKernel_martingale_tail_le (refStepKernel P) hf S hS_pres Φ hΦ_m b hb_nn nr ((m, A), 0) hS0
        hbd hzero (u := P.h / 8) (V := 64 * P.h ^ 2 / P.L ^ 4) (by positivity) (by positivity) hV
      have hexp : -(P.h / 8) ^ 2 / (2 * (64 * P.h ^ 2 / P.L ^ 4)) = -P.L ^ 4 / 8192 := by
        field_simp [hh0.ne', P.L_pos.ne']; ring
      have hset : {τ | P.h / 8 ≤ sg * ((nr : ℝ)⁻¹ * ((iterKernel (refStepKernel P) nr).output ((m, A), 0) τ).2 - μ_u)} =
          {τ | P.h / 8 ≤ Φ nr ((iterKernel (refStepKernel P) nr).output ((m, A), 0) τ) - Φ 0 ((m, A), 0)} := by
        ext τ; simp only [Set.mem_ofPred_eq, Φ, Nat.cast_zero, zero_mul, sub_zero, mul_zero]
        have : sg * ((nr : ℝ)⁻¹ * (((iterKernel (refStepKernel P) nr).output ((m, A), 0) τ).2 - (nr : ℝ) * μ_u)) =
            sg * ((nr : ℝ)⁻¹ * ((iterKernel (refStepKernel P) nr).output ((m, A), 0) τ).2 - μ_u) := by
          field_simp [hnr_pos.ne']
        rw [this]
      rw [hset, ← hexp]; exact ht
    have hsub : {τ | ¬GoodRef P f m A ((refEstKernel P).output (m, A) τ)} ⊆
        {τ | P.h / 8 ≤ (1 : ℝ) * ((nr : ℝ)⁻¹ * ((iterKernel (refStepKernel P) nr).output ((m, A), 0) τ).2 - μ_u)} ∪
        {τ | P.h / 8 ≤ (-1 : ℝ) * ((nr : ℝ)⁻¹ * ((iterKernel (refStepKernel P) nr).output ((m, A), 0) τ).2 - μ_u)} := by
      intro τ hτ
      by_contra hnone
      simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hnone
      apply hτ; unfold GoodRef; rw [hout_eq τ]
      have hsp : (nr : ℝ)⁻¹ * ((iterKernel (refStepKernel P) nr).output ((m, A), 0) τ).2 + scaledP P m A (1 / 2) 0 -
          scaledF P f m A (1 / 2) 0 =
          ((nr : ℝ)⁻¹ * ((iterKernel (refStepKernel P) nr).output ((m, A), 0) τ).2 - μ_u) +
          (μ_u - scaledU P f m A (1 / 2) 0) := by unfold scaledU; ring
      rw [hsp]
      have h1 : |(nr : ℝ)⁻¹ * ((iterKernel (refStepKernel P) nr).output ((m, A), 0) τ).2 - μ_u| ≤ P.h / 8 := by
        rw [abs_le]; constructor <;> linarith
      exact le_trans (abs_add_le _ _) (by linarith [hbias_u])
    rw [show μ = canMeasure ((iterKernel (refStepKernel P) nr).toBM ((m, A), 0)) f from by dsimp [μ]; rw [htoBM]]
    let μnr := canMeasure ((iterKernel (refStepKernel P) nr).toBM ((m, A), 0)) f
    have : IsProbabilityMeasure μnr := isProbabilityMeasure_canMeasure _ hf
    have h1 := measure_mono (μ := μnr) hsub
    have h2 := measure_union_le (μ := μnr)
      {τ | P.h / 8 ≤ (1 : ℝ) * ((nr : ℝ)⁻¹ * ((iterKernel (refStepKernel P) nr).output ((m, A), 0) τ).2 - μ_u)}
      {τ | P.h / 8 ≤ (-1 : ℝ) * ((nr : ℝ)⁻¹ * ((iterKernel (refStepKernel P) nr).output ((m, A), 0) τ).2 - μ_u)}
    have hto := ENNReal.toReal_mono (ENNReal.add_ne_top.mpr ⟨measure_ne_top _ _, measure_ne_top _ _⟩) (le_trans h1 h2)
    rw [ENNReal.toReal_add (measure_ne_top _ _) (measure_ne_top _ _)] at hto
    have hp1 : (μnr {τ | P.h / 8 ≤ (1 : ℝ) * ((nr : ℝ)⁻¹ * ((iterKernel (refStepKernel P) nr).output ((m, A), 0) τ).2 - μ_u)}).toReal ≤
        Real.exp (-P.L ^ 4 / 8192) := hone_side 1 (by norm_num)
    have hp2 : (μnr {τ | P.h / 8 ≤ (-1 : ℝ) * ((nr : ℝ)⁻¹ * ((iterKernel (refStepKernel P) nr).output ((m, A), 0) τ).2 - μ_u)}).toReal ≤
        Real.exp (-P.L ^ 4 / 8192) := hone_side (-1) (by norm_num)
    have h2exp : 2 * Real.exp (-P.L ^ 4 / 8192) ≤ Real.exp (-P.L ^ 2) := by
      have h2 : (2 : ℝ) ≤ Real.exp P.L := by linarith [Real.add_one_le_exp P.L]
      have hL4 : P.L - P.L ^ 4 / 8192 ≤ -P.L ^ 2 := by
        have hsq : 25 * 10 ^ 10 ≤ P.L ^ 2 := by nlinarith
        nlinarith [show P.L ^ 4 = P.L ^ 2 * P.L ^ 2 by ring]
      calc 2 * Real.exp (-P.L ^ 4 / 8192) ≤ Real.exp P.L * Real.exp (-P.L ^ 4 / 8192) :=
            mul_le_mul_of_nonneg_right h2 (Real.exp_pos _).le
        _ = Real.exp (P.L - P.L ^ 4 / 8192) := by rw [← Real.exp_add]; ring_nf
        _ ≤ Real.exp (-P.L ^ 2) := Real.exp_le_exp.mpr hL4
    linarith
  · -- Expected active cost `≤ nr * (2 h) ≤ 4 L⁶ / h` via `iterKernel_expected_activeCost_le`:
    rw [show μ = canMeasure ((iterKernel (refStepKernel P) nr).toBM ((m, A), 0)) f from by dsimp [μ]; rw [htoBM]]
    simp_rw [hcost_eq]
    have hcost := (iterKernel_expected_activeCost_le (refStepKernel P) hf (by positivity : 0 ≤ 2 * P.h)
      (S := {st | st.1 = (m, A)})
      (fun st hst τ => by have : st = ((m, A), st.2) := Prod.ext hst rfl; rw [this]; exact (hstep_eval st.2).1 τ |>.1)
      (fun st hst => by have : st = ((m, A), st.2) := Prod.ext hst rfl; rw [this]; exact (hstep_eval st.2).2.2)
      nr ((m, A), 0) rfl).2
    calc _ ≤ (nr : ℝ) * (2 * P.h) := hcost
      _ ≤ (2 * P.L ^ 6 / P.h ^ 2) * (2 * P.h) := mul_le_mul_of_nonneg_right (refSteps_le P) (by positivity)
      _ = 4 * P.L ^ 6 / P.h := by field_simp [hh0.ne']; ring

end ComparisonSetAndRef

/-! ### Part 2: Deterministic Perspective Filter (`main.tex` Sec. 8.2, lines 1730–1835) -/

section DeterministicFilter

variable {d : ℕ}

/-- Input norm cap `M_a = 1000` (`main.tex` line 1732). -/
def fltMa : ℝ := 1000

/-- Perspective linear penalty `b = 10⁻⁶` (`main.tex` line 1735). -/
noncomputable def fltB : ℝ := (10 : ℝ) ^ (-6 : ℤ)

/-- Strong convexity weight `ω = 10⁻²²` (`main.tex` line 1735). -/
noncomputable def fltOmega : ℝ := (10 : ℝ) ^ (-22 : ℤ)

/-- Line-direction weight `ρ_U = 10⁻²² / K²` (`main.tex` line 1735). -/
noncomputable def fltRhoU (P : StageParams d) : ℝ := fltOmega / (P.K : ℝ) ^ 2

/-- Minimum radius `r₀ = 1 / K` (`main.tex` line 1736). -/
noncomputable def fltR0 (P : StageParams d) : ℝ := 1 / (P.K : ℝ)

/-- Dual metric weight `σ_q = K⁻³` (`main.tex` line 1736). -/
noncomputable def fltSigmaQ (P : StageParams d) : ℝ := 1 / (P.K : ℝ) ^ 3

/-- Dual clipping height `H_c = L⁴ / h` (`main.tex` line 1797). -/
noncomputable def fltHc (P : StageParams d) : ℝ := P.L ^ 4 / P.h

/-- Polynomial penalty exponent `m_p = max 2 (1 + ⌈log(H_c) / log 2⌉)` (`main.tex` line 1802). -/
noncomputable def fltMp (P : StageParams d) : ℕ :=
  max 2 (1 + Nat.ceil (Real.log (fltHc P) / Real.log 2))

/-- Stopping radius `B_* = 10^{18}` (`main.tex` line 1837). -/
def fltBstar : ℝ := (10 : ℝ) ^ (18 : ℕ)

lemma fltB_pos : 0 < fltB := by unfold fltB; positivity
lemma fltOmega_pos : 0 < fltOmega := by unfold fltOmega; positivity
lemma stageK_pos (P : StageParams d) : (0 : ℝ) < (P.K : ℝ) :=
  Nat.cast_pos.mpr (by unfold StageParams.K; have := P.D_pos; have := P.R_pos; exact Nat.ceil_pos.mpr (by positivity))
lemma stageK_ge_one (P : StageParams d) : (1 : ℝ) ≤ (P.K : ℝ) :=
  Nat.one_le_cast.mpr (by unfold StageParams.K; have := P.D_pos; have := P.R_pos; exact Nat.ceil_pos.mpr (by positivity))
lemma fltRhoU_pos (P : StageParams d) : 0 < fltRhoU P := div_pos fltOmega_pos (sq_pos_of_pos (stageK_pos P))
lemma fltR0_pos (P : StageParams d) : 0 < fltR0 P := div_pos zero_lt_one (stageK_pos P)
lemma fltR0_le_one (P : StageParams d) : fltR0 P ≤ 1 := by
  unfold fltR0; rw [div_le_one (stageK_pos P)]; exact stageK_ge_one P
lemma fltSigmaQ_pos (P : StageParams d) : 0 < fltSigmaQ P := div_pos zero_lt_one (pow_pos (stageK_pos P) 3)
lemma fltHc_pos (P : StageParams d) : 0 < fltHc P := div_pos (pow_pos P.L_pos 4) P.h_pos
lemma fltMp_ge_two (P : StageParams d) : 2 ≤ fltMp P := le_max_left _ _

lemma fltMp_bounds (P : StageParams d) (hL500 : 500000 ≤ P.L) :
    fltHc P ≤ (2 : ℝ) ^ (fltMp P - 1) ∧
    (2 : ℝ) ^ (fltMp P) ≤ 4 * fltHc P ∧
    (fltMp P : ℝ) ≤ 4 * P.L := by
  have hHc_ge2 : 2 ≤ fltHc P := by
    unfold fltHc; rw [le_div_iff₀ P.h_pos]
    have hL4 : 2 ≤ P.L ^ 4 := by nlinarith [le_self_pow₀ P.L_ge_one (show (4 : ℕ) ≠ 0 by norm_num)]
    linarith [P.h_le_cent]
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlog2_half : (1 / 2 : ℝ) ≤ Real.log 2 := by
    rw [Real.le_log_iff_exp_le (by norm_num)]
    have he1 : Real.exp 1 ≤ 3 := by linarith [Real.exp_one_lt_d9]
    have hsq : (Real.exp (1 / 2)) ^ 2 = Real.exp 1 := by rw [sq, ← Real.exp_add]; norm_num
    nlinarith [Real.exp_pos (1 / 2 : ℝ)]
  have hceil_ge : Real.log (fltHc P) / Real.log 2 ≤ (Nat.ceil (Real.log (fltHc P) / Real.log 2) : ℝ) :=
    Nat.le_ceil _
  have hceil_pos : 1 ≤ Nat.ceil (Real.log (fltHc P) / Real.log 2) := by
    refine Nat.one_le_iff_ne_zero.mpr (Nat.ceil_pos.mpr ?_).ne'
    exact div_pos (Real.log_pos (by linarith)) hlog2_pos
  have hmp_eq : fltMp P = 1 + Nat.ceil (Real.log (fltHc P) / Real.log 2) := by
    unfold fltMp; omega
  have h1 : fltHc P ≤ (2 : ℝ) ^ (fltMp P - 1) := by
    have hsub : fltMp P - 1 = Nat.ceil (Real.log (fltHc P) / Real.log 2) := by omega
    rw [hsub]
    have hlog_le : Real.log (fltHc P) ≤ ((Nat.ceil (Real.log (fltHc P) / Real.log 2) : ℕ) : ℝ) * Real.log 2 :=
      (div_le_iff₀ hlog2_pos).mp hceil_ge
    rw [← Real.log_pow] at hlog_le
    exact (Real.log_le_log_iff (fltHc_pos P) (pow_pos (by norm_num) _)).mp hlog_le
  have h2 : (2 : ℝ) ^ (fltMp P) ≤ 4 * fltHc P := by
    have hlt : (Nat.ceil (Real.log (fltHc P) / Real.log 2) : ℝ) < Real.log (fltHc P) / Real.log 2 + 1 :=
      Nat.ceil_lt_add_one (div_nonneg (Real.log_nonneg (by linarith)) hlog2_pos.le)
    have hmp_le : (fltMp P : ℝ) ≤ Real.log (fltHc P) / Real.log 2 + 2 := by rw [hmp_eq]; push_cast; linarith
    have hlog_le : Real.log ((2 : ℝ) ^ fltMp P) ≤ Real.log (4 * fltHc P) := by
      rw [Real.log_pow, Real.log_mul (by norm_num) (fltHc_pos P).ne', show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
      have hmul := mul_le_mul_of_nonneg_right hmp_le hlog2_pos.le
      rw [add_mul, div_mul_cancel₀ _ hlog2_pos.ne'] at hmul
      push_cast; linarith
    exact (Real.log_le_log_iff (pow_pos (by norm_num) _) (by positivity)).mp hlog_le
  have h3 : (fltMp P : ℝ) ≤ 4 * P.L := by
    have hlt : (Nat.ceil (Real.log (fltHc P) / Real.log 2) : ℝ) < Real.log (fltHc P) / Real.log 2 + 1 :=
      Nat.ceil_lt_add_one (div_nonneg (Real.log_nonneg (by linarith)) hlog2_pos.le)
    have ⟨hdG_exp, _, hL202, _⟩ := stageL_exp_dom P hL500
    have hHc_exp : fltHc P ≤ Real.exp (1.5 * P.L) := by
      unfold fltHc
      have hh_ge : P.G / 100 ≤ P.h := P.h_ge_G_div_100
      have h100G : (1 / P.h) ≤ 100 * Real.exp P.L := by
        have hd1 : (1 : ℝ) ≤ (d : ℝ) := P.d_ge_one
        have hG : (1 / P.G) ≤ Real.exp P.L := by
          rw [div_le_iff₀ P.hG0]; have := (div_le_iff₀ P.hG0).mp hdG_exp; linarith
        rw [div_le_iff₀ P.h_pos]
        have : P.G * Real.exp P.L ≥ 1 := by rwa [div_le_iff₀ P.hG0, mul_comm] at hG
        nlinarith
      have hL4 : 100 * P.L ^ 4 ≤ Real.exp (0.5 * P.L) := by
        have hlogL : Real.log P.L ≤ P.L / 250 := by
          have ha : P.L / 1000 ≤ Real.exp (P.L / 1000) := by linarith [Real.add_one_le_exp (P.L / 1000)]
          have hb : Real.log (P.L / 1000) ≤ P.L / 1000 := (Real.log_le_iff_le_exp (by positivity)).mpr ha
          rw [Real.log_div P.L_pos.ne' (by norm_num)] at hb
          have hc : Real.log 1000 ≤ 1000 := by linarith [Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 1000)]
          linarith
        have h100 : (100 : ℝ) ≤ Real.exp (0.1 * P.L) := by linarith [Real.add_one_le_exp (0.1 * P.L)]
        have h4 : P.L ^ 4 ≤ Real.exp (0.4 * P.L) := by
          have heq : P.L ^ 4 = Real.exp (((4 : ℕ) : ℝ) * Real.log P.L) := by
            rw [Real.exp_nat_mul, Real.exp_log P.L_pos]
          rw [heq]; exact Real.exp_le_exp.mpr (by push_cast; linarith)
        calc 100 * P.L ^ 4 ≤ Real.exp (0.1 * P.L) * Real.exp (0.4 * P.L) := mul_le_mul h100 h4 (by positivity) (by positivity)
          _ = Real.exp (0.5 * P.L) := by rw [← Real.exp_add]; congr 1; ring
      calc P.L ^ 4 / P.h = P.L ^ 4 * (1 / P.h) := by ring
        _ ≤ P.L ^ 4 * (100 * Real.exp P.L) := mul_le_mul_of_nonneg_left h100G (by positivity)
        _ = (100 * P.L ^ 4) * Real.exp P.L := by ring
        _ ≤ Real.exp (0.5 * P.L) * Real.exp P.L := mul_le_mul_of_nonneg_right hL4 (Real.exp_pos _).le
        _ = Real.exp (1.5 * P.L) := by rw [← Real.exp_add]; congr 1; ring
    have hlogHc : Real.log (fltHc P) ≤ 1.5 * P.L := (Real.log_le_iff_le_exp (fltHc_pos P)).mpr hHc_exp
    have hdiv : Real.log (fltHc P) / Real.log 2 ≤ 3 * P.L := by
      rw [div_le_iff₀ hlog2_pos]; nlinarith [hlog2_half, hlogHc]
    rw [hmp_eq]; push_cast; linarith
  exact ⟨h1, h2, h3⟩

/-- Convex penalty `P(q) = q² / 2 + q^{m_p}` (`main.tex` line 1738). -/
noncomputable def fltPen (m : ℕ) (q : ℝ) : ℝ := q ^ 2 / 2 + q ^ m

/-- First derivative `P'(q) = q + m q^{m - 1}`. -/
noncomputable def fltPen' (m : ℕ) (q : ℝ) : ℝ := q + (m : ℝ) * q ^ (m - 1)

/-- Second derivative `P''(q) = 1 + m (m - 1) q^{m - 2}`. -/
noncomputable def fltPen'' (m : ℕ) (q : ℝ) : ℝ := 1 + (m : ℝ) * ((m - 1 : ℕ) : ℝ) * q ^ (m - 2)

lemma hasDerivAt_fltPen {m : ℕ} (_hm : 2 ≤ m) (q : ℝ) :
    HasDerivAt (fltPen m) (fltPen' m q) q := by
  unfold fltPen fltPen'
  have h1 : HasDerivAt (fun x : ℝ => x ^ 2 / 2) q q := by
    have := (hasDerivAt_pow 2 q).div_const (2 : ℝ)
    convert this using 1; ring
  have h2 : HasDerivAt (fun x : ℝ => x ^ m) ((m : ℝ) * q ^ (m - 1)) q := hasDerivAt_pow m q
  exact h1.add h2

lemma hasDerivAt_fltPen' {m : ℕ} (_hm : 2 ≤ m) (q : ℝ) :
    HasDerivAt (fltPen' m) (fltPen'' m q) q := by
  unfold fltPen' fltPen''
  have h1 : HasDerivAt (fun x : ℝ => x) 1 q := hasDerivAt_id q
  have h2 : HasDerivAt (fun x : ℝ => (m : ℝ) * x ^ (m - 1)) ((m : ℝ) * ((m - 1 : ℕ) : ℝ) * q ^ (m - 2)) q := by
    have := (hasDerivAt_pow (m - 1) q).const_mul (m : ℝ)
    have hsub : m - 1 - 1 = m - 2 := by omega
    rw [hsub] at this; convert this using 1; ring
  exact h1.add h2

lemma fltPen''_ge_one {m : ℕ} {q : ℝ} (hq : 0 ≤ q) : 1 ≤ fltPen'' m q := by
  unfold fltPen''; have : 0 ≤ (m : ℝ) * ((m - 1 : ℕ) : ℝ) * q ^ (m - 2) := by positivity
  linarith

lemma fltPen_strong_convex {m : ℕ} (_hm : 2 ≤ m) {q₁ q₂ : ℝ} (hq₁ : 0 ≤ q₁) (hq₂ : 0 ≤ q₂) :
    fltPen m q₁ + fltPen' m q₁ * (q₂ - q₁) + (1 / 2 : ℝ) * (q₂ - q₁) ^ 2 ≤ fltPen m q₂ := by
  let g : ℝ → ℝ := fun q => fltPen m q - (1 / 2 : ℝ) * q ^ 2
  have hg_eq : ∀ q, g q = q ^ m := fun q => by dsimp [g]; unfold fltPen; ring
  have hg_d : ∀ q, HasDerivAt g ((m : ℝ) * q ^ (m - 1)) q := fun q => by
    have heq : g = fun x : ℝ => x ^ m := funext hg_eq
    rw [heq]; exact hasDerivAt_pow m q
  have hg_mono : ∀ x y, 0 ≤ x → x ≤ y → (m : ℝ) * x ^ (m - 1) ≤ (m : ℝ) * y ^ (m - 1) := fun x y hx hxy =>
    mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hx hxy _) (Nat.cast_nonneg m)
  have hg_sub : g q₁ + ((m : ℝ) * q₁ ^ (m - 1)) * (q₂ - q₁) ≤ g q₂ := by
    rcases lt_trichotomy q₁ q₂ with hlt | rfl | hgt
    · obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope g _ hlt
        (fun x _ => (hg_d x).continuousAt.continuousWithinAt) (fun x _ => hg_d x)
      have hpos : 0 < q₂ - q₁ := sub_pos.mpr hlt
      have heq : g q₂ - g q₁ = ((m : ℝ) * c ^ (m - 1)) * (q₂ - q₁) := by field_simp [hpos.ne'] at hslope; linarith
      have hm_le := hg_mono q₁ c hq₁ hc.1.le
      nlinarith
    · simp
    · obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope g _ hgt
        (fun x _ => (hg_d x).continuousAt.continuousWithinAt) (fun x _ => hg_d x)
      have hpos : 0 < q₁ - q₂ := sub_pos.mpr hgt
      have heq : g q₁ - g q₂ = ((m : ℝ) * c ^ (m - 1)) * (q₁ - q₂) := by field_simp [hpos.ne'] at hslope; linarith
      have hm_le := hg_mono c q₁ (le_trans hq₂ hc.1.le) hc.2.le
      nlinarith
  dsimp only [g, fltPen, fltPen'] at hg_sub ⊢
  nlinarith [hg_sub]

lemma fltPen'_strong_mono {m : ℕ} (hm : 2 ≤ m) {q₁ q₂ : ℝ} (hq₁ : 0 ≤ q₁) (hq₂ : 0 ≤ q₂) :
    (q₁ - q₂) ^ 2 ≤ (fltPen' m q₁ - fltPen' m q₂) * (q₁ - q₂) := by
  have h1 := fltPen_strong_convex hm hq₁ hq₂
  have h2 := fltPen_strong_convex hm hq₂ hq₁
  nlinarith

/-- Convex conjugate `χ(s) = max_{0 ≤ q ≤ 2} {q (s - 2) - P(q)}` (`main.tex` line 1740). -/
noncomputable def fltChi (m : ℕ) (s : ℝ) : ℝ :=
  sSup ((fun q => q * (s - 2) - fltPen m q) '' Set.Icc 0 2)

/-- Existence and uniqueness of the maximizer `q*(s) ∈ [0, 2]` achieving `fltChi m s`. -/
lemma fltChi_exists_unique_max {m : ℕ} (hm : 2 ≤ m) (s : ℝ) :
    ∃! q : ℝ, q ∈ Set.Icc (0 : ℝ) 2 ∧ q * (s - 2) - fltPen m q = fltChi m s := by
  let φ : ℝ → ℝ := fun q => q * (s - 2) - fltPen m q
  have hcont : Continuous φ :=
    (continuous_id.mul continuous_const).sub (((continuous_pow 2).div_const 2).add (continuous_pow m))
  obtain ⟨q₀, hq₀_mem, hq₀_max⟩ := (isCompact_Icc (a := (0 : ℝ)) (b := (2 : ℝ))).exists_isMaxOn
    ⟨(0 : ℝ), Set.left_mem_Icc.mpr (by norm_num)⟩ hcont.continuousOn
  have hsup : φ q₀ = fltChi m s := by
    unfold fltChi
    have hgr : IsGreatest ((fun q => q * (s - 2) - fltPen m q) '' Set.Icc 0 2) (φ q₀) :=
      ⟨⟨q₀, hq₀_mem, rfl⟩, by rintro _ ⟨q, hq, rfl⟩; exact hq₀_max hq⟩
    exact hgr.csSup_eq.symm
  refine ⟨q₀, ⟨hq₀_mem, hsup⟩, fun q ⟨hq_mem, hq_eq⟩ => ?_⟩
  -- Strict concavity of `φ` forces `q = q₀`:
  have hmid_mem : (q + q₀) / 2 ∈ Set.Icc (0 : ℝ) 2 := ⟨by linarith [hq_mem.1, hq₀_mem.1], by linarith [hq_mem.2, hq₀_mem.2]⟩
  have h1 := fltPen_strong_convex hm hmid_mem.1 hq_mem.1
  have h2 := fltPen_strong_convex hm hmid_mem.1 hq₀_mem.1
  have havg : fltPen m ((q + q₀) / 2) + (1 / 8 : ℝ) * (q - q₀) ^ 2 ≤ (fltPen m q + fltPen m q₀) / 2 := by
    have hd1 : q - (q + q₀) / 2 = (q - q₀) / 2 := by ring
    have hd2 : q₀ - (q + q₀) / 2 = -(q - q₀) / 2 := by ring
    have hq1 : ((q - q₀) / 2) ^ 2 = (1 / 4 : ℝ) * (q - q₀) ^ 2 := by ring
    have hq2 : (-(q - q₀) / 2) ^ 2 = (1 / 4 : ℝ) * (q - q₀) ^ 2 := by ring
    have hm1 : fltPen' m ((q + q₀) / 2) * ((q - q₀) / 2) + fltPen' m ((q + q₀) / 2) * (-(q - q₀) / 2) = 0 := by ring
    rw [hd1, hq1] at h1; rw [hd2, hq2] at h2; linarith only [h1, h2, hm1]
  have hle : ((q + q₀) / 2) * (s - 2) - fltPen m ((q + q₀) / 2) ≤ q₀ * (s - 2) - fltPen m q₀ :=
    hq₀_max hmid_mem
  dsimp only [φ] at hsup hq_eq
  have hlin : (q + q₀) / 2 * (s - 2) = (q * (s - 2) + q₀ * (s - 2)) / 2 := by ring
  have hsq0 : (q - q₀) ^ 2 ≤ 0 := by linarith only [havg, hle, hsup, hq_eq, hlin]
  exact sub_eq_zero.mp (sq_eq_zero_iff.mp (le_antisymm hsq0 (sq_nonneg _)))

/-- Unique dual maximizer `q_opt(m, s) ∈ [0, 2]` of `fltChi m s`. -/
noncomputable def fltQopt (m : ℕ) (s : ℝ) : ℝ :=
  if hm : 2 ≤ m then (fltChi_exists_unique_max hm s).choose else 0

lemma fltQopt_spec {m : ℕ} (hm : 2 ≤ m) (s : ℝ) :
    let q := fltQopt m s
    q ∈ Set.Icc (0 : ℝ) 2 ∧
    q * (s - 2) - fltPen m q = fltChi m s ∧
    (∀ q' ∈ Set.Icc (0 : ℝ) 2, q' * (s - 2) - fltPen m q' ≤ fltChi m s) ∧
    (∀ q' ∈ Set.Icc (0 : ℝ) 2, (s - 2 - fltPen' m q) * (q' - q) ≤ 0) := by
  intro q
  have hspec := (fltChi_exists_unique_max hm s).choose_spec.1
  have hq_eq : q = (fltChi_exists_unique_max hm s).choose := by dsimp [q, fltQopt]; simp [hm]
  rw [hq_eq]
  have hmax : ∀ q' ∈ Set.Icc (0 : ℝ) 2, q' * (s - 2) - fltPen m q' ≤ fltChi m s := fun q' hq' => by
    unfold fltChi
    refine le_csSup ?_ ⟨q', hq', rfl⟩
    let φ : ℝ → ℝ := fun r => r * (s - 2) - fltPen m r
    have hcont : Continuous φ :=
      (continuous_id.mul continuous_const).sub (((continuous_pow 2).div_const 2).add (continuous_pow m))
    exact (isCompact_Icc.image hcont).bddAbove
  refine ⟨hspec.1, hspec.2, hmax, fun q' hq' => ?_⟩
  set q₀ := (fltChi_exists_unique_max hm s).choose
  -- Directional derivative at `t = 0` along `q₀ + t * (q' - q₀) ∈ [0, 2]` (`t ∈ (0, 1]`):
  by_contra hpos
  push Not at hpos
  have hline : HasDerivAt (fun t : ℝ => (q₀ + t * (q' - q₀)) * (s - 2) - fltPen m (q₀ + t * (q' - q₀)))
      ((s - 2 - fltPen' m q₀) * (q' - q₀)) 0 := by
    have hlin : HasDerivAt (fun t : ℝ => q₀ + t * (q' - q₀)) (q' - q₀) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (q' - q₀)).const_add q₀
    have hP : HasDerivAt (fun t : ℝ => fltPen m (q₀ + t * (q' - q₀))) (fltPen' m q₀ * (q' - q₀)) 0 := by
      have := (hasDerivAt_fltPen hm (q₀ + 0 * (q' - q₀))).comp 0 hlin
      simpa [Function.comp_def] using this
    have h1 := (hlin.mul_const (s - 2)).sub hP
    convert h1 using 1; ring
  have hslope := hline.tendsto_slope_zero_right
  have hev := (tendsto_order.mp hslope).1 0 hpos
  rw [Filter.Eventually, Metric.mem_nhdsWithin_iff] at hev
  obtain ⟨δ, hδ0, hδ⟩ := hev
  let t : ℝ := min 1 (δ / 2)
  have ht0 : 0 < t := lt_min zero_lt_one (half_pos hδ0)
  have ht1 : t ≤ 1 := min_le_left _ _
  have ht_mem : t ∈ Metric.ball (0 : ℝ) δ ∩ Set.Ioi 0 := by
    refine ⟨?_, ht0⟩
    rw [Metric.mem_ball, Real.dist_eq, sub_zero, abs_of_pos ht0]
    exact lt_of_le_of_lt (min_le_right (1 : ℝ) (δ / 2)) (half_lt_self hδ0)
  have hgt0 : 0 < t⁻¹ • (((q₀ + ((0 : ℝ) + t) * (q' - q₀)) * (s - 2) - fltPen m (q₀ + ((0 : ℝ) + t) * (q' - q₀))) -
      ((q₀ + (0 : ℝ) * (q' - q₀)) * (s - 2) - fltPen m (q₀ + (0 : ℝ) * (q' - q₀)))) := hδ ht_mem
  simp only [zero_add, zero_mul, add_zero, smul_eq_mul] at hgt0
  have hnum_pos : 0 < ((q₀ + t * (q' - q₀)) * (s - 2) - fltPen m (q₀ + t * (q' - q₀))) - (q₀ * (s - 2) - fltPen m q₀) := by
    exact (mul_pos_iff_of_pos_left (inv_pos.mpr ht0)).mp hgt0
  have hqt_mem : q₀ + t * (q' - q₀) ∈ Set.Icc (0 : ℝ) 2 := by
    have : q₀ + t * (q' - q₀) = (1 - t) * q₀ + t * q' := by ring
    rw [this]; constructor <;> nlinarith [hspec.1.1, hspec.1.2, hq'.1, hq'.2]
  have hle := hmax (q₀ + t * (q' - q₀)) hqt_mem
  linarith [hspec.2]

lemma fltQopt_lipschitz {m : ℕ} (hm : 2 ≤ m) (s₁ s₂ : ℝ) :
    |fltQopt m s₁ - fltQopt m s₂| ≤ |s₁ - s₂| := by
  have ⟨h1_mem, _, _, h1_vi⟩ := fltQopt_spec hm s₁
  have ⟨h2_mem, _, _, h2_vi⟩ := fltQopt_spec hm s₂
  set q₁ := fltQopt m s₁; set q₂ := fltQopt m s₂
  have hv1 := h1_vi q₂ h2_mem
  have hv2 := h2_vi q₁ h1_mem
  have hmon := fltPen'_strong_mono hm h1_mem.1 h2_mem.1
  have hsq : (q₁ - q₂) ^ 2 ≤ (s₁ - s₂) * (q₁ - q₂) := by nlinarith
  have habs : |q₁ - q₂| ^ 2 ≤ |s₁ - s₂| * |q₁ - q₂| := by
    rw [sq_abs]; exact le_trans hsq (by rw [← abs_mul]; exact le_abs_self _)
  by_cases h0 : |q₁ - q₂| = 0
  · rw [h0]; exact abs_nonneg _
  · have hpos : 0 < |q₁ - q₂| := lt_of_le_of_ne (abs_nonneg _) (Ne.symm h0)
    nlinarith

lemma hasDerivAt_fltChi {m : ℕ} (hm : 2 ≤ m) (s : ℝ) :
    HasDerivAt (fltChi m) (fltQopt m s) s := by
  rw [hasDerivAt_iff_isLittleO_nhds_zero]
  refine Asymptotics.isLittleO_iff.mpr fun c hc =>
    Filter.eventually_of_mem (Metric.ball_mem_nhds (0 : ℝ) hc) fun h hh => ?_
  have hh_lt : |h| < c := by simpa [Metric.mem_ball, Real.dist_eq] using hh
  have ⟨h1_mem, h1_eq, h1_max, _⟩ := fltQopt_spec hm s
  have ⟨h2_mem, h2_eq, h2_max, _⟩ := fltQopt_spec hm (s + h)
  have hlo : fltChi m s + fltQopt m s * h ≤ fltChi m (s + h) := by
    have := h2_max (fltQopt m s) h1_mem; linarith
  have hhi : fltChi m (s + h) ≤ fltChi m s + fltQopt m (s + h) * h := by
    have := h1_max (fltQopt m (s + h)) h2_mem; linarith
  have habs : |fltChi m (s + h) - fltChi m s - fltQopt m s * h| ≤ |h| ^ 2 := by
    have hdiff_nn : 0 ≤ fltChi m (s + h) - fltChi m s - fltQopt m s * h := by linarith [hlo]
    have hdiff_le : |fltChi m (s + h) - fltChi m s - fltQopt m s * h| ≤ |fltQopt m (s + h) - fltQopt m s| * |h| := by
      rw [abs_of_nonneg hdiff_nn, ← abs_mul]
      exact le_trans (by linarith [hhi]) (le_abs_self _)
    have hlip := fltQopt_lipschitz hm (s + h) s
    rw [add_sub_cancel_left] at hlip
    calc _ ≤ |fltQopt m (s + h) - fltQopt m s| * |h| := hdiff_le
      _ ≤ |h| * |h| := mul_le_mul_of_nonneg_right hlip (abs_nonneg h)
      _ = |h| ^ 2 := (sq _).symm
  rw [Real.norm_eq_abs, Real.norm_eq_abs, smul_eq_mul, mul_comm h (fltQopt m s)]
  have hhc : |h| ^ 2 ≤ c * |h| := by nlinarith [abs_nonneg h, hh_lt]
  exact le_trans habs hhc

lemma fltChi_properties {m : ℕ} (hm : 2 ≤ m) :
    (∀ s, 0 ≤ fltChi m s) ∧
    (∀ s, s ≤ 2 → fltChi m s = 0) ∧
    (∀ s, s - 2 - 3 / 2 ≤ fltChi m s) ∧
    Monotone (fltChi m) ∧
    ConvexOn ℝ Set.univ (fltChi m) := by
  have hnn : ∀ s, 0 ≤ fltChi m s := fun s => by
    have h := (fltQopt_spec hm s).2.2.1 0 ⟨le_rfl, by norm_num⟩
    unfold fltPen at h; rw [zero_pow (by omega : m ≠ 0), zero_pow (by norm_num)] at h; linarith
  have hzero : ∀ s, s ≤ 2 → fltChi m s = 0 := fun s hs => by
    refine le_antisymm ?_ (hnn s)
    have ⟨hq_mem, hq_eq, _, _⟩ := fltQopt_spec hm s
    rw [← hq_eq]; unfold fltPen
    have h1 : fltQopt m s * (s - 2) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hq_mem.1 (by linarith)
    have h2 : 0 ≤ fltQopt m s ^ 2 / 2 + fltQopt m s ^ m := by
      have := hq_mem.1; positivity
    linarith
  have hlb : ∀ s, s - 2 - 3 / 2 ≤ fltChi m s := fun s => by
    have h := (fltQopt_spec hm s).2.2.1 1 ⟨by norm_num, by norm_num⟩
    unfold fltPen at h; rw [one_pow, one_pow] at h; linarith
  have hmono : Monotone (fltChi m) := fun s₁ s₂ hs => by
    have ⟨hq1, hq1_eq, _, _⟩ := fltQopt_spec hm s₁
    have h2 := (fltQopt_spec hm s₂).2.2.1 (fltQopt m s₁) hq1
    nlinarith [hq1.1]
  have hconv : ConvexOn ℝ Set.univ (fltChi m) := by
    refine ⟨convex_univ, fun s₁ _ s₂ _ a b ha hb hab => ?_⟩
    simp only [smul_eq_mul]
    have ⟨hq, hq_eq, _, _⟩ := fltQopt_spec hm (a * s₁ + b * s₂)
    have h1 := (fltQopt_spec hm s₁).2.2.1 (fltQopt m (a * s₁ + b * s₂)) hq
    have h2 := (fltQopt_spec hm s₂).2.2.1 (fltQopt m (a * s₁ + b * s₂)) hq
    rw [← hq_eq]
    have hlin : fltQopt m (a * s₁ + b * s₂) * (a * s₁ + b * s₂ - 2) - fltPen m (fltQopt m (a * s₁ + b * s₂)) =
        a * (fltQopt m (a * s₁ + b * s₂) * (s₁ - 2) - fltPen m (fltQopt m (a * s₁ + b * s₂))) +
        b * (fltQopt m (a * s₁ + b * s₂) * (s₂ - 2) - fltPen m (fltQopt m (a * s₁ + b * s₂))) := by
      have : (a + b) * (fltQopt m (a * s₁ + b * s₂) * 2 + fltPen m (fltQopt m (a * s₁ + b * s₂))) =
          fltQopt m (a * s₁ + b * s₂) * 2 + fltPen m (fltQopt m (a * s₁ + b * s₂)) := by rw [hab, one_mul]
      linarith
    rw [hlin]; nlinarith
  exact ⟨hnn, hzero, hlb, hmono, hconv⟩

/-! #### 1D Line Projections and Weighted Saddle Hilbert Space -/

/-- `u` represents a subspace `U` of dimension `≤ 1`: either `u = 0` (`U = {0}`) or `‖u‖ = 1` (`U = ℝ • u`). -/
def IsUnitOrZero (u : EuclideanSpace ℝ (Fin d)) : Prop := u = 0 ∨ ‖u‖ = 1

/-- Normalized direction of a vector `z` (`0` if `z = 0`, else `z / ‖z‖`). -/
noncomputable def dirUnit (z : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  if z = 0 then 0 else (‖z‖)⁻¹ • z

lemma dirUnit_isUnitOrZero (z : EuclideanSpace ℝ (Fin d)) : IsUnitOrZero (dirUnit z) := by
  unfold dirUnit IsUnitOrZero; split_ifs with hz
  · left; rfl
  · right; rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr (norm_pos_iff.mpr hz)),
      inv_mul_cancel₀ (norm_ne_zero_iff.mpr hz)]

lemma measurable_dirUnit : Measurable (dirUnit (d := d)) := by
  unfold dirUnit
  exact Measurable.ite (measurableSet_singleton 0) measurable_const
    ((continuous_norm.measurable.inv).smul measurable_id)

lemma IsUnitOrZero.norm_le_one {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u) : ‖u‖ ≤ 1 := by
  rcases hu with rfl | h; simp; linarith

/-- Orthogonal projection onto `U = ℝ • u`. -/
noncomputable def projU (u x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  inner ℝ u x • u

/-- Orthogonal projection onto `U^⊥`. -/
noncomputable def projPerp (u x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  x - projU u x

lemma measurable_projU_joint :
    Measurable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => projU p.1 p.2) := by
  unfold projU
  exact (continuous_inner (𝕜 := ℝ)).measurable.smul measurable_fst

lemma measurable_projPerp_joint :
    Measurable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => projPerp p.1 p.2) :=
  measurable_snd.sub measurable_projU_joint

lemma projU_add (u x y : EuclideanSpace ℝ (Fin d)) : projU u (x + y) = projU u x + projU u y := by
  unfold projU; rw [inner_add_right, add_smul]

lemma projU_sub (u x y : EuclideanSpace ℝ (Fin d)) : projU u (x - y) = projU u x - projU u y := by
  unfold projU; rw [inner_sub_right, sub_smul]

lemma projU_smul (u : EuclideanSpace ℝ (Fin d)) (c : ℝ) (x : EuclideanSpace ℝ (Fin d)) :
    projU u (c • x) = c • projU u x := by
  unfold projU; rw [real_inner_smul_right, smul_smul]

lemma projPerp_add (u x y : EuclideanSpace ℝ (Fin d)) : projPerp u (x + y) = projPerp u x + projPerp u y := by
  unfold projPerp; rw [projU_add]; abel

lemma projPerp_sub (u x y : EuclideanSpace ℝ (Fin d)) : projPerp u (x - y) = projPerp u x - projPerp u y := by
  unfold projPerp; rw [projU_sub]; abel

lemma projPerp_smul (u : EuclideanSpace ℝ (Fin d)) (c : ℝ) (x : EuclideanSpace ℝ (Fin d)) :
    projPerp u (c • x) = c • projPerp u x := by
  unfold projPerp; rw [projU_smul, smul_sub]

lemma projU_zero (u : EuclideanSpace ℝ (Fin d)) : projU u 0 = 0 := by simp [projU]
lemma projPerp_zero (u : EuclideanSpace ℝ (Fin d)) : projPerp u 0 = 0 := by simp [projPerp, projU]

lemma projU_dirUnit_self (z : EuclideanSpace ℝ (Fin d)) : projU (dirUnit z) z = z := by
  unfold projU dirUnit; split_ifs with hz
  · subst hz; simp
  · rw [real_inner_smul_left, real_inner_self_eq_norm_sq, smul_smul]
    have hne := norm_ne_zero_iff.mpr hz
    have h1 : (‖z‖⁻¹ * ‖z‖ ^ 2) * ‖z‖⁻¹ = 1 := by field_simp [hne]
    rw [h1, one_smul]

lemma projPerp_dirUnit_self (z : EuclideanSpace ℝ (Fin d)) : projPerp (dirUnit z) z = 0 := by
  unfold projPerp; rw [projU_dirUnit_self, sub_self]

lemma inner_projU_projPerp {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u)
    (x y : EuclideanSpace ℝ (Fin d)) :
    inner ℝ (projU u x) (projPerp u y) = 0 := by
  rcases hu with rfl | hu1
  · simp [projU]
  · unfold projPerp projU
    rw [real_inner_smul_left, inner_sub_right, real_inner_smul_right,
      real_inner_self_eq_norm_sq, hu1]; ring

lemma inner_projPerp_projU {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u)
    (x y : EuclideanSpace ℝ (Fin d)) :
    inner ℝ (projPerp u x) (projU u y) = 0 := by
  rw [real_inner_comm]; exact inner_projU_projPerp hu y x

lemma inner_eq_projPerp_add_projU {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u)
    (x y : EuclideanSpace ℝ (Fin d)) :
    inner ℝ x y = inner ℝ (projPerp u x) (projPerp u y) + inner ℝ (projU u x) (projU u y) := by
  have hx : x = projPerp u x + projU u x := by unfold projPerp; abel
  have hy : y = projPerp u y + projU u y := by unfold projPerp; abel
  conv_lhs => rw [hx, hy]
  rw [inner_add_left, inner_add_right, inner_add_right,
    inner_projPerp_projU hu, inner_projU_projPerp hu, add_zero, zero_add]

lemma norm_sq_eq_projPerp_add_projU {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u)
    (x : EuclideanSpace ℝ (Fin d)) :
    ‖x‖ ^ 2 = ‖projPerp u x‖ ^ 2 + ‖projU u x‖ ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq]
  exact inner_eq_projPerp_add_projU hu x x

lemma norm_projU_eq_abs_inner {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u)
    (x : EuclideanSpace ℝ (Fin d)) :
    ‖projU u x‖ = |inner ℝ u x| := by
  rcases hu with rfl | hu1
  · simp [projU]
  · unfold projU; rw [norm_smul, Real.norm_eq_abs, hu1, mul_one]

lemma norm_projPerp_le {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u)
    (x : EuclideanSpace ℝ (Fin d)) :
    ‖projPerp u x‖ ≤ ‖x‖ := by
  have h := norm_sq_eq_projPerp_add_projU hu x
  have hsq : ‖projPerp u x‖ ^ 2 ≤ ‖x‖ ^ 2 := by linarith [sq_nonneg ‖projU u x‖]
  have := Real.sqrt_le_sqrt hsq
  rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (norm_nonneg _)] at this

lemma norm_projU_le {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u)
    (x : EuclideanSpace ℝ (Fin d)) :
    ‖projU u x‖ ≤ ‖x‖ := by
  have h := norm_sq_eq_projPerp_add_projU hu x
  have hsq : ‖projU u x‖ ^ 2 ≤ ‖x‖ ^ 2 := by linarith [sq_nonneg ‖projPerp u x‖]
  have := Real.sqrt_le_sqrt hsq
  rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (norm_nonneg _)] at this

lemma projU_projU {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u) (x : EuclideanSpace ℝ (Fin d)) :
    projU u (projU u x) = projU u x := by
  rcases hu with rfl | hu1
  · simp [projU]
  · unfold projU; rw [real_inner_smul_right, real_inner_self_eq_norm_sq, hu1]; simp

lemma projPerp_projPerp {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u) (x : EuclideanSpace ℝ (Fin d)) :
    projPerp u (projPerp u x) = projPerp u x := by
  unfold projPerp; rw [projU_sub, projU_projU hu, sub_self, sub_zero]

/-- Saddle state triple `(p, r, q) ∈ ℝ^d × ℝ × ℝ`. -/
abbrev FltState (d : ℕ) := EuclideanSpace ℝ (Fin d) × ℝ × ℝ

/-- Standard Euclidean pairing on `FltState d`. -/
noncomputable def fltInner (x y : FltState d) : ℝ :=
  inner ℝ x.1 y.1 + x.2.1 * y.2.1 + x.2.2 * y.2.2

/-- Weighted inner product `⟨x, y⟩_s = ⟨p_⊥, p'_⊥⟩ + ρ_U ⟨p_U, p'_U⟩ + r r' + σ_q q q'` (`main.tex` line 1819). -/
noncomputable def fltWeightedInner (P : StageParams d) (u : EuclideanSpace ℝ (Fin d))
    (x y : FltState d) : ℝ :=
  inner ℝ (projPerp u x.1) (projPerp u y.1) +
    fltRhoU P * inner ℝ (projU u x.1) (projU u y.1) +
    x.2.1 * y.2.1 + fltSigmaQ P * (x.2.2 * y.2.2)

/-- Weighted squared norm `‖x‖_s² = |p_⊥|² + ρ_U |p_U|² + r² + σ_q q²` (`main.tex` line 1819). -/
noncomputable def fltNormSq (P : StageParams d) (u : EuclideanSpace ℝ (Fin d)) (x : FltState d) : ℝ :=
  ‖projPerp u x.1‖ ^ 2 + fltRhoU P * ‖projU u x.1‖ ^ 2 + x.2.1 ^ 2 + fltSigmaQ P * x.2.2 ^ 2

/-- Dual squared norm `‖g‖_{s,*}² = |g_⊥|² + ρ_U⁻¹ |g_U|² + g_r² + σ_q⁻¹ g_q²`. -/
noncomputable def fltDualNormSq (P : StageParams d) (u : EuclideanSpace ℝ (Fin d)) (g : FltState d) : ℝ :=
  ‖projPerp u g.1‖ ^ 2 + (fltRhoU P)⁻¹ * ‖projU u g.1‖ ^ 2 + g.2.1 ^ 2 + (fltSigmaQ P)⁻¹ * g.2.2 ^ 2

/-- Inverse metric operator `M_s⁻¹ g = (g_⊥ + ρ_U⁻¹ g_U, g_r, σ_q⁻¹ g_q)`. -/
noncomputable def fltInvScale (P : StageParams d) (u : EuclideanSpace ℝ (Fin d)) (g : FltState d) : FltState d :=
  (projPerp u g.1 + (fltRhoU P)⁻¹ • projU u g.1, g.2.1, (fltSigmaQ P)⁻¹ * g.2.2)

lemma fltNormSq_nonneg (P : StageParams d) (u : EuclideanSpace ℝ (Fin d)) (x : FltState d) :
    0 ≤ fltNormSq P u x := by
  unfold fltNormSq
  have h1 := (fltRhoU_pos P).le; have h2 := (fltSigmaQ_pos P).le
  positivity

lemma fltDualNormSq_nonneg (P : StageParams d) (u : EuclideanSpace ℝ (Fin d)) (g : FltState d) :
    0 ≤ fltDualNormSq P u g := by
  unfold fltDualNormSq
  have h1 := (inv_pos.mpr (fltRhoU_pos P)).le; have h2 := (inv_pos.mpr (fltSigmaQ_pos P)).le
  positivity

lemma fltWeightedInner_self (P : StageParams d) (u : EuclideanSpace ℝ (Fin d)) (x : FltState d) :
    fltWeightedInner P u x x = fltNormSq P u x := by
  unfold fltWeightedInner fltNormSq
  rw [real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq]; ring

lemma fltNormSq_sub_expand (P : StageParams d) (u : EuclideanSpace ℝ (Fin d)) (x y : FltState d) :
    fltNormSq P u (x - y) = fltNormSq P u x - 2 * fltWeightedInner P u x y + fltNormSq P u y := by
  unfold fltNormSq fltWeightedInner
  change ‖projPerp u (x.1 - y.1)‖ ^ 2 + fltRhoU P * ‖projU u (x.1 - y.1)‖ ^ 2 +
      (x.2.1 - y.2.1) ^ 2 + fltSigmaQ P * (x.2.2 - y.2.2) ^ 2 = _
  rw [projPerp_sub, projU_sub, norm_sub_sq_real, norm_sub_sq_real]; ring

lemma fltWeightedInner_invScale {P : StageParams d} {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u)
    (g z : FltState d) :
    fltWeightedInner P u (fltInvScale P u g) z = fltInner g z := by
  unfold fltWeightedInner fltInvScale fltInner
  have hpp : projPerp u (projPerp u g.1 + (fltRhoU P)⁻¹ • projU u g.1) = projPerp u g.1 := by
    rw [projPerp_add, projPerp_projPerp hu, projPerp_smul]
    have : projPerp u (projU u g.1) = 0 := by unfold projPerp; rw [projU_projU hu, sub_self]
    rw [this, smul_zero, add_zero]
  have hpu : projU u (projPerp u g.1 + (fltRhoU P)⁻¹ • projU u g.1) = (fltRhoU P)⁻¹ • projU u g.1 := by
    rw [projU_add, projU_smul, projU_projU hu]
    have : projU u (projPerp u g.1) = 0 := by unfold projPerp; rw [projU_sub, projU_projU hu, sub_self]
    rw [this, zero_add]
  rw [hpp, hpu, real_inner_smul_left, inner_eq_projPerp_add_projU hu g.1 z.1]
  have h1 : fltRhoU P * ((fltRhoU P)⁻¹ * inner ℝ (projU u g.1) (projU u z.1)) = inner ℝ (projU u g.1) (projU u z.1) := by
    field_simp [(fltRhoU_pos P).ne']
  have h2 : fltSigmaQ P * ((fltSigmaQ P)⁻¹ * g.2.2 * z.2.2) = g.2.2 * z.2.2 := by
    field_simp [(fltSigmaQ_pos P).ne']
  linarith

lemma fltNormSq_invScale {P : StageParams d} {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u)
    (g : FltState d) :
    fltNormSq P u (fltInvScale P u g) = fltDualNormSq P u g := by
  rw [← fltWeightedInner_self, fltWeightedInner_invScale hu]
  unfold fltInner fltInvScale fltDualNormSq
  rw [inner_eq_projPerp_add_projU hu g.1 (projPerp u g.1 + (fltRhoU P)⁻¹ • projU u g.1)]
  have hpp : projPerp u (projPerp u g.1 + (fltRhoU P)⁻¹ • projU u g.1) = projPerp u g.1 := by
    rw [projPerp_add, projPerp_projPerp hu, projPerp_smul]
    have : projPerp u (projU u g.1) = 0 := by unfold projPerp; rw [projU_projU hu, sub_self]
    rw [this, smul_zero, add_zero]
  have hpu : projU u (projPerp u g.1 + (fltRhoU P)⁻¹ • projU u g.1) = (fltRhoU P)⁻¹ • projU u g.1 := by
    rw [projU_add, projU_smul, projU_projU hu]
    have : projU u (projPerp u g.1) = 0 := by unfold projPerp; rw [projU_sub, projU_projU hu, sub_self]
    rw [this, zero_add]
  rw [hpp, hpu, real_inner_smul_right, real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq]; ring

lemma fltInner_le_cauchy {P : StageParams d} {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u)
    (g z : FltState d) :
    |fltInner g z| ≤ Real.sqrt (fltDualNormSq P u g) * Real.sqrt (fltNormSq P u z) := by
  have hcs : |fltWeightedInner P u (fltInvScale P u g) z| ≤
      Real.sqrt (fltNormSq P u (fltInvScale P u g)) * Real.sqrt (fltNormSq P u z) := by
    -- Real quadratic discriminant on `t ↦ fltNormSq P u (t • x + y) ≥ 0`:
    set x := fltInvScale P u g
    have hq : ∀ t : ℝ, 0 ≤ t ^ 2 * fltNormSq P u x + 2 * t * fltWeightedInner P u x z + fltNormSq P u z := fun t => by
      have hnn := fltNormSq_nonneg P u (t • x + z)
      have hexp : fltNormSq P u (t • x + z) = t ^ 2 * fltNormSq P u x + 2 * t * fltWeightedInner P u x z + fltNormSq P u z := by
        unfold fltNormSq fltWeightedInner
        change ‖projPerp u (t • x.1 + z.1)‖ ^ 2 + fltRhoU P * ‖projU u (t • x.1 + z.1)‖ ^ 2 +
            (t * x.2.1 + z.2.1) ^ 2 + fltSigmaQ P * (t * x.2.2 + z.2.2) ^ 2 = _
        rw [projPerp_add, projPerp_smul, projU_add, projU_smul, norm_add_sq_real, norm_add_sq_real,
          norm_smul, norm_smul, Real.norm_eq_abs, mul_pow, mul_pow, sq_abs,
          real_inner_smul_left, real_inner_smul_left]
        ring
      linarith
    have hdisc : (fltWeightedInner P u x z) ^ 2 ≤ fltNormSq P u x * fltNormSq P u z := by
      rcases eq_or_lt_of_le (fltNormSq_nonneg P u x) with hx0 | hxpos
      · by_contra hgt; push Not at hgt
        rw [← hx0, zero_mul] at hgt
        have hne : fltWeightedInner P u x z ≠ 0 := by intro h; rw [h] at hgt; norm_num at hgt
        have hbad := hq (-(fltNormSq P u z + 1) / (2 * fltWeightedInner P u x z))
        rw [← hx0, mul_zero, zero_add] at hbad
        have hc : 2 * (-(fltNormSq P u z + 1) / (2 * fltWeightedInner P u x z)) * fltWeightedInner P u x z =
            -(fltNormSq P u z + 1) := by field_simp [hne]
        linarith
      · have hmin := hq (-fltWeightedInner P u x z / fltNormSq P u x)
        have heq : (-fltWeightedInner P u x z / fltNormSq P u x) ^ 2 * fltNormSq P u x +
            2 * (-fltWeightedInner P u x z / fltNormSq P u x) * fltWeightedInner P u x z + fltNormSq P u z =
            (fltNormSq P u x * fltNormSq P u z - (fltWeightedInner P u x z) ^ 2) / fltNormSq P u x := by
          field_simp [hxpos.ne']; ring
        rw [heq, div_nonneg_iff] at hmin
        rcases hmin with ⟨h1, _⟩ | ⟨_, h2⟩ <;> linarith
    have hsq := Real.sqrt_le_sqrt hdisc
    rwa [Real.sqrt_sq_eq_abs, Real.sqrt_mul (fltNormSq_nonneg P u x)] at hsq
  rwa [fltWeightedInner_invScale hu, fltNormSq_invScale hu] at hcs

/-- Feasibility cone `K_cone = {(p, r) | r ≥ r₀ ∧ r⁻¹ • p ∈ E}` (`main.tex` line 1742). -/
def fltCone (P : StageParams d) (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) :
    Set (EuclideanSpace ℝ (Fin d) × ℝ) :=
  {pr | fltR0 P ≤ pr.2 ∧ pr.2⁻¹ • pr.1 ∈ filterDom P m A}

/-- Full saddle domain `K_cone × [0, 2]`. -/
def fltFeas (P : StageParams d) (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) :
    Set (FltState d) :=
  {x | (x.1, x.2.1) ∈ fltCone P m A ∧ x.2.2 ∈ Set.Icc (0 : ℝ) 2}

lemma fltCone_convex_closed (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) :
    Convex ℝ (fltCone P m A) ∧ IsClosed (fltCone P m A) := by
  have ⟨hE_conv, hE_comp⟩ := filterDom_convex_compact P m A
  have hE_cl : IsClosed (filterDom P m A) := hE_comp.isClosed
  refine ⟨?_, ?_⟩
  · intro x hx y hy a b ha hb hab
    have hr0 := fltR0_pos P
    have hrx : 0 < x.2 := lt_of_lt_of_le hr0 hx.1
    have hry : 0 < y.2 := lt_of_lt_of_le hr0 hy.1
    have hr_comb : fltR0 P ≤ a * x.2 + b * y.2 := by nlinarith [hx.1, hy.1]
    have hr_pos : 0 < a * x.2 + b * y.2 := lt_of_lt_of_le hr0 hr_comb
    refine ⟨hr_comb, ?_⟩
    have hw_eq : (a * x.2 + b * y.2)⁻¹ • (a • x.1 + b • y.1) =
        (a * x.2 / (a * x.2 + b * y.2)) • (x.2⁻¹ • x.1) +
        (b * y.2 / (a * x.2 + b * y.2)) • (y.2⁻¹ • y.1) := by
      rw [smul_add, smul_smul, smul_smul, smul_smul, smul_smul]
      congr 1
      · congr 1; field_simp [hr_pos.ne', hrx.ne']
      · congr 1; field_simp [hr_pos.ne', hry.ne']
    change (a * x.2 + b * y.2)⁻¹ • (a • x.1 + b • y.1) ∈ filterDom P m A
    rw [hw_eq]
    exact hE_conv hx.2 hy.2 (show (0 : ℝ) ≤ a * x.2 / (a * x.2 + b * y.2) by positivity)
      (show (0 : ℝ) ≤ b * y.2 / (a * x.2 + b * y.2) by positivity) (by field_simp [hr_pos.ne'])
  · have hcl1 : IsClosed {pr : EuclideanSpace ℝ (Fin d) × ℝ | fltR0 P ≤ pr.2} :=
      isClosed_le continuous_const continuous_snd
    have hcont_on : ContinuousOn (fun pr : EuclideanSpace ℝ (Fin d) × ℝ => pr.2⁻¹ • pr.1)
        {pr | fltR0 P ≤ pr.2} :=
      (continuousOn_snd.inv₀ fun pr hpr => (lt_of_lt_of_le (fltR0_pos P) hpr).ne').smul continuousOn_fst
    have hcl2 := hcont_on.preimage_isClosed_of_isClosed hcl1 hE_cl
    exact hcl2

/-- Perspective filter objective `eq:prox` (`main.tex` line 1744). -/
noncomputable def fltObj (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ)
    (u a : EuclideanSpace ℝ (Fin d)) (pr : EuclideanSpace ℝ (Fin d) × ℝ) : ℝ :=
  (1 / 2 : ℝ) * ‖projPerp u (pr.1 - a)‖ ^ 2 + (fltRhoU P / 2) * ‖projU u pr.1‖ ^ 2 +
    (fltOmega / 2) * pr.2 ^ 2 + pr.2 * (fltB + fltChi (fltMp P) (filterPsi P f m A f_r (pr.2⁻¹ • pr.1)))

/-- True monotone saddle operator `F(p, r, q)` (`main.tex` lines 1810–1817). -/
noncomputable def fltTrueOp (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ)
    (u a : EuclideanSpace ℝ (Fin d)) (x : FltState d) : FltState d :=
  let p := x.1; let r := x.2.1; let q := x.2.2
  let w := r⁻¹ • p
  let ψw := filterPsi P f m A f_r w
  let gw := filterPsiGrad P f m A w
  (projPerp u (p - a) + fltRhoU P • projU u p + q • gw,
   fltOmega * r + fltB + q * (ψw - 2 - inner ℝ gw w) - fltPen (fltMp P) q,
   -r * (ψw - 2 - fltPen' (fltMp P) q))

/-- Convexity of the perspective function `(p, r) ↦ r * g(r⁻¹ • p)` on `{r > 0}` for convex `g`. -/
private lemma perspective_convexOn {g : EuclideanSpace ℝ (Fin d) → ℝ} (hg : ConvexOn ℝ Set.univ g)
    {p₁ p₂ : EuclideanSpace ℝ (Fin d)} {r₁ r₂ a b : ℝ}
    (hr₁ : 0 < r₁) (hr₂ : 0 < r₂) (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 1) :
    (a * r₁ + b * r₂) * g ((a * r₁ + b * r₂)⁻¹ • (a • p₁ + b • p₂)) ≤
      a * (r₁ * g (r₁⁻¹ • p₁)) + b * (r₂ * g (r₂⁻¹ • p₂)) := by
  have hmin : 0 < min r₁ r₂ := lt_min hr₁ hr₂
  have hr : 0 < a * r₁ + b * r₂ := by nlinarith [min_le_left r₁ r₂, min_le_right r₁ r₂]
  have hw_eq : (a * r₁ + b * r₂)⁻¹ • (a • p₁ + b • p₂) =
      (a * r₁ / (a * r₁ + b * r₂)) • (r₁⁻¹ • p₁) +
      (b * r₂ / (a * r₁ + b * r₂)) • (r₂⁻¹ • p₂) := by
    rw [smul_add, smul_smul, smul_smul, smul_smul, smul_smul]
    congr 1 <;> congr 1 <;> field_simp [hr.ne', hr₁.ne', hr₂.ne']
  rw [hw_eq]
  have h1 := hg.2 (Set.mem_univ (r₁⁻¹ • p₁)) (Set.mem_univ (r₂⁻¹ • p₂))
    (show (0 : ℝ) ≤ a * r₁ / (a * r₁ + b * r₂) by positivity)
    (show (0 : ℝ) ≤ b * r₂ / (a * r₁ + b * r₂) by positivity) (by field_simp [hr.ne'])
  simp only [smul_eq_mul] at h1
  have hmul := mul_le_mul_of_nonneg_left h1 hr.le
  rw [mul_add] at hmul
  have hc1 : (a * r₁ + b * r₂) * (a * r₁ / (a * r₁ + b * r₂) * g (r₁⁻¹ • p₁)) = a * (r₁ * g (r₁⁻¹ • p₁)) := by
    field_simp [hr.ne']
  have hc2 : (a * r₁ + b * r₂) * (b * r₂ / (a * r₁ + b * r₂) * g (r₂⁻¹ • p₂)) = b * (r₂ * g (r₂⁻¹ • p₂)) := by
    field_simp [hr.ne']
  linarith

/-- Subgradient inequality for the perspective of a smooth convex function `g` on `{r > 0}`:
`r' * g(r'⁻¹ • p') ≥ r * g(r⁻¹ • p) + ⟨∇g(w), p' - p⟩ + (g(w) - ⟨∇g(w), w⟩) * (r' - r)`! -/
private lemma perspective_subgrad {g : EuclideanSpace ℝ (Fin d) → ℝ}
    {dg : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)}
    (hsub : ∀ w w', g w + inner ℝ (dg w) (w' - w) ≤ g w')
    {p p' : EuclideanSpace ℝ (Fin d)} {r r' : ℝ} (hr : 0 < r) (hr' : 0 < r') :
    let w := r⁻¹ • p
    r * g w + inner ℝ (dg w) (p' - p) + (g w - inner ℝ (dg w) w) * (r' - r) ≤ r' * g (r'⁻¹ • p') := by
  intro w
  have h1 := mul_le_mul_of_nonneg_left (hsub w (r'⁻¹ • p')) hr'.le
  have h2 : r' * inner ℝ (dg w) (r'⁻¹ • p' - w) = inner ℝ (dg w) p' - r' * inner ℝ (dg w) w := by
    rw [inner_sub_right, real_inner_smul_right]; field_simp [hr'.ne']
  have h3 : inner ℝ (dg w) p = r * inner ℝ (dg w) w := by
    dsimp [w]; rw [real_inner_smul_right]; field_simp [hr.ne']
  rw [mul_add, h2] at h1
  rw [inner_sub_right, h3]
  linarith

/-- Directional derivative of `fltObj` along any segment in `{r > 0}`: equals primal pairing with `fltTrueOp`! -/
private lemma hasDerivAt_fltObj_seg (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ)
    {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u) (a : EuclideanSpace ℝ (Fin d))
    {p Δp : EuclideanSpace ℝ (Fin d)} {r Δr : ℝ} (hr : 0 < r) :
    let q := fltQopt (fltMp P) (filterPsi P f m A f_r (r⁻¹ • p))
    let F := fltTrueOp P f m A f_r u a (p, r, q)
    HasDerivAt (fun t : ℝ => fltObj P f m A f_r u a (p + t • Δp, r + t * Δr))
      (inner ℝ F.1 Δp + F.2.1 * Δr) 0 := by
  intro q F
  have hm2 : 2 ≤ fltMp P := fltMp_ge_two P
  have ⟨hψ_fd, _, _, _⟩ := filterPsi_hasFDeriv_and_convex P hf m A f_r
  -- 1. Quadratic terms:
  have hq1 : HasDerivAt (fun t : ℝ => (1 / 2 : ℝ) * ‖projPerp u (p + t • Δp - a)‖ ^ 2)
      (inner ℝ (projPerp u (p - a)) Δp) 0 := by
    have hrew : (fun t : ℝ => (1 / 2 : ℝ) * ‖projPerp u (p + t • Δp - a)‖ ^ 2) =
        fun t => (1 / 2 : ℝ) * ‖projPerp u (p - a)‖ ^ 2 + t * inner ℝ (projPerp u (p - a)) (projPerp u Δp) +
          (1 / 2 : ℝ) * ‖projPerp u Δp‖ ^ 2 * t ^ 2 := funext fun t => by
      have h1 : projPerp u (p + t • Δp - a) = projPerp u (p - a) + t • projPerp u Δp := by
        rw [show p + t • Δp - a = (p - a) + t • Δp by abel, projPerp_add, projPerp_smul]
      rw [h1, norm_add_sq_real, norm_smul, Real.norm_eq_abs, real_inner_smul_right, mul_pow, sq_abs]; ring
    rw [hrew]
    have hd := ((hasDerivAt_const (0 : ℝ) ((1 / 2 : ℝ) * ‖projPerp u (p - a)‖ ^ 2)).add
      ((hasDerivAt_id (0 : ℝ)).mul_const (inner ℝ (projPerp u (p - a)) (projPerp u Δp)))).add
      ((hasDerivAt_pow 2 (0 : ℝ)).const_mul ((1 / 2 : ℝ) * ‖projPerp u Δp‖ ^ 2))
    refine hd.congr_deriv ?_
    have hin : inner ℝ (projPerp u (p - a)) Δp = inner ℝ (projPerp u (p - a)) (projPerp u Δp) := by
      rw [inner_eq_projPerp_add_projU hu, projPerp_projPerp hu]
      have : projU u (projPerp u (p - a)) = 0 := by unfold projPerp; rw [projU_sub, projU_projU hu, sub_self]
      rw [this, inner_zero_left, add_zero]
    rw [hin]; ring
  have hq2 : HasDerivAt (fun t : ℝ => (fltRhoU P / 2) * ‖projU u (p + t • Δp)‖ ^ 2)
      (inner ℝ (fltRhoU P • projU u p) Δp) 0 := by
    have hrew : (fun t : ℝ => (fltRhoU P / 2) * ‖projU u (p + t • Δp)‖ ^ 2) =
        fun t => (fltRhoU P / 2) * ‖projU u p‖ ^ 2 + t * (fltRhoU P * inner ℝ (projU u p) (projU u Δp)) +
          (fltRhoU P / 2) * ‖projU u Δp‖ ^ 2 * t ^ 2 := funext fun t => by
      rw [projU_add, projU_smul, norm_add_sq_real, norm_smul, Real.norm_eq_abs, real_inner_smul_right, mul_pow, sq_abs]; ring
    rw [hrew]
    have hd := ((hasDerivAt_const (0 : ℝ) ((fltRhoU P / 2) * ‖projU u p‖ ^ 2)).add
      ((hasDerivAt_id (0 : ℝ)).mul_const (fltRhoU P * inner ℝ (projU u p) (projU u Δp)))).add
      ((hasDerivAt_pow 2 (0 : ℝ)).const_mul ((fltRhoU P / 2) * ‖projU u Δp‖ ^ 2))
    refine hd.congr_deriv ?_
    have hin : inner ℝ (fltRhoU P • projU u p) Δp = fltRhoU P * inner ℝ (projU u p) (projU u Δp) := by
      rw [real_inner_smul_left, inner_eq_projPerp_add_projU hu, projU_projU hu]
      have : projPerp u (projU u p) = 0 := by unfold projPerp; rw [projU_projU hu, sub_self]
      rw [this, inner_zero_left, zero_add]
    rw [hin]; ring
  have hq3 : HasDerivAt (fun t : ℝ => (fltOmega / 2) * (r + t * Δr) ^ 2 + (r + t * Δr) * fltB)
      ((fltOmega * r + fltB) * Δr) 0 := by
    have hlin : HasDerivAt (fun t : ℝ => r + t * Δr) Δr 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const Δr).const_add r
    have hpow : HasDerivAt (fun t : ℝ => (r + t * Δr) ^ 2) (2 * r * Δr) 0 := by
      have h := (hasDerivAt_pow 2 (r + (0 : ℝ) * Δr)).comp 0 hlin
      simpa [Function.comp_def, mul_assoc] using h
    have h1 := hpow.const_mul (fltOmega / 2)
    have h2 := hlin.mul_const fltB
    refine (h1.add h2).congr_deriv ?_; ring
  -- 2. Perspective term `t ↦ (r + t Δr) * χ(ψ((r + t Δr)⁻¹ • (p + t Δp)))`:
  have hlin_r : HasDerivAt (fun t : ℝ => r + t * Δr) Δr 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const Δr).const_add r
  have hlin_p : HasDerivAt (fun t : ℝ => p + t • Δp) Δp 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const Δp).const_add p
  have hinv_r : HasDerivAt (fun t : ℝ => (r + t * Δr)⁻¹) (-Δr / r ^ 2) 0 := by
    have h := hlin_r.inv (by simpa using hr.ne')
    refine h.congr_deriv ?_; simp only [zero_mul, add_zero]
  have hw_d : HasDerivAt (fun t : ℝ => (r + t * Δr)⁻¹ • (p + t • Δp))
      (r⁻¹ • Δp - (Δr / r) • (r⁻¹ • p)) 0 := by
    have hsm := hinv_r.smul hlin_p
    convert hsm using 1; simp only [zero_mul, add_zero, zero_smul, sub_eq_add_neg, neg_div]
    rw [smul_smul, neg_smul]; congr 1
    · congr 1; ring
  have hψ_d : HasDerivAt (fun t : ℝ => filterPsi P f m A f_r ((r + t * Δr)⁻¹ • (p + t • Δp)))
      (r⁻¹ * inner ℝ (filterPsiGrad P f m A (r⁻¹ • p)) Δp -
        (Δr / r) * inner ℝ (filterPsiGrad P f m A (r⁻¹ • p)) (r⁻¹ • p)) 0 := by
    have h1 := (hψ_fd ((r + (0 : ℝ) * Δr)⁻¹ • (p + (0 : ℝ) • Δp))).comp_hasDerivAt 0 hw_d
    simp only [zero_mul, add_zero, zero_smul, Function.comp_def] at h1
    convert h1 using 1
    simp only [innerSL_apply_apply, inner_sub_right, real_inner_smul_right]
  have hχ_d : HasDerivAt (fun t : ℝ => fltChi (fltMp P) (filterPsi P f m A f_r ((r + t * Δr)⁻¹ • (p + t • Δp))))
      (q * (r⁻¹ * inner ℝ (filterPsiGrad P f m A (r⁻¹ • p)) Δp -
        (Δr / r) * inner ℝ (filterPsiGrad P f m A (r⁻¹ • p)) (r⁻¹ • p))) 0 := by
    have h1 := (hasDerivAt_fltChi hm2 (filterPsi P f m A f_r ((r + (0 : ℝ) * Δr)⁻¹ • (p + (0 : ℝ) • Δp)))).comp 0 hψ_d
    simpa [Function.comp_def, q] using h1
  have hpersp : HasDerivAt (fun t : ℝ => (r + t * Δr) * fltChi (fltMp P) (filterPsi P f m A f_r ((r + t * Δr)⁻¹ • (p + t • Δp))))
      (Δr * fltChi (fltMp P) (filterPsi P f m A f_r (r⁻¹ • p)) +
        q * inner ℝ (filterPsiGrad P f m A (r⁻¹ • p)) Δp -
        q * Δr * inner ℝ (filterPsiGrad P f m A (r⁻¹ • p)) (r⁻¹ • p)) 0 := by
    have h1 := hlin_r.mul hχ_d
    convert h1 using 1; simp only [zero_mul, add_zero, zero_smul]
    field_simp [hr.ne']; ring
  have hchi_eq : fltChi (fltMp P) (filterPsi P f m A f_r (r⁻¹ • p)) =
      q * (filterPsi P f m A f_r (r⁻¹ • p) - 2) - fltPen (fltMp P) q :=
    (fltQopt_spec hm2 _).2.1.symm
  -- Combine all pieces:
  have htot := ((hq1.add hq2).add hq3).add hpersp
  have hfn_eq : (fun t : ℝ => fltObj P f m A f_r u a (p + t • Δp, r + t * Δr)) =
      fun t => (((1 / 2 : ℝ) * ‖projPerp u (p + t • Δp - a)‖ ^ 2 + (fltRhoU P / 2) * ‖projU u (p + t • Δp)‖ ^ 2) +
        ((fltOmega / 2) * (r + t * Δr) ^ 2 + (r + t * Δr) * fltB)) +
        (r + t * Δr) * fltChi (fltMp P) (filterPsi P f m A f_r ((r + t * Δr)⁻¹ • (p + t • Δp))) :=
    funext fun t => by unfold fltObj; ring
  rw [hfn_eq]
  convert htot using 1
  dsimp only [F, fltTrueOp]
  rw [inner_add_left, inner_add_left, real_inner_smul_left, real_inner_smul_left, hchi_eq]
  ring

/-- Existence and uniqueness of the deterministic perspective filter minimizer `(p*, r*) ∈ fltCone`
when `0 ∈ filterDom` and `|ψ(0)| ≤ 1/4` (`main.tex` lines 1742–1753). -/
lemma fltObj_exists_unique_min (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ)
    {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u) (a : EuclideanSpace ℝ (Fin d))
    (h0_dom : (0 : EuclideanSpace ℝ (Fin d)) ∈ filterDom P m A) :
    ∃! pr : EuclideanSpace ℝ (Fin d) × ℝ, pr ∈ fltCone P m A ∧
      ∀ pr' ∈ fltCone P m A, fltObj P f m A f_r u a pr ≤ fltObj P f m A f_r u a pr' := by
  have hm2 : 2 ≤ fltMp P := fltMp_ge_two P
  have ⟨hχ_nn, _, _, hχ_mono, hχ_conv⟩ := fltChi_properties hm2
  have ⟨_, hψ_conv, hψ_cont, _⟩ := filterPsi_hasFDeriv_and_convex P hf m A f_r
  have ⟨hcone_conv, hcone_cl⟩ := fltCone_convex_closed P m A
  have h0_cone : ((0 : EuclideanSpace ℝ (Fin d)), fltR0 P) ∈ fltCone P m A := ⟨le_rfl, by simpa using h0_dom⟩
  -- Continuity of `fltObj` on `fltCone`:
  have hobj_cont : ContinuousOn (fltObj P f m A f_r u a) (fltCone P m A) := by
    have hinv_c : ContinuousOn (fun pr : EuclideanSpace ℝ (Fin d) × ℝ => pr.2⁻¹ • pr.1) (fltCone P m A) :=
      (continuousOn_snd.inv₀ fun pr hpr => (lt_of_lt_of_le (fltR0_pos P) hpr.1).ne').smul continuousOn_fst
    have hχ_c : Continuous (fltChi (fltMp P)) :=
      continuous_iff_continuousAt.mpr fun s => (hasDerivAt_fltChi hm2 s).continuousAt
    have hpp_c : Continuous (fun pr : EuclideanSpace ℝ (Fin d) × ℝ => projPerp u (pr.1 - a)) := by
      unfold projPerp projU
      exact (continuous_fst.sub continuous_const).sub
        (((innerSL ℝ u).continuous.comp (continuous_fst.sub continuous_const)).smul continuous_const)
    have hpu_c : Continuous (fun pr : EuclideanSpace ℝ (Fin d) × ℝ => projU u pr.1) := by
      unfold projU; exact ((innerSL ℝ u).continuous.comp continuous_fst).smul continuous_const
    unfold fltObj
    exact (((continuous_const.mul (hpp_c.norm.pow 2)).add (continuous_const.mul (hpu_c.norm.pow 2))).add
      (continuous_const.mul (continuous_snd.pow 2))).continuousOn.add
      (continuousOn_snd.mul (continuousOn_const.add (hχ_c.comp_continuousOn (hψ_cont.comp_continuousOn hinv_c))))
  -- Coercive compact slice `K_sub := fltCone ∩ {pr | ‖pr.1‖ ≤ R_p ∧ pr.2 ≤ R_r}`:
  let val0 : ℝ := fltObj P f m A f_r u a (0, fltR0 P)
  have hval0_nn : 0 ≤ val0 := by
    dsimp [val0]; unfold fltObj
    have := fltRhoU_pos P; have := fltOmega_pos; have := fltR0_pos P; have := fltB_pos; have := hχ_nn (filterPsi P f m A f_r ((fltR0 P)⁻¹ • 0))
    positivity
  let R_r : ℝ := Real.sqrt (2 * (val0 + 1) / fltOmega) + fltR0 P
  let R_p : ℝ := R_r * (P.K : ℝ)
  have hRr_pos : 0 < R_r := by dsimp [R_r]; linarith [Real.sqrt_nonneg (2 * (val0 + 1) / fltOmega), fltR0_pos P]
  have hRp_nn : 0 ≤ R_p := mul_nonneg hRr_pos.le (stageK_pos P).le
  let K_sub : Set (EuclideanSpace ℝ (Fin d) × ℝ) :=
    fltCone P m A ∩ (Metric.closedBall 0 R_p ×ˢ Set.Icc (fltR0 P) R_r)
  have hK_comp : IsCompact K_sub :=
    ((isCompact_closedBall (0 : EuclideanSpace ℝ (Fin d)) R_p).prod isCompact_Icc).of_isClosed_subset
      (hcone_cl.inter (Metric.isClosed_closedBall.prod isClosed_Icc)) Set.inter_subset_right
  have h0_K : ((0 : EuclideanSpace ℝ (Fin d)), fltR0 P) ∈ K_sub :=
    ⟨h0_cone, ⟨by simp [Metric.mem_closedBall, hRp_nn], ⟨le_rfl, by dsimp [R_r]; linarith [Real.sqrt_nonneg (2 * (val0 + 1) / fltOmega)]⟩⟩⟩
  obtain ⟨pr₀, hpr₀_K, hpr₀_min⟩ := hK_comp.exists_isMinOn ⟨_, h0_K⟩ (hobj_cont.mono Set.inter_subset_left)
  have hmin_all : ∀ pr' ∈ fltCone P m A, fltObj P f m A f_r u a pr₀ ≤ fltObj P f m A f_r u a pr' := fun pr' hpr' => by
    by_cases hmem : pr' ∈ K_sub
    · exact hpr₀_min hmem
    · -- Outside `K_sub`, we MUST have `pr'.2 > R_r`, hence `fltObj pr' > val0 ≥ fltObj pr₀`!
      have hr_gt : R_r < pr'.2 := by
        by_contra hle; push Not at hle
        apply hmem; refine ⟨hpr', ⟨?_, ⟨hpr'.1, hle⟩⟩⟩
        simp only [Metric.mem_closedBall, dist_zero_right]
        have hrp : 0 < pr'.2 := lt_of_lt_of_le (fltR0_pos P) hpr'.1
        have hwK : ‖pr'.2⁻¹ • pr'.1‖ ≤ (P.K : ℝ) := hpr'.2.1
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hrp), inv_mul_le_iff₀ hrp] at hwK
        exact le_trans hwK (mul_le_mul_of_nonneg_right hle (stageK_pos P).le)
      have hobj_gt : val0 < fltObj P f m A f_r u a pr' := by
        have h1 : (fltOmega / 2) * pr'.2 ^ 2 ≤ fltObj P f m A f_r u a pr' := by
          unfold fltObj
          have hnn1 : 0 ≤ (1 / 2 : ℝ) * ‖projPerp u (pr'.1 - a)‖ ^ 2 := by positivity
          have hnn2 : 0 ≤ (fltRhoU P / 2) * ‖projU u pr'.1‖ ^ 2 := mul_nonneg (by linarith [fltRhoU_pos P]) (sq_nonneg _)
          have hnn3 : 0 ≤ pr'.2 * (fltB + fltChi (fltMp P) (filterPsi P f m A f_r (pr'.2⁻¹ • pr'.1))) :=
            mul_nonneg (lt_of_lt_of_le (fltR0_pos P) hpr'.1).le (add_nonneg fltB_pos.le (hχ_nn _))
          linarith
        have hsq_gt : 2 * (val0 + 1) / fltOmega < pr'.2 ^ 2 := by
          have hsq0 : Real.sqrt (2 * (val0 + 1) / fltOmega) < pr'.2 := by
            dsimp [R_r] at hr_gt; linarith [fltR0_pos P]
          have := sq_lt_sq' (by linarith [Real.sqrt_nonneg (2 * (val0 + 1) / fltOmega)]) hsq0
          rwa [Real.sq_sqrt (by positivity [fltOmega_pos])] at this
        have hmul := mul_lt_mul_of_pos_left hsq_gt (show 0 < fltOmega / 2 by linarith [fltOmega_pos])
        have hc : (fltOmega / 2) * (2 * (val0 + 1) / fltOmega) = val0 + 1 := by field_simp [fltOmega_pos.ne']
        linarith
      exact le_trans (hpr₀_min h0_K) hobj_gt.le
  -- Uniqueness by strict midpoint convexity of `fltObj` on `fltCone`:
  refine ⟨pr₀, ⟨hpr₀_K.1, hmin_all⟩, fun pr ⟨hpr_c, hpr_min⟩ => ?_⟩
  have hmid_c : ((1 / 2 : ℝ) • pr.1 + (1 / 2 : ℝ) • pr₀.1, (1 / 2 : ℝ) * pr.2 + (1 / 2 : ℝ) * pr₀.2) ∈ fltCone P m A :=
    hcone_conv hpr_c hpr₀_K.1 (by norm_num) (by norm_num) (by norm_num)
  have hpersp_mid : ((1 / 2 : ℝ) * pr.2 + (1 / 2 : ℝ) * pr₀.2) *
      fltChi (fltMp P) (filterPsi P f m A f_r (((1 / 2 : ℝ) * pr.2 + (1 / 2 : ℝ) * pr₀.2)⁻¹ • ((1 / 2 : ℝ) • pr.1 + (1 / 2 : ℝ) • pr₀.1))) ≤
      (1 / 2 : ℝ) * (pr.2 * fltChi (fltMp P) (filterPsi P f m A f_r (pr.2⁻¹ • pr.1))) +
      (1 / 2 : ℝ) * (pr₀.2 * fltChi (fltMp P) (filterPsi P f m A f_r (pr₀.2⁻¹ • pr₀.1))) := by
    have hcomp_conv : ConvexOn ℝ Set.univ (fun w => fltChi (fltMp P) (filterPsi P f m A f_r w)) := by
      refine ⟨convex_univ, fun x _ y _ α β hα hβ hαβ => ?_⟩
      exact le_trans (hχ_mono (hψ_conv.2 (Set.mem_univ x) (Set.mem_univ y) hα hβ hαβ))
        (hχ_conv.2 (Set.mem_univ _) (Set.mem_univ _) hα hβ hαβ)
    exact perspective_convexOn hcomp_conv (lt_of_lt_of_le (fltR0_pos P) hpr_c.1)
      (lt_of_lt_of_le (fltR0_pos P) hpr₀_K.1.1) (by norm_num) (by norm_num) (by norm_num)
  have hmid_le : fltObj P f m A f_r u a ((1 / 2 : ℝ) • pr.1 + (1 / 2 : ℝ) • pr₀.1, (1 / 2 : ℝ) * pr.2 + (1 / 2 : ℝ) * pr₀.2) +
      (1 / 8 : ℝ) * (‖projPerp u (pr.1 - pr₀.1)‖ ^ 2 + fltRhoU P * ‖projU u (pr.1 - pr₀.1)‖ ^ 2 + fltOmega * (pr.2 - pr₀.2) ^ 2) ≤
      (1 / 2 : ℝ) * fltObj P f m A f_r u a pr + (1 / 2 : ℝ) * fltObj P f m A f_r u a pr₀ := by
    unfold fltObj
    have h1 : ‖projPerp u ((1 / 2 : ℝ) • pr.1 + (1 / 2 : ℝ) • pr₀.1 - a)‖ ^ 2 +
        (1 / 4 : ℝ) * ‖projPerp u (pr.1 - pr₀.1)‖ ^ 2 =
        (1 / 2 : ℝ) * ‖projPerp u (pr.1 - a)‖ ^ 2 + (1 / 2 : ℝ) * ‖projPerp u (pr₀.1 - a)‖ ^ 2 := by
      have ha_eq : projPerp u ((1 / 2 : ℝ) • pr.1 + (1 / 2 : ℝ) • pr₀.1 - a) =
          (1 / 2 : ℝ) • (projPerp u (pr.1 - a) + projPerp u (pr₀.1 - a)) := by
        rw [show (1 / 2 : ℝ) • pr.1 + (1 / 2 : ℝ) • pr₀.1 - a = (1 / 2 : ℝ) • ((pr.1 - a) + (pr₀.1 - a)) by module,
          projPerp_smul, projPerp_add]
      have hd_eq : projPerp u (pr.1 - pr₀.1) = projPerp u (pr.1 - a) - projPerp u (pr₀.1 - a) := by
        rw [show pr.1 - pr₀.1 = (pr.1 - a) - (pr₀.1 - a) by abel, projPerp_sub]
      rw [ha_eq, hd_eq, norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2), mul_pow,
        norm_add_sq_real, norm_sub_sq_real]; ring
    have h2 : ‖projU u ((1 / 2 : ℝ) • pr.1 + (1 / 2 : ℝ) • pr₀.1)‖ ^ 2 +
        (1 / 4 : ℝ) * ‖projU u (pr.1 - pr₀.1)‖ ^ 2 =
        (1 / 2 : ℝ) * ‖projU u pr.1‖ ^ 2 + (1 / 2 : ℝ) * ‖projU u pr₀.1‖ ^ 2 := by
      rw [projU_add, projU_smul, projU_smul, ← smul_add, projU_sub,
        norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2), mul_pow,
        norm_add_sq_real, norm_sub_sq_real]; ring
    nlinarith [h1, h2, hpersp_mid, fltRhoU_pos P, fltOmega_pos]
  have heq_val : fltObj P f m A f_r u a pr = fltObj P f m A f_r u a pr₀ :=
    le_antisymm (hpr_min pr₀ hpr₀_K.1) (hmin_all pr hpr_c)
  have hge_mid := hmin_all _ hmid_c
  have hquad0 : ‖projPerp u (pr.1 - pr₀.1)‖ ^ 2 + fltRhoU P * ‖projU u (pr.1 - pr₀.1)‖ ^ 2 + fltOmega * (pr.2 - pr₀.2) ^ 2 ≤ 0 := by
    linarith
  have hpp0 : ‖projPerp u (pr.1 - pr₀.1)‖ ^ 2 = 0 := by
    nlinarith [sq_nonneg ‖projPerp u (pr.1 - pr₀.1)‖, mul_nonneg (fltRhoU_pos P).le (sq_nonneg ‖projU u (pr.1 - pr₀.1)‖),
      mul_nonneg fltOmega_pos.le (sq_nonneg (pr.2 - pr₀.2))]
  have hpu0 : ‖projU u (pr.1 - pr₀.1)‖ ^ 2 = 0 := by
    have : fltRhoU P * ‖projU u (pr.1 - pr₀.1)‖ ^ 2 ≤ 0 := by
      nlinarith [sq_nonneg ‖projPerp u (pr.1 - pr₀.1)‖, mul_nonneg fltOmega_pos.le (sq_nonneg (pr.2 - pr₀.2))]
    exact le_antisymm (nonpos_of_mul_nonpos_right this (fltRhoU_pos P)) (sq_nonneg _)
  have hr0 : (pr.2 - pr₀.2) ^ 2 = 0 := by
    have : fltOmega * (pr.2 - pr₀.2) ^ 2 ≤ 0 := by
      nlinarith [sq_nonneg ‖projPerp u (pr.1 - pr₀.1)‖, mul_nonneg (fltRhoU_pos P).le (sq_nonneg ‖projU u (pr.1 - pr₀.1)‖)]
    exact le_antisymm (nonpos_of_mul_nonpos_right this fltOmega_pos) (sq_nonneg _)
  have hp_eq : pr.1 = pr₀.1 := by
    have hns : ‖pr.1 - pr₀.1‖ ^ 2 = 0 := by rw [norm_sq_eq_projPerp_add_projU hu, hpp0, hpu0, add_zero]
    exact sub_eq_zero.mp (norm_eq_zero.mp (sq_eq_zero_iff.mp hns))
  exact Prod.ext hp_eq (sub_eq_zero.mp (sq_eq_zero_iff.mp hr0))

section
open Classical
/-- Exact deterministic saddle point `x* = (p*, r*, q*)` of `eq:prox`. -/
noncomputable def fltExactStar (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ)
    (u a : EuclideanSpace ℝ (Fin d)) : FltState d :=
  if h : IsConvexBoundedLoss f ∧ IsUnitOrZero u ∧ (0 : EuclideanSpace ℝ (Fin d)) ∈ filterDom P m A then
    let pr := (fltObj_exists_unique_min P h.1 m A f_r h.2.1 a h.2.2).choose
    (pr.1, pr.2, fltQopt (fltMp P) (filterPsi P f m A f_r (pr.2⁻¹ • pr.1)))
  else (0, fltR0 P, 0)
end

/-- Exact deterministic filtered vector `v = p*_⊥ + a_U` (`main.tex` line 1749). -/
noncomputable def fltExactV (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ)
    (u a : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  projPerp u (fltExactStar P f m A f_r u a).1 + projU u a

/-- Saddle-point strong monotonicity helper for `fltExact_properties` (factored for clean heartbeats). -/
private lemma fltExact_strong_aux (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ)
    {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u) (a : EuclideanSpace ℝ (Fin d))
    {pStar : EuclideanSpace ℝ (Fin d)} {rStar qStar : ℝ}
    (hrStar_ge : fltR0 P ≤ rStar) (hq_mem : qStar ∈ Set.Icc (0 : ℝ) 2)
    (hprimal_vi : ∀ (p' : EuclideanSpace ℝ (Fin d)) (r' : ℝ), (p', r') ∈ fltCone P m A →
      inner ℝ (fltTrueOp P f m A f_r u a (pStar, rStar, qStar)).1 (p' - pStar) +
        (fltTrueOp P f m A f_r u a (pStar, rStar, qStar)).2.1 * (r' - rStar) ≥ 0)
    (hq_vi : ∀ q' ∈ Set.Icc (0 : ℝ) 2,
      (filterPsi P f m A f_r (rStar⁻¹ • pStar) - 2 - fltPen' (fltMp P) qStar) * (q' - qStar) ≤ 0) :
    ∀ x ∈ fltFeas P m A,
      fltInner (fltTrueOp P f m A f_r u a x) (x - (pStar, rStar, qStar)) ≥
        fltOmega * fltNormSq P u (x - (pStar, rStar, qStar)) := by
  have hm2 : 2 ≤ fltMp P := fltMp_ge_two P
  have ⟨hψ_fd, hψ_conv, _, _⟩ := filterPsi_hasFDeriv_and_convex P hf m A f_r
  have hrStar_pos : 0 < rStar := lt_of_lt_of_le (fltR0_pos P) hrStar_ge
  intro x hx
  rcases x with ⟨p, r, q⟩
  rcases hx with ⟨⟨hr_ge, hw_dom⟩, hq_x_mem⟩
  have hr_pos : 0 < r := lt_of_lt_of_le (fltR0_pos P) hr_ge
  let L : EuclideanSpace ℝ (Fin d) → ℝ → ℝ → ℝ := fun p' r' q' =>
    (1 / 2 : ℝ) * ‖projPerp u (p' - a)‖ ^ 2 + (fltRhoU P / 2) * ‖projU u p'‖ ^ 2 + (fltOmega / 2) * r' ^ 2 +
      r' * (fltB + q' * (filterPsi P f m A f_r (r'⁻¹ • p') - 2) - fltPen (fltMp P) q')
  have hL_primal : ∀ (p₁ p₂ : EuclideanSpace ℝ (Fin d)) (r₁ r₂ q' : ℝ),
      0 < r₁ → 0 < r₂ → 0 ≤ q' →
      let F₁ := fltTrueOp P f m A f_r u a (p₁, r₁, q')
      L p₁ r₁ q' + inner ℝ F₁.1 (p₂ - p₁) + F₁.2.1 * (r₂ - r₁) +
        (1 / 2 : ℝ) * (‖projPerp u (p₂ - p₁)‖ ^ 2 + fltRhoU P * ‖projU u (p₂ - p₁)‖ ^ 2 + fltOmega * (r₂ - r₁) ^ 2) ≤
      L p₂ r₂ q' := fun p₁ p₂ r₁ r₂ q' hr₁ hr₂ hq' => by
    dsimp only [L, fltTrueOp]
    have hq1 : (1 / 2 : ℝ) * ‖projPerp u (p₁ - a)‖ ^ 2 + inner ℝ (projPerp u (p₁ - a)) (p₂ - p₁) +
        (1 / 2 : ℝ) * ‖projPerp u (p₂ - p₁)‖ ^ 2 = (1 / 2 : ℝ) * ‖projPerp u (p₂ - a)‖ ^ 2 := by
      have hin : inner ℝ (projPerp u (p₁ - a)) (p₂ - p₁) = inner ℝ (projPerp u (p₁ - a)) (projPerp u (p₂ - p₁)) := by
        rw [inner_eq_projPerp_add_projU hu, projPerp_projPerp hu]
        have : projU u (projPerp u (p₁ - a)) = 0 := by unfold projPerp; rw [projU_sub, projU_projU hu, sub_self]
        rw [this, inner_zero_left, add_zero]
      have hsp : projPerp u (p₂ - a) = projPerp u (p₁ - a) + projPerp u (p₂ - p₁) := by
        rw [← projPerp_add]; congr 1; abel
      rw [hsp, norm_add_sq_real, hin]; ring
    have hq2 : (fltRhoU P / 2) * ‖projU u p₁‖ ^ 2 + fltRhoU P * inner ℝ (projU u p₁) (p₂ - p₁) +
        (fltRhoU P / 2) * ‖projU u (p₂ - p₁)‖ ^ 2 = (fltRhoU P / 2) * ‖projU u p₂‖ ^ 2 := by
      have hin : inner ℝ (projU u p₁) (p₂ - p₁) = inner ℝ (projU u p₁) (projU u (p₂ - p₁)) := by
        rw [inner_eq_projPerp_add_projU hu, projU_projU hu]
        have : projPerp u (projU u p₁) = 0 := by unfold projPerp; rw [projU_projU hu, sub_self]
        rw [this, inner_zero_left, zero_add]
      have hsp : projU u p₂ = projU u p₁ + projU u (p₂ - p₁) := by rw [← projU_add]; congr 1; abel
      rw [hsp, norm_add_sq_real, hin]; ring
    have hq3 : (fltOmega / 2) * r₁ ^ 2 + fltOmega * r₁ * (r₂ - r₁) + (fltOmega / 2) * (r₂ - r₁) ^ 2 = (fltOmega / 2) * r₂ ^ 2 := by ring
    have hpersp := perspective_subgrad (fun w₁ w₂ => convex_hasFDerivAt_subgrad hψ_conv (fun z => hψ_fd z) w₁ w₂) hr₁ hr₂
      (p := p₁) (p' := p₂)
    have hmul := mul_le_mul_of_nonneg_left hpersp hq'
    rw [inner_add_left, inner_add_left, real_inner_smul_left, real_inner_smul_left]
    linarith only [hq1, hq2, hq3, hmul]
  have hL_dual : ∀ (p' : EuclideanSpace ℝ (Fin d)) (r' q₁ q₂ : ℝ),
      0 < r' → 0 ≤ q₁ → 0 ≤ q₂ →
      let F₁ := fltTrueOp P f m A f_r u a (p', r', q₁)
      L p' r' q₂ ≤ L p' r' q₁ - F₁.2.2 * (q₂ - q₁) - (r' / 2) * (q₂ - q₁) ^ 2 := fun p' r' q₁ q₂ hr' hq₁ hq₂ => by
    dsimp only [L, fltTrueOp]
    have hsc := mul_le_mul_of_nonneg_left (fltPen_strong_convex hm2 hq₁ hq₂) hr'.le
    linarith only [hsc]
  have h1 := hL_primal p pStar r rStar q hr_pos hrStar_pos hq_x_mem.1
  have h2 := hL_primal pStar p rStar r qStar hrStar_pos hr_pos hq_mem.1
  have h3 := hL_dual p r q qStar hr_pos hq_x_mem.1 hq_mem.1
  have h4 := hL_dual pStar rStar qStar q hrStar_pos hq_mem.1 hq_x_mem.1
  dsimp only at h1 h2 h3 h4
  have hvi_tot : 0 ≤ fltInner (fltTrueOp P f m A f_r u a (pStar, rStar, qStar)) ((p, r, q) - (pStar, rStar, qStar)) := by
    unfold fltInner
    have hp_vi := hprimal_vi p r ⟨hr_ge, hw_dom⟩
    have hd_vi : 0 ≤ (fltTrueOp P f m A f_r u a (pStar, rStar, qStar)).2.2 * (q - qStar) := by
      dsimp only [fltTrueOp]
      have hqv := hq_vi q hq_x_mem
      have hre : -rStar * (filterPsi P f m A f_r (rStar⁻¹ • pStar) - 2 - fltPen' (fltMp P) qStar) * (q - qStar) =
          rStar * -((filterPsi P f m A f_r (rStar⁻¹ • pStar) - 2 - fltPen' (fltMp P) qStar) * (q - qStar)) := by ring
      rw [hre]; exact mul_nonneg hrStar_pos.le (by linarith only [hqv])
    change 0 ≤ inner ℝ (fltTrueOp P f m A f_r u a (pStar, rStar, qStar)).1 (p - pStar) +
      (fltTrueOp P f m A f_r u a (pStar, rStar, qStar)).2.1 * (r - rStar) +
      (fltTrueOp P f m A f_r u a (pStar, rStar, qStar)).2.2 * (q - qStar)
    linarith only [hp_vi, hd_vi]
  have hsum : ‖projPerp u (p - pStar)‖ ^ 2 + fltRhoU P * ‖projU u (p - pStar)‖ ^ 2 +
      fltOmega * (r - rStar) ^ 2 + ((r + rStar) / 2) * (q - qStar) ^ 2 ≤
      fltInner (fltTrueOp P f m A f_r u a (p, r, q)) ((p, r, q) - (pStar, rStar, qStar)) := by
    have hneg1 : pStar - p = -(p - pStar) := by abel
    have hneg2 : rStar - r = -(r - rStar) := by ring
    have hneg3 : qStar - q = -(q - qStar) := by ring
    have hnorm_sym1 : ‖projPerp u (pStar - p)‖ ^ 2 = ‖projPerp u (p - pStar)‖ ^ 2 := by
      rw [projPerp_sub, projPerp_sub, norm_sub_rev]
    have hnorm_sym2 : ‖projU u (pStar - p)‖ ^ 2 = ‖projU u (p - pStar)‖ ^ 2 := by
      rw [projU_sub, projU_sub, norm_sub_rev]
    have hsq_sym1 : (rStar - r) ^ 2 = (r - rStar) ^ 2 := by ring
    have hsq_sym2 : (qStar - q) ^ 2 = (q - qStar) ^ 2 := by ring
    have hin_neg : inner ℝ (fltTrueOp P f m A f_r u a (p, r, q)).1 (pStar - p) =
        -inner ℝ (fltTrueOp P f m A f_r u a (p, r, q)).1 (p - pStar) := by rw [hneg1, inner_neg_right]
    unfold fltInner at hvi_tot ⊢
    change _ ≤ inner ℝ (fltTrueOp P f m A f_r u a (p, r, q)).1 (p - pStar) +
      (fltTrueOp P f m A f_r u a (p, r, q)).2.1 * (r - rStar) +
      (fltTrueOp P f m A f_r u a (p, r, q)).2.2 * (q - qStar)
    change 0 ≤ inner ℝ (fltTrueOp P f m A f_r u a (pStar, rStar, qStar)).1 (p - pStar) +
      (fltTrueOp P f m A f_r u a (pStar, rStar, qStar)).2.1 * (r - rStar) +
      (fltTrueOp P f m A f_r u a (pStar, rStar, qStar)).2.2 * (q - qStar) at hvi_tot
    rw [hnorm_sym1, hnorm_sym2, hsq_sym1, hneg2, hin_neg] at h1
    rw [hsq_sym2, hneg3] at h3
    linarith only [h1, h2, h3, h4, hvi_tot]
  have hω1 : fltOmega ≤ 1 := by unfold fltOmega; norm_num
  have hq_wt : fltOmega * fltSigmaQ P ≤ (r + rStar) / 2 := by
    have h1 : fltSigmaQ P ≤ fltR0 P := by
      unfold fltSigmaQ fltR0
      have hK1 := stageK_ge_one P
      have hK3 : (P.K : ℝ) ≤ (P.K : ℝ) ^ 3 := by nlinarith only [hK1, sq_nonneg (P.K : ℝ)]
      exact one_div_le_one_div_of_le (stageK_pos P) hK3
    have h2 : fltOmega * fltSigmaQ P ≤ fltSigmaQ P := mul_le_of_le_one_left (fltSigmaQ_pos P).le hω1
    linarith only [h1, h2, hr_ge, hrStar_ge]
  have hnorm_eq : fltNormSq P u ((p, r, q) - (pStar, rStar, qStar)) =
      ‖projPerp u (p - pStar)‖ ^ 2 + fltRhoU P * ‖projU u (p - pStar)‖ ^ 2 +
      (r - rStar) ^ 2 + fltSigmaQ P * (q - qStar) ^ 2 := rfl
  rw [hnorm_eq]
  have hpp_le : fltOmega * ‖projPerp u (p - pStar)‖ ^ 2 ≤ ‖projPerp u (p - pStar)‖ ^ 2 :=
    mul_le_of_le_one_left (sq_nonneg _) hω1
  have hpu_le : fltOmega * (fltRhoU P * ‖projU u (p - pStar)‖ ^ 2) ≤ fltRhoU P * ‖projU u (p - pStar)‖ ^ 2 :=
    mul_le_of_le_one_left (mul_nonneg (fltRhoU_pos P).le (sq_nonneg _)) hω1
  have hq_le : fltOmega * (fltSigmaQ P * (q - qStar) ^ 2) ≤ ((r + rStar) / 2) * (q - qStar) ^ 2 := by
    rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right hq_wt (sq_nonneg _)
  linarith only [hsum, hpp_le, hpu_le, hq_le]

/-- **Master Deterministic Perspective Filter Theorem (`main.tex` Eqs. `eq:normfilter`, `eq:lead`, `eq:alignment`, `eq:strong`)**:
For any `IsConvexBoundedLoss f`, `IsUnitOrZero u`, `‖a‖ ≤ 1000`, `0 ∈ filterDom`, `|ψ(0)| ≤ 1/4`,
the exact saddle point `x* = (p*, r*, q*) = fltExactStar ...` and `v = fltExactV ...` satisfy:
1. `x* ∈ fltFeas P m A`,
2. **`eq:normfilter`**: `‖(p* - a)_⊥‖² + ρ_U ‖p*_U‖² + ω (r*)² ≤ 1002²`, `‖v‖ < 4000`, `r* ≤ 1002 * 10¹¹`,
   and `fltNormSq P u (x* - (0, r₀, 0)) < (fltBstar / 4)²`,
3. **`eq:lead`**: for every `w ∈ filterDom` with `ψ(w) ≤ 2`, `⟨a - v, w⟩ ≤ 2 * 10⁻⁶`,
4. **`eq:alignment`**: if `a = g + ε_vec` satisfies `K |⟨u, ε_vec⟩| ≤ ε` and `symmSuppFunc S₀ ε_vec ≤ ε` (`ε = 10⁻¹³`),
   then `⟨g, v⟩ ≥ ‖v‖² - (5 + 1000) * ε / K`,
5. **`eq:strong`**: for EVERY `x ∈ fltFeas P m A`, `fltInner (fltTrueOp ... x) (x - x*) ≥ fltOmega * fltNormSq P u (x - x*)`! -/
theorem fltExact_properties (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ)
    {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u)
    {a : EuclideanSpace ℝ (Fin d)} (ha : ‖a‖ ≤ fltMa)
    (h0_dom : (0 : EuclideanSpace ℝ (Fin d)) ∈ filterDom P m A)
    (hpsi0 : |filterPsi P f m A f_r 0| ≤ 1 / 4) :
    let xStar := fltExactStar P f m A f_r u a
    let v := fltExactV P f m A f_r u a
    let x₀ : FltState d := (0, fltR0 P, 0)
    xStar ∈ fltFeas P m A ∧
    (‖projPerp u (xStar.1 - a)‖ ^ 2 + fltRhoU P * ‖projU u xStar.1‖ ^ 2 + fltOmega * xStar.2.1 ^ 2 ≤ (fltMa + 2) ^ 2) ∧
    ‖v‖ < 4000 ∧
    fltNormSq P u (xStar - x₀) < (fltBstar / 4) ^ 2 ∧
    (∀ w ∈ filterDom P m A, filterPsi P f m A f_r w ≤ 2 → inner ℝ (a - v) w ≤ 2 * (10 : ℝ) ^ (-6 : ℤ)) ∧
    (∀ (g : EuclideanSpace ℝ (Fin d)),
      let eps := a - g
      (P.K : ℝ) * |inner ℝ u eps| ≤ (10 : ℝ) ^ (-13 : ℤ) →
      symmSuppFunc (filterS0 P f m A f_r) eps ≤ (10 : ℝ) ^ (-13 : ℤ) →
      inner ℝ g v ≥ ‖v‖ ^ 2 - (5 + fltMa) * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) ∧
    (∀ x ∈ fltFeas P m A,
      fltInner (fltTrueOp P f m A f_r u a x) (x - xStar) ≥ fltOmega * fltNormSq P u (x - xStar)) := by
  intro xStar v x₀
  have hm2 : 2 ≤ fltMp P := fltMp_ge_two P
  have ⟨hχ_nn, hχ_zero, hχ_lb, hχ_mono, hχ_conv⟩ := fltChi_properties hm2
  have ⟨hψ_fd, hψ_conv, _, _⟩ := filterPsi_hasFDeriv_and_convex P hf m A f_r
  have ⟨hcone_conv, _⟩ := fltCone_convex_closed P m A
  have hcond : IsConvexBoundedLoss f ∧ IsUnitOrZero u ∧ (0 : EuclideanSpace ℝ (Fin d)) ∈ filterDom P m A :=
    ⟨hf, hu, h0_dom⟩
  have hspec := (fltObj_exists_unique_min P hf m A f_r hu a h0_dom).choose_spec.1
  set prStar := (fltObj_exists_unique_min P hf m A f_r hu a h0_dom).choose
  set pStar := prStar.1; set rStar := prStar.2
  set wStar := rStar⁻¹ • pStar
  set qStar := fltQopt (fltMp P) (filterPsi P f m A f_r wStar)
  have hxStar_eq : xStar = (pStar, rStar, qStar) := by
    unfold xStar fltExactStar; split_ifs; rfl
  have hrStar_ge : fltR0 P ≤ rStar := hspec.1.1
  have hrStar_pos : 0 < rStar := lt_of_lt_of_le (fltR0_pos P) hrStar_ge
  have hwStar_dom : wStar ∈ filterDom P m A := hspec.1.2
  have ⟨hq_mem, hq_eq, hq_max, hq_vi⟩ := fltQopt_spec hm2 (filterPsi P f m A f_r wStar)
  have hxStar_feas : xStar ∈ fltFeas P m A := by rw [hxStar_eq]; exact ⟨hspec.1, hq_mem⟩
  -- (A) `eq:normfilter`: compare `fltObj prStar ≤ fltObj (0, r₀)`:
  have h0_cone : ((0 : EuclideanSpace ℝ (Fin d)), fltR0 P) ∈ fltCone P m A := ⟨le_rfl, by simpa using h0_dom⟩
  have hcmp0 := hspec.2 (0, fltR0 P) h0_cone
  have hχ0 : fltChi (fltMp P) (filterPsi P f m A f_r ((fltR0 P)⁻¹ • 0)) = 0 := by
    rw [smul_zero]; exact hχ_zero _ (by linarith [(abs_le.mp hpsi0).2])
  have hquad_bd : ‖projPerp u (pStar - a)‖ ^ 2 + fltRhoU P * ‖projU u pStar‖ ^ 2 + fltOmega * rStar ^ 2 ≤ (fltMa + 2) ^ 2 := by
    unfold fltObj at hcmp0
    have hpneg : projPerp u ((0 : EuclideanSpace ℝ (Fin d)) - a) = -projPerp u a := by
      rw [zero_sub, ← neg_one_smul ℝ a, projPerp_smul, neg_one_smul]
    dsimp only at hcmp0
    rw [hχ0, add_zero, hpneg, norm_neg, projU_zero, norm_zero,
      zero_pow (by norm_num : (2 : ℕ) ≠ 0), mul_zero, add_zero] at hcmp0
    have hnn_persp : 0 ≤ rStar * (fltB + fltChi (fltMp P) (filterPsi P f m A f_r wStar)) :=
      mul_nonneg hrStar_pos.le (add_nonneg fltB_pos.le (hχ_nn _))
    have ha_perp : ‖projPerp u a‖ ^ 2 ≤ fltMa ^ 2 :=
      pow_le_pow_left₀ (norm_nonneg _) (le_trans (norm_projPerp_le hu a) ha) 2
    have hr0_1 : fltR0 P ≤ 1 := fltR0_le_one P
    have hr0_sq : (fltR0 P) ^ 2 ≤ 1 := by nlinarith [fltR0_pos P]
    have h_rhs : (1 / 2 : ℝ) * ‖projPerp u a‖ ^ 2 + fltOmega / 2 * (fltR0 P) ^ 2 + fltR0 P * fltB ≤ (fltMa + 2) ^ 2 / 2 := by
      unfold fltMa fltOmega fltB at *
      norm_num at ha_perp ⊢
      nlinarith [ha_perp, hr0_1, hr0_sq, fltR0_pos P]
    linarith [hcmp0, hnn_persp, h_rhs]
  have hp_perp_a : ‖projPerp u (pStar - a)‖ ≤ 1002 := by
    have hsq : ‖projPerp u (pStar - a)‖ ^ 2 ≤ 1002 ^ 2 := by
      have h1 : 0 ≤ fltRhoU P * ‖projU u pStar‖ ^ 2 := mul_nonneg (fltRhoU_pos P).le (sq_nonneg _)
      have h2 : 0 ≤ fltOmega * rStar ^ 2 := mul_nonneg fltOmega_pos.le (sq_nonneg _)
      unfold fltMa at hquad_bd; linarith
    have := Real.sqrt_le_sqrt hsq
    rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 1002)] at this
  have hv_eq : v = projPerp u pStar + projU u a := by
    unfold v fltExactV; rw [show fltExactStar P f m A f_r u a = (pStar, rStar, qStar) from hxStar_eq]
  have hv_norm : ‖v‖ < 4000 := by
    rw [hv_eq]
    have hpp_eq : projPerp u pStar = projPerp u (pStar - a) + projPerp u a := by rw [projPerp_sub]; abel
    have hpp_le : ‖projPerp u pStar‖ ≤ 2002 := by
      rw [hpp_eq]; exact le_trans (norm_add_le _ _) (by linarith [norm_projPerp_le hu a, show fltMa = 1000 from rfl])
    have hau_le : ‖projU u a‖ ≤ 1000 := le_trans (norm_projU_le hu a) ha
    calc ‖projPerp u pStar + projU u a‖ ≤ ‖projPerp u pStar‖ + ‖projU u a‖ := norm_add_le _ _
      _ ≤ 2002 + 1000 := add_le_add hpp_le hau_le
      _ < 4000 := by norm_num
  have hrStar_le : rStar ≤ 1002 * (10 : ℝ) ^ (11 : ℕ) := by
    have hsq : fltOmega * rStar ^ 2 ≤ 1002 ^ 2 := by
      have h1 : 0 ≤ ‖projPerp u (pStar - a)‖ ^ 2 := sq_nonneg _
      have h2 : 0 ≤ fltRhoU P * ‖projU u pStar‖ ^ 2 := mul_nonneg (fltRhoU_pos P).le (sq_nonneg _)
      unfold fltMa at hquad_bd; linarith
    have hsq2 : rStar ^ 2 ≤ (1002 * (10 : ℝ) ^ (11 : ℕ)) ^ 2 := by
      unfold fltOmega at hsq; norm_num at hsq ⊢; linarith
    have := Real.sqrt_le_sqrt hsq2
    rwa [Real.sqrt_sq hrStar_pos.le, Real.sqrt_sq (by positivity)] at this
  have hxStar_dist : fltNormSq P u (xStar - x₀) < (fltBstar / 4) ^ 2 := by
    rw [hxStar_eq]; dsimp [x₀]; unfold fltNormSq
    change ‖projPerp u (pStar - 0)‖ ^ 2 + fltRhoU P * ‖projU u (pStar - 0)‖ ^ 2 +
      (rStar - fltR0 P) ^ 2 + fltSigmaQ P * (qStar - 0) ^ 2 < _
    simp only [sub_zero]
    have hpp_le : ‖projPerp u pStar‖ ≤ 2002 := by
      rw [show projPerp u pStar = projPerp u (pStar - a) + projPerp u a by rw [projPerp_sub]; abel]
      exact le_trans (norm_add_le _ _) (by linarith [norm_projPerp_le hu a, show fltMa = 1000 from rfl])
    have hpp_sq : ‖projPerp u pStar‖ ^ 2 ≤ 2002 ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hpp_le 2
    have hpu_sq : fltRhoU P * ‖projU u pStar‖ ^ 2 ≤ 1002 ^ 2 := by
      unfold fltMa at hquad_bd; linarith [sq_nonneg ‖projPerp u (pStar - a)‖, mul_nonneg fltOmega_pos.le (sq_nonneg rStar)]
    have hr_sq : (rStar - fltR0 P) ^ 2 ≤ (1002 * (10 : ℝ) ^ (11 : ℕ)) ^ 2 :=
      pow_le_pow_left₀ (by linarith) (by linarith [fltR0_pos P]) 2
    have hq_sq : fltSigmaQ P * qStar ^ 2 ≤ 4 := by
      have hsq1 : fltSigmaQ P ≤ 1 := by unfold fltSigmaQ; rw [div_le_one (pow_pos (stageK_pos P) 3)]; exact one_le_pow₀ (stageK_ge_one P)
      have hq2 : qStar ^ 2 ≤ 4 := by nlinarith [hq_mem.1, hq_mem.2]
      nlinarith [fltSigmaQ_pos P]
    unfold fltBstar; norm_num at *; linarith
  -- (B) Primal Variational Inequality at `(pStar, rStar)` for EVERY `(p', r') ∈ fltCone`:
  have hprimal_vi : ∀ (p' : EuclideanSpace ℝ (Fin d)) (r' : ℝ), (p', r') ∈ fltCone P m A →
      inner ℝ (fltTrueOp P f m A f_r u a (pStar, rStar, qStar)).1 (p' - pStar) +
      (fltTrueOp P f m A f_r u a (pStar, rStar, qStar)).2.1 * (r' - rStar) ≥ 0 := fun p' r' hpr' => by
    have hd := hasDerivAt_fltObj_seg P hf m A f_r hu a (p := pStar) (Δp := p' - pStar) (r := rStar) (Δr := r' - rStar) hrStar_pos
    by_contra hneg; push Not at hneg
    have hslope := hd.tendsto_slope_zero_right
    have hev := (tendsto_order.mp hslope).2 0 hneg
    rw [Filter.Eventually, Metric.mem_nhdsWithin_iff] at hev
    obtain ⟨δ, hδ0, hδ⟩ := hev
    let t : ℝ := min 1 (δ / 2)
    have ht0 : 0 < t := lt_min zero_lt_one (half_pos hδ0)
    have ht1 : t ≤ 1 := min_le_left _ _
    have ht_mem : t ∈ Metric.ball (0 : ℝ) δ ∩ Set.Ioi 0 := by
      refine ⟨?_, ht0⟩
      rw [Metric.mem_ball, Real.dist_eq, sub_zero, abs_of_pos ht0]
      exact lt_of_le_of_lt (min_le_right (1 : ℝ) (δ / 2)) (half_lt_self hδ0)
    have hlt0 : t⁻¹ • (fltObj P f m A f_r u a (pStar + ((0 : ℝ) + t) • (p' - pStar), rStar + ((0 : ℝ) + t) * (r' - rStar)) -
        fltObj P f m A f_r u a (pStar + (0 : ℝ) • (p' - pStar), rStar + (0 : ℝ) * (r' - rStar))) < 0 := hδ ht_mem
    simp only [zero_add, zero_smul, add_zero, zero_mul, smul_eq_mul] at hlt0
    have hobj_lt : fltObj P f m A f_r u a (pStar + t • (p' - pStar), rStar + t * (r' - rStar)) <
        fltObj P f m A f_r u a prStar := by
      have hneg' := (mul_neg_iff.mp hlt0).resolve_right (by intro h; linarith [inv_pos.mpr ht0])
      linarith [hneg'.2]
    have hseg_c : (pStar + t • (p' - pStar), rStar + t * (r' - rStar)) ∈ fltCone P m A := by
      have hcomb := hcone_conv hspec.1 hpr' (show (0 : ℝ) ≤ 1 - t by linarith) ht0.le (by ring)
      have heq : ((1 - t) • prStar.1 + t • p', (1 - t) * prStar.2 + t * r') =
          (pStar + t • (p' - pStar), rStar + t * (r' - rStar)) :=
        Prod.ext (by dsimp [pStar]; module) (by dsimp [rStar]; ring)
      rwa [← heq]
    linarith [hspec.2 _ hseg_c]
  -- (C) `eq:lead`: for `w ∈ filterDom` with `ψ(w) ≤ 2`, `⟨a - v, w⟩ ≤ 2 * 10⁻⁶`:
  have hlead : ∀ w ∈ filterDom P m A, filterPsi P f m A f_r w ≤ 2 →
      inner ℝ (a - v) w ≤ 2 * (10 : ℝ) ^ (-6 : ℤ) := fun w hw hψw => by
    have hcomp_conv : ConvexOn ℝ Set.univ (fun z => fltChi (fltMp P) (filterPsi P f m A f_r z)) := by
      refine ⟨convex_univ, fun x _ y _ α β hα hβ hαβ => ?_⟩
      exact le_trans (hχ_mono (hψ_conv.2 (Set.mem_univ x) (Set.mem_univ y) hα hβ hαβ))
        (hχ_conv.2 (Set.mem_univ _) (Set.mem_univ _) hα hβ hαβ)
    have hstep_t : ∀ t : ℝ, 0 < t →
        0 ≤ t * (inner ℝ (projPerp u (pStar - a)) w + fltRhoU P * inner ℝ (projU u pStar) w + fltOmega * rStar + fltB) +
          t ^ 2 * ((1 / 2 : ℝ) * ‖projPerp u w‖ ^ 2 + (fltRhoU P / 2) * ‖projU u w‖ ^ 2 + fltOmega / 2) := fun t ht => by
      have hrt_pos : 0 < rStar + t := by linarith
      have hw_c : (rStar + t)⁻¹ • (pStar + t • w) =
          (rStar / (rStar + t)) • wStar + (t / (rStar + t)) • w := by
        dsimp [wStar]; rw [smul_add, smul_smul, smul_smul]
        congr 1
        · congr 1; field_simp [hrStar_pos.ne', hrt_pos.ne']
        · congr 1; ring
      have hmem : (pStar + t • w, rStar + t) ∈ fltCone P m A := by
        refine ⟨by linarith, ?_⟩
        change (rStar + t)⁻¹ • (pStar + t • w) ∈ filterDom P m A
        rw [hw_c]
        exact (filterDom_convex_compact P m A).1 hwStar_dom hw
          (show (0 : ℝ) ≤ rStar / (rStar + t) by positivity)
          (show (0 : ℝ) ≤ t / (rStar + t) by positivity) (by field_simp [hrt_pos.ne'])
      have hpersp_le : (rStar + t) * fltChi (fltMp P) (filterPsi P f m A f_r ((rStar + t)⁻¹ • (pStar + t • w))) ≤
          rStar * fltChi (fltMp P) (filterPsi P f m A f_r wStar) := by
        rw [hw_c]
        have h1 := hcomp_conv.2 (Set.mem_univ wStar) (Set.mem_univ w)
          (show (0 : ℝ) ≤ rStar / (rStar + t) by positivity)
          (show (0 : ℝ) ≤ t / (rStar + t) by positivity) (by field_simp [hrt_pos.ne'])
        simp only [smul_eq_mul] at h1
        rw [hχ_zero _ hψw, mul_zero, add_zero] at h1
        have hmul := mul_le_mul_of_nonneg_left h1 hrt_pos.le
        have hc : (rStar + t) * (rStar / (rStar + t) * fltChi (fltMp P) (filterPsi P f m A f_r wStar)) =
            rStar * fltChi (fltMp P) (filterPsi P f m A f_r wStar) := by
          field_simp [hrt_pos.ne']
        linarith
      have hge := hspec.2 (pStar + t • w, rStar + t) hmem
      unfold fltObj at hge
      have hpp : ‖projPerp u (pStar + t • w - a)‖ ^ 2 =
          ‖projPerp u (pStar - a)‖ ^ 2 + 2 * t * inner ℝ (projPerp u (pStar - a)) w + t ^ 2 * ‖projPerp u w‖ ^ 2 := by
        rw [show pStar + t • w - a = (pStar - a) + t • w by abel, projPerp_add, projPerp_smul,
          norm_add_sq_real, norm_smul, Real.norm_eq_abs, abs_of_pos ht, mul_pow, real_inner_smul_right]
        have hin : inner ℝ (projPerp u (pStar - a)) (projPerp u w) = inner ℝ (projPerp u (pStar - a)) w := by
          rw [inner_eq_projPerp_add_projU hu _ w, projPerp_projPerp hu]
          have : projU u (projPerp u (pStar - a)) = 0 := by unfold projPerp; rw [projU_sub, projU_projU hu, sub_self]
          rw [this, inner_zero_left, add_zero]
        rw [hin]; ring
      have hpu : ‖projU u (pStar + t • w)‖ ^ 2 =
          ‖projU u pStar‖ ^ 2 + 2 * t * inner ℝ (projU u pStar) w + t ^ 2 * ‖projU u w‖ ^ 2 := by
        rw [projU_add, projU_smul, norm_add_sq_real, norm_smul, Real.norm_eq_abs, abs_of_pos ht, mul_pow, real_inner_smul_right]
        have hin : inner ℝ (projU u pStar) (projU u w) = inner ℝ (projU u pStar) w := by
          rw [inner_eq_projPerp_add_projU hu _ w, projU_projU hu]
          have : projPerp u (projU u pStar) = 0 := by unfold projPerp; rw [projU_projU hu, sub_self]
          rw [this, inner_zero_left, zero_add]
        rw [hin]; ring
      rw [hpp, hpu] at hge
      linarith
    -- Divide by `t > 0` and let `t ↓ 0`:
    have hlin_nn : 0 ≤ inner ℝ (projPerp u (pStar - a)) w + fltRhoU P * inner ℝ (projU u pStar) w + fltOmega * rStar + fltB := by
      by_contra hneg; push Not at hneg
      set c₁ := -(inner ℝ (projPerp u (pStar - a)) w + fltRhoU P * inner ℝ (projU u pStar) w + fltOmega * rStar + fltB)
      set c₂ := (1 / 2 : ℝ) * ‖projPerp u w‖ ^ 2 + (fltRhoU P / 2) * ‖projU u w‖ ^ 2 + fltOmega / 2
      have hc₁ : 0 < c₁ := by dsimp [c₁]; linarith
      have hc₂ : 0 < c₂ := by dsimp [c₂]; have := fltOmega_pos; have := fltRhoU_pos P; positivity
      have hbad := hstep_t (c₁ / (2 * c₂)) (by positivity)
      have halg : (c₁ / (2 * c₂)) * (-c₁) + (c₁ / (2 * c₂)) ^ 2 * c₂ = -c₁ ^ 2 / (4 * c₂) := by field_simp [hc₂.ne']; ring
      have hneg' : -c₁ ^ 2 / (4 * c₂) < 0 := by rw [neg_div]; exact neg_lt_zero.mpr (by positivity)
      dsimp only [c₁, c₂] at halg hbad hneg'; linarith
    have hav_eq : a - v = -projPerp u (pStar - a) := by
      rw [hv_eq]; unfold projPerp; rw [projU_sub]; abel
    have h1 : inner ℝ (a - v) w ≤ fltB + fltOmega * rStar + fltRhoU P * ‖projU u pStar‖ * (P.K : ℝ) := by
      rw [hav_eq, inner_neg_left]
      have hcs : inner ℝ (projU u pStar) w ≤ ‖projU u pStar‖ * (P.K : ℝ) :=
        le_trans (real_inner_le_norm _ _) (mul_le_mul_of_nonneg_left hw.1 (norm_nonneg _))
      have hmul := mul_le_mul_of_nonneg_left hcs (fltRhoU_pos P).le
      linarith
    have hωr : fltOmega * rStar ≤ 2 * (10 : ℝ) ^ (-8 : ℤ) := by
      have := mul_le_mul_of_nonneg_left hrStar_le fltOmega_pos.le
      unfold fltOmega at this ⊢; norm_num at *; linarith
    have hρpK : fltRhoU P * ‖projU u pStar‖ * (P.K : ℝ) ≤ 2 * (10 : ℝ) ^ (-8 : ℤ) := by
      have hpu_sq : fltRhoU P * ‖projU u pStar‖ ^ 2 ≤ 1002 ^ 2 := by
        unfold fltMa at hquad_bd; linarith [sq_nonneg ‖projPerp u (pStar - a)‖, mul_nonneg fltOmega_pos.le (sq_nonneg rStar)]
      have hsq : (fltRhoU P * ‖projU u pStar‖ * (P.K : ℝ)) ^ 2 ≤ (1002 * (10 : ℝ) ^ (-11 : ℤ)) ^ 2 := by
        have heq : (fltRhoU P * ‖projU u pStar‖ * (P.K : ℝ)) ^ 2 = fltOmega * (fltRhoU P * ‖projU u pStar‖ ^ 2) := by
          unfold fltRhoU; field_simp [(stageK_pos P).ne']
        rw [heq]; unfold fltOmega; norm_num at hpu_sq ⊢; linarith
      have := Real.sqrt_le_sqrt hsq
      rw [Real.sqrt_sq (by positivity [fltRhoU_pos P, stageK_pos P]), Real.sqrt_sq (by norm_num)] at this
      norm_num at *; linarith
    unfold fltB at h1; norm_num at *; linarith
  -- (D) `eq:alignment` (`main.tex` lines 1760–1779):
  have halign : ∀ (g : EuclideanSpace ℝ (Fin d)),
      let eps := a - g
      (P.K : ℝ) * |inner ℝ u eps| ≤ (10 : ℝ) ^ (-13 : ℤ) →
      symmSuppFunc (filterS0 P f m A f_r) eps ≤ (10 : ℝ) ^ (-13 : ℤ) →
      inner ℝ g v ≥ ‖v‖ ^ 2 - (5 + fltMa) * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) := fun g => by
    intro eps hK_u hsupp_e
    -- Lower bound `⟨a - v, v⟩`:
    have hav_v : inner ℝ (a - v) v ≥
        (if fltR0 P < rStar then rStar * fltB else 0) + rStar * fltChi (fltMp P) (filterPsi P f m A f_r wStar) := by
      have hav_eq : inner ℝ (a - v) v = -inner ℝ (projPerp u (pStar - a)) pStar := by
        have h1 : a - v = -projPerp u (pStar - a) := by rw [hv_eq]; unfold projPerp; rw [projU_sub]; abel
        rw [h1, hv_eq, inner_neg_left, inner_add_right, inner_projPerp_projU hu, add_zero]
        congr 1
        rw [inner_eq_projPerp_add_projU hu _ pStar, projPerp_projPerp hu]
        have : projU u (projPerp u (pStar - a)) = 0 := by unfold projPerp; rw [projU_sub, projU_projU hu, sub_self]
        rw [this, inner_zero_left, add_zero]
      rw [hav_eq]
      split_ifs with hgt
      · -- `rStar > r₀`: scale `(pStar, rStar)` by `1 - t` (`t > 0` small) -> derivative at `t = 0` is `≥ 0`!
        let t0 : ℝ := (rStar - fltR0 P) / rStar
        have ht0_pos : 0 < t0 := div_pos (sub_pos.mpr hgt) hrStar_pos
        have ht0_le1 : t0 ≤ 1 := by dsimp [t0]; rw [div_le_one hrStar_pos]; linarith [fltR0_pos P]
        have hmem_t : ((1 - t0) • pStar, (1 - t0) * rStar) ∈ fltCone P m A := by
          have hr_eq : (1 - t0) * rStar = fltR0 P := by dsimp [t0]; field_simp [hrStar_pos.ne']; ring
          refine ⟨by linarith, ?_⟩
          have hw_eq : ((1 - t0) * rStar)⁻¹ • ((1 - t0) • pStar) = wStar := by
            rw [hr_eq, smul_smul]; dsimp [wStar]; congr 1
            have : 1 - t0 = fltR0 P / rStar := by dsimp [t0]; field_simp [hrStar_pos.ne']; ring
            rw [this]; field_simp [(fltR0_pos P).ne', hrStar_pos.ne']
          rwa [hw_eq]
        have hvi := hprimal_vi ((1 - t0) • pStar) ((1 - t0) * rStar) hmem_t
        have hp_diff : (1 - t0) • pStar - pStar = (-t0) • pStar := by module
        have hr_diff : (1 - t0) * rStar - rStar = (-t0) * rStar := by ring
        rw [hp_diff, hr_diff, real_inner_smul_right] at hvi
        dsimp only [fltTrueOp] at hvi
        have hcancel : inner ℝ (projPerp u (pStar - a) + fltRhoU P • projU u pStar + qStar • filterPsiGrad P f m A wStar) pStar +
            (fltOmega * rStar + fltB + qStar * (filterPsi P f m A f_r wStar - 2 - inner ℝ (filterPsiGrad P f m A wStar) wStar) -
              fltPen (fltMp P) qStar) * rStar =
            inner ℝ (projPerp u (pStar - a)) pStar + fltRhoU P * ‖projU u pStar‖ ^ 2 + fltOmega * rStar ^ 2 +
              rStar * (fltB + fltChi (fltMp P) (filterPsi P f m A f_r wStar)) := by
          rw [inner_add_left, inner_add_left, real_inner_smul_left, real_inner_smul_left]
          have hpu : inner ℝ (projU u pStar) pStar = ‖projU u pStar‖ ^ 2 := by
            rw [inner_eq_projPerp_add_projU hu, projU_projU hu, real_inner_self_eq_norm_sq]
            have : projPerp u (projU u pStar) = 0 := by unfold projPerp; rw [projU_projU hu, sub_self]
            rw [this, inner_zero_left, zero_add]
          have hgw : inner ℝ (filterPsiGrad P f m A wStar) pStar = rStar * inner ℝ (filterPsiGrad P f m A wStar) wStar := by
            dsimp [wStar]; rw [real_inner_smul_right]; field_simp [hrStar_pos.ne']
          have hq_eq' : qStar * (filterPsi P f m A f_r wStar - 2) - fltPen (fltMp P) qStar =
              fltChi (fltMp P) (filterPsi P f m A f_r wStar) := hq_eq
          rw [hpu, hgw, ← hq_eq']; ring
        have hle0 : inner ℝ (projPerp u (pStar - a)) pStar + fltRhoU P * ‖projU u pStar‖ ^ 2 + fltOmega * rStar ^ 2 +
            rStar * (fltB + fltChi (fltMp P) (filterPsi P f m A f_r wStar)) ≤ 0 := by
          have hmul : -t0 * (inner ℝ (projPerp u (pStar - a)) pStar + fltRhoU P * ‖projU u pStar‖ ^ 2 + fltOmega * rStar ^ 2 +
              rStar * (fltB + fltChi (fltMp P) (filterPsi P f m A f_r wStar))) ≥ 0 := by
            rw [← hcancel]; linarith only [hvi]
          nlinarith only [hmul, ht0_pos]
        have hnn1 : 0 ≤ fltRhoU P * ‖projU u pStar‖ ^ 2 := mul_nonneg (fltRhoU_pos P).le (sq_nonneg _)
        have hnn2 : 0 ≤ fltOmega * rStar ^ 2 := mul_nonneg fltOmega_pos.le (sq_nonneg _)
        linarith only [hle0, hnn1, hnn2]
      · -- `rStar = r₀`: compare with `(0, rStar) ∈ fltCone` (convexity of `fltObj` at fixed `rStar`)!
        have h0r_c : ((0 : EuclideanSpace ℝ (Fin d)), rStar) ∈ fltCone P m A := ⟨hrStar_ge, by simpa using h0_dom⟩
        have hvi := hprimal_vi 0 rStar h0r_c
        rw [zero_sub, sub_self, mul_zero, add_zero, inner_neg_right] at hvi
        dsimp only [fltTrueOp] at hvi
        rw [inner_add_left, inner_add_left, real_inner_smul_left, real_inner_smul_left] at hvi
        have hpu : inner ℝ (projU u pStar) pStar = ‖projU u pStar‖ ^ 2 := by
          rw [inner_eq_projPerp_add_projU hu, projU_projU hu, real_inner_self_eq_norm_sq]
          have : projPerp u (projU u pStar) = 0 := by unfold projPerp; rw [projU_projU hu, sub_self]
          rw [this, inner_zero_left, zero_add]
        -- Convexity of `ψ` at `wStar` toward `0`: `ψ(wStar) - ψ(0) ≤ ⟨∇ψ(wStar), wStar⟩`!
        have hψ_sub : filterPsi P f m A f_r wStar - filterPsi P f m A f_r 0 ≤ inner ℝ (filterPsiGrad P f m A wStar) wStar := by
          have h1 := convex_hasFDerivAt_subgrad hψ_conv (fun z => hψ_fd z) wStar 0
          rw [zero_sub, inner_neg_right] at h1; linarith
        have hχ_le : rStar * fltChi (fltMp P) (filterPsi P f m A f_r wStar) ≤
            qStar * inner ℝ (filterPsiGrad P f m A wStar) pStar := by
          have hgw : inner ℝ (filterPsiGrad P f m A wStar) pStar = rStar * inner ℝ (filterPsiGrad P f m A wStar) wStar := by
            dsimp [wStar]; rw [real_inner_smul_right]; field_simp [hrStar_pos.ne']
          have hq_eq' : qStar * (filterPsi P f m A f_r wStar - 2) - fltPen (fltMp P) qStar =
              fltChi (fltMp P) (filterPsi P f m A f_r wStar) := hq_eq
          rw [hgw, ← hq_eq']
          have hP_nn : 0 ≤ fltPen (fltMp P) qStar := by unfold fltPen; have := hq_mem.1; positivity
          have hψ0_le2 : filterPsi P f m A f_r 0 ≤ 2 := by linarith [(abs_le.mp hpsi0).2]
          have h1 : qStar * (filterPsi P f m A f_r wStar - 2) - fltPen (fltMp P) qStar ≤
              qStar * inner ℝ (filterPsiGrad P f m A wStar) wStar := by
            have hq_mul : qStar * (filterPsi P f m A f_r wStar - 2) ≤
                qStar * inner ℝ (filterPsiGrad P f m A wStar) wStar :=
              mul_le_mul_of_nonneg_left (by linarith only [hψ_sub, hψ0_le2]) hq_mem.1
            linarith only [hq_mul, hP_nn]
          have h2 := mul_le_mul_of_nonneg_left h1 hrStar_pos.le
          have h3 : rStar * (qStar * inner ℝ (filterPsiGrad P f m A wStar) wStar) =
              qStar * (rStar * inner ℝ (filterPsiGrad P f m A wStar) wStar) := by ring
          linarith only [h2, h3]
        rw [hpu] at hvi
        have hnn_u : 0 ≤ fltRhoU P * ‖projU u pStar‖ ^ 2 := mul_nonneg (fltRhoU_pos P).le (sq_nonneg _)
        linarith only [hvi, hχ_le, hnn_u]
    -- Upper bound `|⟨eps, v⟩|` using `wStar / s ∈ S₀` (`s = max 1 (ψ(wStar) - 2)`):
    let s : ℝ := max 1 (filterPsi P f m A f_r wStar - 2)
    have hs1 : 1 ≤ s := le_max_left _ _
    have hs_pos : 0 < s := lt_of_lt_of_le zero_lt_one hs1
    have hws_S0 : s⁻¹ • wStar ∈ filterS0 P f m A f_r := by
      have hcomb_w : s⁻¹ • wStar = s⁻¹ • wStar + (1 - s⁻¹) • (0 : EuclideanSpace ℝ (Fin d)) := by simp
      have h1s_nn : 0 ≤ 1 - s⁻¹ := by rw [sub_nonneg]; exact inv_le_one_of_one_le₀ hs1
      have hdom_ws : s⁻¹ • wStar ∈ filterDom P m A := by
        rw [hcomb_w]; exact (filterDom_convex_compact P m A).1 hwStar_dom h0_dom (inv_nonneg.mpr hs_pos.le) h1s_nn (by ring)
      refine ⟨hdom_ws, ?_⟩
      have hψ_c := hψ_conv.2 (Set.mem_univ wStar) (Set.mem_univ 0) (inv_nonneg.mpr hs_pos.le) h1s_nn (by ring)
      simp only [smul_zero, add_zero, smul_eq_mul] at hψ_c
      have hψ0_le : filterPsi P f m A f_r 0 ≤ 1 / 4 := (abs_le.mp hpsi0).2
      have hψ_w : filterPsi P f m A f_r wStar ≤ s + 2 := by dsimp [s]; linarith [le_max_right 1 (filterPsi P f m A f_r wStar - 2)]
      have hterm1 : s⁻¹ * filterPsi P f m A f_r wStar ≤ 1 + 2 * s⁻¹ := by
        calc s⁻¹ * filterPsi P f m A f_r wStar ≤ s⁻¹ * (s + 2) := mul_le_mul_of_nonneg_left hψ_w (inv_nonneg.mpr hs_pos.le)
          _ = 1 + 2 * s⁻¹ := by field_simp [hs_pos.ne']
      have hsinv : s⁻¹ ≤ 1 := inv_le_one_of_one_le₀ hs1
      have hterm2 : (1 - s⁻¹) * filterPsi P f m A f_r 0 ≤ (1 - s⁻¹) * (1 / 4) :=
        mul_le_mul_of_nonneg_left hψ0_le h1s_nn
      linarith only [hψ_c, hterm1, hterm2, hsinv]
    have hs_le_χ : s ≤ 5 / 2 + fltChi (fltMp P) (filterPsi P f m A f_r wStar) := by
      dsimp [s]; exact max_le (by linarith [hχ_nn (filterPsi P f m A f_r wStar)]) (by linarith [hχ_lb (filterPsi P f m A f_r wStar)])
    have hS0_bd : ∀ z ∈ filterS0 P f m A f_r, ‖z‖ ≤ (P.K : ℝ) := fun z hz => hz.1.1
    have he_ws : |inner ℝ (projPerp u eps) (s⁻¹ • wStar)| ≤ 2 * (10 : ℝ) ^ (-13 : ℤ) := by
      have h1 : inner ℝ (projPerp u eps) (s⁻¹ • wStar) = inner ℝ eps (s⁻¹ • wStar) - inner ℝ (projU u eps) (s⁻¹ • wStar) := by
        unfold projPerp; rw [inner_sub_left]
      have h2 : |inner ℝ eps (s⁻¹ • wStar)| ≤ (10 : ℝ) ^ (-13 : ℤ) := by
        rw [real_inner_comm]; exact le_trans (abs_inner_le_symmSuppFunc hS0_bd hws_S0 eps) hsupp_e
      have h3 : |inner ℝ (projU u eps) (s⁻¹ • wStar)| ≤ (10 : ℝ) ^ (-13 : ℤ) := by
        calc |inner ℝ (projU u eps) (s⁻¹ • wStar)| ≤ ‖projU u eps‖ * ‖s⁻¹ • wStar‖ := abs_real_inner_le_norm _ _
          _ ≤ |inner ℝ u eps| * (P.K : ℝ) := by rw [norm_projU_eq_abs_inner hu]; exact mul_le_mul_of_nonneg_left hws_S0.1.1 (abs_nonneg _)
          _ = (P.K : ℝ) * |inner ℝ u eps| := by ring
          _ ≤ (10 : ℝ) ^ (-13 : ℤ) := hK_u
      rw [h1]; exact le_trans (abs_sub _ _) (by linarith)
    have he_v : |inner ℝ eps v| ≤ (5 + 2 * fltChi (fltMp P) (filterPsi P f m A f_r wStar)) * rStar * (10 : ℝ) ^ (-13 : ℤ) +
        fltMa * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) := by
      rw [hv_eq, inner_add_right]
      have hp_eq : inner ℝ eps (projPerp u pStar) = (rStar * s) * inner ℝ (projPerp u eps) (s⁻¹ • wStar) := by
        have hpp : inner ℝ eps (projPerp u pStar) = inner ℝ (projPerp u eps) pStar := by
          rw [inner_eq_projPerp_add_projU hu eps, inner_eq_projPerp_add_projU hu _ pStar, projPerp_projPerp hu]
          have h1 : projU u (projPerp u pStar) = 0 := by unfold projPerp; rw [projU_sub, projU_projU hu, sub_self]
          have h2 : projU u (projPerp u eps) = 0 := by unfold projPerp; rw [projU_sub, projU_projU hu, sub_self]
          rw [h1, h2, inner_zero_right, inner_zero_left, add_zero, add_zero, projPerp_projPerp hu]
        rw [hpp, real_inner_smul_right]; dsimp [wStar]; rw [real_inner_smul_right]
        field_simp [hrStar_pos.ne', hs_pos.ne']
      have hterm1 : |inner ℝ eps (projPerp u pStar)| ≤ (5 + 2 * fltChi (fltMp P) (filterPsi P f m A f_r wStar)) * rStar * (10 : ℝ) ^ (-13 : ℤ) := by
        rw [hp_eq, abs_mul, abs_of_pos (mul_pos hrStar_pos hs_pos)]
        calc rStar * s * |inner ℝ (projPerp u eps) (s⁻¹ • wStar)|
            ≤ rStar * (5 / 2 + fltChi (fltMp P) (filterPsi P f m A f_r wStar)) * (2 * (10 : ℝ) ^ (-13 : ℤ)) :=
              mul_le_mul (mul_le_mul_of_nonneg_left hs_le_χ hrStar_pos.le) he_ws (abs_nonneg _)
                (mul_nonneg hrStar_pos.le (by linarith [hχ_nn (filterPsi P f m A f_r wStar)]))
          _ = (5 + 2 * fltChi (fltMp P) (filterPsi P f m A f_r wStar)) * rStar * (10 : ℝ) ^ (-13 : ℤ) := by ring
      have hterm2 : |inner ℝ eps (projU u a)| ≤ fltMa * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) := by
        have h1 : inner ℝ eps (projU u a) = inner ℝ (projU u eps) (projU u a) := by
          rw [inner_eq_projPerp_add_projU hu eps, projU_projU hu]
          have : projPerp u (projU u a) = 0 := by unfold projPerp; rw [projU_projU hu, sub_self]
          rw [this, inner_zero_right, zero_add]
        rw [h1]
        have hu_le : |inner ℝ u eps| ≤ (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) := (le_div_iff₀' (stageK_pos P)).mpr hK_u
        calc |inner ℝ (projU u eps) (projU u a)| ≤ ‖projU u eps‖ * ‖projU u a‖ := abs_real_inner_le_norm _ _
          _ ≤ ((10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) * fltMa := by
              rw [norm_projU_eq_abs_inner hu]; exact mul_le_mul hu_le (le_trans (norm_projU_le hu a) ha) (norm_nonneg _) (by positivity [stageK_pos P])
          _ = fltMa * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) := by ring
      exact le_trans (abs_add_le _ _) (add_le_add hterm1 hterm2)
    -- Combine `⟨g, v⟩ = ‖v‖² + ⟨a - v, v⟩ - ⟨eps, v⟩`:
    have hg_id : inner ℝ g v = ‖v‖ ^ 2 + inner ℝ (a - v) v - inner ℝ eps v := by
      dsimp [eps]; rw [← real_inner_self_eq_norm_sq, inner_sub_left, inner_sub_left]; ring
    rw [hg_id]
    have hχ_abs : 2 * fltChi (fltMp P) (filterPsi P f m A f_r wStar) * rStar * (10 : ℝ) ^ (-13 : ℤ) ≤
        rStar * fltChi (fltMp P) (filterPsi P f m A f_r wStar) := by
      have hnn := mul_nonneg hrStar_pos.le (hχ_nn (filterPsi P f m A f_r wStar))
      have h13 : (2 : ℝ) * (10 : ℝ) ^ (-13 : ℤ) ≤ 1 := by norm_num
      have hre : 2 * fltChi (fltMp P) (filterPsi P f m A f_r wStar) * rStar * (10 : ℝ) ^ (-13 : ℤ) =
          (2 * (10 : ℝ) ^ (-13 : ℤ)) * (rStar * fltChi (fltMp P) (filterPsi P f m A f_r wStar)) := by ring
      rw [hre]; exact mul_le_of_le_one_left hnn h13
    have he_le : inner ℝ eps v ≤ |inner ℝ eps v| := le_abs_self _
    have hsplit5 : (5 + fltMa) * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) =
        5 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) + fltMa * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) := by ring
    have hprod : (5 + 2 * fltChi (fltMp P) (filterPsi P f m A f_r wStar)) * rStar * (10 : ℝ) ^ (-13 : ℤ) =
        5 * rStar * (10 : ℝ) ^ (-13 : ℤ) + 2 * fltChi (fltMp P) (filterPsi P f m A f_r wStar) * rStar * (10 : ℝ) ^ (-13 : ℤ) := by ring
    rw [hprod] at he_v
    rw [hsplit5]
    by_cases hgt : fltR0 P < rStar
    · simp only [hgt, ↓reduceIte] at hav_v
      have hb_abs : 5 * rStar * (10 : ℝ) ^ (-13 : ℤ) ≤ rStar * fltB := by
        unfold fltB
        have h13 : (5 : ℝ) * (10 : ℝ) ^ (-13 : ℤ) ≤ (10 : ℝ) ^ (-6 : ℤ) := by norm_num
        have hre : 5 * rStar * (10 : ℝ) ^ (-13 : ℤ) = rStar * (5 * (10 : ℝ) ^ (-13 : ℤ)) := by ring
        rw [hre]; exact mul_le_mul_of_nonneg_left h13 hrStar_pos.le
      have h5nn : 0 ≤ 5 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) := by positivity [stageK_pos P]
      have hdiff : inner ℝ eps v ≤ inner ℝ (a - v) v + (5 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) + fltMa * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) :=
        calc inner ℝ eps v ≤ |inner ℝ eps v| := he_le
          _ ≤ 5 * rStar * (10 : ℝ) ^ (-13 : ℤ) + 2 * fltChi (fltMp P) (filterPsi P f m A f_r wStar) * rStar * (10 : ℝ) ^ (-13 : ℤ) +
              fltMa * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) := he_v
          _ ≤ rStar * fltB + rStar * fltChi (fltMp P) (filterPsi P f m A f_r wStar) +
              (5 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) + fltMa * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) :=
              add_le_add (add_le_add hb_abs hχ_abs) (le_add_of_nonneg_left h5nn)
          _ ≤ inner ℝ (a - v) v + (5 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) + fltMa * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) :=
              add_le_add hav_v le_rfl
      exact le_sub_iff_add_le.mpr (by linarith only [hdiff])
    · have hr_eq : rStar = fltR0 P := le_antisymm (not_lt.mp hgt) hrStar_ge
      simp only [hgt, ↓reduceIte, zero_add] at hav_v
      have h5eq : 5 * rStar * (10 : ℝ) ^ (-13 : ℤ) = 5 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) := by
        rw [hr_eq]; unfold fltR0; ring
      rw [h5eq] at he_v
      have hdiff : inner ℝ eps v ≤ inner ℝ (a - v) v + (5 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) + fltMa * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) :=
        calc inner ℝ eps v ≤ |inner ℝ eps v| := he_le
          _ ≤ 5 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) + 2 * fltChi (fltMp P) (filterPsi P f m A f_r wStar) * rStar * (10 : ℝ) ^ (-13 : ℤ) +
              fltMa * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) := he_v
          _ = 2 * fltChi (fltMp P) (filterPsi P f m A f_r wStar) * rStar * (10 : ℝ) ^ (-13 : ℤ) +
              (5 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) + fltMa * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) := by ring
          _ ≤ rStar * fltChi (fltMp P) (filterPsi P f m A f_r wStar) +
              (5 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) + fltMa * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) :=
              add_le_add hχ_abs le_rfl
          _ ≤ inner ℝ (a - v) v + (5 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) + fltMa * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) :=
              add_le_add hav_v le_rfl
      exact le_sub_iff_add_le.mpr (by linarith only [hdiff])
  -- (E) `eq:strong` (`main.tex` line 1828): factored out to `fltExact_strong_aux`!
  have hstrong : ∀ x ∈ fltFeas P m A,
      fltInner (fltTrueOp P f m A f_r u a x) (x - xStar) ≥ fltOmega * fltNormSq P u (x - xStar) := by
    rw [hxStar_eq]
    exact fltExact_strong_aux P hf m A f_r hu a hrStar_ge hq_mem hprimal_vi hq_vi
  exact ⟨hxStar_feas, by rw [hxStar_eq]; exact hquad_bd, hv_norm, hxStar_dist, hlead, halign, hstrong⟩

end DeterministicFilter

/-! ### Part 3: Jointly Measurable Metric Projection onto `fltCone × [0, 2]` (`main.tex` lines 1850–1864 & 1978–1984) -/

section MeasurableConeProj

variable {d : ℕ}

/-- Primal weighted squared distance on `ℝ^d × ℝ`. -/
noncomputable def fltConeDistSq (P : StageParams d) (u : EuclideanSpace ℝ (Fin d))
    (y x : EuclideanSpace ℝ (Fin d) × ℝ) : ℝ :=
  ‖projPerp u (x.1 - y.1)‖ ^ 2 + fltRhoU P * ‖projU u (x.1 - y.1)‖ ^ 2 + (x.2 - y.2) ^ 2

/-- Primal weighted inner product on `ℝ^d × ℝ`. -/
noncomputable def fltConeInner (P : StageParams d) (u : EuclideanSpace ℝ (Fin d))
    (x y : EuclideanSpace ℝ (Fin d) × ℝ) : ℝ :=
  inner ℝ (projPerp u x.1) (projPerp u y.1) + fltRhoU P * inner ℝ (projU u x.1) (projU u y.1) + x.2 * y.2

lemma fltConeDistSq_nonneg (P : StageParams d) (u : EuclideanSpace ℝ (Fin d))
    (y x : EuclideanSpace ℝ (Fin d) × ℝ) : 0 ≤ fltConeDistSq P u y x := by
  unfold fltConeDistSq; have := (fltRhoU_pos P).le; positivity

lemma fltConeDistSq_expand (P : StageParams d) (u : EuclideanSpace ℝ (Fin d))
    (z y x : EuclideanSpace ℝ (Fin d) × ℝ) :
    fltConeDistSq P u z y =
      fltConeDistSq P u x y + fltConeDistSq P u z x + 2 * fltConeInner P u (y - x) (x - z) := by
  unfold fltConeDistSq fltConeInner
  have hpp : projPerp u (y.1 - z.1) = projPerp u (y.1 - x.1) + projPerp u (x.1 - z.1) := by
    rw [← projPerp_add]; congr 1; abel
  have hpu : projU u (y.1 - z.1) = projU u (y.1 - x.1) + projU u (x.1 - z.1) := by
    rw [← projU_add]; congr 1; abel
  change ‖projPerp u (y.1 - z.1)‖ ^ 2 + fltRhoU P * ‖projU u (y.1 - z.1)‖ ^ 2 + (y.2 - z.2) ^ 2 =
    (‖projPerp u (y.1 - x.1)‖ ^ 2 + fltRhoU P * ‖projU u (y.1 - x.1)‖ ^ 2 + (y.2 - x.2) ^ 2) +
    (‖projPerp u (x.1 - z.1)‖ ^ 2 + fltRhoU P * ‖projU u (x.1 - z.1)‖ ^ 2 + (x.2 - z.2) ^ 2) +
    2 * (inner ℝ (projPerp u (y.1 - x.1)) (projPerp u (x.1 - z.1)) +
      fltRhoU P * inner ℝ (projU u (y.1 - x.1)) (projU u (x.1 - z.1)) + (y.2 - x.2) * (x.2 - z.2))
  rw [hpp, hpu, norm_add_sq_real, norm_add_sq_real]; ring

lemma fltConeDistSq_ge_euclid (P : StageParams d) {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u)
    (y x : EuclideanSpace ℝ (Fin d) × ℝ) :
    fltRhoU P * (‖x.1 - y.1‖ ^ 2 + (x.2 - y.2) ^ 2) ≤ fltConeDistSq P u y x := by
  unfold fltConeDistSq
  rw [norm_sq_eq_projPerp_add_projU hu (x.1 - y.1)]
  have hρ1 : fltRhoU P ≤ 1 := by
    unfold fltRhoU fltOmega
    have hK2 : (1 : ℝ) ≤ (P.K : ℝ) ^ 2 := one_le_pow₀ (stageK_ge_one P)
    rw [div_le_one (sq_pos_of_pos (stageK_pos P))]; norm_num; linarith
  have h1 : fltRhoU P * ‖projPerp u (x.1 - y.1)‖ ^ 2 ≤ ‖projPerp u (x.1 - y.1)‖ ^ 2 :=
    mul_le_of_le_one_left (sq_nonneg _) hρ1
  have h2 : fltRhoU P * (x.2 - y.2) ^ 2 ≤ (x.2 - y.2) ^ 2 :=
    mul_le_of_le_one_left (sq_nonneg _) hρ1
  linarith

lemma fltConeDistSq_le_euclid (P : StageParams d) {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u)
    (y x : EuclideanSpace ℝ (Fin d) × ℝ) :
    fltConeDistSq P u y x ≤ ‖x.1 - y.1‖ ^ 2 + (x.2 - y.2) ^ 2 := by
  unfold fltConeDistSq
  rw [norm_sq_eq_projPerp_add_projU hu (x.1 - y.1)]
  have hρ1 : fltRhoU P ≤ 1 := by
    unfold fltRhoU fltOmega
    have hK2 : (1 : ℝ) ≤ (P.K : ℝ) ^ 2 := one_le_pow₀ (stageK_ge_one P)
    rw [div_le_one (sq_pos_of_pos (stageK_pos P))]; norm_num; linarith
  have h1 : fltRhoU P * ‖projU u (x.1 - y.1)‖ ^ 2 ≤ ‖projU u (x.1 - y.1)‖ ^ 2 :=
    mul_le_of_le_one_left (sq_nonneg _) hρ1
  linarith

lemma continuous_fltConeDistSq (P : StageParams d) (u : EuclideanSpace ℝ (Fin d))
    (y : EuclideanSpace ℝ (Fin d) × ℝ) :
    Continuous (fltConeDistSq P u y) := by
  unfold fltConeDistSq projPerp projU
  have hsub : Continuous (fun x : EuclideanSpace ℝ (Fin d) × ℝ => x.1 - y.1) := continuous_fst.sub continuous_const
  have hpu : Continuous (fun x : EuclideanSpace ℝ (Fin d) × ℝ => inner ℝ u (x.1 - y.1) • u) :=
    ((innerSL ℝ u).continuous.comp hsub).smul continuous_const
  have hpp : Continuous (fun x : EuclideanSpace ℝ (Fin d) × ℝ => (x.1 - y.1) - inner ℝ u (x.1 - y.1) • u) :=
    hsub.sub hpu
  exact ((hpp.norm.pow 2).add (continuous_const.mul (hpu.norm.pow 2))).add ((continuous_snd.sub continuous_const).pow 2)

/-- Existence and uniqueness of the weighted projection onto `fltCone P m A`. -/
lemma fltCone_exists_unique_proj (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) {u : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u)
    (h0_dom : (0 : EuclideanSpace ℝ (Fin d)) ∈ filterDom P m A)
    (y : EuclideanSpace ℝ (Fin d) × ℝ) :
    ∃! xStar : EuclideanSpace ℝ (Fin d) × ℝ,
      xStar ∈ fltCone P m A ∧ ∀ x ∈ fltCone P m A, fltConeDistSq P u y xStar ≤ fltConeDistSq P u y x := by
  have ⟨hcone_conv, hcone_cl⟩ := fltCone_convex_closed P m A
  have h0_cone : ((0 : EuclideanSpace ℝ (Fin d)), fltR0 P) ∈ fltCone P m A := ⟨le_rfl, by simpa using h0_dom⟩
  let d0 : ℝ := fltConeDistSq P u y (0, fltR0 P)
  let R : ℝ := Real.sqrt ((d0 + 1) / fltRhoU P) + 1
  have hR_pos : 0 < R := by dsimp [R]; linarith [Real.sqrt_nonneg ((d0 + 1) / fltRhoU P)]
  let K_sub : Set (EuclideanSpace ℝ (Fin d) × ℝ) :=
    fltCone P m A ∩ (Metric.closedBall y.1 R ×ˢ Metric.closedBall y.2 R)
  have hK_comp : IsCompact K_sub :=
    ((isCompact_closedBall y.1 R).prod (isCompact_closedBall y.2 R)).of_isClosed_subset
      (hcone_cl.inter (Metric.isClosed_closedBall.prod Metric.isClosed_closedBall)) Set.inter_subset_right
  have h0_K : ((0 : EuclideanSpace ℝ (Fin d)), fltR0 P) ∈ K_sub := by
    refine ⟨h0_cone, ?_⟩
    have hge := fltConeDistSq_ge_euclid P hu y (0, fltR0 P)
    have hρ0 := fltRhoU_pos P
    have h1 : ‖(0 : EuclideanSpace ℝ (Fin d)) - y.1‖ ^ 2 + (fltR0 P - y.2) ^ 2 ≤ d0 / fltRhoU P := by
      rw [le_div_iff₀ hρ0]; dsimp [d0]; linarith
    have hsq1 : ‖(0 : EuclideanSpace ℝ (Fin d)) - y.1‖ ≤ Real.sqrt ((d0 + 1) / fltRhoU P) := by
      have hle : ‖(0 : EuclideanSpace ℝ (Fin d)) - y.1‖ ^ 2 ≤ (d0 + 1) / fltRhoU P := by
        have hinc : d0 / fltRhoU P ≤ (d0 + 1) / fltRhoU P := div_le_div_of_nonneg_right (by linarith) hρ0.le
        linarith [sq_nonneg (fltR0 P - y.2)]
      have := Real.sqrt_le_sqrt hle; rwa [Real.sqrt_sq (norm_nonneg _)] at this
    have hsq2 : |fltR0 P - y.2| ≤ Real.sqrt ((d0 + 1) / fltRhoU P) := by
      have hle : (fltR0 P - y.2) ^ 2 ≤ (d0 + 1) / fltRhoU P := by
        have hinc : d0 / fltRhoU P ≤ (d0 + 1) / fltRhoU P := div_le_div_of_nonneg_right (by linarith) hρ0.le
        linarith [sq_nonneg ‖(0 : EuclideanSpace ℝ (Fin d)) - y.1‖]
      have := Real.sqrt_le_sqrt hle; rwa [Real.sqrt_sq_eq_abs] at this
    exact ⟨by simpa [Metric.mem_closedBall, dist_eq_norm] using (by dsimp [R]; linarith : ‖(0 : EuclideanSpace ℝ (Fin d)) - y.1‖ ≤ R),
      by simpa [Metric.mem_closedBall, Real.dist_eq] using (by dsimp [R]; linarith : |fltR0 P - y.2| ≤ R)⟩
  obtain ⟨x₀, hx₀_K, hx₀_min⟩ := hK_comp.exists_isMinOn ⟨_, h0_K⟩ (continuous_fltConeDistSq P u y).continuousOn
  have hmin_all : ∀ x ∈ fltCone P m A, fltConeDistSq P u y x₀ ≤ fltConeDistSq P u y x := fun x hx => by
    by_cases hmem : x ∈ K_sub
    · exact hx₀_min hmem
    · have hgt_eu : (d0 + 1) / fltRhoU P < ‖x.1 - y.1‖ ^ 2 + (x.2 - y.2) ^ 2 := by
        by_contra hle; push Not at hle
        apply hmem; refine ⟨hx, ⟨?_, ?_⟩⟩
        · have h1 := Real.sqrt_le_sqrt (by linarith [sq_nonneg (x.2 - y.2)] : ‖x.1 - y.1‖ ^ 2 ≤ (d0 + 1) / fltRhoU P)
          rw [Real.sqrt_sq (norm_nonneg _)] at h1
          simpa [Metric.mem_closedBall, dist_eq_norm] using (by dsimp [R]; linarith : ‖x.1 - y.1‖ ≤ R)
        · have h2 := Real.sqrt_le_sqrt (by linarith [sq_nonneg ‖x.1 - y.1‖] : (x.2 - y.2) ^ 2 ≤ (d0 + 1) / fltRhoU P)
          rw [Real.sqrt_sq_eq_abs] at h2
          simpa [Metric.mem_closedBall, Real.dist_eq] using (by dsimp [R]; linarith : |x.2 - y.2| ≤ R)
      have hge := fltConeDistSq_ge_euclid P hu y x
      have hmul := mul_lt_mul_of_pos_left hgt_eu (fltRhoU_pos P)
      rw [mul_div_cancel₀ _ (fltRhoU_pos P).ne'] at hmul
      exact le_trans (hx₀_min h0_K) (by dsimp [d0] at hmul; linarith)
  refine ⟨x₀, ⟨hx₀_K.1, hmin_all⟩, fun x ⟨hx_c, hx_min⟩ => ?_⟩
  have hmid_c : ((1 / 2 : ℝ) • x.1 + (1 / 2 : ℝ) • x₀.1, (1 / 2 : ℝ) * x.2 + (1 / 2 : ℝ) * x₀.2) ∈ fltCone P m A :=
    hcone_conv hx_c hx₀_K.1 (by norm_num) (by norm_num) (by norm_num)
  have hpara : fltConeDistSq P u y ((1 / 2 : ℝ) • x.1 + (1 / 2 : ℝ) • x₀.1, (1 / 2 : ℝ) * x.2 + (1 / 2 : ℝ) * x₀.2) +
      (1 / 4 : ℝ) * fltConeDistSq P u x₀ x = (1 / 2 : ℝ) * fltConeDistSq P u y x + (1 / 2 : ℝ) * fltConeDistSq P u y x₀ := by
    unfold fltConeDistSq
    have h1 : projPerp u ((1 / 2 : ℝ) • x.1 + (1 / 2 : ℝ) • x₀.1 - y.1) =
        (1 / 2 : ℝ) • (projPerp u (x.1 - y.1) + projPerp u (x₀.1 - y.1)) := by
      rw [show (1 / 2 : ℝ) • x.1 + (1 / 2 : ℝ) • x₀.1 - y.1 = (1 / 2 : ℝ) • ((x.1 - y.1) + (x₀.1 - y.1)) by module,
        projPerp_smul, projPerp_add]
    have h2 : projPerp u (x.1 - x₀.1) = projPerp u (x.1 - y.1) - projPerp u (x₀.1 - y.1) := by
      rw [show x.1 - x₀.1 = (x.1 - y.1) - (x₀.1 - y.1) by abel, projPerp_sub]
    have h3 : projU u ((1 / 2 : ℝ) • x.1 + (1 / 2 : ℝ) • x₀.1 - y.1) =
        (1 / 2 : ℝ) • (projU u (x.1 - y.1) + projU u (x₀.1 - y.1)) := by
      rw [show (1 / 2 : ℝ) • x.1 + (1 / 2 : ℝ) • x₀.1 - y.1 = (1 / 2 : ℝ) • ((x.1 - y.1) + (x₀.1 - y.1)) by module,
        projU_smul, projU_add]
    have h4 : projU u (x.1 - x₀.1) = projU u (x.1 - y.1) - projU u (x₀.1 - y.1) := by
      rw [show x.1 - x₀.1 = (x.1 - y.1) - (x₀.1 - y.1) by abel, projU_sub]
    rw [h1, h2, h3, h4, norm_smul, norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2), mul_pow, mul_pow,
      norm_add_sq_real, norm_sub_sq_real, norm_add_sq_real, norm_sub_sq_real]; ring
  have heq : fltConeDistSq P u y x = fltConeDistSq P u y x₀ := le_antisymm (hx_min x₀ hx₀_K.1) (hmin_all x hx_c)
  have hge := hmin_all _ hmid_c
  have hd0 : fltConeDistSq P u x₀ x ≤ 0 := by linarith
  have heu := fltConeDistSq_ge_euclid P hu x₀ x
  have hsum0 : ‖x.1 - x₀.1‖ ^ 2 + (x.2 - x₀.2) ^ 2 ≤ 0 :=
    nonpos_of_mul_nonpos_right (le_trans heu hd0) (fltRhoU_pos P)
  have hp0 : ‖x.1 - x₀.1‖ = 0 := sq_eq_zero_iff.mp (le_antisymm (by linarith [sq_nonneg (x.2 - x₀.2)]) (sq_nonneg _))
  have hr0 : x.2 - x₀.2 = 0 := sq_eq_zero_iff.mp (le_antisymm (by linarith [sq_nonneg ‖x.1 - x₀.1‖]) (sq_nonneg _))
  exact Prod.ext (sub_eq_zero.mp (norm_eq_zero.mp hp0)) (sub_eq_zero.mp hr0)

section
open Classical
/-- Weighted metric projection onto `fltCone P m A` when `P_{1/2}(0) < 1 ∧ IsUnitOrZero u`,
defaulting to `(0, r₀)` otherwise. -/
noncomputable def fltConeProj (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (u : EuclideanSpace ℝ (Fin d))
    (y : EuclideanSpace ℝ (Fin d) × ℝ) : EuclideanSpace ℝ (Fin d) × ℝ :=
  if h : scaledP P m A (1 / 2) 0 < 1 ∧ IsUnitOrZero u then
    (fltCone_exists_unique_proj P m A h.2 ⟨by rw [norm_zero]; exact Nat.cast_nonneg _, h.1.le⟩ y).choose
  else (0, fltR0 P)
end

/-- Full saddle projection onto `fltFeas P m A = fltCone P m A × [0, 2]`. -/
noncomputable def fltFeasProj (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (u : EuclideanSpace ℝ (Fin d)) (x : FltState d) : FltState d :=
  let pr := fltConeProj P m A u (x.1, x.2.1)
  (pr.1, pr.2, max 0 (min 2 x.2.2))

/-- Variational inequality, strong nonexpansiveness, and radial property `eq:radial` of `fltConeProj`. -/
lemma fltConeProj_spec (P : StageParams d) {m : EuclideanSpace ℝ (Fin d)}
    {A : Matrix (Fin d) (Fin d) ℝ} {u : EuclideanSpace ℝ (Fin d)}
    (hP0 : scaledP P m A (1 / 2) 0 < 1) (hu : IsUnitOrZero u)
    (y : EuclideanSpace ℝ (Fin d) × ℝ) :
    let xStar := fltConeProj P m A u y
    xStar ∈ fltCone P m A ∧
    (∀ x ∈ fltCone P m A, fltConeDistSq P u y xStar ≤ fltConeDistSq P u y x) ∧
    (∀ x ∈ fltCone P m A, 0 ≤ fltConeInner P u (xStar - y) (x - xStar)) ∧
    (∀ z ∈ fltCone P m A, fltConeDistSq P u z xStar + fltConeDistSq P u y xStar ≤ fltConeDistSq P u z y) ∧
    max (fltR0 P) y.2 ≤ xStar.2 := by
  intro xStar
  have hcond : scaledP P m A (1 / 2) 0 < 1 ∧ IsUnitOrZero u := ⟨hP0, hu⟩
  have h0_dom : (0 : EuclideanSpace ℝ (Fin d)) ∈ filterDom P m A :=
    ⟨by rw [norm_zero]; exact Nat.cast_nonneg _, hP0.le⟩
  have hspec := (fltCone_exists_unique_proj P m A hu h0_dom y).choose_spec.1
  have hx_eq : xStar = (fltCone_exists_unique_proj P m A hu h0_dom y).choose := by
    unfold xStar fltConeProj; split_ifs with h
    · rfl
    · exact absurd hcond h
  rw [hx_eq]
  set pStar := (fltCone_exists_unique_proj P m A hu h0_dom y).choose
  have hvi : ∀ x ∈ fltCone P m A, 0 ≤ fltConeInner P u (pStar - y) (x - pStar) := fun x hx => by
    have ⟨hcone_conv, _⟩ := fltCone_convex_closed P m A
    have hquad_t : ∀ t : ℝ, 0 < t → t ≤ 1 →
        0 ≤ 2 * t * fltConeInner P u (pStar - y) (x - pStar) + t ^ 2 * fltConeDistSq P u pStar x := fun t ht0 ht1 => by
      have hseg : (pStar.1 + t • (x.1 - pStar.1), pStar.2 + t * (x.2 - pStar.2)) ∈ fltCone P m A := by
        have hc := hcone_conv hspec.1 hx (show (0 : ℝ) ≤ 1 - t by linarith) ht0.le (by ring)
        have heq : ((1 - t) • pStar.1 + t • x.1, (1 - t) * pStar.2 + t * x.2) =
            (pStar.1 + t • (x.1 - pStar.1), pStar.2 + t * (x.2 - pStar.2)) :=
          Prod.ext (by module) (by ring)
        rwa [← heq]
      have hge := hspec.2 _ hseg
      have hexp : fltConeDistSq P u y (pStar.1 + t • (x.1 - pStar.1), pStar.2 + t * (x.2 - pStar.2)) =
          fltConeDistSq P u y pStar + 2 * t * fltConeInner P u (pStar - y) (x - pStar) + t ^ 2 * fltConeDistSq P u pStar x := by
        unfold fltConeDistSq fltConeInner
        change ‖projPerp u (pStar.1 + t • (x.1 - pStar.1) - y.1)‖ ^ 2 +
            fltRhoU P * ‖projU u (pStar.1 + t • (x.1 - pStar.1) - y.1)‖ ^ 2 + (pStar.2 + t * (x.2 - pStar.2) - y.2) ^ 2 =
          (‖projPerp u (pStar.1 - y.1)‖ ^ 2 + fltRhoU P * ‖projU u (pStar.1 - y.1)‖ ^ 2 + (pStar.2 - y.2) ^ 2) +
            2 * t * (inner ℝ (projPerp u (pStar.1 - y.1)) (projPerp u (x.1 - pStar.1)) +
              fltRhoU P * inner ℝ (projU u (pStar.1 - y.1)) (projU u (x.1 - pStar.1)) + (pStar.2 - y.2) * (x.2 - pStar.2)) +
            t ^ 2 * (‖projPerp u (x.1 - pStar.1)‖ ^ 2 + fltRhoU P * ‖projU u (x.1 - pStar.1)‖ ^ 2 + (x.2 - pStar.2) ^ 2)
        have h1 : projPerp u (pStar.1 + t • (x.1 - pStar.1) - y.1) =
            projPerp u (pStar.1 - y.1) + t • projPerp u (x.1 - pStar.1) := by
          rw [show pStar.1 + t • (x.1 - pStar.1) - y.1 = (pStar.1 - y.1) + t • (x.1 - pStar.1) by abel,
            projPerp_add, projPerp_smul]
        have h2 : projU u (pStar.1 + t • (x.1 - pStar.1) - y.1) =
            projU u (pStar.1 - y.1) + t • projU u (x.1 - pStar.1) := by
          rw [show pStar.1 + t • (x.1 - pStar.1) - y.1 = (pStar.1 - y.1) + t • (x.1 - pStar.1) by abel,
            projU_add, projU_smul]
        rw [h1, h2, norm_add_sq_real, norm_add_sq_real, norm_smul, norm_smul, Real.norm_eq_abs, abs_of_pos ht0,
          mul_pow, mul_pow, real_inner_smul_right, real_inner_smul_right]
        ring
      linarith
    by_contra hneg; push Not at hneg
    set c₁ := -fltConeInner P u (pStar - y) (x - pStar)
    set c₂ := fltConeDistSq P u pStar x
    have hc₁ : 0 < c₁ := by dsimp [c₁]; linarith
    have hc₂ : 0 ≤ c₂ := fltConeDistSq_nonneg P u pStar x
    let t : ℝ := min 1 (c₁ / (c₂ + 1))
    have ht0 : 0 < t := lt_min zero_lt_one (div_pos hc₁ (by linarith))
    have ht1 : t ≤ 1 := min_le_left _ _
    have ht2 : t ≤ c₁ / (c₂ + 1) := min_le_right _ _
    have hbad := hquad_t t ht0 ht1
    have hlt0 : 2 * t * (-c₁) + t ^ 2 * c₂ < 0 := by
      have h1 : t * c₂ ≤ t * (c₂ + 1) := mul_le_mul_of_nonneg_left (by linarith) ht0.le
      have h2 : t * (c₂ + 1) ≤ c₁ := (le_div_iff₀ (by linarith)).mp ht2
      nlinarith
    dsimp only [c₁, c₂] at hlt0; linarith
  have hnonexp : ∀ z ∈ fltCone P m A, fltConeDistSq P u z pStar + fltConeDistSq P u y pStar ≤ fltConeDistSq P u z y := fun z hz => by
    have hexp := fltConeDistSq_expand P u z y pStar
    have hsym : fltConeDistSq P u pStar y = fltConeDistSq P u y pStar := by
      unfold fltConeDistSq
      rw [projPerp_sub, projPerp_sub, norm_sub_rev (projPerp u y.1), projU_sub, projU_sub, norm_sub_rev (projU u y.1)]; ring
    have hneg_in : fltConeInner P u (y - pStar) (pStar - z) = fltConeInner P u (pStar - y) (z - pStar) := by
      unfold fltConeInner
      change inner ℝ (projPerp u (y.1 - pStar.1)) (projPerp u (pStar.1 - z.1)) +
          fltRhoU P * inner ℝ (projU u (y.1 - pStar.1)) (projU u (pStar.1 - z.1)) + (y.2 - pStar.2) * (pStar.2 - z.2) =
        inner ℝ (projPerp u (pStar.1 - y.1)) (projPerp u (z.1 - pStar.1)) +
          fltRhoU P * inner ℝ (projU u (pStar.1 - y.1)) (projU u (z.1 - pStar.1)) + (pStar.2 - y.2) * (z.2 - pStar.2)
      have h1 : projPerp u (y.1 - pStar.1) = -projPerp u (pStar.1 - y.1) := by
        rw [show y.1 - pStar.1 = -(pStar.1 - y.1) by abel, ← neg_one_smul ℝ, projPerp_smul]; simp
      have h2 : projPerp u (pStar.1 - z.1) = -projPerp u (z.1 - pStar.1) := by
        rw [show pStar.1 - z.1 = -(z.1 - pStar.1) by abel, ← neg_one_smul ℝ, projPerp_smul]; simp
      have h3 : projU u (y.1 - pStar.1) = -projU u (pStar.1 - y.1) := by
        rw [show y.1 - pStar.1 = -(pStar.1 - y.1) by abel, ← neg_one_smul ℝ, projU_smul]; simp
      have h4 : projU u (pStar.1 - z.1) = -projU u (z.1 - pStar.1) := by
        rw [show pStar.1 - z.1 = -(z.1 - pStar.1) by abel, ← neg_one_smul ℝ, projU_smul]; simp
      rw [h1, h2, h3, h4, inner_neg_left, inner_neg_right, neg_neg, inner_neg_left, inner_neg_right, neg_neg]; ring
    linarith [hexp, hsym, hneg_in, hvi z hz]
  have hrad : max (fltR0 P) y.2 ≤ pStar.2 := by
    refine max_le hspec.1.1 ?_
    have hrp : 0 < pStar.2 := lt_of_lt_of_le (fltR0_pos P) hspec.1.1
    have hshift_c : (pStar.1, pStar.2 + 1) ∈ fltCone P m A := by
      refine ⟨by linarith [hspec.1.1], ?_⟩
      have hw : (pStar.2 + 1)⁻¹ • pStar.1 =
          (pStar.2 / (pStar.2 + 1)) • (pStar.2⁻¹ • pStar.1) + (1 / (pStar.2 + 1)) • (0 : EuclideanSpace ℝ (Fin d)) := by
        rw [smul_zero, add_zero, smul_smul]; congr 1; field_simp [hrp.ne', (show 0 < pStar.2 + 1 by linarith).ne']
      rw [hw]
      exact (filterDom_convex_compact P m A).1 hspec.1.2 h0_dom (by positivity) (by positivity)
        (by field_simp [(show 0 < pStar.2 + 1 by linarith).ne'])
    have hv := hvi (pStar.1, pStar.2 + 1) hshift_c
    unfold fltConeInner at hv
    change 0 ≤ inner ℝ (projPerp u (pStar.1 - y.1)) (projPerp u (pStar.1 - pStar.1)) +
      fltRhoU P * inner ℝ (projU u (pStar.1 - y.1)) (projU u (pStar.1 - pStar.1)) +
      (pStar.2 - y.2) * (pStar.2 + 1 - pStar.2) at hv
    rw [sub_self, projPerp_zero, projU_zero, inner_zero_right, inner_zero_right] at hv
    linarith
  exact ⟨hspec.1, hspec.2, hvi, hnonexp, hrad⟩

/-- Nonexpansiveness and `eq:radial` for `fltFeasProj` on `FltState d`. -/
lemma fltFeasProj_spec (P : StageParams d) {m : EuclideanSpace ℝ (Fin d)}
    {A : Matrix (Fin d) (Fin d) ℝ} {u : EuclideanSpace ℝ (Fin d)}
    (hP0 : scaledP P m A (1 / 2) 0 < 1) (hu : IsUnitOrZero u) (x : FltState d) :
    let x' := fltFeasProj P m A u x
    x' ∈ fltFeas P m A ∧
    (∀ z ∈ fltFeas P m A, fltNormSq P u (x' - z) + fltNormSq P u (x' - x) ≤ fltNormSq P u (x - z)) ∧
    max (fltR0 P) x.2.1 ≤ x'.2.1 ∧
    x'.2.2 = max 0 (min 2 x.2.2) := by
  intro x'
  have ⟨hc_mem, _, _, hc_nonexp, hc_rad⟩ := fltConeProj_spec P hP0 hu (x.1, x.2.1)
  have hq_mem : max 0 (min 2 x.2.2) ∈ Set.Icc (0 : ℝ) 2 := ⟨le_max_left _ _, max_le (by norm_num) (min_le_left _ _)⟩
  refine ⟨⟨hc_mem, hq_mem⟩, fun z hz => ?_, hc_rad, rfl⟩
  have hpr := hc_nonexp (z.1, z.2.1) hz.1
  have hq_nonexp : (max 0 (min 2 x.2.2) - z.2.2) ^ 2 + (max 0 (min 2 x.2.2) - x.2.2) ^ 2 ≤ (x.2.2 - z.2.2) ^ 2 := by
    have hz0 := hz.2.1; have hz2 := hz.2.2
    rcases le_total x.2.2 0 with h0 | h0
    · have hm : max (0 : ℝ) (min 2 x.2.2) = 0 := by rw [min_eq_right (by linarith), max_eq_left h0]
      rw [hm]; nlinarith
    · rcases le_total x.2.2 2 with h2 | h2
      · have hm : max (0 : ℝ) (min 2 x.2.2) = x.2.2 := by rw [min_eq_right h2, max_eq_right h0]
        rw [hm]; nlinarith
      · have hm : max (0 : ℝ) (min 2 x.2.2) = 2 := by rw [min_eq_left h2, max_eq_right (by norm_num)]
        rw [hm]; nlinarith
  have hsym_dist : ∀ a b : EuclideanSpace ℝ (Fin d) × ℝ,
      fltConeDistSq P u a b = fltConeDistSq P u b a := fun a b => by
    unfold fltConeDistSq
    rw [projPerp_sub, projPerp_sub, norm_sub_rev (projPerp u b.1), projU_sub, projU_sub, norm_sub_rev (projU u b.1)]; ring
  have hmul_q := mul_le_mul_of_nonneg_left hq_nonexp (fltSigmaQ_pos P).le
  have hpr' : fltConeDistSq P u (fltConeProj P m A u (x.1, x.2.1)) (z.1, z.2.1) +
      fltConeDistSq P u (fltConeProj P m A u (x.1, x.2.1)) (x.1, x.2.1) ≤
      fltConeDistSq P u (x.1, x.2.1) (z.1, z.2.1) := by
    linarith only [hpr,
      hsym_dist (z.1, z.2.1) (fltConeProj P m A u (x.1, x.2.1)),
      hsym_dist (x.1, x.2.1) (fltConeProj P m A u (x.1, x.2.1)),
      hsym_dist (z.1, z.2.1) (x.1, x.2.1)]
  have hpr_eq : fltNormSq P u (x' - z) + fltNormSq P u (x' - x) ≤ fltNormSq P u (x - z) := by
    dsimp only [x', fltFeasProj]
    unfold fltNormSq
    dsimp only [fltConeDistSq] at hpr'
    change (‖projPerp u ((fltConeProj P m A u (x.1, x.2.1)).1 - z.1)‖ ^ 2 +
        fltRhoU P * ‖projU u ((fltConeProj P m A u (x.1, x.2.1)).1 - z.1)‖ ^ 2 +
        ((fltConeProj P m A u (x.1, x.2.1)).2 - z.2.1) ^ 2 +
        fltSigmaQ P * (max 0 (min 2 x.2.2) - z.2.2) ^ 2) +
      (‖projPerp u ((fltConeProj P m A u (x.1, x.2.1)).1 - x.1)‖ ^ 2 +
        fltRhoU P * ‖projU u ((fltConeProj P m A u (x.1, x.2.1)).1 - x.1)‖ ^ 2 +
        ((fltConeProj P m A u (x.1, x.2.1)).2 - x.2.1) ^ 2 +
        fltSigmaQ P * (max 0 (min 2 x.2.2) - x.2.2) ^ 2) ≤
      ‖projPerp u (x.1 - z.1)‖ ^ 2 + fltRhoU P * ‖projU u (x.1 - z.1)‖ ^ 2 +
        (x.2.1 - z.2.1) ^ 2 + fltSigmaQ P * (x.2.2 - z.2.2) ^ 2
    have h1 := hsym_dist (fltConeProj P m A u (x.1, x.2.1)) (z.1, z.2.1)
    have h2 := hsym_dist (fltConeProj P m A u (x.1, x.2.1)) (x.1, x.2.1)
    have h3 := hsym_dist (x.1, x.2.1) (z.1, z.2.1)
    unfold fltConeDistSq at h1 h2 h3
    linarith [hpr', h1, h2, h3, hmul_q]
  exact hpr_eq

section FirstNatHelper
open Classical

private noncomputable def firstNatVal {α β : Type*} (A : ℕ → Set α) (v : ℕ → β) (dft : β) (x : α) : β :=
  if h : ∃ k, x ∈ A k then v (Nat.find h) else dft

private lemma firstNatVal_eq_find {α β : Type*} (A : ℕ → Set α) (v : ℕ → β) (dft : β)
    (P : ℕ → Prop) [DecidablePred P] (x : α) (hiff : ∀ k, P k ↔ x ∈ A k) :
    (if h : ∃ k, P k then v (Nat.find h) else dft) = firstNatVal A v dft x := by
  unfold firstNatVal
  by_cases h1 : ∃ k, P k
  · have h2 : ∃ k, x ∈ A k := let ⟨k, hk⟩ := h1; ⟨k, (hiff k).mp hk⟩
    simp only [h1, h2, ↓reduceDIte]
    congr 1
    exact le_antisymm
      (Nat.find_le ((hiff _).mpr (Nat.find_spec h2)))
      (Nat.find_le ((hiff _).mp (Nat.find_spec h1)))
  · have h2 : ¬∃ k, x ∈ A k := fun ⟨k, hk⟩ => h1 ⟨k, (hiff k).mpr hk⟩
    simp only [h1, h2, ↓reduceDIte]

/-- Helper: selecting the first index `k : ℕ` where `x ∈ A k` preserves measurability for ANY target measurable space! -/
private lemma measurable_firstNat {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    (A : ℕ → Set α) (hA : ∀ k, MeasurableSet (A k)) (v : ℕ → β) (dft : β) :
    Measurable (firstNatVal A v dft) := by
  intro S hS
  have hpre : firstNatVal A v dft ⁻¹' S =
      (⋃ k : ℕ, if v k ∈ S then A k \ (⋃ i : Fin k, A i.1) else ∅) ∪
      (if dft ∈ S then ⋂ k : ℕ, (A k)ᶜ else ∅) := by
    ext x; simp only [firstNatVal, Set.mem_preimage, Set.mem_union, Set.mem_iUnion]
    by_cases hex : ∃ k, x ∈ A k
    · simp only [hex, ↓reduceDIte]
      constructor
      · intro hv
        left; refine ⟨Nat.find hex, ?_⟩
        simp only [hv, ↓reduceIte, Set.mem_sdiff, Set.mem_iUnion, not_exists]
        exact ⟨Nat.find_spec hex, fun i => Nat.find_min hex i.2⟩
      · rintro (⟨k, hk⟩ | hnone)
        · by_cases hv : v k ∈ S
          · simp only [hv, ↓reduceIte, Set.mem_sdiff, Set.mem_iUnion, not_exists] at hk
            have hkeq : Nat.find hex = k :=
              le_antisymm (Nat.find_min' hex hk.1) (by
                by_contra hlt; push Not at hlt
                exact hk.2 ⟨Nat.find hex, hlt⟩ (Nat.find_spec hex))
            rwa [hkeq]
          · simp [hv] at hk
        · by_cases hd : dft ∈ S
          · simp only [hd, ↓reduceIte, Set.mem_iInter, Set.mem_compl_iff] at hnone
            rcases hex with ⟨k, hk⟩; exact absurd hk (hnone k)
          · simp [hd] at hnone
    · simp only [hex, ↓reduceDIte]
      have hnone : ∀ k, x ∉ A k := fun k hk => hex ⟨k, hk⟩
      constructor
      · intro hd; right; simp [hd, hnone]
      · rintro (⟨k, hk⟩ | hr)
        · by_cases hv : v k ∈ S
          · simp only [hv, ↓reduceIte, Set.mem_sdiff] at hk; exact absurd hk.1 (hnone k)
          · simp [hv] at hk
        · by_cases hd : dft ∈ S
          · exact hd
          · simp [hd] at hr
  rw [hpre]
  refine MeasurableSet.union (MeasurableSet.iUnion fun k => ?_) ?_
  · split_ifs
    · exact (hA k).diff (MeasurableSet.iUnion fun i => hA i.1)
    · exact MeasurableSet.empty
  · split_ifs
    · exact MeasurableSet.iInter fun k => (hA k).compl
    · exact MeasurableSet.empty

end FirstNatHelper

/-- Countable enumeration of rational pairs `(ratVec q_p, (q_r : ℝ))` dense in `ℝ^d × ℝ`. -/
private noncomputable def ratConeSeq (d : ℕ) (k : ℕ) : EuclideanSpace ℝ (Fin d) × ℝ :=
  let f : ℕ → (Fin d → ℚ) × ℚ := (exists_surjective_nat ((Fin d → ℚ) × ℚ)).choose
  (ratVec (f k).1, ((f k).2 : ℝ))

private lemma ratConeSeq_surj (d : ℕ) (qp : Fin d → ℚ) (qr : ℚ) :
    ∃ k : ℕ, ratConeSeq d k = (ratVec qp, (qr : ℝ)) := by
  obtain ⟨k, hk⟩ := (exists_surjective_nat ((Fin d → ℚ) × ℚ)).choose_spec (qp, qr)
  exact ⟨k, by unfold ratConeSeq; dsimp only; rw [hk]⟩

/-- Rational density of `fltCone P m A` whenever `scaledP P m A (1/2) 0 < 1` (`main.tex` line 1979). -/
private lemma fltCone_rat_dense (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (hP0 : scaledP P m A (1 / 2) 0 < 1)
    {pr : EuclideanSpace ℝ (Fin d) × ℝ} (hpr : pr ∈ fltCone P m A) {ε : ℝ} (hε : 0 < ε) :
    ∃ k : ℕ, ratConeSeq d k ∈ fltCone P m A ∧
      ‖(ratConeSeq d k).1 - pr.1‖ < ε ∧ |(ratConeSeq d k).2 - pr.2| < ε := by
  have hK0 : 0 < (P.K : ℝ) := stageK_pos P
  have hr0 : 0 < fltR0 P := fltR0_pos P
  have hr_pos : 0 < pr.2 := lt_of_lt_of_le hr0 hpr.1
  -- Contract `(pr.1, pr.2)` slightly toward `(0, pr.2 + 1)` to enter the strict interior of `fltCone`!
  let lam : ℝ := min (1 / 2) (ε / (4 * (‖pr.1‖ + 1)))
  have hlam0 : 0 < lam := lt_min (by norm_num) (div_pos hε (by positivity))
  have hlam_le_half : lam ≤ 1 / 2 := min_le_left _ _
  have hlam_eps : lam * (‖pr.1‖ + 1) ≤ ε / 4 := by
    have h1 : lam ≤ ε / (4 * (‖pr.1‖ + 1)) := min_le_right _ _
    have := (le_div_iff₀ (by positivity : (0 : ℝ) < 4 * (‖pr.1‖ + 1))).mp h1
    linarith
  let p1 : EuclideanSpace ℝ (Fin d) := (1 - lam) • pr.1
  let r1 : ℝ := pr.2 + lam
  have hr1_gt : fltR0 P < r1 := by dsimp [r1]; linarith [hpr.1]
  have hr1_pos : 0 < r1 := lt_trans hr0 hr1_gt
  have hscale_lt1 : (1 - lam) * pr.2 / r1 < 1 := by
    rw [div_lt_one hr1_pos]; dsimp [r1]; nlinarith
  have hscale_nn : 0 ≤ (1 - lam) * pr.2 / r1 := by positivity [show 0 ≤ 1 - lam by linarith]
  have hw1_eq : r1⁻¹ • p1 = ((1 - lam) * pr.2 / r1) • (pr.2⁻¹ • pr.1) := by
    dsimp [p1]; rw [smul_smul, smul_smul]; congr 1; field_simp [hr1_pos.ne', hr_pos.ne']
  have hw1_norm_lt : ‖r1⁻¹ • p1‖ < (P.K : ℝ) := by
    rw [hw1_eq, norm_smul, Real.norm_eq_abs, abs_of_nonneg hscale_nn]
    calc ((1 - lam) * pr.2 / r1) * ‖pr.2⁻¹ • pr.1‖ ≤ ((1 - lam) * pr.2 / r1) * (P.K : ℝ) :=
          mul_le_mul_of_nonneg_left hpr.2.1 hscale_nn
      _ < 1 * (P.K : ℝ) := mul_lt_mul_of_pos_right hscale_lt1 hK0
      _ = (P.K : ℝ) := one_mul _
  have hw1_P_lt : scaledP P m A (1 / 2) (r1⁻¹ • p1) < 1 := by
    have hcomb : r1⁻¹ • p1 = ((1 - lam) * pr.2 / r1) • (pr.2⁻¹ • pr.1) +
        (1 - (1 - lam) * pr.2 / r1) • (0 : EuclideanSpace ℝ (Fin d)) := by rw [smul_zero, add_zero, hw1_eq]
    rw [hcomb]
    have h1 := (scaledP_convexOn P m A (1 / 2)).2 (Set.mem_univ (pr.2⁻¹ • pr.1)) (Set.mem_univ 0)
      hscale_nn (show (0 : ℝ) ≤ 1 - (1 - lam) * pr.2 / r1 by linarith) (by ring)
    simp only [smul_eq_mul] at h1
    have h2 : ((1 - lam) * pr.2 / r1) * scaledP P m A (1 / 2) (pr.2⁻¹ • pr.1) ≤ ((1 - lam) * pr.2 / r1) * 1 :=
      mul_le_mul_of_nonneg_left hpr.2.2 hscale_nn
    have h3 : (1 - (1 - lam) * pr.2 / r1) * scaledP P m A (1 / 2) 0 < (1 - (1 - lam) * pr.2 / r1) * 1 :=
      mul_lt_mul_of_pos_left hP0 (by linarith)
    linarith
  -- Open neighborhood around `(p1, r1)` inside `fltCone` by continuity:
  have hopen : IsOpen {q : EuclideanSpace ℝ (Fin d) × ℝ |
      fltR0 P < q.2 ∧ ‖q.2⁻¹ • q.1‖ < (P.K : ℝ) ∧ scaledP P m A (1 / 2) (q.2⁻¹ • q.1) < 1} := by
    have ho1 : IsOpen {q : EuclideanSpace ℝ (Fin d) × ℝ | fltR0 P < q.2} := isOpen_lt continuous_const continuous_snd
    have hinv_c : ContinuousOn (fun q : EuclideanSpace ℝ (Fin d) × ℝ => q.2⁻¹ • q.1) {q | fltR0 P < q.2} :=
      (continuousOn_snd.inv₀ fun q hq => (lt_trans hr0 hq).ne').smul continuousOn_fst
    have hP_c : Continuous (scaledP P m A (1 / 2)) :=
      continuous_iff_continuousAt.mpr fun z => (hasFDerivAt_scaledP P m A (by norm_num : (1 / 2 : ℝ) ≠ 0) z).continuousAt
    have ho2 : IsOpen ({q | fltR0 P < q.2} ∩ (fun q : EuclideanSpace ℝ (Fin d) × ℝ => q.2⁻¹ • q.1) ⁻¹'
        {w | ‖w‖ < (P.K : ℝ) ∧ scaledP P m A (1 / 2) w < 1}) :=
      hinv_c.isOpen_inter_preimage ho1 ((isOpen_lt continuous_norm continuous_const).inter (isOpen_lt hP_c continuous_const))
    exact ho2
  have hmem_o : (p1, r1) ∈ {q : EuclideanSpace ℝ (Fin d) × ℝ |
      fltR0 P < q.2 ∧ ‖q.2⁻¹ • q.1‖ < (P.K : ℝ) ∧ scaledP P m A (1 / 2) (q.2⁻¹ • q.1) < 1} :=
    ⟨hr1_gt, hw1_norm_lt, hw1_P_lt⟩
  obtain ⟨δ, hδ0, hball⟩ := Metric.isOpen_iff.mp hopen (p1, r1) hmem_o
  let δ' : ℝ := min (δ / 2) (ε / 4)
  have hδ'0 : 0 < δ' := lt_min (half_pos hδ0) (by linarith)
  -- Choose rational coordinates within `δ' / (d + 1)` of `(p1, r1)`:
  have hqp : ∀ i : Fin d, ∃ q : ℚ, p1 i - δ' / ((d : ℝ) + 1) < (q : ℝ) ∧ (q : ℝ) < p1 i + δ' / ((d : ℝ) + 1) := fun i =>
    exists_rat_btwn (by linarith [div_pos hδ'0 (by positivity : (0 : ℝ) < (d : ℝ) + 1)])
  choose qp hqp_spec using hqp
  obtain ⟨qr, hqr_lo, hqr_hi⟩ := exists_rat_btwn (show r1 - δ' < r1 + δ' by linarith)
  obtain ⟨k, hk⟩ := ratConeSeq_surj d qp qr
  have hp_dist : ‖ratVec qp - p1‖ < δ' := by
    have hsq : ‖ratVec qp - p1‖ ^ 2 < δ' ^ 2 := by
      rw [EuclideanSpace.norm_sq_eq]
      have hterm : ∀ i : Fin d, ‖(ratVec qp - p1) i‖ ^ 2 ≤ (δ' / ((d : ℝ) + 1)) ^ 2 := fun i => by
        rw [Real.norm_eq_abs, sq_abs, PiLp.sub_apply]
        have hq_eq : (ratVec qp) i = (qp i : ℝ) := rfl
        rw [hq_eq]
        have habs : |(qp i : ℝ) - p1 i| ≤ δ' / ((d : ℝ) + 1) := abs_le.mpr ⟨by linarith [(hqp_spec i).1], by linarith [(hqp_spec i).2]⟩
        simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
      calc ∑ i : Fin d, ‖(ratVec qp - p1) i‖ ^ 2
          ≤ ∑ _i : Fin d, (δ' / ((d : ℝ) + 1)) ^ 2 := Finset.sum_le_sum fun i _ => hterm i
        _ = (d : ℝ) * (δ' / ((d : ℝ) + 1)) ^ 2 := by simp
        _ < ((d : ℝ) + 1) * (δ' / ((d : ℝ) + 1)) ^ 2 := by
            have : 0 < (δ' / ((d : ℝ) + 1)) ^ 2 := sq_pos_of_pos (div_pos hδ'0 (by positivity))
            nlinarith
        _ = δ' ^ 2 / ((d : ℝ) + 1) := by field_simp [(by positivity : (0 : ℝ) < (d : ℝ) + 1).ne']
        _ ≤ δ' ^ 2 := div_le_self (sq_nonneg _) (by linarith [Nat.cast_nonneg (α := ℝ) d])
    have h := Real.sqrt_lt_sqrt (sq_nonneg _) hsq
    rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq hδ'0.le] at h
  have hr_dist : |(qr : ℝ) - r1| < δ' := abs_lt.mpr ⟨by linarith, by linarith⟩
  have hmem_ball : (ratVec qp, (qr : ℝ)) ∈ Metric.ball (p1, r1) δ := by
    rw [Metric.mem_ball, Prod.dist_eq, dist_eq_norm, Real.dist_eq]
    exact max_lt (lt_of_lt_of_le hp_dist (le_trans (min_le_left _ _) (by linarith)))
      (lt_of_lt_of_le hr_dist (le_trans (min_le_left _ _) (by linarith)))
  have hopen_mem := hball hmem_ball
  refine ⟨k, ?_, ?_, ?_⟩
  · rw [hk]; exact ⟨hopen_mem.1.le, hopen_mem.2.1.le, hopen_mem.2.2.le⟩
  · rw [hk]; dsimp only
    have hp1_pr : ‖p1 - pr.1‖ ≤ ε / 4 := by
      have heq : p1 - pr.1 = (-lam) • pr.1 := by dsimp [p1]; module
      rw [heq, norm_smul, Real.norm_eq_abs, abs_neg, abs_of_pos hlam0]
      nlinarith [hlam_eps, hlam0]
    have htri := norm_add_le (ratVec qp - p1) (p1 - pr.1)
    rw [sub_add_sub_cancel] at htri
    linarith [hp_dist, min_le_right (δ / 2) (ε / 4)]
  · rw [hk]; dsimp only
    have hr1_pr : |r1 - pr.2| ≤ ε / 4 := by
      have : r1 - pr.2 = lam := by dsimp [r1]; ring
      rw [this, abs_of_pos hlam0]; nlinarith [hlam_eps, norm_nonneg pr.1]
    have htri := abs_add_le ((qr : ℝ) - r1) (r1 - pr.2)
    rw [sub_add_sub_cancel] at htri
    linarith [hr_dist, min_le_right (δ / 2) (ε / 4)]

section ConeApproxHelpers
open Classical

private noncomputable def fltConeInfD (P : StageParams d)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    (u : EuclideanSpace ℝ (Fin d)) (y : EuclideanSpace ℝ (Fin d) × ℝ) : ℝ :=
  ⨅ k : ℕ, if ratConeSeq d k ∈ fltCone P m A then
    fltConeDistSq P u y (ratConeSeq d k)
  else
    fltConeDistSq P u y (0, fltR0 P) + 1

private noncomputable def fltConeApproxPt (P : StageParams d)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    (u : EuclideanSpace ℝ (Fin d)) (y : EuclideanSpace ℝ (Fin d) × ℝ) (j : ℕ) :
    EuclideanSpace ℝ (Fin d) × ℝ :=
  if h : ∃ k, ratConeSeq d k ∈ fltCone P m A ∧
      fltConeDistSq P u y (ratConeSeq d k) ≤ fltConeInfD P m A u y + ((j : ℝ) + 1)⁻¹
  then ratConeSeq d (Nat.find h) else (0, fltR0 P)

/-- Pointwise convergence of the rational infimum approximant to `fltConeProj P` (factored out for clean heartbeats). -/
private lemma tendsto_fltConeProj_approx (P : StageParams d)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    (u : EuclideanSpace ℝ (Fin d)) (y : EuclideanSpace ℝ (Fin d) × ℝ)
    (hP0 : scaledP P m A (1 / 2) 0 < 1) (hu_z : IsUnitOrZero u) :
    Tendsto (fltConeApproxPt P m A u y) atTop (nhds (fltConeProj P m A u y)) := by
  let cap : ℝ := fltConeDistSq P u y (0, fltR0 P) + 1
  set infD := fltConeInfD P m A u y
  set xStar := fltConeProj P m A u y
  have ⟨hx_mem, hx_min, _, hx_nonexp, _⟩ := fltConeProj_spec P hP0 hu_z y
  have hinf_eq : infD = fltConeDistSq P u y xStar := by
    have hbdd : BddBelow (Set.range fun k : ℕ => if ratConeSeq d k ∈ fltCone P m A then
        fltConeDistSq P u y (ratConeSeq d k) else cap) :=
      ⟨0, by rintro _ ⟨k, rfl⟩; dsimp only; split_ifs; exact fltConeDistSq_nonneg _ _ _ _; dsimp [cap]; linarith [fltConeDistSq_nonneg P u y (0, fltR0 P)]⟩
    refine le_antisymm ?_ ?_
    · refine le_of_forall_pos_le_add fun ε hε => ?_
      have hcont := (continuous_fltConeDistSq P u y).continuousAt (x := xStar)
      rw [Metric.continuousAt_iff] at hcont
      obtain ⟨δ, hδ0, hδ⟩ := hcont ε hε
      obtain ⟨k, hk_mem, hkp, hkr⟩ := fltCone_rat_dense P m A hP0 hx_mem hδ0
      have hdk : dist (ratConeSeq d k) xStar < δ := by
        rw [Prod.dist_eq, dist_eq_norm, Real.dist_eq]; exact max_lt hkp hkr
      have hval := hδ hdk
      rw [Real.dist_eq] at hval
      have hle := ciInf_le hbdd k
      simp only [hk_mem, ↓reduceIte] at hle
      exact le_trans hle (by linarith [(abs_le.mp hval.le).2])
    · refine le_ciInf fun k => ?_
      split_ifs with hk
      · exact hx_min _ hk
      · have h0_c : ((0 : EuclideanSpace ℝ (Fin d)), fltR0 P) ∈ fltCone P m A := by
          refine ⟨le_rfl, ?_⟩
          rw [smul_zero]
          exact ⟨by rw [norm_zero]; exact Nat.cast_nonneg _, hP0.le⟩
        linarith [hx_min _ h0_c]
  have hdist_j : ∀ j : ℕ, dist (fltConeApproxPt P m A u y j) xStar ≤ Real.sqrt (((j : ℝ) + 1)⁻¹ / fltRhoU P) := fun j => by
    have hjpos : (0 : ℝ) < ((j : ℝ) + 1)⁻¹ := inv_pos.mpr (by positivity)
    have hcont := (continuous_fltConeDistSq P u y).continuousAt (x := xStar)
    rw [Metric.continuousAt_iff] at hcont
    obtain ⟨δ, hδ0, hδ⟩ := hcont (((j : ℝ) + 1)⁻¹) hjpos
    obtain ⟨k₀, hk₀_mem, hk₀p, hk₀r⟩ := fltCone_rat_dense P m A hP0 hx_mem hδ0
    have hval0 := hδ (show dist (ratConeSeq d k₀) xStar < δ by rw [Prod.dist_eq, dist_eq_norm, Real.dist_eq]; exact max_lt hk₀p hk₀r)
    rw [Real.dist_eq] at hval0
    have hex : ∃ k : ℕ, ratConeSeq d k ∈ fltCone P m A ∧
        fltConeDistSq P u y (ratConeSeq d k) ≤ infD + ((j : ℝ) + 1)⁻¹ :=
      ⟨k₀, hk₀_mem, by rw [hinf_eq]; linarith [(abs_le.mp hval0.le).2]⟩
    have happ_eq : fltConeApproxPt P m A u y j = ratConeSeq d (Nat.find hex) := by
      unfold fltConeApproxPt; split_ifs with h
      · rfl
      · exact absurd hex h
    have hspec := Nat.find_spec hex
    rw [happ_eq]
    have h1 := hx_nonexp (ratConeSeq d (Nat.find hex)) hspec.1
    have hsym : fltConeDistSq P u (ratConeSeq d (Nat.find hex)) xStar =
        fltConeDistSq P u xStar (ratConeSeq d (Nat.find hex)) := by
      unfold fltConeDistSq
      rw [projPerp_sub, projPerp_sub, norm_sub_rev (projPerp u xStar.1), projU_sub, projU_sub, norm_sub_rev (projU u xStar.1)]; ring
    have hsym2 : fltConeDistSq P u (ratConeSeq d (Nat.find hex)) y =
        fltConeDistSq P u y (ratConeSeq d (Nat.find hex)) := by
      unfold fltConeDistSq
      rw [projPerp_sub, projPerp_sub, norm_sub_rev (projPerp u y.1), projU_sub, projU_sub, norm_sub_rev (projU u y.1)]; ring
    have hspec2 : fltConeDistSq P u y (ratConeSeq d (Nat.find hex)) ≤ fltConeDistSq P u y xStar + ((j : ℝ) + 1)⁻¹ :=
      le_trans hspec.2 (by rw [hinf_eq])
    have hd_le : fltConeDistSq P u xStar (ratConeSeq d (Nat.find hex)) ≤ ((j : ℝ) + 1)⁻¹ := by
      linarith only [h1, hsym, hsym2, hspec2]
    have heu := fltConeDistSq_ge_euclid P hu_z xStar (ratConeSeq d (Nat.find hex))
    have hsum_le : ‖(ratConeSeq d (Nat.find hex)).1 - xStar.1‖ ^ 2 + ((ratConeSeq d (Nat.find hex)).2 - xStar.2) ^ 2 ≤
        ((j : ℝ) + 1)⁻¹ / fltRhoU P := by
      rw [le_div_iff₀ (fltRhoU_pos P)]; linarith only [heu, hd_le]
    rw [Prod.dist_eq, dist_eq_norm, Real.dist_eq]
    refine max_le ?_ ?_
    · have h := Real.sqrt_le_sqrt (by linarith [sq_nonneg ((ratConeSeq d (Nat.find hex)).2 - xStar.2)] :
        ‖(ratConeSeq d (Nat.find hex)).1 - xStar.1‖ ^ 2 ≤ ((j : ℝ) + 1)⁻¹ / fltRhoU P)
      rwa [Real.sqrt_sq (norm_nonneg _)] at h
    · have h := Real.sqrt_le_sqrt (by linarith [sq_nonneg ‖(ratConeSeq d (Nat.find hex)).1 - xStar.1‖] :
        ((ratConeSeq d (Nat.find hex)).2 - xStar.2) ^ 2 ≤ ((j : ℝ) + 1)⁻¹ / fltRhoU P)
      rwa [Real.sqrt_sq_eq_abs] at h
  refine tendsto_iff_dist_tendsto_zero.mpr (squeeze_zero (fun _ => dist_nonneg) hdist_j ?_)
  have h0 : Tendsto (fun j : ℕ => ((j : ℝ) + 1)⁻¹ / fltRhoU P) atTop (nhds 0) := by
    simpa using (tendsto_inv_atTop_zero.comp (tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds)).div_const (fltRhoU P)
  simpa [Function.comp_def] using (Real.continuous_sqrt.tendsto 0).comp h0

private lemma continuous_fltConeDistSq_uy (P : StageParams d) (x : EuclideanSpace ℝ (Fin d) × ℝ) :
    Continuous (fun p : EuclideanSpace ℝ (Fin d) × (EuclideanSpace ℝ (Fin d) × ℝ) =>
      fltConeDistSq P p.1 p.2 x) := by
  unfold fltConeDistSq projPerp projU
  have hu : Continuous (fun p : EuclideanSpace ℝ (Fin d) × (EuclideanSpace ℝ (Fin d) × ℝ) => p.1) := continuous_fst
  have hy1 : Continuous (fun p : EuclideanSpace ℝ (Fin d) × (EuclideanSpace ℝ (Fin d) × ℝ) => p.2.1) :=
    continuous_fst.comp continuous_snd
  have hy2 : Continuous (fun p : EuclideanSpace ℝ (Fin d) × (EuclideanSpace ℝ (Fin d) × ℝ) => p.2.2) :=
    continuous_snd.comp continuous_snd
  have hdiff : Continuous (fun p : EuclideanSpace ℝ (Fin d) × (EuclideanSpace ℝ (Fin d) × ℝ) => x.1 - p.2.1) :=
    continuous_const.sub hy1
  have hpu : Continuous (fun p : EuclideanSpace ℝ (Fin d) × (EuclideanSpace ℝ (Fin d) × ℝ) =>
      inner ℝ p.1 (x.1 - p.2.1) • p.1) :=
    ((continuous_inner (𝕜 := ℝ)).comp (hu.prodMk hdiff)).smul hu
  have hpp : Continuous (fun p : EuclideanSpace ℝ (Fin d) × (EuclideanSpace ℝ (Fin d) × ℝ) =>
      (x.1 - p.2.1) - inner ℝ p.1 (x.1 - p.2.1) • p.1) := hdiff.sub hpu
  exact ((hpp.norm.pow 2).add (continuous_const.mul (hpu.norm.pow 2))).add
    ((continuous_const.sub hy2).pow 2)

private lemma measurable_fltConeDistSq_joint (P : StageParams d) (x : EuclideanSpace ℝ (Fin d) × ℝ) :
    Measurable (fun z : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ ×
        EuclideanSpace ℝ (Fin d) × (EuclideanSpace ℝ (Fin d) × ℝ) =>
      fltConeDistSq P z.2.2.1 z.2.2.2 x) :=
  meas_comp_eq_pf (continuous_fltConeDistSq_uy P x).measurable
    ((measurable_fst.comp (measurable_snd.comp measurable_snd)).prodMk
      (measurable_snd.comp (measurable_snd.comp measurable_snd)))
    (fun _ => rfl)

private lemma measurableSet_ratCone_mem (P : StageParams d) (k : ℕ) :
    MeasurableSet {z : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ ×
        EuclideanSpace ℝ (Fin d) × (EuclideanSpace ℝ (Fin d) × ℝ) |
      ratConeSeq d k ∈ fltCone P z.1 z.2.1} := by
  let Z := EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ ×
    EuclideanSpace ℝ (Fin d) × (EuclideanSpace ℝ (Fin d) × ℝ)
  have hm : Measurable (fun z : Z => z.1) := measurable_fst
  have hA : Measurable (fun z : Z => z.2.1) := measurable_fst.comp measurable_snd
  let x := ratConeSeq d k
  have heq : {z : Z | x ∈ fltCone P z.1 z.2.1} =
      {z : Z | fltR0 P ≤ x.2} ∩ {z : Z | ‖x.2⁻¹ • x.1‖ ≤ (P.K : ℝ)} ∩
        {z : Z | scaledP P z.1 z.2.1 (1 / 2) (x.2⁻¹ • x.1) ≤ 1} := by
    ext z; simp [fltCone, filterDom, and_assoc]
  rw [heq]
  have hPx : Measurable (fun z : Z => scaledP P z.1 z.2.1 (1 / 2) (x.2⁻¹ • x.1)) :=
    meas_comp_eq_pf (measurable_scaledP_joint P (1 / 2)) (hm.prodMk (hA.prodMk measurable_const)) (fun _ => rfl)
  exact ((measurableSet_le measurable_const measurable_const).inter
    (measurableSet_le measurable_const measurable_const)).inter (measurableSet_le hPx measurable_const)

private lemma measurable_fltConeInfD_joint (P : StageParams d) :
    Measurable (fun z : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ ×
        EuclideanSpace ℝ (Fin d) × (EuclideanSpace ℝ (Fin d) × ℝ) =>
      fltConeInfD P z.1 z.2.1 z.2.2.1 z.2.2.2) := by
  let Z := EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ ×
    EuclideanSpace ℝ (Fin d) × (EuclideanSpace ℝ (Fin d) × ℝ)
  have hcap_meas : Measurable (fun z : Z => fltConeDistSq P z.2.2.1 z.2.2.2 (0, fltR0 P) + 1) :=
    (measurable_fltConeDistSq_joint P (0, fltR0 P)).add measurable_const
  have heq_inf : (fun z : Z => fltConeInfD P z.1 z.2.1 z.2.2.1 z.2.2.2) =
      fun z : Z => ⨅ k : ℕ, ({z' : Z | ratConeSeq d k ∈ fltCone P z'.1 z'.2.1}).piecewise
        (fun z' : Z => fltConeDistSq P z'.2.2.1 z'.2.2.2 (ratConeSeq d k))
        (fun z' : Z => fltConeDistSq P z'.2.2.1 z'.2.2.2 (0, fltR0 P) + 1) z := by
    funext z; unfold fltConeInfD; refine iInf_congr fun k => ?_
    dsimp only [Set.piecewise]
    by_cases h1 : ratConeSeq d k ∈ fltCone P z.1 z.2.1
    · have h2 : z ∈ {z' : Z | ratConeSeq d k ∈ fltCone P z'.1 z'.2.1} := h1
      simp only [h1, h2, ↓reduceIte]
    · have h2 : z ∉ {z' : Z | ratConeSeq d k ∈ fltCone P z'.1 z'.2.1} := h1
      simp only [h1, h2, ↓reduceIte]
  rw [heq_inf]
  exact Measurable.iInf fun k =>
    Measurable.piecewise (measurableSet_ratCone_mem P k) (measurable_fltConeDistSq_joint P (ratConeSeq d k)) hcap_meas

private lemma measurable_fltConeApproxPt_joint (P : StageParams d) (j : ℕ) :
    Measurable (fun z : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ ×
        EuclideanSpace ℝ (Fin d) × (EuclideanSpace ℝ (Fin d) × ℝ) =>
      fltConeApproxPt P z.1 z.2.1 z.2.2.1 z.2.2.2 j) := by
  let Z := EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ ×
    EuclideanSpace ℝ (Fin d) × (EuclideanSpace ℝ (Fin d) × ℝ)
  let S : ℕ → Set Z := fun k =>
    {z' : Z | ratConeSeq d k ∈ fltCone P z'.1 z'.2.1} ∩
      {z' : Z | fltConeDistSq P z'.2.2.1 z'.2.2.2 (ratConeSeq d k) ≤
        fltConeInfD P z'.1 z'.2.1 z'.2.2.1 z'.2.2.2 + ((j : ℝ) + 1)⁻¹}
  have hS_meas : ∀ k, MeasurableSet (S k) := fun k =>
    (measurableSet_ratCone_mem P k).inter
      (measurableSet_le (measurable_fltConeDistSq_joint P (ratConeSeq d k))
        ((measurable_fltConeInfD_joint P).add measurable_const))
  have hfn_eq : (fun z : Z => fltConeApproxPt P z.1 z.2.1 z.2.2.1 z.2.2.2 j) =
      firstNatVal S (ratConeSeq d) (0, fltR0 P) := funext fun z =>
    firstNatVal_eq_find S (ratConeSeq d) (0, fltR0 P)
      (fun k => ratConeSeq d k ∈ fltCone P z.1 z.2.1 ∧
        fltConeDistSq P z.2.2.1 z.2.2.2 (ratConeSeq d k) ≤
          fltConeInfD P z.1 z.2.1 z.2.2.1 z.2.2.2 + ((j : ℝ) + 1)⁻¹)
      z (fun k => by simp only [S, Set.mem_inter_iff, Set.mem_ofPred_eq])
  rw [hfn_eq]
  exact measurable_firstNat S hS_meas (ratConeSeq d) (0, fltR0 P)

/-- Joint measurability of `fltConeProj P` in `(m, A, u, y)` (`main.tex` lines 1978–1984)! -/
lemma measurable_fltConeProj_joint (P : StageParams d) :
    Measurable (fun z : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ ×
        EuclideanSpace ℝ (Fin d) × (EuclideanSpace ℝ (Fin d) × ℝ) =>
      fltConeProj P z.1 z.2.1 z.2.2.1 z.2.2.2) := by
  let Z := EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ ×
    EuclideanSpace ℝ (Fin d) × (EuclideanSpace ℝ (Fin d) × ℝ)
  have hm : Measurable (fun z : Z => z.1) := measurable_fst
  have hA : Measurable (fun z : Z => z.2.1) := measurable_fst.comp measurable_snd
  have hu : Measurable (fun z : Z => z.2.2.1) := measurable_fst.comp (measurable_snd.comp measurable_snd)
  have hP0_meas : Measurable (fun z : Z => scaledP P z.1 z.2.1 (1 / 2) 0) :=
    meas_comp_eq_pf (measurable_scaledP_joint P (1 / 2)) (hm.prodMk (hA.prodMk measurable_const)) (fun _ => rfl)
  have hCond_meas : MeasurableSet {z : Z | scaledP P z.1 z.2.1 (1 / 2) 0 < 1 ∧ IsUnitOrZero z.2.2.1} := by
    have h1 : MeasurableSet {z : Z | scaledP P z.1 z.2.1 (1 / 2) 0 < 1} := measurableSet_lt hP0_meas measurable_const
    have h2 : MeasurableSet {z : Z | IsUnitOrZero z.2.2.1} := by
      have heq : {z : Z | IsUnitOrZero z.2.2.1} = {z : Z | z.2.2.1 = 0} ∪ {z : Z | ‖z.2.2.1‖ = 1} := rfl
      rw [heq]; exact (hu (measurableSet_singleton 0)).union ((hu.norm) (measurableSet_singleton 1))
    exact h1.inter h2
  let approx : ℕ → Z → EuclideanSpace ℝ (Fin d) × ℝ := fun j =>
    ({z : Z | scaledP P z.1 z.2.1 (1 / 2) 0 < 1 ∧ IsUnitOrZero z.2.2.1}).piecewise
      (fun z : Z => fltConeApproxPt P z.1 z.2.1 z.2.2.1 z.2.2.2 j)
      (fun _ : Z => (0, fltR0 P))
  have happrox_meas : ∀ j : ℕ, Measurable (approx j) := fun j =>
    Measurable.piecewise hCond_meas (measurable_fltConeApproxPt_joint P j) measurable_const
  have hlim : ∀ z : Z, Tendsto (fun j => approx j z) atTop (nhds (fltConeProj P z.1 z.2.1 z.2.2.1 z.2.2.2)) := fun z => by
    by_cases hcond : scaledP P z.1 z.2.1 (1 / 2) 0 < 1 ∧ IsUnitOrZero z.2.2.1
    · have hz_mem : z ∈ {z' : Z | scaledP P z'.1 z'.2.1 (1 / 2) 0 < 1 ∧ IsUnitOrZero z'.2.2.1} := hcond
      have heq : (fun j => approx j z) = fltConeApproxPt P z.1 z.2.1 z.2.2.1 z.2.2.2 :=
        funext fun j => Set.piecewise_eq_of_mem _ _ _ hz_mem
      rw [heq]
      exact tendsto_fltConeProj_approx P z.1 z.2.1 z.2.2.1 z.2.2.2 hcond.1 hcond.2
    · have hz_nmem : z ∉ {z' : Z | scaledP P z'.1 z'.2.1 (1 / 2) 0 < 1 ∧ IsUnitOrZero z'.2.2.1} := hcond
      have hconst : ∀ j, approx j z = (0, fltR0 P) := fun j => Set.piecewise_eq_of_notMem _ _ _ hz_nmem
      have hproj : fltConeProj P z.1 z.2.1 z.2.2.1 z.2.2.2 = (0, fltR0 P) := by
        unfold fltConeProj; split_ifs; exact absurd ‹_› hcond; rfl
      simp_rw [hconst, hproj]; exact tendsto_const_nhds
  exact measurable_of_tendsto_metrizable happrox_meas (tendsto_pi_nhds.mpr hlim)

end ConeApproxHelpers

/-- Joint measurability of `fltFeasProj P` in `(m, A, u, x)`! -/
lemma measurable_fltFeasProj_joint (P : StageParams d) :
    Measurable (fun z : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ ×
        EuclideanSpace ℝ (Fin d) × FltState d =>
      fltFeasProj P z.1 z.2.1 z.2.2.1 z.2.2.2) := by
  let Z := EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) × FltState d
  have hm : Measurable (fun z : Z => z.1) := measurable_fst
  have hA : Measurable (fun z : Z => z.2.1) := measurable_fst.comp measurable_snd
  have hu : Measurable (fun z : Z => z.2.2.1) := measurable_fst.comp (measurable_snd.comp measurable_snd)
  have hx : Measurable (fun z : Z => z.2.2.2) := measurable_snd.comp (measurable_snd.comp measurable_snd)
  have hpr_in : Measurable (fun z : Z => (z.2.2.2.1, z.2.2.2.2.1)) :=
    (measurable_fst.comp hx).prodMk (measurable_fst.comp (measurable_snd.comp hx))
  have hpr : Measurable (fun z : Z => fltConeProj P z.1 z.2.1 z.2.2.1 (z.2.2.2.1, z.2.2.2.2.1)) :=
    meas_comp_eq_pf (measurable_fltConeProj_joint P) (hm.prodMk (hA.prodMk (hu.prodMk hpr_in))) (fun _ => rfl)
  have hq : Measurable (fun z : Z => max (0 : ℝ) (min 2 z.2.2.2.2.2)) :=
    measurable_const.max (measurable_const.min (measurable_snd.comp (measurable_snd.comp hx)))
  exact (measurable_fst.comp hpr).prodMk ((measurable_snd.comp hpr).prodMk hq)

end MeasurableConeProj

end ML2BCO
