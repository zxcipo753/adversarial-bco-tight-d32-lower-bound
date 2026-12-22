module

public import ML2BCOLean.PerspectiveFilterDet

/-!
# Section 8.3: Stochastic Perspective Filter (`filterReadKernel`, `filterLevelKernel`, `filterKernel`)

Formalizes Section 8.3 (`sec:solve`, `main.tex` lines 1780–1953):
1. **Clipped 1-play read estimator** (`eq:readbounds`, `eq:operator`):
   - At `w ∈ E`, 1 play at `X = m + A(R w + W/2)` with truncation `‖W‖ ≤ 2 √d L`, `|⟨u, W⟩| ≤ L`, `|⟨dirUnit w, W⟩| ≤ L`,
   - Uniform bounds `|ψ̃ - 2| ≤ H_c`, `‖m̃‖ ≤ 60 R √d L² / h`, `|⟨u, m̃⟩|, |⟨dirUnit w, m̃⟩| ≤ 40 R L² / h`,
   - Exponentially tiny bias, `‖F̂‖_{s,*}² ≤ V_s = d R² L^{100} / h²`, and expected active play cost `≤ h ψ(w) + f_r - f₀ + δ`.
2. **Single-level projected SMD (`filterLevelPadKernel P`)**:
   - Step size `η_j = 2^{-j} / (L⁴ V_s)`, `n_j = ⌈L² / (ω η_j)⌉`, early exit when `‖x_i - x₀‖_s > B_*`,
   - Precision `E[‖v_j - v‖²] ≤ 2^{-j}` via `iterKernel_martingale_tail_le`,
   - Summation-by-parts run cost `E[activeCost] ≤ C n_j h L` via `eq:radial`.
3. **Randomized telescoping levels (`filterKernel P`)**:
   - Fair-coin geometric level selection `k ∈ {1, ..., j₁ - j₀}` with `p_k = 2^{-k}` (`k < m`) / `2^{-(m-1)}` (`k = m`),
   - Ball projection onto radius `5000` -> **`filterKernel_spec`** (`eq:estimate`):
     `‖v̂‖ ≤ 5000`, `‖E[v̂] - v‖ ≤ 10⁻¹³ / K`, `E[‖v̂ - v‖²] ≤ 10⁻¹³ / K`,
     expected active cost `≤ C K d R² L^{112} / h`, and polynomial total play budget!
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology Set
open scoped BigOperators RealInnerProductSpace ENNReal NNReal MatrixOrder Matrix

namespace ML2BCO

/-! ### Part 1: Filter Input Type, Scale Constants, and Clipped 1-Play Read Estimator (`eq:readbounds`, `eq:operator`) -/

section FilterRead

variable {d : ℕ}

/-- Bundled filter input `(m, A, f_r, u, a)` where `(m, A)` is the frame, `f_r` is the reference estimate,
`u` represents the 1D subspace `U`, and `a` is the force estimate. -/
abbrev FltIn (d : ℕ) :=
  EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × ℝ ×
    EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)

/-- Observable validity predicate on `FltIn d` (`main.tex` line 1971 & 1978):
`P_{1/2}(0) < 1`, `IsUnitOrZero u`, `‖a‖ ≤ 1000`, `|f_r| ≤ 3`. -/
def FltInValid (P : StageParams d) (inp : FltIn d) : Prop :=
  scaledP P inp.1 inp.2.1 (1 / 2) 0 < 1 ∧ IsUnitOrZero inp.2.2.2.1 ∧
    ‖inp.2.2.2.2‖ ≤ fltMa ∧ |inp.2.2.1| ≤ 3

lemma measurableSet_fltInValid (P : StageParams d) :
    MeasurableSet {inp : FltIn d | FltInValid P inp} := by
  have hm : Measurable (fun inp : FltIn d => inp.1) := measurable_fst
  have hA : Measurable (fun inp : FltIn d => inp.2.1) := measurable_fst.comp measurable_snd
  have hfr : Measurable (fun inp : FltIn d => inp.2.2.1) := measurable_fst.comp (measurable_snd.comp measurable_snd)
  have hu : Measurable (fun inp : FltIn d => inp.2.2.2.1) :=
    measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))
  have ha : Measurable (fun inp : FltIn d => inp.2.2.2.2) :=
    measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))
  have hP0 : Measurable (fun inp : FltIn d => scaledP P inp.1 inp.2.1 (1 / 2) 0) :=
    meas_comp_eq_pf (measurable_scaledP_joint P (1 / 2)) (hm.prodMk (hA.prodMk measurable_const)) (fun _ => rfl)
  have h1 : MeasurableSet {inp : FltIn d | scaledP P inp.1 inp.2.1 (1 / 2) 0 < 1} :=
    measurableSet_lt hP0 measurable_const
  have h2 : MeasurableSet {inp : FltIn d | IsUnitOrZero inp.2.2.2.1} := by
    have heq : {inp : FltIn d | IsUnitOrZero inp.2.2.2.1} =
        {inp | inp.2.2.2.1 = 0} ∪ {inp | ‖inp.2.2.2.1‖ = 1} := rfl
    rw [heq]; exact (hu (measurableSet_singleton 0)).union (hu.norm (measurableSet_singleton 1))
  have h3 : MeasurableSet {inp : FltIn d | ‖inp.2.2.2.2‖ ≤ fltMa} := measurableSet_le ha.norm measurable_const
  have h4 : MeasurableSet {inp : FltIn d | |inp.2.2.1| ≤ 3} :=
    measurableSet_le (continuous_abs.measurable.comp hfr) measurable_const
  exact h1.inter (h2.inter (h3.inter h4))

/-- Dual-norm variance cap `V_s = d R² L^{100} / h²` (`main.tex` line 1841). -/
noncomputable def fltVs (P : StageParams d) : ℝ :=
  (d : ℝ) * P.R ^ 2 * P.L ^ 100 / P.h ^ 2

/-- Level-`j` step size `η_j = 2^{-j} / (L⁴ V_s)` (`main.tex` line 1848). -/
noncomputable def fltEta (P : StageParams d) (j : ℕ) : ℝ :=
  ((2 : ℝ)⁻¹ ^ j) / (P.L ^ 4 * fltVs P)

/-- Level-`j` iteration count `n_j = ⌈L² / (ω η_j)⌉` (`main.tex` line 1848). -/
noncomputable def fltSteps (P : StageParams d) (j : ℕ) : ℕ :=
  Nat.ceil (P.L ^ 2 / (fltOmega * fltEta P j))

/-- Base telescoping level `j₀ = max 1 ⌈log(K L⁴) / log 2⌉` (`main.tex` line 1931). -/
noncomputable def fltJ0 (P : StageParams d) : ℕ :=
  max 1 (Nat.ceil (Real.log ((P.K : ℝ) * P.L ^ 4) / Real.log 2))

/-- Maximum telescoping level `j₁ = 2 j₀ + 2` (`main.tex` line 1931). -/
noncomputable def fltJ1 (P : StageParams d) : ℕ :=
  2 * fltJ0 P + 2

lemma fltVs_pos (P : StageParams d) : 0 < fltVs P := by
  unfold fltVs; have := P.d_pos; have := P.R_pos; have := P.L_pos; have := P.h_pos; positivity

lemma fltEta_pos (P : StageParams d) (j : ℕ) : 0 < fltEta P j := by
  unfold fltEta; have := P.L_pos; have := fltVs_pos P; positivity

lemma fltSteps_pos (P : StageParams d) (j : ℕ) : 0 < fltSteps P j :=
  Nat.ceil_pos.mpr (div_pos (sq_pos_of_pos P.L_pos) (mul_pos fltOmega_pos (fltEta_pos P j)))

lemma fltSteps_mono (P : StageParams d) {j₁ j₂ : ℕ} (h : j₁ ≤ j₂) : fltSteps P j₁ ≤ fltSteps P j₂ := by
  refine Nat.ceil_mono (div_le_div_of_nonneg_left (sq_nonneg P.L) (mul_pos fltOmega_pos (fltEta_pos P j₂)) ?_)
  refine mul_le_mul_of_nonneg_left ?_ fltOmega_pos.le
  unfold fltEta
  refine div_le_div_of_nonneg_right ?_ (by positivity [P.L_pos, fltVs_pos P])
  exact pow_le_pow_of_le_one (by norm_num) (by norm_num) h

lemma fltSteps_mul_omega_eta_ge (P : StageParams d) (j : ℕ) :
    P.L ^ 2 ≤ (fltSteps P j : ℝ) * (fltOmega * fltEta P j) :=
  (div_le_iff₀ (mul_pos fltOmega_pos (fltEta_pos P j))).mp (Nat.le_ceil _)

lemma fltSteps_le (P : StageParams d) (j : ℕ) :
    (fltSteps P j : ℝ) ≤ 2 * P.L ^ 2 / (fltOmega * fltEta P j) := by
  have h1 : (fltSteps P j : ℝ) ≤ P.L ^ 2 / (fltOmega * fltEta P j) + 1 :=
    (Nat.ceil_lt_add_one (by positivity [fltOmega_pos, fltEta_pos P j])).le
  have hge1 : 1 ≤ P.L ^ 2 / (fltOmega * fltEta P j) := by
    rw [one_le_div (mul_pos fltOmega_pos (fltEta_pos P j))]
    have hω1 : fltOmega ≤ 1 := by unfold fltOmega; norm_num
    have hη1 : fltEta P j ≤ 1 := by
      unfold fltEta fltVs
      have h2j : ((2 : ℝ)⁻¹) ^ j ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
      have hVs1 : 1 ≤ (d : ℝ) * P.R ^ 2 * P.L ^ 100 / P.h ^ 2 := by
        rw [one_le_div (sq_pos_of_pos P.h_pos)]
        have hd1 := P.d_ge_one
        have hR1 : 1 ≤ P.R ^ 2 := by unfold StageParams.R; rw [Real.sq_sqrt P.d_pos.le]; exact hd1
        have hL1 : 1 ≤ P.L ^ 100 := one_le_pow₀ P.L_ge_one
        have hh2 : P.h ^ 2 ≤ 1 := by nlinarith [P.h_pos, P.h_le_cent]
        have hdR : 1 ≤ (d : ℝ) * P.R ^ 2 := by nlinarith
        have hprod : 1 ≤ (d : ℝ) * P.R ^ 2 * P.L ^ 100 := by nlinarith
        linarith
      have hden : 1 ≤ P.L ^ 4 * ((d : ℝ) * P.R ^ 2 * P.L ^ 100 / P.h ^ 2) := by
        have hL4 : 1 ≤ P.L ^ 4 := one_le_pow₀ P.L_ge_one
        nlinarith
      rw [div_le_one (by linarith)]; linarith
    have hL2 : 1 ≤ P.L ^ 2 := one_le_pow₀ P.L_ge_one
    nlinarith [fltOmega_pos, fltEta_pos P j]
  linarith [show 2 * P.L ^ 2 / (fltOmega * fltEta P j) =
    P.L ^ 2 / (fltOmega * fltEta P j) + P.L ^ 2 / (fltOmega * fltEta P j) by ring]

lemma fltJ0_bounds (P : StageParams d) (hL500 : 500000 ≤ P.L) :
    (P.K : ℝ) * P.L ^ 4 ≤ (2 : ℝ) ^ fltJ0 P ∧
    (2 : ℝ) ^ fltJ0 P ≤ 2 * (P.K : ℝ) * P.L ^ 4 ∧
    (fltJ0 P : ℝ) ≤ 4 * P.L := by
  have hKL_ge2 : 2 ≤ (P.K : ℝ) * P.L ^ 4 := by
    have hK1 := stageK_ge_one P
    have hL4 : 2 ≤ P.L ^ 4 := by nlinarith [le_self_pow₀ P.L_ge_one (show (4 : ℕ) ≠ 0 by norm_num)]
    nlinarith
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlog2_half : (1 / 2 : ℝ) ≤ Real.log 2 := by
    rw [Real.le_log_iff_exp_le (by norm_num)]
    have he1 : Real.exp 1 ≤ 3 := by linarith [Real.exp_one_lt_d9]
    have hsq : (Real.exp (1 / 2)) ^ 2 = Real.exp 1 := by rw [sq, ← Real.exp_add]; norm_num
    nlinarith [Real.exp_pos (1 / 2 : ℝ)]
  have hceil_ge1 : 1 ≤ Nat.ceil (Real.log ((P.K : ℝ) * P.L ^ 4) / Real.log 2) :=
    Nat.one_le_iff_ne_zero.mpr (Nat.ceil_pos.mpr (div_pos (Real.log_pos (by linarith)) hlog2_pos)).ne'
  have hj0_eq : fltJ0 P = Nat.ceil (Real.log ((P.K : ℝ) * P.L ^ 4) / Real.log 2) := by
    unfold fltJ0; omega
  have h1 : (P.K : ℝ) * P.L ^ 4 ≤ (2 : ℝ) ^ fltJ0 P := by
    rw [hj0_eq]
    have hle : Real.log ((P.K : ℝ) * P.L ^ 4) ≤
        ((Nat.ceil (Real.log ((P.K : ℝ) * P.L ^ 4) / Real.log 2) : ℕ) : ℝ) * Real.log 2 :=
      (div_le_iff₀ hlog2_pos).mp (Nat.le_ceil _)
    rw [← Real.log_pow] at hle
    exact (Real.log_le_log_iff (by positivity [stageK_pos P, P.L_pos]) (pow_pos (by norm_num) _)).mp hle
  have h2 : (2 : ℝ) ^ fltJ0 P ≤ 2 * (P.K : ℝ) * P.L ^ 4 := by
    have hlt : (fltJ0 P : ℝ) < Real.log ((P.K : ℝ) * P.L ^ 4) / Real.log 2 + 1 := by
      rw [hj0_eq]; exact Nat.ceil_lt_add_one (div_nonneg (Real.log_nonneg (by linarith)) hlog2_pos.le)
    have hlog_le : Real.log ((2 : ℝ) ^ fltJ0 P) ≤ Real.log (2 * ((P.K : ℝ) * P.L ^ 4)) := by
      rw [Real.log_pow, Real.log_mul (by norm_num) (by positivity [stageK_pos P, P.L_pos])]
      have hmul := mul_le_mul_of_nonneg_right hlt.le hlog2_pos.le
      rw [add_mul, div_mul_cancel₀ _ hlog2_pos.ne', one_mul] at hmul; linarith
    have h := (Real.log_le_log_iff (pow_pos (by norm_num) _) (by positivity [stageK_pos P, P.L_pos])).mp hlog_le
    linarith [show 2 * ((P.K : ℝ) * P.L ^ 4) = 2 * (P.K : ℝ) * P.L ^ 4 by ring]
  have h3 : (fltJ0 P : ℝ) ≤ 4 * P.L := by
    have ⟨_, hd_exp, hL202, _⟩ := stageL_exp_dom P hL500
    have hKL_exp : (P.K : ℝ) * P.L ^ 4 ≤ Real.exp (1.5 * P.L) := by
      have hK_le := stageK_le_two_sqrt_d_L6 P
      have hsqd : Real.sqrt (d : ℝ) ≤ (d : ℝ) := Real.sqrt_le_iff.mpr ⟨by positivity, by nlinarith [P.d_ge_one]⟩
      have h2L10 : 2 * P.L ^ 10 ≤ Real.exp (0.5 * P.L) := by
        have hlogL : Real.log P.L ≤ P.L / 250 := by
          have ha : P.L / 1000 ≤ Real.exp (P.L / 1000) := by linarith [Real.add_one_le_exp (P.L / 1000)]
          have hb : Real.log (P.L / 1000) ≤ P.L / 1000 := (Real.log_le_iff_le_exp (by positivity)).mpr ha
          rw [Real.log_div P.L_pos.ne' (by norm_num)] at hb
          have hc : Real.log 1000 ≤ 1000 := by linarith [Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 1000)]
          linarith
        have h2e : (2 : ℝ) ≤ Real.exp (0.1 * P.L) := by linarith [Real.add_one_le_exp (0.1 * P.L)]
        have h10 : P.L ^ 10 ≤ Real.exp (0.4 * P.L) := by
          have heq : P.L ^ 10 = Real.exp (((10 : ℕ) : ℝ) * Real.log P.L) := by
            rw [Real.exp_nat_mul, Real.exp_log P.L_pos]
          rw [heq]; exact Real.exp_le_exp.mpr (by push_cast; linarith)
        calc 2 * P.L ^ 10 ≤ Real.exp (0.1 * P.L) * Real.exp (0.4 * P.L) := mul_le_mul h2e h10 (by positivity) (by positivity)
          _ = Real.exp (0.5 * P.L) := by rw [← Real.exp_add]; congr 1; ring
      calc (P.K : ℝ) * P.L ^ 4 ≤ (2 * Real.sqrt (d : ℝ) * P.L ^ 6) * P.L ^ 4 := mul_le_mul_of_nonneg_right hK_le (by positivity)
        _ = (2 * P.L ^ 10) * Real.sqrt (d : ℝ) := by ring
        _ ≤ Real.exp (0.5 * P.L) * Real.exp P.L := mul_le_mul h2L10 (le_trans hsqd hd_exp) (Real.sqrt_nonneg _) (Real.exp_pos _).le
        _ = Real.exp (1.5 * P.L) := by rw [← Real.exp_add]; congr 1; ring
    have hlog_le : Real.log ((P.K : ℝ) * P.L ^ 4) ≤ 1.5 * P.L :=
      (Real.log_le_iff_le_exp (by positivity [stageK_pos P, P.L_pos])).mpr hKL_exp
    have hdiv : Real.log ((P.K : ℝ) * P.L ^ 4) / Real.log 2 ≤ 3 * P.L := by
      rw [div_le_iff₀ hlog2_pos]; nlinarith [hlog2_half, hlog_le]
    have hlt : (fltJ0 P : ℝ) < Real.log ((P.K : ℝ) * P.L ^ 4) / Real.log 2 + 1 := by
      rw [hj0_eq]; exact Nat.ceil_lt_add_one (div_nonneg (Real.log_nonneg (by linarith)) hlog2_pos.le)
    linarith
  exact ⟨h1, h2, h3⟩

/-- Truncation predicate on standard Gaussian `W` for a read at direction `u` and point `w` (`main.tex` lines 1793–1795). -/
def fltKeep (P : StageParams d) (u w W : EuclideanSpace ℝ (Fin d)) : Prop :=
  ‖W‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L ∧ |inner ℝ u W| ≤ P.L ∧ |inner ℝ (dirUnit w) W| ≤ P.L

section ClassicalReads
open Classical

/-- Clipped single-read estimator `ψ̃` for `ψ(w)` (`main.tex` lines 1790–1797). -/
noncomputable def fltReadPsi (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ) (u w W : EuclideanSpace ℝ (Fin d)) (b : Bool) : ℝ :=
  let raw :=
    (scaledP P m A (1 / 2) w - f_r) / P.h +
      if fltKeep P u w W then
        let x := m + matApply A (P.R • w + (1 / 2 : ℝ) • W)
        min (8 * P.L) (radScale P.G x) * (if b then (1 : ℝ) else 0) / P.h
      else 0
  max (2 - fltHc P) (min (2 + fltHc P) raw)

/-- Clipped single-read estimator `m̃` for `∇ ψ(w)` (`main.tex` lines 1790–1798). -/
noncomputable def fltReadGrad (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (u w W : EuclideanSpace ℝ (Fin d)) (b : Bool) :
    EuclideanSpace ℝ (Fin d) :=
  let known := (P.h)⁻¹ • scaledPGrad P m A (1 / 2) w
  let unk :=
    if fltKeep P u w W then
      let x := m + matApply A (P.R • w + (1 / 2 : ℝ) • W)
      ((2 * P.R * min (8 * P.L) (radScale P.G x) * (if b then (1 : ℝ) else 0)) / P.h) • W
    else 0
  known + unk

end ClassicalReads

/-- Stochastic saddle operator `F̂(p, r, q)` evaluated with a read `(ψ̃, m̃)` (`eq:operator`, `main.tex` line 1810). -/
noncomputable def fltStochOp (P : StageParams d) (u a : EuclideanSpace ℝ (Fin d))
    (x : FltState d) (ψt : ℝ) (mt : EuclideanSpace ℝ (Fin d)) : FltState d :=
  let p := x.1; let r := x.2.1; let q := x.2.2; let w := r⁻¹ • p
  (projPerp u (p - a) + fltRhoU P • projU u p + q • mt,
   fltOmega * r + fltB + q * (ψt - 2 - inner ℝ mt w) - fltPen (fltMp P) q,
   -r * (ψt - 2 - fltPen' (fltMp P) q))

/-- Unconditional deterministic bound `|fltReadPsi - 2| ≤ H_c` (`eq:readbounds` 1). -/
lemma fltReadPsi_sub_two_le (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ) (u w W : EuclideanSpace ℝ (Fin d)) (b : Bool) :
    |fltReadPsi P m A f_r u w W b - 2| ≤ fltHc P := by
  classical
  unfold fltReadPsi
  have hHc := fltHc_pos P
  set raw : ℝ := (scaledP P m A (1 / 2) w - f_r) / P.h +
    if fltKeep P u w W then
      min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * (if b then (1 : ℝ) else 0) / P.h
    else 0
  rw [abs_le]; constructor
  · linarith [le_max_left (2 - fltHc P) (min (2 + fltHc P) raw)]
  · have h1 : max (2 - fltHc P) (min (2 + fltHc P) raw) ≤ 2 + fltHc P := max_le (by linarith) (min_le_left _ _)
    linarith

/-- Auxiliary helper bounding `fltDualNormSq P u Fhat ≤ fltVs P` from the component bounds of `fltRead_bounds_and_dualNorm`. -/
private lemma fltRead_dualNorm_aux {d : ℕ} (P : StageParams d) (hL500 : 500000 ≤ P.L)
    {u a : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u) (ha : ‖a‖ ≤ fltMa)
    {x : FltState d} {ψt : ℝ} {mt : EuclideanSpace ℝ (Fin d)}
    (hq0 : 0 ≤ x.2.2) (hq2 : x.2.2 ≤ 2)
    (hpp_le : ‖projPerp u x.1‖ ≤ fltBstar)
    (hpu_sq : fltRhoU P * ‖projU u x.1‖ ^ 2 ≤ fltBstar ^ 2)
    (hmt_norm : ‖mt‖ ≤ 60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h)
    (hmt_U : ‖projU u mt‖ ≤ 40 * P.R * P.L ^ 2 / P.h)
    (hFq_le : |(fltStochOp P u a x ψt mt).2.2| ≤ 10 * (fltBstar + 1) * P.L ^ 5 / P.h)
    (hFr_le : |(fltStochOp P u a x ψt mt).2.1| ≤ 100 * P.L ^ 4 * (1 + (P.K : ℝ) * P.R) / P.h) :
    fltDualNormSq P u (fltStochOp P u a x ψt mt) ≤ fltVs P := by
  set Fhat := fltStochOp P u a x ψt mt
  have hd0 := P.d_pos; have hd1 := P.d_ge_one; have hL0 := P.L_pos; have hL1 := P.L_ge_one
  have hR0 := P.R_pos; have hh0 := P.h_pos; have hh1 := P.h_le_cent
  have hsqd0 : 0 < Real.sqrt (d : ℝ) := Real.sqrt_pos.mpr hd0
  have hsqd1 : 1 ≤ Real.sqrt (d : ℝ) := by rw [Real.le_sqrt (by norm_num) hd0.le]; norm_num; exact P.hd
  have hK_le := stageK_le_two_sqrt_d_L6 P
  unfold fltDualNormSq
  have hFp_perp : projPerp u Fhat.1 = projPerp u (x.1 - a) + x.2.2 • projPerp u mt := by
    dsimp [Fhat, fltStochOp]
    rw [projPerp_add, projPerp_add, projPerp_projPerp hu, projPerp_smul, projPerp_smul]
    have : projPerp u (projU u x.1) = 0 := by unfold projPerp; rw [projU_projU hu, sub_self]
    rw [this, smul_zero, add_zero]
  have hFp_U : projU u Fhat.1 = fltRhoU P • projU u x.1 + x.2.2 • projU u mt := by
    dsimp [Fhat, fltStochOp]
    rw [projU_add, projU_add, projU_smul, projU_smul, projU_projU hu]
    have : projU u (projPerp u (x.1 - a)) = 0 := by unfold projPerp; rw [projU_sub, projU_projU hu, sub_self]
    rw [this, zero_add]
  have hL50 : (10 : ℝ) ^ (45 : ℕ) ≤ P.L ^ 50 := by
    have h105 : (10 : ℝ) ^ (5 : ℕ) ≤ P.L := by linarith [hL500]
    have h1 : ((10 : ℝ) ^ (5 : ℕ)) ^ 9 ≤ P.L ^ 9 := pow_le_pow_left₀ (by positivity) h105 9
    have h2 : P.L ^ 9 ≤ P.L ^ 50 := pow_le_pow_right₀ hL1 (by norm_num)
    rw [← pow_mul] at h1
    exact le_trans h1 h2
  have hVs_base : (d : ℝ) * P.R ^ 2 / P.h ^ 2 ≥ 1 := by
    rw [ge_iff_le, one_le_div (sq_pos_of_pos hh0)]
    have hR2 : 1 ≤ P.R ^ 2 := by unfold StageParams.R; rw [Real.sq_sqrt hd0.le]; exact hd1
    have hh2 : P.h ^ 2 ≤ 1 := by nlinarith only [hh0, hh1]
    have hdR : 1 ≤ (d : ℝ) * P.R ^ 2 := by nlinarith only [hd1, hR2]
    linarith only [hh2, hdR]
  have hc1 : ‖projPerp u Fhat.1‖ ^ 2 ≤ fltVs P / 4 := by
    rw [hFp_perp]
    have hpa : ‖projPerp u (x.1 - a)‖ ≤ fltBstar + fltMa := by
      rw [projPerp_sub]; exact le_trans (norm_sub_le _ _) (add_le_add hpp_le (le_trans (norm_projPerp_le hu a) ha))
    have hqm : ‖x.2.2 • projPerp u mt‖ ≤ 120 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hq0]
      calc _ ≤ 2 * ‖mt‖ := mul_le_mul hq2 (norm_projPerp_le hu mt) (norm_nonneg _) (by norm_num)
        _ ≤ 2 * (60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h) := mul_le_mul_of_nonneg_left hmt_norm (by norm_num)
        _ = 120 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h := by ring
    have hsq : ‖projPerp u (x.1 - a) + x.2.2 • projPerp u mt‖ ^ 2 ≤
        2 * (fltBstar + fltMa) ^ 2 + 2 * (120 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h) ^ 2 := by
      have htri := le_trans (norm_add_le _ _) (add_le_add hpa hqm)
      have hsq1 := pow_le_pow_left₀ (norm_nonneg _) htri 2
      nlinarith only [hsq1, sq_nonneg ((fltBstar + fltMa) - 120 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h)]
    have ht1 : 2 * (fltBstar + fltMa) ^ 2 ≤ fltVs P / 8 := by
      have hc : 2 * (fltBstar + fltMa) ^ 2 ≤ (10 : ℝ) ^ (38 : ℕ) := by unfold fltBstar fltMa; norm_num
      have hL100 : 8 * (10 : ℝ) ^ (38 : ℕ) ≤ P.L ^ 100 := by
        have h50 : P.L ^ 50 ≤ P.L ^ 100 := pow_le_pow_right₀ hL1 (by norm_num)
        have h38 : 8 * (10 : ℝ) ^ (38 : ℕ) ≤ (10 : ℝ) ^ (45 : ℕ) := by
          rw [show (45 : ℕ) = 7 + 38 by norm_num, pow_add]
          exact mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
        linarith only [hL50, h50, h38]
      unfold fltVs
      have hmul := mul_le_mul hVs_base hL100 (by positivity) (by positivity)
      have hrew : ((d : ℝ) * P.R ^ 2 / P.h ^ 2) * P.L ^ 100 = (d : ℝ) * P.R ^ 2 * P.L ^ 100 / P.h ^ 2 := by ring
      linarith only [hc, hmul, hrew]
    have ht2 : 2 * (120 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h) ^ 2 ≤ fltVs P / 8 := by
      have hrew : 2 * (120 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h) ^ 2 =
          28800 * P.L ^ 4 * ((d : ℝ) * P.R ^ 2 / P.h ^ 2) := by
        rw [div_pow, mul_pow, mul_pow, mul_pow, Real.sq_sqrt hd0.le]; ring
      rw [hrew]; unfold fltVs
      have hL : 8 * 28800 * P.L ^ 4 ≤ P.L ^ 100 := by
        have h1 : P.L ^ 50 * P.L ^ 4 ≤ P.L ^ 100 := by
          rw [← pow_add]; exact pow_le_pow_right₀ hL1 (by norm_num)
        have h2 : (8 * 28800 : ℝ) ≤ (10 : ℝ) ^ (45 : ℕ) :=
          le_trans (by norm_num : (8 * 28800 : ℝ) ≤ (10 : ℝ) ^ (6 : ℕ)) (pow_le_pow_right₀ (by norm_num) (by norm_num))
        exact le_trans (mul_le_mul_of_nonneg_right (le_trans h2 hL50) (by positivity)) h1
      have hmul := mul_le_mul_of_nonneg_right hL (show 0 ≤ (d : ℝ) * P.R ^ 2 / P.h ^ 2 by positivity)
      have heq : P.L ^ 100 * ((d : ℝ) * P.R ^ 2 / P.h ^ 2) = (d : ℝ) * P.R ^ 2 * P.L ^ 100 / P.h ^ 2 := by ring
      linarith only [hmul, heq]
    linarith only [hsq, ht1, ht2]
  have hc2 : (fltRhoU P)⁻¹ * ‖projU u Fhat.1‖ ^ 2 ≤ fltVs P / 4 := by
    rw [hFp_U]
    have hsq : ‖fltRhoU P • projU u x.1 + x.2.2 • projU u mt‖ ^ 2 ≤
        2 * fltRhoU P ^ 2 * ‖projU u x.1‖ ^ 2 + 8 * ‖projU u mt‖ ^ 2 := by
      have h1 : ‖fltRhoU P • projU u x.1‖ = fltRhoU P * ‖projU u x.1‖ := by
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos (fltRhoU_pos P)]
      have h2 : ‖x.2.2 • projU u mt‖ ≤ 2 * ‖projU u mt‖ := by
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hq0]; exact mul_le_mul_of_nonneg_right hq2 (norm_nonneg _)
      have htri := le_trans (norm_add_le _ _) (add_le_add (le_of_eq h1) h2)
      have h2' := pow_le_pow_left₀ (norm_nonneg _) htri 2
      nlinarith only [h2', sq_nonneg (fltRhoU P * ‖projU u x.1‖ - 2 * ‖projU u mt‖)]
    have hmul := mul_le_mul_of_nonneg_left hsq (inv_pos.mpr (fltRhoU_pos P)).le
    have ht1 : (fltRhoU P)⁻¹ * (2 * fltRhoU P ^ 2 * ‖projU u x.1‖ ^ 2) ≤ fltVs P / 8 := by
      have heq : (fltRhoU P)⁻¹ * (2 * fltRhoU P ^ 2 * ‖projU u x.1‖ ^ 2) = 2 * (fltRhoU P * ‖projU u x.1‖ ^ 2) := by
        field_simp [(fltRhoU_pos P).ne']
      rw [heq]
      have h2B : 2 * fltBstar ^ 2 ≤ (10 : ℝ) ^ (38 : ℕ) := by unfold fltBstar; norm_num
      have hL100 : 8 * (10 : ℝ) ^ (38 : ℕ) ≤ P.L ^ 100 := by
        have h50 : P.L ^ 50 ≤ P.L ^ 100 := pow_le_pow_right₀ hL1 (by norm_num)
        have h38 : 8 * (10 : ℝ) ^ (38 : ℕ) ≤ (10 : ℝ) ^ (45 : ℕ) := by
          rw [show (45 : ℕ) = 7 + 38 by norm_num, pow_add]
          exact mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
        linarith only [hL50, h50, h38]
      unfold fltVs
      have hmul' := mul_le_mul hVs_base hL100 (by positivity) (by positivity)
      have hrew : ((d : ℝ) * P.R ^ 2 / P.h ^ 2) * P.L ^ 100 = (d : ℝ) * P.R ^ 2 * P.L ^ 100 / P.h ^ 2 := by ring
      linarith only [hpu_sq, h2B, hmul', hrew]
    have ht2 : (fltRhoU P)⁻¹ * (8 * ‖projU u mt‖ ^ 2) ≤ fltVs P / 8 := by
      have hρ_inv : (fltRhoU P)⁻¹ ≤ 4 * (10 : ℝ) ^ (22 : ℕ) * (d : ℝ) * P.L ^ 12 := by
        unfold fltRhoU fltOmega
        have hK2 : (P.K : ℝ) ^ 2 ≤ 4 * (d : ℝ) * P.L ^ 12 := by
          have h := pow_le_pow_left₀ (stageK_pos P).le hK_le 2
          rw [mul_pow, mul_pow, Real.sq_sqrt hd0.le] at h
          linarith only [h, show (2 : ℝ) ^ 2 * (d : ℝ) * (P.L ^ 6) ^ 2 = 4 * (d : ℝ) * P.L ^ 12 by ring]
        have hinv : ((10 : ℝ) ^ (-22 : ℤ) / (P.K : ℝ) ^ 2)⁻¹ = (10 : ℝ) ^ (22 : ℕ) * (P.K : ℝ) ^ 2 := by
          rw [show (10 : ℝ) ^ (-22 : ℤ) = ((10 : ℝ) ^ (22 : ℕ))⁻¹ by norm_num, inv_div, div_inv_eq_mul, mul_comm]
        rw [hinv]
        have hmul1 := mul_le_mul_of_nonneg_left hK2 (by positivity : (0 : ℝ) ≤ (10 : ℝ) ^ (22 : ℕ))
        linarith only [hmul1, show (10 : ℝ) ^ (22 : ℕ) * (4 * (d : ℝ) * P.L ^ 12) = 4 * (10 : ℝ) ^ (22 : ℕ) * (d : ℝ) * P.L ^ 12 by ring]
      have hmt2 : 8 * ‖projU u mt‖ ^ 2 ≤ 12800 * P.R ^ 2 * P.L ^ 4 / P.h ^ 2 := by
        have h := pow_le_pow_left₀ (norm_nonneg _) hmt_U 2
        rw [div_pow, mul_pow, mul_pow] at h
        linarith only [h, show 8 * ((40 : ℝ) ^ 2 * P.R ^ 2 * (P.L ^ 2) ^ 2 / P.h ^ 2) = 12800 * P.R ^ 2 * P.L ^ 4 / P.h ^ 2 by ring]
      have hprod := mul_le_mul hρ_inv hmt2 (by positivity) (by positivity)
      have hrew : 4 * (10 : ℝ) ^ (22 : ℕ) * (d : ℝ) * P.L ^ 12 * (12800 * P.R ^ 2 * P.L ^ 4 / P.h ^ 2) =
          (51200 * (10 : ℝ) ^ (22 : ℕ) * P.L ^ 16) * ((d : ℝ) * P.R ^ 2 / P.h ^ 2) := by ring
      rw [hrew] at hprod; unfold fltVs
      have hL : 8 * (51200 * (10 : ℝ) ^ (22 : ℕ) * P.L ^ 16) ≤ P.L ^ 100 := by
        have h1 : P.L ^ 50 * P.L ^ 16 ≤ P.L ^ 100 := by rw [← pow_add]; exact pow_le_pow_right₀ hL1 (by norm_num)
        have h2 : 8 * (51200 * (10 : ℝ) ^ (22 : ℕ)) ≤ (10 : ℝ) ^ (45 : ℕ) := by
          rw [show (45 : ℕ) = 23 + 22 by norm_num, pow_add]
          have hc : 8 * (51200 : ℝ) ≤ (10 : ℝ) ^ (23 : ℕ) :=
            le_trans (by norm_num : 8 * (51200 : ℝ) ≤ (10 : ℝ) ^ (6 : ℕ)) (pow_le_pow_right₀ (by norm_num) (by norm_num))
          have hmul1 := mul_le_mul_of_nonneg_right hc (by positivity : (0 : ℝ) ≤ (10 : ℝ) ^ (22 : ℕ))
          linarith only [hmul1]
        have hmul2 := mul_le_mul_of_nonneg_right (le_trans h2 hL50) (by positivity : (0 : ℝ) ≤ P.L ^ 16)
        linarith only [h1, hmul2]
      have hmul' := mul_le_mul_of_nonneg_right hL (show 0 ≤ (d : ℝ) * P.R ^ 2 / P.h ^ 2 by positivity)
      have heq : P.L ^ 100 * ((d : ℝ) * P.R ^ 2 / P.h ^ 2) = (d : ℝ) * P.R ^ 2 * P.L ^ 100 / P.h ^ 2 := by ring
      linarith only [hprod, hmul', heq]
    linarith only [hmul, ht1, ht2, mul_add (fltRhoU P)⁻¹ (2 * fltRhoU P ^ 2 * ‖projU u x.1‖ ^ 2) (8 * ‖projU u mt‖ ^ 2)]
  have hc3 : Fhat.2.1 ^ 2 ≤ fltVs P / 4 := by
    have hKR : 1 + (P.K : ℝ) * P.R ≤ 3 * Real.sqrt (d : ℝ) * P.R * P.L ^ 6 := by
      have h1 : 1 ≤ Real.sqrt (d : ℝ) * P.R * P.L ^ 6 := by
        have hL6 : 1 ≤ P.L ^ 6 := one_le_pow₀ hL1
        have hR1 : 1 ≤ P.R := hsqd1
        have h12 : 1 ≤ Real.sqrt (d : ℝ) * P.R := by nlinarith only [hsqd1, hR1]
        nlinarith only [h12, hL6]
      have h2 : (P.K : ℝ) * P.R ≤ 2 * Real.sqrt (d : ℝ) * P.R * P.L ^ 6 := by
        have := mul_le_mul_of_nonneg_right hK_le hR0.le; linarith
      linarith only [h1, h2]
    have hFr2 : |Fhat.2.1| ≤ 300 * Real.sqrt (d : ℝ) * P.R * P.L ^ 10 / P.h := by
      calc |Fhat.2.1| ≤ 100 * P.L ^ 4 * (1 + (P.K : ℝ) * P.R) / P.h := hFr_le
        _ ≤ 100 * P.L ^ 4 * (3 * Real.sqrt (d : ℝ) * P.R * P.L ^ 6) / P.h :=
            div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hKR (by positivity)) hh0.le
        _ = 300 * Real.sqrt (d : ℝ) * P.R * P.L ^ 10 / P.h := by ring
    have hsq := pow_le_pow_left₀ (abs_nonneg _) hFr2 2
    rw [sq_abs, div_pow, mul_pow, mul_pow, mul_pow, Real.sq_sqrt hd0.le] at hsq
    have hrew : (300 : ℝ) ^ 2 * (d : ℝ) * P.R ^ 2 * (P.L ^ 10) ^ 2 / P.h ^ 2 =
        90000 * P.L ^ 20 * ((d : ℝ) * P.R ^ 2 / P.h ^ 2) := by ring
    rw [hrew] at hsq; unfold fltVs
    have hL : 4 * (90000 * P.L ^ 20) ≤ P.L ^ 100 := by
      have h1 : P.L ^ 50 * P.L ^ 20 ≤ P.L ^ 100 := by rw [← pow_add]; exact pow_le_pow_right₀ hL1 (by norm_num)
      have h2 : (4 * 90000 : ℝ) ≤ (10 : ℝ) ^ (45 : ℕ) :=
        le_trans (by norm_num : (4 * 90000 : ℝ) ≤ (10 : ℝ) ^ (6 : ℕ)) (pow_le_pow_right₀ (by norm_num) (by norm_num))
      have hmul2 := mul_le_mul_of_nonneg_right (le_trans h2 hL50) (by positivity : (0 : ℝ) ≤ P.L ^ 20)
      linarith only [h1, hmul2]
    have hmul' := mul_le_mul_of_nonneg_right hL (show 0 ≤ (d : ℝ) * P.R ^ 2 / P.h ^ 2 by positivity)
    have heq : P.L ^ 100 * ((d : ℝ) * P.R ^ 2 / P.h ^ 2) = (d : ℝ) * P.R ^ 2 * P.L ^ 100 / P.h ^ 2 := by ring
    linarith only [hsq, hmul', heq]
  have hc4 : (fltSigmaQ P)⁻¹ * Fhat.2.2 ^ 2 ≤ fltVs P / 4 := by
    have hσ_inv : (fltSigmaQ P)⁻¹ ≤ 8 * (d : ℝ) * P.R ^ 2 * P.L ^ 18 := by
      unfold fltSigmaQ; rw [one_div, inv_inv]
      have hK3 := pow_le_pow_left₀ (stageK_pos P).le hK_le 3
      have hsq3 : (Real.sqrt (d : ℝ)) ^ 3 ≤ (d : ℝ) * P.R ^ 2 := by
        have h1 : (Real.sqrt (d : ℝ)) ^ 3 = (d : ℝ) * Real.sqrt (d : ℝ) := by
          rw [pow_succ, Real.sq_sqrt hd0.le]
        have h2 : Real.sqrt (d : ℝ) ≤ P.R ^ 2 := by
          have : P.R = Real.sqrt (d : ℝ) := rfl; rw [this]; nlinarith only [hsqd1]
        rw [h1]; exact mul_le_mul_of_nonneg_left h2 hd0.le
      calc (P.K : ℝ) ^ 3 ≤ (2 * Real.sqrt (d : ℝ) * P.L ^ 6) ^ 3 := hK3
        _ = 8 * (Real.sqrt (d : ℝ)) ^ 3 * P.L ^ 18 := by ring
        _ ≤ 8 * ((d : ℝ) * P.R ^ 2) * P.L ^ 18 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hsq3 (by norm_num)) (by positivity)
        _ = 8 * (d : ℝ) * P.R ^ 2 * P.L ^ 18 := by ring
    have hFq2 : Fhat.2.2 ^ 2 ≤ 400 * (10 : ℝ) ^ (36 : ℕ) * P.L ^ 10 / P.h ^ 2 := by
      have hsq := pow_le_pow_left₀ (abs_nonneg _) hFq_le 2
      rw [sq_abs] at hsq
      have hB2 : (10 * (fltBstar + 1)) ^ 2 ≤ 400 * (10 : ℝ) ^ (36 : ℕ) := by unfold fltBstar; norm_num
      calc Fhat.2.2 ^ 2 ≤ (10 * (fltBstar + 1) * P.L ^ 5 / P.h) ^ 2 := hsq
        _ = (10 * (fltBstar + 1)) ^ 2 * (P.L ^ 10 / P.h ^ 2) := by ring
        _ ≤ (400 * (10 : ℝ) ^ (36 : ℕ)) * (P.L ^ 10 / P.h ^ 2) := mul_le_mul_of_nonneg_right hB2 (by positivity)
        _ = 400 * (10 : ℝ) ^ (36 : ℕ) * P.L ^ 10 / P.h ^ 2 := by ring
    have hprod := mul_le_mul hσ_inv hFq2 (sq_nonneg _) (by positivity)
    have hrew : 8 * (d : ℝ) * P.R ^ 2 * P.L ^ 18 * (400 * (10 : ℝ) ^ (36 : ℕ) * P.L ^ 10 / P.h ^ 2) =
        (3200 * (10 : ℝ) ^ (36 : ℕ) * P.L ^ 28) * ((d : ℝ) * P.R ^ 2 / P.h ^ 2) := by ring
    rw [hrew] at hprod; unfold fltVs
    have hL : 4 * (3200 * (10 : ℝ) ^ (36 : ℕ) * P.L ^ 28) ≤ P.L ^ 100 := by
      have h1 : P.L ^ 50 * P.L ^ 28 ≤ P.L ^ 100 := by rw [← pow_add]; exact pow_le_pow_right₀ hL1 (by norm_num)
      have h2 : 4 * (3200 * (10 : ℝ) ^ (36 : ℕ)) ≤ (10 : ℝ) ^ (45 : ℕ) := by
        rw [show (45 : ℕ) = 9 + 36 by norm_num, pow_add]
        have hmul1 := mul_le_mul_of_nonneg_right (by norm_num : 4 * (3200 : ℝ) ≤ (10 : ℝ) ^ (9 : ℕ))
          (by positivity : (0 : ℝ) ≤ (10 : ℝ) ^ (36 : ℕ))
        linarith only [hmul1]
      have hmul2 := mul_le_mul_of_nonneg_right (le_trans h2 hL50) (by positivity : (0 : ℝ) ≤ P.L ^ 28)
      linarith only [h1, hmul2]
    have hmul' := mul_le_mul_of_nonneg_right hL (show 0 ≤ (d : ℝ) * P.R ^ 2 / P.h ^ 2 by positivity)
    have heq : P.L ^ 100 * ((d : ℝ) * P.R ^ 2 / P.h ^ 2) = (d : ℝ) * P.R ^ 2 * P.L ^ 100 / P.h ^ 2 := by ring
    linarith only [hprod, hmul', heq]
  linarith only [hc1, hc2, hc3, hc4]

/-- Auxiliary helper bounding `‖mt‖`, `‖projU u mt‖`, and `|⟪mt, w⟫|` for `fltRead_bounds_and_dualNorm`. -/
private lemma fltRead_mt_bounds {d : ℕ} (P : StageParams d)
    {m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    {u w : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u)
    (hw_dom : w ∈ filterDom P m A)
    (hPgrad_le : ‖scaledPGrad P m A (1 / 2) w‖ ≤ 20 * P.R * P.L)
    (W : EuclideanSpace ℝ (Fin d)) (b : Bool) :
    let mt := fltReadGrad P m A u w W b
    ‖mt‖ ≤ 60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h ∧
    ‖projU u mt‖ ≤ 40 * P.R * P.L ^ 2 / P.h ∧
    |inner ℝ mt w| ≤ 40 * (P.K : ℝ) * P.R * P.L ^ 2 / P.h := by
  intro mt
  have hd0 := P.d_pos; have hL1 := P.L_ge_one; have hR0 := P.R_pos; have hh0 := P.h_pos
  have hsqd1 : 1 ≤ Real.sqrt (d : ℝ) := by rw [Real.le_sqrt (by norm_num) hd0.le]; norm_num; exact P.hd
  have hmt_norm : ‖mt‖ ≤ 60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h := by
    classical
    dsimp [mt]; unfold fltReadGrad
    have hk_le : ‖(P.h)⁻¹ • scaledPGrad P m A (1 / 2) w‖ ≤ 20 * P.R * P.L / P.h := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hh0), inv_mul_eq_div]
      exact div_le_div_of_nonneg_right hPgrad_le hh0.le
    have hu_le : ‖if fltKeep P u w W then
        ((2 * P.R * min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) *
          (if b then (1 : ℝ) else 0)) / P.h) • W else 0‖ ≤ 32 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h := by
      by_cases hk : fltKeep P u w W
      · simp only [hk, ↓reduceIte, norm_smul, Real.norm_eq_abs]
        have hsc_nn : 0 ≤ 2 * P.R * min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) *
            (if b then (1 : ℝ) else 0) / P.h := by
          have : 0 ≤ min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) :=
            le_min (by positivity) (radScale_pos P.G _).le
          have : 0 ≤ (if b then (1 : ℝ) else 0) := by split_ifs <;> norm_num
          positivity
        rw [abs_of_nonneg hsc_nn]
        have hsc_le : 2 * P.R * min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) *
            (if b then (1 : ℝ) else 0) / P.h ≤ 16 * P.R * P.L / P.h := by
          refine div_le_div_of_nonneg_right ?_ hh0.le
          have hb1 : (if b then (1 : ℝ) else 0) ≤ 1 := by split_ifs <;> norm_num
          have hmin : min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) ≤ 8 * P.L := min_le_left _ _
          have h1 : 2 * P.R * min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) ≤ 16 * P.R * P.L := by
            nlinarith [hR0]
          have hnn : 0 ≤ 2 * P.R * min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) :=
            mul_nonneg (by positivity) (le_min (by positivity) (radScale_pos P.G _).le)
          exact le_trans (mul_le_of_le_one_right hnn hb1) h1
        calc _ ≤ (16 * P.R * P.L / P.h) * (2 * Real.sqrt (d : ℝ) * P.L) := mul_le_mul hsc_le hk.1 (norm_nonneg W) (by positivity)
          _ = 32 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h := by ring
      · simp only [hk, ↓reduceIte, norm_zero]; positivity
    have h1 : 20 * P.R * P.L / P.h ≤ 20 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h := by
      refine div_le_div_of_nonneg_right ?_ hh0.le
      have hsqL : P.L ≤ Real.sqrt (d : ℝ) * P.L ^ 2 := by nlinarith only [hL1, hsqd1]
      have hmul := mul_le_mul_of_nonneg_left hsqL (by positivity : (0 : ℝ) ≤ 20 * P.R)
      linarith only [hmul, show 20 * P.R * (Real.sqrt (d : ℝ) * P.L ^ 2) = 20 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 by ring]
    have hpos : 0 ≤ P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h := by positivity
    have hsum : 20 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h + 32 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h ≤
        60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h := by
      have hrew1 : 20 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h + 32 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h =
          52 * (P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h) := by ring
      have hrew2 : 60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h =
          60 * (P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h) := by ring
      linarith only [hpos, hrew1, hrew2]
    exact le_trans (norm_add_le _ _) (le_trans (add_le_add (le_trans hk_le h1) hu_le) hsum)
  have hmt_U : ‖projU u mt‖ ≤ 40 * P.R * P.L ^ 2 / P.h := by
    classical
    dsimp [mt]; unfold fltReadGrad
    rw [projU_add]
    have hk_le : ‖projU u ((P.h)⁻¹ • scaledPGrad P m A (1 / 2) w)‖ ≤ 20 * P.R * P.L / P.h := by
      refine le_trans (norm_projU_le hu _) ?_
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hh0), inv_mul_eq_div]
      exact div_le_div_of_nonneg_right hPgrad_le hh0.le
    have hu_le : ‖projU u (if fltKeep P u w W then
        ((2 * P.R * min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) *
          (if b then (1 : ℝ) else 0)) / P.h) • W else 0)‖ ≤ 16 * P.R * P.L ^ 2 / P.h := by
      by_cases hk : fltKeep P u w W
      · simp only [hk, ↓reduceIte, projU_smul, norm_smul, Real.norm_eq_abs, norm_projU_eq_abs_inner hu]
        have hsc_nn : 0 ≤ 2 * P.R * min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) *
            (if b then (1 : ℝ) else 0) / P.h := by
          have : 0 ≤ min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) :=
            le_min (by positivity) (radScale_pos P.G _).le
          have : 0 ≤ (if b then (1 : ℝ) else 0) := by split_ifs <;> norm_num
          positivity
        rw [abs_of_nonneg hsc_nn]
        have hsc_le : 2 * P.R * min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) *
            (if b then (1 : ℝ) else 0) / P.h ≤ 16 * P.R * P.L / P.h := by
          refine div_le_div_of_nonneg_right ?_ hh0.le
          have hb1 : (if b then (1 : ℝ) else 0) ≤ 1 := by split_ifs <;> norm_num
          have hmin : min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) ≤ 8 * P.L := min_le_left _ _
          have hnn : 0 ≤ 2 * P.R * min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) :=
            mul_nonneg (by positivity) (le_min (by positivity) (radScale_pos P.G _).le)
          exact le_trans (mul_le_of_le_one_right hnn hb1) (by nlinarith [hR0])
        calc _ ≤ (16 * P.R * P.L / P.h) * P.L := mul_le_mul hsc_le hk.2.1 (abs_nonneg _) (by positivity)
          _ = 16 * P.R * P.L ^ 2 / P.h := by ring
      · simp only [hk, ↓reduceIte, projU_zero, norm_zero]; positivity
    have h1 : 20 * P.R * P.L / P.h ≤ 20 * P.R * P.L ^ 2 / P.h := by
      have hL12 : P.L ≤ P.L ^ 2 := by nlinarith only [hL1]
      exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hL12 (by positivity : (0 : ℝ) ≤ 20 * P.R)) hh0.le
    have hpos : 0 ≤ P.R * P.L ^ 2 / P.h := by positivity
    have hsum : 20 * P.R * P.L ^ 2 / P.h + 16 * P.R * P.L ^ 2 / P.h ≤ 40 * P.R * P.L ^ 2 / P.h := by
      have hrew1 : 20 * P.R * P.L ^ 2 / P.h + 16 * P.R * P.L ^ 2 / P.h = 36 * (P.R * P.L ^ 2 / P.h) := by ring
      have hrew2 : 40 * P.R * P.L ^ 2 / P.h = 40 * (P.R * P.L ^ 2 / P.h) := by ring
      linarith only [hpos, hrew1, hrew2]
    exact le_trans (norm_add_le _ _) (le_trans (add_le_add (le_trans hk_le h1) hu_le) hsum)
  have hmt_w : |inner ℝ mt w| ≤ 40 * (P.K : ℝ) * P.R * P.L ^ 2 / P.h := by
    by_cases hw0 : w = 0
    · rw [hw0, inner_zero_right, abs_zero]; positivity
    · have hw_eq : w = ‖w‖ • dirUnit w := by
        unfold dirUnit; simp only [hw0, ↓reduceIte, smul_smul, mul_inv_cancel₀ (norm_ne_zero_iff.mpr hw0), one_smul]
      have hdir : |inner ℝ mt (dirUnit w)| ≤ 40 * P.R * P.L ^ 2 / P.h := by
        classical
        dsimp [mt]; unfold fltReadGrad; rw [inner_add_left]
        have hk_le : |inner ℝ ((P.h)⁻¹ • scaledPGrad P m A (1 / 2) w) (dirUnit w)| ≤ 20 * P.R * P.L / P.h := by
          have hdu1 : ‖dirUnit w‖ ≤ 1 := (dirUnit_isUnitOrZero w).norm_le_one
          calc _ ≤ ‖(P.h)⁻¹ • scaledPGrad P m A (1 / 2) w‖ * ‖dirUnit w‖ := abs_real_inner_le_norm _ _
            _ ≤ ‖(P.h)⁻¹ • scaledPGrad P m A (1 / 2) w‖ := mul_le_of_le_one_right (norm_nonneg _) hdu1
            _ ≤ 20 * P.R * P.L / P.h := by
                rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hh0), inv_mul_eq_div]
                exact div_le_div_of_nonneg_right hPgrad_le hh0.le
        have hu_le : |inner ℝ (if fltKeep P u w W then
            ((2 * P.R * min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) *
              (if b then (1 : ℝ) else 0)) / P.h) • W else 0) (dirUnit w)| ≤ 16 * P.R * P.L ^ 2 / P.h := by
          by_cases hk : fltKeep P u w W
          · simp only [hk, ↓reduceIte, real_inner_smul_left, abs_mul]
            rw [real_inner_comm (dirUnit w) W]
            have hsc_nn : 0 ≤ 2 * P.R * min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) *
                (if b then (1 : ℝ) else 0) / P.h := by
              have : 0 ≤ min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) :=
                le_min (by positivity) (radScale_pos P.G _).le
              have : 0 ≤ (if b then (1 : ℝ) else 0) := by split_ifs <;> norm_num
              positivity
            rw [abs_of_nonneg hsc_nn]
            have hsc_le : 2 * P.R * min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) *
                (if b then (1 : ℝ) else 0) / P.h ≤ 16 * P.R * P.L / P.h := by
              refine div_le_div_of_nonneg_right ?_ hh0.le
              have hb1 : (if b then (1 : ℝ) else 0) ≤ 1 := by split_ifs <;> norm_num
              have hmin : min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) ≤ 8 * P.L := min_le_left _ _
              have hnn : 0 ≤ 2 * P.R * min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) :=
                mul_nonneg (by positivity) (le_min (by positivity) (radScale_pos P.G _).le)
              exact le_trans (mul_le_of_le_one_right hnn hb1) (by nlinarith [hR0])
            calc _ ≤ (16 * P.R * P.L / P.h) * P.L := mul_le_mul hsc_le hk.2.2 (abs_nonneg _) (by positivity)
              _ = 16 * P.R * P.L ^ 2 / P.h := by ring
          · simp only [hk, ↓reduceIte, inner_zero_left, abs_zero]; positivity
        have h1 : 20 * P.R * P.L / P.h ≤ 20 * P.R * P.L ^ 2 / P.h := by
          have hL12 : P.L ≤ P.L ^ 2 := by nlinarith only [hL1]
          exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hL12 (by positivity : (0 : ℝ) ≤ 20 * P.R)) hh0.le
        have hpos : 0 ≤ P.R * P.L ^ 2 / P.h := by positivity
        have hsum : 20 * P.R * P.L ^ 2 / P.h + 16 * P.R * P.L ^ 2 / P.h ≤ 40 * P.R * P.L ^ 2 / P.h := by
          have hrew1 : 20 * P.R * P.L ^ 2 / P.h + 16 * P.R * P.L ^ 2 / P.h = 36 * (P.R * P.L ^ 2 / P.h) := by ring
          have hrew2 : 40 * P.R * P.L ^ 2 / P.h = 40 * (P.R * P.L ^ 2 / P.h) := by ring
          linarith only [hpos, hrew1, hrew2]
        exact le_trans (abs_add_le _ _) (le_trans (add_le_add (le_trans hk_le h1) hu_le) hsum)
      rw [hw_eq, real_inner_smul_right, abs_mul, abs_of_nonneg (norm_nonneg w)]
      calc ‖w‖ * |inner ℝ mt (dirUnit w)| ≤ (P.K : ℝ) * (40 * P.R * P.L ^ 2 / P.h) :=
            mul_le_mul hw_dom.1 hdir (abs_nonneg _) (stageK_pos P).le
        _ = 40 * (P.K : ℝ) * P.R * P.L ^ 2 / P.h := by ring
  exact ⟨hmt_norm, hmt_U, hmt_w⟩

/-- Uniform `eq:readbounds` + `fltDualNormSq P u F̂ ≤ V_s` on `GoodFrame + GoodRef + w ∈ E`! -/
lemma fltRead_bounds_and_dualNorm :
    ∃ C₀_rb : ℝ, 500000 ≤ C₀_rb ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_rb ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ},
            GoodFrame P f c m A →
            ∀ {f_r : ℝ}, |f_r| ≤ 3 →
            ∀ {u a : EuclideanSpace ℝ (Fin d)}, IsUnitOrZero u → ‖a‖ ≤ fltMa →
            ∀ {x : FltState d}, x ∈ fltFeas P m A →
              fltNormSq P u (x - (0, fltR0 P, 0)) ≤ fltBstar ^ 2 →
              ∀ (W : EuclideanSpace ℝ (Fin d)) (b : Bool),
                let w := x.2.1⁻¹ • x.1
                let ψt := fltReadPsi P m A f_r u w W b
                let mt := fltReadGrad P m A u w W b
                let Fhat := fltStochOp P u a x ψt mt
                |ψt - 2| ≤ fltHc P ∧
                ‖mt‖ ≤ 60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h ∧
                ‖projU u mt‖ ≤ 40 * P.R * P.L ^ 2 / P.h ∧
                |inner ℝ mt w| ≤ 40 * (P.K : ℝ) * P.R * P.L ^ 2 / P.h ∧
                fltDualNormSq P u Fhat ≤ fltVs P ∧
                |Fhat.2.2| ≤ 10 * (fltBstar + 1) * P.L ^ 5 / P.h ∧
                |Fhat.2.1| ≤ 100 * P.L ^ 4 * (1 + (P.K : ℝ) * P.R) / P.h := by
  obtain ⟨C₀_sd, hC_sd5, hsd⟩ := scaled_deriv_bounds_on_sublevel
  refine ⟨C₀_sd, hC_sd5, fun {d} P hC₀ {f} hf {c m} {A} hgf {f_r} hfr {u a} hu ha {x} hx_feas hx_ball W b => ?_⟩
  intro w ψt mt Fhat
  have hL500 : 500000 ≤ P.L := le_trans (le_trans hC_sd5 hC₀) P.L_ge_C0
  have hd0 := P.d_pos; have hd1 := P.d_ge_one; have hL0 := P.L_pos; have hL1 := P.L_ge_one
  have hR0 := P.R_pos; have hh0 := P.h_pos; have hh1 := P.h_le_cent
  have hsqd0 : 0 < Real.sqrt (d : ℝ) := Real.sqrt_pos.mpr hd0
  have hsqd1 : 1 ≤ Real.sqrt (d : ℝ) := by rw [Real.le_sqrt (by norm_num) hd0.le]; norm_num; exact P.hd
  have hR1 : 1 ≤ P.R := hsqd1
  have hK1 : 1 ≤ (P.K : ℝ) := stageK_ge_one P
  have hK_le := stageK_le_two_sqrt_d_L6 P
  have hw_dom : w ∈ filterDom P m A := hx_feas.1.2
  have hP_le8 : scaledP P m A (1 / 2) w ≤ 8 := by linarith [hw_dom.2]
  have hPgrad_le : ‖scaledPGrad P m A (1 / 2) w‖ ≤ 20 * P.R * P.L := by
    have h1 := (hsd P hC₀ hf hgf.opNorm_le (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num) hP_le8).1
    have hdiv : P.R / (1 / 2 : ℝ) = 2 * P.R := by ring
    rw [hdiv] at h1; linarith
  -- Bound `mt`:
  have ⟨hmt_norm, hmt_U, hmt_w⟩ := fltRead_mt_bounds P hu hw_dom hPgrad_le W b
  -- Extract bounds from `fltNormSq P u (x - (0, r₀, 0)) ≤ B_*²`:
  have hpp_le : ‖projPerp u x.1‖ ≤ fltBstar := by
    have hsq : ‖projPerp u x.1‖ ^ 2 ≤ fltBstar ^ 2 := by
      unfold fltNormSq at hx_ball
      change ‖projPerp u (x.1 - 0)‖ ^ 2 + fltRhoU P * ‖projU u (x.1 - 0)‖ ^ 2 +
        (x.2.1 - fltR0 P) ^ 2 + fltSigmaQ P * (x.2.2 - 0) ^ 2 ≤ fltBstar ^ 2 at hx_ball
      simp only [sub_zero] at hx_ball
      linarith [mul_nonneg (fltRhoU_pos P).le (sq_nonneg ‖projU u x.1‖), sq_nonneg (x.2.1 - fltR0 P),
        mul_nonneg (fltSigmaQ_pos P).le (sq_nonneg x.2.2)]
    have := Real.sqrt_le_sqrt hsq
    rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (by unfold fltBstar; positivity)] at this
  have hpu_sq : fltRhoU P * ‖projU u x.1‖ ^ 2 ≤ fltBstar ^ 2 := by
    unfold fltNormSq at hx_ball
    change ‖projPerp u (x.1 - 0)‖ ^ 2 + fltRhoU P * ‖projU u (x.1 - 0)‖ ^ 2 +
      (x.2.1 - fltR0 P) ^ 2 + fltSigmaQ P * (x.2.2 - 0) ^ 2 ≤ fltBstar ^ 2 at hx_ball
    simp only [sub_zero] at hx_ball
    linarith [sq_nonneg ‖projPerp u x.1‖, sq_nonneg (x.2.1 - fltR0 P), mul_nonneg (fltSigmaQ_pos P).le (sq_nonneg x.2.2)]
  have hr_le : x.2.1 ≤ fltBstar + 1 := by
    have hsq : (x.2.1 - fltR0 P) ^ 2 ≤ fltBstar ^ 2 := by
      unfold fltNormSq at hx_ball
      change ‖projPerp u (x.1 - 0)‖ ^ 2 + fltRhoU P * ‖projU u (x.1 - 0)‖ ^ 2 +
        (x.2.1 - fltR0 P) ^ 2 + fltSigmaQ P * (x.2.2 - 0) ^ 2 ≤ fltBstar ^ 2 at hx_ball
      simp only [sub_zero] at hx_ball
      linarith [sq_nonneg ‖projPerp u x.1‖, mul_nonneg (fltRhoU_pos P).le (sq_nonneg ‖projU u x.1‖),
        mul_nonneg (fltSigmaQ_pos P).le (sq_nonneg x.2.2)]
    have h1 := Real.sqrt_le_sqrt hsq
    rw [Real.sqrt_sq_eq_abs, Real.sqrt_sq (by unfold fltBstar; positivity)] at h1
    linarith [(abs_le.mp h1).2, fltR0_le_one P]
  have hr_pos : 0 < x.2.1 := lt_of_lt_of_le (fltR0_pos P) hx_feas.1.1
  have hq0 := hx_feas.2.1; have hq2 := hx_feas.2.2
  have ⟨_, h2mp_le, hmp_le⟩ := fltMp_bounds P hL500
  have hPen_le : 0 ≤ fltPen (fltMp P) x.2.2 ∧ fltPen (fltMp P) x.2.2 ≤ 2 + 4 * fltHc P := by
    unfold fltPen
    refine ⟨by positivity, ?_⟩
    have h1 : x.2.2 ^ 2 / 2 ≤ 2 := by nlinarith
    have h2 : x.2.2 ^ fltMp P ≤ (2 : ℝ) ^ fltMp P := pow_le_pow_left₀ hq0 hq2 _
    linarith
  have hPen'_le : 0 ≤ fltPen' (fltMp P) x.2.2 ∧ fltPen' (fltMp P) x.2.2 ≤ 2 + 8 * P.L * fltHc P := by
    unfold fltPen'
    refine ⟨by positivity, ?_⟩
    have h1 : x.2.2 ^ (fltMp P - 1) ≤ (2 : ℝ) ^ (fltMp P - 1) := pow_le_pow_left₀ hq0 hq2 _
    have h2' : (2 : ℝ) ^ (fltMp P - 1) ≤ 2 * fltHc P := by
      have hm1 : fltMp P = (fltMp P - 1) + 1 := by have := fltMp_ge_two P; omega
      have hpow : (2 : ℝ) ^ fltMp P = 2 * (2 : ℝ) ^ (fltMp P - 1) := by conv_lhs => rw [hm1, pow_succ']
      linarith
    have h3' : (fltMp P : ℝ) * x.2.2 ^ (fltMp P - 1) ≤ (4 * P.L) * (2 * fltHc P) :=
      mul_le_mul hmp_le (le_trans h1 h2') (by positivity) (by positivity)
    linarith [show (4 * P.L) * (2 * fltHc P) = 8 * P.L * fltHc P by ring]
  have hψ_bd := fltReadPsi_sub_two_le P m A f_r u w W b
  -- Bound `|Fhat.2.2| ≤ 10 (B_* + 1) L^5 / h` and `|Fhat.2.1| ≤ 100 L^4 (1 + K R) / h`:
  have hFq_le : |Fhat.2.2| ≤ 10 * (fltBstar + 1) * P.L ^ 5 / P.h := by
    dsimp [Fhat, fltStochOp]
    rw [abs_mul, abs_neg, abs_of_pos hr_pos]
    have hdiff : |ψt - 2 - fltPen' (fltMp P) x.2.2| ≤ 10 * P.L ^ 5 / P.h := by
      have h1 : |ψt - 2 - fltPen' (fltMp P) x.2.2| ≤ fltHc P + (2 + 8 * P.L * fltHc P) := by
        have htri := abs_sub (ψt - 2) (fltPen' (fltMp P) x.2.2)
        rw [abs_of_nonneg hPen'_le.1] at htri; linarith
      unfold fltHc at h1
      have h2_le : 2 ≤ P.L ^ 5 / P.h := by
        rw [le_div_iff₀ hh0]
        have hL5 : 2 ≤ P.L ^ 5 := le_trans (by linarith only [hL500]) (le_self_pow₀ hL1 (by norm_num))
        linarith only [hL5, hh0, hh1]
      have hL4_le : P.L ^ 4 / P.h ≤ P.L ^ 5 / P.h :=
        div_le_div_of_nonneg_right (pow_le_pow_right₀ hL1 (by norm_num)) hh0.le
      have heq : 8 * P.L * (P.L ^ 4 / P.h) = 8 * (P.L ^ 5 / P.h) := by ring
      have h10 : 10 * P.L ^ 5 / P.h = P.L ^ 5 / P.h + P.L ^ 5 / P.h + 8 * (P.L ^ 5 / P.h) := by ring
      linarith only [h1, h2_le, hL4_le, heq, h10]
    calc x.2.1 * |ψt - 2 - fltPen' (fltMp P) x.2.2|
        ≤ (fltBstar + 1) * (10 * P.L ^ 5 / P.h) := mul_le_mul hr_le hdiff (abs_nonneg _) (by unfold fltBstar; positivity)
      _ = 10 * (fltBstar + 1) * P.L ^ 5 / P.h := by ring
  have hFr_le : |Fhat.2.1| ≤ 100 * P.L ^ 4 * (1 + (P.K : ℝ) * P.R) / P.h := by
    dsimp [Fhat, fltStochOp]
    have h1 : |fltOmega * x.2.1| ≤ 1 := by
      rw [abs_of_pos (mul_pos fltOmega_pos hr_pos)]
      have hmul := mul_le_mul_of_nonneg_left hr_le fltOmega_pos.le
      have hnum : fltOmega * (fltBstar + 1) ≤ 1 := by unfold fltOmega fltBstar; norm_num
      exact le_trans hmul hnum
    have h2 : |fltB| ≤ 1 := by unfold fltB; rw [abs_of_pos (by norm_num)]; norm_num
    have h3 : |x.2.2 * (ψt - 2 - inner ℝ mt w)| ≤ 2 * fltHc P + 80 * (P.K : ℝ) * P.R * P.L ^ 2 / P.h := by
      rw [abs_mul, abs_of_nonneg hq0]
      have hsub := le_trans (abs_sub (ψt - 2) (inner ℝ mt w)) (add_le_add hψ_bd hmt_w)
      calc x.2.2 * |ψt - 2 - inner ℝ mt w| ≤ 2 * (fltHc P + 40 * (P.K : ℝ) * P.R * P.L ^ 2 / P.h) :=
            mul_le_mul hq2 hsub (abs_nonneg _) (by norm_num)
        _ = 2 * fltHc P + 80 * (P.K : ℝ) * P.R * P.L ^ 2 / P.h := by ring
    have h4 : |fltPen (fltMp P) x.2.2| ≤ 2 + 4 * fltHc P := by rw [abs_of_nonneg hPen_le.1]; exact hPen_le.2
    have htri : |fltOmega * x.2.1 + fltB + x.2.2 * (ψt - 2 - inner ℝ mt w) - fltPen (fltMp P) x.2.2| ≤
        |fltOmega * x.2.1| + |fltB| + |x.2.2 * (ψt - 2 - inner ℝ mt w)| + |fltPen (fltMp P) x.2.2| := by
      calc _ ≤ |fltOmega * x.2.1 + fltB + x.2.2 * (ψt - 2 - inner ℝ mt w)| + |fltPen (fltMp P) x.2.2| := abs_sub _ _
        _ ≤ (|fltOmega * x.2.1 + fltB| + |x.2.2 * (ψt - 2 - inner ℝ mt w)|) + |fltPen (fltMp P) x.2.2| :=
            add_le_add (abs_add_le _ _) le_rfl
        _ ≤ ((|fltOmega * x.2.1| + |fltB|) + |x.2.2 * (ψt - 2 - inner ℝ mt w)|) + |fltPen (fltMp P) x.2.2| :=
            add_le_add (add_le_add (abs_add_le _ _) le_rfl) le_rfl
        _ = _ := by ring
    have h4le : 4 ≤ P.L ^ 4 / P.h := by
      rw [le_div_iff₀ hh0]
      have hL4 : (4 : ℝ) ≤ P.L ^ 4 := by
        have h := le_self_pow₀ hL1 (show (4 : ℕ) ≠ 0 by norm_num)
        linarith only [hL500, h]
      linarith only [hL4, hh1]
    have hKR : 80 * (P.K : ℝ) * P.R * P.L ^ 2 / P.h ≤ 80 * P.L ^ 4 * ((P.K : ℝ) * P.R) / P.h := by
      refine div_le_div_of_nonneg_right ?_ hh0.le
      have hL24 : P.L ^ 2 ≤ P.L ^ 4 := pow_le_pow_right₀ hL1 (by norm_num)
      have hmul := mul_le_mul_of_nonneg_left hL24 (show 0 ≤ 80 * ((P.K : ℝ) * P.R) by positivity)
      linarith only [hmul, show 80 * ((P.K : ℝ) * P.R) * P.L ^ 2 = 80 * (P.K : ℝ) * P.R * P.L ^ 2 by ring,
        show 80 * ((P.K : ℝ) * P.R) * P.L ^ 4 = 80 * P.L ^ 4 * ((P.K : ℝ) * P.R) by ring]
    unfold fltHc at h3 h4
    have hsum : 4 + 6 * (P.L ^ 4 / P.h) + 80 * P.L ^ 4 * ((P.K : ℝ) * P.R) / P.h ≤
        100 * P.L ^ 4 * (1 + (P.K : ℝ) * P.R) / P.h := by
      have h80 : 80 * P.L ^ 4 * ((P.K : ℝ) * P.R) / P.h = 80 * (P.L ^ 4 * ((P.K : ℝ) * P.R) / P.h) := by ring
      have hrew : 100 * P.L ^ 4 * (1 + (P.K : ℝ) * P.R) / P.h =
          100 * (P.L ^ 4 / P.h) + 100 * (P.L ^ 4 * ((P.K : ℝ) * P.R) / P.h) := by ring
      have hp1 : 0 ≤ P.L ^ 4 / P.h := by positivity
      have hp2 : 0 ≤ P.L ^ 4 * ((P.K : ℝ) * P.R) / P.h := by positivity
      linarith only [h4le, h80, hrew, hp1, hp2]
    linarith only [htri, h1, h2, h3, h4, hKR, hsum]
  -- Finally bound all 4 components of `fltDualNormSq P u Fhat ≤ fltVs P`:
  have hdual_le : fltDualNormSq P u Fhat ≤ fltVs P :=
    fltRead_dualNorm_aux P hL500 hu ha hq0 hq2 hpp_le hpu_sq hmt_norm hmt_U hFq_le hFr_le
  exact ⟨hψ_bd, hmt_norm, hmt_U, hmt_w, hdual_le, hFq_le, hFr_le⟩

/-- Elementary 4th-moment bound `∫ w, ‖w‖⁴ ∂stdGauss d ≤ 100 * d²`. -/
lemma stdGauss_integral_norm_pow4_le (d : ℕ) :
    ∫ w : EuclideanSpace ℝ (Fin d), ‖w‖ ^ 4 ∂stdGauss d ≤ 100 * (d : ℝ) ^ 2 := by
  -- For any coordinate `i : Fin d`, `∫ (w i)⁴ ≤ 100` via `t⁴/24 ≤ exp(t) + exp(-t)`:
  have hcoord4 : ∀ i : Fin d, ∫ w : EuclideanSpace ℝ (Fin d), (w i) ^ 4 ∂stdGauss d ≤ 100 := fun i => by
    let e : EuclideanSpace ℝ (Fin d) := EuclideanSpace.single i (1 : ℝ)
    have he1 : ‖e‖ = 1 := by simp [e]
    have hpt : ∀ w : EuclideanSpace ℝ (Fin d), (w i) ^ 4 ≤
        24 * (Real.exp (inner ℝ e w) + Real.exp (inner ℝ (-e) w)) := fun w => by
      have hi : inner ℝ e w = w i := by simp [e, EuclideanSpace.inner_single_left]
      have hni : inner ℝ (-e) w = -(w i) := by rw [inner_neg_left, hi]
      rw [hi, hni]
      set t := w i
      rcases le_total 0 t with ht | ht
      · have h1 := Real.sum_le_exp_of_nonneg ht 5
        simp [Finset.sum_range_succ, Nat.factorial] at h1
        have hpos : 0 < Real.exp (-t) := Real.exp_pos _
        have ht1 : 0 ≤ t := ht; have ht2 : 0 ≤ t ^ 2 := sq_nonneg t; have ht3 : 0 ≤ t ^ 3 := pow_nonneg ht 3
        linarith
      · have hnt : 0 ≤ -t := neg_nonneg.mpr ht
        have h1 := Real.sum_le_exp_of_nonneg hnt 5
        simp [Finset.sum_range_succ, Nat.factorial] at h1
        have hpos : 0 < Real.exp t := Real.exp_pos _
        have h2 : (-t) ^ 4 = t ^ 4 := by ring
        have ht2 : 0 ≤ (-t) ^ 2 := sq_nonneg _; have ht3 : 0 ≤ (-t) ^ 3 := pow_nonneg hnt 3
        linarith
    have hint_l : Integrable (fun w : EuclideanSpace ℝ (Fin d) => (w i) ^ 4) (stdGauss d) :=
      Integrable.mono' (stdGauss_integrable_norm_pow d 4)
        (((EuclideanSpace.proj i).continuous.pow 4).aestronglyMeasurable)
        (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, abs_of_nonneg (by positivity : 0 ≤ (w i) ^ 4)]
          have h1 : |w i| ≤ ‖w‖ := by simpa [Real.norm_eq_abs] using PiLp.norm_apply_le w i
          have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 4
          rwa [show |w i| ^ 4 = (w i) ^ 4 by rw [show (4 : ℕ) = 2 * 2 by rfl, pow_mul, sq_abs, ← pow_mul]] at h2)
    have hint_r : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        24 * (Real.exp (inner ℝ e w) + Real.exp (inner ℝ (-e) w))) (stdGauss d) :=
      ((stdGauss_integrable_exp_inner e).add (stdGauss_integrable_exp_inner (-e))).const_mul 24
    have hmono := integral_mono hint_l hint_r hpt
    rw [integral_const_mul, integral_add (stdGauss_integrable_exp_inner e) (stdGauss_integrable_exp_inner (-e)),
      stdGauss_integral_exp_inner e, stdGauss_integral_exp_inner (-e), norm_neg, he1] at hmono
    have hehalf : Real.exp (1 ^ 2 / 2) ≤ 2 := by
      have h1 : Real.exp 1 ≤ 3 := by linarith [Real.exp_one_lt_d9]
      have hsq : (Real.exp (1 ^ 2 / 2)) ^ 2 = Real.exp 1 := by rw [sq, ← Real.exp_add]; norm_num
      nlinarith [Real.exp_pos (1 ^ 2 / 2 : ℝ)]
    linarith
  have hpt_all : ∀ w : EuclideanSpace ℝ (Fin d), ‖w‖ ^ 4 ≤ (d : ℝ) * ∑ i : Fin d, (w i) ^ 4 := fun w => by
    have hsq : ‖w‖ ^ 2 = ∑ i : Fin d, (w i) ^ 2 := by
      rw [EuclideanSpace.norm_sq_eq]; refine Finset.sum_congr rfl fun i _ => by rw [Real.norm_eq_abs, sq_abs]
    rw [show ‖w‖ ^ 4 = (‖w‖ ^ 2) ^ 2 by ring, hsq]
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin d))
      (fun _ : Fin d => (1 : ℝ)) (fun i : Fin d => (w i) ^ 2)
    simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at hcs
    calc (∑ i : Fin d, (w i) ^ 2) ^ 2 ≤ (d : ℝ) * ∑ i : Fin d, ((w i) ^ 2) ^ 2 := hcs
      _ = (d : ℝ) * ∑ i : Fin d, (w i) ^ 4 := by congr 1; refine Finset.sum_congr rfl fun _ _ => by ring
  have hint_sum : Integrable (fun w : EuclideanSpace ℝ (Fin d) => (d : ℝ) * ∑ i : Fin d, (w i) ^ 4) (stdGauss d) := by
    refine (integrable_finsetSum Finset.univ fun i _ => ?_).const_mul (d : ℝ)
    exact Integrable.mono' (stdGauss_integrable_norm_pow d 4)
      (((EuclideanSpace.proj i).continuous.pow 4).aestronglyMeasurable)
      (Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_of_nonneg (by positivity : 0 ≤ (w i) ^ 4)]
        have h1 : |w i| ≤ ‖w‖ := by simpa [Real.norm_eq_abs] using PiLp.norm_apply_le w i
        have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 4
        rwa [show |w i| ^ 4 = (w i) ^ 4 by rw [show (4 : ℕ) = 2 * 2 by rfl, pow_mul, sq_abs, ← pow_mul]] at h2)
  have hmono := integral_mono (stdGauss_integrable_norm_pow d 4) hint_sum hpt_all
  rw [integral_const_mul, integral_finsetSum] at hmono
  · have hsum_le : ∑ i : Fin d, ∫ w, (w i) ^ 4 ∂stdGauss d ≤ ∑ _i : Fin d, (100 : ℝ) :=
      Finset.sum_le_sum fun i _ => hcoord4 i
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum_le
    calc ∫ w, ‖w‖ ^ 4 ∂stdGauss d ≤ (d : ℝ) * ∑ i : Fin d, ∫ w, (w i) ^ 4 ∂stdGauss d := hmono
      _ ≤ (d : ℝ) * ((d : ℝ) * 100) := mul_le_mul_of_nonneg_left hsum_le (Nat.cast_nonneg d)
      _ = 100 * (d : ℝ) ^ 2 := by ring
  · intro i _
    exact Integrable.mono' (stdGauss_integrable_norm_pow d 4)
      (((EuclideanSpace.proj i).continuous.pow 4).aestronglyMeasurable)
      (Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_of_nonneg (by positivity : 0 ≤ (w i) ^ 4)]
        have h1 : |w i| ≤ ‖w‖ := by simpa [Real.norm_eq_abs] using PiLp.norm_apply_le w i
        have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 4
        rwa [show |w i| ^ 4 = (w i) ^ 4 by rw [show (4 : ℕ) = 2 * 2 by rfl, pow_mul, sq_abs, ← pow_mul]] at h2)

/-- L2 Cauchy–Schwarz for integrals via AM–GM (`∫ f g ≤ √(∫ f²) * √(∫ g²)`). -/
private lemma integral_mul_le_L2_norm {α : Type*} [MeasurableSpace α] (μ : Measure α)
    {f g : α → ℝ} (hf : Integrable (fun x => (f x) ^ 2) μ) (hg : Integrable (fun x => (g x) ^ 2) μ)
    (hfg : Integrable (fun x => f x * g x) μ) :
    ∫ x, f x * g x ∂μ ≤ Real.sqrt (∫ x, (f x) ^ 2 ∂μ) * Real.sqrt (∫ x, (g x) ^ 2 ∂μ) := by
  have hIf : 0 ≤ ∫ x, (f x) ^ 2 ∂μ := integral_nonneg fun _ => sq_nonneg _
  have hIg : 0 ≤ ∫ x, (g x) ^ 2 ∂μ := integral_nonneg fun _ => sq_nonneg _
  by_cases hA : ∫ x, (f x) ^ 2 ∂μ = 0
  · have hfa : ∀ᵐ x ∂μ, f x = 0 := by
      have h := (integral_eq_zero_iff_of_nonneg_ae (Filter.Eventually.of_forall fun _ => sq_nonneg _) hf).mp hA
      filter_upwards [h] with x hx
      exact sq_eq_zero_iff.mp hx
    have h0 : ∫ x, f x * g x ∂μ = 0 := by
      refine integral_eq_zero_of_ae ?_
      filter_upwards [hfa] with x hx
      change f x * g x = 0; rw [hx, zero_mul]
    rw [h0, hA, Real.sqrt_zero, zero_mul]
  · by_cases hB : ∫ x, (g x) ^ 2 ∂μ = 0
    · have hga : ∀ᵐ x ∂μ, g x = 0 := by
        have h := (integral_eq_zero_iff_of_nonneg_ae (Filter.Eventually.of_forall fun _ => sq_nonneg _) hg).mp hB
        filter_upwards [h] with x hx
        exact sq_eq_zero_iff.mp hx
      have h0 : ∫ x, f x * g x ∂μ = 0 := by
        refine integral_eq_zero_of_ae ?_
        filter_upwards [hga] with x hx
        change f x * g x = 0; rw [hx, mul_zero]
      rw [h0, hB, Real.sqrt_zero, mul_zero]
    · have hAp : 0 < ∫ x, (f x) ^ 2 ∂μ := lt_of_le_of_ne hIf (Ne.symm hA)
      have hBp : 0 < ∫ x, (g x) ^ 2 ∂μ := lt_of_le_of_ne hIg (Ne.symm hB)
      set t : ℝ := Real.sqrt (∫ x, (g x) ^ 2 ∂μ) / Real.sqrt (∫ x, (f x) ^ 2 ∂μ)
      have ht : 0 < t := div_pos (Real.sqrt_pos.mpr hBp) (Real.sqrt_pos.mpr hAp)
      have hpt : ∀ x, f x * g x ≤ (t / 2) * (f x) ^ 2 + (1 / (2 * t)) * (g x) ^ 2 := fun x => by
        have hsq : 0 ≤ (t * f x - g x) ^ 2 / (2 * t) := div_nonneg (sq_nonneg _) (by positivity)
        have heq : (t * f x - g x) ^ 2 / (2 * t) = (t / 2) * (f x) ^ 2 + (1 / (2 * t)) * (g x) ^ 2 - f x * g x := by
          field_simp [ht.ne']; ring
        linarith
      have hmono := integral_mono hfg ((hf.const_mul (t / 2)).add (hg.const_mul (1 / (2 * t)))) hpt
      dsimp only [Pi.add_apply] at hmono
      rw [integral_add (hf.const_mul _) (hg.const_mul _), integral_const_mul, integral_const_mul] at hmono
      have hrew : (t / 2) * (∫ x, (f x) ^ 2 ∂μ) + (1 / (2 * t)) * (∫ x, (g x) ^ 2 ∂μ) =
          Real.sqrt (∫ x, (f x) ^ 2 ∂μ) * Real.sqrt (∫ x, (g x) ^ 2 ∂μ) := by
        have hsf : Real.sqrt (∫ x, (f x) ^ 2 ∂μ) ^ 2 = ∫ x, (f x) ^ 2 ∂μ := Real.sq_sqrt hIf
        have hsg : Real.sqrt (∫ x, (g x) ^ 2 ∂μ) ^ 2 = ∫ x, (g x) ^ 2 ∂μ := Real.sq_sqrt hIg
        have hsfp : Real.sqrt (∫ x, (f x) ^ 2 ∂μ) ≠ 0 := (Real.sqrt_pos.mpr hAp).ne'
        have hsgp : Real.sqrt (∫ x, (g x) ^ 2 ∂μ) ≠ 0 := (Real.sqrt_pos.mpr hBp).ne'
        dsimp [t]; field_simp [hsfp, hsgp]
        nlinarith [hsf, hsg]
      linarith

/-- Auxiliary helper bounding `‖Em - filterPsiGrad P f m A w‖ ≤ 500 * R * √d * exp(-L²/4) / h`. -/
private lemma fltRead_Em_bias_aux {d : ℕ} (P : StageParams d)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    {u w : EuclideanSpace ℝ (Fin d)}
    (hrad_all : ∀ W : EuclideanSpace ℝ (Fin d),
      radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)) ≤ 4 + 2 * ‖W‖ / Real.sqrt (d : ℝ))
    (hrad_keep : ∀ W : EuclideanSpace ℝ (Fin d), fltKeep P u w W →
      radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)) ≤ 8 * P.L)
    (hDrop_meas : MeasurableSet {W : EuclideanSpace ℝ (Fin d) | ¬fltKeep P u w W})
    (hP_Drop : (stdGauss d {W : EuclideanSpace ℝ (Fin d) | ¬fltKeep P u w W}).toReal ≤ 5 * Real.exp (-P.L ^ 2 / 2)) :
    let Em := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) •
        fltReadGrad P m A u w W true +
      (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) •
        fltReadGrad P m A u w W false) ∂stdGauss d
    ‖Em - filterPsiGrad P f m A w‖ ≤ 500 * P.R * Real.sqrt (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h := by
  intro Em
  classical
  have hd0 := P.d_pos; have hR0 := P.R_pos; have hh0 := P.h_pos; have hG0 := P.hG0; have hG1 := P.hG1
  let Drop : Set (EuclideanSpace ℝ (Fin d)) := {W | ¬fltKeep P u w W}
  let U_fn : EuclideanSpace ℝ (Fin d) → ℝ := fun W =>
    radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)) *
      f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))
  have hU_nn : ∀ W, 0 ≤ U_fn W := fun W =>
    mul_nonneg (radScale_pos P.G _).le (hf.2.2 _ (radProj_mem_unitBall hG0 hG1 _)).1
  have hU_le : ∀ W, U_fn W ≤ 4 + 2 * ‖W‖ / Real.sqrt (d : ℝ) := fun W =>
    le_trans (mul_le_of_le_one_right (radScale_pos P.G _).le (hf.2.2 _ (radProj_mem_unitBall hG0 hG1 _)).2) (hrad_all W)
  have hU_int : Integrable U_fn (stdGauss d) := by
    have h1 := (scaledF_integrable P hf m A (1 / 2) w).sub (scaledP_integrable P m A (1 / 2) w)
    exact h1.congr (Filter.Eventually.of_forall fun W => by dsimp [U_fn]; unfold radExt; ring)
  have hUW_int : Integrable (fun W : EuclideanSpace ℝ (Fin d) => U_fn W • W) (stdGauss d) := by
    have hn1 : Integrable (fun W : EuclideanSpace ℝ (Fin d) => ‖W‖) (stdGauss d) :=
      (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun W => by simp)
    refine Integrable.mono' ((hn1.const_mul 4).add ((stdGauss_integrable_norm_pow d 2).const_mul (2 / Real.sqrt (d : ℝ))))
      (hU_int.aestronglyMeasurable.smul continuous_id.aestronglyMeasurable) (Filter.Eventually.of_forall fun W => ?_)
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hU_nn W)]
    calc U_fn W * ‖W‖ ≤ (4 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) * ‖W‖ := mul_le_mul_of_nonneg_right (hU_le W) (norm_nonneg W)
      _ = 4 * ‖W‖ + (2 / Real.sqrt (d : ℝ)) * ‖W‖ ^ 2 := by ring
  have hEm_eq : Em = (P.h)⁻¹ • scaledPGrad P m A (1 / 2) w +
      (2 * P.R / P.h) • ∫ W, (if fltKeep P u w W then U_fn W • W else 0) ∂stdGauss d := by
    dsimp only [Em]
    have hpt : ∀ W, f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) • fltReadGrad P m A u w W true +
        (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) • fltReadGrad P m A u w W false =
        (P.h)⁻¹ • scaledPGrad P m A (1 / 2) w + (2 * P.R / P.h) • (if fltKeep P u w W then U_fn W • W else 0) := fun W => by
      unfold fltReadGrad
      by_cases hk : fltKeep P u w W
      · simp only [hk, Bool.false_eq_true, ↓reduceIte]
        rw [min_eq_right (hrad_keep W hk)]
        dsimp only [U_fn]
        simp only [mul_one, mul_zero, zero_div, zero_smul, add_zero, smul_add, smul_smul]
        rw [add_right_comm, ← add_smul]
        have h1 : f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * P.h⁻¹ +
            (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * P.h⁻¹ = P.h⁻¹ := by ring
        rw [h1]
        congr 1; congr 1; ring
      · simp only [hk, ↓reduceIte, add_zero, smul_zero]; module
    simp_rw [hpt]
    have hk_int : Integrable (fun W => (if fltKeep P u w W then U_fn W • W else 0)) (stdGauss d) :=
      (hUW_int.indicator hDrop_meas.compl).congr
        (Filter.Eventually.of_forall fun W => by by_cases hk : fltKeep P u w W <;> simp [Set.indicator, hk])
    have hk_sm : Integrable (fun W => (2 * P.R / P.h) • (if fltKeep P u w W then U_fn W • W else 0)) (stdGauss d) :=
      hk_int.smul (2 * P.R / P.h)
    rw [integral_add (integrable_const _) hk_sm, integral_const, probReal_univ, one_smul, integral_smul]
  have hgrad_psi_eq : filterPsiGrad P f m A w = (P.h)⁻¹ • scaledPGrad P m A (1 / 2) w +
      (2 * P.R / P.h) • ∫ W, U_fn W • W ∂stdGauss d := by
    unfold filterPsiGrad scaledFGrad scaledPGrad
    have hdiv : P.R / (1 / 2 : ℝ) = 2 * P.R := by ring
    have hdiv2 : 2 * P.R / P.h = P.h⁻¹ * (2 * P.R) := by ring
    rw [hdiv, hdiv2, smul_smul, smul_smul, ← smul_add, ← integral_add]
    · congr 1
      refine integral_congr_ae (Filter.Eventually.of_forall fun W => ?_)
      dsimp [U_fn]; unfold radExt; rw [add_smul]; abel
    · have hn1 : Integrable (fun W : EuclideanSpace ℝ (Fin d) => ‖W‖) (stdGauss d) :=
        (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun W => by simp)
      let cP : ℝ := 2 / radDelta P.G
      have hcP : 0 < cP := by dsimp [cP]; unfold radDelta; positivity
      refine Integrable.mono' ((hn1.const_mul (4 * cP)).add
          ((stdGauss_integrable_norm_pow d 2).const_mul (2 * cP / Real.sqrt (d : ℝ))))
        ((scaledP_integrable P m A (1 / 2) w).aestronglyMeasurable.smul continuous_id.aestronglyMeasurable)
        (Filter.Eventually.of_forall fun W => ?_)
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (radPenalty_nonneg hG0 _)]
      have hp_le : radPenalty P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)) ≤ cP * (4 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) := by
        unfold radPenalty
        rw [show 2 * (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)) - 1) / radDelta P.G =
          cP * (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)) - 1) by dsimp [cP]; ring]
        exact mul_le_mul_of_nonneg_left (by linarith [hrad_all W]) hcP.le
      dsimp only [Pi.add_apply]
      calc _ ≤ (cP * (4 + 2 * ‖W‖ / Real.sqrt (d : ℝ))) * ‖W‖ := mul_le_mul_of_nonneg_right hp_le (norm_nonneg W)
        _ = 4 * cP * ‖W‖ + (2 * cP / Real.sqrt (d : ℝ)) * ‖W‖ ^ 2 := by ring
    · exact hUW_int
  have hk_int : Integrable (fun W => if fltKeep P u w W then U_fn W • W else 0) (stdGauss d) :=
    (hUW_int.indicator hDrop_meas.compl).congr
      (Filter.Eventually.of_forall fun W => by by_cases hk : fltKeep P u w W <;> simp [Set.indicator, hk])
  have hdiff : Em - filterPsiGrad P f m A w =
      -(2 * P.R / P.h) • ∫ W, Drop.indicator (fun W => U_fn W • W) W ∂stdGauss d := by
    rw [hEm_eq, hgrad_psi_eq]
    have hsub : ∫ W, (if fltKeep P u w W then U_fn W • W else 0) ∂stdGauss d - ∫ W, U_fn W • W ∂stdGauss d =
        -∫ W, Drop.indicator (fun W => U_fn W • W) W ∂stdGauss d := by
      rw [← integral_sub hk_int hUW_int, ← integral_neg]
      refine integral_congr_ae (Filter.Eventually.of_forall fun W => by
        by_cases hk : fltKeep P u w W <;> simp [Drop, Set.indicator, hk])
    rw [add_sub_add_left_eq_sub, ← smul_sub, hsub, smul_neg, neg_smul]
  rw [hdiff, norm_smul, Real.norm_eq_abs, abs_neg, abs_of_pos (by positivity)]
  have h1_int : Integrable (fun W => (Drop.indicator (fun _ => (1 : ℝ)) W) ^ 2) (stdGauss d) :=
    Integrable.of_bound ((measurable_const.indicator hDrop_meas).pow_const 2).aestronglyMeasurable 1
      (Filter.Eventually.of_forall fun W => by by_cases hw : W ∈ Drop <;> simp [Set.indicator, hw])
  have h2_int : Integrable (fun W => ((4 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) * ‖W‖) ^ 2) (stdGauss d) :=
    Integrable.mono' (((stdGauss_integrable_norm_pow d 2).const_mul 32).add
        ((stdGauss_integrable_norm_pow d 4).const_mul (8 / (d : ℝ))))
      (((continuous_const.add ((continuous_const.mul continuous_norm).div_const _)).mul continuous_norm).pow 2).aestronglyMeasurable
      (Filter.Eventually.of_forall fun W => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), mul_pow]
        have hsq : (2 * ‖W‖ / Real.sqrt (d : ℝ)) ^ 2 = 4 * ‖W‖ ^ 2 / (d : ℝ) := by
          rw [div_pow, mul_pow, Real.sq_sqrt hd0.le]; ring
        have hle1 : (4 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) ^ 2 ≤ 32 + 8 * ‖W‖ ^ 2 / (d : ℝ) := by
          have h8 : 8 * ‖W‖ ^ 2 / (d : ℝ) = 2 * (4 * ‖W‖ ^ 2 / (d : ℝ)) := by ring
          nlinarith only [sq_nonneg (4 - 2 * ‖W‖ / Real.sqrt (d : ℝ)), hsq, h8]
        have hmul := mul_le_mul_of_nonneg_right hle1 (sq_nonneg ‖W‖)
        dsimp only [Pi.add_apply]
        linarith only [hmul, show (32 + 8 * ‖W‖ ^ 2 / (d : ℝ)) * ‖W‖ ^ 2 = 32 * ‖W‖ ^ 2 + (8 / (d : ℝ)) * ‖W‖ ^ 4 by ring])
  have hdom_int : Integrable (fun W => Drop.indicator (fun _ => (1 : ℝ)) W * ((4 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) * ‖W‖)) (stdGauss d) := by
    have hn1 : Integrable (fun W : EuclideanSpace ℝ (Fin d) => ‖W‖) (stdGauss d) :=
      (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun W => by simp)
    refine Integrable.mono' ((hn1.const_mul 4).add ((stdGauss_integrable_norm_pow d 2).const_mul (2 / Real.sqrt (d : ℝ))))
      ((measurable_const.indicator hDrop_meas).mul
        (((continuous_const.add ((continuous_const.mul continuous_norm).div_const _)).mul continuous_norm)).measurable).aestronglyMeasurable
      (Filter.Eventually.of_forall fun W => by
        dsimp only [Pi.add_apply]
        by_cases hw : W ∈ Drop
        · have hnn : 0 ≤ (4 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) * ‖W‖ := by positivity
          simp only [Set.indicator, hw, ↓reduceIte, one_mul, Real.norm_eq_abs, abs_of_nonneg hnn]
          exact le_of_eq (by ring)
        · simp only [Set.indicator, hw, ↓reduceIte, zero_mul, norm_zero]
          exact add_nonneg (by positivity) (by positivity))
  have hnorm_le : ‖∫ W, Drop.indicator (fun W => U_fn W • W) W ∂stdGauss d‖ ≤
      ∫ W, Drop.indicator (fun _ => (1 : ℝ)) W * ((4 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) * ‖W‖) ∂stdGauss d := by
    calc _ ≤ ∫ W, ‖Drop.indicator (fun W => U_fn W • W) W‖ ∂stdGauss d := norm_integral_le_integral_norm _
      _ ≤ _ := integral_mono (hUW_int.indicator hDrop_meas).norm hdom_int fun W => by
          by_cases hw : W ∈ Drop
          · simp only [Set.indicator, hw, ↓reduceIte, one_mul, norm_smul, Real.norm_eq_abs, abs_of_nonneg (hU_nn W)]
            exact mul_le_mul_of_nonneg_right (hU_le W) (norm_nonneg W)
          · simp [Set.indicator, hw]
  have hcs := integral_mul_le_L2_norm (stdGauss d) h1_int h2_int hdom_int
  have hI1 : ∫ W, (Drop.indicator (fun _ => (1 : ℝ)) W) ^ 2 ∂stdGauss d = (stdGauss d Drop).toReal := by
    have hsq : (fun W => (Drop.indicator (fun _ => (1 : ℝ)) W) ^ 2) = Drop.indicator (fun _ => (1 : ℝ)) := by
      funext W; by_cases hw : W ∈ Drop <;> simp [Set.indicator, hw]
    rw [hsq, integral_indicator_const (1 : ℝ) hDrop_meas, smul_eq_mul, mul_one, Measure.real_def]
  have hI2 : ∫ W, ((4 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) * ‖W‖) ^ 2 ∂stdGauss d ≤ 900 * (d : ℝ) := by
    have hmono2 : ∫ W, ((4 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) * ‖W‖) ^ 2 ∂stdGauss d ≤
        ∫ W, (32 * ‖W‖ ^ 2 + (8 / (d : ℝ)) * ‖W‖ ^ 4) ∂stdGauss d := by
      have hm := integral_mono h2_int (((stdGauss_integrable_norm_pow d 2).const_mul 32).add
        ((stdGauss_integrable_norm_pow d 4).const_mul (8 / (d : ℝ)))) fun W => by
        dsimp only [Pi.add_apply]
        rw [mul_pow]
        have hsq : (2 * ‖W‖ / Real.sqrt (d : ℝ)) ^ 2 = 4 * ‖W‖ ^ 2 / (d : ℝ) := by
          rw [div_pow, mul_pow, Real.sq_sqrt hd0.le]; ring
        have hle1 : (4 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) ^ 2 ≤ 32 + 8 * ‖W‖ ^ 2 / (d : ℝ) := by
          have h8 : 8 * ‖W‖ ^ 2 / (d : ℝ) = 2 * (4 * ‖W‖ ^ 2 / (d : ℝ)) := by ring
          nlinarith only [sq_nonneg (4 - 2 * ‖W‖ / Real.sqrt (d : ℝ)), hsq, h8]
        have hmul := mul_le_mul_of_nonneg_right hle1 (sq_nonneg ‖W‖)
        linarith only [hmul, show (32 + 8 * ‖W‖ ^ 2 / (d : ℝ)) * ‖W‖ ^ 2 = 32 * ‖W‖ ^ 2 + (8 / (d : ℝ)) * ‖W‖ ^ 4 by ring]
      dsimp only [Pi.add_apply] at hm; exact hm
    calc _ ≤ ∫ W, (32 * ‖W‖ ^ 2 + (8 / (d : ℝ)) * ‖W‖ ^ 4) ∂stdGauss d := hmono2
      _ = 32 * (d : ℝ) + (8 / (d : ℝ)) * ∫ W, ‖W‖ ^ 4 ∂stdGauss d := by
          rw [integral_add ((stdGauss_integrable_norm_pow d 2).const_mul 32)
            ((stdGauss_integrable_norm_pow d 4).const_mul (8 / (d : ℝ))),
            integral_const_mul, integral_const_mul, stdGauss_integral_norm_sq d]
      _ ≤ 32 * (d : ℝ) + (8 / (d : ℝ)) * (100 * (d : ℝ) ^ 2) :=
          add_le_add le_rfl (mul_le_mul_of_nonneg_left (stdGauss_integral_norm_pow4_le d) (by positivity))
      _ = 832 * (d : ℝ) := by field_simp [hd0.ne']; ring
      _ ≤ 900 * (d : ℝ) := by linarith
  have hsq1 : Real.sqrt (stdGauss d Drop).toReal ≤ 3 * Real.exp (-P.L ^ 2 / 4) := by
    calc _ ≤ Real.sqrt (5 * Real.exp (-P.L ^ 2 / 2)) := Real.sqrt_le_sqrt hP_Drop
      _ = Real.sqrt 5 * Real.exp (-P.L ^ 2 / 4) := by
          rw [Real.sqrt_mul (by norm_num), ← Real.exp_half]; congr 2; ring
      _ ≤ 3 * Real.exp (-P.L ^ 2 / 4) := mul_le_mul_of_nonneg_right (Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩) (Real.exp_pos _).le
  have hsq2 : Real.sqrt (∫ W, ((4 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) * ‖W‖) ^ 2 ∂stdGauss d) ≤ 30 * Real.sqrt (d : ℝ) := by
    calc _ ≤ Real.sqrt (900 * (d : ℝ)) := Real.sqrt_le_sqrt hI2
      _ = 30 * Real.sqrt (d : ℝ) := by
          rw [Real.sqrt_mul (by norm_num), show (900 : ℝ) = 30 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  rw [hI1] at hcs
  have hnorm_tot : ‖∫ W, Drop.indicator (fun W => U_fn W • W) W ∂stdGauss d‖ ≤ 90 * Real.sqrt (d : ℝ) * Real.exp (-P.L ^ 2 / 4) := by
    calc _ ≤ Real.sqrt (stdGauss d Drop).toReal * Real.sqrt (∫ W, ((4 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) * ‖W‖) ^ 2 ∂stdGauss d) :=
          le_trans hnorm_le hcs
      _ ≤ (3 * Real.exp (-P.L ^ 2 / 4)) * (30 * Real.sqrt (d : ℝ)) := mul_le_mul hsq1 hsq2 (Real.sqrt_nonneg _) (by positivity)
      _ = 90 * Real.sqrt (d : ℝ) * Real.exp (-P.L ^ 2 / 4) := by ring
  calc (2 * P.R / P.h) * ‖∫ W, Drop.indicator (fun W => U_fn W • W) W ∂stdGauss d‖
      ≤ (2 * P.R / P.h) * (90 * Real.sqrt (d : ℝ) * Real.exp (-P.L ^ 2 / 4)) :=
        mul_le_mul_of_nonneg_left hnorm_tot (by positivity)
    _ = 180 * P.R * Real.sqrt (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h := by ring
    _ ≤ 500 * P.R * Real.sqrt (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h :=
        div_le_div_of_nonneg_right (by nlinarith [show 0 ≤ P.R * Real.sqrt (d : ℝ) * Real.exp (-P.L ^ 2 / 4) by positivity]) hh0.le

/-- Auxiliary helper bounding `fltDualNormSq P u (EF - F) ≤ exp(-L²/4)` from `hEψ_bias` and `hEm_bias`. -/
private lemma fltRead_EF_bias_aux {d : ℕ} (P : StageParams d) (hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} {m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    {f_r : ℝ} {u a : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u)
    {x : FltState d} (hx_feas : x ∈ fltFeas P m A)
    (hx_ball : fltNormSq P u (x - (0, fltR0 P, 0)) ≤ fltBstar ^ 2)
    {Eψ : ℝ} {Em : EuclideanSpace ℝ (Fin d)}
    (hEψ_bias : |Eψ - filterPsi P f m A f_r (x.2.1⁻¹ • x.1)| ≤ 21 * Real.exp (-P.L ^ 2 / 4) / P.h)
    (hEm_bias : ‖Em - filterPsiGrad P f m A (x.2.1⁻¹ • x.1)‖ ≤
      500 * P.R * Real.sqrt (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h) :
    fltDualNormSq P u (fltStochOp P u a x Eψ Em - fltTrueOp P f m A f_r u a x) ≤ Real.exp (-P.L ^ 2 / 4) := by
  set w := x.2.1⁻¹ • x.1
  set EF := fltStochOp P u a x Eψ Em
  have hL500 : 500000 ≤ P.L := by linarith
  have hd0 := P.d_pos; have hd1 := P.d_ge_one; have hL0 := P.L_pos; have hL1 := P.L_ge_one
  have hh0 := P.h_pos; have hG0 := P.hG0
  have hw_dom : w ∈ filterDom P m A := hx_feas.1.2
  have hdiff_op : EF - fltTrueOp P f m A f_r u a x =
      (x.2.2 • (Em - filterPsiGrad P f m A w),
       x.2.2 * ((Eψ - filterPsi P f m A f_r w) - inner ℝ (Em - filterPsiGrad P f m A w) w),
       -x.2.1 * (Eψ - filterPsi P f m A f_r w)) := by
    dsimp only [EF, fltStochOp, fltTrueOp]
    refine Prod.ext ?_ (Prod.ext ?_ ?_)
    · change (projPerp u (x.1 - a) + fltRhoU P • projU u x.1 + x.2.2 • Em) -
        (projPerp u (x.1 - a) + fltRhoU P • projU u x.1 + x.2.2 • filterPsiGrad P f m A w) = _
      rw [add_sub_add_left_eq_sub, ← smul_sub]
    · change (fltOmega * x.2.1 + fltB + x.2.2 * (Eψ - 2 - inner ℝ Em w) - fltPen (fltMp P) x.2.2) -
        (fltOmega * x.2.1 + fltB + x.2.2 * (filterPsi P f m A f_r w - 2 - inner ℝ (filterPsiGrad P f m A w) w) - fltPen (fltMp P) x.2.2) = _
      rw [inner_sub_left]; ring
    · change -x.2.1 * (Eψ - 2 - fltPen' (fltMp P) x.2.2) -
        (-x.2.1 * (filterPsi P f m A f_r w - 2 - fltPen' (fltMp P) x.2.2)) = _
      ring
  rw [hdiff_op]; unfold fltDualNormSq
  set δψ := Eψ - filterPsi P f m A f_r w
  set δm := Em - filterPsiGrad P f m A w
  have hq0 := hx_feas.2.1; have hq2 := hx_feas.2.2
  have hr_pos : 0 < x.2.1 := lt_of_lt_of_le (fltR0_pos P) hx_feas.1.1
  have hr_le : x.2.1 ≤ fltBstar + 1 := by
    unfold fltNormSq at hx_ball
    change ‖projPerp u (x.1 - 0)‖ ^ 2 + fltRhoU P * ‖projU u (x.1 - 0)‖ ^ 2 +
      (x.2.1 - fltR0 P) ^ 2 + fltSigmaQ P * (x.2.2 - 0) ^ 2 ≤ fltBstar ^ 2 at hx_ball
    simp only [sub_zero] at hx_ball
    have hsq : (x.2.1 - fltR0 P) ^ 2 ≤ fltBstar ^ 2 := by
      linarith [sq_nonneg ‖projPerp u x.1‖, mul_nonneg (fltRhoU_pos P).le (sq_nonneg ‖projU u x.1‖),
        mul_nonneg (fltSigmaQ_pos P).le (sq_nonneg x.2.2)]
    have h1 := Real.sqrt_le_sqrt hsq
    rw [Real.sqrt_sq_eq_abs, Real.sqrt_sq (by unfold fltBstar; positivity)] at h1
    linarith only [(abs_le.mp h1).2, fltR0_le_one P]
  have hK_le := stageK_le_two_sqrt_d_L6 P
  have hδm_le : ‖δm‖ ≤ 500 * (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h := by
    have : P.R * Real.sqrt (d : ℝ) = (d : ℝ) := Real.mul_self_sqrt hd0.le
    linarith [hEm_bias, show 500 * P.R * Real.sqrt (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h =
      500 * (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h by rw [mul_assoc 500, this]]
  have hδψ_le : |δψ| ≤ 500 * (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h :=
    le_trans hEψ_bias (div_le_div_of_nonneg_right (by nlinarith [hd1, Real.exp_pos (-P.L ^ 2 / 4)]) hh0.le)
  have hexp_sq : (Real.exp (-P.L ^ 2 / 4)) ^ 2 = Real.exp (-P.L ^ 2 / 4) * Real.exp (-P.L ^ 2 / 4) := sq _
  have hkill_big : (10 : ℝ) ^ (50 : ℕ) * ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * Real.exp (-P.L ^ 2 / 4) ≤ 1 := by
    have ⟨hdG_exp, hd_exp, hL202, _⟩ := stageL_exp_dom P hL500
    have hh_ge : P.G / 100 ≤ P.h := P.h_ge_G_div_100
    have hdh : (d : ℝ) / P.h ≤ 100 * Real.exp P.L := by
      rw [div_le_iff₀ hh0]
      have h1 : (d : ℝ) ≤ P.G * Real.exp P.L := by rwa [div_le_iff₀ hG0, mul_comm] at hdG_exp
      nlinarith
    have h1050 : (10 : ℝ) ^ (54 : ℕ) ≤ Real.exp P.L := by
      have h1 := Real.sum_le_exp_of_nonneg hL0.le 5
      simp [Finset.sum_range_succ, Nat.factorial] at h1
      have hL4 : (10 : ℝ) ^ (56 : ℕ) ≤ P.L ^ 4 := by
        have h := pow_le_pow_left₀ (by positivity) hL14 4
        rw [← pow_mul] at h; exact h
      have h24 : 24 * (10 : ℝ) ^ (54 : ℕ) ≤ (10 : ℝ) ^ (56 : ℕ) := by norm_num
      have hnn : 0 ≤ 1 + P.L + P.L ^ 2 / 2 + P.L ^ 3 / 6 := by positivity
      linarith only [h1, hL4, h24, hnn]
    have hdh2 : ((d : ℝ) / P.h) ^ 2 ≤ 10000 * Real.exp (2 * P.L) := by
      calc ((d : ℝ) / P.h) ^ 2 ≤ (100 * Real.exp P.L) ^ 2 := pow_le_pow_left₀ (by positivity) hdh 2
        _ = 10000 * Real.exp (2 * P.L) := by rw [mul_pow, ← Real.exp_nat_mul]; norm_num
    have hd2 : (d : ℝ) ^ 2 ≤ Real.exp (2 * P.L) := by
      calc (d : ℝ) ^ 2 ≤ (Real.exp P.L) ^ 2 := pow_le_pow_left₀ hd0.le hd_exp 2
        _ = Real.exp (2 * P.L) := by rw [← Real.exp_nat_mul]; norm_num
    have hL18 : P.L ^ 18 ≤ Real.exp P.L := le_trans (pow_le_pow_right₀ hL1 (by norm_num)) hL202
    calc (10 : ℝ) ^ (50 : ℕ) * ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * Real.exp (-P.L ^ 2 / 4)
        ≤ (10 : ℝ) ^ (50 : ℕ) * (10000 * Real.exp (2 * P.L)) * (Real.exp (2 * P.L) * Real.exp P.L) * Real.exp (-P.L ^ 2 / 4) := by
          refine mul_le_mul_of_nonneg_right ?_ (Real.exp_pos _).le
          exact mul_le_mul (mul_le_mul_of_nonneg_left hdh2 (by positivity))
            (mul_le_mul hd2 hL18 (by positivity) (by positivity)) (by positivity) (by positivity)
      _ = (10 : ℝ) ^ (54 : ℕ) * Real.exp (5 * P.L) * Real.exp (-P.L ^ 2 / 4) := by
          rw [show (10 : ℝ) ^ (50 : ℕ) * (10000 * Real.exp (2 * P.L)) * (Real.exp (2 * P.L) * Real.exp P.L) =
            (10 : ℝ) ^ (54 : ℕ) * (Real.exp (2 * P.L) * (Real.exp (2 * P.L) * Real.exp P.L)) by ring,
            ← Real.exp_add, ← Real.exp_add, show 2 * P.L + (2 * P.L + P.L) = 5 * P.L by ring]
      _ ≤ Real.exp P.L * Real.exp (5 * P.L) * Real.exp (-P.L ^ 2 / 4) :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right h1050 (Real.exp_pos _).le) (Real.exp_pos _).le
      _ = Real.exp (6 * P.L - P.L ^ 2 / 4) := by rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
      _ ≤ Real.exp 0 := Real.exp_le_exp.mpr (by nlinarith only [hL500])
      _ = 1 := Real.exp_zero
  have hK2 : (P.K : ℝ) ^ 2 ≤ 4 * (d : ℝ) * P.L ^ 12 := by
    have h := pow_le_pow_left₀ (stageK_pos P).le hK_le 2
    rw [mul_pow, mul_pow, Real.sq_sqrt hd0.le] at h
    linarith only [h, show (2 : ℝ) ^ 2 * (d : ℝ) * (P.L ^ 6) ^ 2 = 4 * (d : ℝ) * P.L ^ 12 by ring]
  have hK3 : (P.K : ℝ) ^ 3 ≤ 8 * (d : ℝ) ^ 2 * P.L ^ 18 := by
    have hsq3 : (Real.sqrt (d : ℝ)) ^ 3 ≤ (d : ℝ) ^ 2 := by
      have hsq : Real.sqrt (d : ℝ) ≤ (d : ℝ) := Real.sqrt_le_iff.mpr ⟨hd0.le, by nlinarith only [hd1]⟩
      rw [pow_succ, Real.sq_sqrt hd0.le]; nlinarith only [hsq, hd0]
    calc (P.K : ℝ) ^ 3 ≤ (2 * Real.sqrt (d : ℝ) * P.L ^ 6) ^ 3 := pow_le_pow_left₀ (stageK_pos P).le hK_le 3
      _ = 8 * (Real.sqrt (d : ℝ)) ^ 3 * P.L ^ 18 := by ring
      _ ≤ 8 * (d : ℝ) ^ 2 * P.L ^ 18 := by nlinarith only [hsq3, show 0 ≤ P.L ^ 18 by positivity]
  have hdm2 : ‖δm‖ ^ 2 ≤ 250000 * ((d : ℝ) / P.h) ^ 2 * (Real.exp (-P.L ^ 2 / 4)) ^ 2 := by
    have h := pow_le_pow_left₀ (norm_nonneg δm) hδm_le 2
    linarith only [h, show (500 * (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h) ^ 2 =
      250000 * ((d : ℝ) / P.h) ^ 2 * (Real.exp (-P.L ^ 2 / 4)) ^ 2 by ring]
  have hdψ2 : δψ ^ 2 ≤ 250000 * ((d : ℝ) / P.h) ^ 2 * (Real.exp (-P.L ^ 2 / 4)) ^ 2 := by
    have h := pow_le_pow_left₀ (abs_nonneg δψ) hδψ_le 2
    rw [sq_abs] at h
    linarith only [h, show (500 * (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h) ^ 2 =
      250000 * ((d : ℝ) / P.h) ^ 2 * (Real.exp (-P.L ^ 2 / 4)) ^ 2 by ring]
  have hd2L18 : 1 ≤ (d : ℝ) ^ 2 * P.L ^ 18 := by
    have h1 : 1 ≤ (d : ℝ) ^ 2 := one_le_pow₀ hd1
    have h2 : 1 ≤ P.L ^ 18 := one_le_pow₀ hL1
    nlinarith only [h1, h2]
  have h1 : ‖projPerp u (x.2.2 • δm)‖ ^ 2 ≤ (10 : ℝ) ^ (10 : ℕ) * ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * (Real.exp (-P.L ^ 2 / 4)) ^ 2 := by
    have hle : ‖projPerp u (x.2.2 • δm)‖ ≤ 2 * ‖δm‖ := by
      rw [projPerp_smul, norm_smul, Real.norm_eq_abs, abs_of_nonneg hq0]
      exact mul_le_mul hq2 (norm_projPerp_le hu δm) (norm_nonneg _) (by norm_num)
    have hsq := pow_le_pow_left₀ (norm_nonneg _) hle 2
    have h1' : 4 * ‖δm‖ ^ 2 ≤ (10 : ℝ) ^ (6 : ℕ) * ((d : ℝ) / P.h) ^ 2 * (Real.exp (-P.L ^ 2 / 4)) ^ 2 := by
      linarith only [hdm2]
    calc ‖projPerp u (x.2.2 • δm)‖ ^ 2 ≤ 4 * ‖δm‖ ^ 2 := by linarith only [hsq, show (2 * ‖δm‖) ^ 2 = 4 * ‖δm‖ ^ 2 by ring]
      _ ≤ (10 : ℝ) ^ (6 : ℕ) * ((d : ℝ) / P.h) ^ 2 * (Real.exp (-P.L ^ 2 / 4)) ^ 2 := h1'
      _ ≤ (10 : ℝ) ^ (10 : ℕ) * ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * (Real.exp (-P.L ^ 2 / 4)) ^ 2 := by
          have hc : (10 : ℝ) ^ (6 : ℕ) ≤ (10 : ℝ) ^ (10 : ℕ) * ((d : ℝ) ^ 2 * P.L ^ 18) := by nlinarith only [hd2L18]
          have hm := mul_le_mul_of_nonneg_right hc (show 0 ≤ ((d : ℝ) / P.h) ^ 2 * (Real.exp (-P.L ^ 2 / 4)) ^ 2 by positivity)
          linarith only [hm, show (10 : ℝ) ^ (10 : ℕ) * ((d : ℝ) ^ 2 * P.L ^ 18) * (((d : ℝ) / P.h) ^ 2 * (Real.exp (-P.L ^ 2 / 4)) ^ 2) =
            (10 : ℝ) ^ (10 : ℕ) * ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * (Real.exp (-P.L ^ 2 / 4)) ^ 2 by ring]
  have h2 : (fltRhoU P)⁻¹ * ‖projU u (x.2.2 • δm)‖ ^ 2 ≤ (10 : ℝ) ^ (35 : ℕ) * ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * (Real.exp (-P.L ^ 2 / 4)) ^ 2 := by
    have hle : ‖projU u (x.2.2 • δm)‖ ≤ 2 * ‖δm‖ := by
      rw [projU_smul, norm_smul, Real.norm_eq_abs, abs_of_nonneg hq0]
      exact mul_le_mul hq2 (norm_projU_le hu δm) (norm_nonneg _) (by norm_num)
    have hsq := pow_le_pow_left₀ (norm_nonneg _) hle 2
    have hρi : (fltRhoU P)⁻¹ ≤ 4 * (10 : ℝ) ^ (22 : ℕ) * ((d : ℝ) ^ 2 * P.L ^ 18) := by
      unfold fltRhoU fltOmega
      have hinv : ((10 : ℝ) ^ (-22 : ℤ) / (P.K : ℝ) ^ 2)⁻¹ = (10 : ℝ) ^ (22 : ℕ) * (P.K : ℝ) ^ 2 := by
        rw [show (10 : ℝ) ^ (-22 : ℤ) = ((10 : ℝ) ^ (22 : ℕ))⁻¹ by norm_num, inv_div, div_inv_eq_mul, mul_comm]
      rw [hinv]
      have hd12 : (d : ℝ) * P.L ^ 12 ≤ (d : ℝ) ^ 2 * P.L ^ 18 :=
        mul_le_mul (by nlinarith only [hd1]) (pow_le_pow_right₀ hL1 (by norm_num)) (by positivity) (by positivity)
      have hK2' : (P.K : ℝ) ^ 2 ≤ 4 * ((d : ℝ) ^ 2 * P.L ^ 18) := by
        have h4 := mul_le_mul_of_nonneg_left hd12 (by norm_num : (0 : ℝ) ≤ 4)
        linarith only [hK2, h4, show 4 * ((d : ℝ) * P.L ^ 12) = 4 * (d : ℝ) * P.L ^ 12 by ring]
      have hmul := mul_le_mul_of_nonneg_left hK2' (by positivity : (0 : ℝ) ≤ (10 : ℝ) ^ (22 : ℕ))
      linarith only [hmul, show (10 : ℝ) ^ (22 : ℕ) * (4 * ((d : ℝ) ^ 2 * P.L ^ 18)) =
        4 * (10 : ℝ) ^ (22 : ℕ) * ((d : ℝ) ^ 2 * P.L ^ 18) by ring]
    have hdm4 : ‖projU u (x.2.2 • δm)‖ ^ 2 ≤ (10 : ℝ) ^ (6 : ℕ) * ((d : ℝ) / P.h) ^ 2 * (Real.exp (-P.L ^ 2 / 4)) ^ 2 := by
      linarith only [hsq, hdm2, show (2 * ‖δm‖) ^ 2 = 4 * ‖δm‖ ^ 2 by ring]
    calc (fltRhoU P)⁻¹ * ‖projU u (x.2.2 • δm)‖ ^ 2
        ≤ (4 * (10 : ℝ) ^ (22 : ℕ) * ((d : ℝ) ^ 2 * P.L ^ 18)) * ((10 : ℝ) ^ (6 : ℕ) * ((d : ℝ) / P.h) ^ 2 * (Real.exp (-P.L ^ 2 / 4)) ^ 2) :=
          mul_le_mul hρi hdm4 (sq_nonneg _) (by positivity)
      _ = 4 * (10 : ℝ) ^ (28 : ℕ) * ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * (Real.exp (-P.L ^ 2 / 4)) ^ 2 := by ring
      _ ≤ _ := by
          have hc : 4 * (10 : ℝ) ^ (28 : ℕ) ≤ (10 : ℝ) ^ (35 : ℕ) := by norm_num
          have hm := mul_le_mul_of_nonneg_right hc
            (show 0 ≤ ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * (Real.exp (-P.L ^ 2 / 4)) ^ 2 by positivity)
          linarith only [hm]
  have h3 : (x.2.2 * (δψ - inner ℝ δm w)) ^ 2 ≤ (10 : ℝ) ^ (20 : ℕ) * ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * (Real.exp (-P.L ^ 2 / 4)) ^ 2 := by
    have hsub : |δψ - inner ℝ δm w| ≤ |δψ| + (P.K : ℝ) * ‖δm‖ := by
      calc |δψ - inner ℝ δm w| ≤ |δψ| + |inner ℝ δm w| := abs_sub _ _
        _ ≤ |δψ| + ‖δm‖ * ‖w‖ := add_le_add le_rfl (abs_real_inner_le_norm _ _)
        _ ≤ |δψ| + ‖δm‖ * (P.K : ℝ) := add_le_add le_rfl (mul_le_mul_of_nonneg_left hw_dom.1 (norm_nonneg _))
        _ = |δψ| + (P.K : ℝ) * ‖δm‖ := by ring
    have hsq : (x.2.2 * (δψ - inner ℝ δm w)) ^ 2 ≤ 8 * δψ ^ 2 + 8 * (P.K : ℝ) ^ 2 * ‖δm‖ ^ 2 := by
      have h1' : |x.2.2 * (δψ - inner ℝ δm w)| ≤ 2 * (|δψ| + (P.K : ℝ) * ‖δm‖) := by
        rw [abs_mul, abs_of_nonneg hq0]; exact mul_le_mul hq2 hsub (abs_nonneg _) (by norm_num)
      have h2' := pow_le_pow_left₀ (abs_nonneg _) h1' 2
      rw [sq_abs] at h2'
      nlinarith only [h2', sq_nonneg (|δψ| - (P.K : ℝ) * ‖δm‖), sq_abs δψ]
    have hK2_le : (P.K : ℝ) ^ 2 ≤ 4 * ((d : ℝ) ^ 2 * P.L ^ 18) := by
      have h12 : (d : ℝ) * P.L ^ 12 ≤ (d : ℝ) ^ 2 * P.L ^ 18 :=
        mul_le_mul (by nlinarith only [hd1]) (pow_le_pow_right₀ hL1 (by norm_num)) (by positivity) (by positivity)
      linarith only [hK2, h12]
    have ht1 : 8 * δψ ^ 2 ≤ 2 * (10 : ℝ) ^ (6 : ℕ) * ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * (Real.exp (-P.L ^ 2 / 4)) ^ 2 := by
      have hc : 8 * (250000 : ℝ) ≤ 2 * (10 : ℝ) ^ (6 : ℕ) * ((d : ℝ) ^ 2 * P.L ^ 18) := by nlinarith only [hd2L18]
      have h0 := mul_le_mul_of_nonneg_left hdψ2 (by norm_num : (0 : ℝ) ≤ 8)
      have hm := mul_le_mul_of_nonneg_right hc (show 0 ≤ ((d : ℝ) / P.h) ^ 2 * (Real.exp (-P.L ^ 2 / 4)) ^ 2 by positivity)
      linarith only [h0, hm, show 2 * (10 : ℝ) ^ (6 : ℕ) * ((d : ℝ) ^ 2 * P.L ^ 18) * (((d : ℝ) / P.h) ^ 2 * (Real.exp (-P.L ^ 2 / 4)) ^ 2) =
        2 * (10 : ℝ) ^ (6 : ℕ) * ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * (Real.exp (-P.L ^ 2 / 4)) ^ 2 by ring]
    have ht2 : 8 * (P.K : ℝ) ^ 2 * ‖δm‖ ^ 2 ≤ 8 * (10 : ℝ) ^ (6 : ℕ) * ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * (Real.exp (-P.L ^ 2 / 4)) ^ 2 := by
      have hmul := mul_le_mul (mul_le_mul_of_nonneg_left hK2_le (by norm_num : (0 : ℝ) ≤ 8)) hdm2 (sq_nonneg _) (by positivity)
      linarith only [hmul, show 8 * (4 * ((d : ℝ) ^ 2 * P.L ^ 18)) * (250000 * ((d : ℝ) / P.h) ^ 2 * (Real.exp (-P.L ^ 2 / 4)) ^ 2) =
        8 * (10 : ℝ) ^ (6 : ℕ) * ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * (Real.exp (-P.L ^ 2 / 4)) ^ 2 by ring]
    have hsum10 : 2 * (10 : ℝ) ^ (6 : ℕ) + 8 * (10 : ℝ) ^ (6 : ℕ) ≤ (10 : ℝ) ^ (20 : ℕ) := by norm_num
    have hm := mul_le_mul_of_nonneg_right hsum10
      (show 0 ≤ ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * (Real.exp (-P.L ^ 2 / 4)) ^ 2 by positivity)
    linarith only [hsq, ht1, ht2, hm]
  have h4 : (fltSigmaQ P)⁻¹ * (-x.2.1 * δψ) ^ 2 ≤ (10 : ℝ) ^ (48 : ℕ) * ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * (Real.exp (-P.L ^ 2 / 4)) ^ 2 := by
    have hσi : (fltSigmaQ P)⁻¹ = (P.K : ℝ) ^ 3 := by unfold fltSigmaQ; rw [one_div, inv_inv]
    rw [hσi]
    have hr2 : x.2.1 ^ 2 ≤ 4 * (10 : ℝ) ^ (36 : ℕ) := by
      have h := pow_le_pow_left₀ hr_pos.le hr_le 2
      have hc : (fltBstar + 1) ^ 2 ≤ 4 * (10 : ℝ) ^ (36 : ℕ) := by unfold fltBstar; norm_num
      linarith only [h, hc]
    have hsq : (-x.2.1 * δψ) ^ 2 = x.2.1 ^ 2 * δψ ^ 2 := by ring
    rw [hsq]
    calc (P.K : ℝ) ^ 3 * (x.2.1 ^ 2 * δψ ^ 2)
        ≤ (8 * (d : ℝ) ^ 2 * P.L ^ 18) * ((4 * (10 : ℝ) ^ (36 : ℕ)) * (250000 * ((d : ℝ) / P.h) ^ 2 * (Real.exp (-P.L ^ 2 / 4)) ^ 2)) :=
          mul_le_mul hK3 (mul_le_mul hr2 hdψ2 (sq_nonneg _) (by positivity)) (by positivity) (by positivity)
      _ = 8 * (10 : ℝ) ^ (42 : ℕ) * ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * (Real.exp (-P.L ^ 2 / 4)) ^ 2 := by ring
      _ ≤ _ := by
          have hc : 8 * (10 : ℝ) ^ (42 : ℕ) ≤ (10 : ℝ) ^ (48 : ℕ) := by norm_num
          have hm := mul_le_mul_of_nonneg_right hc
            (show 0 ≤ ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * (Real.exp (-P.L ^ 2 / 4)) ^ 2 by positivity)
          linarith only [hm]
  have htot : ‖projPerp u (x.2.2 • δm)‖ ^ 2 + (fltRhoU P)⁻¹ * ‖projU u (x.2.2 • δm)‖ ^ 2 +
      (x.2.2 * (δψ - inner ℝ δm w)) ^ 2 + (fltSigmaQ P)⁻¹ * (-x.2.1 * δψ) ^ 2 ≤
      ((10 : ℝ) ^ (50 : ℕ) * ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * Real.exp (-P.L ^ 2 / 4)) * Real.exp (-P.L ^ 2 / 4) := by
    have hsum_c : (10 : ℝ) ^ (10 : ℕ) + (10 : ℝ) ^ (35 : ℕ) + (10 : ℝ) ^ (20 : ℕ) + (10 : ℝ) ^ (48 : ℕ) ≤ (10 : ℝ) ^ (50 : ℕ) := by norm_num
    have hmul := mul_le_mul_of_nonneg_right hsum_c
      (show 0 ≤ ((d : ℝ) / P.h) ^ 2 * ((d : ℝ) ^ 2 * P.L ^ 18) * (Real.exp (-P.L ^ 2 / 4)) ^ 2 by positivity)
    rw [hexp_sq] at hmul; linarith only [h1, h2, h3, h4, hmul, hexp_sq]
  exact le_trans htot (mul_le_of_le_one_left (Real.exp_pos _).le hkill_big)

/-- Single-read bias and expected active cost on `GoodFrame + GoodRef + w ∈ E`:
1. `|E[ψ̃] - ψ(w)| ≤ 21 * exp(-L²/4) / h`,
2. `‖E[m̃] - ∇ψ(w)‖ ≤ 500 * R * √d * exp(-L²/4) / h`,
3. `fltDualNormSq P u (E[F̂] - F) ≤ exp(-L²/4)` (for `C₀ ≥ 10^{14}`),
4. `E[f(radProj X) - f_*] ≤ h * ψ(w) + 2 * h`. -/
lemma fltRead_bias_and_cost :
    ∃ C₀_bc : ℝ, (10 : ℝ) ^ (14 : ℕ) ≤ C₀_bc ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_bc ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ},
            GoodFrame P f c m A →
            ∀ {f_r : ℝ}, GoodRef P f m A f_r → |f_r| ≤ 3 →
            ∀ {u a : EuclideanSpace ℝ (Fin d)}, IsUnitOrZero u → ‖a‖ ≤ fltMa →
            ∀ {x : FltState d}, x ∈ fltFeas P m A →
              fltNormSq P u (x - (0, fltR0 P, 0)) ≤ fltBstar ^ 2 →
              let w := x.2.1⁻¹ • x.1
              let Eψ := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) *
                  fltReadPsi P m A f_r u w W true +
                (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) *
                  fltReadPsi P m A f_r u w W false) ∂stdGauss d
              let Em := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) •
                  fltReadGrad P m A u w W true +
                (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) •
                  fltReadGrad P m A u w W false) ∂stdGauss d
              let EF := fltStochOp P u a x Eψ Em
              |Eψ - filterPsi P f m A f_r w| ≤ 21 * Real.exp (-P.L ^ 2 / 4) / P.h ∧
              ‖Em - filterPsiGrad P f m A w‖ ≤ 500 * P.R * Real.sqrt (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h ∧
              fltDualNormSq P u (EF - fltTrueOp P f m A f_r u a x) ≤ Real.exp (-P.L ^ 2 / 4) ∧
              ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) - ⨅ z : UnitBall d, f z.1) ∂stdGauss d ≤
                P.h * filterPsi P f m A f_r w + 2 * P.h := by
  refine ⟨(10 : ℝ) ^ (14 : ℕ), le_rfl, fun {d} P hC₀ {f} hf {c m} {A} hgf {f_r} href hfr {u a} hu ha {x} hx_feas hx_ball => ?_⟩
  intro w Eψ Em EF
  classical
  have hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L := le_trans hC₀ P.L_ge_C0
  have hL500 : 500000 ≤ P.L := by linarith
  have hd0 := P.d_pos; have hd1 := P.d_ge_one; have hL0 := P.L_pos; have hL1 := P.L_ge_one
  have hR0 := P.R_pos; have hh0 := P.h_pos; have hh1 := P.h_le_cent
  have hG0 := P.hG0; have hG1 := P.hG1
  have hsqd0 : 0 < Real.sqrt (d : ℝ) := Real.sqrt_pos.mpr hd0
  have hsqd1 : 1 ≤ Real.sqrt (d : ℝ) := by rw [Real.le_sqrt (by norm_num) hd0.le]; norm_num; exact P.hd
  have hw_dom : w ∈ filterDom P m A := hx_feas.1.2
  -- Center `m + A(R w)` has `‖m + A(R w)‖ ≤ 2` since `P_{1/2}(w) ≤ 1`:
  have hcenter_norm : ‖m + matApply A (P.R • w)‖ ≤ 2 := by
    have hjen := convex_lip_le_stdGauss_integral (radPenalty_convexOn hG0 hG1)
      (fun x y => radPenalty_lipschitz hG0 hG1 x y) (m + matApply A (P.R • w)) ((1 / 2 : ℝ) • A)
    have heq : ∫ z, radPenalty P.G (m + matApply A (P.R • w) + matApply ((1 / 2 : ℝ) • A) z) ∂stdGauss d =
        scaledP P m A (1 / 2) w := by
      unfold scaledP
      refine integral_congr_ae (Filter.Eventually.of_forall fun z => ?_)
      have hm1 : matApply ((1 / 2 : ℝ) • A) z = (1 / 2 : ℝ) • matApply A z := by
        ext i; simp [matApply, Matrix.mulVec, dotProduct, Finset.mul_sum, mul_assoc]
      have hadd : ∀ v₁ v₂, matApply A (v₁ + v₂) = matApply A v₁ + matApply A v₂ :=
        fun v₁ v₂ => map_add (matCLM A) v₁ v₂
      have hsmul : ∀ (r : ℝ) v, matApply A (r • v) = r • matApply A v :=
        fun r v => map_smul (matCLM A) r v
      have harg : m + matApply A (P.R • w) + matApply ((1 / 2 : ℝ) • A) z =
          m + matApply A (P.R • w + (1 / 2 : ℝ) • z) := by
        rw [hm1, ← hsmul, add_assoc, ← hadd]
      dsimp only; rw [harg]
    rw [heq] at hjen
    exact norm_le_two_of_radPenalty_le hG0 hG1 (by linarith [hw_dom.2])
  -- Pointwise `radScale` bound `≤ 4 + 2 ‖W‖ / √d`, and on `fltKeep` `radScale ≤ 8 L` and raw `ψ̃` is unclipped!
  have hrad_all : ∀ W : EuclideanSpace ℝ (Fin d),
      radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)) ≤ 4 + 2 * ‖W‖ / Real.sqrt (d : ℝ) := fun W => by
    have hsp : m + matApply A (P.R • w + (1 / 2 : ℝ) • W) =
        (m + matApply A (P.R • w)) + matApply A ((1 / 2 : ℝ) • W) := by
      have hadd : ∀ v₁ v₂, matApply A (v₁ + v₂) = matApply A v₁ + matApply A v₂ :=
        fun v₁ v₂ => map_add (matCLM A) v₁ v₂
      rw [hadd, add_assoc]
    have hAw : ‖matApply A ((1 / 2 : ℝ) • W)‖ ≤ ‖W‖ / Real.sqrt (d : ℝ) := by
      calc ‖matApply A ((1 / 2 : ℝ) • W)‖ ≤ matOpNorm A * ‖(1 / 2 : ℝ) • W‖ := norm_matApply_le A _
        _ ≤ (2 / Real.sqrt (d : ℝ)) * ((1 / 2 : ℝ) * ‖W‖) := by
            rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
            exact mul_le_mul_of_nonneg_right hgf.opNorm_le (by positivity)
        _ = ‖W‖ / Real.sqrt (d : ℝ) := by ring
    have hxn : ‖m + matApply A (P.R • w + (1 / 2 : ℝ) • W)‖ ≤ 2 + ‖W‖ / Real.sqrt (d : ℝ) := by
      rw [hsp]; exact le_trans (norm_add_le _ _) (add_le_add hcenter_norm hAw)
    unfold radScale
    have hnn_term : 0 ≤ 2 * ‖W‖ / Real.sqrt (d : ℝ) := by positivity
    refine max_le (by linarith) ?_
    rw [div_le_iff₀ (radBase_pos hG1)]
    have hb := radBase_ge_half hG1
    have hmul := mul_le_mul_of_nonneg_left hb
      (by positivity : (0 : ℝ) ≤ 4 + 2 * ‖W‖ / Real.sqrt (d : ℝ))
    have hhalf : (4 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) * (1 / 2) = 2 + ‖W‖ / Real.sqrt (d : ℝ) := by ring
    linarith
  have hrad_keep : ∀ W : EuclideanSpace ℝ (Fin d), fltKeep P u w W →
      radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)) ≤ 8 * P.L := fun W hW => by
    have h1 := hrad_all W
    have h2 : 2 * ‖W‖ / Real.sqrt (d : ℝ) ≤ 4 * P.L := by
      rw [div_le_iff₀ hsqd0]; nlinarith [hW.1]
    linarith
  have hpsi_unclip : ∀ (W : EuclideanSpace ℝ (Fin d)) (b : Bool),
      fltReadPsi P m A f_r u w W b =
        (scaledP P m A (1 / 2) w - f_r) / P.h +
          if fltKeep P u w W then
            radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)) * (if b then (1 : ℝ) else 0) / P.h
          else 0 := fun W b => by
    unfold fltReadPsi
    set u_t := if fltKeep P u w W then
        min (8 * P.L) (radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * (if b then (1 : ℝ) else 0) / P.h
      else 0
    have hu_eq : u_t = if fltKeep P u w W then
        radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)) * (if b then (1 : ℝ) else 0) / P.h
      else 0 := by
      dsimp [u_t]; by_cases hk : fltKeep P u w W
      · simp only [hk, ↓reduceIte, min_eq_right (hrad_keep W hk)]
      · simp only [hk, ↓reduceIte]
    have hu_bd : 0 ≤ u_t ∧ u_t ≤ 8 * P.L / P.h := by
      dsimp [u_t]; by_cases hk : fltKeep P u w W
      · simp only [hk, ↓reduceIte]
        refine ⟨div_nonneg (mul_nonneg (le_min (by positivity) (radScale_pos P.G _).le) (by split_ifs <;> norm_num)) hh0.le,
          div_le_div_of_nonneg_right ?_ hh0.le⟩
        have hb1 : (if b then (1 : ℝ) else 0) ≤ 1 := by split_ifs <;> norm_num
        exact le_trans (mul_le_of_le_one_right (le_min (by positivity) (radScale_pos P.G _).le) hb1) (min_le_left _ _)
      · simp only [hk, ↓reduceIte]; exact ⟨le_rfl, by positivity⟩
    have hraw_bd : |(scaledP P m A (1 / 2) w - f_r) / P.h + u_t - 2| ≤ fltHc P := by
      have hP0 : 0 ≤ scaledP P m A (1 / 2) w := scaledP_nonneg P m A (1 / 2) w
      have hP1 : scaledP P m A (1 / 2) w ≤ 1 := hw_dom.2
      have h1 : |(scaledP P m A (1 / 2) w - f_r) / P.h| ≤ 4 / P.h := by
        rw [abs_div, abs_of_pos hh0]; exact div_le_div_of_nonneg_right (by rw [abs_le]; constructor <;> linarith [(abs_le.mp hfr).1, (abs_le.mp hfr).2]) hh0.le
      have htri : |(scaledP P m A (1 / 2) w - f_r) / P.h + u_t - 2| ≤ 4 / P.h + 8 * P.L / P.h + 2 := by
        calc _ ≤ |(scaledP P m A (1 / 2) w - f_r) / P.h + u_t| + |2| := abs_sub _ _
          _ ≤ (|(scaledP P m A (1 / 2) w - f_r) / P.h| + |u_t|) + 2 := by
              rw [abs_of_pos (by norm_num : (0 : ℝ) < 2)]
              exact add_le_add (abs_add_le _ _) le_rfl
          _ ≤ 4 / P.h + 8 * P.L / P.h + 2 := by rw [abs_of_nonneg hu_bd.1]; linarith
      unfold fltHc
      have hL4 : 4 + 8 * P.L + 2 * P.h ≤ P.L ^ 4 := by
        have : P.L ^ 2 ≤ P.L ^ 4 := pow_le_pow_right₀ hL1 (by norm_num)
        nlinarith
      have hdiv := div_le_div_of_nonneg_right hL4 hh0.le
      have heq : (4 + 8 * P.L + 2 * P.h) / P.h = 4 / P.h + 8 * P.L / P.h + 2 := by field_simp [hh0.ne']
      linarith
    have hle : (scaledP P m A (1 / 2) w - f_r) / P.h + u_t ≤ 2 + fltHc P := by linarith [(abs_le.mp hraw_bd).2]
    have hge : 2 - fltHc P ≤ (scaledP P m A (1 / 2) w - f_r) / P.h + u_t := by linarith [(abs_le.mp hraw_bd).1]
    dsimp only; rw [min_eq_right hle, max_eq_right hge, hu_eq]
  -- Drop event `Drop := {W | ¬fltKeep P u w W}` has probability `≤ 5 * exp(-L² / 2)`:
  let Drop : Set (EuclideanSpace ℝ (Fin d)) := {W | ¬fltKeep P u w W}
  have hDrop_meas : MeasurableSet Drop := by
    have hm1 : MeasurableSet {W : EuclideanSpace ℝ (Fin d) | ‖W‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L} :=
      measurableSet_le continuous_norm.measurable measurable_const
    have hm2 : MeasurableSet {W : EuclideanSpace ℝ (Fin d) | |inner ℝ u W| ≤ P.L} :=
      measurableSet_le (continuous_abs.comp (innerSL ℝ u).continuous).measurable measurable_const
    have hm3 : MeasurableSet {W : EuclideanSpace ℝ (Fin d) | |inner ℝ (dirUnit w) W| ≤ P.L} :=
      measurableSet_le (continuous_abs.comp (innerSL ℝ (dirUnit w)).continuous).measurable measurable_const
    exact (hm1.inter (hm2.inter hm3)).compl
  have hP_Drop : (stdGauss d Drop).toReal ≤ 5 * Real.exp (-P.L ^ 2 / 2) := by
    have hsub : Drop ⊆ {W | 2 * Real.sqrt (d : ℝ) * P.L ≤ ‖W‖} ∪
        ({W | P.L ≤ |inner ℝ u W|} ∪ {W | P.L ≤ |inner ℝ (dirUnit w) W|}) := by
      intro W hW; simp only [Drop, Set.mem_ofPred_eq, fltKeep, not_and_or, not_le] at hW
      rcases hW with h1 | h2 | h3
      · exact Or.inl h1.le
      · exact Or.inr (Or.inl h2.le)
      · exact Or.inr (Or.inr h3.le)
    have ht1 : (stdGauss d {W | 2 * Real.sqrt (d : ℝ) * P.L ≤ ‖W‖}).toReal ≤ Real.exp (-P.L ^ 2 / 2) := by
      have h1 := stdGauss_prob_norm_ge_two_sqrt_d (d := d) P.L_pos.le
      have hd1 : (1 : ℝ) ≤ (d : ℝ) := P.d_ge_one
      have hL2 : (1 : ℝ) ≤ P.L ^ 2 / 2 := by nlinarith [hL500]
      have h3 : -(d : ℝ) * (P.L ^ 2 - 1) ≤ -P.L ^ 2 / 2 := by
        have hpos : 0 ≤ P.L ^ 2 - 1 := by linarith
        have hmul := mul_le_mul_of_nonneg_right hd1 hpos
        linarith
      exact le_trans h1 (Real.exp_le_exp.mpr h3)
    have ht2 := stdGauss_prob_inner_ge hu.norm_le_one hL0.le
    have ht3 := stdGauss_prob_inner_ge (dirUnit_isUnitOrZero w).norm_le_one hL0.le
    have hu1 := le_trans (measure_mono (μ := stdGauss d) hsub)
      (le_trans (measure_union_le _ _) (add_le_add le_rfl (measure_union_le _ _)))
    have hfin : stdGauss d {W | 2 * Real.sqrt (d : ℝ) * P.L ≤ ‖W‖} +
        (stdGauss d {W | P.L ≤ |inner ℝ u W|} + stdGauss d {W | P.L ≤ |inner ℝ (dirUnit w) W|}) ≠ ⊤ :=
      ENNReal.add_ne_top.mpr ⟨measure_ne_top _ _, ENNReal.add_ne_top.mpr ⟨measure_ne_top _ _, measure_ne_top _ _⟩⟩
    have hto := ENNReal.toReal_mono hfin hu1
    rw [ENNReal.toReal_add (measure_ne_top _ _) (ENNReal.add_ne_top.mpr ⟨measure_ne_top _ _, measure_ne_top _ _⟩),
      ENNReal.toReal_add (measure_ne_top _ _) (measure_ne_top _ _)] at hto
    linarith
  -- Helper `U_fn W := radScale (m + A(R w + W/2)) * f(radProj ...)`:
  let U_fn : EuclideanSpace ℝ (Fin d) → ℝ := fun W =>
    radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)) *
      f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))
  have hU_nn : ∀ W, 0 ≤ U_fn W := fun W =>
    mul_nonneg (radScale_pos P.G _).le (hf.2.2 _ (radProj_mem_unitBall hG0 hG1 _)).1
  have hU_le : ∀ W, U_fn W ≤ 4 + 2 * ‖W‖ / Real.sqrt (d : ℝ) := fun W =>
    le_trans (mul_le_of_le_one_right (radScale_pos P.G _).le (hf.2.2 _ (radProj_mem_unitBall hG0 hG1 _)).2) (hrad_all W)
  have hU_int : Integrable U_fn (stdGauss d) := by
    have h1 := (scaledF_integrable P hf m A (1 / 2) w).sub (scaledP_integrable P m A (1 / 2) w)
    exact h1.congr (Filter.Eventually.of_forall fun W => by dsimp [U_fn]; unfold radExt; ring)
  -- (1) Bias of `Eψ`:
  have hEψ_bias : |Eψ - filterPsi P f m A f_r w| ≤ 21 * Real.exp (-P.L ^ 2 / 4) / P.h := by
    have hEψ_eq : Eψ = (scaledP P m A (1 / 2) w - f_r) / P.h +
        (∫ W, (if fltKeep P u w W then U_fn W else 0) ∂stdGauss d) / P.h := by
      dsimp only [Eψ]
      have hpt : ∀ W, f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * fltReadPsi P m A f_r u w W true +
          (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * fltReadPsi P m A f_r u w W false =
          (scaledP P m A (1 / 2) w - f_r) / P.h + (if fltKeep P u w W then U_fn W else 0) / P.h := fun W => by
        rw [hpsi_unclip W true, hpsi_unclip W false]
        by_cases hk : fltKeep P u w W <;> simp [hk, U_fn] <;> ring
      simp_rw [hpt]
      have hk_int : Integrable (fun W => (if fltKeep P u w W then U_fn W else 0) / P.h) (stdGauss d) :=
        ((hU_int.indicator hDrop_meas.compl).div_const P.h).congr
          (Filter.Eventually.of_forall fun W => by by_cases hk : fltKeep P u w W <;> simp [Drop, Set.indicator, hk])
      rw [integral_add (integrable_const _) hk_int, integral_const, probReal_univ, one_smul, integral_div]
    have hψ_eq : filterPsi P f m A f_r w = (scaledP P m A (1 / 2) w - f_r) / P.h + (∫ W, U_fn W ∂stdGauss d) / P.h := by
      unfold filterPsi scaledF scaledP
      have heq : ∫ W, radExt f P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)) ∂stdGauss d -
          ∫ W, radPenalty P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)) ∂stdGauss d =
          ∫ W, U_fn W ∂stdGauss d := by
        rw [← integral_sub (scaledF_integrable P hf m A (1 / 2) w) (scaledP_integrable P m A (1 / 2) w)]
        refine integral_congr_ae (Filter.Eventually.of_forall fun W => by dsimp [U_fn]; unfold radExt; ring)
      field_simp [hh0.ne']; linarith
    have hk_int : Integrable (fun W => if fltKeep P u w W then U_fn W else 0) (stdGauss d) :=
      (hU_int.indicator hDrop_meas.compl).congr
        (Filter.Eventually.of_forall fun W => by by_cases hk : fltKeep P u w W <;> simp [Drop, Set.indicator, hk])
    have hdiff : Eψ - filterPsi P f m A f_r w = -(∫ W, Drop.indicator U_fn W ∂stdGauss d) / P.h := by
      rw [hEψ_eq, hψ_eq]
      have hsub : ∫ W, (if fltKeep P u w W then U_fn W else 0) ∂stdGauss d - ∫ W, U_fn W ∂stdGauss d =
          -∫ W, Drop.indicator U_fn W ∂stdGauss d := by
        rw [← integral_sub hk_int hU_int, ← integral_neg]
        refine integral_congr_ae (Filter.Eventually.of_forall fun W => by
          by_cases hk : fltKeep P u w W <;> simp [Drop, Set.indicator, hk])
      field_simp [hh0.ne']; linarith
    rw [hdiff, abs_div, abs_neg, abs_of_pos hh0]
    refine div_le_div_of_nonneg_right ?_ hh0.le
    rw [abs_of_nonneg (integral_nonneg fun W => by by_cases hw : W ∈ Drop <;> simp [Set.indicator, hw, hU_nn W])]
    -- Cauchy–Schwarz on `1_Drop * (4 + 2 ‖W‖ / √d)`:
    have h1_int : Integrable (fun W => (Drop.indicator (fun _ => (1 : ℝ)) W) ^ 2) (stdGauss d) :=
      Integrable.of_bound ((measurable_const.indicator hDrop_meas).pow_const 2).aestronglyMeasurable 1
        (Filter.Eventually.of_forall fun W => by by_cases hw : W ∈ Drop <;> simp [Set.indicator, hw])
    have h2_int : Integrable (fun W => (4 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) ^ 2) (stdGauss d) :=
      Integrable.mono' ((integrable_const (32 : ℝ)).add ((stdGauss_integrable_norm_pow d 2).const_mul (8 / (d : ℝ))))
        ((continuous_const.add ((continuous_const.mul continuous_norm).div_const _)).pow 2).aestronglyMeasurable
        (Filter.Eventually.of_forall fun W => by
          rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
          have hsq : (2 * ‖W‖ / Real.sqrt (d : ℝ)) ^ 2 = 4 * ‖W‖ ^ 2 / (d : ℝ) := by
            rw [div_pow, mul_pow, Real.sq_sqrt hd0.le]; ring
          have h8 : 8 / (d : ℝ) * ‖W‖ ^ 2 = 2 * (4 * ‖W‖ ^ 2 / (d : ℝ)) := by ring
          have hnn_sq : 0 ≤ (4 - 2 * ‖W‖ / Real.sqrt (d : ℝ)) ^ 2 := sq_nonneg _
          dsimp only [Pi.add_apply]
          nlinarith only [hnn_sq, hsq, h8])
    have hdom_int : Integrable (fun W => Drop.indicator (fun _ => (1 : ℝ)) W * (4 + 2 * ‖W‖ / Real.sqrt (d : ℝ))) (stdGauss d) := by
      have hn1 : Integrable (fun W : EuclideanSpace ℝ (Fin d) => ‖W‖) (stdGauss d) :=
        (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun W => by simp)
      refine Integrable.mono' ((integrable_const (4 : ℝ)).add (hn1.const_mul (2 / Real.sqrt (d : ℝ))))
        ((measurable_const.indicator hDrop_meas).mul
          (continuous_const.add ((continuous_const.mul continuous_norm).div_const _)).measurable).aestronglyMeasurable
        (Filter.Eventually.of_forall fun W => by
          dsimp only [Pi.add_apply]
          by_cases hw : W ∈ Drop
          · have hnn : 0 ≤ 4 + 2 * ‖W‖ / Real.sqrt (d : ℝ) := by positivity
            simp only [Set.indicator, hw, ↓reduceIte, one_mul, Real.norm_eq_abs, abs_of_nonneg hnn]
            exact le_of_eq (by ring)
          · simp only [Set.indicator, hw, ↓reduceIte, zero_mul, norm_zero]
            exact add_nonneg (by norm_num) (by positivity))
    have hle1 : ∫ W, Drop.indicator U_fn W ∂stdGauss d ≤
        ∫ W, Drop.indicator (fun _ => (1 : ℝ)) W * (4 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) ∂stdGauss d :=
      integral_mono (hU_int.indicator hDrop_meas) hdom_int fun W => by
        by_cases hw : W ∈ Drop
        · simp only [Set.indicator, hw, ↓reduceIte, one_mul]; exact hU_le W
        · simp [Set.indicator, hw]
    have hcs := integral_mul_le_L2_norm (stdGauss d) h1_int h2_int hdom_int
    have hI1 : ∫ W, (Drop.indicator (fun _ => (1 : ℝ)) W) ^ 2 ∂stdGauss d = (stdGauss d Drop).toReal := by
      have hsq : (fun W => (Drop.indicator (fun _ => (1 : ℝ)) W) ^ 2) = Drop.indicator (fun _ => (1 : ℝ)) := by
        funext W; by_cases hw : W ∈ Drop <;> simp [Set.indicator, hw]
      rw [hsq, integral_indicator_const (1 : ℝ) hDrop_meas, smul_eq_mul, mul_one, Measure.real_def]
    have hI2 : ∫ W, (4 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) ^ 2 ∂stdGauss d ≤ 49 := by
      calc _ ≤ ∫ W, (32 + (8 / (d : ℝ)) * ‖W‖ ^ 2) ∂stdGauss d :=
            integral_mono h2_int ((integrable_const _).add ((stdGauss_integrable_norm_pow d 2).const_mul _)) fun W => by
              have hsq : (2 * ‖W‖ / Real.sqrt (d : ℝ)) ^ 2 = 4 * ‖W‖ ^ 2 / (d : ℝ) := by
                rw [div_pow, mul_pow, Real.sq_sqrt hd0.le]; ring
              have h8 : 8 / (d : ℝ) * ‖W‖ ^ 2 = 2 * (4 * ‖W‖ ^ 2 / (d : ℝ)) := by ring
              nlinarith [sq_nonneg (4 - 2 * ‖W‖ / Real.sqrt (d : ℝ)), hsq, h8]
        _ = 32 + (8 / (d : ℝ)) * (d : ℝ) := by
            rw [integral_add (integrable_const _) ((stdGauss_integrable_norm_pow d 2).const_mul _),
              integral_const, probReal_univ, one_smul, integral_const_mul, stdGauss_integral_norm_sq d]
        _ = 40 := by field_simp [hd0.ne']; ring
        _ ≤ 49 := by norm_num
    have hsq1 : Real.sqrt (stdGauss d Drop).toReal ≤ 3 * Real.exp (-P.L ^ 2 / 4) := by
      calc _ ≤ Real.sqrt (5 * Real.exp (-P.L ^ 2 / 2)) := Real.sqrt_le_sqrt hP_Drop
        _ = Real.sqrt 5 * Real.exp (-P.L ^ 2 / 4) := by
            rw [Real.sqrt_mul (by norm_num), ← Real.exp_half]; congr 2; ring
        _ ≤ 3 * Real.exp (-P.L ^ 2 / 4) := mul_le_mul_of_nonneg_right (Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩) (Real.exp_pos _).le
    have hsq2 : Real.sqrt (∫ W, (4 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) ^ 2 ∂stdGauss d) ≤ 7 := by
      calc _ ≤ Real.sqrt 49 := Real.sqrt_le_sqrt hI2
        _ = 7 := by rw [show (49 : ℝ) = 7 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    rw [hI1] at hcs
    calc _ ≤ Real.sqrt (stdGauss d Drop).toReal * Real.sqrt (∫ W, (4 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) ^ 2 ∂stdGauss d) := le_trans hle1 hcs
      _ ≤ (3 * Real.exp (-P.L ^ 2 / 4)) * 7 := mul_le_mul hsq1 hsq2 (Real.sqrt_nonneg _) (by positivity)
      _ = 21 * Real.exp (-P.L ^ 2 / 4) := by ring
  -- (2) Bias of `Em`:
  have hEm_bias : ‖Em - filterPsiGrad P f m A w‖ ≤ 500 * P.R * Real.sqrt (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h :=
    fltRead_Em_bias_aux P hf hrad_all hrad_keep hDrop_meas hP_Drop
  -- (3) Dual norm of operator bias `fltDualNormSq P u (EF - F) ≤ exp(-L²/4)`:
  have hEF_bias : fltDualNormSq P u (EF - fltTrueOp P f m A f_r u a x) ≤ Real.exp (-P.L ^ 2 / 4) :=
    fltRead_EF_bias_aux P hL14 hu hx_feas hx_ball hEψ_bias hEm_bias
  -- (4) Expected active play cost `≤ h * ψ(w) + 2 * h`:
  have hcost_w : ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) - ⨅ z : UnitBall d, f z.1) ∂stdGauss d ≤
      P.h * filterPsi P f m A f_r w + 2 * P.h := by
    have hfm : Measurable (fun W : EuclideanSpace ℝ (Fin d) =>
        f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) - ⨅ z : UnitBall d, f z.1) :=
      (hf.1.comp (continuous_radProj.measurable.comp
        (measurable_const.add ((matCLM A).continuous.measurable.comp
          (measurable_const.add (continuous_const_smul (1 / 2 : ℝ)).measurable))))).sub measurable_const
    have hf_int : Integrable (fun W => f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) - ⨅ z : UnitBall d, f z.1) (stdGauss d) :=
      Integrable.of_bound hfm.aestronglyMeasurable 2 (Filter.Eventually.of_forall fun W => by
        have hfb := hf.2.2 (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))
          (radProj_mem_unitBall hG0 hG1 (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))
        have hbdd : BddBelow (Set.range fun z : UnitBall d => f z.1) := ⟨0, by rintro _ ⟨z, rfl⟩; exact (hf.2.2 z.1 z.2).1⟩
        have hinf0 : 0 ≤ ⨅ z : UnitBall d, f z.1 := Real.iInf_nonneg fun z => (hf.2.2 z.1 z.2).1
        have hinf1 : ⨅ z : UnitBall d, f z.1 ≤ 1 := le_trans (ciInf_le hbdd ⟨0, zero_mem_unitBall⟩) (hf.2.2 0 zero_mem_unitBall).2
        rw [Real.norm_eq_abs, abs_le]; constructor <;> linarith)
    have hmono := integral_mono hf_int ((scaledF_integrable P hf m A (1 / 2) w).sub (integrable_const (⨅ z : UnitBall d, f z.1)))
      fun W => by dsimp only [Pi.sub_apply]; linarith [f_radProj_le_radExt hf hG0 hG1 (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))]
    change ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) - ⨅ z : UnitBall d, f z.1) ∂stdGauss d ≤
      ∫ W, (radExt f P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)) - ⨅ z : UnitBall d, f z.1) ∂stdGauss d at hmono
    rw [integral_sub (scaledF_integrable P hf m A (1 / 2) w) (integrable_const _), integral_const, probReal_univ, one_smul] at hmono
    have hF_eq : scaledF P f m A (1 / 2) w = f_r + P.h * filterPsi P f m A f_r w := by
      unfold filterPsi; field_simp [hh0.ne']; ring
    have hF0_le : scaledF P f m A (1 / 2) 0 ≤ radMin f P.G + P.h := by
      have h1 := convex_lip_stdGauss_scale_le (radExt_convexOn hf hG0 hG1)
        (fun x y => radExt_lipschitz hf hG0 hG1 x y) m A (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
      have hsc : scaledF P f m A (1 / 2) 0 = ∫ W, radExt f P.G (m + matApply A ((1 / 2 : ℝ) • W)) ∂stdGauss d := by
        unfold scaledF; simp
      rw [hsc]; exact le_trans h1 hgf.mean_le
    have hfr_hi : f_r - radMin f P.G ≤ 5 * P.h / 4 := by linarith [(abs_le.mp href).2]
    have hrad_gap := (radMin_bounds hf hG0 hG1).2.2
    have hδh : radDelta P.G ≤ P.h / 4 := by unfold radDelta; linarith [P.h_ge_G_div_100]
    change ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) - ⨅ z : UnitBall d, f z.1) ∂stdGauss d ≤
      scaledF P f m A (1 / 2) w - ⨅ z : UnitBall d, f z.1 at hmono
    rw [hF_eq] at hmono; linarith
  exact ⟨hEψ_bias, hEm_bias, hEF_bias, hcost_w⟩

end FilterRead

/-! ### Part 2: Single-Level Projected SMD (`filterLevelPadKernel`, Precision & Run Cost) -/

section FilterLevelSMD

variable {d : ℕ}

/-- State of the padded single-level projected SMD kernel: `(inp, j, stepIdx, x, alive)`. -/
abbrev FltRunState (d : ℕ) := FltIn d × ℕ × ℕ × FltState d × Bool

/-- Initial state of `filterLevelPadKernel` at `(inp, j)`. -/
noncomputable def filterLevelInit (P : StageParams d) (p : FltIn d × ℕ) : FltRunState d :=
  by classical exact (p.1, p.2, 0, (0, fltR0 P, 0), decide (FltInValid P p.1))

lemma measurable_filterLevelInit (P : StageParams d) : Measurable (filterLevelInit P) := by
  classical
  have hv : MeasurableSet {p : FltIn d × ℕ | FltInValid P p.1} :=
    measurable_fst (measurableSet_fltInValid P)
  have hb : Measurable (fun p : FltIn d × ℕ => decide (FltInValid P p.1)) := by
    have heq : (fun p : FltIn d × ℕ => decide (FltInValid P p.1)) =
        fun p => if FltInValid P p.1 then true else false := funext fun p => by by_cases h : FltInValid P p.1 <;> simp [h]
    rw [heq]; exact Measurable.ite hv measurable_const measurable_const
  exact measurable_fst.prodMk (measurable_snd.prodMk (measurable_const.prodMk (measurable_const.prodMk hb)))

/-- One step of the padded single-level projected SMD (`1` active play iff `alive ∧ stepIdx < fltSteps P j`). -/
noncomputable def filterLevelStepSM (P : StageParams d) : GaussStepMachine d (FltRunState d) where
  act st W :=
    if st.2.2.2.2 = true ∧ st.2.2.1 < fltSteps P st.2.1 then
      let m := st.1.1; let A := st.1.2.1; let x := st.2.2.2.1
      radProj P.G (m + matApply A (P.R • (x.2.1⁻¹ • x.1) + (1 / 2 : ℝ) • W))
    else 0
  active st := st.2.2.2.2 = true ∧ st.2.2.1 < fltSteps P st.2.1
  upd st W b := by
    classical
    exact
      if st.2.2.2.2 = true ∧ st.2.2.1 < fltSteps P st.2.1 then
        let inp := st.1; let m := inp.1; let A := inp.2.1; let f_r := inp.2.2.1
        let u := inp.2.2.2.1; let a := inp.2.2.2.2
        let j := st.2.1; let k := st.2.2.1; let x := st.2.2.2.1
        let w := x.2.1⁻¹ • x.1
        let ψt := fltReadPsi P m A f_r u w W b
        let mt := fltReadGrad P m A u w W b
        let Fhat := fltStochOp P u a x ψt mt
        let η := fltEta P j
        let x' := fltFeasProj P m A u (x - η • fltInvScale P u Fhat)
        let alive' := decide (fltNormSq P u (x' - (0, fltR0 P, 0)) ≤ fltBstar ^ 2)
        (inp, j, k + 1, x', alive')
      else (st.1, st.2.1, st.2.2.1 + 1, st.2.2.2.1, st.2.2.2.2)
  act_mem st W := by
    by_cases h : st.2.2.2.2 = true ∧ st.2.2.1 < fltSteps P st.2.1
    · simp only [h, and_self, ↓reduceIte]; exact radProj_mem_unitBall P.hG0 P.hG1 _
    · simp only [h, ↓reduceIte]; exact zero_mem_unitBall
  act_meas := by
    let S := FltRunState d × EuclideanSpace ℝ (Fin d)
    have hact_set : MeasurableSet {p : S | p.1.2.2.2.2 = true ∧ p.1.2.2.1 < fltSteps P p.1.2.1} := by
      have hm1 : Measurable (fun p : S => p.1.2.2.2.2) :=
        measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_fst)))
      have hm2 : Measurable (fun p : S => (p.1.2.1, p.1.2.2.1)) :=
        (measurable_fst.comp (measurable_snd.comp measurable_fst)).prodMk
          (measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_fst)))
      exact (hm1 (measurableSet_singleton true)).inter
        (hm2 (t := {q : ℕ × ℕ | q.2 < fltSteps P q.1}) MeasurableSet.of_discrete)
    have hm : Measurable (fun p : S => p.1.1.1) := measurable_fst.comp (measurable_fst.comp measurable_fst)
    have hA : Measurable (fun p : S => p.1.1.2.1) :=
      measurable_fst.comp (measurable_snd.comp (measurable_fst.comp measurable_fst))
    have hx : Measurable (fun p : S => p.1.2.2.2.1) :=
      measurable_fst.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_fst)))
    have hw : Measurable (fun p : S => p.1.2.2.2.1.2.1⁻¹ • p.1.2.2.2.1.1) :=
      ((measurable_fst.comp (measurable_snd.comp hx)).inv).smul (measurable_fst.comp hx)
    have harg : Measurable (fun p : S => p.1.1.1 + matApply p.1.1.2.1 (P.R • (p.1.2.2.2.1.2.1⁻¹ • p.1.2.2.2.1.1) + (1 / 2 : ℝ) • p.2)) :=
      hm.add (measurable_matApply_pair.comp
        (hA.prodMk ((hw.const_smul P.R).add (measurable_snd.const_smul (1 / 2 : ℝ)))))
    exact Measurable.ite hact_set (continuous_radProj.measurable.comp harg) measurable_const
  active_meas := by
    have hm1 : Measurable (fun st : FltRunState d => st.2.2.2.2) :=
      measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))
    have hm2 : Measurable (fun st : FltRunState d => (st.2.1, st.2.2.1)) :=
      (measurable_fst.comp measurable_snd).prodMk
        (measurable_fst.comp (measurable_snd.comp measurable_snd))
    exact (hm1 (measurableSet_singleton true)).inter
      (hm2 (t := {q : ℕ × ℕ | q.2 < fltSteps P q.1}) MeasurableSet.of_discrete)
  upd_meas := by
    classical
    let S := (FltRunState d × EuclideanSpace ℝ (Fin d)) × Bool
    have hst : Measurable (fun p : S => p.1.1) := measurable_fst.comp measurable_fst
    have hW : Measurable (fun p : S => p.1.2) := measurable_snd.comp measurable_fst
    have hb : Measurable (fun p : S => p.2) := measurable_snd
    have hinp : Measurable (fun p : S => p.1.1.1) := measurable_fst.comp hst
    have hm : Measurable (fun p : S => p.1.1.1.1) := measurable_fst.comp hinp
    have hA : Measurable (fun p : S => p.1.1.1.2.1) := measurable_fst.comp (measurable_snd.comp hinp)
    have hfr : Measurable (fun p : S => p.1.1.1.2.2.1) :=
      measurable_fst.comp (measurable_snd.comp (measurable_snd.comp hinp))
    have hu : Measurable (fun p : S => p.1.1.1.2.2.2.1) :=
      measurable_fst.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp hinp)))
    have ha : Measurable (fun p : S => p.1.1.1.2.2.2.2) :=
      measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp hinp)))
    have hj : Measurable (fun p : S => p.1.1.2.1) := measurable_fst.comp (measurable_snd.comp hst)
    have hk : Measurable (fun p : S => p.1.1.2.2.1) :=
      measurable_fst.comp (measurable_snd.comp (measurable_snd.comp hst))
    have hx : Measurable (fun p : S => p.1.1.2.2.2.1) :=
      measurable_fst.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp hst)))
    have hal : Measurable (fun p : S => p.1.1.2.2.2.2) :=
      measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp hst)))
    have hact_set : MeasurableSet {p : S | p.1.1.2.2.2.2 = true ∧ p.1.1.2.2.1 < fltSteps P p.1.1.2.1} := by
      have hjk := hj.prodMk hk
      exact (hal (measurableSet_singleton true)).inter
        (hjk (t := {q : ℕ × ℕ | q.2 < fltSteps P q.1}) MeasurableSet.of_discrete)
    have hw : Measurable (fun p : S => p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) :=
      ((measurable_fst.comp (measurable_snd.comp hx)).inv).smul (measurable_fst.comp hx)
    have hkeep : MeasurableSet {p : S | fltKeep P p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2} := by
      have h1 : MeasurableSet {p : S | ‖p.1.2‖ ≤ 2 * Real.sqrt (d : ℝ) * P.L} := measurableSet_le hW.norm measurable_const
      have h2 : MeasurableSet {p : S | |inner ℝ p.1.1.1.2.2.2.1 p.1.2| ≤ P.L} :=
        measurableSet_le (continuous_abs.measurable.comp (continuous_inner.measurable.comp (hu.prodMk hW))) measurable_const
      have h3 : MeasurableSet {p : S | |inner ℝ (dirUnit (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1)) p.1.2| ≤ P.L} :=
        measurableSet_le (continuous_abs.measurable.comp (continuous_inner.measurable.comp ((measurable_dirUnit.comp hw).prodMk hW))) measurable_const
      exact h1.inter (h2.inter h3)
    have hX : Measurable (fun p : S => p.1.1.1.1 + matApply p.1.1.1.2.1 (P.R • (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) + (1 / 2 : ℝ) • p.1.2)) :=
      hm.add (measurable_matApply_pair.comp (hA.prodMk ((hw.const_smul P.R).add (hW.const_smul (1 / 2 : ℝ)))))
    have hrad : Measurable (fun p : S => radScale P.G (p.1.1.1.1 + matApply p.1.1.1.2.1 (P.R • (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) + (1 / 2 : ℝ) • p.1.2))) :=
      measurable_const.max (hX.norm.div_const (radBase P.G))
    have hb_real : Measurable (fun p : S => if p.2 then (1 : ℝ) else 0) :=
      Measurable.ite (hb (measurableSet_singleton true)) measurable_const measurable_const
    have hP_val : Measurable (fun p : S => scaledP P p.1.1.1.1 p.1.1.1.2.1 (1 / 2) (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1)) :=
      meas_comp_eq_pf (measurable_scaledP_joint P (1 / 2)) (hm.prodMk (hA.prodMk hw)) (fun _ => rfl)
    have hP_grad : Measurable (fun p : S => scaledPGrad P p.1.1.1.1 p.1.1.1.2.1 (1 / 2) (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1)) :=
      meas_comp_eq_pf (measurable_scaledPGrad_joint P (1 / 2)) (hm.prodMk (hA.prodMk hw)) (fun _ => rfl)
    have hψt : Measurable (fun p : S => fltReadPsi P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.1 p.1.1.1.2.2.2.1
        (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2) := by
      unfold fltReadPsi
      exact measurable_const.max (measurable_const.min
        (((hP_val.sub hfr).div_const P.h).add
          (Measurable.ite hkeep (((measurable_const.min hrad).mul hb_real).div_const P.h) measurable_const)))
    have hmt : Measurable (fun p : S => fltReadGrad P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.2.1
        (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2) := by
      unfold fltReadGrad
      exact (hP_grad.const_smul (P.h)⁻¹).add
        (Measurable.ite hkeep (((((measurable_const.min hrad).const_mul (2 * P.R)).mul hb_real).div_const P.h).smul hW)
          measurable_const)
    have hFhat : Measurable (fun p : S => fltStochOp P p.1.1.1.2.2.2.1 p.1.1.1.2.2.2.2 p.1.1.2.2.2.1
        (fltReadPsi P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.1 p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2)
        (fltReadGrad P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2)) := by
      unfold fltStochOp
      have hp : Measurable (fun p : S => p.1.1.2.2.2.1.1) := measurable_fst.comp hx
      have hr : Measurable (fun p : S => p.1.1.2.2.2.1.2.1) := measurable_fst.comp (measurable_snd.comp hx)
      have hq : Measurable (fun p : S => p.1.1.2.2.2.1.2.2) := measurable_snd.comp (measurable_snd.comp hx)
      have hc1 : Measurable (fun p : S => projPerp p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.1 - p.1.1.1.2.2.2.2) +
          fltRhoU P • projU p.1.1.1.2.2.2.1 p.1.1.2.2.2.1.1 + p.1.1.2.2.2.1.2.2 •
            fltReadGrad P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2) :=
        ((measurable_projPerp_joint.comp (hu.prodMk (hp.sub ha))).add
          ((measurable_projU_joint.comp (hu.prodMk hp)).const_smul (fltRhoU P))).add (hq.smul hmt)
      have hPen_m : Measurable (fun p : S => fltPen (fltMp P) p.1.1.2.2.2.1.2.2) :=
        ((hq.pow_const 2).div_const 2).add (hq.pow_const (fltMp P))
      have hPen'_m : Measurable (fun p : S => fltPen' (fltMp P) p.1.1.2.2.2.1.2.2) :=
        hq.add ((hq.pow_const (fltMp P - 1)).const_mul (fltMp P : ℝ))
      have hc2 : Measurable (fun p : S => fltOmega * p.1.1.2.2.2.1.2.1 + fltB +
          p.1.1.2.2.2.1.2.2 * (fltReadPsi P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.1 p.1.1.1.2.2.2.1
            (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2 - 2 -
            inner ℝ (fltReadGrad P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.2.1
              (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2) (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1)) -
          fltPen (fltMp P) p.1.1.2.2.2.1.2.2) :=
        (((hr.const_mul fltOmega).add measurable_const).add
          (hq.mul ((hψt.sub measurable_const).sub (continuous_inner.measurable.comp (hmt.prodMk hw))))).sub hPen_m
      have hc3 : Measurable (fun p : S => -p.1.1.2.2.2.1.2.1 * (fltReadPsi P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.1
          p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2 - 2 - fltPen' (fltMp P) p.1.1.2.2.2.1.2.2)) :=
        hr.neg.mul ((hψt.sub measurable_const).sub hPen'_m)
      exact hc1.prodMk (hc2.prodMk hc3)
    have hη : Measurable (fun p : S => fltEta P p.1.1.2.1) := (Measurable.of_discrete (f := fltEta P)).comp hj
    have hinvF : Measurable (fun p : S => fltInvScale P p.1.1.1.2.2.2.1
        (fltStochOp P p.1.1.1.2.2.2.1 p.1.1.1.2.2.2.2 p.1.1.2.2.2.1
          (fltReadPsi P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.1 p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2)
          (fltReadGrad P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2))) := by
      unfold fltInvScale
      have hF1 := measurable_fst.comp hFhat
      have hF2 := measurable_fst.comp (measurable_snd.comp hFhat)
      have hF3 := measurable_snd.comp (measurable_snd.comp hFhat)
      exact ((measurable_projPerp_joint.comp (hu.prodMk hF1)).add
        ((measurable_projU_joint.comp (hu.prodMk hF1)).const_smul (fltRhoU P)⁻¹)).prodMk
        (hF2.prodMk (hF3.const_mul (fltSigmaQ P)⁻¹))
    have hpre : Measurable (fun p : S => p.1.1.2.2.2.1 - fltEta P p.1.1.2.1 • fltInvScale P p.1.1.1.2.2.2.1
        (fltStochOp P p.1.1.1.2.2.2.1 p.1.1.1.2.2.2.2 p.1.1.2.2.2.1
          (fltReadPsi P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.1 p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2)
          (fltReadGrad P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2))) :=
      hx.sub (hη.smul hinvF)
    have hx' : Measurable (fun p : S => fltFeasProj P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.2.1
        (p.1.1.2.2.2.1 - fltEta P p.1.1.2.1 • fltInvScale P p.1.1.1.2.2.2.1
          (fltStochOp P p.1.1.1.2.2.2.1 p.1.1.1.2.2.2.2 p.1.1.2.2.2.1
            (fltReadPsi P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.1 p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2)
            (fltReadGrad P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2)))) :=
      meas_comp_eq_pf (measurable_fltFeasProj_joint P) (hm.prodMk (hA.prodMk (hu.prodMk hpre))) (fun _ => rfl)
    have hns : Measurable (fun p : S => fltNormSq P p.1.1.1.2.2.2.1 (fltFeasProj P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.2.1
        (p.1.1.2.2.2.1 - fltEta P p.1.1.2.1 • fltInvScale P p.1.1.1.2.2.2.1
          (fltStochOp P p.1.1.1.2.2.2.1 p.1.1.1.2.2.2.2 p.1.1.2.2.2.1
            (fltReadPsi P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.1 p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2)
            (fltReadGrad P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2))) - (0, fltR0 P, 0))) := by
      unfold fltNormSq
      have hd' := hx'.sub (measurable_const (a := ((0 : EuclideanSpace ℝ (Fin d)), fltR0 P, (0 : ℝ))))
      have hpp := measurable_projPerp_joint.comp (hu.prodMk (measurable_fst.comp hd'))
      have hpu := measurable_projU_joint.comp (hu.prodMk (measurable_fst.comp hd'))
      have hr' := measurable_fst.comp (measurable_snd.comp hd')
      have hq' := measurable_snd.comp (measurable_snd.comp hd')
      exact (((hpp.norm.pow_const 2).add ((hpu.norm.pow_const 2).const_mul (fltRhoU P))).add (hr'.pow_const 2)).add
        ((hq'.pow_const 2).const_mul (fltSigmaQ P))
    have hal' : Measurable (fun p : S => decide (fltNormSq P p.1.1.1.2.2.2.1 (fltFeasProj P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.2.1
        (p.1.1.2.2.2.1 - fltEta P p.1.1.2.1 • fltInvScale P p.1.1.1.2.2.2.1
          (fltStochOp P p.1.1.1.2.2.2.1 p.1.1.1.2.2.2.2 p.1.1.2.2.2.1
            (fltReadPsi P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.1 p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2)
            (fltReadGrad P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2))) - (0, fltR0 P, 0)) ≤ fltBstar ^ 2)) := by
      have hset := measurableSet_le hns (measurable_const (a := fltBstar ^ 2))
      have heq : (fun p : S => decide (fltNormSq P p.1.1.1.2.2.2.1 (fltFeasProj P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.2.1
          (p.1.1.2.2.2.1 - fltEta P p.1.1.2.1 • fltInvScale P p.1.1.1.2.2.2.1
            (fltStochOp P p.1.1.1.2.2.2.1 p.1.1.1.2.2.2.2 p.1.1.2.2.2.1
              (fltReadPsi P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.1 p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2)
              (fltReadGrad P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2))) - (0, fltR0 P, 0)) ≤ fltBstar ^ 2)) =
          fun p => if fltNormSq P p.1.1.1.2.2.2.1 (fltFeasProj P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.2.1
            (p.1.1.2.2.2.1 - fltEta P p.1.1.2.1 • fltInvScale P p.1.1.1.2.2.2.1
              (fltStochOp P p.1.1.1.2.2.2.1 p.1.1.1.2.2.2.2 p.1.1.2.2.2.1
                (fltReadPsi P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.1 p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2)
                (fltReadGrad P p.1.1.1.1 p.1.1.1.2.1 p.1.1.1.2.2.2.1 (p.1.1.2.2.2.1.2.1⁻¹ • p.1.1.2.2.2.1.1) p.1.2 p.2))) - (0, fltR0 P, 0)) ≤ fltBstar ^ 2 then true else false :=
        funext fun p => by split_ifs with h <;> simp [h]
      rw [heq]; exact Measurable.ite hset measurable_const measurable_const
    have hk1 : Measurable (fun p : S => p.1.1.2.2.1 + 1) := (Measurable.of_discrete (f := fun n : ℕ => n + 1)).comp hk
    exact Measurable.ite hact_set
      (hinp.prodMk (hj.prodMk (hk1.prodMk (hx'.prodMk hal'))))
      (hinp.prodMk (hj.prodMk (hk1.prodMk (hx.prodMk hal))))

/-- Single-step halting kernel for projected SMD (`1` play). -/
noncomputable def filterLevelStepKernel (P : StageParams d) :
    HaltingKernel d 1 (FltRunState d) (FltRunState d) :=
  (filterLevelStepSM P).toHaltingKernel

/-- Output readout map for `filterLevelPadKernel`: `p_⊥ + a_U` on survival, `a_U` on early stop. -/
noncomputable def filterLevelOut (st : FltRunState d) : EuclideanSpace ℝ (Fin d) :=
  if st.2.2.2.2 = true then
    projPerp st.1.2.2.2.1 st.2.2.2.1.1 + projU st.1.2.2.2.1 st.1.2.2.2.2
  else projU st.1.2.2.2.1 st.1.2.2.2.2

lemma measurable_filterLevelOut : Measurable (filterLevelOut (d := d)) := by
  have hu : Measurable (fun st : FltRunState d => st.1.2.2.2.1) :=
    measurable_fst.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_fst)))
  have ha : Measurable (fun st : FltRunState d => st.1.2.2.2.2) :=
    measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_fst)))
  have hp : Measurable (fun st : FltRunState d => st.2.2.2.1.1) :=
    measurable_fst.comp (measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_snd)))
  have hal : Measurable (fun st : FltRunState d => st.2.2.2.2) :=
    measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))
  exact Measurable.ite (hal (measurableSet_singleton true))
    ((measurable_projPerp_joint.comp (hu.prodMk hp)).add (measurable_projU_joint.comp (hu.prodMk ha)))
    (measurable_projU_joint.comp (hu.prodMk ha))

/-- Padded single-level projected SMD kernel (`budget = 1 * fltSteps P (fltJ1 P)`):
takes `(inp, j)` with `j ≤ fltJ1 P`, runs `fltSteps P j` active steps followed by zero-play no-ops,
and outputs `v_j ∈ ℝ^d`! -/
noncomputable def filterLevelPadKernel (P : StageParams d) :
    HaltingKernel d (1 * fltSteps P (fltJ1 P)) (FltIn d × ℕ) (EuclideanSpace ℝ (Fin d)) :=
  ((iterKernel (filterLevelStepKernel P) (fltSteps P (fltJ1 P))).comapIn
    (filterLevelInit P) (measurable_filterLevelInit P)).mapOut
    filterLevelOut measurable_filterLevelOut

/-- Elementary reciprocal step inequality (`main.tex` line 1905):
for `r₀ > 0`, `r ≥ r₀`, `r' ≥ max r₀ (r - z)`, `1 / r' - 1 / r ≤ z / r² + z² / r₀³`. -/
private lemma inv_r_step_le {r₀ r r' z : ℝ} (hr₀ : 0 < r₀) (hr : r₀ ≤ r) (hr' : max r₀ (r - z) ≤ r') :
    1 / r' - 1 / r ≤ z / r ^ 2 + z ^ 2 / r₀ ^ 3 := by
  have hr_pos : 0 < r := lt_of_lt_of_le hr₀ hr
  have hr'_pos : 0 < r' := lt_of_lt_of_le hr₀ (le_trans (le_max_left _ _) hr')
  by_cases hrz : r₀ ≤ r - z
  · have hrz_pos : 0 < r - z := lt_of_lt_of_le hr₀ hrz
    have h1 : 1 / r' ≤ 1 / (r - z) := one_div_le_one_div_of_le hrz_pos (le_trans (le_max_right _ _) hr')
    have hid : 1 / (r - z) - 1 / r = z / r ^ 2 + z ^ 2 / (r ^ 2 * (r - z)) := by
      field_simp [hrz_pos.ne', hr_pos.ne']; ring
    have hden : r₀ ^ 3 ≤ r ^ 2 * (r - z) := by
      have hsq : r₀ ^ 2 ≤ r ^ 2 := pow_le_pow_left₀ hr₀.le hr 2
      calc r₀ ^ 3 = r₀ ^ 2 * r₀ := by ring
        _ ≤ r ^ 2 * (r - z) := mul_le_mul hsq hrz hr₀.le (sq_nonneg r)
    have h2 : z ^ 2 / (r ^ 2 * (r - z)) ≤ z ^ 2 / r₀ ^ 3 :=
      div_le_div_of_nonneg_left (sq_nonneg z) (pow_pos hr₀ 3) hden
    linarith
  · push Not at hrz
    have h1 : 1 / r' ≤ 1 / r₀ := one_div_le_one_div_of_le hr₀ (le_trans (le_max_left _ _) hr')
    have hd_nn : 0 ≤ r - r₀ := sub_nonneg.mpr hr
    have hd_lt : r - r₀ < z := by linarith
    have hid : 1 / r₀ - 1 / r = (r - r₀) / r ^ 2 + (r - r₀) ^ 2 / (r ^ 2 * r₀) := by
      field_simp [hr₀.ne', hr_pos.ne']; ring
    have ht1 : (r - r₀) / r ^ 2 ≤ z / r ^ 2 := div_le_div_of_nonneg_right hd_lt.le (sq_nonneg r)
    have ht2 : (r - r₀) ^ 2 / (r ^ 2 * r₀) ≤ z ^ 2 / r₀ ^ 3 := by
      have hnum : (r - r₀) ^ 2 ≤ z ^ 2 := pow_le_pow_left₀ hd_nn hd_lt.le 2
      have hden : r₀ ^ 3 ≤ r ^ 2 * r₀ := by
        have hsq : r₀ ^ 2 ≤ r ^ 2 := pow_le_pow_left₀ hr₀.le hr 2
        calc r₀ ^ 3 = r₀ ^ 2 * r₀ := by ring
          _ ≤ r ^ 2 * r₀ := mul_le_mul_of_nonneg_right hsq hr₀.le
      exact div_le_div₀ (sq_nonneg z) hnum (pow_pos hr₀ 3) hden
    linarith

/-- No upper clipping on the dual coordinate (`eq:radial` part 2, `main.tex` lines 1856–1864):
for `q ∈ [0, 2]`, `r ∈ [r₀, B_* + 1]`, `|ψt - 2| ≤ H_c`, `η ≤ fltEta P 0`,
`q + (η r / σ_q) (ψt - 2 - P'(q)) ≤ 2`! -/
private lemma flt_dual_pre_le_two (P : StageParams d) (hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L)
    {j : ℕ} {q r ψt : ℝ} (hq0 : 0 ≤ q) (hq2 : q ≤ 2) (hr0 : 0 < r) (hrB : r ≤ fltBstar + 1)
    (hψ : |ψt - 2| ≤ fltHc P) :
    let η := fltEta P j
    q + (η * r / fltSigmaQ P) * (ψt - 2 - fltPen' (fltMp P) q) ≤ 2 := by
  intro η
  have hL500 : 500000 ≤ P.L := by linarith
  have hm2 : 2 ≤ fltMp P := fltMp_ge_two P
  have ⟨hHc_le, h2mp_le, hmp_le⟩ := fltMp_bounds P hL500
  have hd0 := P.d_pos; have hL0 := P.L_pos; have hL1 := P.L_ge_one; have hh0 := P.h_pos; have hh1 := P.h_le_cent
  have hη0 : 0 < η := fltEta_pos P j
  have hσ0 : 0 < fltSigmaQ P := fltSigmaQ_pos P
  -- Step 1: `ψt - 2 ≤ H_c ≤ fltPen' (fltMp P) 2`, so at `q = 2` the expression is `≤ 2`:
  have hPen'2 : fltHc P ≤ fltPen' (fltMp P) 2 := by
    unfold fltPen'
    have h1 : (2 : ℝ) ^ (fltMp P - 1) ≤ (fltMp P : ℝ) * (2 : ℝ) ^ (fltMp P - 1) := by
      have hm1 : (1 : ℝ) ≤ (fltMp P : ℝ) := Nat.one_le_cast.mpr (by omega)
      nlinarith [pow_nonneg (by norm_num : (0 : ℝ) ≤ 2) (fltMp P - 1)]
    linarith
  -- Step 2: Check Lipschitz constant of `fltPen' (fltMp P)` on `[0, 2]`:
  -- `fltPen' 2 - fltPen' q ≤ (1 + 16 L² H_c) * (2 - q)`:
  have hPen'_lip : fltPen' (fltMp P) 2 - fltPen' (fltMp P) q ≤ (1 + 16 * P.L ^ 2 * fltHc P) * (2 - q) := by
    rcases eq_or_lt_of_le hq2 with rfl | hlt
    · simp
    · obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope (fltPen' (fltMp P)) _ hlt
        (fun x _ => (hasDerivAt_fltPen' hm2 x).continuousAt.continuousWithinAt) (fun x _ => hasDerivAt_fltPen' hm2 x)
      have hpos : 0 < 2 - q := sub_pos.mpr hlt
      have heq : fltPen' (fltMp P) 2 - fltPen' (fltMp P) q = fltPen'' (fltMp P) c * (2 - q) := by
        field_simp [hpos.ne'] at hslope; linarith
      have hc0 : 0 ≤ c := le_trans hq0 hc.1.le
      have hc2 : c ≤ 2 := hc.2.le
      have hP''_le : fltPen'' (fltMp P) c ≤ 1 + 16 * P.L ^ 2 * fltHc P := by
        unfold fltPen''
        have h1 : c ^ (fltMp P - 2) ≤ (2 : ℝ) ^ (fltMp P - 2) := pow_le_pow_left₀ hc0 hc2 _
        have h2 : (2 : ℝ) ^ (fltMp P - 2) ≤ fltHc P := by
          have hm_sp : fltMp P = (fltMp P - 2) + 2 := by omega
          have hpow : (2 : ℝ) ^ fltMp P = 4 * (2 : ℝ) ^ (fltMp P - 2) := by
            calc (2 : ℝ) ^ fltMp P = (2 : ℝ) ^ ((fltMp P - 2) + 2) := by rw [← hm_sp]
              _ = (2 : ℝ) ^ (fltMp P - 2) * (2 : ℝ) ^ 2 := pow_add _ _ _
              _ = 4 * (2 : ℝ) ^ (fltMp P - 2) := by ring
          linarith
        have h3 : (fltMp P : ℝ) * ((fltMp P - 1 : ℕ) : ℝ) ≤ 16 * P.L ^ 2 := by
          have hm1 : ((fltMp P - 1 : ℕ) : ℝ) ≤ 4 * P.L :=
            le_trans (Nat.cast_le.mpr (Nat.sub_le _ _)) hmp_le
          have := mul_le_mul hmp_le hm1 (Nat.cast_nonneg _) (by positivity)
          linarith [show (4 * P.L) * (4 * P.L) = 16 * P.L ^ 2 by ring]
        have h4 := mul_le_mul h3 (le_trans h1 h2) (by positivity) (by positivity)
        linarith
      rw [heq]; exact mul_le_mul_of_nonneg_right hP''_le hpos.le
  -- Step 3: Check `(η * r / σ_q) * (1 + 16 L² H_c) ≤ 1`:
  have hstep_le1 : (η * r / fltSigmaQ P) * (1 + 16 * P.L ^ 2 * fltHc P) ≤ 1 := by
    have hη_le : η ≤ P.h ^ 2 / ((d : ℝ) * P.R ^ 2 * P.L ^ 104) := by
      dsimp [η]; unfold fltEta fltVs
      have h2j : ((2 : ℝ)⁻¹) ^ j ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
      have h1 : ((2 : ℝ)⁻¹) ^ j / (P.L ^ 4 * ((d : ℝ) * P.R ^ 2 * P.L ^ 100 / P.h ^ 2)) ≤
          1 / (P.L ^ 4 * ((d : ℝ) * P.R ^ 2 * P.L ^ 100 / P.h ^ 2)) :=
        div_le_div_of_nonneg_right h2j (by positivity [hd0, P.R_pos, hL0, hh0])
      refine le_trans h1 (le_of_eq ?_)
      field_simp [hd0.ne', P.R_pos.ne', hL0.ne', hh0.ne']
    have hσ_inv : (fltSigmaQ P)⁻¹ ≤ 8 * (d : ℝ) * P.R ^ 2 * P.L ^ 18 := by
      unfold fltSigmaQ; rw [one_div, inv_inv]
      have hK_le := stageK_le_two_sqrt_d_L6 P
      have hsq3 : (Real.sqrt (d : ℝ)) ^ 3 ≤ (d : ℝ) * P.R ^ 2 := by
        rw [pow_succ, Real.sq_sqrt hd0.le]
        have hsq1 : 1 ≤ Real.sqrt (d : ℝ) := by rw [Real.le_sqrt (by norm_num) hd0.le]; norm_num; exact P.hd
        have hR : P.R = Real.sqrt (d : ℝ) := rfl
        rw [hR]; exact mul_le_mul_of_nonneg_left (by nlinarith) hd0.le
      calc (P.K : ℝ) ^ 3 ≤ (2 * Real.sqrt (d : ℝ) * P.L ^ 6) ^ 3 := pow_le_pow_left₀ (stageK_pos P).le hK_le 3
        _ = 8 * (Real.sqrt (d : ℝ)) ^ 3 * P.L ^ 18 := by ring
        _ ≤ 8 * ((d : ℝ) * P.R ^ 2) * P.L ^ 18 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hsq3 (by norm_num)) (by positivity)
        _ = 8 * (d : ℝ) * P.R ^ 2 * P.L ^ 18 := by ring
    have hP''_bd : 1 + 16 * P.L ^ 2 * fltHc P ≤ 17 * P.L ^ 6 / P.h := by
      unfold fltHc
      have h1 : 1 ≤ P.L ^ 6 / P.h := by
        rw [one_le_div hh0]; have : 1 ≤ P.L ^ 6 := one_le_pow₀ hL1; linarith
      have heq : 16 * P.L ^ 2 * (P.L ^ 4 / P.h) = 16 * (P.L ^ 6 / P.h) := by ring
      have h17 : 17 * P.L ^ 6 / P.h = P.L ^ 6 / P.h + 16 * (P.L ^ 6 / P.h) := by ring
      linarith only [h1, heq, h17]
    have hr_bd : r ≤ 2 * (10 : ℝ) ^ (18 : ℕ) := by unfold fltBstar at hrB; norm_num at hrB ⊢; linarith
    calc (η * r / fltSigmaQ P) * (1 + 16 * P.L ^ 2 * fltHc P)
        = η * r * (fltSigmaQ P)⁻¹ * (1 + 16 * P.L ^ 2 * fltHc P) := by ring
      _ ≤ (P.h ^ 2 / ((d : ℝ) * P.R ^ 2 * P.L ^ 104)) * (2 * (10 : ℝ) ^ (18 : ℕ)) *
            (8 * (d : ℝ) * P.R ^ 2 * P.L ^ 18) * (17 * P.L ^ 6 / P.h) := by
          have h12 := mul_le_mul hη_le hr_bd hr0.le (by positivity)
          have h123 := mul_le_mul h12 hσ_inv (inv_pos.mpr hσ0).le (by positivity)
          exact mul_le_mul h123 hP''_bd (by positivity [fltHc_pos P]) (by positivity)
      _ = (272 * (10 : ℝ) ^ (18 : ℕ) * P.h) / P.L ^ 80 := by
          field_simp [hd0.ne', P.R_pos.ne', hL0.ne', hh0.ne']; ring
      _ ≤ 1 := by
          rw [div_le_one (pow_pos hL0 80)]
          have hL80 : 272 * (10 : ℝ) ^ (18 : ℕ) ≤ P.L ^ 80 := by
            have h2 : (10 : ℝ) ^ (28 : ℕ) ≤ P.L ^ 2 := by
              have := pow_le_pow_left₀ (by positivity) hL14 2
              linarith [show ((10 : ℝ) ^ (14 : ℕ)) ^ 2 = (10 : ℝ) ^ (28 : ℕ) by norm_num]
            have h80 : P.L ^ 2 ≤ P.L ^ 80 := pow_le_pow_right₀ hL1 (by norm_num)
            have hc : 272 * (10 : ℝ) ^ (18 : ℕ) ≤ (10 : ℝ) ^ (28 : ℕ) := by norm_num
            linarith
          nlinarith
  have h1 : ψt - 2 - fltPen' (fltMp P) q ≤ fltPen' (fltMp P) 2 - fltPen' (fltMp P) q := by
    linarith [(abs_le.mp hψ).2, hPen'2]
  have h2 := mul_le_mul_of_nonneg_left (le_trans h1 hPen'_lip) (div_nonneg (mul_nonneg hη0.le hr0.le) hσ0.le)
  have h3 : (η * r / fltSigmaQ P) * ((1 + 16 * P.L ^ 2 * fltHc P) * (2 - q)) =
      ((η * r / fltSigmaQ P) * (1 + 16 * P.L ^ 2 * fltHc P)) * (2 - q) := by ring
  rw [h3] at h2
  have h4 : ((η * r / fltSigmaQ P) * (1 + 16 * P.L ^ 2 * fltHc P)) * (2 - q) ≤ 2 - q :=
    mul_le_of_le_one_left (by linarith) hstep_le1
  linarith

/-- Deterministic step-indexed invariant `S k` for `iterKernel (filterLevelStepKernel P) k`. -/
private def fltRunInv (P : StageParams d) (inp : FltIn d) (j k : ℕ) : Set (FltRunState d) :=
  let m := inp.1; let A := inp.2.1; let u := inp.2.2.2.1
  let x₀ : FltState d := (0, fltR0 P, 0)
  {st | st.1 = inp ∧ st.2.1 = j ∧
    (st.2.2.2.2 = true → st.2.2.1 = min k (fltSteps P j)) ∧
    st.2.2.2.1 ∈ fltFeas P m A ∧
    (st.2.2.2.2 = true → fltNormSq P u (st.2.2.2.1 - x₀) ≤ fltBstar ^ 2) ∧
    st.2.2.2.1.2.1 ≤ fltBstar + 2}

/-- Measurability of `(W, b) ↦ fltReadPsi ... W b` and `fltReadGrad ... W b`. -/
private lemma measurable_fltRead_Wb (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ) (u w : EuclideanSpace ℝ (Fin d)) :
    Measurable (fun p : EuclideanSpace ℝ (Fin d) × Bool => fltReadPsi P m A f_r u w p.1 p.2) ∧
    Measurable (fun p : EuclideanSpace ℝ (Fin d) × Bool => fltReadGrad P m A u w p.1 p.2) := by
  have hk_m : MeasurableSet {p : EuclideanSpace ℝ (Fin d) × Bool | fltKeep P u w p.1} :=
    (measurableSet_le (continuous_norm.comp continuous_fst).measurable measurable_const).inter
      ((measurableSet_le (continuous_abs.comp ((innerSL ℝ u).continuous.comp continuous_fst)).measurable measurable_const).inter
        (measurableSet_le (continuous_abs.comp ((innerSL ℝ (dirUnit w)).continuous.comp continuous_fst)).measurable measurable_const))
  have hrad_m : Measurable (fun p : EuclideanSpace ℝ (Fin d) × Bool =>
      radScale P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • p.1))) :=
    measurable_const.max (((measurable_const.add ((matCLM A).continuous.measurable.comp
      (measurable_const.add ((continuous_const_smul (1 / 2 : ℝ)).measurable.comp measurable_fst)))).norm).div_const _)
  have hb_m : Measurable (fun p : EuclideanSpace ℝ (Fin d) × Bool => if p.2 then (1 : ℝ) else 0) :=
    Measurable.ite (measurable_snd (measurableSet_singleton true)) measurable_const measurable_const
  refine ⟨?_, ?_⟩
  · unfold fltReadPsi
    exact measurable_const.max (measurable_const.min (measurable_const.add
      (Measurable.ite hk_m (((measurable_const.min hrad_m).mul hb_m).div_const P.h) measurable_const)))
  · unfold fltReadGrad
    exact measurable_const.add (Measurable.ite hk_m
      (((((measurable_const.min hrad_m).const_mul (2 * P.R)).mul hb_m).div_const P.h).smul measurable_fst)
      measurable_const)

/-- Helper: `fltNormSq P u (x - x₀) ≤ B_*²` and `fltNormSq P u (xStar - x₀) ≤ (B_*/4)²` imply
`fltNormSq P u (x - xStar) ≤ ((5/4) B_*)²`, and conversely `fltNormSq P u (x - x₀) > B_*²` implies
`fltNormSq P u (x - xStar) > (9/16) B_*²`. -/
private lemma fltNormSq_tri_bounds (P : StageParams d) {u : EuclideanSpace ℝ (Fin d)}
    {x x₀ xStar : FltState d} (hxStar : fltNormSq P u (xStar - x₀) < (fltBstar / 4) ^ 2) :
    (fltNormSq P u (x - x₀) ≤ fltBstar ^ 2 → fltNormSq P u (x - xStar) ≤ ((5 / 4 : ℝ) * fltBstar) ^ 2) ∧
    (fltBstar ^ 2 < fltNormSq P u (x - x₀) → (9 / 16 : ℝ) * fltBstar ^ 2 < fltNormSq P u (x - xStar)) := by
  have hB0 : 0 < fltBstar := by unfold fltBstar; positivity
  have hquad_pos : ∀ (c : ℝ) (a b : FltState d), 0 < c →
      -2 * fltWeightedInner P u a b ≤ c * fltNormSq P u a + c⁻¹ * fltNormSq P u b := fun c a b hc => by
    have hnn := fltNormSq_nonneg P u (Real.sqrt c • a + (Real.sqrt c)⁻¹ • b)
    have hsc : Real.sqrt c ^ 2 = c := Real.sq_sqrt hc.le
    have hsci : ((Real.sqrt c)⁻¹) ^ 2 = c⁻¹ := by rw [inv_pow, hsc]
    have hsc_pos : 0 < Real.sqrt c := Real.sqrt_pos.mpr hc
    have hmul : Real.sqrt c * (Real.sqrt c)⁻¹ = 1 := mul_inv_cancel₀ hsc_pos.ne'
    have hexp : fltNormSq P u (Real.sqrt c • a + (Real.sqrt c)⁻¹ • b) =
        c * fltNormSq P u a + 2 * fltWeightedInner P u a b + c⁻¹ * fltNormSq P u b := by
      unfold fltNormSq fltWeightedInner
      change ‖projPerp u (Real.sqrt c • a.1 + (Real.sqrt c)⁻¹ • b.1)‖ ^ 2 +
          fltRhoU P * ‖projU u (Real.sqrt c • a.1 + (Real.sqrt c)⁻¹ • b.1)‖ ^ 2 +
          (Real.sqrt c * a.2.1 + (Real.sqrt c)⁻¹ * b.2.1) ^ 2 +
          fltSigmaQ P * (Real.sqrt c * a.2.2 + (Real.sqrt c)⁻¹ * b.2.2) ^ 2 = _
      rw [projPerp_add, projPerp_smul, projPerp_smul, projU_add, projU_smul, projU_smul,
        norm_add_sq_real, norm_add_sq_real, norm_smul, norm_smul, norm_smul, norm_smul,
        Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos hsc_pos, abs_of_pos (inv_pos.mpr hsc_pos),
        mul_pow, mul_pow, mul_pow, mul_pow, hsc, hsci,
        real_inner_smul_left, real_inner_smul_right, real_inner_smul_left, real_inner_smul_right]
      have h1 : Real.sqrt c * ((Real.sqrt c)⁻¹ * inner ℝ (projPerp u a.1) (projPerp u b.1)) =
          inner ℝ (projPerp u a.1) (projPerp u b.1) := by rw [← mul_assoc, hmul, one_mul]
      have h2 : Real.sqrt c * ((Real.sqrt c)⁻¹ * inner ℝ (projU u a.1) (projU u b.1)) =
          inner ℝ (projU u a.1) (projU u b.1) := by rw [← mul_assoc, hmul, one_mul]
      have h3 : (Real.sqrt c * a.2.1 + (Real.sqrt c)⁻¹ * b.2.1) ^ 2 =
          c * a.2.1 ^ 2 + 2 * (a.2.1 * b.2.1) + c⁻¹ * b.2.1 ^ 2 := by
        calc _ = Real.sqrt c ^ 2 * a.2.1 ^ 2 + 2 * ((Real.sqrt c * (Real.sqrt c)⁻¹) * (a.2.1 * b.2.1)) +
              ((Real.sqrt c)⁻¹) ^ 2 * b.2.1 ^ 2 := by ring
          _ = _ := by rw [hsc, hsci, hmul, one_mul]
      have h4 : (Real.sqrt c * a.2.2 + (Real.sqrt c)⁻¹ * b.2.2) ^ 2 =
          c * a.2.2 ^ 2 + 2 * (a.2.2 * b.2.2) + c⁻¹ * b.2.2 ^ 2 := by
        calc _ = Real.sqrt c ^ 2 * a.2.2 ^ 2 + 2 * ((Real.sqrt c * (Real.sqrt c)⁻¹) * (a.2.2 * b.2.2)) +
              ((Real.sqrt c)⁻¹) ^ 2 * b.2.2 ^ 2 := by ring
          _ = _ := by rw [hsc, hsci, hmul, one_mul]
      rw [h1, h2, h3, h4]; ring
    linarith
  refine ⟨fun hx => ?_, fun hx => ?_⟩
  · have hsp : x - xStar = (x - x₀) - (xStar - x₀) := by abel
    rw [hsp, fltNormSq_sub_expand]
    have hq := hquad_pos (1 / 4 : ℝ) (x - x₀) (xStar - x₀) (by norm_num)
    norm_num at hq; linarith
  · have hsp : x - x₀ = (x - xStar) - (x₀ - xStar) := by abel
    rw [hsp, fltNormSq_sub_expand] at hx
    have hsym : fltNormSq P u (x₀ - xStar) = fltNormSq P u (xStar - x₀) := by
      unfold fltNormSq
      change ‖projPerp u (x₀.1 - xStar.1)‖ ^ 2 + fltRhoU P * ‖projU u (x₀.1 - xStar.1)‖ ^ 2 +
          (x₀.2.1 - xStar.2.1) ^ 2 + fltSigmaQ P * (x₀.2.2 - xStar.2.2) ^ 2 =
        ‖projPerp u (xStar.1 - x₀.1)‖ ^ 2 + fltRhoU P * ‖projU u (xStar.1 - x₀.1)‖ ^ 2 +
          (xStar.2.1 - x₀.2.1) ^ 2 + fltSigmaQ P * (xStar.2.2 - x₀.2.2) ^ 2
      rw [projPerp_sub, projPerp_sub, norm_sub_rev (projPerp u x₀.1) (projPerp u xStar.1),
        projU_sub, projU_sub, norm_sub_rev (projU u x₀.1) (projU u xStar.1)]
      ring
    have hq := hquad_pos (1 / 3 : ℝ) (x - xStar) (x₀ - xStar) (by norm_num)
    norm_num at hq; rw [hsym] at hx hq; linarith

/-- Step-indexed invariant preservation, prefix no-op, and uniform output bound for `filterLevelStepKernel`. -/
private lemma filterLevel_inv_and_prefix (P : StageParams d) (hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (_hf : IsConvexBoundedLoss f)
    {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (_hgf : GoodFrame P f c m A)
    {f_r : ℝ} (_hfr : |f_r| ≤ 3) {u a : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u) (ha : ‖a‖ ≤ fltMa)
    (hP0_lt1 : scaledP P m A (1 / 2) 0 < 1)
    (hrb : ∀ {x : FltState d}, x ∈ fltFeas P m A → fltNormSq P u (x - (0, fltR0 P, 0)) ≤ fltBstar ^ 2 →
      ∀ W b, fltDualNormSq P u (fltStochOp P u a x (fltReadPsi P m A f_r u (x.2.1⁻¹ • x.1) W b)
        (fltReadGrad P m A u (x.2.1⁻¹ • x.1) W b)) ≤ fltVs P)
    {j : ℕ} (_hj_le : j ≤ fltJ1 P) :
    let inp : FltIn d := (m, A, f_r, u, a)
    let Ks := filterLevelStepKernel P
    let s₀ := filterLevelInit P (inp, j)
    let nj := fltSteps P j
    (s₀ ∈ fltRunInv P inp j 0) ∧
    (∀ k, ∀ st ∈ fltRunInv P inp j k, ∀ τ : Transcript d 1, Ks.output st τ ∈ fltRunInv P inp j (k + 1)) ∧
    (∀ k, nj ≤ k → ∀ st ∈ fltRunInv P inp j k, ∀ τ : Transcript d 1,
      Ks.output st τ = st ∧ Ks.activeCost st f τ = 0) ∧
    (∀ st ∈ fltRunInv P inp j nj, ‖filterLevelOut st‖ ≤ fltBstar + fltMa) ∧
    (∀ τ : Transcript d (1 * fltSteps P (fltJ1 P)), ‖(filterLevelPadKernel P).output (inp, j) τ‖ ≤ fltBstar + fltMa) := by
  intro inp Ks s₀ nj
  have hL500 : 500000 ≤ P.L := by linarith
  have hd0 := P.d_pos; have hd1 := P.d_ge_one; have hL0 := P.L_pos; have hL1 := P.L_ge_one
  have hh0 := P.h_pos; have hh1 := P.h_le_cent
  have h0_dom : (0 : EuclideanSpace ℝ (Fin d)) ∈ filterDom P m A :=
    ⟨by rw [norm_zero]; exact Nat.cast_nonneg _, hP0_lt1.le⟩
  let x₀ : FltState d := (0, fltR0 P, 0)
  let η := fltEta P j
  have hη0 : 0 < η := fltEta_pos P j
  have hS0 : s₀ ∈ fltRunInv P inp j 0 := by
    refine ⟨rfl, rfl, fun _ => by simp [s₀, filterLevelInit],
      ⟨⟨le_rfl, by change (fltR0 P)⁻¹ • (0 : EuclideanSpace ℝ (Fin d)) ∈ filterDom P m A; rw [smul_zero]; exact h0_dom⟩,
        le_rfl, by change (0 : ℝ) ≤ 2; norm_num⟩, fun _ => ?_, ?_⟩
    · change fltNormSq P u (x₀ - x₀) ≤ fltBstar ^ 2
      rw [sub_self]; unfold fltNormSq; simp [projPerp_zero, projU_zero]; positivity
    · change fltR0 P ≤ fltBstar + 2; unfold fltBstar; linarith [fltR0_le_one P]
  have hS_pres : ∀ k, ∀ st ∈ fltRunInv P inp j k, ∀ τ : Transcript d 1, Ks.output st τ ∈ fltRunInv P inp j (k + 1) :=
    fun k st hst τ => by
      rcases hst with ⟨hinp_eq, hj_eq, hk_eq, hfeas, hal_bd, hr_bd⟩
      by_cases hact : (filterLevelStepSM P).active st
      · have hout := (filterLevelStepSM P).toHaltingKernel_output_active hact τ
        change Ks.output st τ = _ at hout
        rw [hout]; dsimp only [filterLevelStepSM] at hact ⊢
        simp only [hact, and_self, ↓reduceIte]
        have hst_inp : st.1.1 = m ∧ st.1.2.1 = A ∧ st.1.2.2.1 = f_r ∧ st.1.2.2.2.1 = u ∧ st.1.2.2.2.2 = a := by
          rw [hinp_eq]; exact ⟨rfl, rfl, rfl, rfl, rfl⟩
        rcases hst_inp with ⟨hm_eq, hA_eq, hfr_eq, hu_eq, ha_eq⟩
        have hkeq_k : st.2.2.1 = k ∧ k < nj := by
          have h1 := hk_eq hact.1
          have h2 : st.2.2.1 < nj := by dsimp [nj]; rw [← hj_eq]; exact hact.2
          omega
        rw [hm_eq, hA_eq, hfr_eq, hu_eq, ha_eq, hj_eq]
        set x := st.2.2.2.1
        set ψt := fltReadPsi P m A f_r u (x.2.1⁻¹ • x.1) ((τ 0).1.1 0) (τ 0).2
        set mt := fltReadGrad P m A u (x.2.1⁻¹ • x.1) ((τ 0).1.1 0) (τ 0).2
        set Fhat := fltStochOp P u a x ψt mt
        set x' := fltFeasProj P m A u (x - η • fltInvScale P u Fhat)
        have hx_ball := hal_bd hact.1
        have ⟨hx'_feas, hx'_nonexp, _, _⟩ := fltFeasProj_spec P hP0_lt1 hu (x - η • fltInvScale P u Fhat)
        have hdual_le := hrb hfeas hx_ball ((τ 0).1.1 0) (τ 0).2
        have hstep_norm : fltNormSq P u (x' - x) ≤ 1 := by
          have h1 := hx'_nonexp x hfeas
          have hsub_eq : x - η • fltInvScale P u Fhat - x = (-η) • fltInvScale P u Fhat := by module
          have hsc : fltNormSq P u ((-η) • fltInvScale P u Fhat) = η ^ 2 * fltDualNormSq P u Fhat := by
            rw [← fltNormSq_invScale hu Fhat]; unfold fltNormSq
            change ‖projPerp u ((-η) • (fltInvScale P u Fhat).1)‖ ^ 2 +
                fltRhoU P * ‖projU u ((-η) • (fltInvScale P u Fhat).1)‖ ^ 2 +
                ((-η) * (fltInvScale P u Fhat).2.1) ^ 2 +
                fltSigmaQ P * ((-η) * (fltInvScale P u Fhat).2.2) ^ 2 = _
            rw [projPerp_smul, projU_smul, norm_smul, norm_smul, Real.norm_eq_abs, abs_neg, abs_of_pos hη0, mul_pow, mul_pow]
            ring
          have hle_tot : fltNormSq P u (x' - x) ≤ η ^ 2 * fltVs P := by
            have hnn := fltNormSq_nonneg P u (x' - (x - η • fltInvScale P u Fhat))
            rw [hsub_eq, hsc] at h1
            have h2 := mul_le_mul_of_nonneg_left hdual_le (sq_nonneg η)
            linarith
          have hη2Vs : η ^ 2 * fltVs P ≤ 1 := by
            have hηVs : η * fltVs P ≤ 1 := by
              dsimp [η]; unfold fltEta
              have h2j : ((2 : ℝ)⁻¹) ^ j ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
              have hL4 : 1 ≤ P.L ^ 4 := one_le_pow₀ hL1
              have h1' : ((2 : ℝ)⁻¹) ^ j / (P.L ^ 4 * fltVs P) * fltVs P = ((2 : ℝ)⁻¹) ^ j / P.L ^ 4 := by
                field_simp [(fltVs_pos P).ne']
              rw [h1', div_le_one (by positivity)]; linarith
            have hη1 : η ≤ 1 := by
              have hVs1 : 1 ≤ fltVs P := by
                unfold fltVs; rw [one_le_div (sq_pos_of_pos hh0)]
                have hR2 : 1 ≤ P.R ^ 2 := by unfold StageParams.R; rw [Real.sq_sqrt hd0.le]; exact hd1
                have hL100 : 1 ≤ P.L ^ 100 := one_le_pow₀ hL1
                have hh2 : P.h ^ 2 ≤ 1 := by nlinarith only [hh0, hh1]
                have hdR : 1 ≤ (d : ℝ) * P.R ^ 2 := by nlinarith only [hd1, hR2]
                have hprod : 1 ≤ (d : ℝ) * P.R ^ 2 * P.L ^ 100 := by nlinarith only [hdR, hL100]
                linarith only [hh2, hprod]
              nlinarith [hη0]
            nlinarith [fltVs_pos P]
          linarith
        have hr'_le : x'.2.1 ≤ fltBstar + 2 := by
          have hr_x : x.2.1 ≤ fltBstar + 1 := by
            unfold fltNormSq at hx_ball
            change ‖projPerp u (x.1 - 0)‖ ^ 2 + fltRhoU P * ‖projU u (x.1 - 0)‖ ^ 2 +
              (x.2.1 - fltR0 P) ^ 2 + fltSigmaQ P * (x.2.2 - 0) ^ 2 ≤ fltBstar ^ 2 at hx_ball
            simp only [sub_zero] at hx_ball
            have hsq : (x.2.1 - fltR0 P) ^ 2 ≤ fltBstar ^ 2 := by
              linarith [sq_nonneg ‖projPerp u x.1‖, mul_nonneg (fltRhoU_pos P).le (sq_nonneg ‖projU u x.1‖),
                mul_nonneg (fltSigmaQ_pos P).le (sq_nonneg x.2.2)]
            have h1 := Real.sqrt_le_sqrt hsq
            rw [Real.sqrt_sq_eq_abs, Real.sqrt_sq (by unfold fltBstar; positivity)] at h1
            linarith [(abs_le.mp h1).2, fltR0_le_one P]
          have hdiff_r : |x'.2.1 - x.2.1| ≤ 1 := by
            have hsq : (x'.2.1 - x.2.1) ^ 2 ≤ 1 := by
              unfold fltNormSq at hstep_norm
              change ‖projPerp u (x'.1 - x.1)‖ ^ 2 + fltRhoU P * ‖projU u (x'.1 - x.1)‖ ^ 2 +
                (x'.2.1 - x.2.1) ^ 2 + fltSigmaQ P * (x'.2.2 - x.2.2) ^ 2 ≤ 1 at hstep_norm
              linarith [sq_nonneg ‖projPerp u (x'.1 - x.1)‖, mul_nonneg (fltRhoU_pos P).le (sq_nonneg ‖projU u (x'.1 - x.1)‖),
                mul_nonneg (fltSigmaQ_pos P).le (sq_nonneg (x'.2.2 - x.2.2))]
            have h1 := Real.sqrt_le_sqrt hsq; rwa [Real.sqrt_sq_eq_abs, Real.sqrt_one] at h1
          linarith [(abs_le.mp hdiff_r).2]
        refine ⟨hinp_eq, rfl, fun _ => by dsimp only; omega, hx'_feas, fun hdec => by simpa using hdec, hr'_le⟩
      · have hout := (filterLevelStepSM P).toHaltingKernel_output_inactive hact τ
        change Ks.output st τ = st at hout
        rw [hout]
        refine ⟨hinp_eq, hj_eq, fun hal => ?_, hfeas, hal_bd, hr_bd⟩
        have hnotlt : ¬(st.2.2.1 < nj) := fun hlt => by
          apply hact; unfold filterLevelStepSM; exact ⟨hal, by rw [hj_eq]; exact hlt⟩
        have h1 := hk_eq hal
        omega
  have hnoop : ∀ k, nj ≤ k → ∀ st ∈ fltRunInv P inp j k, ∀ τ : Transcript d 1,
      Ks.output st τ = st ∧ Ks.activeCost st f τ = 0 := fun k hkn st hst τ => by
    have hnot : ¬(filterLevelStepSM P).active st := by
      intro hact
      unfold filterLevelStepSM at hact
      have h1 := hst.2.2.1 hact.1
      have h2 : st.2.2.1 < nj := by change st.2.2.1 < fltSteps P j; rw [← hst.2.1]; exact hact.2
      omega
    exact ⟨(filterLevelStepSM P).toHaltingKernel_output_inactive hnot τ,
      (filterLevelStepSM P).toHaltingKernel_activeCost_inactive hnot f τ⟩
  have hout_inv : ∀ k, ∀ st ∈ fltRunInv P inp j k, ‖filterLevelOut st‖ ≤ fltBstar + fltMa := fun k st hst => by
    unfold filterLevelOut; rw [hst.1]
    have hau : ‖projU u a‖ ≤ fltMa := le_trans (norm_projU_le hu a) ha
    split_ifs with hal
    · have hball := hst.2.2.2.2.1 hal
      have hpp : ‖projPerp u st.2.2.2.1.1‖ ≤ fltBstar := by
        unfold fltNormSq at hball
        change ‖projPerp u (st.2.2.2.1.1 - 0)‖ ^ 2 + fltRhoU P * ‖projU u (st.2.2.2.1.1 - 0)‖ ^ 2 +
          (st.2.2.2.1.2.1 - fltR0 P) ^ 2 + fltSigmaQ P * (st.2.2.2.1.2.2 - 0) ^ 2 ≤ fltBstar ^ 2 at hball
        simp only [sub_zero] at hball
        have hsq : ‖projPerp u st.2.2.2.1.1‖ ^ 2 ≤ fltBstar ^ 2 := by
          linarith [mul_nonneg (fltRhoU_pos P).le (sq_nonneg ‖projU u st.2.2.2.1.1‖),
            sq_nonneg (st.2.2.2.1.2.1 - fltR0 P), mul_nonneg (fltSigmaQ_pos P).le (sq_nonneg st.2.2.2.1.2.2)]
        have h1 := Real.sqrt_le_sqrt hsq
        rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (by unfold fltBstar; positivity)] at h1
      exact le_trans (norm_add_le _ _) (add_le_add hpp hau)
    · linarith [show (0 : ℝ) ≤ fltBstar by unfold fltBstar; positivity]
  refine ⟨hS0, hS_pres, hnoop, hout_inv nj, fun τ => ?_⟩
  unfold filterLevelPadKernel
  rw [HaltingKernel.output_mapOut, HaltingKernel.output_comapIn]
  exact hout_inv (fltSteps P (fltJ1 P)) _ (iterKernel_preserves_indexed Ks (fltRunInv P inp j) hS_pres _ s₀ hS0 τ)

/-- Exponential upper bounds `2^j ≤ exp(5 L)` and `fltSteps P j ≤ exp(20 L)` for `j ≤ fltJ1 P`. -/
private lemma fltLevel_exp_bounds (P : StageParams d) (hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L)
    {j : ℕ} (hj_le : j ≤ fltJ1 P) :
    (2 : ℝ) ^ j ≤ Real.exp (5 * P.L) ∧ (fltSteps P j : ℝ) ≤ Real.exp (20 * P.L) := by
  have hL500 : 500000 ≤ P.L := by linarith
  have hd0 := P.d_pos; have hd1 := P.d_ge_one; have hL0 := P.L_pos; have hL1 := P.L_ge_one
  have hh0 := P.h_pos; have hG0 := P.hG0
  have ⟨hdG_exp, hd_exp, hL202, _⟩ := stageL_exp_dom P hL500
  have h2j_exp : (2 : ℝ) ^ j ≤ Real.exp (5 * P.L) := by
    have ⟨_, h2j0, _⟩ := fltJ0_bounds P hL500
    have hK_le := stageK_le_two_sqrt_d_L6 P
    have hsqd : Real.sqrt (d : ℝ) ≤ (d : ℝ) := Real.sqrt_le_iff.mpr ⟨by positivity, by nlinarith⟩
    have h2j0_exp : (2 : ℝ) ^ fltJ0 P ≤ Real.exp (2 * P.L) := by
      have h4L10 : 4 * P.L ^ 10 ≤ Real.exp P.L := by
        have h4 : (4 : ℝ) * P.L ^ 10 ≤ P.L ^ 11 := by nlinarith [show 0 ≤ P.L ^ 10 by positivity]
        exact le_trans h4 (le_trans (pow_le_pow_right₀ hL1 (by norm_num)) hL202)
      calc (2 : ℝ) ^ fltJ0 P ≤ 2 * (P.K : ℝ) * P.L ^ 4 := h2j0
        _ ≤ 2 * (2 * Real.sqrt (d : ℝ) * P.L ^ 6) * P.L ^ 4 := by nlinarith [hK_le, show 0 ≤ P.L ^ 4 by positivity]
        _ = (4 * P.L ^ 10) * Real.sqrt (d : ℝ) := by ring
        _ ≤ Real.exp P.L * Real.exp P.L := mul_le_mul h4L10 (le_trans hsqd hd_exp) (Real.sqrt_nonneg _) (Real.exp_pos _).le
        _ = Real.exp (2 * P.L) := by rw [← Real.exp_add]; congr 1; ring
    have h2j1 : (2 : ℝ) ^ fltJ1 P = 4 * ((2 : ℝ) ^ fltJ0 P) ^ 2 := by
      unfold fltJ1; rw [pow_add, mul_comm 2 (fltJ0 P), pow_mul]; ring
    have h4e : (4 : ℝ) ≤ Real.exp P.L := by linarith [Real.add_one_le_exp P.L]
    calc (2 : ℝ) ^ j ≤ (2 : ℝ) ^ fltJ1 P := pow_le_pow_right₀ (by norm_num) hj_le
      _ = 4 * ((2 : ℝ) ^ fltJ0 P) ^ 2 := h2j1
      _ ≤ Real.exp P.L * (Real.exp (2 * P.L)) ^ 2 :=
          mul_le_mul h4e (pow_le_pow_left₀ (by positivity) h2j0_exp 2) (by positivity) (Real.exp_pos _).le
      _ = Real.exp (5 * P.L) := by rw [← Real.exp_nat_mul, ← Real.exp_add]; congr 1; ring
  have hnj_exp : (fltSteps P j : ℝ) ≤ Real.exp (20 * P.L) := by
    have hVs_exp : fltVs P ≤ Real.exp (10 * P.L) := by
      unfold fltVs
      have hdh : (d : ℝ) / P.h ≤ 100 * Real.exp P.L := by
        rw [div_le_iff₀ hh0]
        have h1 : (d : ℝ) ≤ P.G * Real.exp P.L := by rwa [div_le_iff₀ hG0, mul_comm] at hdG_exp
        have := P.h_ge_G_div_100; nlinarith
      have hR2 : P.R ^ 2 = (d : ℝ) := Real.sq_sqrt hd0.le
      have hdh2 : ((d : ℝ) / P.h) ^ 2 ≤ 10000 * Real.exp (2 * P.L) := by
        calc ((d : ℝ) / P.h) ^ 2 ≤ (100 * Real.exp P.L) ^ 2 := pow_le_pow_left₀ (by positivity) hdh 2
          _ = 10000 * Real.exp (2 * P.L) := by rw [mul_pow, ← Real.exp_nat_mul]; norm_num
      have h10000 : (10000 : ℝ) ≤ Real.exp P.L := by linarith [Real.add_one_le_exp P.L]
      have hL100 : P.L ^ 100 ≤ Real.exp P.L := le_trans (pow_le_pow_right₀ hL1 (by norm_num)) hL202
      have hrew : (d : ℝ) * P.R ^ 2 * P.L ^ 100 / P.h ^ 2 = ((d : ℝ) / P.h) ^ 2 * P.L ^ 100 := by rw [hR2]; ring
      rw [hrew]
      calc ((d : ℝ) / P.h) ^ 2 * P.L ^ 100
          ≤ (10000 * Real.exp (2 * P.L)) * Real.exp P.L := mul_le_mul hdh2 hL100 (by positivity) (by positivity)
        _ ≤ (Real.exp P.L * Real.exp (2 * P.L)) * Real.exp P.L :=
            mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right h10000 (Real.exp_pos _).le) (Real.exp_pos _).le
        _ = Real.exp (4 * P.L) := by rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
        _ ≤ Real.exp (10 * P.L) := Real.exp_le_exp.mpr (by linarith)
    have hcoef_exp : 2 * P.L ^ 6 / fltOmega ≤ Real.exp (5 * P.L) := by
      have h1 : 2 / fltOmega ≤ Real.exp P.L := by
        unfold fltOmega
        have hsq := Real.sum_le_exp_of_nonneg hL0.le 3
        simp [Finset.sum_range_succ, Nat.factorial] at hsq
        have hL2 : (10 : ℝ) ^ (28 : ℕ) ≤ P.L ^ 2 := by
          have := pow_le_pow_left₀ (by positivity) hL14 2
          linarith [show ((10 : ℝ) ^ (14 : ℕ)) ^ 2 = (10 : ℝ) ^ (28 : ℕ) by norm_num]
        norm_num at *; nlinarith
      have hL6 : P.L ^ 6 ≤ Real.exp P.L := le_trans (pow_le_pow_right₀ hL1 (by norm_num)) hL202
      calc 2 * P.L ^ 6 / fltOmega = (2 / fltOmega) * P.L ^ 6 := by ring
        _ ≤ Real.exp P.L * Real.exp P.L := mul_le_mul h1 hL6 (by positivity) (Real.exp_pos _).le
        _ = Real.exp (2 * P.L) := by rw [← Real.exp_add]; congr 1; ring
        _ ≤ Real.exp (5 * P.L) := Real.exp_le_exp.mpr (by linarith)
    have hnj_rew : 2 * P.L ^ 2 / (fltOmega * fltEta P j) = (2 * P.L ^ 6 / fltOmega) * fltVs P * (2 : ℝ) ^ j := by
      unfold fltEta; rw [inv_pow]; field_simp [fltOmega_pos.ne', hL0.ne', (fltVs_pos P).ne']
    calc (fltSteps P j : ℝ) ≤ 2 * P.L ^ 2 / (fltOmega * fltEta P j) := fltSteps_le P j
      _ = (2 * P.L ^ 6 / fltOmega) * fltVs P * (2 : ℝ) ^ j := hnj_rew
      _ ≤ Real.exp (5 * P.L) * Real.exp (10 * P.L) * Real.exp (5 * P.L) :=
          mul_le_mul (mul_le_mul hcoef_exp hVs_exp (fltVs_pos P).le (Real.exp_pos _).le) h2j_exp (by positivity) (by positivity)
      _ = Real.exp (20 * P.L) := by rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
  exact ⟨h2j_exp, hnj_exp⟩

private lemma fltInner_sub_left {d : ℕ} (a b c : FltState d) :
    fltInner (a - b) c = fltInner a c - fltInner b c := by
  unfold fltInner
  change inner ℝ (a.1 - b.1) c.1 + (a.2.1 - b.2.1) * c.2.1 + (a.2.2 - b.2.2) * c.2.2 =
    (inner ℝ a.1 c.1 + a.2.1 * c.2.1 + a.2.2 * c.2.2) - (inner ℝ b.1 c.1 + b.2.1 * c.2.1 + b.2.2 * c.2.2)
  rw [inner_sub_left]; ring

/-- Auxiliary helper proving measurability, uniform bound `|Z τ| ≤ M_Z`, and zero expectation of the 1-step
martingale increment `Z` in `filterLevel_1step_precision`. -/
private lemma filterLevel_1step_precision_Z_aux {d : ℕ} (P : StageParams d)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    {f_r : ℝ} {u a : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u)
    {j k : ℕ} {st : FltRunState d} (hst : st ∈ fltRunInv P (m, A, f_r, u, a) j k)
    (hact : (filterLevelStepSM P).active st)
    (hrb : ∀ W b,
      let x := st.2.2.2.1; let w := x.2.1⁻¹ • x.1
      let ψt := fltReadPsi P m A f_r u w W b; let mt := fltReadGrad P m A u w W b
      ‖mt‖ ≤ 60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h ∧
      fltDualNormSq P u (fltStochOp P u a x ψt mt) ≤ fltVs P)
    (xStar : FltState d)
    (hx_xStar_norm : Real.sqrt (fltNormSq P u (st.2.2.2.1 - xStar)) ≤ (5 / 4 : ℝ) * fltBstar) :
    let Ks := filterLevelStepKernel P
    let η := fltEta P j
    let x := st.2.2.2.1
    let w := x.2.1⁻¹ • x.1
    let Eψ : ℝ := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * fltReadPsi P m A f_r u w W true +
      (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * fltReadPsi P m A f_r u w W false) ∂stdGauss d
    let Em : EuclideanSpace ℝ (Fin d) :=
      ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) • fltReadGrad P m A u w W true +
        (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) • fltReadGrad P m A u w W false) ∂stdGauss d
    let EF : FltState d := fltStochOp P u a x Eψ Em
    let Z : Transcript d 1 → ℝ := fun τ =>
      let ψt := fltReadPsi P m A f_r u w ((τ 0).1.1 0) (τ 0).2
      let mt := fltReadGrad P m A u w ((τ 0).1.1 0) (τ 0).2
      (-2 * η) * fltInner (fltStochOp P u a x ψt mt - EF) (x - xStar)
    let M_Z := 5 * η * fltBstar * Real.sqrt (fltVs P)
    (∀ τ : Transcript d 1, |Z τ| ≤ M_Z) ∧
    Measurable Z ∧
    ∫ τ, Z τ ∂canMeasure (Ks.toBM st) f = 0 := by
  intro Ks η x w Eψ Em EF Z M_Z
  have hη0 : 0 < η := fltEta_pos P j
  have hG0 := P.hG0; have hG1 := P.hG1
  have hB0 : 0 < fltBstar := by unfold fltBstar; positivity
  let c_psi : ℝ := x.2.2 * (x.2.1 - xStar.2.1) - x.2.1 * (x.2.2 - xStar.2.2)
  let c_vec : EuclideanSpace ℝ (Fin d) := x.2.2 • (x.1 - xStar.1) - (x.2.2 * (x.2.1 - xStar.2.1)) • w
  have hlin_in : ∀ (ψt : ℝ) (mt : EuclideanSpace ℝ (Fin d)),
      fltInner (fltStochOp P u a x ψt mt - EF) (x - xStar) =
        c_psi * (ψt - Eψ) + inner ℝ c_vec (mt - Em) := fun ψt mt => by
    dsimp only [EF, fltStochOp, fltInner, c_psi, c_vec]
    change inner ℝ ((projPerp u (x.1 - a) + fltRhoU P • projU u x.1 + x.2.2 • mt) -
          (projPerp u (x.1 - a) + fltRhoU P • projU u x.1 + x.2.2 • Em)) (x.1 - xStar.1) +
        ((fltOmega * x.2.1 + fltB + x.2.2 * (ψt - 2 - inner ℝ mt w) - fltPen (fltMp P) x.2.2) -
          (fltOmega * x.2.1 + fltB + x.2.2 * (Eψ - 2 - inner ℝ Em w) - fltPen (fltMp P) x.2.2)) * (x.2.1 - xStar.2.1) +
        ((-x.2.1 * (ψt - 2 - fltPen' (fltMp P) x.2.2)) - (-x.2.1 * (Eψ - 2 - fltPen' (fltMp P) x.2.2))) * (x.2.2 - xStar.2.2) = _
    rw [add_sub_add_left_eq_sub, ← smul_sub, real_inner_smul_left, inner_sub_left, inner_sub_left,
      real_inner_smul_left, real_inner_smul_left, real_inner_comm (mt - Em) (x.1 - xStar.1),
      inner_sub_left, inner_sub_right w, real_inner_comm w mt, real_inner_comm w Em]
    ring
  have ⟨hψ_wb, hm_wb⟩ := measurable_fltRead_Wb P m A f_r u w
  have hf_m : Measurable (fun W : EuclideanSpace ℝ (Fin d) => f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) :=
    hf.1.comp (continuous_radProj.measurable.comp
      (measurable_const.add ((matCLM A).continuous.measurable.comp (measurable_const.add (continuous_const_smul (1 / 2 : ℝ)).measurable))))
  have hψ_mix_int : Integrable (fun W => f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * fltReadPsi P m A f_r u w W true +
      (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * fltReadPsi P m A f_r u w W false) (stdGauss d) := by
    have h1 := hψ_wb.comp (measurable_id.prodMk (measurable_const (a := true)))
    have h2 := hψ_wb.comp (measurable_id.prodMk (measurable_const (a := false)))
    refine Integrable.of_bound ((hf_m.mul h1).add ((measurable_const.sub hf_m).mul h2)).aestronglyMeasurable
      (2 + fltHc P) (Filter.Eventually.of_forall fun W => ?_)
    have hfb := hf.2.2 (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))
      (radProj_mem_unitBall hG0 hG1 (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))
    have ht := fltReadPsi_sub_two_le P m A f_r u w W true
    have hf' := fltReadPsi_sub_two_le P m A f_r u w W false
    rw [Real.norm_eq_abs, abs_le]; rw [abs_le] at ht hf'; constructor <;> nlinarith only [hfb.1, hfb.2, ht.1, ht.2, hf'.1, hf'.2, fltHc_pos P]
  have hm_mix_int : Integrable (fun W => f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) • fltReadGrad P m A u w W true +
      (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) • fltReadGrad P m A u w W false) (stdGauss d) := by
    have h1 := hm_wb.comp (measurable_id.prodMk (measurable_const (a := true)))
    have h2 := hm_wb.comp (measurable_id.prodMk (measurable_const (a := false)))
    refine Integrable.of_bound ((hf_m.smul h1).add ((measurable_const.sub hf_m).smul h2)).aestronglyMeasurable
      (60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h) (Filter.Eventually.of_forall fun W => ?_)
    have hfb := hf.2.2 (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))
      (radProj_mem_unitBall hG0 hG1 (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))
    have ht := (hrb W true).1
    have hf' := (hrb W false).1
    calc _ ≤ ‖f _ • fltReadGrad P m A u w W true‖ + ‖(1 - f _) • fltReadGrad P m A u w W false‖ := norm_add_le _ _
      _ = f _ * ‖fltReadGrad P m A u w W true‖ + (1 - f _) * ‖fltReadGrad P m A u w W false‖ := by
          rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg hfb.1, abs_of_nonneg (by linarith)]
      _ ≤ f _ * (60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h) +
            (1 - f _) * (60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h) :=
          add_le_add (mul_le_mul_of_nonneg_left ht hfb.1) (mul_le_mul_of_nonneg_left hf' (by linarith))
      _ = _ := by ring
  have hFhat_in_bd : ∀ W b,
      |fltInner (fltStochOp P u a x (fltReadPsi P m A f_r u w W b) (fltReadGrad P m A u w W b)) (x - xStar)| ≤
        (5 / 4 : ℝ) * fltBstar * Real.sqrt (fltVs P) := fun W b => by
    have h1 := fltInner_le_cauchy (P := P) hu
      (fltStochOp P u a x (fltReadPsi P m A f_r u w W b) (fltReadGrad P m A u w W b)) (x - xStar)
    have h2 := Real.sqrt_le_sqrt (hrb W b).2
    calc _ ≤ Real.sqrt (fltVs P) * ((5 / 4 : ℝ) * fltBstar) :=
          le_trans h1 (mul_le_mul h2 hx_xStar_norm (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
      _ = (5 / 4 : ℝ) * fltBstar * Real.sqrt (fltVs P) := by ring
  have hψ_sub_int : Integrable (fun W => (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * fltReadPsi P m A f_r u w W true +
      (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * fltReadPsi P m A f_r u w W false) - Eψ) (stdGauss d) :=
    hψ_mix_int.sub (integrable_const Eψ)
  have hin_int : Integrable (fun W => inner ℝ c_vec ((f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) •
      fltReadGrad P m A u w W true + (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) •
      fltReadGrad P m A u w W false) - Em)) (stdGauss d) :=
    ((innerSL ℝ c_vec).integrable_comp (hm_mix_int.sub (integrable_const Em))).congr (Filter.Eventually.of_forall fun _ => rfl)
  have h0_in : ∫ W, inner ℝ c_vec ((f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) •
      fltReadGrad P m A u w W true + (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) •
      fltReadGrad P m A u w W false) - Em) ∂stdGauss d = 0 := by
    have hm_sub : Integrable (fun W => (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) •
        fltReadGrad P m A u w W true + (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) •
        fltReadGrad P m A u w W false) - Em) (stdGauss d) := hm_mix_int.sub (integrable_const Em)
    have hcomm := (innerSL ℝ c_vec).integral_comp_comm hm_sub
    change ∫ W, (innerSL ℝ c_vec) _ ∂stdGauss d = 0
    rw [hcomm, integral_sub hm_mix_int (integrable_const Em), integral_const, probReal_univ, one_smul, sub_self, map_zero]
  have hEF_in_bd : |fltInner EF (x - xStar)| ≤ (5 / 4 : ℝ) * fltBstar * Real.sqrt (fltVs P) := by
    have hlin_full : ∀ (ψt : ℝ) (mt : EuclideanSpace ℝ (Fin d)),
        fltInner (fltStochOp P u a x ψt mt) (x - xStar) =
          fltInner EF (x - xStar) + c_psi * (ψt - Eψ) + inner ℝ c_vec (mt - Em) := fun ψt mt => by
      have hsub := hlin_in ψt mt
      have hsp := fltInner_sub_left (fltStochOp P u a x ψt mt) EF (x - xStar)
      linarith only [hsub, hsp]
    have hmean_eq : fltInner EF (x - xStar) =
        ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) *
            fltInner (fltStochOp P u a x (fltReadPsi P m A f_r u w W true) (fltReadGrad P m A u w W true)) (x - xStar) +
          (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) *
            fltInner (fltStochOp P u a x (fltReadPsi P m A f_r u w W false) (fltReadGrad P m A u w W false)) (x - xStar))
          ∂stdGauss d := by
      have hpt : ∀ W, f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) *
            fltInner (fltStochOp P u a x (fltReadPsi P m A f_r u w W true) (fltReadGrad P m A u w W true)) (x - xStar) +
          (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) *
            fltInner (fltStochOp P u a x (fltReadPsi P m A f_r u w W false) (fltReadGrad P m A u w W false)) (x - xStar) =
          fltInner EF (x - xStar) +
            c_psi * ((f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * fltReadPsi P m A f_r u w W true +
              (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * fltReadPsi P m A f_r u w W false) - Eψ) +
            inner ℝ c_vec ((f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) • fltReadGrad P m A u w W true +
              (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) • fltReadGrad P m A u w W false) - Em) := fun W => by
        rw [hlin_full (fltReadPsi P m A f_r u w W true) (fltReadGrad P m A u w W true),
          hlin_full (fltReadPsi P m A f_r u w W false) (fltReadGrad P m A u w W false),
          inner_sub_right, inner_sub_right, inner_sub_right, inner_add_right,
          real_inner_smul_right, real_inner_smul_right]; ring
      simp_rw [hpt]
      have h1_int : Integrable (fun W => fltInner EF (x - xStar) +
          c_psi * ((f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * fltReadPsi P m A f_r u w W true +
            (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * fltReadPsi P m A f_r u w W false) - Eψ)) (stdGauss d) :=
        (integrable_const _).add (hψ_sub_int.const_mul c_psi)
      rw [integral_add h1_int hin_int, integral_add (integrable_const _) (hψ_sub_int.const_mul c_psi),
        integral_const, probReal_univ, one_smul, integral_const_mul,
        integral_sub hψ_mix_int (integrable_const Eψ), integral_const, probReal_univ, one_smul,
        sub_self, mul_zero, add_zero, h0_in, add_zero]
    rw [hmean_eq]
    calc |∫ W, _ ∂stdGauss d| ≤ ∫ W, |_| ∂stdGauss d := abs_integral_le_integral_abs
      _ ≤ ∫ _W, (5 / 4 : ℝ) * fltBstar * Real.sqrt (fltVs P) ∂stdGauss d := by
          refine integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _) (integrable_const _)
            (Filter.Eventually.of_forall fun W => ?_)
          dsimp only
          have hfb := hf.2.2 (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))
            (radProj_mem_unitBall hG0 hG1 (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))
          have ht := hFhat_in_bd W true; have hf' := hFhat_in_bd W false
          rw [abs_le] at ht hf' ⊢
          constructor <;> nlinarith only [hfb.1, hfb.2, ht.1, ht.2, hf'.1, hf'.2, hB0, Real.sqrt_nonneg (fltVs P)]
      _ = (5 / 4 : ℝ) * fltBstar * Real.sqrt (fltVs P) := by simp
  have hZ_bd : ∀ τ : Transcript d 1, |Z τ| ≤ M_Z := fun τ => by
    dsimp only [Z, M_Z]
    rw [fltInner_sub_left, abs_mul, abs_mul, abs_neg, abs_of_pos (by norm_num : (0 : ℝ) < 2), abs_of_pos hη0]
    have htri := le_trans (abs_sub _ _) (add_le_add (hFhat_in_bd ((τ 0).1.1 0) (τ 0).2) hEF_in_bd)
    nlinarith only [htri, hη0]
  have hZ_meas : Measurable Z := by
    have hrew : Z = fun τ => (-2 * η) * (c_psi * (fltReadPsi P m A f_r u w ((τ 0).1.1 0) (τ 0).2 - Eψ) +
        inner ℝ c_vec (fltReadGrad P m A u w ((τ 0).1.1 0) (τ 0).2 - Em)) := funext fun τ => by
      dsimp only [Z]; rw [hlin_in]
    rw [hrew]
    have hWb : Measurable (fun τ : Transcript d 1 => (((τ 0).1.1 0), (τ 0).2)) :=
      ((measurable_pi_apply 0).comp (measurable_fst.comp (measurable_fst.comp (measurable_pi_apply (0 : Fin 1))))).prodMk
        (measurable_snd.comp (measurable_pi_apply (0 : Fin 1)))
    exact measurable_const.mul ((measurable_const.mul ((hψ_wb.comp hWb).sub measurable_const)).add
      ((innerSL ℝ c_vec).continuous.measurable.comp ((hm_wb.comp hWb).sub measurable_const)))
  have hZ_zero : ∫ τ, Z τ ∂canMeasure (Ks.toBM st) f = 0 := by
    let gZ : EuclideanSpace ℝ (Fin d) → Bool → ℝ := fun W b =>
      (-2 * η) * fltInner (fltStochOp P u a x (fltReadPsi P m A f_r u w W b) (fltReadGrad P m A u w W b) - EF) (x - xStar)
    have hgZ_m : Measurable (Function.uncurry gZ) := by
      have hrew : Function.uncurry gZ = fun p => (-2 * η) * (c_psi * (fltReadPsi P m A f_r u w p.1 p.2 - Eψ) +
          inner ℝ c_vec (fltReadGrad P m A u w p.1 p.2 - Em)) := funext fun p => by
        dsimp only [Function.uncurry, gZ]; rw [hlin_in]
      rw [hrew]
      exact measurable_const.mul ((measurable_const.mul (hψ_wb.sub measurable_const)).add
        ((innerSL ℝ c_vec).continuous.measurable.comp (hm_wb.sub measurable_const)))
    have hgZ_bd : ∀ W b, |gZ W b| ≤ M_Z := fun W b => by
      dsimp only [gZ, M_Z]
      rw [fltInner_sub_left, abs_mul, abs_mul, abs_neg, abs_of_pos (by norm_num : (0 : ℝ) < 2), abs_of_pos hη0]
      have htri := le_trans (abs_sub _ _) (add_le_add (hFhat_in_bd W b) hEF_in_bd)
      nlinarith only [htri, hη0]
    have h1 := (filterLevelStepSM P).toHaltingKernel_integral st hf hgZ_m hgZ_bd
    change ∫ τ, gZ ((τ 0).1.1 0) (τ 0).2 ∂canMeasure (Ks.toBM st) f = _ at h1
    change ∫ τ, gZ ((τ 0).1.1 0) (τ 0).2 ∂canMeasure (Ks.toBM st) f = 0
    rw [h1]
    have hact_eq : ∀ W, (filterLevelStepSM P).act st W = radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)) := fun W => by
      dsimp only [filterLevelStepSM] at hact ⊢; simp only [hact, and_self, ↓reduceIte]
      have hst_inp : st.1.1 = m ∧ st.1.2.1 = A := by rw [hst.1]; exact ⟨rfl, rfl⟩
      rw [hst_inp.1, hst_inp.2]
    simp_rw [hact_eq]
    have hpt : ∀ W, f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * gZ W true +
          (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * gZ W false =
        (-2 * η) * (c_psi * ((f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * fltReadPsi P m A f_r u w W true +
            (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * fltReadPsi P m A f_r u w W false) - Eψ) +
          inner ℝ c_vec ((f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) • fltReadGrad P m A u w W true +
            (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) • fltReadGrad P m A u w W false) - Em)) := fun W => by
      dsimp only [gZ]; rw [hlin_in, hlin_in, inner_sub_right, inner_sub_right, inner_sub_right,
        inner_add_right, real_inner_smul_right, real_inner_smul_right]; ring
    simp_rw [hpt, integral_const_mul]
    rw [integral_add (hψ_sub_int.const_mul c_psi) hin_int, integral_const_mul,
      integral_sub hψ_mix_int (integrable_const Eψ), integral_const, probReal_univ, one_smul,
      sub_self, mul_zero, zero_add, h0_in, mul_zero]
  exact ⟨hZ_bd, hZ_meas, hZ_zero⟩

/-- One-step precision contraction & MGF drift for `filterLevelStepKernel` at any active `st ∈ fltRunInv P inp j k`. -/
private lemma filterLevel_1step_precision (P : StageParams d) (_hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (_hgf : GoodFrame P f c m A)
    {f_r : ℝ} (_href : GoodRef P f m A f_r) (_hfr : |f_r| ≤ 3)
    {u a : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u) (ha : ‖a‖ ≤ fltMa)
    (hP0_lt1 : scaledP P m A (1 / 2) 0 < 1) (h0_dom : (0 : EuclideanSpace ℝ (Fin d)) ∈ filterDom P m A)
    (hpsi0 : |filterPsi P f m A f_r 0| ≤ 1 / 4)
    (hrb : ∀ {x : FltState d}, x ∈ fltFeas P m A → fltNormSq P u (x - (0, fltR0 P, 0)) ≤ fltBstar ^ 2 →
      ∀ W b,
        let w := x.2.1⁻¹ • x.1
        let ψt := fltReadPsi P m A f_r u w W b
        let mt := fltReadGrad P m A u w W b
        ‖mt‖ ≤ 60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h ∧
        fltDualNormSq P u (fltStochOp P u a x ψt mt) ≤ fltVs P)
    (hbc : ∀ {x : FltState d}, x ∈ fltFeas P m A → fltNormSq P u (x - (0, fltR0 P, 0)) ≤ fltBstar ^ 2 →
      let w := x.2.1⁻¹ • x.1
      let Eψ := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * fltReadPsi P m A f_r u w W true +
        (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * fltReadPsi P m A f_r u w W false) ∂stdGauss d
      let Em := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) • fltReadGrad P m A u w W true +
        (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) • fltReadGrad P m A u w W false) ∂stdGauss d
      fltDualNormSq P u (fltStochOp P u a x Eψ Em - fltTrueOp P f m A f_r u a x) ≤ Real.exp (-P.L ^ 2 / 4))
    {j k : ℕ} (hkn : k < fltSteps P j)
    {st : FltRunState d} (hst : st ∈ fltRunInv P (m, A, f_r, u, a) j k) (hal : st.2.2.2.2 = true) :
    let Ks := filterLevelStepKernel P
    let η := fltEta P j
    let xStar := fltExactStar P f m A f_r u a
    let c_drift := η ^ 2 * fltVs P + 3 * fltBstar * η * Real.exp (-P.L ^ 2 / 8)
    let M_Z := 5 * η * fltBstar * Real.sqrt (fltVs P)
    let Dpot_cap : FltRunState d → ℝ := fun s =>
      if s.2.2.2.2 = true then min ((2 * fltBstar) ^ 2) (fltNormSq P u (s.2.2.2.1 - xStar)) else 0
    (∫ τ, Dpot_cap (Ks.output st τ) ∂canMeasure (Ks.toBM st) f ≤
      (1 - 2 * fltOmega * η) * Dpot_cap st + c_drift) ∧
    (∀ (t : ℝ), 0 ≤ t →
      ∫ τ, Real.exp (t * min ((2 * fltBstar) ^ 2) (fltNormSq P u ((Ks.output st τ).2.2.2.1 - xStar)))
        ∂canMeasure (Ks.toBM st) f ≤
      Real.exp (t * (1 - 2 * fltOmega * η) * fltNormSq P u (st.2.2.2.1 - xStar) +
        t * c_drift + t ^ 2 / 2 * M_Z ^ 2)) ∧
    (∀ (t : ℝ), 0 ≤ t →
      (∫ τ, (if (Ks.output st τ).2.2.2.2 = false then (1 : ℝ) else 0) ∂canMeasure (Ks.toBM st) f) *
        Real.exp (t * ((9 / 16 : ℝ) * fltBstar ^ 2)) ≤
      Real.exp (t * (1 - 2 * fltOmega * η) * fltNormSq P u (st.2.2.2.1 - xStar) +
        t * c_drift + t ^ 2 / 2 * M_Z ^ 2)) := by
  intro Ks η xStar c_drift M_Z Dpot_cap
  have hη0 : 0 < η := fltEta_pos P j
  have hh0 := P.h_pos; have hG0 := P.hG0; have hG1 := P.hG1
  have hB0 : 0 < fltBstar := by unfold fltBstar; positivity
  have ⟨hxStar_feas, _, _, hxStar_dist, _, _, hstrong⟩ :=
    fltExact_properties P hf m A f_r hu ha h0_dom hpsi0
  have hx_ball := hst.2.2.2.2.1 hal
  have hfeas := hst.2.2.2.1
  have hact : (filterLevelStepSM P).active st := by
    unfold filterLevelStepSM
    refine ⟨hal, ?_⟩
    rw [hst.2.2.1 hal, hst.2.1]; exact lt_of_le_of_lt (min_le_left _ _) hkn
  set x := st.2.2.2.1
  set w := x.2.1⁻¹ • x.1
  let Eψ : ℝ := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * fltReadPsi P m A f_r u w W true +
    (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * fltReadPsi P m A f_r u w W false) ∂stdGauss d
  let Em : EuclideanSpace ℝ (Fin d) :=
    ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) • fltReadGrad P m A u w W true +
      (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) • fltReadGrad P m A u w W false) ∂stdGauss d
  let EF : FltState d := fltStochOp P u a x Eψ Em
  let Z : Transcript d 1 → ℝ := fun τ =>
    let ψt := fltReadPsi P m A f_r u w ((τ 0).1.1 0) (τ 0).2
    let mt := fltReadGrad P m A u w ((τ 0).1.1 0) (τ 0).2
    (-2 * η) * fltInner (fltStochOp P u a x ψt mt - EF) (x - xStar)
  have hx_xStar_sq : fltNormSq P u (x - xStar) ≤ ((5 / 4 : ℝ) * fltBstar) ^ 2 :=
    (fltNormSq_tri_bounds P hxStar_dist).1 hx_ball
  have hx_xStar_norm : Real.sqrt (fltNormSq P u (x - xStar)) ≤ (5 / 4 : ℝ) * fltBstar := by
    have := Real.sqrt_le_sqrt hx_xStar_sq; rwa [Real.sqrt_sq (by positivity)] at this
  have hDcap_st : Dpot_cap st = fltNormSq P u (x - xStar) := by
    dsimp [Dpot_cap]; simp only [hal, ↓reduceIte]
    exact min_eq_right (le_trans hx_xStar_sq (by nlinarith))
  -- Pointwise 1-step deterministic bound `fltNormSq (x' - xStar) ≤ (1 - 2 ω η) fltNormSq (x - xStar) + c_drift + Z τ`:
  have hdet : ∀ τ : Transcript d 1,
      fltNormSq P u ((Ks.output st τ).2.2.2.1 - xStar) ≤
        (1 - 2 * fltOmega * η) * fltNormSq P u (x - xStar) + c_drift + Z τ := fun τ => by
    set ψt := fltReadPsi P m A f_r u w ((τ 0).1.1 0) (τ 0).2
    set mt := fltReadGrad P m A u w ((τ 0).1.1 0) (τ 0).2
    set Fhat := fltStochOp P u a x ψt mt
    have hx'_eq : (Ks.output st τ).2.2.2.1 = fltFeasProj P m A u (x - η • fltInvScale P u Fhat) := by
      have hout := (filterLevelStepSM P).toHaltingKernel_output_active hact τ
      change Ks.output st τ = _ at hout
      rw [hout]; dsimp only [filterLevelStepSM] at hact ⊢
      simp only [hact, and_self, ↓reduceIte]
      have hst_inp : st.1.1 = m ∧ st.1.2.1 = A ∧ st.1.2.2.1 = f_r ∧ st.1.2.2.2.1 = u ∧ st.1.2.2.2.2 = a := by
        rw [hst.1]; exact ⟨rfl, rfl, rfl, rfl, rfl⟩
      rcases hst_inp with ⟨hm_eq, hA_eq, hfr_eq, hu_eq, ha_eq⟩
      rw [hm_eq, hA_eq, hfr_eq, hu_eq, ha_eq, hst.2.1]
    rw [hx'_eq]
    have ⟨_, hnonexp, _, _⟩ := fltFeasProj_spec P hP0_lt1 hu (x - η • fltInvScale P u Fhat)
    have hne := hnonexp xStar hxStar_feas
    have hnn := fltNormSq_nonneg P u (fltFeasProj P m A u (x - η • fltInvScale P u Fhat) - (x - η • fltInvScale P u Fhat))
    have hexp : fltNormSq P u (x - η • fltInvScale P u Fhat - xStar) =
        fltNormSq P u (x - xStar) - 2 * η * fltInner Fhat (x - xStar) + η ^ 2 * fltDualNormSq P u Fhat := by
      have hrew : x - η • fltInvScale P u Fhat - xStar = (x - xStar) - η • fltInvScale P u Fhat := by module
      rw [hrew, fltNormSq_sub_expand]
      have h1 : fltWeightedInner P u (x - xStar) (η • fltInvScale P u Fhat) = η * fltInner Fhat (x - xStar) := by
        unfold fltWeightedInner
        change inner ℝ (projPerp u (x - xStar).1) (projPerp u (η • (fltInvScale P u Fhat).1)) +
            fltRhoU P * inner ℝ (projU u (x - xStar).1) (projU u (η • (fltInvScale P u Fhat).1)) +
            (x - xStar).2.1 * (η * (fltInvScale P u Fhat).2.1) +
            fltSigmaQ P * ((x - xStar).2.2 * (η * (fltInvScale P u Fhat).2.2)) = _
        rw [projPerp_smul, projU_smul, real_inner_smul_right, real_inner_smul_right,
          real_inner_comm (projPerp u (fltInvScale P u Fhat).1), real_inner_comm (projU u (fltInvScale P u Fhat).1)]
        have hwi := fltWeightedInner_invScale (P := P) hu Fhat (x - xStar)
        have hrew_w : η * inner ℝ (projPerp u (fltInvScale P u Fhat).1) (projPerp u (x - xStar).1) +
            fltRhoU P * (η * inner ℝ (projU u (fltInvScale P u Fhat).1) (projU u (x - xStar).1)) +
            (x - xStar).2.1 * (η * (fltInvScale P u Fhat).2.1) +
            fltSigmaQ P * ((x - xStar).2.2 * (η * (fltInvScale P u Fhat).2.2)) =
            η * fltWeightedInner P u (fltInvScale P u Fhat) (x - xStar) := by
          unfold fltWeightedInner; ring
        rw [hrew_w, hwi]
      have h2 : fltNormSq P u (η • fltInvScale P u Fhat) = η ^ 2 * fltDualNormSq P u Fhat := by
        rw [← fltNormSq_invScale hu Fhat]; unfold fltNormSq
        change ‖projPerp u (η • (fltInvScale P u Fhat).1)‖ ^ 2 +
            fltRhoU P * ‖projU u (η • (fltInvScale P u Fhat).1)‖ ^ 2 +
            (η * (fltInvScale P u Fhat).2.1) ^ 2 + fltSigmaQ P * (η * (fltInvScale P u Fhat).2.2) ^ 2 = _
        rw [projPerp_smul, projU_smul, norm_smul, norm_smul, Real.norm_eq_abs, abs_of_pos hη0, mul_pow, mul_pow]; ring
      linarith
    have hdual_le := (hrb hfeas hx_ball ((τ 0).1.1 0) (τ 0).2).2
    have hEF_bias := hbc hfeas hx_ball
    have hstr := hstrong x hfeas
    have hsp_in : fltInner Fhat (x - xStar) =
        fltInner (fltTrueOp P f m A f_r u a x) (x - xStar) +
        fltInner (EF - fltTrueOp P f m A f_r u a x) (x - xStar) +
        fltInner (Fhat - EF) (x - xStar) := by
      unfold fltInner
      change inner ℝ Fhat.1 (x - xStar).1 + Fhat.2.1 * (x - xStar).2.1 + Fhat.2.2 * (x - xStar).2.2 =
        (inner ℝ (fltTrueOp P f m A f_r u a x).1 (x - xStar).1 + (fltTrueOp P f m A f_r u a x).2.1 * (x - xStar).2.1 +
          (fltTrueOp P f m A f_r u a x).2.2 * (x - xStar).2.2) +
        (inner ℝ (EF.1 - (fltTrueOp P f m A f_r u a x).1) (x - xStar).1 +
          (EF.2.1 - (fltTrueOp P f m A f_r u a x).2.1) * (x - xStar).2.1 +
          (EF.2.2 - (fltTrueOp P f m A f_r u a x).2.2) * (x - xStar).2.2) +
        (inner ℝ (Fhat.1 - EF.1) (x - xStar).1 + (Fhat.2.1 - EF.2.1) * (x - xStar).2.1 + (Fhat.2.2 - EF.2.2) * (x - xStar).2.2)
      rw [inner_sub_left, inner_sub_left]; ring
    have hbias_in : -2 * η * fltInner (EF - fltTrueOp P f m A f_r u a x) (x - xStar) ≤
        3 * fltBstar * η * Real.exp (-P.L ^ 2 / 8) := by
      have h1 := fltInner_le_cauchy (P := P) hu (EF - fltTrueOp P f m A f_r u a x) (x - xStar)
      have hsq_b : Real.sqrt (fltDualNormSq P u (EF - fltTrueOp P f m A f_r u a x)) ≤ Real.exp (-P.L ^ 2 / 8) := by
        calc _ ≤ Real.sqrt (Real.exp (-P.L ^ 2 / 4)) := Real.sqrt_le_sqrt hEF_bias
          _ = Real.exp (-P.L ^ 2 / 8) := by rw [← Real.exp_half]; congr 1; ring
      have h2 : |fltInner (EF - fltTrueOp P f m A f_r u a x) (x - xStar)| ≤ (5 / 4 : ℝ) * fltBstar * Real.exp (-P.L ^ 2 / 8) := by
        calc _ ≤ Real.exp (-P.L ^ 2 / 8) * ((5 / 4 : ℝ) * fltBstar) :=
              le_trans h1 (mul_le_mul hsq_b hx_xStar_norm (Real.sqrt_nonneg _) (Real.exp_pos _).le)
          _ = (5 / 4 : ℝ) * fltBstar * Real.exp (-P.L ^ 2 / 8) := by ring
      have h3 := neg_abs_le (fltInner (EF - fltTrueOp P f m A f_r u a x) (x - xStar))
      have h4 := mul_le_mul_of_nonneg_left (show -fltInner (EF - fltTrueOp P f m A f_r u a x) (x - xStar) ≤
        (5 / 4 : ℝ) * fltBstar * Real.exp (-P.L ^ 2 / 8) by linarith) (by positivity : 0 ≤ 2 * η)
      have hrew1 : 2 * η * -fltInner (EF - fltTrueOp P f m A f_r u a x) (x - xStar) =
          -2 * η * fltInner (EF - fltTrueOp P f m A f_r u a x) (x - xStar) := by ring
      have hrew2 : 2 * η * ((5 / 4 : ℝ) * fltBstar * Real.exp (-P.L ^ 2 / 8)) =
          (5 / 2 : ℝ) * fltBstar * η * Real.exp (-P.L ^ 2 / 8) := by ring
      have hpos : 0 ≤ fltBstar * η * Real.exp (-P.L ^ 2 / 8) := by positivity
      linarith only [h4, hrew1, hrew2, hpos]
    have hη_sq : η ^ 2 * fltDualNormSq P u Fhat ≤ η ^ 2 * fltVs P :=
      mul_le_mul_of_nonneg_left hdual_le (sq_nonneg η)
    have hstr_η : 2 * fltOmega * η * fltNormSq P u (x - xStar) ≤
        2 * η * fltInner (fltTrueOp P f m A f_r u a x) (x - xStar) := by
      have := mul_le_mul_of_nonneg_left hstr (by positivity : 0 ≤ 2 * η); linarith
    change fltNormSq P u (fltFeasProj P m A u (x - η • fltInvScale P u Fhat) - xStar) ≤ _
    dsimp only [c_drift, Z]
    nlinarith [hne, hnn, hexp, hsp_in, hbias_in, hη_sq, hstr_η]
  -- Properties of `Z`: measurable, bounded by `M_Z`, and zero mean under `canMeasure (Ks.toBM st) f`!
  have ⟨hZ_bd, hZ_meas, hZ_zero⟩ :=
    filterLevel_1step_precision_Z_aux P hf hu hst hact (hrb hfeas hx_ball) xStar hx_xStar_norm
  have : IsProbabilityMeasure (canMeasure (Ks.toBM st) f) := isProbabilityMeasure_canMeasure _ hf
  have hZ_int : Integrable Z (canMeasure (Ks.toBM st) f) :=
    Integrable.of_bound hZ_meas.aestronglyMeasurable M_Z (Filter.Eventually.of_forall fun τ => by rw [Real.norm_eq_abs]; exact hZ_bd τ)
  have hM_nn : 0 ≤ M_Z := by dsimp [M_Z]; positivity
  -- Measurability of `Dpot_cap` and `min ((2 B_*)^2) (fltNormSq (st'.2.2.2.1 - xStar))`:
  have hns_out_m : Measurable (fun τ => min ((2 * fltBstar) ^ 2) (fltNormSq P u ((Ks.output st τ).2.2.2.1 - xStar))) := by
    have hx' : Measurable (fun τ => (Ks.output st τ).2.2.2.1) :=
      measurable_fst.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (Ks.measurable_output_at st))))
    have hd' := hx'.sub (measurable_const (a := xStar))
    have hpp := measurable_projPerp_joint.comp ((measurable_const (a := u)).prodMk (measurable_fst.comp hd'))
    have hpu := measurable_projU_joint.comp ((measurable_const (a := u)).prodMk (measurable_fst.comp hd'))
    have hr' := measurable_fst.comp (measurable_snd.comp hd')
    have hq' := measurable_snd.comp (measurable_snd.comp hd')
    exact measurable_const.min ((((hpp.norm.pow_const 2).add ((hpu.norm.pow_const 2).const_mul (fltRhoU P))).add
      (hr'.pow_const 2)).add ((hq'.pow_const 2).const_mul (fltSigmaQ P)))
  refine ⟨?_, ?_, ?_⟩
  · -- (1) Expected `Dpot_cap` drift:
    have hD_m : Measurable (fun τ => Dpot_cap (Ks.output st τ)) := by
      have hal' : Measurable (fun τ => (Ks.output st τ).2.2.2.2) :=
        measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (Ks.measurable_output_at st))))
      exact Measurable.ite (hal' (measurableSet_singleton true)) hns_out_m measurable_const
    have hD_int : Integrable (fun τ => Dpot_cap (Ks.output st τ)) (canMeasure (Ks.toBM st) f) :=
      Integrable.of_bound hD_m.aestronglyMeasurable ((2 * fltBstar) ^ 2) (Filter.Eventually.of_forall fun τ => by
        dsimp [Dpot_cap]; split_ifs
        · rw [abs_of_nonneg (le_min (sq_nonneg (2 * fltBstar)) (fltNormSq_nonneg P u ((Ks.output st τ).2.2.2.1 - xStar)))]
          exact min_le_left _ _
        · simp; positivity)
    have hpt : ∀ τ, Dpot_cap (Ks.output st τ) ≤ (1 - 2 * fltOmega * η) * fltNormSq P u (x - xStar) + c_drift + Z τ := fun τ => by
      have h1 : Dpot_cap (Ks.output st τ) ≤ fltNormSq P u ((Ks.output st τ).2.2.2.1 - xStar) := by
        dsimp [Dpot_cap]; split_ifs; exact min_le_right _ _; exact fltNormSq_nonneg _ _ _
      exact le_trans h1 (hdet τ)
    have hmono := integral_mono hD_int ((integrable_const _).add hZ_int) hpt
    dsimp only [Pi.add_apply] at hmono
    rw [integral_add (integrable_const _) hZ_int, integral_const, probReal_univ, one_smul, hZ_zero, add_zero, ← hDcap_st] at hmono
    exact hmono
  · -- (2) MGF step bound on `exp(t * min ((2 B_*)^2) (fltNormSq (x' - xStar)))`:
    intro t ht
    have hL_int : Integrable (fun τ => Real.exp (t * min ((2 * fltBstar) ^ 2) (fltNormSq P u ((Ks.output st τ).2.2.2.1 - xStar))))
        (canMeasure (Ks.toBM st) f) :=
      Integrable.of_bound (Real.continuous_exp.measurable.comp (hns_out_m.const_mul t)).aestronglyMeasurable
        (Real.exp (t * (2 * fltBstar) ^ 2)) (Filter.Eventually.of_forall fun τ => by
          rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
          exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (min_le_left _ _) ht))
    have hR_int : Integrable (fun τ => Real.exp (t * ((1 - 2 * fltOmega * η) * fltNormSq P u (x - xStar) + c_drift)) *
        Real.exp (t * Z τ)) (canMeasure (Ks.toBM st) f) :=
      (Integrable.of_bound (Real.continuous_exp.measurable.comp (hZ_meas.const_mul t)).aestronglyMeasurable
        (Real.exp (t * M_Z)) (Filter.Eventually.of_forall fun τ => by
          dsimp only [Function.comp_apply]
          rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
          exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (le_trans (le_abs_self _) (hZ_bd τ)) ht))).const_mul _
    have hpt : ∀ τ, Real.exp (t * min ((2 * fltBstar) ^ 2) (fltNormSq P u ((Ks.output st τ).2.2.2.1 - xStar))) ≤
        Real.exp (t * ((1 - 2 * fltOmega * η) * fltNormSq P u (x - xStar) + c_drift)) * Real.exp (t * Z τ) := fun τ => by
      rw [← Real.exp_add]
      refine Real.exp_le_exp.mpr ?_
      have h1 : min ((2 * fltBstar) ^ 2) (fltNormSq P u ((Ks.output st τ).2.2.2.1 - xStar)) ≤
          ((1 - 2 * fltOmega * η) * fltNormSq P u (x - xStar) + c_drift) + Z τ :=
        le_trans (min_le_right _ _) (hdet τ)
      have h2 := mul_le_mul_of_nonneg_left h1 ht
      rw [mul_add] at h2
      exact h2
    have hmono := integral_mono hL_int hR_int hpt
    rw [integral_const_mul] at hmono
    have hhoeff := hoeffding_1step_mgf hZ_meas hM_nn hZ_bd hZ_zero t
    calc _ ≤ Real.exp (t * ((1 - 2 * fltOmega * η) * fltNormSq P u (x - xStar) + c_drift)) *
            Real.exp (t ^ 2 / 2 * M_Z ^ 2) :=
          le_trans hmono (mul_le_mul_of_nonneg_left hhoeff (Real.exp_pos _).le)
      _ = _ := by rw [← Real.exp_add]; congr 1; ring
  · -- (3) Exit probability MGF bound:
    intro t ht
    have hal'_m : Measurable (fun τ => (Ks.output st τ).2.2.2.2) :=
      measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (Ks.measurable_output_at st))))
    have hind_int : Integrable (fun τ => if (Ks.output st τ).2.2.2.2 = false then (1 : ℝ) else 0) (canMeasure (Ks.toBM st) f) :=
      Integrable.of_bound (Measurable.ite (hal'_m (measurableSet_singleton false)) measurable_const measurable_const).aestronglyMeasurable
        1 (Filter.Eventually.of_forall fun τ => by split_ifs <;> norm_num)
    have hR_int : Integrable (fun τ => Real.exp (t * ((1 - 2 * fltOmega * η) * fltNormSq P u (x - xStar) + c_drift)) *
        Real.exp (t * Z τ)) (canMeasure (Ks.toBM st) f) :=
      (Integrable.of_bound (Real.continuous_exp.measurable.comp (hZ_meas.const_mul t)).aestronglyMeasurable
        (Real.exp (t * M_Z)) (Filter.Eventually.of_forall fun τ => by
          dsimp only [Function.comp_apply]
          rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
          exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (le_trans (le_abs_self _) (hZ_bd τ)) ht))).const_mul _
    have hpt : ∀ τ, (if (Ks.output st τ).2.2.2.2 = false then (1 : ℝ) else 0) * Real.exp (t * ((9 / 16 : ℝ) * fltBstar ^ 2)) ≤
        Real.exp (t * ((1 - 2 * fltOmega * η) * fltNormSq P u (x - xStar) + c_drift)) * Real.exp (t * Z τ) := fun τ => by
      split_ifs with hfal
      · rw [one_mul, ← Real.exp_add]
        refine Real.exp_le_exp.mpr ?_
        -- On `alive' = false`, `fltNormSq (x' - x₀) > B_*²`, hence `fltNormSq (x' - xStar) > (9/16) B_*²`!
        have hout := (filterLevelStepSM P).toHaltingKernel_output_active hact τ
        change Ks.output st τ = _ at hout
        have hgt_B : fltBstar ^ 2 < fltNormSq P u ((Ks.output st τ).2.2.2.1 - (0, fltR0 P, 0)) := by
          have hal_eq : (Ks.output st τ).2.2.2.2 =
              decide (fltNormSq P u ((Ks.output st τ).2.2.2.1 - (0, fltR0 P, 0)) ≤ fltBstar ^ 2) := by
            rw [hout]; dsimp only [filterLevelStepSM] at hact ⊢
            simp only [hact, and_self, ↓reduceIte]
            have hu_eq : st.1.2.2.2.1 = u := by rw [hst.1]
            rw [hu_eq]
          rw [hfal] at hal_eq
          exact not_le.mp (decide_eq_false_iff_not.mp hal_eq.symm)
        have hgt_916 := (fltNormSq_tri_bounds P hxStar_dist).2 hgt_B
        have h1 := le_trans hgt_916.le (hdet τ)
        have h2 := mul_le_mul_of_nonneg_left h1 ht
        linarith
      · rw [zero_mul]; positivity
    rw [← integral_mul_const]
    have hmono := integral_mono (hind_int.mul_const _) hR_int hpt
    rw [integral_const_mul] at hmono
    have hhoeff := hoeffding_1step_mgf hZ_meas hM_nn hZ_bd hZ_zero t
    calc _ ≤ Real.exp (t * ((1 - 2 * fltOmega * η) * fltNormSq P u (x - xStar) + c_drift)) *
            Real.exp (t ^ 2 / 2 * M_Z ^ 2) :=
          le_trans hmono (mul_le_mul_of_nonneg_left hhoeff (Real.exp_pos _).le)
      _ = _ := by rw [← Real.exp_add]; congr 1; ring

/-- Auxiliary MGF one-step exit probability bound: `pAlive m_idx - pAlive (m_idx + 1) ≤ exp(-100 L²)`. -/
private lemma filterLevel_exit_step_le {d : ℕ} (P : StageParams d) (hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (hgf : GoodFrame P f c m A)
    {f_r : ℝ} (href : GoodRef P f m A f_r) (hfr : |f_r| ≤ 3)
    {u a : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u) (ha : ‖a‖ ≤ fltMa)
    (hP0_lt1 : scaledP P m A (1 / 2) 0 < 1) (h0_dom : (0 : EuclideanSpace ℝ (Fin d)) ∈ filterDom P m A)
    (hpsi0 : |filterPsi P f m A f_r 0| ≤ 1 / 4)
    (hrb : ∀ {x : FltState d}, x ∈ fltFeas P m A → fltNormSq P u (x - (0, fltR0 P, 0)) ≤ fltBstar ^ 2 →
      ∀ W b,
        let w := x.2.1⁻¹ • x.1
        let ψt := fltReadPsi P m A f_r u w W b
        let mt := fltReadGrad P m A u w W b
        ‖mt‖ ≤ 60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h ∧
        fltDualNormSq P u (fltStochOp P u a x ψt mt) ≤ fltVs P)
    (hbc : ∀ {x : FltState d}, x ∈ fltFeas P m A → fltNormSq P u (x - (0, fltR0 P, 0)) ≤ fltBstar ^ 2 →
      let w := x.2.1⁻¹ • x.1
      let Eψ := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * fltReadPsi P m A f_r u w W true +
        (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * fltReadPsi P m A f_r u w W false) ∂stdGauss d
      let Em := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) • fltReadGrad P m A u w W true +
        (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) • fltReadGrad P m A u w W false) ∂stdGauss d
      fltDualNormSq P u (fltStochOp P u a x Eψ Em - fltTrueOp P f m A f_r u a x) ≤ Real.exp (-P.L ^ 2 / 4))
    {j : ℕ} (hj_le : j ≤ fltJ1 P)
    (hcd_ratio : (fltEta P j ^ 2 * fltVs P + 3 * fltBstar * fltEta P j * Real.exp (-P.L ^ 2 / 8)) /
      (2 * fltOmega * fltEta P j) ≤ ((2 : ℝ)⁻¹) ^ j / 3)
    {m_idx : ℕ} (hm_lt : m_idx < fltSteps P j) :
    let inp : FltIn d := (m, A, f_r, u, a)
    let Ks := filterLevelStepKernel P
    let s₀ := filterLevelInit P (inp, j)
    let pAlive : ℕ → ℝ := fun k =>
      ∫ τ, (if ((iterKernel Ks k).output s₀ τ).2.2.2.2 = true then (1 : ℝ) else 0) ∂canMeasure ((iterKernel Ks k).toBM s₀) f
    pAlive m_idx - pAlive (m_idx + 1) ≤ Real.exp (-100 * P.L ^ 2) := by
  intro inp Ks s₀ pAlive
  have hd0 := P.d_pos; have hd1 := P.d_ge_one; have hL0 := P.L_pos; have hL1 := P.L_ge_one
  have hh0 := P.h_pos; have hh1 := P.h_le_cent
  have hB0 : 0 < fltBstar := by unfold fltBstar; positivity
  have hvalid : FltInValid P inp := ⟨hP0_lt1, hu, ha, hfr⟩
  let x₀ : FltState d := (0, fltR0 P, 0)
  set xStar := fltExactStar P f m A f_r u a
  have ⟨_, _, _, hxStar_dist, _, _, _⟩ := fltExact_properties P hf m A f_r hu ha h0_dom hpsi0
  have hD0_sym : fltNormSq P u (x₀ - xStar) = fltNormSq P u (xStar - x₀) := by
    unfold fltNormSq
    change ‖projPerp u (x₀.1 - xStar.1)‖ ^ 2 + fltRhoU P * ‖projU u (x₀.1 - xStar.1)‖ ^ 2 +
        (x₀.2.1 - xStar.2.1) ^ 2 + fltSigmaQ P * (x₀.2.2 - xStar.2.2) ^ 2 =
      ‖projPerp u (xStar.1 - x₀.1)‖ ^ 2 + fltRhoU P * ‖projU u (xStar.1 - x₀.1)‖ ^ 2 +
        (xStar.2.1 - x₀.2.1) ^ 2 + fltSigmaQ P * (xStar.2.2 - x₀.2.2) ^ 2
    rw [projPerp_sub, projPerp_sub, norm_sub_rev (projPerp u x₀.1) (projPerp u xStar.1),
      projU_sub, projU_sub, norm_sub_rev (projU u x₀.1) (projU u xStar.1)]; ring
  let η := fltEta P j
  have hη0 : 0 < η := fltEta_pos P j
  have hηVs : η * fltVs P = ((2 : ℝ)⁻¹) ^ j / P.L ^ 4 := by
    dsimp [η]; unfold fltEta; field_simp [(fltVs_pos P).ne']
  have h2ωη_le : 2 * fltOmega * η ≤ 1 / 2 := by
    have hVs1 : 1 ≤ fltVs P := by
      unfold fltVs; rw [one_le_div (sq_pos_of_pos hh0)]
      have hR2 : 1 ≤ P.R ^ 2 := by unfold StageParams.R; rw [Real.sq_sqrt hd0.le]; exact hd1
      have hL100 : 1 ≤ P.L ^ 100 := one_le_pow₀ hL1
      have hh2 : P.h ^ 2 ≤ 1 := by nlinarith only [hh0, hh1]
      have hdR : 1 ≤ (d : ℝ) * P.R ^ 2 := by nlinarith only [hd1, hR2]
      have hprod : 1 ≤ (d : ℝ) * P.R ^ 2 * P.L ^ 100 := by nlinarith only [hdR, hL100]
      linarith only [hh2, hprod]
    have hη1 : η ≤ 1 := by
      have h2j : ((2 : ℝ)⁻¹) ^ j ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
      have hL4 : 1 ≤ P.L ^ 4 := one_le_pow₀ hL1
      have h1 : η * fltVs P ≤ 1 := by rw [hηVs, div_le_one (by positivity)]; linarith
      nlinarith only [hη0, hVs1, h1]
    unfold fltOmega; norm_num at *; linarith only [hη0, hη1]
  let α : ℝ := 1 - 2 * fltOmega * η
  have hα_pos : 0 < α := by dsimp [α]; linarith
  have hα_le1 : α ≤ 1 := by dsimp [α]; linarith [mul_pos fltOmega_pos hη0]
  have ⟨hS0, hS_pres, _, _, _⟩ :=
    filterLevel_inv_and_prefix P hL14 hf hgf hfr hu ha hP0_lt1
      (fun hx hxb W b => (hrb hx hxb W b).2) hj_le
  let c_drift : ℝ := η ^ 2 * fltVs P + 3 * fltBstar * η * Real.exp (-P.L ^ 2 / 8)
  have hB0 : 0 < fltBstar := by unfold fltBstar; positivity
  have hcd_nn : 0 ≤ c_drift := by dsimp [c_drift]; have := (fltVs_pos P).le; positivity
  let s_mgf : ℝ := fltOmega * P.L ^ 4 / 50
  have hs_pos : 0 < s_mgf := by dsimp [s_mgf]; positivity [fltOmega_pos, hL0]
  let M_Z : ℝ := 5 * η * fltBstar * Real.sqrt (fltVs P)
  let w_wt : ℕ → ℝ := fun k => α ^ (m_idx + 1 - k)
  have hw_pos : ∀ k, 0 < w_wt k := fun k => pow_pos hα_pos _
  have hw_le1 : ∀ k, w_wt k ≤ 1 := fun k => pow_le_one₀ hα_pos.le hα_le1
  let Φ_mgf : ℕ → FltRunState d → ℝ := fun k st =>
    if st.2.2.2.2 = true then Real.exp (s_mgf * w_wt k * min ((2 * fltBstar) ^ 2) (fltNormSq P u (st.2.2.2.1 - xStar))) else 0
  have hΦ_meas : ∀ k, Measurable (Φ_mgf k) := fun k => by
    have hal : Measurable (fun st : FltRunState d => st.2.2.2.2) :=
      measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))
    have hx : Measurable (fun st : FltRunState d => st.2.2.2.1) :=
      measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))
    have hd' := hx.sub (measurable_const (a := xStar))
    have hpp := measurable_projPerp_joint.comp ((measurable_const (a := u)).prodMk (measurable_fst.comp hd'))
    have hpu := measurable_projU_joint.comp ((measurable_const (a := u)).prodMk (measurable_fst.comp hd'))
    have hr' := measurable_fst.comp (measurable_snd.comp hd')
    have hq' := measurable_snd.comp (measurable_snd.comp hd')
    have hmin := (measurable_const (a := (2 * fltBstar) ^ 2)).min ((((hpp.norm.pow_const 2).add ((hpu.norm.pow_const 2).const_mul (fltRhoU P))).add
      (hr'.pow_const 2)).add ((hq'.pow_const 2).const_mul (fltSigmaQ P)))
    exact Measurable.ite (hal (measurableSet_singleton true))
      (Real.continuous_exp.measurable.comp (hmin.const_mul (s_mgf * w_wt k))) measurable_const
  have hΦ_bd : ∀ k st, |Φ_mgf k st| ≤ Real.exp (s_mgf * (2 * fltBstar) ^ 2) := fun k st => by
    dsimp [Φ_mgf]; split_ifs
    · rw [abs_of_pos (Real.exp_pos _)]
      refine Real.exp_le_exp.mpr ?_
      have h1 : s_mgf * w_wt k ≤ s_mgf := mul_le_of_le_one_right hs_pos.le (hw_le1 k)
      exact mul_le_mul h1 (min_le_left _ _) (le_min (by positivity) (fltNormSq_nonneg _ _ _)) hs_pos.le
    · rw [abs_zero]; exact (Real.exp_pos _).le
  have hmgf_ind : ∀ k ≤ m_idx,
      ∫ τ, Φ_mgf k ((iterKernel Ks k).output s₀ τ) ∂canMeasure ((iterKernel Ks k).toBM s₀) f ≤
        Real.exp (s_mgf * w_wt 0 * fltNormSq P u (x₀ - xStar) +
          ∑ i ∈ Finset.range k, (s_mgf * w_wt (i + 1) * c_drift + (s_mgf * w_wt (i + 1)) ^ 2 / 2 * M_Z ^ 2)) := by
    intro k; induction k with
    | zero =>
        intro _
        have : IsProbabilityMeasure (canMeasure ((iterKernel Ks 0).toBM s₀) f) := isProbabilityMeasure_canMeasure _ hf
        have h0 : ∀ τ : Transcript d (1 * 0), Φ_mgf 0 ((iterKernel Ks 0).output s₀ τ) =
            Real.exp (s_mgf * w_wt 0 * fltNormSq P u (x₀ - xStar)) := fun τ => by
          have h0_out : (iterKernel Ks 0).output s₀ τ = s₀ := rfl
          rw [h0_out]
          dsimp [Φ_mgf, s₀, filterLevelInit]
          split_ifs with h
          · change Real.exp (s_mgf * w_wt 0 * min ((2 * fltBstar) ^ 2) (fltNormSq P u (x₀ - xStar))) = _
            rw [min_eq_right (by rw [hD0_sym]; linarith [hxStar_dist, sq_nonneg fltBstar])]
          · simp only [decide_eq_true_eq] at h; exact absurd hvalid h
        simp_rw [h0, integral_const, probReal_univ, one_smul, Finset.range_zero, Finset.sum_empty, add_zero]
        exact le_rfl
    | succ k ihk =>
        intro hk1
        have hkm : k < m_idx := Nat.lt_of_succ_le hk1
        have hkn : k < fltSteps P j := lt_trans hkm hm_lt
        have : IsProbabilityMeasure (canMeasure ((iterKernel Ks k).toBM s₀) f) := isProbabilityMeasure_canMeasure _ hf
        change ∫ τ, Φ_mgf (k + 1) (((iterKernel Ks k).comp Ks).output s₀ τ)
            ∂canMeasure (((iterKernel Ks k).comp Ks).toBM s₀) f ≤ _
        rw [HaltingKernel.integral_comp_out (iterKernel Ks k) Ks s₀ hf (hΦ_meas (k + 1)) (hΦ_bd (k + 1))]
        let mult_k := Real.exp (s_mgf * w_wt (k + 1) * c_drift + (s_mgf * w_wt (k + 1)) ^ 2 / 2 * M_Z ^ 2)
        have hinner : ∀ τ₁, ∫ τ₂, Φ_mgf (k + 1) (Ks.output ((iterKernel Ks k).output s₀ τ₁) τ₂)
              ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ τ₁)) f ≤
            Φ_mgf k ((iterKernel Ks k).output s₀ τ₁) * mult_k := fun τ₁ => by
          have hst := iterKernel_preserves_indexed Ks (fltRunInv P inp j) hS_pres k s₀ hS0 τ₁
          set st := (iterKernel Ks k).output s₀ τ₁
          have : IsProbabilityMeasure (canMeasure (Ks.toBM st) f) := isProbabilityMeasure_canMeasure _ hf
          by_cases hal : st.2.2.2.2 = true
          · have h2 := (filterLevel_1step_precision P hL14 hf hgf href hfr hu ha hP0_lt1 h0_dom hpsi0 hrb hbc hkn hst hal).2.1
              (s_mgf * w_wt (k + 1)) (mul_nonneg hs_pos.le (hw_pos _).le)
            have hle_pt : ∀ τ₂, Φ_mgf (k + 1) (Ks.output st τ₂) ≤
                Real.exp ((s_mgf * w_wt (k + 1)) * min ((2 * fltBstar) ^ 2) (fltNormSq P u ((Ks.output st τ₂).2.2.2.1 - xStar))) := fun τ₂ => by
              dsimp [Φ_mgf]; split_ifs; exact le_rfl; exact (Real.exp_pos _).le
            have hL_int : Integrable (fun τ₂ => Φ_mgf (k + 1) (Ks.output st τ₂)) (canMeasure (Ks.toBM st) f) :=
              Integrable.of_bound ((hΦ_meas (k + 1)).comp (Ks.measurable_output_at st)).aestronglyMeasurable
                (Real.exp (s_mgf * (2 * fltBstar) ^ 2)) (Filter.Eventually.of_forall fun τ₂ => by rw [Real.norm_eq_abs]; exact hΦ_bd _ _)
            have hR_int : Integrable (fun τ₂ => Real.exp ((s_mgf * w_wt (k + 1)) * min ((2 * fltBstar) ^ 2)
                (fltNormSq P u ((Ks.output st τ₂).2.2.2.1 - xStar)))) (canMeasure (Ks.toBM st) f) := by
              have hx' : Measurable (fun τ₂ => (Ks.output st τ₂).2.2.2.1) :=
                measurable_fst.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (Ks.measurable_output_at st))))
              have hd' := hx'.sub (measurable_const (a := xStar))
              have hpp := measurable_projPerp_joint.comp ((measurable_const (a := u)).prodMk (measurable_fst.comp hd'))
              have hpu := measurable_projU_joint.comp ((measurable_const (a := u)).prodMk (measurable_fst.comp hd'))
              have hr' := measurable_fst.comp (measurable_snd.comp hd')
              have hq' := measurable_snd.comp (measurable_snd.comp hd')
              have hmin := (measurable_const (a := (2 * fltBstar) ^ 2)).min ((((hpp.norm.pow_const 2).add ((hpu.norm.pow_const 2).const_mul (fltRhoU P))).add
                (hr'.pow_const 2)).add ((hq'.pow_const 2).const_mul (fltSigmaQ P)))
              exact Integrable.of_bound (Real.continuous_exp.measurable.comp (hmin.const_mul _)).aestronglyMeasurable
                (Real.exp (s_mgf * (2 * fltBstar) ^ 2)) (Filter.Eventually.of_forall fun _ => by
                  rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
                  exact Real.exp_le_exp.mpr (mul_le_mul (mul_le_of_le_one_right hs_pos.le (hw_le1 _))
                    (min_le_left _ _) (le_min (by positivity) (fltNormSq_nonneg _ _ _)) hs_pos.le))
            have hmono := le_trans (integral_mono hL_int hR_int hle_pt) h2
            have hw_step : w_wt (k + 1) * α = w_wt k := by
              dsimp [w_wt]; rw [← pow_succ]; congr 1; omega
            have hmin_st : min ((2 * fltBstar) ^ 2) (fltNormSq P u (st.2.2.2.1 - xStar)) = fltNormSq P u (st.2.2.2.1 - xStar) :=
              min_eq_right (le_trans ((fltNormSq_tri_bounds P hxStar_dist).1 (hst.2.2.2.2.1 hal)) (by nlinarith))
            have hrew : Real.exp (s_mgf * w_wt (k + 1) * α * fltNormSq P u (st.2.2.2.1 - xStar) +
                s_mgf * w_wt (k + 1) * c_drift + (s_mgf * w_wt (k + 1)) ^ 2 / 2 * M_Z ^ 2) =
                Φ_mgf k st * mult_k := by
              dsimp only [Φ_mgf, mult_k]; simp only [hal, ↓reduceIte, hmin_st]
              rw [← Real.exp_add]; congr 1
              have hmul : s_mgf * w_wt (k + 1) * α = s_mgf * w_wt k := by rw [mul_assoc, hw_step]
              rw [hmul]; ring
            rwa [hrew] at hmono
          · have hnot : ¬(filterLevelStepSM P).active st := by unfold filterLevelStepSM; exact fun h => hal h.1
            have h0 : ∀ τ₂, Φ_mgf (k + 1) (Ks.output st τ₂) = 0 := fun τ₂ => by
              have hout := (filterLevelStepSM P).toHaltingKernel_output_inactive hnot τ₂
              change Ks.output st τ₂ = st at hout
              rw [hout]; dsimp [Φ_mgf]; simp [hal]
            have h0s : Φ_mgf k st = 0 := by dsimp [Φ_mgf]; simp [hal]
            simp_rw [h0, h0s, integral_zero, zero_mul]; exact le_rfl
        have hL_int : Integrable (fun τ₁ => ∫ τ₂, Φ_mgf (k + 1) (Ks.output ((iterKernel Ks k).output s₀ τ₁) τ₂)
            ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ τ₁)) f) (canMeasure ((iterKernel Ks k).toBM s₀) f) := by
          have hm := (Ks.measurable_expected_fn hf (fun p : FltRunState d × FltRunState d => Φ_mgf (k + 1) p.2)
            ((hΦ_meas (k + 1)).comp measurable_snd)).comp ((iterKernel Ks k).measurable_output_at s₀)
          refine Integrable.of_bound hm.aestronglyMeasurable (Real.exp (s_mgf * (2 * fltBstar) ^ 2))
            (Filter.Eventually.of_forall fun τ₁ => ?_)
          have : IsProbabilityMeasure (canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ τ₁)) f) :=
            isProbabilityMeasure_canMeasure _ hf
          rw [Real.norm_eq_abs]
          calc |∫ τ₂, Φ_mgf (k + 1) _ ∂_| ≤ ∫ τ₂, |Φ_mgf (k + 1) _| ∂_ := abs_integral_le_integral_abs
            _ ≤ ∫ _τ₂, Real.exp (s_mgf * (2 * fltBstar) ^ 2) ∂_ :=
                integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
                  (integrable_const _) (Filter.Eventually.of_forall fun _ => hΦ_bd _ _)
            _ = Real.exp (s_mgf * (2 * fltBstar) ^ 2) := by simp
        have hΦk_int : Integrable (fun τ₁ => Φ_mgf k ((iterKernel Ks k).output s₀ τ₁)) (canMeasure ((iterKernel Ks k).toBM s₀) f) :=
          Integrable.of_bound ((hΦ_meas k).comp ((iterKernel Ks k).measurable_output_at s₀)).aestronglyMeasurable
            (Real.exp (s_mgf * (2 * fltBstar) ^ 2)) (Filter.Eventually.of_forall fun _ => by rw [Real.norm_eq_abs]; exact hΦ_bd _ _)
        have hmono := integral_mono hL_int (hΦk_int.mul_const mult_k) hinner
        rw [integral_mul_const] at hmono
        calc _ ≤ _ * mult_k := le_trans hmono (mul_le_mul_of_nonneg_right (ihk hkm.le) (Real.exp_pos _).le)
          _ = _ := by dsimp [mult_k]; rw [← Real.exp_add, Finset.sum_range_succ]; congr 1; ring
  have : IsProbabilityMeasure (canMeasure ((iterKernel Ks m_idx).toBM s₀) f) := isProbabilityMeasure_canMeasure _ hf
  have hal_m : Measurable (fun st : FltRunState d => if st.2.2.2.2 = true then (1 : ℝ) else 0) :=
    Measurable.ite ((measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))) (measurableSet_singleton true))
      measurable_const measurable_const
  have hp_next : pAlive (m_idx + 1) =
      ∫ τ₁, (∫ τ₂, (if (Ks.output ((iterKernel Ks m_idx).output s₀ τ₁) τ₂).2.2.2.2 = true then (1 : ℝ) else 0)
        ∂canMeasure (Ks.toBM ((iterKernel Ks m_idx).output s₀ τ₁)) f)
        ∂canMeasure ((iterKernel Ks m_idx).toBM s₀) f := by
    dsimp only [pAlive]
    change ∫ τ, (if (((iterKernel Ks m_idx).comp Ks).output s₀ τ).2.2.2.2 = true then (1 : ℝ) else 0)
        ∂canMeasure (((iterKernel Ks m_idx).comp Ks).toBM s₀) f = _
    exact HaltingKernel.integral_comp_out (iterKernel Ks m_idx) Ks s₀ hf hal_m (C := 1)
      (fun st => by split_ifs <;> norm_num)
  have hp_diff : (pAlive m_idx - pAlive (m_idx + 1)) * Real.exp (s_mgf * ((9 / 16 : ℝ) * fltBstar ^ 2)) ≤
      (∫ τ₁, Φ_mgf m_idx ((iterKernel Ks m_idx).output s₀ τ₁) ∂canMeasure ((iterKernel Ks m_idx).toBM s₀) f) *
        Real.exp (s_mgf * c_drift + s_mgf ^ 2 / 2 * M_Z ^ 2) := by
    rw [hp_next]
    have hI1 : Integrable (fun τ₁ => if ((iterKernel Ks m_idx).output s₀ τ₁).2.2.2.2 = true then (1 : ℝ) else 0)
        (canMeasure ((iterKernel Ks m_idx).toBM s₀) f) :=
      Integrable.of_bound (hal_m.comp ((iterKernel Ks m_idx).measurable_output_at s₀)).aestronglyMeasurable
        1 (Filter.Eventually.of_forall fun _ => by split_ifs <;> norm_num)
    have hI2 : Integrable (fun τ₁ => ∫ τ₂, (if (Ks.output ((iterKernel Ks m_idx).output s₀ τ₁) τ₂).2.2.2.2 = true then (1 : ℝ) else 0)
          ∂canMeasure (Ks.toBM ((iterKernel Ks m_idx).output s₀ τ₁)) f) (canMeasure ((iterKernel Ks m_idx).toBM s₀) f) := by
      have hm := (Ks.measurable_expected_fn hf (fun p : FltRunState d × FltRunState d =>
          if p.2.2.2.2.2 = true then (1 : ℝ) else 0) (hal_m.comp measurable_snd)).comp
        ((iterKernel Ks m_idx).measurable_output_at s₀)
      refine Integrable.of_bound hm.aestronglyMeasurable 1 (Filter.Eventually.of_forall fun τ₁ => ?_)
      have : IsProbabilityMeasure (canMeasure (Ks.toBM ((iterKernel Ks m_idx).output s₀ τ₁)) f) :=
        isProbabilityMeasure_canMeasure _ hf
      rw [Real.norm_eq_abs]
      calc |∫ τ₂, _ ∂_| ≤ ∫ τ₂, |_| ∂_ := abs_integral_le_integral_abs
        _ ≤ ∫ _τ₂, (1 : ℝ) ∂_ := integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
              (integrable_const _) (Filter.Eventually.of_forall fun _ => by dsimp only; split_ifs <;> norm_num)
        _ = 1 := by simp
    rw [← integral_sub hI1 hI2, ← integral_mul_const]
    have hΦm_int : Integrable (fun τ₁ => Φ_mgf m_idx ((iterKernel Ks m_idx).output s₀ τ₁))
        (canMeasure ((iterKernel Ks m_idx).toBM s₀) f) :=
      Integrable.of_bound ((hΦ_meas m_idx).comp ((iterKernel Ks m_idx).measurable_output_at s₀)).aestronglyMeasurable
        (Real.exp (s_mgf * (2 * fltBstar) ^ 2)) (Filter.Eventually.of_forall fun _ => by rw [Real.norm_eq_abs]; exact hΦ_bd _ _)
    rw [← integral_mul_const]
    refine integral_mono ((hI1.sub hI2).mul_const _) (hΦm_int.mul_const _) fun τ₁ => ?_
    have hst := iterKernel_preserves_indexed Ks (fltRunInv P inp j) hS_pres m_idx s₀ hS0 τ₁
    set st := (iterKernel Ks m_idx).output s₀ τ₁
    have : IsProbabilityMeasure (canMeasure (Ks.toBM st) f) := isProbabilityMeasure_canMeasure _ hf
    by_cases hal : st.2.2.2.2 = true
    · simp only [hal, ↓reduceIte]
      have hcomp_id : 1 - ∫ τ₂, (if (Ks.output st τ₂).2.2.2.2 = true then (1 : ℝ) else 0) ∂canMeasure (Ks.toBM st) f =
          ∫ τ₂, (if (Ks.output st τ₂).2.2.2.2 = false then (1 : ℝ) else 0) ∂canMeasure (Ks.toBM st) f := by
        have ht_int : Integrable (fun τ₂ => if (Ks.output st τ₂).2.2.2.2 = true then (1 : ℝ) else 0) (canMeasure (Ks.toBM st) f) :=
          Integrable.of_bound (hal_m.comp (Ks.measurable_output_at st)).aestronglyMeasurable 1
            (Filter.Eventually.of_forall fun _ => by split_ifs <;> norm_num)
        have h1 : (1 : ℝ) = ∫ _τ₂, (1 : ℝ) ∂canMeasure (Ks.toBM st) f := by simp
        conv_lhs => arg 1; rw [h1]
        rw [← integral_sub (integrable_const _) ht_int]
        refine integral_congr_ae (Filter.Eventually.of_forall fun τ₂ => ?_)
        dsimp only; cases (Ks.output st τ₂).2.2.2.2 <;> norm_num
      rw [hcomp_id]
      have h3 := (filterLevel_1step_precision P hL14 hf hgf href hfr hu ha hP0_lt1 h0_dom hpsi0 hrb hbc hm_lt hst hal).2.2
        s_mgf hs_pos.le
      have hwm : w_wt m_idx = α := by dsimp [w_wt]; rw [show m_idx + 1 - m_idx = 1 by omega, pow_one]
      have hmin_st : min ((2 * fltBstar) ^ 2) (fltNormSq P u (st.2.2.2.1 - xStar)) = fltNormSq P u (st.2.2.2.1 - xStar) :=
        min_eq_right (le_trans ((fltNormSq_tri_bounds P hxStar_dist).1 (hst.2.2.2.2.1 hal)) (by nlinarith))
      have hrew : Real.exp (s_mgf * α * fltNormSq P u (st.2.2.2.1 - xStar) + s_mgf * c_drift + s_mgf ^ 2 / 2 * M_Z ^ 2) =
          Φ_mgf m_idx st * Real.exp (s_mgf * c_drift + s_mgf ^ 2 / 2 * M_Z ^ 2) := by
        dsimp only [Φ_mgf]; simp only [hal, ↓reduceIte, hmin_st, hwm]; rw [← Real.exp_add]; congr 1; ring
      rwa [hrew] at h3
    · have hnot : ¬(filterLevelStepSM P).active st := by unfold filterLevelStepSM; exact fun h => hal h.1
      have h0 : ∀ τ₂, (if (Ks.output st τ₂).2.2.2.2 = true then (1 : ℝ) else 0) = 0 := fun τ₂ => by
        have hout := (filterLevelStepSM P).toHaltingKernel_output_inactive hnot τ₂
        change Ks.output st τ₂ = st at hout
        rw [hout]; simp [hal]
      simp_rw [h0, integral_zero]; simp [hal, Φ_mgf]
  have hcomb := le_trans hp_diff (mul_le_mul_of_nonneg_right (hmgf_ind m_idx le_rfl) (Real.exp_pos _).le)
  rw [← Real.exp_add] at hcomb
  have hw_last : w_wt (m_idx + 1) = 1 := by dsimp [w_wt]; simp
  have hsum_w1 : ∑ i ∈ Finset.range (m_idx + 1), w_wt (i + 1) ≤ (2 * fltOmega * η)⁻¹ := by
    rw [← Fin.sum_univ_eq_sum_range (fun i => w_wt (i + 1)) (m_idx + 1)]
    have hrev := Fintype.sum_equiv (Fin.revPerm (n := m_idx + 1))
      (fun i : Fin (m_idx + 1) => w_wt (i.1 + 1)) (fun r : Fin (m_idx + 1) => α ^ r.1)
      (fun i => by dsimp [w_wt, Fin.revPerm, Fin.rev])
    rw [hrev, Fin.sum_univ_eq_sum_range (fun r => α ^ r) (m_idx + 1), geom_sum_eq (by dsimp [α]; linarith [mul_pos fltOmega_pos hη0])]
    have hneg : (α ^ (m_idx + 1) - 1) / (α - 1) = (1 - α ^ (m_idx + 1)) / (2 * fltOmega * η) := by
      dsimp [α]; rw [← neg_div_neg_eq]; ring_nf
    rw [hneg]
    calc (1 - α ^ (m_idx + 1)) / (2 * fltOmega * η)
        ≤ 1 / (2 * fltOmega * η) := div_le_div_of_nonneg_right (by linarith [pow_nonneg hα_pos.le (m_idx + 1)]) (by have := fltOmega_pos; positivity)
      _ = (2 * fltOmega * η)⁻¹ := one_div _
  have hsum_w2 : ∑ i ∈ Finset.range (m_idx + 1), (w_wt (i + 1)) ^ 2 ≤ (2 * fltOmega * η)⁻¹ := by
    refine le_trans (Finset.sum_le_sum fun i _ => ?_) hsum_w1
    rw [sq]; exact mul_le_of_le_one_right (hw_pos _).le (hw_le1 _)
  have hexp_le : (s_mgf * w_wt 0 * fltNormSq P u (x₀ - xStar) +
        ∑ i ∈ Finset.range m_idx, (s_mgf * w_wt (i + 1) * c_drift + (s_mgf * w_wt (i + 1)) ^ 2 / 2 * M_Z ^ 2)) +
        (s_mgf * c_drift + s_mgf ^ 2 / 2 * M_Z ^ 2) - s_mgf * ((9 / 16 : ℝ) * fltBstar ^ 2) ≤ -100 * P.L ^ 2 := by
    have hfold : (∑ i ∈ Finset.range m_idx, (s_mgf * w_wt (i + 1) * c_drift + (s_mgf * w_wt (i + 1)) ^ 2 / 2 * M_Z ^ 2)) +
          (s_mgf * c_drift + s_mgf ^ 2 / 2 * M_Z ^ 2) =
        (s_mgf * c_drift) * (∑ i ∈ Finset.range (m_idx + 1), w_wt (i + 1)) +
          (s_mgf ^ 2 / 2 * M_Z ^ 2) * (∑ i ∈ Finset.range (m_idx + 1), (w_wt (i + 1)) ^ 2) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, Finset.sum_range_succ, hw_last]
      have hcongr : ∑ i ∈ Finset.range m_idx, (s_mgf * w_wt (i + 1) * c_drift + (s_mgf * w_wt (i + 1)) ^ 2 / 2 * M_Z ^ 2) =
          ∑ i ∈ Finset.range m_idx, (s_mgf * c_drift * w_wt (i + 1) + s_mgf ^ 2 / 2 * M_Z ^ 2 * w_wt (i + 1) ^ 2) :=
        Finset.sum_congr rfl fun _ _ => by ring
      rw [hcongr]; ring
    have ht1 : s_mgf * w_wt 0 * fltNormSq P u (x₀ - xStar) ≤ (1 / 16 : ℝ) * s_mgf * fltBstar ^ 2 := by
      have h1 : w_wt 0 * fltNormSq P u (x₀ - xStar) ≤ (1 / 16 : ℝ) * fltBstar ^ 2 := by
        calc _ ≤ 1 * fltNormSq P u (x₀ - xStar) := mul_le_mul_of_nonneg_right (hw_le1 0) (fltNormSq_nonneg _ _ _)
          _ = fltNormSq P u (xStar - x₀) := by rw [one_mul, hD0_sym]
          _ ≤ (fltBstar / 4) ^ 2 := hxStar_dist.le
          _ = (1 / 16 : ℝ) * fltBstar ^ 2 := by ring
      have := mul_le_mul_of_nonneg_left h1 hs_pos.le; linarith
    have ht2 : (s_mgf * c_drift) * (∑ i ∈ Finset.range (m_idx + 1), w_wt (i + 1)) ≤ (1 / 16 : ℝ) * s_mgf * fltBstar ^ 2 := by
      have h1 : c_drift * (∑ i ∈ Finset.range (m_idx + 1), w_wt (i + 1)) ≤ (1 / 16 : ℝ) * fltBstar ^ 2 := by
        have h2j1 : ((2 : ℝ)⁻¹) ^ j ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
        have hB16 : (1 : ℝ) ≤ (1 / 16 : ℝ) * fltBstar ^ 2 := by unfold fltBstar; norm_num
        calc _ ≤ c_drift * (2 * fltOmega * η)⁻¹ := mul_le_mul_of_nonneg_left hsum_w1 hcd_nn
          _ = c_drift / (2 * fltOmega * η) := by rw [div_eq_mul_inv]
          _ ≤ ((2 : ℝ)⁻¹) ^ j / 3 := hcd_ratio
          _ ≤ (1 / 16 : ℝ) * fltBstar ^ 2 := by linarith
      have := mul_le_mul_of_nonneg_left h1 hs_pos.le; linarith
    have ht3 : (s_mgf ^ 2 / 2 * M_Z ^ 2) * (∑ i ∈ Finset.range (m_idx + 1), (w_wt (i + 1)) ^ 2) ≤
        (1 / 8 : ℝ) * s_mgf * fltBstar ^ 2 := by
      have hMZ2 : M_Z ^ 2 = 25 * η ^ 2 * fltBstar ^ 2 * fltVs P := by
        dsimp [M_Z]; rw [mul_pow, mul_pow, mul_pow, Real.sq_sqrt (fltVs_pos P).le]; ring
      have h1 : (s_mgf ^ 2 / 2 * M_Z ^ 2) * (2 * fltOmega * η)⁻¹ =
          (1 / 8 : ℝ) * s_mgf * fltBstar ^ 2 * ((2 : ℝ)⁻¹) ^ j := by
        rw [hMZ2]; dsimp only [s_mgf]
        have hrew : (fltOmega * P.L ^ 4 / 50) ^ 2 / 2 * (25 * η ^ 2 * fltBstar ^ 2 * fltVs P) * (2 * fltOmega * η)⁻¹ =
            (1 / 8 : ℝ) * (fltOmega * P.L ^ 4 / 50) * fltBstar ^ 2 * (P.L ^ 4 * (η * fltVs P)) := by
          field_simp [fltOmega_pos.ne', hη0.ne']; ring
        rw [hrew, hηVs, mul_div_cancel₀ _ (pow_pos hL0 4).ne']
      have h2j1 : ((2 : ℝ)⁻¹) ^ j ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
      calc _ ≤ (s_mgf ^ 2 / 2 * M_Z ^ 2) * (2 * fltOmega * η)⁻¹ :=
            mul_le_mul_of_nonneg_left hsum_w2 (by positivity)
        _ = (1 / 8 : ℝ) * s_mgf * fltBstar ^ 2 * ((2 : ℝ)⁻¹) ^ j := h1
        _ ≤ (1 / 8 : ℝ) * s_mgf * fltBstar ^ 2 * 1 :=
            mul_le_mul_of_nonneg_left h2j1 (by positivity)
        _ = (1 / 8 : ℝ) * s_mgf * fltBstar ^ 2 := mul_one _
    have hsB : 100 * P.L ^ 2 ≤ (5 / 16 : ℝ) * s_mgf * fltBstar ^ 2 := by
      dsimp [s_mgf]
      have hL24 : P.L ^ 2 ≤ P.L ^ 4 := pow_le_pow_right₀ hL1 (by norm_num)
      have hc : (100 : ℝ) ≤ (5 / 16 : ℝ) * (fltOmega / 50) * fltBstar ^ 2 := by unfold fltOmega fltBstar; norm_num
      have hrew : (5 / 16 : ℝ) * (fltOmega * P.L ^ 4 / 50) * fltBstar ^ 2 =
          ((5 / 16 : ℝ) * (fltOmega / 50) * fltBstar ^ 2) * P.L ^ 4 := by ring
      rw [hrew]
      exact le_trans (mul_le_mul_of_nonneg_left hL24 (by norm_num)) (mul_le_mul_of_nonneg_right hc (by positivity))
    linarith only [hfold, ht1, ht2, ht3, hsB]
  rw [← mul_le_mul_iff_left₀ (Real.exp_pos (s_mgf * ((9 / 16 : ℝ) * fltBstar ^ 2)))]
  calc _ ≤ Real.exp ((s_mgf * w_wt 0 * fltNormSq P u (x₀ - xStar) +
          ∑ i ∈ Finset.range m_idx, (s_mgf * w_wt (i + 1) * c_drift + (s_mgf * w_wt (i + 1)) ^ 2 / 2 * M_Z ^ 2)) +
          (s_mgf * c_drift + s_mgf ^ 2 / 2 * M_Z ^ 2)) := hcomb
    _ ≤ Real.exp (-100 * P.L ^ 2 + s_mgf * ((9 / 16 : ℝ) * fltBstar ^ 2)) := Real.exp_le_exp.mpr (by linarith)
    _ = Real.exp (-100 * P.L ^ 2) * Real.exp (s_mgf * ((9 / 16 : ℝ) * fltBstar ^ 2)) := Real.exp_add _ _

/-- Step A1 survival mean-square contraction helper for `filterLevel_precision_bound`. -/
private lemma filterLevel_precision_A1 {d : ℕ} (P : StageParams d) (hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (hgf : GoodFrame P f c m A)
    {f_r : ℝ} (href : GoodRef P f m A f_r) (hfr : |f_r| ≤ 3)
    {u a : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u) (ha : ‖a‖ ≤ fltMa)
    (hP0_lt1 : scaledP P m A (1 / 2) 0 < 1) (h0_dom : (0 : EuclideanSpace ℝ (Fin d)) ∈ filterDom P m A)
    (hpsi0 : |filterPsi P f m A f_r 0| ≤ 1 / 4)
    (hrb : ∀ {x : FltState d}, x ∈ fltFeas P m A → fltNormSq P u (x - (0, fltR0 P, 0)) ≤ fltBstar ^ 2 →
      ∀ W b,
        let w := x.2.1⁻¹ • x.1
        let ψt := fltReadPsi P m A f_r u w W b
        let mt := fltReadGrad P m A u w W b
        ‖mt‖ ≤ 60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h ∧
        fltDualNormSq P u (fltStochOp P u a x ψt mt) ≤ fltVs P)
    (hbc : ∀ {x : FltState d}, x ∈ fltFeas P m A → fltNormSq P u (x - (0, fltR0 P, 0)) ≤ fltBstar ^ 2 →
      let w := x.2.1⁻¹ • x.1
      let Eψ := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * fltReadPsi P m A f_r u w W true +
        (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * fltReadPsi P m A f_r u w W false) ∂stdGauss d
      let Em := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) • fltReadGrad P m A u w W true +
        (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) • fltReadGrad P m A u w W false) ∂stdGauss d
      fltDualNormSq P u (fltStochOp P u a x Eψ Em - fltTrueOp P f m A f_r u a x) ≤ Real.exp (-P.L ^ 2 / 4))
    {j : ℕ} (hj_le : j ≤ fltJ1 P)
    (hcd_ratio : (fltEta P j ^ 2 * fltVs P + 3 * fltBstar * fltEta P j * Real.exp (-P.L ^ 2 / 8)) /
      (2 * fltOmega * fltEta P j) ≤ ((2 : ℝ)⁻¹) ^ j / 3) :
    let inp : FltIn d := (m, A, f_r, u, a)
    let Ks := filterLevelStepKernel P
    let s₀ := filterLevelInit P (inp, j)
    let nj := fltSteps P j
    let xStar := fltExactStar P f m A f_r u a
    let Dpot_cap : FltRunState d → ℝ := fun st =>
      if st.2.2.2.2 = true then min ((2 * fltBstar) ^ 2) (fltNormSq P u (st.2.2.2.1 - xStar)) else 0
    ∫ τ, Dpot_cap ((iterKernel Ks nj).output s₀ τ) ∂canMeasure ((iterKernel Ks nj).toBM s₀) f ≤ ((2 : ℝ)⁻¹) ^ j / 2 := by
  intro inp Ks s₀ nj xStar Dpot_cap
  have hL500 : 500000 ≤ P.L := by linarith
  have hd0 := P.d_pos; have hd1 := P.d_ge_one; have hL0 := P.L_pos; have hL1 := P.L_ge_one
  have hh0 := P.h_pos; have hh1 := P.h_le_cent
  have hvalid : FltInValid P inp := ⟨hP0_lt1, hu, ha, hfr⟩
  let x₀ : FltState d := (0, fltR0 P, 0)
  have ⟨_, _, _, hxStar_dist, _, _, _⟩ := fltExact_properties P hf m A f_r hu ha h0_dom hpsi0
  have hD0_sym : fltNormSq P u (x₀ - xStar) = fltNormSq P u (xStar - x₀) := by
    unfold fltNormSq
    change ‖projPerp u (x₀.1 - xStar.1)‖ ^ 2 + fltRhoU P * ‖projU u (x₀.1 - xStar.1)‖ ^ 2 +
        (x₀.2.1 - xStar.2.1) ^ 2 + fltSigmaQ P * (x₀.2.2 - xStar.2.2) ^ 2 =
      ‖projPerp u (xStar.1 - x₀.1)‖ ^ 2 + fltRhoU P * ‖projU u (xStar.1 - x₀.1)‖ ^ 2 +
        (xStar.2.1 - x₀.2.1) ^ 2 + fltSigmaQ P * (xStar.2.2 - x₀.2.2) ^ 2
    rw [projPerp_sub, projPerp_sub, norm_sub_rev (projPerp u x₀.1) (projPerp u xStar.1),
      projU_sub, projU_sub, norm_sub_rev (projU u x₀.1) (projU u xStar.1)]; ring
  let η := fltEta P j
  have hη0 : 0 < η := fltEta_pos P j
  have hηVs : η * fltVs P = ((2 : ℝ)⁻¹) ^ j / P.L ^ 4 := by
    dsimp [η]; unfold fltEta; field_simp [(fltVs_pos P).ne']
  have h2ωη_le : 2 * fltOmega * η ≤ 1 / 2 := by
    have hVs1 : 1 ≤ fltVs P := by
      unfold fltVs; rw [one_le_div (sq_pos_of_pos hh0)]
      have hR2 : 1 ≤ P.R ^ 2 := by unfold StageParams.R; rw [Real.sq_sqrt hd0.le]; exact hd1
      have hL100 : 1 ≤ P.L ^ 100 := one_le_pow₀ hL1
      have hh2 : P.h ^ 2 ≤ 1 := by nlinarith only [hh0, hh1]
      have hdR : 1 ≤ (d : ℝ) * P.R ^ 2 := by nlinarith only [hd1, hR2]
      have hprod : 1 ≤ (d : ℝ) * P.R ^ 2 * P.L ^ 100 := by nlinarith only [hdR, hL100]
      linarith only [hh2, hprod]
    have hη1 : η ≤ 1 := by
      have h2j : ((2 : ℝ)⁻¹) ^ j ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
      have hL4 : 1 ≤ P.L ^ 4 := one_le_pow₀ hL1
      have h1 : η * fltVs P ≤ 1 := by rw [hηVs, div_le_one (by positivity)]; linarith only [h2j, hL4]
      nlinarith only [hη0, hVs1, h1]
    unfold fltOmega; norm_num at *; linarith only [hη0, hη1]
  let α : ℝ := 1 - 2 * fltOmega * η
  have hα_pos : 0 < α := by dsimp [α]; linarith only [h2ωη_le]
  have ⟨h2j_exp, _⟩ := fltLevel_exp_bounds P hL14 hj_le
  have ⟨hS0, hS_pres, _, _, _⟩ :=
    filterLevel_inv_and_prefix P hL14 hf hgf hfr hu ha hP0_lt1
      (fun hx hxb W b => (hrb hx hxb W b).2) hj_le
  let c_drift : ℝ := η ^ 2 * fltVs P + 3 * fltBstar * η * Real.exp (-P.L ^ 2 / 8)
  have hB0 : 0 < fltBstar := by unfold fltBstar; positivity
  have hcd_nn : 0 ≤ c_drift := by dsimp [c_drift]; have := (fltVs_pos P).le; positivity
  have hDcap_meas : Measurable Dpot_cap := by
    have hal : Measurable (fun st : FltRunState d => st.2.2.2.2) :=
      measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))
    have hx : Measurable (fun st : FltRunState d => st.2.2.2.1) :=
      measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))
    have hd' := hx.sub (measurable_const (a := xStar))
    have hpp := measurable_projPerp_joint.comp ((measurable_const (a := u)).prodMk (measurable_fst.comp hd'))
    have hpu := measurable_projU_joint.comp ((measurable_const (a := u)).prodMk (measurable_fst.comp hd'))
    have hr' := measurable_fst.comp (measurable_snd.comp hd')
    have hq' := measurable_snd.comp (measurable_snd.comp hd')
    exact Measurable.ite (hal (measurableSet_singleton true))
      ((measurable_const (a := (2 * fltBstar) ^ 2)).min ((((hpp.norm.pow_const 2).add ((hpu.norm.pow_const 2).const_mul (fltRhoU P))).add
        (hr'.pow_const 2)).add ((hq'.pow_const 2).const_mul (fltSigmaQ P))))
      measurable_const
  have hDcap_bd : ∀ st, |Dpot_cap st| ≤ (2 * fltBstar) ^ 2 := fun st => by
    dsimp [Dpot_cap]; split_ifs
    · rw [abs_of_nonneg (le_min (sq_nonneg _) (fltNormSq_nonneg _ _ _))]; exact min_le_left _ _
    · simp; positivity
  have hA1_ind : ∀ k ≤ nj,
      ∫ τ, Dpot_cap ((iterKernel Ks k).output s₀ τ) ∂canMeasure ((iterKernel Ks k).toBM s₀) f ≤
        α ^ k * fltNormSq P u (x₀ - xStar) + c_drift / (2 * fltOmega * η) := by
    intro k; induction k with
    | zero =>
        intro _
        have : IsProbabilityMeasure (canMeasure ((iterKernel Ks 0).toBM s₀) f) := isProbabilityMeasure_canMeasure _ hf
        have h0 : ∀ τ : Transcript d (1 * 0), Dpot_cap ((iterKernel Ks 0).output s₀ τ) = fltNormSq P u (x₀ - xStar) := fun τ => by
          have h0_out : (iterKernel Ks 0).output s₀ τ = s₀ := rfl
          rw [h0_out]
          dsimp [Dpot_cap, s₀, filterLevelInit]
          split_ifs with h
          · change min ((2 * fltBstar) ^ 2) (fltNormSq P u (x₀ - xStar)) = _
            exact min_eq_right (by rw [hD0_sym]; linarith only [hxStar_dist, sq_nonneg fltBstar])
          · simp only [decide_eq_true_eq] at h; exact absurd hvalid h
        simp_rw [h0, integral_const, probReal_univ, one_smul, pow_zero, one_mul]
        linarith only [div_nonneg hcd_nn (mul_nonneg (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) fltOmega_pos.le) hη0.le)]
    | succ k ihk =>
        intro hk1
        have hkn : k < nj := Nat.lt_of_succ_le hk1
        have : IsProbabilityMeasure (canMeasure ((iterKernel Ks k).toBM s₀) f) := isProbabilityMeasure_canMeasure _ hf
        change ∫ τ, Dpot_cap (((iterKernel Ks k).comp Ks).output s₀ τ) ∂canMeasure (((iterKernel Ks k).comp Ks).toBM s₀) f ≤ _
        rw [HaltingKernel.integral_comp_out (iterKernel Ks k) Ks s₀ hf hDcap_meas hDcap_bd]
        have hinner : ∀ τ₁, ∫ τ₂, Dpot_cap (Ks.output ((iterKernel Ks k).output s₀ τ₁) τ₂)
              ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ τ₁)) f ≤
            α * Dpot_cap ((iterKernel Ks k).output s₀ τ₁) + c_drift := fun τ₁ => by
          have hst := iterKernel_preserves_indexed Ks (fltRunInv P inp j) hS_pres k s₀ hS0 τ₁
          set st := (iterKernel Ks k).output s₀ τ₁
          by_cases hal : st.2.2.2.2 = true
          · exact (filterLevel_1step_precision P hL14 hf hgf href hfr hu ha hP0_lt1 h0_dom hpsi0 hrb hbc hkn hst hal).1
          · have hnot : ¬(filterLevelStepSM P).active st := by unfold filterLevelStepSM; exact fun h => hal h.1
            have : IsProbabilityMeasure (canMeasure (Ks.toBM st) f) := isProbabilityMeasure_canMeasure _ hf
            have h0 : ∀ τ₂, Dpot_cap (Ks.output st τ₂) = 0 := fun τ₂ => by
              have hout := (filterLevelStepSM P).toHaltingKernel_output_inactive hnot τ₂
              change Ks.output st τ₂ = st at hout
              rw [hout]; dsimp [Dpot_cap]; simp [hal]
            have h0s : Dpot_cap st = 0 := by dsimp [Dpot_cap]; simp [hal]
            simp_rw [h0, h0s, integral_zero, mul_zero, zero_add]; exact hcd_nn
        have hL_int : Integrable (fun τ₁ => ∫ τ₂, Dpot_cap (Ks.output ((iterKernel Ks k).output s₀ τ₁) τ₂)
            ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ τ₁)) f) (canMeasure ((iterKernel Ks k).toBM s₀) f) := by
          have hm := (Ks.measurable_expected_fn hf (fun p : FltRunState d × FltRunState d => Dpot_cap p.2)
            (hDcap_meas.comp measurable_snd)).comp ((iterKernel Ks k).measurable_output_at s₀)
          refine Integrable.of_bound hm.aestronglyMeasurable ((2 * fltBstar) ^ 2) (Filter.Eventually.of_forall fun τ₁ => ?_)
          have : IsProbabilityMeasure (canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ τ₁)) f) :=
            isProbabilityMeasure_canMeasure _ hf
          rw [Real.norm_eq_abs]
          calc |∫ τ₂, Dpot_cap _ ∂_| ≤ ∫ τ₂, |Dpot_cap _| ∂_ := abs_integral_le_integral_abs
            _ ≤ ∫ _τ₂, (2 * fltBstar) ^ 2 ∂_ := integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
                  (integrable_const _) (Filter.Eventually.of_forall fun _ => hDcap_bd _)
            _ = (2 * fltBstar) ^ 2 := by simp
        have hD_k_int : Integrable (fun τ₁ => Dpot_cap ((iterKernel Ks k).output s₀ τ₁)) (canMeasure ((iterKernel Ks k).toBM s₀) f) :=
          Integrable.of_bound (hDcap_meas.comp ((iterKernel Ks k).measurable_output_at s₀)).aestronglyMeasurable
            ((2 * fltBstar) ^ 2) (Filter.Eventually.of_forall fun _ => by rw [Real.norm_eq_abs]; exact hDcap_bd _)
        have hmono := integral_mono hL_int ((hD_k_int.const_mul α).add (integrable_const c_drift)) hinner
        dsimp only [Pi.add_apply] at hmono
        rw [integral_add (hD_k_int.const_mul α) (integrable_const c_drift), integral_const_mul,
          integral_const, probReal_univ, one_smul] at hmono
        have hrec := le_trans hmono (add_le_add (mul_le_mul_of_nonneg_left (ihk hkn.le) hα_pos.le) le_rfl)
        have hident : α * (α ^ k * fltNormSq P u (x₀ - xStar) + c_drift / (2 * fltOmega * η)) + c_drift =
            α ^ (k + 1) * fltNormSq P u (x₀ - xStar) + c_drift / (2 * fltOmega * η) := by
          dsimp [α]; rw [pow_succ']; field_simp [fltOmega_pos.ne', hη0.ne']; ring
        linarith only [hrec, hident]
  have h1 := hA1_ind nj le_rfl
  have hterm1 : α ^ nj * fltNormSq P u (x₀ - xStar) ≤ ((2 : ℝ)⁻¹) ^ j / 6 := by
    have hαnj : α ^ nj ≤ Real.exp (-2 * P.L ^ 2) := by
      have hle : α ≤ Real.exp (-(2 * fltOmega * η)) := by dsimp [α]; linarith [Real.add_one_le_exp (-(2 * fltOmega * η))]
      calc α ^ nj ≤ (Real.exp (-(2 * fltOmega * η))) ^ nj := pow_le_pow_left₀ hα_pos.le hle nj
        _ = Real.exp (-(2 * (fltOmega * η * (nj : ℝ)))) := by rw [← Real.exp_nat_mul]; congr 1; ring
        _ ≤ Real.exp (-2 * P.L ^ 2) := by
            refine Real.exp_le_exp.mpr ?_
            have hge := fltSteps_mul_omega_eta_ge P j
            linarith only [hge, show (nj : ℝ) * (fltOmega * η) = fltOmega * η * (nj : ℝ) by ring]
    have hmul_le : 6 * fltBstar ^ 2 * (2 : ℝ) ^ j * Real.exp (-2 * P.L ^ 2) ≤ 1 := by
      have hB2_exp : 6 * fltBstar ^ 2 ≤ Real.exp P.L := by
        have h1 := Real.sum_le_exp_of_nonneg hL0.le 5
        simp [Finset.sum_range_succ, Nat.factorial] at h1
        have hL4 : (10 : ℝ) ^ (56 : ℕ) ≤ P.L ^ 4 := by
          have h := pow_le_pow_left₀ (by positivity) hL14 4
          rw [← pow_mul] at h; exact h
        have hc : 24 * (6 * fltBstar ^ 2) ≤ (10 : ℝ) ^ (56 : ℕ) := by unfold fltBstar; norm_num
        have hnn : 0 ≤ 1 + P.L + P.L ^ 2 / 2 + P.L ^ 3 / 6 := by positivity
        linarith only [h1, hL4, hc, hnn]
      calc _ ≤ Real.exp P.L * Real.exp (5 * P.L) * Real.exp (-2 * P.L ^ 2) :=
            mul_le_mul_of_nonneg_right (mul_le_mul hB2_exp h2j_exp (by positivity) (Real.exp_pos _).le) (Real.exp_pos _).le
        _ = Real.exp (6 * P.L - 2 * P.L ^ 2) := by rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
        _ ≤ Real.exp 0 := Real.exp_le_exp.mpr (by nlinarith only [hL500])
        _ = 1 := Real.exp_zero
    have hD0_le : fltNormSq P u (x₀ - xStar) ≤ fltBstar ^ 2 := by rw [hD0_sym]; linarith only [hxStar_dist, sq_nonneg fltBstar]
    have h2j_inv : ((2 : ℝ)⁻¹) ^ j = ((2 : ℝ) ^ j)⁻¹ := inv_pow 2 j
    rw [h2j_inv, show ((2 : ℝ) ^ j)⁻¹ / 6 = 1 / (6 * (2 : ℝ) ^ j) by ring,
      le_div_iff₀ (by positivity : (0 : ℝ) < 6 * (2 : ℝ) ^ j)]
    have hprod : α ^ nj * fltNormSq P u (x₀ - xStar) ≤ Real.exp (-2 * P.L ^ 2) * fltBstar ^ 2 :=
      mul_le_mul hαnj hD0_le (fltNormSq_nonneg _ _ _) (Real.exp_pos _).le
    have hmul2 := mul_le_mul_of_nonneg_right hprod (by positivity : (0 : ℝ) ≤ 6 * (2 : ℝ) ^ j)
    linarith only [hmul2, hmul_le, show Real.exp (-2 * P.L ^ 2) * fltBstar ^ 2 * (6 * (2 : ℝ) ^ j) =
      6 * fltBstar ^ 2 * (2 : ℝ) ^ j * Real.exp (-2 * P.L ^ 2) by ring]
  linarith only [h1, hterm1, hcd_ratio]

/-- Pure scalar drift & exit-tail arithmetic for `filterLevel_precision_bound`. -/
private lemma filterLevel_precision_arith (P : StageParams d) (hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L)
    {j : ℕ} (hj_le : j ≤ fltJ1 P) :
    let η := fltEta P j
    let c_drift : ℝ := η ^ 2 * fltVs P + 3 * fltBstar * η * Real.exp (-P.L ^ 2 / 8)
    let B_out : ℝ := fltBstar + fltMa + 4000
    c_drift / (2 * fltOmega * η) ≤ ((2 : ℝ)⁻¹) ^ j / 3 ∧
    B_out ^ 2 * Real.exp (-P.L ^ 2) ≤ ((2 : ℝ)⁻¹) ^ j / 2 := by
  intro η c_drift B_out
  have hL500 : 500000 ≤ P.L := by linarith
  have hL0 := P.L_pos
  have hη0 : 0 < η := fltEta_pos P j
  have hηVs : η * fltVs P = ((2 : ℝ)⁻¹) ^ j / P.L ^ 4 := by
    dsimp [η]; unfold fltEta; field_simp [(fltVs_pos P).ne']
  have ⟨h2j_exp, _⟩ := fltLevel_exp_bounds P hL14 hj_le
  have h2j_inv : ((2 : ℝ)⁻¹) ^ j = ((2 : ℝ) ^ j)⁻¹ := inv_pow 2 j
  refine ⟨?_, ?_⟩
  · have hsp : c_drift / (2 * fltOmega * η) = η * fltVs P / (2 * fltOmega) +
        (3 * fltBstar / (2 * fltOmega)) * Real.exp (-P.L ^ 2 / 8) := by
      dsimp [c_drift]; field_simp [fltOmega_pos.ne', hη0.ne']
    rw [hsp]
    have ht1 : η * fltVs P / (2 * fltOmega) ≤ ((2 : ℝ)⁻¹) ^ j / 6 := by
      rw [hηVs, div_div, div_le_div_iff₀ (by have := fltOmega_pos; positivity) (by norm_num)]
      have hL4 : (10 : ℝ) ^ (56 : ℕ) ≤ P.L ^ 4 := by
        have h := pow_le_pow_left₀ (by positivity) hL14 4
        rw [← pow_mul] at h; exact h
      have h6 : (6 : ℝ) ≤ P.L ^ 4 * (2 * fltOmega) := by unfold fltOmega; norm_num at *; linarith
      nlinarith [pow_pos (by norm_num : (0 : ℝ) < 2⁻¹) j]
    have ht2 : (3 * fltBstar / (2 * fltOmega)) * Real.exp (-P.L ^ 2 / 8) ≤ ((2 : ℝ)⁻¹) ^ j / 6 := by
      have hmul_le : 6 * (3 * fltBstar / (2 * fltOmega)) * (2 : ℝ) ^ j * Real.exp (-P.L ^ 2 / 8) ≤ 1 := by
        have hc_exp : 6 * (3 * fltBstar / (2 * fltOmega)) ≤ Real.exp P.L := by
          have h1 := Real.sum_le_exp_of_nonneg hL0.le 4
          simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial, Nat.cast_one,
            pow_zero, pow_one, div_one, zero_add] at h1
          have hL3 : (10 : ℝ) ^ (42 : ℕ) ≤ P.L ^ 3 := by
            have h := pow_le_pow_left₀ (by positivity) hL14 3
            rw [← pow_mul] at h; exact h
          have hnum : 6 * (3 * fltBstar / (2 * fltOmega)) ≤ (10 : ℝ) ^ (42 : ℕ) / 6 := by
            unfold fltBstar fltOmega; norm_num
          have hnn1 : 0 ≤ 1 + P.L + P.L ^ 2 / 2 := by positivity
          linarith only [h1, hL3, hnum, hnn1]
        calc _ ≤ Real.exp P.L * Real.exp (5 * P.L) * Real.exp (-P.L ^ 2 / 8) :=
              mul_le_mul_of_nonneg_right (mul_le_mul hc_exp h2j_exp (by positivity) (Real.exp_pos _).le) (Real.exp_pos _).le
          _ = Real.exp (6 * P.L - P.L ^ 2 / 8) := by rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
          _ ≤ Real.exp 0 := Real.exp_le_exp.mpr (by nlinarith only [hL500])
          _ = 1 := Real.exp_zero
      rw [h2j_inv, show ((2 : ℝ) ^ j)⁻¹ / 6 = 1 / (6 * (2 : ℝ) ^ j) by ring,
        le_div_iff₀ (by positivity : (0 : ℝ) < 6 * (2 : ℝ) ^ j)]
      linarith only [hmul_le, show (3 * fltBstar / (2 * fltOmega) * Real.exp (-P.L ^ 2 / 8)) * (6 * (2 : ℝ) ^ j) =
        6 * (3 * fltBstar / (2 * fltOmega)) * (2 : ℝ) ^ j * Real.exp (-P.L ^ 2 / 8) by ring]
    linarith
  · have hmul_le : 2 * B_out ^ 2 * (2 : ℝ) ^ j * Real.exp (-P.L ^ 2) ≤ 1 := by
      have hB2_exp : 2 * B_out ^ 2 ≤ Real.exp P.L := by
        have h1 := Real.sum_le_exp_of_nonneg hL0.le 5
        simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial, Nat.cast_one,
          pow_zero, pow_one, div_one, zero_add] at h1
        have hL4 : (10 : ℝ) ^ (56 : ℕ) ≤ P.L ^ 4 := by
          have h := pow_le_pow_left₀ (by positivity) hL14 4
          rw [← pow_mul] at h; exact h
        have hc : 24 * (2 * B_out ^ 2) ≤ (10 : ℝ) ^ (56 : ℕ) := by dsimp [B_out]; unfold fltBstar fltMa; norm_num
        have hnn : 0 ≤ 1 + P.L + P.L ^ 2 / 2 + P.L ^ 3 / 6 := by positivity
        linarith only [h1, hL4, hc, hnn]
      calc _ ≤ Real.exp P.L * Real.exp (5 * P.L) * Real.exp (-P.L ^ 2) :=
            mul_le_mul_of_nonneg_right (mul_le_mul hB2_exp h2j_exp (by positivity) (Real.exp_pos _).le) (Real.exp_pos _).le
        _ = Real.exp (6 * P.L - P.L ^ 2) := by rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
        _ ≤ Real.exp 0 := Real.exp_le_exp.mpr (by nlinarith only [hL500])
        _ = 1 := Real.exp_zero
    rw [h2j_inv, show ((2 : ℝ) ^ j)⁻¹ / 2 = 1 / (2 * (2 : ℝ) ^ j) by ring,
      le_div_iff₀ (by positivity : (0 : ℝ) < 2 * (2 : ℝ) ^ j)]
    linarith only [hmul_le, show B_out ^ 2 * Real.exp (-P.L ^ 2) * (2 * (2 : ℝ) ^ j) =
      2 * B_out ^ 2 * (2 : ℝ) ^ j * Real.exp (-P.L ^ 2) by ring]

/-- Precision bound `E[‖filterLevelOut (out_{nj}) - v‖²] ≤ 2^{-j}` via Step A1 (survival mean square)
and Step A2 (direct MGF exit probability `≤ exp(-L²)`). -/
private lemma filterLevel_precision_bound (P : StageParams d) (hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (hgf : GoodFrame P f c m A)
    {f_r : ℝ} (href : GoodRef P f m A f_r) (hfr : |f_r| ≤ 3)
    {u a : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u) (ha : ‖a‖ ≤ fltMa)
    (hP0_lt1 : scaledP P m A (1 / 2) 0 < 1) (h0_dom : (0 : EuclideanSpace ℝ (Fin d)) ∈ filterDom P m A)
    (hpsi0 : |filterPsi P f m A f_r 0| ≤ 1 / 4)
    (hrb : ∀ {x : FltState d}, x ∈ fltFeas P m A → fltNormSq P u (x - (0, fltR0 P, 0)) ≤ fltBstar ^ 2 →
      ∀ W b,
        let w := x.2.1⁻¹ • x.1
        let ψt := fltReadPsi P m A f_r u w W b
        let mt := fltReadGrad P m A u w W b
        ‖mt‖ ≤ 60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h ∧
        fltDualNormSq P u (fltStochOp P u a x ψt mt) ≤ fltVs P)
    (hbc : ∀ {x : FltState d}, x ∈ fltFeas P m A → fltNormSq P u (x - (0, fltR0 P, 0)) ≤ fltBstar ^ 2 →
      let w := x.2.1⁻¹ • x.1
      let Eψ := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * fltReadPsi P m A f_r u w W true +
        (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * fltReadPsi P m A f_r u w W false) ∂stdGauss d
      let Em := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) • fltReadGrad P m A u w W true +
        (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) • fltReadGrad P m A u w W false) ∂stdGauss d
      fltDualNormSq P u (fltStochOp P u a x Eψ Em - fltTrueOp P f m A f_r u a x) ≤ Real.exp (-P.L ^ 2 / 4))
    {j : ℕ} (hj_le : j ≤ fltJ1 P) :
    let inp : FltIn d := (m, A, f_r, u, a)
    let Ks := filterLevelStepKernel P
    let s₀ := filterLevelInit P (inp, j)
    let nj := fltSteps P j
    ∫ τ, ‖filterLevelOut ((iterKernel Ks nj).output s₀ τ) - fltExactV P f m A f_r u a‖ ^ 2
      ∂canMeasure ((iterKernel Ks nj).toBM s₀) f ≤ ((2 : ℝ)⁻¹) ^ j := by
  intro inp Ks s₀ nj
  have hL500 : 500000 ≤ P.L := by linarith
  have hB0 : 0 < fltBstar := by unfold fltBstar; positivity
  have hvalid : FltInValid P inp := ⟨hP0_lt1, hu, ha, hfr⟩
  set xStar := fltExactStar P f m A f_r u a
  set v := fltExactV P f m A f_r u a
  have ⟨_, _, hv_lt4000, hxStar_dist, _, _, _⟩ := fltExact_properties P hf m A f_r hu ha h0_dom hpsi0
  have ⟨_, hnj_exp⟩ := fltLevel_exp_bounds P hL14 hj_le
  have ⟨hS0, hS_pres, _, hout_inv, _⟩ :=
    filterLevel_inv_and_prefix P hL14 hf hgf hfr hu ha hP0_lt1
      (fun hx hxb W b => (hrb hx hxb W b).2) hj_le
  have ⟨hcd_ratio, hBout_exp⟩ := filterLevel_precision_arith P hL14 hj_le
  -- Step A1: Survival mean square `E[Dpot_cap (out_{nj})] ≤ 2^{-j} / 2`!
  let Dpot_cap : FltRunState d → ℝ := fun st =>
    if st.2.2.2.2 = true then min ((2 * fltBstar) ^ 2) (fltNormSq P u (st.2.2.2.1 - xStar)) else 0
  have hDcap_meas : Measurable Dpot_cap := by
    have hal : Measurable (fun st : FltRunState d => st.2.2.2.2) :=
      measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))
    have hx : Measurable (fun st : FltRunState d => st.2.2.2.1) :=
      measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))
    have hd' := hx.sub (measurable_const (a := xStar))
    have hpp := measurable_projPerp_joint.comp ((measurable_const (a := u)).prodMk (measurable_fst.comp hd'))
    have hpu := measurable_projU_joint.comp ((measurable_const (a := u)).prodMk (measurable_fst.comp hd'))
    have hr' := measurable_fst.comp (measurable_snd.comp hd')
    have hq' := measurable_snd.comp (measurable_snd.comp hd')
    exact Measurable.ite (hal (measurableSet_singleton true))
      ((measurable_const (a := (2 * fltBstar) ^ 2)).min ((((hpp.norm.pow_const 2).add ((hpu.norm.pow_const 2).const_mul (fltRhoU P))).add
        (hr'.pow_const 2)).add ((hq'.pow_const 2).const_mul (fltSigmaQ P))))
      measurable_const
  have hDcap_bd : ∀ st, |Dpot_cap st| ≤ (2 * fltBstar) ^ 2 := fun st => by
    dsimp [Dpot_cap]; split_ifs
    · rw [abs_of_nonneg (le_min (sq_nonneg _) (fltNormSq_nonneg _ _ _))]; exact min_le_left _ _
    · simp; positivity
  have hA1 : ∫ τ, Dpot_cap ((iterKernel Ks nj).output s₀ τ) ∂canMeasure ((iterKernel Ks nj).toBM s₀) f ≤
      ((2 : ℝ)⁻¹) ^ j / 2 :=
    filterLevel_precision_A1 P hL14 hf hgf href hfr hu ha hP0_lt1 h0_dom hpsi0 hrb hbc hj_le hcd_ratio
  -- Step A2: Exit probability `P(alive_{nj} = false) ≤ nj * exp(-100 L²) ≤ exp(-L²)` via `filterLevel_exit_step_le`!
  let pAlive : ℕ → ℝ := fun k =>
    ∫ τ, (if ((iterKernel Ks k).output s₀ τ).2.2.2.2 = true then (1 : ℝ) else 0) ∂canMeasure ((iterKernel Ks k).toBM s₀) f
  have hstep_exit : ∀ m_idx < nj, pAlive m_idx - pAlive (m_idx + 1) ≤ Real.exp (-100 * P.L ^ 2) := fun m_idx hm_lt =>
    filterLevel_exit_step_le P hL14 hf hgf href hfr hu ha hP0_lt1 h0_dom hpsi0 hrb hbc hj_le hcd_ratio hm_lt
  have hp0 : pAlive 0 = 1 := by
    dsimp [pAlive]
    have : IsProbabilityMeasure (canMeasure ((iterKernel Ks 0).toBM s₀) f) := isProbabilityMeasure_canMeasure _ hf
    have h0 : ∀ τ : Transcript d (1 * 0), (if ((iterKernel Ks 0).output s₀ τ).2.2.2.2 = true then (1 : ℝ) else 0) = 1 := fun τ => by
      have h0_out : (iterKernel Ks 0).output s₀ τ = s₀ := rfl
      rw [h0_out]; dsimp [s₀, filterLevelInit]
      simp only [decide_eq_true_eq, hvalid, ↓reduceIte]
    simp_rw [h0, integral_const, probReal_univ, one_smul]
  have htele : 1 - pAlive nj ≤ (nj : ℝ) * Real.exp (-100 * P.L ^ 2) := by
    have hsum_t : ∀ k ≤ nj, pAlive 0 - pAlive k ≤ (k : ℝ) * Real.exp (-100 * P.L ^ 2) := by
      intro k; induction k with
      | zero => intro _; simp
      | succ k ihk =>
          intro hk1
          have h1 := ihk (Nat.le_of_succ_le hk1)
          have h2 := hstep_exit k (Nat.lt_of_succ_le hk1)
          push_cast; linarith
    rw [← hp0]; exact hsum_t nj le_rfl
  have hA2 : 1 - pAlive nj ≤ Real.exp (-P.L ^ 2) := by
    calc 1 - pAlive nj ≤ (nj : ℝ) * Real.exp (-100 * P.L ^ 2) := htele
      _ ≤ Real.exp (20 * P.L) * Real.exp (-100 * P.L ^ 2) := mul_le_mul_of_nonneg_right hnj_exp (Real.exp_pos _).le
      _ = Real.exp (20 * P.L - 100 * P.L ^ 2) := by rw [← Real.exp_add]; ring_nf
      _ ≤ Real.exp (-P.L ^ 2) := Real.exp_le_exp.mpr (by nlinarith only [hL500])
  -- Combine Step A1 + Step A2 to conclude `E[‖filterLevelOut (out_{nj}) - v‖²] ≤ 2^{-j}`!
  let μnj := canMeasure ((iterKernel Ks nj).toBM s₀) f
  have : IsProbabilityMeasure μnj := isProbabilityMeasure_canMeasure _ hf
  let B_out : ℝ := fltBstar + fltMa + 4000
  have hpt_fin : ∀ τ, ‖filterLevelOut ((iterKernel Ks nj).output s₀ τ) - v‖ ^ 2 ≤
      Dpot_cap ((iterKernel Ks nj).output s₀ τ) +
        B_out ^ 2 * (1 - if ((iterKernel Ks nj).output s₀ τ).2.2.2.2 = true then (1 : ℝ) else 0) := fun τ => by
    have hst := iterKernel_preserves_indexed Ks (fltRunInv P inp j) hS_pres nj s₀ hS0 τ
    set st := (iterKernel Ks nj).output s₀ τ
    cases hst_b : st.2.2.2.2
    · simp only [Bool.false_eq_true, ↓reduceIte, sub_zero, mul_one]
      have hD0 : Dpot_cap st = 0 := by dsimp [Dpot_cap]; simp [hst_b]
      rw [hD0, zero_add]
      have hn : ‖filterLevelOut st - v‖ ≤ B_out :=
        le_trans (norm_sub_le _ _) (by linarith [hout_inv st hst, hv_lt4000])
      exact pow_le_pow_left₀ (norm_nonneg _) hn 2
    · simp only [↓reduceIte, sub_self, mul_zero, add_zero]
      have hdiff : filterLevelOut st - v = projPerp u (st.2.2.2.1.1 - xStar.1) := by
        dsimp only [filterLevelOut, v, fltExactV, xStar]
        rw [hst.1]; simp only [hst_b, ↓reduceIte]; rw [projPerp_sub]; abel
      rw [hdiff]
      have hpp_le : ‖projPerp u (st.2.2.2.1.1 - xStar.1)‖ ^ 2 ≤ fltNormSq P u (st.2.2.2.1 - xStar) := by
        unfold fltNormSq
        change _ ≤ ‖projPerp u (st.2.2.2.1.1 - xStar.1)‖ ^ 2 + fltRhoU P * ‖projU u (st.2.2.2.1.1 - xStar.1)‖ ^ 2 +
          (st.2.2.2.1.2.1 - xStar.2.1) ^ 2 + fltSigmaQ P * (st.2.2.2.1.2.2 - xStar.2.2) ^ 2
        linarith [mul_nonneg (fltRhoU_pos P).le (sq_nonneg ‖projU u (st.2.2.2.1.1 - xStar.1)‖),
          sq_nonneg (st.2.2.2.1.2.1 - xStar.2.1), mul_nonneg (fltSigmaQ_pos P).le (sq_nonneg (st.2.2.2.1.2.2 - xStar.2.2))]
      dsimp [Dpot_cap]; simp only [hst_b, ↓reduceIte]
      have hle_cap : fltNormSq P u (st.2.2.2.1 - xStar) ≤ (2 * fltBstar) ^ 2 :=
        le_trans ((fltNormSq_tri_bounds P hxStar_dist).1 (hst.2.2.2.2.1 hst_b)) (by nlinarith only [hB0])
      rw [min_eq_right hle_cap]; exact hpp_le
  have hL_int : Integrable (fun τ => ‖filterLevelOut ((iterKernel Ks nj).output s₀ τ) - v‖ ^ 2) μnj :=
    Integrable.of_bound (((measurable_filterLevelOut.comp ((iterKernel Ks nj).measurable_output_at s₀)).sub
      measurable_const).norm.pow_const 2).aestronglyMeasurable (B_out ^ 2) (Filter.Eventually.of_forall fun τ => by
        have hst := iterKernel_preserves_indexed Ks (fltRunInv P inp j) hS_pres nj s₀ hS0 τ
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        exact pow_le_pow_left₀ (norm_nonneg _) (le_trans (norm_sub_le _ _) (by linarith [hout_inv _ hst, hv_lt4000])) 2)
  have hD_int : Integrable (fun τ => Dpot_cap ((iterKernel Ks nj).output s₀ τ)) μnj :=
    Integrable.of_bound (hDcap_meas.comp ((iterKernel Ks nj).measurable_output_at s₀)).aestronglyMeasurable
      ((2 * fltBstar) ^ 2) (Filter.Eventually.of_forall fun _ => by rw [Real.norm_eq_abs]; exact hDcap_bd _)
  have hal_int : Integrable (fun τ => if ((iterKernel Ks nj).output s₀ τ).2.2.2.2 = true then (1 : ℝ) else 0) μnj :=
    Integrable.of_bound ((Measurable.ite ((measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd)))
      (measurableSet_singleton true)) measurable_const measurable_const).comp ((iterKernel Ks nj).measurable_output_at s₀)).aestronglyMeasurable
      1 (Filter.Eventually.of_forall fun _ => by split_ifs <;> norm_num)
  have h1m_int : Integrable (fun τ => 1 - if ((iterKernel Ks nj).output s₀ τ).2.2.2.2 = true then (1 : ℝ) else 0) μnj :=
    (integrable_const (1 : ℝ)).sub hal_int
  have hmono := integral_mono hL_int (hD_int.add (h1m_int.const_mul (B_out ^ 2))) hpt_fin
  dsimp only [Pi.add_apply] at hmono
  rw [integral_add hD_int (h1m_int.const_mul (B_out ^ 2)), integral_const_mul,
    integral_sub (integrable_const (1 : ℝ)) hal_int, integral_const, probReal_univ, one_smul] at hmono
  have hA2_tail : B_out ^ 2 * (1 - pAlive nj) ≤ ((2 : ℝ)⁻¹) ^ j / 2 :=
    le_trans (mul_le_mul_of_nonneg_left hA2 (sq_nonneg B_out)) hBout_exp
  change ∫ τ, ‖filterLevelOut ((iterKernel Ks nj).output s₀ τ) - v‖ ^ 2 ∂μnj ≤ _
  linarith [hmono, hA1, hA2_tail]

/-- Pointwise 1-step Lyapunov drift helper for `filterLevel_1step_cost`. -/
private lemma filterLevel_1step_cost_pt {d : ℕ} (P : StageParams d) (hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L)
    {m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    {u a : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u)
    (hP0_lt1 : scaledP P m A (1 / 2) 0 < 1)
    {j : ℕ}
    (hsub2_bd : fltEta P j * (P.K : ℝ) ^ 2 * (10 * (fltBstar + 1) * P.L ^ 5 / P.h) *
      (100 * P.L ^ 4 * (1 + (P.K : ℝ) * P.R) / P.h) ≤ 1)
    {x : FltState d} (hfeas : x ∈ fltFeas P m A) (hr_hi : x.2.1 ≤ fltBstar + 1)
    (ψt : ℝ) (mt : EuclideanSpace ℝ (Fin d))
    (hψ_bd : |ψt - 2| ≤ fltHc P)
    (hdual_le : fltDualNormSq P u (fltStochOp P u a x ψt mt) ≤ fltVs P)
    (hFq_bd : |(fltStochOp P u a x ψt mt).2.2| ≤ 10 * (fltBstar + 1) * P.L ^ 5 / P.h)
    (hFr_bd : |(fltStochOp P u a x ψt mt).2.1| ≤ 100 * P.L ^ 4 * (1 + (P.K : ℝ) * P.R) / P.h) :
    let η := fltEta P j
    let Fhat := fltStochOp P u a x ψt mt
    let x' := fltFeasProj P m A u (x - η • fltInvScale P u Fhat)
    let r := x.2.1; let q := x.2.2; let r' := x'.2.1; let q' := x'.2.2
    P.h * ((fltSigmaQ P / η) * ((2 - q') / r') + ((fltMp P : ℝ) / η) * (fltBstar + 2 - r')) -
      P.h * ((fltSigmaQ P / η) * ((2 - q) / r) + ((fltMp P : ℝ) / η) * (fltBstar + 2 - r)) ≤
    P.h * ((2 - ψt + fltPen' (fltMp P) q) + (fltSigmaQ P * (2 - q) / r ^ 2 + (fltMp P : ℝ)) * Fhat.2.1 + 3) := by
  intro η Fhat x' r q r' q'
  have hL1 := P.L_ge_one; have hh0 := P.h_pos
  have hr0_pos := fltR0_pos P; have hσ_pos := fltSigmaQ_pos P; have hη0 : 0 < η := fltEta_pos P j
  have hr_lo : fltR0 P ≤ r := hfeas.1.1
  have hr_pos : 0 < r := lt_of_lt_of_le hr0_pos hr_lo
  have hq0 : 0 ≤ q := hfeas.2.1; have hq2 : q ≤ 2 := hfeas.2.2
  have ⟨hx'_feas, _, hr'_ge, hq'_eq⟩ := fltFeasProj_spec P hP0_lt1 hu (x - η • fltInvScale P u Fhat)
  have hr'_ge' : max (fltR0 P) (r - η * Fhat.2.1) ≤ r' := hr'_ge
  have hq'_eq' : q' = max 0 (min 2 (q - η * (fltSigmaQ P)⁻¹ * Fhat.2.2)) := by
    simpa [q', x', fltInvScale, mul_assoc] using hq'_eq
  have hq'0 : 0 ≤ q' := hx'_feas.2.1; have hq'2 : q' ≤ 2 := hx'_feas.2.2
  have hqpre_eq : q - η * (fltSigmaQ P)⁻¹ * Fhat.2.2 = q + (η * r / fltSigmaQ P) * (ψt - 2 - fltPen' (fltMp P) q) := by
    dsimp [Fhat, fltStochOp, r, q]; field_simp [hσ_pos.ne']; ring
  have hqpre_le2 : q - η * (fltSigmaQ P)⁻¹ * Fhat.2.2 ≤ 2 := by
    rw [hqpre_eq]; exact flt_dual_pre_le_two P hL14 hq0 hq2 hr_pos hr_hi hψ_bd
  have hq'_ge_pre : q - η * (fltSigmaQ P)⁻¹ * Fhat.2.2 ≤ q' := by
    rw [hq'_eq', min_eq_right hqpre_le2]; exact le_max_right _ _
  have hqq'_abs : |q - q'| ≤ (η / fltSigmaQ P) * |Fhat.2.2| := by
    have hησ_nn : 0 ≤ η * (fltSigmaQ P)⁻¹ := mul_nonneg hη0.le (inv_pos.mpr hσ_pos).le
    have h1 : q - q' ≤ (η / fltSigmaQ P) * |Fhat.2.2| := by
      have h1_q : q - q' ≤ η * (fltSigmaQ P)⁻¹ * Fhat.2.2 := by linarith only [hq'_ge_pre]
      have hmul := mul_le_mul_of_nonneg_left (le_abs_self Fhat.2.2) hησ_nn
      rw [div_eq_mul_inv]; linarith only [h1_q, hmul]
    have h2 : q' - q ≤ (η / fltSigmaQ P) * |Fhat.2.2| := by
      rw [hq'_eq', min_eq_right hqpre_le2]
      have hle : max 0 (q - η * (fltSigmaQ P)⁻¹ * Fhat.2.2) - q ≤ η * (fltSigmaQ P)⁻¹ * |Fhat.2.2| := by
        rw [sub_le_iff_le_add]; refine max_le (by positivity) ?_
        have hmul := mul_le_mul_of_nonneg_left (neg_abs_le Fhat.2.2) hησ_nn
        linarith only [hmul]
      rwa [div_eq_mul_inv]
    rw [abs_le]; constructor <;> linarith only [h1, h2]
  have hrec_diff : (2 - q') / r' - (2 - q) / r = (q - q') / r + (2 - q') * (1 / r' - 1 / r) := by
    have hr'0 : 0 < r' := lt_of_lt_of_le hr0_pos (le_trans (le_max_left _ _) hr'_ge')
    field_simp [hr_pos.ne', hr'0.ne']; ring
  have hinv_r := inv_r_step_le hr0_pos hr_lo hr'_ge'
  have hp1a : (fltSigmaQ P / η) * ((q - q') / r) ≤ 2 - ψt + fltPen' (fltMp P) q := by
    have h1 : q - q' ≤ -(η * r / fltSigmaQ P) * (ψt - 2 - fltPen' (fltMp P) q) := by linarith only [hqpre_eq, hq'_ge_pre]
    have h2 := mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right h1 hr_pos.le) (div_nonneg hσ_pos.le hη0.le)
    have hrew : (fltSigmaQ P / η) * (-(η * r / fltSigmaQ P) * (ψt - 2 - fltPen' (fltMp P) q) / r) =
        2 - ψt + fltPen' (fltMp P) q := by field_simp [hσ_pos.ne', hη0.ne', hr_pos.ne']; ring
    linarith only [h2, hrew]
  have hp1b : (fltSigmaQ P / η) * ((2 - q') * (1 / r' - 1 / r)) ≤
      (fltSigmaQ P * (2 - q) / r ^ 2) * Fhat.2.1 + 3 := by
    have h1 := mul_le_mul_of_nonneg_left hinv_r (mul_nonneg (div_nonneg hσ_pos.le hη0.le) (by linarith only [hq'2] : 0 ≤ 2 - q'))
    have hexp : (fltSigmaQ P / η) * (2 - q') * (η * Fhat.2.1 / r ^ 2 + (η * Fhat.2.1) ^ 2 / (fltR0 P) ^ 3) =
        (fltSigmaQ P * (2 - q) / r ^ 2) * Fhat.2.1 +
        (fltSigmaQ P * (q - q') / r ^ 2) * Fhat.2.1 +
        (2 - q') * ((fltSigmaQ P / (fltR0 P) ^ 3) * (η * Fhat.2.1 ^ 2)) := by
      field_simp [hη0.ne', hr_pos.ne', hr0_pos.ne']; ring
    have ht_ii : (fltSigmaQ P * (q - q') / r ^ 2) * Fhat.2.1 ≤ 1 := by
      have habs : |(fltSigmaQ P * (q - q') / r ^ 2) * Fhat.2.1| ≤
          η * (P.K : ℝ) ^ 2 * |Fhat.2.2| * |Fhat.2.1| := by
        rw [abs_mul, abs_div, abs_mul, abs_of_pos hσ_pos, abs_of_pos (sq_pos_of_pos hr_pos)]
        have hr2_ge : (fltR0 P) ^ 2 ≤ r ^ 2 := pow_le_pow_left₀ hr0_pos.le hr_lo 2
        have hdiv_r : fltSigmaQ P * |q - q'| / r ^ 2 ≤ fltSigmaQ P * ((η / fltSigmaQ P) * |Fhat.2.2|) / (fltR0 P) ^ 2 :=
          div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_left hqq'_abs hσ_pos.le) (sq_pos_of_pos hr0_pos) hr2_ge
        have hrew2 : fltSigmaQ P * ((η / fltSigmaQ P) * |Fhat.2.2|) / (fltR0 P) ^ 2 = η * (P.K : ℝ) ^ 2 * |Fhat.2.2| := by
          have hc1 : fltSigmaQ P * (η / fltSigmaQ P) = η := mul_div_cancel₀ η hσ_pos.ne'
          unfold fltR0; rw [← mul_assoc, hc1, one_div, inv_pow, div_inv_eq_mul]; ring
        rw [hrew2] at hdiv_r
        exact mul_le_mul_of_nonneg_right hdiv_r (abs_nonneg _)
      have hmul_b : η * (P.K : ℝ) ^ 2 * |Fhat.2.2| * |Fhat.2.1| ≤ 1 := by
        have hB0 : 0 < fltBstar := by unfold fltBstar; positivity
        exact le_trans (mul_le_mul (mul_le_mul_of_nonneg_left hFq_bd (by positivity)) hFr_bd (abs_nonneg _) (by positivity)) hsub2_bd
      exact le_trans (le_abs_self _) (le_trans habs hmul_b)
    have ht_iii : (2 - q') * ((fltSigmaQ P / (fltR0 P) ^ 3) * (η * Fhat.2.1 ^ 2)) ≤ 2 := by
      have hcancel : fltSigmaQ P / (fltR0 P) ^ 3 = 1 := by
        unfold fltSigmaQ fltR0; rw [one_div, one_div, inv_pow, div_inv_eq_mul, inv_mul_cancel₀ (pow_pos (stageK_pos P) 3).ne']
      have hFr2 : Fhat.2.1 ^ 2 ≤ fltVs P := by
        unfold fltDualNormSq at hdual_le
        linarith only [hdual_le, sq_nonneg ‖projPerp u Fhat.1‖,
          mul_nonneg (inv_pos.mpr (fltRhoU_pos P)).le (sq_nonneg ‖projU u Fhat.1‖),
          mul_nonneg (inv_pos.mpr hσ_pos).le (sq_nonneg Fhat.2.2)]
      have hηVs1 : η * fltVs P ≤ 1 := by
        dsimp [η]; unfold fltEta
        have h2j : ((2 : ℝ)⁻¹) ^ j ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
        have hL4 : 1 ≤ P.L ^ 4 := one_le_pow₀ hL1
        have h1' : ((2 : ℝ)⁻¹) ^ j / (P.L ^ 4 * fltVs P) * fltVs P = ((2 : ℝ)⁻¹) ^ j / P.L ^ 4 := by
          field_simp [(fltVs_pos P).ne']
        rw [h1', div_le_one (by positivity)]; linarith only [h2j, hL4]
      rw [hcancel, one_mul]
      have h2' : η * Fhat.2.1 ^ 2 ≤ 1 := le_trans (mul_le_mul_of_nonneg_left hFr2 hη0.le) hηVs1
      nlinarith only [hq'0, hq'2, h2', mul_nonneg hη0.le (sq_nonneg Fhat.2.1)]
    rw [hexp] at h1
    linarith only [h1, ht_ii, ht_iii, mul_assoc (fltSigmaQ P / η) (2 - q') (1 / r' - 1 / r)]
  have hp2 : ((fltMp P : ℝ) / η) * ((fltBstar + 2 - r') - (fltBstar + 2 - r)) ≤ (fltMp P : ℝ) * Fhat.2.1 := by
    have hr_diff : r - r' ≤ η * Fhat.2.1 := by linarith only [le_trans (le_max_right _ _) hr'_ge']
    have h1 := mul_le_mul_of_nonneg_left hr_diff (div_nonneg (Nat.cast_nonneg (fltMp P)) hη0.le)
    have hrew : ((fltMp P : ℝ) / η) * (η * Fhat.2.1) = (fltMp P : ℝ) * Fhat.2.1 := by
      rw [← mul_assoc, div_mul_cancel₀ _ hη0.ne']
    linarith only [h1, hrew]
  have hsp : P.h * ((fltSigmaQ P / η) * ((2 - q') / r') + ((fltMp P : ℝ) / η) * (fltBstar + 2 - r')) -
      P.h * ((fltSigmaQ P / η) * ((2 - q) / r) + ((fltMp P : ℝ) / η) * (fltBstar + 2 - r)) =
      P.h * ((fltSigmaQ P / η) * ((2 - q') / r' - (2 - q) / r) +
        ((fltMp P : ℝ) / η) * ((fltBstar + 2 - r') - (fltBstar + 2 - r))) := by ring
  rw [hsp, hrec_diff]
  refine mul_le_mul_of_nonneg_left ?_ hh0.le
  rw [mul_add]; linarith only [hp1a, hp1b, hp2]

/-- One-step Lyapunov cost drift `E[activeCost + Ψ_cost (out) | st] ≤ Ψ_cost st + 15 * h * L`. -/
private lemma filterLevel_1step_cost {d : ℕ} (P : StageParams d) (hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (hgf : GoodFrame P f c m A)
    {f_r : ℝ} (hfr : |f_r| ≤ 3)
    {u a : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u) (ha : ‖a‖ ≤ fltMa)
    (hP0_lt1 : scaledP P m A (1 / 2) 0 < 1) (hpsi0 : |filterPsi P f m A f_r 0| ≤ 1 / 4)
    (hrb : ∀ {x : FltState d}, x ∈ fltFeas P m A → fltNormSq P u (x - (0, fltR0 P, 0)) ≤ fltBstar ^ 2 →
      ∀ W b,
        let w := x.2.1⁻¹ • x.1
        let ψt := fltReadPsi P m A f_r u w W b
        let mt := fltReadGrad P m A u w W b
        let Fhat := fltStochOp P u a x ψt mt
        |ψt - 2| ≤ fltHc P ∧
        ‖mt‖ ≤ 60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h ∧
        fltDualNormSq P u Fhat ≤ fltVs P ∧
        |Fhat.2.2| ≤ 10 * (fltBstar + 1) * P.L ^ 5 / P.h ∧
        |Fhat.2.1| ≤ 100 * P.L ^ 4 * (1 + (P.K : ℝ) * P.R) / P.h)
    (hbc : ∀ {x : FltState d}, x ∈ fltFeas P m A → fltNormSq P u (x - (0, fltR0 P, 0)) ≤ fltBstar ^ 2 →
      let w := x.2.1⁻¹ • x.1
      let Eψ := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * fltReadPsi P m A f_r u w W true +
        (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * fltReadPsi P m A f_r u w W false) ∂stdGauss d
      let Em := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) • fltReadGrad P m A u w W true +
        (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) • fltReadGrad P m A u w W false) ∂stdGauss d
      |Eψ - filterPsi P f m A f_r w| ≤ 500 * Real.exp (-P.L ^ 2 / 4) / P.h ∧
      ‖Em - filterPsiGrad P f m A w‖ ≤ 500 * P.R * Real.sqrt (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h ∧
      ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) - ⨅ z : UnitBall d, f z.1) ∂stdGauss d ≤
        P.h * filterPsi P f m A f_r w + 2 * P.h)
    {j k : ℕ} (hj_le : j ≤ fltJ1 P) (hkn : k < fltSteps P j)
    (hPen'_le : ∀ q, 0 ≤ q → q ≤ 2 → fltPen' (fltMp P) q ≤ 2 + (fltMp P : ℝ) + (fltMp P : ℝ) * fltPen (fltMp P) q)
    (htiny_bias : 500 * Real.exp (-P.L ^ 2 / 4) / P.h ≤ 1 / 4 ∧
      (P.K : ℝ) * (500 * P.R * Real.sqrt (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h) ≤ 1 / 4)
    (hsub2_bd : fltEta P j * (P.K : ℝ) ^ 2 * (10 * (fltBstar + 1) * P.L ^ 5 / P.h) *
      (100 * P.L ^ 4 * (1 + (P.K : ℝ) * P.R) / P.h) ≤ 1)
    {st : FltRunState d} (hst : st ∈ fltRunInv P (m, A, f_r, u, a) j k) :
    let Ks := filterLevelStepKernel P
    let η := fltEta P j
    let rClamp : FltRunState d → ℝ := fun s => max (fltR0 P) (min (fltBstar + 2) s.2.2.2.1.2.1)
    let qClamp : FltRunState d → ℝ := fun s => max 0 (min 2 s.2.2.2.1.2.2)
    let Ψ_cost : FltRunState d → ℝ := fun s =>
      P.h * ((fltSigmaQ P / η) * ((2 - qClamp s) / rClamp s) + ((fltMp P : ℝ) / η) * (fltBstar + 2 - rClamp s))
    (∫ τ, Ks.activeCost st f τ ∂canMeasure (Ks.toBM st) f) +
      (∫ τ, Ψ_cost (Ks.output st τ) ∂canMeasure (Ks.toBM st) f) ≤ Ψ_cost st + 15 * P.h * P.L := by
  intro Ks η rClamp qClamp Ψ_cost
  let inp : FltIn d := (m, A, f_r, u, a)
  have hL500 : 500000 ≤ P.L := by linarith
  have hL0 := P.L_pos; have hL1 := P.L_ge_one; have hh0 := P.h_pos; have hG0 := P.hG0; have hG1 := P.hG1
  have hK1 := stageK_ge_one P; have hr0_pos := fltR0_pos P; have hσ_pos := fltSigmaQ_pos P
  have ⟨_, _, hmp_le⟩ := fltMp_bounds P hL500
  have hB0 : 0 < fltBstar := by unfold fltBstar; positivity
  have hη0 : 0 < η := fltEta_pos P j
  have ⟨_, hS_pres, _, _, _⟩ :=
    filterLevel_inv_and_prefix P hL14 hf hgf hfr hu ha hP0_lt1
      (fun hx hxb W b => (hrb hx hxb W b).2.2.1) hj_le
  let M_Ψ : ℝ := P.h * ((fltSigmaQ P / η) * (2 / fltR0 P) + ((fltMp P : ℝ) / η) * (fltBstar + 2))
  have hΨ_meas : Measurable Ψ_cost := by
    have hr : Measurable (fun s : FltRunState d => s.2.2.2.1.2.1) :=
      measurable_fst.comp (measurable_snd.comp (measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))))
    have hq : Measurable (fun s : FltRunState d => s.2.2.2.1.2.2) :=
      measurable_snd.comp (measurable_snd.comp (measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))))
    exact measurable_const.mul ((measurable_const.mul ((measurable_const.sub (measurable_const.max (measurable_const.min hq))).div
      (measurable_const.max (measurable_const.min hr)))).add
      (measurable_const.mul (measurable_const.sub (measurable_const.max (measurable_const.min hr)))))
  have hΨ_nn : ∀ s, 0 ≤ Ψ_cost s := fun s => by
    have hrc1 : fltR0 P ≤ rClamp s := le_max_left _ _
    have hrc2 : rClamp s ≤ fltBstar + 2 := max_le (by unfold fltBstar; linarith [fltR0_le_one P]) (min_le_left _ _)
    have hqc2 : qClamp s ≤ 2 := max_le (by norm_num) (min_le_left _ _)
    dsimp [Ψ_cost]
    exact mul_nonneg hh0.le (add_nonneg (mul_nonneg (div_nonneg hσ_pos.le hη0.le)
      (div_nonneg (by linarith) (lt_of_lt_of_le hr0_pos hrc1).le))
      (mul_nonneg (div_nonneg (Nat.cast_nonneg _) hη0.le) (by linarith)))
  have hΨ_bd : ∀ s, |Ψ_cost s| ≤ M_Ψ := fun s => by
    rw [abs_of_nonneg (hΨ_nn s)]
    have hrc1 : fltR0 P ≤ rClamp s := le_max_left _ _
    have hqc0 : 0 ≤ qClamp s := le_max_left _ _
    dsimp [Ψ_cost, M_Ψ]
    refine mul_le_mul_of_nonneg_left (add_le_add ?_ ?_) hh0.le
    · exact mul_le_mul_of_nonneg_left (div_le_div₀ (by norm_num) (by linarith) hr0_pos hrc1) (div_nonneg hσ_pos.le hη0.le)
    · exact mul_le_mul_of_nonneg_left (by linarith) (div_nonneg (Nat.cast_nonneg _) hη0.le)
  have hclamp_inv : ∀ k', ∀ s ∈ fltRunInv P inp j k', rClamp s = s.2.2.2.1.2.1 ∧ qClamp s = s.2.2.2.1.2.2 := fun k' s hs =>
    ⟨by dsimp [rClamp]; rw [min_eq_right hs.2.2.2.2.2, max_eq_right hs.2.2.2.1.1.1],
     by dsimp [qClamp]; rw [min_eq_right hs.2.2.2.1.2.2, max_eq_right hs.2.2.2.1.2.1]⟩
  have : IsProbabilityMeasure (canMeasure (Ks.toBM st) f) := isProbabilityMeasure_canMeasure _ hf
  by_cases hal : st.2.2.2.2 = true
  · have hact : (filterLevelStepSM P).active st := by
      unfold filterLevelStepSM
      exact ⟨hal, by rw [hst.2.2.1 hal, hst.2.1]; exact lt_of_le_of_lt (min_le_left _ _) hkn⟩
    have hfeas := hst.2.2.2.1
    have hx_ball := hst.2.2.2.2.1 hal
    have ⟨hrc_st, hqc_st⟩ := hclamp_inv k st hst
    set x := st.2.2.2.1; set r := x.2.1; set q := x.2.2; set w := r⁻¹ • x.1
    have hr_lo : fltR0 P ≤ r := hfeas.1.1
    have hr_pos : 0 < r := lt_of_lt_of_le hr0_pos hr_lo
    have hr_hi : r ≤ fltBstar + 1 := by
      unfold fltNormSq at hx_ball
      change ‖projPerp u (x.1 - 0)‖ ^ 2 + fltRhoU P * ‖projU u (x.1 - 0)‖ ^ 2 +
        (r - fltR0 P) ^ 2 + fltSigmaQ P * (q - 0) ^ 2 ≤ fltBstar ^ 2 at hx_ball
      simp only [sub_zero] at hx_ball
      have hsq : (r - fltR0 P) ^ 2 ≤ fltBstar ^ 2 := by
        linarith only [hx_ball, sq_nonneg ‖projPerp u x.1‖, mul_nonneg (fltRhoU_pos P).le (sq_nonneg ‖projU u x.1‖),
          mul_nonneg (fltSigmaQ_pos P).le (sq_nonneg q)]
      have h1 := Real.sqrt_le_sqrt hsq
      rw [Real.sqrt_sq_eq_abs, Real.sqrt_sq hB0.le] at h1
      linarith only [(abs_le.mp h1).2, fltR0_le_one P]
    have hq0 : 0 ≤ q := hfeas.2.1; have hq2 : q ≤ 2 := hfeas.2.2
    have hcost_act : ∫ τ, Ks.activeCost st f τ ∂canMeasure (Ks.toBM st) f ≤ P.h * filterPsi P f m A f_r w + 2 * P.h := by
      let gC : EuclideanSpace ℝ (Fin d) → Bool → ℝ := fun W _ =>
        f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) - ⨅ z : UnitBall d, f z.1
      have hgC_m : Measurable (Function.uncurry gC) :=
        ((hf.1.comp (continuous_radProj.measurable.comp (measurable_const.add ((matCLM A).continuous.measurable.comp
          (measurable_const.add (continuous_const_smul (1 / 2 : ℝ)).measurable))))).sub measurable_const).comp measurable_fst
      have hgC_bd : ∀ W b, |gC W b| ≤ 2 := fun W _ => by
        have hfb := hf.2.2 (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))
          (radProj_mem_unitBall hG0 hG1 (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))
        have hbdd : BddBelow (Set.range fun z : UnitBall d => f z.1) := ⟨0, by rintro _ ⟨z, rfl⟩; exact (hf.2.2 z.1 z.2).1⟩
        have hinf0 : 0 ≤ ⨅ z : UnitBall d, f z.1 := Real.iInf_nonneg fun z => (hf.2.2 z.1 z.2).1
        have hinf1 : ⨅ z : UnitBall d, f z.1 ≤ 1 := le_trans (ciInf_le hbdd ⟨0, zero_mem_unitBall⟩) (hf.2.2 0 zero_mem_unitBall).2
        dsimp [gC]; rw [abs_le]; constructor <;> linarith
      have hpt_c : ∀ τ : Transcript d 1, Ks.activeCost st f τ = gC ((τ 0).1.1 0) (τ 0).2 := fun τ => by
        have hac := (filterLevelStepSM P).toHaltingKernel_activeCost_active hact f τ
        change Ks.activeCost st f τ = _ at hac
        rw [hac]; dsimp only [filterLevelStepSM] at hact ⊢; simp only [hact, and_self, ↓reduceIte]
        have hst_inp : st.1.1 = m ∧ st.1.2.1 = A := by rw [hst.1]; exact ⟨rfl, rfl⟩
        rw [hst_inp.1, hst_inp.2]
      have hki_c := (filterLevelStepSM P).toHaltingKernel_integral st hf hgC_m hgC_bd
      change ∫ τ, gC ((τ 0).1.1 0) (τ 0).2 ∂canMeasure (Ks.toBM st) f = _ at hki_c
      simp_rw [hpt_c, hki_c]
      have hsimp : ∀ W, f ((filterLevelStepSM P).act st W) * gC W true + (1 - f ((filterLevelStepSM P).act st W)) * gC W false =
          f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) - ⨅ z : UnitBall d, f z.1 := fun W => by
        dsimp [gC]; ring
      simp_rw [hsimp]; exact (hbc hfeas hx_ball).2.2
    let g_lin : EuclideanSpace ℝ (Fin d) → Bool → ℝ := fun W b =>
      let ψt := fltReadPsi P m A f_r u w W b
      let mt := fltReadGrad P m A u w W b
      let Fhat := fltStochOp P u a x ψt mt
      (2 - ψt + fltPen' (fltMp P) q) + (fltSigmaQ P * (2 - q) / r ^ 2 + (fltMp P : ℝ)) * Fhat.2.1 + 3
    have hpt_Ψ : ∀ τ : Transcript d 1, Ψ_cost (Ks.output st τ) - Ψ_cost st ≤ P.h * g_lin ((τ 0).1.1 0) (τ 0).2 := fun τ => by
      have hst' := hS_pres k st hst τ
      have ⟨hrc', hqc'⟩ := hclamp_inv (k + 1) (Ks.output st τ) hst'
      set ψt := fltReadPsi P m A f_r u w ((τ 0).1.1 0) (τ 0).2
      set mt := fltReadGrad P m A u w ((τ 0).1.1 0) (τ 0).2
      set Fhat := fltStochOp P u a x ψt mt
      have ⟨hψ_bd, _, hdual_le, hFq_bd, hFr_bd⟩ := hrb hfeas hx_ball ((τ 0).1.1 0) (τ 0).2
      have hx'_eq : (Ks.output st τ).2.2.2.1 = fltFeasProj P m A u (x - η • fltInvScale P u Fhat) := by
        have hout := (filterLevelStepSM P).toHaltingKernel_output_active hact τ
        change Ks.output st τ = _ at hout; rw [hout]; dsimp only [filterLevelStepSM] at hact ⊢
        simp only [hact, and_self, ↓reduceIte]
        have hst_inp : st.1.1 = m ∧ st.1.2.1 = A ∧ st.1.2.2.1 = f_r ∧ st.1.2.2.2.1 = u ∧ st.1.2.2.2.2 = a := by
          rw [hst.1]; exact ⟨rfl, rfl, rfl, rfl, rfl⟩
        rcases hst_inp with ⟨hm_eq, hA_eq, hfr_eq, hu_eq, ha_eq⟩
        rw [hm_eq, hA_eq, hfr_eq, hu_eq, ha_eq, hst.2.1]
      dsimp only [Ψ_cost, g_lin]
      rw [hrc', hqc', hrc_st, hqc_st, hx'_eq]
      exact filterLevel_1step_cost_pt P hL14 hu hP0_lt1 hsub2_bd hfeas hr_hi ψt mt hψ_bd hdual_le hFq_bd hFr_bd
    have ⟨hψ_wb, hm_wb⟩ := measurable_fltRead_Wb P m A f_r u w
    have hg_m : Measurable (Function.uncurry g_lin) := by
      dsimp only [Function.uncurry, g_lin, fltStochOp]
      have h1 : Measurable (fun p : EuclideanSpace ℝ (Fin d) × Bool =>
          fltOmega * r + fltB + q * (fltReadPsi P m A f_r u w p.1 p.2 - 2 - inner ℝ (fltReadGrad P m A u w p.1 p.2) w) -
            fltPen (fltMp P) q) :=
        ((measurable_const.add (measurable_const.mul ((hψ_wb.sub measurable_const).sub
          (continuous_inner.measurable.comp (hm_wb.prodMk measurable_const))))).sub measurable_const)
      exact (((measurable_const.sub hψ_wb).add measurable_const).add (measurable_const.mul h1)).add measurable_const
    let C_glin : ℝ := 5 + fltHc P + |fltPen' (fltMp P) q| +
      (fltSigmaQ P * 2 / fltR0 P ^ 2 + (fltMp P : ℝ)) * (100 * P.L ^ 4 * (1 + (P.K : ℝ) * P.R) / P.h)
    have h2q : 0 ≤ 2 - q := by linarith
    have hg_bd : ∀ W b, |g_lin W b| ≤ C_glin := fun W b => by
      have ⟨hψ_b, _, _, _, hFr_b⟩ := hrb hfeas hx_ball W b
      have hcoef : 0 ≤ fltSigmaQ P * (2 - q) / r ^ 2 + (fltMp P : ℝ) := by positivity
      have hcoef_le : fltSigmaQ P * (2 - q) / r ^ 2 + (fltMp P : ℝ) ≤ fltSigmaQ P * 2 / fltR0 P ^ 2 + (fltMp P : ℝ) := by
        refine add_le_add ?_ le_rfl
        exact div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_left (by linarith) hσ_pos.le)
          (sq_pos_of_pos hr0_pos) (pow_le_pow_left₀ hr0_pos.le hr_lo 2)
      have h1 : |2 - fltReadPsi P m A f_r u w W b| ≤ fltHc P := by rwa [abs_sub_comm]
      have h2 : |(fltSigmaQ P * (2 - q) / r ^ 2 + (fltMp P : ℝ)) * (fltStochOp P u a x
          (fltReadPsi P m A f_r u w W b) (fltReadGrad P m A u w W b)).2.1| ≤
          (fltSigmaQ P * 2 / fltR0 P ^ 2 + (fltMp P : ℝ)) * (100 * P.L ^ 4 * (1 + (P.K : ℝ) * P.R) / P.h) := by
        rw [abs_mul, abs_of_nonneg hcoef]; exact mul_le_mul hcoef_le hFr_b (abs_nonneg _) (by positivity)
      dsimp only [g_lin, C_glin]
      calc |(2 - fltReadPsi P m A f_r u w W b + fltPen' (fltMp P) q) +
              (fltSigmaQ P * (2 - q) / r ^ 2 + (fltMp P : ℝ)) *
                (fltStochOp P u a x (fltReadPsi P m A f_r u w W b) (fltReadGrad P m A u w W b)).2.1 + 3|
          ≤ |(2 - fltReadPsi P m A f_r u w W b + fltPen' (fltMp P) q) +
              (fltSigmaQ P * (2 - q) / r ^ 2 + (fltMp P : ℝ)) *
                (fltStochOp P u a x (fltReadPsi P m A f_r u w W b) (fltReadGrad P m A u w W b)).2.1| + |(3 : ℝ)| := abs_add_le _ _
        _ ≤ (|2 - fltReadPsi P m A f_r u w W b + fltPen' (fltMp P) q| +
              |(fltSigmaQ P * (2 - q) / r ^ 2 + (fltMp P : ℝ)) *
                (fltStochOp P u a x (fltReadPsi P m A f_r u w W b) (fltReadGrad P m A u w W b)).2.1|) + 3 := by
            rw [abs_of_pos (by norm_num : (0 : ℝ) < 3)]; exact add_le_add (abs_add_le _ _) le_rfl
        _ ≤ ((|2 - fltReadPsi P m A f_r u w W b| + |fltPen' (fltMp P) q|) +
              |(fltSigmaQ P * (2 - q) / r ^ 2 + (fltMp P : ℝ)) *
                (fltStochOp P u a x (fltReadPsi P m A f_r u w W b) (fltReadGrad P m A u w W b)).2.1|) + 3 :=
            add_le_add (add_le_add (abs_add_le _ _) le_rfl) le_rfl
        _ ≤ _ := by linarith only [h1, h2]
    have hΨ_out_int : Integrable (fun τ => Ψ_cost (Ks.output st τ)) (canMeasure (Ks.toBM st) f) :=
      Integrable.of_bound (hΨ_meas.comp (Ks.measurable_output_at st)).aestronglyMeasurable M_Ψ
        (Filter.Eventually.of_forall fun _ => by rw [Real.norm_eq_abs]; exact hΨ_bd _)
    have hΨ_int : Integrable (fun τ => Ψ_cost (Ks.output st τ) - Ψ_cost st) (canMeasure (Ks.toBM st) f) :=
      hΨ_out_int.sub (integrable_const (Ψ_cost st))
    have hg_int : Integrable (fun τ : Transcript d 1 => P.h * g_lin ((τ 0).1.1 0) (τ 0).2) (canMeasure (Ks.toBM st) f) := by
      have hWb : Measurable (fun τ : Transcript d 1 => (((τ 0).1.1 0), (τ 0).2)) :=
        ((measurable_pi_apply 0).comp (measurable_fst.comp (measurable_fst.comp (measurable_pi_apply (0 : Fin 1))))).prodMk
          (measurable_snd.comp (measurable_pi_apply (0 : Fin 1)))
      exact (Integrable.of_bound (hg_m.comp hWb).aestronglyMeasurable C_glin
        (Filter.Eventually.of_forall fun τ => by rw [Real.norm_eq_abs]; exact hg_bd _ _)).const_mul P.h
    have hmono := integral_mono hΨ_int hg_int hpt_Ψ
    rw [integral_sub hΨ_out_int (integrable_const (Ψ_cost st)),
      integral_const, probReal_univ, one_smul] at hmono
    rw [integral_const_mul P.h (fun τ : Transcript d 1 => g_lin ((τ 0).1.1 0) (τ 0).2)] at hmono
    have hki_g := (filterLevelStepSM P).toHaltingKernel_integral st hf hg_m hg_bd
    change ∫ τ, g_lin ((τ 0).1.1 0) (τ 0).2 ∂canMeasure (Ks.toBM st) f = _ at hki_g
    rw [hki_g] at hmono
    set Eψ := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * fltReadPsi P m A f_r u w W true +
      (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * fltReadPsi P m A f_r u w W false) ∂stdGauss d
    set Em := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) • fltReadGrad P m A u w W true +
      (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) • fltReadGrad P m A u w W false) ∂stdGauss d
    have hact_eq : ∀ W, (filterLevelStepSM P).act st W = radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)) := fun W => by
      dsimp only [filterLevelStepSM] at hact ⊢; simp only [hact, and_self, ↓reduceIte]
      have hst_inp : st.1.1 = m ∧ st.1.2.1 = A := by rw [hst.1]; exact ⟨rfl, rfl⟩
      rw [hst_inp.1, hst_inp.2]
    simp_rw [hact_eq] at hmono
    have hf_m : Measurable (fun W : EuclideanSpace ℝ (Fin d) => f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) :=
      hf.1.comp (continuous_radProj.measurable.comp
        (measurable_const.add ((matCLM A).continuous.measurable.comp (measurable_const.add (continuous_const_smul (1 / 2 : ℝ)).measurable))))
    have hψ_mix_int : Integrable (fun W => f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * fltReadPsi P m A f_r u w W true +
        (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * fltReadPsi P m A f_r u w W false) (stdGauss d) := by
      refine Integrable.of_bound ((hf_m.mul (hψ_wb.comp (measurable_id.prodMk (measurable_const (a := true))))).add
        ((measurable_const.sub hf_m).mul (hψ_wb.comp (measurable_id.prodMk (measurable_const (a := false)))))).aestronglyMeasurable
        (2 + fltHc P) (Filter.Eventually.of_forall fun W => ?_)
      have hfb := hf.2.2 (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))
        (radProj_mem_unitBall hG0 hG1 (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))
      have ht := fltReadPsi_sub_two_le P m A f_r u w W true; have hf' := fltReadPsi_sub_two_le P m A f_r u w W false
      rw [Real.norm_eq_abs, abs_le]; rw [abs_le] at ht hf'; constructor <;> nlinarith only [hfb.1, hfb.2, ht.1, ht.2, hf'.1, hf'.2, fltHc_pos P]
    have hm_mix_int : Integrable (fun W => f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) • fltReadGrad P m A u w W true +
        (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) • fltReadGrad P m A u w W false) (stdGauss d) := by
      refine Integrable.of_bound ((hf_m.smul (hm_wb.comp (measurable_id.prodMk (measurable_const (a := true))))).add
        ((measurable_const.sub hf_m).smul (hm_wb.comp (measurable_id.prodMk (measurable_const (a := false)))))).aestronglyMeasurable
        (60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h) (Filter.Eventually.of_forall fun W => ?_)
      have hfb := hf.2.2 (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))
        (radProj_mem_unitBall hG0 hG1 (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))
      have ht := (hrb hfeas hx_ball W true).2.1; have hf' := (hrb hfeas hx_ball W false).2.1
      calc _ ≤ ‖f _ • fltReadGrad P m A u w W true‖ + ‖(1 - f _) • fltReadGrad P m A u w W false‖ := norm_add_le _ _
        _ = f _ * ‖fltReadGrad P m A u w W true‖ + (1 - f _) * ‖fltReadGrad P m A u w W false‖ := by
            rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg hfb.1, abs_of_nonneg (by linarith)]
        _ ≤ f _ * (60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h) +
              (1 - f _) * (60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h) :=
            add_le_add (mul_le_mul_of_nonneg_left ht hfb.1) (mul_le_mul_of_nonneg_left hf' (by linarith))
        _ = _ := by ring
    let c_E : ℝ := fltSigmaQ P * (2 - q) / r ^ 2 + (fltMp P : ℝ)
    have heval : ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * g_lin W true +
          (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * g_lin W false) ∂stdGauss d =
        (2 - Eψ + fltPen' (fltMp P) q) + c_E * (fltOmega * r + fltB + q * (Eψ - 2 - inner ℝ Em w) - fltPen (fltMp P) q) + 3 := by
      have hpt : ∀ W, f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * g_lin W true +
            (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * g_lin W false =
          (2 + fltPen' (fltMp P) q + c_E * (fltOmega * r + fltB - 2 * q - fltPen (fltMp P) q) + 3) +
          (c_E * q - 1) * (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * fltReadPsi P m A f_r u w W true +
            (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * fltReadPsi P m A f_r u w W false) -
          (c_E * q) * inner ℝ w (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) • fltReadGrad P m A u w W true +
            (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) • fltReadGrad P m A u w W false) := fun W => by
        dsimp only [g_lin, fltStochOp, c_E]
        have h_in_t : inner ℝ (fltReadGrad P m A u w W true) (x.2.1⁻¹ • x.1) = inner ℝ w (fltReadGrad P m A u w W true) :=
          real_inner_comm _ _
        have h_in_f : inner ℝ (fltReadGrad P m A u w W false) (x.2.1⁻¹ • x.1) = inner ℝ w (fltReadGrad P m A u w W false) :=
          real_inner_comm _ _
        rw [h_in_t, h_in_f, inner_add_right, real_inner_smul_right, real_inner_smul_right]
        dsimp only [r, q]; ring
      simp_rw [hpt]
      have hin_int : Integrable (fun W => inner ℝ w (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) •
          fltReadGrad P m A u w W true + (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) •
          fltReadGrad P m A u w W false)) (stdGauss d) :=
        ((innerSL ℝ w).integrable_comp hm_mix_int).congr (Filter.Eventually.of_forall fun _ => rfl)
      have h1_int : Integrable (fun W => (2 + fltPen' (fltMp P) q + c_E * (fltOmega * r + fltB - 2 * q - fltPen (fltMp P) q) + 3) +
          (c_E * q - 1) * (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * fltReadPsi P m A f_r u w W true +
            (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * fltReadPsi P m A f_r u w W false)) (stdGauss d) :=
        (integrable_const _).add (hψ_mix_int.const_mul _)
      rw [integral_sub h1_int (hin_int.const_mul _),
        integral_add (integrable_const _) (hψ_mix_int.const_mul _), integral_const, probReal_univ, one_smul,
        integral_const_mul, integral_const_mul]
      have hcomm := (innerSL ℝ w).integral_comp_comm hm_mix_int
      have hiw : ∫ W, inner ℝ w (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) •
          fltReadGrad P m A u w W true + (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) •
          fltReadGrad P m A u w W false) ∂stdGauss d = inner ℝ Em w := by
        change ∫ W, (innerSL ℝ w) _ ∂stdGauss d = _
        rw [hcomm]; change inner ℝ w Em = inner ℝ Em w; exact real_inner_comm Em w
      rw [hiw]; ring
    rw [heval] at hmono
    have ⟨hEψ_b, hEm_b, _⟩ := hbc hfeas hx_ball
    have hconv_ψ : filterPsi P f m A f_r w - inner ℝ (filterPsiGrad P f m A w) w ≤ 1 / 4 := by
      have ⟨hfd, hconv, _, _⟩ := filterPsi_hasFDeriv_and_convex P hf m A f_r
      have hsubg := convex_hasFDerivAt_subgrad hconv hfd w 0
      rw [zero_sub, inner_neg_right] at hsubg
      linarith [(abs_le.mp hpsi0).2]
    have hE_neg : Eψ - 2 - inner ℝ Em w ≤ 0 := by
      have h1 : Eψ - filterPsi P f m A f_r w ≤ 1 / 4 := le_trans (le_trans (le_abs_self _) hEψ_b) htiny_bias.1
      have h2 : |inner ℝ (Em - filterPsiGrad P f m A w) w| ≤ 1 / 4 :=
        le_trans (abs_real_inner_le_norm _ _) (le_trans (mul_le_mul hEm_b hfeas.1.2.1 (norm_nonneg w)
          (div_nonneg (mul_nonneg (mul_nonneg (mul_nonneg (by norm_num) (by unfold StageParams.R; positivity)) (Real.sqrt_nonneg _)) (Real.exp_pos _).le) hh0.le))
          (by rw [mul_comm]; exact htiny_bias.2))
      have h3 : inner ℝ (filterPsiGrad P f m A w) w - inner ℝ Em w ≤ 1 / 4 := by
        rw [← inner_sub_left, ← neg_sub Em, inner_neg_left]; linarith [(abs_le.mp h2).1]
      linarith
    have hcE_nn : 0 ≤ c_E := by dsimp [c_E]; positivity
    have hterm_q : c_E * (q * (Eψ - 2 - inner ℝ Em w)) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos hcE_nn (mul_nonpos_of_nonneg_of_nonpos hq0 hE_neg)
    have hσr2 : fltSigmaQ P * (2 - q) / r ^ 2 ≤ 2 := by
      have h1 : fltSigmaQ P * (2 - q) / r ^ 2 ≤ fltSigmaQ P * 2 / fltR0 P ^ 2 :=
        div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_left (by linarith) hσ_pos.le)
          (sq_pos_of_pos hr0_pos) (pow_le_pow_left₀ hr0_pos.le hr_lo 2)
      have h2 : fltSigmaQ P * 2 / fltR0 P ^ 2 = 2 / (P.K : ℝ) :=
        (div_eq_iff (pow_pos hr0_pos 2).ne').mpr (by unfold fltSigmaQ fltR0; ring)
      rw [h2] at h1; exact le_trans h1 (by rw [div_le_iff₀ (stageK_pos P)]; linarith)
    have hωr_b : fltOmega * r + fltB ≤ 2 := by
      have h1 : fltOmega * r ≤ fltOmega * (fltBstar + 1) := mul_le_mul_of_nonneg_left hr_hi fltOmega_pos.le
      have h2 : fltOmega * (fltBstar + 1) + fltB ≤ 2 := by unfold fltOmega fltB fltBstar; norm_num
      linarith only [h1, h2]
    have hPen_nn : 0 ≤ fltPen (fltMp P) q := by unfold fltPen; positivity
    have hcancel_P : fltPen' (fltMp P) q - c_E * fltPen (fltMp P) q ≤ 2 + (fltMp P : ℝ) := by
      have h1 := hPen'_le q hq0 hq2
      have h2 : (fltMp P : ℝ) * fltPen (fltMp P) q ≤ c_E * fltPen (fltMp P) q :=
        mul_le_mul_of_nonneg_right (by dsimp [c_E]; linarith [show 0 ≤ fltSigmaQ P * (2 - q) / r ^ 2 by positivity]) hPen_nn
      linarith
    have hψ_diff : filterPsi P f m A f_r w - Eψ ≤ 1 / 4 := by
      have := (abs_le.mp (le_trans hEψ_b htiny_bias.1)).1; linarith
    have htot_g : (filterPsi P f m A f_r w + 2) +
        ((2 - Eψ + fltPen' (fltMp P) q) + c_E * (fltOmega * r + fltB + q * (Eψ - 2 - inner ℝ Em w) - fltPen (fltMp P) q) + 3) ≤
        15 * P.L := by
      have hcE_le : c_E ≤ 2 + (fltMp P : ℝ) := by dsimp [c_E]; linarith
      have hcE_ωb : c_E * (fltOmega * r + fltB) ≤ (2 + (fltMp P : ℝ)) * 2 :=
        mul_le_mul hcE_le hωr_b (by unfold fltOmega fltB; positivity) (by positivity)
      have hsplit : c_E * (fltOmega * r + fltB + q * (Eψ - 2 - inner ℝ Em w) - fltPen (fltMp P) q) =
          c_E * (fltOmega * r + fltB) + c_E * (q * (Eψ - 2 - inner ℝ Em w)) - c_E * fltPen (fltMp P) q := by ring
      rw [hsplit]
      linarith only [hψ_diff, hcancel_P, hterm_q, hcE_ωb, hmp_le, hL500]
    have hmul_h := mul_le_mul_of_nonneg_left htot_g hh0.le
    linarith only [hcost_act, hmono, hmul_h]
  · have hnot : ¬(filterLevelStepSM P).active st := by unfold filterLevelStepSM; exact fun h => hal h.1
    have h0c : ∀ τ, Ks.activeCost st f τ = 0 := fun τ => (filterLevelStepSM P).toHaltingKernel_activeCost_inactive hnot f τ
    have h0o : ∀ τ, Ψ_cost (Ks.output st τ) = Ψ_cost st := fun τ => by
      have hout := (filterLevelStepSM P).toHaltingKernel_output_inactive hnot τ
      change Ks.output st τ = st at hout; rw [hout]
    simp_rw [h0c, h0o, integral_zero, integral_const, probReal_univ, one_smul, zero_add]
    linarith [mul_pos hh0 hL0]

/-- Run-cost bound `E[activeCost_{nj}] ≤ 40 * nj * P.h * P.L` via our 1-potential Lyapunov induction
(`main.tex` lines 1894–1925). -/
private lemma filterLevel_cost_bound (P : StageParams d) (hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (hgf : GoodFrame P f c m A)
    {f_r : ℝ} (_href : GoodRef P f m A f_r) (hfr : |f_r| ≤ 3)
    {u a : EuclideanSpace ℝ (Fin d)} (hu : IsUnitOrZero u) (ha : ‖a‖ ≤ fltMa)
    (hP0_lt1 : scaledP P m A (1 / 2) 0 < 1) (hpsi0 : |filterPsi P f m A f_r 0| ≤ 1 / 4)
    (hrb : ∀ {x : FltState d}, x ∈ fltFeas P m A → fltNormSq P u (x - (0, fltR0 P, 0)) ≤ fltBstar ^ 2 →
      ∀ W b,
        let w := x.2.1⁻¹ • x.1
        let ψt := fltReadPsi P m A f_r u w W b
        let mt := fltReadGrad P m A u w W b
        let Fhat := fltStochOp P u a x ψt mt
        |ψt - 2| ≤ fltHc P ∧
        ‖mt‖ ≤ 60 * P.R * Real.sqrt (d : ℝ) * P.L ^ 2 / P.h ∧
        fltDualNormSq P u Fhat ≤ fltVs P ∧
        |Fhat.2.2| ≤ 10 * (fltBstar + 1) * P.L ^ 5 / P.h ∧
        |Fhat.2.1| ≤ 100 * P.L ^ 4 * (1 + (P.K : ℝ) * P.R) / P.h)
    (hbc : ∀ {x : FltState d}, x ∈ fltFeas P m A → fltNormSq P u (x - (0, fltR0 P, 0)) ≤ fltBstar ^ 2 →
      let w := x.2.1⁻¹ • x.1
      let Eψ := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) * fltReadPsi P m A f_r u w W true +
        (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) * fltReadPsi P m A f_r u w W false) ∂stdGauss d
      let Em := ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) • fltReadGrad P m A u w W true +
        (1 - f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W)))) • fltReadGrad P m A u w W false) ∂stdGauss d
      |Eψ - filterPsi P f m A f_r w| ≤ 500 * Real.exp (-P.L ^ 2 / 4) / P.h ∧
      ‖Em - filterPsiGrad P f m A w‖ ≤ 500 * P.R * Real.sqrt (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h ∧
      ∫ W, (f (radProj P.G (m + matApply A (P.R • w + (1 / 2 : ℝ) • W))) - ⨅ z : UnitBall d, f z.1) ∂stdGauss d ≤
        P.h * filterPsi P f m A f_r w + 2 * P.h)
    {j : ℕ} (hj_le : j ≤ fltJ1 P) :
    let inp : FltIn d := (m, A, f_r, u, a)
    let Ks := filterLevelStepKernel P
    let s₀ := filterLevelInit P (inp, j)
    let nj := fltSteps P j
    ∫ τ, (iterKernel Ks nj).activeCost s₀ f τ ∂canMeasure ((iterKernel Ks nj).toBM s₀) f ≤
      40 * (nj : ℝ) * P.h * P.L := by
  intro inp Ks s₀ nj
  have hL500 : 500000 ≤ P.L := by linarith
  have hd0 := P.d_pos; have hd1 := P.d_ge_one; have hL0 := P.L_pos; have hL1 := P.L_ge_one
  have hR0 := P.R_pos; have hh0 := P.h_pos; have hh1 := P.h_le_cent; have hG0 := P.hG0; have hG1 := P.hG1
  have hK1 := stageK_ge_one P; have hK_le := stageK_le_two_sqrt_d_L6 P
  have hr0_pos : 0 < fltR0 P := fltR0_pos P
  have hσ_pos : 0 < fltSigmaQ P := fltSigmaQ_pos P
  have hm2 : 2 ≤ fltMp P := fltMp_ge_two P
  have ⟨_, _, hmp_le⟩ := fltMp_bounds P hL500
  have hB0 : 0 < fltBstar := by unfold fltBstar; positivity
  let η := fltEta P j
  have hη0 : 0 < η := fltEta_pos P j
  have ⟨hS0, hS_pres, _, _, _⟩ :=
    filterLevel_inv_and_prefix P hL14 hf hgf hfr hu ha hP0_lt1
      (fun hx hxb W b => (hrb hx hxb W b).2.2.1) hj_le
  -- Bounded nonnegative Lyapunov potential `Ψ_cost`:
  let rClamp : FltRunState d → ℝ := fun st => max (fltR0 P) (min (fltBstar + 2) st.2.2.2.1.2.1)
  let qClamp : FltRunState d → ℝ := fun st => max 0 (min 2 st.2.2.2.1.2.2)
  let Ψ_cost : FltRunState d → ℝ := fun st =>
    P.h * ((fltSigmaQ P / η) * ((2 - qClamp st) / rClamp st) +
      ((fltMp P : ℝ) / η) * (fltBstar + 2 - rClamp st))
  let M_Ψ : ℝ := P.h * ((fltSigmaQ P / η) * (2 / fltR0 P) + ((fltMp P : ℝ) / η) * (fltBstar + 2))
  have hΨ_meas : Measurable Ψ_cost := by
    have hr : Measurable (fun st : FltRunState d => st.2.2.2.1.2.1) :=
      measurable_fst.comp (measurable_snd.comp (measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))))
    have hq : Measurable (fun st : FltRunState d => st.2.2.2.1.2.2) :=
      measurable_snd.comp (measurable_snd.comp (measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))))
    have hrc : Measurable rClamp := measurable_const.max (measurable_const.min hr)
    have hqc : Measurable qClamp := measurable_const.max (measurable_const.min hq)
    exact measurable_const.mul ((measurable_const.mul ((measurable_const.sub hqc).div hrc)).add
      (measurable_const.mul (measurable_const.sub hrc)))
  have hΨ_nn : ∀ st, 0 ≤ Ψ_cost st := fun st => by
    have hrc1 : fltR0 P ≤ rClamp st := le_max_left _ _
    have hrc2 : rClamp st ≤ fltBstar + 2 := max_le (by unfold fltBstar; linarith [fltR0_le_one P]) (min_le_left _ _)
    have hqc2 : qClamp st ≤ 2 := max_le (by norm_num) (min_le_left _ _)
    dsimp [Ψ_cost]
    exact mul_nonneg hh0.le (add_nonneg (mul_nonneg (div_nonneg hσ_pos.le hη0.le)
      (div_nonneg (by linarith) (lt_of_lt_of_le hr0_pos hrc1).le))
      (mul_nonneg (div_nonneg (Nat.cast_nonneg _) hη0.le) (by linarith)))
  have hΨ_bd : ∀ st, |Ψ_cost st| ≤ M_Ψ := fun st => by
    rw [abs_of_nonneg (hΨ_nn st)]
    have hrc1 : fltR0 P ≤ rClamp st := le_max_left _ _
    have hqc0 : 0 ≤ qClamp st := le_max_left _ _
    dsimp [Ψ_cost, M_Ψ]
    refine mul_le_mul_of_nonneg_left (add_le_add ?_ ?_) hh0.le
    · refine mul_le_mul_of_nonneg_left ?_ (div_nonneg hσ_pos.le hη0.le)
      exact div_le_div₀ (by norm_num) (by linarith) hr0_pos hrc1
    · exact mul_le_mul_of_nonneg_left (by linarith) (div_nonneg (Nat.cast_nonneg _) hη0.le)
  have hclamp_inv : ∀ k, ∀ st ∈ fltRunInv P inp j k, rClamp st = st.2.2.2.1.2.1 ∧ qClamp st = st.2.2.2.1.2.2 := fun k st hst => by
    refine ⟨?_, ?_⟩
    · dsimp [rClamp]; rw [min_eq_right hst.2.2.2.2.2, max_eq_right hst.2.2.2.1.1.1]
    · dsimp [qClamp]; rw [min_eq_right hst.2.2.2.1.2.2, max_eq_right hst.2.2.2.1.2.1]
  -- Elementary penalty inequality `fltPen' m q ≤ 2 + m + m * fltPen m q` for `q ∈ [0, 2]`, `m ≥ 2`:
  have hPen'_le : ∀ q, 0 ≤ q → q ≤ 2 → fltPen' (fltMp P) q ≤ 2 + (fltMp P : ℝ) + (fltMp P : ℝ) * fltPen (fltMp P) q := fun q hq0 hq2 => by
    unfold fltPen' fltPen
    by_cases hq1 : q ≤ 1
    · have hp : q ^ (fltMp P - 1) ≤ 1 := pow_le_one₀ hq0 hq1
      have hnn : 0 ≤ (fltMp P : ℝ) * (q ^ 2 / 2 + q ^ fltMp P) := by positivity
      nlinarith [hp, Nat.cast_nonneg (α := ℝ) (fltMp P)]
    · push Not at hq1
      have hp : q ^ (fltMp P - 1) ≤ q ^ fltMp P := by
        have : fltMp P = (fltMp P - 1) + 1 := by omega
        conv_rhs => rw [this, pow_succ]
        nlinarith [pow_nonneg hq0 (fltMp P - 1)]
      have hnn : 0 ≤ q ^ 2 / 2 := by positivity
      nlinarith [hp, Nat.cast_nonneg (α := ℝ) (fltMp P)]
  -- Tiny bias dominance helper: `(1 + K * R) * 500 * d * exp(-L²/4) / h ≤ 1/4`:
  have htiny_bias : 500 * Real.exp (-P.L ^ 2 / 4) / P.h ≤ 1 / 4 ∧
      (P.K : ℝ) * (500 * P.R * Real.sqrt (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h) ≤ 1 / 4 := by
    have ⟨hdG_exp, hd_exp, hL202, _⟩ := stageL_exp_dom P hL500
    have hdh : (d : ℝ) / P.h ≤ 100 * Real.exp P.L := by
      rw [div_le_iff₀ hh0]
      have h1 : (d : ℝ) ≤ P.G * Real.exp P.L := by rwa [div_le_iff₀ hG0, mul_comm] at hdG_exp
      have := P.h_ge_G_div_100; nlinarith
    have hbig : 4 * (P.K : ℝ) * (500 * (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h) ≤ 1 := by
      have h4000 : (400000 : ℝ) ≤ Real.exp P.L := by linarith [Real.add_one_le_exp P.L]
      have hsqd : Real.sqrt (d : ℝ) ≤ (d : ℝ) := Real.sqrt_le_iff.mpr ⟨by positivity, by nlinarith⟩
      have hL6 : P.L ^ 6 ≤ Real.exp P.L := le_trans (pow_le_pow_right₀ hL1 (by norm_num)) hL202
      have hK_exp : (P.K : ℝ) ≤ 2 * Real.exp (2 * P.L) := by
        calc (P.K : ℝ) ≤ 2 * Real.sqrt (d : ℝ) * P.L ^ 6 := hK_le
          _ ≤ 2 * Real.exp P.L * Real.exp P.L := mul_le_mul (mul_le_mul_of_nonneg_left (le_trans hsqd hd_exp) (by norm_num))
                hL6 (by positivity) (by positivity)
          _ = 2 * Real.exp (2 * P.L) := by rw [mul_assoc, ← Real.exp_add]; ring_nf
      calc 4 * (P.K : ℝ) * (500 * (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h)
          = 2000 * (P.K : ℝ) * ((d : ℝ) / P.h) * Real.exp (-P.L ^ 2 / 4) := by ring
        _ ≤ 2000 * (2 * Real.exp (2 * P.L)) * (100 * Real.exp P.L) * Real.exp (-P.L ^ 2 / 4) := by
            refine mul_le_mul_of_nonneg_right ?_ (Real.exp_pos _).le
            exact mul_le_mul (mul_le_mul_of_nonneg_left hK_exp (by norm_num)) hdh (by positivity) (by positivity)
        _ = 400000 * (Real.exp (2 * P.L) * Real.exp P.L) * Real.exp (-P.L ^ 2 / 4) := by ring
        _ = 400000 * Real.exp (3 * P.L) * Real.exp (-P.L ^ 2 / 4) := by
            rw [← Real.exp_add, show 2 * P.L + P.L = 3 * P.L by ring]
        _ ≤ Real.exp P.L * Real.exp (3 * P.L) * Real.exp (-P.L ^ 2 / 4) :=
            mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right h4000 (Real.exp_pos _).le) (Real.exp_pos _).le
        _ = Real.exp (4 * P.L - P.L ^ 2 / 4) := by rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
        _ ≤ Real.exp 0 := Real.exp_le_exp.mpr (by nlinarith)
        _ = 1 := Real.exp_zero
    have hRsq : P.R * Real.sqrt (d : ℝ) = (d : ℝ) := Real.mul_self_sqrt hd0.le
    refine ⟨?_, ?_⟩
    · have h1 : 500 * Real.exp (-P.L ^ 2 / 4) / P.h ≤ (P.K : ℝ) * (500 * (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h) := by
        have hKd : 1 ≤ (P.K : ℝ) * (d : ℝ) := by nlinarith only [hK1, hd1]
        have hpos : 0 ≤ 500 * Real.exp (-P.L ^ 2 / 4) / P.h := by positivity
        calc 500 * Real.exp (-P.L ^ 2 / 4) / P.h
            = 1 * (500 * Real.exp (-P.L ^ 2 / 4) / P.h) := (one_mul _).symm
          _ ≤ ((P.K : ℝ) * (d : ℝ)) * (500 * Real.exp (-P.L ^ 2 / 4) / P.h) :=
              mul_le_mul_of_nonneg_right hKd hpos
          _ = (P.K : ℝ) * (500 * (d : ℝ) * Real.exp (-P.L ^ 2 / 4) / P.h) := by ring
      linarith only [h1, hbig]
    · rw [mul_assoc 500, hRsq]; linarith
  -- Sub-term (ii) uniform bound `η * K² * |Fhat.2.2| * |Fhat.2.1| ≤ 1`:
  have hsub2_bd : η * (P.K : ℝ) ^ 2 * (10 * (fltBstar + 1) * P.L ^ 5 / P.h) *
      (100 * P.L ^ 4 * (1 + (P.K : ℝ) * P.R) / P.h) ≤ 1 := by
    have hη_le : η ≤ P.h ^ 2 / ((d : ℝ) ^ 2 * P.L ^ 104) := by
      dsimp [η]; unfold fltEta fltVs
      have h2j : ((2 : ℝ)⁻¹) ^ j ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
      have hR2 : P.R ^ 2 = (d : ℝ) := Real.sq_sqrt hd0.le
      have h1 : ((2 : ℝ)⁻¹) ^ j / (P.L ^ 4 * ((d : ℝ) * P.R ^ 2 * P.L ^ 100 / P.h ^ 2)) ≤
          1 / (P.L ^ 4 * ((d : ℝ) * P.R ^ 2 * P.L ^ 100 / P.h ^ 2)) :=
        div_le_div_of_nonneg_right h2j (by positivity)
      refine le_trans h1 (le_of_eq ?_)
      rw [hR2]; field_simp [hd0.ne', hL0.ne', hh0.ne']
    have hK2 : (P.K : ℝ) ^ 2 ≤ 4 * (d : ℝ) * P.L ^ 12 := by
      have := pow_le_pow_left₀ (stageK_pos P).le hK_le 2
      rw [mul_pow, mul_pow, Real.sq_sqrt hd0.le] at this
      linarith [show (2 : ℝ) ^ 2 * (d : ℝ) * (P.L ^ 6) ^ 2 = 4 * (d : ℝ) * P.L ^ 12 by ring]
    have h1KR : 1 + (P.K : ℝ) * P.R ≤ 3 * (d : ℝ) * P.L ^ 6 := by
      have hKR : (P.K : ℝ) * P.R ≤ 2 * (d : ℝ) * P.L ^ 6 := by
        have := mul_le_mul_of_nonneg_right hK_le hR0.le
        have hRsq : Real.sqrt (d : ℝ) * P.R = (d : ℝ) := Real.mul_self_sqrt hd0.le
        calc (P.K : ℝ) * P.R ≤ 2 * (Real.sqrt (d : ℝ) * P.R) * P.L ^ 6 := by linarith
          _ = 2 * (d : ℝ) * P.L ^ 6 := by rw [hRsq]
      have hdL6 : 1 ≤ (d : ℝ) * P.L ^ 6 := by
        have h6 : 1 ≤ P.L ^ 6 := one_le_pow₀ hL1
        nlinarith only [hd1, h6]
      linarith only [hKR, hdL6]
    have hB1 : fltBstar + 1 ≤ 2 * (10 : ℝ) ^ (18 : ℕ) := by unfold fltBstar; norm_num
    have hprod : η * (P.K : ℝ) ^ 2 * (10 * (fltBstar + 1) * P.L ^ 5 / P.h) *
          (100 * P.L ^ 4 * (1 + (P.K : ℝ) * P.R) / P.h) ≤
        (P.h ^ 2 / ((d : ℝ) ^ 2 * P.L ^ 104)) * (4 * (d : ℝ) * P.L ^ 12) *
          (10 * (2 * (10 : ℝ) ^ (18 : ℕ)) * P.L ^ 5 / P.h) * (100 * P.L ^ 4 * (3 * (d : ℝ) * P.L ^ 6) / P.h) := by
      have h12 := mul_le_mul hη_le hK2 (by positivity) (by positivity)
      have h3 : 10 * (fltBstar + 1) * P.L ^ 5 / P.h ≤ 10 * (2 * (10 : ℝ) ^ (18 : ℕ)) * P.L ^ 5 / P.h :=
        div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hB1 (by norm_num)) (pow_nonneg hL0.le 5)) hh0.le
      have h4 : 100 * P.L ^ 4 * (1 + (P.K : ℝ) * P.R) / P.h ≤ 100 * P.L ^ 4 * (3 * (d : ℝ) * P.L ^ 6) / P.h :=
        div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left h1KR (by positivity : (0 : ℝ) ≤ 100 * P.L ^ 4)) hh0.le
      exact mul_le_mul (mul_le_mul h12 h3 (by positivity) (by positivity)) h4 (by positivity) (by positivity)
    refine le_trans hprod ?_
    have hrew : (P.h ^ 2 / ((d : ℝ) ^ 2 * P.L ^ 104)) * (4 * (d : ℝ) * P.L ^ 12) *
          (10 * (2 * (10 : ℝ) ^ (18 : ℕ)) * P.L ^ 5 / P.h) * (100 * P.L ^ 4 * (3 * (d : ℝ) * P.L ^ 6) / P.h) =
        (24000 * (10 : ℝ) ^ (18 : ℕ)) / P.L ^ 77 := by
      field_simp [hd0.ne', hL0.ne', hh0.ne']; ring
    rw [hrew, div_le_one (pow_pos hL0 77)]
    have hL2 : (10 : ℝ) ^ (28 : ℕ) ≤ P.L ^ 2 := by
      have h := pow_le_pow_left₀ (by positivity) hL14 2
      rw [← pow_mul] at h; exact h
    have h77 : P.L ^ 2 ≤ P.L ^ 77 := pow_le_pow_right₀ hL1 (by norm_num)
    have hc : (24000 : ℝ) * (10 : ℝ) ^ (18 : ℕ) ≤ (10 : ℝ) ^ (28 : ℕ) := by norm_num
    linarith only [hL2, h77, hc]
  -- One-step Lyapunov drift via `filterLevel_1step_cost`:
  have h1step_cost : ∀ k < nj, ∀ st ∈ fltRunInv P inp j k,
      (∫ τ, Ks.activeCost st f τ ∂canMeasure (Ks.toBM st) f) +
        (∫ τ, Ψ_cost (Ks.output st τ) ∂canMeasure (Ks.toBM st) f) ≤ Ψ_cost st + 15 * P.h * P.L := fun k hkn st hst =>
    filterLevel_1step_cost P hL14 hf hgf hfr hu ha hP0_lt1 hpsi0 hrb hbc hj_le hkn hPen'_le htiny_bias hsub2_bd hst
  -- Induct `E[activeCost_k] + E[Ψ_cost (out_k)] ≤ Ψ_cost s₀ + 15 * k * P.h * P.L` for `k ≤ nj`:
  have hLyap_ind : ∀ k ≤ nj,
      (∫ τ, (iterKernel Ks k).activeCost s₀ f τ ∂canMeasure ((iterKernel Ks k).toBM s₀) f) +
        (∫ τ, Ψ_cost ((iterKernel Ks k).output s₀ τ) ∂canMeasure ((iterKernel Ks k).toBM s₀) f) ≤
      Ψ_cost s₀ + 15 * (k : ℝ) * P.h * P.L := by
    intro k; induction k with
    | zero =>
        intro _
        have : IsProbabilityMeasure (canMeasure ((iterKernel Ks 0).toBM s₀) f) := isProbabilityMeasure_canMeasure _ hf
        have h0c : ∀ τ : Transcript d (1 * 0), (iterKernel Ks 0).activeCost s₀ f τ = 0 := fun _ => by
          unfold HaltingKernel.activeCost; simp
        have h0o : ∀ τ : Transcript d (1 * 0), Ψ_cost ((iterKernel Ks 0).output s₀ τ) = Ψ_cost s₀ := fun _ => rfl
        simp_rw [h0c, h0o, integral_zero, integral_const, probReal_univ, one_smul]; simp
    | succ k ihk =>
        intro hk1
        have hkn : k < nj := Nat.lt_of_succ_le hk1
        have : IsProbabilityMeasure (canMeasure ((iterKernel Ks k).toBM s₀) f) := isProbabilityMeasure_canMeasure _ hf
        change (∫ τ, ((iterKernel Ks k).comp Ks).activeCost s₀ f τ ∂canMeasure (((iterKernel Ks k).comp Ks).toBM s₀) f) +
          (∫ τ, Ψ_cost (((iterKernel Ks k).comp Ks).output s₀ τ) ∂canMeasure (((iterKernel Ks k).comp Ks).toBM s₀) f) ≤ _
        rw [HaltingKernel.expected_activeCost_comp (iterKernel Ks k) Ks s₀ hf,
          HaltingKernel.integral_comp_out (iterKernel Ks k) Ks s₀ hf hΨ_meas hΨ_bd]
        have hIc_int : Integrable (fun τ₁ => ∫ τ₂, Ks.activeCost ((iterKernel Ks k).output s₀ τ₁) f τ₂
            ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ τ₁)) f) (canMeasure ((iterKernel Ks k).toBM s₀) f) :=
          Integrable.of_bound ((Ks.measurable_expected_activeCost hf).comp ((iterKernel Ks k).measurable_output_at s₀)).aestronglyMeasurable
            1 (Filter.Eventually.of_forall fun τ₁ => by
              have : IsProbabilityMeasure (canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ τ₁)) f) := isProbabilityMeasure_canMeasure _ hf
              rw [Real.norm_eq_abs, abs_of_nonneg (integral_nonneg fun τ₂ => Ks.activeCost_nonneg _ hf τ₂)]
              calc _ ≤ ∫ _τ₂, (1 : ℝ) ∂_ := integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ₂ => Ks.activeCost_nonneg _ hf τ₂)
                    (integrable_const _) (Filter.Eventually.of_forall fun τ₂ => by simpa using Ks.activeCost_le_budget _ hf τ₂)
                _ = 1 := by simp)
        have hIΨ_int : Integrable (fun τ₁ => ∫ τ₂, Ψ_cost (Ks.output ((iterKernel Ks k).output s₀ τ₁) τ₂)
            ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ τ₁)) f) (canMeasure ((iterKernel Ks k).toBM s₀) f) := by
          have hm := (Ks.measurable_expected_fn hf (fun p : FltRunState d × FltRunState d => Ψ_cost p.2)
            (hΨ_meas.comp measurable_snd)).comp ((iterKernel Ks k).measurable_output_at s₀)
          refine Integrable.of_bound hm.aestronglyMeasurable M_Ψ (Filter.Eventually.of_forall fun τ₁ => ?_)
          have : IsProbabilityMeasure (canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ τ₁)) f) := isProbabilityMeasure_canMeasure _ hf
          rw [Real.norm_eq_abs]
          calc _ ≤ ∫ τ₂, |Ψ_cost _| ∂_ := abs_integral_le_integral_abs
            _ ≤ ∫ _τ₂, M_Ψ ∂_ := integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
                  (integrable_const _) (Filter.Eventually.of_forall fun _ => hΨ_bd _)
            _ = M_Ψ := by simp
        have hΨk_int : Integrable (fun τ₁ => Ψ_cost ((iterKernel Ks k).output s₀ τ₁)) (canMeasure ((iterKernel Ks k).toBM s₀) f) :=
          Integrable.of_bound (hΨ_meas.comp ((iterKernel Ks k).measurable_output_at s₀)).aestronglyMeasurable M_Ψ
            (Filter.Eventually.of_forall fun _ => by rw [Real.norm_eq_abs]; exact hΨ_bd _)
        have hsum_le : (∫ τ₁, ∫ τ₂, Ks.activeCost ((iterKernel Ks k).output s₀ τ₁) f τ₂
              ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ τ₁)) f
              ∂canMeasure ((iterKernel Ks k).toBM s₀) f) +
            (∫ τ₁, ∫ τ₂, Ψ_cost (Ks.output ((iterKernel Ks k).output s₀ τ₁) τ₂)
              ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ τ₁)) f
              ∂canMeasure ((iterKernel Ks k).toBM s₀) f) ≤
            (∫ τ₁, Ψ_cost ((iterKernel Ks k).output s₀ τ₁) ∂canMeasure ((iterKernel Ks k).toBM s₀) f) + 15 * P.h * P.L := by
          rw [← integral_add hIc_int hIΨ_int]
          have h1 := integral_mono (hIc_int.add hIΨ_int) (hΨk_int.add (integrable_const (15 * P.h * P.L)))
            (fun τ₁ => h1step_cost k hkn _ (iterKernel_preserves_indexed Ks (fltRunInv P inp j) hS_pres k s₀ hS0 τ₁))
          dsimp only [Pi.add_apply] at h1
          rwa [integral_add hΨk_int (integrable_const _), integral_const, probReal_univ, one_smul] at h1
        have := ihk hkn.le; push_cast; linarith
  -- Bound initial potential `Ψ_cost s₀ ≤ 2 * nj * P.h * P.L` and conclude!
  have hΨ0_le : Ψ_cost s₀ ≤ 2 * (nj : ℝ) * P.h * P.L := by
    have ⟨hrc0, hqc0⟩ := hclamp_inv 0 s₀ hS0
    dsimp only [Ψ_cost]; rw [hrc0, hqc0]
    change P.h * ((fltSigmaQ P / η) * ((2 - 0) / fltR0 P) + ((fltMp P : ℝ) / η) * (fltBstar + 2 - fltR0 P)) ≤ _
    have hinv_η : 1 / η ≤ fltOmega * (nj : ℝ) / P.L ^ 2 := by
      have hge := fltSteps_mul_omega_eta_ge P j
      rw [div_le_div_iff₀ hη0 (pow_pos hL0 2)]
      linarith only [hge, show 1 * P.L ^ 2 = P.L ^ 2 by ring,
        show fltOmega * (nj : ℝ) * η = (nj : ℝ) * (fltOmega * η) by ring]
    have ht1 : (fltSigmaQ P / η) * ((2 - 0) / fltR0 P) ≤ (nj : ℝ) * P.L := by
      have hσr : fltSigmaQ P / fltR0 P = 1 / (P.K : ℝ) ^ 2 :=
        (div_eq_iff hr0_pos.ne').mpr (by unfold fltSigmaQ fltR0; ring)
      have hK2 : 1 / (P.K : ℝ) ^ 2 ≤ 1 := by rw [div_le_one (sq_pos_of_pos (stageK_pos P))]; exact one_le_pow₀ hK1
      have hrew : (fltSigmaQ P / η) * ((2 - 0) / fltR0 P) = 2 * (fltSigmaQ P / fltR0 P) * (1 / η) := by ring
      rw [hrew, hσr]
      have h2K2 : 2 * (1 / (P.K : ℝ) ^ 2) ≤ 2 := by
        linarith only [mul_le_mul_of_nonneg_left hK2 (by norm_num : (0 : ℝ) ≤ 2)]
      have h1 : 2 * (1 / (P.K : ℝ) ^ 2) * (1 / η) ≤ 2 * (fltOmega * (nj : ℝ) / P.L ^ 2) :=
        mul_le_mul h2K2 hinv_η (by positivity) (by positivity)
      have h2 : 2 * (fltOmega * (nj : ℝ) / P.L ^ 2) ≤ (nj : ℝ) * P.L := by
        rw [show 2 * (fltOmega * (nj : ℝ) / P.L ^ 2) = (2 * fltOmega / P.L ^ 2) * (nj : ℝ) by ring]
        have h3 : 2 * fltOmega / P.L ^ 2 ≤ P.L := by
          rw [div_le_iff₀ (sq_pos_of_pos hL0)]
          have hL3 : 1 ≤ P.L ^ 3 := one_le_pow₀ hL1
          have hω : 2 * fltOmega ≤ 1 := by unfold fltOmega; norm_num
          linarith only [hL3, hω, show P.L * P.L ^ 2 = P.L ^ 3 by ring]
        exact le_trans (mul_le_mul_of_nonneg_right h3 (Nat.cast_nonneg nj)) (le_of_eq (mul_comm P.L (nj : ℝ)))
      linarith only [h1, h2]
    have ht2 : ((fltMp P : ℝ) / η) * (fltBstar + 2 - fltR0 P) ≤ (nj : ℝ) * P.L := by
      have hrew : ((fltMp P : ℝ) / η) * (fltBstar + 2 - fltR0 P) = (fltMp P : ℝ) * (fltBstar + 2 - fltR0 P) * (1 / η) := by ring
      rw [hrew]
      have h1 : (fltMp P : ℝ) * (fltBstar + 2 - fltR0 P) * (1 / η) ≤
          (4 * P.L) * (fltBstar + 2) * (fltOmega * (nj : ℝ) / P.L ^ 2) :=
        mul_le_mul (mul_le_mul hmp_le (by linarith only [hr0_pos]) (by linarith only [fltR0_le_one P, hB0]) (by positivity))
          hinv_η (by positivity) (by positivity)
      have h2 : (4 * P.L) * (fltBstar + 2) * (fltOmega * (nj : ℝ) / P.L ^ 2) =
          (4 * (fltBstar + 2) * fltOmega / P.L) * (nj : ℝ) := by
        rw [show P.L ^ 2 = P.L * P.L by ring]; field_simp [hL0.ne']
      have h3 : 4 * (fltBstar + 2) * fltOmega / P.L ≤ P.L := by
        rw [div_le_iff₀ hL0]
        have hL2 : 1 ≤ P.L ^ 2 := one_le_pow₀ hL1
        have hc : 4 * (fltBstar + 2) * fltOmega ≤ 1 := by unfold fltBstar fltOmega; norm_num
        linarith only [hL2, hc, show P.L * P.L = P.L ^ 2 by ring]
      rw [h2] at h1
      exact le_trans h1 (le_trans (mul_le_mul_of_nonneg_right h3 (Nat.cast_nonneg nj)) (le_of_eq (mul_comm P.L (nj : ℝ))))
    have hsum12 : (fltSigmaQ P / η) * ((2 - 0) / fltR0 P) + ((fltMp P : ℝ) / η) * (fltBstar + 2 - fltR0 P) ≤ 2 * ((nj : ℝ) * P.L) := by
      linarith only [ht1, ht2]
    have hmul := mul_le_mul_of_nonneg_left hsum12 hh0.le
    linarith only [hmul, show P.h * (2 * ((nj : ℝ) * P.L)) = 2 * (nj : ℝ) * P.h * P.L by ring]
  have hfin := hLyap_ind nj le_rfl
  have hΨ_end_nn : 0 ≤ ∫ τ, Ψ_cost ((iterKernel Ks nj).output s₀ τ) ∂canMeasure ((iterKernel Ks nj).toBM s₀) f :=
    integral_nonneg fun _ => hΨ_nn _
  linarith [hfin, hΨ0_le, hΨ_end_nn, mul_pos (mul_pos (Nat.cast_pos.mpr (fltSteps_pos P j)) hh0) hL0]

/-- **Single-Level Projected SMD Specification (`filterLevelPadKernel_spec`, `main.tex` lines 1836–1925)**:
For universal constant `C₀_lvl ≥ 10^{14}`, on ANY `GoodFrame + GoodRef + FltInValid`, and EVERY level `j ≤ fltJ1 P`:
1. **Pointwise bound**: `‖v_j‖ ≤ fltBstar + fltMa`,
2. **Precision**: `E[‖v_j - v‖²] ≤ 2^{-j}`,
3. **Expected active cost**: `E[activeCost] ≤ 40 * (fltSteps P j) * h * L`. -/
theorem filterLevelPadKernel_spec :
    ∃ C₀_lvl : ℝ, (10 : ℝ) ^ (14 : ℕ) ≤ C₀_lvl ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_lvl ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ},
            GoodFrame P f c m A →
            ∀ {f_r : ℝ}, GoodRef P f m A f_r → |f_r| ≤ 3 →
            ∀ {u a : EuclideanSpace ℝ (Fin d)}, IsUnitOrZero u → ‖a‖ ≤ fltMa →
            ∀ {j : ℕ}, j ≤ fltJ1 P →
              let inp : FltIn d := (m, A, f_r, u, a)
              let μ := canMeasure ((filterLevelPadKernel P).toBM (inp, j)) f
              let v := fltExactV P f m A f_r u a
              (∀ τ, ‖(filterLevelPadKernel P).output (inp, j) τ‖ ≤ fltBstar + fltMa) ∧
              (∫ τ, ‖(filterLevelPadKernel P).output (inp, j) τ - v‖ ^ 2 ∂μ ≤ ((2 : ℝ)⁻¹) ^ j) ∧
              (∫ τ, (filterLevelPadKernel P).activeCost (inp, j) f τ ∂μ ≤
                40 * (fltSteps P j : ℝ) * P.h * P.L) := by
  obtain ⟨C₀_rb, hC_rb5, hrb_all⟩ := fltRead_bounds_and_dualNorm
  obtain ⟨C₀_bc, hC_bc14, hbc_all⟩ := fltRead_bias_and_cost
  refine ⟨max C₀_rb C₀_bc, le_trans hC_bc14 (le_max_right _ _),
    fun {d} P hC₀ {f} hf {c m} {A} hgf {f_r} href hfr {u a} hu ha {j} hj_le => ?_⟩
  intro inp μ v
  have hC_rb : C₀_rb ≤ P.C₀ := le_trans (le_max_left _ _) hC₀
  have hC_bc : C₀_bc ≤ P.C₀ := le_trans (le_max_right _ _) hC₀
  have hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L := le_trans (le_trans hC_bc14 hC_bc) P.L_ge_C0
  have hh0 := P.h_pos; have hh1 := P.h_le_cent; have hG0 := P.hG0; have hG1 := P.hG1
  have hF0_le : scaledF P f m A (1 / 2) 0 ≤ radMin f P.G + P.h := by
    have h1 := convex_lip_stdGauss_scale_le (radExt_convexOn hf hG0 hG1)
      (fun x y => radExt_lipschitz hf hG0 hG1 x y) m A (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
    have hsc : scaledF P f m A (1 / 2) 0 = ∫ w, radExt f P.G (m + matApply A ((1 / 2 : ℝ) • w)) ∂stdGauss d := by
      unfold scaledF; simp
    rw [hsc]; exact le_trans h1 hgf.mean_le
  have hP0_lt1 : scaledP P m A (1 / 2) 0 < 1 := by
    have h1 := integral_mono (scaledP_integrable P m A (1 / 2) 0)
      ((scaledF_integrable P hf m A (1 / 2) 0).sub (integrable_const (radMin f P.G)))
      fun w => by
        dsimp only [Pi.sub_apply]
        linarith [radMin_add_penalty_le_radExt hf hG0 hG1 (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w))]
    change ∫ w, radPenalty P.G (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w)) ∂stdGauss d ≤
      ∫ w, (radExt f P.G (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w)) - radMin f P.G) ∂stdGauss d at h1
    rw [integral_sub (scaledF_integrable P hf m A (1 / 2) 0) (integrable_const (radMin f P.G)),
      integral_const, probReal_univ, one_smul] at h1
    change scaledP P m A (1 / 2) 0 ≤ scaledF P f m A (1 / 2) 0 - radMin f P.G at h1
    linarith
  have h0_dom : (0 : EuclideanSpace ℝ (Fin d)) ∈ filterDom P m A := ⟨by rw [norm_zero]; exact Nat.cast_nonneg _, hP0_lt1.le⟩
  have hpsi0 : |filterPsi P f m A f_r 0| ≤ 1 / 4 := by
    unfold filterPsi; rw [abs_div, abs_of_pos hh0, div_le_iff₀ hh0, abs_sub_comm]
    unfold GoodRef at href; linarith [href]
  have ⟨_, _, hv_lt4000, _, _, _, _⟩ := fltExact_properties P hf m A f_r hu ha h0_dom hpsi0
  let Ks := filterLevelStepKernel P
  let s₀ := filterLevelInit P (inp, j)
  let nj := fltSteps P j
  let nMax := fltSteps P (fltJ1 P)
  have hnj_le : nj ≤ nMax := fltSteps_mono P hj_le
  have ⟨hS0, hS_pres, hnoop, _, hout_bd⟩ :=
    filterLevel_inv_and_prefix P hL14 hf hgf hfr hu ha hP0_lt1
      (fun hx hxb W b => (hrb_all P hC_rb hf hgf hfr hu ha hx hxb W b).2.2.2.2.1) hj_le
  have htoBM : (filterLevelPadKernel P).toBM (inp, j) = (iterKernel Ks nMax).toBM s₀ := by
    unfold filterLevelPadKernel; rw [HaltingKernel.toBM_mapOut, HaltingKernel.toBM_comapIn]
  -- Reduce precision & cost expectations from `nMax` down to `nj`:
  have hprec_eq_nj :
      ∫ τ, ‖(filterLevelPadKernel P).output (inp, j) τ - v‖ ^ 2 ∂μ =
      ∫ τ, ‖filterLevelOut ((iterKernel Ks nj).output s₀ τ) - v‖ ^ 2 ∂canMeasure ((iterKernel Ks nj).toBM s₀) f := by
    let ψ : FltRunState d → ℝ := fun st => min ((fltBstar + fltMa + 4000) ^ 2) (‖filterLevelOut st - v‖ ^ 2)
    have hψ_m : Measurable ψ := measurable_const.min ((measurable_filterLevelOut.sub measurable_const).norm.pow_const 2)
    have hψ_bd : ∀ st, |ψ st| ≤ (fltBstar + fltMa + 4000) ^ 2 := fun st => by
      dsimp [ψ]; rw [abs_of_nonneg (le_min (by unfold fltBstar fltMa; positivity) (sq_nonneg _))]; exact min_le_left _ _
    have hψ_inv : ∀ k, nj ≤ k → k < nMax → ∀ st ∈ fltRunInv P inp j k, ∀ τ, ψ (Ks.output st τ) = ψ st :=
      fun k hkn _ st hst τ => by rw [(hnoop k hkn st hst τ).1]
    have hpre := iterKernel_integral_prefix_invariant Ks hf (fltRunInv P inp j) hS_pres (nMax := nMax)
      hψ_m hψ_bd hψ_inv s₀ hS0 (nMax - nj) (by omega)
    rw [show nj + (nMax - nj) = nMax by omega] at hpre
    have hagree : ∀ (k : ℕ) (τ : Transcript d (1 * k)),
        ψ ((iterKernel Ks k).output s₀ τ) = ‖filterLevelOut ((iterKernel Ks k).output s₀ τ) - v‖ ^ 2 := fun k τ => by
      have hst := iterKernel_preserves_indexed Ks (fltRunInv P inp j) hS_pres k s₀ hS0 τ
      have hn : ‖filterLevelOut ((iterKernel Ks k).output s₀ τ)‖ ≤ fltBstar + fltMa := by
        unfold filterLevelOut; rw [hst.1]
        have hau : ‖projU u a‖ ≤ fltMa := le_trans (norm_projU_le hu a) ha
        split_ifs with hal
        · have hball := hst.2.2.2.2.1 hal
          have hpp : ‖projPerp u ((iterKernel Ks k).output s₀ τ).2.2.2.1.1‖ ≤ fltBstar := by
            unfold fltNormSq at hball
            change ‖projPerp u (((iterKernel Ks k).output s₀ τ).2.2.2.1.1 - 0)‖ ^ 2 +
              fltRhoU P * ‖projU u (((iterKernel Ks k).output s₀ τ).2.2.2.1.1 - 0)‖ ^ 2 +
              (((iterKernel Ks k).output s₀ τ).2.2.2.1.2.1 - fltR0 P) ^ 2 +
              fltSigmaQ P * (((iterKernel Ks k).output s₀ τ).2.2.2.1.2.2 - 0) ^ 2 ≤ fltBstar ^ 2 at hball
            simp only [sub_zero] at hball
            have hsq : ‖projPerp u ((iterKernel Ks k).output s₀ τ).2.2.2.1.1‖ ^ 2 ≤ fltBstar ^ 2 := by
              linarith [mul_nonneg (fltRhoU_pos P).le (sq_nonneg ‖projU u ((iterKernel Ks k).output s₀ τ).2.2.2.1.1‖),
                sq_nonneg (((iterKernel Ks k).output s₀ τ).2.2.2.1.2.1 - fltR0 P),
                mul_nonneg (fltSigmaQ_pos P).le (sq_nonneg ((iterKernel Ks k).output s₀ τ).2.2.2.1.2.2)]
            have h1 := Real.sqrt_le_sqrt hsq
            rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (by unfold fltBstar; positivity)] at h1
          exact le_trans (norm_add_le _ _) (add_le_add hpp hau)
        · linarith [show (0 : ℝ) ≤ fltBstar by unfold fltBstar; positivity]
      dsimp [ψ]; exact min_eq_right (pow_le_pow_left₀ (norm_nonneg _) (le_trans (norm_sub_le _ _) (by linarith)) 2)
    have hL : ∫ τ, ‖(filterLevelPadKernel P).output (inp, j) τ - v‖ ^ 2 ∂μ =
        ∫ τ, ψ ((iterKernel Ks nMax).output s₀ τ) ∂canMeasure ((iterKernel Ks nMax).toBM s₀) f := by
      rw [show μ = canMeasure ((iterKernel Ks nMax).toBM s₀) f from by dsimp [μ]; rw [htoBM]]
      refine integral_congr_ae (Filter.Eventually.of_forall fun τ => ?_)
      dsimp only
      unfold filterLevelPadKernel
      rw [HaltingKernel.output_mapOut, HaltingKernel.output_comapIn, ← hagree nMax τ]
    rw [hL, hpre]
    exact integral_congr_ae (Filter.Eventually.of_forall fun τ => hagree nj τ)
  have hcost_eq_nj :
      ∫ τ, (filterLevelPadKernel P).activeCost (inp, j) f τ ∂μ =
      ∫ τ, (iterKernel Ks nj).activeCost s₀ f τ ∂canMeasure ((iterKernel Ks nj).toBM s₀) f := by
    have hpad_c : ∀ r : ℕ,
        ∫ τ, (iterKernel Ks (nj + r)).activeCost s₀ f τ ∂canMeasure ((iterKernel Ks (nj + r)).toBM s₀) f =
        ∫ τ, (iterKernel Ks nj).activeCost s₀ f τ ∂canMeasure ((iterKernel Ks nj).toBM s₀) f := by
      intro r; induction r with
      | zero => rfl
      | succ r ihr =>
          change ∫ τ, ((iterKernel Ks (nj + r)).comp Ks).activeCost s₀ f τ
            ∂canMeasure (((iterKernel Ks (nj + r)).comp Ks).toBM s₀) f = _
          rw [HaltingKernel.expected_activeCost_comp (iterKernel Ks (nj + r)) Ks s₀ hf]
          have h0 : ∀ τ₁, ∫ τ₂, Ks.activeCost ((iterKernel Ks (nj + r)).output s₀ τ₁) f τ₂
              ∂canMeasure (Ks.toBM ((iterKernel Ks (nj + r)).output s₀ τ₁)) f = 0 := fun τ₁ => by
            have hst := iterKernel_preserves_indexed Ks (fltRunInv P inp j) hS_pres (nj + r) s₀ hS0 τ₁
            have hc0 : ∀ τ₂, Ks.activeCost ((iterKernel Ks (nj + r)).output s₀ τ₁) f τ₂ = 0 :=
              fun τ₂ => (hnoop (nj + r) (Nat.le_add_right nj r) _ hst τ₂).2
            simp_rw [hc0, integral_zero]
          simp_rw [h0, integral_zero, add_zero]; exact ihr
    rw [show μ = canMeasure ((iterKernel Ks nMax).toBM s₀) f from by dsimp [μ]; rw [htoBM]]
    have hc_eq : ∀ τ, (filterLevelPadKernel P).activeCost (inp, j) f τ = (iterKernel Ks nMax).activeCost s₀ f τ := fun τ => by
      unfold filterLevelPadKernel; rw [HaltingKernel.activeCost_mapOut, HaltingKernel.activeCost_comapIn]
    simp_rw [hc_eq]
    have := hpad_c (nMax - nj); rwa [show nj + (nMax - nj) = nMax by omega] at this
  refine ⟨hout_bd, ?_, ?_⟩
  · rw [hprec_eq_nj]
    exact filterLevel_precision_bound P hL14 hf hgf href hfr hu ha hP0_lt1 h0_dom hpsi0
      (fun hx hxb W b => ⟨(hrb_all P hC_rb hf hgf hfr hu ha hx hxb W b).2.1,
        (hrb_all P hC_rb hf hgf hfr hu ha hx hxb W b).2.2.2.2.1⟩)
      (fun hx hxb => (hbc_all P hC_bc hf hgf href hfr hu ha hx hxb).2.2.1) hj_le
  · rw [hcost_eq_nj]
    exact filterLevel_cost_bound P hL14 hf hgf href hfr hu ha hP0_lt1 hpsi0
      (fun hx hxb W b =>
        let r := hrb_all P hC_rb hf hgf hfr hu ha hx hxb W b
        ⟨r.1, r.2.1, r.2.2.2.2.1, r.2.2.2.2.2.1, r.2.2.2.2.2.2⟩)
      (fun hx hxb =>
        let b := hbc_all P hC_bc hf hgf href hfr hu ha hx hxb
        ⟨le_trans b.1 (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right (by norm_num) (Real.exp_pos _).le) hh0.le),
          b.2.1, b.2.2.2⟩) hj_le

end FilterLevelSMD

/-! ### Part 3: Section 8.3 — Randomized Telescoping Levels & Master Filter Specification (`eq:estimate`) -/

section FilterTelescoping

variable {d : ℕ}

/-- Projection onto the Euclidean ball of radius `R` (`R > 0`). -/
noncomputable def radBallProj (R : ℝ) (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  if ‖x‖ ≤ R then x else (R / ‖x‖) • x

lemma continuous_radBallProj {R : ℝ} (hR : 0 < R) : Continuous (radBallProj (d := d) R) := by
  have heq : radBallProj (d := d) R = fun x => (min 1 (R / max R ‖x‖)) • x := funext fun x => by
    unfold radBallProj
    by_cases hx : ‖x‖ ≤ R
    · simp only [hx, ↓reduceIte, max_eq_left hx, div_self hR.ne', min_self, one_smul]
    · push Not at hx
      have hx0 : 0 < ‖x‖ := lt_trans hR hx
      have hdiv : R / ‖x‖ ≤ 1 := (div_le_one hx0).mpr hx.le
      simp only [not_le.mpr hx, ↓reduceIte, max_eq_right hx.le, min_eq_right hdiv]
  rw [heq]
  have hmax_ne : ∀ x : EuclideanSpace ℝ (Fin d), max R ‖x‖ ≠ 0 := fun x => (lt_of_lt_of_le hR (le_max_left _ _)).ne'
  exact (continuous_const.min (continuous_const.div (continuous_const.max continuous_norm) hmax_ne)).smul continuous_id

lemma norm_radBallProj_le {R : ℝ} (hR : 0 ≤ R) (x : EuclideanSpace ℝ (Fin d)) :
    ‖radBallProj R x‖ ≤ R := by
  unfold radBallProj
  split_ifs with hx
  · exact hx
  · push Not at hx
    have hx0 : 0 < ‖x‖ := lt_of_le_of_lt hR hx
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg hR hx0.le), div_mul_cancel₀ _ hx0.ne']

lemma radBallProj_nonexp {R : ℝ} (hR : 0 < R) {v : EuclideanSpace ℝ (Fin d)} (hv : ‖v‖ ≤ R)
    (x : EuclideanSpace ℝ (Fin d)) : ‖radBallProj R x - v‖ ≤ ‖x - v‖ := by
  unfold radBallProj
  split_ifs with hx
  · exact le_rfl
  · push Not at hx
    have hx0 : 0 < ‖x‖ := lt_trans hR hx
    set t := R / ‖x‖
    have ht0 : 0 < t := div_pos hR hx0
    have ht1 : t < 1 := (div_lt_one hx0).mpr hx
    have hsq : ‖t • x - v‖ ^ 2 ≤ ‖x - v‖ ^ 2 := by
      rw [norm_sub_sq_real, norm_sub_sq_real, norm_smul, Real.norm_eq_abs, abs_of_pos ht0,
        real_inner_smul_left, mul_pow]
      have hin : inner ℝ x v ≤ t * ‖x‖ ^ 2 := by
        calc inner ℝ x v ≤ ‖x‖ * ‖v‖ := real_inner_le_norm x v
          _ ≤ ‖x‖ * R := mul_le_mul_of_nonneg_left hv hx0.le
          _ = t * ‖x‖ ^ 2 := by dsimp [t]; field_simp [hx0.ne']
      have hdiff : ‖x‖ ^ 2 - 2 * inner ℝ x v + ‖v‖ ^ 2 - (t ^ 2 * ‖x‖ ^ 2 - 2 * (t * inner ℝ x v) + ‖v‖ ^ 2) =
          (1 - t) * ((1 + t) * ‖x‖ ^ 2 - 2 * inner ℝ x v) := by ring
      have hnn : 0 ≤ (1 - t) * ((1 + t) * ‖x‖ ^ 2 - 2 * inner ℝ x v) :=
        mul_nonneg (by linarith) (by nlinarith [sq_nonneg ‖x‖, hin, ht1])
      linarith
    have := Real.sqrt_le_sqrt hsq
    rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (norm_nonneg _)] at this

lemma norm_radBallProj_5000_sub_le {v : EuclideanSpace ℝ (Fin d)} (hv : ‖v‖ ≤ 4000)
    (x : EuclideanSpace ℝ (Fin d)) :
    ‖radBallProj 5000 x - x‖ ≤ ‖x - v‖ ^ 2 / 1000 := by
  unfold radBallProj
  split_ifs with hx
  · rw [sub_self, norm_zero]; positivity
  · push Not at hx
    have hx0 : 0 < ‖x‖ := by linarith
    have hrew : (5000 / ‖x‖) • x - x = (5000 / ‖x‖ - 1) • x := by module
    rw [hrew, norm_smul, Real.norm_eq_abs]
    have hneg : 5000 / ‖x‖ - 1 ≤ 0 := by rw [sub_nonpos, div_le_one hx0]; exact hx.le
    rw [abs_of_nonpos hneg]
    have hLHS : -(5000 / ‖x‖ - 1) * ‖x‖ = ‖x‖ - 5000 := by field_simp [hx0.ne']; ring
    rw [hLHS]
    have htri : ‖x‖ - 4000 ≤ ‖x - v‖ := by linarith [norm_sub_norm_le x v]
    have ha : 0 ≤ ‖x‖ - 5000 := by linarith
    have hsq : (‖x‖ - 5000 + 1000) ^ 2 ≤ ‖x - v‖ ^ 2 :=
      pow_le_pow_left₀ (by linarith) (by linarith) 2
    nlinarith [sq_nonneg (‖x‖ - 5000)]

/-- Number of randomized levels `m_lvl = j₁ - j₀ = j₀ + 2 ≥ 2`. -/
noncomputable def fltNumLevels (P : StageParams d) : ℕ :=
  fltJ1 P - fltJ0 P

lemma fltNumLevels_eq (P : StageParams d) : fltNumLevels P = fltJ0 P + 2 := by
  unfold fltNumLevels fltJ1; omega

lemma fltNumLevels_ge_two (P : StageParams d) : 2 ≤ fltNumLevels P := by
  rw [fltNumLevels_eq]; omega

/-- Exact geometric level probability `p_k` for `1 ≤ k ≤ m` (`m ≥ 1`):
`2^{-k}` for `1 ≤ k < m`, and `2^{-(m - 1)}` for `k = m`. -/
noncomputable def levelProb (m k : ℕ) : ℝ :=
  if k < m then ((2 : ℝ)⁻¹) ^ k else ((2 : ℝ)⁻¹) ^ (m - 1)

lemma levelProb_pos (m k : ℕ) : 0 < levelProb m k := by
  unfold levelProb; split_ifs <;> positivity

lemma levelProb_ge_pow_inv (m k : ℕ) (hk : k ≤ m) : ((2 : ℝ)⁻¹) ^ k ≤ levelProb m k := by
  unfold levelProb; split_ifs with hlt
  · exact le_rfl
  · have hkeq : k = m := by omega
    subst hkeq
    cases k with
    | zero => simp
    | succ r =>
        rw [Nat.add_sub_cancel, pow_succ]
        nlinarith [pow_nonneg (by norm_num : (0 : ℝ) ≤ 2⁻¹) r]

lemma levelProb_le_two_pow_inv (m k : ℕ) (hk : k ≤ m) : levelProb m k ≤ 2 * ((2 : ℝ)⁻¹) ^ k := by
  unfold levelProb; split_ifs with hlt
  · linarith [pow_nonneg (by norm_num : (0 : ℝ) ≤ 2⁻¹) k]
  · have hkeq : k = m := by omega
    subst hkeq
    cases k with
    | zero => norm_num
    | succ r => rw [Nat.add_sub_cancel, pow_succ]; ring_nf; exact le_rfl

/-- Map continuous `u ∈ [0, 1]` to `k ∈ {1, ..., m}` with exact law `levelProb m` under `unif01`. -/
noncomputable def unifToGeomLevel : ℕ → ℝ → ℕ
  | 0, _ => 1
  | 1, _ => 1
  | m + 2, u => if ((2 : ℝ)⁻¹) ^ (m + 1) ≤ u then unifToGeomLevel (m + 1) u else m + 2

lemma measurable_unifToGeomLevel (m : ℕ) : Measurable (unifToGeomLevel m) := by
  induction m with
  | zero => exact measurable_const
  | succ m ihm =>
      cases m with
      | zero => exact measurable_const
      | succ r =>
          show Measurable (fun u : ℝ => if ((2 : ℝ)⁻¹) ^ (r + 1) ≤ u then unifToGeomLevel (r + 1) u else r + 2)
          exact Measurable.ite (measurableSet_le measurable_const measurable_id) ihm measurable_const

lemma unifToGeomLevel_bounds : ∀ (m : ℕ), 1 ≤ m → ∀ u : ℝ, 1 ≤ unifToGeomLevel m u ∧ unifToGeomLevel m u ≤ m
  | 0, h, _ => by omega
  | 1, _, _ => ⟨le_rfl, le_rfl⟩
  | m + 2, _, u => by
      unfold unifToGeomLevel
      split_ifs
      · have ⟨h1, h2⟩ := unifToGeomLevel_bounds (m + 1) (by omega) u; exact ⟨h1, by omega⟩
      · exact ⟨by omega, le_rfl⟩

/-- Exact expectation identity: `∫ u, φ (unifToGeomLevel m u) ∂unif01 = ∑_{k=1}^m levelProb m k * φ k`. -/
lemma integral_unif01_unifToGeomLevel : ∀ (m : ℕ), 1 ≤ m → ∀ (φ : ℕ → ℝ),
    ∫ u, φ (unifToGeomLevel m u) ∂unif01 = ∑ k ∈ Finset.Icc 1 m, levelProb m k * φ k := by
  intro m hm
  obtain ⟨n, rfl⟩ : ∃ n, m = n + 1 := ⟨m - 1, by omega⟩
  induction n with
  | zero =>
      intro φ
      have h1 : ∀ u, φ (unifToGeomLevel 1 u) = φ 1 := fun _ => rfl
      simp_rw [h1, integral_const, probReal_univ, one_smul]
      simp [levelProb]
  | succ n ihn =>
      intro φ
      let a : ℝ := ((2 : ℝ)⁻¹) ^ (n + 1)
      have ha0 : 0 < a := by dsimp [a]; positivity
      have ha1 : a ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
      have hpt : ∀ u : ℝ, φ (unifToGeomLevel (n + 2) u) =
          φ (unifToGeomLevel (n + 1) u) + (Set.Iio a).indicator (fun _ => φ (n + 2) - φ (n + 1)) u := fun u => by
        by_cases hu : a ≤ u
        · have hni : u ∉ Set.Iio a := not_lt.mpr hu
          have hge : ((2 : ℝ)⁻¹) ^ (n + 1) ≤ u := hu
          rw [Set.indicator_of_notMem hni, add_zero]
          change φ (if ((2 : ℝ)⁻¹) ^ (n + 1) ≤ u then unifToGeomLevel (n + 1) u else n + 2) = _
          simp only [hge, ↓reduceIte]
        · push Not at hu
          have hmem : u ∈ Set.Iio a := hu
          have hnot_n : ¬(((2 : ℝ)⁻¹) ^ (n + 1) ≤ u) := not_le.mpr hu
          have hprev : unifToGeomLevel (n + 1) u = n + 1 := by
            cases n with
            | zero => rfl
            | succ r =>
                have hlt : a < ((2 : ℝ)⁻¹) ^ (r + 1) := by
                  dsimp [a]; rw [pow_succ]; nlinarith [pow_pos (by norm_num : (0 : ℝ) < 2⁻¹) (r + 1)]
                have hnot : ¬(((2 : ℝ)⁻¹) ^ (r + 1) ≤ u) := not_le.mpr (lt_trans hu hlt)
                change (if ((2 : ℝ)⁻¹) ^ (r + 1) ≤ u then unifToGeomLevel (r + 1) u else r + 2) = r + 2
                simp only [hnot, ↓reduceIte]
          rw [Set.indicator_of_mem hmem, hprev]
          change φ (if ((2 : ℝ)⁻¹) ^ (n + 1) ≤ u then unifToGeomLevel (n + 1) u else n + 2) = _
          simp only [hnot_n, ↓reduceIte]; ring
      have hB : ∃ M : ℝ, ∀ k ∈ Finset.Icc 1 (n + 1), |φ k| ≤ M :=
        ⟨∑ k ∈ Finset.Icc 1 (n + 1), |φ k|, fun k hk =>
          Finset.single_le_sum (f := fun k => |φ k|) (fun _ _ => abs_nonneg _) hk⟩
      obtain ⟨M, hM⟩ := hB
      have hint1 : Integrable (fun u => φ (unifToGeomLevel (n + 1) u)) unif01 :=
        Integrable.of_bound ((Measurable.of_discrete (f := φ)).comp (measurable_unifToGeomLevel (n + 1))).aestronglyMeasurable
          M (Filter.Eventually.of_forall fun u => by
            have ⟨h1, h2⟩ := unifToGeomLevel_bounds (n + 1) (by omega) u
            rw [Real.norm_eq_abs]; exact hM _ (Finset.mem_Icc.mpr ⟨h1, h2⟩))
      have hint2 : Integrable ((Set.Iio a).indicator (fun _ => φ (n + 2) - φ (n + 1))) unif01 :=
        (integrable_const _).indicator measurableSet_Iio
      simp_rw [hpt]
      rw [integral_add hint1 hint2, ihn (by omega) φ, integral_indicator_const _ measurableSet_Iio, smul_eq_mul]
      have hmeas_a : (unif01 (Set.Iio a)).toReal = a := by
        unfold unif01
        rw [Measure.restrict_apply measurableSet_Iio]
        have hinter : Set.Iio a ∩ Set.Icc (0 : ℝ) 1 = Set.Ico 0 a := by
          ext x; simp only [Set.mem_inter_iff, Set.mem_Iio, Set.mem_Icc, Set.mem_Ico]
          constructor
          · rintro ⟨hx1, hx2, _⟩; exact ⟨hx2, hx1⟩
          · rintro ⟨hx1, hx2⟩; exact ⟨hx2, hx1, le_trans hx2.le ha1⟩
        rw [hinter, Real.volume_Ico, sub_zero, ENNReal.toReal_ofReal ha0.le]
      rw [show unif01.real (Set.Iio a) = a from hmeas_a]
      have hIcc1 : Finset.Icc 1 (n + 2) = insert (n + 2) (Finset.Icc 1 (n + 1)) := by
        ext k; simp only [Finset.mem_Icc, Finset.mem_insert]; omega
      have hIcc2 : Finset.Icc 1 (n + 1) = insert (n + 1) (Finset.Icc 1 n) := by
        ext k; simp only [Finset.mem_Icc, Finset.mem_insert]; omega
      rw [hIcc1, Finset.sum_insert (by simp), hIcc2, Finset.sum_insert (by simp), Finset.sum_insert (by simp)]
      have hcongr : ∑ k ∈ Finset.Icc 1 n, levelProb (n + 1) k * φ k =
          ∑ k ∈ Finset.Icc 1 n, levelProb (n + 2) k * φ k := by
        refine Finset.sum_congr rfl fun k hk => ?_
        have hkn := (Finset.mem_Icc.mp hk).2
        unfold levelProb; simp [show k < n + 1 by omega, show k < n + 2 by omega]
      rw [hcongr]
      have hp1 : levelProb (n + 1) (n + 1) = 2 * a := by
        unfold levelProb; simp only [lt_self_iff_false, ↓reduceIte, Nat.add_sub_cancel]
        dsimp [a]; rw [pow_succ]; ring
      have hp2 : levelProb (n + 2) (n + 1) = a := by unfold levelProb; simp [a]
      have hp3 : levelProb (n + 2) (n + 2) = a := by unfold levelProb; simp [a]
      rw [hp1, hp2, hp3]; ring

/-- 1-play level-drawing halting kernel `drawLevelKernel P : HaltingKernel d 1 (FltIn d) (FltIn d × ℕ)`:
plays the frame center `radProj P.G inp.1` (active cost `≤ 2 h` on `GoodFrame`) and reads the independent
uniform coin `c.2.1 0 ~ unif01` to draw `k ∈ {1, ..., fltNumLevels P}` with exact law `levelProb`. -/
noncomputable def drawLevelKernel (P : StageParams d) :
    HaltingKernel d 1 (FltIn d) (FltIn d × ℕ) where
  State := (FltIn d × ℕ) × Bool
  measState := inferInstance
  sm :=
    { act := fun s _ => radProj P.G s.1.1.1
      act_mem := fun _ _ => radProj_mem_unitBall P.hG0 P.hG1 _
      act_meas := continuous_radProj.measurable.comp
        (measurable_fst.comp (measurable_fst.comp (measurable_fst.comp measurable_fst)))
      next := fun s c _ => if s.2 = true then s else ((s.1.1, unifToGeomLevel (fltNumLevels P) (c.2.1 0)), true)
      next_meas := by
        have hdone : Measurable (fun p : ((FltIn d × ℕ) × Bool) × StepCoin d × Bool => p.1.2) :=
          measurable_snd.comp measurable_fst
        have hinp : Measurable (fun p : ((FltIn d × ℕ) × Bool) × StepCoin d × Bool => p.1.1.1) :=
          measurable_fst.comp (measurable_fst.comp measurable_fst)
        have hu : Measurable (fun p : ((FltIn d × ℕ) × Bool) × StepCoin d × Bool => p.2.1.2.1 0) :=
          (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_snd.comp (measurable_fst.comp measurable_snd)))
        exact Measurable.ite (hdone (measurableSet_singleton true)) measurable_fst
          ((hinp.prodMk ((measurable_unifToGeomLevel (fltNumLevels P)).comp hu)).prodMk measurable_const) }
  init := fun inp => ((inp, 1), false)
  init_meas := (measurable_id.prodMk measurable_const).prodMk measurable_const
  isDone := Prod.snd
  isDone_meas := measurable_snd
  isDone_absorbing := fun s c b h => by simp [h]
  done_at_N := fun inp τ => rfl
  out := Prod.fst
  out_meas := measurable_fst

lemma drawLevelKernel_integral (P : StageParams d) (inp : FltIn d)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f) (φ : ℕ → ℝ) :
    ∫ τ, φ ((drawLevelKernel P).output inp τ).2 ∂canMeasure ((drawLevelKernel P).toBM inp) f =
      ∑ k ∈ Finset.Icc 1 (fltNumLevels P), levelProb (fltNumLevels P) k * φ k := by
  have hout : ∀ τ : Transcript d 1, ((drawLevelKernel P).output inp τ).2 =
      unifToGeomLevel (fltNumLevels P) ((τ 0).1.2.1 0) := fun _ => rfl
  simp_rw [hout]
  have hB : ∃ M : ℝ, ∀ k ∈ Finset.Icc 1 (fltNumLevels P), |φ k| ≤ M :=
    ⟨∑ k ∈ Finset.Icc 1 (fltNumLevels P), |φ k|, fun k hk =>
      Finset.single_le_sum (f := fun k => |φ k|) (fun _ _ => abs_nonneg _) hk⟩
  obtain ⟨M, hM⟩ := hB
  have h1 := integral_canMeasure_one ((drawLevelKernel P).toBM inp) hf
    (g := fun c _ => φ (unifToGeomLevel (fltNumLevels P) (c.2.1 0)))
    (((Measurable.of_discrete (f := φ)).comp (measurable_unifToGeomLevel (fltNumLevels P))).comp
      ((measurable_pi_apply 0).comp (measurable_fst.comp (measurable_snd.comp measurable_fst))))
    (fun c _ => by
      have ⟨h1, h2⟩ := unifToGeomLevel_bounds (fltNumLevels P) (by have := fltNumLevels_ge_two P; omega) (c.2.1 0)
      exact hM _ (Finset.mem_Icc.mpr ⟨h1, h2⟩))
  rw [h1]
  have hsimp : ∀ c : StepCoin d,
      f (((drawLevelKernel P).toBM inp).choose 0 Fin.elim0 c) * φ (unifToGeomLevel (fltNumLevels P) (c.2.1 0)) +
        (1 - f (((drawLevelKernel P).toBM inp).choose 0 Fin.elim0 c)) * φ (unifToGeomLevel (fltNumLevels P) (c.2.1 0)) =
      φ (unifToGeomLevel (fltNumLevels P) (c.2.1 0)) := fun _ => by ring
  simp_rw [hsimp]
  have hmp := measurePreserving_stepCoin_unif0 d
  have hmap := MeasureTheory.integral_map (μ := stepCoinLaw d)
    hmp.measurable.aemeasurable (by
      rw [hmp.map_eq]
      exact ((Measurable.of_discrete (f := φ)).comp (measurable_unifToGeomLevel (fltNumLevels P))).aestronglyMeasurable)
  rw [hmp.map_eq] at hmap
  dsimp only [Function.comp_def] at hmap
  rw [← hmap]
  exact integral_unif01_unifToGeomLevel (fltNumLevels P) (by have := fltNumLevels_ge_two P; omega) φ

lemma drawLevelKernel_activeCost_le (P : StageParams d)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ} (hgf : GoodFrame P f c m A)
    {f_r : ℝ} {u a : EuclideanSpace ℝ (Fin d)} (τ : Transcript d 1) :
    (drawLevelKernel P).activeCost (m, A, f_r, u, a) f τ ≤ 2 * P.h := by
  unfold HaltingKernel.activeCost
  rw [Fin.sum_univ_one]
  change (if false = true then (0 : ℝ) else f (radProj P.G m) - ⨅ z : UnitBall d, f z.1) ≤ 2 * P.h
  simp only [Bool.false_eq_true, ↓reduceIte]
  have h1 := f_radProj_le_radExt hf P.hG0 P.hG1 m
  have h2 := le_trans (convex_lip_le_stdGauss_integral (radExt_convexOn hf P.hG0 P.hG1)
    (fun x y => radExt_lipschitz hf P.hG0 P.hG1 x y) m A) hgf.mean_le
  have h3 := (radMin_bounds hf P.hG0 P.hG1).2.2
  have h4 : radDelta P.G ≤ P.h := by unfold radDelta; linarith [P.h_ge_G_div_100, P.hG0]
  linarith

/-- Total play budget of the randomized-level filter kernel `filterKernel P`. -/
noncomputable def filterBudget (P : StageParams d) : ℕ :=
  ((1 + 1 * fltSteps P (fltJ1 P)) + 1 * fltSteps P (fltJ1 P)) + 1 * fltSteps P (fltJ1 P)

/-- **Randomized-Level Perspective Filter Kernel (`filterKernel P`, Section 8.3, `main.tex` lines 1927–1952)**:
1. Draw `k ∈ {1, ..., j₁ - j₀}` with exact law `levelProb` (`drawLevelKernel P`, 1 play).
2. Run 3 fresh independent `filterLevelPadKernel P` runs at levels `j₀`, `j₀ + k`, `j₀ + k - 1`.
3. Return `radBallProj 5000 (v₀ + (levelProb (fltNumLevels P) k)⁻¹ • (v_hi - v_lo))`. -/
noncomputable def filterKernel (P : StageParams d) :
    HaltingKernel d (filterBudget P) (FltIn d) (EuclideanSpace ℝ (Fin d)) :=
  let K_draw := drawLevelKernel P
  let K_0 : HaltingKernel d (1 * fltSteps P (fltJ1 P)) (FltIn d × ℕ) ((FltIn d × ℕ) × EuclideanSpace ℝ (Fin d)) :=
    ((filterLevelPadKernel P).comapIn (fun p : FltIn d × ℕ => (p.1, fltJ0 P))
      (measurable_fst.prodMk measurable_const)).withInput
  let K_hi : HaltingKernel d (1 * fltSteps P (fltJ1 P))
      ((FltIn d × ℕ) × EuclideanSpace ℝ (Fin d))
      (((FltIn d × ℕ) × EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d)) :=
    ((filterLevelPadKernel P).comapIn (fun q : (FltIn d × ℕ) × EuclideanSpace ℝ (Fin d) => (q.1.1, fltJ0 P + q.1.2))
      ((measurable_fst.comp measurable_fst).prodMk
        ((Measurable.of_discrete (f := fun k => fltJ0 P + k)).comp (measurable_snd.comp measurable_fst)))).withInput
  let K_lo : HaltingKernel d (1 * fltSteps P (fltJ1 P))
      (((FltIn d × ℕ) × EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d))
      ((((FltIn d × ℕ) × EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d)) :=
    ((filterLevelPadKernel P).comapIn
      (fun r : ((FltIn d × ℕ) × EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) => (r.1.1.1, fltJ0 P + r.1.1.2 - 1))
      ((measurable_fst.comp (measurable_fst.comp measurable_fst)).prodMk
        ((Measurable.of_discrete (f := fun k => fltJ0 P + k - 1)).comp
          (measurable_snd.comp (measurable_fst.comp measurable_fst))))).withInput
  (((K_draw.comp K_0).comp K_hi).comp K_lo).mapOut
    (fun q => radBallProj 5000 (q.1.1.2 + (levelProb (fltNumLevels P) q.1.1.1.2)⁻¹ • (q.1.2 - q.2)))
    ((continuous_radBallProj (by norm_num)).measurable.comp
      ((measurable_snd.comp (measurable_fst.comp measurable_fst)).add
        (((Measurable.of_discrete (f := fun k => (levelProb (fltNumLevels P) k)⁻¹)).comp
          (measurable_snd.comp (measurable_fst.comp (measurable_fst.comp measurable_fst)))).smul
          ((measurable_snd.comp measurable_fst).sub measurable_snd))))

/-- Polynomial play-budget bound on `filterBudget P` (`main.tex` line 1951). -/
lemma filterBudget_poly_bound (P : StageParams d) (hL500 : 500000 ≤ P.L) :
    (filterBudget P : ℝ) ≤ (10 : ℝ) ^ (30 : ℕ) * ((d : ℝ) / P.G) ^ 4 * P.L ^ 150 := by
  have hd0 := P.d_pos; have hd1 := P.d_ge_one; have hL0 := P.L_pos; have hL1 := P.L_ge_one
  have hh0 := P.h_pos; have hG0 := P.hG0; have hG1 := P.hG1
  have ⟨_, h2j0, _⟩ := fltJ0_bounds P hL500
  have hK_le := stageK_le_two_sqrt_d_L6 P
  have h2j1 : (2 : ℝ) ^ fltJ1 P ≤ 64 * (d : ℝ) * P.L ^ 20 := by
    have h1 : (2 : ℝ) ^ fltJ1 P = 4 * ((2 : ℝ) ^ fltJ0 P) ^ 2 := by
      unfold fltJ1; rw [pow_add, mul_comm 2 (fltJ0 P), pow_mul]; ring
    have h2 : (2 : ℝ) ^ fltJ0 P ≤ 4 * Real.sqrt (d : ℝ) * P.L ^ 10 := by
      calc _ ≤ 2 * (P.K : ℝ) * P.L ^ 4 := h2j0
        _ ≤ 2 * (2 * Real.sqrt (d : ℝ) * P.L ^ 6) * P.L ^ 4 := by nlinarith [hK_le, show 0 ≤ P.L ^ 4 by positivity]
        _ = 4 * Real.sqrt (d : ℝ) * P.L ^ 10 := by ring
    have hsq := pow_le_pow_left₀ (by positivity) h2 2
    rw [mul_pow, mul_pow, Real.sq_sqrt hd0.le] at hsq
    rw [h1]; linarith [show 4 * (4 ^ 2 * (d : ℝ) * (P.L ^ 10) ^ 2) = 64 * (d : ℝ) * P.L ^ 20 by ring]
  have hVs_le : fltVs P ≤ 10000 * ((d : ℝ) / P.G) ^ 2 * P.L ^ 100 := by
    unfold fltVs
    have hR2 : P.R ^ 2 = (d : ℝ) := Real.sq_sqrt hd0.le
    have hdh : (d : ℝ) / P.h ≤ 100 * ((d : ℝ) / P.G) := by
      rw [div_le_iff₀ hh0]; have := P.h_ge_G_div_100; field_simp [hG0.ne'] at this ⊢; nlinarith
    have hsq := pow_le_pow_left₀ (by positivity) hdh 2
    rw [hR2, show (d : ℝ) * (d : ℝ) * P.L ^ 100 / P.h ^ 2 = ((d : ℝ) / P.h) ^ 2 * P.L ^ 100 by ring]
    have h1 := mul_le_mul_of_nonneg_right hsq (pow_nonneg hL0.le 100)
    linarith [show (100 * ((d : ℝ) / P.G)) ^ 2 * P.L ^ 100 = 10000 * ((d : ℝ) / P.G) ^ 2 * P.L ^ 100 by ring]
  have hnMax_le : (fltSteps P (fltJ1 P) : ℝ) ≤ (2 * 10 ^ 29 : ℝ) * ((d : ℝ) / P.G) ^ 4 * P.L ^ 150 := by
    have hrew : 2 * P.L ^ 2 / (fltOmega * fltEta P (fltJ1 P)) = (2 / fltOmega) * P.L ^ 6 * fltVs P * (2 : ℝ) ^ fltJ1 P := by
      unfold fltEta; rw [inv_pow]; field_simp [fltOmega_pos.ne', hL0.ne', (fltVs_pos P).ne']
    have hd_le : (d : ℝ) ≤ ((d : ℝ) / P.G) ^ 2 := by
      have hdG1 : 1 ≤ (d : ℝ) / P.G := by rw [one_le_div hG0]; linarith
      have hd_dG : (d : ℝ) ≤ (d : ℝ) / P.G := by rw [le_div_iff₀ hG0]; nlinarith
      nlinarith
    have hL26 : P.L ^ 126 ≤ P.L ^ 150 := pow_le_pow_right₀ hL1 (by norm_num)
    calc (fltSteps P (fltJ1 P) : ℝ) ≤ (2 / fltOmega) * P.L ^ 6 * fltVs P * (2 : ℝ) ^ fltJ1 P := by
          rw [← hrew]; exact fltSteps_le P (fltJ1 P)
      _ ≤ (2 / fltOmega) * P.L ^ 6 * (10000 * ((d : ℝ) / P.G) ^ 2 * P.L ^ 100) * (64 * (d : ℝ) * P.L ^ 20) := by
          have hω0 := fltOmega_pos
          exact mul_le_mul (mul_le_mul_of_nonneg_left hVs_le (by positivity)) h2j1 (by positivity) (by positivity)
      _ = (1280000 / fltOmega) * ((d : ℝ) * ((d : ℝ) / P.G) ^ 2) * P.L ^ 126 := by ring
      _ ≤ (2 * (10 : ℝ) ^ (29 : ℕ)) * ((d : ℝ) / P.G) ^ 4 * P.L ^ 150 := by
          have hc : 1280000 / fltOmega ≤ 2 * (10 : ℝ) ^ (29 : ℕ) := by unfold fltOmega; norm_num
          have hdd : (d : ℝ) * ((d : ℝ) / P.G) ^ 2 ≤ ((d : ℝ) / P.G) ^ 4 := by
            have := mul_le_mul_of_nonneg_right hd_le (sq_nonneg ((d : ℝ) / P.G))
            linarith [show ((d : ℝ) / P.G) ^ 2 * ((d : ℝ) / P.G) ^ 2 = ((d : ℝ) / P.G) ^ 4 by ring]
          exact mul_le_mul (mul_le_mul hc hdd (by positivity) (by positivity)) hL26 (by positivity) (by positivity)
  have h1 : (filterBudget P : ℝ) = 1 + 3 * (fltSteps P (fltJ1 P) : ℝ) := by
    unfold filterBudget; push_cast; ring
  have hbase : 1 ≤ ((d : ℝ) / P.G) ^ 4 * P.L ^ 150 := by
    have h1' : 1 ≤ (d : ℝ) / P.G := by rw [one_le_div hG0]; linarith
    have h2' : 1 ≤ ((d : ℝ) / P.G) ^ 4 := one_le_pow₀ h1'
    have h3' : 1 ≤ P.L ^ 150 := one_le_pow₀ hL1
    nlinarith
  rw [h1]; linarith

private abbrev FltRawOut (d : ℕ) :=
  (((FltIn d × ℕ) × EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d)

private noncomputable def fltK0 (P : StageParams d) :
    HaltingKernel d (1 * fltSteps P (fltJ1 P)) (FltIn d × ℕ) ((FltIn d × ℕ) × EuclideanSpace ℝ (Fin d)) :=
  ((filterLevelPadKernel P).comapIn (fun p : FltIn d × ℕ => (p.1, fltJ0 P))
    (measurable_fst.prodMk measurable_const)).withInput

private noncomputable def fltKhi (P : StageParams d) :
    HaltingKernel d (1 * fltSteps P (fltJ1 P))
      ((FltIn d × ℕ) × EuclideanSpace ℝ (Fin d))
      (((FltIn d × ℕ) × EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d)) :=
  ((filterLevelPadKernel P).comapIn (fun q : (FltIn d × ℕ) × EuclideanSpace ℝ (Fin d) => (q.1.1, fltJ0 P + q.1.2))
    ((measurable_fst.comp measurable_fst).prodMk
      ((Measurable.of_discrete (f := fun k => fltJ0 P + k)).comp (measurable_snd.comp measurable_fst)))).withInput

private noncomputable def fltKlo (P : StageParams d) :
    HaltingKernel d (1 * fltSteps P (fltJ1 P))
      (((FltIn d × ℕ) × EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d))
      (FltRawOut d) :=
  ((filterLevelPadKernel P).comapIn
    (fun r : ((FltIn d × ℕ) × EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) => (r.1.1.1, fltJ0 P + r.1.1.2 - 1))
    ((measurable_fst.comp (measurable_fst.comp measurable_fst)).prodMk
      ((Measurable.of_discrete (f := fun k => fltJ0 P + k - 1)).comp
        (measurable_snd.comp (measurable_fst.comp measurable_fst))))).withInput

private noncomputable def fltKraw (P : StageParams d) :
    HaltingKernel d (filterBudget P) (FltIn d) (FltRawOut d) :=
  (((drawLevelKernel P).comp (fltK0 P)).comp (fltKhi P)).comp (fltKlo P)

private noncomputable def fltRawEst (P : StageParams d) (q : FltRawOut d) : EuclideanSpace ℝ (Fin d) :=
  q.1.1.2 + (levelProb (fltNumLevels P) q.1.1.1.2)⁻¹ • (q.1.2 - q.2)

private lemma measurable_fltRawEst (P : StageParams d) : Measurable (fltRawEst P) :=
  (measurable_snd.comp (measurable_fst.comp measurable_fst)).add
    (((Measurable.of_discrete (f := fun k => (levelProb (fltNumLevels P) k)⁻¹)).comp
      (measurable_snd.comp (measurable_fst.comp (measurable_fst.comp measurable_fst)))).smul
      ((measurable_snd.comp measurable_fst).sub measurable_snd))

private noncomputable def fltMseK (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (inp : FltIn d) (v : EuclideanSpace ℝ (Fin d)) (k : ℕ) : ℝ :=
  ∫ τ0, ∫ τhi, ∫ τlo,
    ‖((filterLevelPadKernel P).output (inp, fltJ0 P) τ0 +
        (levelProb (fltNumLevels P) k)⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
          (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) - v‖ ^ 2
    ∂canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ0 P + k - 1)) f
    ∂canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ0 P + k)) f
    ∂canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ0 P)) f

private lemma filterKernel_h4fold (P : StageParams d)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f) (inp : FltIn d)
    (Φ : FltRawOut d → ℝ) (hΦ_m : Measurable Φ) {C : ℝ} (hΦ_bd : ∀ q, |Φ q| ≤ C) :
    ∫ τ, Φ ((fltKraw P).output inp τ) ∂canMeasure ((fltKraw P).toBM inp) f =
    ∫ τd, ∫ τ0, ∫ τhi, ∫ τlo,
      Φ (((((drawLevelKernel P).output inp τd),
          (filterLevelPadKernel P).output (((drawLevelKernel P).output inp τd).1, fltJ0 P) τ0),
          (filterLevelPadKernel P).output (((drawLevelKernel P).output inp τd).1, fltJ0 P + ((drawLevelKernel P).output inp τd).2) τhi),
          (filterLevelPadKernel P).output (((drawLevelKernel P).output inp τd).1, fltJ0 P + ((drawLevelKernel P).output inp τd).2 - 1) τlo)
      ∂canMeasure ((filterLevelPadKernel P).toBM (((drawLevelKernel P).output inp τd).1, fltJ0 P + ((drawLevelKernel P).output inp τd).2 - 1)) f
      ∂canMeasure ((filterLevelPadKernel P).toBM (((drawLevelKernel P).output inp τd).1, fltJ0 P + ((drawLevelKernel P).output inp τd).2)) f
      ∂canMeasure ((filterLevelPadKernel P).toBM (((drawLevelKernel P).output inp τd).1, fltJ0 P)) f
      ∂canMeasure ((drawLevelKernel P).toBM inp) f := by
  let K_draw := drawLevelKernel P; let K_0 := fltK0 P; let K_hi := fltKhi P; let K_lo := fltKlo P
  have hK0_out : ∀ p τ, K_0.output p τ = (p, (filterLevelPadKernel P).output (p.1, fltJ0 P) τ) := fun p τ => by
    dsimp [K_0, fltK0]; rw [HaltingKernel.output_withInput, HaltingKernel.output_comapIn]
  have hKhi_out : ∀ q τ, K_hi.output q τ = (q, (filterLevelPadKernel P).output (q.1.1, fltJ0 P + q.1.2) τ) := fun q τ => by
    dsimp [K_hi, fltKhi]; rw [HaltingKernel.output_withInput, HaltingKernel.output_comapIn]
  have hKlo_out : ∀ r τ, K_lo.output r τ = (r, (filterLevelPadKernel P).output (r.1.1.1, fltJ0 P + r.1.1.2 - 1) τ) := fun r τ => by
    dsimp [K_lo, fltKlo]; rw [HaltingKernel.output_withInput, HaltingKernel.output_comapIn]
  have hK0_bm : ∀ p, K_0.toBM p = (filterLevelPadKernel P).toBM (p.1, fltJ0 P) := fun p => by
    dsimp [K_0, fltK0]; rw [HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]
  have hKhi_bm : ∀ q, K_hi.toBM q = (filterLevelPadKernel P).toBM (q.1.1, fltJ0 P + q.1.2) := fun q => by
    dsimp [K_hi, fltKhi]; rw [HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]
  have hKlo_bm : ∀ r, K_lo.toBM r = (filterLevelPadKernel P).toBM (r.1.1.1, fltJ0 P + r.1.1.2 - 1) := fun r => by
    dsimp [K_lo, fltKlo]; rw [HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]
  let Φ₁ := fun r => ∫ τlo, Φ (K_lo.output r τlo) ∂canMeasure (K_lo.toBM r) f
  have hΦ₁_m : Measurable Φ₁ := K_lo.measurable_expected_fn hf (fun p => Φ p.2) (hΦ_m.comp measurable_snd)
  have hΦ₁_bd : ∀ r, |Φ₁ r| ≤ C := fun r => by
    have : IsProbabilityMeasure (canMeasure (K_lo.toBM r) f) := isProbabilityMeasure_canMeasure _ hf
    calc |∫ τlo, Φ (K_lo.output r τlo) ∂_| ≤ ∫ τlo, |Φ (K_lo.output r τlo)| ∂_ := abs_integral_le_integral_abs
      _ ≤ ∫ _τlo, C ∂_ := integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
            (integrable_const _) (Filter.Eventually.of_forall fun _ => hΦ_bd _)
      _ = C := by simp
  let Φ₂ := fun q => ∫ τhi, Φ₁ (K_hi.output q τhi) ∂canMeasure (K_hi.toBM q) f
  have hΦ₂_m : Measurable Φ₂ := K_hi.measurable_expected_fn hf (fun p => Φ₁ p.2) (hΦ₁_m.comp measurable_snd)
  have hΦ₂_bd : ∀ q, |Φ₂ q| ≤ C := fun q => by
    have : IsProbabilityMeasure (canMeasure (K_hi.toBM q) f) := isProbabilityMeasure_canMeasure _ hf
    calc |∫ τhi, Φ₁ (K_hi.output q τhi) ∂_| ≤ ∫ τhi, |Φ₁ (K_hi.output q τhi)| ∂_ := abs_integral_le_integral_abs
      _ ≤ ∫ _τhi, C ∂_ := integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
            (integrable_const _) (Filter.Eventually.of_forall fun _ => hΦ₁_bd _)
      _ = C := by simp
  change ∫ τ : Transcript d (1 + 1 * fltSteps P (fltJ1 P) + 1 * fltSteps P (fltJ1 P) + 1 * fltSteps P (fltJ1 P)),
      Φ ((((K_draw.comp K_0).comp K_hi).comp K_lo).output inp τ)
      ∂canMeasure ((((K_draw.comp K_0).comp K_hi).comp K_lo).toBM inp) f = _
  rw [HaltingKernel.integral_comp_out ((K_draw.comp K_0).comp K_hi) K_lo inp hf hΦ_m hΦ_bd]
  change ∫ τ, Φ₁ (((K_draw.comp K_0).comp K_hi).output inp τ) ∂canMeasure (((K_draw.comp K_0).comp K_hi).toBM inp) f = _
  rw [HaltingKernel.integral_comp_out (K_draw.comp K_0) K_hi inp hf hΦ₁_m hΦ₁_bd]
  change ∫ τ, Φ₂ ((K_draw.comp K_0).output inp τ) ∂canMeasure ((K_draw.comp K_0).toBM inp) f = _
  rw [HaltingKernel.integral_comp_out K_draw K_0 inp hf hΦ₂_m hΦ₂_bd]
  dsimp only [Φ₂, Φ₁]
  simp_rw [hK0_bm, hK0_out, hKhi_bm, hKhi_out, hKlo_bm, hKlo_out]
  rfl

/-- Per-level multilevel MSE bound `fltMseK P f inp v k ≤ 2 * 2^{-J₀} + 12 * pk⁻¹² * 2^{-(J₀ + k)}`. -/
private lemma filterKernel_mseK_le (P : StageParams d)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (inp : FltIn d) (v : EuclideanSpace ℝ (Fin d)) (hv_lt4000 : ‖v‖ < 4000)
    (hPad_spec : ∀ j ≤ fltJ1 P,
      (∀ τ, ‖(filterLevelPadKernel P).output (inp, j) τ‖ ≤ fltBstar + fltMa) ∧
      (∫ τ, ‖(filterLevelPadKernel P).output (inp, j) τ - v‖ ^ 2 ∂canMeasure ((filterLevelPadKernel P).toBM (inp, j)) f ≤ ((2 : ℝ)⁻¹) ^ j))
    {k : ℕ} (hk : k ∈ Finset.Icc 1 (fltNumLevels P)) :
    fltMseK P f inp v k ≤ 2 * ((2 : ℝ)⁻¹) ^ fltJ0 P + 12 * ((levelProb (fltNumLevels P) k)⁻¹) ^ 2 * ((2 : ℝ)⁻¹) ^ (fltJ0 P + k) := by
  let m_lvl := fltNumLevels P
  have hm_eq : m_lvl = fltJ0 P + 2 := fltNumLevels_eq P
  let M_lvl : ℝ := fltBstar + fltMa
  have hk1 := (Finset.mem_Icc.mp hk).1; have hkm := (Finset.mem_Icc.mp hk).2
  have hj0_le1 : fltJ0 P ≤ fltJ1 P := by unfold fltJ1; omega
  have hhi_le1 : fltJ0 P + k ≤ fltJ1 P := by unfold fltJ1; omega
  have hlo_le1 : fltJ0 P + k - 1 ≤ fltJ1 P := by unfold fltJ1; omega
  let μ0 := canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ0 P)) f
  let μhi := canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ0 P + k)) f
  let μlo := canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ0 P + k - 1)) f
  have : IsProbabilityMeasure μ0 := isProbabilityMeasure_canMeasure _ hf
  have : IsProbabilityMeasure μhi := isProbabilityMeasure_canMeasure _ hf
  have : IsProbabilityMeasure μlo := isProbabilityMeasure_canMeasure _ hf
  let pk := levelProb m_lvl k
  have hpk0 : 0 < pk := levelProb_pos m_lvl k
  have hpt : ∀ τ0 τhi τlo,
      ‖((filterLevelPadKernel P).output (inp, fltJ0 P) τ0 +
          pk⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
            (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) - v‖ ^ 2 ≤
      2 * ‖(filterLevelPadKernel P).output (inp, fltJ0 P) τ0 - v‖ ^ 2 +
        4 * (pk⁻¹) ^ 2 * ‖(filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi - v‖ ^ 2 +
        4 * (pk⁻¹) ^ 2 * ‖(filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo - v‖ ^ 2 := fun τ0 τhi τlo => by
    set a0 := (filterLevelPadKernel P).output (inp, fltJ0 P) τ0 - v
    set b1 := (filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi - v
    set b2 := (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo - v
    have hsp1 : ((filterLevelPadKernel P).output (inp, fltJ0 P) τ0 +
        pk⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
          (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) - v = a0 + pk⁻¹ • (b1 - b2) := by
      dsimp [a0, b1, b2]; module
    rw [hsp1]
    have h1 : ‖a0 + pk⁻¹ • (b1 - b2)‖ ^ 2 ≤ 2 * ‖a0‖ ^ 2 + 2 * (pk⁻¹) ^ 2 * ‖b1 - b2‖ ^ 2 := by
      have ht := norm_add_le a0 (pk⁻¹ • (b1 - b2))
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hpk0)] at ht
      have hsq := pow_le_pow_left₀ (norm_nonneg _) ht 2
      nlinarith only [hsq, sq_nonneg (‖a0‖ - pk⁻¹ * ‖b1 - b2‖)]
    have h2 : ‖b1 - b2‖ ^ 2 ≤ 2 * ‖b1‖ ^ 2 + 2 * ‖b2‖ ^ 2 := by
      have hsq := pow_le_pow_left₀ (norm_nonneg _) (norm_sub_le b1 b2) 2
      nlinarith only [hsq, sq_nonneg (‖b1‖ - ‖b2‖)]
    nlinarith only [h1, h2, sq_nonneg (pk⁻¹)]
  have hsq_int : ∀ j ≤ fltJ1 P,
      Integrable (fun τ => ‖(filterLevelPadKernel P).output (inp, j) τ - v‖ ^ 2)
        (canMeasure ((filterLevelPadKernel P).toBM (inp, j)) f) := fun j hj => by
    have : IsProbabilityMeasure (canMeasure ((filterLevelPadKernel P).toBM (inp, j)) f) :=
      isProbabilityMeasure_canMeasure _ hf
    exact Integrable.of_bound ((((filterLevelPadKernel P).measurable_output_at (inp, j)).sub measurable_const).norm.pow_const 2).aestronglyMeasurable
      ((M_lvl + 4000) ^ 2) (Filter.Eventually.of_forall fun τ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        exact pow_le_pow_left₀ (norm_nonneg _) (le_trans (norm_sub_le _ _) (by linarith [(hPad_spec j hj).1 τ])) 2)
  have hlo_step : ∀ τ0 τhi,
      ∫ τlo, ‖((filterLevelPadKernel P).output (inp, fltJ0 P) τ0 +
          pk⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
            (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) - v‖ ^ 2 ∂μlo ≤
      2 * ‖(filterLevelPadKernel P).output (inp, fltJ0 P) τ0 - v‖ ^ 2 +
        4 * (pk⁻¹) ^ 2 * ‖(filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi - v‖ ^ 2 +
        4 * (pk⁻¹) ^ 2 * ((2 : ℝ)⁻¹) ^ (fltJ0 P + k - 1) := fun τ0 τhi => by
    have hL : Integrable (fun τlo => ‖((filterLevelPadKernel P).output (inp, fltJ0 P) τ0 +
        pk⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
          (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) - v‖ ^ 2) μlo :=
      Integrable.of_bound ((((measurable_const.add ((measurable_const.sub
        ((filterLevelPadKernel P).measurable_output_at (inp, fltJ0 P + k - 1))).const_smul pk⁻¹)).sub
        measurable_const).norm.pow_const 2)).aestronglyMeasurable
        ((M_lvl + pk⁻¹ * (2 * M_lvl) + 4000) ^ 2) (Filter.Eventually.of_forall fun τlo => by
          rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
          have htri : ‖((filterLevelPadKernel P).output (inp, fltJ0 P) τ0 +
              pk⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
                (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) - v‖ ≤
              M_lvl + pk⁻¹ * (2 * M_lvl) + 4000 := by
            have h1 := norm_sub_le ((filterLevelPadKernel P).output (inp, fltJ0 P) τ0 +
              pk⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
                (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) v
            have h2 := norm_add_le ((filterLevelPadKernel P).output (inp, fltJ0 P) τ0)
              (pk⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
                (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo))
            rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hpk0)] at h2
            have h3 := norm_sub_le ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi)
              ((filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)
            have := (hPad_spec _ hj0_le1).1 τ0; have := (hPad_spec _ hhi_le1).1 τhi; have := (hPad_spec _ hlo_le1).1 τlo
            nlinarith [inv_pos.mpr hpk0]
          exact pow_le_pow_left₀ (norm_nonneg _) htri 2)
    have hR := (integrable_const (2 * ‖(filterLevelPadKernel P).output (inp, fltJ0 P) τ0 - v‖ ^ 2 +
      4 * (pk⁻¹) ^ 2 * ‖(filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi - v‖ ^ 2)).add
      ((hsq_int _ hlo_le1).const_mul (4 * (pk⁻¹) ^ 2))
    have hmono := integral_mono hL hR (fun τlo => hpt τ0 τhi τlo)
    simp only [Pi.add_apply] at hmono
    rw [integral_add (integrable_const _) ((hsq_int _ hlo_le1).const_mul _), integral_const, probReal_univ, one_smul,
      integral_const_mul] at hmono
    linarith [hmono, mul_le_mul_of_nonneg_left (hPad_spec _ hlo_le1).2 (by positivity : 0 ≤ 4 * (pk⁻¹) ^ 2)]
  have hhi_step : ∀ τ0,
      ∫ τhi, ∫ τlo, ‖((filterLevelPadKernel P).output (inp, fltJ0 P) τ0 +
          pk⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
            (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) - v‖ ^ 2 ∂μlo ∂μhi ≤
      2 * ‖(filterLevelPadKernel P).output (inp, fltJ0 P) τ0 - v‖ ^ 2 +
        4 * (pk⁻¹) ^ 2 * ((2 : ℝ)⁻¹) ^ (fltJ0 P + k) +
        4 * (pk⁻¹) ^ 2 * ((2 : ℝ)⁻¹) ^ (fltJ0 P + k - 1) := fun τ0 => by
    have hL_m : Measurable (fun τhi => ∫ τlo, ‖((filterLevelPadKernel P).output (inp, fltJ0 P) τ0 +
        pk⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
          (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) - v‖ ^ 2 ∂μlo) := by
      have hjoint : Measurable (fun p : Transcript d (1 * fltSteps P (fltJ1 P)) × Transcript d (1 * fltSteps P (fltJ1 P)) =>
          ‖((filterLevelPadKernel P).output (inp, fltJ0 P) τ0 +
            pk⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) p.1 -
              (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) p.2)) - v‖ ^ 2) :=
        ((measurable_const.add (((((filterLevelPadKernel P).measurable_output_at (inp, fltJ0 P + k)).comp measurable_fst).sub
          (((filterLevelPadKernel P).measurable_output_at (inp, fltJ0 P + k - 1)).comp measurable_snd)).const_smul pk⁻¹)).sub
          measurable_const).norm.pow_const 2
      exact (hjoint.stronglyMeasurable.integral_prod_right (ν := μlo)).measurable
    have hL_int : Integrable (fun τhi => ∫ τlo, ‖((filterLevelPadKernel P).output (inp, fltJ0 P) τ0 +
        pk⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
          (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) - v‖ ^ 2 ∂μlo) μhi :=
      Integrable.of_bound hL_m.aestronglyMeasurable
        (2 * (M_lvl + 4000) ^ 2 + 4 * (pk⁻¹) ^ 2 * (M_lvl + 4000) ^ 2 + 4 * (pk⁻¹) ^ 2)
        (Filter.Eventually.of_forall fun τhi => by
          rw [Real.norm_eq_abs, abs_of_nonneg (integral_nonneg fun _ => sq_nonneg _)]
          have h1 := hlo_step τ0 τhi
          have h2 : ‖(filterLevelPadKernel P).output (inp, fltJ0 P) τ0 - v‖ ^ 2 ≤ (M_lvl + 4000) ^ 2 :=
            pow_le_pow_left₀ (norm_nonneg _) (le_trans (norm_sub_le _ _) (by linarith [(hPad_spec _ hj0_le1).1 τ0])) 2
          have h3 : ‖(filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi - v‖ ^ 2 ≤ (M_lvl + 4000) ^ 2 :=
            pow_le_pow_left₀ (norm_nonneg _) (le_trans (norm_sub_le _ _) (by linarith [(hPad_spec _ hhi_le1).1 τhi])) 2
          have h4 : ((2 : ℝ)⁻¹) ^ (fltJ0 P + k - 1) ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
          nlinarith only [h1, h2, h3, h4, sq_nonneg (pk⁻¹)])
    have hR1 : Integrable (fun τhi => 2 * ‖(filterLevelPadKernel P).output (inp, fltJ0 P) τ0 - v‖ ^ 2 +
        4 * (pk⁻¹) ^ 2 * ‖(filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi - v‖ ^ 2) μhi :=
      (integrable_const _).add ((hsq_int _ hhi_le1).const_mul (4 * (pk⁻¹) ^ 2))
    have hR_int : Integrable (fun τhi => 2 * ‖(filterLevelPadKernel P).output (inp, fltJ0 P) τ0 - v‖ ^ 2 +
        4 * (pk⁻¹) ^ 2 * ‖(filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi - v‖ ^ 2 +
        4 * (pk⁻¹) ^ 2 * ((2 : ℝ)⁻¹) ^ (fltJ0 P + k - 1)) μhi :=
      hR1.add (integrable_const _)
    have hmono := integral_mono hL_int hR_int (fun τhi => hlo_step τ0 τhi)
    rw [integral_add hR1 (integrable_const _), integral_add (integrable_const _) ((hsq_int _ hhi_le1).const_mul _),
      integral_const, integral_const, probReal_univ, one_smul, one_smul, integral_const_mul] at hmono
    linarith [hmono, mul_le_mul_of_nonneg_left (hPad_spec _ hhi_le1).2 (by positivity : 0 ≤ 4 * (pk⁻¹) ^ 2)]
  have h0_step : fltMseK P f inp v k ≤ 2 * ((2 : ℝ)⁻¹) ^ fltJ0 P +
      4 * (pk⁻¹) ^ 2 * ((2 : ℝ)⁻¹) ^ (fltJ0 P + k) + 4 * (pk⁻¹) ^ 2 * ((2 : ℝ)⁻¹) ^ (fltJ0 P + k - 1) := by
    have hL_m : Measurable (fun τ0 => ∫ τhi, ∫ τlo, ‖((filterLevelPadKernel P).output (inp, fltJ0 P) τ0 +
        pk⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
          (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) - v‖ ^ 2 ∂μlo ∂μhi) := by
      have hjoint : Measurable (fun p : (Transcript d (1 * fltSteps P (fltJ1 P)) × Transcript d (1 * fltSteps P (fltJ1 P))) ×
          Transcript d (1 * fltSteps P (fltJ1 P)) =>
          ‖((filterLevelPadKernel P).output (inp, fltJ0 P) p.1.1 +
            pk⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) p.1.2 -
              (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) p.2)) - v‖ ^ 2) :=
        (((((filterLevelPadKernel P).measurable_output_at (inp, fltJ0 P)).comp (measurable_fst.comp measurable_fst)).add
          (((((filterLevelPadKernel P).measurable_output_at (inp, fltJ0 P + k)).comp (measurable_snd.comp measurable_fst)).sub
            (((filterLevelPadKernel P).measurable_output_at (inp, fltJ0 P + k - 1)).comp measurable_snd)).const_smul pk⁻¹)).sub
          measurable_const).norm.pow_const 2
      exact (((hjoint.stronglyMeasurable.integral_prod_right (ν := μlo)).integral_prod_right (ν := μhi))).measurable
    have hL_int : Integrable (fun τ0 => ∫ τhi, ∫ τlo, ‖((filterLevelPadKernel P).output (inp, fltJ0 P) τ0 +
        pk⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
          (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) - v‖ ^ 2 ∂μlo ∂μhi) μ0 :=
      Integrable.of_bound hL_m.aestronglyMeasurable (2 * (M_lvl + 4000) ^ 2 + 8 * (pk⁻¹) ^ 2)
        (Filter.Eventually.of_forall fun τ0 => by
          rw [Real.norm_eq_abs, abs_of_nonneg (integral_nonneg fun _ => integral_nonneg fun _ => sq_nonneg _)]
          have h1 := hhi_step τ0
          have h2 : ‖(filterLevelPadKernel P).output (inp, fltJ0 P) τ0 - v‖ ^ 2 ≤ (M_lvl + 4000) ^ 2 :=
            pow_le_pow_left₀ (norm_nonneg _) (le_trans (norm_sub_le _ _) (by linarith [(hPad_spec _ hj0_le1).1 τ0])) 2
          have h3 : ((2 : ℝ)⁻¹) ^ (fltJ0 P + k) ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
          have h4 : ((2 : ℝ)⁻¹) ^ (fltJ0 P + k - 1) ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
          nlinarith only [h1, h2, h3, h4, sq_nonneg (pk⁻¹)])
    have hR1 : Integrable (fun τ0 => 2 * ‖(filterLevelPadKernel P).output (inp, fltJ0 P) τ0 - v‖ ^ 2 +
        4 * (pk⁻¹) ^ 2 * ((2 : ℝ)⁻¹) ^ (fltJ0 P + k)) μ0 :=
      ((hsq_int _ hj0_le1).const_mul 2).add (integrable_const _)
    have hR_int : Integrable (fun τ0 => 2 * ‖(filterLevelPadKernel P).output (inp, fltJ0 P) τ0 - v‖ ^ 2 +
        4 * (pk⁻¹) ^ 2 * ((2 : ℝ)⁻¹) ^ (fltJ0 P + k) +
        4 * (pk⁻¹) ^ 2 * ((2 : ℝ)⁻¹) ^ (fltJ0 P + k - 1)) μ0 :=
      hR1.add (integrable_const _)
    have hmono := integral_mono hL_int hR_int hhi_step
    rw [integral_add hR1 (integrable_const _), integral_add ((hsq_int _ hj0_le1).const_mul 2) (integrable_const _),
      integral_const_mul, integral_const, integral_const, probReal_univ, one_smul, one_smul] at hmono
    unfold fltMseK
    linarith [hmono, (hPad_spec _ hj0_le1).2]
  have hpow_lo : ((2 : ℝ)⁻¹) ^ (fltJ0 P + k - 1) = 2 * ((2 : ℝ)⁻¹) ^ (fltJ0 P + k) := by
    set n := fltJ0 P + k - 1
    have h1 : fltJ0 P + k = n + 1 := by omega
    rw [h1, pow_succ]; ring
  rw [hpow_lo] at h0_step; linarith

/-- Shared measurability & integrability of the 3-fold inner integral over `K_0, K_hi, K_lo` under `K_draw`. -/
private lemma filterKernel_3fold_integrable (P : StageParams d)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f) (inp : FltIn d)
    (Φ : FltRawOut d → ℝ) (hΦ_m : Measurable Φ) {C : ℝ} (hΦ_bd : ∀ q, |Φ q| ≤ C) :
    let K_draw := drawLevelKernel P
    Integrable (fun τd =>
      ∫ τ0, ∫ τhi, ∫ τlo,
        Φ (((K_draw.output inp τd,
          (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P) τ0),
          (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2) τhi),
          (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2 - 1) τlo)
        ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2 - 1)) f
        ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2)) f
        ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P)) f)
      (canMeasure (K_draw.toBM inp) f) := by
  intro K_draw
  have : IsProbabilityMeasure (canMeasure (K_draw.toBM inp) f) := isProbabilityMeasure_canMeasure _ hf
  have hK0_out : ∀ p τ, (fltK0 P).output p τ = (p, (filterLevelPadKernel P).output (p.1, fltJ0 P) τ) := fun p τ => by
    unfold fltK0; rw [HaltingKernel.output_withInput, HaltingKernel.output_comapIn]
  have hKhi_out : ∀ q τ, (fltKhi P).output q τ = (q, (filterLevelPadKernel P).output (q.1.1, fltJ0 P + q.1.2) τ) := fun q τ => by
    unfold fltKhi; rw [HaltingKernel.output_withInput, HaltingKernel.output_comapIn]
  have hKlo_out : ∀ r τ, (fltKlo P).output r τ = (r, (filterLevelPadKernel P).output (r.1.1.1, fltJ0 P + r.1.1.2 - 1) τ) := fun r τ => by
    unfold fltKlo; rw [HaltingKernel.output_withInput, HaltingKernel.output_comapIn]
  have hK0_bm : ∀ p, (fltK0 P).toBM p = (filterLevelPadKernel P).toBM (p.1, fltJ0 P) := fun p => by
    unfold fltK0; rw [HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]
  have hKhi_bm : ∀ q, (fltKhi P).toBM q = (filterLevelPadKernel P).toBM (q.1.1, fltJ0 P + q.1.2) := fun q => by
    unfold fltKhi; rw [HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]
  have hKlo_bm : ∀ r, (fltKlo P).toBM r = (filterLevelPadKernel P).toBM (r.1.1.1, fltJ0 P + r.1.1.2 - 1) := fun r => by
    unfold fltKlo; rw [HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]
  have hm1 := (fltKlo P).measurable_expected_fn hf (fun p => Φ p.2) (hΦ_m.comp measurable_snd)
  have hm2 := (fltKhi P).measurable_expected_fn hf (fun p => ∫ τlo, Φ ((fltKlo P).output p.2 τlo) ∂canMeasure ((fltKlo P).toBM p.2) f) (hm1.comp measurable_snd)
  have hm3 := (fltK0 P).measurable_expected_fn hf (fun p => ∫ τhi, ∫ τlo, Φ ((fltKlo P).output ((fltKhi P).output p.2 τhi) τlo)
    ∂canMeasure ((fltKlo P).toBM ((fltKhi P).output p.2 τhi)) f ∂canMeasure ((fltKhi P).toBM p.2) f) (hm2.comp measurable_snd)
  have hmeas : Measurable (fun τd =>
      ∫ τ0, ∫ τhi, ∫ τlo,
        Φ (((K_draw.output inp τd,
          (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P) τ0),
          (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2) τhi),
          (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2 - 1) τlo)
        ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2 - 1)) f
        ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2)) f
        ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P)) f) := by
    have heq : (fun τd =>
        ∫ τ0, ∫ τhi, ∫ τlo,
          Φ (((K_draw.output inp τd,
            (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P) τ0),
            (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2) τhi),
            (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2 - 1) τlo)
          ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2 - 1)) f
          ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2)) f
          ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P)) f) =
        (fun p => ∫ τ0, ∫ τhi, ∫ τlo, Φ ((fltKlo P).output ((fltKhi P).output ((fltK0 P).output p τ0) τhi) τlo)
          ∂canMeasure ((fltKlo P).toBM ((fltKhi P).output ((fltK0 P).output p τ0) τhi)) f
          ∂canMeasure ((fltKhi P).toBM ((fltK0 P).output p τ0)) f
          ∂canMeasure ((fltK0 P).toBM p) f) ∘ K_draw.output inp := by
      funext τd; dsimp only [Function.comp_apply]
      simp_rw [hK0_bm, hK0_out, hKhi_bm, hKhi_out, hKlo_bm, hKlo_out]
    rw [heq]; exact hm3.comp (K_draw.measurable_output_at inp)
  have havg : ∀ {α : Type} [MeasurableSpace α] (ν : Measure α) [IsProbabilityMeasure ν] (g : α → ℝ),
      (∀ x, |g x| ≤ C) → |∫ x, g x ∂ν| ≤ C := fun ν _ g hg =>
    le_trans abs_integral_le_integral_abs (by
      calc ∫ x, |g x| ∂ν ≤ ∫ _x, C ∂ν := integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
            (integrable_const _) (Filter.Eventually.of_forall hg)
        _ = C := by simp)
  refine Integrable.of_bound hmeas.aestronglyMeasurable C (Filter.Eventually.of_forall fun τd => ?_)
  have : IsProbabilityMeasure (canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P)) f) := isProbabilityMeasure_canMeasure _ hf
  have : IsProbabilityMeasure (canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2)) f) := isProbabilityMeasure_canMeasure _ hf
  have : IsProbabilityMeasure (canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2 - 1)) f) := isProbabilityMeasure_canMeasure _ hf
  rw [Real.norm_eq_abs]
  exact havg _ _ fun _ => havg _ _ fun _ => havg _ _ fun _ => hΦ_bd _

/-- Shared 3-level integrability for a bounded measurable scalar function of `FltRawOut d`. -/
private lemma filterKernel_phi_integrable_3 (P : StageParams d)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (kd : FltIn d × ℕ) (inp : FltIn d) (k : ℕ)
    (Φ : FltRawOut d → ℝ) (hΦ_m : Measurable Φ) (C : ℝ) (hΦ_bd : ∀ q, |Φ q| ≤ C) :
    let μ0 := canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ0 P)) f
    let μhi := canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ0 P + k)) f
    let μlo := canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ0 P + k - 1)) f
    (∀ τ0 τhi, Integrable (fun τlo =>
      Φ (((kd, (filterLevelPadKernel P).output (inp, fltJ0 P) τ0),
        (filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi),
        (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) μlo) ∧
    (∀ τ0, Integrable (fun τhi => ∫ τlo,
      Φ (((kd, (filterLevelPadKernel P).output (inp, fltJ0 P) τ0),
        (filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi),
        (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo) ∂μlo) μhi) ∧
    Integrable (fun τ0 => ∫ τhi, ∫ τlo,
      Φ (((kd, (filterLevelPadKernel P).output (inp, fltJ0 P) τ0),
        (filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi),
        (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo) ∂μlo ∂μhi) μ0 := by
  intro μ0 μhi μlo
  have : IsProbabilityMeasure μ0 := isProbabilityMeasure_canMeasure _ hf
  have : IsProbabilityMeasure μhi := isProbabilityMeasure_canMeasure _ hf
  have : IsProbabilityMeasure μlo := isProbabilityMeasure_canMeasure _ hf
  have havg : ∀ {α : Type} [MeasurableSpace α] (ν : Measure α) [IsProbabilityMeasure ν] (g : α → ℝ),
      (∀ x, |g x| ≤ C) → |∫ x, g x ∂ν| ≤ C := fun ν _ g hg =>
    le_trans abs_integral_le_integral_abs (by
      calc ∫ x, |g x| ∂ν ≤ ∫ _x, C ∂ν := integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
            (integrable_const _) (Filter.Eventually.of_forall hg)
        _ = C := by simp)
  have hm0 := (filterLevelPadKernel P).measurable_output_at (inp, fltJ0 P)
  have hmhi := (filterLevelPadKernel P).measurable_output_at (inp, fltJ0 P + k)
  have hmlo := (filterLevelPadKernel P).measurable_output_at (inp, fltJ0 P + k - 1)
  refine ⟨fun τ0 τhi => ?_, fun τ0 => ?_, ?_⟩
  · exact Integrable.of_bound (hΦ_m.comp (measurable_const.prodMk hmlo)).aestronglyMeasurable C
      (Filter.Eventually.of_forall fun _ => by rw [Real.norm_eq_abs]; exact hΦ_bd _)
  · have hm1 : Measurable (fun p : Transcript d (1 * fltSteps P (fltJ1 P)) × Transcript d (1 * fltSteps P (fltJ1 P)) =>
        Φ (((kd, (filterLevelPadKernel P).output (inp, fltJ0 P) τ0),
          (filterLevelPadKernel P).output (inp, fltJ0 P + k) p.1),
          (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) p.2)) :=
      hΦ_m.comp ((measurable_const.prodMk (hmhi.comp measurable_fst)).prodMk (hmlo.comp measurable_snd))
    exact Integrable.of_bound (hm1.stronglyMeasurable.integral_prod_right (ν := μlo)).measurable.aestronglyMeasurable C
      (Filter.Eventually.of_forall fun _ => by rw [Real.norm_eq_abs]; exact havg μlo _ fun _ => hΦ_bd _)
  · have hm2 : Measurable (fun p : (Transcript d (1 * fltSteps P (fltJ1 P)) × Transcript d (1 * fltSteps P (fltJ1 P))) ×
        Transcript d (1 * fltSteps P (fltJ1 P)) =>
        Φ (((kd, (filterLevelPadKernel P).output (inp, fltJ0 P) p.1.1),
          (filterLevelPadKernel P).output (inp, fltJ0 P + k) p.1.2),
          (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) p.2)) :=
      hΦ_m.comp (((measurable_const.prodMk (hm0.comp (measurable_fst.comp measurable_fst))).prodMk
        (hmhi.comp (measurable_snd.comp measurable_fst))).prodMk (hmlo.comp measurable_snd))
    exact Integrable.of_bound ((hm2.stronglyMeasurable.integral_prod_right (ν := μlo)).integral_prod_right (ν := μhi)).measurable.aestronglyMeasurable C
      (Filter.Eventually.of_forall fun _ => by rw [Real.norm_eq_abs]; exact havg μhi _ fun _ => havg μlo _ fun _ => hΦ_bd _)

/-- Generic 3-level integrability for an opaque bounded measurable function of the 3 level outputs. -/
private lemma filterKernel_3lvl_integrable (P : StageParams d)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (inp : FltIn d) (k : ℕ)
    (Ψ : (EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) → ℝ)
    (hΨ_m : Measurable Ψ) (C : ℝ)
    (hΨ_bd : ∀ τ0 τhi τlo,
      |Ψ (((filterLevelPadKernel P).output (inp, fltJ0 P) τ0,
        (filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi),
        (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)| ≤ C) :
    let μ0 := canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ0 P)) f
    let μhi := canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ0 P + k)) f
    let μlo := canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ0 P + k - 1)) f
    (∀ τ0 τhi, Integrable (fun τlo =>
      Ψ (((filterLevelPadKernel P).output (inp, fltJ0 P) τ0,
        (filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi),
        (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) μlo) ∧
    (∀ τ0, Integrable (fun τhi => ∫ τlo,
      Ψ (((filterLevelPadKernel P).output (inp, fltJ0 P) τ0,
        (filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi),
        (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo) ∂μlo) μhi) ∧
    Integrable (fun τ0 => ∫ τhi, ∫ τlo,
      Ψ (((filterLevelPadKernel P).output (inp, fltJ0 P) τ0,
        (filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi),
        (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo) ∂μlo ∂μhi) μ0 := by
  intro μ0 μhi μlo
  have : IsProbabilityMeasure μ0 := isProbabilityMeasure_canMeasure _ hf
  have : IsProbabilityMeasure μhi := isProbabilityMeasure_canMeasure _ hf
  have : IsProbabilityMeasure μlo := isProbabilityMeasure_canMeasure _ hf
  have havg : ∀ {α : Type} [MeasurableSpace α] (ν : Measure α) [IsProbabilityMeasure ν] (g : α → ℝ),
      (∀ x, |g x| ≤ C) → |∫ x, g x ∂ν| ≤ C := fun ν _ g hg =>
    le_trans abs_integral_le_integral_abs (by
      calc ∫ x, |g x| ∂ν ≤ ∫ _x, C ∂ν := integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
            (integrable_const _) (Filter.Eventually.of_forall hg)
        _ = C := by simp)
  have hm0 := (filterLevelPadKernel P).measurable_output_at (inp, fltJ0 P)
  have hmhi := (filterLevelPadKernel P).measurable_output_at (inp, fltJ0 P + k)
  have hmlo := (filterLevelPadKernel P).measurable_output_at (inp, fltJ0 P + k - 1)
  refine ⟨fun τ0 τhi => ?_, fun τ0 => ?_, ?_⟩
  · exact Integrable.of_bound
      (hΨ_m.comp ((measurable_const (a := ((filterLevelPadKernel P).output (inp, fltJ0 P) τ0,
        (filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi))).prodMk hmlo)).aestronglyMeasurable
      C (Filter.Eventually.of_forall fun τlo => by rw [Real.norm_eq_abs]; exact hΨ_bd τ0 τhi τlo)
  · have hm1 : Measurable (fun p : Transcript d (1 * fltSteps P (fltJ1 P)) × Transcript d (1 * fltSteps P (fltJ1 P)) =>
        Ψ (((filterLevelPadKernel P).output (inp, fltJ0 P) τ0,
          (filterLevelPadKernel P).output (inp, fltJ0 P + k) p.1),
          (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) p.2)) :=
      hΨ_m.comp (((measurable_const (a := (filterLevelPadKernel P).output (inp, fltJ0 P) τ0)).prodMk
        (hmhi.comp measurable_fst)).prodMk (hmlo.comp measurable_snd))
    exact Integrable.of_bound (hm1.stronglyMeasurable.integral_prod_right (ν := μlo)).measurable.aestronglyMeasurable C
      (Filter.Eventually.of_forall fun τhi => by rw [Real.norm_eq_abs]; exact havg μlo _ fun τlo => hΨ_bd τ0 τhi τlo)
  · have hm2 : Measurable (fun p : (Transcript d (1 * fltSteps P (fltJ1 P)) × Transcript d (1 * fltSteps P (fltJ1 P))) ×
        Transcript d (1 * fltSteps P (fltJ1 P)) =>
        Ψ (((filterLevelPadKernel P).output (inp, fltJ0 P) p.1.1,
          (filterLevelPadKernel P).output (inp, fltJ0 P + k) p.1.2),
          (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) p.2)) :=
      hΨ_m.comp (((hm0.comp (measurable_fst.comp measurable_fst)).prodMk
        (hmhi.comp (measurable_snd.comp measurable_fst))).prodMk (hmlo.comp measurable_snd))
    exact Integrable.of_bound ((hm2.stronglyMeasurable.integral_prod_right (ν := μlo)).integral_prod_right (ν := μhi)).measurable.aestronglyMeasurable C
      (Filter.Eventually.of_forall fun τ0 => by rw [Real.norm_eq_abs]; exact havg μhi _ fun τhi => havg μlo _ fun τlo => hΨ_bd τ0 τhi τlo)

/-- Shared 3-level integrability for the unprojected squared error `‖raw - v‖²`. -/
private lemma filterKernel_rawSq_integrable_3 (P : StageParams d)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (inp : FltIn d) (v : EuclideanSpace ℝ (Fin d)) (hv_lt4000 : ‖v‖ < 4000)
    (hPad_spec : ∀ j ≤ fltJ1 P,
      (∀ τ, ‖(filterLevelPadKernel P).output (inp, j) τ‖ ≤ fltBstar + fltMa) ∧
      (∫ τ, ‖(filterLevelPadKernel P).output (inp, j) τ - v‖ ^ 2 ∂canMeasure ((filterLevelPadKernel P).toBM (inp, j)) f ≤ ((2 : ℝ)⁻¹) ^ j))
    {k : ℕ} (hkm : k ≤ fltNumLevels P) :
    let m_lvl := fltNumLevels P
    let μ0 := canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ0 P)) f
    let μhi := canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ0 P + k)) f
    let μlo := canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ0 P + k - 1)) f
    let F := fun τ0 τhi τlo =>
      ‖((filterLevelPadKernel P).output (inp, fltJ0 P) τ0 +
        (levelProb m_lvl k)⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
          (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) - v‖ ^ 2
    (∀ τ0 τhi, Integrable (fun τlo => F τ0 τhi τlo) μlo) ∧
    (∀ τ0, Integrable (fun τhi => ∫ τlo, F τ0 τhi τlo ∂μlo) μhi) ∧
    Integrable (fun τ0 => ∫ τhi, ∫ τlo, F τ0 τhi τlo ∂μlo ∂μhi) μ0 := by
  intro m_lvl μ0 μhi μlo F
  have hm_eq : m_lvl = fltJ0 P + 2 := fltNumLevels_eq P
  have hpk0 := levelProb_pos m_lvl k
  have hj0_le1 : fltJ0 P ≤ fltJ1 P := by unfold fltJ1; omega
  have hhi_le1 : fltJ0 P + k ≤ fltJ1 P := by unfold fltJ1; omega
  have hlo_le1 : fltJ0 P + k - 1 ≤ fltJ1 P := by unfold fltJ1; omega
  let M_lvl : ℝ := fltBstar + fltMa
  let M_k : ℝ := (M_lvl + (levelProb m_lvl k)⁻¹ * (2 * M_lvl) + 4000) ^ 2
  let Ψ : (EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) → ℝ :=
    fun q => ‖(q.1.1 + (levelProb m_lvl k)⁻¹ • (q.1.2 - q.2)) - v‖ ^ 2
  have hΨ_m : Measurable Ψ :=
    (((measurable_fst.comp measurable_fst).add
      (((measurable_snd.comp measurable_fst).sub measurable_snd).const_smul (levelProb m_lvl k)⁻¹)).sub
      measurable_const).norm.pow_const 2
  have hbd : ∀ τ0 τhi τlo,
      |Ψ (((filterLevelPadKernel P).output (inp, fltJ0 P) τ0,
        (filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi),
        (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)| ≤ M_k := fun τ0 τhi τlo => by
    dsimp [Ψ]; rw [abs_of_nonneg (sq_nonneg _)]
    refine pow_le_pow_left₀ (norm_nonneg _) ?_ 2
    have h1 := norm_sub_le ((filterLevelPadKernel P).output (inp, fltJ0 P) τ0 +
      (levelProb m_lvl k)⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
        (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) v
    have h2 := norm_add_le ((filterLevelPadKernel P).output (inp, fltJ0 P) τ0)
      ((levelProb m_lvl k)⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
        (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo))
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hpk0)] at h2
    have h3 := norm_sub_le ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi)
      ((filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)
    have h4 := (hPad_spec _ hj0_le1).1 τ0; have h5 := (hPad_spec _ hhi_le1).1 τhi; have h6 := (hPad_spec _ hlo_le1).1 τlo
    have hmul := mul_le_mul_of_nonneg_left (show ‖(filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
      (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo‖ ≤ 2 * M_lvl by linarith only [h3, h5, h6]) (inv_pos.mpr hpk0).le
    linarith only [h1, h2, h4, hmul, hv_lt4000]
  exact filterKernel_3lvl_integrable P hf inp k Ψ hΨ_m M_k hbd

/-- Per-draw 3-fold projection-nonexpansiveness inequality for `filterKernel_mse_aux`. -/
private lemma filterKernel_mse_step_d (P : StageParams d)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (inp : FltIn d) (v : EuclideanSpace ℝ (Fin d)) (hv_lt4000 : ‖v‖ < 4000)
    (hPad_spec : ∀ j ≤ fltJ1 P,
      (∀ τ, ‖(filterLevelPadKernel P).output (inp, j) τ‖ ≤ fltBstar + fltMa) ∧
      (∫ τ, ‖(filterLevelPadKernel P).output (inp, j) τ - v‖ ^ 2 ∂canMeasure ((filterLevelPadKernel P).toBM (inp, j)) f ≤ ((2 : ℝ)⁻¹) ^ j))
    (τd : Transcript d 1) :
    let K_draw := drawLevelKernel P
    let Φsq := fun q => ‖radBallProj 5000 (fltRawEst P q) - v‖ ^ 2
    (∫ τ0, ∫ τhi, ∫ τlo,
      Φsq (((K_draw.output inp τd,
        (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P) τ0),
        (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2) τhi),
        (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2 - 1) τlo)
      ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2 - 1)) f
      ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2)) f
      ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P)) f) ≤
    fltMseK P f inp v (K_draw.output inp τd).2 := by
  intro K_draw Φsq
  let m_lvl := fltNumLevels P
  have hm_ge2 : 2 ≤ m_lvl := fltNumLevels_ge_two P
  have ⟨hinp_d, _, hkm⟩ : (K_draw.output inp τd).1 = inp ∧ 1 ≤ (K_draw.output inp τd).2 ∧ (K_draw.output inp τd).2 ≤ m_lvl :=
    ⟨rfl, unifToGeomLevel_bounds m_lvl (by omega) ((τd 0).1.2.1 0)⟩
  set k := (K_draw.output inp τd).2
  rw [hinp_d]
  have hΦsq_m : Measurable Φsq := (((continuous_radBallProj (by norm_num)).measurable.comp (measurable_fltRawEst P)).sub measurable_const).norm.pow_const 2
  have hΦsq_bd : ∀ q, |Φsq q| ≤ 9000 ^ 2 := fun q => by
    dsimp [Φsq]; rw [abs_of_nonneg (sq_nonneg _)]
    exact pow_le_pow_left₀ (norm_nonneg _) (le_trans (norm_sub_le _ _) (by linarith [norm_radBallProj_le (by norm_num : (0 : ℝ) ≤ 5000) (fltRawEst P q), hv_lt4000])) 2
  have ⟨hL_lo, hL_hi, hL_0⟩ := filterKernel_phi_integrable_3 P hf (K_draw.output inp τd) inp k Φsq hΦsq_m (9000 ^ 2) hΦsq_bd
  have ⟨hR_lo, hR_hi, hR_0⟩ := filterKernel_rawSq_integrable_3 P hf inp v hv_lt4000 hPad_spec hkm
  exact integral_mono hL_0 hR_0 fun τ0 =>
    integral_mono (hL_hi τ0) (hR_hi τ0) fun τhi =>
      integral_mono (hL_lo τ0 τhi) (hR_lo τ0 τhi) fun τlo =>
        pow_le_pow_left₀ (norm_nonneg _) (radBallProj_nonexp (by norm_num) (by linarith) _) 2

private lemma filterKernel_mse_aux (P : StageParams d) (hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (inp : FltIn d) (v : EuclideanSpace ℝ (Fin d)) (hv_lt4000 : ‖v‖ < 4000)
    (hPad_spec : ∀ j ≤ fltJ1 P,
      (∀ τ, ‖(filterLevelPadKernel P).output (inp, j) τ‖ ≤ fltBstar + fltMa) ∧
      (∫ τ, ‖(filterLevelPadKernel P).output (inp, j) τ - v‖ ^ 2 ∂canMeasure ((filterLevelPadKernel P).toBM (inp, j)) f ≤ ((2 : ℝ)⁻¹) ^ j)) :
    (∑ k ∈ Finset.Icc 1 (fltNumLevels P), levelProb (fltNumLevels P) k * fltMseK P f inp v k ≤ 62 / ((P.K : ℝ) * P.L ^ 3)) ∧
    (∫ τ, ‖(filterKernel P).output inp τ - v‖ ^ 2 ∂canMeasure ((filterKernel P).toBM inp) f ≤ (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) := by
  have hL500 : 500000 ≤ P.L := by linarith
  have hL0 := P.L_pos; have hK0 := stageK_pos P
  let m_lvl := fltNumLevels P
  have hm_eq : m_lvl = fltJ0 P + 2 := fltNumLevels_eq P
  have hm_ge2 : 2 ≤ m_lvl := fltNumLevels_ge_two P
  let M_lvl : ℝ := fltBstar + fltMa
  let K_draw := drawLevelKernel P
  have hKdraw_out : ∀ τ : Transcript d 1,
      (K_draw.output inp τ).1 = inp ∧ 1 ≤ (K_draw.output inp τ).2 ∧ (K_draw.output inp τ).2 ≤ m_lvl := fun τ =>
    ⟨rfl, unifToGeomLevel_bounds m_lvl (by omega) ((τ 0).1.2.1 0)⟩
  have htoBM_raw : (filterKernel P).toBM inp = (fltKraw P).toBM inp := by
    unfold filterKernel fltKraw fltK0 fltKhi fltKlo; exact HaltingKernel.toBM_mapOut _ _ _ _
  have hout_raw : ∀ τ, (filterKernel P).output inp τ = radBallProj 5000 (fltRawEst P ((fltKraw P).output inp τ)) := fun τ => by
    unfold filterKernel fltKraw fltK0 fltKhi fltKlo fltRawEst; exact HaltingKernel.output_mapOut _ _ _ _ _
  have ⟨hKL4_le, _, hj0_le⟩ := fltJ0_bounds P hL500
  have hm_le_5L : (m_lvl : ℝ) ≤ 5 * P.L := by
    have : (m_lvl : ℝ) = (fltJ0 P : ℝ) + 2 := by rw [hm_eq]; push_cast; ring
    linarith [hL500]
  have h2j0_inv_le : ((2 : ℝ)⁻¹) ^ fltJ0 P ≤ 1 / ((P.K : ℝ) * P.L ^ 4) := by
    rw [inv_pow, one_div]; exact inv_anti₀ (by positivity) hKL4_le
  have hsum_prob : ∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k = 1 := by
    have := integral_unif01_unifToGeomLevel m_lvl (by omega) (fun _ => (1 : ℝ))
    simp only [integral_const, probReal_univ, one_smul, mul_one] at this; exact this.symm
  have hmseK_le : ∀ k ∈ Finset.Icc 1 m_lvl,
      fltMseK P f inp v k ≤ 2 * ((2 : ℝ)⁻¹) ^ fltJ0 P + 12 * ((levelProb m_lvl k)⁻¹) ^ 2 * ((2 : ℝ)⁻¹) ^ (fltJ0 P + k) :=
    fun _ hk => filterKernel_mseK_le P hf inp v hv_lt4000 hPad_spec hk
  have hmse_total : ∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * fltMseK P f inp v k ≤ 62 / ((P.K : ℝ) * P.L ^ 3) := by
    have hterm : ∀ k ∈ Finset.Icc 1 m_lvl,
        levelProb m_lvl k * fltMseK P f inp v k ≤ levelProb m_lvl k * (2 * ((2 : ℝ)⁻¹) ^ fltJ0 P) + 12 * ((2 : ℝ)⁻¹) ^ fltJ0 P := fun k hk => by
      have hkm := (Finset.mem_Icc.mp hk).2
      have hpk0 := levelProb_pos m_lvl k
      have h1 := mul_le_mul_of_nonneg_left (hmseK_le k hk) hpk0.le
      have h2 : levelProb m_lvl k * (12 * ((levelProb m_lvl k)⁻¹) ^ 2 * ((2 : ℝ)⁻¹) ^ (fltJ0 P + k)) =
          12 * (levelProb m_lvl k)⁻¹ * ((2 : ℝ)⁻¹) ^ k * ((2 : ℝ)⁻¹) ^ fltJ0 P := by
        rw [pow_add, sq, ← mul_assoc (levelProb m_lvl k), mul_left_comm (levelProb m_lvl k) 12,
          ← mul_assoc (levelProb m_lvl k), mul_inv_cancel₀ hpk0.ne', one_mul]; ring
      have h3 : (levelProb m_lvl k)⁻¹ * ((2 : ℝ)⁻¹) ^ k ≤ 1 := by
        rw [inv_mul_le_iff₀ hpk0, mul_one]; exact levelProb_ge_pow_inv m_lvl k hkm
      have h4 : 12 * (levelProb m_lvl k)⁻¹ * ((2 : ℝ)⁻¹) ^ k * ((2 : ℝ)⁻¹) ^ fltJ0 P ≤ 12 * ((2 : ℝ)⁻¹) ^ fltJ0 P := by
        have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h3 (by norm_num : (0 : ℝ) ≤ 12))
          (pow_nonneg (by norm_num : (0 : ℝ) ≤ 2⁻¹) (fltJ0 P))
        linarith
      linarith
    have hsum1 : ∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * fltMseK P f inp v k ≤ (2 + 12 * (m_lvl : ℝ)) * ((2 : ℝ)⁻¹) ^ fltJ0 P := by
      calc _ ≤ ∑ k ∈ Finset.Icc 1 m_lvl, (levelProb m_lvl k * (2 * ((2 : ℝ)⁻¹) ^ fltJ0 P) + 12 * ((2 : ℝ)⁻¹) ^ fltJ0 P) :=
            Finset.sum_le_sum hterm
        _ = (∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k) * (2 * ((2 : ℝ)⁻¹) ^ fltJ0 P) +
              (m_lvl : ℝ) * (12 * ((2 : ℝ)⁻¹) ^ fltJ0 P) := by
            rw [Finset.sum_add_distrib, ← Finset.sum_mul, Finset.sum_const, Nat.card_Icc,
              show m_lvl + 1 - 1 = m_lvl by omega, nsmul_eq_mul]
        _ = (2 + 12 * (m_lvl : ℝ)) * ((2 : ℝ)⁻¹) ^ fltJ0 P := by rw [hsum_prob]; ring
    have h62 : 2 + 12 * (m_lvl : ℝ) ≤ 62 * P.L := by linarith [hm_le_5L, hL500]
    calc _ ≤ (62 * P.L) * (1 / ((P.K : ℝ) * P.L ^ 4)) :=
          le_trans hsum1 (mul_le_mul h62 h2j0_inv_le (by positivity) (by positivity))
      _ = 62 / ((P.K : ℝ) * P.L ^ 3) := by
          rw [mul_one_div, show (P.K : ℝ) * P.L ^ 4 = ((P.K : ℝ) * P.L ^ 3) * P.L by ring,
            mul_div_mul_right _ _ hL0.ne']
  have h62_tiny : 62 / ((P.K : ℝ) * P.L ^ 3) ≤ (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) := by
    have h13 : (10 : ℝ) ^ (-13 : ℤ) = 1 / 10 ^ 13 := by norm_num
    rw [h13, div_div, div_le_div_iff₀ (by positivity) (by positivity)]
    have hL3 : (62 : ℝ) * 10 ^ 13 ≤ P.L ^ 3 := by
      have h1 : (10 : ℝ) ^ (42 : ℕ) ≤ P.L ^ 3 := by
        have h := pow_le_pow_left₀ (by positivity) hL14 3
        rw [← pow_mul] at h; exact h
      have h2 : (62 : ℝ) * 10 ^ 13 ≤ (10 : ℝ) ^ (42 : ℕ) := by norm_num
      linarith only [h1, h2]
    nlinarith only [hK0, hL3]
  refine ⟨hmse_total, ?_⟩
  let Φsq := fun q => ‖radBallProj 5000 (fltRawEst P q) - v‖ ^ 2
  have hΦsq_m : Measurable Φsq := (((continuous_radBallProj (by norm_num)).measurable.comp (measurable_fltRawEst P)).sub measurable_const).norm.pow_const 2
  have hΦsq_bd : ∀ q, |Φsq q| ≤ 9000 ^ 2 := fun q => by
    dsimp [Φsq]; rw [abs_of_nonneg (sq_nonneg _)]
    exact pow_le_pow_left₀ (norm_nonneg _) (le_trans (norm_sub_le _ _) (by linarith [norm_radBallProj_le (by norm_num : (0 : ℝ) ≤ 5000) (fltRawEst P q), hv_lt4000])) 2
  have hrew : ∫ τ, ‖(filterKernel P).output inp τ - v‖ ^ 2 ∂canMeasure ((filterKernel P).toBM inp) f =
      ∫ τ, Φsq ((fltKraw P).output inp τ) ∂canMeasure ((fltKraw P).toBM inp) f := by
    rw [htoBM_raw]
    exact integral_congr_ae (Filter.Eventually.of_forall fun τ => by dsimp only; rw [hout_raw])
  rw [hrew, filterKernel_h4fold P hf inp Φsq hΦsq_m hΦsq_bd]
  have hstep_d : ∀ τd,
      (∫ τ0, ∫ τhi, ∫ τlo,
        Φsq (((K_draw.output inp τd,
          (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P) τ0),
          (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2) τhi),
          (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2 - 1) τlo)
        ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2 - 1)) f
        ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2)) f
        ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P)) f) ≤
      fltMseK P f inp v (K_draw.output inp τd).2 := fun τd =>
    filterKernel_mse_step_d P hf inp v hv_lt4000 hPad_spec τd
  have : IsProbabilityMeasure (canMeasure (K_draw.toBM inp) f) := isProbabilityMeasure_canMeasure _ hf
  have hL_d_int := filterKernel_3fold_integrable P hf inp Φsq hΦsq_m hΦsq_bd
  have hR_d_int : Integrable (fun τd => fltMseK P f inp v (K_draw.output inp τd).2) (canMeasure (K_draw.toBM inp) f) := by
    have hB : ∃ M : ℝ, ∀ k ∈ Finset.Icc 1 m_lvl, |fltMseK P f inp v k| ≤ M :=
      ⟨∑ k ∈ Finset.Icc 1 m_lvl, |fltMseK P f inp v k|,
        fun k hk => Finset.single_le_sum (f := fun k => |fltMseK P f inp v k|) (fun _ _ => abs_nonneg _) hk⟩
    obtain ⟨M, hM⟩ := hB
    exact Integrable.of_bound ((Measurable.of_discrete (f := fltMseK P f inp v)).comp
      (measurable_snd.comp (K_draw.measurable_output_at inp))).aestronglyMeasurable M
      (Filter.Eventually.of_forall fun τd => by
        rw [Real.norm_eq_abs]; exact hM _ (Finset.mem_Icc.mpr ⟨(hKdraw_out τd).2.1, (hKdraw_out τd).2.2⟩))
  have hmono_d := integral_mono hL_d_int hR_d_int hstep_d
  rw [drawLevelKernel_integral P inp hf (fltMseK P f inp v)] at hmono_d
  exact le_trans (le_trans hmono_d hmse_total) h62_tiny

/-- Per-draw 3-fold projection-bias inequality for `filterKernel_bias_aux`. -/
private lemma filterKernel_bias_step_d (P : StageParams d)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (inp : FltIn d) (v : EuclideanSpace ℝ (Fin d)) (hv_lt4000 : ‖v‖ < 4000)
    (hPad_spec : ∀ j ≤ fltJ1 P,
      (∀ τ, ‖(filterLevelPadKernel P).output (inp, j) τ‖ ≤ fltBstar + fltMa) ∧
      (∫ τ, ‖(filterLevelPadKernel P).output (inp, j) τ - v‖ ^ 2 ∂canMeasure ((filterLevelPadKernel P).toBM (inp, j)) f ≤ ((2 : ℝ)⁻¹) ^ j))
    (e : EuclideanSpace ℝ (Fin d)) (he : ‖e‖ ≤ 1)
    (τd : Transcript d 1) :
    let K_draw := drawLevelKernel P
    let m_lvl := fltNumLevels P
    let meanLvl : ℕ → EuclideanSpace ℝ (Fin d) := fun j =>
      ∫ τ, (filterLevelPadKernel P).output (inp, j) τ ∂canMeasure ((filterLevelPadKernel P).toBM (inp, j)) f
    let Φe := fun q => inner ℝ e (radBallProj 5000 (fltRawEst P q))
    (∫ τ0, ∫ τhi, ∫ τlo,
      Φe (((K_draw.output inp τd,
        (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P) τ0),
        (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2) τhi),
        (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2 - 1) τlo)
      ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2 - 1)) f
      ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2)) f
      ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P)) f) ≤
    (inner ℝ e (meanLvl (fltJ0 P)) +
      (levelProb m_lvl (K_draw.output inp τd).2)⁻¹ *
        (inner ℝ e (meanLvl (fltJ0 P + (K_draw.output inp τd).2)) - inner ℝ e (meanLvl (fltJ0 P + (K_draw.output inp τd).2 - 1)))) +
      (1 / 1000 : ℝ) * fltMseK P f inp v (K_draw.output inp τd).2 := by
  intro K_draw m_lvl meanLvl Φe
  have hm_eq : m_lvl = fltJ0 P + 2 := fltNumLevels_eq P
  have hm_ge2 : 2 ≤ m_lvl := fltNumLevels_ge_two P
  let M_lvl : ℝ := fltBstar + fltMa
  have ⟨hinp_d, _, hkm⟩ : (K_draw.output inp τd).1 = inp ∧ 1 ≤ (K_draw.output inp τd).2 ∧ (K_draw.output inp τd).2 ≤ m_lvl :=
    ⟨rfl, unifToGeomLevel_bounds m_lvl (by omega) ((τd 0).1.2.1 0)⟩
  set k := (K_draw.output inp τd).2
  rw [hinp_d]
  have hj0_le1 : fltJ0 P ≤ fltJ1 P := by unfold fltJ1; omega
  have hhi_le1 : fltJ0 P + k ≤ fltJ1 P := by unfold fltJ1; omega
  have hlo_le1 : fltJ0 P + k - 1 ≤ fltJ1 P := by unfold fltJ1; omega
  let μ0 := canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ0 P)) f
  let μhi := canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ0 P + k)) f
  let μlo := canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ0 P + k - 1)) f
  have : IsProbabilityMeasure μ0 := isProbabilityMeasure_canMeasure _ hf
  have : IsProbabilityMeasure μhi := isProbabilityMeasure_canMeasure _ hf
  have : IsProbabilityMeasure μlo := isProbabilityMeasure_canMeasure _ hf
  have hΦe_m : Measurable Φe := (innerSL ℝ e).continuous.measurable.comp ((continuous_radBallProj (by norm_num)).measurable.comp (measurable_fltRawEst P))
  have hΦe_bd : ∀ q, |Φe q| ≤ 5000 := fun q => by
    dsimp [Φe]; calc |inner ℝ e (radBallProj 5000 (fltRawEst P q))| ≤ ‖e‖ * ‖radBallProj 5000 (fltRawEst P q)‖ := abs_real_inner_le_norm _ _
      _ ≤ 1 * 5000 := mul_le_mul he (norm_radBallProj_le (by norm_num) _) (norm_nonneg _) (by norm_num)
      _ = 5000 := one_mul _
  have ⟨hL_lo, hL_hi, hL_0⟩ := filterKernel_phi_integrable_3 P hf (K_draw.output inp τd) inp k Φe hΦe_m 5000 hΦe_bd
  have ⟨hsq_lo, hsq_hi, hsq_0⟩ := filterKernel_rawSq_integrable_3 P hf inp v hv_lt4000 hPad_spec hkm
  have hpad_int : ∀ j ≤ fltJ1 P, Integrable (fun τ => (filterLevelPadKernel P).output (inp, j) τ)
      (canMeasure ((filterLevelPadKernel P).toBM (inp, j)) f) := fun j hj => by
    have : IsProbabilityMeasure (canMeasure ((filterLevelPadKernel P).toBM (inp, j)) f) :=
      isProbabilityMeasure_canMeasure _ hf
    exact Integrable.of_bound ((filterLevelPadKernel P).measurable_output_at (inp, j)).aestronglyMeasurable M_lvl
      (Filter.Eventually.of_forall fun τ => (hPad_spec j hj).1 τ)
  have hpt : ∀ τ0 τhi τlo,
      let X := (filterLevelPadKernel P).output (inp, fltJ0 P) τ0 +
        (levelProb m_lvl k)⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
          (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)
      Φe (((K_draw.output inp τd, (filterLevelPadKernel P).output (inp, fltJ0 P) τ0),
        (filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi),
        (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo) ≤
      inner ℝ e ((filterLevelPadKernel P).output (inp, fltJ0 P) τ0) +
        (levelProb m_lvl k)⁻¹ * (inner ℝ e ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi) -
          inner ℝ e ((filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) +
        (1 / 1000 : ℝ) * ‖X - v‖ ^ 2 := fun τ0 τhi τlo => by
    intro X
    have h1 : Φe (((K_draw.output inp τd, (filterLevelPadKernel P).output (inp, fltJ0 P) τ0),
        (filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi),
        (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo) =
        inner ℝ e X + inner ℝ e (radBallProj 5000 X - X) := by
      dsimp [Φe, fltRawEst, X]; rw [← inner_add_right, add_sub_cancel]
    have h2 : inner ℝ e (radBallProj 5000 X - X) ≤ (1 / 1000 : ℝ) * ‖X - v‖ ^ 2 :=
      le_trans (real_inner_le_norm _ _) (le_trans (mul_le_of_le_one_left (norm_nonneg _) he)
        (by linarith [norm_radBallProj_5000_sub_le hv_lt4000.le X]))
    have h3 : inner ℝ e X = inner ℝ e ((filterLevelPadKernel P).output (inp, fltJ0 P) τ0) +
        (levelProb m_lvl k)⁻¹ * (inner ℝ e ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi) -
          inner ℝ e ((filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) := by
      dsimp [X]; rw [inner_add_right, real_inner_smul_right, inner_sub_right]
    linarith
  have hin_int : ∀ j ≤ fltJ1 P,
      Integrable (fun τ => inner ℝ e ((filterLevelPadKernel P).output (inp, j) τ))
        (canMeasure ((filterLevelPadKernel P).toBM (inp, j)) f) := fun j hj =>
    ((innerSL ℝ e).integrable_comp (hpad_int j hj)).congr (Filter.Eventually.of_forall fun _ => rfl)
  have hin_eq : ∀ j ≤ fltJ1 P,
      ∫ τ, inner ℝ e ((filterLevelPadKernel P).output (inp, j) τ) ∂canMeasure ((filterLevelPadKernel P).toBM (inp, j)) f =
        inner ℝ e (meanLvl j) := fun j hj => (innerSL ℝ e).integral_comp_comm (hpad_int j hj)
  have hlo_s : ∀ τ0 τhi,
      ∫ τlo, Φe (((K_draw.output inp τd, (filterLevelPadKernel P).output (inp, fltJ0 P) τ0),
        (filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi), (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo) ∂μlo ≤
      inner ℝ e ((filterLevelPadKernel P).output (inp, fltJ0 P) τ0) +
        (levelProb m_lvl k)⁻¹ * (inner ℝ e ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi) -
          inner ℝ e (meanLvl (fltJ0 P + k - 1))) +
        (1 / 1000 : ℝ) * ∫ τlo, ‖((filterLevelPadKernel P).output (inp, fltJ0 P) τ0 +
          (levelProb m_lvl k)⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
            (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) - v‖ ^ 2 ∂μlo := fun τ0 τhi => by
    have hsub_lo : Integrable (fun τlo => inner ℝ e ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi) -
        inner ℝ e ((filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) μlo :=
      (integrable_const _).sub (hin_int _ hlo_le1)
    have hR1 : Integrable (fun τlo => inner ℝ e ((filterLevelPadKernel P).output (inp, fltJ0 P) τ0) +
        (levelProb m_lvl k)⁻¹ * (inner ℝ e ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi) -
          inner ℝ e ((filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo))) μlo :=
      (integrable_const _).add (hsub_lo.const_mul (levelProb m_lvl k)⁻¹)
    have hR := hR1.add ((hsq_lo τ0 τhi).const_mul (1 / 1000 : ℝ))
    have hmono := integral_mono (hL_lo τ0 τhi) hR (hpt τ0 τhi)
    simp only [Pi.add_apply] at hmono
    rw [integral_add hR1 ((hsq_lo τ0 τhi).const_mul _), integral_add (integrable_const _) (hsub_lo.const_mul _),
      integral_const, integral_const_mul, integral_sub (integrable_const _) (hin_int _ hlo_le1),
      integral_const, probReal_univ, one_smul, one_smul, hin_eq _ hlo_le1, integral_const_mul] at hmono
    exact hmono
  have hhi_s : ∀ τ0,
      ∫ τhi, ∫ τlo, Φe (((K_draw.output inp τd, (filterLevelPadKernel P).output (inp, fltJ0 P) τ0),
        (filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi), (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo) ∂μlo ∂μhi ≤
      inner ℝ e ((filterLevelPadKernel P).output (inp, fltJ0 P) τ0) +
        (levelProb m_lvl k)⁻¹ * (inner ℝ e (meanLvl (fltJ0 P + k)) - inner ℝ e (meanLvl (fltJ0 P + k - 1))) +
        (1 / 1000 : ℝ) * ∫ τhi, ∫ τlo, ‖((filterLevelPadKernel P).output (inp, fltJ0 P) τ0 +
          (levelProb m_lvl k)⁻¹ • ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi -
            (filterLevelPadKernel P).output (inp, fltJ0 P + k - 1) τlo)) - v‖ ^ 2 ∂μlo ∂μhi := fun τ0 => by
    have hsub_hi : Integrable (fun τhi => inner ℝ e ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi) -
        inner ℝ e (meanLvl (fltJ0 P + k - 1))) μhi :=
      (hin_int _ hhi_le1).sub (integrable_const _)
    have hR1 : Integrable (fun τhi => inner ℝ e ((filterLevelPadKernel P).output (inp, fltJ0 P) τ0) +
        (levelProb m_lvl k)⁻¹ * (inner ℝ e ((filterLevelPadKernel P).output (inp, fltJ0 P + k) τhi) -
          inner ℝ e (meanLvl (fltJ0 P + k - 1)))) μhi :=
      (integrable_const _).add (hsub_hi.const_mul (levelProb m_lvl k)⁻¹)
    have hR := hR1.add ((hsq_hi τ0).const_mul (1 / 1000 : ℝ))
    have hmono := integral_mono (hL_hi τ0) hR (hlo_s τ0)
    simp only [Pi.add_apply] at hmono
    rw [integral_add hR1 ((hsq_hi τ0).const_mul _), integral_add (integrable_const _) (hsub_hi.const_mul _),
      integral_const, integral_const_mul, integral_sub (hin_int _ hhi_le1) (integrable_const _),
      integral_const, probReal_univ, one_smul, one_smul, hin_eq _ hhi_le1, integral_const_mul] at hmono
    exact hmono
  have hR1_0 : Integrable (fun τ0 => inner ℝ e ((filterLevelPadKernel P).output (inp, fltJ0 P) τ0) +
      (levelProb m_lvl k)⁻¹ * (inner ℝ e (meanLvl (fltJ0 P + k)) - inner ℝ e (meanLvl (fltJ0 P + k - 1)))) μ0 :=
    (hin_int _ hj0_le1).add (integrable_const _)
  have hR0 := hR1_0.add (hsq_0.const_mul (1 / 1000 : ℝ))
  have hmono := integral_mono hL_0 hR0 hhi_s
  simp only [Pi.add_apply] at hmono
  rw [integral_add hR1_0 (hsq_0.const_mul _), integral_add (hin_int _ hj0_le1) (integrable_const _),
    hin_eq _ hj0_le1, integral_const, probReal_univ, one_smul, integral_const_mul] at hmono
  exact hmono

private lemma filterKernel_bias_aux (P : StageParams d) (hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (inp : FltIn d) (v : EuclideanSpace ℝ (Fin d)) (hv_lt4000 : ‖v‖ < 4000)
    (hPad_spec : ∀ j ≤ fltJ1 P,
      (∀ τ, ‖(filterLevelPadKernel P).output (inp, j) τ‖ ≤ fltBstar + fltMa) ∧
      (∫ τ, ‖(filterLevelPadKernel P).output (inp, j) τ - v‖ ^ 2 ∂canMeasure ((filterLevelPadKernel P).toBM (inp, j)) f ≤ ((2 : ℝ)⁻¹) ^ j))
    (hmse_total : ∑ k ∈ Finset.Icc 1 (fltNumLevels P), levelProb (fltNumLevels P) k * fltMseK P f inp v k ≤
      62 / ((P.K : ℝ) * P.L ^ 3)) :
    ‖(∫ τ, (filterKernel P).output inp τ ∂canMeasure ((filterKernel P).toBM inp) f) - v‖ ≤ (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) := by
  have hL500 : 500000 ≤ P.L := by linarith
  have hL0 := P.L_pos; have hL1 := P.L_ge_one; have hK0 := stageK_pos P
  let μ := canMeasure ((filterKernel P).toBM inp) f
  have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure _ hf
  let m_lvl := fltNumLevels P
  have hm_eq : m_lvl = fltJ0 P + 2 := fltNumLevels_eq P
  have hm_ge2 : 2 ≤ m_lvl := fltNumLevels_ge_two P
  let M_lvl : ℝ := fltBstar + fltMa
  let K_draw := drawLevelKernel P
  have hKdraw_out : ∀ τ : Transcript d 1,
      (K_draw.output inp τ).1 = inp ∧ 1 ≤ (K_draw.output inp τ).2 ∧ (K_draw.output inp τ).2 ≤ m_lvl := fun τ =>
    ⟨rfl, unifToGeomLevel_bounds m_lvl (by omega) ((τ 0).1.2.1 0)⟩
  have htoBM_raw : (filterKernel P).toBM inp = (fltKraw P).toBM inp := by
    unfold filterKernel fltKraw fltK0 fltKhi fltKlo; exact HaltingKernel.toBM_mapOut _ _ _ _
  have hout_raw : ∀ τ, (filterKernel P).output inp τ = radBallProj 5000 (fltRawEst P ((fltKraw P).output inp τ)) := fun τ => by
    unfold filterKernel fltKraw fltK0 fltKhi fltKlo fltRawEst; exact HaltingKernel.output_mapOut _ _ _ _ _
  have ⟨hKL4_le, _, _⟩ := fltJ0_bounds P hL500
  have h2j0_inv_le : ((2 : ℝ)⁻¹) ^ fltJ0 P ≤ 1 / ((P.K : ℝ) * P.L ^ 4) := by
    rw [inv_pow, one_div]; exact inv_anti₀ (by positivity) hKL4_le
  have hsum_prob : ∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k = 1 := by
    have := integral_unif01_unifToGeomLevel m_lvl (by omega) (fun _ => (1 : ℝ))
    simp only [integral_const, probReal_univ, one_smul, mul_one] at this; exact this.symm
  have h62_tiny : 62 / ((P.K : ℝ) * P.L ^ 3) ≤ (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) := by
    have h13 : (10 : ℝ) ^ (-13 : ℤ) = 1 / 10 ^ 13 := by norm_num
    rw [h13, div_div, div_le_div_iff₀ (by positivity) (by positivity)]
    have hL3 : (62 : ℝ) * 10 ^ 13 ≤ P.L ^ 3 := by
      have h1 : (10 : ℝ) ^ (42 : ℕ) ≤ P.L ^ 3 := by
        have h := pow_le_pow_left₀ (by positivity) hL14 3
        rw [← pow_mul] at h; exact h
      have h2 : (62 : ℝ) * 10 ^ 13 ≤ (10 : ℝ) ^ (42 : ℕ) := by norm_num
      linarith only [h1, h2]
    nlinarith only [hK0, hL3]
  let meanLvl : ℕ → EuclideanSpace ℝ (Fin d) := fun j =>
    ∫ τ, (filterLevelPadKernel P).output (inp, j) τ ∂canMeasure ((filterLevelPadKernel P).toBM (inp, j)) f
  have hpad_int : ∀ j ≤ fltJ1 P, Integrable (fun τ => (filterLevelPadKernel P).output (inp, j) τ)
      (canMeasure ((filterLevelPadKernel P).toBM (inp, j)) f) := fun j hj => by
    have : IsProbabilityMeasure (canMeasure ((filterLevelPadKernel P).toBM (inp, j)) f) :=
      isProbabilityMeasure_canMeasure _ hf
    exact Integrable.of_bound ((filterLevelPadKernel P).measurable_output_at (inp, j)).aestronglyMeasurable M_lvl
      (Filter.Eventually.of_forall fun τ => (hPad_spec j hj).1 τ)
  have h1_norm : ∀ τ, ‖(filterKernel P).output inp τ‖ ≤ 5000 := fun τ => by
    rw [hout_raw]; exact norm_radBallProj_le (by norm_num) _
  have hv_hat_int : Integrable (fun τ => (filterKernel P).output inp τ) μ :=
    Integrable.of_bound ((filterKernel P).measurable_output_at inp).aestronglyMeasurable 5000
      (Filter.Eventually.of_forall h1_norm)
  have hshift_le : ‖(∫ τ, (filterKernel P).output inp τ ∂μ) - meanLvl (fltJ1 P)‖ ≤
      (1 / 1000 : ℝ) * (∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * fltMseK P f inp v k) := by
    have hdir : ∀ e : EuclideanSpace ℝ (Fin d), ‖e‖ ≤ 1 →
        inner ℝ e ((∫ τ, (filterKernel P).output inp τ ∂μ) - meanLvl (fltJ1 P)) ≤
          (1 / 1000 : ℝ) * (∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * fltMseK P f inp v k) := fun e he => by
      let Φe := fun q => inner ℝ e (radBallProj 5000 (fltRawEst P q))
      have hΦe_m : Measurable Φe := (innerSL ℝ e).continuous.measurable.comp ((continuous_radBallProj (by norm_num)).measurable.comp (measurable_fltRawEst P))
      have hΦe_bd : ∀ q, |Φe q| ≤ 5000 := fun q => by
        dsimp [Φe]; calc |inner ℝ e (radBallProj 5000 (fltRawEst P q))| ≤ ‖e‖ * ‖radBallProj 5000 (fltRawEst P q)‖ := abs_real_inner_le_norm _ _
          _ ≤ 1 * 5000 := mul_le_mul he (norm_radBallProj_le (by norm_num) _) (norm_nonneg _) (by norm_num)
          _ = 5000 := one_mul _
      have hL_eq : inner ℝ e (∫ τ, (filterKernel P).output inp τ ∂μ) = ∫ τ, Φe ((fltKraw P).output inp τ) ∂canMeasure ((fltKraw P).toBM inp) f := by
        have hcomm := (innerSL ℝ e).integral_comp_comm hv_hat_int
        change (innerSL ℝ e) (∫ τ, (filterKernel P).output inp τ ∂μ) = _
        have hμ_eq : μ = canMeasure ((fltKraw P).toBM inp) f := by dsimp [μ]; rw [htoBM_raw]
        rw [← hcomm, hμ_eq]
        exact integral_congr_ae (Filter.Eventually.of_forall fun τ => by dsimp [Φe]; rw [hout_raw])
      rw [inner_sub_right, hL_eq, filterKernel_h4fold P hf inp Φe hΦe_m hΦe_bd]
      let φ_mean : ℕ → ℝ := fun k =>
        inner ℝ e (meanLvl (fltJ0 P)) + (levelProb m_lvl k)⁻¹ * (inner ℝ e (meanLvl (fltJ0 P + k)) - inner ℝ e (meanLvl (fltJ0 P + k - 1)))
      have htele_e : ∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * φ_mean k = inner ℝ e (meanLvl (fltJ1 P)) := by
        have hterm : ∀ k ∈ Finset.Icc 1 m_lvl,
            levelProb m_lvl k * φ_mean k =
              levelProb m_lvl k * inner ℝ e (meanLvl (fltJ0 P)) +
                (inner ℝ e (meanLvl (fltJ0 P + k)) - inner ℝ e (meanLvl (fltJ0 P + k - 1))) := fun k _ => by
          dsimp [φ_mean]
          rw [mul_add, ← mul_assoc, mul_inv_cancel₀ (levelProb_pos m_lvl k).ne', one_mul]
        rw [Finset.sum_congr rfl hterm, Finset.sum_add_distrib, ← Finset.sum_mul, hsum_prob, one_mul]
        have hsum_t : ∀ r : ℕ, ∑ k ∈ Finset.Icc 1 r, (inner ℝ e (meanLvl (fltJ0 P + k)) - inner ℝ e (meanLvl (fltJ0 P + k - 1))) =
            inner ℝ e (meanLvl (fltJ0 P + r)) - inner ℝ e (meanLvl (fltJ0 P)) := by
          intro r; induction r with
          | zero => simp
          | succ r ihr =>
              have hIcc : Finset.Icc 1 (r + 1) = insert (r + 1) (Finset.Icc 1 r) := by
                ext x; simp only [Finset.mem_Icc, Finset.mem_insert]; omega
              rw [hIcc, Finset.sum_insert (by simp), ihr, show fltJ0 P + (r + 1) - 1 = fltJ0 P + r by omega]; ring
        rw [hsum_t m_lvl, show fltJ0 P + m_lvl = fltJ1 P by rw [hm_eq]; unfold fltJ1; omega]; ring
      have hstep_d : ∀ τd,
          (∫ τ0, ∫ τhi, ∫ τlo,
            Φe (((K_draw.output inp τd,
              (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P) τ0),
              (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2) τhi),
              (filterLevelPadKernel P).output ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2 - 1) τlo)
            ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2 - 1)) f
            ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P + (K_draw.output inp τd).2)) f
            ∂canMeasure ((filterLevelPadKernel P).toBM ((K_draw.output inp τd).1, fltJ0 P)) f) ≤
          φ_mean (K_draw.output inp τd).2 + (1 / 1000 : ℝ) * fltMseK P f inp v (K_draw.output inp τd).2 := fun τd =>
        filterKernel_bias_step_d P hf inp v hv_lt4000 hPad_spec e he τd
      have : IsProbabilityMeasure (canMeasure (K_draw.toBM inp) f) := isProbabilityMeasure_canMeasure _ hf
      have hLd_int := filterKernel_3fold_integrable P hf inp Φe hΦe_m hΦe_bd
      have hRd_int : Integrable (fun τd => φ_mean (K_draw.output inp τd).2 + (1 / 1000 : ℝ) * fltMseK P f inp v (K_draw.output inp τd).2)
          (canMeasure (K_draw.toBM inp) f) := by
        let g := fun k => φ_mean k + (1 / 1000 : ℝ) * fltMseK P f inp v k
        have hB : ∃ M : ℝ, ∀ k ∈ Finset.Icc 1 m_lvl, |g k| ≤ M :=
          ⟨∑ k ∈ Finset.Icc 1 m_lvl, |g k|, fun k hk => Finset.single_le_sum (f := fun k => |g k|) (fun _ _ => abs_nonneg _) hk⟩
        obtain ⟨M, hM⟩ := hB
        exact Integrable.of_bound ((Measurable.of_discrete (f := g)).comp
          (measurable_snd.comp (K_draw.measurable_output_at inp))).aestronglyMeasurable M
          (Filter.Eventually.of_forall fun τd => by
            rw [Real.norm_eq_abs]; exact hM _ (Finset.mem_Icc.mpr ⟨(hKdraw_out τd).2.1, (hKdraw_out τd).2.2⟩))
      have hmono := integral_mono hLd_int hRd_int hstep_d
      rw [drawLevelKernel_integral P inp hf (fun k => φ_mean k + (1 / 1000 : ℝ) * fltMseK P f inp v k)] at hmono
      have hsp : ∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * (φ_mean k + (1 / 1000 : ℝ) * fltMseK P f inp v k) =
          (∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * φ_mean k) +
            (1 / 1000 : ℝ) * (∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * fltMseK P f inp v k) := by
        rw [Finset.mul_sum, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun _ _ => by ring
      rw [hsp, htele_e] at hmono; linarith
    set δ := (∫ τ, (filterKernel P).output inp τ ∂μ) - meanLvl (fltJ1 P)
    by_cases hδ0 : δ = 0
    · rw [hδ0, norm_zero]
      exact mul_nonneg (by norm_num) (Finset.sum_nonneg fun k _ => mul_nonneg (levelProb_pos _ _).le
        (integral_nonneg fun _ => integral_nonneg fun _ => integral_nonneg fun _ => sq_nonneg _))
    · have hnorm_pos : 0 < ‖δ‖ := norm_pos_iff.mpr hδ0
      have he1 : ‖‖δ‖⁻¹ • δ‖ ≤ 1 := by
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hnorm_pos), inv_mul_cancel₀ hnorm_pos.ne']
      have h1 := hdir (‖δ‖⁻¹ • δ) he1
      rw [real_inner_smul_left, real_inner_self_eq_norm_sq,
        show ‖δ‖⁻¹ * ‖δ‖ ^ 2 = ‖δ‖ by rw [sq, ← mul_assoc, inv_mul_cancel₀ hnorm_pos.ne', one_mul]] at h1
      exact h1
  have hmean_j1 : ‖meanLvl (fltJ1 P) - v‖ ≤ (1 / 2 : ℝ) / ((P.K : ℝ) * P.L ^ 4) := by
    let μ1 := canMeasure ((filterLevelPadKernel P).toBM (inp, fltJ1 P)) f
    have : IsProbabilityMeasure μ1 := isProbabilityMeasure_canMeasure _ hf
    have hsub_eq : meanLvl (fltJ1 P) - v = ∫ τ, ((filterLevelPadKernel P).output (inp, fltJ1 P) τ - v) ∂μ1 := by
      rw [integral_sub (hpad_int _ le_rfl) (integrable_const v), integral_const, probReal_univ, one_smul]
    have hsq_j1 : ‖meanLvl (fltJ1 P) - v‖ ^ 2 ≤ ((2 : ℝ)⁻¹) ^ fltJ1 P := by
      have h1 : ‖meanLvl (fltJ1 P) - v‖ ≤ ∫ τ, ‖(filterLevelPadKernel P).output (inp, fltJ1 P) τ - v‖ ∂μ1 := by
        rw [hsub_eq]; exact norm_integral_le_integral_norm _
      have hnorm_int : Integrable (fun τ => ‖(filterLevelPadKernel P).output (inp, fltJ1 P) τ - v‖) μ1 :=
        Integrable.of_bound ((((filterLevelPadKernel P).measurable_output_at (inp, fltJ1 P)).sub measurable_const).norm).aestronglyMeasurable
          (M_lvl + 4000) (Filter.Eventually.of_forall fun τ => by
            rw [Real.norm_eq_abs, abs_of_nonneg (norm_nonneg _)]
            exact le_trans (norm_sub_le _ _) (by linarith [(hPad_spec _ le_rfl).1 τ]))
      have hsq_int : Integrable (fun τ => ‖(filterLevelPadKernel P).output (inp, fltJ1 P) τ - v‖ ^ 2) μ1 :=
        Integrable.of_bound ((((filterLevelPadKernel P).measurable_output_at (inp, fltJ1 P)).sub measurable_const).norm.pow_const 2).aestronglyMeasurable
          ((M_lvl + 4000) ^ 2) (Filter.Eventually.of_forall fun τ => by
            rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
            exact pow_le_pow_left₀ (norm_nonneg _) (le_trans (norm_sub_le _ _) (by linarith [(hPad_spec _ le_rfl).1 τ])) 2)
      have hcs : (∫ τ, ‖(filterLevelPadKernel P).output (inp, fltJ1 P) τ - v‖ ∂μ1) ^ 2 ≤
          ∫ τ, ‖(filterLevelPadKernel P).output (inp, fltJ1 P) τ - v‖ ^ 2 ∂μ1 := by
        set c := ∫ τ, ‖(filterLevelPadKernel P).output (inp, fltJ1 P) τ - v‖ ∂μ1
        have hnn : 0 ≤ ∫ τ, (‖(filterLevelPadKernel P).output (inp, fltJ1 P) τ - v‖ - c) ^ 2 ∂μ1 :=
          integral_nonneg fun _ => sq_nonneg _
        have hexp : ∀ τ, (‖(filterLevelPadKernel P).output (inp, fltJ1 P) τ - v‖ - c) ^ 2 =
            ‖(filterLevelPadKernel P).output (inp, fltJ1 P) τ - v‖ ^ 2 -
              2 * c * ‖(filterLevelPadKernel P).output (inp, fltJ1 P) τ - v‖ + c ^ 2 := fun _ => by ring
        simp_rw [hexp] at hnn
        have hsub_int : Integrable (fun τ => ‖(filterLevelPadKernel P).output (inp, fltJ1 P) τ - v‖ ^ 2 -
            2 * c * ‖(filterLevelPadKernel P).output (inp, fltJ1 P) τ - v‖) μ1 :=
          hsq_int.sub (hnorm_int.const_mul (2 * c))
        rw [integral_add hsub_int (integrable_const _),
          integral_sub hsq_int (hnorm_int.const_mul (2 * c)), integral_const_mul,
          integral_const, probReal_univ, one_smul] at hnn
        linarith
      exact le_trans (pow_le_pow_left₀ (norm_nonneg _) h1 2) (le_trans hcs (hPad_spec _ le_rfl).2)
    have hsqrt := Real.sqrt_le_sqrt hsq_j1
    rw [Real.sqrt_sq (norm_nonneg _)] at hsqrt
    have hpow_half : Real.sqrt (((2 : ℝ)⁻¹) ^ fltJ1 P) = (1 / 2 : ℝ) * ((2 : ℝ)⁻¹) ^ fltJ0 P := by
      unfold fltJ1
      have hrew : ((2 : ℝ)⁻¹) ^ (2 * fltJ0 P + 2) = ((1 / 2 : ℝ) * ((2 : ℝ)⁻¹) ^ fltJ0 P) ^ 2 := by
        rw [mul_pow, ← pow_mul, mul_comm (fltJ0 P) 2, pow_add, mul_comm (((2 : ℝ)⁻¹) ^ (2 * fltJ0 P))]
        congr 1; norm_num
      rw [hrew, Real.sqrt_sq (by positivity)]
    rw [hpow_half] at hsqrt
    calc ‖meanLvl (fltJ1 P) - v‖ ≤ (1 / 2 : ℝ) * ((2 : ℝ)⁻¹) ^ fltJ0 P := hsqrt
      _ ≤ (1 / 2 : ℝ) * (1 / ((P.K : ℝ) * P.L ^ 4)) := mul_le_mul_of_nonneg_left h2j0_inv_le (by norm_num)
      _ = (1 / 2 : ℝ) / ((P.K : ℝ) * P.L ^ 4) := by ring
  have htri : ‖(∫ τ, (filterKernel P).output inp τ ∂μ) - v‖ ≤
      ‖(∫ τ, (filterKernel P).output inp τ ∂μ) - meanLvl (fltJ1 P)‖ + ‖meanLvl (fltJ1 P) - v‖ := by
    have : (∫ τ, (filterKernel P).output inp τ ∂μ) - v =
        ((∫ τ, (filterKernel P).output inp τ ∂μ) - meanLvl (fltJ1 P)) + (meanLvl (fltJ1 P) - v) := by abel
    rw [this]; exact norm_add_le _ _
  have hterm1 : (1 / 1000 : ℝ) * (∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * fltMseK P f inp v k) ≤
      (1 / 2 : ℝ) * ((10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) := by
    have h1 := mul_le_mul_of_nonneg_left (le_trans hmse_total h62_tiny) (by norm_num : (0 : ℝ) ≤ 1 / 1000)
    linarith [show 0 ≤ (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) by positivity]
  have hterm2 : (1 / 2 : ℝ) / ((P.K : ℝ) * P.L ^ 4) ≤ (1 / 2 : ℝ) * ((10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) := by
    have h13 : (10 : ℝ) ^ (-13 : ℤ) = 1 / 10 ^ 13 := by norm_num
    rw [h13, show (1 / 2 : ℝ) * (1 / 10 ^ 13 / (P.K : ℝ)) = (1 / 2 : ℝ) / ((P.K : ℝ) * 10 ^ 13) by ring]
    refine div_le_div_of_nonneg_left (by norm_num) (by positivity) ?_
    have hL4 : (10 : ℝ) ^ 13 ≤ P.L ^ 4 := le_trans (by linarith) (le_self_pow₀ hL1 (by norm_num))
    exact mul_le_mul_of_nonneg_left hL4 hK0.le
  linarith

private lemma filterKernel_cost_aux (P : StageParams d) (hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (hgf : GoodFrame P f c m A) {f_r : ℝ} {u a : EuclideanSpace ℝ (Fin d)}
    (hPad_cost : ∀ j ≤ fltJ1 P,
      ∫ τ, (filterLevelPadKernel P).activeCost ((m, A, f_r, u, a), j) f τ
        ∂canMeasure ((filterLevelPadKernel P).toBM ((m, A, f_r, u, a), j)) f ≤
      40 * (fltSteps P j : ℝ) * P.h * P.L) :
    let inp : FltIn d := (m, A, f_r, u, a)
    ∫ τ, (filterKernel P).activeCost inp f τ ∂canMeasure ((filterKernel P).toBM inp) f ≤
      (10 : ℝ) ^ (26 : ℕ) * (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h := by
  intro inp
  have hL500 : 500000 ≤ P.L := by linarith
  have hd0 := P.d_pos; have hd1 := P.d_ge_one; have hL0 := P.L_pos; have hL1 := P.L_ge_one
  have hh0 := P.h_pos; have hh1 := P.h_le_cent; have hK0 := stageK_pos P; have hK1 := stageK_ge_one P
  let m_lvl := fltNumLevels P
  have hm_eq : m_lvl = fltJ0 P + 2 := fltNumLevels_eq P
  have hm_ge2 : 2 ≤ m_lvl := fltNumLevels_ge_two P
  let K_draw := drawLevelKernel P; let K_0 := fltK0 P; let K_hi := fltKhi P; let K_lo := fltKlo P
  have hKdraw_out : ∀ τ : Transcript d 1,
      (K_draw.output inp τ).1 = inp ∧ 1 ≤ (K_draw.output inp τ).2 ∧ (K_draw.output inp τ).2 ≤ m_lvl := fun τ =>
    ⟨rfl, unifToGeomLevel_bounds m_lvl (by omega) ((τ 0).1.2.1 0)⟩
  have hK0_out_eq : ∀ p τ, K_0.output p τ = (p, (filterLevelPadKernel P).output (p.1, fltJ0 P) τ) := fun p τ => by
    dsimp [K_0, fltK0]; rw [HaltingKernel.output_withInput, HaltingKernel.output_comapIn]
  have hKhi_out_eq : ∀ q τ, K_hi.output q τ = (q, (filterLevelPadKernel P).output (q.1.1, fltJ0 P + q.1.2) τ) := fun q τ => by
    dsimp [K_hi, fltKhi]; rw [HaltingKernel.output_withInput, HaltingKernel.output_comapIn]
  have hK0_toBM : ∀ p, K_0.toBM p = (filterLevelPadKernel P).toBM (p.1, fltJ0 P) := fun p => by
    dsimp [K_0, fltK0]; rw [HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]
  have hKhi_toBM : ∀ q, K_hi.toBM q = (filterLevelPadKernel P).toBM (q.1.1, fltJ0 P + q.1.2) := fun q => by
    dsimp [K_hi, fltKhi]; rw [HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]
  have hKlo_toBM : ∀ r, K_lo.toBM r = (filterLevelPadKernel P).toBM (r.1.1.1, fltJ0 P + r.1.1.2 - 1) := fun r => by
    dsimp [K_lo, fltKlo]; rw [HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]
  have htoBM_raw : (filterKernel P).toBM inp = (fltKraw P).toBM inp := by
    unfold filterKernel fltKraw fltK0 fltKhi fltKlo; exact HaltingKernel.toBM_mapOut _ _ _ _
  have hcost_raw : ∀ τ, (filterKernel P).activeCost inp f τ = (fltKraw P).activeCost inp f τ := fun τ => by
    unfold filterKernel fltKraw fltK0 fltKhi fltKlo; exact HaltingKernel.activeCost_mapOut _ _ _ _ _ _
  have ⟨_, h2j0_le, hj0_le⟩ := fltJ0_bounds P hL500
  have hm_le_5L : (m_lvl : ℝ) ≤ 5 * P.L := by
    have : (m_lvl : ℝ) = (fltJ0 P : ℝ) + 2 := by rw [hm_eq]; push_cast; ring
    linarith [hL500]
  have hrew : ∫ τ, (filterKernel P).activeCost inp f τ ∂canMeasure ((filterKernel P).toBM inp) f =
      ∫ τ, (fltKraw P).activeCost inp f τ ∂canMeasure ((fltKraw P).toBM inp) f := by
    rw [htoBM_raw]
    exact integral_congr_ae (Filter.Eventually.of_forall fun τ => hcost_raw τ)
  rw [hrew]
  change ∫ τ : Transcript d (1 + 1 * fltSteps P (fltJ1 P) + 1 * fltSteps P (fltJ1 P) + 1 * fltSteps P (fltJ1 P)),
      ((((K_draw.comp K_0).comp K_hi).comp K_lo).activeCost inp f τ)
      ∂canMeasure ((((K_draw.comp K_0).comp K_hi).comp K_lo).toBM inp) f ≤ _
  rw [HaltingKernel.expected_activeCost_comp ((K_draw.comp K_0).comp K_hi) K_lo inp hf,
    HaltingKernel.expected_activeCost_comp (K_draw.comp K_0) K_hi inp hf,
    HaltingKernel.expected_activeCost_comp K_draw K_0 inp hf]
  have : IsProbabilityMeasure (canMeasure (K_draw.toBM inp) f) := isProbabilityMeasure_canMeasure _ hf
  have hc_draw : ∫ τ, K_draw.activeCost inp f τ ∂canMeasure (K_draw.toBM inp) f ≤ 2 * P.h := by
    calc _ ≤ ∫ _τ, (2 * P.h) ∂canMeasure (K_draw.toBM inp) f :=
          integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ => K_draw.activeCost_nonneg inp hf τ)
            (integrable_const _) (Filter.Eventually.of_forall fun τ => drawLevelKernel_activeCost_le P hf hgf τ)
      _ = 2 * P.h := by simp
  have hc_0 : ∫ τd, ∫ τ0, K_0.activeCost (K_draw.output inp τd) f τ0 ∂canMeasure (K_0.toBM (K_draw.output inp τd)) f
        ∂canMeasure (K_draw.toBM inp) f ≤ 40 * (fltSteps P (fltJ0 P) : ℝ) * P.h * P.L := by
    have hpt : ∀ τd, ∫ τ0, K_0.activeCost (K_draw.output inp τd) f τ0 ∂canMeasure (K_0.toBM (K_draw.output inp τd)) f ≤
        40 * (fltSteps P (fltJ0 P) : ℝ) * P.h * P.L := fun τd => by
      have h1 : ∀ τ0, K_0.activeCost (K_draw.output inp τd) f τ0 =
          (filterLevelPadKernel P).activeCost (inp, fltJ0 P) f τ0 := fun τ0 => by
        dsimp [K_0, fltK0]
        rw [HaltingKernel.activeCost_withInput, HaltingKernel.activeCost_comapIn, (hKdraw_out τd).1]
      have h2 : K_0.toBM (K_draw.output inp τd) = (filterLevelPadKernel P).toBM (inp, fltJ0 P) := by
        rw [hK0_toBM, (hKdraw_out τd).1]
      simp_rw [h1, h2]; exact hPad_cost (fltJ0 P) (by unfold fltJ1; omega)
    calc _ ≤ ∫ _τd, (40 * (fltSteps P (fltJ0 P) : ℝ) * P.h * P.L) ∂canMeasure (K_draw.toBM inp) f :=
          integral_mono_of_nonneg (Filter.Eventually.of_forall fun τd => integral_nonneg fun τ0 => K_0.activeCost_nonneg _ hf τ0)
            (integrable_const _) (Filter.Eventually.of_forall hpt)
      _ = 40 * (fltSteps P (fltJ0 P) : ℝ) * P.h * P.L := by simp
  let cHi : (FltIn d × ℕ) × EuclideanSpace ℝ (Fin d) → ℝ := fun q =>
    ∫ τhi, K_hi.activeCost q f τhi ∂canMeasure (K_hi.toBM q) f
  have hcHi_m : Measurable cHi := K_hi.measurable_expected_activeCost hf
  have hcHi_bd : ∀ q, |cHi q| ≤ (1 * fltSteps P (fltJ1 P) : ℝ) := fun q => by
    have : IsProbabilityMeasure (canMeasure (K_hi.toBM q) f) := isProbabilityMeasure_canMeasure _ hf
    rw [abs_of_nonneg (integral_nonneg fun τ => K_hi.activeCost_nonneg q hf τ)]
    calc _ ≤ ∫ _τ, ((1 * fltSteps P (fltJ1 P) : ℕ) : ℝ) ∂canMeasure (K_hi.toBM q) f :=
          integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ => K_hi.activeCost_nonneg q hf τ)
            (integrable_const _) (Filter.Eventually.of_forall fun τ => K_hi.activeCost_le_budget q hf τ)
      _ = (1 * fltSteps P (fltJ1 P) : ℝ) := by simp
  have hc_hi : ∫ τ, cHi ((K_draw.comp K_0).output inp τ) ∂canMeasure ((K_draw.comp K_0).toBM inp) f ≤
      ∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * (40 * (fltSteps P (fltJ0 P + k) : ℝ) * P.h * P.L) := by
    rw [HaltingKernel.integral_comp_out K_draw K_0 inp hf hcHi_m hcHi_bd]
    have hstep : ∀ τd, ∫ τ0, cHi (K_0.output (K_draw.output inp τd) τ0) ∂canMeasure (K_0.toBM (K_draw.output inp τd)) f ≤
        40 * (fltSteps P (fltJ0 P + (K_draw.output inp τd).2) : ℝ) * P.h * P.L := fun τd => by
      have : IsProbabilityMeasure (canMeasure (K_0.toBM (K_draw.output inp τd)) f) := isProbabilityMeasure_canMeasure _ hf
      have h1 : ∀ τ0, cHi (K_0.output (K_draw.output inp τd) τ0) ≤
          40 * (fltSteps P (fltJ0 P + (K_draw.output inp τd).2) : ℝ) * P.h * P.L := fun τ0 => by
        dsimp [cHi]; rw [hKhi_toBM, hK0_out_eq, (hKdraw_out τd).1]
        have hact : ∀ τhi, K_hi.activeCost ((K_draw.output inp τd), (filterLevelPadKernel P).output (inp, fltJ0 P) τ0) f τhi =
            (filterLevelPadKernel P).activeCost (inp, fltJ0 P + (K_draw.output inp τd).2) f τhi := fun τhi => by
          dsimp [K_hi, fltKhi]
          rw [HaltingKernel.activeCost_withInput, HaltingKernel.activeCost_comapIn, (hKdraw_out τd).1]
        simp_rw [hact]
        exact hPad_cost (fltJ0 P + (K_draw.output inp τd).2) (by have := (hKdraw_out τd).2.2; unfold fltJ1; omega)
      calc _ ≤ ∫ _τ0, (40 * (fltSteps P (fltJ0 P + (K_draw.output inp τd).2) : ℝ) * P.h * P.L) ∂_ :=
            integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ0 => integral_nonneg fun τ => K_hi.activeCost_nonneg _ hf τ)
              (integrable_const _) (Filter.Eventually.of_forall h1)
        _ = _ := by simp
    have hR_int : Integrable (fun τd => 40 * (fltSteps P (fltJ0 P + (K_draw.output inp τd).2) : ℝ) * P.h * P.L)
        (canMeasure (K_draw.toBM inp) f) :=
      Integrable.of_bound ((Measurable.of_discrete (f := fun k => 40 * (fltSteps P (fltJ0 P + k) : ℝ) * P.h * P.L)).comp
        (measurable_snd.comp (K_draw.measurable_output_at inp))).aestronglyMeasurable
        (40 * (fltSteps P (fltJ1 P) : ℝ) * P.h * P.L) (Filter.Eventually.of_forall fun τd => by
          rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
          have hle : fltSteps P (fltJ0 P + (K_draw.output inp τd).2) ≤ fltSteps P (fltJ1 P) :=
            fltSteps_mono P (by have := (hKdraw_out τd).2.2; unfold fltJ1; omega)
          exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_left (Nat.cast_le.mpr hle) (by norm_num)) hh0.le) hL0.le)
    have hmono := integral_mono_of_nonneg
      (Filter.Eventually.of_forall fun τd => integral_nonneg fun τ0 => integral_nonneg fun τ => K_hi.activeCost_nonneg _ hf τ)
      hR_int (Filter.Eventually.of_forall hstep)
    rwa [drawLevelKernel_integral P inp hf (fun k => 40 * (fltSteps P (fltJ0 P + k) : ℝ) * P.h * P.L)] at hmono
  let cLo : (((FltIn d × ℕ) × EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d)) → ℝ := fun r =>
    ∫ τlo, K_lo.activeCost r f τlo ∂canMeasure (K_lo.toBM r) f
  have hcLo_m : Measurable cLo := K_lo.measurable_expected_activeCost hf
  have hcLo_bd : ∀ r, |cLo r| ≤ (1 * fltSteps P (fltJ1 P) : ℝ) := fun r => by
    have : IsProbabilityMeasure (canMeasure (K_lo.toBM r) f) := isProbabilityMeasure_canMeasure _ hf
    rw [abs_of_nonneg (integral_nonneg fun τ => K_lo.activeCost_nonneg r hf τ)]
    calc _ ≤ ∫ _τ, ((1 * fltSteps P (fltJ1 P) : ℕ) : ℝ) ∂canMeasure (K_lo.toBM r) f :=
          integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ => K_lo.activeCost_nonneg r hf τ)
            (integrable_const _) (Filter.Eventually.of_forall fun τ => K_lo.activeCost_le_budget r hf τ)
      _ = (1 * fltSteps P (fltJ1 P) : ℝ) := by simp
  have hc_lo : ∫ τ, cLo (((K_draw.comp K_0).comp K_hi).output inp τ) ∂canMeasure (((K_draw.comp K_0).comp K_hi).toBM inp) f ≤
      ∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * (40 * (fltSteps P (fltJ0 P + k - 1) : ℝ) * P.h * P.L) := by
    let cLo1 := fun q => ∫ τhi, cLo (K_hi.output q τhi) ∂canMeasure (K_hi.toBM q) f
    have hcLo1_m : Measurable cLo1 := K_hi.measurable_expected_fn hf (fun p => cLo p.2) (hcLo_m.comp measurable_snd)
    have hcLo1_bd : ∀ q, |cLo1 q| ≤ (1 * fltSteps P (fltJ1 P) : ℝ) := fun q => by
      have : IsProbabilityMeasure (canMeasure (K_hi.toBM q) f) := isProbabilityMeasure_canMeasure _ hf
      calc |∫ τhi, cLo (K_hi.output q τhi) ∂_| ≤ ∫ τhi, |cLo (K_hi.output q τhi)| ∂_ := abs_integral_le_integral_abs
        _ ≤ ∫ _τhi, (1 * fltSteps P (fltJ1 P) : ℝ) ∂_ := integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
              (integrable_const _) (Filter.Eventually.of_forall fun _ => hcLo_bd _)
        _ = (1 * fltSteps P (fltJ1 P) : ℝ) := by simp
    rw [HaltingKernel.integral_comp_out (K_draw.comp K_0) K_hi inp hf hcLo_m hcLo_bd]
    change ∫ τ, cLo1 ((K_draw.comp K_0).output inp τ) ∂canMeasure ((K_draw.comp K_0).toBM inp) f ≤ _
    rw [HaltingKernel.integral_comp_out K_draw K_0 inp hf hcLo1_m hcLo1_bd]
    have hstep : ∀ τd, ∫ τ0, cLo1 (K_0.output (K_draw.output inp τd) τ0) ∂canMeasure (K_0.toBM (K_draw.output inp τd)) f ≤
        40 * (fltSteps P (fltJ0 P + (K_draw.output inp τd).2 - 1) : ℝ) * P.h * P.L := fun τd => by
      have : IsProbabilityMeasure (canMeasure (K_0.toBM (K_draw.output inp τd)) f) := isProbabilityMeasure_canMeasure _ hf
      have h1 : ∀ τ0, cLo1 (K_0.output (K_draw.output inp τd) τ0) ≤
          40 * (fltSteps P (fltJ0 P + (K_draw.output inp τd).2 - 1) : ℝ) * P.h * P.L := fun τ0 => by
        have : IsProbabilityMeasure (canMeasure (K_hi.toBM (K_0.output (K_draw.output inp τd) τ0)) f) := isProbabilityMeasure_canMeasure _ hf
        have h2 : ∀ τhi, cLo (K_hi.output (K_0.output (K_draw.output inp τd) τ0) τhi) ≤
            40 * (fltSteps P (fltJ0 P + (K_draw.output inp τd).2 - 1) : ℝ) * P.h * P.L := fun τhi => by
          dsimp [cLo]; rw [hKlo_toBM, hKhi_out_eq, hK0_out_eq, (hKdraw_out τd).1]
          have hact : ∀ τlo, K_lo.activeCost (((K_draw.output inp τd), (filterLevelPadKernel P).output (inp, fltJ0 P) τ0),
              (filterLevelPadKernel P).output (inp, fltJ0 P + (K_draw.output inp τd).2) τhi) f τlo =
              (filterLevelPadKernel P).activeCost (inp, fltJ0 P + (K_draw.output inp τd).2 - 1) f τlo := fun τlo => by
            dsimp [K_lo, fltKlo]
            rw [HaltingKernel.activeCost_withInput, HaltingKernel.activeCost_comapIn, (hKdraw_out τd).1]
          simp_rw [hact]
          exact hPad_cost (fltJ0 P + (K_draw.output inp τd).2 - 1) (by have := (hKdraw_out τd).2.2; unfold fltJ1; omega)
        calc _ ≤ ∫ _τhi, (40 * (fltSteps P (fltJ0 P + (K_draw.output inp τd).2 - 1) : ℝ) * P.h * P.L) ∂_ :=
              integral_mono_of_nonneg (Filter.Eventually.of_forall fun τhi => integral_nonneg fun τ => K_lo.activeCost_nonneg _ hf τ)
                (integrable_const _) (Filter.Eventually.of_forall h2)
          _ = _ := by simp
      calc _ ≤ ∫ _τ0, (40 * (fltSteps P (fltJ0 P + (K_draw.output inp τd).2 - 1) : ℝ) * P.h * P.L) ∂_ :=
            integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ0 => integral_nonneg fun τhi =>
                integral_nonneg fun τ => K_lo.activeCost_nonneg _ hf τ)
              (integrable_const _) (Filter.Eventually.of_forall h1)
        _ = _ := by simp
    have hR_int : Integrable (fun τd => 40 * (fltSteps P (fltJ0 P + (K_draw.output inp τd).2 - 1) : ℝ) * P.h * P.L)
        (canMeasure (K_draw.toBM inp) f) :=
      Integrable.of_bound ((Measurable.of_discrete (f := fun k => 40 * (fltSteps P (fltJ0 P + k - 1) : ℝ) * P.h * P.L)).comp
        (measurable_snd.comp (K_draw.measurable_output_at inp))).aestronglyMeasurable
        (40 * (fltSteps P (fltJ1 P) : ℝ) * P.h * P.L) (Filter.Eventually.of_forall fun τd => by
          rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
          have hle : fltSteps P (fltJ0 P + (K_draw.output inp τd).2 - 1) ≤ fltSteps P (fltJ1 P) :=
            fltSteps_mono P (by have := (hKdraw_out τd).2.2; unfold fltJ1; omega)
          exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_left (Nat.cast_le.mpr hle) (by norm_num)) hh0.le) hL0.le)
    have hmono := integral_mono_of_nonneg
      (Filter.Eventually.of_forall fun τd => integral_nonneg fun τ0 => integral_nonneg fun τhi =>
        integral_nonneg fun τ => K_lo.activeCost_nonneg _ hf τ)
      hR_int (Filter.Eventually.of_forall hstep)
    rwa [drawLevelKernel_integral P inp hf (fun k => 40 * (fltSteps P (fltJ0 P + k - 1) : ℝ) * P.h * P.L)] at hmono
  have hnj_formula : ∀ j : ℕ, (fltSteps P j : ℝ) ≤ (2 * P.L ^ 6 / fltOmega) * fltVs P * (2 : ℝ) ^ j := fun j => by
    have hrew : 2 * P.L ^ 2 / (fltOmega * fltEta P j) = (2 * P.L ^ 6 / fltOmega) * fltVs P * (2 : ℝ) ^ j := by
      unfold fltEta; rw [inv_pow]; field_simp [fltOmega_pos.ne', hL0.ne', (fltVs_pos P).ne']
    rw [← hrew]; exact fltSteps_le P j
  have hsum_steps : (fltSteps P (fltJ0 P) : ℝ) +
      (∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * (fltSteps P (fltJ0 P + k) : ℝ)) +
      (∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * (fltSteps P (fltJ0 P + k - 1) : ℝ)) ≤
      (2 + 8 * (m_lvl : ℝ)) * (P.L ^ 6 / fltOmega) * fltVs P * (2 : ℝ) ^ fltJ0 P := by
    have h1 : (fltSteps P (fltJ0 P) : ℝ) ≤ 2 * (P.L ^ 6 / fltOmega) * fltVs P * (2 : ℝ) ^ fltJ0 P := by
      linarith only [hnj_formula (fltJ0 P),
        show (2 * P.L ^ 6 / fltOmega) * fltVs P * (2 : ℝ) ^ fltJ0 P = 2 * (P.L ^ 6 / fltOmega) * fltVs P * (2 : ℝ) ^ fltJ0 P by ring]
    have h2 : ∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * (fltSteps P (fltJ0 P + k) : ℝ) ≤
        4 * (m_lvl : ℝ) * (P.L ^ 6 / fltOmega) * fltVs P * (2 : ℝ) ^ fltJ0 P := by
      have ht : ∀ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * (fltSteps P (fltJ0 P + k) : ℝ) ≤
          4 * (P.L ^ 6 / fltOmega) * fltVs P * (2 : ℝ) ^ fltJ0 P := fun k hk => by
        have hkm := (Finset.mem_Icc.mp hk).2
        calc _ ≤ (2 * ((2 : ℝ)⁻¹) ^ k) * ((2 * P.L ^ 6 / fltOmega) * fltVs P * (2 : ℝ) ^ (fltJ0 P + k)) :=
              mul_le_mul (levelProb_le_two_pow_inv m_lvl k hkm) (hnj_formula _) (Nat.cast_nonneg _) (by positivity)
          _ = 4 * (P.L ^ 6 / fltOmega) * fltVs P * (2 : ℝ) ^ fltJ0 P * (((2 : ℝ)⁻¹) ^ k * (2 : ℝ) ^ k) := by
              rw [pow_add]; ring
          _ = 4 * (P.L ^ 6 / fltOmega) * fltVs P * (2 : ℝ) ^ fltJ0 P := by rw [← mul_pow, inv_mul_cancel₀ (by norm_num), one_pow, mul_one]
      calc _ ≤ ∑ _k ∈ Finset.Icc 1 m_lvl, (4 * (P.L ^ 6 / fltOmega) * fltVs P * (2 : ℝ) ^ fltJ0 P) := Finset.sum_le_sum ht
        _ = 4 * (m_lvl : ℝ) * (P.L ^ 6 / fltOmega) * fltVs P * (2 : ℝ) ^ fltJ0 P := by
            rw [Finset.sum_const, Nat.card_Icc, show m_lvl + 1 - 1 = m_lvl by omega, nsmul_eq_mul]; ring
    have h3 : ∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * (fltSteps P (fltJ0 P + k - 1) : ℝ) ≤
        4 * (m_lvl : ℝ) * (P.L ^ 6 / fltOmega) * fltVs P * (2 : ℝ) ^ fltJ0 P := by
      refine le_trans (Finset.sum_le_sum fun k hk => mul_le_mul_of_nonneg_left
        (Nat.cast_le.mpr (fltSteps_mono P (Nat.sub_le _ _))) (levelProb_pos _ _).le) h2
    linarith
  have h40_tot : 40 * (fltSteps P (fltJ0 P) : ℝ) * P.h * P.L +
      (∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * (40 * (fltSteps P (fltJ0 P + k) : ℝ) * P.h * P.L)) +
      (∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * (40 * (fltSteps P (fltJ0 P + k - 1) : ℝ) * P.h * P.L)) ≤
      (5 * (10 : ℝ) ^ (25 : ℕ)) * (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h := by
    have hfac : 40 * (fltSteps P (fltJ0 P) : ℝ) * P.h * P.L +
        (∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * (40 * (fltSteps P (fltJ0 P + k) : ℝ) * P.h * P.L)) +
        (∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * (40 * (fltSteps P (fltJ0 P + k - 1) : ℝ) * P.h * P.L)) =
        (40 * P.h * P.L) * ((fltSteps P (fltJ0 P) : ℝ) +
          (∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * (fltSteps P (fltJ0 P + k) : ℝ)) +
          (∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * (fltSteps P (fltJ0 P + k - 1) : ℝ))) := by
      have hA : ∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * (40 * (fltSteps P (fltJ0 P + k) : ℝ) * P.h * P.L) =
          (40 * P.h * P.L) * ∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * (fltSteps P (fltJ0 P + k) : ℝ) := by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun _ _ => by ring
      have hB : ∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * (40 * (fltSteps P (fltJ0 P + k - 1) : ℝ) * P.h * P.L) =
          (40 * P.h * P.L) * ∑ k ∈ Finset.Icc 1 m_lvl, levelProb m_lvl k * (fltSteps P (fltJ0 P + k - 1) : ℝ) := by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun _ _ => by ring
      rw [hA, hB]; ring
    rw [hfac]
    have h2m : 2 + 8 * (m_lvl : ℝ) ≤ 41 * P.L := by linarith [hm_le_5L, hL500]
    have hω0 := fltOmega_pos
    calc _ ≤ (40 * P.h * P.L) * ((41 * P.L) * (P.L ^ 6 / fltOmega) * fltVs P * (2 * (P.K : ℝ) * P.L ^ 4)) := by
          refine mul_le_mul_of_nonneg_left (le_trans hsum_steps ?_) (by positivity)
          have hVs0 := fltVs_pos P
          exact mul_le_mul (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right h2m (by positivity)) hVs0.le)
            h2j0_le (by positivity) (by positivity)
      _ = (3280 / fltOmega) * (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h := by
          unfold fltVs; field_simp [fltOmega_pos.ne', hh0.ne']; ring
      _ ≤ (5 * (10 : ℝ) ^ (25 : ℕ)) * (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h := by
          refine div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right ?_ hK0.le) hd0.le) (sq_nonneg P.R)) (by positivity)) hh0.le
          unfold fltOmega; norm_num
  have h2h : 2 * P.h ≤ (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h := by
    rw [le_div_iff₀ hh0]
    have hR2 : 1 ≤ P.R ^ 2 := by unfold StageParams.R; rw [Real.sq_sqrt hd0.le]; exact hd1
    have hL112 : 2 ≤ P.L ^ 112 := le_trans (by linarith only [hL500]) (le_self_pow₀ hL1 (by norm_num))
    have hh2 : P.h ^ 2 ≤ 1 := by nlinarith only [hh0, hh1]
    have hKd : 1 ≤ (P.K : ℝ) * (d : ℝ) := by nlinarith only [hK1, hd1]
    have hKdR : 1 ≤ (P.K : ℝ) * (d : ℝ) * P.R ^ 2 := by nlinarith only [hKd, hR2]
    have hprod : 2 ≤ (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 := by nlinarith only [hKdR, hL112]
    nlinarith only [hh2, hprod]
  have hbase0 : 0 ≤ (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h := by positivity
  have hrew1 : (5 * (10 : ℝ) ^ (25 : ℕ)) * (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h =
      (5 * (10 : ℝ) ^ (25 : ℕ)) * ((P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h) := by ring
  have hrew2 : (10 : ℝ) ^ (26 : ℕ) * (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h =
      (10 : ℝ) ^ (26 : ℕ) * ((P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h) := by ring
  dsimp only [cHi] at hc_hi; dsimp only [cLo] at hc_lo
  linarith only [hc_draw, hc_0, hc_hi, hc_lo, h40_tot, h2h, hbase0, hrew1, hrew2]

/-- **Master Perspective Filter Theorem (`filterKernel_spec`, `main.tex` Eq. `eq:estimate`, lines 1799–1800 & 1927–1952)**:
For universal constant `C₀_flt ≥ 10^{14}`, on ANY `GoodFrame + GoodRef + |f_r| ≤ 3 + IsUnitOrZero u + ‖a‖ ≤ 1000`,
the randomized-level projected estimator `v̂ := (filterKernel P).output (m, A, f_r, u, a) τ` satisfies:
1. **Pointwise bound**: `‖v̂‖ ≤ 5000`,
2. **Bias**: `‖E[v̂] - v‖ ≤ 10⁻¹³ / K`,
3. **Mean-squared error**: `E[‖v̂ - v‖²] ≤ 10⁻¹³ / K`,
4. **Expected active cost**: `E[activeCost] ≤ 10²⁶ K d R² L¹¹² / h`! -/
theorem filterKernel_spec :
    ∃ C₀_flt : ℝ, (10 : ℝ) ^ (14 : ℕ) ≤ C₀_flt ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_flt ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ},
            GoodFrame P f c m A →
            ∀ {f_r : ℝ}, GoodRef P f m A f_r → |f_r| ≤ 3 →
            ∀ {u a : EuclideanSpace ℝ (Fin d)}, IsUnitOrZero u → ‖a‖ ≤ fltMa →
              let inp : FltIn d := (m, A, f_r, u, a)
              let μ := canMeasure ((filterKernel P).toBM inp) f
              let v := fltExactV P f m A f_r u a
              (∀ τ, ‖(filterKernel P).output inp τ‖ ≤ 5000) ∧
              ‖(∫ τ, (filterKernel P).output inp τ ∂μ) - v‖ ≤ (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) ∧
              (∫ τ, ‖(filterKernel P).output inp τ - v‖ ^ 2 ∂μ ≤ (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) ∧
              (∫ τ, (filterKernel P).activeCost inp f τ ∂μ ≤
                (10 : ℝ) ^ (26 : ℕ) * (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h) := by
  obtain ⟨C₀_lvl, hC_lvl14, hlvl⟩ := filterLevelPadKernel_spec
  refine ⟨C₀_lvl, hC_lvl14, fun {d} P hC₀ {f} hf {c m} {A} hgf {f_r} href hfr {u a} hu ha => ?_⟩
  intro inp μ v
  have hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L := le_trans (le_trans hC_lvl14 hC₀) P.L_ge_C0
  have hh0 := P.h_pos; have hh1 := P.h_le_cent; have hG0 := P.hG0; have hG1 := P.hG1
  have hF0_le : scaledF P f m A (1 / 2) 0 ≤ radMin f P.G + P.h := by
    have h1 := convex_lip_stdGauss_scale_le (radExt_convexOn hf hG0 hG1)
      (fun x y => radExt_lipschitz hf hG0 hG1 x y) m A (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
    have hsc : scaledF P f m A (1 / 2) 0 = ∫ w, radExt f P.G (m + matApply A ((1 / 2 : ℝ) • w)) ∂stdGauss d := by
      unfold scaledF; simp
    rw [hsc]; exact le_trans h1 hgf.mean_le
  have hP0_lt1 : scaledP P m A (1 / 2) 0 < 1 := by
    have h1 := integral_mono (scaledP_integrable P m A (1 / 2) 0)
      ((scaledF_integrable P hf m A (1 / 2) 0).sub (integrable_const (radMin f P.G)))
      fun w => by
        dsimp only [Pi.sub_apply]
        linarith [radMin_add_penalty_le_radExt hf hG0 hG1 (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w))]
    change ∫ w, radPenalty P.G (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w)) ∂stdGauss d ≤
      ∫ w, (radExt f P.G (m + matApply A (P.R • 0 + (1 / 2 : ℝ) • w)) - radMin f P.G) ∂stdGauss d at h1
    rw [integral_sub (scaledF_integrable P hf m A (1 / 2) 0) (integrable_const (radMin f P.G)),
      integral_const, probReal_univ, one_smul] at h1
    change scaledP P m A (1 / 2) 0 ≤ scaledF P f m A (1 / 2) 0 - radMin f P.G at h1
    linarith
  have h0_dom : (0 : EuclideanSpace ℝ (Fin d)) ∈ filterDom P m A := ⟨by rw [norm_zero]; exact Nat.cast_nonneg _, hP0_lt1.le⟩
  have hpsi0 : |filterPsi P f m A f_r 0| ≤ 1 / 4 := by
    unfold filterPsi; rw [abs_div, abs_of_pos hh0, div_le_iff₀ hh0, abs_sub_comm]
    unfold GoodRef at href; linarith [href]
  have hv_lt4000 : ‖v‖ < 4000 := (fltExact_properties P hf m A f_r hu ha h0_dom hpsi0).2.2.1
  have hPad_spec : ∀ j ≤ fltJ1 P,
      (∀ τ, ‖(filterLevelPadKernel P).output (inp, j) τ‖ ≤ fltBstar + fltMa) ∧
      (∫ τ, ‖(filterLevelPadKernel P).output (inp, j) τ - v‖ ^ 2 ∂canMeasure ((filterLevelPadKernel P).toBM (inp, j)) f ≤ ((2 : ℝ)⁻¹) ^ j) :=
    fun j hj => ⟨(hlvl P hC₀ hf hgf href hfr hu ha hj).1, (hlvl P hC₀ hf hgf href hfr hu ha hj).2.1⟩
  have h1_norm : ∀ τ, ‖(filterKernel P).output inp τ‖ ≤ 5000 := fun τ => by
    have hout : (filterKernel P).output inp τ = radBallProj 5000 (fltRawEst P ((fltKraw P).output inp τ)) := by
      unfold filterKernel fltKraw fltK0 fltKhi fltKlo fltRawEst; exact HaltingKernel.output_mapOut _ _ _ _ _
    rw [hout]; exact norm_radBallProj_le (by norm_num) _
  have ⟨hmse_total, h3_mse⟩ := filterKernel_mse_aux P hL14 hf inp v hv_lt4000 hPad_spec
  have h2_bias := filterKernel_bias_aux P hL14 hf inp v hv_lt4000 hPad_spec hmse_total
  have h4_cost := filterKernel_cost_aux P hL14 hf hgf (f_r := f_r) (u := u) (a := a)
    (fun j hj => (hlvl P hC₀ hf hgf href hfr hu ha hj).2.2)
  exact ⟨h1_norm, h2_bias, h3_mse, h4_cost⟩

end FilterTelescoping

end ML2BCO
