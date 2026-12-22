module

public import ML2BCOLean.GaussianTools
public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Analysis.Matrix.Order
public import Mathlib.Analysis.Matrix.Spectrum
public import Mathlib.Analysis.Matrix.HermitianFunctionalCalculus
public import Mathlib.Analysis.Matrix.MeasurableSpace
public import Mathlib.Analysis.InnerProductSpace.GramSchmidtOrtho

/-!
# Symmetric PSD/PD Matrix Algebra, Square Roots, SVD, and Gaussian Width

Reusable linear-algebra and Gaussian-width infrastructure for Sections 6–8:
* `matApply`, `matOpNorm`, `matFrobSq`, `rankOneMat`
* Loewner PSD order `MatLe`, trace inequalities, inverse operator-norm bounds
* Positive-definite square root `matSqrt Q := CFC.sqrt Q`, uniqueness, continuity on the
  closed PSD cone, and global Borel measurability of `matSqrtSafe` and `Matrix.inv`
* Log-determinant lower bound `log det(I + M) ≥ tr(M) - tr(M^2)` for symmetric `‖M‖ ≤ 1/2`
* Singular Value Decomposition `svd_factorization` for arbitrary `C : Matrix (Fin d) (Fin d) ℝ`
* Support function `suppFunc`, Gaussian width `gaussWidth`, finite-net approximation, and
  symmetry + PSD + trace identity for the support-maximizer covariance `U = E[Y(W) Wᵀ]`.
-/

@[expose] public section

open scoped BigOperators RealInnerProductSpace Matrix MatrixOrder
open MeasureTheory ProbabilityTheory Filter Topology Set Matrix

namespace ML2BCO

/-! ### Part 1: Matrix Action, Operator Norm, Frobenius Norm & Rank-One Matrices -/
section MatrixBasics

/-- Apply an `m × n` real matrix to `EuclideanSpace ℝ (Fin n)`. -/
def matApply {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (v : EuclideanSpace ℝ (Fin n)) : EuclideanSpace ℝ (Fin m) :=
  (WithLp.equiv 2 (Fin m → ℝ)).symm (A.mulVec v.ofLp)

/-- Linear map version of `matApply A`. -/
def matLin {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    EuclideanSpace ℝ (Fin n) →ₗ[ℝ] EuclideanSpace ℝ (Fin m) where
  toFun := matApply A
  map_add' u v := by ext i; simp [matApply, Matrix.mulVec_add]
  map_smul' c v := by ext i; simp [matApply, Matrix.mulVec_smul]

/-- Continuous linear map version of `matApply A`. -/
noncomputable def matCLM {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    EuclideanSpace ℝ (Fin n) →L[ℝ] EuclideanSpace ℝ (Fin m) :=
  (matLin A).toContinuousLinearMap

/-- Spectral / Euclidean operator norm of a real matrix. -/
noncomputable def matOpNorm {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) : ℝ :=
  ‖matCLM A‖

/-- Squared Frobenius norm `∑ i, ∑ j, (A i j)^2`. -/
def matFrobSq {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) : ℝ :=
  ∑ i : Fin m, ∑ j : Fin n, (A i j) ^ 2

/-- Rank-one outer product `u vᵀ` as a real matrix. -/
def rankOneMat {m n : ℕ} (u : EuclideanSpace ℝ (Fin m))
    (v : EuclideanSpace ℝ (Fin n)) : Matrix (Fin m) (Fin n) ℝ :=
  Matrix.of fun i j => u i * v j

@[simp] lemma matApply_apply {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (v : EuclideanSpace ℝ (Fin n)) (i : Fin m) :
    matApply A v i = ∑ j : Fin n, A i j * v j := by
  simp [matApply, Matrix.mulVec, dotProduct]

@[simp] lemma matCLM_apply {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (v : EuclideanSpace ℝ (Fin n)) :
    matCLM A v = matApply A v := rfl

lemma matApply_add {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (u v : EuclideanSpace ℝ (Fin n)) :
    matApply A (u + v) = matApply A u + matApply A v :=
  map_add (matLin A) u v

lemma matApply_sub {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (u v : EuclideanSpace ℝ (Fin n)) :
    matApply A (u - v) = matApply A u - matApply A v :=
  map_sub (matLin A) u v

lemma matApply_smul {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) (c : ℝ)
    (v : EuclideanSpace ℝ (Fin n)) :
    matApply A (c • v) = c • matApply A v :=
  map_smul (matLin A) c v

lemma matApply_zero_vec {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    matApply A 0 = 0 :=
  map_zero (matLin A)

lemma matApply_zero_mat {m n : ℕ} (v : EuclideanSpace ℝ (Fin n)) :
    matApply (0 : Matrix (Fin m) (Fin n) ℝ) v = 0 := by
  ext i; simp

lemma matApply_one {d : ℕ} (v : EuclideanSpace ℝ (Fin d)) :
    matApply (1 : Matrix (Fin d) (Fin d) ℝ) v = v := by
  ext i; simp [Matrix.one_apply]

lemma matApply_mat_add {m n : ℕ} (A B : Matrix (Fin m) (Fin n) ℝ)
    (v : EuclideanSpace ℝ (Fin n)) :
    matApply (A + B) v = matApply A v + matApply B v := by
  ext i; simp [add_mul, Finset.sum_add_distrib]

lemma matApply_mat_sub {m n : ℕ} (A B : Matrix (Fin m) (Fin n) ℝ)
    (v : EuclideanSpace ℝ (Fin n)) :
    matApply (A - B) v = matApply A v - matApply B v := by
  ext i; simp [sub_mul, Finset.sum_sub_distrib]

lemma matApply_mat_smul {m n : ℕ} (c : ℝ) (A : Matrix (Fin m) (Fin n) ℝ)
    (v : EuclideanSpace ℝ (Fin n)) :
    matApply (c • A) v = c • matApply A v := by
  ext i; simp [mul_assoc, Finset.mul_sum]

lemma matApply_mul {m k n : ℕ} (A : Matrix (Fin m) (Fin k) ℝ)
    (B : Matrix (Fin k) (Fin n) ℝ) (v : EuclideanSpace ℝ (Fin n)) :
    matApply (A * B) v = matApply A (matApply B v) := by
  ext i
  simp only [matApply_apply, Matrix.mul_apply, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ => by ring

lemma inner_matApply_eq_dotProduct {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (u : EuclideanSpace ℝ (Fin m)) (v : EuclideanSpace ℝ (Fin n)) :
    inner ℝ u (matApply A v) = dotProduct u.ofLp (A.mulVec v.ofLp) := by
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  simp only [dotProduct, star_trivial, matApply_apply, Matrix.mulVec]
  refine Finset.sum_congr rfl fun i _ => mul_comm _ _

lemma inner_matApply_transpose {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (u : EuclideanSpace ℝ (Fin m)) (v : EuclideanSpace ℝ (Fin n)) :
    inner ℝ u (matApply A v) = inner ℝ (matApply Aᵀ u) v := by
  rw [EuclideanSpace.inner_eq_star_dotProduct, EuclideanSpace.inner_eq_star_dotProduct]
  simp only [dotProduct, star_trivial, matApply_apply, Matrix.transpose_apply,
    Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

lemma inner_matApply_symm {d : ℕ} {A : Matrix (Fin d) (Fin d) ℝ} (hA : A.IsHermitian)
    (u v : EuclideanSpace ℝ (Fin d)) :
    inner ℝ u (matApply A v) = inner ℝ (matApply A u) v := by
  have hT : Aᵀ = A := by
    ext i j
    have hij := congrFun (congrFun hA i) j
    simpa [Matrix.conjTranspose_apply, star_trivial] using hij
  rw [inner_matApply_transpose, hT]

lemma continuous_matApply {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    Continuous (matApply A) :=
  (matCLM A).continuous

lemma measurable_matApply {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    Measurable (matApply A) :=
  (continuous_matApply A).measurable

lemma continuous_matApply_pair {m n : ℕ} :
    Continuous (fun p : Matrix (Fin m) (Fin n) ℝ × EuclideanSpace ℝ (Fin n) => matApply p.1 p.2) := by
  have hcoord : ∀ i : Fin m, Continuous (fun p : Matrix (Fin m) (Fin n) ℝ × EuclideanSpace ℝ (Fin n) =>
      matApply p.1 p.2 i) := fun i => by
    simp only [matApply_apply]
    refine continuous_finsetSum Finset.univ fun j _ => ?_
    have h1 : Continuous (fun p : Matrix (Fin m) (Fin n) ℝ × EuclideanSpace ℝ (Fin n) => p.1 i j) :=
      (continuous_apply j).comp ((continuous_apply i).comp continuous_fst)
    have h2 : Continuous (fun p : Matrix (Fin m) (Fin n) ℝ × EuclideanSpace ℝ (Fin n) => p.2 j) :=
      (EuclideanSpace.proj j).continuous.comp continuous_snd
    exact h1.mul h2
  exact (EuclideanSpace.equiv (Fin m) ℝ).symm.continuous.comp (continuous_pi hcoord)

lemma measurable_matApply_pair {m n : ℕ} :
    Measurable (fun p : Matrix (Fin m) (Fin n) ℝ × EuclideanSpace ℝ (Fin n) => matApply p.1 p.2) :=
  continuous_matApply_pair.measurable

lemma matOpNorm_nonneg {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) : 0 ≤ matOpNorm A :=
  norm_nonneg _

lemma norm_matApply_le {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (v : EuclideanSpace ℝ (Fin n)) :
    ‖matApply A v‖ ≤ matOpNorm A * ‖v‖ :=
  (matCLM A).le_opNorm v

lemma matOpNorm_le_iff {m n : ℕ} {A : Matrix (Fin m) (Fin n) ℝ} {c : ℝ} (hc : 0 ≤ c) :
    matOpNorm A ≤ c ↔ ∀ v : EuclideanSpace ℝ (Fin n), ‖matApply A v‖ ≤ c * ‖v‖ :=
  ContinuousLinearMap.opNorm_le_iff hc

lemma matOpNorm_mul_le {m k n : ℕ} (A : Matrix (Fin m) (Fin k) ℝ)
    (B : Matrix (Fin k) (Fin n) ℝ) :
    matOpNorm (A * B) ≤ matOpNorm A * matOpNorm B := by
  rw [matOpNorm_le_iff (mul_nonneg (matOpNorm_nonneg A) (matOpNorm_nonneg B))]
  intro v
  rw [matApply_mul]
  calc ‖matApply A (matApply B v)‖ ≤ matOpNorm A * ‖matApply B v‖ := norm_matApply_le A _
    _ ≤ matOpNorm A * (matOpNorm B * ‖v‖) :=
        mul_le_mul_of_nonneg_left (norm_matApply_le B v) (matOpNorm_nonneg A)
    _ = matOpNorm A * matOpNorm B * ‖v‖ := by ring

lemma matOpNorm_add_le {m n : ℕ} (A B : Matrix (Fin m) (Fin n) ℝ) :
    matOpNorm (A + B) ≤ matOpNorm A + matOpNorm B := by
  rw [matOpNorm_le_iff (add_nonneg (matOpNorm_nonneg A) (matOpNorm_nonneg B))]
  intro v
  rw [matApply_mat_add]
  calc ‖matApply A v + matApply B v‖ ≤ ‖matApply A v‖ + ‖matApply B v‖ := norm_add_le _ _
    _ ≤ matOpNorm A * ‖v‖ + matOpNorm B * ‖v‖ := add_le_add (norm_matApply_le A v) (norm_matApply_le B v)
    _ = (matOpNorm A + matOpNorm B) * ‖v‖ := by ring

lemma matOpNorm_smul {m n : ℕ} (c : ℝ) (A : Matrix (Fin m) (Fin n) ℝ) :
    matOpNorm (c • A) = |c| * matOpNorm A := by
  have h : matCLM (c • A) = c • matCLM A := by
    ext v i; simp [matApply_mat_smul]
  rw [matOpNorm, h, norm_smul, Real.norm_eq_abs, matOpNorm]

lemma matOpNorm_one_le {d : ℕ} : matOpNorm (1 : Matrix (Fin d) (Fin d) ℝ) ≤ 1 := by
  rw [matOpNorm_le_iff zero_le_one]
  intro v; rw [matApply_one, one_mul]

lemma matOpNorm_transpose {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    matOpNorm Aᵀ = matOpNorm A := by
  have hle : ∀ {p q : ℕ} (B : Matrix (Fin p) (Fin q) ℝ), matOpNorm Bᵀ ≤ matOpNorm B := by
    intro p q B
    rw [matOpNorm_le_iff (matOpNorm_nonneg B)]
    intro u
    by_cases hu : ‖matApply Bᵀ u‖ = 0
    · rw [hu]; exact mul_nonneg (matOpNorm_nonneg B) (norm_nonneg u)
    · have hpos : 0 < ‖matApply Bᵀ u‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm hu)
      have hsq : ‖matApply Bᵀ u‖ ^ 2 ≤ matOpNorm B * ‖u‖ * ‖matApply Bᵀ u‖ := by
        calc ‖matApply Bᵀ u‖ ^ 2 = inner ℝ (matApply Bᵀ u) (matApply Bᵀ u) :=
              (real_inner_self_eq_norm_sq _).symm
          _ = inner ℝ u (matApply B (matApply Bᵀ u)) := (inner_matApply_transpose B u _).symm
          _ ≤ ‖u‖ * ‖matApply B (matApply Bᵀ u)‖ := real_inner_le_norm _ _
          _ ≤ ‖u‖ * (matOpNorm B * ‖matApply Bᵀ u‖) :=
              mul_le_mul_of_nonneg_left (norm_matApply_le B _) (norm_nonneg _)
          _ = matOpNorm B * ‖u‖ * ‖matApply Bᵀ u‖ := by ring
      nlinarith
  exact le_antisymm (hle A) (by simpa using hle Aᵀ)

lemma matFrobSq_nonneg {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) : 0 ≤ matFrobSq A :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

lemma matFrobSq_eq_trace {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    matFrobSq A = (Aᵀ * A).trace := by
  unfold matFrobSq
  rw [Matrix.trace, Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply, sq]

lemma matOpNorm_sq_le_frobSq {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    matOpNorm A ^ 2 ≤ matFrobSq A := by
  have hle : matOpNorm A ≤ Real.sqrt (matFrobSq A) := by
    rw [matOpNorm_le_iff (Real.sqrt_nonneg _)]
    intro v
    have hsq : ‖matApply A v‖ ^ 2 ≤ matFrobSq A * ‖v‖ ^ 2 := by
      rw [EuclideanSpace.norm_sq_eq]
      simp only [Real.norm_eq_abs, sq_abs, matApply_apply]
      calc ∑ i : Fin m, (∑ j : Fin n, A i j * v j) ^ 2
          ≤ ∑ i : Fin m, (∑ j : Fin n, (A i j) ^ 2) * (∑ j : Fin n, (v j) ^ 2) :=
            Finset.sum_le_sum fun i _ => Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun j => A i j) (fun j => v j)
        _ = (∑ i : Fin m, ∑ j : Fin n, (A i j) ^ 2) * (∑ j : Fin n, (v j) ^ 2) := by
            rw [Finset.sum_mul]
        _ = matFrobSq A * ‖v‖ ^ 2 := by
            congr 1
            rw [EuclideanSpace.norm_sq_eq]
            refine Finset.sum_congr rfl fun j _ => by rw [Real.norm_eq_abs, sq_abs]
    have hrhs : (Real.sqrt (matFrobSq A) * ‖v‖) ^ 2 = matFrobSq A * ‖v‖ ^ 2 := by
      rw [mul_pow, Real.sq_sqrt (matFrobSq_nonneg A)]
    nlinarith [norm_nonneg (matApply A v), mul_nonneg (Real.sqrt_nonneg (matFrobSq A)) (norm_nonneg v)]
  calc matOpNorm A ^ 2 ≤ Real.sqrt (matFrobSq A) ^ 2 :=
        pow_le_pow_left₀ (matOpNorm_nonneg A) hle 2
    _ = matFrobSq A := Real.sq_sqrt (matFrobSq_nonneg A)

lemma matFrobSq_le_card_mul_opNorm_sq {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    matFrobSq A ≤ (n : ℝ) * matOpNorm A ^ 2 := by
  unfold matFrobSq
  rw [Finset.sum_comm]
  have hcol : ∀ j : Fin n, ∑ i : Fin m, (A i j) ^ 2 ≤ matOpNorm A ^ 2 := by
    intro j
    let ej : EuclideanSpace ℝ (Fin n) := EuclideanSpace.single j 1
    have hej : ‖ej‖ = 1 := by simp [ej]
    have hnorm : ‖matApply A ej‖ ^ 2 = ∑ i : Fin m, (A i j) ^ 2 := by
      rw [EuclideanSpace.norm_sq_eq]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Real.norm_eq_abs, sq_abs, matApply_apply]
      have hsum : ∑ k : Fin n, A i k * ej k = A i j := by
        rw [Finset.sum_eq_single j]
        · simp [ej]
        · intro k _ hkj; simp [ej, hkj]
        · intro h; exact absurd (Finset.mem_univ j) h
      rw [hsum]
    have hle := norm_matApply_le A ej
    rw [hej, mul_one] at hle
    rw [← hnorm]
    exact pow_le_pow_left₀ (norm_nonneg _) hle 2
  calc ∑ j : Fin n, ∑ i : Fin m, (A i j) ^ 2
      ≤ ∑ _j : Fin n, matOpNorm A ^ 2 := Finset.sum_le_sum fun j _ => hcol j
    _ = (n : ℝ) * matOpNorm A ^ 2 := by simp

@[simp] lemma rankOneMat_apply {m n : ℕ} (u : EuclideanSpace ℝ (Fin m))
    (v : EuclideanSpace ℝ (Fin n)) (i : Fin m) (j : Fin n) :
    rankOneMat u v i j = u i * v j := rfl

lemma matApply_rankOneMat {m n : ℕ} (u : EuclideanSpace ℝ (Fin m))
    (v x : EuclideanSpace ℝ (Fin n)) :
    matApply (rankOneMat u v) x = (inner ℝ v x) • u := by
  ext i
  rw [matApply_apply, PiLp.smul_apply, smul_eq_mul, EuclideanSpace.inner_eq_star_dotProduct]
  simp only [rankOneMat_apply, dotProduct, star_trivial, Finset.sum_mul]
  refine Finset.sum_congr rfl fun j _ => by ring

lemma rankOneMat_self_isHermitian {d : ℕ} (u : EuclideanSpace ℝ (Fin d)) :
    (rankOneMat u u).IsHermitian := by
  ext i j; simp [rankOneMat, mul_comm]

lemma rankOneMat_self_posSemidef {d : ℕ} (u : EuclideanSpace ℝ (Fin d)) :
    (rankOneMat u u).PosSemidef := by
  rw [Matrix.posSemidef_iff_dotProduct_mulVec]
  refine ⟨rankOneMat_self_isHermitian u, fun x => ?_⟩
  have h : star x ⬝ᵥ (rankOneMat u u).mulVec x = (∑ i : Fin d, u i * x i) ^ 2 := by
    simp only [dotProduct, Matrix.mulVec, rankOneMat_apply, star_trivial, sq, Finset.sum_mul,
      Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  rw [h]; exact sq_nonneg _

lemma trace_rankOneMat {d : ℕ} (u v : EuclideanSpace ℝ (Fin d)) :
    (rankOneMat u v).trace = inner ℝ u v := by
  rw [Matrix.trace, EuclideanSpace.inner_eq_star_dotProduct]
  simp only [Matrix.diag_apply, rankOneMat_apply, dotProduct, star_trivial]
  refine Finset.sum_congr rfl fun i _ => mul_comm _ _

lemma matFrobSq_rankOneMat {m n : ℕ} (u : EuclideanSpace ℝ (Fin m))
    (v : EuclideanSpace ℝ (Fin n)) :
    matFrobSq (rankOneMat u v) = ‖u‖ ^ 2 * ‖v‖ ^ 2 := by
  unfold matFrobSq
  simp only [rankOneMat_apply, mul_pow, ← Finset.mul_sum, ← Finset.sum_mul]
  rw [EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq]
  simp only [Real.norm_eq_abs, sq_abs]

lemma matOpNorm_rankOneMat {m n : ℕ} (u : EuclideanSpace ℝ (Fin m))
    (v : EuclideanSpace ℝ (Fin n)) :
    matOpNorm (rankOneMat u v) = ‖u‖ * ‖v‖ := by
  refine le_antisymm ?_ ?_
  · rw [matOpNorm_le_iff (mul_nonneg (norm_nonneg u) (norm_nonneg v))]
    intro x
    rw [matApply_rankOneMat, norm_smul, Real.norm_eq_abs]
    calc |inner ℝ v x| * ‖u‖ ≤ (‖v‖ * ‖x‖) * ‖u‖ :=
          mul_le_mul_of_nonneg_right (abs_real_inner_le_norm v x) (norm_nonneg u)
      _ = ‖u‖ * ‖v‖ * ‖x‖ := by ring
  · by_cases hv : ‖v‖ = 0
    · rw [hv, mul_zero]; exact matOpNorm_nonneg _
    · have hpos : 0 < ‖v‖ := lt_of_le_of_ne (norm_nonneg v) (Ne.symm hv)
      have h := norm_matApply_le (rankOneMat u v) v
      rw [matApply_rankOneMat, real_inner_self_eq_norm_sq, norm_smul, Real.norm_eq_abs,
        abs_of_nonneg (sq_nonneg _)] at h
      nlinarith

/-- Spectral characterization of `matOpNorm` for real symmetric matrices:
`matOpNorm A ≤ c` iff `|⟨v, A v⟩| ≤ c ‖v‖^2` for all `v`. -/
lemma matOpNorm_le_of_quad_le {d : ℕ} {A : Matrix (Fin d) (Fin d) ℝ} (hA : A.IsHermitian)
    {c : ℝ} (hc : 0 ≤ c) (hquad : ∀ v : EuclideanSpace ℝ (Fin d), |inner ℝ v (matApply A v)| ≤ c * ‖v‖ ^ 2) :
    matOpNorm A ≤ c := by
  rw [matOpNorm_le_iff hc]
  intro v
  -- Expand `v` in `hA.eigenvectorBasis`!
  let b := hA.eigenvectorBasis
  have hv_sq : ‖v‖ ^ 2 = ∑ i : Fin d, (inner ℝ (b i) v) ^ 2 := by
    have h := b.sum_sq_norm_inner_right v
    simpa [Real.norm_eq_abs, sq_abs] using h.symm
  have hAv_sq : ‖matApply A v‖ ^ 2 = ∑ i : Fin d, (hA.eigenvalues i * inner ℝ (b i) v) ^ 2 := by
    have h := b.sum_sq_norm_inner_right (matApply A v)
    rw [← h]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Real.norm_eq_abs, sq_abs, inner_matApply_symm hA]
    have heig : matApply A (b i) = hA.eigenvalues i • b i := by
      ext k
      have hmv := hA.mulVec_eigenvectorBasis i
      have hk := congrFun hmv k
      simpa [matApply_apply, Matrix.mulVec, dotProduct, b] using hk
    rw [heig, inner_smul_left, RCLike.conj_to_real]
  have heig_le : ∀ i : Fin d, |hA.eigenvalues i| ≤ c := by
    intro i
    have hb1 : ‖b i‖ = 1 := b.orthonormal.1 i
    have heig : matApply A (b i) = hA.eigenvalues i • b i := by
      ext k
      have hmv := hA.mulVec_eigenvectorBasis i
      have hk := congrFun hmv k
      simpa [matApply_apply, Matrix.mulVec, dotProduct, b] using hk
    have hq := hquad (b i)
    rw [heig, inner_smul_right, real_inner_self_eq_norm_sq, hb1, one_pow, mul_one, mul_one] at hq
    exact hq
  have hsq_le : ‖matApply A v‖ ^ 2 ≤ (c * ‖v‖) ^ 2 := by
    rw [hAv_sq, mul_pow, hv_sq, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [mul_pow]
    refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
    rw [← sq_abs (hA.eigenvalues i)]
    exact pow_le_pow_left₀ (abs_nonneg _) (heig_le i) 2
  nlinarith [norm_nonneg (matApply A v), mul_nonneg hc (norm_nonneg v)]

end MatrixBasics

/-! ### Part 2: Loewner PSD Order, Square Roots, Measurability & Log-Determinant -/
section MatrixPSD

/-- Loewner positive-semidefinite order `A ⪯ B` on real `d × d` matrices. -/
def MatLe {d : ℕ} (A B : Matrix (Fin d) (Fin d) ℝ) : Prop :=
  (B - A).PosSemidef

lemma posSemidef_iff_isHermitian_and_quad {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) :
    A.PosSemidef ↔ A.IsHermitian ∧ ∀ v : EuclideanSpace ℝ (Fin d), 0 ≤ inner ℝ v (matApply A v) := by
  rw [Matrix.posSemidef_iff_dotProduct_mulVec]
  constructor
  · rintro ⟨hH, hq⟩
    refine ⟨hH, fun v => ?_⟩
    rw [inner_matApply_eq_dotProduct]
    simpa [star_trivial] using hq v.ofLp
  · rintro ⟨hH, hq⟩
    refine ⟨hH, fun x => ?_⟩
    have h := hq ((WithLp.equiv 2 (Fin d → ℝ)).symm x)
    rw [inner_matApply_eq_dotProduct] at h
    simpa [star_trivial] using h

lemma matLe_iff_quad {d : ℕ} {A B : Matrix (Fin d) (Fin d) ℝ}
    (hA : A.IsHermitian) (hB : B.IsHermitian) :
    MatLe A B ↔ ∀ v : EuclideanSpace ℝ (Fin d), inner ℝ v (matApply A v) ≤ inner ℝ v (matApply B v) := by
  unfold MatLe
  rw [posSemidef_iff_isHermitian_and_quad]
  constructor
  · intro ⟨_, hq⟩ v
    have h := hq v
    rw [matApply_mat_sub, inner_sub_right] at h
    linarith
  · intro hle
    refine ⟨hB.sub hA, fun v => ?_⟩
    rw [matApply_mat_sub, inner_sub_right]
    linarith [hle v]

lemma matLe_refl {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) : MatLe A A := by
  unfold MatLe; rw [sub_self]; exact Matrix.PosSemidef.zero

lemma matLe_trans {d : ℕ} {A B C : Matrix (Fin d) (Fin d) ℝ}
    (h1 : MatLe A B) (h2 : MatLe B C) : MatLe A C := by
  unfold MatLe at *
  have heq : C - A = (C - B) + (B - A) := by abel
  rw [heq]
  exact h2.add h1

lemma matLe_add {d : ℕ} {A B C D : Matrix (Fin d) (Fin d) ℝ}
    (h1 : MatLe A B) (h2 : MatLe C D) : MatLe (A + C) (B + D) := by
  unfold MatLe at *
  have heq : B + D - (A + C) = (B - A) + (D - C) := by abel
  rw [heq]
  exact h1.add h2

lemma matLe_smul {d : ℕ} {A B : Matrix (Fin d) (Fin d) ℝ} {c : ℝ}
    (hc : 0 ≤ c) (h : MatLe A B) : MatLe (c • A) (c • B) := by
  unfold MatLe at *
  rw [← smul_sub]
  exact h.smul hc

lemma matLe_conj {d m : ℕ} {A B : Matrix (Fin d) (Fin d) ℝ}
    (h : MatLe A B) (C : Matrix (Fin d) (Fin m) ℝ) :
    MatLe (Cᵀ * A * C) (Cᵀ * B * C) := by
  unfold MatLe at *
  have hCT : Cᴴ = Cᵀ := by ext i j; simp [Matrix.conjTranspose_apply, star_trivial]
  have heq : Cᵀ * B * C - Cᵀ * A * C = Cᴴ * (B - A) * C := by
    rw [hCT, Matrix.mul_sub, Matrix.sub_mul]
  rw [heq]
  exact h.conjTranspose_mul_mul_same C

lemma matLe_trace {d : ℕ} {A B : Matrix (Fin d) (Fin d) ℝ} (h : MatLe A B) :
    A.trace ≤ B.trace := by
  have hnn : 0 ≤ (B - A).trace := h.trace_nonneg
  rw [Matrix.trace_sub] at hnn
  linarith

/-- Symmetric positive-semidefinite square root `Q^{1/2}` via continuous functional calculus. -/
noncomputable def matSqrt {d : ℕ} (Q : Matrix (Fin d) (Fin d) ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  CFC.sqrt Q

lemma matSqrt_posSemidef {d : ℕ} (Q : Matrix (Fin d) (Fin d) ℝ) :
    (matSqrt Q).PosSemidef :=
  Matrix.nonneg_iff_posSemidef.mp (CFC.sqrt_nonneg Q)

lemma matSqrt_isHermitian {d : ℕ} (Q : Matrix (Fin d) (Fin d) ℝ) :
    (matSqrt Q).IsHermitian :=
  (matSqrt_posSemidef Q).1

lemma matSqrt_mul_self {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ} (hQ : Q.PosSemidef) :
    matSqrt Q * matSqrt Q = Q :=
  CFC.sqrt_mul_sqrt_self Q (Matrix.nonneg_iff_posSemidef.mpr hQ)

lemma matSqrt_posDef {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ} (hQ : Q.PosDef) :
    (matSqrt Q).PosDef := by
  have hS_psd := matSqrt_posSemidef Q
  have hS_sq : matSqrt Q * matSqrt Q = Q := matSqrt_mul_self hQ.posSemidef
  rw [Matrix.posDef_iff_dotProduct_mulVec]
  refine ⟨hS_psd.1, fun x hx => ?_⟩
  have hge : 0 ≤ star x ⬝ᵥ (matSqrt Q).mulVec x :=
    (Matrix.posSemidef_iff_dotProduct_mulVec.mp hS_psd).2 x
  refine lt_of_le_of_ne hge (fun hzero => ?_)
  have hQx : 0 < star x ⬝ᵥ Q.mulVec x :=
    (Matrix.posDef_iff_dotProduct_mulVec.mp hQ).2 hx
  have hSx_zero : (matSqrt Q).mulVec x = 0 := by
    let S1 := matSqrt (matSqrt Q)
    have hS1_sq : S1 * S1 = matSqrt Q := matSqrt_mul_self hS_psd
    have hS1_H : S1.IsHermitian := matSqrt_isHermitian (matSqrt Q)
    have hnorm0 : ‖matApply S1 ((WithLp.equiv 2 (Fin d → ℝ)).symm x)‖ ^ 2 = 0 := by
      rw [← real_inner_self_eq_norm_sq, ← inner_matApply_symm hS1_H, ← matApply_mul, hS1_sq,
        inner_matApply_eq_dotProduct]
      simpa [star_trivial] using hzero.symm
    have hS1x : matApply S1 ((WithLp.equiv 2 (Fin d → ℝ)).symm x) = 0 := by
      have h0 : ‖matApply S1 ((WithLp.equiv 2 (Fin d → ℝ)).symm x)‖ = 0 := by
        nlinarith [norm_nonneg (matApply S1 ((WithLp.equiv 2 (Fin d → ℝ)).symm x))]
      exact norm_eq_zero.mp h0
    have hSx : matApply (matSqrt Q) ((WithLp.equiv 2 (Fin d → ℝ)).symm x) = 0 := by
      rw [← hS1_sq, matApply_mul, hS1x, matApply_zero_vec]
    ext i
    have hi := congrFun (congrArg WithLp.ofLp hSx) i
    simpa [matApply_apply, Matrix.mulVec, dotProduct] using hi
  have hQx0 : star x ⬝ᵥ Q.mulVec x = 0 := by
    rw [← hS_sq, ← Matrix.mulVec_mulVec, hSx_zero, Matrix.mulVec_zero, dotProduct_zero]
  linarith

lemma posDef_inv_mul_self {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ} (hQ : Q.PosDef) :
    Q⁻¹ * Q = 1 :=
  Matrix.nonsing_inv_mul Q (isUnit_iff_ne_zero.mpr hQ.det_pos.ne')

lemma posDef_mul_inv_self {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ} (hQ : Q.PosDef) :
    Q * Q⁻¹ = 1 :=
  Matrix.mul_nonsing_inv Q (isUnit_iff_ne_zero.mpr hQ.det_pos.ne')

lemma matSqrt_inv_mul_self {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ} (hQ : Q.PosDef) :
    (matSqrt Q)⁻¹ * matSqrt Q = 1 :=
  posDef_inv_mul_self (matSqrt_posDef hQ)

lemma matSqrt_mul_inv_self {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ} (hQ : Q.PosDef) :
    matSqrt Q * (matSqrt Q)⁻¹ = 1 :=
  posDef_mul_inv_self (matSqrt_posDef hQ)

lemma matSqrt_inv_sq {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ} (hQ : Q.PosDef) :
    (matSqrt Q)⁻¹ * (matSqrt Q)⁻¹ = Q⁻¹ := by
  have h1 : ((matSqrt Q)⁻¹ * (matSqrt Q)⁻¹) * Q = 1 := by
    calc ((matSqrt Q)⁻¹ * (matSqrt Q)⁻¹) * Q
        = ((matSqrt Q)⁻¹ * (matSqrt Q)⁻¹) * (matSqrt Q * matSqrt Q) := by rw [matSqrt_mul_self hQ.posSemidef]
      _ = (matSqrt Q)⁻¹ * (((matSqrt Q)⁻¹ * matSqrt Q) * matSqrt Q) := by
          simp only [Matrix.mul_assoc]
      _ = 1 := by rw [matSqrt_inv_mul_self hQ, Matrix.one_mul, matSqrt_inv_mul_self hQ]
  calc (matSqrt Q)⁻¹ * (matSqrt Q)⁻¹
      = ((matSqrt Q)⁻¹ * (matSqrt Q)⁻¹) * (Q * Q⁻¹) := by rw [posDef_mul_inv_self hQ, Matrix.mul_one]
    _ = (((matSqrt Q)⁻¹ * (matSqrt Q)⁻¹) * Q) * Q⁻¹ := by rw [← Matrix.mul_assoc]
    _ = Q⁻¹ := by rw [h1, Matrix.one_mul]

lemma trace_mul_nonneg_of_posSemidef {d : ℕ} {A B : Matrix (Fin d) (Fin d) ℝ}
    (hA : A.PosSemidef) (hB : B.PosSemidef) :
    0 ≤ (A * B).trace := by
  let S := matSqrt A
  have hS_sq : S * S = A := matSqrt_mul_self hA
  have hS_H : S.IsHermitian := matSqrt_isHermitian A
  have hS_T : Sᴴ = S := hS_H
  have htr : (A * B).trace = (Sᴴ * B * S).trace := by
    rw [hS_T, ← hS_sq, Matrix.mul_assoc, Matrix.trace_mul_comm, Matrix.mul_assoc]
  rw [htr]
  exact (hB.conjTranspose_mul_mul_same S).trace_nonneg

lemma trace_mul_le_of_matLe {d : ℕ} {A B U : Matrix (Fin d) (Fin d) ℝ}
    (hAB : MatLe A B) (hU : U.PosSemidef) :
    (A * U).trace ≤ (B * U).trace := by
  have hnn : 0 ≤ ((B - A) * U).trace := trace_mul_nonneg_of_posSemidef hAB hU
  rw [Matrix.sub_mul, Matrix.trace_sub] at hnn
  linarith

lemma posDef_of_matLe_smul_one {d : ℕ} {c : ℝ} (hc : 0 < c)
    {Q : Matrix (Fin d) (Fin d) ℝ}
    (hge : MatLe (c • (1 : Matrix (Fin d) (Fin d) ℝ)) Q) :
    Q.PosDef := by
  have h1 : (c • (1 : Matrix (Fin d) (Fin d) ℝ)).PosDef := Matrix.PosDef.one.smul hc
  have heq : Q = c • (1 : Matrix (Fin d) (Fin d) ℝ) + (Q - c • 1) := by abel
  rw [heq]
  exact h1.add_posSemidef hge

lemma matOpNorm_le_of_posSemidef_matLe {d : ℕ} {A : Matrix (Fin d) (Fin d) ℝ} {c : ℝ}
    (hA : A.PosSemidef) (hc : 0 ≤ c) (hle : MatLe A (c • (1 : Matrix (Fin d) (Fin d) ℝ))) :
    matOpNorm A ≤ c := by
  refine matOpNorm_le_of_quad_le hA.1 hc fun v => ?_
  have h0 : 0 ≤ inner ℝ v (matApply A v) := (posSemidef_iff_isHermitian_and_quad A).mp hA |>.2 v
  have h1 : inner ℝ v (matApply A v) ≤ inner ℝ v (matApply (c • (1 : Matrix (Fin d) (Fin d) ℝ)) v) :=
    (matLe_iff_quad hA.1 ((Matrix.PosSemidef.one.smul hc).1)).mp hle v
  rw [matApply_mat_smul, matApply_one, inner_smul_right, real_inner_self_eq_norm_sq] at h1
  rw [abs_of_nonneg h0]
  exact h1

lemma matOpNorm_matSqrt_le {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ} (hQ : Q.PosSemidef) :
    matOpNorm (matSqrt Q) ≤ Real.sqrt (matOpNorm Q) := by
  rw [matOpNorm_le_iff (Real.sqrt_nonneg _)]
  intro v
  have hS_H := matSqrt_isHermitian Q
  have hsq : ‖matApply (matSqrt Q) v‖ ^ 2 ≤ matOpNorm Q * ‖v‖ ^ 2 := by
    calc ‖matApply (matSqrt Q) v‖ ^ 2
        = inner ℝ (matApply (matSqrt Q) v) (matApply (matSqrt Q) v) := (real_inner_self_eq_norm_sq _).symm
      _ = inner ℝ v (matApply (matSqrt Q * matSqrt Q) v) := by
          rw [matApply_mul, inner_matApply_symm hS_H, real_inner_comm]
      _ = inner ℝ v (matApply Q v) := by rw [matSqrt_mul_self hQ]
      _ ≤ ‖v‖ * ‖matApply Q v‖ := real_inner_le_norm _ _
      _ ≤ ‖v‖ * (matOpNorm Q * ‖v‖) := mul_le_mul_of_nonneg_left (norm_matApply_le Q v) (norm_nonneg _)
      _ = matOpNorm Q * ‖v‖ ^ 2 := by ring
  have hrhs : (Real.sqrt (matOpNorm Q) * ‖v‖) ^ 2 = matOpNorm Q * ‖v‖ ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (matOpNorm_nonneg Q)]
  nlinarith [norm_nonneg (matApply (matSqrt Q) v), mul_nonneg (Real.sqrt_nonneg (matOpNorm Q)) (norm_nonneg v)]

lemma matOpNorm_matSqrt_inv_le {d : ℕ} {c : ℝ} (hc : 0 < c)
    {Q : Matrix (Fin d) (Fin d) ℝ} (hQ : Q.IsHermitian)
    (hge : MatLe (c • (1 : Matrix (Fin d) (Fin d) ℝ)) Q) :
    matOpNorm (matSqrt Q)⁻¹ ≤ 1 / Real.sqrt c := by
  have hQpd : Q.PosDef := posDef_of_matLe_smul_one hc hge
  rw [matOpNorm_le_iff (by positivity)]
  intro v
  let u := matApply (matSqrt Q)⁻¹ v
  have hSu : matApply (matSqrt Q) u = v := by
    dsimp [u]; rw [← matApply_mul, matSqrt_mul_inv_self hQpd, matApply_one]
  have hQu : c * ‖u‖ ^ 2 ≤ ‖v‖ ^ 2 := by
    have h1 := (matLe_iff_quad ((Matrix.PosSemidef.one.smul hc.le).1) hQ).mp hge u
    rw [matApply_mat_smul, matApply_one, inner_smul_right, real_inner_self_eq_norm_sq] at h1
    have h2 : inner ℝ u (matApply Q u) = ‖v‖ ^ 2 := by
      rw [← matSqrt_mul_self hQpd.posSemidef, matApply_mul, inner_matApply_symm (matSqrt_isHermitian Q),
        hSu, real_inner_self_eq_norm_sq]
    linarith
  have hsq : ‖u‖ ^ 2 ≤ (1 / Real.sqrt c * ‖v‖) ^ 2 := by
    rw [mul_pow, one_div, inv_pow, Real.sq_sqrt hc.le]
    have h1 : c * ‖u‖ ^ 2 ≤ c * (c⁻¹ * ‖v‖ ^ 2) := by
      rw [← mul_assoc, mul_inv_cancel₀ hc.ne', one_mul]; exact hQu
    nlinarith
  nlinarith [norm_nonneg u, mul_nonneg (by positivity : (0 : ℝ) ≤ 1 / Real.sqrt c) (norm_nonneg v)]

/-- Uniqueness of PSD square root: if `S.PosSemidef` and `S * S = Q`, then `S = matSqrt Q`. -/
lemma matSqrt_unique {d : ℕ} {S Q : Matrix (Fin d) (Fin d) ℝ}
    (hS : S.PosSemidef) (hsq : S * S = Q) :
    S = matSqrt Q := by
  have hS_nn : (0 : Matrix (Fin d) (Fin d) ℝ) ≤ S := Matrix.nonneg_iff_posSemidef.mpr hS
  have hQ_psd : Q.PosSemidef := by
    have h1 : Q = Sᴴ * (1 : Matrix (Fin d) (Fin d) ℝ) * S := by
      rw [hS.1.eq, Matrix.mul_one, hsq]
    rw [h1]
    exact Matrix.PosSemidef.one.conjTranspose_mul_mul_same S
  have hQ_nn : (0 : Matrix (Fin d) (Fin d) ℝ) ≤ Q := Matrix.nonneg_iff_posSemidef.mpr hQ_psd
  exact ((CFC.sqrt_eq_iff Q S hQ_nn hS_nn).mpr hsq).symm

lemma isClosed_posSemidef (d : ℕ) :
    IsClosed {Q : Matrix (Fin d) (Fin d) ℝ | Q.PosSemidef} := by
  have heq : {Q : Matrix (Fin d) (Fin d) ℝ | Q.PosSemidef} =
      (⋂ i : Fin d, ⋂ j : Fin d, {Q : Matrix (Fin d) (Fin d) ℝ | Q i j = Q j i}) ∩
      (⋂ v : EuclideanSpace ℝ (Fin d), {Q : Matrix (Fin d) (Fin d) ℝ | 0 ≤ inner ℝ v (matApply Q v)}) := by
    ext Q
    simp only [Set.mem_ofPred_eq, Set.mem_inter_iff, Set.mem_iInter, posSemidef_iff_isHermitian_and_quad]
    constructor
    · rintro ⟨hH, hq⟩
      refine ⟨fun i j => ?_, hq⟩
      have hij := congrFun (congrFun hH j) i
      simpa [Matrix.conjTranspose_apply, star_trivial] using hij
    · rintro ⟨hsym, hq⟩
      refine ⟨?_, hq⟩
      ext i j; simpa [Matrix.conjTranspose_apply, star_trivial] using (hsym i j).symm
  rw [heq]
  refine IsClosed.inter ?_ ?_
  · exact isClosed_iInter fun i => isClosed_iInter fun j =>
      isClosed_eq ((continuous_apply j).comp (continuous_apply i))
        ((continuous_apply i).comp (continuous_apply j))
  · exact isClosed_iInter fun v =>
      isClosed_le continuous_const
        (continuous_const.inner (continuous_matApply_pair.comp (continuous_id.prodMk continuous_const)))

/-- `CFC.sqrt` is continuous on the closed cone of PSD matrices (compactness + uniqueness). -/
lemma continuousOn_matSqrt (d : ℕ) :
    ContinuousOn (matSqrt (d := d)) {Q : Matrix (Fin d) (Fin d) ℝ | Q.PosSemidef} := by
  have : FirstCountableTopology (Matrix (Fin d) (Fin d) ℝ) :=
    show FirstCountableTopology (Fin d → Fin d → ℝ) from inferInstance
  let s : Set (Matrix (Fin d) (Fin d) ℝ) := {Q | Q.PosSemidef}
  rw [continuousOn_iff_continuous_domRestrict]
  rw [continuous_iff_seqContinuous]
  intro Qn Q hQn_tend
  have hQ_tend : Tendsto (fun n => (Qn n).1) atTop (nhds Q.1) :=
    (continuous_subtype_val.tendsto Q).comp hQn_tend
  -- `tr (Qn n) → tr Q`, so `tr (Qn n) ≤ M` for all `n`.
  have htr_tend : Tendsto (fun n => (Qn n).1.trace) atTop (nhds Q.1.trace) := by
    have hcont : Continuous (Matrix.trace : Matrix (Fin d) (Fin d) ℝ → ℝ) :=
      continuous_finsetSum Finset.univ fun i _ => (continuous_apply i).comp (continuous_apply i)
    exact (hcont.tendsto Q.1).comp hQ_tend
  obtain ⟨M, hM⟩ : ∃ M : ℝ, ∀ n, (Qn n).1.trace ≤ M := by
    obtain ⟨N, hN⟩ := (Metric.tendsto_atTop.mp htr_tend) 1 zero_lt_one
    refine ⟨max (Q.1.trace + 1) (∑ k ∈ Finset.range N, |(Qn k).1.trace|), fun n => ?_⟩
    by_cases hn : n < N
    · refine le_trans (le_abs_self _) (le_trans ?_ (le_max_right _ _))
      exact Finset.single_le_sum (f := fun k => |(Qn k).1.trace|) (fun _ _ => abs_nonneg _)
        (Finset.mem_range.mpr hn)
    · push Not at hn
      have h1 := hN n hn
      rw [Real.dist_eq] at h1
      linarith [(abs_lt.mp h1).2, le_max_left (Q.1.trace + 1) (∑ k ∈ Finset.range N, |(Qn k).1.trace|)]
  -- Every entry `matSqrt (Qn n) i j` lies in the compact box `[-R, R]` where `R = √(max M 0)`!
  let R := Real.sqrt (max M 0)
  let K : Set (Matrix (Fin d) (Fin d) ℝ) :=
    Set.univ.pi fun _ : Fin d => Set.univ.pi fun _ : Fin d => Set.Icc (-R) R
  have hK_comp : IsCompact K :=
    isCompact_univ_pi fun _ => isCompact_univ_pi fun _ => isCompact_Icc
  have hS_mem : ∀ n, matSqrt (Qn n).1 ∈ K := by
    intro n i _ j _
    have hS_H := matSqrt_isHermitian (Qn n).1
    have hS_T : (matSqrt (Qn n).1)ᵀ = matSqrt (Qn n).1 := by
      ext a b; simpa [Matrix.conjTranspose_apply, star_trivial] using congrFun (congrFun hS_H a) b
    have hfrob : matFrobSq (matSqrt (Qn n).1) = (Qn n).1.trace := by
      rw [matFrobSq_eq_trace, hS_T, matSqrt_mul_self (Qn n).2]
    have hsq : (matSqrt (Qn n).1 i j) ^ 2 ≤ max M 0 := by
      have h1 : (matSqrt (Qn n).1 i j) ^ 2 ≤ matFrobSq (matSqrt (Qn n).1) := by
        unfold matFrobSq
        exact le_trans
          (Finset.single_le_sum (fun _ _ => sq_nonneg _) (Finset.mem_univ j))
          (Finset.single_le_sum (fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (Finset.mem_univ i))
      linarith [hfrob, hM n, le_max_left M 0]
    have hRsq : R ^ 2 = max M 0 := Real.sq_sqrt (le_max_right M 0)
    have habs : |matSqrt (Qn n).1 i j| ≤ R := by
      nlinarith [sq_abs (matSqrt (Qn n).1 i j), abs_nonneg (matSqrt (Qn n).1 i j), Real.sqrt_nonneg (max M 0)]
    exact abs_le.mp habs
  -- Show `matSqrt (Qn n) → matSqrt Q` by checking every open neighborhood (Urysohn subsequence principle)!
  rw [tendsto_nhds]
  intro U hU_open hQU
  by_contra hnot
  have hinf : ∀ N : ℕ, ∃ n ≥ N, matSqrt (Qn n).1 ∉ U := by
    by_contra h
    push Not at h
    obtain ⟨N, hN⟩ := h
    exact hnot (Filter.eventually_atTop.mpr ⟨N, hN⟩)
  -- Build strictly increasing `φ : ℕ → ℕ` with `matSqrt (Qn (φ k)) ∉ U`!
  have hstep : ∀ k : ℕ, ∃ n : ℕ, k < n ∧ matSqrt (Qn n).1 ∉ U := fun k => by
    obtain ⟨n, hn, hnu⟩ := hinf (k + 1)
    exact ⟨n, by omega, hnu⟩
  choose nxt hnxt_gt hnxt_out using hstep
  let φ : ℕ → ℕ := fun k => Nat.recOn k (nxt 0) fun _ prev => nxt prev
  have hφ_mono : StrictMono φ := strictMono_nat_of_lt_succ fun k => hnxt_gt (φ k)
  have hφ_out : ∀ k, matSqrt (Qn (φ k)).1 ∉ U := fun k => by
    cases k with
    | zero => exact hnxt_out 0
    | succ r => exact hnxt_out (φ r)
  obtain ⟨S', -, ψ, hψ_mono, hψ_tend⟩ := hK_comp.tendsto_subseq (fun k => hS_mem (φ k))
  have hS'_psd : S'.PosSemidef :=
    (isClosed_posSemidef d).mem_of_tendsto hψ_tend
      (Filter.Eventually.of_forall fun k => matSqrt_posSemidef (Qn (φ (ψ k))).1)
  have hS'_sq : S' * S' = Q.1 := by
    have hmul_tend : Tendsto (fun k => matSqrt (Qn (φ (ψ k))).1 * matSqrt (Qn (φ (ψ k))).1)
        atTop (nhds (S' * S')) := hψ_tend.mul hψ_tend
    have hQ_sub : Tendsto (fun k => (Qn (φ (ψ k))).1) atTop (nhds Q.1) :=
      hQ_tend.comp (hφ_mono.comp hψ_mono).tendsto_atTop
    have heq : (fun k => matSqrt (Qn (φ (ψ k))).1 * matSqrt (Qn (φ (ψ k))).1) =
        fun k => (Qn (φ (ψ k))).1 :=
      funext fun k => matSqrt_mul_self (Qn (φ (ψ k))).2
    rw [heq] at hmul_tend
    exact tendsto_nhds_unique hmul_tend hQ_sub
  have hS'_eq : S' = matSqrt Q.1 := matSqrt_unique hS'_psd hS'_sq
  rw [hS'_eq] at hψ_tend
  have hev := (tendsto_nhds.mp hψ_tend) U hU_open hQU
  obtain ⟨k, hk⟩ := Filter.eventually_atTop.mp hev
  exact hφ_out (ψ k) (hk k le_rfl)

/-- Globally Borel-measurable PSD square root (`matSqrt Q` on `PosSemidef`, `0` elsewhere). -/
noncomputable def matSqrtSafe {d : ℕ} (Q : Matrix (Fin d) (Fin d) ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  by classical exact if Q.PosSemidef then matSqrt Q else 0

lemma matSqrtSafe_eq_of_posSemidef {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ} (hQ : Q.PosSemidef) :
    matSqrtSafe Q = matSqrt Q := by
  classical simp [matSqrtSafe, hQ]

lemma measurable_matSqrtSafe (d : ℕ) : Measurable (matSqrtSafe (d := d)) := by
  classical
  let s : Set (Matrix (Fin d) (Fin d) ℝ) := {Q | Q.PosSemidef}
  have hs_closed : IsClosed s := isClosed_posSemidef d
  have hcont : ContinuousOn (matSqrt (d := d)) s := continuousOn_matSqrt d
  refine measurable_of_isOpen fun U hU => ?_
  have hpre : matSqrtSafe (d := d) ⁻¹' U =
      (s ∩ matSqrt (d := d) ⁻¹' U) ∪ (if (0 : Matrix (Fin d) (Fin d) ℝ) ∈ U then sᶜ else ∅) := by
    ext Q
    simp only [Set.mem_preimage, Set.mem_union, Set.mem_inter_iff, matSqrtSafe, s]
    by_cases hQ : Q.PosSemidef
    · simp [hQ]
    · by_cases h0 : (0 : Matrix (Fin d) (Fin d) ℝ) ∈ U <;> simp [hQ, h0]
  rw [hpre]
  have h1 : MeasurableSet (s ∩ matSqrt (d := d) ⁻¹' U) := by
    have hopen_sub : IsOpen ((Subtype.val : s → Matrix (Fin d) (Fin d) ℝ) ⁻¹' (matSqrt (d := d) ⁻¹' U)) :=
      (continuousOn_iff_continuous_domRestrict.mp hcont).isOpen_preimage U hU
    rw [isOpen_induced_iff] at hopen_sub
    obtain ⟨V, hV_open, hV_eq⟩ := hopen_sub
    have heq : s ∩ matSqrt (d := d) ⁻¹' U = s ∩ V := by
      ext Q; constructor
      · rintro ⟨hQs, hQU⟩
        have hmem : (⟨Q, hQs⟩ : s) ∈ (Subtype.val : s → _) ⁻¹' V := by
          rw [hV_eq]; exact hQU
        exact ⟨hQs, hmem⟩
      · rintro ⟨hQs, hQV⟩
        have hmem : (⟨Q, hQs⟩ : s) ∈ (Subtype.val : s → _) ⁻¹' (matSqrt (d := d) ⁻¹' U) := by
          rw [← hV_eq]; exact hQV
        exact ⟨hQs, hmem⟩
    rw [heq]
    exact hs_closed.measurableSet.inter hV_open.measurableSet
  refine h1.union ?_
  split_ifs
  · exact hs_closed.measurableSet.compl
  · exact MeasurableSet.empty

lemma measurable_matInv (d : ℕ) :
    Measurable (fun Q : Matrix (Fin d) (Fin d) ℝ => Q⁻¹) := by
  have hdet : Continuous (Matrix.det : Matrix (Fin d) (Fin d) ℝ → ℝ) := by
    have hrew : (Matrix.det : Matrix (Fin d) (Fin d) ℝ → ℝ) =
        fun A => ∑ σ : Equiv.Perm (Fin d), ((Equiv.Perm.sign σ : ℤ) : ℝ) * ∏ i : Fin d, A (σ i) i := by
      funext A; simp [Matrix.det_apply, Units.smul_def, zsmul_eq_mul]
    rw [hrew]
    exact continuous_finsetSum Finset.univ fun σ _ =>
      continuous_const.mul (continuous_finsetProd Finset.univ fun i _ =>
        (continuous_apply i).comp (continuous_apply (σ i)))
  have hadj : Continuous (Matrix.adjugate : Matrix (Fin d) (Fin d) ℝ → Matrix (Fin d) (Fin d) ℝ) := by
    refine continuous_pi fun i => continuous_pi fun j => ?_
    have hrew : (fun A : Matrix (Fin d) (Fin d) ℝ => A.adjugate i j) =
        fun A => (A.updateRow j (Pi.single i 1)).det := by
      funext A; simp [Matrix.adjugate_apply]
    rw [hrew]
    have hupd : Continuous (fun A : Matrix (Fin d) (Fin d) ℝ => A.updateRow j (Pi.single i 1)) := by
      refine continuous_pi fun r => continuous_pi fun c => ?_
      by_cases hr : r = j
      · subst hr; simp [Matrix.updateRow_self]; exact continuous_const
      · simp [Matrix.updateRow_ne hr]; exact (continuous_apply c).comp (continuous_apply r)
    exact hdet.comp hupd
  have hrew : (fun Q : Matrix (Fin d) (Fin d) ℝ => Q⁻¹) =
      fun Q => (Q.det)⁻¹ • Q.adjugate := by
    funext Q; simp [Matrix.inv_def, Ring.inverse_eq_inv']
  rw [hrew]
  exact (measurable_inv.comp hdet.measurable).smul hadj.measurable

/-- Scalar log lower bound: for `|x| ≤ 1/2`, `x - x^2 ≤ log (1 + x)`. -/
lemma log_one_add_ge_sub_sq {x : ℝ} (hx : |x| ≤ 1 / 2) :
    x - x ^ 2 ≤ Real.log (1 + x) := by
  have h1 : 0 < 1 + x := by linarith [(abs_le.mp hx).1]
  have h2 : 1 / 2 ≤ 1 + x := by linarith [(abs_le.mp hx).1]
  -- Apply `log u ≥ 1 - 1/u` to `u = 1 + x`, or use `1 - 1/(1+x) = x/(1+x) ≥ x - x^2`?
  -- Wait: `x / (1 + x) - (x - x^2) = x^2 (1 + x - 1) / ...` No! For `x > 0`, `x / (1 + x) = x - x^2 / (1 + x) ≥ x - x^2`!
  -- For `-1/2 ≤ x < 0`, `1/(1 + x) ≤ 1 - x + 2 x^2`, wait: `log(1 + x) = -log(1/(1+x)) ≥ -(1/(1+x) - 1) = x / (1 + x)`.
  -- Check `x / (1 + x) ≥ x - x^2` for `x ∈ [-1/2, 1/2]`:
  -- `x / (1 + x) - (x - x^2) = (x - (x - x^2)(1 + x)) / (1 + x) = x^3 / (1 + x)`! That's negative for `x < 0`!
  -- Instead check `f(x) = log (1 + x) - (x - x^2)`: `f(0) = 0`, `f'(x) = 1/(1+x) - 1 + 2x = x(1 + 2x)/(1+x)`!
  -- For `x ∈ [0, 1/2]`, `f'(x) ≥ 0` so `f(x) ≥ f(0) = 0`!
  -- For `x ∈ [-1/2, 0]`, `1 + 2x ≥ 0` and `x ≤ 0`, so `f'(x) ≤ 0`, hence `f(x) ≥ f(0) = 0`!!
  let f : ℝ → ℝ := fun t => Real.log (1 + t) - (t - t ^ 2)
  have hf_deriv : ∀ t ∈ Set.Icc (-(1 / 2) : ℝ) (1 / 2),
      HasDerivAt f (t * (1 + 2 * t) / (1 + t)) t := by
    intro t ht
    have ht1 : 0 < 1 + t := by linarith [ht.1]
    have hlog : HasDerivAt (fun s => Real.log (1 + s)) (1 / (1 + t)) t := by
      simpa using ((hasDerivAt_id t).const_add 1).log ht1.ne'
    have hpoly : HasDerivAt (fun s => s - s ^ 2) (1 - 2 * t) t := by
      have hsq : HasDerivAt (fun s : ℝ => s ^ 2) (2 * t) t := by simpa using hasDerivAt_pow 2 t
      exact (hasDerivAt_id t).sub hsq
    convert hlog.sub hpoly using 1
    field_simp [ht1.ne']; ring
  rcases le_total 0 x with hx0 | hx0
  · have hmono : MonotoneOn f (Set.Icc 0 (1 / 2)) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) ?_ ?_ ?_
      · exact (Real.continuousOn_log.comp (continuous_const.add continuous_id).continuousOn fun t ht => by
          simp only [Set.mem_compl_iff, Set.mem_singleton_iff, Pi.add_apply, id_eq]; linarith [ht.1]).sub
          (continuous_id.sub (continuous_id.pow 2)).continuousOn
      · intro t ht
        rw [interior_Icc] at ht
        exact (hf_deriv t ⟨by linarith [ht.1], by linarith [ht.2]⟩).differentiableAt.differentiableWithinAt
      · intro t ht
        rw [interior_Icc] at ht
        rw [(hf_deriv t ⟨by linarith [ht.1], by linarith [ht.2]⟩).deriv]
        have ht1 : 0 < 1 + t := by linarith [ht.1]
        have ht2 : 0 ≤ 1 + 2 * t := by linarith [ht.1]
        exact div_nonneg (mul_nonneg ht.1.le ht2) ht1.le
    have h0 : f 0 ≤ f x := hmono ⟨le_rfl, by norm_num⟩ ⟨hx0, (abs_le.mp hx).2⟩ hx0
    dsimp [f] at h0; simp at h0; linarith
  · have hanti : AntitoneOn f (Set.Icc (-(1 / 2)) 0) := by
      refine antitoneOn_of_deriv_nonpos (convex_Icc _ _) ?_ ?_ ?_
      · exact (Real.continuousOn_log.comp (continuous_const.add continuous_id).continuousOn fun t ht => by
          simp only [Set.mem_compl_iff, Set.mem_singleton_iff, Pi.add_apply, id_eq]; linarith [ht.1]).sub
          (continuous_id.sub (continuous_id.pow 2)).continuousOn
      · intro t ht
        rw [interior_Icc] at ht
        exact (hf_deriv t ⟨by linarith [ht.1], by linarith [ht.2]⟩).differentiableAt.differentiableWithinAt
      · intro t ht
        rw [interior_Icc] at ht
        rw [(hf_deriv t ⟨by linarith [ht.1], by linarith [ht.2]⟩).deriv]
        have ht1 : 0 < 1 + t := by linarith [ht.1]
        have ht2 : 0 ≤ 1 + 2 * t := by linarith [ht.1]
        exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg ht.2.le ht2) ht1.le
    have h0 : f 0 ≤ f x := hanti ⟨(abs_le.mp hx).1, hx0⟩ ⟨by norm_num, le_rfl⟩ hx0
    dsimp [f] at h0; simp at h0; linarith

/-- Log-determinant lower bound for symmetric `M` with `‖M‖ ≤ 1/2`:
`(1 + M)` is positive definite and `tr(M) - tr(M^2) ≤ log det(1 + M)`. -/
lemma log_det_one_add_ge {d : ℕ} {M : Matrix (Fin d) (Fin d) ℝ}
    (hM : M.IsHermitian) (hnorm : matOpNorm M ≤ 1 / 2) :
    (1 + M).PosDef ∧ M.trace - (M * M).trace ≤ Real.log (1 + M).det := by
  have heig_bd : ∀ i : Fin d, |hM.eigenvalues i| ≤ 1 / 2 := by
    intro i
    let b := hM.eigenvectorBasis
    have hb1 : ‖b i‖ = 1 := b.orthonormal.1 i
    have heig : matApply M (b i) = hM.eigenvalues i • b i := by
      ext k
      have hmv := hM.mulVec_eigenvectorBasis i
      have hk := congrFun hmv k
      simpa [matApply_apply, Matrix.mulVec, dotProduct, b] using hk
    have h := norm_matApply_le M (b i)
    rw [heig, norm_smul, Real.norm_eq_abs, hb1, mul_one, mul_one] at h
    exact le_trans h hnorm
  have h1M_H : (1 + M).IsHermitian := Matrix.isHermitian_one.add hM
  -- Compute `(1 + M).det = ∏ i, (1 + λ_i)` via `hM.spectral_theorem`!
  have hspec := hM.spectral_theorem
  let U : Matrix (Fin d) (Fin d) ℝ := hM.eigenvectorUnitary.1
  have hU_mem := hM.eigenvectorUnitary.2
  have hU_mul : U * star U = 1 := hU_mem.2
  have hU_mul' : star U * U = 1 := hU_mem.1
  have hM_eq : M = U * Matrix.diagonal hM.eigenvalues * star U := by
    simpa [U, Unitary.conjStarAlgAut_apply] using hspec
  have h1M_eq : 1 + M = U * Matrix.diagonal (fun i => 1 + hM.eigenvalues i) * star U := by
    have hdiag : Matrix.diagonal (fun i : Fin d => 1 + hM.eigenvalues i) =
        (1 : Matrix (Fin d) (Fin d) ℝ) + Matrix.diagonal hM.eigenvalues := by
      ext i j; by_cases h : i = j <;> simp [h]
    calc (1 : Matrix (Fin d) (Fin d) ℝ) + M
        = U * star U + U * Matrix.diagonal hM.eigenvalues * star U := by rw [hU_mul, ← hM_eq]
      _ = U * (1 + Matrix.diagonal hM.eigenvalues) * star U := by
          rw [Matrix.mul_add, Matrix.add_mul, Matrix.mul_one]
      _ = U * Matrix.diagonal (fun i => 1 + hM.eigenvalues i) * star U := by rw [← hdiag]
  have hM2_eq : M * M = U * Matrix.diagonal (fun i => hM.eigenvalues i ^ 2) * star U := by
    calc M * M
        = (U * Matrix.diagonal hM.eigenvalues * star U) * (U * Matrix.diagonal hM.eigenvalues * star U) := by
          rw [← hM_eq]
      _ = U * (Matrix.diagonal hM.eigenvalues * (star U * U) * Matrix.diagonal hM.eigenvalues) * star U := by
          simp only [Matrix.mul_assoc]
      _ = U * (Matrix.diagonal hM.eigenvalues * Matrix.diagonal hM.eigenvalues) * star U := by
          rw [hU_mul', Matrix.mul_one]
      _ = U * Matrix.diagonal (fun i => hM.eigenvalues i ^ 2) * star U := by
          rw [Matrix.diagonal_mul_diagonal]; simp only [← sq]
  have h1M_pd : (1 + M).PosDef := by
    rw [Matrix.posDef_iff_dotProduct_mulVec]
    refine ⟨h1M_H, fun x hx => ?_⟩
    rw [h1M_eq]
    let y : Fin d → ℝ := (star U).mulVec x
    have hy_ne : y ≠ 0 := by
      intro hy0
      dsimp [y] at hy0
      have hx0 : x = 0 := by
        calc x = (1 : Matrix (Fin d) (Fin d) ℝ).mulVec x := (Matrix.one_mulVec x).symm
          _ = (U * star U).mulVec x := by rw [hU_mul]
          _ = U.mulVec ((star U).mulVec x) := (Matrix.mulVec_mulVec x U (star U)).symm
          _ = 0 := by rw [hy0, Matrix.mulVec_zero]
      exact hx hx0
    have hquad : star x ⬝ᵥ (U * Matrix.diagonal (fun i => 1 + hM.eigenvalues i) * star U).mulVec x =
        ∑ i : Fin d, (1 + hM.eigenvalues i) * y i ^ 2 := by
      have h1 : (U * Matrix.diagonal (fun i => 1 + hM.eigenvalues i) * star U).mulVec x =
          U.mulVec ((Matrix.diagonal (fun i => 1 + hM.eigenvalues i)).mulVec y) := by
        dsimp [y]
        rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec]
      have h2 : star x ᵥ* U = star y := by
        ext i
        simp only [y, Matrix.vecMul, Matrix.mulVec, dotProduct, star_trivial, Matrix.star_eq_conjTranspose,
          Matrix.conjTranspose_apply]
        refine Finset.sum_congr rfl fun j _ => mul_comm _ _
      rw [h1, Matrix.dotProduct_mulVec, h2]
      simp only [dotProduct, Matrix.mulVec_diagonal, star_trivial, sq]
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [hquad]
    have hex : ∃ i : Fin d, y i ≠ 0 := by
      by_contra hall; push Not at hall; exact hy_ne (funext hall)
    obtain ⟨i0, hi0⟩ := hex
    refine Finset.sum_pos' (fun i _ => ?_) ⟨i0, Finset.mem_univ i0, ?_⟩
    · have hpos : 0 < 1 + hM.eigenvalues i := by linarith [(abs_le.mp (heig_bd i)).1]
      exact mul_nonneg hpos.le (sq_nonneg _)
    · have hpos : 0 < 1 + hM.eigenvalues i0 := by linarith [(abs_le.mp (heig_bd i0)).1]
      exact mul_pos hpos (sq_pos_of_ne_zero hi0)
  have hdet_eq : (1 + M).det = ∏ i : Fin d, (1 + hM.eigenvalues i) := by
    rw [h1M_eq, Matrix.det_mul, Matrix.det_mul, Matrix.det_diagonal]
    have hUdet : U.det * (star U).det = 1 := by rw [← Matrix.det_mul, hU_mul, Matrix.det_one]
    linear_combination (∏ i : Fin d, (1 + hM.eigenvalues i)) * hUdet
  have htr1 : M.trace = ∑ i : Fin d, hM.eigenvalues i := by
    simpa using hM.trace_eq_sum_eigenvalues
  have htr2 : (M * M).trace = ∑ i : Fin d, hM.eigenvalues i ^ 2 := by
    rw [hM2_eq, Matrix.trace_mul_comm, ← Matrix.mul_assoc, hU_mul', Matrix.one_mul, Matrix.trace_diagonal]
  refine ⟨h1M_pd, ?_⟩
  rw [hdet_eq, htr1, htr2, Real.log_prod (fun i _ => by linarith [(abs_le.mp (heig_bd i)).1]),
    ← Finset.sum_sub_distrib]
  exact Finset.sum_le_sum fun i _ => log_one_add_ge_sub_sq (heig_bd i)

/-- Determinant upper bound: if `Q.PosDef` and `Q ⪯ c I` (`c > 0`), then `log det Q ≤ d log c`. -/
lemma log_det_le_of_matLe_smul_one {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ} {c : ℝ}
    (hQ : Q.PosDef) (hc : 0 < c) (hle : MatLe Q (c • (1 : Matrix (Fin d) (Fin d) ℝ))) :
    Real.log Q.det ≤ (d : ℝ) * Real.log c := by
  have hQ_H := hQ.1
  have hdet : Q.det = ∏ i : Fin d, hQ_H.eigenvalues i := by
    simpa using hQ_H.det_eq_prod_eigenvalues
  have heig_pos : ∀ i : Fin d, 0 < hQ_H.eigenvalues i :=
    (hQ_H.posDef_iff_eigenvalues_pos).mp hQ
  have heig_le : ∀ i : Fin d, hQ_H.eigenvalues i ≤ c := by
    intro i
    let b := hQ_H.eigenvectorBasis
    have hb1 : ‖b i‖ = 1 := b.orthonormal.1 i
    have heig : matApply Q (b i) = hQ_H.eigenvalues i • b i := by
      ext k
      have hmv := hQ_H.mulVec_eigenvectorBasis i
      have hk := congrFun hmv k
      simpa [matApply_apply, Matrix.mulVec, dotProduct, b] using hk
    have h := (matLe_iff_quad hQ_H ((Matrix.PosSemidef.one.smul hc.le).1)).mp hle (b i)
    rw [heig, matApply_mat_smul, matApply_one, inner_smul_right, inner_smul_right,
      real_inner_self_eq_norm_sq, hb1, one_pow, mul_one, mul_one] at h
    exact h
  rw [hdet, Real.log_prod (fun i _ => (heig_pos i).ne')]
  calc ∑ i : Fin d, Real.log (hQ_H.eigenvalues i)
      ≤ ∑ _i : Fin d, Real.log c := Finset.sum_le_sum fun i _ => Real.log_le_log (heig_pos i) (heig_le i)
    _ = (d : ℝ) * Real.log c := by simp

end MatrixPSD

/-! ### Part 3: Singular Value Decomposition (`svd_factorization`) -/
section SVD

/-- Real Singular Value Decomposition: for any `C : Matrix (Fin d) (Fin d) ℝ`,
there exist orthogonal isometries `U, E : ℝ^d ≃ₗᵢ ℝ^d` and singular values `0 ≤ σ i ≤ ‖C‖`
such that `C (E e_i) = σ i • U e_i` for every `i : Fin d`. -/
theorem svd_factorization {d : ℕ} (C : Matrix (Fin d) (Fin d) ℝ) :
    ∃ (U E : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d)) (σ : Fin d → ℝ),
      (∀ i : Fin d, 0 ≤ σ i ∧ σ i ≤ matOpNorm C) ∧
      (∀ i : Fin d, matApply C (E (EuclideanSpace.single i 1)) =
        σ i • U (EuclideanSpace.single i 1)) := by
  let P : Matrix (Fin d) (Fin d) ℝ := Cᵀ * C
  have hP_psd : P.PosSemidef := by
    have h1 : P = Cᴴ * (1 : Matrix (Fin d) (Fin d) ℝ) * C := by
      ext i j; simp [P, Matrix.mul_apply]
    rw [h1]
    exact Matrix.PosSemidef.one.conjTranspose_mul_mul_same C
  have hP_H : P.IsHermitian := hP_psd.1
  let eB : OrthonormalBasis (Fin d) ℝ (EuclideanSpace ℝ (Fin d)) := hP_H.eigenvectorBasis
  let ev : Fin d → ℝ := hP_H.eigenvalues
  have hev_nn : ∀ i : Fin d, 0 ≤ ev i := (hP_H.posSemidef_iff_eigenvalues_nonneg).mp hP_psd
  let σ : Fin d → ℝ := fun i => Real.sqrt (ev i)
  have hσ_nn : ∀ i : Fin d, 0 ≤ σ i := fun i => Real.sqrt_nonneg _
  have hCe_inner : ∀ i j : Fin d,
      inner ℝ (matApply C (eB i)) (matApply C (eB j)) = if i = j then ev i else 0 := by
    intro i j
    rw [inner_matApply_transpose, ← matApply_mul]
    have heig : matApply P (eB i) = ev i • eB i := by
      ext k
      have hmv := hP_H.mulVec_eigenvectorBasis i
      have hk := congrFun hmv k
      simpa [matApply_apply, Matrix.mulVec, dotProduct, eB, ev] using hk
    rw [real_inner_comm]
    change inner ℝ (eB j) (matApply P (eB i)) = _
    rw [heig, inner_smul_right, orthonormal_iff_ite.mp eB.orthonormal j i]
    by_cases hij : i = j
    · subst hij; simp
    · simp [hij, Ne.symm hij]
  have hσ_le : ∀ i : Fin d, σ i ≤ matOpNorm C := by
    intro i
    have hnorm : ‖matApply C (eB i)‖ ^ 2 = ev i := by
      rw [← real_inner_self_eq_norm_sq, hCe_inner i i]; simp
    have hle := norm_matApply_le C (eB i)
    rw [eB.orthonormal.1 i, mul_one] at hle
    have hsq : σ i ^ 2 ≤ matOpNorm C ^ 2 := by
      rw [Real.sq_sqrt (hev_nn i), ← hnorm]
      exact pow_le_pow_left₀ (norm_nonneg _) hle 2
    nlinarith [hσ_nn i, matOpNorm_nonneg C]
  -- Define left singular vectors on `s := {i | 0 < σ i}` and extend to an orthonormal basis `uB`!
  let s : Set (Fin d) := {i | 0 < σ i}
  let v : Fin d → EuclideanSpace ℝ (Fin d) := fun i => (σ i)⁻¹ • matApply C (eB i)
  have hv_ortho : Orthonormal ℝ (s.domRestrict v) := by
    rw [orthonormal_iff_ite]
    intro ⟨i, hi⟩ ⟨j, hj⟩
    dsimp [Set.domRestrict, v]
    rw [inner_smul_left, inner_smul_right, RCLike.conj_to_real, hCe_inner i j]
    by_cases hij : i = j
    · subst hij
      simp only [↓reduceIte]
      have hsq : σ i * σ i = ev i := Real.mul_self_sqrt (hev_nn i)
      have hne : σ i ≠ 0 := hi.ne'
      field_simp [hne]; linarith
    · have hne : (⟨i, hi⟩ : s) ≠ ⟨j, hj⟩ := fun h => hij (congrArg Subtype.val h)
      simp [hij, hne]
  have hfin : Module.finrank ℝ (EuclideanSpace ℝ (Fin d)) = Fintype.card (Fin d) := by
    simp
  obtain ⟨uB, huB⟩ := hv_ortho.exists_orthonormalBasis_extension_of_card_eq hfin
  -- Convert `uB, eB` to orthogonal linear isometry equivalences `U, E : ℝ^d ≃ₗᵢ ℝ^d`!
  let stdB := EuclideanSpace.basisFun (Fin d) ℝ
  let U : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d) :=
    stdB.repr.trans uB.repr.symm
  let E : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d) :=
    stdB.repr.trans eB.repr.symm
  have hU_single : ∀ i : Fin d, U (EuclideanSpace.single i 1) = uB i := fun i => by
    have h1 : stdB i = EuclideanSpace.single i (1 : ℝ) := by
      ext k; simp [stdB, EuclideanSpace.basisFun_apply, PiLp.single_apply]
    rw [← h1]
    dsimp [U]
    simp [OrthonormalBasis.repr_self, OrthonormalBasis.repr_symm_single]
  have hE_single : ∀ i : Fin d, E (EuclideanSpace.single i 1) = eB i := fun i => by
    have h1 : stdB i = EuclideanSpace.single i (1 : ℝ) := by
      ext k; simp [stdB, EuclideanSpace.basisFun_apply, PiLp.single_apply]
    rw [← h1]
    dsimp [E]
    simp [OrthonormalBasis.repr_self, OrthonormalBasis.repr_symm_single]
  refine ⟨U, E, σ, fun i => ⟨hσ_nn i, hσ_le i⟩, fun i => ?_⟩
  rw [hE_single i, hU_single i]
  by_cases hi : 0 < σ i
  · have hu : uB i = (σ i)⁻¹ • matApply C (eB i) := huB i hi
    rw [hu, smul_smul, mul_inv_cancel₀ hi.ne', one_smul]
  · have hσ0 : σ i = 0 := le_antisymm (not_lt.mp hi) (hσ_nn i)
    have hev0 : ev i = 0 := by
      have := Real.sq_sqrt (hev_nn i)
      rw [show Real.sqrt (ev i) = σ i from rfl, hσ0] at this
      linarith
    have hCe0 : ‖matApply C (eB i)‖ ^ 2 = 0 := by
      rw [← real_inner_self_eq_norm_sq, hCe_inner i i]; simp [hev0]
    have hCe_vec0 : matApply C (eB i) = 0 :=
      norm_eq_zero.mp (by nlinarith [norm_nonneg (matApply C (eB i))])
    rw [hCe_vec0, hσ0, zero_smul]

end SVD

/-! ### Part 4: Support Function, Gaussian Width & PSD Support-Gradient Matrix -/
section GaussWidth

/-- Support function `h_H(w) = sup_{v ∈ H} ⟨w, v⟩` of a set `H ⊆ ℝ^d`. -/
noncomputable def suppFunc {d : ℕ} (H : Set (EuclideanSpace ℝ (Fin d)))
    (w : EuclideanSpace ℝ (Fin d)) : ℝ :=
  sSup ((fun v => inner ℝ w v) '' H)

/-- Gaussian width `w(H) = E[sup_{v ∈ H} ⟨W, v⟩]`. -/
noncomputable def gaussWidth {d : ℕ} (H : Set (EuclideanSpace ℝ (Fin d))) : ℝ :=
  ∫ w, suppFunc H w ∂stdGauss d

lemma suppFunc_finset_eq {d : ℕ} (S : Finset (EuclideanSpace ℝ (Fin d))) (hS : S.Nonempty)
    (w : EuclideanSpace ℝ (Fin d)) :
    suppFunc (S : Set (EuclideanSpace ℝ (Fin d))) w = S.sup' hS (fun v => inner ℝ w v) := by
  unfold suppFunc
  refine IsGreatest.csSup_eq ⟨?_, ?_⟩
  · obtain ⟨v, hv, hvm⟩ := Finset.exists_mem_eq_sup' hS (fun v => inner ℝ w v)
    exact ⟨v, hv, hvm.symm⟩
  · rintro _ ⟨v, hv, rfl⟩
    exact Finset.le_sup' (fun v => inner ℝ w v) hv

lemma suppFunc_lipschitz {d : ℕ} {H : Set (EuclideanSpace ℝ (Fin d))} {R : ℝ}
    (hH_ne : H.Nonempty) (hH_bd : ∀ v ∈ H, ‖v‖ ≤ R)
    (x y : EuclideanSpace ℝ (Fin d)) :
    |suppFunc H x - suppFunc H y| ≤ R * ‖x - y‖ := by
  have hbd : ∀ z : EuclideanSpace ℝ (Fin d), BddAbove ((fun v => inner ℝ z v) '' H) := fun z =>
    ⟨‖z‖ * R, by
      rintro _ ⟨v, hv, rfl⟩
      exact le_trans (real_inner_le_norm z v) (mul_le_mul_of_nonneg_left (hH_bd v hv) (norm_nonneg z))⟩
  have h1 : ∀ a b : EuclideanSpace ℝ (Fin d), suppFunc H a - suppFunc H b ≤ R * ‖a - b‖ := by
    intro a b
    unfold suppFunc
    have hle : sSup ((fun v => inner ℝ a v) '' H) ≤ sSup ((fun v => inner ℝ b v) '' H) + R * ‖a - b‖ := by
      refine csSup_le (hH_ne.image _) ?_
      rintro _ ⟨v, hv, rfl⟩
      have hbv : inner ℝ b v ≤ sSup ((fun v => inner ℝ b v) '' H) :=
        le_csSup (hbd b) ⟨v, hv, rfl⟩
      have hdiff : inner ℝ a v - inner ℝ b v ≤ R * ‖a - b‖ := by
        rw [← inner_sub_left]
        calc inner ℝ (a - b) v ≤ ‖a - b‖ * ‖v‖ := real_inner_le_norm _ _
          _ ≤ ‖a - b‖ * R := mul_le_mul_of_nonneg_left (hH_bd v hv) (norm_nonneg _)
          _ = R * ‖a - b‖ := mul_comm _ _
      linarith
    linarith
  rw [abs_le]
  refine ⟨?_, h1 x y⟩
  have := h1 y x
  rw [norm_sub_rev] at this
  linarith

lemma suppFunc_convexOn {d : ℕ} {H : Set (EuclideanSpace ℝ (Fin d))} {R : ℝ}
    (hH_ne : H.Nonempty) (hH_bd : ∀ v ∈ H, ‖v‖ ≤ R) :
    ConvexOn ℝ Set.univ (suppFunc H) := by
  have hbd : ∀ z : EuclideanSpace ℝ (Fin d), BddAbove ((fun v => inner ℝ z v) '' H) := fun z =>
    ⟨‖z‖ * R, by
      rintro _ ⟨v, hv, rfl⟩
      exact le_trans (real_inner_le_norm z v) (mul_le_mul_of_nonneg_left (hH_bd v hv) (norm_nonneg z))⟩
  refine ⟨convex_univ, fun x _ y _ a b ha hb _ => ?_⟩
  unfold suppFunc
  refine csSup_le (hH_ne.image _) ?_
  rintro _ ⟨v, hv, rfl⟩
  dsimp only
  rw [inner_add_left, inner_smul_left, inner_smul_left, RCLike.conj_to_real, RCLike.conj_to_real]
  simp only [smul_eq_mul]
  exact add_le_add
    (mul_le_mul_of_nonneg_left (le_csSup (hbd x) ⟨v, hv, rfl⟩) ha)
    (mul_le_mul_of_nonneg_left (le_csSup (hbd y) ⟨v, hv, rfl⟩) hb)

/-- Recursive helper for deterministic tie-breaking argmax over a nonempty `Finset`. -/
noncomputable def finsetArgmaxAux {d : ℕ} (S : Finset (EuclideanSpace ℝ (Fin d)))
    (hS : S.Nonempty) : ℕ → EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)
  | 0, _ => hS.choose
  | k + 1, w => open Classical in
      if hk : k < S.card then
        if inner ℝ w ((S.equivFin.symm ⟨k, hk⟩).1) = S.sup' hS (fun v => inner ℝ w v) then
          (S.equivFin.symm ⟨k, hk⟩).1
        else finsetArgmaxAux S hS k w
      else finsetArgmaxAux S hS k w

/-- Deterministic tie-breaking argmax over a nonempty finite set `S : Finset (ℝ^d)`. -/
noncomputable def finsetArgmax {d : ℕ} (S : Finset (EuclideanSpace ℝ (Fin d)))
    (hS : S.Nonempty) (w : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  finsetArgmaxAux S hS S.card w

private lemma finsetArgmaxAux_mem {d : ℕ} (S : Finset (EuclideanSpace ℝ (Fin d))) (hS : S.Nonempty)
    (k : ℕ) (w : EuclideanSpace ℝ (Fin d)) :
    finsetArgmaxAux S hS k w ∈ S := by
  induction k with
  | zero => exact hS.choose_spec
  | succ k ih =>
      unfold finsetArgmaxAux
      split_ifs with hk
      · exact (S.equivFin.symm ⟨k, hk⟩).2
      · exact ih
      · exact ih

lemma finsetArgmax_mem {d : ℕ} (S : Finset (EuclideanSpace ℝ (Fin d))) (hS : S.Nonempty)
    (w : EuclideanSpace ℝ (Fin d)) :
    finsetArgmax S hS w ∈ S :=
  finsetArgmaxAux_mem S hS S.card w

private lemma inner_finsetArgmaxAux_eq_sup' {d : ℕ} (S : Finset (EuclideanSpace ℝ (Fin d)))
    (hS : S.Nonempty) (w : EuclideanSpace ℝ (Fin d)) :
    ∀ k : ℕ, (∃ j : Fin S.card, j.1 < k ∧ inner ℝ w (S.equivFin.symm j).1 = S.sup' hS (fun v => inner ℝ w v)) →
      inner ℝ w (finsetArgmaxAux S hS k w) = S.sup' hS (fun v => inner ℝ w v)
  | 0, ⟨j, hj, _⟩ => by omega
  | k + 1, ⟨j, hj, hjeq⟩ => by
      unfold finsetArgmaxAux
      split_ifs with hk hcur
      · exact hcur
      · refine inner_finsetArgmaxAux_eq_sup' S hS w k ⟨j, ?_, hjeq⟩
        by_contra hge
        have hjk : j = ⟨k, hk⟩ := Fin.ext (show j.1 = k by omega)
        rw [hjk] at hjeq
        exact hcur hjeq
      · refine inner_finsetArgmaxAux_eq_sup' S hS w k ⟨j, ?_, hjeq⟩
        have hjk : j.1 < S.card := j.2
        omega

lemma inner_finsetArgmax_eq_suppFunc {d : ℕ} (S : Finset (EuclideanSpace ℝ (Fin d))) (hS : S.Nonempty)
    (w : EuclideanSpace ℝ (Fin d)) :
    inner ℝ w (finsetArgmax S hS w) = suppFunc (S : Set (EuclideanSpace ℝ (Fin d))) w := by
  rw [suppFunc_finset_eq S hS w]
  obtain ⟨v, hv, hvm⟩ := Finset.exists_mem_eq_sup' hS (fun v => inner ℝ w v)
  refine inner_finsetArgmaxAux_eq_sup' S hS w S.card ⟨S.equivFin ⟨v, hv⟩, (S.equivFin ⟨v, hv⟩).2, ?_⟩
  simpa using hvm.symm

lemma measurable_finsetArgmax {d : ℕ} (S : Finset (EuclideanSpace ℝ (Fin d))) (hS : S.Nonempty) :
    Measurable (finsetArgmax S hS) := by
  have hsup_meas : Measurable (fun w : EuclideanSpace ℝ (Fin d) => S.sup' hS (fun v => inner ℝ w v)) := by
    have hcont : Continuous (fun w : EuclideanSpace ℝ (Fin d) => suppFunc (S : Set _) w) := by
      let R := S.sup' hS (fun v => ‖v‖)
      have hR : 0 ≤ R := le_trans (norm_nonneg _) (Finset.le_sup' (fun v => ‖v‖) hS.choose_spec)
      refine Metric.continuous_iff.mpr fun w ε hε => ⟨ε / (R + 1), by positivity, fun x hx => ?_⟩
      rw [Real.dist_eq]
      calc |suppFunc (S : Set _) x - suppFunc (S : Set _) w|
          ≤ R * ‖x - w‖ := suppFunc_lipschitz (Finset.coe_nonempty.mpr hS)
              (fun v hv => Finset.le_sup' (fun v => ‖v‖) hv) x w
        _ < (R + 1) * (ε / (R + 1)) := by
            have h1 : ‖x - w‖ < ε / (R + 1) := by simpa [dist_eq_norm] using hx
            nlinarith [norm_nonneg (x - w)]
        _ = ε := mul_div_cancel₀ ε (by positivity)
    have heq : (fun w : EuclideanSpace ℝ (Fin d) => S.sup' hS (fun v => inner ℝ w v)) =
        suppFunc (S : Set _) := funext fun w => (suppFunc_finset_eq S hS w).symm
    rw [heq]; exact hcont.measurable
  have haux : ∀ k : ℕ, Measurable (finsetArgmaxAux S hS k) := by
    intro k
    induction k with
    | zero => exact measurable_const
    | succ k ih =>
        by_cases hk : k < S.card
        · have heq : finsetArgmaxAux S hS (k + 1) = fun w =>
              open Classical in
              if inner ℝ w ((S.equivFin.symm ⟨k, hk⟩).1) = S.sup' hS (fun v => inner ℝ w v) then
                (S.equivFin.symm ⟨k, hk⟩).1
              else finsetArgmaxAux S hS k w := by
            funext w; dsimp only [finsetArgmaxAux]; simp only [hk, ↓reduceDIte]
          rw [heq]
          exact Measurable.ite
            (measurableSet_eq_fun (continuous_id.inner continuous_const).measurable hsup_meas)
            measurable_const ih
        · have heq : finsetArgmaxAux S hS (k + 1) = finsetArgmaxAux S hS k := by
            funext w; dsimp only [finsetArgmaxAux]; simp only [hk, ↓reduceDIte]
          rw [heq]; exact ih
  exact haux S.card

/-- Support-maximizer cross-covariance matrix `U_S = E[Y(W) Wᵀ]` for a finite set `S`. -/
noncomputable def supportCovMat {d : ℕ} (S : Finset (EuclideanSpace ℝ (Fin d)))
    (hS : S.Nonempty) : Matrix (Fin d) (Fin d) ℝ :=
  Matrix.of fun i j => ∫ w, (finsetArgmax S hS w i) * (w j) ∂stdGauss d

/-- A nonzero hyperplane `{w | ⟨w, a⟩ = 0}` has `stdGauss d`-measure 0. -/
lemma stdGauss_hyperplane_zero {d : ℕ} {a : EuclideanSpace ℝ (Fin d)} (ha : a ≠ 0) :
    stdGauss d {w | inner ℝ w a = 0} = 0 := by
  let u : EuclideanSpace ℝ (Fin d) := (‖a‖)⁻¹ • a
  have ha_pos : 0 < ‖a‖ := norm_pos_iff.mpr ha
  have hu : ‖u‖ = 1 := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr ha_pos), inv_mul_cancel₀ ha_pos.ne']
  have hmap := stdGauss_map_inner_unit hu
  have hpre : {w : EuclideanSpace ℝ (Fin d) | inner ℝ w a = 0} =
      (fun w : EuclideanSpace ℝ (Fin d) => inner ℝ u w) ⁻¹' {0} := by
    ext w
    simp only [Set.mem_ofPred_eq, Set.mem_preimage, Set.mem_singleton_iff, u, inner_smul_left,
      RCLike.conj_to_real, real_inner_comm w a]
    constructor
    · intro h; rw [h, mul_zero]
    · intro h; exact (mul_eq_zero.mp h).resolve_left (inv_ne_zero ha_pos.ne')
  have hmeas_in : Measurable (fun w : EuclideanSpace ℝ (Fin d) => inner ℝ u w) :=
    (innerSL ℝ u).continuous.measurable
  rw [hpre, ← Measure.map_apply hmeas_in (measurableSet_singleton 0), hmap]
  have hpdf : gaussianReal 0 1 = volume.withDensity (gaussianPDF 0 1) :=
    gaussianReal_of_var_ne_zero 0 one_ne_zero
  rw [hpdf, withDensity_apply _ (measurableSet_singleton 0)]
  have hvol0 : (volume : Measure ℝ) {0} = 0 := by
    have : ({0} : Set ℝ) = Set.Icc 0 0 := by ext x; simp [le_antisymm_iff]
    rw [this, Real.volume_Icc]; simp
  simp [Measure.restrict_singleton, hvol0]

private lemma stdGauss_integrable_inner_aux {d : ℕ} (u : EuclideanSpace ℝ (Fin d)) :
    Integrable (fun z : EuclideanSpace ℝ (Fin d) => inner ℝ u z) (stdGauss d) := by
  refine Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul ‖u‖)
    (innerSL ℝ u).continuous.measurable.aestronglyMeasurable
    (Filter.Eventually.of_forall fun z => ?_)
  rw [Real.norm_eq_abs, pow_one]
  calc |inner ℝ u z| ≤ ‖u‖ * ‖z‖ := abs_real_inner_le_norm u z
    _ ≤ ‖u‖ * (1 + ‖z‖) := by nlinarith [norm_nonneg u]

private lemma stdGauss_integrable_inner_mul_aux {d : ℕ} (a b : EuclideanSpace ℝ (Fin d)) :
    Integrable (fun z : EuclideanSpace ℝ (Fin d) => inner ℝ a z * inner ℝ b z) (stdGauss d) := by
  refine Integrable.mono' ((integrable_pow_one_add_norm d 2).const_mul (‖a‖ * ‖b‖))
    (((innerSL ℝ a).continuous.mul (innerSL ℝ b).continuous).measurable).aestronglyMeasurable
    (Filter.Eventually.of_forall fun z => ?_)
  rw [Real.norm_eq_abs, abs_mul]
  have h1 := mul_le_mul (abs_real_inner_le_norm a z) (abs_real_inner_le_norm b z)
    (abs_nonneg _) (by positivity)
  have hnn : 0 ≤ ‖a‖ * ‖b‖ := by positivity
  nlinarith [norm_nonneg z]

private lemma supportCovMat_quad_eq {d : ℕ} (S : Finset (EuclideanSpace ℝ (Fin d)))
    (hS : S.Nonempty) (u v : EuclideanSpace ℝ (Fin d)) :
    inner ℝ u (matApply (supportCovMat S hS) v) =
      gaussHessBilin (suppFunc (S : Set (EuclideanSpace ℝ (Fin d)))) 0 u v := by
  let h : EuclideanSpace ℝ (Fin d) → ℝ := suppFunc (S : Set (EuclideanSpace ℝ (Fin d)))
  let Y : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) := finsetArgmax S hS
  let R : ℝ := S.sup' hS (fun x => ‖x‖)
  have hR : 0 ≤ R := le_trans (norm_nonneg _) (Finset.le_sup' (fun x => ‖x‖) hS.choose_spec)
  have hS_bd : ∀ x ∈ S, ‖x‖ ≤ R := fun x hx => Finset.le_sup' (fun y => ‖y‖) hx
  have hY_bd : ∀ w, ‖Y w‖ ≤ R := fun w => hS_bd (Y w) (finsetArgmax_mem S hS w)
  have hY_meas : Measurable Y := measurable_finsetArgmax S hS
  have hh_lip : ∀ x y, |h x - h y| ≤ R * ‖x - y‖ :=
    fun x y => suppFunc_lipschitz (Finset.coe_nonempty.mpr hS) hS_bd x y
  have hh_poly : HasPolyGrowth h := by
    refine ⟨?_, R + |h 0|, 1, by positivity, fun x => ?_⟩
    · have hcont : Continuous h := by
        refine Metric.continuous_iff.mpr fun x ε hε => ⟨ε / (R + 1), by positivity, fun y hy => ?_⟩
        rw [Real.dist_eq]
        have h1 : ‖y - x‖ < ε / (R + 1) := by simpa [dist_eq_norm] using hy
        calc |h y - h x| ≤ R * ‖y - x‖ := hh_lip y x
          _ < (R + 1) * (ε / (R + 1)) := by nlinarith [norm_nonneg (y - x)]
          _ = ε := mul_div_cancel₀ ε (by positivity)
      exact hcont.measurable
    · have h1 := hh_lip x 0
      rw [sub_zero] at h1
      have h2 : |h x| ≤ |h 0| + R * ‖x‖ := by linarith [abs_sub_abs_le_abs_sub (h x) (h 0)]
      rw [pow_one]
      nlinarith [norm_nonneg x, abs_nonneg (h 0)]
  have hY_int : ∀ i j : Fin d, Integrable (fun w : EuclideanSpace ℝ (Fin d) => Y w i * w j) (stdGauss d) := by
    intro i j
    have hdom : Integrable (fun w : EuclideanSpace ℝ (Fin d) => R * (1 + ‖w‖) ^ 1) (stdGauss d) :=
      (integrable_pow_one_add_norm d 1).const_mul R
    refine Integrable.mono' hdom
      (((EuclideanSpace.proj i).continuous.measurable.comp hY_meas).mul
        (EuclideanSpace.proj j).continuous.measurable).aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => ?_)
    rw [Real.norm_eq_abs, abs_mul, pow_one]
    have h1 : |Y w i| ≤ R := le_trans (PiLp.norm_apply_le (Y w) i) (hY_bd w)
    have h2 : |w j| ≤ ‖w‖ := PiLp.norm_apply_le w j
    calc |Y w i| * |w j| ≤ R * ‖w‖ := mul_le_mul h1 h2 (abs_nonneg _) hR
      _ ≤ R * (1 + ‖w‖) := by nlinarith
  have hLHS' : inner ℝ u (matApply (supportCovMat S hS) v) =
      ∫ w, inner ℝ (Y w) u * inner ℝ w v ∂stdGauss d := by
    rw [EuclideanSpace.inner_eq_star_dotProduct]
    simp only [dotProduct, star_trivial, matApply_apply, supportCovMat, Matrix.of_apply,
      Finset.sum_mul]
    have hterm : ∀ i j : Fin d,
        (∫ w, finsetArgmax S hS w i * w j ∂stdGauss d) * v j * u i =
          ∫ w, (v j * u i) * (Y w i * w j) ∂stdGauss d := fun i j => by
      rw [integral_const_mul]; dsimp only [Y]; ring
    simp_rw [hterm]
    have hinner_sum : ∀ i : Fin d,
        ∑ j : Fin d, ∫ w, (v j * u i) * (Y w i * w j) ∂stdGauss d =
          ∫ w, ∑ j : Fin d, (v j * u i) * (Y w i * w j) ∂stdGauss d := fun i =>
      (integral_finsetSum Finset.univ fun j _ => (hY_int i j).const_mul _).symm
    simp_rw [hinner_sum]
    rw [← integral_finsetSum Finset.univ fun i _ =>
      integrable_finsetSum Finset.univ fun j _ => (hY_int i j).const_mul _]
    refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    dsimp only
    rw [EuclideanSpace.inner_eq_star_dotProduct, EuclideanSpace.inner_eq_star_dotProduct]
    simp only [dotProduct, star_trivial, Finset.sum_mul]
    simp only [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  rw [hLHS']
  let ε : ℕ → ℝ := fun n => ((n : ℝ) + 1)⁻¹
  let hn : ℕ → EuclideanSpace ℝ (Fin d) → ℝ := fun n x =>
    ∫ z, h (x + ε n • z) ∂stdGauss d
  let gn : ℕ → EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) := fun n x =>
    (ε n)⁻¹ • ∫ z, h (x + ε n • z) • z ∂stdGauss d
  have hhn_eq : ∀ n x, hn n x = gaussSmooth (fun y => h (ε n • y)) ((ε n)⁻¹ • x) := by
    intro n x
    dsimp [hn, gaussSmooth]
    refine integral_congr_ae (Filter.Eventually.of_forall fun z => ?_)
    dsimp only
    have hε_ne : ε n ≠ 0 := by dsimp [ε]; positivity
    have harg : ε n • ((ε n)⁻¹ • x + z) = x + ε n • z := by
      rw [smul_add, smul_smul, mul_inv_cancel₀ hε_ne, one_smul]
    rw [harg]
  have hgn_eq : ∀ n x, gn n x = (ε n)⁻¹ • gaussGrad (fun y => h (ε n • y)) ((ε n)⁻¹ • x) := by
    intro n x
    dsimp [gn, gaussGrad]
    congr 1
    refine integral_congr_ae (Filter.Eventually.of_forall fun z => ?_)
    dsimp only
    have hε_ne : ε n ≠ 0 := by dsimp [ε]; positivity
    have harg : ε n • ((ε n)⁻¹ • x + z) = x + ε n • z := by
      rw [smul_add, smul_smul, mul_inv_cancel₀ hε_ne, one_smul]
    rw [harg]
  have hscaled_poly : ∀ n, HasPolyGrowth (fun y => h (ε n • y)) := fun n => by
    obtain ⟨hmeas, C, k, hC, hbd⟩ := hh_poly
    have hsmul_cont : Continuous (fun y : EuclideanSpace ℝ (Fin d) => ε n • y) := by fun_prop
    refine ⟨hmeas.comp hsmul_cont.measurable, C, k, hC, fun y => ?_⟩
    calc |h (ε n • y)| ≤ C * (1 + ‖ε n • y‖) ^ k := hbd _
      _ ≤ C * (1 + ‖y‖) ^ k := by
          refine mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ k) hC
          rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by dsimp [ε]; positivity)]
          have hle1 : ε n ≤ 1 := by dsimp [ε]; rw [inv_le_one₀ (by positivity)]; linarith
          nlinarith [norm_nonneg y]
  have hgn_fderiv : ∀ n x, HasFDerivAt (hn n) (innerSL ℝ (gn n x)) x := by
    intro n x
    have h1 := hasFDerivAt_gaussSmooth (hscaled_poly n) ((ε n)⁻¹ • x)
    have hlin : HasFDerivAt (fun y : EuclideanSpace ℝ (Fin d) => (ε n)⁻¹ • y)
        ((ε n)⁻¹ • ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin d))) x :=
      (hasFDerivAt_id x).const_smul (ε n)⁻¹
    have hcomp := h1.comp x hlin
    have hrew : hn n = (gaussSmooth (fun y => h (ε n • y))) ∘ (fun y => (ε n)⁻¹ • y) :=
      funext (hhn_eq n)
    rw [hrew]
    convert hcomp using 1
    ext y
    simp only [ContinuousLinearMap.comp_apply, _root_.smul_apply,
      ContinuousLinearMap.id_apply, innerSL_apply_apply, hgn_eq n x, inner_smul_left,
      inner_smul_right, RCLike.conj_to_real]
  have hgn_bd : ∀ n x, ‖gn n x‖ ≤ R := by
    intro n x
    have hε_pos : 0 < ε n := by dsimp [ε]; positivity
    have hlip_s : ∀ a b, |h (ε n • a) - h (ε n • b)| ≤ (R * ε n) * ‖a - b‖ := fun a b => by
      calc |h (ε n • a) - h (ε n • b)| ≤ R * ‖ε n • a - ε n • b‖ := hh_lip _ _
        _ = R * (ε n * ‖a - b‖) := by rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos hε_pos]
        _ = (R * ε n) * ‖a - b‖ := by ring
    rw [hgn_eq n x, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hε_pos)]
    calc (ε n)⁻¹ * ‖gaussGrad (fun y => h (ε n • y)) ((ε n)⁻¹ • x)‖
        ≤ (ε n)⁻¹ * (R * ε n) :=
          mul_le_mul_of_nonneg_left (norm_gaussGrad_le_of_lipschitz (mul_nonneg hR hε_pos.le) hlip_s _) (by positivity)
      _ = R := by field_simp [hε_pos.ne']
  have hgn_cont : ∀ n, Continuous (gn n) := by
    intro n
    have h1 : ∀ i : Fin d, Continuous (fun x => inner ℝ (gn n x) (EuclideanSpace.single i 1)) := fun i => by
      have hcomp : (fun x => inner ℝ (gn n x) (EuclideanSpace.single i 1)) =
          fun x => (ε n)⁻¹ * inner ℝ (gaussGrad (fun y => h (ε n • y)) ((ε n)⁻¹ • x))
            (EuclideanSpace.single i 1) := by
        funext x; rw [hgn_eq n x, inner_smul_left, RCLike.conj_to_real]
      rw [hcomp]
      refine continuous_const.mul ?_
      have hdiff : Continuous (fun z => inner ℝ (gaussGrad (fun y => h (ε n • y)) z) (EuclideanSpace.single i 1)) :=
        continuous_iff_continuousAt.mpr fun z =>
          (hasFDerivAt_gaussGrad_inner (hscaled_poly n) z (EuclideanSpace.single i 1)).continuousAt
      exact hdiff.comp (by fun_prop)
    have hgn_i : ∀ i : Fin d, Continuous (fun x => gn n x i) := fun i => by
      have hi : (fun x => gn n x i) = fun x => inner ℝ (gn n x) (EuclideanSpace.single i 1) := by
        funext x; simp [EuclideanSpace.inner_single_right]
      rw [hi]; exact h1 i
    exact (EuclideanSpace.equiv (Fin d) ℝ).symm.continuous.comp (continuous_pi hgn_i)
  have hshift_int : ∀ n x, Integrable (fun z => h (x + ε n • z)) (stdGauss d) := by
    intro n x
    have hε_ne : ε n ≠ 0 := by dsimp [ε]; positivity
    have h1 := integrable_hasPolyGrowth_shift (hscaled_poly n) ((ε n)⁻¹ • x)
    refine h1.congr (Filter.Eventually.of_forall fun z => ?_)
    dsimp only
    have harg : ε n • ((ε n)⁻¹ • x + z) = x + ε n • z := by
      rw [smul_add, smul_smul, mul_inv_cancel₀ hε_ne, one_smul]
    rw [harg]
  have hhn_lip : ∀ n x y, |hn n x - hn n y| ≤ R * ‖x - y‖ := by
    intro n x y
    dsimp [hn]
    rw [← integral_sub (hshift_int n x) (hshift_int n y)]
    calc |∫ z, (h (x + ε n • z) - h (y + ε n • z)) ∂stdGauss d|
        ≤ ∫ z, |h (x + ε n • z) - h (y + ε n • z)| ∂stdGauss d := abs_integral_le_integral_abs
      _ ≤ ∫ _z, (R * ‖x - y‖) ∂stdGauss d := integral_mono_of_nonneg
          (Filter.Eventually.of_forall fun _ => abs_nonneg _) (integrable_const _)
          (Filter.Eventually.of_forall fun z => by
            have h1 := hh_lip (x + ε n • z) (y + ε n • z)
            simpa [add_sub_add_right_eq_sub] using h1)
      _ = R * ‖x - y‖ := by rw [integral_const, probReal_univ, one_smul]
  have hhn_unif : ∀ n x, |hn n x - h x| ≤ ε n * (R * ∫ z, ‖z‖ ∂stdGauss d) := by
    intro n x
    have hε_pos : 0 < ε n := by dsimp [ε]; positivity
    have hrew : hn n x - h x = ∫ z, (h (x + ε n • z) - h x) ∂stdGauss d := by
      dsimp [hn]
      rw [integral_sub (hshift_int n x) (integrable_const _), integral_const, probReal_univ, one_smul]
    rw [hrew]
    have hnorm_int : Integrable (fun z : EuclideanSpace ℝ (Fin d) => ‖z‖) (stdGauss d) := by
      simpa using stdGauss_integrable_norm_pow d 1
    calc |∫ z, (h (x + ε n • z) - h x) ∂stdGauss d|
        ≤ ∫ z, |h (x + ε n • z) - h x| ∂stdGauss d := abs_integral_le_integral_abs
      _ ≤ ∫ z, (ε n * R) * ‖z‖ ∂stdGauss d := integral_mono_of_nonneg
          (Filter.Eventually.of_forall fun _ => abs_nonneg _)
          (hnorm_int.const_mul _)
          (Filter.Eventually.of_forall fun z => by
            have h1 := hh_lip (x + ε n • z) x
            rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos hε_pos] at h1
            linarith)
      _ = ε n * (R * ∫ z, ‖z‖ ∂stdGauss d) := by rw [integral_const_mul]; ring
  have hhn_poly : ∀ n, HasPolyGrowth (hn n) := fun n => by
    refine ⟨?_, R + |hn n 0|, 1, by positivity, fun x => ?_⟩
    · refine Metric.continuous_iff.mpr (fun x δ hδ => ⟨δ / (R + 1), by positivity, fun y hy => ?_⟩) |>.measurable
      rw [Real.dist_eq]
      have h1 : ‖y - x‖ < δ / (R + 1) := by simpa [dist_eq_norm] using hy
      calc |hn n y - hn n x| ≤ R * ‖y - x‖ := hhn_lip n y x
        _ < (R + 1) * (δ / (R + 1)) := by nlinarith [norm_nonneg (y - x)]
        _ = δ := mul_div_cancel₀ δ (by positivity)
    · have h1 := hhn_lip n x 0
      rw [sub_zero] at h1
      have h2 : |hn n x| ≤ |hn n 0| + R * ‖x‖ := by linarith [abs_sub_abs_le_abs_sub (hn n x) (hn n 0)]
      rw [pow_one]; nlinarith [norm_nonneg x, abs_nonneg (hn n 0)]
  have hstep_n : ∀ n : ℕ,
      gaussHessBilin (hn n) 0 u v = ∫ w, inner ℝ (gn n w) u * inner ℝ w v ∂stdGauss d := fun n => by
    have hgn_poly : HasPolyGrowth (fun x => ‖gn n x‖) :=
      ⟨(hgn_cont n).norm.measurable, R, 0, hR, fun x => by
        rw [pow_zero, mul_one, abs_of_nonneg (norm_nonneg _)]; exact hgn_bd n x⟩
    have h1 := gaussHessBilin_eq_integral_fderiv (hhn_poly n) (hgn_cont n) hgn_poly (hgn_fderiv n) 0 u v
    simp only [zero_add] at h1
    rw [h1]
    refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    dsimp only
    rw [real_inner_comm w v]
  have hLHS_lim : Tendsto (fun n => gaussHessBilin (hn n) 0 u v) atTop
      (nhds (gaussHessBilin h 0 u v)) := by
    unfold gaussHessBilin
    simp only [zero_add]
    let C0 := R * ∫ z, ‖z‖ ∂stdGauss d
    have hC0 : 0 ≤ C0 := mul_nonneg hR (integral_nonneg_of_ae (Filter.Eventually.of_forall fun _ => by
      dsimp only [Pi.zero_apply]; exact norm_nonneg _))
    have hdom : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        (|h w| + C0) * |inner ℝ u w * inner ℝ v w - inner ℝ u v|) (stdGauss d) := by
      obtain ⟨hhm, Ch, kh, hCh, hhb⟩ := hh_poly
      have hdom2 : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
          ((Ch + C0) * (‖u‖ * ‖v‖ + ‖u‖ * ‖v‖)) * (1 + ‖w‖) ^ (kh + 2)) (stdGauss d) :=
        (integrable_pow_one_add_norm d (kh + 2)).const_mul _
      refine Integrable.mono' hdom2
        (((continuous_abs.measurable.comp hhm).add measurable_const).mul
          (continuous_abs.measurable.comp
            (((innerSL ℝ u).continuous.mul (innerSL ℝ v).continuous).sub continuous_const).measurable)).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => ?_)
      rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (by positivity) (abs_nonneg _))]
      have h1 : |h w| + C0 ≤ (Ch + C0) * (1 + ‖w‖) ^ kh := by
        have h1ge : (1 : ℝ) ≤ (1 + ‖w‖) ^ kh := one_le_pow₀ (by linarith [norm_nonneg w])
        nlinarith [hhb w]
      have h2 : |inner ℝ u w * inner ℝ v w - inner ℝ u v| ≤
          (‖u‖ * ‖v‖ + ‖u‖ * ‖v‖) * (1 + ‖w‖) ^ 2 := by
        calc |inner ℝ u w * inner ℝ v w - inner ℝ u v|
            ≤ |inner ℝ u w * inner ℝ v w| + |inner ℝ u v| := abs_sub _ _
          _ ≤ (‖u‖ * ‖w‖) * (‖v‖ * ‖w‖) + ‖u‖ * ‖v‖ := by
              rw [abs_mul]
              exact add_le_add (mul_le_mul (abs_real_inner_le_norm u w) (abs_real_inner_le_norm v w)
                (abs_nonneg _) (by positivity)) (abs_real_inner_le_norm u v)
          _ ≤ (‖u‖ * ‖v‖ + ‖u‖ * ‖v‖) * (1 + ‖w‖) ^ 2 := by
              have hnn : 0 ≤ ‖u‖ * ‖v‖ := by positivity
              nlinarith [norm_nonneg w, sq_nonneg ‖w‖]
      rw [pow_add]
      have h12 := mul_le_mul h1 h2 (abs_nonneg _) (by positivity)
      linarith
    refine MeasureTheory.tendsto_integral_of_dominated_convergence (μ := stdGauss d)
      (fun w => (|h w| + C0) * |inner ℝ u w * inner ℝ v w - inner ℝ u v|)
      (fun n => ((hhn_poly n).1.mul
        (((innerSL ℝ u).continuous.mul (innerSL ℝ v).continuous).sub continuous_const).measurable).aestronglyMeasurable)
      hdom
      (fun n => Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_mul]
        refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
        have h1 := hhn_unif n w
        have hε1 : ε n ≤ 1 := by dsimp [ε]; rw [inv_le_one₀ (by positivity)]; linarith
        have h2 : |hn n w| ≤ |h w| + ε n * C0 := by linarith [abs_sub_abs_le_abs_sub (hn n w) (h w)]
        nlinarith)
      (Filter.Eventually.of_forall fun w => by
        have hlim : Tendsto (fun n => hn n w) atTop (nhds (h w)) := by
          rw [Metric.tendsto_atTop]
          intro δ hδ
          obtain ⟨N, hN⟩ := exists_nat_gt (C0 / δ)
          refine ⟨N, fun n hn' => ?_⟩
          rw [Real.dist_eq]
          refine lt_of_le_of_lt (hhn_unif n w) ?_
          have h1 : (N : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hn'
          have h2 : C0 / δ < (n : ℝ) + 1 := by linarith
          have h3 := (div_lt_iff₀ hδ).mp h2
          dsimp [ε, C0]
          rw [inv_mul_lt_iff₀ (by positivity)]
          linarith
        exact hlim.mul_const _)
  have hae_unique : ∀ᵐ w ∂stdGauss d, ∀ a ∈ S, a ≠ Y w → inner ℝ w a < inner ℝ w (Y w) := by
    let T : Set (EuclideanSpace ℝ (Fin d)) :=
      ⋃ (a ∈ S) (b ∈ S) (_ : a ≠ b), {w | inner ℝ w (a - b) = 0}
    have hT0 : stdGauss d T = 0 := by
      refine measure_biUnion_null_iff S.countable_toSet |>.mpr fun a _ => ?_
      refine measure_biUnion_null_iff S.countable_toSet |>.mpr fun b _ => ?_
      refine measure_iUnion_null fun hab => ?_
      exact stdGauss_hyperplane_zero (sub_ne_zero.mpr hab)
    have hae : ∀ᵐ w ∂stdGauss d, w ∉ T := by
      rw [ae_iff]; simpa using hT0
    filter_upwards [hae] with w hw a ha hne
    have hle : inner ℝ w a ≤ inner ℝ w (Y w) := by
      rw [inner_finsetArgmax_eq_suppFunc S hS w, suppFunc_finset_eq S hS w]
      exact Finset.le_sup' (fun x => inner ℝ w x) ha
    refine lt_of_le_of_ne hle fun heq => hw ?_
    refine Set.mem_biUnion ha (Set.mem_biUnion (finsetArgmax_mem S hS w) ?_)
    refine Set.mem_iUnion.mpr ⟨hne, ?_⟩
    simp only [Set.mem_ofPred_eq, inner_sub_right]
    dsimp [Y] at heq; linarith
  have hgn_tend_ae : ∀ᵐ w ∂stdGauss d, Tendsto (fun n => inner ℝ (gn n w) u) atTop (nhds (inner ℝ (Y w) u)) := by
    filter_upwards [hae_unique] with w huniq
    let S' := S.erase (Y w)
    have hgap : ∃ δ : ℝ, 0 < δ ∧ ∀ x : EuclideanSpace ℝ (Fin d), ‖x - w‖ < δ → h x = inner ℝ x (Y w) := by
      by_cases hS' : S'.Nonempty
      · let γ := S'.inf' hS' (fun a => inner ℝ w (Y w) - inner ℝ w a)
        have hγ_pos : 0 < γ := by
          rw [Finset.lt_inf'_iff]
          intro a ha
          have ⟨hne, haS⟩ := Finset.mem_erase.mp ha
          linarith [huniq a haS hne]
        refine ⟨γ / (2 * R + 1), by positivity, fun x hx => ?_⟩
        dsimp [h]
        rw [suppFunc_finset_eq S hS x]
        refine le_antisymm ?_ (Finset.le_sup' (fun a => inner ℝ x a) (finsetArgmax_mem S hS w))
        rw [Finset.sup'_le_iff]
        intro a ha
        by_cases haY : a = Y w
        · rw [haY]
        · have haS' : a ∈ S' := Finset.mem_erase.mpr ⟨haY, ha⟩
          have hγa : γ ≤ inner ℝ w (Y w) - inner ℝ w a :=
            Finset.inf'_le (fun a => inner ℝ w (Y w) - inner ℝ w a) haS'
          have hdiff : |inner ℝ (x - w) (a - Y w)| ≤ 2 * R * ‖x - w‖ := by
            calc |inner ℝ (x - w) (a - Y w)| ≤ ‖x - w‖ * ‖a - Y w‖ := abs_real_inner_le_norm _ _
              _ ≤ ‖x - w‖ * (‖a‖ + ‖Y w‖) := mul_le_mul_of_nonneg_left (norm_sub_le _ _) (norm_nonneg _)
              _ ≤ ‖x - w‖ * (R + R) := mul_le_mul_of_nonneg_left (add_le_add (hS_bd a ha) (hY_bd w)) (norm_nonneg _)
              _ = 2 * R * ‖x - w‖ := by ring
          have hlt : 2 * R * ‖x - w‖ < γ := by
            have h1 : ‖x - w‖ * (2 * R + 1) < γ := (lt_div_iff₀ (by positivity)).mp hx
            nlinarith [norm_nonneg (x - w)]
          have hexp : inner ℝ x a - inner ℝ x (Y w) =
              (inner ℝ w a - inner ℝ w (Y w)) + inner ℝ (x - w) (a - Y w) := by
            rw [inner_sub_left, inner_sub_right, inner_sub_right]; ring
          linarith [(abs_le.mp hdiff).2]
      · refine ⟨1, zero_lt_one, fun x _ => ?_⟩
        dsimp [h]; rw [suppFunc_finset_eq S hS x]
        refine le_antisymm ?_ (Finset.le_sup' (fun a => inner ℝ x a) (finsetArgmax_mem S hS w))
        rw [Finset.sup'_le_iff]
        intro a ha
        by_cases haY : a = Y w
        · rw [haY]
        · exact absurd ⟨a, Finset.mem_erase.mpr ⟨haY, ha⟩⟩ hS'
    obtain ⟨δ, hδ_pos, hloc⟩ := hgap
    have hdiff_eq : ∀ n : ℕ,
        inner ℝ (gn n w) u - inner ℝ (Y w) u =
          ∫ z, ((h (w + ε n • z) - inner ℝ (w + ε n • z) (Y w)) / ε n) * inner ℝ z u ∂stdGauss d := by
      intro n
      have hε_pos : 0 < ε n := by dsimp [ε]; positivity
      have hlin_int : ∫ z, inner ℝ (w + ε n • z) (Y w) * inner ℝ z u ∂stdGauss d =
          ε n * inner ℝ (Y w) u := by
        have hexp : (fun z : EuclideanSpace ℝ (Fin d) => inner ℝ (w + ε n • z) (Y w) * inner ℝ z u) =
            fun z => inner ℝ w (Y w) * inner ℝ z u + ε n * (inner ℝ (Y w) z * inner ℝ u z) := by
          funext z
          rw [inner_add_left, inner_smul_left, RCLike.conj_to_real, real_inner_comm z (Y w),
            real_inner_comm z u]
          ring
        rw [hexp, integral_add]
        · rw [integral_const_mul, integral_const_mul]
          have h1 : ∫ z, inner ℝ z u ∂stdGauss d = 0 := by
            have hrew : (fun z : EuclideanSpace ℝ (Fin d) => inner ℝ z u) = fun z => inner ℝ u z :=
              funext fun z => real_inner_comm u z
            rw [hrew, stdGauss_integral_inner u]
          have h2 : ∫ z, inner ℝ (Y w) z * inner ℝ u z ∂stdGauss d = inner ℝ (Y w) u :=
            stdGauss_integral_inner_mul (Y w) u
          rw [h1, mul_zero, zero_add, h2]
        · exact (stdGauss_integrable_inner_aux u).congr (Filter.Eventually.of_forall fun z => real_inner_comm z u) |>.const_mul _
        · exact (stdGauss_integrable_inner_mul_aux (Y w) u).const_mul _
      have hgn_in : inner ℝ (gn n w) u =
          (ε n)⁻¹ * ∫ z, h (w + ε n • z) * inner ℝ z u ∂stdGauss d := by
        dsimp [gn]
        rw [inner_smul_left, RCLike.conj_to_real]
        congr 1
        rw [real_inner_comm u (∫ z, h (w + ε n • z) • z ∂stdGauss d)]
        change innerSL ℝ u (∫ z, h (w + ε n • z) • z ∂stdGauss d) = _
        rw [← (innerSL ℝ u).integral_comp_comm]
        · refine integral_congr_ae (Filter.Eventually.of_forall fun z => ?_)
          simp only [innerSL_apply_apply, inner_smul_right, real_inner_comm u z]
        · have h1 := integrable_hasPolyGrowth_smul_id (hscaled_poly n) ((ε n)⁻¹ • w)
          refine h1.congr (Filter.Eventually.of_forall fun z => ?_)
          dsimp only
          rw [smul_add, smul_smul, mul_inv_cancel₀ hε_pos.ne', one_smul]
      rw [hgn_in]
      have hint_a : Integrable (fun z => h (w + ε n • z) * inner ℝ z u) (stdGauss d) := by
        have h1 := integrable_hasPolyGrowth_smul_id (hscaled_poly n) ((ε n)⁻¹ • w)
        have h2 := (innerSL ℝ u).integrable_comp h1
        refine h2.congr (Filter.Eventually.of_forall fun z => ?_)
        dsimp only
        simp only [innerSL_apply_apply, inner_smul_right, smul_add, smul_smul,
          mul_inv_cancel₀ hε_pos.ne', one_smul, real_inner_comm u z]
      have hint_b : Integrable (fun z => inner ℝ (w + ε n • z) (Y w) * inner ℝ z u) (stdGauss d) := by
        have hexp : (fun z : EuclideanSpace ℝ (Fin d) => inner ℝ (w + ε n • z) (Y w) * inner ℝ z u) =
            fun z => inner ℝ w (Y w) * inner ℝ z u + ε n * (inner ℝ (Y w) z * inner ℝ u z) := by
          funext z
          rw [inner_add_left, inner_smul_left, RCLike.conj_to_real, real_inner_comm z (Y w),
            real_inner_comm z u]; ring
        rw [hexp]
        exact ((stdGauss_integrable_inner_aux u).congr (Filter.Eventually.of_forall fun z => real_inner_comm z u) |>.const_mul _).add
          ((stdGauss_integrable_inner_mul_aux (Y w) u).const_mul _)
      have hsub : (ε n)⁻¹ * ∫ z, h (w + ε n • z) * inner ℝ z u ∂stdGauss d - inner ℝ (Y w) u =
          (ε n)⁻¹ * ∫ z, (h (w + ε n • z) - inner ℝ (w + ε n • z) (Y w)) * inner ℝ z u ∂stdGauss d := by
        have h1 : (fun z : EuclideanSpace ℝ (Fin d) => (h (w + ε n • z) - inner ℝ (w + ε n • z) (Y w)) * inner ℝ z u) =
            fun z => h (w + ε n • z) * inner ℝ z u - inner ℝ (w + ε n • z) (Y w) * inner ℝ z u :=
          funext fun _ => by ring
        rw [h1, integral_sub hint_a hint_b, hlin_int]
        field_simp [hε_pos.ne']
      rw [hsub, ← integral_const_mul]
      refine integral_congr_ae (Filter.Eventually.of_forall fun z => ?_)
      field_simp [hε_pos.ne']
    have hdiff_tend : Tendsto (fun n => inner ℝ (gn n w) u - inner ℝ (Y w) u) atTop (nhds 0) := by
      simp_rw [hdiff_eq]
      have hdom_z : Integrable (fun z : EuclideanSpace ℝ (Fin d) => (2 * R * ‖u‖) * (1 + ‖z‖) ^ 2) (stdGauss d) :=
        (integrable_pow_one_add_norm d 2).const_mul _
      have hlim := MeasureTheory.tendsto_integral_of_dominated_convergence (μ := stdGauss d)
        (F := fun n z => ((h (w + ε n • z) - inner ℝ (w + ε n • z) (Y w)) / ε n) * inner ℝ z u)
        (f := fun _ => (0 : ℝ))
        (fun z => (2 * R * ‖u‖) * (1 + ‖z‖) ^ 2)
        (fun n => ((((hh_poly.1.comp (by fun_prop)).sub
          (((by fun_prop : Continuous fun z : EuclideanSpace ℝ (Fin d) => w + ε n • z).inner continuous_const).measurable)).div_const _).mul
          (continuous_id.inner continuous_const).measurable).aestronglyMeasurable)
        hdom_z
        (fun n => Filter.Eventually.of_forall fun z => by
          have hε_pos : 0 < ε n := by dsimp [ε]; positivity
          rw [Real.norm_eq_abs, abs_mul, abs_div, abs_of_pos hε_pos]
          have h1 : |h (w + ε n • z) - inner ℝ (w + ε n • z) (Y w)| ≤ 2 * R * (ε n * ‖z‖) := by
            have ha := hh_lip (w + ε n • z) w
            rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos hε_pos] at ha
            have hb : |inner ℝ (w + ε n • z) (Y w) - h w| ≤ R * (ε n * ‖z‖) := by
              rw [show h w = inner ℝ w (Y w) from (inner_finsetArgmax_eq_suppFunc S hS w).symm,
                inner_add_left, add_sub_cancel_left, inner_smul_left, RCLike.conj_to_real,
                abs_mul, abs_of_pos hε_pos]
              calc ε n * |inner ℝ z (Y w)| ≤ ε n * (‖z‖ * ‖Y w‖) :=
                    mul_le_mul_of_nonneg_left (abs_real_inner_le_norm z (Y w)) hε_pos.le
                _ ≤ ε n * (‖z‖ * R) :=
                    mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (hY_bd w) (norm_nonneg z)) hε_pos.le
                _ = R * (ε n * ‖z‖) := by ring
            calc |h (w + ε n • z) - inner ℝ (w + ε n • z) (Y w)|
                = |(h (w + ε n • z) - h w) - (inner ℝ (w + ε n • z) (Y w) - h w)| := by congr 1; ring
              _ ≤ |h (w + ε n • z) - h w| + |inner ℝ (w + ε n • z) (Y w) - h w| := abs_sub _ _
              _ ≤ R * (ε n * ‖z‖) + R * (ε n * ‖z‖) := add_le_add ha hb
              _ = 2 * R * (ε n * ‖z‖) := by ring
          have h2 : |h (w + ε n • z) - inner ℝ (w + ε n • z) (Y w)| / ε n ≤ 2 * R * ‖z‖ := by
            rw [div_le_iff₀ hε_pos]; linarith
          have h3 : |inner ℝ z u| ≤ ‖z‖ * ‖u‖ := abs_real_inner_le_norm z u
          calc |h (w + ε n • z) - inner ℝ (w + ε n • z) (Y w)| / ε n * |inner ℝ z u|
              ≤ (2 * R * ‖z‖) * (‖z‖ * ‖u‖) :=
                mul_le_mul h2 h3 (abs_nonneg _) (by positivity)
            _ ≤ (2 * R * ‖u‖) * (1 + ‖z‖) ^ 2 := by
                have : 0 ≤ 2 * R * ‖u‖ := by positivity
                nlinarith [norm_nonneg z])
        (Filter.Eventually.of_forall fun z => by
          refine tendsto_const_nhds.congr' ?_
          obtain ⟨N, hN⟩ := exists_nat_gt (‖z‖ / δ)
          filter_upwards [eventually_ge_atTop N] with n hn
          have hε_pos : 0 < ε n := by dsimp [ε]; positivity
          have hnorm_lt : ‖(w + ε n • z) - w‖ < δ := by
            rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos hε_pos]
            have h1 : (N : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hn
            have h2 : ‖z‖ / δ < (n : ℝ) + 1 := by linarith
            have h3 := (div_lt_iff₀ hδ_pos).mp h2
            dsimp [ε]
            rw [inv_mul_lt_iff₀ (by positivity)]
            linarith
          rw [hloc (w + ε n • z) hnorm_lt, sub_self, zero_div, zero_mul])
      simpa using hlim
    simpa using hdiff_tend.add_const (inner ℝ (Y w) u)
  have hRHS_lim : Tendsto (fun n => ∫ w, inner ℝ (gn n w) u * inner ℝ w v ∂stdGauss d) atTop
      (nhds (∫ w, inner ℝ (Y w) u * inner ℝ w v ∂stdGauss d)) := by
    have hdom : Integrable (fun w : EuclideanSpace ℝ (Fin d) => (R * ‖u‖ * ‖v‖) * (1 + ‖w‖) ^ 1) (stdGauss d) :=
      (integrable_pow_one_add_norm d 1).const_mul _
    refine MeasureTheory.tendsto_integral_of_dominated_convergence (μ := stdGauss d)
      (fun w => (R * ‖u‖ * ‖v‖) * (1 + ‖w‖) ^ 1)
      (fun n => (((hgn_cont n).inner continuous_const).mul (continuous_id.inner continuous_const)).measurable.aestronglyMeasurable)
      hdom
      (fun n => Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_mul, pow_one]
        have h1 : |inner ℝ (gn n w) u| ≤ R * ‖u‖ :=
          le_trans (abs_real_inner_le_norm _ _) (mul_le_mul_of_nonneg_right (hgn_bd n w) (norm_nonneg u))
        have h2 : |inner ℝ w v| ≤ ‖w‖ * ‖v‖ := abs_real_inner_le_norm w v
        have h3 := mul_le_mul h1 h2 (abs_nonneg _) (by positivity)
        have hnn : 0 ≤ R * ‖u‖ * ‖v‖ := by positivity
        nlinarith [norm_nonneg w])
      (hgn_tend_ae.mono fun w hw => hw.mul_const _)
  simp_rw [hstep_n] at hLHS_lim
  exact (tendsto_nhds_unique hLHS_lim hRHS_lim).symm

/-- Key structural theorem for Section 6.3 (`supportCovMat`):
for any nonempty finite set `S`, `U = E[Y(W) Wᵀ]` equals the Gaussian Hessian of `suppFunc S`
at `0`, so `U` is symmetric, positive semidefinite, and has `U.trace = gaussWidth S`. -/
theorem supportCovMat_properties {d : ℕ} (S : Finset (EuclideanSpace ℝ (Fin d)))
    (hS : S.Nonempty) :
    (supportCovMat S hS).IsHermitian ∧
    (supportCovMat S hS).PosSemidef ∧
    (supportCovMat S hS).trace = gaussWidth (S : Set (EuclideanSpace ℝ (Fin d))) ∧
    ∀ u v : EuclideanSpace ℝ (Fin d),
      inner ℝ u (matApply (supportCovMat S hS) v) =
        gaussHessBilin (suppFunc (S : Set (EuclideanSpace ℝ (Fin d)))) 0 u v := by
  let h : EuclideanSpace ℝ (Fin d) → ℝ := suppFunc (S : Set (EuclideanSpace ℝ (Fin d)))
  let Y : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) := finsetArgmax S hS
  let R : ℝ := S.sup' hS (fun v => ‖v‖)
  have hR : 0 ≤ R := le_trans (norm_nonneg _) (Finset.le_sup' (fun v => ‖v‖) hS.choose_spec)
  have hS_bd : ∀ v ∈ S, ‖v‖ ≤ R := fun v hv => Finset.le_sup' (fun v => ‖v‖) hv
  have hY_bd : ∀ w, ‖Y w‖ ≤ R := fun w => hS_bd (Y w) (finsetArgmax_mem S hS w)
  have hY_meas : Measurable Y := measurable_finsetArgmax S hS
  have hh_lip : ∀ x y, |h x - h y| ≤ R * ‖x - y‖ :=
    fun x y => suppFunc_lipschitz (Finset.coe_nonempty.mpr hS) hS_bd x y
  have hh_conv : ConvexOn ℝ Set.univ h := suppFunc_convexOn (Finset.coe_nonempty.mpr hS) hS_bd
  have hh_poly : HasPolyGrowth h := by
    refine ⟨?_, R + |h 0|, 1, by positivity, fun x => ?_⟩
    · have hcont : Continuous h := by
        refine Metric.continuous_iff.mpr fun x ε hε => ⟨ε / (R + 1), by positivity, fun y hy => ?_⟩
        rw [Real.dist_eq]
        have h1 : ‖y - x‖ < ε / (R + 1) := by simpa [dist_eq_norm] using hy
        calc |h y - h x| ≤ R * ‖y - x‖ := hh_lip y x
          _ < (R + 1) * (ε / (R + 1)) := by nlinarith [norm_nonneg (y - x)]
          _ = ε := mul_div_cancel₀ ε (by positivity)
      exact hcont.measurable
    · have h1 := hh_lip x 0
      rw [sub_zero] at h1
      have h2 : |h x| ≤ |h 0| + R * ‖x‖ := by linarith [abs_sub_abs_le_abs_sub (h x) (h 0)]
      rw [pow_one]
      nlinarith [norm_nonneg x, abs_nonneg (h 0)]
  have hquad_eq : ∀ u v : EuclideanSpace ℝ (Fin d),
      inner ℝ u (matApply (supportCovMat S hS) v) = gaussHessBilin h 0 u v :=
    fun u v => supportCovMat_quad_eq S hS u v
  -- Step 2: Read off symmetry, PSD, and trace directly from `hquad_eq`!
  have hsymm : (supportCovMat S hS).IsHermitian := by
    ext i j
    simp only [Matrix.conjTranspose_apply, star_trivial]
    have hij := hquad_eq (EuclideanSpace.single i 1) (EuclideanSpace.single j 1)
    have hji := hquad_eq (EuclideanSpace.single j 1) (EuclideanSpace.single i 1)
    have hcomm : gaussHessBilin h 0 (EuclideanSpace.single i 1) (EuclideanSpace.single j 1) =
        gaussHessBilin h 0 (EuclideanSpace.single j 1) (EuclideanSpace.single i 1) := by
      unfold gaussHessBilin
      refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      rw [real_inner_comm (EuclideanSpace.single i 1) (EuclideanSpace.single j 1)]; ring
    have heval : ∀ a b : Fin d,
        inner ℝ (EuclideanSpace.single a (1 : ℝ)) (matApply (supportCovMat S hS) (EuclideanSpace.single b 1)) =
          supportCovMat S hS a b := fun a b => by
      rw [EuclideanSpace.inner_single_left, starRingEnd_apply, star_trivial, one_mul, matApply_apply]
      rw [Finset.sum_eq_single b]
      · simp
      · intro k _ hkb; simp [hkb]
      · intro h; exact absurd (Finset.mem_univ b) h
    rw [heval i j] at hij
    rw [heval j i] at hji
    linarith
  have hpsd : (supportCovMat S hS).PosSemidef := by
    rw [posSemidef_iff_isHermitian_and_quad]
    refine ⟨hsymm, fun u => ?_⟩
    rw [hquad_eq u u]
    exact gaussHessBilin_nonneg_of_convex hh_poly hh_conv 0 u
  have htr : (supportCovMat S hS).trace = gaussWidth (S : Set (EuclideanSpace ℝ (Fin d))) := by
    rw [Matrix.trace]
    simp only [Matrix.diag_apply, supportCovMat, Matrix.of_apply]
    have hY_int : ∀ i : Fin d, Integrable (fun w : EuclideanSpace ℝ (Fin d) => Y w i * w i) (stdGauss d) := fun i =>
      Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul R)
        (((EuclideanSpace.proj i).continuous.measurable.comp hY_meas).mul
          (EuclideanSpace.proj i).continuous.measurable).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, abs_mul, pow_one]
          have h1 : |Y w i| ≤ R := le_trans (PiLp.norm_apply_le (Y w) i) (hY_bd w)
          have h2 : |w i| ≤ ‖w‖ := PiLp.norm_apply_le w i
          nlinarith [mul_le_mul h1 h2 (abs_nonneg _) hR])
    rw [← integral_finsetSum Finset.univ fun i _ => hY_int i]
    unfold gaussWidth
    refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    rw [← inner_finsetArgmax_eq_suppFunc S hS w, EuclideanSpace.inner_eq_star_dotProduct]
    simp only [dotProduct, star_trivial, Y]
  exact ⟨hsymm, hpsd, htr, hquad_eq⟩

/-- Approximating the Gaussian width of any nonempty bounded set `H ⊆ ℝ^d` by finite subsets:
if `gaussWidth (S : Set _) ≤ B` for every nonempty finite `S ⊆ H`, then `gaussWidth H ≤ B`. -/
theorem gaussWidth_le_of_finset_le {d : ℕ} {H : Set (EuclideanSpace ℝ (Fin d))} {R B : ℝ}
    (hH_ne : H.Nonempty) (hR : 0 ≤ R) (hH_bd : ∀ v ∈ H, ‖v‖ ≤ R)
    (hfin : ∀ (S : Finset (EuclideanSpace ℝ (Fin d))), S.Nonempty → (S : Set (EuclideanSpace ℝ (Fin d))) ⊆ H →
      gaussWidth (S : Set (EuclideanSpace ℝ (Fin d))) ≤ B) :
    gaussWidth H ≤ B := by
  -- Extract a countable dense subset `seq : ℕ → H` using separability of `Subtype H`!
  have : Nonempty H := hH_ne.to_subtype
  obtain ⟨seq, hseq_dense⟩ := TopologicalSpace.exists_dense_seq H
  let Sn : ℕ → Finset (EuclideanSpace ℝ (Fin d)) := fun n =>
    (Finset.range (n + 1)).image fun k => (seq k).1
  have hSn_ne : ∀ n, (Sn n).Nonempty := fun n =>
    ⟨(seq 0).1, Finset.mem_image.mpr ⟨0, Finset.mem_range.mpr (Nat.succ_pos n), rfl⟩⟩
  have hSn_sub : ∀ n, (Sn n : Set (EuclideanSpace ℝ (Fin d))) ⊆ H := by
    intro n x hx
    rcases Finset.mem_image.mp hx with ⟨k, _, rfl⟩
    exact (seq k).2
  have hlim_pt : ∀ w : EuclideanSpace ℝ (Fin d),
      Tendsto (fun n => suppFunc (Sn n : Set (EuclideanSpace ℝ (Fin d))) w) atTop (nhds (suppFunc H w)) := by
    intro w
    have hmono : Monotone (fun n => suppFunc (Sn n : Set (EuclideanSpace ℝ (Fin d))) w) := by
      intro m n hmn
      dsimp only
      rw [suppFunc_finset_eq _ (hSn_ne m), suppFunc_finset_eq _ (hSn_ne n), Finset.sup'_le_iff]
      intro v hv
      refine Finset.le_sup' (fun v => inner ℝ w v) ?_
      rcases Finset.mem_image.mp hv with ⟨k, hk, rfl⟩
      exact Finset.mem_image.mpr ⟨k, Finset.mem_range.mpr (by have := Finset.mem_range.mp hk; omega), rfl⟩
    have hbd_H : BddAbove ((fun v => inner ℝ w v) '' H) :=
      ⟨‖w‖ * R, by rintro _ ⟨v, hv, rfl⟩; exact le_trans (real_inner_le_norm w v) (mul_le_mul_of_nonneg_left (hH_bd v hv) (norm_nonneg w))⟩
    have hle_H : ∀ n, suppFunc (Sn n : Set (EuclideanSpace ℝ (Fin d))) w ≤ suppFunc H w := fun n => by
      rw [suppFunc_finset_eq _ (hSn_ne n), Finset.sup'_le_iff]
      intro v hv
      exact le_csSup hbd_H ⟨v, hSn_sub n hv, rfl⟩
    refine tendsto_order.mpr ⟨fun a ha => ?_, fun b hb => ?_⟩
    · obtain ⟨_, ⟨v, hv, rfl⟩, hav⟩ := exists_lt_of_lt_csSup (hH_ne.image _) ha
      -- Approximate `v ∈ H` by `seq k` using density of `seq`!
      have hopen : IsOpen {y : H | a < inner ℝ w y.1} :=
        isOpen_lt continuous_const ((continuous_const.inner continuous_id).comp continuous_subtype_val)
      have hne_open : ({y : H | a < inner ℝ w y.1} : Set H).Nonempty := ⟨⟨v, hv⟩, hav⟩
      obtain ⟨k, hk⟩ := hseq_dense.exists_mem_open hopen hne_open
      filter_upwards [eventually_ge_atTop k] with n hn
      calc a < inner ℝ w (seq k).1 := hk
        _ ≤ suppFunc (Sn n : Set (EuclideanSpace ℝ (Fin d))) w := by
            rw [suppFunc_finset_eq _ (hSn_ne n)]
            have hmem : (seq k).1 ∈ Sn n :=
              Finset.mem_image.mpr ⟨k, Finset.mem_range.mpr (Nat.lt_succ_of_le hn), rfl⟩
            exact Finset.le_sup' (fun v => inner ℝ w v) hmem
    · filter_upwards with n
      exact lt_of_le_of_lt (hle_H n) hb
  have hdom : Integrable (fun w : EuclideanSpace ℝ (Fin d) => R * (1 + ‖w‖) ^ 1) (stdGauss d) :=
    (integrable_pow_one_add_norm d 1).const_mul R
  have hmeas_Sn : ∀ n, AEStronglyMeasurable (suppFunc (Sn n : Set (EuclideanSpace ℝ (Fin d)))) (stdGauss d) := fun n => by
    have hcont : Continuous (suppFunc (Sn n : Set (EuclideanSpace ℝ (Fin d)))) := by
      refine Metric.continuous_iff.mpr fun w ε hε => ⟨ε / (R + 1), by positivity, fun x hx => ?_⟩
      rw [Real.dist_eq]
      have h1 : ‖x - w‖ < ε / (R + 1) := by simpa [dist_eq_norm] using hx
      calc |suppFunc (Sn n : Set (EuclideanSpace ℝ (Fin d))) x - suppFunc (Sn n : Set (EuclideanSpace ℝ (Fin d))) w|
          ≤ R * ‖x - w‖ := suppFunc_lipschitz (Finset.coe_nonempty.mpr (hSn_ne n))
              (fun v hv => hH_bd v (hSn_sub n hv)) x w
        _ < (R + 1) * (ε / (R + 1)) := by nlinarith [norm_nonneg (x - w)]
        _ = ε := mul_div_cancel₀ ε (by positivity)
    exact hcont.measurable.aestronglyMeasurable
  have hbd_Sn : ∀ n, ∀ᵐ w ∂stdGauss d, ‖suppFunc (Sn n : Set (EuclideanSpace ℝ (Fin d))) w‖ ≤ R * (1 + ‖w‖) ^ 1 := fun n =>
    Filter.Eventually.of_forall fun w => by
      rw [Real.norm_eq_abs, pow_one, suppFunc_finset_eq _ (hSn_ne n)]
      have hle : |((Sn n).sup' (hSn_ne n) fun v => inner ℝ w v)| ≤ R * ‖w‖ := by
        rw [abs_le]
        constructor
        · obtain ⟨v0, hv0⟩ := hSn_ne n
          have h1 : inner ℝ w v0 ≤ (Sn n).sup' (hSn_ne n) fun v => inner ℝ w v :=
            Finset.le_sup' (fun v => inner ℝ w v) hv0
          have h2 : |inner ℝ w v0| ≤ R * ‖w‖ := by
            calc |inner ℝ w v0| ≤ ‖w‖ * ‖v0‖ := abs_real_inner_le_norm w v0
              _ ≤ ‖w‖ * R := mul_le_mul_of_nonneg_left (hH_bd v0 (hSn_sub n hv0)) (norm_nonneg w)
              _ = R * ‖w‖ := mul_comm _ _
          linarith [(abs_le.mp h2).1]
        · rw [Finset.sup'_le_iff]
          intro v hv
          calc inner ℝ w v ≤ ‖w‖ * ‖v‖ := real_inner_le_norm w v
            _ ≤ ‖w‖ * R := mul_le_mul_of_nonneg_left (hH_bd v (hSn_sub n hv)) (norm_nonneg w)
            _ = R * ‖w‖ := mul_comm _ _
      nlinarith
  have htend := MeasureTheory.tendsto_integral_of_dominated_convergence (μ := stdGauss d)
    (fun w => R * (1 + ‖w‖) ^ 1) hmeas_Sn hdom hbd_Sn (Filter.Eventually.of_forall hlim_pt)
  exact le_of_tendsto htend (Filter.Eventually.of_forall fun n => hfin (Sn n) (hSn_ne n) (hSn_sub n))

end GaussWidth

end ML2BCO
