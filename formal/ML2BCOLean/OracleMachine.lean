module

public import ML2BCOLean.Spec
public import ML2BCOLean.ConvexBall
public import ML2BCOLean.Channel
public import ML2BCOLean.ShortHorizon
public import ML2BCOLean.GaussianTools
public import ML2BCOLean.Concentration
public import Mathlib.Probability.ProductMeasure

@[expose] public section

open scoped BigOperators ENNReal NNReal ProbabilityTheory
open MeasureTheory ProbabilityTheory Set Filter

namespace ML2BCO

section StepCoinAndTranscript

/-- Uniform per-step randomness coin: countable i.i.d. standard Gaussians `N(0, I_d)`,
countable i.i.d. `Uniform[0, 1]` scalars, and one `ballKernelMeasure d` vector. -/
abbrev StepCoin (d : ℕ) :=
  (ℕ → EuclideanSpace ℝ (Fin d)) × (ℕ → ℝ) × EuclideanSpace ℝ (Fin d)

/-- Auxiliary ball-kernel law (defined for all `d : ℕ`, falling back to `dirac 0` when `d = 0`). -/
noncomputable def ballCoinLaw (d : ℕ) : Measure (EuclideanSpace ℝ (Fin d)) :=
  if 1 ≤ d then ballKernelMeasure d else Measure.dirac 0

instance isProbabilityMeasure_ballCoinLaw (d : ℕ) : IsProbabilityMeasure (ballCoinLaw d) := by
  unfold ballCoinLaw
  split_ifs with hd
  · exact isProbabilityMeasure_ballKernelMeasure hd
  · infer_instance

lemma ballCoinLaw_eq {d : ℕ} (hd : 1 ≤ d) : ballCoinLaw d = ballKernelMeasure d := by
  simp [ballCoinLaw, hd]

/-- Canonical per-step coin distribution `stepCoinLaw d`. -/
noncomputable def stepCoinLaw (d : ℕ) : Measure (StepCoin d) :=
  (Measure.infinitePi fun _ : ℕ => stdGauss d).prod
    ((Measure.infinitePi fun _ : ℕ => unif01).prod (ballCoinLaw d))

instance isProbabilityMeasure_stepCoinLaw (d : ℕ) : IsProbabilityMeasure (stepCoinLaw d) := by
  unfold stepCoinLaw
  infer_instance

/-- Binarized transcript of length `N`: per-step `(preCoin, bit)`. -/
abbrev Transcript (d N : ℕ) := Fin N → StepCoin d × Bool

/-- Product base measure on `Transcript d N` using `stepCoinLaw d` and counting measure on `Bool`. -/
noncomputable def baseMeasure (d N : ℕ) : Measure (Transcript d N) :=
  Measure.pi fun _ : Fin N => (stepCoinLaw d).prod (Measure.count : Measure Bool)

instance isFiniteMeasure_baseMeasure (d N : ℕ) : IsFiniteMeasure (baseMeasure d N) := by
  unfold baseMeasure
  infer_instance

/-- Prefix of a transcript of length `N₁ + N₂`. -/
def prefixTranscript {d : ℕ} (N₁ N₂ : ℕ) (τ : Transcript d (N₁ + N₂)) : Transcript d N₁ :=
  fun i => τ ⟨i.1, Nat.lt_of_lt_of_le i.2 (Nat.le_add_right N₁ N₂)⟩

/-- Suffix of a transcript of length `N₁ + N₂`. -/
def suffixTranscript {d : ℕ} (N₁ N₂ : ℕ) (τ : Transcript d (N₁ + N₂)) : Transcript d N₂ :=
  fun j => τ ⟨N₁ + j.1, Nat.add_lt_add_left j.2 N₁⟩

/-- Direct concatenation of two transcripts of lengths `N₁` and `N₂` (cast-free). -/
def appendTranscript {d : ℕ} {N₁ N₂ : ℕ} (τ₁ : Transcript d N₁) (τ₂ : Transcript d N₂) :
    Transcript d (N₁ + N₂) :=
  fun t => if h : t.1 < N₁ then τ₁ ⟨t.1, h⟩ else τ₂ ⟨t.1 - N₁, by omega⟩

/-- Prefix restriction of a transcript of length `N` to `k ≤ N`. -/
def takeTranscript {d N : ℕ} (k : ℕ) (hk : k ≤ N) (τ : Transcript d N) : Transcript d k :=
  fun i => τ ⟨i.1, Nat.lt_of_lt_of_le i.2 hk⟩

/-- Slice `[k, k + B)` of a transcript `τ : Transcript d N` (when `k + B ≤ N`). -/
def sliceTranscript {d N : ℕ} (k B : ℕ) (h : k + B ≤ N) (τ : Transcript d N) : Transcript d B :=
  fun j => τ ⟨k + j.1, by omega⟩

lemma measurable_prefixTranscript {d : ℕ} (N₁ N₂ : ℕ) :
    Measurable (prefixTranscript (d := d) N₁ N₂) :=
  measurable_pi_iff.mpr fun i =>
    measurable_pi_apply (⟨i.1, Nat.lt_of_lt_of_le i.2 (Nat.le_add_right N₁ N₂)⟩ : Fin (N₁ + N₂))

lemma measurable_suffixTranscript {d : ℕ} (N₁ N₂ : ℕ) :
    Measurable (suffixTranscript (d := d) N₁ N₂) :=
  measurable_pi_iff.mpr fun j =>
    measurable_pi_apply (⟨N₁ + j.1, Nat.add_lt_add_left j.2 N₁⟩ : Fin (N₁ + N₂))

lemma measurable_takeTranscript {d N : ℕ} (k : ℕ) (hk : k ≤ N) :
    Measurable (takeTranscript (d := d) (N := N) k hk) :=
  measurable_pi_iff.mpr fun i =>
    measurable_pi_apply (⟨i.1, Nat.lt_of_lt_of_le i.2 hk⟩ : Fin N)

lemma measurable_sliceTranscript {d N : ℕ} (k B : ℕ) (h : k + B ≤ N) :
    Measurable (sliceTranscript (d := d) (N := N) k B h) :=
  measurable_pi_iff.mpr fun j =>
    measurable_pi_apply (⟨k + j.1, by omega⟩ : Fin N)

lemma measurable_appendTranscript {d : ℕ} (N₁ N₂ : ℕ) :
    Measurable (fun p : Transcript d N₁ × Transcript d N₂ => appendTranscript p.1 p.2) := by
  refine measurable_pi_iff.mpr fun t => ?_
  by_cases ht : t.1 < N₁
  · have heq : (fun p : Transcript d N₁ × Transcript d N₂ => appendTranscript p.1 p.2 t) =
        fun p => p.1 ⟨t.1, ht⟩ := by
      funext p; dsimp [appendTranscript]; simp [ht]
    rw [heq]
    exact (measurable_pi_apply (⟨t.1, ht⟩ : Fin N₁)).comp measurable_fst
  · have ht2 : t.1 - N₁ < N₂ := by omega
    have heq : (fun p : Transcript d N₁ × Transcript d N₂ => appendTranscript p.1 p.2 t) =
        fun p => p.2 ⟨t.1 - N₁, ht2⟩ := by
      funext p; dsimp [appendTranscript]; simp [ht]
    rw [heq]
    exact (measurable_pi_apply (⟨t.1 - N₁, ht2⟩ : Fin N₂)).comp measurable_snd

/-- Measurable equivalence splitting `Transcript d (N₁ + N₂)` into prefix and suffix. -/
def splitTranscript {d : ℕ} (N₁ N₂ : ℕ) :
    Transcript d (N₁ + N₂) ≃ᵐ Transcript d N₁ × Transcript d N₂ where
  toFun τ := (prefixTranscript N₁ N₂ τ, suffixTranscript N₁ N₂ τ)
  invFun p := appendTranscript p.1 p.2
  left_inv τ := by
    funext t
    dsimp [appendTranscript, prefixTranscript, suffixTranscript]
    split_ifs with h
    · rfl
    · congr 1; ext; dsimp only; omega
  right_inv p := by
    rcases p with ⟨τ₁, τ₂⟩
    refine Prod.ext (funext fun i => ?_) (funext fun j => ?_)
    · dsimp [prefixTranscript, appendTranscript]
      simp [i.2]
    · dsimp [suffixTranscript, appendTranscript]
      have hge : ¬(N₁ + j.1 < N₁) := by omega
      simp only [hge, ↓reduceDIte]
      congr 1; ext; dsimp only; omega
  measurable_toFun := (measurable_prefixTranscript N₁ N₂).prodMk (measurable_suffixTranscript N₁ N₂)
  measurable_invFun := measurable_appendTranscript N₁ N₂

lemma measurePreserving_splitTranscript {d : ℕ} (N₁ N₂ : ℕ) :
    MeasurePreserving (splitTranscript (d := d) N₁ N₂)
      (baseMeasure d (N₁ + N₂)) ((baseMeasure d N₁).prod (baseMeasure d N₂)) := by
  let μ₀ : Measure (StepCoin d × Bool) := (stepCoinLaw d).prod (Measure.count : Measure Bool)
  have h1 := MeasureTheory.measurePreserving_piEquivPiSubtypeProd
    (fun _ : Fin (N₁ + N₂) => μ₀) (fun t : Fin (N₁ + N₂) => t.1 < N₁)
  let eL : {t : Fin (N₁ + N₂) // t.1 < N₁} ≃ Fin N₁ :=
    { toFun := fun t => ⟨t.1.1, t.2⟩
      invFun := fun i => ⟨⟨i.1, Nat.lt_of_lt_of_le i.2 (Nat.le_add_right N₁ N₂)⟩, i.2⟩
      left_inv := fun ⟨⟨k, hk⟩, hlt⟩ => rfl
      right_inv := fun ⟨k, hk⟩ => rfl }
  let eR : {t : Fin (N₁ + N₂) // ¬t.1 < N₁} ≃ Fin N₂ :=
    { toFun := fun t => ⟨t.1.1 - N₁, by omega⟩
      invFun := fun j => ⟨⟨N₁ + j.1, Nat.add_lt_add_left j.2 N₁⟩, by dsimp only; omega⟩
      left_inv := fun ⟨⟨k, hk⟩, hge⟩ => by
        ext; dsimp only at hge ⊢; omega
      right_inv := fun ⟨k, hk⟩ => by
        ext; dsimp only; omega }
  have hL := MeasureTheory.measurePreserving_piCongrLeft (fun _ : Fin N₁ => μ₀) eL
  have hR := MeasureTheory.measurePreserving_piCongrLeft (fun _ : Fin N₂ => μ₀) eR
  have hcomp := (hL.prod hR).comp h1
  have heq : (⇑((MeasurableEquiv.piCongrLeft (fun _ : Fin N₁ => StepCoin d × Bool) eL).prodCongr
      (MeasurableEquiv.piCongrLeft (fun _ : Fin N₂ => StepCoin d × Bool) eR)) ∘
      ⇑(MeasurableEquiv.piEquivPiSubtypeProd (fun _ : Fin (N₁ + N₂) => StepCoin d × Bool)
        (fun t => t.1 < N₁))) = ⇑(splitTranscript (d := d) N₁ N₂) := by
    funext τ
    refine Prod.ext (funext fun i => rfl) (funext fun j => ?_)
    dsimp [splitTranscript, suffixTranscript, eR, MeasurableEquiv.prodCongr,
      MeasurableEquiv.piCongrLeft, MeasurableEquiv.piEquivPiSubtypeProd,
      Equiv.prodCongr, Equiv.piCongrLeft, Equiv.piCongrLeft', Equiv.piEquivPiSubtypeProd]
    simp
    rfl
  change MeasurePreserving (⇑(splitTranscript (d := d) N₁ N₂))
    (Measure.pi fun _ : Fin (N₁ + N₂) => μ₀)
    ((Measure.pi fun _ : Fin N₁ => μ₀).prod (Measure.pi fun _ : Fin N₂ => μ₀))
  rwa [← heq]

end StepCoinAndTranscript

section BinarizedMachineCore

/-- A binarized finite-budget stochastic BCO machine of length `N`.
At step `t : Fin N`, given the past `(c_i, b_i)` for `i < t` and fresh pre-coin `c_t`,
it measurably chooses an action in `UnitBall d`. -/
structure BinarizedMachine (d N : ℕ) where
  choose : (t : Fin N) → Transcript d t.1 → StepCoin d → EuclideanSpace ℝ (Fin d)
  choose_mem : ∀ t h c, choose t h c ∈ UnitBall d
  choose_measurable : ∀ t,
    Measurable (fun p : Transcript d t.1 × StepCoin d => choose t p.1 p.2)

/-- Action chosen at step `t` along a realized transcript `τ : Transcript d N`. -/
def machineAction {d N : ℕ} (M : BinarizedMachine d N) (τ : Transcript d N) (t : Fin N) :
    EuclideanSpace ℝ (Fin d) :=
  M.choose t (takeTranscript t.1 t.2.le τ) (τ t).1

lemma machineAction_mem {d N : ℕ} (M : BinarizedMachine d N) (τ : Transcript d N) (t : Fin N) :
    machineAction M τ t ∈ UnitBall d :=
  M.choose_mem t _ _

lemma machineAction_measurable {d N : ℕ} (M : BinarizedMachine d N) (t : Fin N) :
    Measurable (fun τ : Transcript d N => machineAction M τ t) :=
  (M.choose_measurable t).comp
    ((measurable_takeTranscript t.1 t.2.le).prodMk (measurable_fst.comp (measurable_pi_apply t)))

/-- Truncate a `BinarizedMachine d N` to its first `k ≤ N` steps. -/
def BinarizedMachine.take {d N : ℕ} (M : BinarizedMachine d N) (k : ℕ) (hk : k ≤ N) :
    BinarizedMachine d k where
  choose t h c := M.choose ⟨t.1, Nat.lt_of_lt_of_le t.2 hk⟩ h c
  choose_mem t h c := M.choose_mem ⟨t.1, Nat.lt_of_lt_of_le t.2 hk⟩ h c
  choose_measurable t := M.choose_measurable ⟨t.1, Nat.lt_of_lt_of_le t.2 hk⟩

/-- Suffix machine of `M : BinarizedMachine d (N₁ + N₂)` conditioned on prefix `τ₁ : Transcript d N₁`. -/
def BinarizedMachine.suffix {d N₁ N₂ : ℕ} (M : BinarizedMachine d (N₁ + N₂))
    (τ₁ : Transcript d N₁) : BinarizedMachine d N₂ where
  choose j h c := M.choose ⟨N₁ + j.1, Nat.add_lt_add_left j.2 N₁⟩ (appendTranscript τ₁ h) c
  choose_mem j h c := M.choose_mem ⟨N₁ + j.1, Nat.add_lt_add_left j.2 N₁⟩ _ c
  choose_measurable j := by
    have hmap : Measurable (fun p : Transcript d j.1 × StepCoin d =>
        (appendTranscript τ₁ p.1, p.2)) :=
      ((measurable_appendTranscript N₁ j.1).comp (measurable_const.prodMk measurable_fst)).prodMk
        measurable_snd
    exact (M.choose_measurable ⟨N₁ + j.1, Nat.add_lt_add_left j.2 N₁⟩).comp hmap

/-- Single-step Bernoulli factor `f(y)` if `b = true`, `1 - f(y)` if `b = false`. -/
def bernFactor {d : ℕ} (f : EuclideanSpace ℝ (Fin d) → ℝ) (y : EuclideanSpace ℝ (Fin d)) (b : Bool) : ℝ :=
  if b then f y else 1 - f y

lemma bernFactor_nonneg {d : ℕ} {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {y : EuclideanSpace ℝ (Fin d)} (hy : y ∈ UnitBall d) (b : Bool) :
    0 ≤ bernFactor f y b := by
  have h := hf.2.2 y hy
  cases b <;> simp [bernFactor] <;> linarith

lemma bernFactor_le_one {d : ℕ} {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {y : EuclideanSpace ℝ (Fin d)} (hy : y ∈ UnitBall d) (b : Bool) :
    bernFactor f y b ≤ 1 := by
  have h := hf.2.2 y hy
  cases b <;> simp [bernFactor] <;> linarith

lemma bernFactor_sum_bool {d : ℕ} (f : EuclideanSpace ℝ (Fin d) → ℝ) (y : EuclideanSpace ℝ (Fin d)) :
    bernFactor f y true + bernFactor f y false = 1 := by
  simp [bernFactor]

/-- Canonical product density of transcript `τ` under machine `M` and mean loss `f`. -/
def canDensity {d N : ℕ} (M : BinarizedMachine d N) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (τ : Transcript d N) : ℝ :=
  ∏ t : Fin N, bernFactor f (machineAction M τ t) (τ t).2

lemma canDensity_nonneg {d N : ℕ} (M : BinarizedMachine d N)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f) (τ : Transcript d N) :
    0 ≤ canDensity M f τ :=
  Finset.prod_nonneg fun t _ => bernFactor_nonneg hf (machineAction_mem M τ t) (τ t).2

lemma canDensity_le_one {d N : ℕ} (M : BinarizedMachine d N)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f) (τ : Transcript d N) :
    canDensity M f τ ≤ 1 := by
  unfold canDensity
  have haux : ∀ s : Finset (Fin N), ∏ t ∈ s, bernFactor f (machineAction M τ t) (τ t).2 ≤ 1 := by
    intro s
    classical
    induction s using Finset.induction_on with
    | empty => simp
    | insert a s ha ih =>
        rw [Finset.prod_insert ha]
        have h1 := bernFactor_nonneg hf (machineAction_mem M τ a) (τ a).2
        have h2 := bernFactor_le_one hf (machineAction_mem M τ a) (τ a).2
        have h3 : 0 ≤ ∏ t ∈ s, bernFactor f (machineAction M τ t) (τ t).2 :=
          Finset.prod_nonneg fun t _ => bernFactor_nonneg hf (machineAction_mem M τ t) (τ t).2
        nlinarith
  exact haux Finset.univ

lemma canDensity_measurable {d N : ℕ} (M : BinarizedMachine d N)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f) :
    Measurable (canDensity M f) := by
  refine Finset.measurable_prod Finset.univ fun t _ => ?_
  have hb : Measurable (fun τ : Transcript d N => (τ t).2) :=
    measurable_snd.comp (measurable_pi_apply t)
  have hfy : Measurable (fun τ : Transcript d N => f (machineAction M τ t)) :=
    hf.1.comp (machineAction_measurable M t)
  have heq : (fun τ : Transcript d N => bernFactor f (machineAction M τ t) (τ t).2) =
      fun τ => if (τ t).2 = true then f (machineAction M τ t) else 1 - f (machineAction M τ t) := by
    funext τ; cases (τ t).2 <;> simp [bernFactor]
  rw [heq]
  exact Measurable.ite (hb (measurableSet_singleton true)) hfy (measurable_const.sub hfy)

lemma canDensity_split {d N₁ N₂ : ℕ} (M : BinarizedMachine d (N₁ + N₂))
    (f : EuclideanSpace ℝ (Fin d) → ℝ) (τ : Transcript d (N₁ + N₂)) :
    canDensity M f τ =
      canDensity (M.take N₁ (Nat.le_add_right _ _)) f (prefixTranscript N₁ N₂ τ) *
      canDensity (M.suffix (prefixTranscript N₁ N₂ τ)) f (suffixTranscript N₁ N₂ τ) := by
  unfold canDensity
  rw [Fin.prod_univ_add]
  congr 1
  refine Finset.prod_congr rfl fun j _ => ?_
  have happ : appendTranscript (prefixTranscript N₁ N₂ τ)
      (takeTranscript j.1 j.2.le (suffixTranscript N₁ N₂ τ)) =
      takeTranscript (N₁ + j.1) (Nat.add_lt_add_left j.2 N₁).le τ := by
    funext k
    dsimp [appendTranscript, prefixTranscript, suffixTranscript, takeTranscript]
    split_ifs with h
    · rfl
    · congr 1; ext; dsimp only; omega
  have hact : machineAction M τ (Fin.natAdd N₁ j) =
      machineAction (M.suffix (prefixTranscript N₁ N₂ τ)) (suffixTranscript N₁ N₂ τ) j := by
    dsimp [machineAction, BinarizedMachine.suffix, suffixTranscript, Fin.natAdd]
    rw [happ]
  rw [hact]
  rfl

/-- Canonical probability law on `Transcript d N` induced by machine `M` and mean loss `f`. -/
noncomputable def canMeasure {d N : ℕ} (M : BinarizedMachine d N)
    (f : EuclideanSpace ℝ (Fin d) → ℝ) : Measure (Transcript d N) :=
  (baseMeasure d N).withDensity fun τ => ENNReal.ofReal (canDensity M f τ)

lemma integral_canMeasure_eq {d N : ℕ} (M : BinarizedMachine d N)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (g : Transcript d N → ℝ) :
    ∫ τ, g τ ∂canMeasure M f = ∫ τ, canDensity M f τ * g τ ∂baseMeasure d N := by
  unfold canMeasure
  rw [integral_withDensity_eq_integral_toReal_smul
    (canDensity_measurable M hf).ennreal_ofReal
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun τ => ?_)
  dsimp only
  rw [ENNReal.toReal_ofReal (canDensity_nonneg M hf τ), smul_eq_mul]

/-- Exact one-step integration under `baseMeasure d 1` (sum over `Bool`, integrate over `StepCoin d`). -/
lemma integral_baseMeasure_one {d : ℕ} (h : Transcript d 1 → ℝ)
    (h_int : Integrable h (baseMeasure d 1)) :
    ∫ τ, h τ ∂baseMeasure d 1 =
      ∫ c, (h (fun _ => (c, true)) + h (fun _ => (c, false))) ∂stepCoinLaw d := by
  let e : Transcript d 1 ≃ᵐ StepCoin d × Bool :=
    MeasurableEquiv.piUnique (fun _ : Fin 1 => StepCoin d × Bool)
  have hmp : MeasurePreserving e (baseMeasure d 1)
      ((stepCoinLaw d).prod (Measure.count : Measure Bool)) :=
    MeasureTheory.measurePreserving_piUnique
      (fun _ : Fin 1 => (stepCoinLaw d).prod (Measure.count : Measure Bool))
  have hsymm := hmp.symm e
  have hint_prod : Integrable (fun p : StepCoin d × Bool => h (e.symm p))
      ((stepCoinLaw d).prod (Measure.count : Measure Bool)) :=
    (hsymm.integrable_comp_emb e.symm.measurableEmbedding).mpr h_int
  rw [← hsymm.integral_comp e.symm.measurableEmbedding, MeasureTheory.integral_prod _ hint_prod]
  refine integral_congr_ae (Filter.Eventually.of_forall fun c => ?_)
  dsimp only
  rw [MeasureTheory.integral_fintype Integrable.of_finite, Fintype.sum_bool]
  have hcount : ∀ b : Bool, (Measure.count : Measure Bool).real {b} = 1 := fun b => by
    simp [Measure.real]
  have ht : e.symm (c, true) = fun _ : Fin 1 => (c, true) := funext fun i => by fin_cases i; rfl
  have hf' : e.symm (c, false) = fun _ : Fin 1 => (c, false) := funext fun i => by fin_cases i; rfl
  rw [hcount true, hcount false, one_smul, one_smul, ht, hf']

lemma integral_canDensity_eq_one {d : ℕ} :
    ∀ (N : ℕ) (M : BinarizedMachine d N) {f : EuclideanSpace ℝ (Fin d) → ℝ},
      IsConvexBoundedLoss f → ∫ τ, canDensity M f τ ∂baseMeasure d N = 1
  | 0, M, f, _ => by
      have h1 : ∀ τ : Transcript d 0, canDensity M f τ = 1 := fun _ => by simp [canDensity]
      simp_rw [h1]
      rw [integral_const, smul_eq_mul, mul_one]
      have hvol : baseMeasure d 0 Set.univ = 1 := by
        unfold baseMeasure
        rw [Measure.pi_univ]
        simp
      simp [Measure.real, hvol]
  | n + 1, M, f, hf => by
      have hmp := measurePreserving_splitTranscript (d := d) n 1
      have hsymm := hmp.symm (splitTranscript (d := d) n 1)
      have hint : Integrable (canDensity M f) (baseMeasure d (n + 1)) :=
        Integrable.of_bound (canDensity_measurable M hf).aestronglyMeasurable 1
          (Filter.Eventually.of_forall fun τ => by
            rw [Real.norm_eq_abs, abs_of_nonneg (canDensity_nonneg M hf τ)]
            exact canDensity_le_one M hf τ)
      have hint_prod : Integrable (fun p : Transcript d n × Transcript d 1 =>
          canDensity M f ((splitTranscript n 1).symm p))
          ((baseMeasure d n).prod (baseMeasure d 1)) :=
        (hsymm.integrable_comp_emb (splitTranscript n 1).symm.measurableEmbedding).mpr hint
      rw [← hsymm.integral_comp (splitTranscript n 1).symm.measurableEmbedding,
        MeasureTheory.integral_prod _ hint_prod]
      have hinner : ∀ τ₁ : Transcript d n,
          ∫ τ₂, canDensity M f ((splitTranscript n 1).symm (τ₁, τ₂)) ∂baseMeasure d 1 =
            canDensity (M.take n (Nat.le_add_right _ _)) f τ₁ := by
        intro τ₁
        have hfact : ∀ τ₂ : Transcript d 1,
            canDensity M f ((splitTranscript n 1).symm (τ₁, τ₂)) =
              canDensity (M.take n (Nat.le_add_right _ _)) f τ₁ *
              canDensity (M.suffix τ₁) f τ₂ := fun τ₂ => by
          have h := canDensity_split M f ((splitTranscript n 1).symm (τ₁, τ₂))
          have hp : prefixTranscript n 1 ((splitTranscript n 1).symm (τ₁, τ₂)) = τ₁ :=
            congrArg Prod.fst ((splitTranscript n 1).apply_symm_apply (τ₁, τ₂))
          have hs : suffixTranscript n 1 ((splitTranscript n 1).symm (τ₁, τ₂)) = τ₂ :=
            congrArg Prod.snd ((splitTranscript n 1).apply_symm_apply (τ₁, τ₂))
          rw [h, hp, hs]
        simp_rw [hfact]
        rw [integral_const_mul]
        have h1_int : Integrable (canDensity (M.suffix τ₁) f) (baseMeasure d 1) :=
          Integrable.of_bound (canDensity_measurable (M.suffix τ₁) hf).aestronglyMeasurable 1
            (Filter.Eventually.of_forall fun τ₂ => by
              rw [Real.norm_eq_abs, abs_of_nonneg (canDensity_nonneg (M.suffix τ₁) hf τ₂)]
              exact canDensity_le_one (M.suffix τ₁) hf τ₂)
        rw [integral_baseMeasure_one _ h1_int]
        have hsum1 : ∀ c : StepCoin d,
            canDensity (M.suffix τ₁) f (fun _ => (c, true)) +
            canDensity (M.suffix τ₁) f (fun _ => (c, false)) = 1 := fun c => by
          unfold canDensity machineAction
          simp only [Fin.prod_univ_one]
          have h0 : takeTranscript (0 : Fin 1).1 (0 : Fin 1).2.le (fun _ : Fin 1 => (c, true)) =
              takeTranscript (0 : Fin 1).1 (0 : Fin 1).2.le (fun _ : Fin 1 => (c, false)) :=
            funext fun i => Fin.elim0 i
          rw [h0]
          exact bernFactor_sum_bool f _
        simp_rw [hsum1]
        rw [integral_const, probReal_univ, one_smul, mul_one]
      simp_rw [hinner]
      exact integral_canDensity_eq_one n (M.take n (Nat.le_add_right _ _)) hf

lemma isProbabilityMeasure_canMeasure {d N : ℕ} (M : BinarizedMachine d N)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f) :
    IsProbabilityMeasure (canMeasure M f) := by
  constructor
  unfold canMeasure
  rw [withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ]
  have hint : Integrable (canDensity M f) (baseMeasure d N) :=
    Integrable.of_bound (canDensity_measurable M hf).aestronglyMeasurable 1
      (Filter.Eventually.of_forall fun τ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (canDensity_nonneg M hf τ)]
        exact canDensity_le_one M hf τ)
  rw [← ofReal_integral_eq_lintegral_ofReal hint (Filter.Eventually.of_forall (canDensity_nonneg M hf)),
    integral_canDensity_eq_one N M hf, ENNReal.ofReal_one]

/-- Master splitting / Fubini theorem for `canMeasure` across any prefix-suffix cut `N₁ + N₂`. -/
theorem integral_canMeasure_split {d N₁ N₂ : ℕ} (M : BinarizedMachine d (N₁ + N₂))
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {Φ : Transcript d N₁ → Transcript d N₂ → ℝ}
    (hΦ_meas : Measurable (Function.uncurry Φ))
    {C : ℝ} (hΦ_bd : ∀ τ₁ τ₂, |Φ τ₁ τ₂| ≤ C) :
    ∫ τ, Φ (prefixTranscript N₁ N₂ τ) (suffixTranscript N₁ N₂ τ) ∂canMeasure M f =
      ∫ τ₁, (∫ τ₂, Φ τ₁ τ₂ ∂canMeasure (M.suffix τ₁) f)
        ∂canMeasure (M.take N₁ (Nat.le_add_right _ _)) f := by
  rw [integral_canMeasure_eq M hf, integral_canMeasure_eq (M.take N₁ (Nat.le_add_right _ _)) hf]
  have hmp := measurePreserving_splitTranscript (d := d) N₁ N₂
  have hsymm := hmp.symm (splitTranscript (d := d) N₁ N₂)
  have hΦ_comp : Measurable (fun τ : Transcript d (N₁ + N₂) =>
      Φ (prefixTranscript N₁ N₂ τ) (suffixTranscript N₁ N₂ τ)) :=
    hΦ_meas.comp ((measurable_prefixTranscript N₁ N₂).prodMk (measurable_suffixTranscript N₁ N₂))
  have hint : Integrable (fun τ : Transcript d (N₁ + N₂) =>
      canDensity M f τ * Φ (prefixTranscript N₁ N₂ τ) (suffixTranscript N₁ N₂ τ))
      (baseMeasure d (N₁ + N₂)) :=
    Integrable.of_bound ((canDensity_measurable M hf).mul hΦ_comp).aestronglyMeasurable (max C 0)
      (Filter.Eventually.of_forall fun τ => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (canDensity_nonneg M hf τ)]
        calc canDensity M f τ * |Φ (prefixTranscript N₁ N₂ τ) (suffixTranscript N₁ N₂ τ)|
            ≤ 1 * C := mul_le_mul (canDensity_le_one M hf τ) (hΦ_bd _ _) (abs_nonneg _) zero_le_one
          _ = C := one_mul C
          _ ≤ max C 0 := le_max_left _ _)
  have hint_prod : Integrable (fun p : Transcript d N₁ × Transcript d N₂ =>
      canDensity M f ((splitTranscript N₁ N₂).symm p) *
        Φ (prefixTranscript N₁ N₂ ((splitTranscript N₁ N₂).symm p))
          (suffixTranscript N₁ N₂ ((splitTranscript N₁ N₂).symm p)))
      ((baseMeasure d N₁).prod (baseMeasure d N₂)) :=
    (hsymm.integrable_comp_emb (splitTranscript N₁ N₂).symm.measurableEmbedding).mpr hint
  rw [← hsymm.integral_comp (splitTranscript N₁ N₂).symm.measurableEmbedding,
    MeasureTheory.integral_prod _ hint_prod]
  refine integral_congr_ae (Filter.Eventually.of_forall fun τ₁ => ?_)
  have hfact : ∀ τ₂ : Transcript d N₂,
      canDensity M f ((splitTranscript N₁ N₂).symm (τ₁, τ₂)) *
        Φ (prefixTranscript N₁ N₂ ((splitTranscript N₁ N₂).symm (τ₁, τ₂)))
          (suffixTranscript N₁ N₂ ((splitTranscript N₁ N₂).symm (τ₁, τ₂))) =
      canDensity (M.take N₁ (Nat.le_add_right _ _)) f τ₁ *
        (canDensity (M.suffix τ₁) f τ₂ * Φ τ₁ τ₂) := fun τ₂ => by
    have h := canDensity_split M f ((splitTranscript N₁ N₂).symm (τ₁, τ₂))
    have hp : prefixTranscript N₁ N₂ ((splitTranscript N₁ N₂).symm (τ₁, τ₂)) = τ₁ :=
      congrArg Prod.fst ((splitTranscript N₁ N₂).apply_symm_apply (τ₁, τ₂))
    have hs : suffixTranscript N₁ N₂ ((splitTranscript N₁ N₂).symm (τ₁, τ₂)) = τ₂ :=
      congrArg Prod.snd ((splitTranscript N₁ N₂).apply_symm_apply (τ₁, τ₂))
    rw [h, hp, hs, mul_assoc]
  simp_rw [hfact]
  rw [integral_const_mul, integral_canMeasure_eq (M.suffix τ₁) hf]

/-- Marginal law of the first `N₁` steps of `canMeasure M f` equals `canMeasure (M.take N₁ _) f`. -/
theorem canMeasure_map_prefix {d N₁ N₂ : ℕ} (M : BinarizedMachine d (N₁ + N₂))
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f) :
    (canMeasure M f).map (prefixTranscript N₁ N₂) =
      canMeasure (M.take N₁ (Nat.le_add_right _ _)) f := by
  have : IsProbabilityMeasure (canMeasure M f) := isProbabilityMeasure_canMeasure M hf
  have : IsProbabilityMeasure (canMeasure (M.take N₁ (Nat.le_add_right _ _)) f) :=
    isProbabilityMeasure_canMeasure (M.take N₁ (Nat.le_add_right _ _)) hf
  ext s hs
  rw [Measure.map_apply (measurable_prefixTranscript N₁ N₂) hs]
  have hLHS : ((canMeasure M f) (prefixTranscript N₁ N₂ ⁻¹' s)).toReal =
      ∫ τ, s.indicator (fun _ => (1 : ℝ)) (prefixTranscript N₁ N₂ τ) ∂canMeasure M f := by
    have h1 := integral_indicator_const (μ := canMeasure M f) (1 : ℝ)
      ((measurable_prefixTranscript N₁ N₂) hs)
    have h2 : (prefixTranscript N₁ N₂ ⁻¹' s).indicator (fun _ : Transcript d (N₁ + N₂) => (1 : ℝ)) =
        fun τ => s.indicator (fun _ => (1 : ℝ)) (prefixTranscript N₁ N₂ τ) := by
      funext τ; by_cases h : prefixTranscript N₁ N₂ τ ∈ s <;> simp [Set.indicator, h]
    rw [h2] at h1
    simpa [Measure.real] using h1.symm
  have hRHS : ((canMeasure (M.take N₁ (Nat.le_add_right _ _)) f) s).toReal =
      ∫ τ₁, s.indicator (fun _ => (1 : ℝ)) τ₁ ∂canMeasure (M.take N₁ (Nat.le_add_right _ _)) f := by
    have h1 := integral_indicator_const (μ := canMeasure (M.take N₁ (Nat.le_add_right _ _)) f) (1 : ℝ) hs
    simpa [Measure.real] using h1.symm
  have hEqReal : ((canMeasure M f) (prefixTranscript N₁ N₂ ⁻¹' s)).toReal =
      ((canMeasure (M.take N₁ (Nat.le_add_right _ _)) f) s).toReal := by
    rw [hLHS, hRHS]
    have hsp := integral_canMeasure_split M hf
      (Φ := fun τ₁ _ => s.indicator (fun _ => (1 : ℝ)) τ₁)
      ((measurable_const.indicator hs).comp measurable_fst)
      (C := 1) (fun τ₁ _ => by by_cases h : τ₁ ∈ s <;> simp [h])
    change ∫ τ, (fun τ₁ _ => s.indicator (fun _ => (1 : ℝ)) τ₁)
      (prefixTranscript N₁ N₂ τ) (suffixTranscript N₁ N₂ τ) ∂canMeasure M f = _
    rw [hsp]
    refine integral_congr_ae (Filter.Eventually.of_forall fun τ₁ => ?_)
    have : IsProbabilityMeasure (canMeasure (M.suffix τ₁) f) :=
      isProbabilityMeasure_canMeasure (M.suffix τ₁) hf
    dsimp only
    rw [integral_const, probReal_univ, one_smul]
  exact (ENNReal.toReal_eq_toReal_iff' (measure_ne_top _ _) (measure_ne_top _ _)).mp hEqReal

/-- General prefix marginal for `takeTranscript k hk` (`k ≤ N`). -/
theorem canMeasure_map_take {d : ℕ} :
    ∀ {N k : ℕ} (hk : k ≤ N) (M : BinarizedMachine d N)
      {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
      (canMeasure M f).map (takeTranscript k hk) = canMeasure (M.take k hk) f := by
  intro N k hk
  obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le hk
  intro M f hf
  exact canMeasure_map_prefix M hf

/-- Exact 1-step integral formula under `canMeasure` for `N = 1`. -/
lemma integral_canMeasure_one {d : ℕ} (M : BinarizedMachine d 1)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {g : StepCoin d → Bool → ℝ} (hg_meas : Measurable (Function.uncurry g))
    {C : ℝ} (hg_bd : ∀ c b, |g c b| ≤ C) :
    ∫ τ, g (τ 0).1 (τ 0).2 ∂canMeasure M f =
      ∫ c, (f (M.choose 0 Fin.elim0 c) * g c true +
        (1 - f (M.choose 0 Fin.elim0 c)) * g c false) ∂stepCoinLaw d := by
  rw [integral_canMeasure_eq M hf]
  have hint : Integrable (fun τ : Transcript d 1 => canDensity M f τ * g (τ 0).1 (τ 0).2)
      (baseMeasure d 1) :=
    Integrable.of_bound
      ((canDensity_measurable M hf).mul (hg_meas.comp (measurable_pi_apply 0))).aestronglyMeasurable
      (max C 0) (Filter.Eventually.of_forall fun τ => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (canDensity_nonneg M hf τ)]
        exact le_trans (mul_le_mul (canDensity_le_one M hf τ) (hg_bd _ _) (abs_nonneg _) zero_le_one)
          (by linarith [le_max_left C 0]))
  rw [integral_baseMeasure_one _ hint]
  refine integral_congr_ae (Filter.Eventually.of_forall fun c => ?_)
  have h0 : ∀ b : Bool, takeTranscript (0 : ℕ) (by omega : 0 ≤ 1) (fun _ : Fin 1 => (c, b)) =
      Fin.elim0 := fun _ => funext fun i => Fin.elim0 i
  simp [canDensity, machineAction, bernFactor, h0]

/-- Conditional expectation of the binarized bit `(τ t).2` given `(τ_{<t}, c_t)` equals `f(Y_t)`. -/
theorem integral_canMeasure_cond_bit {d N : ℕ} (M : BinarizedMachine d N)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (t : Fin N) {g : Transcript d t.1 → StepCoin d → ℝ}
    (hg_meas : Measurable (Function.uncurry g))
    {C : ℝ} (hg_bd : ∀ h c, |g h c| ≤ C) :
    ∫ τ, g (takeTranscript t.1 t.2.le τ) (τ t).1 * (if (τ t).2 then (1 : ℝ) else 0) ∂canMeasure M f =
      ∫ τ, g (takeTranscript t.1 t.2.le τ) (τ t).1 * f (machineAction M τ t) ∂canMeasure M f := by
  let M_pref := M.take (t.1 + 1) t.2
  have hmap := canMeasure_map_take t.2 M hf
  let t' : Fin (t.1 + 1) := ⟨t.1, Nat.lt_succ_self t.1⟩
  have hL_meas : Measurable (fun τ : Transcript d (t.1 + 1) =>
      g (takeTranscript t.1 (Nat.le_succ t.1) τ) (τ t').1 * (if (τ t').2 then (1 : ℝ) else 0)) :=
    (hg_meas.comp ((measurable_takeTranscript t.1 (Nat.le_succ t.1)).prodMk
      (measurable_fst.comp (measurable_pi_apply t')))).mul
      (Measurable.ite ((measurable_snd.comp (measurable_pi_apply t')) (measurableSet_singleton true))
        measurable_const measurable_const)
  have hR_meas : Measurable (fun τ : Transcript d (t.1 + 1) =>
      g (takeTranscript t.1 (Nat.le_succ t.1) τ) (τ t').1 * f (machineAction M_pref τ t')) :=
    (hg_meas.comp ((measurable_takeTranscript t.1 (Nat.le_succ t.1)).prodMk
      (measurable_fst.comp (measurable_pi_apply t')))).mul
      (hf.1.comp (machineAction_measurable M_pref t'))
  have hL_eq := MeasureTheory.integral_map (μ := canMeasure M f)
    (measurable_takeTranscript (t.1 + 1) t.2).aemeasurable hL_meas.aestronglyMeasurable
  have hR_eq := MeasureTheory.integral_map (μ := canMeasure M f)
    (measurable_takeTranscript (t.1 + 1) t.2).aemeasurable hR_meas.aestronglyMeasurable
  rw [hmap] at hL_eq hR_eq
  change ∫ τ, (fun τ' : Transcript d (t.1 + 1) =>
        g (takeTranscript t.1 (Nat.le_succ t.1) τ') (τ' t').1 * (if (τ' t').2 then (1 : ℝ) else 0))
      (takeTranscript (t.1 + 1) t.2 τ) ∂canMeasure M f =
    ∫ τ, (fun τ' : Transcript d (t.1 + 1) =>
        g (takeTranscript t.1 (Nat.le_succ t.1) τ') (τ' t').1 * f (machineAction M_pref τ' t'))
      (takeTranscript (t.1 + 1) t.2 τ) ∂canMeasure M f
  rw [← hL_eq, ← hR_eq]
  have hL_sp := integral_canMeasure_split M_pref hf
    (Φ := fun τ₁ τ₂ => g τ₁ (τ₂ 0).1 * (if (τ₂ 0).2 then (1 : ℝ) else 0))
    ((hg_meas.comp (measurable_fst.prodMk (measurable_fst.comp ((measurable_pi_apply 0).comp measurable_snd)))).mul
      (Measurable.ite ((measurable_snd.comp ((measurable_pi_apply 0).comp measurable_snd))
        (measurableSet_singleton true)) measurable_const measurable_const))
    (C := max C 0) (fun τ₁ τ₂ => by
      cases (τ₂ 0).2 <;> simp [le_trans (hg_bd τ₁ (τ₂ 0).1) (le_max_left _ _)])
  have hR_sp := integral_canMeasure_split M_pref hf
    (Φ := fun τ₁ τ₂ => g τ₁ (τ₂ 0).1 * f (M.choose t τ₁ (τ₂ 0).1))
    ((hg_meas.comp (measurable_fst.prodMk (measurable_fst.comp ((measurable_pi_apply 0).comp measurable_snd)))).mul
      (hf.1.comp ((M.choose_measurable t).comp
        (measurable_fst.prodMk (measurable_fst.comp ((measurable_pi_apply 0).comp measurable_snd))))))
    (C := max C 0) (fun τ₁ τ₂ => by
      rw [abs_mul]
      have hfbd := hf.2.2 _ (M.choose_mem t τ₁ (τ₂ 0).1)
      rw [abs_of_nonneg hfbd.1]
      have h1 : |g τ₁ (τ₂ 0).1| * f (M.choose t τ₁ (τ₂ 0).1) ≤ |g τ₁ (τ₂ 0).1| * 1 :=
        mul_le_mul_of_nonneg_left hfbd.2 (abs_nonneg _)
      linarith [hg_bd τ₁ (τ₂ 0).1, le_max_left C 0])
  change ∫ τ, (fun τ₁ τ₂ => g τ₁ (τ₂ 0).1 * (if (τ₂ 0).2 then (1 : ℝ) else 0))
      (prefixTranscript t.1 1 τ) (suffixTranscript t.1 1 τ) ∂canMeasure M_pref f =
    ∫ τ, (fun τ₁ τ₂ => g τ₁ (τ₂ 0).1 * f (M.choose t τ₁ (τ₂ 0).1))
      (prefixTranscript t.1 1 τ) (suffixTranscript t.1 1 τ) ∂canMeasure M_pref f
  rw [hL_sp, hR_sp]
  refine integral_congr_ae (Filter.Eventually.of_forall fun τ₁ => ?_)
  have h1 := integral_canMeasure_one (M_pref.suffix τ₁) hf
    (g := fun c b => g τ₁ c * (if b then (1 : ℝ) else 0))
    ((hg_meas.comp (measurable_const.prodMk measurable_fst)).mul
      (Measurable.ite (measurable_snd (measurableSet_singleton true)) measurable_const measurable_const))
    (C := max C 0) (fun c b => by
      cases b <;> simp [le_trans (hg_bd τ₁ c) (le_max_left _ _)])
  have h2 := integral_canMeasure_one (M_pref.suffix τ₁) hf
    (g := fun c _ => g τ₁ c * f (M.choose t τ₁ c))
    ((hg_meas.comp (measurable_const.prodMk measurable_fst)).mul
      (hf.1.comp ((M.choose_measurable t).comp (measurable_const.prodMk measurable_fst))))
    (C := max C 0) (fun c _ => by
      rw [abs_mul]
      have hfbd := hf.2.2 _ (M.choose_mem t τ₁ c)
      rw [abs_of_nonneg hfbd.1]
      have h1 : |g τ₁ c| * f (M.choose t τ₁ c) ≤ |g τ₁ c| * 1 :=
        mul_le_mul_of_nonneg_left hfbd.2 (abs_nonneg _)
      linarith [hg_bd τ₁ c, le_max_left C 0])
  dsimp only
  rw [h1, h2]
  refine integral_congr_ae (Filter.Eventually.of_forall fun c => ?_)
  have hchoose : (M_pref.suffix τ₁).choose 0 Fin.elim0 c = M.choose t τ₁ c := by
    dsimp [BinarizedMachine.suffix, M_pref, BinarizedMachine.take]
    congr 1
    funext i
    dsimp [appendTranscript]; simp
  dsimp only
  rw [hchoose]
  simp only [↓reduceIte, Bool.false_eq_true, mul_one, mul_zero, add_zero]
  ring

/-- Independence of step-`t` pre-coin `(τ t).1 ~ stepCoinLaw d` from past transcript `τ_{<t}`. -/
theorem integral_canMeasure_step_coin {d N : ℕ} (M : BinarizedMachine d N)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (t : Fin N) {g : Transcript d t.1 → StepCoin d → ℝ}
    (hg_meas : Measurable (Function.uncurry g))
    {C : ℝ} (hg_bd : ∀ h c, |g h c| ≤ C) :
    ∫ τ, g (takeTranscript t.1 t.2.le τ) (τ t).1 ∂canMeasure M f =
      ∫ τ, (∫ c, g (takeTranscript t.1 t.2.le τ) c ∂stepCoinLaw d) ∂canMeasure M f := by
  let M_pref := M.take (t.1 + 1) t.2
  have hmap1 := canMeasure_map_take t.2 M hf
  have hmap0 := canMeasure_map_take t.2.le M hf
  let t' : Fin (t.1 + 1) := ⟨t.1, Nat.lt_succ_self t.1⟩
  have hL_meas : Measurable (fun τ : Transcript d (t.1 + 1) =>
      g (takeTranscript t.1 (Nat.le_succ t.1) τ) (τ t').1) :=
    hg_meas.comp ((measurable_takeTranscript t.1 (Nat.le_succ t.1)).prodMk
      (measurable_fst.comp (measurable_pi_apply t')))
  have hR_meas : Measurable (fun τ₁ : Transcript d t.1 => ∫ c, g τ₁ c ∂stepCoinLaw d) :=
    hg_meas.stronglyMeasurable.integral_prod_right.measurable
  have hL_eq := MeasureTheory.integral_map (μ := canMeasure M f)
    (measurable_takeTranscript (t.1 + 1) t.2).aemeasurable hL_meas.aestronglyMeasurable
  have hR_eq := MeasureTheory.integral_map (μ := canMeasure M f)
    (measurable_takeTranscript t.1 t.2.le).aemeasurable hR_meas.aestronglyMeasurable
  rw [hmap1] at hL_eq
  rw [hmap0] at hR_eq
  change ∫ τ, (fun τ' : Transcript d (t.1 + 1) =>
      g (takeTranscript t.1 (Nat.le_succ t.1) τ') (τ' t').1) (takeTranscript (t.1 + 1) t.2 τ) ∂canMeasure M f =
    ∫ τ, (fun τ₁ : Transcript d t.1 => ∫ c, g τ₁ c ∂stepCoinLaw d) (takeTranscript t.1 t.2.le τ) ∂canMeasure M f
  rw [← hL_eq, ← hR_eq]
  have hsp := integral_canMeasure_split M_pref hf
    (Φ := fun τ₁ τ₂ => g τ₁ (τ₂ 0).1)
    (hg_meas.comp (measurable_fst.prodMk (measurable_fst.comp ((measurable_pi_apply 0).comp measurable_snd))))
    (C := C) (fun τ₁ τ₂ => hg_bd τ₁ (τ₂ 0).1)
  change ∫ τ, (fun τ₁ τ₂ => g τ₁ (τ₂ 0).1) (prefixTranscript t.1 1 τ) (suffixTranscript t.1 1 τ) ∂canMeasure M_pref f = _
  rw [hsp]
  have htake_eq : M_pref.take t.1 (Nat.le_add_right _ _) = M.take t.1 t.2.le := rfl
  rw [htake_eq]
  refine integral_congr_ae (Filter.Eventually.of_forall fun τ₁ => ?_)
  have h1 := integral_canMeasure_one (M_pref.suffix τ₁) hf
    (g := fun c _ => g τ₁ c)
    (hg_meas.comp (measurable_const.prodMk measurable_fst))
    (C := C) (fun c _ => hg_bd τ₁ c)
  dsimp only
  rw [h1]
  refine integral_congr_ae (Filter.Eventually.of_forall fun c => ?_)
  ring

end BinarizedMachineCore

section StoppingRestart

/-- Stopping-time restart theorem for `canMeasure`:
Suppose on a fixed budget `N`, `A_k` is an event measurable w.r.t. `τ_{<k}`, `inp_k` extracts
an input from `τ_{<k}`, and whenever `τ_{<k} ∈ A_k` and `k + B ≤ N`, `M` runs `sub (inp_k τ_{<k})`
on steps `[k, k + B)`. Then for any bounded measurable `Φ : α → Transcript d B → ℝ`,
integrating `Φ (inp_k τ_{<k}) (slice τ k B)` over `A_k` equals integrating the fresh-run
expectation `∫ τ', Φ (inp_k τ_{<k}) τ' ∂canMeasure (sub (inp_k τ_{<k})) f` over `A_k`! -/
theorem integral_canMeasure_restart_at_stopping {d N B : ℕ} {α : Type*} [MeasurableSpace α]
    (M : BinarizedMachine d N) {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (A_k : ∀ k : ℕ, k + B ≤ N → Set (Transcript d k))
    (hA_meas : ∀ k (hk : k + B ≤ N), MeasurableSet (A_k k hk))
    (inp_k : ∀ k : ℕ, k + B ≤ N → Transcript d k → α)
    (hinp_meas : ∀ k (hk : k + B ≤ N), Measurable (inp_k k hk))
    (sub : α → BinarizedMachine d B)
    (hM_agree : ∀ (k : ℕ) (hk : k + B ≤ N) (τ₁ : Transcript d k),
      τ₁ ∈ A_k k hk →
      ∀ (j : Fin B) (h : Transcript d j.1) (c : StepCoin d),
        M.choose ⟨k + j.1, by omega⟩ (appendTranscript τ₁ h) c =
          (sub (inp_k k hk τ₁)).choose j h c)
    (Φ : α → Transcript d B → ℝ)
    (hΦ_meas : Measurable (Function.uncurry Φ))
    {C : ℝ} (hΦ_bd : ∀ a τ', |Φ a τ'| ≤ C) :
    ∑ k : Fin (N + 1), (if hk : k.1 + B ≤ N then
      ∫ τ, (A_k k.1 hk).indicator (fun τ₁ =>
        Φ (inp_k k.1 hk τ₁) (sliceTranscript k.1 B hk τ))
        (takeTranscript k.1 (by omega) τ) ∂canMeasure M f else 0) =
    ∑ k : Fin (N + 1), (if hk : k.1 + B ≤ N then
      ∫ τ, (A_k k.1 hk).indicator (fun τ₁ =>
        ∫ τ', Φ (inp_k k.1 hk τ₁) τ' ∂canMeasure (sub (inp_k k.1 hk τ₁)) f)
        (takeTranscript k.1 (by omega) τ) ∂canMeasure M f else 0) := by
  classical
  refine Finset.sum_congr rfl fun k _ => ?_
  split_ifs with hk
  · let M_kb := M.take (k.1 + B) hk
    have htake_kb := canMeasure_map_take hk M hf
    have htake_k := canMeasure_map_take (by omega : k.1 ≤ N) M hf
    have hL_meas : Measurable (fun τ : Transcript d (k.1 + B) =>
        (A_k k.1 hk).indicator (fun τ₁ => Φ (inp_k k.1 hk τ₁) (suffixTranscript k.1 B τ))
          (prefixTranscript k.1 B τ)) := by
      have heq : (fun τ : Transcript d (k.1 + B) =>
          (A_k k.1 hk).indicator (fun τ₁ => Φ (inp_k k.1 hk τ₁) (suffixTranscript k.1 B τ))
            (prefixTranscript k.1 B τ)) =
          fun τ => if prefixTranscript k.1 B τ ∈ A_k k.1 hk then
            Φ (inp_k k.1 hk (prefixTranscript k.1 B τ)) (suffixTranscript k.1 B τ) else 0 := by
        funext τ; by_cases h : prefixTranscript k.1 B τ ∈ A_k k.1 hk <;> simp [Set.indicator, h]
      rw [heq]
      exact Measurable.ite ((measurable_prefixTranscript k.1 B) (hA_meas k.1 hk))
        (hΦ_meas.comp (((hinp_meas k.1 hk).comp (measurable_prefixTranscript k.1 B)).prodMk
          (measurable_suffixTranscript k.1 B)))
        measurable_const
    have hsub_eq : ∀ τ₁ ∈ A_k k.1 hk, M_kb.suffix τ₁ = sub (inp_k k.1 hk τ₁) := fun τ₁ hτ₁ => by
      cases h1 : M_kb.suffix τ₁ with | mk ch1 _ _ =>
      cases h2 : sub (inp_k k.1 hk τ₁) with | mk ch2 _ _ =>
      congr
      funext j h c
      have hagree := hM_agree k.1 hk τ₁ hτ₁ j h c
      have hc1 : ch1 j h c = M.choose ⟨k.1 + j.1, by omega⟩ (appendTranscript τ₁ h) c := by
        have := congrArg (fun m => m.choose j h c) h1
        simpa [M_kb, BinarizedMachine.suffix, BinarizedMachine.take] using this.symm
      have hc2 : ch2 j h c = (sub (inp_k k.1 hk τ₁)).choose j h c := by
        have := congrArg (fun m => m.choose j h c) h2
        exact this.symm
      rw [hc1, hc2, hagree]
    have hR_meas_sub : Measurable (fun τ₁ : Transcript d k.1 =>
        (A_k k.1 hk).indicator (fun τ₁ => ∫ τ', Φ (inp_k k.1 hk τ₁) τ' ∂canMeasure (M_kb.suffix τ₁) f) τ₁) := by
      let G : Transcript d k.1 → Transcript d B → ℝ := fun τ₁ τ₂ =>
        if τ₁ ∈ A_k k.1 hk then
          canDensity (M_kb.suffix τ₁) f τ₂ * Φ (inp_k k.1 hk τ₁) τ₂
        else 0
      have hjoint : Measurable (Function.uncurry G) := by
        have hdens_joint : Measurable (fun p : Transcript d k.1 × Transcript d B =>
            canDensity (M_kb.suffix p.1) f p.2) := by
          refine Finset.measurable_prod Finset.univ fun j _ => ?_
          have hact_joint : Measurable (fun p : Transcript d k.1 × Transcript d B =>
              machineAction (M_kb.suffix p.1) p.2 j) := by
            have harg : Measurable (fun p : Transcript d k.1 × Transcript d B =>
                (appendTranscript p.1 (takeTranscript j.1 j.2.le p.2), (p.2 j).1)) :=
              ((measurable_appendTranscript k.1 j.1).comp
                (measurable_fst.prodMk ((measurable_takeTranscript j.1 j.2.le).comp measurable_snd))).prodMk
                (measurable_fst.comp ((measurable_pi_apply j).comp measurable_snd))
            exact (M_kb.choose_measurable ⟨k.1 + j.1, Nat.add_lt_add_left j.2 k.1⟩).comp harg
          have hb : Measurable (fun p : Transcript d k.1 × Transcript d B => (p.2 j).2) :=
            measurable_snd.comp ((measurable_pi_apply j).comp measurable_snd)
          have hfy := hf.1.comp hact_joint
          have heq : (fun p : Transcript d k.1 × Transcript d B =>
              bernFactor f (machineAction (M_kb.suffix p.1) p.2 j) (p.2 j).2) =
              fun p => if (p.2 j).2 = true then f (machineAction (M_kb.suffix p.1) p.2 j)
                else 1 - f (machineAction (M_kb.suffix p.1) p.2 j) := by
            funext p; cases (p.2 j).2 <;> simp [bernFactor]
          rw [heq]
          exact Measurable.ite (hb (measurableSet_singleton true)) hfy (measurable_const.sub hfy)
        exact Measurable.ite (measurable_fst (hA_meas k.1 hk))
          (hdens_joint.mul (hΦ_meas.comp (((hinp_meas k.1 hk).comp measurable_fst).prodMk measurable_snd)))
          measurable_const
      have hint_m := hjoint.stronglyMeasurable.integral_prod_right (ν := baseMeasure d B) |>.measurable
      have heq : (fun τ₁ : Transcript d k.1 =>
          (A_k k.1 hk).indicator (fun τ₁ => ∫ τ', Φ (inp_k k.1 hk τ₁) τ' ∂canMeasure (M_kb.suffix τ₁) f) τ₁) =
          fun τ₁ => ∫ τ', (if τ₁ ∈ A_k k.1 hk then
            canDensity (M_kb.suffix τ₁) f τ' * Φ (inp_k k.1 hk τ₁) τ' else 0) ∂baseMeasure d B := by
        funext τ₁
        by_cases hτ₁ : τ₁ ∈ A_k k.1 hk
        · simp only [Set.indicator, hτ₁, ↓reduceIte]
          exact integral_canMeasure_eq (M_kb.suffix τ₁) hf _
        · simp [Set.indicator, hτ₁]
      rw [heq]
      exact hint_m
    have hR_eq_fn : (fun τ₁ : Transcript d k.1 =>
        (A_k k.1 hk).indicator (fun τ₁ => ∫ τ', Φ (inp_k k.1 hk τ₁) τ' ∂canMeasure (sub (inp_k k.1 hk τ₁)) f) τ₁) =
        fun τ₁ => (A_k k.1 hk).indicator (fun τ₁ => ∫ τ', Φ (inp_k k.1 hk τ₁) τ' ∂canMeasure (M_kb.suffix τ₁) f) τ₁ := by
      funext τ₁
      by_cases hτ₁ : τ₁ ∈ A_k k.1 hk
      · simp only [Set.indicator, hτ₁, ↓reduceIte, hsub_eq τ₁ hτ₁]
      · simp [Set.indicator, hτ₁]
    have hR_meas : Measurable (fun τ₁ : Transcript d k.1 =>
        (A_k k.1 hk).indicator (fun τ₁ => ∫ τ', Φ (inp_k k.1 hk τ₁) τ' ∂canMeasure (sub (inp_k k.1 hk τ₁)) f) τ₁) :=
      hR_eq_fn ▸ hR_meas_sub
    have hL_map := MeasureTheory.integral_map (μ := canMeasure M f)
      (measurable_takeTranscript (k.1 + B) hk).aemeasurable hL_meas.aestronglyMeasurable
    have hR_map := MeasureTheory.integral_map (μ := canMeasure M f)
      (measurable_takeTranscript k.1 (by omega)).aemeasurable hR_meas.aestronglyMeasurable
    rw [htake_kb] at hL_map
    rw [htake_k] at hR_map
    change ∫ τ, (fun τ' : Transcript d (k.1 + B) =>
        (A_k k.1 hk).indicator (fun τ₁ => Φ (inp_k k.1 hk τ₁) (suffixTranscript k.1 B τ'))
          (prefixTranscript k.1 B τ')) (takeTranscript (k.1 + B) hk τ) ∂canMeasure M f =
      ∫ τ, (fun τ₁ : Transcript d k.1 =>
        (A_k k.1 hk).indicator (fun τ₁ => ∫ τ', Φ (inp_k k.1 hk τ₁) τ' ∂canMeasure (sub (inp_k k.1 hk τ₁)) f) τ₁)
        (takeTranscript k.1 (by omega) τ) ∂canMeasure M f
    rw [← hL_map, ← hR_map]
    have hsp := integral_canMeasure_split M_kb hf
      (Φ := fun τ₁ τ₂ => (A_k k.1 hk).indicator (fun τ₁ => Φ (inp_k k.1 hk τ₁) τ₂) τ₁)
      (by
        have heq : Function.uncurry (fun τ₁ τ₂ => (A_k k.1 hk).indicator (fun τ₁ => Φ (inp_k k.1 hk τ₁) τ₂) τ₁) =
            fun p => if p.1 ∈ A_k k.1 hk then Φ (inp_k k.1 hk p.1) p.2 else 0 := by
          funext p; dsimp [Function.uncurry]; by_cases h : p.1 ∈ A_k k.1 hk <;> simp [Set.indicator, h]
        rw [heq]
        exact Measurable.ite (measurable_fst (hA_meas k.1 hk))
          (hΦ_meas.comp (((hinp_meas k.1 hk).comp measurable_fst).prodMk measurable_snd))
          measurable_const)
      (C := max C 0) (fun τ₁ τ₂ => by
        by_cases hτ₁ : τ₁ ∈ A_k k.1 hk
        · simp only [Set.indicator, hτ₁, ↓reduceIte]; exact le_trans (hΦ_bd _ _) (le_max_left _ _)
        · simp [Set.indicator, hτ₁])
    rw [hsp]
    have htake_eq : M_kb.take k.1 (Nat.le_add_right _ _) = M.take k.1 (by omega) := rfl
    rw [htake_eq]
    refine integral_congr_ae (Filter.Eventually.of_forall fun τ₁ => ?_)
    by_cases hτ₁ : τ₁ ∈ A_k k.1 hk
    · simp only [Set.indicator, hτ₁, ↓reduceIte, hsub_eq τ₁ hτ₁]
    · simp [Set.indicator, hτ₁]
  · rfl

end StoppingRestart

section ScalarOracleBridge

open Classical in
/-- Binarize scalar observation `z` using independent uniform post-coin `u ~ Uniform[0, 1]`. -/
noncomputable def binBit (z u : ℝ) : Bool := decide (u ≤ z)

lemma measurable_binBit : Measurable (fun p : ℝ × ℝ => binBit p.1 p.2) := by
  classical
  have hle : MeasurableSet {p : ℝ × ℝ | p.2 ≤ p.1} :=
    (isClosed_le continuous_snd continuous_fst).measurableSet
  have heq : (fun p : ℝ × ℝ => binBit p.1 p.2) = fun p => if p.2 ≤ p.1 then true else false := by
    funext p; unfold binBit; by_cases h : p.2 ≤ p.1 <;> simp [h]
  rw [heq]
  exact Measurable.ite hle measurable_const measurable_const

lemma integral_unif01_binBit {z : ℝ} (hz0 : 0 ≤ z) (hz1 : z ≤ 1) :
    ∫ u, (if binBit z u then (1 : ℝ) else 0) ∂unif01 = z := by
  have heq : (fun u : ℝ => if binBit z u then (1 : ℝ) else 0) =
      (Iic z).indicator (fun _ => (1 : ℝ)) := by
    funext u
    unfold binBit
    by_cases h : u ≤ z <;> simp [Set.indicator, Set.mem_Iic, h]
  rw [heq, integral_indicator_const (1 : ℝ) measurableSet_Iic, smul_eq_mul, mul_one]
  unfold unif01 Measure.real
  rw [Measure.restrict_apply measurableSet_Iic]
  have hinter : Iic z ∩ Icc (0 : ℝ) 1 = Icc 0 z := by
    ext x; simp only [mem_inter_iff, mem_Iic, mem_Icc]; constructor
    · intro ⟨h1, h2, _⟩; exact ⟨h2, h1⟩
    · intro ⟨h1, h2⟩; exact ⟨h2, h1, le_trans h2 hz1⟩
  rw [hinter, Real.volume_Icc, sub_zero, ENNReal.toReal_ofReal hz0]

/-- Compile any `BinarizedMachine d T` into a `StepPolicy d T` (using `PreCoin := StepCoin d`,
`PostCoin := ℝ`, `postLaw := unif01`, and binarization `u_i ≤ z_i`). -/
noncomputable def BinarizedMachine.toStepPolicy {d T : ℕ} (M : BinarizedMachine d T) :
    StepPolicy d T where
  PreCoin _ := StepCoin d
  measPre _ := inferInstance
  preLaw _ := stepCoinLaw d
  preIsProb _ := inferInstance
  PostCoin _ := ℝ
  measPost _ := inferInstance
  postLaw _ := unif01
  postIsProb _ := inferInstance
  stepChoose t h c := M.choose t (fun i => ((h i).1, binBit (h i).2.1 (h i).2.2)) c
  stepChoose_mem t h c := M.choose_mem t _ c
  stepChoose_measurable t := by
    have hmap : Measurable (fun p : (Fin t.1 → StepCoin d × ℝ × ℝ) × StepCoin d =>
        ((fun i : Fin t.1 => ((p.1 i).1, binBit (p.1 i).2.1 (p.1 i).2.2)), p.2)) := by
      refine (measurable_pi_iff.mpr fun i => ?_).prodMk measurable_snd
      exact (measurable_fst.comp ((measurable_pi_apply i).comp measurable_fst)).prodMk
        (measurable_binBit.comp (measurable_snd.comp ((measurable_pi_apply i).comp measurable_fst)))
    exact (M.choose_measurable t).comp hmap

/-- The binarized transcript realized by a `ScalarOracleRun M.toStepPolicy f`. -/
noncomputable def runTranscript {d T : ℕ} (M : BinarizedMachine d T)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (run : ScalarOracleRun M.toStepPolicy f)
    (ω : run.Ω) : Transcript d T :=
  fun t => (run.preCoin t ω, binBit (run.obs t ω) (run.postCoin t ω))

lemma measurable_runTranscript {d T : ℕ} (M : BinarizedMachine d T)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (run : ScalarOracleRun M.toStepPolicy f) :
    letI := run.measΩ
    Measurable (runTranscript M run) := by
  let _ := run.measΩ
  refine measurable_pi_iff.mpr fun t => ?_
  exact ((run.preCoin_meas t).mono (run.filt_le t) le_rfl).prodMk
    (measurable_binBit.comp ((run.obs_meas t).prodMk (run.postCoin_meas t)))

lemma stepAction_toStepPolicy_eq {d T : ℕ} (M : BinarizedMachine d T)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (run : ScalarOracleRun M.toStepPolicy f)
    (ω : run.Ω) (t : Fin T) :
    stepAction M.toStepPolicy (fun s => run.preCoin s ω) (fun s => run.postCoin s ω)
        (fun s => run.obs s ω) t =
      machineAction M (runTranscript M run ω) t := rfl

private lemma isProb_map_of_aem {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    {μ : Measure α} [IsProbabilityMeasure μ] {g : α → β} (hg : AEMeasurable g μ) :
    IsProbabilityMeasure (μ.map g) :=
  ⟨by rw [Measure.map_apply_of_aemeasurable hg MeasurableSet.univ, Set.preimage_univ, measure_univ]⟩

/-- Core induction: for every prefix length `k ≤ T` and every bounded measurable `g : Transcript d k → ℝ`,
the expectation under ANY `ScalarOracleRun M.toStepPolicy f` equals the expectation under
`canMeasure (M.take k hk) f`! -/
theorem integral_runTranscript_prefix_eq_canMeasure {d T : ℕ} (M : BinarizedMachine d T)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (run : ScalarOracleRun M.toStepPolicy f) :
    ∀ (k : ℕ) (hk : k ≤ T) (g : Transcript d k → ℝ),
      Measurable g → (∃ C : ℝ, ∀ τ, |g τ| ≤ C) →
      letI := run.measΩ
      ∫ ω, g (takeTranscript k hk (runTranscript M run ω)) ∂run.P =
        ∫ τ, g τ ∂canMeasure (M.take k hk) f := by
  let _ := run.measΩ
  let _ := M.toStepPolicy.measPre
  let _ := M.toStepPolicy.measPost
  have : IsProbabilityMeasure run.P := run.isProb
  intro k
  induction k with
  | zero =>
      intro hk g _ _
      have : IsProbabilityMeasure (canMeasure (M.take 0 hk) f) :=
        isProbabilityMeasure_canMeasure (M.take 0 hk) hf
      have hconst : ∀ τ : Transcript d 0, g τ = g Fin.elim0 := fun τ =>
        congrArg g (funext fun i => Fin.elim0 i)
      simp_rw [hconst]
      rw [integral_const, probReal_univ, one_smul, integral_const, probReal_univ, one_smul]
  | succ k ih =>
      intro hk g hg_meas ⟨C, hg_bd⟩
      have hk_le : k ≤ T := Nat.le_of_succ_le hk
      let tk : Fin T := ⟨k, hk⟩
      let h : Transcript d k → StepCoin d → Bool → ℝ := fun τ₁ c b =>
        g (appendTranscript τ₁ (fun _ : Fin 1 => (c, b)))
      have hh_meas : ∀ b : Bool, Measurable (fun p : Transcript d k × StepCoin d => h p.1 p.2 b) :=
        fun b => hg_meas.comp ((measurable_appendTranscript k 1).comp
          (measurable_fst.prodMk (measurable_pi_iff.mpr fun _ => measurable_snd.prodMk measurable_const)))
      have hg_split : ∀ ω : run.Ω,
          g (takeTranscript (k + 1) hk (runTranscript M run ω)) =
            h (takeTranscript k hk_le (runTranscript M run ω)) (run.preCoin tk ω) true *
              (if binBit (run.obs tk ω) (run.postCoin tk ω) then (1 : ℝ) else 0) +
            h (takeTranscript k hk_le (runTranscript M run ω)) (run.preCoin tk ω) false *
              (1 - if binBit (run.obs tk ω) (run.postCoin tk ω) then (1 : ℝ) else 0) := by
        intro ω
        have hτ : takeTranscript (k + 1) hk (runTranscript M run ω) =
            appendTranscript (takeTranscript k hk_le (runTranscript M run ω))
              (fun _ : Fin 1 => (run.preCoin tk ω, binBit (run.obs tk ω) (run.postCoin tk ω))) := by
          funext i
          dsimp [takeTranscript, appendTranscript]
          split_ifs with hi
          · rfl
          · have hik : (⟨i.1, Nat.lt_of_lt_of_le i.2 hk⟩ : Fin T) = tk := by ext; dsimp [tk]; omega
            dsimp [runTranscript]; rw [hik]
        rw [hτ]
        cases hb : binBit (run.obs tk ω) (run.postCoin tk ω) <;> simp [h]
      have hprev_filt : @Measurable run.Ω (Transcript d k) (run.filt tk) inferInstance
          (fun ω => takeTranscript k hk_le (runTranscript M run ω)) := by
        refine @measurable_pi_iff _ _ _ (run.filt tk) _ _ |>.mpr fun i => ?_
        let ti : Fin T := ⟨i.1, Nat.lt_trans i.2 hk⟩
        have hti_lt : ti.1 + 1 ≤ tk.1 := i.2
        have hti_next : ti.1 + 1 < T := Nat.lt_of_le_of_lt hti_lt tk.2
        have hm_le : run.filt ⟨ti.1 + 1, hti_next⟩ ≤ run.filt tk :=
          run.filt_mono (Fin.mk_le_mk.mpr hti_lt)
        have hc_m : @Measurable run.Ω (StepCoin d) (run.filt tk) inferInstance (run.preCoin ti) :=
          (run.preCoin_meas ti).mono (run.filt_mono (Fin.mk_le_mk.mpr (Nat.le_of_lt i.2))) le_rfl
        have hz_m : @Measurable run.Ω ℝ (run.filt tk) inferInstance (run.obs ti) :=
          (run.obs_meas_next ti hti_next).mono hm_le le_rfl
        have hu_m : @Measurable run.Ω ℝ (run.filt tk) inferInstance (run.postCoin ti) :=
          (run.postCoin_meas_next ti hti_next).mono hm_le le_rfl
        exact hc_m.prodMk (measurable_binBit.comp (hz_m.prodMk hu_m))
      let X_true : run.Ω → ℝ := fun ω =>
        h (takeTranscript k hk_le (runTranscript M run ω)) (run.preCoin tk ω) true
      let X_false : run.Ω → ℝ := fun ω =>
        h (takeTranscript k hk_le (runTranscript M run ω)) (run.preCoin tk ω) false
      have hX_filt : ∀ b : Bool, @Measurable run.Ω ℝ (run.filt tk) inferInstance
          (fun ω => h (takeTranscript k hk_le (runTranscript M run ω)) (run.preCoin tk ω) b) :=
        fun b => (hh_meas b).comp (hprev_filt.prodMk (run.preCoin_meas tk))
      have hX_meas : ∀ b : Bool, Measurable
          (fun ω => h (takeTranscript k hk_le (runTranscript M run ω)) (run.preCoin tk ω) b) :=
        fun b => (hX_filt b).mono (run.filt_le tk) le_rfl
      have hX_bd : ∀ b ω, |h (takeTranscript k hk_le (runTranscript M run ω)) (run.preCoin tk ω) b| ≤ C :=
        fun b ω => hg_bd _
      have hbb_meas : Measurable (fun ω : run.Ω =>
          if binBit (run.obs tk ω) (run.postCoin tk ω) then (1 : ℝ) else 0) :=
        Measurable.ite ((measurable_binBit.comp ((run.obs_meas tk).prodMk (run.postCoin_meas tk)))
          (measurableSet_singleton true)) measurable_const measurable_const
      have hbit_int : ∀ b : Bool,
          ∫ ω, h (takeTranscript k hk_le (runTranscript M run ω)) (run.preCoin tk ω) b *
              (if binBit (run.obs tk ω) (run.postCoin tk ω) then (1 : ℝ) else 0) ∂run.P =
          ∫ ω, h (takeTranscript k hk_le (runTranscript M run ω)) (run.preCoin tk ω) b *
              f (machineAction M (runTranscript M run ω) tk) ∂run.P := by
        intro b
        let X : run.Ω → ℝ := fun ω =>
          h (takeTranscript k hk_le (runTranscript M run ω)) (run.preCoin tk ω) b
        let U_tk : run.Ω → ℝ := run.postCoin tk
        have hU_meas : Measurable U_tk := run.postCoin_meas tk
        have hU_law : run.P.map U_tk = unif01 := run.postCoin_law tk
        have hXZ_le : MeasurableSpace.comap (fun ω => (X ω, run.obs tk ω)) inferInstance ≤
            run.filt tk ⊔ MeasurableSpace.comap (run.obs tk) inferInstance := by
          refine Measurable.comap_le ?_
          have h1 : @Measurable run.Ω ℝ (run.filt tk ⊔ MeasurableSpace.comap (run.obs tk) inferInstance) _ X :=
            (hX_filt b).mono le_sup_left le_rfl
          have h2 : @Measurable run.Ω ℝ (run.filt tk ⊔ MeasurableSpace.comap (run.obs tk) inferInstance) _
              (run.obs tk) :=
            (comap_measurable (run.obs tk)).mono le_sup_right le_rfl
          exact h1.prodMk h2
        have hindep : IndepFun U_tk (fun ω => (X ω, run.obs tk ω)) run.P := by
          rw [IndepFun_iff_Indep]
          exact indep_of_indep_of_le_right (run.postCoin_indep tk) hXZ_le
        have hpair_law : run.P.map (fun ω => (U_tk ω, (X ω, run.obs tk ω))) =
            unif01.prod (run.P.map (fun ω => (X ω, run.obs tk ω))) := by
          have h1 := (indepFun_iff_map_prod_eq_prod_map_map hU_meas.aemeasurable
            ((hX_meas b).prodMk (run.obs_meas tk)).aemeasurable).mp hindep
          rw [h1, hU_law]
        let Φ : ℝ × (ℝ × ℝ) → ℝ := fun p => p.2.1 * (if binBit p.2.2 p.1 then (1 : ℝ) else 0)
        have hΦ_meas : Measurable Φ :=
          (measurable_fst.comp measurable_snd).mul
            (Measurable.ite
              ((measurable_binBit.comp ((measurable_snd.comp measurable_snd).prodMk measurable_fst))
                (measurableSet_singleton true))
              measurable_const measurable_const)
        have hstepA : ∫ ω, X ω * (if binBit (run.obs tk ω) (U_tk ω) then (1 : ℝ) else 0) ∂run.P =
            ∫ ω, X ω * run.obs tk ω ∂run.P := by
          have hmap_lhs := MeasureTheory.integral_map (μ := run.P)
            (hU_meas.prodMk ((hX_meas b).prodMk (run.obs_meas tk))).aemeasurable
            hΦ_meas.aestronglyMeasurable
          rw [hpair_law] at hmap_lhs
          change ∫ ω, Φ (U_tk ω, (X ω, run.obs tk ω)) ∂run.P = _
          rw [← hmap_lhs]
          have : IsProbabilityMeasure (run.P.map (fun ω => (X ω, run.obs tk ω))) :=
            isProb_map_of_aem ((hX_meas b).prodMk (run.obs_meas tk)).aemeasurable
          have hΦ_int : Integrable Φ (unif01.prod (run.P.map (fun ω => (X ω, run.obs tk ω)))) := by
            have hbound_ae : ∀ᵐ q ∂(run.P.map (fun ω => (X ω, run.obs tk ω))), |q.1| ≤ C :=
              (ae_map_iff ((hX_meas b).prodMk (run.obs_meas tk)).aemeasurable
                (isClosed_le (continuous_abs.comp continuous_fst) continuous_const).measurableSet).mpr
                (Filter.Eventually.of_forall fun ω => hX_bd b ω)
            have hbound_prod : ∀ᵐ p ∂(unif01.prod (run.P.map (fun ω => (X ω, run.obs tk ω)))),
                ‖Φ p‖ ≤ max C 0 := by
              have hmp2 := MeasureTheory.measurePreserving_snd (μ := unif01)
                (ν := run.P.map (fun ω => (X ω, run.obs tk ω)))
              filter_upwards [hmp2.quasiMeasurePreserving.ae hbound_ae] with p hp
              rw [Real.norm_eq_abs, abs_mul]
              cases hbb : binBit p.2.2 p.1
              · simp
              · simp [le_trans hp (le_max_left _ _)]
            exact Integrable.of_bound hΦ_meas.aestronglyMeasurable (max C 0) hbound_prod
          rw [MeasureTheory.integral_prod_symm Φ hΦ_int]
          have hmap_rhs := MeasureTheory.integral_map (μ := run.P)
            ((hX_meas b).prodMk (run.obs_meas tk)).aemeasurable
            (measurable_fst.mul measurable_snd).aestronglyMeasurable
          have hae_z : ∀ᵐ q ∂(run.P.map (fun ω => (X ω, run.obs tk ω))), 0 ≤ q.2 ∧ q.2 ≤ 1 :=
            (ae_map_iff ((hX_meas b).prodMk (run.obs_meas tk)).aemeasurable
              (((isClosed_le continuous_const continuous_snd).inter
                (isClosed_le continuous_snd continuous_const)).measurableSet)).mpr
              (Filter.Eventually.of_forall fun ω => run.obs_range tk ω)
          have hinner_eq : (fun q : ℝ × ℝ => ∫ u, Φ (u, q) ∂unif01) =ᵐ[run.P.map (fun ω => (X ω, run.obs tk ω))]
              fun q => q.1 * q.2 := by
            filter_upwards [hae_z] with q ⟨hq0, hq1⟩
            dsimp [Φ]
            rw [integral_const_mul, integral_unif01_binBit hq0 hq1]
          rw [integral_congr_ae hinner_eq]
          exact hmap_rhs
        rw [hstepA]
        have hobs_int : Integrable (run.obs tk) run.P :=
          Integrable.of_bound (run.obs_meas tk).aestronglyMeasurable 1
            (Filter.Eventually.of_forall fun ω => by
              rw [Real.norm_eq_abs, abs_of_nonneg (run.obs_range tk ω).1]; exact (run.obs_range tk ω).2)
        have hXobs_int : Integrable (fun ω => X ω * run.obs tk ω) run.P :=
          Integrable.of_bound ((hX_meas b).mul (run.obs_meas tk)).aestronglyMeasurable (max C 0)
            (Filter.Eventually.of_forall fun ω => by
              rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (run.obs_range tk ω).1]
              exact le_trans (mul_le_mul (hX_bd b ω) (run.obs_range tk ω).2 (run.obs_range tk ω).1
                (le_trans (abs_nonneg _) (hX_bd b ω))) (by linarith [le_max_left C 0]))
        have hpull := condExp_mul_of_stronglyMeasurable_left (m := run.filt tk) (μ := run.P)
          (hX_filt b).stronglyMeasurable hXobs_int hobs_int
        have hae : run.P[X * run.obs tk | run.filt tk] =ᵐ[run.P]
            fun ω => X ω * f (machineAction M (runTranscript M run ω) tk) := by
          filter_upwards [hpull, run.obs_condExp tk] with ω h1 h2
          simp only [Pi.mul_apply] at h1 ⊢
          rw [h1, h2, stepAction_toStepPolicy_eq]
        have hint_ce := integral_condExp (m := run.filt tk) (μ := run.P) (run.filt_le tk) (f := X * run.obs tk)
        change ∫ ω, (X * run.obs tk) ω ∂run.P = _
        rw [← hint_ce, integral_congr_ae hae]
      have hint_T : Integrable (fun ω => X_true ω *
          (if binBit (run.obs tk ω) (run.postCoin tk ω) then (1 : ℝ) else 0)) run.P :=
        Integrable.of_bound ((hX_meas true).mul hbb_meas).aestronglyMeasurable (max C 0)
          (Filter.Eventually.of_forall fun ω => by
            rw [Real.norm_eq_abs, abs_mul]
            cases binBit (run.obs tk ω) (run.postCoin tk ω)
            · simp
            · simp only [↓reduceIte, abs_one, mul_one]; exact le_trans (hX_bd true ω) (le_max_left _ _))
      have hint_F : Integrable (fun ω => X_false ω *
          (1 - if binBit (run.obs tk ω) (run.postCoin tk ω) then (1 : ℝ) else 0)) run.P :=
        Integrable.of_bound ((hX_meas false).mul (measurable_const.sub hbb_meas)).aestronglyMeasurable
          (max C 0) (Filter.Eventually.of_forall fun ω => by
            rw [Real.norm_eq_abs, abs_mul]
            cases binBit (run.obs tk ω) (run.postCoin tk ω)
            · simp only [Bool.false_eq_true, ↓reduceIte, sub_zero, abs_one, mul_one]
              exact le_trans (hX_bd false ω) (le_max_left _ _)
            · simp)
      have hint_Xfalse : Integrable X_false run.P :=
        Integrable.of_bound (hX_meas false).aestronglyMeasurable (max C 0)
          (Filter.Eventually.of_forall fun ω => by
            rw [Real.norm_eq_abs]; exact le_trans (hX_bd false ω) (le_max_left _ _))
      have hint_Fb : Integrable (fun ω => X_false ω *
          (if binBit (run.obs tk ω) (run.postCoin tk ω) then (1 : ℝ) else 0)) run.P :=
        Integrable.of_bound ((hX_meas false).mul hbb_meas).aestronglyMeasurable (max C 0)
          (Filter.Eventually.of_forall fun ω => by
            rw [Real.norm_eq_abs, abs_mul]
            cases binBit (run.obs tk ω) (run.postCoin tk ω)
            · simp
            · simp only [↓reduceIte, abs_one, mul_one]; exact le_trans (hX_bd false ω) (le_max_left _ _))
      have hint_fT : Integrable (fun ω => X_true ω * f (machineAction M (runTranscript M run ω) tk)) run.P :=
        Integrable.of_bound ((hX_meas true).mul (hf.1.comp ((machineAction_measurable M tk).comp
          (measurable_runTranscript M run)))).aestronglyMeasurable (max C 0)
          (Filter.Eventually.of_forall fun ω => by
            rw [Real.norm_eq_abs, abs_mul]
            have hfbd := hf.2.2 _ (machineAction_mem M (runTranscript M run ω) tk)
            rw [abs_of_nonneg hfbd.1]
            have h1 := mul_le_mul_of_nonneg_left hfbd.2 (abs_nonneg (X_true ω))
            linarith [hX_bd true ω, le_max_left C 0])
      have hint_fF : Integrable (fun ω => X_false ω * (1 - f (machineAction M (runTranscript M run ω) tk))) run.P :=
        Integrable.of_bound ((hX_meas false).mul (measurable_const.sub (hf.1.comp
          ((machineAction_measurable M tk).comp (measurable_runTranscript M run))))).aestronglyMeasurable
          (max C 0) (Filter.Eventually.of_forall fun ω => by
            rw [Real.norm_eq_abs, abs_mul]
            have hfbd := hf.2.2 _ (machineAction_mem M (runTranscript M run ω) tk)
            rw [abs_of_nonneg (show 0 ≤ 1 - f (machineAction M (runTranscript M run ω) tk) by linarith)]
            have h1 := mul_le_mul_of_nonneg_left (show 1 - f (machineAction M (runTranscript M run ω) tk) ≤ 1 by linarith)
              (abs_nonneg (X_false ω))
            linarith [hX_bd false ω, le_max_left C 0])
      have hcomb : ∫ ω, g (takeTranscript (k + 1) hk (runTranscript M run ω)) ∂run.P =
          ∫ ω, (X_true ω * f (machineAction M (runTranscript M run ω) tk) +
            X_false ω * (1 - f (machineAction M (runTranscript M run ω) tk))) ∂run.P := by
        simp_rw [hg_split]
        rw [integral_add hint_T hint_F]
        have hF_rew : (fun ω => X_false ω * (1 - if binBit (run.obs tk ω) (run.postCoin tk ω) then (1 : ℝ) else 0)) =
            fun ω => X_false ω - X_false ω * (if binBit (run.obs tk ω) (run.postCoin tk ω) then (1 : ℝ) else 0) := by
          funext ω; ring
        have hF_rew2 : (fun ω => X_false ω * (1 - f (machineAction M (runTranscript M run ω) tk))) =
            fun ω => X_false ω - X_false ω * f (machineAction M (runTranscript M run ω) tk) := by
          funext ω; ring
        have hint_fF2 : Integrable (fun ω => X_false ω * f (machineAction M (runTranscript M run ω) tk)) run.P :=
          Integrable.of_bound ((hX_meas false).mul (hf.1.comp ((machineAction_measurable M tk).comp
            (measurable_runTranscript M run)))).aestronglyMeasurable (max C 0)
            (Filter.Eventually.of_forall fun ω => by
              rw [Real.norm_eq_abs, abs_mul]
              have hfbd := hf.2.2 _ (machineAction_mem M (runTranscript M run ω) tk)
              rw [abs_of_nonneg hfbd.1]
              have h1 := mul_le_mul_of_nonneg_left hfbd.2 (abs_nonneg (X_false ω))
              linarith [hX_bd false ω, le_max_left C 0])
        rw [hF_rew, integral_sub hint_Xfalse hint_Fb, hbit_int true, hbit_int false,
          ← integral_sub hint_Xfalse hint_fF2, ← hF_rew2, ← integral_add hint_fT hint_fF]
      rw [hcomb]
      let Ψ : Transcript d k × StepCoin d → ℝ := fun p =>
        h p.1 p.2 true * f (M.choose tk p.1 p.2) + h p.1 p.2 false * (1 - f (M.choose tk p.1 p.2))
      have hΨ_meas : Measurable Ψ :=
        ((hh_meas true).mul (hf.1.comp (M.choose_measurable tk))).add
          ((hh_meas false).mul (measurable_const.sub (hf.1.comp (M.choose_measurable tk))))
      have hΨ_bd : ∀ p, |Ψ p| ≤ 2 * max C 0 := fun p => by
        dsimp [Ψ]
        have hfbd := hf.2.2 _ (M.choose_mem tk p.1 p.2)
        have h1 : |h p.1 p.2 true * f (M.choose tk p.1 p.2)| ≤ max C 0 := by
          rw [abs_mul, abs_of_nonneg hfbd.1]
          have hm := mul_le_mul_of_nonneg_left hfbd.2 (abs_nonneg (h p.1 p.2 true))
          have hbd := hg_bd (appendTranscript p.1 (fun _ : Fin 1 => (p.2, true)))
          linarith [le_max_left C 0]
        have h2 : |h p.1 p.2 false * (1 - f (M.choose tk p.1 p.2))| ≤ max C 0 := by
          rw [abs_mul, abs_of_nonneg (show 0 ≤ 1 - f (M.choose tk p.1 p.2) by linarith)]
          have hm := mul_le_mul_of_nonneg_left (show 1 - f (M.choose tk p.1 p.2) ≤ 1 by linarith)
            (abs_nonneg (h p.1 p.2 false))
          have hbd := hg_bd (appendTranscript p.1 (fun _ : Fin 1 => (p.2, false)))
          linarith [le_max_left C 0]
        linarith [abs_add_le (h p.1 p.2 true * f (M.choose tk p.1 p.2))
          (h p.1 p.2 false * (1 - f (M.choose tk p.1 p.2)))]
      have hprev_meas : Measurable (fun ω => takeTranscript k hk_le (runTranscript M run ω)) :=
        (measurable_takeTranscript k hk_le).comp (measurable_runTranscript M run)
      let C_tk : run.Ω → StepCoin d := run.preCoin tk
      have hC_meas : Measurable C_tk := (run.preCoin_meas tk).mono (run.filt_le tk) le_rfl
      have hC_law : run.P.map C_tk = stepCoinLaw d := run.preCoin_law tk
      have hcoin_indep : IndepFun C_tk (fun ω => takeTranscript k hk_le (runTranscript M run ω)) run.P := by
        cases k with
        | zero =>
            rw [IndepFun_iff_Indep]
            have htriv : MeasurableSpace.comap (fun ω : run.Ω => takeTranscript 0 hk_le (runTranscript M run ω)) inferInstance = ⊥ := by
              have hconst : (fun ω : run.Ω => takeTranscript 0 hk_le (runTranscript M run ω)) = fun _ => Fin.elim0 :=
                funext fun _ => funext fun i => Fin.elim0 i
              rw [hconst]
              exact MeasurableSpace.comap_const _
            rw [htriv]
            exact indep_bot_right _
        | succ m =>
            rw [IndepFun_iff_Indep]
            let prev : Fin T := ⟨m, Nat.lt_of_lt_of_le (Nat.lt_succ_self m) hk_le⟩
            have htk_pos : 0 < tk.1 := Nat.succ_pos m
            let m_sup : MeasurableSpace run.Ω :=
              run.filt prev ⊔ MeasurableSpace.comap (run.obs prev) inferInstance ⊔
                MeasurableSpace.comap (run.postCoin prev) inferInstance
            have hsub : MeasurableSpace.comap (fun ω : run.Ω => takeTranscript (m + 1) hk_le (runTranscript M run ω)) inferInstance ≤
                m_sup := by
              refine Measurable.comap_le ?_
              refine @measurable_pi_iff run.Ω (Fin (m + 1)) (fun _ => StepCoin d × Bool) m_sup _ _ |>.mpr fun i => ?_
              by_cases hi : i.1 < m
              · let ti : Fin T := ⟨i.1, Nat.lt_trans i.2 hk⟩
                have hti_next : ti.1 + 1 < T := Nat.lt_of_le_of_lt hi prev.2
                have hm_le : run.filt ⟨ti.1 + 1, hti_next⟩ ≤ run.filt prev :=
                  run.filt_mono (Fin.mk_le_mk.mpr hi)
                have hc_m : @Measurable run.Ω (StepCoin d) m_sup _ (run.preCoin ti) :=
                  (run.preCoin_meas ti).mono
                    (le_trans (run.filt_mono (Fin.mk_le_mk.mpr (Nat.le_of_lt hi)))
                      (le_trans le_sup_left le_sup_left)) le_rfl
                have hz_m : @Measurable run.Ω ℝ m_sup _ (run.obs ti) :=
                  (run.obs_meas_next ti hti_next).mono
                    (le_trans hm_le (le_trans le_sup_left le_sup_left)) le_rfl
                have hu_m : @Measurable run.Ω ℝ m_sup _ (run.postCoin ti) :=
                  (run.postCoin_meas_next ti hti_next).mono
                    (le_trans hm_le (le_trans le_sup_left le_sup_left)) le_rfl
                exact hc_m.prodMk (measurable_binBit.comp (hz_m.prodMk hu_m))
              · have him : i.1 = m := by omega
                have hti_eq : (⟨i.1, Nat.lt_trans i.2 hk⟩ : Fin T) = prev := by ext; exact him
                have hc_m : @Measurable run.Ω (StepCoin d)
                    (run.filt prev ⊔ MeasurableSpace.comap (run.obs prev) inferInstance ⊔
                      MeasurableSpace.comap (run.postCoin prev) inferInstance) _
                    (run.preCoin ⟨i.1, Nat.lt_trans i.2 hk⟩) := by
                  rw [hti_eq]
                  exact (run.preCoin_meas prev).mono (le_trans le_sup_left le_sup_left) le_rfl
                have hz_m : @Measurable run.Ω ℝ
                    (run.filt prev ⊔ MeasurableSpace.comap (run.obs prev) inferInstance ⊔
                      MeasurableSpace.comap (run.postCoin prev) inferInstance) _
                    (run.obs ⟨i.1, Nat.lt_trans i.2 hk⟩) := by
                  rw [hti_eq]
                  exact (comap_measurable (run.obs prev)).mono (le_trans le_sup_right le_sup_left) le_rfl
                have hu_m : @Measurable run.Ω ℝ
                    (run.filt prev ⊔ MeasurableSpace.comap (run.obs prev) inferInstance ⊔
                      MeasurableSpace.comap (run.postCoin prev) inferInstance) _
                    (run.postCoin ⟨i.1, Nat.lt_trans i.2 hk⟩) := by
                  rw [hti_eq]
                  exact (comap_measurable (run.postCoin prev)).mono le_sup_right le_rfl
                exact hc_m.prodMk (measurable_binBit.comp (hz_m.prodMk hu_m))
            exact indep_of_indep_of_le_right (run.preCoin_indep tk htk_pos) hsub
      have hpair_law : run.P.map (fun ω => (takeTranscript k hk_le (runTranscript M run ω), C_tk ω)) =
          (run.P.map (fun ω => takeTranscript k hk_le (runTranscript M run ω))).prod (stepCoinLaw d) := by
        have h1 := (indepFun_iff_map_prod_eq_prod_map_map hprev_meas.aemeasurable
          hC_meas.aemeasurable).mp hcoin_indep.symm
        rw [h1, hC_law]
      have hmap_Ψ := MeasureTheory.integral_map (μ := run.P)
        (hprev_meas.prodMk hC_meas).aemeasurable
        hΨ_meas.aestronglyMeasurable
      rw [hpair_law] at hmap_Ψ
      change ∫ ω, Ψ (takeTranscript k hk_le (runTranscript M run ω), C_tk ω) ∂run.P = _
      rw [← hmap_Ψ]
      have : IsProbabilityMeasure (run.P.map (fun ω => takeTranscript k hk_le (runTranscript M run ω))) :=
        isProb_map_of_aem hprev_meas.aemeasurable
      have hΨ_int : Integrable Ψ
          ((run.P.map (fun ω => takeTranscript k hk_le (runTranscript M run ω))).prod (stepCoinLaw d)) :=
        Integrable.of_bound hΨ_meas.aestronglyMeasurable (2 * max C 0)
          (Filter.Eventually.of_forall fun p => by rw [Real.norm_eq_abs]; exact hΨ_bd p)
      rw [MeasureTheory.integral_prod Ψ hΨ_int]
      have hΨ_int_meas : Measurable (fun τ₁ : Transcript d k => ∫ c, Ψ (τ₁, c) ∂stepCoinLaw d) :=
        ((show Measurable (Function.uncurry fun τ₁ c => Ψ (τ₁, c)) from hΨ_meas).stronglyMeasurable.integral_prod_right
          (ν := stepCoinLaw d)).measurable
      have hmap_prev := MeasureTheory.integral_map (μ := run.P) hprev_meas.aemeasurable
        hΨ_int_meas.aestronglyMeasurable
      rw [hmap_prev]
      rw [ih hk_le (fun τ₁ => ∫ c, Ψ (τ₁, c) ∂stepCoinLaw d) hΨ_int_meas
        ⟨2 * max C 0, fun τ₁ => by
          calc |∫ c, Ψ (τ₁, c) ∂stepCoinLaw d|
              ≤ ∫ c, |Ψ (τ₁, c)| ∂stepCoinLaw d := abs_integral_le_integral_abs
            _ ≤ ∫ _c, (2 * max C 0) ∂stepCoinLaw d := integral_mono_of_nonneg
                (Filter.Eventually.of_forall fun _ => abs_nonneg _) (integrable_const _)
                (Filter.Eventually.of_forall fun c => hΨ_bd (τ₁, c))
            _ = 2 * max C 0 := by rw [integral_const, probReal_univ, one_smul]⟩]
      have hsp := integral_canMeasure_split (M.take (k + 1) hk) hf
        (Φ := fun τ₁ τ₂ => g (appendTranscript τ₁ τ₂))
        (hg_meas.comp (measurable_appendTranscript k 1))
        (C := C) (fun τ₁ τ₂ => hg_bd _)
      have hrew_g : (fun τ : Transcript d (k + 1) => g τ) =
          fun τ => g (appendTranscript (prefixTranscript k 1 τ) (suffixTranscript k 1 τ)) := by
        funext τ; exact congrArg g ((splitTranscript k 1).left_inv τ).symm
      rw [hrew_g, hsp]
      have htake_eq : (M.take (k + 1) hk).take k (Nat.le_add_right _ _) = M.take k hk_le := rfl
      rw [htake_eq]
      refine integral_congr_ae (Filter.Eventually.of_forall fun τ₁ => ?_)
      have h1 := integral_canMeasure_one ((M.take (k + 1) hk).suffix τ₁) hf
        (g := fun c b => h τ₁ c b)
        (hg_meas.comp ((measurable_appendTranscript k 1).comp
          (measurable_const.prodMk (measurable_pi_iff.mpr fun _ => measurable_id))))
        (C := C) (fun c b => hg_bd _)
      have hτ₂ : ∀ τ₂ : Transcript d 1, g (appendTranscript τ₁ τ₂) = h τ₁ (τ₂ 0).1 (τ₂ 0).2 :=
        fun τ₂ => congrArg g (congrArg (appendTranscript τ₁) (funext fun i => by fin_cases i; rfl))
      dsimp only
      simp_rw [hτ₂]
      rw [h1]
      refine integral_congr_ae (Filter.Eventually.of_forall fun c => ?_)
      have hch : ((M.take (k + 1) hk).suffix τ₁).choose 0 Fin.elim0 c = M.choose tk τ₁ c := by
        dsimp [BinarizedMachine.suffix, BinarizedMachine.take]
        congr 1
        funext i
        dsimp [appendTranscript]; simp
      dsimp only [Ψ]
      rw [hch]
      ring

/-- Exact law equivalence: under ANY `ScalarOracleRun M.toStepPolicy f`, the binarized transcript
has law `canMeasure M f`! -/
theorem map_runTranscript_eq_canMeasure {d T : ℕ} (M : BinarizedMachine d T)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (run : ScalarOracleRun M.toStepPolicy f) :
    letI := run.measΩ
    run.P.map (runTranscript M run) = canMeasure M f := by
  let _ := run.measΩ
  have : IsProbabilityMeasure run.P := run.isProb
  have : IsProbabilityMeasure (canMeasure M f) := isProbabilityMeasure_canMeasure M hf
  have : IsProbabilityMeasure (run.P.map (runTranscript M run)) :=
    isProb_map_of_aem (measurable_runTranscript M run).aemeasurable
  ext s hs
  rw [Measure.map_apply (measurable_runTranscript M run) hs]
  have h1 := integral_runTranscript_prefix_eq_canMeasure M hf run T le_rfl
    (s.indicator fun _ => (1 : ℝ)) (measurable_const.indicator hs)
    ⟨1, fun τ => by by_cases h : τ ∈ s <;> simp [h]⟩
  have htake_id : ∀ ω, takeTranscript T le_rfl (runTranscript M run ω) = runTranscript M run ω :=
    fun _ => rfl
  have hM_id : M.take T le_rfl = M := rfl
  simp_rw [htake_id] at h1
  rw [hM_id] at h1
  have hLHS : (run.P (runTranscript M run ⁻¹' s)).toReal =
      ∫ ω, s.indicator (fun _ => (1 : ℝ)) (runTranscript M run ω) ∂run.P := by
    have h := integral_indicator_const (μ := run.P) (1 : ℝ) ((measurable_runTranscript M run) hs)
    have h2 : (runTranscript M run ⁻¹' s).indicator (fun _ : run.Ω => (1 : ℝ)) =
        fun ω => s.indicator (fun _ => (1 : ℝ)) (runTranscript M run ω) := by
      funext ω; by_cases hmem : runTranscript M run ω ∈ s <;> simp [Set.indicator, hmem]
    rw [h2] at h
    simpa [Measure.real] using h.symm
  have hRHS : (canMeasure M f s).toReal =
      ∫ τ, s.indicator (fun _ => (1 : ℝ)) τ ∂canMeasure M f := by
    have h := integral_indicator_const (μ := canMeasure M f) (1 : ℝ) hs
    simpa [Measure.real] using h.symm
  have hreal : (run.P (runTranscript M run ⁻¹' s)).toReal = (canMeasure M f s).toReal := by
    rw [hLHS, hRHS, h1]
  exact (ENNReal.toReal_eq_toReal_iff' (measure_ne_top _ _) (measure_ne_top _ _)).mp hreal

/-- Exact pseudo-regret identity: `expectedPseudoRegret run` equals the canonical integral under
`canMeasure M f`. -/
theorem expectedPseudoRegret_eq_canMeasure {d T : ℕ} (M : BinarizedMachine d T)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (run : ScalarOracleRun M.toStepPolicy f) :
    expectedPseudoRegret run =
      ∫ τ, (∑ t : Fin T, (f (machineAction M τ t) - ⨅ x : UnitBall d, f x.1)) ∂canMeasure M f := by
  let _ := run.measΩ
  unfold expectedPseudoRegret
  simp_rw [stepAction_toStepPolicy_eq]
  have hmeas : Measurable (fun τ : Transcript d T =>
      ∑ t : Fin T, (f (machineAction M τ t) - ⨅ x : UnitBall d, f x.1)) :=
    Finset.measurable_sum Finset.univ fun t _ =>
      (hf.1.comp (machineAction_measurable M t)).sub measurable_const
  have hmap := MeasureTheory.integral_map (μ := run.P)
    (measurable_runTranscript M run).aemeasurable hmeas.aestronglyMeasurable
  rw [map_runTranscript_eq_canMeasure M hf run] at hmap
  exact hmap.symm

/-- Nonnegativity of per-step regret allows extending the internal kernel beyond horizon `T`
(Section 10: "For analysis we can extend the internal kernel beyond `T`; a full stage need not fit.
Nonnegative costs make truncation harmless."). -/
theorem expectedPseudoRegret_le_extended {d T N : ℕ} (hTN : T ≤ N)
    (M_ext : BinarizedMachine d N)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (run : ScalarOracleRun (M_ext.take T hTN).toStepPolicy f) :
    expectedPseudoRegret run ≤
      ∫ τ, (∑ t : Fin N, (f (machineAction M_ext τ t) - ⨅ x : UnitBall d, f x.1)) ∂canMeasure M_ext f := by
  rw [expectedPseudoRegret_eq_canMeasure (M_ext.take T hTN) hf run]
  have htake := canMeasure_map_take hTN M_ext hf
  have hmeas_T : Measurable (fun τ : Transcript d T =>
      ∑ t : Fin T, (f (machineAction (M_ext.take T hTN) τ t) - ⨅ x : UnitBall d, f x.1)) :=
    Finset.measurable_sum Finset.univ fun t _ =>
      (hf.1.comp (machineAction_measurable (M_ext.take T hTN) t)).sub measurable_const
  have hmap := MeasureTheory.integral_map (μ := canMeasure M_ext f)
    (measurable_takeTranscript T hTN).aemeasurable hmeas_T.aestronglyMeasurable
  rw [htake] at hmap
  rw [hmap]
  have hbdd : BddBelow (Set.range fun x : UnitBall d => f x.1) :=
    ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
  have hnn : ∀ (τ : Transcript d N) (t : Fin N),
      0 ≤ f (machineAction M_ext τ t) - ⨅ x : UnitBall d, f x.1 := fun τ t =>
    sub_nonneg.mpr (ciInf_le hbdd ⟨machineAction M_ext τ t, machineAction_mem M_ext τ t⟩)
  have hpt : ∀ τ : Transcript d N,
      (∑ t : Fin T, (f (machineAction (M_ext.take T hTN) (takeTranscript T hTN τ) t) - ⨅ x : UnitBall d, f x.1)) ≤
        ∑ t : Fin N, (f (machineAction M_ext τ t) - ⨅ x : UnitBall d, f x.1) := by
    intro τ
    let emb : Fin T ↪ Fin N := ⟨fun t => ⟨t.1, Nat.lt_of_lt_of_le t.2 hTN⟩, fun a b h =>
      Fin.ext (by simpa using congrArg Fin.val h)⟩
    have hrew : (∑ t : Fin T, (f (machineAction (M_ext.take T hTN) (takeTranscript T hTN τ) t) -
        ⨅ x : UnitBall d, f x.1)) =
      ∑ t ∈ Finset.univ.map emb, (f (machineAction M_ext τ t) - ⨅ x : UnitBall d, f x.1) := by
      rw [Finset.sum_map]
      exact Finset.sum_congr rfl fun t _ => rfl
    rw [hrew]
    exact Finset.sum_le_univ_sum_of_nonneg (hnn τ)
  have : IsProbabilityMeasure (canMeasure M_ext f) := isProbabilityMeasure_canMeasure M_ext hf
  have hinf_le1 : 0 ≤ ⨅ x : UnitBall d, f x.1 ∧ (⨅ x : UnitBall d, f x.1) ≤ 1 := by
    have : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
    exact ⟨le_ciInf fun x => (hf.2.2 x.1 x.2).1,
      le_trans (ciInf_le hbdd ⟨0, zero_mem_unitBall⟩) (hf.2.2 0 zero_mem_unitBall).2⟩
  have hint_L : Integrable (fun τ : Transcript d N =>
      ∑ t : Fin T, (f (machineAction (M_ext.take T hTN) (takeTranscript T hTN τ) t) -
        ⨅ x : UnitBall d, f x.1)) (canMeasure M_ext f) :=
    Integrable.of_bound (hmeas_T.comp (measurable_takeTranscript T hTN)).aestronglyMeasurable (T : ℝ)
      (Filter.Eventually.of_forall fun τ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (Finset.sum_nonneg fun t _ =>
          hnn τ ⟨t.1, Nat.lt_of_lt_of_le t.2 hTN⟩)]
        calc ∑ t : Fin T, (f (machineAction (M_ext.take T hTN) (takeTranscript T hTN τ) t) -
                ⨅ x : UnitBall d, f x.1)
            ≤ ∑ _t : Fin T, (1 : ℝ) := Finset.sum_le_sum fun t _ => by
              have hbd := hf.2.2 _ (machineAction_mem (M_ext.take T hTN) (takeTranscript T hTN τ) t)
              linarith [hinf_le1.1]
          _ = (T : ℝ) := by simp)
  have hint_R : Integrable (fun τ : Transcript d N =>
      ∑ t : Fin N, (f (machineAction M_ext τ t) - ⨅ x : UnitBall d, f x.1)) (canMeasure M_ext f) :=
    Integrable.of_bound (Finset.measurable_sum Finset.univ fun t _ =>
      (hf.1.comp (machineAction_measurable M_ext t)).sub measurable_const).aestronglyMeasurable (N : ℝ)
      (Filter.Eventually.of_forall fun τ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (Finset.sum_nonneg fun t _ => hnn τ t)]
        calc ∑ t : Fin N, (f (machineAction M_ext τ t) - ⨅ x : UnitBall d, f x.1)
            ≤ ∑ _t : Fin N, (1 : ℝ) := Finset.sum_le_sum fun t _ => by
              have hbd := hf.2.2 _ (machineAction_mem M_ext τ t)
              linarith [hinf_le1.1]
          _ = (N : ℝ) := by simp)
  exact integral_mono hint_L hint_R hpt

end ScalarOracleBridge

section Combinators

/-- Constant machine that plays a fixed point `x ∈ UnitBall d` for `N` rounds
(used for validation and final exploitation). -/
def constMachine {d : ℕ} (N : ℕ) (x : EuclideanSpace ℝ (Fin d)) (hx : x ∈ UnitBall d) :
    BinarizedMachine d N where
  choose _ _ _ := x
  choose_mem _ _ _ := hx
  choose_measurable _ := measurable_const

/-- Sequential composition: run `M₁` for `N₁` rounds, extract a measurable summary `out τ₁ : α`,
then run `M₂ (out τ₁)` for `N₂` rounds. -/
def seqMachine {d N₁ N₂ : ℕ} {α : Type*} [MeasurableSpace α]
    (M₁ : BinarizedMachine d N₁)
    (out : Transcript d N₁ → α) (hout : Measurable out)
    (M₂ : α → BinarizedMachine d N₂)
    (hM₂_meas : ∀ j : Fin N₂, Measurable (fun p : (α × Transcript d j.1) × StepCoin d =>
      (M₂ p.1.1).choose j p.1.2 p.2)) :
    BinarizedMachine d (N₁ + N₂) where
  choose t h c :=
    if ht : t.1 < N₁ then
      M₁.choose ⟨t.1, ht⟩ h c
    else
      let j : Fin N₂ := ⟨t.1 - N₁, by have := t.2; omega⟩
      let τ₁ : Transcript d N₁ := fun i => h ⟨i.1, by have := i.2; omega⟩
      let h₂ : Transcript d j.1 := fun i => h ⟨N₁ + i.1, by have := i.2; dsimp [j] at *; omega⟩
      (M₂ (out τ₁)).choose j h₂ c
  choose_mem t h c := by
    split_ifs with ht
    · exact M₁.choose_mem ⟨t.1, ht⟩ h c
    · exact (M₂ _).choose_mem _ _ c
  choose_measurable t := by
    by_cases ht : t.1 < N₁
    · simp only [ht, ↓reduceDIte]
      exact M₁.choose_measurable ⟨t.1, ht⟩
    · simp only [ht, ↓reduceDIte]
      let j : Fin N₂ := ⟨t.1 - N₁, by have := t.2; omega⟩
      have hτ₁ : Measurable (fun h : Transcript d t.1 =>
          (fun i : Fin N₁ => h ⟨i.1, by have := i.2; omega⟩ : Transcript d N₁)) :=
        measurable_pi_iff.mpr fun i => measurable_pi_apply (⟨i.1, by have := i.2; omega⟩ : Fin t.1)
      have hh₂ : Measurable (fun h : Transcript d t.1 =>
          (fun i : Fin j.1 => h ⟨N₁ + i.1, by have := i.2; dsimp [j] at *; omega⟩ : Transcript d j.1)) :=
        measurable_pi_iff.mpr fun i =>
          measurable_pi_apply (⟨N₁ + i.1, by have := i.2; dsimp [j] at *; omega⟩ : Fin t.1)
      have hmap : Measurable (fun p : Transcript d t.1 × StepCoin d =>
          ((out (fun i : Fin N₁ => p.1 ⟨i.1, by have := i.2; omega⟩),
            (fun i : Fin j.1 => p.1 ⟨N₁ + i.1, by have := i.2; dsimp [j] at *; omega⟩)), p.2)) :=
        (((hout.comp hτ₁).comp measurable_fst).prodMk (hh₂.comp measurable_fst)).prodMk measurable_snd
      exact (hM₂_meas j).comp hmap

lemma seqMachine_take {d N₁ N₂ : ℕ} {α : Type*} [MeasurableSpace α]
    (M₁ : BinarizedMachine d N₁)
    (out : Transcript d N₁ → α) (hout : Measurable out)
    (M₂ : α → BinarizedMachine d N₂)
    (hM₂_meas : ∀ j : Fin N₂, Measurable (fun p : (α × Transcript d j.1) × StepCoin d =>
      (M₂ p.1.1).choose j p.1.2 p.2)) :
    (seqMachine M₁ out hout M₂ hM₂_meas).take N₁ (Nat.le_add_right _ _) = M₁ := by
  cases M₁ with | mk ch1 mem1 meas1 =>
  dsimp [seqMachine, BinarizedMachine.take]
  congr
  funext t h c
  simp [t.2]

lemma seqMachine_suffix {d N₁ N₂ : ℕ} {α : Type*} [MeasurableSpace α]
    (M₁ : BinarizedMachine d N₁)
    (out : Transcript d N₁ → α) (hout : Measurable out)
    (M₂ : α → BinarizedMachine d N₂)
    (hM₂_meas : ∀ j : Fin N₂, Measurable (fun p : (α × Transcript d j.1) × StepCoin d =>
      (M₂ p.1.1).choose j p.1.2 p.2))
    (τ₁ : Transcript d N₁) :
    (seqMachine M₁ out hout M₂ hM₂_meas).suffix τ₁ = M₂ (out τ₁) := by
  cases h2 : M₂ (out τ₁) with | mk ch2 mem2 meas2 =>
  dsimp [seqMachine, BinarizedMachine.suffix]
  congr
  funext j h c
  have hnot : ¬(N₁ + j.1 < N₁) := by omega
  simp only [hnot, ↓reduceDIte]
  have hτ₁_eq : (fun i : Fin N₁ => appendTranscript τ₁ h ⟨i.1, by omega⟩) = τ₁ := by
    funext i; dsimp [appendTranscript]; simp [i.2]
  rw [hτ₁_eq]
  have hfun : ∀ (n m : ℕ) (hnm : n = m) (hn : n < N₂) (hm : m < N₂)
      (a : Transcript d n) (b : Transcript d m),
      (∀ i : Fin m, a ⟨i.1, hnm.symm ▸ i.2⟩ = b i) →
      (M₂ (out τ₁)).choose ⟨n, hn⟩ a c = (M₂ (out τ₁)).choose ⟨m, hm⟩ b c := by
    intro n m hnm hn hm a b hab
    subst hnm
    congr 1
    exact funext hab
  rw [hfun (N₁ + j.1 - N₁) j.1 (Nat.add_sub_cancel_left N₁ j.1) _ j.2 _ h (fun i => by
    dsimp [appendTranscript]
    have hge : ¬(N₁ + i.1 < N₁) := by omega
    simp only [hge, ↓reduceDIte]
    congr 1; ext; dsimp only; omega), h2]

/-- Markov state-machine builder: automatically compiles any measurable transition system on state `S`
into a `BinarizedMachine d N` for EVERY budget `N`, with exact Markov suffix law! -/
structure StateMachine (d : ℕ) (S : Type*) [MeasurableSpace S] where
  act : S → StepCoin d → EuclideanSpace ℝ (Fin d)
  act_mem : ∀ s c, act s c ∈ UnitBall d
  act_meas : Measurable (fun p : S × StepCoin d => act p.1 p.2)
  next : S → StepCoin d → Bool → S
  next_meas : Measurable (fun p : S × StepCoin d × Bool => next p.1 p.2.1 p.2.2)

/-- Fold `StateMachine.next` across a transcript of length `k` starting from state `s₀`. -/
def StateMachine.runState {d : ℕ} {S : Type*} [MeasurableSpace S]
    (sm : StateMachine d S) (s₀ : S) : ∀ {k : ℕ}, Transcript d k → S
  | 0, _ => s₀
  | k + 1, τ =>
      let prev := sm.runState s₀ (takeTranscript k (Nat.le_succ k) τ)
      sm.next prev (τ ⟨k, Nat.lt_succ_self k⟩).1 (τ ⟨k, Nat.lt_succ_self k⟩).2

lemma StateMachine.measurable_runState {d : ℕ} {S : Type*} [MeasurableSpace S]
    (sm : StateMachine d S) :
    ∀ (k : ℕ), Measurable (fun p : S × Transcript d k => sm.runState p.1 p.2)
  | 0 => measurable_fst
  | k + 1 => by
      have ih := sm.measurable_runState k
      have hprev : Measurable (fun p : S × Transcript d (k + 1) =>
          sm.runState p.1 (takeTranscript k (Nat.le_succ k) p.2)) :=
        ih.comp (measurable_fst.prodMk ((measurable_takeTranscript k (Nat.le_succ k)).comp measurable_snd))
      have hlast : Measurable (fun p : S × Transcript d (k + 1) => p.2 ⟨k, Nat.lt_succ_self k⟩) :=
        (measurable_pi_apply (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1))).comp measurable_snd
      exact sm.next_meas.comp (hprev.prodMk hlast)

lemma StateMachine.runState_append {d : ℕ} {S : Type*} [MeasurableSpace S]
    (sm : StateMachine d S) (s₀ : S) {N₁ : ℕ} (τ₁ : Transcript d N₁) :
    ∀ {N₂ : ℕ} (τ₂ : Transcript d N₂),
      sm.runState s₀ (appendTranscript τ₁ τ₂) = sm.runState (sm.runState s₀ τ₁) τ₂
  | 0, τ₂ => by
      have h : appendTranscript τ₁ τ₂ = τ₁ := by
        funext i; dsimp [appendTranscript]; simp
      rw [h]; rfl
  | k + 1, τ₂ => by
      dsimp [StateMachine.runState]
      have htake : takeTranscript (N₁ + k) (Nat.le_succ _) (appendTranscript τ₁ τ₂) =
          appendTranscript τ₁ (takeTranscript k (Nat.le_succ k) τ₂) := by
        funext i
        dsimp [takeTranscript, appendTranscript]
      have hlast : appendTranscript τ₁ τ₂ ⟨N₁ + k, Nat.lt_succ_self _⟩ =
          τ₂ ⟨k, Nat.lt_succ_self k⟩ := by
        dsimp [appendTranscript]
        have hge : ¬(N₁ + k < N₁) := by omega
        simp only [hge, ↓reduceDIte]
        congr 1; ext; exact Nat.add_sub_cancel_left N₁ k
      rw [htake, hlast, sm.runState_append s₀ τ₁ (takeTranscript k (Nat.le_succ k) τ₂)]

/-- Compile a `StateMachine d S` starting from `s₀` into a `BinarizedMachine d N`. -/
def StateMachine.toBinarizedMachine {d : ℕ} {S : Type*} [MeasurableSpace S]
    (sm : StateMachine d S) (s₀ : S) (N : ℕ) : BinarizedMachine d N where
  choose _ h c := sm.act (sm.runState s₀ h) c
  choose_mem _ _ c := sm.act_mem _ c
  choose_measurable t :=
    sm.act_meas.comp (((sm.measurable_runState t.1).comp (measurable_const.prodMk measurable_fst)).prodMk
      measurable_snd)

lemma StateMachine.toBinarizedMachine_take {d : ℕ} {S : Type*} [MeasurableSpace S]
    (sm : StateMachine d S) (s₀ : S) {N k : ℕ} (hk : k ≤ N) :
    (sm.toBinarizedMachine s₀ N).take k hk = sm.toBinarizedMachine s₀ k := rfl

lemma StateMachine.toBinarizedMachine_suffix {d : ℕ} {S : Type*} [MeasurableSpace S]
    (sm : StateMachine d S) (s₀ : S) (N₁ N₂ : ℕ) (τ₁ : Transcript d N₁) :
    (sm.toBinarizedMachine s₀ (N₁ + N₂)).suffix τ₁ =
      sm.toBinarizedMachine (sm.runState s₀ τ₁) N₂ := by
  dsimp [StateMachine.toBinarizedMachine, BinarizedMachine.suffix]
  congr
  funext j h c
  rw [sm.runState_append s₀ τ₁ h]

end Combinators

end ML2BCO
