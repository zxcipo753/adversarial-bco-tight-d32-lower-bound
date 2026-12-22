import ML2BCOLean.SpecGate

/-!
# Complete Axiom Audit for All 50 Exported Declarations

Run via `lake env lean ML2BCOLean/Audit.lean`.
Every declaration below (all 13 headline theorems, all 13 Spec-Gate headline bindings,
`specGate_eq_thm_main_law`, and all 23 `rfl` primitive unfolding gates) must depend
strictly on `{propext, Classical.choice, Quot.sound}` (or zero axioms for pure `rfl` gates).
-/

-- 13 Headline Theorems (ML2BCO)
#print axioms ML2BCO.thm_main_law
#print axioms ML2BCO.thm_main
#print axioms ML2BCO.thm_all
#print axioms ML2BCO.thm_transition
#print axioms ML2BCO.thm_fourth
#print axioms ML2BCO.thm_short
#print axioms ML2BCO.thm_short_restricted
#print axioms ML2BCO.thm_short_d3_order
#print axioms ML2BCO.thm_short_d3_little_o
#print axioms ML2BCO.thm_stoch_scalar_oracle
#print axioms ML2BCO.thm_stoch
#print axioms ML2BCO.cor_gap_d5
#print axioms ML2BCO.cor_gap_poly

-- 13 Headline Spec-Gate Bindings + Explicit `rfl` Type-Equality Gate
#print axioms ML2BCOSpecGate.specGate_thm_main_law
#print axioms ML2BCOSpecGate.specGate_eq_thm_main_law
#print axioms ML2BCOSpecGate.specGate_thm_main
#print axioms ML2BCOSpecGate.specGate_thm_all
#print axioms ML2BCOSpecGate.specGate_thm_transition
#print axioms ML2BCOSpecGate.specGate_thm_fourth
#print axioms ML2BCOSpecGate.specGate_thm_short
#print axioms ML2BCOSpecGate.specGate_thm_short_restricted
#print axioms ML2BCOSpecGate.specGate_thm_short_d3_order
#print axioms ML2BCOSpecGate.specGate_thm_short_d3_little_o
#print axioms ML2BCOSpecGate.specGate_thm_stoch_scalar_oracle
#print axioms ML2BCOSpecGate.specGate_thm_stoch
#print axioms ML2BCOSpecGate.specGate_cor_gap_d5
#print axioms ML2BCOSpecGate.specGate_cor_gap_poly

-- 23 Native `rfl` Primitive Unfolding Gates
#print axioms ML2BCOSpecGate.gate_def_UnitBall
#print axioms ML2BCOSpecGate.gate_def_IsConvexBoundedLoss
#print axioms ML2BCOSpecGate.gate_def_IsOneEighthLipschitz
#print axioms ML2BCOSpecGate.gate_def_HasCommonMinimizer
#print axioms ML2BCOSpecGate.gate_def_IsObliviousSeq
#print axioms ML2BCOSpecGate.gate_def_IsRestrictedObliviousSeq
#print axioms ML2BCOSpecGate.gate_def_staticRegret
#print axioms ML2BCOSpecGate.gate_def_expectedObliviousRegret
#print axioms ML2BCOSpecGate.gate_def_adversarialMinimax
#print axioms ML2BCOSpecGate.gate_def_adversarialMinimaxRestricted
#print axioms ML2BCOSpecGate.gate_def_IsRestrictedLossLaw
#print axioms ML2BCOSpecGate.gate_def_expectedStochasticRegret
#print axioms ML2BCOSpecGate.gate_def_stochasticMinimax
#print axioms ML2BCOSpecGate.gate_def_stochasticMinimaxRestricted
#print axioms ML2BCOSpecGate.gate_def_expectedPseudoRegret
#print axioms ML2BCOSpecGate.gate_def_playPrefix_zero
#print axioms ML2BCOSpecGate.gate_def_playPrefix_succ
#print axioms ML2BCOSpecGate.gate_def_playAction
#print axioms ML2BCOSpecGate.gate_def_playObs
#print axioms ML2BCOSpecGate.gate_def_histPrefix_zero
#print axioms ML2BCOSpecGate.gate_def_histPrefix_succ
#print axioms ML2BCOSpecGate.gate_def_histAction
#print axioms ML2BCOSpecGate.gate_def_stepAction
