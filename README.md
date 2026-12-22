# A Dimension Gap in Bandit Convex Optimization: Oblivious Losses with a Common Minimizer

**Qian Peng and Peiwei Wu** · Preprint, verification bundle, and Lean 4 formalization · Version `2.3.0` · December 22, 2026

Correspondence: Qian Peng, `qianpeng@student.unimelb.edu.au`

Concept DOI: `10.5281/zenodo.25394601` · Previous version `2.2.0`: `10.5281/zenodo.25438423`

The paper concerns expected static regret relative to the best single point in hindsight under one exact function evaluation per round for convex losses in $[0,1]$ on the Euclidean unit ball (and general convex bodies $\mathcal K$ with $B_2^d \subseteq \mathcal K \subseteq H B_2^d$). Section 1 states the horizon-dependent bounds (Theorems A and B). Sections 5 and 6 give the new multiscale hidden-graph lower bound and long-horizon upper bound. Section 2 isolates the explicit-constant estimates and the polynomial stochastic-versus-adversarial separation (Theorems 1–4 and Corollary 5) that also have quadruple-kernel Lean 4 formal proofs.

## Headline results in version `2.3.0`

- **Theorem A (Expected regret on the ball).** With $L_d=\log(2d)$, $\ell_d=\log(2+L_d)$, and $T_c=d^4/L_d^{2/3}$, oblivious minimax expected static regret $A_d(T)$ has exact order $\min\{T,\sqrt d\,T^{3/4}\}$ through $T_c$ (expanding the earlier $d^4/\log^2 d$ matching window). At $T=d^4$, the lower bound improves to $\Omega(d^{7/2}\ell_d^{1/3}/L_d^{1/6})$. At $T=\lceil d^{4+\eta}\rceil$ for fixed $\eta>0$, it exceeds $d^{3/2}\sqrt T$ by a growing factor of order $\sqrt\eta\,L_d^{1/3}/\ell_d^{1/6}$. On the upper side, $A_d(T)\lesssim\min\{T,\sqrt d\,T^{3/4},d^{3/2}\sqrt T\,(1+\log_+(T/d^4))\}$, and for i.i.d. bounded convex fields $S_d(T)\lesssim\min\{T,\sqrt d\,T^{3/4},d^{17/12}\sqrt T\,\log^s(2dT)\}$ against the realized comparator.
- **Theorem B (One distribution for all learners).** On any convex body $\mathcal K$ with $B_2^d\subseteq\mathcal K\subseteq H B_2^d$ ($H\ge 1$) and $t=T/H^2\ge d^3$, a single oblivious law on $1/(8H)$-Lipschitz $[0,1]$-valued convex losses with a common unique minimizer yields high-probability regret lower bounds against every policy simultaneously.
- **Theorems 1–4 and Corollary 5 (Explicit bounds and polynomial dimension gap).** Preserved with identical numbering and standalone proofs: explicit-constant oblivious lower bounds for $T\ge\lceil d^{4+\eta}\rceil$ and all horizons $T\ge 1$, the short-horizon upper bound $A_d(T)\le\min\{T,4\sqrt d\,T^{3/4}\}$ and $A_d(d^3)=\Theta(d^{11/4})$, the self-contained $\widetilde O(d^{17/12}\sqrt T)$ bounded stochastic upper bound without a global Lipschitz assumption, and a polynomial separation $S_d(T)/A_d(T)=o(1)$ at every fixed horizon power above $11/3$.

## Reading and building the paper

Open `main.pdf`. To rebuild it, run `tectonic main.tex` in this directory. The source contains its bibliography inline and uses no external figures or data. Tectonic may fetch standard TeX resources on a first run.

## Mathematical checks

Use Python with NumPy and SymPy for the first script; the other two scripts use the Python standard library only. Run without `-O` / `PYTHONOPTIMIZE` so assertions remain enabled.

```sh
python3 verify.py --require-sympy
python3 verify_graph.py
python3 verify_transition.py
```

- `verify.py` covers examples and identities for the scalar channel, sign tests, horizon rounding, Gaussian estimates, projected updates, and the acceleration potential. Some calculations on very long horizons sum by multiplicity.
- `verify_graph.py` checks support functions, likelihood derivatives at fixed histories, compression of posterior matrices, and numerical integration on a simplified posterior slice. It enumerates an adaptive binary tree in rational arithmetic to check the stopping identity (this tree shares the channel mean and tests that identity only).
- `verify_transition.py` examines the continuous schedule in logarithmic coordinates, inverse quadratic forms, clipping, derivatives of Gaussian integration weights, the short policy, and conditional means on finite trees.

The scripts test finite cases. The asymptotic bounds, event transfers, and policy quantifiers require the proofs in the paper.

## Lean 4 formalization

The directory `formal/` (and the self-contained archive `ML2BCOLean_4K_verified.tar.gz`, which carries identical Lean sources together with the verification logs) contains the Lean 4.35.0 / Mathlib (commit `56a00585`) formalization (`36` files, `75,162` lines, `0 sorry`, `0` custom axioms, `0 native_decide`). With the Lean toolchain manager and Git installed, run from `formal/`:

```sh
lake exe cache get
lake --wfail build
lake env lean ML2BCOLean/Audit.lean
```

The game definitions are in `ML2BCOLean/Spec.lean`. The statement checks in `SpecGate.lean` expand the definitions and bind the following results in the namespace `ML2BCO`:

| Result in the paper | Checked declarations |
| --- | --- |
| Theorem 1 | `thm_main_law`, `thm_main` |
| Theorem 2 | `thm_all`, `thm_transition`, `thm_fourth` |
| Theorem 3 | `thm_short`, `thm_short_restricted`, `thm_short_d3_order`, `thm_short_d3_little_o` |
| Theorem 4 | `thm_stoch_scalar_oracle`, `thm_stoch` |
| Corollary 5 | `cor_gap_d5`, `cor_gap_poly` |

All 50 exported declarations (13 headline results, 13 kernel-convertible specification bindings, 1 additional definitional equality gate, and 23 native `rfl` primitive unfolding checks) depend strictly on the standard axioms `[propext, Classical.choice, Quot.sound]` and passed independent quadruple-kernel verification (`lake --wfail build` with 3,349 jobs and 0 errors/0 warnings, `leanchecker --verbose --from-export`, `leanchecker-paranoid --verbose --from-export`, and `nanoda_bin` 0.4.19 checking 67,866 declarations with 0 typechecker errors and one axiom-printing diagnostic). Full logs and SHA-256 digests are preserved in `lean4_verification_logs/`.

**Formal scope notes.** The formal scalar bound uses logarithm exponent `216`; its policy is chosen before the objective and the admissible oracle execution. For large gaps, the formal stochastic proof uses Gaussian descent with the radial extension, whereas Appendix B uses the compactly supported kernel of Section 4.1; both prove the stated existence bound. The field result compares against the realized optimum, and the scalar result concerns pseudo-regret.

The checked Lean source files are preserved verbatim from version `2.2.0`. Some internal comments use the earlier subtitle and section numbers; Theorems 1–4, Corollary 5, and equations (1)–(9) retain their numbering. In module comments, the old Section 3 corresponds to Appendix A and Section 4.2, old Section 4 to Section 4.1, and old Sections 5–11 to Appendices B–H, respectively. Use declaration names and TeX labels for finer references.

**Theorems A and B, the unique-minimum refinement, and the optimized constant in Section 4.1 rely on the analytic proofs in the manuscript and are outside the Lean 4 formalization package.**

## Files

| File | Purpose |
| --- | --- |
| `main.tex` | Complete LaTeX source with inline bibliography. |
| `main.pdf` | Compiled 47-page manuscript. |
| `verify.py` | Standalone numerical and symbolic checks for Theorems 1–4 and Corollary 5. |
| `verify_graph.py` | Standalone checks for the hidden-graph lower bound and observable stopping identity (Section 5). |
| `verify_transition.py` | Standalone checks for the transition schedule and long-horizon upper bound (Sections 5–6). |
| `formal/` | Unpacked Lean 4.35.0 / Mathlib proof sources for Theorems 1–4 and Corollary 5 (`36` files, `75,162` lines). |
| `ML2BCOLean_4K_verified.tar.gz` | Archival Lean 4 bundle with identical sources and embedded verification logs. |
| `lean4_verification_logs/` | Quadruple-kernel logs (`lake`, `leanchecker`, `leanchecker-paranoid`, `nanoda_bin`), axiom audit, target list, and SHA-256 digests. |
| `README.md` | Scope, build instructions, checks, and Lean 4 coverage. |
| `CITATION.cff` | Software and preferred-preprint citation metadata. |
| `.zenodo.json` | Zenodo preprint metadata with concept and predecessor relations. |

## Preferred citation

Qian Peng and Peiwei Wu. *A Dimension Gap in Bandit Convex Optimization: Oblivious Losses with a Common Minimizer*. Preprint, version `2.3.0`, December 22, 2026. Concept DOI `10.5281/zenodo.25394601`.
