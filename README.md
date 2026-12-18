# A Dimension Gap in Bandit Convex Optimization: Stochastic versus Adversarial Regret

**Qian Peng and Peiwei Wu** · Preprint and verification bundle · Version `2.0.0` · December 19, 2026  
Correspondence: Qian Peng, `qianpeng@student.unimelb.edu.au`

The learner plays one point in the Euclidean unit ball and observes only its loss. Both games use convex losses in $[0,1]$ and the best **single point in hindsight**. In $A_d(T)$ the adversary fixes a deterministic sequence before play; in $S_d(T)$ the losses are independent draws from one unknown law. Both quantities are minimax expected regret.

## Results

- **Theorem 1.** For $0<\eta\le1$, integer $d\ge\max\{4096,256/\eta\}$ and every integer $T\ge\lceil d^{4+\eta}\rceil$, $A_d(T)\ge (10^{-4}/192)\sqrt\eta\,d^{3/2}\sqrt T$. One oblivious law works against every policy, with no upper cutoff on $T$.
- **Theorem 2.** The all-horizons lower bound is a constant times the minimum of $T$, $\sqrt d\,T^{3/4}$ and $d^{3/2}\sqrt{T/\log(2d)}$. Tuning the geometric weights at $T=d^4$ improves this to $\Omega(d^{7/2}\sqrt{\log\log d/\log d})$. Both lower bounds use $1/8$-Lipschitz losses with a common minimizer.
- **Theorem 3.** $A_d(T)\le\min\{T,4\sqrt d\,T^{3/4}\}$ and $A_d(d^3)=\Theta(d^{11/4})$. The fourth power separates fixed polynomial exponents, not a proved constant-factor transition at the endpoint.
- **Theorem 4.** $S_d(T)\le\min\{T,Cd^{17/12}\sqrt T\log^s(2dT)\}$ without a global Lipschitz constant. For pseudo-regret only, a fresh coin converts bounded reads of fixed conditional mean to a stationary Bernoulli kernel. The realized comparator statement uses i.i.d. loss fields.
- **Corollary 5.** At $T=d^5$ the ratio $S_d(T)/A_d(T)$ is $\widetilde O(d^{-1/12})$. For fixed $\epsilon>0$ and $d^{11/3+\epsilon}\le T\le d^p$ with fixed finite $p$, the guaranteed saving is $\min\{\epsilon/4,1/12\}$ in the exponent, up to logarithms. This also holds if both classes have the stated Lipschitz and common-minimizer restrictions. No uniform little-oh across superpolynomial horizons or optimal stochastic exponent is claimed.

The proofs are self-contained. The literature comparisons are not premises of these results. The stochastic construction substantially adapts Lattimore–György (COLT 2023) and the Lipschitz framework of `mt0-svg/stochastic-bco` identified below. The method is information-theoretic, not a running-time guarantee.

## Reproduce

Run in a directory containing the release files. The PDF needs only `main.tex` and Tectonic; the bibliography is inline. Tectonic may fetch TeX resources on first use. The default verification run needs Python 3.8 or newer with NumPy. SymPy is needed only for the additional symbolic mode. Neither run needs SciPy, the source archives, the manuscript, a network connection, or any data files.

```sh
tectonic main.tex
python3 verify.py
python3 verify.py --require-sympy
```

Install the Python dependencies if needed with `python3 -m pip install numpy sympy` in a suitable environment. Tested with Python 3.8.10, NumPy 1.24.4, SymPy 1.13.3 and Tectonic 0.17.0. Both Python modes use seed `20261219`. Do not use `-O` or `PYTHONOPTIMIZE`; the verifier requires assertions. Success means exit status zero and the final line `All local checks passed. Finite tests are not the universal proof.`

## What the checks measure

| Component | Procedure and interpretation |
| --- | --- |
| Realized loss | Evaluate `Block.loss` on the same 101 stored uniforms at the origin and the common minimizer. The positive difference must agree with $\gamma\sum U_t(1-U_t)$ within $10^{-13}$ (about `0.000211332517629` in this instance). Constant and half-amplitude replacements fail. The stress scale checks `65/128`, `33/64`, `1/2` and a binding cut via an independent scalar dual solve. Fractions of floating-point values are exact sums of rounded outputs. |
| Information | Compare the directional KL series with density quadrature. Enumerate all 128 sign arrays in dimension four. Each current basis is right-multiplied by the Householder reflection taking the first coordinate to the normalized sign row; discard its first column. Integrating the adaptive branches under their own laws gives `KL(Q||P) ≈ 9.46641141328e-11` and expected regret `≈ 3.90748767783e-5`. These numbers depend on the basis; they are not sampled trajectories. |
| Horizons | Integer roots certify the first permitted round, e.g. `18034198176219294` for $d=4097,\eta=1/2$. Rational inequalities and multiplicities handle large horizons including $2^d$, not a loop through every round. Transition probes use log coordinates. The displayed KL bounds are envelopes. |
| Kernel and boundary | Check $V=2d(d+4)$, the center derivative with its $(1-\delta)$ factor, and discontinuous endpoint losses with an interior cusp. Test steep radial extensions on 12,000 chords. |
| Stochastic components | Compare Gaussian hinge/support interpolation with its trace derivative; check a scalar cutoff and active signed reads, nonlinear full versus paired-half steps, finite-grid stationary means, and projected scalar saddle updates with radial summation by parts. These are reduced examples, not the full sampler or a running-time benchmark. |
| Exceptional histories | Trace prescribed clipped steps for a quadratic energy and separately evaluate the analytic lower envelope in Appendix A. Check the $O(K^4)$ potential and $O(K^3)$ positive increment separately. The envelope is not a Monte Carlo sample of a rare history. |

For a direct mutation test of the realized-loss regression, run from the same directory:

```sh
python3 - <<'PY'
from unittest.mock import patch
import verify

original = verify.Block.loss
for factor in (0, .5):
    def mutant(self, point, uniform, gamma):
        return original(self, point, uniform, factor * gamma)
    with patch.object(verify.Block, 'loss', mutant):
        try:
            verify.main()
        except AssertionError as failure:
            assert 'signal' in str(failure)
            print('Rejected amplitude', factor)
        else:
            raise AssertionError('Unexpected acceptance')
PY
```

## Files and provenance

| File | Purpose |
| --- | --- |
| `main.tex` | Complete proofs, appendices, and bibliography. The oblivious argument is in Section 3, one-point smoothing in Section 4, and the stochastic argument in Sections 5–11. |
| `main.pdf` | Compiled manuscript. |
| `verify.py` | Unified standalone checks for all three arguments; replaces separate verification commands. |
| `README.md` | Scope, build instructions, expected observations and source mapping. |
| `CITATION.cff` | Software metadata with the accompanying preprint as preferred citation. |
| `.zenodo.json` | Preprint metadata with concept and predecessor relations. |

**This work.** Concept DOI `10.5281/zenodo.25394601`. Previous version `1.0.0`, *The Dimension Exponent of Adversarial Bandit Convex Optimization*, DOI `10.5281/zenodo.25394602`. The previous release is `zxcipo753/adversarial-bco-tight-d32-lower-bound` at tag `v1.0.0`. Its root `main.tex` (weighted proposition and lower theorems) corresponds to the core of Section 3 here; its root `verify.py` corresponds to the realized-loss, channel, sign, cap and horizon checks in the present `verify.py`. No version-specific DOI is assigned here to `2.0.0`.

**Stochastic framework.** `mt0-svg/stochastic-bco`, tag `v1.3.0`, release DOI `10.5281/zenodo.25245559`, concept DOI `10.5281/zenodo.24766209`. The Lipschitz statements are in `paper/sec-1-intro.tex` and `paper/sec-10-field.tex`; the stage, frame, sampler, filter and acceleration methods in `paper/sec-2-octave.tex` through `paper/sec-8-count.tex` and `paper/sec-c-frame.tex` correspond to Sections 5–10 here. Our bounded-read analysis supplies the radial penalty, virtual updates, cutoff, signed read and their cost estimates. Neither archive is a build or verification dependency.

## Preferred citation

Qian Peng and Peiwei Wu. *A Dimension Gap in Bandit Convex Optimization: Stochastic versus Adversarial Regret*. Preprint, version `2.0.0`, December 19, 2026. Concept DOI `10.5281/zenodo.25394601`.
