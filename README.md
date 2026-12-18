# The Dimension Exponent of Adversarial Bandit Convex Optimization

**Qian Peng and Peiwei Wu** · Preprint `v1.0.0` · December 19, 2026  
Corresponding author: Qian Peng, `qianpeng@student.unimelb.edu.au`

## Result

A learner plays on the Euclidean unit ball and observes just the loss at its chosen point. The adversary fixes the entire sequence before play. Regret compares the learner with the best **single** point in hindsight.

**Theorem 1.** For every fixed $0<\eta\le 1$, every integer $d\ge\max\{4096,256/\eta\}$ and every integer $T\ge\lceil d^{4+\eta}\rceil$,

$$
\mathfrak R_d(T)\ \ge\ \frac{10^{-4}}{192}\sqrt{\eta}\,d^{3/2}\sqrt T.
$$

There is no upper cutoff on $T$. The hard losses are convex, $1/8$-Lipschitz, take values in $[0,1]$, and share a minimizer. A different hidden direction matters in each block. The squared coordinates of the common minimizer decrease geometrically, so the construction fits a linear number of blocks in the ball.

The lower bound is self-contained. The comparison with Theorem 2 of Bakhtiari, Jamieson, Lattimore and Ratliff (arXiv:2611.33531v1) gives matching powers of $d$ and $T$ **up to logarithmic factors** in this range. This is not a log-free upper bound or a result for stationary stochastic losses. Theorem 2 of this preprint gives a separate all-horizons lower bound.

## Reproduce

Run from the directory containing the release files:

```sh
tectonic main.tex
python3 verify.py
```

- `main.tex` contains the proofs and bibliography. Tectonic produces `main.pdf` and may download TeX resources on first use. No separate bibliography tool or input files are needed.
- `verify.py` uses Python 3.8 or later, the standard library only, and a fixed seed (`20261219`). It needs no network or external data. Run without `-O`; disabled assertions cause an explicit error.
- A successful run exits with status zero and ends with `All local checks passed. Finite tests are not the universal proof.`

## What the checks establish

| Check | Evidence |
| --- | --- |
| Geometry and static regret | Orthonormal frames, support values, common minimizer, realized convexity and Lipschitz probes, and a null loss that does not vanish at the comparator. |
| Conditional masking | Sign flips at a fixed history give identical large-radius kernels. An adaptive two-query example has different marginal means. |
| Feedback and information | A high-precision integral formula versus density quadrature, all 16 sign rows for an adaptive estimator, and all 128 frames of a small example with nonzero joint divergence. |
| Horizon and constants | Integer roots for the first allowed horizon, rational bounds for the squared regret coefficient and transfer error, and tests at the threshold, one round later, and $2^d$. |

For $\eta=1/2$, the exact threshold is `math.isqrt(d**9 - 1) + 1`. In particular it is `18034198176219294` at $d=4097$. The large-horizon checks use identities for $\gamma^2T$, not a loop over all rounds. The appendix explains the formulas and the distinction between numerical probes and bounds valid for every policy.

## Citation

Qian Peng and Peiwei Wu. *The Dimension Exponent of Adversarial Bandit Convex Optimization*. Preprint, version `v1.0.0`, December 19, 2026.

`CITATION.cff` describes the verification software and gives the preprint as the preferred citation. `.zenodo.json` describes the preprint and its accompanying files.
