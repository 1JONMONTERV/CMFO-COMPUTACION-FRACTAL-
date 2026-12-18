# CMFO — Mathematical Foundations

This directory holds the mathematical backbone of the project: analysis on the fractal set $T^7_\varphi$, built in the standard order — define the space, put a measure on it, build a derivative, then do variational calculus.

Everything here is written in the language of analysis on fractals (Kigami, Strichartz, Hutchinson) and is independent of the physical and computational claims made elsewhere in the repository. Read this directory first; it is the part that stands on its own.

> **Status.** Definitions and statements are in place and the overall structure is sound. All four documents compile (verified 2026-12-18; run `bash scripts/build_docs.sh`). Several proofs are sketches rather than complete arguments, and the three appendices of the main document are placeholders. A line-by-line proof audit has not been done yet — see *Open work* below. Nothing here should be cited as settled until that audit exists.

## What is assumed

The main document is explicit about its hypotheses, which is the right habit and worth preserving:

| Assumption | Statement |
|---|---|
| Scale parameter | $\varphi > 1$ fixed; $\varphi > 7^{1/7} \approx 1.3205$ so that $T^7_\varphi$ is totally disconnected |
| Open Set Condition | The defining IFS satisfies OSC with open set $U = (0,2\pi)^7$ |
| Potential regularity | $\mathcal{K} \in C^2$, bounded below, locally Lipschitz gradient |
| Boundary conditions | $2\pi$-periodic in each $\theta_i$, restricted to the fractal |

## What is defined

- **The space.** $T^7_\varphi$ is the invariant set of the IFS $F_j(x) = \varphi^{-1}x + 2\pi\varphi^{-1}e_j$, $j = 1,\dots,7$ — the unique compact set with $T^7_\varphi = \bigcup_j F_j(T^7_\varphi)$.
- **The measure.** $\mu_\varphi$, the $s$-dimensional Hausdorff measure restricted to the set, normalised to $\mu_\varphi(T^7_\varphi) = (2\pi)^s$.
- **The metric**, the **principal bundle** and the **fractal gauge connection**, the **covariant derivative** $\nabla^{(\varphi)}$, the **fractal Sobolev space** $H^{1,2}_\varphi$, the **covariant Laplacian** $\Delta^{(\varphi)}_A$ (weak form), the **fractal action**, and the **conjugate momentum / symplectic structure**.

**Worth being clear about**, because the rest of the repository is often read as saying otherwise: under these definitions $T^7_\varphi$ is a *totally disconnected* set — Cantor-like — embedded in $\mathbb{R}^7$, not a smooth 7-torus. Its Hausdorff dimension is $s = \log 7 / \log\varphi \approx 4.04$ at $\varphi = (1+\sqrt5)/2$, not 7. The "7" counts the maps of the IFS and the ambient dimension.

## What is proved

In dependency order — each result leans on the ones above it:

1. **Topological properties** — compact, complete, totally disconnected for $\varphi > 7^{1/7}$. *Proved.*
2. **Exact Hausdorff dimension** — $\dim_H = \log 7/\log\varphi$, via Hutchinson under OSC. *Proved, standard.*
3. **Uniform convergence** of the approximating sequence. *Proved.*
4. **Leibniz rule** for the fractal covariant derivative. *Proved.*
5. **Fractal integration by parts / Green identity.** *Proved.*
6. **Fractal Euler–Lagrange equations**, from 5. *Proved.*
7. **Coercivity of the bilinear form** $B$ for $\lambda$ large. *Proof is a two-line sketch* — it asserts $g^{ij}_{(\varphi)}$ is uniformly positive definite without establishing it. This is the load-bearing step.
8. **Fractal Lax–Milgram**, and existence/uniqueness of weak static solutions as a corollary. *Stated as a direct application of classical Lax–Milgram*; valid only if $H^{1,2}_\varphi$ is a Hilbert space (completeness is asserted, not proved) and 7 holds.
9. **Hamiltonian formalism, symplectic structure, unitary evolution**, and a BCH-based link to the discrete CMFO automaton.

## Reading order

1. `CMFO_Fractal_Variational_Calculus.tex` — "Versión Formal 1.1". The most complete treatment: hypotheses → fractal torus → covariant derivative → variational calculus → existence and uniqueness → Hamiltonian → operator algebra → discrete automaton → reproducible implementation with an error bound. **Start here.**
2. `CMFO_Calculo_Variacional_Fractal_Covariante_v1.3.tex` — the same programme rebuilt on **Dirichlet forms**, which is the standard machinery for calculus on fractals. Mathematically the more careful of the two: it separates toroidal *topology* from fractal *measure* explicitly, and closes with a checklist of objections. Read it second; where the two disagree, this one is likelier right.
3. `CMFO_Calculo_Variacional_Fractal_Covariante_v2.tex` — "Blindaje Analítico". A condensed hardening using Cipriani–Sauvageot derivations and RMM spaces; elliptic and hyperbolic regimes separated.
4. `CMFO_Geometria_Espectral_No_Conmutativa.tex` — spectral triple over $T^7_\varphi$, Connes distance, spectral action. A separate line of work.
5. `addenda/CMFO_Auditoria_Formal_Addendum.tex` — formal audit addendum.
6. `VERIFICATION_CONTRACT.md` — the verification contract.

These three variational documents are **not** successive drafts of one text; they are three treatments using different machinery, which is why all three are kept.

## Open work

- A proof audit, in the order listed above. The two questions that decide whether the chain holds: **is $H^{1,2}_\varphi$ complete**, and **is the coercivity constant bounded away from zero on $T^7_\varphi$?** Lax–Milgram needs both, and neither is currently established.
- Appendices A (Dirichlet forms summary), B (complete fractal Lax–Milgram proof) and C (Julia reference code) of document 1 are **one-line placeholders**. Appendix B is where the result above would actually be earned.
- Reconcile the three treatments, or state plainly which is canonical.

## Relation to the rest of the repository

`docs/theory/latex_source/cmfo-master.tex` is a separate, **exploratory** document that applies this vocabulary to physics, biology and cosmology. Its claims are unproved and some of its arithmetic is wrong; it carries its own status header. It does not rest on this directory, and this directory does not depend on it.
