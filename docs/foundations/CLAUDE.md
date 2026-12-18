# docs/foundations/ — the mathematical backbone

**Purpose.** Analysis on the fractal set $T^7_\varphi$: variational calculus,
existence and uniqueness, Hamiltonian and symplectic structure, and a spectral
triple. This is the part of the project that argues rather than asserts.

**Status: the strongest material here, with known gaps.** Structure is sound
and the literature is the right literature (Kigami, Strichartz, Hutchinson).
Several proofs are sketches and three appendices are placeholders. No
line-by-line audit has been done.

Read `README.md` in this directory first — it states what is assumed, defined
and proved, and in what order.

## Key files

- `CMFO_Fractal_Variational_Calculus.tex` — the fullest treatment. Start here.
- `CMFO_Calculo_Variacional_Fractal_Covariante_v1.3.tex` — same programme via
  **Dirichlet forms**, the standard machinery for calculus on fractals. The
  more careful of the two; where they disagree, prefer this one.
- `CMFO_Calculo_Variacional_Fractal_Covariante_v2.tex` — condensed hardening
  (Cipriani–Sauvageot derivations, RMM spaces).
- `CMFO_Geometria_Espectral_No_Conmutativa.tex` — spectral triple, Connes
  distance, spectral action. A separate line of work.

These three variational documents are **not** successive drafts; they are
different machinery applied to the same programme, which is why all are kept.

## How to build

```bash
bash scripts/build_docs.sh          # from the repo root
bash scripts/build_docs.sh --keep   # keep .build-docs/ for logs
```

Needs `latexmk`; skips cleanly without it. **All four documents here compile**
(verified 2026-12-18): 9, 10, 4 and 2 pages respectively, plus the 3-page
addendum.

## Gotchas

- **$T^7_\varphi$ is not a 7-torus.** Under the IFS definition here it is a
  totally disconnected, Cantor-like set in $\mathbb{R}^7$ with Hausdorff
  dimension $\log 7/\log\varphi \approx 4.04$. The "7" counts the IFS maps and
  the ambient dimension. Much of the rest of the repository reads as though it
  were a smooth 7-manifold; it isn't.
- **The load-bearing step is weak.** Coercivity of the bilinear form is a
  two-line sketch asserting uniform positive-definiteness of
  $g^{ij}_{(\varphi)}$ without establishing it, and fractal Lax–Milgram is
  stated as a direct application of the classical theorem — which needs
  $H^{1,2}_\varphi$ to be a Hilbert space, asserted but not proved. Existence
  and uniqueness of weak solutions depends on both.
- **Appendices A, B and C are one-line stubs**, including "complete proof of
  fractal Lax–Milgram". That is where the result above would be earned.
- Do not cite anything here as settled until the audit exists.

## Related

`docs/theory/latex_source/cmfo-master.tex` applies this vocabulary to physics
and biology; it is exploratory, several of its claims are refuted, and it
carries its own status notice. Nothing here depends on it.
