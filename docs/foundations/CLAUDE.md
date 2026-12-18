# docs/foundations/ — the mathematical backbone

**Purpose.** Analysis on the fractal set $T^7_\varphi$: variational calculus,
existence and uniqueness, Hamiltonian and symplectic structure, and a spectral
triple. This is the part of the project that argues rather than asserts.

**Status: audited 2026-12-18 — see `PROOF_AUDIT.md`.** The literature is the
right literature (Kigami, Strichartz, Hutchinson), but the 1.1 document's
calculus does not hold: it uses classical partial derivatives on a set it has
just proved totally disconnected. 3 of 16 statements verified, 8 broken or
absent. **`..._Covariante_v1.3.tex` (Dirichlet forms) is now canonical.**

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
- **The break is at the covariant derivative, not at coercivity.** `\partial_{\theta_i}`
  has no meaning on a totally disconnected set; if read as zero, the Sobolev
  norm collapses to $L^2$ and $\Delta^{(\varphi)}_A$ becomes a bounded
  multiplication operator. Everything downstream inherits this.
- **Thm 4.1 (integration by parts) is false as written** — the two sides differ
  by $2\int f A_i g\,d\mu$, which vanishes only if $A_i \equiv 0$ or is
  skew-adjoint. The document declares $\mathfrak{g}\cong\mathbb{R}^7$ for
  $G=U(1)^7$, whose algebra is actually $(i\mathbb{R})^7$ — so $A_i$ is
  self-adjoint and the cross terms add instead of cancelling.
- **Thm 7.2 contradicts Prop 8.1** on numerical error. Prop 8.1 is correct.
- **Appendices A, B and C are one-line stubs**, including "complete proof of
  fractal Lax–Milgram". That is where the result above would be earned.
- Do not cite anything here as settled until the audit exists.

## Related

`docs/theory/latex_source/cmfo-master.tex` applies this vocabulary to physics
and biology; it is exploratory, several of its claims are refuted, and it
carries its own status notice. Nothing here depends on it.
