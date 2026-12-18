# Open problems — what is unsolved, and what is solvable

**Date:** 2026-12-18 · Companion to [`PROOF_AUDIT.md`](PROOF_AUDIT.md)

Three categories, and the distinction matters more than the list:

- **Solvable, and largely already solved in the literature** — the work is to
  specialise known theory to $T^7_\varphi$ and write it down. No new
  mathematics required.
- **Under-specified** — not hard, but unanswerable until someone supplies a
  definition the documents never give.
- **Settled negatively** — not open at all. These are refuted, and no amount of
  work reopens them.

---

## A. Solvable — known theory, needs specialising

The branch (A) obstructions from the audit fall here, and this is the good news:
**$T^7_\varphi$ sits in a class of spaces whose analysis is well developed.**

Self-similarity plus the Open Set Condition make $T^7_\varphi$ **Ahlfors
$d$-regular** — $\mu_\varphi(B(x,r)) \asymp r^{d}$ with
$d = \log 7/\log\varphi = 4.0438 < 7$. In the literature such a set is a
"**$d$-set**", and function spaces and jump processes on $d$-sets are standard:
Jonsson–Wallin (*Function Spaces on Subsets of $\mathbb{R}^n$*, 1984),
Jonsson (1996), Stós, Chen–Kumagai (stable-like jump processes),
Grigor'yan–Hu–Lau (metric measure spaces).

### P1. Construct the jump Dirichlet form and prove it closed

**Status: solvable, standard.** On a $d$-set take

$$\mathcal{E}_\beta(u,v)=\iint_{T^7_\varphi\times T^7_\varphi}\frac{\big(u(x)-u(y)\big)\overline{\big(v(x)-v(y)\big)}}{|x-y|^{d+2\beta}}\,\mu_\varphi(dx)\,\mu_\varphi(dy)$$

with domain $\mathcal{F}_\beta = \{u\in L^2 : \mathcal{E}_\beta(u,u)<\infty\}$.
This is the Besov space $B^{2,2}_\beta(T^7_\varphi)$.

- **Closability is nearly automatic.** The form is an integral of
  $|u(x)-u(y)|^2$ against a positive measure; Fatou's lemma gives lower
  semicontinuity, hence $\mathcal{F}_\beta$ with
  $\|u\|^2_{L^2}+\mathcal{E}_\beta(u,u)$ is complete. This is a short argument,
  not a research problem — and it is why branch (A) is the tractable branch.
- **Non-triviality and regularity** (that $\mathcal{F}_\beta$ contains
  non-constant functions and is dense in $C(T^7_\varphi)$) hold for $\beta$ in
  an admissible range on a $d$-set; the range must be checked for $d=4.0438$.
- **It also dissolves the $H=W$ question.** Defining $\mathcal{F}_\beta$ as a
  subspace of $L^2$ from the start means there is no abstract completion to
  identify with a function space. The problem disappears rather than being
  solved.

> **The cost, stated plainly: $\beta$ is a new free parameter.** The framework
> advertises "no free parameters". The jump exponent — equivalently the walk
> dimension $2\beta$ — is not determined by $\varphi$, by $d$, or by anything
> else in the construction. Choosing it changes the spectral dimension:
>
> | $\beta$ | walk dim $2\beta$ | spectral dim $2d/2\beta$ |
> |---|---|---|
> | 0.25 | 0.5 | 16.18 |
> | 0.50 | 1.0 | 8.09 |
> | 0.75 | 1.5 | 5.39 |
> | 1.00 | 2.0 | 4.04 |
>
> One may *posit* a relation fixing $\beta$ from $\varphi$, but positing is not
> deriving. Any claim of parameter-freedom must address this.

### P2. Put the $U(1)^7$ connection into the jump form

**Status: solvable, and the current formulation should be discarded rather than
patched.**

On a jump form a gauge connection does **not** enter as $\partial_{\theta_i}+A_i$.
It enters as a **phase on each jump**:

$$\mathcal{E}_A(u,u)=\iint \big|\,u(x)-e^{i\theta(x,y)}u(y)\,\big|^2\,J(dx,dy),
\qquad \theta(x,y)=-\theta(y,x)$$

These are the *magnetic* or *twisted* Dirichlet forms (Hinz–Teplyaev on
fractals; Cipriani–Sauvageot derivations, which is the route
`..._Covariante_v2.tex` already takes). Two consequences worth having:

1. **$\mathcal{E}_A$ is closed whenever $\mathcal{E}$ is**, since
   $|u(x)-e^{i\theta}u(y)| \le |u(x)|+|u(y)|$ gives the comparison directly. So
   P2 follows from P1 at almost no extra cost. This is what makes the repaired
   G3 and G5 land — both reduce to "is $\mathcal{E}_A$ closed?", and the answer
   is yes once P1 is done.
2. **The curvature problem evaporates.** The audit noted that
   $F_{ij}=\partial_iA_j-\partial_jA_i+[A_i,A_j]$ is undefined because
   $a^{(\varphi)}_i$ is a Weierstrass function, nowhere differentiable. In the
   phase formulation curvature is replaced by **holonomy** — the sum of
   $\theta$ around a cycle — which needs no differentiability at all.

**Action:** Definition 3.3 of the 1.1 document should be *replaced* by the phase
formulation, not repaired. The current `remark` flags the obstruction; this is
the construction that removes it.

### P3. Spectral dimension and heat kernel of $T^7_\varphi$

**Status: open, well-posed, and the most interesting thing here.** Once P1 fixes
$\beta$, the stable-like theory on $d$-sets gives two-sided heat kernel bounds
and a spectral dimension $d_s = 2d/(2\beta)$. Computing these for this specific
IFS is a genuine, self-contained result — the kind of thing that would make the
foundations citable rather than merely sound.

### P4. The appendices

A (Dirichlet-forms summary) is a literature write-up. **B becomes trivial**: on
branch (A), Lax–Milgram is the classical theorem applied to a closed coercive
form, so the "complete proof of fractal Lax–Milgram" is three lines once P1
holds. C is reference code.

---

## B. Under-specified — blocked on a missing definition

These are not hard problems. They are not yet *problems*, because a term in the
statement is never defined anywhere in the repository.

| Claim | Missing definition |
|---|---|
| Thm 1.1, "$\chi_\varphi(\mathcal{T}^d)=\varphi^{-3} \iff d=7$" | **"Fractal Euler characteristic" $\chi_\varphi$ is never defined.** Without it the biconditional has no content. Define it and the claim becomes checkable — possibly in minutes. |
| Thm 8.1, continuum limit of the automaton | **The automaton $U_\varphi$ and its transition matrix are never defined** in these documents. |
| Thm 1.7, "universe–automaton isomorphism" | "Physical universe admitting self-referential observers" is not a mathematical object. Not formalisable as stated. |
| Thm 1.15, "computational supremacy", $T(n)=\varphi^{-3}n$ | No machine model, no problem class. $\varphi^{-3}n < n$ would be sublinear in the input size, which is impossible for any problem requiring the input to be read. |

**Supply the definitions and most of these move to category A or C quickly.**
Thm 1.1 in particular is worth ten minutes: if $\chi_\varphi$ is defined through
the IFS in any reasonable way, the $d=7$ claim is immediately testable.

---

## C. Settled negatively — not open

No further work reopens these. They are answered.

| Claim | Why it is closed |
|---|---|
| $\alpha^{-1}=4\pi\varphi^{3}$ | $4\pi\varphi^3 = 53.2320$ vs measured $137.035999084$. Arithmetic. |
| Thm 1.3, commutator closure | The stated bracket is symmetric in $i,j$; antisymmetry forces it to vanish identically. |
| Thm 1.4, minimal vacuum energy at $d=7$ | A strictly increasing partial sum of positive terms is minimised at $d=1$. |
| Thm 1.12, $\sum_{i=0}^{6}\varphi^{-i}=\varphi^{-3}$ | $2.5279 \ne 0.2361$, and the $i=0$ term alone exceeds $\varphi^{-3}$. |
| 27.37x nonce reduction at full coverage | Information-theoretic: a percentile filter on a uniform distribution discards candidates at the rate it shrinks the space. Measured: 8/100. |
| $\Gamma_\varphi$ as a novel reversible operator | `gamma_step` is elementwise $\sin$; a round-trip error of $10^{-18}$ through $\arcsin\circ\sin$ on a restricted domain is IEEE-754 behaviour. |
| Particle masses as $m_P\varphi^{-n}$ | A fitted exponent per particle is a one-parameter fit per data point, not a prediction. Solving $\varphi^{-n}=\alpha$ gives $n=10.2247$ — non-integer. |

**One observation on $\varphi$ that cuts against the framework.** If the
intended result were $\dim_H = 4$ exactly, the required ratio would be
$\varphi = 7^{1/4} = 1.626577$ — close to the golden ratio $1.618034$ but
**0.525% away**, and the golden ratio instead gives $4.04377$. Conversely, no
integer number of maps $N$ makes $\dim_H$ an integer at $\varphi$:
$N=\varphi^4=6.8541$ is not an integer, and $N=7$ gives $4.0438$. The golden
ratio is not distinguished by the dimension of this construction. If $\varphi$
is to be forced rather than chosen, the argument must come from somewhere else.

---

## Honest summary

**Is any of the mathematics unsolved?** Yes — P1 through P4, plus the
under-specified statements.

**Is it solvable?** P1 and P2 are solvable with existing theory: $T^7_\varphi$ is
a $d$-set, jump Dirichlet forms on $d$-sets are standard, closability is a Fatou
argument, and the gauge field enters as a jump phase. This is write-it-down work
of weeks, not a research programme. P3 is a genuine open question and the one
worth publishing. The category-B items need definitions, not proofs.

**What that buys.** A sound, citable foundation: analysis on a $d$-set with a
twisted jump form, a self-adjoint generator, existence and uniqueness, and a
computed spectral dimension.

**What it does not buy.** None of it recovers anything in category C. The
physics claims are not downstream of these proofs and would not become true if
every open problem here were closed tomorrow. And branch (A) introduces the free
parameter $\beta$, which the "no free parameters" framing has to confront.

The honest position: *the mathematics is real and finishable; the physics built
on top of it is not supported by it.*
