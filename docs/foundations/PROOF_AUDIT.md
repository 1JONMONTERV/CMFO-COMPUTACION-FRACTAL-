# Proof audit — `CMFO_Fractal_Variational_Calculus.tex`

**Date:** 2026-12-18 · **Document:** Versión Formal 1.1 (Revisada), 490 lines,
16 statements, 15 proof environments · **Auditor:** line-by-line read, no
patching

Scope: verify each proof in the 1.1 document, in dependency order, and locate
the exact step where any argument fails. Per instruction, gaps are **reported,
not repaired** — no hypotheses were weakened and no proofs were rewritten.

---

## Verdict

**The chain does not hold, and the break is earlier than expected.**

The audit was commissioned to test two specific steps — completeness of
$H^{1,2}_\varphi$ and coercivity of the bilinear form. Neither turns out to be
the real problem. The failure is at **Definition 3.3, the covariant
derivative**, and everything downstream inherits it.

In one sentence: *the document proves that $T^7_\varphi$ is totally
disconnected, and then differentiates functions on it using classical partial
derivatives $\partial_{\theta_i}$, which do not exist there.*

This is not a repairable gap in an otherwise sound argument. It is the reason
the companion document `..._Covariante_v1.3.tex` exists: that one rebuilds the
same programme on **Dirichlet forms** (Kigami), which is the correct machinery
for calculus on a set with no tangent directions. **The v1.3 treatment should
be considered canonical, and the 1.1 superseded.**

Two further defects are independent of this and would survive any fix to it:
the fractal integration-by-parts identity (Thm 4.1) is **false as written**,
and Thm 7.2 **contradicts** Prop 8.1 within the document.

---

## G1 — Classical derivatives on a totally disconnected set `[FATAL]`

**Where:** Definition 3.3 (line 190), Definition 4.1 (line 211), and every
statement after.

The document establishes, correctly, that for $\varphi > 7^{1/7} \approx
1.320469$ the set $T^7_\varphi$ is **totally disconnected** (Prop 2.1), and
Assumption 1.1 adopts exactly that range — the working value
$\varphi = 1.618034$ satisfies it. Hausdorff dimension is
$\log 7/\log\varphi \approx 4.0438$.

It then defines

$$\nabla^{(\varphi)}_i \psi := \partial_{\theta_i}\psi + A^{(\varphi)}_i(\theta)\psi$$

using the classical partial derivative $\partial_{\theta_i}$, and defines
$H^{1,2}_\varphi$ as the completion of $C^\infty(T^7_\varphi,\mathbb{R}^N)$.

**Why this fails.** A totally disconnected set contains no non-constant
continuous path, hence no line segment in the $\theta_i$ direction. The
difference quotient defining $\partial_{\theta_i}\psi(\theta)$ has no sequence
of points in $T^7_\varphi$ along which to be taken: the limit is over an empty
or isolated set. There is no tangent space, so there is nothing for
$\partial_{\theta_i}$ to be.

**The degenerate reading is no better.** If one instead declares
$\partial_{\theta_i} \equiv 0$ on locally constant functions — and on a
Cantor-like set the continuous functions are uniformly approximable by locally
constant ones — then the consequences are:

1. $\nabla^{(\varphi)}_i \psi = A^{(\varphi)}_i\psi$: the "covariant
   derivative" is multiplication by the connection, with no derivative in it.
2. $A^{(\varphi)}_i$ is **bounded**: from the Weierstrass M-test in Thm 3.1,
   $\sup|A^{(\varphi)}_i| \le \varphi^{-i}\big(1-e^{-(\log\varphi)^2}\big)^{-1}
   = 4.8377\,\varphi^{-i}$. Hence the $H^{1,2}_\varphi$ norm is **equivalent to
   the $L^2$ norm**, and $H^{1,2}_\varphi = L^2(T^7_\varphi,\mu_\varphi)$ with
   no gain in regularity.
3. $\Delta^{(\varphi)}_A$ (Def 4.4) is then a **bounded multiplication
   operator**, not a Laplacian. It is not elliptic, it has no unbounded
   spectrum, and the Euler–Lagrange "PDE" (Thm 4.2) degenerates to a pointwise
   ODE in $t$ with no spatial coupling whatsoever.
4. Lax–Milgram becomes vacuous: on $L^2$ with a bounded form, existence is the
   Riesz representation theorem and carries no information about the fractal.

Either way the construction does not deliver what the rest of the document
assumes it delivers.

**A related observation on the connection itself.** Def 3.2 declares
$A^{(\varphi)}_i$ Hölder continuous with exponent $\alpha=\log\varphi\approx
0.4812$, via the series $\sum_k \varphi^{-\alpha k}\sin(\varphi^k\theta_i)$.
That is a **Weierstrass function** — the textbook example of a function that is
continuous everywhere and differentiable nowhere. Continuity suffices for a
connection, so this is not itself an error, but it means that even on a domain
where $\partial_{\theta_i}$ *did* exist, $A^{(\varphi)}_i$ would not be
differentiable, and the curvature $F_{ij}=\partial_iA_j-\partial_jA_i+[A_i,A_j]$
would be undefined. The document never forms the curvature, so nothing visibly
breaks — but no gauge-theoretic content is available either.

**Not a gap that can be patched.** Repairing this means replacing
$\partial_{\theta_i}$ with an energy form built as a limit of discrete
energies on the graph approximations $C_k$ — i.e. the Kigami construction. The
document's own proof of Thm 4.1 already *appeals* to "la teoría de formas de
Dirichlet en fractales (Kigami, 2001)" while its definitions use classical
derivatives. That inconsistency is the tell.

---

## G2 — Fractal integration by parts is false as written `[ERROR]`

**Where:** Theorem 4.1 (line 245), `thm:green_fractal`.

Claimed, for $f,g \in H^{1,2}_\varphi$:

$$\int_{T^7_\varphi} f\,\nabla^{(\varphi)}_i g \;d\mu_\varphi \;=\; -\int_{T^7_\varphi} \nabla^{(\varphi)}_i f \cdot g \;d\mu_\varphi$$

**This does not follow even formally.** Expanding $\nabla_i = \partial_i + A_i$
and granting the boundary-free identity
$\int f\partial_i g = -\int(\partial_i f)g$:

$$\int f\nabla_i g = -\int (\partial_i f) g + \int f A_i g, \qquad
-\int (\nabla_i f) g = -\int (\partial_i f) g - \int f A_i g$$

The two sides differ by $2\int_{T^7_\varphi} f A^{(\varphi)}_i g \,d\mu_\varphi$.
The stated identity therefore holds **only if $A^{(\varphi)}_i \equiv 0$** — in
which case there is no connection — or if $A^{(\varphi)}_i$ is skew-adjoint.

**And skew-adjointness is excluded by the document's own conventions.** Def 3.1
takes the structure group $G=U(1)^7$, whose Lie algebra is
$\mathfrak{u}(1)^7 = (i\mathbb{R})^7$ — purely imaginary. But Def 3.2 states
$\mathfrak{g}\cong\mathbb{R}^7$ and builds $A^{(\varphi)}_i$ from real-valued
$\sin(\cdot)$ coefficients. A real multiplication operator is **self**-adjoint,
not skew-adjoint, so the cross terms add rather than cancel. The connection as
defined is not unitary, and the covariant derivative is not metric-compatible.

Writing $\mathfrak{g}=(i\mathbb{R})^7$ and $A_i$ imaginary would fix the
cross-term cancellation. It is a one-symbol change in the definition, but it is
a change to the mathematics, so it is reported and not made.

**The proof given is also non-responsive.** "Por densidad, basta probarlo para
funciones suaves… la medida $\mu_\varphi$ no tiene términos de borde" argues
only about boundary terms. It never addresses the $A_i$ cross terms, which are
the actual obstruction, and it invokes density in $C^\infty(T^7_\varphi)$ —
the space G1 puts in question.

**Downstream:** Thm 4.2 (Euler–Lagrange) explicitly applies this identity to
the gradient term. Its conclusion does not follow.

---

## G3 — Coercivity: unprovable as stated, and the proof cites an absent hypothesis `[GAP]`

**Where:** Theorem 5.1 (line 275).

Two separate problems.

**(a) The proof invokes something not in the form.** The bilinear form is

$$B(X,Y)=\int \big(\partial_tX\cdot\partial_tY + \textstyle\sum_{i,j} g^{ij}_{(\varphi)}\nabla_iX\cdot\nabla_jY + \lambda X\cdot Y\big)d\mu_\varphi$$

The proof reads, in full: *"Usando que $g^{ij}_{(\varphi)}$ es definida
positiva uniformemente en $T^7_\varphi$ y la cota inferior de $\cK$."* But
$\mathcal{K}$ **does not appear in $B$** — the zeroth-order term is $\lambda
X\cdot Y$, not $\mathcal{K}$. The potential's lower bound is irrelevant to the
coercivity of this form. The proof cites a hypothesis it cannot be using.

**(b) Uniform positive-definiteness of $g^{ij}_{(\varphi)}$ is not just
unproved — it is not well-posed.** Def 2.5 sets $g_{(\varphi)}$ as "the
restriction of the Euclidean metric of $\mathbb{R}^7$ to the fractal set,
rescaled so the diameter is $2\pi$". A Riemannian metric is a positive-definite
bilinear form *on tangent spaces*; by G1 there are none. A restricted **distance
function** on a subset is a perfectly good object, but it does not furnish the
components $g^{ij}_{(\varphi)}$ that the Lagrangian and this form contract
against. So there is nothing yet defined whose positive-definiteness could be
established.

The genuinely interesting question — *is the coercivity constant bounded away
from zero on $T^7_\varphi$?* — cannot even be posed until a Dirichlet form
replaces this metric contraction.

---

## G4 — "Fractal Lax–Milgram" is the classical theorem restated `[OVERSTATEMENT]`

**Where:** Theorem 5.2 (line 290), and Appendix B.

The statement — *given a coercive continuous bilinear form on $H^{1,2}_\varphi$
and a continuous linear functional, there is a unique solution* — is the
classical Lax–Milgram theorem with $H^{1,2}_\varphi$ substituted for a generic
Hilbert space. The proof says as much: *"Aplicación directa del teorema de
Lax–Milgram en el espacio de Hilbert $H^{1,2}_\varphi$."*

That is correct reasoning, and it is **not a new theorem.** No fractal-specific
input appears. All the mathematical work sits in the two things it presupposes —
that $H^{1,2}_\varphi$ is a genuine Hilbert function space (G1) and that the
form is coercive (G3) — and neither is established. Calling the consequence
"Lax–Milgram fractal" attributes content to a step that has none.

**One correction to an earlier claim of mine.** `README.md` in this directory
previously said completeness of $H^{1,2}_\varphi$ was "asserted, not proved".
That was wrong, and I have corrected it: the space is *defined* as a
completion, so it is complete by construction. The real question is the
classical "$H=W$" problem — whether that abstract completion embeds in
$L^2(T^7_\varphi,\mu_\varphi)$ as a space of functions at all, rather than
containing ideal elements. Under G1's degenerate reading it does embed, but
only because it collapses to $L^2$ itself.

**Appendix B, "Demostración completa del teorema de Lax–Milgram fractal", is a
single line of prose.** It is where explicit coercivity and continuity
estimates were to be supplied. There are none.

---

## G5 — Essential self-adjointness: circular `[GAP]`

**Where:** Proposition 6.1 (line 349).

The proof: *"Se verifica que $\hat{H}_\varphi$ es simétrico y su dominio es
denso. La esencial autoadjunción se sigue del teorema de Nelson (1972) aplicado
al semigrupo de contracción generado."*

Symmetry plus dense domain gives only that the operator is **symmetric** —
which does not imply essentially self-adjoint; that is precisely the gap
deficiency-index theory exists to measure, and no deficiency indices are
computed. Nelson's commutator theorem needs a comparison operator $N$ with
explicit bounds $\|\hat H\psi\|\le c\|N\psi\|$ and
$|\langle \hat H\psi,N\psi\rangle-\langle N\psi,\hat H\psi\rangle|\le c\|N^{1/2}\psi\|^2$;
none is exhibited. And invoking "the contraction semigroup generated by
$\hat H_\varphi$" to prove $\hat H_\varphi$ self-adjoint **assumes the
conclusion** — the semigroup's existence is what self-adjointness would give.

The domain is again $C^\infty(T^7_\varphi)\otimes\mathbb{C}^N$, i.e. G1.

**Downstream:** Def 7.2 ($U(t)=\exp(it\hat H_\varphi)$) and Thm 7.1 (Heisenberg
evolution) both rest on this, and Thm 7.1's proof is *"Estándar en mecánica
cuántica, válido porque $\hat{H}_\varphi$ es autoadjunto"* — conditional on the
unestablished premise.

---

## G6 — Theorem 7.2 contradicts Proposition 8.1 `[CONTRADICTION]`

**Where:** Theorem 7.2 "Reversibilidad exacta" (line 383) vs Prop 8.1 (line 409).

Thm 7.2 asserts: *"No introduce ruido numérico al discretizar con métodos
simplécticos"* — symplectic discretisation introduces no numerical error.

Prop 8.1, five lines of source later, states that fractal Verlet conserves the
discrete energy *"hasta términos de orden $\mathcal{O}(\Delta t^2)$"* — to
second order in the step size.

These are inconsistent, and Prop 8.1 is the correct one. Symplectic integrators
conserve a *modified* (shadow) Hamiltonian exactly and the true Hamiltonian only
to bounded oscillation; Verlet is second-order. "No numerical noise" is false
for any finite $\Delta t$.

**Separately, the group law in Thm 7.2 is misstated.** It writes
$\mathcal{O}(t+s)=\mathcal{O}(t)\circ\mathcal{O}(s)$ for Heisenberg
observables. Observables do not compose this way; the one-parameter group law
belongs to the propagator, $U(t+s)=U(t)U(s)$. As written the claim is false
even in ordinary quantum mechanics.

**Prop 8.1 has no proof environment at all** — the $\mathcal{O}(\Delta t^2)$
claim is simply asserted. It is standard and true for Verlet, but it is not
proved here, and the fractal setting is where it would need checking.

---

## G7 — Remaining proofs that are instructions rather than arguments `[GAP]`

| Statement | Proof as given |
|---|---|
| Thm 8.1, continuum limit of the CMFO automaton (line 413) | *"Mostrar que el generador de $U_\varphi$ es $-i\hat H_\varphi$ … usando BCH truncada"* — an instruction to prove it, with no $U_\varphi$ ever defined in this document |
| Thm 6.1, Hamilton equations (line 337) | *"Cálculo directo de las derivadas funcionales"* — the functional derivative of the gradient term is exactly where Thm 4.1 (G2) would be needed |
| Thm 3.2, Leibniz rule (line 197) | *"Directo por linealidad"* — see below |

**Thm 3.2 is algebraically correct.** $\nabla_i(f\psi)=\partial_i(f\psi)+A_if\psi
=(\partial_if)\psi+f\partial_i\psi+fA_i\psi=(\partial_if)\psi+f\nabla_i\psi$.
The one-line proof is adequate *conditional on* $\partial_i$ existing and
obeying the product rule — which is G1.

---

## What survives

One proof is correct and self-contained, and two are correct as restatements of
standard results:

| Statement | Assessment |
|---|---|
| **Thm 3.1, uniform convergence** (line 179) | ✅ **Verified.** $\varphi^{-\alpha k}=e^{-k(\log\varphi)^2}$ with $(\log\varphi)^2=0.231565$, so the majorant is geometric with ratio $e^{-0.231565}=0.793291<1$; Weierstrass M-test applies. The arithmetic checks out and the argument is complete. |
| **Prop 2.2, Hausdorff dimension** (line 143) | ✅ **Verified**, and correctly attributed: Hutchinson's theorem under OSC gives $7r^s=1$, $s=\log7/\log\varphi=4.0438$. Standard, correctly applied. |
| **Prop 2.1, topological properties** (line 133) | ✅ **Verified.** Compact as a decreasing intersection of compacta; totally disconnected for $\varphi>7^{1/7}$. Ironically this is the proof that defeats G1. |

Three of sixteen statements are sound. All three concern the *set* $T^7_\varphi$
itself. **Every statement about calculus on it is affected by G1.**

---

## Summary

> **See also [`OPEN_PROBLEMS.md`](OPEN_PROBLEMS.md)**: which of the gaps below
> are solvable with existing theory (most of them — $T^7_\varphi$ is an Ahlfors
> $d$-regular set and jump Dirichlet forms on such sets are standard), which are
> merely under-specified, and which are settled negatively.

## Repairs applied (2026-12-18, after this audit)

Following the audit, four of the defects were repaired in the 1.1 document on
the **non-local (jump form) branch**; G1 is flagged in place rather than fixed.
The document still compiles (12 pages).

| Defect | Repair |
|---|---|
| **G2** | $\mathfrak{g}$ corrected to $\mathfrak{u}(1)^7\cong(i\mathbb{R})^7$, $A_i = i\,a_i$ with $a_i$ real, fibre to $\mathbb{C}^N$. **Thm 4.1 is now true**: the connection terms cancel because $i a_i$ is skew-adjoint, and the proof shows that cancellation explicitly. Its derivative half remains conditional on G1. |
| **G3** | Coercivity restated against the energy form; $B_\lambda(X,X)\ge\min\{1,\lambda\}\|X\|^2$ is then immediate. The spurious appeal to a lower bound on $\mathcal{K}$ (absent from the form) and to uniform positive-definiteness of $g^{ij}_{(\varphi)}$ (not well-posed) are both removed, with a remark saying why. |
| **G5** | Nelson replaced by **Kato's form representation theorem** (Thm VI.2.1): a densely defined, non-negative, closed symmetric form *is* a unique self-adjoint operator. The circularity is gone; the statement is strengthened from essential self-adjointness on $C^\infty$ to self-adjointness on $\mathrm{Dom}(\hat H_\varphi)$. |
| **G6** | The false "no numerical noise" clause deleted outright; the group law moved from observables to the propagator, $U(t+s)=U(t)U(s)$, and proved via **Stone's theorem**. |
| **G1** | **Not repaired — flagged.** A remark at Def 3.3 states the obstruction, proves that strongly local forms on a totally disconnected set are trivial, and sets out the (A)/(B) fork. Branch (A) is adopted: construction of the jump kernel $J$ and closability of $\mathcal{E}_A$ remain open, and everything downstream is explicitly conditional on them. |

**Net effect:** the two outright errors (G2, G6) are eliminated, two unsound
proofs (G3, G5) are replaced by correct ones, and the one fatal obstruction is
documented rather than hidden. The chain is still *not* closed — it now rests
on two clearly-named open problems instead of on silent gaps.

> Note the honest bookkeeping: G3 and G5 were not so much *solved* as
> *relocated*. Both now reduce to "is $\mathcal{E}_A$ closed?", which is the
> right place for the difficulty to sit, but it is still unanswered.

---

## Summary (as audited, before repairs)

| # | Statement | Status |
|---|---|---|
| Prop 2.1 | Topological properties | ✅ verified |
| Prop 2.2 | Hausdorff dimension | ✅ verified |
| Thm 3.1 | Uniform convergence of $A^{(\varphi)}_i$ | ✅ verified |
| Thm 3.2 | Leibniz rule | ⚠️ correct algebra, premise fails (G1) |
| Thm 4.1 | Fractal integration by parts | ❌ **false as written** (G2) |
| Thm 4.2 | Fractal Euler–Lagrange | ❌ depends on G2 |
| Thm 5.1 | Coercivity | ❌ not well-posed (G3) |
| Thm 5.2 | Fractal Lax–Milgram | ⚠️ classical theorem restated (G4); premises unestablished |
| Cor 5.1 | Existence of static solutions | ❌ depends on G3, G4 |
| Thm 6.1 | Hamilton equations | ⚠️ proof is an assertion (G7) |
| Prop 6.1 | Essential self-adjointness | ❌ circular (G5) |
| Thm 7.1 | Heisenberg evolution | ⚠️ conditional on G5 |
| Thm 7.2 | Exact reversibility | ❌ **contradicts Prop 8.1**; group law misstated (G6) |
| Prop 8.1 | Energy conservation $O(\Delta t^2)$ | ⚠️ no proof given; claim itself is standard |
| Thm 8.1 | Continuum limit of the automaton | ❌ proof is an instruction (G7) |
| — | Appendices A, B, C | ❌ one-line placeholders |

**3 verified · 5 conditional · 8 broken or absent.**

---

## What this does and does not mean

**It does not mean the programme is wrong.** The question the document asks —
whether a covariant variational calculus can be built on a self-similar
fractal — is a real question with a real literature, and the answer is broadly
yes. Kigami, Strichartz and Cipriani–Sauvageot provide the tools.

**It means this document is the wrong instrument for it**, and the project
already contains the right one. `..._Covariante_v1.3.tex` builds the energy
form via Dirichlet forms, separates toroidal topology from fractal measure
explicitly — the exact confusion behind G1 — and closes with a checklist of
objections. `..._Covariante_v2.tex` uses Cipriani–Sauvageot derivations, which
is how a gauge connection is correctly introduced on a space with no tangent
bundle.

**Recommended next steps**, none taken here:

1. **Mark the 1.1 superseded** by v1.3 and redirect the foundations README's
   reading order accordingly. It is currently listed first.
2. **Audit v1.3 next**, which is now the load-bearing document. Its Dirichlet-form
   route avoids G1 by construction; the open questions there will be whether the
   energy form is closable and whether the gauge perturbation is relatively
   bounded — genuinely different questions from the ones asked here.
3. **Fix $\mathfrak{g}$** to $(i\mathbb{R})^7$ wherever the group is $U(1)^7$,
   in all three documents.
4. **Delete or prove Thm 7.2.** The "no numerical noise" clause is false and
   contradicts the document's own Prop 8.1.

## Reproducing the numeric checks

```python
import math
phi = (1+5**0.5)/2; L = math.log(phi)
7**(1/7)                      # 1.320469  -> phi exceeds it, so totally disconnected
L, L*L, math.exp(-L*L)        # 0.481212, 0.231565, 0.793291  (Thm 3.1 majorant)
1/(1-math.exp(-L*L))          # 4.8377    (sup|A_i| <= 4.8377 * phi^-i)
math.log(7)/L                 # 4.0438    (Hausdorff dimension)
```
