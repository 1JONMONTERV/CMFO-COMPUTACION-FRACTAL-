# CMFO — Diagnosis

**Date:** 2026-12-18 · **Commit:** `03a6589` · **Baseline tag:** `pre-cleanup-2026-12-18`

Where this repository actually stands, separating what is demonstrated from
what is asserted. Every claim below names the command that produced it, so any
line can be re-checked rather than taken on trust.

Written after the December 2026 cleanup pass. The structural findings are
marked **fixed** or **open**; the substantive ones are not affected by the
cleanup either way.

---

## Verdict

The repository contains **one genuinely valuable asset and one serious
liability, and they are entangled.**

The asset is `docs/foundations/`: ~1,500 lines of LaTeX developing variational
calculus and spectral geometry on the fractal set $T^7_\varphi$, with
definitions stated before theorems and the right literature behind it (Kigami,
Strichartz, Hutchinson). It is independent of everything below, and it is the
only part of the repository worth building on.

A proof audit of its main document ([`PROOF_AUDIT.md`](docs/foundations/PROOF_AUDIT.md),
2026-12-18) found that document's calculus does **not** hold: it differentiates
with classical partial derivatives on a set it has just proved totally
disconnected, so 8 of its 16 statements are broken or absent and only 3 are
verified. The programme itself is not thereby refuted — the repository already
contains the correct instrument, `..._Covariante_v1.3.tex`, built on Dirichlet
forms, which is now canonical and awaits its own audit. So the asset is real but
thinner than it looked: a sound question, the right tools on the shelf, and one
of three treatments shown to be the wrong one.

The liability is that the repository's most prominent claims are refuted by its
own tooling, and the arithmetic in its flagship physics document fails on a
calculator. A reviewer who opens `README.md` or the Theory of Everything will
disprove something within five minutes and stop reading — before ever reaching
the foundations.

Working code exists and is tested, but it is a constraint-propagation toolkit,
not the breakthrough the surrounding documents describe.

---

## What verifiably works

| Thing | Evidence |
|---|---|
| **SHA-256d + header round-trip** against the real genesis block | `cd python && pytest` → 42 passed |
| **AC-3 byte-constraint propagation** (`byte_constraint_graph.py`) | 22 of those 42 tests |
| **7D / octonion algebra module** (`cmfo/universal/`) | the other 20 tests |
| **C99 7×7 matrix core** compiles and links | `cmake --build` → `libcmfo_core.dylib` |
| **LaTeX corpus compiles** — 8/8 documents | `bash scripts/build_docs.sh` → exit 0 |
| **`cmfo-fractal`** publishes to PyPI | `.github/workflows/publish-pypi.yml` |
| **`web/`** Docusaurus site has real content | `docs/showcase/`, `FractalChart.js` |

That is the whole of it. 42 passing tests over roughly 700 lines, plus a C
library with **no tests at all**.

---

## What is refuted

These are not matters of interpretation. Each is a stated claim contradicted by
running the repository's own code.

### 1. The nonce reduction — contradicted by its own validator

`README.md` advertises "Reducción 27.37x validada" and "Cobertura 100%
garantizada".

```
$ cd python && python validate_real_coverage.py
Factor reducción:  2.15x    Nonces cubiertos:  65/100 (65.0%)   [conservative]
Factor reducción: 27.37x    Nonces cubiertos:   8/100 ( 8.0%)   [aggressive]
```

At the advertised 27.37x, the filter **discards 92 of 100 real block nonces.**

The mechanism is in `python/cmfo/bitcoin/nonce_restrictor.py:95-110`: per-byte
P05–P95 and P25–P75 percentile ranges taken from a 100-block sample. For
uniformly distributed nonces the retained fraction is the product of the range
widths — 46.5% and 3.7% respectively. **A percentile filter cannot shrink a
uniform search space without discarding candidates at the same rate.** The 8/100
is not a bug to fix; it is the method measuring itself correctly.

> **Status: open.** The code is honest; the README is not. Correcting it is
> deferred work. A one-line note was added to `README.md` pointing here.

**Follow-up, 2026-12-18 — tested directly.** The 100 real nonces *do* show a
genuine non-uniformity in the low byte (KS $D=0.2344$, $p<0.0001$; 72/100 below
128), while the full 32-bit value is uniform (KS $p=0.65$). So there is a real
statistical signal, and anyone who reported one was not imagining it.

It confers no mining advantage. `python/test_nonce_structure_falsification.py`
hashes 400,000 nonces against a real header and splits them by that same low-byte
range:

| group | n | mean leading zeros | ≥16 zeros |
|---|---|---|---|
| low byte < 128 | 200,064 | 0.9971 | 4 |
| low byte ≥ 128 | 199,936 | 1.0016 | 3 |

Mann-Whitney $p=0.135$; chi-square on $P(\ge 16)$ $p=1.0000$; observed
$P(\ge16\text{ zeros}) = 1.75\times10^{-5}$ against $2^{-16}=1.53\times10^{-5}$.

The reason the signal is useless: it describes **how miners searched**, not
**which nonces are valid**. A reported nonce is wherever some miner's enumeration
halted — ASICs sweep ranges in hardware order and roll extranonce — so the
distribution of *found* nonces reflects search order. The set of *valid* nonces
is fixed by SHA-256d and is uniformly scattered. Per-trial success probability is
$2^{-k}$ for every nonce, which is what the table measures.

### 2. The "mathematically guided search" is filtered brute force

`solve_hybrid_math.py:95-99` defines its gradient as:

```python
gradient = 1.0 / (1.0 + distance)   # distance = abs(hash_int - target_int)
```

SHA-256 is designed to have no exploitable relationship between input
neighbourhood and output distance, so this quantity carries no search
information. And it is not used to direct anything: `:125-145` enumerates
candidates and hashes every one, returning the first that clears the target.
The "best gradient" is tracked and discarded.

The demo that produced the advertised nonce `0x00000614` runs at
`difficulty = 8` zero bits — about 256 expected tries.

> **Status: open.**

### 3. $\alpha^{-1} = 4\pi\varphi^3$ — off by a factor of 2.57

`docs/theory/latex_source/02-physics/04-fine-structure.tex` derived
$\alpha^{-1} = 4\pi\varphi^{3}$ and printed `137.035999084(3)`, claiming a
CODATA match to $2.1\times10^{-12}$.

```
$ python -c "import math; p=(1+5**0.5)/2; print(4*math.pi*p**3)"
53.23200015288125
```

The measured value is $137.035999084(21)$. The CODATA digits had been
transcribed beneath the formula, not computed from it.

Related: solving $\varphi^{-n} = \alpha$ gives $n = 10.2247$ — not an integer,
and a non-integer mode index is meaningless in the construction. Fitting a
prefactor to force an integer reintroduces precisely the free parameter the
framework claims to eliminate.

> **Status: fixed in the document.** Section retitled "(refuted)", the claim
> withdrawn in place with the check alongside it, and the abstract no longer
> presents it as a prediction.

### 4. Three unicity "theorems" are false as written

`01-fundamentals/03-unicity-theorems.tex` states 20 theorems and says proofs
are "in the Appendices". **No proof of any of the 20 exists anywhere in the
repository**, and the sole appendix concerns metaphysical limits.

| | Claim | Fact |
|---|---|---|
| **Thm 1.3** | $[e_i,e_j]=\varphi^{-(i+j)}e_{(i+j)\bmod 7}$ closes a Lie algebra | The RHS is symmetric in $i,j$, so it is not a bracket; $[e_i,e_i]\neq 0$ breaks alternativity |
| **Thm 1.4** | $E_0(d)=\sum_{i=0}^{d-1}\varphi^{-i}$ is minimised at $d=7$ | Strictly increasing sum of positive terms → minimised at $d=1$; converges to $\varphi^2\approx2.618$ |
| **Thm 1.12** | $\sum_{i=0}^{6}\varphi^{-i}=\varphi^{-3}$ | $2.5279 \neq 0.2361$; impossible for any $\varphi>1$, since the $i=0$ term alone is 1 |

> **Status: fixed in the document.** Demoted to `conjecture` with the
> counter-argument attached to each, plus a status notice on the section.

### 5. The reversible operator has no inverse, and is `sin(x)`

`docs/experimental/claims_audit.md` records "FASE-1 CERRADA": $\Gamma_\varphi$
reversible, `gamma_inverse` "validado, error < ε_machine", roundtrip
$6.9\times10^{-18}$.

```
$ grep -rn 'gamma_inverse' --include='*.py' .
0
```

No `gamma_inverse` exists. And `bindings/python/cmfo/core/gamma_phi.py:15`
reduces, past the JIT path, to:

```python
return [math.sin(x) for x in v]
```

Elementwise sine, invertible only on $[-\pi/2,\pi/2]$. A roundtrip error of
$10^{-18}$ through `arcsin(sin(x))` on a small domain is a property of IEEE-754,
not evidence of a novel reversible operator.

> **Status: open.** Documented in `bindings/python/CLAUDE.md`.

### 6. The certificates certify nothing

- `docs/reports/VERIFICATION_CERTIFICATE.md` — self-signed by an "Automated
  Verification Agent", with the literal string `SHA256-VERIFIED-1.0.0-GOLD`
  where a digest belongs. It also reports the muon mass "derived" to ±1.5% from
  a fitted exponent $\varphi^{-45}$.
- `docs/project/REPRODUCIBILITY.md` and `attic/reproductions/systems/antigravity.md`
  — claim a 95% pass rate citing `tests/test_geometric_foundation.py` and
  `tests/test_linguistic_certification.py`. **Commit `3f89302` deleted both**,
  along with 62 other files. The one documented reproduction cannot be
  reproduced.

> **Status: open**, flagged in `docs/INDEX.md`. These damage credibility more
> than having no certificate would.

---

## Structural state

| Issue | Status |
|---|---|
| Root CMake failed to configure (unguarded `add_subdirectory(tests)`) | **Fixed** — builds |
| Stray `D:/CMFO_DATA/` from a Windows path; 19 tracked build binaries | **Fixed** |
| PyPI published on **every push to main** | **Fixed** — releases only |
| 4 of 8 LaTeX documents failed to compile | **Fixed** — 8/8 |
| ~40 root dirs, 93 loose files, two Docusaurus scaffolds | **Fixed** — 21 / 20 |
| **64 files deleted in `3f89302`**, including all C tests and `tests/CMakeLists.txt` | **Open** |
| **Three packages named `cmfo`**; root `pyproject.toml` and `setup.py` name different ones | **Open** |
| **3× `\|\| true` in `ci.yml`** — CI can pass while tests fail | **Open** |
| `z3-solver` absent, so every SAT path is unrunnable | **Open** |
| `src/` has **zero test coverage** — "exact 7×7 determinant" is untested | **Open** |
| `.venv` broken: TeX install removed Homebrew `python@3.13` | **Open** — rebuild on 3.15 verified working |

---

## Content requiring care

`docs/experimental/archived_claims/` holds unreviewed `.docx`/`.pdf` manifestos:
particle masses as $m_P\varphi^{-n}$ with per-particle fitted exponents, the
Standard Model declared refuted, a fractal genetic code.

One is different in kind. `Parte_5_Manifiesto_Ley_Fractal_Curacion_VIH.docx`
describes a protocol claiming to cure HIV with gold nanoparticles and seaweed
extract, asserting viral replication ceases within 48 hours and that
antiretrovirals become unnecessary. This is unvalidated and contradicts
established medicine; acting on it could cost someone their life.

Per your decision the file stays, with a warning. **Done 2026-12-18:**
[`docs/experimental/archived_claims/WARNING.md`](docs/experimental/archived_claims/WARNING.md)
states, in Spanish and English, that nothing in the folder is medical advice,
names the HIV document explicitly, and says plainly not to stop or alter
antiretroviral treatment.

The repository is **public**, so that document has been publicly visible
throughout. A disclaimer is weaker protection than removal for something that
reads as a clinical finding; the option to remove it remains open.

---

## What to do next

Ordered by value per effort.

1. ~~**Audit the 15 proofs in `CMFO_Fractal_Variational_Calculus.tex`.**~~
   **Done 2026-12-18 — [`docs/foundations/PROOF_AUDIT.md`](docs/foundations/PROOF_AUDIT.md).**
   Outcome: the chain does not hold, and breaks earlier than expected — the
   document differentiates with classical $\partial_{\theta_i}$ on a set it has
   just proved totally disconnected. 3 of 16 statements verified, 8 broken or
   absent; Thm 4.1 is false as written and Thm 7.2 contradicts Prop 8.1.
   **`..._Covariante_v1.3.tex` (Dirichlet forms) is now canonical.**
   *Next:* see [`docs/foundations/OPEN_PROBLEMS.md`](docs/foundations/OPEN_PROBLEMS.md).
   The branch-(A) gaps are solvable with existing $d$-set theory; the real
   open question is the spectral dimension of $T^7_\varphi$.
2. **Correct `README.md`.** It is the first thing anyone reads and it is the
   most clearly refuted document in the repository.
3. **Restore the 64 deleted files** from `3f89302^` and publish the real pass
   rate, failures included. This also restores C test coverage.
4. **Retract the certificates**, or replace them with CI output.
5. **Remove `|| true` from CI** so failures surface.
6. Rebuild `.venv` on Python 3.15; pin `z3-solver` and `requests`.
7. **`docs/CLAIMS.md`** — a standing claim → command → output registry, so this
   document doesn't have to be rewritten from scratch next time.

---

## How to re-run this diagnosis

```bash
cd python && python -m pytest                      # 42 passed
cd python && python validate_real_coverage.py      # 65/100 and 8/100
python -c "import math;p=(1+5**0.5)/2;print(4*math.pi*p**3)"   # 53.232
grep -rn 'gamma_inverse' --include='*.py' .        # no matches
git show 3f89302 --name-only --diff-filter=D | wc -l           # 64
grep -c '|| true' .github/workflows/ci.yml         # 3
bash scripts/build_docs.sh                         # 8/8 OK
cmake -S . -B build -DBUILD_SHARED=ON -DENABLE_CUDA=OFF && cmake --build build
```

Python commands assume a working venv — see the `.venv` row above.
