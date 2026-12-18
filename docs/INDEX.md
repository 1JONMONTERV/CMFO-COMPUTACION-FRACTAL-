# Documentation index

> For the repository's overall state — what is demonstrated, what is refuted,
> and what to do next — see [`DIAGNOSIS.md`](../DIAGNOSIS.md) at the root.

A map of this repository's documentation, sorted by **what kind of thing it is**
rather than by date. The tiers below are the point of the index: they say how
much weight a document can carry.

| Tier | Meaning |
|---|---|
| **Foundations** | Definitions and proofs. The part that stands on its own. |
| **Specification** | Describes what the code actually does; checkable against it. |
| **Theory** | Exploratory. Conjectures, some refuted. Not evidence. |
| **Project** | Scope, roadmap, guides, manuals. |
| **Reports** | Historical narrative — status at a past moment, not current truth. |
| **Archived claims** | Imported material, unreviewed. See the warning below. |

---

## Foundations — start here

**[`foundations/`](foundations/README.md)** — analysis on the fractal set
$T^7_\varphi$: variational calculus, existence and uniqueness, Hamiltonian and
symplectic structure, and a spectral triple. Four LaTeX documents with
definitions and proofs, and a README stating exactly what is assumed, defined
and proved, including where the proofs are still sketches.

This is the only tier whose claims are argued rather than asserted — and the
only one with a **completed proof audit**: [`foundations/PROOF_AUDIT.md`](foundations/PROOF_AUDIT.md)
(2026-12-18). That audit found the 1.1 document's calculus does not hold (3 of
16 statements verified), and promoted the Dirichlet-form treatment
`..._Covariante_v1.3.tex` to canonical. Read the audit before citing anything
from this directory.

## Specification — what the code does

| Document | Covers |
|---|---|
| `CMFO_FRACTAL_ALGEBRA_1.1_SPEC.md`, `specs/` | The fractal algebra operations |
| `SHA256D_FRACTAL_SPEC.md` | SHA-256d treatment used by the Bitcoin work |
| `NUMERICAL_TOLERANCES.md` | Tolerance conventions for bit-exactness claims |
| `standards/CMFO_FORMAL_DEFINITION.md` | Formal definition of the framework |
| `math/axioms.tex`, `math/boolean_absorption.tex` | Axioms; boolean absorption |
| `../spec/` | `algebra.md`, `laws.md`, `metrics.md`, compression, encryption |

These are the documents worth checking against `python/` and `src/`, because a
mismatch between them and the code is a real bug in one or the other.

## Theory — exploratory

**[`theory/latex_source/cmfo-master.tex`](theory/latex_source/cmfo-master.tex)**
— "A Complete Fractal Theory of Everything". Carries a status notice: its
twenty "theorems" are conjectures with no proofs in this repository, and four
statements are false as written and annotated as such:

- $\alpha^{-1}=4\pi\varphi^{3}$ evaluates to $53.232$, not $137.036$ — **refuted**
- Theorem 1.3's bracket is symmetric, so it is not a Lie bracket
- Theorem 1.4's sum is increasing, so it is minimised at $d=1$, not $d=7$
- Theorem 1.12's identity is off by a factor of ten

Also here: `theory/` (39 files), `THEORY_*.md`, `CMFO_Whitepaper.tex`,
`theory_solitons.md`, `math_references.md`. Treat all of it as hypothesis.

## Project

**[`project/`](project/)** — 16 documents moved out of the repository root:
`SCOPE.md`, `VISION.md`, `ROADMAP.md`, `BUILD.md`, `FAQ.md`,
`KNOWN_LIMITATIONS.md`, `MANUAL_USUARIO.md`, `REPRODUCIBILITY.md`,
`INDICE_MAESTRO_COMPLETO.md`, `README_AI_MINING.md`, `README_UNIVERSAL.md`,
business and product notes.

> Two caveats. `REPRODUCIBILITY.md` cites test files deleted in commit
> 3f89302, so its "95% pass rate" cannot currently be reproduced.
> `INDICE_MAESTRO_COMPLETO.md` and `README_AI_MINING.md` describe root scripts
> that now live in `attic/root_scripts/`.

Operational guides: `guide/` (13), `manual/`, `INSTALLATION.md`, `adoption.md`,
`use_cases/`, `dev/`, `distribution/`, `api/`.

## Reports — historical

**[`reports/`](reports/)** — 37 documents: status reports, release notes,
executive summaries, discovery and dream logs, certificates.

> These record what was believed at a past moment. Several assert results that
> the current code does not support — `VERIFICATION_CERTIFICATE.md` is
> self-signed with the literal string `SHA256-VERIFIED-1.0.0-GOLD` in place of
> a digest. Read them as project history, not as evidence.

Also: `audit/`, `blog/`, `communication/`, `general/`, `science/`,
`computation/`, `products/`, `incoming/`.

## Archived claims — read the warning

**`experimental/archived_claims/`** (32 files) — imported `.docx`/`.pdf`
manifestos and a `.rar`, none peer-reviewed, several making extraordinary
claims (derivations of particle masses, refutation of the Standard Model).
`experimental/claims_audit.md` holds extracted text, and
**[`experimental/archived_claims/WARNING.md`](experimental/archived_claims/WARNING.md)**
states the caveats in Spanish and English.

> **Nothing in this directory is medical, health or safety advice.**
> `Parte_5_Manifiesto_Ley_Fractal_Curacion_VIH.docx` describes a purported HIV
> cure using gold nanoparticles and seaweed extract, asserting viral
> replication ceases and antiretrovirals become unnecessary. This is
> unvalidated, unreviewed, and contradicts established medicine. **Do not act
> on it, and do not circulate it as though it were a finding.** It is retained
> only as a record of the project's history.

## Site assets

`index.html`, `faq.html`, `citation.html`, `license.html`, `security.html`,
`contributing.html`, `vis_proof.html`, `css/`, `js/`. The live Docusaurus site
is `../web/`.

---

## Building the LaTeX

```bash
bash scripts/build_docs.sh          # reports which documents compile
bash scripts/build_docs.sh --keep   # keep .build-docs/ for the logs
```

Requires `latexmk`; the script skips cleanly without it.

**All 8 documents compile** as of 2026-12-18 (TeX Live 2026). Four were
failing beforehand — an unclosed `$`, three undeclared macros, and a
`revtex4` class no longer shipped with TeX Live — all fixed.

## Open documentation work

Tracked but not done:

1. Audit the 15 proofs in `foundations/CMFO_Fractal_Variational_Calculus.tex`.
   The two questions that decide the chain: is $H^{1,2}_\varphi$ complete, and
   is the coercivity constant bounded away from zero?
2. `CLAIMS.md` — a claim → command → output registry for the whole repository.
3. Correct `README.md`'s mining-reduction claims: `validate_real_coverage.py`
   reports 8/100 nonce coverage where the README states 100%.
4. A `WARNING.md` inside `experimental/archived_claims/` rather than only this
   index entry.
5. `scripts/check_numerics.py` — CI check that each numeric claim in the LaTeX
   equals its stated value.
