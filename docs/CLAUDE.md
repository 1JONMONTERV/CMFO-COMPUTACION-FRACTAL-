# docs/ — documentation corpus

**Purpose.** All project documentation: the mathematical foundations, specs,
exploratory theory, guides, historical reports, and imported archived material.

**Status: mixed, and the mix matters.** Read `INDEX.md` before citing anything
from here — it sorts every subtree into a tier that says how much weight it can
carry.

## Orientation

| Path | Tier | Note |
|---|---|---|
| `foundations/` | **Foundations** | Definitions and proofs. The defensible core. |
| `specs/`, `standards/`, `math/`, `*_SPEC.md` | **Specification** | Checkable against `python/` and `src/`. |
| `theory/` | **Theory** | Exploratory; four statements refuted in place. |
| `project/` | **Project** | Scope, roadmap, guides, manuals. |
| `reports/`, `audit/`, `blog/` | **Reports** | Past status, not current truth. |
| `experimental/archived_claims/` | **Archived** | Imported, unreviewed. See warning. |

## Gotchas

- **Reports are not evidence.** Several assert results the code does not
  support. `reports/VERIFICATION_CERTIFICATE.md` is self-signed with the
  literal string `SHA256-VERIFIED-1.0.0-GOLD` where a digest should be.
  `project/REPRODUCIBILITY.md` cites test files deleted in commit 3f89302, so
  its "95% pass rate" cannot currently be reproduced.
- **`theory/latex_source/cmfo-master.tex` has a status notice** for a reason:
  its 20 "theorems" are conjectures with no proofs anywhere in this
  repository, and four statements are false as written and annotated inline
  ($\alpha^{-1}=4\pi\varphi^{3}=53.232$, not $137.036$; Thm 1.3 symmetric;
  Thm 1.4 minimised at $d=1$; Thm 1.12 off by a factor of ten).
- **`experimental/archived_claims/` contains no medical advice.** One
  document describes a purported HIV cure. It is unvalidated and contradicts
  established medicine. Do not act on it or circulate it as a finding — it is
  kept only as a record. A `WARNING.md` inside that folder is deferred work.
- **Paths moved** in the December 2026 cleanup: 40 documents came here from
  the repository root into `project/` and `reports/`, and `formal/` was
  renamed `foundations/`. Older documents may reference the old locations.

## How to build

```bash
bash scripts/build_docs.sh   # from the repo root; needs latexmk
```

All 8 documents compile (verified 2026-12-18, TeX Live 2026). If one starts
failing, the log lands in `.build-docs/` with `--keep`.

## Related

`web/` is the live Docusaurus site. `attic/` holds the unwired code that much
of `reports/` narrates.
