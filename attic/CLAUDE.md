# attic/ — retired code, kept for provenance

**Purpose.** Everything that no build, test or published package references.
Moved here (never deleted) in the December 2026 cleanup so the active tree is
navigable.

**Status: inert by definition.** If something here were live, it would not be
here.

See `README.md` in this directory for the full table of what moved and why.

## How to work with it

- **Don't import across the boundary.** Active code must not depend on
  `attic/`. If you need something here, move it back out and give it a test in
  the same change — that is the rule for leaving the attic.
- **History is intact.** Everything arrived via `git mv`, so
  `git log --follow attic/<path>` shows the full history. The pre-cleanup
  state is tagged `pre-cleanup-2026-12-18`, and the move is a single
  revertable commit.
- **Expect breakage.** Several trees here were already failing before they
  moved: `d26_edu_pilot/test_d26.py` cannot import `curriculum_compiler`,
  `sdks/python/tests/test_cmfo.py` raises `ImportError: CMFOIntegrated`,
  `experiments/test_geometric_solver.py` wants a module
  (`cmfo.core.fractal_algebra_1_1`) that no longer exists. Moving them did not
  cause this.

## Gotchas

- **`root_scripts/` holds the four large `cmfo_*_ai.py` systems.** They are the
  subject of `docs/project/README_AI_MINING.md` and
  `docs/project/INDICE_MAESTRO_COMPLETO.md`, whose paths now point here.
- **`website/` is not the live site.** `web/` is. This was the stock
  Docusaurus duplicate.
- **`node/` and `sdks/` are not the published bindings.** Those are in
  `bindings/`, which is active.
- Fifteen root scripts deliberately did **not** move because live callers
  shell out to them — see `attic/README.md` and `bindings/python/CLAUDE.md`.

## Related

`attic/README.md` (the move table and the rule), `docs/INDEX.md` (where the
documentation that narrates this code now lives).
