# attic/

Nothing in this directory is referenced by the build, the test suite, or the
packaged distributions. It is kept for provenance, not deleted.

**The rule:** a folder leaves the attic when something in it earns a test. If
you find yourself depending on code here, move it back out and give it
coverage in the same change — don't import across the boundary.

Everything here arrived via `git mv`, so `git log --follow <path>` still
shows the full history, and the whole move is one revertable commit. The
state before the cleanup is tagged `pre-cleanup-2026-12-18`.

## What's here and why

| Path | Why it moved |
|---|---|
| `experiments/` | 69 one-off analysis scripts; several fail to import (`cmfo.core.fractal_algebra_1_1`, `DeterministicRenderer` no longer exist) |
| `root_scripts/` | 34 loose `.py` files that were sitting in the repo root with no caller anywhere |
| `d20-cross-domain/` … `d30_desktop_ui/` | Eleven dated pilot folders (education, enterprise, compliance, UI). `d26_edu_pilot/test_d26.py` fails collection; `d20`/`d27_enterprise` collect zero tests |
| `website/` | A second Docusaurus scaffold, still carrying the stock tutorial pages and 2019–2021 sample blog posts. `web/` is the one with real content and is still live |
| `node/`, `sdks/` | Binding and SDK stubs. `sdks/python/tests/test_cmfo.py` fails on `ImportError: CMFOIntegrated`. The *published* bindings live in `bindings/`, which is **not** here |
| `cortex/`, `discovery/`, `architect/`, `theory/`, `apps/`, `benchmarks/`, `reproductions/`, `web_dashboard/` | Importable but untested, and nothing in the active tree calls them |
| `legacy_scripts/` | Was `tools/legacy_scripts/`; Windows deploy batch files and a dump of concatenated source |

## Caveats

- `root_scripts/` holds the four large `cmfo_*_ai.py` systems. They are the
  subject of `docs/project/README_AI_MINING.md` and
  `docs/project/INDICE_MAESTRO_COMPLETO.md`; those documents' paths now point
  here. Fifteen root scripts did **not** move because something still calls
  them — the packaged CLI (`bindings/python/cmfo/apps/cli.py`) shells out to
  four of them with `os.system("python <name>.py")`, and
  `run_master_validation.py` calls two more.
- Moving `website/` and `node/` meant two CI jobs lost their working
  directories; `.github/workflows/ci.yml` now has a single `web` job instead.
