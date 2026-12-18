# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Orientation

CMFO is a research repository with two distinct halves:

1. **A mathematical corpus** — `docs/foundations/`: variational calculus and
   spectral geometry on the fractal set $T^7_\varphi$, with definitions and
   proofs. This is the part that stands on its own and the best entry point.
2. **Code** — `python/` (Bitcoin nonce constraints, the only passing test
   suite), `src/` (C99 7×7 matrix core), `bindings/python/` (the published
   `cmfo-fractal` package).

Most documentation and comments are in Spanish. `docs/INDEX.md` maps the whole
documentation corpus into tiers that state how much weight each document
carries — read it before citing anything.

Folders have their own `CLAUDE.md`; they load automatically when you read
inside them and carry the detail this file omits.

**Read `DIAGNOSIS.md` first.** It records what is demonstrated versus asserted,
with the command behind each finding — including several prominent claims that
the repository's own code refutes.

## Commands

### Python tests — run from `python/`

```bash
cd python
../.venv/bin/python -m pytest                                  # 42 tests, ~1s
../.venv/bin/python -m pytest tests/test_universal_7d.py       # one file
../.venv/bin/python -m pytest -k genesis                       # one test
```

`python/pytest.ini` sets `testpaths = tests`, and the tests `sys.path.insert`
that directory so `import cmfo` resolves to `python/cmfo`. Running pytest from
the repo root picks up the wrong configuration.

### C core

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED=ON -DENABLE_CUDA=OFF
cmake --build build
```

### Documentation

```bash
bash scripts/build_docs.sh          # all 8 documents compile; needs latexmk
```

### Formatting

`.pre-commit-config.yaml` runs clang-format (config in `.clang-format`) plus
whitespace, YAML and large-file hooks. `black` is the declared Python
formatter.

## Layout

| Path | What it is |
|---|---|
| `docs/foundations/` | The mathematics. Definitions and proofs. Start here. |
| `docs/` | Full corpus; `docs/INDEX.md` is the map, `docs/theory/` is exploratory |
| `python/` | Bitcoin nonce constraint system. Active, tested |
| `bindings/python/` | The published `cmfo-fractal` PyPI package |
| `src/`, `include/`, `cuda/` | C99 core the root CMake build compiles |
| `core/` | A **separate** C++17 engine, not wired into the root build |
| `web/` | Live Docusaurus site |
| `examples/`, `scripts/`, `spec/`, `data/` | Demos, build scripts, specs, data |
| `attic/` | Retired code, kept for provenance. Nothing active depends on it |

## Gotchas

- **Three packages are named `cmfo`** — `python/cmfo`, `bindings/python/cmfo`
  and the root `cmfo/`. They are different code and do not import each other;
  which one `import cmfo` gives you depends on `sys.path`. The root
  `pyproject.toml` (`packages = ["cmfo"]`) and `setup.py` (packages
  `bindings/python`) disagree about which is installed. Collapsing them is
  deferred work.
- **`z3-solver` is not installed**; every SAT/solver path in `python/` needs
  it, plus `requests` for the real miner.
- **Several headline claims are not supported by the code.** The root
  `README.md` advertises a 27.37x nonce reduction at 100% coverage;
  `python/validate_real_coverage.py` reports **8/100**. The "gradient" in
  `solve_hybrid_math.py:95` is `1/(1+distance)` and every candidate is hashed
  anyway. In `docs/theory/`, $4\pi\varphi^3 = 53.232$, not $137.036$ — that
  document now carries a status notice and inline corrections. Don't repeat
  these numbers; check `docs/INDEX.md` first.
- **No C tests run.** Commit 3f89302 deleted 66 files including
  `tests/CMakeLists.txt`. The root CMake now guards that `add_subdirectory`,
  so the build works, but the 7×7 exactness claims are untested.
- **CI can be green while tests fail** — several steps in
  `.github/workflows/ci.yml` end in `|| true`.
- **PyPI publishing** is now releases and manual dispatch only; it previously
  fired on every push to `main`.
- **Windows batch scripts** live in `scripts/windows/` with a `cd` to the repo
  root injected. That injection is unverified on Windows.

## Contribution rules (from CONTRIBUTING.md)

- No `random()` in the core kernel; results should be bit-exact across
  x86_64 and ARM64.
- Update `README.md` and `docs/` when public APIs change.

## Deferred work

Tracked in `docs/INDEX.md` and the cleanup plan: audit the 15 proofs in
`docs/foundations/`, restore the deleted test tree, write a claims registry,
correct the README's mining figures, collapse the three `cmfo` packages,
remove `|| true` from CI, add `archived_claims/WARNING.md`, and add a numeric
check for the LaTeX constants.
