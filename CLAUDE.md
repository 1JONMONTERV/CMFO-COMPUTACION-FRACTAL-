# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Orientation

This repo is a large, loosely organized accumulation of experiments (docs, reports, `d2x_*` pilot folders, demos, `.bat` scripts, committed DBs/CSVs/binaries). Most of it is not wired into any build or test. The **active work** (per README and recent commits) is the Bitcoin "mathematical mining" system under `python/`. Most docs and comments are in Spanish.

## Commands

The active test suite lives in `python/tests/` and must be run from `python/` (its `pytest.ini` sets `testpaths = tests`; tests do `sys.path.insert` of `python/` so `import cmfo` resolves to `python/cmfo`).

```bash
cd python
../.venv/bin/python -m pytest                                   # all tests (~1s)
../.venv/bin/python -m pytest tests/test_universal_7d.py        # one file
../.venv/bin/python -m pytest tests/test_bitcoin_constraint_max_rigor.py -k genesis   # one test by name
```

- `pytest.ini` always writes `pytest-results.xml` into `python/` (not gitignored) — delete it rather than committing it.
- The repo-root `pyproject.toml` pytest config (`testpaths = ["tests"]`) and `run_tests.bat` point at a root `tests/` directory that was **deleted** in commit 3f89302. Don't run pytest from the repo root.
- The `.venv` at the root has numpy/pytest/pytest-cov but **not** `z3-solver`; the SAT/solver scripts (`solve_hybrid_math.py`, `solve_pure_math.py`, `mine_sat_optimized.py`, `cmfo/bitcoin/sha256_sat_complete.py`, `sha256_inverse.py`) need `pip install z3-solver`. README also lists `requests` for the real miner.

Running the main entry points (from `python/`):

```bash
python solve_hybrid_math.py     # hybrid algebraic-constraint + gradient nonce solver (demo)
python mine_real_bitcoin.py     # miner against a block template / pool
python analyze_real_nonces.py   # empirical analysis over bloques_100.csv
python validate_real_coverage.py
```

C core (CMake): the root `CMakeLists.txt` builds `cmfo_core` from `src/*.c` + `include/`, but ends with `add_subdirectory(tests)`, which no longer exists — configuring will fail until that line is removed/guarded. CI's invocation for reference:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED=ON -DENABLE_CUDA=OFF
cmake --build build --config Release
```

Formatting: `.pre-commit-config.yaml` runs clang-format (C/C++, config in `.clang-format`) plus whitespace/YAML/large-file hooks. `black` is the declared Python formatter (dev extra).

## Architecture

### Multiple, unrelated `cmfo` packages

There are several packages named `cmfo`; they are not the same code and do not import each other. Know which one you're in:

| Location | What it is |
|---|---|
| `python/cmfo/` | **Active.** `bitcoin/` (nonce constraint system) and `universal/` (7D/octonion math). `wrapper.py` is a ctypes binding to the C `cmfo_core` lib built into `./build/`. Package metadata here: `cmfo-universe`. |
| `bindings/python/cmfo/` | Older/larger SDK published to PyPI as `cmfo-fractal` (via `.github/workflows/publish-pypi.yml`, sdist built from `bindings/python`). Algebra, compiler/JIT (CUDA codegen), crypto, fractal_sha256, etc. |
| `cmfo/` (repo root) | Separate "cognitive" package (decision, ingest, grammar, memory, compliance, …) used by the `d2x_*` pilots and root-level `cmfo_*_ai.py` scripts. |
| `sdks/python/`, `python/cmfo_universe/` | Small ctypes SDK wrappers. |

The root `setup.py` packages `bindings/python` (with an optional NVRTC extension when `CUDA_PATH` is set); the root `pyproject.toml` claims `packages = ["cmfo"]` (the root package). These are inconsistent — check which one a task actually concerns before touching packaging.

### Bitcoin nonce system (`python/`)

The pipeline reduces the 2^32 nonce search space using constraints rather than brute force:

1. **Empirical data** — `bloques_100.csv` (real blocks 905462–905561) → `analyze_real_nonces.py` / `load_blocks.py`; results in root `nonce_analysis_real.json`.
2. **Constraint model** — `cmfo/bitcoin/byte_constraint_graph.py`: per-byte domains of the nonce with Fixed/Range/XOR/ADD constraints and AC-3 propagation. `nonce_restrictor.py` builds headers (`build_header`/`parse_header`) and derives empirical restrictions (`NonceRestrictor`, `analyze_block`).
3. **SHA-256 modeling** — `sha256_structural.py`, `sha256_inverse.py` (round inversion), `sha256_sat_complete.py` (full SHA-256d in Z3).
4. **Solvers/miners** — top-level scripts in `python/` (`solve_hybrid_math.py`, `mine_*.py`) combine algebraic constraints (parity, mod-4 congruence, byte ranges, XOR invariant) scaled by difficulty level, with gradient-guided search.
5. **GPU** — `cmfo/bitcoin/cuda_kernels.py`, `src/sha256_benchmark.cu`, and `benchmark_*_cuda.py` are optional; CUDA build scripts are Windows `.bat`/`.ps1`.

`tests/test_bitcoin_constraint_max_rigor.py` defines the required behavior using real block ground truth (genesis block etc.) — a correct constraint must never exclude a real block's nonce, so treat these tests as the spec when changing constraints.

### Native code

- `src/` + `include/` — C99 core: 7×7 matrix ops (mul/det/inv), tensor7, soliton. CUDA kernels in `cuda/` and `src/*.cu` (gated by `-DENABLE_CUDA=ON`, default arch 86).
- `core/` — a separate C++17 CMake project (`core/language/matrix_engine.cpp`) with its own `core/tests/`.
- Many build scripts and committed binaries (`*.dll`, `.pyd`) are Windows/MSVC-specific; on macOS/Linux use CMake.

### CI caveats

`.github/workflows/ci.yml` and `coverage.yml` `cd python` and run `python setup.py build_ext --inplace` then pytest; several steps use `|| true`, so CI green does not imply tests pass. `publish-pypi.yml` publishes on every push to `main`.

## Contribution rules (from CONTRIBUTING.md)

- Core kernel logic must be deterministic: no `random()` in the core kernel; results should be bit-exact across x86_64/ARM64.
- Update `README.md`/`docs/` when public APIs change.
