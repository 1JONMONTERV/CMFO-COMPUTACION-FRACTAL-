# python/ — Bitcoin nonce constraint system

**Purpose.** Reduce the SHA-256d nonce search space with algebraic and
empirical constraints instead of brute force. This is the most active code in
the repository and the only tree with a passing test suite.

**Status: Active.** 42/42 tests pass in ~1s. The *implementation* is sound;
several *claims made about it elsewhere* are not — see Gotchas.

## Key files

- `cmfo/bitcoin/byte_constraint_graph.py` — per-byte domains over the 80-byte
  header with Fixed/Range/XOR/ADD constraints and AC-3 propagation. The core.
- `cmfo/bitcoin/nonce_restrictor.py` — `build_header`/`parse_header`, and the
  empirical percentile ranges (`:95-110`).
- `cmfo/bitcoin/sha256_structural.py`, `sha256_inverse.py`,
  `sha256_sat_complete.py` — structural analysis, round inversion, full
  SHA-256d in Z3.
- `solve_hybrid_math.py`, `mine_real_bitcoin.py`, `mine_*.py` — solvers and
  miners at the top level.
- `tests/test_bitcoin_constraint_max_rigor.py` — the spec. Uses real block
  ground truth (genesis included); a constraint that excludes a real nonce is
  a bug.

## How to run

```bash
cd python
../.venv/bin/python -m pytest                                  # all, ~1s
../.venv/bin/python -m pytest tests/test_universal_7d.py       # one file
../.venv/bin/python -m pytest -k genesis                       # one test
../.venv/bin/python validate_real_coverage.py                  # coverage check
```

Run pytest **from this directory** — `pytest.ini` here sets `testpaths = tests`
and the tests `sys.path.insert` this directory so `import cmfo` resolves to
`python/cmfo`.

## Gotchas

- **`import cmfo` is ambiguous repo-wide.** Three other packages share the
  name: `bindings/python/cmfo` (the published `cmfo-fractal`),
  `attic/cmfo_cognition` if ever restored, and the root `cmfo/`. From this
  directory you get `python/cmfo`. Collapsing them is deferred work.
- **`z3-solver` is not installed** in `.venv`. Every SAT path
  (`solve_hybrid_math.py`, `solve_pure_math.py`, `mine_sat_optimized.py`,
  `cmfo/bitcoin/sha256_sat_complete.py`, `sha256_inverse.py`) needs
  `pip install z3-solver`. `mine_real_bitcoin.py` also needs `requests`.
- **`pytest.ini` writes `pytest-results.xml`** here on every run. Now
  gitignored; don't commit it.
- **The empirical reduction does not hold.** `validate_real_coverage.py`
  reports 65/100 real nonces covered at 2.15x (conservative) and **8/100 at
  27.37x** (aggressive). The root `README.md` claims 27.37x at 100% coverage.
  The ranges are per-byte percentiles of a 100-block sample, so they discard
  real nonces at the same rate they shrink the space. Correcting the README is
  tracked in `docs/INDEX.md`.
- **The "gradient" in `solve_hybrid_math.py:95-99`** is
  `1/(1+abs(hash_int-target_int))`, and every candidate is hashed anyway
  (`:125-145`) — it is filtered brute force, not guided search. Its demo runs
  at `difficulty = 8` zero bits, roughly 256 expected tries.

## Related

`src/` (C99 core reached via `cmfo/wrapper.py` ctypes), `docs/foundations/`
(the mathematics), `bindings/python/` (the published package).
