# examples/ — runnable demos and datasets

**Purpose.** Demonstrations of tensor operations, φ-logic, fractal
compression and memory, hash-database lookup, and the fractal-torus mining
experiments. `README.md` here lists each with expected output.

**Status: unverified.** These are not part of any test suite and nothing runs
them in CI. Expect some to fail against the current packages — they were
written against several different `cmfo` namespaces over time.

## Key files

- `basic_tensor.py`, `02_tensor7_basic.py`, `matrix_operations.py`,
  `phi_logic_demo.py` — small, most likely to still work.
- `03_determinism_test.py`, `06_compression_test.py`,
  `verify_fractal_sha256.py`, `verify_hash_rigor.py` — verification-flavoured
  demos. Named `test`/`verify` but **not** pytest tests.
- `run_fractal_torus_2pow32.py`, `run_gold_search.py`, `run_midstate_opt.py`,
  `run_fractal_mining.py` — the heavier mining experiments.
- `getting_started.ipynb`.

## Datasets committed here

`fractal_universe_2pow32.bin`, `hash_db_hashes_by_i.bin`,
`hash_db_prefix_index.bin`, `hash_db_prefix_lists.bin`,
`fractal_torus_512.npy`, `fractal_torus_state.pbm`, `golden_solutions.json`,
`hash_lookup.json`. These stayed tracked during the cleanup — the demos read
them, so they are inputs, not build artifacts. Several are multi-megabyte.

## How to run

```bash
PYTHONPATH=bindings/python .venv/bin/python examples/basic_tensor.py
```

From the repo root. Check which `cmfo` a given example expects before running
it — the import may resolve to `bindings/python/cmfo`, `python/cmfo` or the
root `cmfo/` depending on `sys.path`.

## Gotchas

- **Some scripts write files into this directory** (regenerating `.bin`/`.npy`
  databases). Check `git status` afterwards so a regenerated dataset is not
  committed by accident.
- The long-running torus and gold-search scripts have no progress bound in
  their default configuration.
- Nothing here is evidence for a claim. If an example demonstrates something
  worth relying on, it belongs in `python/tests/` as a real test.

## Related

`python/` (the tested code), `bindings/python/` (what most examples import),
`docs/project/` (the guides describing them).
