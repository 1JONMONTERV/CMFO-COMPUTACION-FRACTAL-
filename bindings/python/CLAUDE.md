# bindings/python/ — the published package

**Purpose.** The `cmfo-fractal` distribution on PyPI: algebra, core geometry,
compiler/JIT with CUDA codegen, crypto and `fractal_sha256`, compression,
physics, logic, layers.

**Status: published, lightly tested.** This is what users actually install.
`.github/workflows/publish-pypi.yml` builds an sdist from this directory. Since
the December 2026 cleanup it triggers on **releases and manual dispatch only**
— previously every push to `main` published.

## Key files

- `cmfo/__init__.py` — the public surface (`PHI`, `fractal_product`, …).
- `cmfo/core/` — `geometry`, `gamma_phi`, `phi_math`, `t7_tensor`, `matrix`,
  `native_lib`, `gpu`.
- `cmfo/algebra/fractal_ops.py` — `fractal_product(x,y) = x^(log_φ y)`, with
  doctests.
- `cmfo/compiler/` — IR, graph, JIT, `codegen/cuda.py`.
- `cmfo/crypto/`, `cmfo/fractal_sha256/` — SHA-256d work, separate from
  `python/cmfo/bitcoin/`.
- `cmfo/apps/cli.py` — the console entry point.

## How to run

```bash
cd bindings/python
../../.venv/bin/python -c "import cmfo; print(cmfo.__version__)"
python -m build --sdist          # what CI publishes
```

## Gotchas

- **`cmfo/apps/cli.py:112-118` shells out to repo-root scripts** with
  `os.system("python infinite_generator.py")` and three others
  (`demo_resolution.py`, `demo_virtual_ram.py`, `demo_fractal_zip.py`). These
  resolve against the **current working directory**, so the CLI only works
  when run from the repository root — and those four scripts were deliberately
  left at the root during the cleanup for exactly this reason. Don't move them
  without fixing the call sites.
- **Name collision.** `import cmfo` here is *not* `python/cmfo` nor the root
  `cmfo/`. Three packages share the name; which one you get depends on
  `sys.path`. Collapsing them is deferred work.
- **`core/gamma_phi.py:15` — `gamma_step` is elementwise `math.sin(x)`** with
  a JIT fast path. No `gamma_inverse` exists anywhere in the repository,
  despite `docs/experimental/claims_audit.md` recording it as "validado, error
  < ε_machine". Treat the reversibility claim as unsupported.
- Version strings disagree across `pyproject.toml` (1.1.0), `cmfo/__init__.py`
  (1.1.0) and the root `pyproject.toml` (1.3.0) / `setup.py` (3.1.0).
- Committed `.pyd` binaries here are untracked as of the cleanup but remain on
  disk.

## Related

`python/` (the active Bitcoin work, different package), `src/` (the C core),
`docs/foundations/` (the mathematics).
