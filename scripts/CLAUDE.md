# scripts/ — build and maintenance scripts

**Purpose.** Build helpers for the native core, the documentation build, and
the Windows batch scripts collected out of the repository root.

**Status: mixed.** `build_docs.sh` is current. The native build scripts are
mostly Windows/MSVC and are not exercised on macOS or Linux.

## Key files

- `build_docs.sh` — compiles the LaTeX corpus (`docs/foundations/*.tex`, the
  master document, the whitepaper) and reports pass/fail per document. Needs
  `latexmk`; exits 0 with a message when it is absent, so it is safe in CI.
- `build_native.sh` / `build_native.ps1` / `build_all.bat` — native builds.
- `build_pypi.bat`, `deploy.bat`, `compile_cpp_matrix.bat`,
  `build_native_benchmark.bat`.
- `windows/` — 19 `.bat`/`.ps1` files moved here from the repository root.

## How to run

```bash
bash scripts/build_docs.sh          # from the repo root
bash scripts/build_docs.sh --keep   # keep .build-docs/ for the logs
```

## Gotchas

- **`windows/` scripts assume the repository root as working directory.** All
  19 referenced paths like `kernel_cmfo.cu` and `python benchmark_cuda_native.py`
  relative to the root. Each had `cd /d "%~dp0..\.."` injected at the top when
  it moved, so double-clicking still works — but **this was never tested on
  Windows**, only reasoned about. Verify before relying on one.
- Those scripts call the root-level Python files that stayed behind
  (`benchmark_cuda_native.py` and others). If you move a root script to
  `attic/`, check `scripts/windows/` for callers first.
- `build_docs.sh` builds each document from its own directory so `\input`
  paths resolve; it does not fix LaTeX errors, only report them. All 8
  documents currently compile (verified 2026-12-18 on TeX Live 2026); it
  exits non-zero if any stops doing so.
- Nothing here is wired into `.github/workflows`. CI invokes `cmake` directly.

## Related

`src/` and `core/` (what the native scripts build), `docs/foundations/` (what
`build_docs.sh` compiles), `attic/legacy_scripts/` (retired deploy scripts).
