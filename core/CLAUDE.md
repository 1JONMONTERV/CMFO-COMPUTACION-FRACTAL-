# core/ — separate C++17 engine

**Purpose.** A second native implementation, independent of `../src/`:
a C++17 matrix engine plus its own copy of the C sources and CUDA kernels.

**Status: standalone, not wired into the root build.** The root
`CMakeLists.txt` does **not** reference this directory — it compiles
`../src/*.c`. Nothing in `python/` or `bindings/` loads what this builds.
Treat it as a parallel track.

## Key files

- `CMakeLists.txt` — its own project (`cmfo_core`, C++17, shared library).
- `language/matrix_engine.cpp` / `.hpp`, `language/test_matrix.cpp`.
- `native/src/` — a **duplicate** of the C core in `../src/`
  (`cmfo_mat7*.c`, `cmfo_tensor7.c`, `cmfo_soliton.c`).
- `native/cuda/` — `cmfo_gamma_core.cu`, `cmfo_kernels.cu`,
  `theta_cmfo_kernel.cu`, `test_cmfo_gamma.cu`.
- `include/cmfo/cmfo.h` — the ABI header described in `../docs/project/BUILD.md`.
- `tests/test_basic.c`, `SCOPE.md`.

## How to build

```bash
cmake -S core -B build-core -DCMAKE_BUILD_TYPE=Release
cmake --build build-core
```

Separate build directory from the root project — they produce libraries with
the same name.

## Gotchas

- **Two copies of the C core exist**: `../src/` and `core/native/src/`. They
  are not kept in sync by anything. Check which one a change needs to land in,
  and consider whether the other has drifted.
- **Name clash**: both this project and the root project build a target called
  `cmfo_core`. Never configure them into the same build directory.
- `SCOPE.md` describes an ABI (`cmfo_init`, `cmfo_destroy`, error codes) that
  is largely aspirational — compare against `include/cmfo/cmfo.h` before
  relying on any of it.
- `../docs/project/BUILD.md` documents `make all` / `make core` / `make sdks`
  targets. There is no Makefile; use CMake.

## Related

`../src/` (the core the root build actually compiles), `../include/`,
`../cuda/`.
