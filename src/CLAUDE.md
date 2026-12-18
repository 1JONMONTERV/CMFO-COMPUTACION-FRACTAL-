# src/ — C99 numerical core

**Purpose.** Exact 7×7 matrix algebra (multiply, determinant, inverse),
rank-2 tensors and soliton routines. Built as `cmfo_core` (static) and
optionally `cmfo_core_shared`, which the Python ctypes wrappers load.

**Status: builds and links.** Configuration was broken until the December 2026
cleanup — the root `CMakeLists.txt` ended with an unguarded
`add_subdirectory(tests)` and commit 3f89302 had deleted `tests/`. It is now
guarded, so the library builds; **there are no C tests running.**

## Key files

`cmfo_core.c`, `cmfo_mat7.c`, `cmfo_mat7_mul.c`, `cmfo_mat7_det.c`,
`cmfo_mat7_inv.c`, `cmfo_tensor7.c`, `cmfo_soliton.c`. Headers in
`../include/`. CUDA sources (`cmfo_kernel.cu`, `minimal.cu`,
`sha256_benchmark.cu`) and `../cuda/` are gated behind `-DENABLE_CUDA=ON`.

## How to build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED=ON -DENABLE_CUDA=OFF
cmake --build build
```

From the repo root. Produces `libcmfo_core.a` and, with `BUILD_SHARED=ON`,
`libcmfo_core.{dylib,so}` / `cmfo_core.dll`.

## Gotchas

- **No test coverage at all right now.** The C tests (`test_mat7_det.c`,
  `test_mat7_inv.c`, `test_tensor7.c`, `test_soliton_collision.c` and others)
  were deleted in 3f89302 along with `tests/CMakeLists.txt`. Restoring them is
  deferred work — until then, "the 7×7 determinant and inverse are exact" is
  an untested claim, not a verified one.
- **CUDA defaults to architecture 86** and is skipped entirely if `nvcc` is
  absent, with a warning rather than an error.
- **`../core/` is a different project** — C++17, its own `CMakeLists.txt`,
  `matrix_engine.cpp`. Don't confuse the two.
- The ctypes loaders in `python/cmfo/wrapper.py` search `./build/` and
  `../build/` relative to the **current working directory**, not the module.
  Run from the repo root or the library will not be found.

## Related

`../include/` (public headers), `../core/` (separate C++ engine),
`python/cmfo/wrapper.py` and `bindings/` (callers).
