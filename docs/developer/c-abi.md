# C ABI & Auto-Generated Headers

`libexact` exposes a strict C99 / C++17 C ABI (`include/libexact.h`) compiled into:

- **Linux / macOS**: `lib/libexact.a` (static) and `lib/libexact.so` / `lib/libexact.dylib` (shared), plus `lib/pkgconfig/libexact.pc`.
- **Windows**: `lib/exact-static.lib` (static; define `-DEXACT_STATIC`) and `bin/exact.dll` + `lib/exact.lib` (shared).

## Header Generation & Drift Verification

`include/libexact.h` is comptime-reflected directly from `src/c_api.zig` by `tools/gen_headers.zig`. Never edit `include/libexact.h` manually:

```console
$ zig build gen-headers     # regenerate include/libexact.h
$ zig build check-headers   # fail if committed header differs byte-for-byte
$ zig build test-c-abi      # strict C99/C++17 syntax + static/shared smoke tests
```

## Safety Guarantees

- Every pointer parameter in `exact_*` C ABI functions is nullable and validated before dereferencing (returning `EXACT_STATUS_INVALID_ARG` on `NULL`).
- Every `enum(c_int)` is non-exhaustive so arbitrary C integer values never trigger Undefined Behavior.
- Zero steady-state allocations on all FFT execution, vector, spectrum, percentile, correlation, FM discriminator, and IQ conversion entrypoints (caller supplies scratch buffers).
