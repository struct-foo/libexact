# Developer Guide & Mandatory Quality Gates

All build, audit, header-generation, documentation, C ABI testing, cross-compilation, and fuzzing workflows are pure Zig tools wired into `build.zig`, with no bash or Python helper scripts.

## Essential Commands

```console
# Build libraries, headers, and pkg-config
$ nix develop -c zig build

# Run unit tests (Debug & ReleaseSafe, across dispatch modes)
$ nix develop -c zig build test
$ nix develop -c zig build test -Doptimize=ReleaseSafe -Ddispatch=comptime
$ nix develop -c zig build test -Doptimize=ReleaseSafe -Ddispatch=runtime

# Run all 3 native Zig quality audits
$ nix develop -c zig build audit

# Run Zig doctests extracted from `/// ```zig` doc comments
$ nix develop -c zig build doctest

# Run 1,000,000+ iteration deterministic property fuzzer & native std.testing.fuzz suite
$ nix develop -c zig build fuzz
$ nix develop -c zig build test-fuzz

# Verify C ABI headers & run strict C99/C++17 static + shared smoke tests
$ nix develop -c zig build check-headers
$ nix develop -c zig build test-c-abi

# Build branded HTML docs site + Zig API autodocs
$ nix develop -c zig build docs

# Cross-compile all 18 supported architecture/OS/freestanding targets
$ nix develop -c zig build cross-check
```

## Mandatory Quality Gates (`zig build audit`)

1. **Zig Safety & UB Linter (`zig build audit-safety`)**: Enforces all 9 rules across `src/`, `tools/`, and `tests/`:
   - No `@setRuntimeSafety(false)`
   - No `@ptrFromInt`
   - No `catch unreachable` / `orelse unreachable`
   - No raw `.ptr[a..b]` pointer reslicing
   - No manual `[...][0..N].*` SIMD slice derefs outside `wide_arith.zig` (`loadVec`/`storeVec`)
   - No raw `@intFromFloat` (use `std.math.lossyCast` + `std.math.clamp`)
   - No `@constCast`
   - No local stack arrays `>= 16 KiB` (protects WebAssembly and freestanding stacks)
   - All C ABI export pointers must be optional (`?*`/`?[*]`) and all `enum(c_int)` definitions must be non-exhaustive (`_`)
2. **Limit Audit (`zig build audit-limits`)**: Flags arbitrary fixed-size cliffs in `src/`. Genuine hardware/algorithm bounds require `// exact-limit-ok: <reason>`.
3. **Codebase Hygiene Audit (`zig build audit-codebase`)**: Enforces zero legacy naming references and zero internal planning/milestone references.
