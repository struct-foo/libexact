# Maintainer Guide & Release Process

## 1. Pre-Release Verification Battery

```console
$ nix develop -c zig build gen-headers
$ nix develop -c zig build check-headers
$ nix develop -c zig build audit
$ nix develop -c zig build test
$ nix develop -c zig build test -Doptimize=ReleaseSafe -Ddispatch=comptime
$ nix develop -c zig build test -Doptimize=ReleaseSafe -Ddispatch=runtime
$ nix develop -c zig build test-fuzz
$ nix develop -c zig build fuzz
$ nix develop -c zig build doctest
$ nix develop -c zig build docs
$ nix develop -c zig build test-c-abi
$ nix develop -c zig build cross-check
$ nix develop .#verification -c sh -c 'cd verification && lake build Exact && lake env lean Exact/AxiomAudit.lean'
```

## 2. Cutting a Release

1. Update `.version` in `build.zig.zon`, `EXACT_VERSION_*` in `tools/gen_headers.zig`, and run `zig build gen-headers`.
2. Update `CHANGELOG.md` moving `[Unreleased]` items into the new version heading.
3. Commit and push an annotated tag `vX.Y.Z`.
4. `.github/workflows/release.yml` runs `zig build audit`, `zig build check-headers`, and `zig build package-rc`, generating stripped multi-target release tarballs, `PROVENANCE.txt`, and `SHA256SUMS`.
5. `.github/workflows/docs.yml` publishes `zig-out/docs/` (guides + Zig autodocs) to GitHub Pages.
