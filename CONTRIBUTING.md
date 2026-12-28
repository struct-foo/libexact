# Contributing to `libexact`

Thank you for contributing! All tooling in `libexact` is pure Zig (`zig build ...`). Please do not add shell or Python helper scripts.

## Pull Request Checklist

Before opening a pull request, ensure every local quality gate passes cleanly:

```console
$ nix develop -c zig build audit
$ nix develop -c zig build check-headers
$ nix develop -c zig build test
$ nix develop -c zig build test -Doptimize=ReleaseSafe -Ddispatch=comptime
$ nix develop -c zig build test -Doptimize=ReleaseSafe -Ddispatch=runtime
$ nix develop -c zig build doctest
$ nix develop -c zig build test-fuzz
$ nix develop -c zig build fuzz
$ nix develop -c zig build test-c-abi
$ nix develop -c zig build docs
```

See [docs/developer/contributing.md](docs/developer/contributing.md) for detailed coding and safety standards.

## License

Contributions are accepted under the [MIT License](LICENSE).
