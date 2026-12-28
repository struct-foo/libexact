# Getting Started

## Zig Package Dependency

Add `libexact` to `build.zig.zon`:

```console
$ zig fetch --save https://github.com/struct-foo/libexact/archive/refs/tags/v0.8.1.tar.gz
```

Wire it in `build.zig`:

```zig
const libexact_mod = b.dependency("libexact", .{
    .target = target,
    .optimize = optimize,
    .dispatch = .auto, // or .@"comptime" for freestanding / -Dcpu=native
}).module("libexact");

exe.root_module.addImport("libexact", libexact_mod);
```

## Quick Example (Zig)

```zig
const std = @import("std");
const libexact = @import("libexact");
const dsp = libexact.dsp;

pub fn main() !void {
    const alloc = std.heap.page_allocator;
    var plan = try dsp.fft.FftPlan(f32).init(alloc, 1024);
    defer plan.deinit(alloc);

    var win: [1024]f32 = undefined;
    dsp.window.hann(f32, &win, .periodic);

    var iq: [1024]dsp.Cf32 = undefined;
    for (0..1024) |i| {
        const ang = std.math.tau * 64.0 * @as(f64, @floatFromInt(i)) / 1024.0;
        iq[i] = dsp.Cf32.init(@floatCast(@cos(ang)), @floatCast(@sin(ang)));
    }

    var db: [1024]f32 = undefined;
    var scr: [2048]dsp.Cf32 = undefined;
    dsp.fused.spectrum(f32, &plan, &db, &iq, &win, 1.0 / (1024.0 * 1024.0), 1e-12, .centered, .fast, &scr);

    var p_scr: [1024]f32 = undefined;
    const p = dsp.spectral.percentilesTwo(f32, &db, 0.10, 0.90, &p_scr).?;
    std.debug.print("noise floor p10={d:.1} dB, p90={d:.1} dB\n", .{ p.lo, p.hi });
}
```

## Build, Test, Audit & Fuzz

```console
$ nix develop -c zig build
$ nix develop -c zig build test
$ nix develop -c zig build audit
$ nix develop -c zig build doctest
$ nix develop -c zig build fuzz
$ nix develop -c zig build docs
$ nix develop -c zig build test-c-abi
```
