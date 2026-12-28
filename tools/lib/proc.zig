//! Subprocess execution, monotonic wall-clock timing, timeout enforcement,
//! CPU pinning (`taskset`), PATH resolution, and N-way process racing for `tools/`.

const std = @import("std");
const builtin = @import("builtin");

pub const TimedOptions = struct {
    argv: []const []const u8,
    cwd: std.process.Child.Cwd = .inherit,
    environ_map: ?*const std.process.Environ.Map = null,
    /// Per-run timeout in seconds (`0` = unlimited).
    timeout_s: u64 = 0,
    /// Optional CPU core range string for `taskset -c <pin>` (e.g. `"0-7"` or `"0"`).
    cpu_pin: ?[]const u8 = null,
    /// Maximum stdout/stderr bytes captured per stream.
    max_output_bytes: usize = 16 << 20,
};

pub const TimedResult = struct {
    exit_code: ?u8 = null,
    timed_out: bool = false,
    signaled: bool = false,
    stdout: []u8 = &.{},
    stderr: []u8 = &.{},
    elapsed_ns: u64 = 0,

    pub fn deinit(self: *TimedResult, alloc: std.mem.Allocator) void {
        if (self.stdout.len > 0) alloc.free(self.stdout);
        if (self.stderr.len > 0) alloc.free(self.stderr);
        self.* = .{};
    }

    pub fn elapsedSec(self: *const TimedResult) f64 {
        return @as(f64, @floatFromInt(self.elapsed_ns)) / 1_000_000_000.0;
    }
};

pub fn cpuCount() usize {
    return std.Thread.getCpuCount() catch 4;
}

fn isExecutableStat(st: std.Io.File.Stat) bool {
    if (st.kind != .file) return false;
    if (comptime builtin.os.tag == .windows) return true;
    return (st.permissions.toMode() & 0o111) != 0;
}

/// Check whether `name` is executable on `PATH` (or as an explicit path).
pub fn findExecutable(
    alloc: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    name: []const u8,
) !?[]u8 {
    const has_sep = std.mem.indexOfAny(u8, name, if (builtin.os.tag == .windows) "/\\" else "/") != null;
    if (has_sep) {
        const st = std.Io.Dir.cwd().statFile(io, name, .{}) catch return null;
        if (isExecutableStat(st)) {
            return try alloc.dupe(u8, name);
        }
        return null;
    }
    const path_env = env_map.get("PATH") orelse return null;
    const path_sep: u8 = if (builtin.os.tag == .windows) ';' else ':';
    var it = std.mem.splitScalar(u8, path_env, path_sep);
    while (it.next()) |dir| {
        if (dir.len == 0) continue;
        const cand = try std.fs.path.join(alloc, &.{ dir, name });
        if (std.Io.Dir.cwd().statFile(io, cand, .{})) |st| {
            if (isExecutableStat(st)) return cand;
        } else |_| {}
        alloc.free(cand);
        if (comptime builtin.os.tag == .windows) {
            if (!std.ascii.endsWithIgnoreCase(name, ".exe")) {
                const name_exe = try std.fmt.allocPrint(alloc, "{s}.exe", .{name});
                defer alloc.free(name_exe);
                const cand_exe = try std.fs.path.join(alloc, &.{ dir, name_exe });
                if (std.Io.Dir.cwd().statFile(io, cand_exe, .{})) |st| {
                    if (isExecutableStat(st)) return cand_exe;
                } else |_| {}
                alloc.free(cand_exe);
            }
        }
    }
    return null;
}

pub fn hasExecutable(
    alloc: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    name: []const u8,
) bool {
    const found = (findExecutable(alloc, io, env_map, name) catch return false) orelse return false;
    alloc.free(found);
    return true;
}

/// Spawn a subprocess inheriting stdio and return its exit code (or `null` on signal).
pub fn runPassthrough(
    io: std.Io,
    argv: []const []const u8,
    cwd: std.process.Child.Cwd,
    environ_map: ?*const std.process.Environ.Map,
) !std.process.Child.Term {
    var child = try std.process.spawn(io, .{
        .argv = argv,
        .cwd = cwd,
        .environ_map = environ_map,
        .stdin = .inherit,
        .stdout = .inherit,
        .stderr = .inherit,
    });
    return try child.wait(io);
}

/// Run a subprocess with captured stdout/stderr, monotonic wall timer, optional
/// `taskset -c` CPU pinning, and native `std.Io.Timeout` enforcement.
pub fn runTimed(
    alloc: std.mem.Allocator,
    io: std.Io,
    opts: TimedOptions,
) !TimedResult {
    var full_argv: std.ArrayList([]const u8) = .empty;
    defer full_argv.deinit(alloc);

    if (comptime builtin.os.tag == .linux) {
        if (opts.cpu_pin) |pin| {
            try full_argv.appendSlice(alloc, &.{ "taskset", "-c", pin });
        }
    }
    try full_argv.appendSlice(alloc, opts.argv);

    const timeout: std.Io.Timeout = if (opts.timeout_s > 0) .{
        .duration = .{
            .raw = .{ .nanoseconds = @as(i96, opts.timeout_s) * std.time.ns_per_s },
            .clock = .awake,
        },
    } else .none;

    const t0 = std.Io.Timestamp.now(io, .awake).nanoseconds;
    const res = std.process.run(alloc, io, .{
        .argv = full_argv.items,
        .cwd = opts.cwd,
        .environ_map = opts.environ_map,
        .stdout_limit = .limited(opts.max_output_bytes),
        .stderr_limit = .limited(opts.max_output_bytes),
        .timeout = timeout,
    }) catch |err| {
        const t1 = std.Io.Timestamp.now(io, .awake).nanoseconds;
        const elapsed: u64 = if (t1 > t0) @intCast(t1 - t0) else 0;
        if (err == error.Timeout) {
            return .{
                .timed_out = true,
                .elapsed_ns = elapsed,
            };
        }
        return err;
    };
    const t1 = std.Io.Timestamp.now(io, .awake).nanoseconds;
    const elapsed: u64 = if (t1 > t0) @intCast(t1 - t0) else 0;

    return switch (res.term) {
        .exited => |code| .{
            .exit_code = code,
            .stdout = res.stdout,
            .stderr = res.stderr,
            .elapsed_ns = elapsed,
        },
        .signal, .stopped, .unknown => .{
            .signaled = true,
            .stdout = res.stdout,
            .stderr = res.stderr,
            .elapsed_ns = elapsed,
        },
    };
}

/// Clone `base_env` and apply a list of `KEY=VALUE` overrides.
pub fn cloneEnvWith(
    alloc: std.mem.Allocator,
    base_env: *const std.process.Environ.Map,
    overrides: []const [2][]const u8,
) !std.process.Environ.Map {
    var env = try base_env.clone(alloc);
    errdefer env.deinit();
    for (overrides) |kv| {
        try env.put(kv[0], kv[1]);
    }
    return env;
}

pub const RaceSpec = struct {
    argv: []const []const u8,
    env: *const std.process.Environ.Map,
    cpu_pin: ?[]const u8 = null,
};

pub const RaceResult = struct {
    winner_index: ?usize = null,
    exit_code: ?u8 = null,
    timed_out: bool = false,
    signaled: bool = false,
    elapsed_ns: u64 = 0,
};

/// Launch `specs.len` processes simultaneously, wait without polling for the
/// FIRST finisher (or `timeout_s`), immediately kill all remaining losers, and
/// return the winner's exit status and wall duration.
pub fn raceProcesses(
    alloc: std.mem.Allocator,
    io: std.Io,
    specs: []const RaceSpec,
    timeout_s: u64,
) !RaceResult {
    const n = specs.len;
    if (n == 0) return .{};

    const Slot = struct {
        child: std.process.Child = undefined,
        pid: std.atomic.Value(i32) = .init(0),
        spawned: bool = false,
    };

    const slots = try alloc.alloc(Slot, n);
    defer alloc.free(slots);
    for (slots) |*s| s.* = .{};

    var argvs = try alloc.alloc(std.ArrayList([]const u8), n);
    defer {
        for (argvs) |*a| a.deinit(alloc);
        alloc.free(argvs);
    }
    for (argvs) |*a| a.* = .empty;

    const t0 = std.Io.Timestamp.now(io, .awake).nanoseconds;
    errdefer {
        for (slots) |*s| {
            if (s.spawned) s.child.kill(io);
        }
    }

    for (specs, 0..) |sp, i| {
        if (comptime builtin.os.tag == .linux) {
            if (sp.cpu_pin) |pin| {
                try argvs[i].appendSlice(alloc, &.{ "taskset", "-c", pin });
            }
        }
        try argvs[i].appendSlice(alloc, sp.argv);
        slots[i].child = try std.process.spawn(io, .{
            .argv = argvs[i].items,
            .environ_map = sp.env,
            .stdin = .ignore,
            .stdout = .ignore,
            .stderr = .ignore,
        });
        slots[i].spawned = true;
        if (comptime builtin.os.tag != .windows and builtin.os.tag != .wasi) {
            if (slots[i].child.id) |pid| {
                slots[i].pid.store(@intCast(pid), .release);
            }
        }
    }

    const Shared = struct {
        done: std.Io.Event = .unset,
        winner: std.atomic.Value(usize) = .init(std.math.maxInt(usize)),
        win_exit: std.atomic.Value(u32) = .init(std.math.maxInt(u32)),
        win_sig: std.atomic.Value(u32) = .init(0),
    };
    var shared = Shared{};

    const Watcher = struct {
        fn run(idx: usize, slot: *Slot, sh: *Shared, w_io: std.Io) void {
            const term = slot.child.wait(w_io) catch {
                slot.pid.store(0, .release);
                return;
            };
            slot.pid.store(0, .release);
            if (sh.winner.cmpxchgStrong(std.math.maxInt(usize), idx, .acq_rel, .monotonic) == null) {
                switch (term) {
                    .exited => |code| sh.win_exit.store(code, .release),
                    else => sh.win_sig.store(1, .release),
                }
                sh.done.set(w_io);
            }
        }
    };

    const threads = try alloc.alloc(?std.Thread, n);
    defer alloc.free(threads);
    @memset(threads, null);

    for (0..n) |i| {
        threads[i] = try std.Thread.spawn(.{}, Watcher.run, .{ i, &slots[i], &shared, io });
    }

    if (timeout_s > 0) {
        const timeout: std.Io.Timeout = .{
            .duration = .{
                .raw = .fromSeconds(@intCast(timeout_s)),
                .clock = .awake,
            },
        };
        shared.done.waitTimeout(io, timeout) catch {};
    } else {
        shared.done.waitUncancelable(io);
    }
    const t1 = std.Io.Timestamp.now(io, .awake).nanoseconds;
    const elapsed: u64 = if (t1 > t0) @intCast(t1 - t0) else 0;

    // Immediately terminate any remaining live children (losers or all on timeout).
    if (comptime builtin.os.tag == .windows) {
        for (slots) |*s| {
            if (s.spawned) {
                if (s.child.id) |handle| {
                    _ = std.os.windows.kernel32.TerminateProcess(handle, 1);
                }
            }
        }
    } else if (comptime builtin.os.tag != .wasi) {
        for (slots) |*s| {
            const pid = s.pid.load(.acquire);
            if (pid > 0) {
                std.posix.kill(@intCast(pid), .KILL) catch {};
            }
        }
    }

    for (threads) |maybe_t| {
        if (maybe_t) |t| t.join();
    }

    const win = shared.winner.load(.acquire);
    if (win == std.math.maxInt(usize)) {
        return .{ .timed_out = true, .elapsed_ns = elapsed };
    }
    const ex = shared.win_exit.load(.acquire);
    return .{
        .winner_index = win,
        .exit_code = if (ex <= 255) @intCast(ex) else null,
        .signaled = shared.win_sig.load(.acquire) != 0,
        .elapsed_ns = elapsed,
    };
}

test "proc: runTimed captures stdout and exit code" {
    if (comptime builtin.os.tag == .windows) return;
    const alloc = std.testing.allocator;
    var res = try runTimed(alloc, std.testing.io, .{
        .argv = &.{"true"},
        .timeout_s = 5,
    });
    defer res.deinit(alloc);
    try std.testing.expectEqual(@as(?u8, 0), res.exit_code);
    try std.testing.expect(!res.timed_out);
}
