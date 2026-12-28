//! Shared Zig tooling library for `tools/` (zero external dependencies).

pub const regex = @import("regex.zig");
pub const fs_util = @import("fs_util.zig");
pub const proc = @import("proc.zig");

test {
    _ = regex;
    _ = fs_util;
    _ = proc;
}
