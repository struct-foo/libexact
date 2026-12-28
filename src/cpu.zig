//! Cross-Architecture CPU Feature Detection, Hardware Topology, `CpuArchSpec`,
//! and the Tropical-Resource Monoidal Cost Algebra (`TropicalCost`).
//!
//! Runtime ISA feature probing delegates directly to Zig's standard library
//! `std.zig.system` (`x86`, `linux`, `darwin.macos`, `windows`, `freebsd`,
//! `netbsd`, `openbsd`), falling back strictly to comptime `builtin.cpu` on
//! freestanding and WebAssembly targets (zero syscalls, zero libc).
//!
//! Hardware cache & domain topology (`detectCpuTopology()`) supplements `std.zig.system`
//! with per-core L1d/L2/L3 cache sizing, SMT thread ratios, and AMD CCX/CCD domains.
//!
//! Example:
//! ```zig
//! const feats = libexact.hostFeatures();
//! const topo = libexact.hostTopology();
//! try std.testing.expect(feats.bestSimdBits() >= 64);
//! try std.testing.expect(topo.physical_cores >= 1);
//!
//! const stage: libexact.TropicalCost = .{
//!     .log2_work = 20.0,
//!     .log2_ram_bytes = 16.0,
//!     .log2_io_bytes = 12.0,
//! };
//! const seq = libexact.TropicalCost.composeSeq(stage, stage);
//! try std.testing.expectApproxEqAbs(@as(f64, 21.0), seq.log2_work, 1e-12);
//! try std.testing.expectApproxEqAbs(@as(f64, 16.0), seq.log2_ram_bytes, 1e-12);
//! ```

const std = @import("std");
const builtin = @import("builtin");

// =============================================================================
// Documented Hardware Probing & Topology Constants
// =============================================================================

/// IEC binary prefix conversion factors (`1 KiB = 2^10 B`, `1 MiB = 2^20 B`).
const BYTES_PER_KIB: u64 = 1024;
const BYTES_PER_MIB: u64 = 1024 * 1024;
const KIB_PER_MIB_F64: f64 = 1024.0;

/// Conservative fallback cache capacities when hardware/OS probing is unavailable.
const DEFAULT_L1D_KB_PER_CORE: u16 = 32;
const DEFAULT_L2_KB_PER_CORE: u16 = 512;
const DEFAULT_L3_MB_TOTAL: f64 = 16.0;
const APPLE_DEFAULT_L1D_KB: u16 = 128;
const APPLE_DEFAULT_L2_KB: u16 = 4096;
const ARM64_DEFAULT_L1D_KB: u16 = 64;
const ARM64_DEFAULT_L2_KB: u16 = 1024;

/// x86 CPUID family/model IDs for microarchitecture dispatch (AMD APM / Intel SDM).
const AMD_FAMILY_ZEN5: u16 = 0x1a;
const AMD_FAMILY_ZEN4: u16 = 0x19;
const AMD_ZEN4_MIN_MODEL: u16 = 0x10;
const INTEL_FAMILY_CORE: u16 = 0x06;
const INTEL_MODEL_GRANITE_RAPIDS_SP: u16 = 0xad;
const INTEL_MODEL_GRANITE_RAPIDS_D: u16 = 0xae;

/// x86 CPUID standard and extended leaf numbers for cache & topology probing
/// (Intel SDM Vol. 2A / AMD APM Vol. 3).
const CPUID_LEAF_BASIC_MAX: u32 = 0;
const CPUID_LEAF_FEATURES: u32 = 1;
const CPUID_LEAF_INTEL_CACHE: u32 = 4;
const CPUID_LEAF_EXT_TOPO: u32 = 0x0b;
/// Maximum supported extended CPUID leaf query.
const CPUID_EXT_MAX: u32 = 0x8000_0000;
/// AMD Cache Topology Information leaf (`Fn8000_001D`).
const CPUID_AMD_CACHE_TOPO: u32 = 0x8000_001d;
/// AMD Processor Topology / Extended APIC ID leaf (`Fn8000_001E`).
const CPUID_AMD_EXT_APIC: u32 = 0x8000_001e;

/// x86 CPUID leaf 0 vendor signature ASCII little-endian 32-bit words (EBX, EDX, ECX):
/// `"AuthenticAMD"` and `"GenuineIntel"`.
const CPUID_VENDOR_AMD_EBX: u32 = std.mem.readInt(u32, "Auth", .little);
const CPUID_VENDOR_AMD_EDX: u32 = std.mem.readInt(u32, "enti", .little);
const CPUID_VENDOR_AMD_ECX: u32 = std.mem.readInt(u32, "cAMD", .little);
const CPUID_VENDOR_INTEL_EBX: u32 = std.mem.readInt(u32, "Genu", .little);
const CPUID_VENDOR_INTEL_EDX: u32 = std.mem.readInt(u32, "ineI", .little);
const CPUID_VENDOR_INTEL_ECX: u32 = std.mem.readInt(u32, "ntel", .little);

/// x86 Deterministic Cache Parameters (leaf `0x04` / AMD `0x8000_001D`) bitfield masks.
const CPUID_CACHE_TYPE_MASK: u32 = 0x1f; // EAX[4:0]: 0=end, 1=data, 2=inst, 3=unified
const CPUID_CACHE_LEVEL_MASK: u32 = 0x7; // EAX[7:5]: cache hierarchy level
const CPUID_CACHE_SHARING_MASK: u32 = 0xfff; // EAX[25:14]: max sharing threads - 1
const CPUID_CACHE_LINE_SIZE_MASK: u32 = 0xfff; // EBX[11:0]: coherency line size - 1
const CPUID_CACHE_PARTITIONS_MASK: u32 = 0x3ff; // EBX[21:12]: physical line partitions - 1
const CPUID_CACHE_WAYS_MASK: u32 = 0x3ff; // EBX[31:22]: associativity ways - 1
const CPUID_MAX_CACHE_SUBLEAVES: u32 = 16;
const MAX_SMT_THREADS_PER_CORE: u32 = 8;

/// ARMv8 `MIDR_EL1` identification register bitmasks and implementer codes (ARM ARM D19.2.104).
const ARM_MIDR_PART_MASK: u64 = 0xfff; // bits [15:4]: 12-bit PartNum
const ARM_MIDR_REV_MASK: u64 = 0xf; // bits [3:0]: 4-bit Revision
const ARM_IMPL_ARM: u8 = 0x41; // 'A': Arm Limited
const ARM_IMPL_QUALCOMM: u8 = 0x51; // 'Q': Qualcomm
const ARM_IMPL_APPLE: u8 = 0x61; // 'a': Apple

/// RISC-V JEDEC `mvendorid` for SiFive Inc. (bank 9, manufacturer ID 0x09 -> `0x489`).
const RISCV_MVENDORID_SIFIVE: u64 = 0x489;

/// In IEEE-754 `f64` (53-bit significand), `2^(-60) < ULP(1)/2`, so `log2(1 + 2^(lo - hi))`
/// vanishes identically whenever `hi - lo > 60`.
const LOG2_ADD_EXP_CUTOFF: f64 = 60.0;

pub const CpuArch = enum(u8) {
    x86_64 = 0,
    aarch64 = 1,
    riscv64 = 2,
    wasm32 = 3,
    wasm64 = 4,
    nvptx64 = 5,
    other = 6,

    pub fn current() CpuArch {
        return switch (builtin.cpu.arch) {
            .x86_64 => .x86_64,
            .aarch64 => .aarch64,
            .riscv64 => .riscv64,
            .wasm32 => .wasm32,
            .wasm64 => .wasm64,
            .nvptx64 => .nvptx64,
            else => .other,
        };
    }
};

pub const CpuVendor = enum(u8) {
    amd = 0,
    intel = 1,
    apple = 2,
    arm = 3,
    qualcomm = 4,
    sifive = 5,
    other = 6,
};

/// Normalized ISA / microarchitecture tier across supported architectures.
pub const CpuIsa = enum(u8) {
    x86_64_avx512_ifma_native = 0,
    x86_64_avx512_ifma_double_pumped = 1,
    x86_64_avx512_ifma_intel = 2,
    x86_64_avx_ifma = 3,
    x86_64_avx2 = 4,
    x86_64_sse2 = 5,
    aarch64_sve2 = 6,
    aarch64_neon_apple = 7,
    aarch64_neon = 8,
    riscv64_rvv = 9,
    riscv64_scalar = 10,
    wasm_simd128 = 11,
    scalar_portable = 12,

    pub inline fn hasAvx512Ifma(self: CpuIsa) bool {
        return switch (self) {
            .x86_64_avx512_ifma_native,
            .x86_64_avx512_ifma_double_pumped,
            .x86_64_avx512_ifma_intel,
            => true,
            else => false,
        };
    }

    pub inline fn hasIfma(self: CpuIsa) bool {
        return self.hasAvx512Ifma() or self == .x86_64_avx_ifma;
    }

    pub inline fn simdWidthBits(self: CpuIsa) u16 {
        return switch (self) {
            .x86_64_avx512_ifma_native,
            .x86_64_avx512_ifma_double_pumped,
            .x86_64_avx512_ifma_intel,
            => 512,
            .x86_64_avx_ifma,
            .x86_64_avx2,
            .aarch64_sve2,
            .riscv64_rvv,
            => 256,
            .x86_64_sse2,
            .aarch64_neon_apple,
            .aarch64_neon,
            .wasm_simd128,
            => 128,
            .riscv64_scalar,
            .scalar_portable,
            => 64,
        };
    }

    pub inline fn preferredLanesU64(self: CpuIsa) usize {
        return @max(@as(usize, 1), @as(usize, self.simdWidthBits()) / 64);
    }

    pub inline fn hasFastTernaryLut(self: CpuIsa) bool {
        return switch (self) {
            .x86_64_avx512_ifma_native,
            .x86_64_avx512_ifma_double_pumped,
            .x86_64_avx512_ifma_intel,
            .aarch64_neon_apple,
            .aarch64_sve2,
            => true,
            else => false,
        };
    }

    pub fn displayName(self: CpuIsa) [:0]const u8 {
        return switch (self) {
            .x86_64_avx512_ifma_native => "x86_64-avx512-ifma-native",
            .x86_64_avx512_ifma_double_pumped => "x86_64-avx512-ifma-dp",
            .x86_64_avx512_ifma_intel => "x86_64-avx512-ifma-intel",
            .x86_64_avx_ifma => "x86_64-avx-ifma",
            .x86_64_avx2 => "x86_64-avx2",
            .x86_64_sse2 => "x86_64-sse2",
            .aarch64_sve2 => "aarch64-sve2",
            .aarch64_neon_apple => "aarch64-neon-apple",
            .aarch64_neon => "aarch64-neon",
            .riscv64_rvv => "riscv64-rvv",
            .riscv64_scalar => "riscv64-scalar",
            .wasm_simd128 => "wasm-simd128",
            .scalar_portable => "scalar-portable",
        };
    }
};

/// Cross-architecture SIMD and cryptographic ISA feature flags.
pub const CpuFeatures = packed struct(u64) {
    // x86_64 features (bits 0..23)
    os_avx_enabled: bool = false,
    os_avx512_enabled: bool = false,
    sse2: bool = false,
    avx2: bool = false,
    bmi2: bool = false,
    adx: bool = false,
    aes: bool = false,
    pclmulqdq: bool = false,
    sha_ni: bool = false,
    gfni: bool = false,
    vpclmulqdq: bool = false,
    avx_ifma: bool = false,
    avx10: bool = false,
    avx512f: bool = false,
    avx512bw: bool = false,
    avx512dq: bool = false,
    avx512vl: bool = false,
    avx512ifma: bool = false,
    avx512vnni: bool = false,
    avx512vbmi: bool = false,
    avx512vbmi2: bool = false,
    avx512bitalg: bool = false,
    avx512vpopcntdq: bool = false,
    avx512vp2intersect: bool = false,

    // aarch64 features (bits 24..31)
    neon: bool = false,
    arm_aes: bool = false,
    arm_pmull: bool = false,
    arm_sha2: bool = false,
    arm_sha3: bool = false,
    arm_dotprod: bool = false,
    sve: bool = false,
    sve2: bool = false,

    // riscv64 features (bits 32..37)
    rvv: bool = false,
    rv_zba: bool = false,
    rv_zbb: bool = false,
    rv_zbc: bool = false,
    rv_zbs: bool = false,
    rv_zbk: bool = false,

    // wasm features (bit 38)
    wasm_simd128: bool = false,

    _pad: u25 = 0,

    /// True if 512-bit AVX-512F is hardware-present and OS-XCR0 enabled (`0xE6`).
    pub inline fn hasAvx512F(self: CpuFeatures) bool {
        return self.os_avx512_enabled and self.avx512f;
    }

    /// True if 512-bit AVX-512F + AVX-512BW are hardware-present and OS-XCR0 enabled (`0xE6`).
    pub inline fn hasAvx512Bw(self: CpuFeatures) bool {
        return self.os_avx512_enabled and self.avx512f and self.avx512bw;
    }

    /// True if 512-bit AVX-512F + AVX-512VNNI are hardware-present and OS-XCR0 enabled (`0xE6`).
    pub inline fn hasAvx512Vnni(self: CpuFeatures) bool {
        return self.os_avx512_enabled and self.avx512f and self.avx512vnni;
    }

    /// True if 512-bit AVX-512F + AVX-512VPOPCNTDQ are hardware-present and OS-XCR0 enabled (`0xE6`).
    pub inline fn hasAvx512Vpopcntdq(self: CpuFeatures) bool {
        return self.os_avx512_enabled and self.avx512f and self.avx512vpopcntdq;
    }

    /// True if 512-bit AVX-512F + AVX-512IFMA are both hardware-present and OS-XCR0 enabled (`0xE6`).
    pub inline fn hasAvx512Ifma(self: CpuFeatures) bool {
        return self.os_avx512_enabled and self.avx512f and self.avx512ifma;
    }

    /// True if hardware SHA-256 compression acceleration (x86 SHA-NI or ARMv8 SHA-2) is active.
    pub inline fn hasShaAccel(self: CpuFeatures) bool {
        return self.sha_ni or self.arm_sha2;
    }

    /// True if hardware 8-bit integer dot-product acceleration (AVX-512 VNNI or ARMv8.2 DotProd) is active.
    pub inline fn hasDotProdAccel(self: CpuFeatures) bool {
        return self.hasAvx512Vnni() or self.arm_dotprod;
    }

    /// True if 256-bit VEX AVX-IFMA is available and OS-YMM state is enabled (`0x06`).
    pub inline fn hasAvxIfma(self: CpuFeatures) bool {
        return self.os_avx_enabled and self.avx2 and self.avx_ifma;
    }

    /// True if the full AVX-512 exact-math suite (F/BW/DQ/VL/IFMA/VNNI/GFNI/VPCLMULQDQ/VPOPCNTDQ) is active.
    pub inline fn hasAvx512ExactSuite(self: CpuFeatures) bool {
        return self.os_avx512_enabled and
            self.avx512f and self.avx512bw and self.avx512dq and self.avx512vl and
            self.avx512ifma and self.avx512vnni and self.gfni and
            self.vpclmulqdq and self.avx512vpopcntdq;
    }

    /// True if hardware supports fast fused 3-input Boolean LUTs (AVX-512 `VPTERNLOGD` or ARMv8.2-SHA3 `EOR3`/`BCAX`).
    pub inline fn hasFastTernaryLut(self: CpuFeatures) bool {
        return (self.os_avx512_enabled and self.avx512f) or self.arm_sha3;
    }

    /// True if x86 GFNI vector affine transforms (`vgf2p8affineqb`) are usable.
    pub inline fn hasGfni(self: CpuFeatures) bool {
        return self.gfni and self.os_avx_enabled;
    }

    /// Widest active SIMD register width in bits (`512`, `256`, `128`, or `64`).
    pub inline fn bestSimdBits(self: CpuFeatures) u16 {
        if (self.os_avx512_enabled and self.avx512f) return 512;
        if ((self.os_avx_enabled and self.avx2) or self.sve2 or self.sve or self.rvv) return 256;
        if (self.sse2 or self.neon or self.wasm_simd128) return 128;
        return 64;
    }
};

/// Physical-core, SMT, cache, and microarchitecture topology summary.
pub const CpuTopology = struct {
    arch: CpuArch = CpuArch.current(),
    vendor: CpuVendor = .other,
    family: u16 = 0,
    model: u16 = 0,
    stepping: u8 = 0,
    logical_threads: u16 = 1,
    physical_cores: u16 = 1,
    smt_threads_per_core: u8 = 1,
    /// Number of last-level cache / CCD / NUMA domains.
    cache_domains: u8 = 1,
    l1d_kb_per_core: u16 = DEFAULT_L1D_KB_PER_CORE,
    l2_kb_per_core: u16 = DEFAULT_L2_KB_PER_CORE,
    l3_mb_total: f64 = DEFAULT_L3_MB_TOTAL,

    pub inline fn isZen5(self: CpuTopology) bool {
        return self.vendor == .amd and self.family == AMD_FAMILY_ZEN5;
    }

    pub inline fn isZen4(self: CpuTopology) bool {
        return self.vendor == .amd and self.family == AMD_FAMILY_ZEN4 and self.model >= AMD_ZEN4_MIN_MODEL;
    }

    pub inline fn isIntelGraniteRapidsOrNewer(self: CpuTopology) bool {
        return self.vendor == .intel and self.family == INTEL_FAMILY_CORE and
            (self.model == INTEL_MODEL_GRANITE_RAPIDS_SP or self.model == INTEL_MODEL_GRANITE_RAPIDS_D);
    }

    pub inline fn isAppleSilicon(self: CpuTopology) bool {
        return self.arch == .aarch64 and self.vendor == .apple;
    }
};

/// Arch-neutral hardware cost & resource model of a host CPU.
pub const CpuArchSpec = struct {
    name: []const u8,
    arch: CpuArch,
    vendor: CpuVendor,
    isa: CpuIsa,
    physical_cores: u16,
    logical_threads: u16,
    cache_domains: u8,
    l1d_kb_per_core: u16,
    l2_kb_per_core: u16,
    l3_mb_total: f64,
    boost_ghz: f64,
    simd_width_bits: u16,
    vec_registers: u8,
    simd_freq_scale: f64,
    wide_mul_per_clk_per_core: f64,
    wide_mul_latency_cycles: u8,
    scalar_mul64_per_clk_per_core: f64,
    smt_efficiency: f64,
    cross_domain_penalty: f64,
    has_ternary_lut: bool,
    has_gfni: bool,

    pub inline fn usesWideSimd(self: CpuArchSpec) bool {
        return self.simd_width_bits >= 256;
    }

    pub inline fn hasAvx512Ifma(self: CpuArchSpec) bool {
        return self.isa.hasAvx512Ifma();
    }
};

comptime {
    std.debug.assert(@bitSizeOf(CpuFeatures) == 64);
    std.debug.assert(@sizeOf(CpuFeatures) == 8);
    std.debug.assert(BYTES_PER_MIB == BYTES_PER_KIB * BYTES_PER_KIB);
    std.debug.assert(CPUID_VENDOR_AMD_EBX == 0x6874_7541 and
        CPUID_VENDOR_AMD_EDX == 0x6974_6e65 and
        CPUID_VENDOR_AMD_ECX == 0x444d_4163);
    std.debug.assert(CPUID_VENDOR_INTEL_EBX == 0x756e_6547 and
        CPUID_VENDOR_INTEL_EDX == 0x4965_6e69 and
        CPUID_VENDOR_INTEL_ECX == 0x6c65_746e);
}

// =============================================================================
// Platform-Specific Low-Level Probing
// =============================================================================

const CpuidRegs = struct {
    eax: u32,
    ebx: u32,
    ecx: u32,
    edx: u32,
};

inline fn cpuid(leaf: u32, subleaf: u32) CpuidRegs {
    if (comptime builtin.cpu.arch != .x86_64) {
        return .{ .eax = 0, .ebx = 0, .ecx = 0, .edx = 0 };
    }
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [a] "={eax}" (eax),
          [b] "={ebx}" (ebx),
          [c] "={ecx}" (ecx),
          [d] "={edx}" (edx),
        : [in_a] "{eax}" (leaf),
          [in_c] "{ecx}" (subleaf),
    );
    return .{ .eax = eax, .ebx = ebx, .ecx = ecx, .edx = edx };
}

fn linuxReadFileSmall(path: [*:0]const u8, buf: []u8) ?[]const u8 {
    if (comptime builtin.os.tag != .linux) return null;
    const fd_res = std.os.linux.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    const fd_signed: isize = @bitCast(fd_res);
    if (fd_signed < 0) return null;
    const fd: std.os.linux.fd_t = @intCast(fd_signed);
    defer _ = std.os.linux.close(fd);

    var total: usize = 0;
    while (total < buf.len) {
        const n_res = std.os.linux.read(fd, buf[total..].ptr, buf.len - total);
        const n_signed: isize = @bitCast(n_res);
        if (n_signed <= 0) break;
        total += @intCast(n_signed);
    }
    return buf[0..total];
}

fn parseCacheSizeKb(raw: []const u8) ?u64 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return null;
    var mult: u64 = 1;
    var digits = trimmed;
    const last = trimmed[trimmed.len - 1];
    if (last == 'K' or last == 'k') {
        mult = 1;
        digits = trimmed[0 .. trimmed.len - 1];
    } else if (last == 'M' or last == 'm') {
        mult = BYTES_PER_KIB; // 1 MiB = 1024 KiB
        digits = trimmed[0 .. trimmed.len - 1];
    } else if (last == 'G' or last == 'g') {
        mult = BYTES_PER_MIB; // 1 GiB = 1024 * 1024 KiB
        digits = trimmed[0 .. trimmed.len - 1];
    }
    const val = std.fmt.parseInt(u64, digits, 10) catch return null;
    return val * mult;
}

fn probeLinuxSysfsCaches(topo: *CpuTopology) void {
    if (comptime builtin.os.tag != .linux) return;
    const paths = [_]struct {
        level: [*:0]const u8,
        kind: [*:0]const u8,
        size: [*:0]const u8,
    }{
        .{
            .level = "/sys/devices/system/cpu/cpu0/cache/index0/level",
            .kind = "/sys/devices/system/cpu/cpu0/cache/index0/type",
            .size = "/sys/devices/system/cpu/cpu0/cache/index0/size",
        },
        .{
            .level = "/sys/devices/system/cpu/cpu0/cache/index1/level",
            .kind = "/sys/devices/system/cpu/cpu0/cache/index1/type",
            .size = "/sys/devices/system/cpu/cpu0/cache/index1/size",
        },
        .{
            .level = "/sys/devices/system/cpu/cpu0/cache/index2/level",
            .kind = "/sys/devices/system/cpu/cpu0/cache/index2/type",
            .size = "/sys/devices/system/cpu/cpu0/cache/index2/size",
        },
        .{
            .level = "/sys/devices/system/cpu/cpu0/cache/index3/level",
            .kind = "/sys/devices/system/cpu/cpu0/cache/index3/type",
            .size = "/sys/devices/system/cpu/cpu0/cache/index3/size",
        },
    };
    var lbuf: [32]u8 = undefined;
    var kbuf: [32]u8 = undefined;
    var sbuf: [32]u8 = undefined;

    for (paths) |p| {
        const lraw = linuxReadFileSmall(p.level, &lbuf) orelse continue;
        const sraw = linuxReadFileSmall(p.size, &sbuf) orelse continue;
        const lvl = std.fmt.parseInt(u8, std.mem.trim(u8, lraw, " \t\r\n"), 10) catch continue;
        const kb = parseCacheSizeKb(sraw) orelse continue;
        if (lvl == 1) {
            const kraw = linuxReadFileSmall(p.kind, &kbuf) orelse "Data";
            const kt = std.mem.trim(u8, kraw, " \t\r\n");
            if (std.mem.eql(u8, kt, "Data") or std.mem.eql(u8, kt, "Unified")) {
                topo.l1d_kb_per_core = std.math.lossyCast(u16, kb);
            }
        } else if (lvl == 2) {
            topo.l2_kb_per_core = std.math.lossyCast(u16, kb);
        } else if (lvl == 3) {
            topo.l3_mb_total = @as(f64, @floatFromInt(kb)) / KIB_PER_MIB_F64;
        }
    }
}

const MacSysctl = if (builtin.os.tag == .macos and builtin.link_libc) struct {
    extern "c" fn sysctlbyname(
        name: [*:0]const u8,
        oldp: ?*anyopaque,
        oldlenp: *usize,
        newp: ?*const anyopaque,
        newlen: usize,
    ) c_int;

    fn readU64(name: [*:0]const u8) ?u64 {
        var val: u64 = 0;
        var len: usize = @sizeOf(u64);
        if (sysctlbyname(name, &val, &len, null, 0) == 0 and len == @sizeOf(u64)) {
            return val;
        }
        var val32: u32 = 0;
        len = @sizeOf(u32);
        if (sysctlbyname(name, &val32, &len, null, 0) == 0 and len == @sizeOf(u32)) {
            return val32;
        }
        return null;
    }
} else struct {
    fn readU64(_: [*:0]const u8) ?u64 {
        return null;
    }
};

/// Map a standard library `std.Target.Cpu` feature set into `CpuFeatures`.
pub fn fromTargetCpu(cpu: std.Target.Cpu) CpuFeatures {
    var f: CpuFeatures = .{};
    switch (cpu.arch) {
        .x86_64 => {
            const has = std.Target.x86.featureSetHas;
            f.sse2 = has(cpu.features, .sse2);
            f.os_avx_enabled = has(cpu.features, .avx);
            f.avx2 = f.os_avx_enabled and has(cpu.features, .avx2);
            f.bmi2 = has(cpu.features, .bmi2);
            f.adx = has(cpu.features, .adx);
            f.aes = has(cpu.features, .aes);
            f.pclmulqdq = has(cpu.features, .pclmul);
            f.sha_ni = has(cpu.features, .sha);
            f.gfni = has(cpu.features, .gfni);
            f.vpclmulqdq = f.os_avx_enabled and has(cpu.features, .vpclmulqdq);
            f.avx_ifma = f.os_avx_enabled and has(cpu.features, .avxifma);
            f.avx10 = f.os_avx_enabled and has(cpu.features, .avx10_1);
            f.avx512f = has(cpu.features, .avx512f);
            f.os_avx512_enabled = f.avx512f;
            f.avx512bw = f.os_avx512_enabled and has(cpu.features, .avx512bw);
            f.avx512dq = f.os_avx512_enabled and has(cpu.features, .avx512dq);
            f.avx512vl = f.os_avx512_enabled and has(cpu.features, .avx512vl);
            f.avx512ifma = f.os_avx512_enabled and has(cpu.features, .avx512ifma);
            f.avx512vnni = f.os_avx512_enabled and has(cpu.features, .avx512vnni);
            f.avx512vbmi = f.os_avx512_enabled and has(cpu.features, .avx512vbmi);
            f.avx512vbmi2 = f.os_avx512_enabled and has(cpu.features, .avx512vbmi2);
            f.avx512bitalg = f.os_avx512_enabled and has(cpu.features, .avx512bitalg);
            f.avx512vpopcntdq = f.os_avx512_enabled and has(cpu.features, .avx512vpopcntdq);
            f.avx512vp2intersect = f.os_avx512_enabled and has(cpu.features, .avx512vp2intersect);
        },
        .aarch64 => {
            const has = std.Target.aarch64.featureSetHas;
            f.neon = has(cpu.features, .neon);
            f.arm_aes = has(cpu.features, .aes);
            f.arm_pmull = has(cpu.features, .aes);
            f.arm_sha2 = has(cpu.features, .sha2);
            f.arm_sha3 = has(cpu.features, .sha3);
            f.arm_dotprod = has(cpu.features, .dotprod);
            f.sve = has(cpu.features, .sve);
            f.sve2 = has(cpu.features, .sve2);
        },
        .riscv64 => {
            const has = std.Target.riscv.featureSetHas;
            f.rvv = has(cpu.features, .v);
            f.rv_zba = has(cpu.features, .zba);
            f.rv_zbb = has(cpu.features, .zbb);
            f.rv_zbc = has(cpu.features, .zbc);
            f.rv_zbs = has(cpu.features, .zbs);
            f.rv_zbk = has(cpu.features, .zbkb) or has(cpu.features, .zbkc);
        },
        .wasm32, .wasm64 => {
            f.wasm_simd128 = std.Target.wasm.featureSetHas(cpu.features, .simd128);
        },
        else => {},
    }
    return f;
}

/// Compute baseline comptime features guaranteed by the compilation target.
pub fn comptimeCpuFeatures() CpuFeatures {
    return fromTargetCpu(builtin.cpu);
}

/// Probe the host `std.Target.Cpu` via Zig's standard library `std.zig.system.resolveTargetQuery`,
/// falling back cleanly to `builtin.cpu` on freestanding / WebAssembly targets.
fn detectNativeTargetCpu() std.Target.Cpu {
    if (comptime builtin.os.tag == .freestanding or
        builtin.cpu.arch == .wasm32 or
        builtin.cpu.arch == .wasm64 or
        builtin.cpu.arch == .nvptx64 or
        (builtin.os.tag == .macos and !builtin.link_libc))
    {
        return builtin.cpu;
    }

    var io_impl: std.Io.Threaded = .init_single_threaded;
    const resolved = std.zig.system.resolveTargetQuery(io_impl.io(), .{
        .cpu_arch = builtin.cpu.arch,
        .os_tag = builtin.os.tag,
        .abi = builtin.abi,
        .cpu_model = .native,
    }) catch return builtin.cpu;
    return resolved.cpu;
}

/// Detect runtime CPU SIMD & crypto features across x86_64, aarch64, riscv64, and wasm
/// via Zig's standard library `std.zig.system`.
pub fn detectCpuFeatures() CpuFeatures {
    var f = fromTargetCpu(detectNativeTargetCpu());
    if (comptime builtin.cpu.arch == .aarch64) {
        // ARMv8-A mandates Advanced SIMD (NEON) unconditionally.
        f.neon = true;
    }
    return f;
}

fn detectOsCpuCount() u16 {
    if (comptime builtin.os.tag == .freestanding or
        builtin.cpu.arch == .wasm32 or
        builtin.cpu.arch == .wasm64 or
        builtin.cpu.arch == .nvptx64)
    {
        return 1;
    }
    const raw: usize = std.Thread.getCpuCount() catch 1;
    return std.math.lossyCast(u16, @max(@as(usize, 1), raw));
}

/// Detect physical-core, SMT, cache, and domain topology across x86_64, aarch64, riscv64, and wasm.
pub fn detectCpuTopology() CpuTopology {
    var topo: CpuTopology = .{};
    const os_cpus = detectOsCpuCount();
    topo.logical_threads = os_cpus;
    topo.physical_cores = os_cpus;

    if (comptime builtin.cpu.arch == .aarch64) {
        topo.vendor = if (builtin.os.tag == .macos) .apple else .arm;
        if (comptime builtin.os.tag == .macos) {
            topo.l1d_kb_per_core = APPLE_DEFAULT_L1D_KB;
            topo.l2_kb_per_core = APPLE_DEFAULT_L2_KB;
            topo.l3_mb_total = 0.0;
            if (comptime builtin.link_libc) {
                if (MacSysctl.readU64("hw.physicalcpu")) |pc| {
                    topo.physical_cores = std.math.lossyCast(u16, @max(@as(u64, 1), pc));
                }
                if (MacSysctl.readU64("hw.logicalcpu")) |lc| {
                    topo.logical_threads = std.math.lossyCast(u16, @max(@as(u64, 1), lc));
                }
                if (MacSysctl.readU64("hw.perflevel0.l1dcachesize")) |l1| {
                    topo.l1d_kb_per_core = std.math.lossyCast(u16, l1 / BYTES_PER_KIB);
                }
                if (MacSysctl.readU64("hw.perflevel0.l2cachesize")) |l2| {
                    topo.l2_kb_per_core = std.math.lossyCast(u16, l2 / BYTES_PER_KIB);
                }
            }
        } else if (comptime builtin.os.tag == .linux) {
            topo.l1d_kb_per_core = ARM64_DEFAULT_L1D_KB;
            topo.l2_kb_per_core = ARM64_DEFAULT_L2_KB;
            probeLinuxSysfsCaches(&topo);
            var mbuf: [64]u8 = undefined;
            if (linuxReadFileSmall("/sys/devices/system/cpu/cpu0/regs/identification/midr_el1", &mbuf)) |raw| {
                const s = std.mem.trim(u8, raw, " \t\r\n");
                const hex = if (std.mem.startsWith(u8, s, "0x") or std.mem.startsWith(u8, s, "0X")) s[2..] else s;
                if (std.fmt.parseInt(u64, hex, 16)) |midr| {
                    const impl: u8 = @truncate(midr >> 24);
                    const part: u16 = @truncate((midr >> 4) & ARM_MIDR_PART_MASK);
                    topo.model = part;
                    topo.stepping = @truncate(midr & ARM_MIDR_REV_MASK);
                    topo.vendor = switch (impl) {
                        ARM_IMPL_ARM => .arm,
                        ARM_IMPL_APPLE => .apple,
                        ARM_IMPL_QUALCOMM => .qualcomm,
                        else => .arm,
                    };
                } else |_| {}
            }
        } else if (comptime builtin.os.tag == .windows) {
            topo.l1d_kb_per_core = ARM64_DEFAULT_L1D_KB;
            topo.l2_kb_per_core = ARM64_DEFAULT_L2_KB;
        }
        return topo;
    }

    if (comptime builtin.cpu.arch == .riscv64) {
        topo.vendor = .other;
        if (comptime builtin.os.tag == .linux) {
            probeLinuxSysfsCaches(&topo);
            const HP = std.os.linux.RISCV_HWPROBE;
            var pairs = [_]std.os.linux.riscv_hwprobe{
                .{ .key = HP.KEY.MVENDORID, .value = 0 },
                .{ .key = HP.KEY.MARCHID, .value = 0 },
            };
            const rc: isize = @bitCast(std.os.linux.sys_riscv_hwprobe(&pairs, pairs.len, 0, null, 0));
            if (rc == 0) {
                if (pairs[0].value == RISCV_MVENDORID_SIFIVE) topo.vendor = .sifive;
                topo.model = @truncate(pairs[1].value & 0xffff);
            }
        }
        return topo;
    }

    if (comptime builtin.cpu.arch != .x86_64) return topo;

    const l0 = cpuid(CPUID_LEAF_BASIC_MAX, 0);
    if (l0.ebx == CPUID_VENDOR_AMD_EBX and l0.edx == CPUID_VENDOR_AMD_EDX and l0.ecx == CPUID_VENDOR_AMD_ECX) {
        topo.vendor = .amd;
    } else if (l0.ebx == CPUID_VENDOR_INTEL_EBX and l0.edx == CPUID_VENDOR_INTEL_EDX and l0.ecx == CPUID_VENDOR_INTEL_ECX) {
        topo.vendor = .intel;
    }

    if (l0.eax >= CPUID_LEAF_FEATURES) {
        const l1 = cpuid(CPUID_LEAF_FEATURES, 0);
        const base_family: u16 = @intCast((l1.eax >> 8) & 0xf);
        const ext_family: u16 = @intCast((l1.eax >> 20) & 0xff);
        const base_model: u16 = @intCast((l1.eax >> 4) & 0xf);
        const ext_model: u16 = @intCast((l1.eax >> 16) & 0xf);
        topo.stepping = @intCast(l1.eax & 0xf);
        topo.family = if (base_family == 0xf) base_family + ext_family else base_family;
        topo.model = if (base_family == 0x6 or base_family == 0xf) (ext_model << 4) | base_model else base_model;
    }

    var smt: u8 = 1;
    if (l0.eax >= CPUID_LEAF_EXT_TOPO) {
        const l0b = cpuid(CPUID_LEAF_EXT_TOPO, 0);
        const level_type = (l0b.ecx >> 8) & 0xff;
        const n_smt = l0b.ebx & 0xffff;
        if (level_type == 1 and n_smt >= 1 and n_smt <= MAX_SMT_THREADS_PER_CORE) {
            smt = @intCast(n_smt);
        }
    }
    const ext_max = cpuid(CPUID_EXT_MAX, 0).eax;
    if (topo.vendor == .amd and ext_max >= CPUID_AMD_EXT_APIC) {
        const l1e = cpuid(CPUID_AMD_EXT_APIC, 0);
        const threads_per_core: u32 = ((l1e.ebx >> 8) & 0xff) + 1;
        if (threads_per_core >= 1 and threads_per_core <= MAX_SMT_THREADS_PER_CORE) {
            smt = @intCast(threads_per_core);
        }
    }

    topo.smt_threads_per_core = smt;
    topo.physical_cores = @max(@as(u16, 1), os_cpus / @as(u16, smt));

    const cache_leaf: u32 = if (topo.vendor == .amd and ext_max >= CPUID_AMD_CACHE_TOPO)
        CPUID_AMD_CACHE_TOPO
    else if (l0.eax >= CPUID_LEAF_INTEL_CACHE)
        CPUID_LEAF_INTEL_CACHE
    else
        0;

    if (cache_leaf != 0) {
        var l3_size_kb_per_ccx: u64 = 0;
        var l3_threads_sharing: u32 = 1;
        var sub: u32 = 0;
        while (sub < CPUID_MAX_CACHE_SUBLEAVES) : (sub += 1) {
            const c = cpuid(cache_leaf, sub);
            const ctype = c.eax & CPUID_CACHE_TYPE_MASK;
            if (ctype == 0) break;
            const level = (c.eax >> 5) & CPUID_CACHE_LEVEL_MASK;
            const line_sz: u64 = (c.ebx & CPUID_CACHE_LINE_SIZE_MASK) + 1;
            const partitions: u64 = ((c.ebx >> 12) & CPUID_CACHE_PARTITIONS_MASK) + 1;
            const ways: u64 = ((c.ebx >> 22) & CPUID_CACHE_WAYS_MASK) + 1;
            const sets: u64 = @as(u64, c.ecx) + 1;
            const size_kb: u64 = (ways * partitions * line_sz * sets) / BYTES_PER_KIB;
            const sharing: u32 = ((c.eax >> 14) & CPUID_CACHE_SHARING_MASK) + 1;
            if (level == 1 and ctype == 1) {
                topo.l1d_kb_per_core = std.math.lossyCast(u16, size_kb);
            } else if (level == 2) {
                topo.l2_kb_per_core = std.math.lossyCast(u16, size_kb);
            } else if (level == 3) {
                l3_size_kb_per_ccx = size_kb;
                l3_threads_sharing = @max(@as(u32, 1), sharing);
            }
        }
        if (l3_size_kb_per_ccx > 0) {
            const n_ccx: u32 = @max(@as(u32, 1), (@as(u32, os_cpus) + l3_threads_sharing - 1) / l3_threads_sharing);
            topo.cache_domains = std.math.lossyCast(u8, n_ccx);
            topo.l3_mb_total = (@as(f64, @floatFromInt(l3_size_kb_per_ccx)) * @as(f64, @floatFromInt(n_ccx))) / KIB_PER_MIB_F64;
        }
    }

    return topo;
}

/// Synthesize an arch-neutral `CpuArchSpec` from detected features and topology.
pub fn archSpecFromDetected(feats: CpuFeatures, topo: CpuTopology) CpuArchSpec {
    switch (topo.arch) {
        .aarch64 => {
            if (feats.sve2) {
                return .{
                    .name = "Host ARM64 SVE2",
                    .arch = .aarch64,
                    .vendor = topo.vendor,
                    .isa = .aarch64_sve2,
                    .physical_cores = topo.physical_cores,
                    .logical_threads = topo.logical_threads,
                    .cache_domains = topo.cache_domains,
                    .l1d_kb_per_core = topo.l1d_kb_per_core,
                    .l2_kb_per_core = topo.l2_kb_per_core,
                    .l3_mb_total = topo.l3_mb_total,
                    .boost_ghz = 3.4,
                    .simd_width_bits = 256,
                    .vec_registers = 32,
                    .simd_freq_scale = 1.0,
                    .wide_mul_per_clk_per_core = 2.0,
                    .wide_mul_latency_cycles = 4,
                    .scalar_mul64_per_clk_per_core = 2.0,
                    .smt_efficiency = 1.0,
                    .cross_domain_penalty = 1.15,
                    .has_ternary_lut = feats.hasFastTernaryLut(),
                    .has_gfni = false,
                };
            }
            if (topo.isAppleSilicon()) {
                return .{
                    .name = "Host Apple Silicon ARM64 NEON",
                    .arch = .aarch64,
                    .vendor = .apple,
                    .isa = .aarch64_neon_apple,
                    .physical_cores = topo.physical_cores,
                    .logical_threads = topo.logical_threads,
                    .cache_domains = topo.cache_domains,
                    .l1d_kb_per_core = topo.l1d_kb_per_core,
                    .l2_kb_per_core = topo.l2_kb_per_core,
                    .l3_mb_total = topo.l3_mb_total,
                    .boost_ghz = 4.0,
                    .simd_width_bits = 128,
                    .vec_registers = 32,
                    .simd_freq_scale = 1.0,
                    .wide_mul_per_clk_per_core = 3.0,
                    .wide_mul_latency_cycles = 3,
                    .scalar_mul64_per_clk_per_core = 3.0,
                    .smt_efficiency = 1.0,
                    .cross_domain_penalty = 1.05,
                    .has_ternary_lut = feats.hasFastTernaryLut(),
                    .has_gfni = false,
                };
            }
            return .{
                .name = "Host ARM64 NEON",
                .arch = .aarch64,
                .vendor = topo.vendor,
                .isa = .aarch64_neon,
                .physical_cores = topo.physical_cores,
                .logical_threads = topo.logical_threads,
                .cache_domains = topo.cache_domains,
                .l1d_kb_per_core = topo.l1d_kb_per_core,
                .l2_kb_per_core = topo.l2_kb_per_core,
                .l3_mb_total = topo.l3_mb_total,
                .boost_ghz = 3.0,
                .simd_width_bits = 128,
                .vec_registers = 32,
                .simd_freq_scale = 1.0,
                .wide_mul_per_clk_per_core = 2.0,
                .wide_mul_latency_cycles = 4,
                .scalar_mul64_per_clk_per_core = 2.0,
                .smt_efficiency = 1.0,
                .cross_domain_penalty = 1.15,
                .has_ternary_lut = feats.hasFastTernaryLut(),
                .has_gfni = false,
            };
        },
        .riscv64 => {
            if (feats.rvv) {
                return .{
                    .name = "Host RISC-V 64 RVV",
                    .arch = .riscv64,
                    .vendor = topo.vendor,
                    .isa = .riscv64_rvv,
                    .physical_cores = topo.physical_cores,
                    .logical_threads = topo.logical_threads,
                    .cache_domains = topo.cache_domains,
                    .l1d_kb_per_core = topo.l1d_kb_per_core,
                    .l2_kb_per_core = topo.l2_kb_per_core,
                    .l3_mb_total = topo.l3_mb_total,
                    .boost_ghz = 2.0,
                    .simd_width_bits = 256,
                    .vec_registers = 32,
                    .simd_freq_scale = 1.0,
                    .wide_mul_per_clk_per_core = 1.0,
                    .wide_mul_latency_cycles = 4,
                    .scalar_mul64_per_clk_per_core = 1.0,
                    .smt_efficiency = 1.0,
                    .cross_domain_penalty = 1.10,
                    .has_ternary_lut = false,
                    .has_gfni = false,
                };
            }
            return .{
                .name = "Host RISC-V 64 Scalar",
                .arch = .riscv64,
                .vendor = topo.vendor,
                .isa = .riscv64_scalar,
                .physical_cores = topo.physical_cores,
                .logical_threads = topo.logical_threads,
                .cache_domains = topo.cache_domains,
                .l1d_kb_per_core = topo.l1d_kb_per_core,
                .l2_kb_per_core = topo.l2_kb_per_core,
                .l3_mb_total = topo.l3_mb_total,
                .boost_ghz = 1.8,
                .simd_width_bits = 64,
                .vec_registers = 0,
                .simd_freq_scale = 1.0,
                .wide_mul_per_clk_per_core = 0.0,
                .wide_mul_latency_cycles = 0,
                .scalar_mul64_per_clk_per_core = 1.0,
                .smt_efficiency = 1.0,
                .cross_domain_penalty = 1.10,
                .has_ternary_lut = false,
                .has_gfni = false,
            };
        },
        .wasm32, .wasm64 => {
            return .{
                .name = if (feats.wasm_simd128) "Host WebAssembly SIMD128" else "Host WebAssembly Scalar",
                .arch = topo.arch,
                .vendor = .other,
                .isa = if (feats.wasm_simd128) .wasm_simd128 else .scalar_portable,
                .physical_cores = topo.physical_cores,
                .logical_threads = topo.logical_threads,
                .cache_domains = 1,
                .l1d_kb_per_core = topo.l1d_kb_per_core,
                .l2_kb_per_core = topo.l2_kb_per_core,
                .l3_mb_total = topo.l3_mb_total,
                .boost_ghz = 3.0,
                .simd_width_bits = if (feats.wasm_simd128) 128 else 64,
                .vec_registers = if (feats.wasm_simd128) 16 else 0,
                .simd_freq_scale = 1.0,
                .wide_mul_per_clk_per_core = if (feats.wasm_simd128) 1.0 else 0.0,
                .wide_mul_latency_cycles = if (feats.wasm_simd128) 4 else 0,
                .scalar_mul64_per_clk_per_core = 1.0,
                .smt_efficiency = 1.0,
                .cross_domain_penalty = 1.0,
                .has_ternary_lut = false,
                .has_gfni = false,
            };
        },
        .x86_64 => {
            if (feats.hasAvx512Ifma()) {
                if (topo.isZen5() or topo.isIntelGraniteRapidsOrNewer()) {
                    return .{
                        .name = if (topo.isZen5())
                            "Host AMD Zen 5 (Native 512b AVX-512 IFMA)"
                        else
                            "Host Intel Native 512b AVX-512 IFMA",
                        .arch = .x86_64,
                        .vendor = topo.vendor,
                        .isa = .x86_64_avx512_ifma_native,
                        .physical_cores = topo.physical_cores,
                        .logical_threads = topo.logical_threads,
                        .cache_domains = topo.cache_domains,
                        .l1d_kb_per_core = topo.l1d_kb_per_core,
                        .l2_kb_per_core = topo.l2_kb_per_core,
                        .l3_mb_total = topo.l3_mb_total,
                        .boost_ghz = 5.0,
                        .simd_width_bits = 512,
                        .vec_registers = 32,
                        .simd_freq_scale = 0.98,
                        .wide_mul_per_clk_per_core = 2.0,
                        .wide_mul_latency_cycles = 4,
                        .scalar_mul64_per_clk_per_core = 2.0,
                        .smt_efficiency = 0.72,
                        .cross_domain_penalty = 1.25,
                        .has_ternary_lut = feats.hasFastTernaryLut(),
                        .has_gfni = feats.hasGfni(),
                    };
                }
                if (topo.isZen4()) {
                    return .{
                        .name = "Host AMD Zen 4 (Double-Pumped AVX-512 IFMA)",
                        .arch = .x86_64,
                        .vendor = .amd,
                        .isa = .x86_64_avx512_ifma_double_pumped,
                        .physical_cores = topo.physical_cores,
                        .logical_threads = topo.logical_threads,
                        .cache_domains = topo.cache_domains,
                        .l1d_kb_per_core = topo.l1d_kb_per_core,
                        .l2_kb_per_core = topo.l2_kb_per_core,
                        .l3_mb_total = topo.l3_mb_total,
                        .boost_ghz = 4.7,
                        .simd_width_bits = 512,
                        .vec_registers = 32,
                        .simd_freq_scale = 0.94,
                        .wide_mul_per_clk_per_core = 1.0,
                        .wide_mul_latency_cycles = 5,
                        .scalar_mul64_per_clk_per_core = 1.5,
                        .smt_efficiency = 0.72,
                        .cross_domain_penalty = 1.25,
                        .has_ternary_lut = feats.hasFastTernaryLut(),
                        .has_gfni = feats.hasGfni(),
                    };
                }
                return .{
                    .name = "Host x86_64 AVX-512 IFMA",
                    .arch = .x86_64,
                    .vendor = topo.vendor,
                    .isa = .x86_64_avx512_ifma_intel,
                    .physical_cores = topo.physical_cores,
                    .logical_threads = topo.logical_threads,
                    .cache_domains = topo.cache_domains,
                    .l1d_kb_per_core = topo.l1d_kb_per_core,
                    .l2_kb_per_core = topo.l2_kb_per_core,
                    .l3_mb_total = topo.l3_mb_total,
                    .boost_ghz = 3.8,
                    .simd_width_bits = 512,
                    .vec_registers = 32,
                    .simd_freq_scale = 0.88,
                    .wide_mul_per_clk_per_core = 1.0,
                    .wide_mul_latency_cycles = 5,
                    .scalar_mul64_per_clk_per_core = 1.0,
                    .smt_efficiency = 0.75,
                    .cross_domain_penalty = 1.15,
                    .has_ternary_lut = feats.hasFastTernaryLut(),
                    .has_gfni = feats.hasGfni(),
                };
            }
            if (feats.hasAvxIfma()) {
                return .{
                    .name = "Host x86_64 AVX-IFMA (256b VEX)",
                    .arch = .x86_64,
                    .vendor = topo.vendor,
                    .isa = .x86_64_avx_ifma,
                    .physical_cores = topo.physical_cores,
                    .logical_threads = topo.logical_threads,
                    .cache_domains = topo.cache_domains,
                    .l1d_kb_per_core = topo.l1d_kb_per_core,
                    .l2_kb_per_core = topo.l2_kb_per_core,
                    .l3_mb_total = topo.l3_mb_total,
                    .boost_ghz = 4.8,
                    .simd_width_bits = 256,
                    .vec_registers = 16,
                    .simd_freq_scale = 0.96,
                    .wide_mul_per_clk_per_core = 1.0,
                    .wide_mul_latency_cycles = 4,
                    .scalar_mul64_per_clk_per_core = 1.5,
                    .smt_efficiency = 0.75,
                    .cross_domain_penalty = 1.15,
                    .has_ternary_lut = false,
                    .has_gfni = feats.hasGfni(),
                };
            }
            if (feats.avx2) {
                return .{
                    .name = "Host x86_64 AVX2",
                    .arch = .x86_64,
                    .vendor = topo.vendor,
                    .isa = .x86_64_avx2,
                    .physical_cores = topo.physical_cores,
                    .logical_threads = topo.logical_threads,
                    .cache_domains = topo.cache_domains,
                    .l1d_kb_per_core = topo.l1d_kb_per_core,
                    .l2_kb_per_core = topo.l2_kb_per_core,
                    .l3_mb_total = topo.l3_mb_total,
                    .boost_ghz = 4.0,
                    .simd_width_bits = 256,
                    .vec_registers = 16,
                    .simd_freq_scale = 1.0,
                    .wide_mul_per_clk_per_core = 0.5,
                    .wide_mul_latency_cycles = 5,
                    .scalar_mul64_per_clk_per_core = 1.0,
                    .smt_efficiency = 0.75,
                    .cross_domain_penalty = 1.15,
                    .has_ternary_lut = false,
                    .has_gfni = feats.hasGfni(),
                };
            }
            return .{
                .name = "Host x86_64 SSE2",
                .arch = .x86_64,
                .vendor = topo.vendor,
                .isa = .x86_64_sse2,
                .physical_cores = topo.physical_cores,
                .logical_threads = topo.logical_threads,
                .cache_domains = topo.cache_domains,
                .l1d_kb_per_core = topo.l1d_kb_per_core,
                .l2_kb_per_core = topo.l2_kb_per_core,
                .l3_mb_total = topo.l3_mb_total,
                .boost_ghz = 3.2,
                .simd_width_bits = 128,
                .vec_registers = 16,
                .simd_freq_scale = 1.0,
                .wide_mul_per_clk_per_core = 0.0,
                .wide_mul_latency_cycles = 0,
                .scalar_mul64_per_clk_per_core = 1.0,
                .smt_efficiency = 0.75,
                .cross_domain_penalty = 1.15,
                .has_ternary_lut = false,
                .has_gfni = false,
            };
        },
        else => return .{
            .name = "Host Portable Scalar",
            .arch = topo.arch,
            .vendor = topo.vendor,
            .isa = .scalar_portable,
            .physical_cores = topo.physical_cores,
            .logical_threads = topo.logical_threads,
            .cache_domains = topo.cache_domains,
            .l1d_kb_per_core = topo.l1d_kb_per_core,
            .l2_kb_per_core = topo.l2_kb_per_core,
            .l3_mb_total = topo.l3_mb_total,
            .boost_ghz = 2.5,
            .simd_width_bits = 64,
            .vec_registers = 0,
            .simd_freq_scale = 1.0,
            .wide_mul_per_clk_per_core = 0.0,
            .wide_mul_latency_cycles = 0,
            .scalar_mul64_per_clk_per_core = 1.0,
            .smt_efficiency = 1.0,
            .cross_domain_penalty = 1.0,
            .has_ternary_lut = false,
            .has_gfni = false,
        },
    }
}

/// Synthesize a `CpuArchSpec` describing the live host CPU from runtime probing.
pub fn detectHostArchSpec() CpuArchSpec {
    return archSpecFromDetected(hostFeatures(), hostTopology());
}

const can_atomic_cache = !builtin.single_threaded and
    builtin.os.tag != .freestanding and
    !builtin.cpu.arch.isWasm();

var host_feats_state: std.atomic.Value(u8) = .init(0); // 0=uninit, 1=probing, 2=ready
var host_feats_val: CpuFeatures = .{};

var host_topo_state: std.atomic.Value(u8) = .init(0); // 0=uninit, 1=probing, 2=ready
var host_topo_val: CpuTopology = .{};

/// Return cached host CPU SIMD & crypto features (thread-safe, probed once at runtime;
/// zero-syscall comptime fallback on freestanding / WASM targets).
pub fn hostFeatures() CpuFeatures {
    if (comptime !can_atomic_cache) {
        return detectCpuFeatures();
    }
    if (host_feats_state.load(.acquire) == 2) return host_feats_val;
    if (host_feats_state.cmpxchgStrong(0, 1, .acquire, .monotonic) == null) {
        host_feats_val = detectCpuFeatures();
        host_feats_state.store(2, .release);
        return host_feats_val;
    }
    while (host_feats_state.load(.acquire) != 2) {
        std.atomic.spinLoopHint();
    }
    return host_feats_val;
}

/// Return cached host CPU topology (physical cores, logical threads, caches; probed once).
pub fn hostTopology() CpuTopology {
    if (comptime !can_atomic_cache) {
        return detectCpuTopology();
    }
    if (host_topo_state.load(.acquire) == 2) return host_topo_val;
    if (host_topo_state.cmpxchgStrong(0, 1, .acquire, .monotonic) == null) {
        host_topo_val = detectCpuTopology();
        host_topo_state.store(2, .release);
        return host_topo_val;
    }
    while (host_topo_state.load(.acquire) != 2) {
        std.atomic.spinLoopHint();
    }
    return host_topo_val;
}

// =============================================================================
// Tropical-Resource Symmetric Monoidal Cost Algebra (`TropicalCost`)
// =============================================================================

/// Exact log2-space addition `log2(2^a + 2^b)` with `-inf` identity, `+inf` absorption,
/// NaN propagation, and overflow protection.
pub fn log2AddExp(a: f64, b: f64) f64 {
    if (std.math.isNan(a) or std.math.isNan(b)) return std.math.nan(f64);
    if (std.math.isPositiveInf(a) or std.math.isPositiveInf(b)) return std.math.inf(f64);
    if (std.math.isNegativeInf(a)) return b;
    if (std.math.isNegativeInf(b)) return a;
    const hi = @max(a, b);
    const lo = @min(a, b);
    if (hi - lo > LOG2_ADD_EXP_CUTOFF) return hi;
    return hi + @log2(1.0 + std.math.exp2(lo - hi));
}

/// Object/morphism resource profile in the Tropical-Resource Symmetric Monoidal Category.
/// - `composeSeq` (sequential pipeline): work & IO add in log2-space; peak RAM takes tropical max.
/// - `composePar` (monoidal tensor): critical-path work takes tropical max; RAM & IO add in log2-space.
pub const TropicalCost = struct {
    log2_work: f64,
    log2_ram_bytes: f64,
    log2_io_bytes: f64,
    bw_m: u32 = 0,
    bw_n: u32 = 0,

    /// Sequential monoidal unit (`work = 0`, `ram = 1 B (log2 = 0)`, `io = 0`).
    pub fn identity() TropicalCost {
        return .{
            .log2_work = -std.math.inf(f64),
            .log2_ram_bytes = 0.0,
            .log2_io_bytes = -std.math.inf(f64),
        };
    }

    /// Parallel monoidal unit (`work = 0`, `ram = 0`, `io = 0`).
    pub fn parIdentity() TropicalCost {
        return .{
            .log2_work = -std.math.inf(f64),
            .log2_ram_bytes = -std.math.inf(f64),
            .log2_io_bytes = -std.math.inf(f64),
        };
    }

    /// Sequential composition: work & IO add in log-space; peak RAM takes tropical max (propagating NaN).
    pub fn composeSeq(a: TropicalCost, b: TropicalCost) TropicalCost {
        return .{
            .log2_work = log2AddExp(a.log2_work, b.log2_work),
            .log2_ram_bytes = if (std.math.isNan(a.log2_ram_bytes) or std.math.isNan(b.log2_ram_bytes))
                std.math.nan(f64)
            else
                @max(a.log2_ram_bytes, b.log2_ram_bytes),
            .log2_io_bytes = log2AddExp(a.log2_io_bytes, b.log2_io_bytes),
            .bw_m = @max(a.bw_m, b.bw_m),
            .bw_n = @max(a.bw_n, b.bw_n),
        };
    }

    /// Parallel monoidal tensor: critical-path work takes max (propagating NaN); RAM & IO sum in log-space.
    pub fn composePar(a: TropicalCost, b: TropicalCost) TropicalCost {
        return .{
            .log2_work = if (std.math.isNan(a.log2_work) or std.math.isNan(b.log2_work))
                std.math.nan(f64)
            else
                @max(a.log2_work, b.log2_work),
            .log2_ram_bytes = log2AddExp(a.log2_ram_bytes, b.log2_ram_bytes),
            .log2_io_bytes = log2AddExp(a.log2_io_bytes, b.log2_io_bytes),
            .bw_m = @max(a.bw_m, b.bw_m),
            .bw_n = @max(a.bw_n, b.bw_n),
        };
    }

    pub fn approxEq(a: TropicalCost, b: TropicalCost, tol: f64) bool {
        const eqF = struct {
            fn go(x: f64, y: f64, eps: f64) bool {
                if (std.math.isNan(x) or std.math.isNan(y) or std.math.isNan(eps)) return false;
                if (x == y) return true;
                return @abs(x - y) <= eps;
            }
        }.go;
        return eqF(a.log2_work, b.log2_work, tol) and
            eqF(a.log2_ram_bytes, b.log2_ram_bytes, tol) and
            eqF(a.log2_io_bytes, b.log2_io_bytes, tol) and
            a.bw_m == b.bw_m and
            a.bw_n == b.bw_n;
    }
};

// =============================================================================
// Unit Tests
// =============================================================================

test "cpu: runtime feature, topology, and multi-arch spec synthesis consistency" {
    const feats = detectCpuFeatures();
    const topo = detectCpuTopology();
    const spec = detectHostArchSpec();

    try std.testing.expect(topo.physical_cores >= 1);
    try std.testing.expect(topo.logical_threads >= topo.physical_cores);
    try std.testing.expect(topo.smt_threads_per_core >= 1);
    try std.testing.expect(topo.cache_domains >= 1);
    try std.testing.expectEqual(topo.physical_cores, spec.physical_cores);
    try std.testing.expectEqual(topo.logical_threads, spec.logical_threads);
    try std.testing.expectEqual(feats.hasAvx512Ifma(), spec.isa.hasAvx512Ifma());

    if (feats.avx512ifma) {
        try std.testing.expect(feats.os_avx512_enabled);
        try std.testing.expect(feats.avx512f);
    }
    if (topo.isZen5()) {
        try std.testing.expect(feats.hasAvx512ExactSuite());
        try std.testing.expect(feats.hasFastTernaryLut());
        try std.testing.expectEqual(CpuIsa.x86_64_avx512_ifma_native, spec.isa);
    }

    // Synthetic cross-architecture spec validation (AVX-IFMA, Apple Silicon, Neoverse SVE2, RVV, WASM)
    const arl_spec = archSpecFromDetected(
        .{ .os_avx_enabled = true, .avx2 = true, .avx_ifma = true, .gfni = true },
        .{ .arch = .x86_64, .vendor = .intel, .physical_cores = 24, .logical_threads = 24 },
    );
    try std.testing.expectEqual(CpuIsa.x86_64_avx_ifma, arl_spec.isa);
    try std.testing.expect(arl_spec.isa.hasIfma());
    try std.testing.expect(!arl_spec.isa.hasAvx512Ifma());
    try std.testing.expectEqual(@as(u16, 256), arl_spec.simd_width_bits);

    const apple_spec = archSpecFromDetected(
        .{ .neon = true, .arm_aes = true, .arm_pmull = true, .arm_sha3 = true },
        .{ .arch = .aarch64, .vendor = .apple, .physical_cores = 12, .logical_threads = 12, .l1d_kb_per_core = 128, .l2_kb_per_core = 4096 },
    );
    try std.testing.expectEqual(CpuIsa.aarch64_neon_apple, apple_spec.isa);
    try std.testing.expect(apple_spec.has_ternary_lut);
    try std.testing.expectEqual(@as(u16, 128), apple_spec.simd_width_bits);

    const sve2_spec = archSpecFromDetected(
        .{ .neon = true, .sve = true, .sve2 = true, .arm_sha3 = true },
        .{ .arch = .aarch64, .vendor = .arm, .physical_cores = 72, .logical_threads = 72 },
    );
    try std.testing.expectEqual(CpuIsa.aarch64_sve2, sve2_spec.isa);
    try std.testing.expect(sve2_spec.usesWideSimd());

    const rvv_spec = archSpecFromDetected(
        .{ .rvv = true, .rv_zba = true, .rv_zbb = true },
        .{ .arch = .riscv64, .vendor = .sifive, .physical_cores = 8, .logical_threads = 8 },
    );
    try std.testing.expectEqual(CpuIsa.riscv64_rvv, rvv_spec.isa);
    try std.testing.expectEqual(@as(u16, 256), rvv_spec.simd_width_bits);

    const wasm_spec = archSpecFromDetected(
        .{ .wasm_simd128 = true },
        .{ .arch = .wasm32, .vendor = .other, .physical_cores = 1, .logical_threads = 1 },
    );
    try std.testing.expectEqual(CpuIsa.wasm_simd128, wasm_spec.isa);
    try std.testing.expectEqual(@as(u16, 128), wasm_spec.simd_width_bits);
}

test "cpu: TropicalCost monoid identity, associativity, and parallel commutativity" {
    const a: TropicalCost = .{ .log2_work = 20.5, .log2_ram_bytes = 28.0, .log2_io_bytes = 18.0, .bw_m = 64, .bw_n = 16 };
    const b: TropicalCost = .{ .log2_work = 21.25, .log2_ram_bytes = 24.0, .log2_io_bytes = 19.5, .bw_m = 32, .bw_n = 32 };
    const c: TropicalCost = .{ .log2_work = 19.75, .log2_ram_bytes = 30.0, .log2_io_bytes = 17.0, .bw_m = 48, .bw_n = 8 };

    const id_seq = TropicalCost.identity();
    try std.testing.expect(TropicalCost.approxEq(TropicalCost.composeSeq(id_seq, a), a, 1e-12));
    try std.testing.expect(TropicalCost.approxEq(TropicalCost.composeSeq(a, id_seq), a, 1e-12));

    const seq_lhs = TropicalCost.composeSeq(TropicalCost.composeSeq(a, b), c);
    const seq_rhs = TropicalCost.composeSeq(a, TropicalCost.composeSeq(b, c));
    try std.testing.expect(TropicalCost.approxEq(seq_lhs, seq_rhs, 1e-11));

    const id_par = TropicalCost.parIdentity();
    try std.testing.expect(TropicalCost.approxEq(TropicalCost.composePar(id_par, a), a, 1e-12));
    try std.testing.expect(TropicalCost.approxEq(TropicalCost.composePar(a, id_par), a, 1e-12));

    const par_lhs = TropicalCost.composePar(TropicalCost.composePar(a, b), c);
    const par_rhs = TropicalCost.composePar(a, TropicalCost.composePar(b, c));
    try std.testing.expect(TropicalCost.approxEq(par_lhs, par_rhs, 1e-11));
    try std.testing.expect(TropicalCost.approxEq(TropicalCost.composePar(a, b), TropicalCost.composePar(b, a), 1e-12));

    const half: TropicalCost = .{ .log2_work = 20.0, .log2_ram_bytes = 16.0, .log2_io_bytes = 12.0 };
    const seq2 = TropicalCost.composeSeq(half, half);
    try std.testing.expect(@abs(seq2.log2_work - 21.0) < 1e-12);
    try std.testing.expect(@abs(seq2.log2_ram_bytes - 16.0) < 1e-12);
    const par2 = TropicalCost.composePar(half, half);
    try std.testing.expect(@abs(par2.log2_work - 20.0) < 1e-12);
    try std.testing.expect(@abs(par2.log2_ram_bytes - 17.0) < 1e-12);

    // +inf absorption, NaN propagation, and +-inf approxEq parity
    const pos_inf = std.math.inf(f64);
    const neg_inf = -std.math.inf(f64);
    try std.testing.expect(std.math.isPositiveInf(log2AddExp(pos_inf, pos_inf)));
    try std.testing.expect(std.math.isPositiveInf(log2AddExp(pos_inf, neg_inf)));
    try std.testing.expect(std.math.isPositiveInf(log2AddExp(neg_inf, pos_inf)));
    try std.testing.expect(std.math.isNan(log2AddExp(std.math.nan(f64), 1.0)));
    try std.testing.expect(std.math.isNan(log2AddExp(neg_inf, std.math.nan(f64))));

    const inf_cost: TropicalCost = .{ .log2_work = pos_inf, .log2_ram_bytes = 1.0, .log2_io_bytes = 1.0 };
    const seq_inf = TropicalCost.composeSeq(inf_cost, inf_cost);
    try std.testing.expect(std.math.isPositiveInf(seq_inf.log2_work));
    try std.testing.expect(TropicalCost.approxEq(inf_cost, inf_cost, 1e-9));
    try std.testing.expect(!TropicalCost.approxEq(inf_cost, TropicalCost.identity(), 1e-9));
    const nan_cost: TropicalCost = .{ .log2_work = std.math.nan(f64), .log2_ram_bytes = 1.0, .log2_io_bytes = 1.0 };
    try std.testing.expect(!TropicalCost.approxEq(nan_cost, nan_cost, 1e-9));

    // NaN propagates explicitly through max fields in composeSeq and composePar.
    const nan_ram: TropicalCost = .{ .log2_work = 1.0, .log2_ram_bytes = std.math.nan(f64), .log2_io_bytes = 2.0 };
    const finite_cost: TropicalCost = .{ .log2_work = 3.0, .log2_ram_bytes = 4.0, .log2_io_bytes = 5.0 };
    try std.testing.expect(std.math.isNan(TropicalCost.composeSeq(nan_ram, finite_cost).log2_ram_bytes));
    try std.testing.expect(std.math.isNan(TropicalCost.composeSeq(finite_cost, nan_ram).log2_ram_bytes));
    try std.testing.expect(std.math.isNan(TropicalCost.composePar(nan_cost, finite_cost).log2_work));
    try std.testing.expect(std.math.isNan(TropicalCost.composePar(finite_cost, nan_cost).log2_work));
}
