# Exact Arithmetic, Lattice, Groupoid & Hardware SIMD Primitives

Beyond `libexact.dsp`, `libexact` ships the freestanding exact arithmetic and algebraic engines used in high-assurance SAT solving, cryptography, and computational geometry:

- **`wide_arith`**: Width-parameterized `Vec(W)` radix-52 multi-limb modular arithmetic (`madd52lo`/`madd52hi`, Crandall 1/2-limb, Montgomery CIOS) specialized across x86-64 AVX-512 IFMA, AVX-IFMA, AVX2, SSE2, ARM64 NEON/SVE2, RISC-V RVV, WebAssembly SIMD128, and scalar targets.
- **`sparse_mont`**: Comptime-specialized `SparseMont(W, L, M)` redundant lazy Montgomery rings with unit-limb carry collapse.
- **`curves`**: Fast curve field arithmetic (`secp112r1`, `curve125`).
- **`crandall_rns_fwht`**: 24×50-bit Crandall-prime RNS (`M > 2^1199.99`), exact 1280-bit signed Garner CRT (`GarnerCrt24`), vectorized mod-p FWHT, and 4-array complex XOR convolution.
- **`lattice`**: Freestanding 2D Lagrange-Gauss reduction and `f64`/`f128` SIMD Cholesky/Gram LLL (`lllReduceGram`, `lllReduceEuclidean`, `lllReduceWeighted`, `lllReduceGramDynamic`).
- **`ellipsoid`**: Pullback `MinimalEllipse2D` and arbitrary-dimension `MinimalEllipsoidND(Dim)` with zero-allocation Fincke-Pohst enumeration.
- **`groupoid`**: Generic invertible affine groupoids (`AffineGroupoidEx`, `OnlineG2Pool`, `LazyG2Pool`) and backtrackable `UndoGroupoidF2` with spanning-tree reason extraction.
- **`bfuse`**: Frozen binary-ABI Graf-Lemire `BinaryFuse8` static membership filters (~1.13 B/key).
- **`simd_kernels`**: Bit-exact hardware-dispatched `dotI8U8`, `evalBatch16DotsI8U8`, `sha256Compress1x`/`2x`, `gf2AffineTransform8x8`, `pext64`, and `ternlog3U64x8`.
- **`cpu`**: Zero-libc cross-architecture feature/topology probing (`hostFeatures()`, `hostTopology()`, `detectHostArchSpec()`) and `TropicalCost` symmetric monoidal cost composition.
