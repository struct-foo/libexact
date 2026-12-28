{
  description = "libexact: multi-architecture freestanding exact arithmetic, DSP/SDR, lattice, groupoid, RNS FWHT, and BinaryFuse8 library for Zig and C99/C++17";

  # nixos-unstable @ 2026-12-26 (provides Zig 0.17.1 and Lean 4.37.1).
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/dc6ea0273c338051f4e9a3cbfc6f6525e1a04aa0";

  outputs = { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f system);
      pkgsFor = system: import nixpkgs { inherit system; };
    in
    {
      devShells = forAllSystems (system:
        let
          pkgs = pkgsFor system;
          zig = pkgs.zigPackages."0.17" or pkgs.zig_0_17 or pkgs.zig;
        in
        {
          default = pkgs.mkShell {
            packages = with pkgs; [
              zig
              zls
              clang
            ];
            shellHook = ''
              echo "[libexact] zig $(zig version)"
            '';
          };

          # Formal verification shell: Lean 4.37.1 + Lake for `verification/`.
          verification = pkgs.mkShell {
            packages = with pkgs; [
              lean4
              elan
              curl
              git
            ];
            shellHook = ''
              echo "[libexact-verification] $(lean --version | head -n1)"
            '';
          };
        });
    };
}
