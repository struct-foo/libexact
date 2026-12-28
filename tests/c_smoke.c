#include "libexact.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    /* 1. Version, dispatch mode, CPU probing & TropicalCost */
    const char *ver = exact_version();
    assert(ver != NULL && strcmp(ver, "0.8.1") == 0);

    ExactCpuIsa isa = exact_active_isa();
    assert(exact_isa_name(isa) != NULL && strlen(exact_isa_name(isa)) > 0);

    ExactCpuFeatures feats;
    assert(exact_detect_cpu_features(&feats) == EXACT_STATUS_OK);
    assert(feats.best_simd_bits >= 64);

    ExactCpuTopology topo;
    assert(exact_detect_cpu_topology(&topo) == EXACT_STATUS_OK);
    assert(topo.physical_cores >= 1);
    assert(topo.logical_threads >= topo.physical_cores);

    ExactCpuArchSpec spec;
    assert(exact_detect_host_arch_spec(&spec) == EXACT_STATUS_OK);
    assert(spec.simd_width_bits >= 64);

    ExactTropicalCost half = { 20.0, 16.0, 12.0, 0, 0 };
    ExactTropicalCost seq2 = exact_tropical_compose_seq(half, half);
    assert(fabs(seq2.log2_work - 21.0) < 1e-12);
    assert(fabs(seq2.log2_ram_bytes - 16.0) < 1e-12);

    /* 2. Crandall-50 FWHT, batch mul, and Garner CRT */
    assert(exact_crandall50_num_primes() == 24);
    uint64_t p0 = exact_crandall50_prime(0);
    uint64_t c0 = exact_crandall50_c(0);
    assert(p0 == (((uint64_t)1 << 50) - c0));

    uint64_t a[16], b[16], dst[16];
    for (int i = 0; i < 16; ++i) {
        a[i] = (uint64_t)(i * 1000003ULL + 7ULL) % p0;
        b[i] = (uint64_t)(i * 999983ULL + 13ULL) % p0;
    }
    assert(exact_mul_mod_crandall50_batch(c0, p0, dst, a, b, 16) == EXACT_STATUS_OK);
    for (int i = 0; i < 16; ++i) {
        __uint128_t exp = ((__uint128_t)a[i] * (__uint128_t)b[i]) % p0;
        assert(dst[i] == (uint64_t)exp);
    }

    uint64_t fwht[16];
    memcpy(fwht, a, sizeof(fwht));
    assert(exact_fwht_inplace_mod50(4, fwht, c0) == EXACT_STATUS_OK);
    assert(exact_fwht_inplace_mod50(4, fwht, c0) == EXACT_STATUS_OK);
    for (int i = 0; i < 16; ++i) {
        assert(fwht[i] == ((a[i] * 16ULL) % p0));
    }

    ExactGarnerCrt24 *crt = exact_garner_crt24_new();
    assert(crt != NULL);
    uint64_t residues[24];
    int64_t orig = -987654321012345LL;
    assert(exact_garner_crt24_decompose_i64(crt, orig, residues) == EXACT_STATUS_OK);
    int64_t rec = 0;
    assert(exact_garner_crt24_reconstruct_i64(crt, residues, &rec) == EXACT_STATUS_OK);
    assert(rec == orig);
    uint8_t le160[160];
    int is_neg = 0;
    assert(exact_garner_crt24_reconstruct_le_bytes(crt, residues, le160, sizeof(le160), &is_neg) == EXACT_STATUS_OK);
    assert(is_neg == 1);
    exact_garner_crt24_free(crt);

    /* 3. BinaryFuse8 */
    uint64_t keys[64];
    for (int i = 0; i < 64; ++i) keys[i] = exact_splitmix64((uint64_t)(i + 42));
    ExactBfuse8 *filt = NULL;
    assert(exact_bfuse8_build(keys, 64, &filt) == EXACT_STATUS_OK);
    assert(filt != NULL);
    size_t blob_len = 0;
    const uint8_t *blob = exact_bfuse8_bytes(filt, &blob_len);
    assert(blob != NULL && blob_len == exact_bfuse8_estimate_bytes(64));
    for (int i = 0; i < 64; ++i) {
        assert(exact_bfuse8_contains(filt, keys[i]) == 1);
        assert(exact_bfuse8_contains_bytes(blob, blob_len, keys[i]) == 1);
    }
    exact_bfuse8_free(filt);

    /* 4. Gauss 2D, dynamic LLL, and MinimalEllipse2D */
    int64_t v0[2] = { 1000003, 0 };
    int64_t v1[2] = { 314159, 1 };
    assert(exact_gauss_reduce_2d_i64(v0, v1) == EXACT_STATUS_OK);
    assert(v0[0] * v0[0] + v0[1] * v0[1] < 2000000);

    int64_t basis[16] = {
        1, 1, 1, 1,
        -1, 0, 2, 1,
        3, 5, 6, 1,
        10, 17, 23, 7
    };
    assert(exact_lll_reduce_gram_i64_f64(4, basis, NULL, 0.99, 4000) == EXACT_STATUS_OK);
    assert(basis[0] * basis[0] + basis[1] * basis[1] + basis[2] * basis[2] + basis[3] * basis[3] <= 4);

    ExactMinimalEllipse2D ell;
    assert(exact_minimal_ellipse2d_init(-1693, 1046, 2463, 4385, 1.0, 0.0, 1.4, 200000.0, 8192, 4096, &ell) == EXACT_STATUS_OK);
    assert(exact_minimal_ellipse2d_contains(&ell, 0, 0) == 1);

    /* 5. UndoGroupoidF2 */
    ExactUndoGroupoidF2 *g = exact_undo_groupoid_f2_new(8);
    assert(g != NULL);
    assert(exact_undo_groupoid_f2_add_xor2(g, 0, 1, 1, 10) == EXACT_GROUPOID_MERGED);
    size_t lvl = 0;
    assert(exact_undo_groupoid_f2_push_level(g, &lvl) == EXACT_STATUS_OK && lvl == 1);
    assert(exact_undo_groupoid_f2_add_xor2(g, 1, 2, 0, 20) == EXACT_GROUPOID_MERGED);
    assert(exact_undo_groupoid_f2_add_xor2(g, 0, 2, 0, 99) == EXACT_GROUPOID_HOLONOMY_CONFLICT);
    uint32_t reasons[8];
    size_t rcnt = 0;
    assert(exact_undo_groupoid_f2_collect_reasons(g, 0, 2, reasons, 8, &rcnt) == EXACT_STATUS_OK);
    assert(rcnt == 2);
    assert(exact_undo_groupoid_f2_pin(g, 2, 1, 30) == EXACT_GROUPOID_PINNED);
    assert(exact_undo_groupoid_f2_resolve(g, 0) == 0);
    assert(exact_undo_groupoid_f2_pop_level(g) == EXACT_STATUS_OK);
    assert(exact_undo_groupoid_f2_resolve(g, 0) == -1);
    exact_undo_groupoid_f2_free(g);

    /* 6. SIMD DSP & Fused SDR Kernels */
    ExactFftPlanF32 *fft = exact_dsp_fft_plan_f32_new(64);
    assert(fft != NULL);
    ExactComplexF32 sig[64], spec_c[64], scr[256];
    float win[64], db[64], pscr[64];
    assert(exact_dsp_window_hann_f32(win, 64, 1) == EXACT_STATUS_OK);
    for (int i = 0; i < 64; ++i) {
        double ang = 2.0 * 3.14159265358979323846 * 12.0 * (double)i / 64.0;
        sig[i].re = (float)cos(ang);
        sig[i].im = (float)sin(ang);
    }
    assert(exact_dsp_fft_f32_forward(fft, spec_c, sig, scr, 256) == EXACT_STATUS_OK);
    ExactPowerStatsF32 pstats;
    assert(exact_dsp_power_stats_f32(spec_c, 64, &pstats) == EXACT_STATUS_OK);
    assert(pstats.argmax == 12);

    assert(exact_dsp_spectrum_f32(fft, db, sig, win, 1.0f / 4096.0f, 1e-12f, 1, EXACT_DSP_ACCURACY_EXACT, scr, 256) == EXACT_STATUS_OK);
    float p10 = 0.0f, p90 = 0.0f;
    assert(exact_dsp_percentiles_two_f32(db, 64, 0.10, 0.90, pscr, &p10, &p90) == EXACT_STATUS_OK);
    assert(p90 >= p10);

    ExactThresholdRunF32 runs[8];
    size_t run_cnt = 0;
    assert(exact_dsp_threshold_runs_f32(runs, 8, db, 64, -20.0f, &run_cnt) == EXACT_STATUS_OK);
    assert(run_cnt >= 1);

    ExactNormCorrF32 nc;
    assert(exact_dsp_correlate_normalized_f32(sig, sig, 64, 1e-12, &nc) == EXACT_STATUS_OK);
    assert(fabs(nc.magnitude - 1.0f) < 1e-4f);

    uint8_t raw_u8[8] = { 255, 128, 0, 128, 128, 255, 128, 0 };
    ExactComplexF32 iq[4];
    size_t written = 0;
    assert(exact_dsp_iq_convert_f32(iq, 4, raw_u8, 8, EXACT_IQ_FMT_U8_INTERLEAVED, 1.0f, &written) == EXACT_STATUS_OK);
    assert(written == 4 && iq[0].re > 0.99f);
    assert(fabs(exact_dsp_bessel_i0(0.0) - 1.0) < 1e-12);
    exact_dsp_fft_plan_f32_free(fft);

    printf("libexact C smoke test OK (version=%s, isa=%s, runtime_dispatch=%d)\n",
           ver, exact_isa_name(isa), exact_runtime_dispatch_enabled());
    return 0;
}
