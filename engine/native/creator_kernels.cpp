// Creator Engine Phase 5 — Stabilized fused native C++ kernel (OpenMP, portable + runtime AVX2 dispatch).
// Compiles portably with GCC/MinGW (NO global -mavx2; safe on any x86-64 CPU):
//   g++ -O3 -shared -fopenmp -o creator_kernels.dll creator_kernels.cpp -static-libgcc -static-libstdc++
// Verified imported DLLs: KERNEL32.dll and msvcrt.dll only (self-contained for Windows packaging).

#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define CE_X86_64 1
#else
#define CE_X86_64 0
#endif

static inline int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline uint8_t clamp_u8(int v) {
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

static inline int round_div256(int v) {
    return (v + (v >= 0 ? 128 : -128)) / 256;
}

static inline int luma_bt601(int b, int g, int r) {
    return (29 * b + 150 * g + 77 * r) >> 8;
}

#if CE_X86_64
__attribute__((target("avx2")))
static float mean_abs_diff_avx2(const uint8_t* a, const uint8_t* b, size_t n_bytes) {
    uint64_t total = 0;
    size_t i = 0;
    __m256i acc = _mm256_setzero_si256();
    // Flush every 4096 bytes? sad_epu8 yields 4x uint64 sums, never overflows for realistic frames.
    for (; i + 32 <= n_bytes; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i*)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i*)(b + i));
        __m256i sad = _mm256_sad_epu8(va, vb);
        acc = _mm256_add_epi64(acc, sad);
    }
    uint64_t lanes[4];
    _mm256_storeu_si256((__m256i*)lanes, acc);
    total = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; i < n_bytes; ++i) {
        total += (uint64_t)abs((int)a[i] - (int)b[i]);
    }
    return n_bytes > 0 ? (float)((double)total / (double)n_bytes) : 0.0f;
}
#endif

static float mean_abs_diff_portable(const uint8_t* a, const uint8_t* b, size_t n_bytes) {
    uint64_t total = 0;
    #pragma omp parallel for reduction(+:total) schedule(static)
    for (size_t i = 0; i < n_bytes; ++i) {
        total += (uint64_t)abs((int)a[i] - (int)b[i]);
    }
    return n_bytes > 0 ? (float)((double)total / (double)n_bytes) : 0.0f;
}

static int detect_cpu_features_internal() {
    int flags = 0;
#if CE_X86_64
    if (__builtin_cpu_supports("sse4.2")) flags |= 1;
    if (__builtin_cpu_supports("avx2")) flags |= 2;
#endif
    return flags;
}

// Compute quarter-res 4x4 block-averaged motion gate matching Python _MotionGatedTemporalDenoiser.
// Fills static_s[sw * sh] in [0..255] and returns mean_static in [0..1].
static float compute_quarter_res_motion_gate(
    const uint8_t* cur,
    const uint8_t* prev,
    int w, int h,
    int sw, int sh,
    float motion_thresh,
    uint8_t* static_s
) {
    const float inv_mt = 1.0f / (motion_thresh > 1.0f ? motion_thresh : 1.0f);
    double static_sum = 0.0;
    const int bx_max = w;
    const int by_max = h;

    #pragma omp parallel for reduction(+:static_sum) schedule(static)
    for (int sy = 0; sy < sh; ++sy) {
        int y0 = (sy * by_max) / sh;
        int y1 = ((sy + 1) * by_max) / sh;
        if (y1 <= y0) y1 = y0 + 1;
        for (int sx = 0; sx < sw; ++sx) {
            int x0 = (sx * bx_max) / sw;
            int x1 = ((sx + 1) * bx_max) / sw;
            if (x1 <= x0) x1 = x0 + 1;

            int cb_s = 0, cg_s = 0, cr_s = 0;
            int pb_s = 0, pg_s = 0, pr_s = 0;
            int cnt = 0;
            for (int y = y0; y < y1; ++y) {
                const uint8_t* pc = cur + (size_t)y * w * 3;
                const uint8_t* pp = prev + (size_t)y * w * 3;
                for (int x = x0; x < x1; ++x) {
                    int idx = x * 3;
                    cb_s += pc[idx];
                    cg_s += pc[idx + 1];
                    cr_s += pc[idx + 2];
                    pb_s += pp[idx];
                    pg_s += pp[idx + 1];
                    pr_s += pp[idx + 2];
                    ++cnt;
                }
            }
            int db = abs(cb_s - pb_s) / cnt;
            int dg = abs(cg_s - pg_s) / cnt;
            int dr = abs(cr_s - pr_s) / cnt;
            int ldiff = luma_bt601(db, dg, dr);
            float st = (motion_thresh - (float)ldiff) * inv_mt;
            if (st < 0.0f) st = 0.0f;
            if (st > 1.0f) st = 1.0f;
            static_s[sy * sw + sx] = (uint8_t)(st * 255.0f + 0.5f);
            static_sum += (double)st;
        }
    }
    return (sw > 0 && sh > 0) ? (float)(static_sum / (double)(sw * sh)) : 0.0f;
}

extern "C" {

// Bit 0: SSE4.2, Bit 1: AVX2
__declspec(dllexport) int get_cpu_features(void) {
    return detect_cpu_features_internal();
}

__declspec(dllexport) const char* get_simd_dispatch_name(void) {
    int f = detect_cpu_features_internal();
    return (f & 2) ? "avx2_dispatch" : ((f & 1) ? "sse42_portable" : "scalar_portable");
}

// Fast mean abs diff with runtime AVX2 dispatch (used for instant shot-transition detection).
__declspec(dllexport) float frame_mean_diff_fast(
    const uint8_t* a, const uint8_t* b, int w, int h
) {
    const size_t n_bytes = (size_t)w * (size_t)h * 3;
#if CE_X86_64
    if (detect_cpu_features_internal() & 2) {
        return mean_abs_diff_avx2(a, b, n_bytes);
    }
#endif
    return mean_abs_diff_portable(a, b, n_bytes);
}

// Run temporal denoise (quarter-res block-averaged motion gate) + combined tone/WB/warmth LUT only.
// Used right before CLAHE when haze/flat local contrast activates so stage order matches CleanGradeNode exactly.
__declspec(dllexport) void run_temporal_and_lut(
    const uint8_t* src_bgr,
    uint8_t* dst_bgr,
    uint8_t* prev_bgr,
    uint8_t* motion_buf,        // sw_m * sh_m uint8 scratch (nullable)
    const uint8_t* bgr_lut,     // 256 * 3 uint8
    int w, int h, int sw_m, int sh_m,
    float temporal_strength,
    float motion_thresh,
    int shot_cut_reset
) {
    const int use_td = (prev_bgr != NULL && temporal_strength > 0.001f && !shot_cut_reset && motion_buf != NULL && sw_m > 1 && sh_m > 1);
    float mean_static = 0.0f;
    int td_mode = 0; // 0 = off, 1 = uniform, 2 = spatial mask
    int uniform_aq = 0;
    if (use_td) {
        mean_static = compute_quarter_res_motion_gate(src_bgr, prev_bgr, w, h, sw_m, sh_m, motion_thresh, motion_buf);
        if (mean_static > 0.88f) {
            td_mode = 1;
            uniform_aq = (int)(temporal_strength * mean_static * 256.0f + 0.5f);
        } else if (mean_static >= 0.08f) {
            td_mode = 2;
        }
    }
    const float sx_m = (float)(sw_m - 1) / (float)(w > 1 ? w - 1 : 1);
    const float sy_m = (float)(sh_m - 1) / (float)(h > 1 ? h - 1 : 1);
    const int t_q8 = (int)(temporal_strength * 256.0f + 0.5f);

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const size_t row = (size_t)y * w * 3;
        const float fy = (float)y * sy_m;
        const int y0 = (int)fy;
        const int y1 = (y0 + 1 < sh_m) ? y0 + 1 : y0;
        const float wy = fy - (float)y0;
        const float iwy = 1.0f - wy;

        for (int x = 0; x < w; ++x) {
            const size_t i = row + (size_t)x * 3;
            int b = src_bgr[i];
            int g = src_bgr[i + 1];
            int r = src_bgr[i + 2];

            if (td_mode == 1) {
                b += round_div256(((int)prev_bgr[i] - b) * uniform_aq);
                g += round_div256(((int)prev_bgr[i + 1] - g) * uniform_aq);
                r += round_div256(((int)prev_bgr[i + 2] - r) * uniform_aq);
            } else if (td_mode == 2) {
                float fx = (float)x * sx_m;
                int x0 = (int)fx;
                int x1 = (x0 + 1 < sw_m) ? x0 + 1 : x0;
                float wx = fx - (float)x0;
                float iwx = 1.0f - wx;
                float st = (motion_buf[y0 * sw_m + x0] * iwx + motion_buf[y0 * sw_m + x1] * wx) * iwy
                         + (motion_buf[y1 * sw_m + x0] * iwx + motion_buf[y1 * sw_m + x1] * wx) * wy;
                int aq = ((int)st * t_q8) >> 8;
                if (aq > 0) {
                    b += round_div256(((int)prev_bgr[i] - b) * aq);
                    g += round_div256(((int)prev_bgr[i + 1] - g) * aq);
                    r += round_div256(((int)prev_bgr[i + 2] - r) * aq);
                }
            }
            if (prev_bgr != NULL) {
                prev_bgr[i] = (uint8_t)clamp_i(b, 0, 255);
                prev_bgr[i + 1] = (uint8_t)clamp_i(g, 0, 255);
                prev_bgr[i + 2] = (uint8_t)clamp_i(r, 0, 255);
            }
            dst_bgr[i]     = bgr_lut[clamp_i(b, 0, 255) * 3 + 0];
            dst_bgr[i + 1] = bgr_lut[clamp_i(g, 0, 255) * 3 + 1];
            dst_bgr[i + 2] = bgr_lut[clamp_i(r, 0, 255) * 3 + 2];
        }
    }
}

// Separable Gaussian/Box blur helper for sharpening (mode 0=box 3x3, 1=gauss 3x3 [1,2,1]/4, 2=gauss 5x5 [1,4,6,4,1]/16).
static void blur_for_sharpen(
    const uint8_t* src,
    uint8_t* tmp,
    uint8_t* dst,
    int w, int h,
    int mode
) {
    const int stride = w * 3;
    if (mode == 2) {
        // 5-tap separable Gaussian [1, 4, 6, 4, 1] / 16 (approx sigma ~1.05, matches cv2.GaussianBlur sigma=1.0 closely!)
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            const uint8_t* r = src + (size_t)y * stride;
            uint8_t* t = tmp + (size_t)y * stride;
            for (int x = 0; x < w; ++x) {
                int xm2 = clamp_i(x - 2, 0, w - 1) * 3;
                int xm1 = clamp_i(x - 1, 0, w - 1) * 3;
                int x0  = x * 3;
                int xp1 = clamp_i(x + 1, 0, w - 1) * 3;
                int xp2 = clamp_i(x + 2, 0, w - 1) * 3;
                t[x0 + 0] = (uint8_t)((r[xm2] + 4*r[xm1] + 6*r[x0] + 4*r[xp1] + r[xp2] + 8) >> 4);
                t[x0 + 1] = (uint8_t)((r[xm2+1] + 4*r[xm1+1] + 6*r[x0+1] + 4*r[xp1+1] + r[xp2+1] + 8) >> 4);
                t[x0 + 2] = (uint8_t)((r[xm2+2] + 4*r[xm1+2] + 6*r[x0+2] + 4*r[xp1+2] + r[xp2+2] + 8) >> 4);
            }
        }
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            const uint8_t* rm2 = tmp + (size_t)clamp_i(y - 2, 0, h - 1) * stride;
            const uint8_t* rm1 = tmp + (size_t)clamp_i(y - 1, 0, h - 1) * stride;
            const uint8_t* r0  = tmp + (size_t)y * stride;
            const uint8_t* rp1 = tmp + (size_t)clamp_i(y + 1, 0, h - 1) * stride;
            const uint8_t* rp2 = tmp + (size_t)clamp_i(y + 2, 0, h - 1) * stride;
            uint8_t* d = dst + (size_t)y * stride;
            for (int k = 0; k < stride; ++k) {
                d[k] = (uint8_t)((rm2[k] + 4*rm1[k] + 6*r0[k] + 4*rp1[k] + rp2[k] + 8) >> 4);
            }
        }
    } else if (mode == 1) {
        // 3-tap separable Gaussian [1, 2, 1] / 4
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            const uint8_t* r = src + (size_t)y * stride;
            uint8_t* t = tmp + (size_t)y * stride;
            for (int x = 0; x < w; ++x) {
                int xm1 = clamp_i(x - 1, 0, w - 1) * 3;
                int x0  = x * 3;
                int xp1 = clamp_i(x + 1, 0, w - 1) * 3;
                t[x0 + 0] = (uint8_t)((r[xm1] + (r[x0] << 1) + r[xp1] + 2) >> 2);
                t[x0 + 1] = (uint8_t)((r[xm1+1] + (r[x0+1] << 1) + r[xp1+1] + 2) >> 2);
                t[x0 + 2] = (uint8_t)((r[xm1+2] + (r[x0+2] << 1) + r[xp1+2] + 2) >> 2);
            }
        }
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            const uint8_t* rm1 = tmp + (size_t)clamp_i(y - 1, 0, h - 1) * stride;
            const uint8_t* r0  = tmp + (size_t)y * stride;
            const uint8_t* rp1 = tmp + (size_t)clamp_i(y + 1, 0, h - 1) * stride;
            uint8_t* d = dst + (size_t)y * stride;
            for (int k = 0; k < stride; ++k) {
                d[k] = (uint8_t)((rm1[k] + (r0[k] << 1) + rp1[k] + 2) >> 2);
            }
        }
    } else {
        // Mode 0: 3x3 box blur (legacy Phase 4)
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            const uint8_t* ru = src + (size_t)clamp_i(y - 1, 0, h - 1) * stride;
            const uint8_t* rm = src + (size_t)y * stride;
            const uint8_t* rd = src + (size_t)clamp_i(y + 1, 0, h - 1) * stride;
            uint8_t* d = dst + (size_t)y * stride;
            for (int x = 0; x < w; ++x) {
                int xl = clamp_i(x - 1, 0, w - 1) * 3;
                int x0 = x * 3;
                int xr = clamp_i(x + 1, 0, w - 1) * 3;
                for (int c = 0; c < 3; ++c) {
                    int s = ru[xl+c] + ru[x0+c] + ru[xr+c]
                          + rm[xl+c] + rm[x0+c] + rm[xr+c]
                          + rd[xl+c] + rd[x0+c] + rd[xr+c];
                    d[x0 + c] = (uint8_t)((s + 4) / 9);
                }
            }
        }
    }
}

// Fused Pass 1 (optional quarter-res motion-gated temporal denoise + combined LUT
//               + quarter-res bilinear face lift + luma-preserving YCrCb skin-protected saturation)
// and optional Pass 2 (Sobel edge-gated, deadband-cored, contrast-limited sharpen with selectable kernel).
__declspec(dllexport) void process_frame_fused(
    const uint8_t* src_bgr,
    uint8_t* work_bgr,          // intermediate buffer (size w*h*3)
    uint8_t* dst_bgr,           // final output buffer (size w*h*3)
    uint8_t* prev_bgr,          // nullable; updated in-place for temporal denoise
    uint8_t* motion_buf,        // sw_m * sh_m uint8 scratch (nullable)
    uint8_t* blur_tmp_bgr,      // w*h*3 scratch for separable Gaussian sharpen (nullable)
    uint8_t* blur_out_bgr,      // w*h*3 scratch for separable Gaussian sharpen (nullable)
    const uint8_t* bgr_lut,     // 256 * 3 uint8
    const uint8_t* face_lut,    // 256 uint8 (nullable)
    const uint8_t* face_mask_s, // sw * sh uint8 (nullable)
    int w, int h, int sw, int sh,
    int sw_m, int sh_m,
    float temporal_strength,
    float motion_thresh,
    int shot_cut_reset,
    int skip_td_lut,            // 1 when run_temporal_and_lut + CLAHE already ran on src_bgr
    float saturation,
    float skin_protect,
    int enable_skin_protect,
    int skin_cr_med,            // <0 disables tightened subject chroma
    int skin_cb_med,
    int enable_sharpen,
    int sharpen_mode,           // 0=box 3x3, 1=separable gauss 3x3, 2=separable gauss 5x5
    float sharpen_amount,
    int sharpen_edge_gate,
    int sharpen_coring,
    int sharpen_max_delta
) {
    const int use_td = (!skip_td_lut && prev_bgr != NULL && temporal_strength > 0.001f && !shot_cut_reset && motion_buf != NULL && sw_m > 1 && sh_m > 1);
    int td_mode = 0;
    int uniform_aq = 0;
    if (use_td) {
        float mean_static = compute_quarter_res_motion_gate(src_bgr, prev_bgr, w, h, sw_m, sh_m, motion_thresh, motion_buf);
        if (mean_static > 0.88f) {
            td_mode = 1;
            uniform_aq = (int)(temporal_strength * mean_static * 256.0f + 0.5f);
        } else if (mean_static >= 0.08f) {
            td_mode = 2;
        }
    }

    const int use_face = (face_lut != NULL && face_mask_s != NULL && sw > 1 && sh > 1);
    const int use_sat = (fabsf(saturation - 1.0f) > 0.002f);
    const float scale_x = (float)(sw - 1) / (float)(w > 1 ? w - 1 : 1);
    const float scale_y = (float)(sh - 1) / (float)(h > 1 ? h - 1 : 1);
    const float sx_m = (float)(sw_m - 1) / (float)(w > 1 ? w - 1 : 1);
    const float sy_m = (float)(sh_m - 1) / (float)(h > 1 ? h - 1 : 1);
    const int t_q8 = (int)(temporal_strength * 256.0f + 0.5f);
    const int sat_q8 = (int)(saturation * 256.0f + 0.5f);
    const int sp_q8 = (int)(skin_protect * 256.0f + 0.5f);
    const int use_roi_skin = (skin_cr_med >= 0 && skin_cb_med >= 0);

    // Pass 1: single cache-friendly parallel pass over rows
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const size_t row = (size_t)y * w * 3;
        const float fy = (float)y * scale_y;
        const int y0 = (int)fy;
        const int y1 = (y0 + 1 < sh) ? y0 + 1 : y0;
        const float wy = fy - (float)y0;
        const float iwy = 1.0f - wy;

        const float fym = (float)y * sy_m;
        const int ym0 = (int)fym;
        const int ym1 = (ym0 + 1 < sh_m) ? ym0 + 1 : ym0;
        const float wym = fym - (float)ym0;
        const float iwym = 1.0f - wym;

        for (int x = 0; x < w; ++x) {
            const size_t i = row + (size_t)x * 3;
            int b = src_bgr[i];
            int g = src_bgr[i + 1];
            int r = src_bgr[i + 2];

            if (!skip_td_lut) {
                if (td_mode == 1) {
                    b += round_div256(((int)prev_bgr[i] - b) * uniform_aq);
                    g += round_div256(((int)prev_bgr[i + 1] - g) * uniform_aq);
                    r += round_div256(((int)prev_bgr[i + 2] - r) * uniform_aq);
                } else if (td_mode == 2) {
                    float fxm = (float)x * sx_m;
                    int xm0 = (int)fxm;
                    int xm1 = (xm0 + 1 < sw_m) ? xm0 + 1 : xm0;
                    float wxm = fxm - (float)xm0;
                    float iwxm = 1.0f - wxm;
                    float st = (motion_buf[ym0 * sw_m + xm0] * iwxm + motion_buf[ym0 * sw_m + xm1] * wxm) * iwym
                             + (motion_buf[ym1 * sw_m + xm0] * iwxm + motion_buf[ym1 * sw_m + xm1] * wxm) * wym;
                    int aq = ((int)st * t_q8) >> 8;
                    if (aq > 0) {
                        b += round_div256(((int)prev_bgr[i] - b) * aq);
                        g += round_div256(((int)prev_bgr[i + 1] - g) * aq);
                        r += round_div256(((int)prev_bgr[i + 2] - r) * aq);
                    }
                }
                if (prev_bgr != NULL) {
                    prev_bgr[i] = (uint8_t)clamp_i(b, 0, 255);
                    prev_bgr[i + 1] = (uint8_t)clamp_i(g, 0, 255);
                    prev_bgr[i + 2] = (uint8_t)clamp_i(r, 0, 255);
                }
                b = bgr_lut[clamp_i(b, 0, 255) * 3 + 0];
                g = bgr_lut[clamp_i(g, 0, 255) * 3 + 1];
                r = bgr_lut[clamp_i(r, 0, 255) * 3 + 2];
            }

            // Soft quarter-res bilinear face lift
            if (use_face) {
                float fx = (float)x * scale_x;
                int x0 = (int)fx;
                int x1 = (x0 + 1 < sw) ? x0 + 1 : x0;
                float wx = fx - (float)x0;
                float iwx = 1.0f - wx;
                float m = (face_mask_s[y0 * sw + x0] * iwx + face_mask_s[y0 * sw + x1] * wx) * iwy
                        + (face_mask_s[y1 * sw + x0] * iwx + face_mask_s[y1 * sw + x1] * wx) * wy;
                int mq = (int)(m + 0.5f);
                if (mq > 1) {
                    b += round_div256(((int)face_lut[b] - b) * mq);
                    g += round_div256(((int)face_lut[g] - g) * mq);
                    r += round_div256(((int)face_lut[r] - r) * mq);
                }
            }

            // Luma-preserving saturation with YCrCb subject-aware skin protection
            if (use_sat) {
                int luma = luma_bt601(b, g, r);
                int eff_sat = sat_q8;
                if (enable_skin_protect && sp_q8 > 0) {
                    int cr = round_div256((r - luma) * 182) + 128;
                    int cb = round_div256((b - luma) * 144) + 128;
                    int is_skin = (luma >= 25 && luma <= 248 && cr >= 133 && cr <= 173 && cb >= 77 && cb <= 127);
                    if (is_skin) {
                        int prot = sp_q8;
                        if (use_roi_skin) {
                            // Tighten protection around subject's actual median (Cr, Cb)
                            if (abs(cr - skin_cr_med) > 22 || abs(cb - skin_cb_med) > 22) {
                                prot = (prot * 90) >> 8;
                            }
                        }
                        eff_sat = sat_q8 + round_div256((256 - sat_q8) * prot);
                    }
                }
                b = clamp_i(luma + round_div256((b - luma) * eff_sat), 0, 255);
                g = clamp_i(luma + round_div256((g - luma) * eff_sat), 0, 255);
                r = clamp_i(luma + round_div256((r - luma) * eff_sat), 0, 255);
            }

            work_bgr[i] = (uint8_t)clamp_i(b, 0, 255);
            work_bgr[i + 1] = (uint8_t)clamp_i(g, 0, 255);
            work_bgr[i + 2] = (uint8_t)clamp_i(r, 0, 255);
        }
    }

    if (!enable_sharpen || sharpen_amount <= 0.001f) {
        if (dst_bgr != work_bgr) {
            const size_t total = (size_t)w * (size_t)h * 3;
            #pragma omp parallel for schedule(static)
            for (size_t k = 0; k < total; ++k) dst_bgr[k] = work_bgr[k];
        }
        return;
    }

    // Pass 2: Precompute blur (separable Gaussian 3x3 / 5x5 or box 3x3) if scratch provided
    const int use_sep = (blur_tmp_bgr != NULL && blur_out_bgr != NULL);
    if (use_sep) {
        blur_for_sharpen(work_bgr, blur_tmp_bgr, blur_out_bgr, w, h, sharpen_mode);
    }

    const int sh_q8 = (int)(sharpen_amount * 256.0f + 0.5f);
    const int stride = w * 3;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const size_t row = (size_t)y * stride;
        if (y == 0 || y == h - 1) {
            for (int x = 0; x < stride; ++x) dst_bgr[row + x] = work_bgr[row + x];
            continue;
        }
        dst_bgr[row + 0] = work_bgr[row + 0];
        dst_bgr[row + 1] = work_bgr[row + 1];
        dst_bgr[row + 2] = work_bgr[row + 2];
        const int last = (w - 1) * 3;
        dst_bgr[row + last + 0] = work_bgr[row + last + 0];
        dst_bgr[row + last + 1] = work_bgr[row + last + 1];
        dst_bgr[row + last + 2] = work_bgr[row + last + 2];

        const uint8_t* r_up = work_bgr + row - stride;
        const uint8_t* r_md = work_bgr + row;
        const uint8_t* r_dn = work_bgr + row + stride;
        const uint8_t* r_bl = use_sep ? (blur_out_bgr + row) : NULL;

        for (int x = 1; x < w - 1; ++x) {
            const int i = x * 3;
            auto luma_at = [](const uint8_t* p) -> int { return (29 * p[0] + 150 * p[1] + 77 * p[2]) >> 8; };
            int tl = luma_at(r_up + i - 3), tc = luma_at(r_up + i), tr = luma_at(r_up + i + 3);
            int ml = luma_at(r_md + i - 3),                        mr = luma_at(r_md + i + 3);
            int bl = luma_at(r_dn + i - 3), bc = luma_at(r_dn + i), br = luma_at(r_dn + i + 3);
            int gx = (tr + (mr << 1) + br) - (tl + (ml << 1) + bl);
            int gy = (bl + (bc << 1) + br) - (tl + (tc << 1) + tr);
            int mag = abs(gx) + abs(gy);

            if (mag <= sharpen_edge_gate) {
                dst_bgr[row + i]     = r_md[i];
                dst_bgr[row + i + 1] = r_md[i + 1];
                dst_bgr[row + i + 2] = r_md[i + 2];
                continue;
            }

            // Soft ramp edge weight (0..256) avoids harsh binary mask boundaries
            int ew = clamp_i(((mag - sharpen_edge_gate) * 256) / 64, 0, 256);
            int eff_amt = (sh_q8 * ew) >> 8;

            for (int c = 0; c < 3; ++c) {
                int avg = use_sep ? (int)r_bl[i + c] : (
                    r_up[i - 3 + c] + r_up[i + c] + r_up[i + 3 + c] +
                    r_md[i - 3 + c] + r_md[i + c] + r_md[i + 3 + c] +
                    r_dn[i - 3 + c] + r_dn[i + c] + r_dn[i + 3 + c] + 4
                ) / 9;
                int v = r_md[i + c];
                int d = v - avg;
                if (abs(d) <= sharpen_coring) {
                    dst_bgr[row + i + c] = (uint8_t)v;
                } else {
                    int delta = round_div256(d * eff_amt);
                    delta = clamp_i(delta, -sharpen_max_delta, sharpen_max_delta);
                    dst_bgr[row + i + c] = clamp_u8(v + delta);
                }
            }
        }
    }
}

} // extern "C"
