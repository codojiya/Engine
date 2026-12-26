// Creator Engine Phase 4 — Fused multi-threaded native C++ kernel (OpenMP, zero deps).
// Compiles to engine/native/creator_kernels.dll with GCC/MinGW:
//   g++ -O3 -shared -fopenmp -mavx2 -o creator_kernels.dll creator_kernels.cpp -static-libgcc -static-libstdc++

#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

static inline int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline uint8_t clamp_u8(int v) {
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

extern "C" {

// Compute mean abs frame diff on subsampled grid for instant shot-transition detection.
__declspec(dllexport) float frame_mean_diff_fast(
    const uint8_t* a, const uint8_t* b, int w, int h
) {
    long long sum = 0;
    long long cnt = 0;
    int step_y = 4;
    int step_x = 4;
    #pragma omp parallel for reduction(+:sum,cnt) schedule(static)
    for (int y = 0; y < h; y += step_y) {
        const uint8_t* pa = a + (size_t)y * w * 3;
        const uint8_t* pb = b + (size_t)y * w * 3;
        for (int x = 0; x < w; x += step_x) {
            int i = x * 3;
            sum += abs((int)pa[i] - (int)pb[i])
                 + abs((int)pa[i+1] - (int)pb[i+1])
                 + abs((int)pa[i+2] - (int)pb[i+2]);
            cnt += 3;
        }
    }
    return cnt > 0 ? (float)((double)sum / (double)cnt) : 0.0f;
}

// Fused Pass 1 (temporal denoise + combined tone/WB/warmth LUT + bilinear quarter-res face lift
//               + luma-preserving saturation with YCrCb subject-aware skin protection)
// and optional Pass 2 (Sobel edge-gated, deadband-cored, contrast-limited sharpen).
__declspec(dllexport) void process_frame_fused(
    const uint8_t* src_bgr,
    uint8_t* work_bgr,          // intermediate buffer (size w*h*3)
    uint8_t* dst_bgr,           // final output buffer (size w*h*3; may equal work_bgr if no sharpen)
    uint8_t* prev_bgr,          // nullable; updated in-place for temporal denoise
    const uint8_t* bgr_lut,     // 256 * 3 bytes: lut[c*256 + v] or interleaved [v*3 + c] (we use v*3 + c)
    const uint8_t* face_lut,    // 256 bytes (nullable)
    const uint8_t* face_mask_s, // sw * sh uint8 (nullable)
    int w, int h, int sw, int sh,
    float temporal_strength,
    float motion_thresh,
    int shot_cut_reset,
    float saturation,
    float skin_protect,
    int enable_skin_protect,
    int skin_cr_med,            // <0 disables tightened subject chroma
    int skin_cb_med,
    int enable_sharpen,
    float sharpen_amount,
    int sharpen_edge_gate,
    int sharpen_coring,
    int sharpen_max_delta
) {
    const int use_td = (prev_bgr != NULL && temporal_strength > 0.001f && !shot_cut_reset);
    const int use_face = (face_lut != NULL && face_mask_s != NULL && sw > 1 && sh > 1);
    const int use_sat = (fabsf(saturation - 1.0f) > 0.002f);
    const float scale_x = (float)(sw - 1) / (float)(w > 1 ? w - 1 : 1);
    const float scale_y = (float)(sh - 1) / (float)(h > 1 ? h - 1 : 1);
    const int sat_q8 = (int)(saturation * 256.0f);
    const int sp_q8 = (int)(skin_protect * 256.0f);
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

        for (int x = 0; x < w; ++x) {
            const size_t i = row + (size_t)x * 3;
            int b = src_bgr[i];
            int g = src_bgr[i + 1];
            int r = src_bgr[i + 2];

            // 1. Motion-gated temporal denoise (local 3-tap diff avoids noise triggering
            //    the motion gate; plateau below 6 preserves static smoothing; round-to-nearest
            //    eliminates >>8 floor bias; shot_cut_reset prevents cross-cut ghosting).
            if (use_td) {
                int pb = prev_bgr[i];
                int pg = prev_bgr[i + 1];
                int pr = prev_bgr[i + 2];
                int d = abs(b - pb) + abs(g - pg) + abs(r - pr);
                if (x > 0 && x < w - 1) {
                    int dl = abs((int)src_bgr[i - 3] - (int)prev_bgr[i - 3])
                           + abs((int)src_bgr[i - 2] - (int)prev_bgr[i - 2])
                           + abs((int)src_bgr[i - 1] - (int)prev_bgr[i - 1]);
                    int dr = abs((int)src_bgr[i + 3] - (int)prev_bgr[i + 3])
                           + abs((int)src_bgr[i + 4] - (int)prev_bgr[i + 4])
                           + abs((int)src_bgr[i + 5] - (int)prev_bgr[i + 5]);
                    d = (d + d + dl + dr) >> 2;
                }
                float diff = d * (1.0f / 3.0f);
                if (diff < motion_thresh) {
                    const float plateau = motion_thresh * 0.375f; // ~6.0 when mt=16
                    float gate = 1.0f;
                    if (diff > plateau) {
                        gate = (motion_thresh - diff) / (motion_thresh - plateau);
                    }
                    int aq = (int)(gate * temporal_strength * 256.0f + 0.5f);
                    int db = (pb - b) * aq;
                    int dg = (pg - g) * aq;
                    int dr = (pr - r) * aq;
                    b += (db + (db >= 0 ? 128 : -128)) / 256;
                    g += (dg + (dg >= 0 ? 128 : -128)) / 256;
                    r += (dr + (dr >= 0 ? 128 : -128)) / 256;
                }
            }
            if (prev_bgr != NULL) {
                prev_bgr[i] = (uint8_t)b;
                prev_bgr[i + 1] = (uint8_t)g;
                prev_bgr[i + 2] = (uint8_t)r;
            }

            // 2. Fused Tone + Robust WB + Warmth LUT
            b = bgr_lut[b * 3 + 0];
            g = bgr_lut[g * 3 + 1];
            r = bgr_lut[r * 3 + 2];

            // 3. Soft quarter-res bilinear face lift
            if (use_face) {
                float fx = (float)x * scale_x;
                int x0 = (int)fx;
                int x1 = (x0 + 1 < sw) ? x0 + 1 : x0;
                float wx = fx - (float)x0;
                float iwx = 1.0f - wx;
                float m00 = face_mask_s[y0 * sw + x0];
                float m01 = face_mask_s[y0 * sw + x1];
                float m10 = face_mask_s[y1 * sw + x0];
                float m11 = face_mask_s[y1 * sw + x1];
                float m = (m00 * iwx + m01 * wx) * iwy + (m10 * iwx + m11 * wx) * wy;
                int mq = (int)m;
                if (mq > 2) {
                    int lb = face_lut[b];
                    int lg = face_lut[g];
                    int lr = face_lut[r];
                    b += ((lb - b) * mq) >> 8;
                    g += ((lg - g) * mq) >> 8;
                    r += ((lr - r) * mq) >> 8;
                }
            }

            // 4. Luma-preserving saturation with YCrCb subject-aware skin protection
            if (use_sat) {
                // BT.601 Y, Cr, Cb integer fixed-point
                int luma = (29 * b + 150 * g + 77 * r) >> 8;
                int eff_sat = sat_q8;
                if (enable_skin_protect && sp_q8 > 0) {
                    int cr = ((r - luma) * 182 >> 8) + 128;
                    int cb = ((b - luma) * 144 >> 8) + 128;
                    int is_skin = (luma >= 25 && luma <= 248 && cr >= 133 && cr <= 173 && cb >= 77 && cb <= 127);
                    if (is_skin) {
                        int prot = sp_q8;
                        if (use_roi_skin) {
                            int dist = abs(cr - skin_cr_med) + abs(cb - skin_cb_med);
                            if (dist > 30) prot = (prot * 90) >> 8; // weaker protection far from subject skin
                        }
                        eff_sat = sat_q8 + (((256 - sat_q8) * prot) >> 8);
                    }
                }
                b = clamp_i(luma + (((b - luma) * eff_sat) >> 8), 0, 255);
                g = clamp_i(luma + (((g - luma) * eff_sat) >> 8), 0, 255);
                r = clamp_i(luma + (((r - luma) * eff_sat) >> 8), 0, 255);
            }

            work_bgr[i] = (uint8_t)b;
            work_bgr[i + 1] = (uint8_t)g;
            work_bgr[i + 2] = (uint8_t)r;
        }
    }

    if (!enable_sharpen || sharpen_amount <= 0.001f) {
        if (dst_bgr != work_bgr) {
            const size_t total = (size_t)w * h * 3;
            #pragma omp parallel for schedule(static)
            for (size_t k = 0; k < total; ++k) dst_bgr[k] = work_bgr[k];
        }
        return;
    }

    // Pass 2: Fused 3x3 Sobel edge gate + box-blur unsharp + deadband coring + contrast limit
    const int sh_q8 = (int)(sharpen_amount * 256.0f);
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

        for (int x = 1; x < w - 1; ++x) {
            const int i = x * 3;
            // Fast 3x3 luma Sobel magnitude
            auto luma_at = [](const uint8_t* p) -> int { return (p[0] + (p[1] << 1) + p[2]) >> 2; };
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

            // Soft ramp edge weight (0..256)
            int ew = clamp_i(((mag - sharpen_edge_gate) * 256) / 64, 0, 256);
            int eff_amt = (sh_q8 * ew) >> 8;

            for (int c = 0; c < 3; ++c) {
                int avg = (
                    r_up[i - 3 + c] + r_up[i + c] + r_up[i + 3 + c] +
                    r_md[i - 3 + c] + r_md[i + c] + r_md[i + 3 + c] +
                    r_dn[i - 3 + c] + r_dn[i + c] + r_dn[i + 3 + c]
                ) / 9;
                int v = r_md[i + c];
                int d = v - avg;
                if (abs(d) <= sharpen_coring) {
                    dst_bgr[row + i + c] = (uint8_t)v;
                } else {
                    int delta = (d * eff_amt) >> 8;
                    delta = clamp_i(delta, -sharpen_max_delta, sharpen_max_delta);
                    dst_bgr[row + i + c] = clamp_u8(v + delta);
                }
            }
        }
    }
}

} // extern "C"
