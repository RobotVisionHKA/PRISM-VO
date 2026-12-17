/**
 * LfInputResample.h - lf-depth's outputs -> the images PRISM-VO runs on.
 *
 * Used by the RVF plugin (rvf_module.cpp); kept in its own header so every
 * caller that turns lf-depth output into PRISM-VO input does exactly this:
 *
 *   - crop to the Raster (CameraModelCalib.h: makeCalibration), then
 *   - the focus image is averaged over each k x k block (cv::INTER_AREA for an
 *     integer factor);
 *   - depth and variance are encoded per pixel into the 16-bit values
 *     PRISM_VO_dataset reads from PNG: D = (1 - x) * 65535, invalid depth 0,
 *     invalid variance 65535 (Undistort::convertDepth / Residuals.cpp decode
 *     them);
 *   - those codes are combined over each k x k block as cropimagesforpyramid
 *     does (and FrameHessian's pyramid, HessianBlocks.h): depth as the mean of
 *     the valid codes weighted by 1 / variance code (plain mean without
 *     variance), variance as the harmonic mean n / sum(1 / code) of the valid
 *     codes. Depth is never interpolated across holes or blended with invalid
 *     pixels.
 *
 * The depth convention is not cosmetic: Undistort interpolates the CODES
 * bilinearly before decoding, so depth must use 0 (blends decode as iv > 0.5 =
 * invalid; 65535 would blend into valid-looking depth at every hole edge),
 * variance 65535 (> 65530 = "no weight" in Residuals.cpp).
 */

#pragma once

#include "CameraModelCalib.h"
#include "util/MinimalImage.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace prism_vo_rvf {

/// A view of one image region: rows of T with a byte stride.
template <typename T>
struct View {
    const uint8_t* base = nullptr;
    int stride = 0, w = 0, h = 0;
    const T* row(int y) const { return reinterpret_cast<const T*>(base + static_cast<size_t>(y) * stride); }
};

/// The Raster's region of an image at @p data with @p strideBytes per row.
template <typename T>
View<T> cropView(const void* data, int strideBytes, const Raster& r) {
    View<T> v;
    v.w = r.w;
    v.h = r.h;
    v.stride = strideBytes;
    v.base = static_cast<const uint8_t*>(data) + static_cast<size_t>(r.y0) * strideBytes +
             static_cast<size_t>(r.x0) * sizeof(T);
    return v;
}

/// Focus image: k x k area mean (k = 1: copy).
inline void downscaleImage(const View<uint8_t>& in, int k, prism_vo::MinimalImageB& out) {
    const int w = in.w / k, h = in.h / k;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int sum = 0;
            for (int dy = 0; dy < k; ++dy) {
                const uint8_t* r = in.row(y * k + dy) + x * k;
                for (int dx = 0; dx < k; ++dx) sum += r[dx];
            }
            out.data[static_cast<size_t>(y) * w + x] =
                static_cast<unsigned char>((sum + k * k / 2) / (k * k));
        }
}

/// lf-depth's value in [0, 1] -> the 16-bit code PRISM-VO decodes as 1 - D / 65535.
inline unsigned short encode16(double v) {
    v = std::min(1.0, v);
    return static_cast<unsigned short>(
        std::lround(std::max(0.0, std::min(65535.0, (1.0 - v) * 65535.0))));
}

inline unsigned short depthCode(float d) { return std::isfinite(d) && d > 0.0f ? encode16(d) : 0; }
inline unsigned short varianceCode(float v) {
    return std::isfinite(v) && v >= 0.0f ? encode16(v) : 65535;
}

/// Depth over each k x k block: the mean of the valid (non-zero) codes weighted
/// by 1 / variance code (@p variance null: unweighted). No valid pixel: 0.
inline void downscaleDepth(const View<float>& depth, const View<float>* variance, int k,
                           prism_vo::MinimalImageB16& out) {
    const int w = depth.w / k, h = depth.h / k;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            double sum = 0.0, weight = 0.0;
            for (int dy = 0; dy < k; ++dy) {
                const float* d = depth.row(y * k + dy) + x * k;
                const float* v = variance ? variance->row(y * k + dy) + x * k : nullptr;
                for (int dx = 0; dx < k; ++dx) {
                    const unsigned short dc = depthCode(d[dx]);
                    if (dc == 0) continue;
                    const double wi = v ? 1.0 / std::max<unsigned short>(varianceCode(v[dx]), 1) : 1.0;
                    sum += wi * dc;
                    weight += wi;
                }
            }
            out.data[static_cast<size_t>(y) * w + x] =
                weight > 0.0 ? static_cast<unsigned short>(std::lround(sum / weight)) : 0;
        }
}

/// Variance over each k x k block: n / sum(1 / code) of the valid codes
/// (!= 65535). None: 65535.
inline void downscaleVariance(const View<float>& variance, int k, prism_vo::MinimalImageB16& out) {
    const int w = variance.w / k, h = variance.h / k;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            double inv = 0.0;
            int n = 0;
            for (int dy = 0; dy < k; ++dy) {
                const float* v = variance.row(y * k + dy) + x * k;
                for (int dx = 0; dx < k; ++dx) {
                    const unsigned short vc = varianceCode(v[dx]);
                    if (vc == 65535) continue;
                    inv += 1.0 / std::max<unsigned short>(vc, 1);
                    ++n;
                }
            }
            out.data[static_cast<size_t>(y) * w + x] =
                n > 0 ? static_cast<unsigned short>(std::min(65535L, std::lround(n / inv))) : 65535;
        }
}

}  // namespace prism_vo_rvf
