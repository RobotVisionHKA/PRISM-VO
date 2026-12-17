/**
 * CameraModelCalib.h - RVF's camera calibration -> PRISM-VO's plenoptic camera.txt.
 *
 * RVF supplies the source camera's plenoptic camera model (`CameraModel.xml`,
 * the LiFCal model, also what RxLive exports) under `camera_model_xml`,
 * exported from its calibration store with `PixelSize` set to the pixel of
 * the model's own `ImageSize` raster (RVF export format
 * camera_model_raster_pixel; LiFCal itself writes the native sensor pixel
 * there). The plugin never picks a calibration file and the operator never
 * writes an PRISM-VO camera.txt.
 *
 * CameraModel.xml holds, on the raster `ImageSize`: the principal point
 * (pixels), f_L, b_L0 and B (mm), and that raster's pixel size.
 *
 * PRISM-VO's Plenoptic line is `f cx cy bL0 B s k1 k2 r1 r2` with f, bL0, B in
 * pixels of its input raster and s the pixel size in mm there (it multiplies
 * them back to metres, so f_L, b_L0 and B stay metric whatever s is; s only
 * matters for the pinhole projection and the lateral back-projection).
 *
 * Distortion is written as zero, as in every PRISM-VO dataset calibration: the
 * LiFCal coefficients live in sensor millimetres of a different model and
 * are not PRISM-VO's normalised Brown-Conrady k1 k2 r1 r2.
 */

#pragma once

#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/xml_parser.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace prism_vo_rvf {

struct CameraModel {
    int width = 0, height = 0;   ///< total-focus raster the model refers to
    double pixelSizeMm = 0.0;    ///< pixel size on that raster
    double cx = 0.0, cy = 0.0;   ///< pixels, pixel-centre convention
    double fMm = 0.0, bL0Mm = 0.0, BMm = 0.0;
};

/// Read CameraModel.xml. False with @p error when the model is unusable.
inline bool loadCameraModel(const std::string& xmlPath, CameraModel& m, std::string& error) {
    namespace pt = boost::property_tree;
    pt::ptree tree;
    try {
        pt::read_xml(xmlPath, tree);
        const pt::ptree& r = tree.get_child("Root");
        const std::string model = r.get<std::string>("CalibrationModel", "");
        if (model.find("Plenoptic") == std::string::npos) {
            error = "'" + xmlPath + "' is a '" + model + "' model, not Plenoptic";
            return false;
        }
        m.width = r.get<int>("ImageSize.Width");
        m.height = r.get<int>("ImageSize.Height");
        m.pixelSizeMm = r.get<double>("PixelSize");
        m.cx = r.get<double>("PrincipalPoint.x");
        m.cy = r.get<double>("PrincipalPoint.y");
        m.fMm = r.get<double>("FocalLength");
        m.bL0Mm = r.get<double>("MainLensMlaDistance");
        m.BMm = r.get<double>("SensorMlaDistance");
    } catch (const std::exception& e) {
        error = "cannot read camera model '" + xmlPath + "': " + e.what();
        return false;
    }
    if (m.width <= 0 || m.height <= 0 || !(m.pixelSizeMm > 0.0) || !(m.fMm > 0.0) ||
        !(m.bL0Mm > 0.0) || !(m.BMm > 0.0) || !std::isfinite(m.cx) || !std::isfinite(m.cy)) {
        error = "camera model '" + xmlPath + "' has implausible values (size, pixel size, "
                "f_L, b_L0 and B must be positive)";
        return false;
    }
    return true;
}

/// The input region and integer downscale PRISM-VO runs on, and the camera.txt
/// for it.
struct Raster {
    int x0 = 0, y0 = 0, w = 0, h = 0;   ///< region of the frame (frame pixels)
    int k = 1;                           ///< k x k block average
    int outW = 0, outH = 0;              ///< = w / k, h / k
    int levels = 0;                      ///< pyramid levels PRISM-VO builds on outW x outH
};

/// How the working size is fitted to PRISM-VO's image pyramid (cropimagesforpyramid):
/// a multiple of 2^L for L in [minLevels, maxLevels] whose coarsest level has
/// a side below minSize; of those, the one that loses the fewest pixels.
struct PyramidFit {
    int minLevels = 3, maxLevels = 5;
    int minSize = 100;                   ///< 0: the smaller side of the input
};

/// PRISM-VO's pyramid on @p w x @p h (setGlobalCalib, PYR_LEVELS = 6): levels and
/// the coarsest size.
inline int pyramidLevels(int w, int h, int& wTop, int& hTop) {
    int levels = 1;
    wTop = w;
    hTop = h;
    while (wTop % 2 == 0 && hTop % 2 == 0 && wTop * hTop > 5000 && levels < 6) {
        wTop /= 2;
        hTop /= 2;
        ++levels;
    }
    return levels;
}

/// The largest size <= @p w x @p h (trimmed right / bottom) that fits the
/// pyramid as @p fit asks. False when no size does.
inline bool fitPyramid(int w, int h, const PyramidFit& fit, int& outW, int& outH, int& levels) {
    const int threshold = fit.minSize > 0 ? fit.minSize : std::min(w, h);
    int bestLoss = -1;
    for (int L = fit.minLevels; L <= fit.maxLevels; ++L) {
        const int base = 1 << L;
        for (int mw = w / base * base, mh = h / base * base; mw > 0 && mh > 0;
             mw -= base, mh -= base) {
            int wTop, hTop;
            const int n = pyramidLevels(mw, mh, wTop, hTop);
            if (wTop >= threshold && hTop >= threshold) continue;
            const int loss = (w - mw) + (h - mh);
            if (bestLoss < 0 || loss < bestLoss) {
                bestLoss = loss;
                outW = mw;
                outH = mh;
                levels = n;
            }
            break;
        }
    }
    return bestLoss >= 0;
}

/// Map the model onto a frame of @p frameW x @p frameH, cropped to @p crop
/// (x y w h; w == 0: whole frame) and downscaled by @p k. The working size is
/// trimmed (right / bottom) to fit PRISM-VO's pyramid as @p fit asks; the fit runs
/// on the downscaled raster, so the downscale costs no pyramid level.
inline bool makeCalibration(const CameraModel& m, int frameW, int frameH, const int crop[4],
                            int k, const PyramidFit& fit, Raster& r, std::string& calibText,
                            std::string& error) {
    const double sx = static_cast<double>(frameW) / m.width;
    const double sy = static_cast<double>(frameH) / m.height;
    if (std::fabs(sx - sy) > 1e-3 * sx) {
        error = "the frame (" + std::to_string(frameW) + "x" + std::to_string(frameH) +
                ") does not have the camera model's aspect (" + std::to_string(m.width) + "x" +
                std::to_string(m.height) + ")";
        return false;
    }
    r.x0 = crop[2] > 0 ? crop[0] : 0;
    r.y0 = crop[2] > 0 ? crop[1] : 0;
    const int cw = crop[2] > 0 ? crop[2] : frameW, ch = crop[2] > 0 ? crop[3] : frameH;
    if (r.x0 + cw > frameW || r.y0 + ch > frameH) {
        error = "input_crop exceeds the " + std::to_string(frameW) + "x" + std::to_string(frameH) +
                " frame";
        return false;
    }
    if (fit.minLevels < 1 || fit.maxLevels < fit.minLevels || fit.maxLevels > 5 ||
        fit.minSize < 0) {
        error = "the pyramid levels must be 1 <= min <= max <= 5 and the minimum size >= 0";
        return false;
    }
    r.k = k;
    if (!fitPyramid(cw / k, ch / k, fit, r.outW, r.outH, r.levels)) {
        error = "no working size of " + std::to_string(cw / k) + "x" + std::to_string(ch / k) +
                " gives " + std::to_string(fit.minLevels) + ".." + std::to_string(fit.maxLevels) +
                " pyramid levels with a coarsest side below " + std::to_string(fit.minSize);
        return false;
    }
    if (r.outW < 64 || r.outH < 64) {
        error = "the working image would be " + std::to_string(r.outW) + "x" +
                std::to_string(r.outH) + " — lower the downscale or widen input_crop";
        return false;
    }
    r.w = r.outW * k;
    r.h = r.outH * k;

    // Model raster -> frame (scale sx) -> crop -> k x k blocks; pixel centres.
    const double s = m.pixelSizeMm / sx * k;
    const double cx = ((m.cx + 0.5) * sx - 0.5 - r.x0 + 0.5) / k - 0.5;
    const double cy = ((m.cy + 0.5) * sx - 0.5 - r.y0 + 0.5) / k - 0.5;
    const double f = m.fMm / s, bL0 = m.bL0Mm / s, B = m.BMm / s;

    // Output = the input pinhole (no distortion -> identity rectification),
    // in PRISM-VO's relative form as in the dataset calibrations.
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "Plenoptic %.10g %.10g %.10g %.10g %.10g %.10g 0 0 0 0\n%d %d\n"
                  "%.10g %.10g %.10g %.10g 0\n%d %d\n",
                  f, cx, cy, bL0, B, s, r.outW, r.outH, f / r.outW, f / r.outH,
                  (cx + 0.5) / r.outW, (cy + 0.5) / r.outH, r.outW, r.outH);
    calibText = buf;
    return true;
}

}  // namespace prism_vo_rvf
