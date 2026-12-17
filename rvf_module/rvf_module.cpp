/**
 * rvf_module.cpp - PRISM-VO as an RVF external module (ExternalModuleApi.h).
 *
 * Inputs (multi-input extension; RVF pairs them by frame number):
 *   primary   MONO8  the totally-focused image   (lf-depth's "focus")
 *   depth     F32    inverse virtual depth, NaN = invalid (lf-depth "depth")
 *   variance  F32    its variance, NaN = invalid          (lf-depth "variance")
 * Outputs:
 *   tracking       MONO8  the image the pipeline tracks on (photometrically undistorted)
 *   depth_overlay  BGR8   The pipeline's inverse-depth overlay, once per keyframe
 * Geometry (rvf_xmod_take_geometry): tracked pose per frame + keyframes with
 * their points (RvfOutputWrapper.h), metric (metres) whenever depth is used.
 *
 * Calibration: RVF's own (CameraModelCalib.h) — the source camera's camera
 * model, exported by RVF at Start (manifest `calibration:`) — turned into
 * PRISM-VO's plenoptic camera.txt for the working raster on the first frame. The
 * plugin takes no calibration file of its own choosing.
 *
 * Resampling (LfInputResample.h), as cropimagesforpyramid does for the
 * datasets: lf-depth emits raw / divider (e.g. 1024x1024), cropped
 * (input_crop), downscaled by an integer factor and trimmed right / bottom to
 * the size that fits PRISM-VO's pyramid best (pyramid_*): the focus image by area
 * averaging, depth as the variance-weighted mean of its VALID pixels, variance
 * as their harmonic mean — depth is never interpolated.
 *
 * The float maps are re-encoded into the 16-bit values PRISM-VO reads from disk
 * (D = (1 - iv) * 65535, invalid depth 0 / variance 65535; Undistort::convertDepth and
 * Residuals.cpp decode them), so the online path goes through exactly the
 * same Undistort -> FullSystem code as PRISM_VO_dataset on recorded PNGs.
 *
 * PRISM-VO keeps its configuration in process globals (util/settings.h), so
 * only ONE context may live per process: create() refuses a second one, and
 * every create() first restores the defaults captured at library load (a
 * previous run's modes must not leak into the next). FullSystem is created
 * lazily on the first frame, when it is known whether a variance map comes.
 */

#include "CameraModelCalib.h"
#include "ExternalModuleApi.h"
#include "LfInputResample.h"
#include "RvfOutputWrapper.h"

#include "FullSystem/FullSystem.h"
#include "util/ImageAndExposure.h"
#include "util/MinimalImage.h"
#include "util/Undistort.h"
#include "util/globalCalib.h"
#include "util/settings.h"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace prism_vo;

namespace {

thread_local char g_error[512];
std::atomic<int> g_liveContexts{0};

// ---- PRISM-VO globals: defaults captured at load, restored per create ---------

struct GlobalSettings {
    float desiredImmatureDensity, desiredPointDensity, affineOptModeA, affineOptModeB,
        minGradHistAdd, kfGlobalWeight;
    int minFrames, maxFrames, maxOptIterations, minOptIterations, photometricCalibration,
        benchmarkWidth, benchmarkHeight;
    bool logStuff, useExposure, depthMapInPlot, initializeWithDepthMap, usePlenopticModel,
        useDepthResidual, depthVarianceInPlot, useDepthVarianceWeighting, autoBalancing,
        useDepthData_, useDepthVarianceData_, usePosesLiFCal_, multiThreading_,
        disableAllDisplay_, fullResetRequested, runQuiet, debugSaveImages_;

    void capture() {
        desiredImmatureDensity = setting_desiredImmatureDensity;
        desiredPointDensity = setting_desiredPointDensity;
        affineOptModeA = setting_affineOptModeA;
        affineOptModeB = setting_affineOptModeB;
        minGradHistAdd = setting_minGradHistAdd;
        kfGlobalWeight = setting_kfGlobalWeight;
        minFrames = setting_minFrames;
        maxFrames = setting_maxFrames;
        maxOptIterations = setting_maxOptIterations;
        minOptIterations = setting_minOptIterations;
        photometricCalibration = setting_photometricCalibration;
        benchmarkWidth = benchmarkSetting_width;
        benchmarkHeight = benchmarkSetting_height;
        logStuff = setting_logStuff;
        useExposure = setting_useExposure;
        depthMapInPlot = setting_depth_map_in_plot;
        initializeWithDepthMap = setting_initialize_with_depth_map;
        usePlenopticModel = setting_use_plenoptic_model;
        useDepthResidual = setting_use_depth_residual;
        depthVarianceInPlot = settings_depth_variance_in_plot;
        useDepthVarianceWeighting = settings_use_depth_variance_weighting;
        autoBalancing = settings_use_auto_balancing_residual_weight;
        useDepthData_ = useDepthData;
        useDepthVarianceData_ = useDepthVarianceData;
        usePosesLiFCal_ = usePosesLiFCal;
        multiThreading_ = multiThreading;
        disableAllDisplay_ = disableAllDisplay;
        fullResetRequested = setting_fullResetRequested;
        runQuiet = setting_debugout_runquiet;
        debugSaveImages_ = debugSaveImages;
    }

    void restore() const {
        setting_desiredImmatureDensity = desiredImmatureDensity;
        setting_desiredPointDensity = desiredPointDensity;
        setting_affineOptModeA = affineOptModeA;
        setting_affineOptModeB = affineOptModeB;
        setting_minGradHistAdd = minGradHistAdd;
        setting_kfGlobalWeight = kfGlobalWeight;
        setting_minFrames = minFrames;
        setting_maxFrames = maxFrames;
        setting_maxOptIterations = maxOptIterations;
        setting_minOptIterations = minOptIterations;
        setting_photometricCalibration = photometricCalibration;
        benchmarkSetting_width = benchmarkWidth;
        benchmarkSetting_height = benchmarkHeight;
        setting_logStuff = logStuff;
        setting_useExposure = useExposure;
        setting_depth_map_in_plot = depthMapInPlot;
        setting_initialize_with_depth_map = initializeWithDepthMap;
        setting_use_plenoptic_model = usePlenopticModel;
        setting_use_depth_residual = useDepthResidual;
        settings_depth_variance_in_plot = depthVarianceInPlot;
        settings_use_depth_variance_weighting = useDepthVarianceWeighting;
        settings_use_auto_balancing_residual_weight = autoBalancing;
        useDepthData = useDepthData_;
        useDepthVarianceData = useDepthVarianceData_;
        usePosesLiFCal = usePosesLiFCal_;
        multiThreading = multiThreading_;
        disableAllDisplay = disableAllDisplay_;
        setting_fullResetRequested = fullResetRequested;
        setting_debugout_runquiet = runQuiet;
        debugSaveImages = debugSaveImages_;
    }
};

const GlobalSettings& defaults() {
    static const GlobalSettings d = [] {
        GlobalSettings s;
        s.capture();
        return s;
    }();
    return d;
}
// Capture before anything can modify the globals.
const GlobalSettings& g_defaultsAtLoad = defaults();

// ---- configuration ---------------------------------------------------------

const char* const kDepthModes[] = {"pinhole", "depth_init", "plenoptic",
                                   "plenoptic_depth_residual", "plenoptic_variance",
                                   "plenoptic_variance_autobalance"};
const char* const kPhotometricModes[] = {"calibrated", "uncalibrated", "perfect"};

struct Config {
    std::string cameraModel;    // RVF's export of the camera model (CameraModelCalib.h)
    int downscale = 2;
    std::string gamma, vignette;
    int depthMode = 4;          // modedepth=
    int photometricMode = 1;    // mode=
    int pointDensity = 2000;
    int immatureDensity = 1500;
    int minFrames = 5, maxFrames = 7;
    int maxOptIterations = 6;
    bool linearize = true;      // tracking + mapping sequential per frame
    bool multithreading = true; // PRISM-VO's internal reductions
    bool resetOnLost = true;
    bool verbose = false;
    float relVarTH = -1.0f;     // < 0: Pangolin's default for the mode
    float absVarTH = 1e-3f;
    float minRelBaseline = 0.1f;
    bool immaturePoints = false;
    int crop[4] = {0, 0, 0, 0};   // x y w h in frame pixels; w == 0: no crop
    prism_vo_rvf::PyramidFit pyramid;
};

int indexOf(const char* const* names, int n, const std::string& v) {
    for (int i = 0; i < n; ++i)
        if (v == names[i]) return i;
    char* end = nullptr;
    const long x = std::strtol(v.c_str(), &end, 10);   // numeric modes, as on the CLI
    if (end && *end == '\0' && !v.empty() && x >= 0 && x < n) return static_cast<int>(x);
    return -1;
}

bool asBool(const std::string& v) { return v == "true" || v == "1" || v == "yes"; }

std::string resolve(const std::string& root, const std::string& p) {
    if (p.empty() || p[0] == '/') return p;
    return root + "/" + p;
}

bool fileExists(const std::string& p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

} // namespace

struct RvfXmodContext {
    char error[512] = {};
    Config cfg;
    std::string bundleRoot;
    uint32_t described = 0;

    prism_vo_rvf::CameraModel model;            // when no camera.txt is given
    std::unique_ptr<Undistort> undistort;    // built on the first frame
    prism_vo_rvf::Raster raster;                // frame region + downscale
    int frameW = 0, frameH = 0;
    std::unique_ptr<IOWrap::RvfOutputWrapper> wrapper;
    std::unique_ptr<FullSystem> system;
    bool haveVariance = false;
    bool metric = false;
    int nextIncomingId = 0;
    int lastIncomingId = -1;
    bool pendingReset = false;   // report reset with the next geometry
    bool restartBeforeNext = false;
    int trackingState = RVF_XMOD_TRACK_UNKNOWN;

    // plugin-owned outputs (valid until the next call)
    std::vector<uint8_t> tracking;
    std::vector<uint8_t> overlay;
    int trackW = 0, trackH = 0, overlayW = 0, overlayH = 0;
    std::vector<IOWrap::RvfOutputWrapper::Keyframe> kfData;
    std::vector<RvfXmodKeyframe> kfs;
    char metaState[32] = {};
    char metaKfs[32] = {};
    RvfXmodKV meta[2];
    size_t keyframesTotal = 0;

    ~RvfXmodContext() {
        // FullSystem joins its mapping thread; then the wrapper it calls.
        system.reset();
        wrapper.reset();
        undistort.reset();
    }

    int fail(const std::string& msg) {
        std::snprintf(error, sizeof(error), "%s", msg.c_str());
        return 1;
    }

    void newSystem() {
        system.reset();
        wrapper->clearMap();
        system = std::make_unique<FullSystem>();
        system->setGammaFunction(undistort->photometricUndist
                                     ? undistort->photometricUndist->getG()
                                     : nullptr);
        system->linearizeOperation = cfg.linearize;
        system->outputWrapper.push_back(wrapper.get());
        setting_fullResetRequested = false;
        trackingState = RVF_XMOD_TRACK_INITIALIZING;
    }

    // First frame: the frame size is known, so the calibration for the working
    // raster can be built from RVF's camera model.
    bool setupCalibration(int w, int h) {
        frameW = w;
        frameH = h;
        std::string text, err;
        if (!prism_vo_rvf::makeCalibration(model, w, h, cfg.crop, cfg.downscale, cfg.pyramid, raster, text,
                                           err)) {
            fail("process: " + err);
            return false;
        }
        char tmpl[] = "/tmp/prism_vo_rvf_camera_XXXXXX";
        const int fd = mkstemp(tmpl);
        if (fd < 0) {
            fail("process: cannot write a temporary camera calibration");
            return false;
        }
        const bool ok = ::write(fd, text.data(), text.size()) == static_cast<ssize_t>(text.size());
        ::close(fd);
        if (!ok) {
            ::unlink(tmpl);
            fail("process: cannot write a temporary camera calibration");
            return false;
        }
        if (cfg.verbose)
            std::printf("PRISM-VO: calibration from %s (pixel size %.5g mm):\n%s",
                        cfg.cameraModel.c_str(), model.pixelSizeMm, text.c_str());
        undistort.reset(Undistort::getUndistorterForFile(tmpl, cfg.gamma, cfg.vignette));
        ::unlink(tmpl);
        if (!undistort || !undistort->isValid()) {
            fail("process: PRISM-VO could not build an undistorter from '" + cfg.cameraModel + "'");
            return false;
        }
        return true;
    }

    // First frame: now it is known whether variance comes, so PRISM-VO's modes,
    // global calibration and FullSystem can be set up.
    bool start(bool variance) {
        haveVariance = variance;
        useDepthData = cfg.depthMode >= 1;
        useDepthVarianceData = variance && cfg.depthMode >= 4;
        settingsApplyPhotometricMode(cfg.photometricMode);
        settingsApplyDepthMode(cfg.depthMode);
        if (setting_use_plenoptic_model &&
            !dynamic_cast<UndistortPlenoptic*>(undistort.get())) {
            fail(std::string("depth mode '") + kDepthModes[cfg.depthMode] +
                 "' needs a plenoptic camera calibration");
            return false;
        }
        Eigen::Matrix3f K = undistort->getK().cast<float>();
        const int w = undistort->getSize()[0], h = undistort->getSize()[1];
        setGlobalCalib(w, h, K);
        if (setting_use_plenoptic_model) {
            plenopticParams pp = undistort->getPlenopticParameters();
            setGlobalCalib(w, h, K, pp);
        }
        metric = useDepthData;   // depth maps carry metric scale

        const float relVar = cfg.relVarTH >= 0.0f ? cfg.relVarTH
                                                  : (setting_initialize_with_depth_map ? 1.0f : 1e-3f);
        IOWrap::RvfOutputWrapper::PointFilter filter;
        filter.scaledVarTH = relVar;
        filter.absVarTH = cfg.absVarTH;
        filter.minRelBaseline = cfg.minRelBaseline;
        filter.immature = cfg.immaturePoints;
        wrapper = std::make_unique<IOWrap::RvfOutputWrapper>(filter);
        newSystem();
        return true;
    }
};

extern "C" {

RVF_XMOD_EXPORT uint32_t rvf_xmod_abi_version(void) { return RVF_XMOD_ABI_VERSION; }

RVF_XMOD_EXPORT int32_t rvf_xmod_get_info(RvfXmodInfo* info) {
    if (!info || info->struct_size < sizeof(RvfXmodInfo)) {
        std::snprintf(g_error, sizeof(g_error), "get_info: bad RvfXmodInfo");
        return 1;
    }
    info->id = "prism_vo";
    info->name = "PRISM-VO (light-field VO)";
    info->version = "2.15.0-rvf1";
    return 0;
}

RVF_XMOD_EXPORT int32_t rvf_xmod_create(const RvfXmodCreateParams* params,
                                        RvfXmodContext** out_ctx) {
    if (!params || !out_ctx || params->struct_size < sizeof(RvfXmodCreateParams)) {
        std::snprintf(g_error, sizeof(g_error), "create: bad parameters");
        return 1;
    }
    int expected = 0;
    if (!g_liveContexts.compare_exchange_strong(expected, 1)) {
        std::snprintf(g_error, sizeof(g_error),
                      "create: PRISM-VO keeps its state in process globals — only one "
                      "instance can run per RVF process");
        return 1;
    }
    auto ctx = std::make_unique<RvfXmodContext>();
    ctx->bundleRoot = params->bundle_root ? params->bundle_root : ".";
    Config& c = ctx->cfg;
    for (uint32_t i = 0; i < params->num_config; ++i) {
        const RvfXmodKV& kv = params->config[i];
        if (!kv.key || !kv.value) continue;
        const std::string k = kv.key, v = kv.value;
        if (k == "camera_model_xml") c.cameraModel = v;
        else if (k == "downscale") c.downscale = std::atoi(v.c_str());
        else if (k == "gamma") c.gamma = v;
        else if (k == "vignette") c.vignette = v;
        else if (k == "depth_mode") c.depthMode = indexOf(kDepthModes, 6, v);
        else if (k == "photometric_mode") c.photometricMode = indexOf(kPhotometricModes, 3, v);
        else if (k == "point_density") c.pointDensity = std::atoi(v.c_str());
        else if (k == "immature_density") c.immatureDensity = std::atoi(v.c_str());
        else if (k == "min_frames") c.minFrames = std::atoi(v.c_str());
        else if (k == "max_frames") c.maxFrames = std::atoi(v.c_str());
        else if (k == "max_opt_iterations") c.maxOptIterations = std::atoi(v.c_str());
        else if (k == "realtime") c.linearize = !asBool(v);
        else if (k == "multithreading") c.multithreading = asBool(v);
        else if (k == "reset_on_lost") c.resetOnLost = asBool(v);
        else if (k == "verbose") c.verbose = asBool(v);
        else if (k == "map_rel_var_th") c.relVarTH = std::strtof(v.c_str(), nullptr);
        else if (k == "map_abs_var_th") c.absVarTH = std::strtof(v.c_str(), nullptr);
        else if (k == "map_min_rel_baseline") c.minRelBaseline = std::strtof(v.c_str(), nullptr);
        else if (k == "map_immature_points") c.immaturePoints = asBool(v);
        else if (k == "pyramid_min_levels") c.pyramid.minLevels = std::atoi(v.c_str());
        else if (k == "pyramid_max_levels") c.pyramid.maxLevels = std::atoi(v.c_str());
        else if (k == "pyramid_min_size") c.pyramid.minSize = std::atoi(v.c_str());
        else if (k == "input_crop" && !v.empty()) {
            if (std::sscanf(v.c_str(), "%d,%d,%d,%d", &c.crop[0], &c.crop[1], &c.crop[2],
                            &c.crop[3]) != 4 ||
                c.crop[0] < 0 || c.crop[1] < 0 || c.crop[2] <= 0 || c.crop[3] <= 0) {
                std::snprintf(g_error, sizeof(g_error), "create: input_crop must be 'x,y,w,h'");
                g_liveContexts.store(0);
                return 1;
            }
        }
    }

    auto refuse = [&](const std::string& msg) {
        std::snprintf(g_error, sizeof(g_error), "create: %s", msg.c_str());
        g_liveContexts.store(0);
        return 1;
    };
    if (c.depthMode < 0) return refuse("unknown depth_mode");
    if (c.photometricMode < 0) return refuse("unknown photometric_mode");
    if (c.minFrames < 2 || c.maxFrames < c.minFrames || c.pointDensity < 50)
        return refuse("implausible window / density settings");
    if (c.downscale < 1 || c.downscale > 8) return refuse("downscale must be 1..8");
    if (c.pyramid.minLevels < 1 || c.pyramid.maxLevels < c.pyramid.minLevels ||
        c.pyramid.maxLevels > 5 || c.pyramid.minSize < 0)
        return refuse("pyramid levels must be 1 <= min <= max <= 5, the minimum size >= 0");

    if (c.cameraModel.empty())
        return refuse("no camera model — RVF passes the source camera's (choose it in RVF's "
                      "Camera Calibration window)");
    if (!fileExists(c.cameraModel))
        return refuse("camera_model_xml '" + c.cameraModel + "' not found");
    {
        std::string err;
        if (!prism_vo_rvf::loadCameraModel(c.cameraModel, ctx->model, err)) return refuse(err);
    }
    c.gamma = resolve(ctx->bundleRoot, c.gamma);
    c.vignette = resolve(ctx->bundleRoot, c.vignette);
    if (!c.gamma.empty() && !fileExists(c.gamma)) return refuse("gamma '" + c.gamma + "' not found");
    if (!c.vignette.empty() && !fileExists(c.vignette))
        return refuse("vignette '" + c.vignette + "' not found");
    if (c.photometricMode == 0 && c.gamma.empty())
        return refuse("photometric_mode 'calibrated' needs a gamma (pcalib) file");

    // Fresh globals for this run, then the run's own.
    defaults().restore();
    setting_logStuff = false;          // FullSystem would `rm -rf logs mats` in the CWD
    disableAllDisplay = true;
    debugSaveImages = false;
    setting_debugout_runquiet = !c.verbose;
    multiThreading = c.multithreading;
    setting_desiredPointDensity = static_cast<float>(c.pointDensity);
    setting_desiredImmatureDensity = static_cast<float>(c.immatureDensity);
    setting_minFrames = c.minFrames;
    setting_maxFrames = c.maxFrames;
    setting_maxOptIterations = c.maxOptIterations;

    *out_ctx = ctx.release();
    return 0;
}

RVF_XMOD_EXPORT int32_t rvf_xmod_describe(RvfXmodContext* ctx, RvfXmodIoDesc* desc) {
    if (!ctx) return 1;
    if (!desc || desc->struct_size < offsetof(RvfXmodIoDesc, aux_inputs) +
                                         2 * sizeof(RvfXmodInputDesc))
        return ctx->fail("describe: this RVF predates the multi-input extension");
    desc->input_format = RVF_XMOD_FMT_MONO8;
    desc->num_outputs = 2;
    std::snprintf(desc->outputs[0].name, RVF_XMOD_OUTPUT_NAME_MAX, "tracking");
    desc->outputs[0].format = RVF_XMOD_FMT_MONO8;
    std::snprintf(desc->outputs[1].name, RVF_XMOD_OUTPUT_NAME_MAX, "depth_overlay");
    desc->outputs[1].format = RVF_XMOD_FMT_BGR8;
    desc->num_aux_inputs = 2;
    std::snprintf(desc->aux_inputs[0].name, RVF_XMOD_OUTPUT_NAME_MAX, "depth");
    desc->aux_inputs[0].format = RVF_XMOD_FMT_F32;
    desc->aux_inputs[0].required = ctx->cfg.depthMode >= 1;
    std::snprintf(desc->aux_inputs[1].name, RVF_XMOD_OUTPUT_NAME_MAX, "variance");
    desc->aux_inputs[1].format = RVF_XMOD_FMT_F32;
    desc->aux_inputs[1].required = 0;   // modes 4/5 fall back without it
    ctx->described = 1;
    return 0;
}


RVF_XMOD_EXPORT int32_t rvf_xmod_process(RvfXmodContext* ctx, const RvfXmodFrameIn* in,
                                         RvfXmodFrameOut* outs, uint32_t num_outs,
                                         const RvfXmodKV** out_meta, uint32_t* out_meta_count) {
    if (!ctx) return 1;
    if (!in || in->struct_size < offsetof(RvfXmodFrameIn, cfa) || !in->data || in->width <= 0 ||
        in->height <= 0 || in->format != RVF_XMOD_FMT_MONO8)
        return ctx->fail("process: bad primary frame (want MONO8 focus image)");
    if (!ctx->described || !outs || num_outs != 2)
        return ctx->fail("process: describe() first; 2 outputs expected");
    if (in->num_aux != 2 || !in->aux) return ctx->fail("process: expected 2 aux inputs");
    const RvfXmodFrameIn& depth = in->aux[0];
    const RvfXmodFrameIn& variance = in->aux[1];

    // Crop, then an integer downscale onto the calibration's input size.
    if (!ctx->undistort) {
        if (!ctx->setupCalibration(in->width, in->height)) return 1;
    } else if (in->width != ctx->frameW || in->height != ctx->frameH) {
        return ctx->fail("process: the frame size changed mid-run (" +
                         std::to_string(ctx->frameW) + "x" + std::to_string(ctx->frameH) +
                         " -> " + std::to_string(in->width) + "x" + std::to_string(in->height) +
                         ")");
    }
    const prism_vo_rvf::Raster& rs = ctx->raster;
    const int wOrg = rs.outW, hOrg = rs.outH, k = rs.k;
    const bool useDepth = ctx->cfg.depthMode >= 1;
    const auto size = [](const RvfXmodFrameIn& f) {
        return std::to_string(f.width) + "x" + std::to_string(f.height);
    };
    if (useDepth && !depth.data)
        return ctx->fail(std::string("process: depth mode '") + kDepthModes[ctx->cfg.depthMode] +
                         "' needs the depth input — bind it to lf-depth's depth stream");
    if (useDepth && (depth.width != in->width || depth.height != in->height))
        return ctx->fail("process: the input channel is " + size(*in) + ", lf-depth's depth " +
                         size(depth) + " — the input must be lf-depth's focus stream "
                         "(<camera>_lf_focus), not the camera, and depth / variance from "
                         "the same lf-depth instance");
    const bool varianceNow =
        variance.data && variance.width == in->width && variance.height == in->height;

    try {
        if (!ctx->system) {
            if (!ctx->start(varianceNow)) return 1;
        } else if (varianceNow != ctx->haveVariance && ctx->cfg.depthMode >= 4) {
            return ctx->fail(std::string("process: the variance input ") +
                             (varianceNow ? "appeared" : "disappeared") + " mid-run");
        }
        if (ctx->restartBeforeNext) {
            ctx->restartBeforeNext = false;
            ctx->newSystem();
            ctx->pendingReset = true;
        }

        MinimalImageB img(wOrg, hOrg);
        using prism_vo_rvf::cropView;
        prism_vo_rvf::downscaleImage(cropView<uint8_t>(in->data, in->stride_bytes, rs), k, img);
        std::unique_ptr<MinimalImageB16> d16, v16;
        // Depth weighted by the variance whenever it is bound.
        prism_vo_rvf::View<float> varView;
        if (varianceNow) varView = cropView<float>(variance.data, variance.stride_bytes, rs);
        if (useDepthData) {
            d16 = std::make_unique<MinimalImageB16>(wOrg, hOrg);
            prism_vo_rvf::downscaleDepth(cropView<float>(depth.data, depth.stride_bytes, rs),
                                         varianceNow ? &varView : nullptr, k, *d16);
        }
        if (useDepthVarianceData) {
            v16 = std::make_unique<MinimalImageB16>(wOrg, hOrg);
            prism_vo_rvf::downscaleVariance(varView, k, *v16);
        }
        const float exposureMs = in->exposure_us > 0.0f ? in->exposure_us / 1000.0f : 1.0f;
        std::unique_ptr<ImageAndExposure> frame(
            ctx->undistort->undistort<unsigned char, unsigned short, unsigned short, Vec3b>(
                &img, d16.get(), v16.get(), /*RGB=*/nullptr, exposureMs,
                static_cast<double>(in->timestamp_us) * 1e-6));

        // tracking output: what PRISM-VO sees (irradiance 0..255 -> 8 bit)
        ctx->trackW = frame->w;
        ctx->trackH = frame->h;
        ctx->tracking.resize(static_cast<size_t>(frame->w) * frame->h);
        for (size_t i = 0; i < ctx->tracking.size(); ++i)
            ctx->tracking[i] = static_cast<uint8_t>(std::max(0.0f, std::min(255.0f, frame->image[i])));

        const int id = ctx->nextIncomingId++;
        ctx->lastIncomingId = id;
        ctx->wrapper->registerFrame(id, in->frame_number);
        ctx->system->addActiveFrame(frame.get(), id);

        FullSystem& fs = *ctx->system;
        if (fs.initFailed || setting_fullResetRequested) {
            // As PRISM_VO_dataset: start over with a fresh system (new map).
            ctx->newSystem();
            ctx->pendingReset = true;
        } else if (fs.isLost) {
            ctx->trackingState = RVF_XMOD_TRACK_LOST;
            if (ctx->cfg.resetOnLost) ctx->restartBeforeNext = true;
            else return ctx->fail("process: tracking lost (reset_on_lost is off)");
        } else {
            ctx->trackingState = fs.initialized ? RVF_XMOD_TRACK_OK : RVF_XMOD_TRACK_INITIALIZING;
        }
    } catch (const std::exception& e) {
        return ctx->fail(std::string("process: PRISM-VO threw: ") + e.what());
    }

    outs[0].data = ctx->tracking.data();
    outs[0].width = ctx->trackW;
    outs[0].height = ctx->trackH;
    outs[0].stride_bytes = ctx->trackW;
    outs[0].valid = 1;
    int ow = 0, oh = 0;
    if (ctx->wrapper->takeOverlay(ctx->overlay, ow, oh)) {
        ctx->overlayW = ow;
        ctx->overlayH = oh;
        outs[1].data = ctx->overlay.data();
        outs[1].width = ow;
        outs[1].height = oh;
        outs[1].stride_bytes = ow * 3;
        outs[1].valid = 1;
    }

    if (out_meta && out_meta_count) {
        static const char* names[] = {"unknown", "initializing", "ok", "lost"};
        std::snprintf(ctx->metaState, sizeof(ctx->metaState), "%s", names[ctx->trackingState & 3]);
        std::snprintf(ctx->metaKfs, sizeof(ctx->metaKfs), "%zu", ctx->keyframesTotal);
        ctx->meta[0] = {"tracking", ctx->metaState};
        ctx->meta[1] = {"keyframes", ctx->metaKfs};
        *out_meta = ctx->meta;
        *out_meta_count = 2;
    }
    return 0;
}

RVF_XMOD_EXPORT int32_t rvf_xmod_take_geometry(RvfXmodContext* ctx, RvfXmodGeometry* out) {
    if (!ctx) return 1;
    if (!out || out->struct_size < sizeof(RvfXmodGeometry))
        return ctx->fail("take_geometry: bad RvfXmodGeometry");
    out->metric = ctx->metric ? 1 : 0;
    out->tracking_state = ctx->trackingState;
    out->reset = ctx->pendingReset ? 1 : 0;
    ctx->pendingReset = false;
    if (!ctx->wrapper) return 0;   // nothing ran yet

    const auto pose = ctx->wrapper->takePose(ctx->lastIncomingId);
    out->has_pose = pose.valid && ctx->trackingState == RVF_XMOD_TRACK_OK ? 1 : 0;
    if (out->has_pose) std::memcpy(out->camera_to_world, pose.camToWorld, sizeof(pose.camToWorld));

    ctx->kfData = ctx->wrapper->takeKeyframes();
    ctx->kfs.assign(ctx->kfData.size(), RvfXmodKeyframe{});
    for (size_t i = 0; i < ctx->kfData.size(); ++i) {
        const auto& k = ctx->kfData[i];
        RvfXmodKeyframe& o = ctx->kfs[i];
        o.struct_size = sizeof(RvfXmodKeyframe);
        o.flags = k.final ? RVF_XMOD_KF_FINAL : 0u;
        o.keyframe_id = k.id;
        o.frame_number = k.frameNumber;
        std::memcpy(o.camera_to_world, k.camToWorld, sizeof(k.camToWorld));
        if (k.hasPoints) {
            o.points = k.xyz.data();
            o.intensity = k.intensity.data();
            o.num_points = static_cast<uint32_t>(k.intensity.size());
        }
        ctx->keyframesTotal = std::max<size_t>(ctx->keyframesTotal, static_cast<size_t>(k.id) + 1);
    }
    out->keyframes = ctx->kfs.empty() ? nullptr : ctx->kfs.data();
    out->num_keyframes = static_cast<uint32_t>(ctx->kfs.size());
    return 0;
}

RVF_XMOD_EXPORT void rvf_xmod_destroy(RvfXmodContext* ctx) {
    if (!ctx) return;
    delete ctx;
    g_liveContexts.store(0);
}

RVF_XMOD_EXPORT const char* rvf_xmod_last_error(const RvfXmodContext* ctx) {
    return ctx ? ctx->error : g_error;
}

} // extern "C"
