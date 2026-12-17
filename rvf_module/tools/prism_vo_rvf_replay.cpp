/**
 * prism_vo_rvf_replay - drive the PRISM-VO RVF bundle with a recorded sequence,
 * exactly through the plugin ABI (what RVF does per frame), and write the
 * result in PRISM_VO_dataset's result.txt layout. Lets the plugin path be compared
 * against offline PRISM_VO_dataset runs / ground truth without the GUI.
 *
 *   prism_vo_rvf_replay <bundle> <focus_dir> <depth_dir> [<variance_dir>|-] <out_prefix>
 *                    [--kv key=value ...] [--max N]
 *                    [--camera-model CameraModel.xml [--calibration-result calibration.yaml]]
 *                    [--geometry <dir> [--device <camera id>]]
 *
 * A directory may be an RVF stream (frames in its batch_* folders) or a plain
 * folder. Frames named <frame_number>_<timestamp_us> (RVF takes, the CUDA
 * depth estimation's `saving.layout: rvf`) keep their number and time; others
 * are numbered by position at 10 Hz.
 *
 * --camera-model passes the camera model as the plugin's camera_model_xml,
 * with PixelSize set to the pixel of its ImageSize raster the way RVF exports
 * it (format camera_model_raster_pixel): LiFCal's CameraModel.xml carries the
 * raw sensor pixel with the total-focus image size, and its calibration.yaml
 * (--calibration-result, default: beside the model) the raster pixel
 * (pixelSizeTotalFocus_mm). The corrected copy is <out_prefix>_camera_model.xml.
 *
 * --variance-format cde reads variance PNGs as the CUDA depth estimation CLI
 * writes them (value = v / 0.25 * 65535, 65535 = invalid; MAX_VAR of
 * SettingsConstants.h) instead of lf-depth's offline export ((1 - v) * 65535,
 * 0 = invalid); either way the plugin gets the float variance the live lf-depth
 * module publishes. Depth is (1 - x) * 65535, 0 = invalid, in both.
 *
 * --geometry writes the run as RVF's geometry update log (RvfGeometryLog.h),
 * the folder RVF replays as the stream's geometry channel; name it
 * <focus stream>_vo_geometry inside a take to have it published with the take.
 *
 * Inputs are lf-depth's offline exports: focus images (8-bit, colour is
 * converted to gray as RVF does), depth / variance as 16-bit PNG with
 * value = (1 - x) * 65535 and 0 = invalid — decoded to the float maps the
 * live lf-depth module publishes (NaN = invalid).
 *
 * Writes <out_prefix>_tracked.txt (pose of every tracked frame as reported
 * live) and <out_prefix>_keyframes.txt (final pose per keyframe), each line
 * `frame timestamp tx ty tz qx qy qz qw` (camera->world).
 */

#include "ExternalModuleApi.h"
#include "RvfGeometryLog.h"

#include <dlfcn.h>
#include <dirent.h>

#include <Eigen/Geometry>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace {

void listPngIn(const std::string& dir, std::vector<std::string>& out, std::vector<std::string>* batches) {
    if (DIR* d = opendir(dir.c_str())) {
        while (dirent* e = readdir(d)) {
            const std::string n = e->d_name;
            if (n.size() > 4 && n.substr(n.size() - 4) == ".png") out.push_back(dir + "/" + n);
            else if (batches && n.rfind("batch_", 0) == 0) batches->push_back(dir + "/" + n);
        }
        closedir(d);
    }
}

/// PNG frames of a folder, or of an RVF stream's batch_* folders; sorted by name.
std::vector<std::string> listPng(const std::string& dir) {
    std::vector<std::string> out, batches;
    listPngIn(dir, out, &batches);
    for (const auto& b : batches) listPngIn(b, out, nullptr);
    std::sort(out.begin(), out.end(), [](const std::string& a, const std::string& b) {
        return a.substr(a.find_last_of('/') + 1) < b.substr(b.find_last_of('/') + 1);
    });
    return out;
}

/// <frame_number>_<timestamp_us>.png -> both; false for other names.
bool frameStamp(const std::string& path, int64_t& frame, uint64_t& timestampUs) {
    static const std::regex re("^([0-9]+)_([0-9]+)\\.png$");
    std::smatch m;
    const std::string name = path.substr(path.find_last_of('/') + 1);
    if (!std::regex_match(name, m, re)) return false;
    frame = std::stoll(m[1]);
    timestampUs = std::stoull(m[2]);
    return true;
}

std::string readFile(const std::string& path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

/// A number `key: value` from a flat YAML file (LiFCal's calibration.yaml).
bool yamlNumber(const std::string& text, const std::string& key, double& out) {
    std::smatch m;
    const std::regex re("(^|\\n)\\s*" + key + "\\s*:\\s*([-+0-9.eE]+)");
    if (!std::regex_search(text, m, re)) return false;
    out = std::stod(m[2]);
    return true;
}

/// RVF's camera_model_raster_pixel export (CalibrationExport.cpp): PixelSize ->
/// the calibration result's pixelSizeTotalFocus_mm when its imageWidth is the
/// model's ImageSize width; else the model as stored. Writes `dst`.
bool rasterPixelCameraModel(const std::string& model, const std::string& result, const std::string& dst,
                            std::string& note) {
    std::string xml = readFile(model);
    if (xml.empty()) {
        note = "cannot read " + model;
        return false;
    }
    std::smatch w, px;
    if (!std::regex_search(xml, w, std::regex("<ImageSize[^>]*>\\s*<Width>\\s*([0-9]+)")) ||
        !std::regex_search(xml, px, std::regex("(<PixelSize[^>]*>)\\s*([-+0-9.eE]+)\\s*(</PixelSize>)"))) {
        note = model + ": ImageSize / PixelSize missing";
        return false;
    }
    const std::string res = result.empty() ? std::string() : readFile(result);
    double width = 0, rasterPixel = 0;
    if (!res.empty() && yamlNumber(res, "imageWidth", width) && yamlNumber(res, "pixelSizeTotalFocus_mm", rasterPixel) &&
        rasterPixel > 0 && std::lround(width) == std::stol(w[1])) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.12g", rasterPixel);
        note = "PixelSize " + px[2].str() + " -> " + buf + " mm (raster pixel from " + result + ")";
        xml = xml.substr(0, px.position(0)) + px[1].str() + buf + px[3].str() +
              xml.substr(px.position(0) + px.length(0));
    } else {
        note = "PixelSize as stored (no matching calibration result)";
    }
    std::ofstream f(dst, std::ios::trunc);
    f << xml;
    return static_cast<bool>(f);
}

cv::Mat decode16(const std::string& path) {
    cv::Mat raw = cv::imread(path, cv::IMREAD_UNCHANGED);
    if (raw.empty() || raw.type() != CV_16UC1) return {};
    cv::Mat f(raw.size(), CV_32FC1);
    for (int y = 0; y < raw.rows; ++y)
        for (int x = 0; x < raw.cols; ++x) {
            const uint16_t v = raw.at<uint16_t>(y, x);
            f.at<float>(y, x) = v == 0 ? NAN : 1.0f - v / 65535.0f;
        }
    return f;
}

/// The CUDA depth estimation CLI's variance PNG (depthVarMat): v / MAX_VAR * 65535,
/// 65535 = invalid (PRISM_VO_dataset treats > 65530 as no weight).
cv::Mat decodeCdeVariance(const std::string& path) {
    constexpr float kMaxVar = 0.5f * 0.5f;
    cv::Mat raw = cv::imread(path, cv::IMREAD_UNCHANGED);
    if (raw.empty() || raw.type() != CV_16UC1) return {};
    cv::Mat f(raw.size(), CV_32FC1);
    for (int y = 0; y < raw.rows; ++y)
        for (int x = 0; x < raw.cols; ++x) {
            const uint16_t v = raw.at<uint16_t>(y, x);
            f.at<float>(y, x) = v > 65530 ? NAN : v / 65535.0f * kMaxVar;
        }
    return f;
}

RvfXmodFrameIn frameIn(const cv::Mat& m, int fmt, uint64_t n, uint64_t timestampUs) {
    RvfXmodFrameIn in{};
    in.struct_size = sizeof(in);
    in.data = m.empty() ? nullptr : m.data;
    in.width = m.cols;
    in.height = m.rows;
    in.stride_bytes = static_cast<int32_t>(m.step);
    in.format = fmt;
    in.frame_number = n;
    in.timestamp_us = timestampUs;
    in.source_id = "replay";
    return in;
}

void writePose(std::ofstream& f, int64_t frame, double seconds, const double* m) {
    Eigen::Matrix3d R;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) R(r, c) = m[r * 4 + c];
    const Eigen::Quaterniond q(R);
    f << frame << " " << seconds << " " << m[3] << " " << m[7] << " " << m[11] << " "
      << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
}

template <typename F>
F sym(void* h, const char* name) {
    void* p = dlsym(h, name);
    if (!p) {
        std::cerr << "missing symbol " << name << "\n";
        std::exit(1);
    }
    return reinterpret_cast<F>(p);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "usage: prism_vo_rvf_replay <bundle> <focus_dir> <depth_dir> "
                     "<variance_dir|-> <out_prefix> [--kv k=v ...] [--max N]\n"
                     "       [--camera-model CameraModel.xml [--calibration-result calibration.yaml]]\n"
                     "       [--geometry <dir> [--device <camera id>]] [--variance-format rvf|cde]\n";
        return 2;
    }
    const std::string bundle = argv[1], focusDir = argv[2], depthDir = argv[3],
                      varDir = argv[4], outPrefix = argv[5];
    std::vector<std::pair<std::string, std::string>> kvs;
    size_t maxFrames = SIZE_MAX;
    std::string cameraModel, calibrationResult, geometryDir, device, varianceFormat = "rvf";
    for (int i = 6; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--kv" && i + 1 < argc) {
            const std::string kv = argv[++i];
            const auto eq = kv.find('=');
            kvs.emplace_back(kv.substr(0, eq), eq == std::string::npos ? "" : kv.substr(eq + 1));
        } else if (a == "--max" && i + 1 < argc) {
            maxFrames = std::stoul(argv[++i]);
        } else if (a == "--camera-model" && i + 1 < argc) {
            cameraModel = argv[++i];
        } else if (a == "--calibration-result" && i + 1 < argc) {
            calibrationResult = argv[++i];
        } else if (a == "--geometry" && i + 1 < argc) {
            geometryDir = argv[++i];
        } else if (a == "--device" && i + 1 < argc) {
            device = argv[++i];
        } else if (a == "--variance-format" && i + 1 < argc) {
            varianceFormat = argv[++i];
            if (varianceFormat != "rvf" && varianceFormat != "cde") {
                std::cerr << "--variance-format must be rvf or cde\n";
                return 2;
            }
        } else {
            std::cerr << "unknown argument: " << a << "\n";
            return 2;
        }
    }
    if (!cameraModel.empty()) {
        if (calibrationResult.empty()) {
            const std::string beside = cameraModel.substr(0, cameraModel.find_last_of('/') + 1) + "calibration.yaml";
            if (std::ifstream(beside)) calibrationResult = beside;
        }
        const std::string exported = outPrefix + "_camera_model.xml";
        std::string note;
        if (!rasterPixelCameraModel(cameraModel, calibrationResult, exported, note)) {
            std::cerr << "camera model: " << note << "\n";
            return 1;
        }
        std::cout << "camera model " << cameraModel << ": " << note << " -> " << exported << "\n";
        kvs.emplace_back("camera_model_xml", exported);
    }
    if (device.empty()) {
        // The camera of an RVF stream folder <camera>_lf_focus[/batch_*]
        std::string d = focusDir;
        while (!d.empty() && d.back() == '/') d.pop_back();
        std::string name = d.substr(d.find_last_of('/') + 1);
        if (name.rfind("batch_", 0) == 0) {
            d = d.substr(0, d.find_last_of('/'));
            name = d.substr(d.find_last_of('/') + 1);
        }
        const auto lf = name.find("_lf_");
        device = lf == std::string::npos ? name : name.substr(0, lf);
    }

    void* h = dlopen((bundle + "/librvf_module.so").c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::cerr << dlerror() << "\n";
        return 1;
    }
    auto create = sym<int32_t (*)(const RvfXmodCreateParams*, RvfXmodContext**)>(h, "rvf_xmod_create");
    auto describe = sym<int32_t (*)(RvfXmodContext*, RvfXmodIoDesc*)>(h, "rvf_xmod_describe");
    auto process = sym<int32_t (*)(RvfXmodContext*, const RvfXmodFrameIn*, RvfXmodFrameOut*,
                                   uint32_t, const RvfXmodKV**, uint32_t*)>(h, "rvf_xmod_process");
    auto takeGeo = sym<int32_t (*)(RvfXmodContext*, RvfXmodGeometry*)>(h, "rvf_xmod_take_geometry");
    auto destroy = sym<void (*)(RvfXmodContext*)>(h, "rvf_xmod_destroy");
    auto lastError = sym<const char* (*)(const RvfXmodContext*)>(h, "rvf_xmod_last_error");

    std::vector<RvfXmodKV> cfg;
    for (const auto& [k, v] : kvs) cfg.push_back({k.c_str(), v.c_str()});
    RvfXmodCreateParams cp{};
    cp.struct_size = sizeof(cp);
    cp.bundle_root = bundle.c_str();
    cp.device_index = -1;
    cp.config = cfg.data();
    cp.num_config = static_cast<uint32_t>(cfg.size());
    RvfXmodContext* ctx = nullptr;
    if (create(&cp, &ctx) != 0) {
        std::cerr << "create: " << lastError(nullptr) << "\n";
        return 1;
    }
    RvfXmodIoDesc io{};
    io.struct_size = sizeof(io);
    if (describe(ctx, &io) != 0) {
        std::cerr << "describe: " << lastError(ctx) << "\n";
        return 1;
    }

    const auto focus = listPng(focusDir), depth = listPng(depthDir);
    const auto var = varDir == "-" ? std::vector<std::string>{} : listPng(varDir);
    const size_t n = std::min({focus.size(), depth.size(), maxFrames});
    std::cout << "frames: " << n << " (focus " << focus.size() << ", depth " << depth.size()
              << ", variance " << var.size() << ")\n";
    if (n == 0) {
        std::cerr << "no frames in " << focusDir << " / " << depthDir << "\n";
        return 1;
    }
    std::unique_ptr<prism_vo_rvf::RvfGeometryLog> geometry;
    if (!geometryDir.empty()) {
        geometry.reset(new prism_vo_rvf::RvfGeometryLog(geometryDir, device, "prism_vo"));
        std::cout << "geometry log of " << device << " -> " << geometryDir << "\n";
    }

    std::ofstream tracked(outPrefix + "_tracked.txt");
    tracked << std::setprecision(15);
    std::map<int64_t, std::pair<int64_t, std::vector<double>>> kfPose;   // id -> frame, pose
    std::map<int64_t, double> frameTime;                                 // frame -> seconds
    size_t poses = 0, resets = 0, points = 0;
    for (size_t i = 0; i < n; ++i) {
        const cv::Mat f = cv::imread(focus[i], cv::IMREAD_GRAYSCALE);
        const cv::Mat d = decode16(depth[i]);
        const cv::Mat v = i >= var.size() ? cv::Mat()
                          : varianceFormat == "cde" ? decodeCdeVariance(var[i]) : decode16(var[i]);
        if (f.empty() || d.empty()) {
            std::cerr << "cannot read frame " << i << "\n";
            return 1;
        }
        int64_t frameNumber = static_cast<int64_t>(i);
        uint64_t timestampUs = static_cast<uint64_t>(i) * 100000ull;   // PRISM_VO_dataset without times.txt
        frameStamp(focus[i], frameNumber, timestampUs);
        RvfXmodFrameIn aux[2] = {frameIn(d, RVF_XMOD_FMT_F32, frameNumber, timestampUs),
                                 frameIn(v, RVF_XMOD_FMT_F32, frameNumber, timestampUs)};
        RvfXmodFrameIn in = frameIn(f, RVF_XMOD_FMT_MONO8, frameNumber, timestampUs);
        in.aux = aux;
        in.num_aux = 2;
        RvfXmodFrameOut outs[2] = {};
        for (auto& o : outs) o.struct_size = sizeof(o);
        const RvfXmodKV* meta = nullptr;
        uint32_t nmeta = 0;
        if (process(ctx, &in, outs, 2, &meta, &nmeta) != 0) {
            std::cerr << "process(" << i << "): " << lastError(ctx) << "\n";
            return 1;
        }
        RvfXmodGeometry g{};
        g.struct_size = sizeof(g);
        if (takeGeo(ctx, &g) != 0) {
            std::cerr << "take_geometry(" << i << "): " << lastError(ctx) << "\n";
            return 1;
        }
        if (geometry) geometry->append(frameNumber, timestampUs, g);
        if (g.reset) {
            ++resets;
            kfPose.clear();
        }
        if (g.has_pose) {
            writePose(tracked, frameNumber, timestampUs * 1e-6, g.camera_to_world);
            ++poses;
        }
        const size_t stride = g.num_keyframes ? g.keyframes[0].struct_size : 0;
        for (uint32_t k = 0; k < g.num_keyframes; ++k) {
            const auto* kf = reinterpret_cast<const RvfXmodKeyframe*>(
                reinterpret_cast<const uint8_t*>(g.keyframes) + k * stride);
            if (kf->flags & RVF_XMOD_KF_REMOVED) {
                kfPose.erase(kf->keyframe_id);
                continue;
            }
            kfPose[kf->keyframe_id] = {kf->frame_number,
                                       std::vector<double>(kf->camera_to_world, kf->camera_to_world + 16)};
            frameTime[kf->frame_number] = 0.0;
            if (kf->flags & RVF_XMOD_KF_FINAL) points += kf->num_points;
        }
        if ((i + 1) % 200 == 0 || i + 1 == n) {
            std::cout << "frame " << i + 1 << "/" << n;
            for (uint32_t m = 0; m < nmeta; ++m) std::cout << " " << meta[m].key << "=" << meta[m].value;
            std::cout << std::endl;
        }
    }
    std::ofstream kfs(outPrefix + "_keyframes.txt");
    kfs << std::setprecision(15);
    for (size_t i = 0; i < n; ++i) {
        int64_t frameNumber = static_cast<int64_t>(i);
        uint64_t timestampUs = static_cast<uint64_t>(i) * 100000ull;
        frameStamp(focus[i], frameNumber, timestampUs);
        if (frameTime.count(frameNumber)) frameTime[frameNumber] = timestampUs * 1e-6;
    }
    for (const auto& kv : kfPose) writePose(kfs, kv.second.first, frameTime[kv.second.first], kv.second.second.data());
    if (geometry) geometry->close();
    std::cout << "tracked poses " << poses << ", keyframes " << kfPose.size() << ", resets " << resets
              << ", points in final keyframes " << points << "\n";
    destroy(ctx);
    return 0;
}
