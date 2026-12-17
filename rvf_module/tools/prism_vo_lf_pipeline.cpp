/**
 * prism_vo_lf_pipeline - PRISM-VO standalone on RAW light-field frames, through RVF's
 * external-module interface only.
 *
 *   prism_vo_lf_pipeline <raw_dir> <out_prefix>
 *       --lfdepth-config <depth estimation settings.yaml>
 *       --kv camera_model_xml=<CameraModel.xml>
 *       [--lfdepth <bundle>] [--prism-vo <bundle>] [--gpu N]
 *       [--kv key=value ...] [--max N] [--save-lf <dir>]
 *
 * Does on the command line what RVF does live: each raw frame runs through the
 * lf-depth bundle (default /opt/rvf-modules/lf-depth), and lf-depth's focus /
 * depth / variance go to the PRISM-VO bundle (default /opt/rvf-modules/prism-vo)
 * as its primary and auxiliary inputs, paired by frame number. Both bundles are
 * the installed ones, loaded with XmodHost.h — nothing of PRISM-VO is linked in.
 *
 * The depth estimation keeps its own settings: --lfdepth-config is its YAML
 * settings file (schema of `CudaDepthEstimation <settings.yaml>`: MLA
 * calibration, Bayer pattern, flat-field / white balance, settings:), passed
 * unchanged as lf-depth's `settings_file`. PRISM-VO does not read it. With a
 * Bayer pattern in that file lf-depth takes the raw mosaic as it is on disk;
 * without one the frames must already be colour (or grey) images.
 *
 * --kv go to PRISM-VO (module.yaml keys: depth_mode, downscale, input_crop, ...).
 *
 * Writes, like prism_vo_rvf_replay: <out_prefix>_tracked.txt (pose of every
 * tracked frame as reported live) and <out_prefix>_keyframes.txt (final pose
 * per keyframe), each line `frame timestamp tx ty tz qx qy qz qw`
 * (camera->world, metres when depth is used). --save-lf writes lf-depth's
 * outputs as focus/, depth/, variance/ PNGs (16 bit, (1 - x) * 65535, 0 =
 * invalid) — the input prism_vo_rvf_replay reads.
 */

#include "XmodHost.h"

#include <dirent.h>
#include <sys/stat.h>

#include <Eigen/Geometry>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

std::vector<std::string> listFrames(const std::string& dir) {
    std::vector<std::string> out;
    if (DIR* d = opendir(dir.c_str())) {
        while (dirent* e = readdir(d)) {
            std::string n = e->d_name;
            const auto dot = n.rfind('.');
            if (dot == std::string::npos) continue;
            std::string ext = n.substr(dot);
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext == ".bmp" || ext == ".png" || ext == ".tif" || ext == ".tiff" || ext == ".pgm")
                out.push_back(dir + "/" + n);
        }
        closedir(d);
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::string stem(const std::string& path) {
    const auto slash = path.rfind('/');
    std::string n = slash == std::string::npos ? path : path.substr(slash + 1);
    return n.substr(0, n.rfind('.'));
}

// Frame as stored -> the format lf-depth asks for. MONO8 is the raw mosaic (Bayer
// pattern in lf-depth's settings file) or a grey image; BGR8 a colour image.
cv::Mat toInput(const cv::Mat& frame, int wantFormat, const std::string& path) {
    if (wantFormat == RVF_XMOD_FMT_MONO8) {
        if (frame.channels() != 1)
            throw std::runtime_error("lf-depth wants the raw MONO8 mosaic, but " + path +
                                     " has " + std::to_string(frame.channels()) + " channels");
        return frame;
    }
    cv::Mat bgr;
    if (frame.channels() == 1) cv::cvtColor(frame, bgr, cv::COLOR_GRAY2BGR);
    else if (frame.channels() == 4) cv::cvtColor(frame, bgr, cv::COLOR_BGRA2BGR);
    else bgr = frame;
    return bgr;
}

cv::Mat encode16(const prism_vo_rvf::XmodHost::Output& o) {
    cv::Mat m(o.height, o.width, CV_16UC1);
    for (int y = 0; y < o.height; ++y) {
        const float* src =
            reinterpret_cast<const float*>(static_cast<const uint8_t*>(o.data) + size_t(y) * o.stride);
        uint16_t* dst = m.ptr<uint16_t>(y);
        for (int x = 0; x < o.width; ++x) {
            const float v = src[x];
            dst[x] = (!std::isfinite(v) || v < 0.0f)
                         ? 0
                         : uint16_t(std::max(1L, std::lround((1.0 - std::min(1.0, double(v))) * 65535.0)));
        }
    }
    return m;
}

void writePose(std::ofstream& f, int64_t frame, const double* m) {
    Eigen::Matrix3d R;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) R(r, c) = m[r * 4 + c];
    const Eigen::Quaterniond q(R);
    f << frame << " " << frame * 0.1 << " " << m[3] << " " << m[7] << " " << m[11] << " " << q.x()
      << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
}

std::pair<std::string, std::string> splitKv(const std::string& kv) {
    const auto eq = kv.find('=');
    return {kv.substr(0, eq), eq == std::string::npos ? "" : kv.substr(eq + 1)};
}

int usage() {
    std::cerr << "usage: prism_vo_lf_pipeline <raw_dir> <out_prefix> --lfdepth-config <settings.yaml> "
                 "--kv camera_model_xml=<xml> [--lfdepth <bundle>] [--prism-vo <bundle>] [--gpu N] "
                 "[--kv k=v ...] [--max N] [--save-lf <dir>]\n";
    return 2;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) return usage();
    const std::string rawDir = argv[1], outPrefix = argv[2];
    std::string lfDepthDir = "/opt/rvf-modules/lf-depth", prismVoDir = "/opt/rvf-modules/prism-vo";
    std::string lfDepthConfig, saveDir;
    int gpu = -1;   // -1: the settings file's cuda_device
    size_t maxFrames = SIZE_MAX;
    prism_vo_rvf::XmodHost::Config prismVoKv;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        const bool hasValue = i + 1 < argc;
        if (a == "--kv" && hasValue) prismVoKv.push_back(splitKv(argv[++i]));
        else if (a == "--lfdepth-config" && hasValue) lfDepthConfig = argv[++i];
        else if (a == "--lfdepth" && hasValue) lfDepthDir = argv[++i];
        else if (a == "--prism-vo" && hasValue) prismVoDir = argv[++i];
        else if (a == "--gpu" && hasValue) gpu = std::stoi(argv[++i]);
        else if (a == "--max" && hasValue) maxFrames = std::stoul(argv[++i]);
        else if (a == "--save-lf" && hasValue) saveDir = argv[++i];
        else return usage();
    }
    if (lfDepthConfig.empty()) return usage();

    try {
        const auto frames = listFrames(rawDir);
        if (frames.empty()) throw std::runtime_error("no raw frames in " + rawDir);

        const prism_vo_rvf::XmodHost::Config lfDepthKv = {{"settings_file", lfDepthConfig},
                                                          {"emit_variance", "true"}};
        prism_vo_rvf::XmodHost lfDepth(lfDepthDir, lfDepthKv, gpu);
        prism_vo_rvf::XmodHost prismVo(prismVoDir, prismVoKv, -1);
        const int iFocus = lfDepth.outputIndex("focus"), iDepth = lfDepth.outputIndex("depth"),
                  iVar = lfDepth.outputIndex("variance");
        if (iFocus < 0 || iDepth < 0)
            throw std::runtime_error(lfDepthDir + " has no focus / depth output — not lf-depth?");
        if (prismVo.inputFormat() != RVF_XMOD_FMT_MONO8 || prismVo.numAuxInputs() != 2)
            throw std::runtime_error(prismVoDir + " is not the PRISM-VO bundle (MONO8 + 2 aux inputs)");
        std::cout << lfDepth.name() << " -> " << prismVo.name() << ", " << frames.size()
                  << " raw frames in " << rawDir << std::endl;
        if (!saveDir.empty())
            for (const char* sub : {"", "/focus", "/depth", "/variance"})
                mkdir((saveDir + sub).c_str(), 0775);

        std::ofstream tracked(outPrefix + "_tracked.txt");
        tracked << std::setprecision(15);
        std::map<int64_t, std::pair<int64_t, std::vector<double>>> kfPose;   // id -> frame, pose
        size_t poses = 0, resets = 0, points = 0;
        const size_t n = std::min(frames.size(), maxFrames);
        for (size_t i = 0; i < n; ++i) {
            const cv::Mat raw = cv::imread(frames[i], cv::IMREAD_UNCHANGED);
            if (raw.empty() || raw.depth() != CV_8U)
                throw std::runtime_error("cannot read 8-bit frame " + frames[i]);
            const cv::Mat input = toInput(raw, lfDepth.inputFormat(), frames[i]);
            const uint64_t ts = i * 100000ull;   // PRISM_VO_dataset without times.txt: id * 0.1 s

            const auto& lf = lfDepth.process(input.data, input.cols, input.rows, int(input.step), i, ts, 0.0f);
            const auto& focus = lf[iFocus];
            const auto& depth = lf[iDepth];
            if (!focus.valid || !depth.valid) throw std::runtime_error("lf-depth returned no focus / depth");
            std::vector<prism_vo_rvf::XmodHost::Aux> aux(2);
            aux[0] = {depth.data, depth.width, depth.height, depth.stride, RVF_XMOD_FMT_F32};
            if (iVar >= 0 && lf[iVar].valid)
                aux[1] = {lf[iVar].data, lf[iVar].width, lf[iVar].height, lf[iVar].stride, RVF_XMOD_FMT_F32};
            if (!saveDir.empty()) {
                const std::string name = stem(frames[i]) + ".png";
                cv::imwrite(saveDir + "/focus/" + name,
                            cv::Mat(focus.height, focus.width, CV_8UC1, const_cast<void*>(focus.data),
                                    focus.stride));
                cv::imwrite(saveDir + "/depth/" + name, encode16(depth));
                if (aux[1].data) cv::imwrite(saveDir + "/variance/" + name, encode16(lf[iVar]));
            }

            prismVo.process(focus.data, focus.width, focus.height, focus.stride, i, ts, 0.0f, aux);
            RvfXmodGeometry g;
            if (!prismVo.takeGeometry(g)) throw std::runtime_error(prismVoDir + " exports no geometry");
            if (g.reset) {
                ++resets;
                kfPose.clear();
            }
            if (g.has_pose) {
                writePose(tracked, int64_t(i), g.camera_to_world);
                ++poses;
            }
            const size_t stride = g.num_keyframes ? g.keyframes[0].struct_size : 0;
            for (uint32_t k = 0; k < g.num_keyframes; ++k) {
                const auto* kf = reinterpret_cast<const RvfXmodKeyframe*>(
                    reinterpret_cast<const uint8_t*>(g.keyframes) + k * stride);
                kfPose[kf->keyframe_id] = {kf->frame_number,
                                           std::vector<double>(kf->camera_to_world, kf->camera_to_world + 16)};
                if (kf->flags & RVF_XMOD_KF_FINAL) points += kf->num_points;
            }
            if ((i + 1) % 50 == 0 || i + 1 == n)
                std::cout << "frame " << i + 1 << "/" << n << " tracked " << poses << " resets " << resets
                          << std::endl;
        }
        std::ofstream kfs(outPrefix + "_keyframes.txt");
        kfs << std::setprecision(15);
        for (const auto& kv : kfPose) writePose(kfs, kv.second.first, kv.second.second.data());
        std::cout << "tracked poses " << poses << ", keyframes " << kfPose.size() << ", resets " << resets
                  << ", points in final keyframes " << points << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
