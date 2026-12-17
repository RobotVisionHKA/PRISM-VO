/**
 * RvfGeometryLog.h - write a geometry stream in RVF's update-log format
 * (RVF io/GeometryLog.h, format rvf.geometry_log version 1), so a PRISM-VO run
 * outside RVF lands in the folder RVF's Replay Manager publishes as the
 * stream's geometry channel, exactly as the plugin's live output would be:
 *
 *   geometry_log.yaml      format, version, device, world (space label, JSON), counts
 *   updates.csv            frame_number,timestamp_us,state,reset,RX,RY,RZ,TX,TY,TZ
 *   keyframe_updates.csv   update,keyframe_id,frame_number,removed,final,RX..TZ,points
 *   keyframe_points/       kf<keyframe_id>_u<update>.ply (keyframe camera frame)
 *
 * Poses are camera->world, rotation vector (rad) + translation in the world's
 * unit; the ABI's metres become mm as in RVF (ExternalModulePlugin.cpp). The
 * world is "<device>.<module>" Object space, as RVF labels a module's map.
 * Pose cells are empty while untracked and for removed keyframes.
 */

#pragma once

#include "ExternalModuleApi.h"

#include <Eigen/Geometry>

#include <sys/stat.h>

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace prism_vo_rvf {

class RvfGeometryLog {
public:
    RvfGeometryLog(const std::string& dir, const std::string& device, const std::string& moduleId)
        : dir_(dir), device_(device), moduleId_(moduleId) {
        makeDirs(dir_);
        makeDirs(dir_ + "/keyframe_points");
        updates_.open(dir_ + "/updates.csv", std::ios::trunc);
        keyframes_.open(dir_ + "/keyframe_updates.csv", std::ios::trunc);
        if (!updates_ || !keyframes_) throw std::runtime_error("cannot write the geometry log in " + dir_);
        updates_ << "frame_number,timestamp_us,state,reset,RX,RY,RZ,TX,TY,TZ\n";
        keyframes_ << "update,keyframe_id,frame_number,removed,final,RX,RY,RZ,TX,TY,TZ,points\n";
        writeYaml(false);
    }

    ~RvfGeometryLog() {
        if (!closed_) writeYaml(false);
    }

    /// One update: the geometry the plugin reported after processing frame
    /// `frameNumber` (timestamp in us).
    void append(int64_t frameNumber, uint64_t timestampUs, const RvfXmodGeometry& g) {
        if (count_ == 0) metric_ = g.metric != 0;
        else if ((g.metric != 0) != metric_)
            throw std::runtime_error("the plugin switched between metric and arbitrary scale");
        const double scale = metric_ ? 1000.0 : 1.0;   // ABI metres -> RVF mm
        const size_t row = count_++;

        updates_ << frameNumber << "," << timestampUs << "," << state(g.tracking_state) << ","
                 << (g.reset ? 1 : 0) << poseCells(g.has_pose ? g.camera_to_world : nullptr, scale) << "\n";

        const size_t stride = g.num_keyframes ? g.keyframes[0].struct_size : 0;
        for (uint32_t i = 0; i < g.num_keyframes; ++i) {
            const auto& k = *reinterpret_cast<const RvfXmodKeyframe*>(
                reinterpret_cast<const uint8_t*>(g.keyframes) + size_t(i) * stride);
            const bool removed = (k.flags & RVF_XMOD_KF_REMOVED) != 0;
            const bool final = (k.flags & RVF_XMOD_KF_FINAL) != 0;
            std::string points;
            if (!removed && k.points) {
                points = "keyframe_points/kf" + std::to_string(k.keyframe_id) + "_u" + std::to_string(row) + ".ply";
                writePly(dir_ + "/" + points, k, scale);
            }
            keyframes_ << row << "," << k.keyframe_id << "," << k.frame_number << "," << (removed ? 1 : 0) << ","
                       << (final ? 1 : 0) << poseCells(removed ? nullptr : k.camera_to_world, scale) << ","
                       << points << "\n";
            ++keyframeRows_;
        }
        if (!updates_ || !keyframes_) throw std::runtime_error("geometry log write failed in " + dir_);
    }

    void close() {
        if (closed_) return;
        closed_ = true;
        updates_.close();
        keyframes_.close();
        writeYaml(true);
    }

    size_t updates() const { return count_; }

private:
    static void makeDirs(const std::string& path) {
        std::string cur;
        for (size_t i = 0; i <= path.size(); ++i) {
            if (i == path.size() || path[i] == '/') {
                if (!cur.empty() && ::mkdir(cur.c_str(), 0775) != 0 && errno != EEXIST)
                    throw std::runtime_error("cannot create " + cur);
            }
            if (i < path.size()) cur += path[i];
        }
    }

    static const char* state(int32_t s) {
        switch (s) {
            case RVF_XMOD_TRACK_INITIALIZING: return "initializing";
            case RVF_XMOD_TRACK_OK:           return "tracking";
            case RVF_XMOD_TRACK_LOST:         return "lost";
            default:                          return "unknown";
        }
    }

    static std::string num(double v, const char* fmt = "%.17g") {
        char buf[40];
        std::snprintf(buf, sizeof(buf), fmt, v);
        return buf;
    }

    /// ",RX,RY,RZ,TX,TY,TZ" of a row-major 4x4 camera->world (six empty cells for none).
    static std::string poseCells(const double* m, double scale) {
        if (!m) return ",,,,,,";
        Eigen::Matrix3d R;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) R(r, c) = m[r * 4 + c];
        const Eigen::AngleAxisd aa(R);
        const Eigen::Vector3d rv = aa.axis() * aa.angle();
        std::string s;
        for (double x : {rv.x(), rv.y(), rv.z(), m[3] * scale, m[7] * scale, m[11] * scale}) s += "," + num(x);
        return s;
    }

    /// RVF's space label JSON (io/GeometryIO.h spaceToJson).
    static std::string spaceJson(const std::string& device, const std::string& capture, const char* unit) {
        return "{\"device\":\"" + device + "\",\"type\":\"object\",\"index\":[],\"capture\":" + capture +
               ",\"representation\":\"ideal\",\"unit\":\"" + unit + "\"}";
    }

    const char* unit() const { return metric_ ? "mm" : "arbitrary"; }

    /// A keyframe's points in its own camera frame, RVF's ASCII PLY with the space comment.
    void writePly(const std::string& path, const RvfXmodKeyframe& k, double scale) const {
        std::vector<uint32_t> keep;
        keep.reserve(k.num_points);
        for (uint32_t p = 0; p < k.num_points; ++p) {
            const float* xyz = k.points + 3 * size_t(p);
            if (std::isfinite(xyz[0]) && std::isfinite(xyz[1]) && std::isfinite(xyz[2])) keep.push_back(p);
        }
        std::ofstream f(path, std::ios::trunc);
        f << "ply\nformat ascii 1.0\n"
          << "comment space " << spaceJson(device_, std::to_string(k.frame_number), unit()) << "\n"
          << "element vertex " << keep.size() << "\n"
          << "property float x\nproperty float y\nproperty float z\n";
        if (k.intensity) f << "property float intensity\n";
        if (k.colors) f << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
        f << "end_header\n";
        for (uint32_t p : keep) {
            const float* xyz = k.points + 3 * size_t(p);
            f << num(xyz[0] * scale, "%.9g") << " " << num(xyz[1] * scale, "%.9g") << " "
              << num(xyz[2] * scale, "%.9g");
            if (k.intensity) f << " " << num(k.intensity[p], "%.9g");
            if (k.colors) {
                const uint8_t* c = k.colors + 3 * size_t(p);
                f << " " << int(c[0]) << " " << int(c[1]) << " " << int(c[2]);
            }
            f << "\n";
        }
        if (!f) throw std::runtime_error("cannot write " + path);
    }

    void writeYaml(bool complete) const {
        std::ofstream f(dir_ + "/geometry_log.yaml", std::ios::trunc);
        f << "# Update log of a geometry stream (RVF io/GeometryLog.h): every published update, in order.\n"
          << "format: rvf.geometry_log\nversion: 1\n"
          << "device: " << device_ << "\n"
          << "world: '" << spaceJson(device_ + "." + moduleId_, "null", unit()) << "'\n"
          << "complete: " << (complete ? "true" : "false") << "\n"
          << "updates: " << count_ << "\n"
          << "keyframe_updates: " << keyframeRows_ << "\n";
        if (!f) throw std::runtime_error("cannot write " + dir_ + "/geometry_log.yaml");
    }

    std::string dir_, device_, moduleId_;
    std::ofstream updates_, keyframes_;
    size_t count_ = 0, keyframeRows_ = 0;
    bool metric_ = false;
    bool closed_ = false;
};

} // namespace prism_vo_rvf
