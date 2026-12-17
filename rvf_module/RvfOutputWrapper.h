/**
 * RvfOutputWrapper.h - PRISM-VO -> RVF geometry bridge.
 *
 * An IOWrap::Output3DWrapper, so PRISM-VO
 * itself is untouched: FullSystem calls it with the tracked pose of every
 * frame, the active window of keyframes after each new keyframe, every
 * keyframe it marginalizes (final), and the colored inverse-depth overlay.
 * The wrapper turns that into the RVF geometry extension's data model
 * (ExternalModuleApi.h): per keyframe a camera->world pose plus its points
 * in the keyframe's own camera frame, collected until the plugin's
 * rvf_xmod_take_geometry() hands them over.
 *
 * Points are back-projected with the model PRISM-VO OPTIMISES WITH: the
 * plenoptic thin-lens model when setting_use_plenoptic_model (metres; the
 * same as ResidualProjections.h, projectPointPlenoptic), pinhole otherwise.
 * (Pangolin's KeyFrameDisplay always uses pinhole, which mis-places points in
 * plenoptic mode.) Filtering follows Pangolin's defaults.
 *
 * Thread safety: FullSystem calls in from its tracking thread and — unless
 * linearizeOperation — from its mapping thread; the plugin drains from the
 * RVF worker. Everything is copied under one mutex inside the callback.
 */

#pragma once

#include "FullSystem/HessianBlocks.h"
#include "FullSystem/ImmaturePoint.h"
#include "IOWrapper/Output3DWrapper.h"
#include "util/FrameShell.h"
#include "util/MinimalImage.h"
#include "util/settings.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace prism_vo {
namespace IOWrap {

class RvfOutputWrapper : public Output3DWrapper {
public:
    /// Pangolin-style point filter: drop points whose inverse-depth variance
    /// is too large relative to depth^4 (scaledVarTH) or absolutely (absVarTH),
    /// or that were seen from too small a baseline (minRelBaseline).
    struct PointFilter {
        float scaledVarTH = 1e-3f;
        float absVarTH = 1e-3f;
        float minRelBaseline = 0.1f;
        bool immature = false;   ///< also export immature (unconverged) points
    };

    struct Keyframe {
        int64_t id = 0;
        int64_t frameNumber = 0;
        double camToWorld[16] = {};
        bool final = false;
        bool hasPoints = false;
        std::vector<float> xyz;        ///< keyframe camera frame
        std::vector<float> intensity;  ///< 0..255
    };

    struct FramePose {
        bool valid = false;
        double camToWorld[16] = {};
    };

    explicit RvfOutputWrapper(PointFilter filter) : filter_(filter) {}

    // ---- plugin side ---------------------------------------------------------

    /// PRISM-VO only knows the int id passed to addActiveFrame; remember which RVF
    /// frame number it stands for (keyframes report their source frame).
    void registerFrame(int incomingId, uint64_t frameNumber) {
        std::lock_guard<std::mutex> lk(m_);
        frameNumbers_[incomingId] = frameNumber;
    }

    /// Pose of frame @p incomingId if PRISM-VO tracked it.
    FramePose takePose(int incomingId) {
        std::lock_guard<std::mutex> lk(m_);
        FramePose p;
        auto it = poses_.find(incomingId);
        if (it != poses_.end()) {
            p = it->second;
            poses_.erase(poses_.begin(), std::next(it));   // older ones are stale
        }
        return p;
    }

    /// Keyframe updates since the previous call (latest state per keyframe;
    /// FINAL is sticky).
    std::vector<Keyframe> takeKeyframes() {
        std::lock_guard<std::mutex> lk(m_);
        std::vector<Keyframe> out;
        out.reserve(pending_.size());
        for (auto& kv : pending_) out.push_back(std::move(kv.second));
        pending_.clear();
        return out;
    }

    /// Latest depth overlay (BGR, PRISM-VO's jet coloring of the tracking
    /// reference's inverse depth). False if none arrived since the last call.
    bool takeOverlay(std::vector<uint8_t>& bgr, int& w, int& h) {
        std::lock_guard<std::mutex> lk(m_);
        if (!overlayFresh_) return false;
        overlayFresh_ = false;
        bgr.swap(overlay_);
        w = overlayW_;
        h = overlayH_;
        return true;
    }

    /// A new FullSystem starts a new map: forget everything of the old one.
    void clearMap() {
        std::lock_guard<std::mutex> lk(m_);
        pending_.clear();
        poses_.clear();
        frameNumbers_.clear();
        overlayFresh_ = false;
    }

    // ---- Output3DWrapper -------------------------------------------------------

    void publishKeyframes(std::vector<FrameHessian*>& frames, bool final,
                          CalibHessian* HCalib) override {
        std::lock_guard<std::mutex> lk(m_);
        for (FrameHessian* fh : frames) {
            if (!fh || !fh->shell) continue;
            Keyframe& k = pending_[fh->frameID];
            k.id = fh->frameID;
            k.frameNumber = frameNumberOf_(fh->shell->incoming_id);
            toRowMajor_(fh->shell->camToWorld, k.camToWorld);
            k.final = k.final || final;
            collectPoints_(fh, HCalib, k);
        }
    }

    void publishCamPose(FrameShell* frame, CalibHessian*) override {
        if (!frame || !frame->poseValid) return;
        std::lock_guard<std::mutex> lk(m_);
        FramePose& p = poses_[frame->incoming_id];
        p.valid = true;
        toRowMajor_(frame->camToWorld, p.camToWorld);
    }

    bool needPushDepthImage() override { return true; }

    void pushDepthImage(MinimalImageB3* image) override {
        if (!image || image->w <= 0 || image->h <= 0) return;
        std::lock_guard<std::mutex> lk(m_);
        overlayW_ = image->w;
        overlayH_ = image->h;
        overlay_.resize(static_cast<size_t>(image->w) * image->h * 3);
        std::memcpy(overlay_.data(), image->data, overlay_.size());
        overlayFresh_ = true;
    }

private:
    int64_t frameNumberOf_(int incomingId) const {
        auto it = frameNumbers_.find(incomingId);
        return it == frameNumbers_.end() ? incomingId : static_cast<int64_t>(it->second);
    }

    static void toRowMajor_(const SE3& T, double* out) {
        const Eigen::Matrix4d m = T.matrix();
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) out[r * 4 + c] = m(r, c);
    }

    bool keep_(float idepth, float idepthHessian, float relBaseline) const {
        if (!(idepth > 0.0f) || !std::isfinite(idepth)) return false;
        const float depth = 1.0f / idepth;
        float depth4 = depth * depth;
        depth4 *= depth4;
        const float var = 1.0f / (idepthHessian + 0.01f);
        if (var * depth4 > filter_.scaledVarTH) return false;
        if (var > filter_.absVarTH) return false;
        return relBaseline >= filter_.minRelBaseline;
    }

    // Point (u, v, inverse depth) of the keyframe -> keyframe camera frame.
    static bool backProject_(float u, float v, float idepth, CalibHessian* HCalib,
                             float out[3]) {
        const float z = 1.0f / idepth;
        if (setting_use_plenoptic_model) {
            // Thin lens: image distance bL of an object at z, then the
            // magnification z / bL maps sensor metres back to the object.
            const float denom = HCalib->fli() - idepth;
            if (!(denom > 0.0f)) return false;
            const float bL = 1.0f / denom;
            out[0] = (z / bL) * (u - HCalib->cxl()) * HCalib->sxl();
            out[1] = (z / bL) * (v - HCalib->cyl()) * HCalib->syl();
        } else {
            out[0] = (u - HCalib->cxl()) * HCalib->fxli() * z;
            out[1] = (v - HCalib->cyl()) * HCalib->fyli() * z;
        }
        out[2] = z;
        return std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]);
    }

    void addPoint_(Keyframe& k, float u, float v, float idepth, float color,
                   CalibHessian* HCalib) {
        float p[3];
        if (!backProject_(u, v, idepth, HCalib, p)) return;
        k.xyz.insert(k.xyz.end(), p, p + 3);
        k.intensity.push_back(color);
    }

    void collectPoints_(FrameHessian* fh, CalibHessian* HCalib, Keyframe& k) {
        k.xyz.clear();
        k.intensity.clear();
        k.hasPoints = true;
        for (const auto* list : {&fh->pointHessians, &fh->pointHessiansMarginalized}) {
            for (PointHessian* p : *list) {
                if (!p || !keep_(p->idepth_scaled, p->idepth_hessian, p->maxRelBaseline)) continue;
                addPoint_(k, p->u, p->v, p->idepth_scaled, p->color[0], HCalib);
            }
        }
        if (filter_.immature) {
            for (ImmaturePoint* p : fh->immaturePoints) {
                if (!p) continue;
                const float id = 0.5f * (p->idepth_max + p->idepth_min);
                if (!(id > 0.0f) || !std::isfinite(id)) continue;
                addPoint_(k, p->u, p->v, id, p->color[0], HCalib);
            }
        }
    }

    PointFilter filter_;
    std::mutex m_;
    std::map<int64_t, Keyframe> pending_;
    std::map<int, FramePose> poses_;
    std::unordered_map<int, uint64_t> frameNumbers_;
    std::vector<uint8_t> overlay_;
    int overlayW_ = 0, overlayH_ = 0;
    bool overlayFresh_ = false;
};

}  // namespace IOWrap
}  // namespace prism_vo
