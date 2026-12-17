/**
* @brief Declaration of the class Output3DWrapper.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file Output3DWrapper.h
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#pragma once

#include <vector>
#include <string>

#include "util/NumType.h"
#include "util/MinimalImage.h"
#include "map"

namespace cv {
        class Mat;
}

namespace prism_vo
{

class FrameHessian;
class CalibHessian;
class FrameShell;

namespace IOWrap
{

/* ======================= Some typical usecases: ===============
 *
 * (1) always get the pose of the most recent frame:
 *     -> Implement [publishCamPose].
 *
 * (2) always get the depthmap of the most recent keyframe
 *     -> Implement [pushDepthImageFloat] (use inverse depth in [image], and pose / frame information from [KF]).
 *
 * (3) accumulate final model
 *     -> Implement [publishKeyframes] (skip for final!=false), and accumulate frames.
 *
 * (4) get evolving model in real-time
 *     -> Implement [publishKeyframes] (update all frames for final==false).
 *
 *
 *
 *
 * ==================== How to use the structs: ===================
 * [FrameShell]: minimal struct kept for each frame ever tracked.
 *      ->camToWorld = camera to world transformation
 *      ->poseValid = false if [camToWorld] is invalid (only happens for frames during initialization).
 *      ->trackingRef = Shell of the frame this frame was tracked on.
 *      ->id = ID of that frame, starting with 0 for the very first frame.
 *
 *      ->incoming_id = ID passed into [addActiveFrame( ImageAndExposure* image, int id )].
 *	->timestamp = timestamp passed into [addActiveFrame( ImageAndExposure* image, int id )] as image.timestamp.
 *
 * [FrameHessian]
 *      ->immaturePoints: contains points that have not been "activated" (they do however have a depth initialization).
 *      ->pointHessians: contains active points.
 *      ->pointHessiansMarginalized: contains marginalized points.
 *      ->pointHessiansOut: contains outlier points.
 *
 *      ->frameID: incremental ID for keyframes only.
 *      ->shell: corresponding [FrameShell] struct.
 *
 *
 * [CalibHessian]
 *      ->fxl(), fyl(), cxl(), cyl(): get optimized, most recent (pinhole) camera intrinsics.
 *
 *
 * [PointHessian]
 * 	->u,v: pixel-coordinates of point.
 *      ->idepth_scaled: inverse depth of point.
 *                       DO NOT USE [idepth], since it may be scaled with [SCALE_IDEPTH] ... however that is currently set to 1 so never mind.
 *      ->host: pointer to host-frame of point.
 *      ->status: current status of point (ACTIVE=0, INACTIVE, OUTLIER, OOB, MARGINALIZED)
 *      ->numGoodResiduals: number of non-outlier residuals supporting this point (approximate).
 *      ->maxRelBaseline: value roughly proportional to the relative baseline this point was observed with (0 = no baseline).
 *                        points for which this value is low are badly contrained.
 *      ->idepth_hessian: hessian value (inverse variance) of inverse depth.
 *
 * [ImmaturePoint]
 * 	->u,v: pixel-coordinates of point.
 *      ->idepth_min, idepth_max: the initialization sais that the inverse depth of this point is very likely
 *        between these two thresholds (their mean being the best guess)
 *      ->host: pointer to host-frame of point.
 */


class Output3DWrapper
{
public:
        Output3DWrapper() {}
        virtual ~Output3DWrapper() {}


        /*  Usage:
         *  Called once after each new Keyframe is inserted & optimized.
         *  [connectivity] contains for each frame-frame pair the number of [0] active residuals in between them,
         *  and [1] the number of marginalized reisduals between them.
         *  frame-frame pairs are encoded as HASH_IDX = [(int)hostFrameKFID << 32 + (int)targetFrameKFID].
         *  the [***frameKFID] used for hashing correspond to the [FrameHessian]->frameID.
         *
         *  Calling:
         *  Always called, no overhead if not used.
         */
        virtual void publishGraph(const std::map<uint64_t,Eigen::Vector2i, std::less<uint64_t>, Eigen::aligned_allocator<std::pair<const uint64_t, Eigen::Vector2i> > > &connectivity) {}


        /* Usage:
         * Called after each new Keyframe is inserted & optimized, with all keyframes that were part of the active window during
         * that optimization in [frames] (with final=false). Use to access the new frame pose and points.
         * Also called just before a frame is marginalized (with final=true) with only that frame in [frames]; at that point,
         * no further updates will ever occur to it's optimized values (pose & idepth values of it's points).
         *
         * If you want always all most recent values for all frames, just use the [final=false] calls.
         * If you only want to get the final model, but don't care about it being delay-free, only use the
         * [final=true] calls, to save compute.
         *
         * Calling:
         * Always called, negligible overhead if not used.
         */
        virtual void publishKeyframes(std::vector<FrameHessian*> &frames, bool final, CalibHessian* HCalib) {}


        /* Usage:
         * Called once for each tracked frame, with the real-time, low-delay frame pose.
         *
         * Calling:
         * Always called, no overhead if not used.
         */
        virtual void publishCamPose(FrameShell* frame, CalibHessian* HCalib) {}


        /* Usage:
         * Called once for each new frame, before it is tracked (i.e., it doesn't have a pose yet).
         *
         * Calling:
         * Always called, no overhead if not used.
         */
        virtual void pushLiveFrame(FrameHessian* image, float* minDepthVal = 0, float* maxDepthVal = 0, float* minDepthVarianceVal = 0, float* maxDepthVarianceVal = 0) {}


        /* Usage:
         * Called once for each new frame, before it is tracked (i.e., it doesn't have a pose yet).
         * Calculates the maximum and minimum values of the depth.
         *
         * Calling:
         * Always called, no overhead if not used.
         */
        virtual void boundingValuesDepth(Eigen::Vector3f* depthImage, float* minDepthVal, float* maxDepthVal) {}


        /* Usage:
         * Called once for each new frame, before it is tracked (i.e., it doesn't have a pose yet).
         * Check if the depth value of the pixel is an outlier.
         *
         * Calling:
         * Always called, no overhead if not used.
         */
        virtual bool depthValueIsOutlier(Eigen::Vector3f* depthImage, int index) {return false;}


        /* called once after a new keyframe is created, with the color-coded, forward-warped inverse depthmap for that keyframe,
         * which is used for initial alignment of future frames. Meant for visualization.
         *
         * Calling:
         * Needs to prepare the depth image, so it is only called if [needPushDepthImage()] returned true.
         */
        virtual void pushDepthImage(MinimalImageB3* image) {}
        virtual bool needPushDepthImage() {return false;}


        /* Usage:
         * called once after a new keyframe is created, with the forward-warped inverse depthmap for that keyframe.
         * (<= 0 for pixels without inv. depth value, >0 for pixels with inv. depth value)
         *
         * Calling:
         * Always called, almost no overhead if not used.
         */
        virtual void pushDepthImageFloat(MinimalImageF* image, FrameHessian* KF ) {}

        virtual void loadAnimation(std::string filenameAnimationPoses) {}

        /* call on finish */
        virtual void join() {}

        /* call on reset */
        virtual void reset() {}

        /* call at the end */
        virtual void stop() {}

};

}

}
