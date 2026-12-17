/**
* @brief Declaration of the class PangolinPRISMVOViewer.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file PangolinPRISMVOViewer.h
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#pragma once

#include <pangolin/pangolin.h>
#include "boost/thread.hpp"
#include "util/MinimalImage.h"
#include "IOWrapper/Output3DWrapper.h"
#include <map>
#include <deque>
#include <boost/filesystem.hpp>

namespace prism_vo
{

class FrameHessian;
class CalibHessian;
class FrameShell;


namespace IOWrap
{

class KeyFrameDisplay;


struct GraphConnection
{
	KeyFrameDisplay* from;
	KeyFrameDisplay* to;
	int fwdMarg, bwdMarg, fwdAct, bwdAct;
};


struct framePose {
	int frame{};
	Sophus::SE3f pose;
};


class PangolinPRISMVOViewer : public Output3DWrapper
{
public:
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
    PangolinPRISMVOViewer(int w, int h, std::string output_path, bool startRunThread=true);
	virtual ~PangolinPRISMVOViewer();

	void run();
	void close();

	void addImageToDisplay(std::string name, MinimalImageB3* image);
	void clearAllImagesToDisplay();

	// ==================== Output3DWrapper Functionality ======================
    virtual void publishGraph(const std::map<uint64_t, Eigen::Vector2i, std::less<uint64_t>, Eigen::aligned_allocator<std::pair<const uint64_t, Eigen::Vector2i>>> &connectivity) override;
    virtual void publishKeyframes( std::vector<FrameHessian*> &frames, bool final, CalibHessian* HCalib) override;
    virtual void publishCamPose(FrameShell* frame, CalibHessian* HCalib) override;

    virtual void pushLiveFrame(FrameHessian* image, float* minDepthVal = 0, float* maxDepthVal = 0, float* minDepthVarianceVal = 0, float* maxDepthVarianceVal = 0) override;
	virtual void boundingValuesDepth(Eigen::Vector3f* depthImage, float* minDepthVal, float* maxDepthVal) override;
	virtual bool depthValueIsOutlier(Eigen::Vector3f* depthImage, int index) override;
    virtual void pushDepthImage(MinimalImageB3* image) override;
    virtual bool needPushDepthImage() override;
	virtual void loadAnimation(std::string filenameAnimationPoses) override;

    virtual void join() override;

    virtual void reset() override;
private:

	bool needReset;
	void reset_internal();
	void drawConstraints();

	boost::thread runThread;
	bool running;
	int w,h;

	// Images rendering
	boost::mutex openImagesMutex;
	MinimalImageB3* internalVideoImg;
	MinimalImageB3* internalVideoDepthImg;
	MinimalImageB3* internalVideoDepthVarianceImg;
	MinimalImageB3* internalKFImg;
	MinimalImageB3* internalResImg;
	bool videoImgChanged, videoDepthImgChanged, videoDepthVarianceImgChanged, kfImgChanged, resImgChanged;

	// 3D model rendering
	boost::mutex model3DMutex;
	KeyFrameDisplay* currentCam;
	std::vector<KeyFrameDisplay*> keyframes;
	std::vector<Vec3f,Eigen::aligned_allocator<Vec3f>> allFramePoses;
	std::map<int, KeyFrameDisplay*> keyframesByKFID;
	std::vector<GraphConnection,Eigen::aligned_allocator<GraphConnection>> connections;

	// Render settings
	bool settings_showKFCameras;
	bool settings_showCurrentCamera;
	bool settings_showTrajectory;
	bool settings_showFullTrajectory;
	bool settings_showActiveConstraints;
	bool settings_showAllConstraints;

	float settings_scaledVarTH;
	float settings_absVarTH;
	int settings_pointCloudMode;
	float settings_minRelBS;
	int settings_sparsity;

	// Timings
	struct timeval last_track;
	struct timeval last_map;

	std::deque<float> lastNTrackingMs;
	std::deque<float> lastNMappingMs;

	std::string outputPath;
	std::string savedViewPosesPath;
	std::string animationImagesPath;
	std::vector<framePose> frames_poses;

	std::mutex screenshotMutex;
	bool screenshotRequested = false;
	int screenshotFrameId = -1;
};

}

}
