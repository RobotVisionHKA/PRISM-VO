/**
* @brief Definition of the class FullSystem.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file FullSystem.cpp
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#include "FullSystem/FullSystem.h"
 
#include "stdio.h"
#include "util/globalFuncs.h"
#include <Eigen/LU>
#include <algorithm>
#include "IOWrapper/ImageDisplay.h"
#include "util/globalCalib.h"
#include <Eigen/SVD>
#include <Eigen/Eigenvalues>
#include "FullSystem/PixelSelector.h"
#include "FullSystem/PixelSelector2.h"
#include "FullSystem/ResidualProjections.h"
#include "FullSystem/ImmaturePoint.h"

#include "FullSystem/CameraPoses.h"
#include "FullSystem/CoarseTracker.h"
#include "FullSystem/CoarseInitializer.h"

#include "OptimizationBackend/EnergyFunctional.h"
#include "OptimizationBackend/EnergyFunctionalStructs.h"

#include "IOWrapper/Output3DWrapper.h"

#include "util/ImageAndExposure.h"

#include <cmath>

namespace prism_vo
{
int FrameHessian::instanceCounter=0;
int PointHessian::instanceCounter=0;
int CalibHessian::instanceCounter=0;

FullSystem::FullSystem()
{
	int retstat = 0;

	if(setting_logStuff)
	{
		retstat += system("rm -rf logs");
		retstat += system("mkdir logs");

		retstat += system("rm -rf mats");
		retstat += system("mkdir mats");

		calibLog = new std::ofstream();
		calibLog->open("logs/calibLog.txt", std::ios::trunc | std::ios::out);
		calibLog->precision(12);

		numsLog = new std::ofstream();
		numsLog->open("logs/numsLog.txt", std::ios::trunc | std::ios::out);
		numsLog->precision(10);

		coarseTrackingLog = new std::ofstream();
		coarseTrackingLog->open("logs/coarseTrackingLog.txt", std::ios::trunc | std::ios::out);
		coarseTrackingLog->precision(10);

		eigenAllLog = new std::ofstream();
		eigenAllLog->open("logs/eigenAllLog.txt", std::ios::trunc | std::ios::out);
		eigenAllLog->precision(10);

		eigenPLog = new std::ofstream();
		eigenPLog->open("logs/eigenPLog.txt", std::ios::trunc | std::ios::out);
		eigenPLog->precision(10);

		eigenALog = new std::ofstream();
		eigenALog->open("logs/eigenALog.txt", std::ios::trunc | std::ios::out);
		eigenALog->precision(10);

		DiagonalLog = new std::ofstream();
		DiagonalLog->open("logs/diagonal.txt", std::ios::trunc | std::ios::out);
		DiagonalLog->precision(10);

		variancesLog = new std::ofstream();
		variancesLog->open("logs/variancesLog.txt", std::ios::trunc | std::ios::out);
		variancesLog->precision(10);

		nullspacesLog = new std::ofstream();
		nullspacesLog->open("logs/nullspacesLog.txt", std::ios::trunc | std::ios::out);
		nullspacesLog->precision(10);
	}
	else
	{
		nullspacesLog = 0;
		variancesLog = 0;
		DiagonalLog = 0;
		eigenALog = 0;
		eigenPLog = 0;
		eigenAllLog = 0;
		numsLog = 0;
		calibLog = 0;
	}

	assert(retstat != 293847);

	selectionMap = new float[wG[0] * hG[0]];
	selectionMapidepthAvailable = new bool[wG[0] * hG[0]];
	selectionMapidepthSelected = new bool[wG[0] * hG[0]];

	// Just initialize objects with their attributes.
	coarseDistanceMap = new CoarseDistanceMap(wG[0], hG[0]);
	coarseTracker = new CoarseTracker(wG[0], hG[0]);
	coarseTracker_forNewKF = new CoarseTracker(wG[0], hG[0]);
	coarseInitializer = new CoarseInitializer(wG[0], hG[0]);
	pixelSelector = new PixelSelector(wG[0], hG[0]);

	statistics_lastNumOptIts = 0;
	statistics_numDroppedPoints = 0;
	statistics_numActivatedPoints = 0;
	statistics_numCreatedPoints = 0;
	statistics_numForceDroppedResBwd = 0;
	statistics_numForceDroppedResFwd = 0;
	statistics_numMargResFwd = 0;
	statistics_numMargResBwd = 0;

	lastCoarseRMSE.setConstant(100);

	currentMinActDist = 2;
	initialized = false;

	ef = new EnergyFunctional();
	ef->red = &this->treadReduce;

	isLost = false;
	initFailed = false;

	needNewKFAfter = -1;

	linearizeOperation = true;
	runMapping = true;
	mappingThread = boost::thread(&FullSystem::mappingLoop, this);
	lastRefStopID = 0;

	minIdJetVisDebug = -1;
	maxIdJetVisDebug = -1;
	minIdJetVisTracker = -1;
	maxIdJetVisTracker = -1;
	minValDepthVariancePlenoptic = -1;
	maxValDepthVariancePlenoptic = -1;

	depthResidualWeightFactor = setting_depthResidualWeightFactor;
}


FullSystem::~FullSystem()
{
	blockUntilMappingIsFinished();

	if(setting_logStuff)
	{
		calibLog->close(); delete calibLog;
		numsLog->close(); delete numsLog;
		coarseTrackingLog->close(); delete coarseTrackingLog;
		//errorsLog->close(); delete errorsLog;
		eigenAllLog->close(); delete eigenAllLog;
		eigenPLog->close(); delete eigenPLog;
		eigenALog->close(); delete eigenALog;
		DiagonalLog->close(); delete DiagonalLog;
		variancesLog->close(); delete variancesLog;
		nullspacesLog->close(); delete nullspacesLog;
	}

	delete[] selectionMap;
	delete[] selectionMapidepthAvailable;
	delete[] selectionMapidepthSelected;

	for(FrameShell* s : allFrameHistory)
		delete s;
	for(FrameHessian* fh : unmappedTrackedFrames)
		delete fh;

	delete coarseDistanceMap;
	delete coarseTracker;
	delete coarseTracker_forNewKF;
	delete coarseInitializer;
	delete pixelSelector;
	delete ef;
}


void FullSystem::setOriginalCalib(const VecXf &originalCalib, int originalW, int originalH)
{
}


void FullSystem::setGroundTruthPoses(std::string pathGroundTruthPoses) {
	std::cout << "Path to the ground truth poses: " << pathGroundTruthPoses << std::endl;
	cameraPoses = new CameraPoses(pathGroundTruthPoses);
}


void FullSystem::setGammaFunction(float* BInv)
{
	// B is the irradiance containing a single row with 256 values, mapping [0..255] to the respective irradiance value
	if(BInv == 0) return;

	// copy BInv
	memcpy(Hcalib.Binv, BInv, sizeof(float) * 256);

	// Invert
	for(int i = 1; i < 255; i++)
	{
		// Find val, such that Binv[val] = i
		// I dont care about speed for this, so do it the stupid way

		for(int s = 1; s < 255; s++)
		{
			if(BInv[s] <= i && BInv[s+1] >= i)
			{
				Hcalib.B[i] = s + (i - BInv[s]) / (BInv[s + 1] - BInv[s]);
				break;
			}
		}
	}

	Hcalib.B[0] = 0;
	Hcalib.B[255] = 255;
}


void FullSystem::printResult(std::string file, bool onlyKeyframes)
{
	boost::unique_lock<boost::mutex> lock(trackMutex);
	boost::unique_lock<boost::mutex> crlock(shellPoseMutex);

	std::ofstream myfile;
	myfile.open (file.c_str());
	myfile << std::setprecision(15);

	std::vector<FrameShell*> allFrames;
	if (onlyKeyframes) allFrames = allKeyFramesHistory;
	else allFrames = allFrameHistory;

	for(FrameShell* s : allFrames)
	{
		if(!s->poseValid) continue;

		if(setting_onlyLogKFPoses && s->marginalizedAt == s->id) continue;

		myfile << s->incoming_id<<
			" " << s->timestamp<<
			" " << s->camToWorld.translation().transpose()<<
			" " << s->camToWorld.so3().unit_quaternion().x()<<
			" " << s->camToWorld.so3().unit_quaternion().y()<<
			" " << s->camToWorld.so3().unit_quaternion().z()<<
			" " << s->camToWorld.so3().unit_quaternion().w() << "\n";	// Camera to world
	}
	myfile.close();
}


void FullSystem::saveDepthWeightFactor(std::string file)
{
	std::ofstream outFile(file);
	if(!outFile.is_open()) return;

	std::lock_guard<std::mutex> lock(depthWeightHistoryMutex);

	if(!outFile.is_open())
	{
		std::cerr << "Error: Could not open file " << file << std::endl;
		return;
	}

	// Write header
	outFile << "imageID,depthResidualWeightFactor\n";

	for(const auto& entry : allDepthResidualWeightFactorHistory)
	{
		outFile << entry.first << "," << entry.second << "\n";
	}

	outFile.close();

	std::cout << "Saved depth weight history to " << file << std::endl;
}


// Estimates the pose of the new frame in relation to the previous one. It is the main function to track a frame in the front-end
Vec4 FullSystem::trackNewCoarse(FrameHessian* fh)
{
	assert(allFrameHistory.size() > 0);
	// Set pose initialization

	for(IOWrap::Output3DWrapper* ow : outputWrapper)
	{
		if(settings_depth_variance_in_plot) ow->pushLiveFrame(fh, &minIdJetVisTracker, &maxIdJetVisTracker, &minValDepthVariancePlenoptic, &maxValDepthVariancePlenoptic);
		else if(setting_depth_map_in_plot) ow->pushLiveFrame(fh, &minIdJetVisTracker, &maxIdJetVisTracker);
		else ow->pushLiveFrame(fh);
	}

	// lastF is the last keyframe
	FrameHessian* lastF = coarseTracker->lastRef;

	AffLight aff_last_2_l = AffLight(0, 0);

	std::vector<SE3,Eigen::aligned_allocator<SE3>> lastF_2_fh_tries;
	if(allFrameHistory.size() == 2)	// Is actually not performed since it is initializing when allFrameHistory.size() == 2
		for(unsigned int i = 0; i < lastF_2_fh_tries.size(); i++) lastF_2_fh_tries.push_back(SE3());
	else
	{
		// allFrameHistory is set at the beginning of the function addActiveFrame
		FrameShell* slast = allFrameHistory[allFrameHistory.size() - 2];
		FrameShell* sprelast = allFrameHistory[allFrameHistory.size() - 3];
		SE3 slast_2_sprelast;
		SE3 lastF_2_slast;
		{	// Lock on global pose consistency!
			boost::unique_lock<boost::mutex> crlock(shellPoseMutex);
			// Get the transformation matrix between two poses
			slast_2_sprelast = sprelast->camToWorld.inverse() * slast->camToWorld;
			lastF_2_slast = slast->camToWorld.inverse() * lastF->shell->camToWorld;
			aff_last_2_l = slast->aff_g2l;
		}
		SE3 fh_2_slast = slast_2_sprelast;	// Assumed to be the same as fh_2_slast. Considere the transformation between the current frame and the previous frame to be the same as between the previous frame and the one before

		// Get last delta-movement
		lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast);	// Assume constant motion
		lastF_2_fh_tries.push_back(fh_2_slast.inverse() * fh_2_slast.inverse() * lastF_2_slast);	// Assume double motion (frame skipped)
		lastF_2_fh_tries.push_back(SE3::exp(fh_2_slast.log()*0.5).inverse() * lastF_2_slast); // Assume half motion
		lastF_2_fh_tries.push_back(lastF_2_slast); // Assume zero motion
		lastF_2_fh_tries.push_back(SE3()); // Assume zero motion FROM KF

		// Just try a TON of different initializations (all rotations). In the end,
		// if they don't work they will only be tried on the coarsest level, which is super fast anyway.
		// Also, if tracking rails here we loose, so we really, really want to avoid that.
		for(float rotDelta = 0.02; rotDelta < 0.05; rotDelta++)
		{
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,rotDelta,0,0), Vec3(0,0,0)));					// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,0,rotDelta,0), Vec3(0,0,0)));					// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,0,0,rotDelta), Vec3(0,0,0)));					// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,-rotDelta,0,0), Vec3(0,0,0)));					// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,0,-rotDelta,0), Vec3(0,0,0)));					// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,0,0,-rotDelta), Vec3(0,0,0)));					// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,rotDelta,rotDelta,0), Vec3(0,0,0)));			// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,0,rotDelta,rotDelta), Vec3(0,0,0)));			// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,rotDelta,0,rotDelta), Vec3(0,0,0)));			// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,-rotDelta,rotDelta,0), Vec3(0,0,0)));			// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,0,-rotDelta,rotDelta), Vec3(0,0,0)));			// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,-rotDelta,0,rotDelta), Vec3(0,0,0)));			// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,rotDelta,-rotDelta,0), Vec3(0,0,0)));			// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,0,rotDelta,-rotDelta), Vec3(0,0,0)));			// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,rotDelta,0,-rotDelta), Vec3(0,0,0)));			// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,-rotDelta,-rotDelta,0), Vec3(0,0,0)));			// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,0,-rotDelta,-rotDelta), Vec3(0,0,0)));			// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,-rotDelta,0,-rotDelta), Vec3(0,0,0)));			// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,-rotDelta,-rotDelta,-rotDelta), Vec3(0,0,0)));	// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,-rotDelta,-rotDelta,rotDelta), Vec3(0,0,0)));	// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,-rotDelta,rotDelta,-rotDelta), Vec3(0,0,0)));	// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,-rotDelta,rotDelta,rotDelta), Vec3(0,0,0)));	// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,rotDelta,-rotDelta,-rotDelta), Vec3(0,0,0)));	// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,rotDelta,-rotDelta,rotDelta), Vec3(0,0,0)));	// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,rotDelta,rotDelta,-rotDelta), Vec3(0,0,0)));	// Assume constant motion
			lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast * SE3(Sophus::Quaterniond(1,rotDelta,rotDelta,rotDelta), Vec3(0,0,0)));		// Assume constant motion
		}

		if(!slast->poseValid || !sprelast->poseValid || !lastF->shell->poseValid)
		{
			lastF_2_fh_tries.clear();
			lastF_2_fh_tries.push_back(SE3());
		}
	}

	Vec3 flowVecs = Vec3(100, 100, 100);
	SE3 lastF_2_fh = SE3();
	AffLight aff_g2l = AffLight(0, 0);

	// As long as maxResForImmediateAccept is not reached, I'll continue through the options.
	// I'll keep track of the so-far best achieved residual for each level in achievedRes.
	// If on a coarse level, tracking is WORSE than achievedRes, we will not continue to save time.

	Vec5 achievedRes = Vec5::Constant(NAN);
	bool haveOneGood = false;
	int tryIterations = 0;
	// Iteration for all initialization options to determine the position of the new frame in relation to the previous one and optimize it with Levenberg-Marquardt
	for(unsigned int i = 0; i < lastF_2_fh_tries.size(); i++)
	{
		AffLight aff_g2l_this = aff_last_2_l;
		SE3 lastF_2_fh_this = lastF_2_fh_tries[i];
		bool trackingIsGood = coarseTracker->trackNewestCoarse(
				fh, lastF_2_fh_this, aff_g2l_this,
				pyrLevelsUsed - 1,
				achievedRes);	// In each level has to be at least as good as the last try
		tryIterations++;

		if(i != 0)
		{
			printf("RE-TRACK ATTEMPT %d with initOption %d and start-lvl %d (ab %f %f): %f %f %f %f %f -> %f %f %f %f %f \n",
					i,
					i, pyrLevelsUsed - 1,
					aff_g2l_this.a,aff_g2l_this.b,
					// Achieved residuals for all pyramid levels
					achievedRes[0],
					achievedRes[1],
					achievedRes[2],
					achievedRes[3],
					achievedRes[4],
					// Last residuals for all pyramid levels.
					coarseTracker->lastResiduals[0],
					coarseTracker->lastResiduals[1],
					coarseTracker->lastResiduals[2],
					coarseTracker->lastResiduals[3],
					coarseTracker->lastResiduals[4]);
		}

		// Do we have a new winner?
		if(trackingIsGood && std::isfinite((float)coarseTracker->lastResiduals[0]) && !(coarseTracker->lastResiduals[0] >=  achievedRes[0]))
		{
			//printf("take over. minRes %f -> %f!\n", achievedRes[0], coarseTracker->lastResiduals[0]);
			flowVecs = coarseTracker->lastFlowIndicators;
			aff_g2l = aff_g2l_this;
			lastF_2_fh = lastF_2_fh_this;
			haveOneGood = true;
		}

		// Take over achieved res (always)
		if(haveOneGood)
		{
			for(int i = 0; i < 5; i++)
			{
				if(!std::isfinite((float)achievedRes[i]) || achievedRes[i] > coarseTracker->lastResiduals[i])	// Take over if achievedRes is either bigger or NAN
					achievedRes[i] = coarseTracker->lastResiduals[i];
			}
		}

		// Stop here because the result is good enough
		if(haveOneGood &&  achievedRes[0] < lastCoarseRMSE[0] * setting_reTrackThreshold)
			break;
	}

	if(!haveOneGood)
	{
		printf("BIG ERROR! tracking failed entirely. Take predictred pose and hope we may somehow recover.\n");
		flowVecs = Vec3(0, 0, 0);
		aff_g2l = aff_last_2_l;
		lastF_2_fh = lastF_2_fh_tries[0];
	}

	lastCoarseRMSE = achievedRes;

	// For debug: Initialize lastF_2_fh with LiFCal

	if (usePosesLiFCal) {
		int lastF_id = lastF->shell->incoming_id;
		int fh_id = fh->shell->incoming_id;
		if (cameraPoses->hasPose(lastF_id) && cameraPoses->hasPose(fh_id)/* && lastF_id <= 150*/) {
			lastF_2_fh = cameraPoses->relativePose(lastF_id, fh_id);
			lastF_2_fh.translation() *= 0.001;
			bool trackingIsGood = coarseTracker->trackNewestCoarse(
				fh, lastF_2_fh, aff_g2l,
				pyrLevelsUsed - 1,
				achievedRes);	// In each level has to be at least as good as the last try
		}
	}

	// No lock required, as fh is not used anywhere yet
	fh->shell->camToTrackingRef = lastF_2_fh.inverse();
	fh->shell->trackingRef = lastF->shell;
	fh->shell->aff_g2l = aff_g2l;
	fh->shell->camToWorld = fh->shell->trackingRef->camToWorld * fh->shell->camToTrackingRef;

	if(coarseTracker->firstCoarseRMSE < 0)
		coarseTracker->firstCoarseRMSE = achievedRes[0];

	if(!setting_debugout_runquiet)
		printf("Coarse Tracker tracked ab = %f %f (exp %f). Res %f!\n", aff_g2l.a, aff_g2l.b, fh->ab_exposure, achievedRes[0]);

	if(setting_logStuff)
	{
		(*coarseTrackingLog) << std::setprecision(16)
						<< fh->shell->id << " "
						<< fh->shell->timestamp << " "
						<< fh->ab_exposure << " "
						<< fh->shell->camToWorld.log().transpose() << " "
						<< aff_g2l.a << " "
						<< aff_g2l.b << " "
						<< achievedRes[0] << " "
						<< tryIterations << "\n";
	}

	return Vec4(achievedRes[0], flowVecs[0], flowVecs[1], flowVecs[2]);
}


// Projects each point of each active keyframe into the current view and lists the status or success of the projection
void FullSystem::traceNewCoarse(FrameHessian* fh)
{
	boost::unique_lock<boost::mutex> lock(mapMutex);

	int trace_total = 0, trace_good = 0, trace_oob = 0, trace_out = 0, trace_skip = 0, trace_badcondition = 0, trace_uninitialized = 0;

	Mat33f K = Mat33f::Identity();
	K(0,0) = Hcalib.fxl();
	K(1,1) = Hcalib.fyl();
	K(0,2) = Hcalib.cxl();
	K(1,2) = Hcalib.cyl();

	for(FrameHessian* host : frameHessians)		// Go through all active keyframes
	{
		SE3 hostToNew = fh->PRE_worldToCam * host->PRE_camToWorld;

		Mat33f R = hostToNew.rotationMatrix().cast<float>();
		Vec3f t = hostToNew.translation().cast<float>();
		
		Mat33f KRKi = K * R * K.inverse();
		Vec3f Kt = K * t;

		Vec2f aff = AffLight::fromToVecExposure(host->ab_exposure, fh->ab_exposure, host->aff_g2l(), fh->aff_g2l()).cast<float>();

		for(ImmaturePoint* ph : host->immaturePoints)	// For all points of the keyframe
		{
			ph->traceOn(fh, R, t, KRKi, Kt, aff, &Hcalib, false);

			if(ph->lastTraceStatus == ImmaturePointStatus::IPS_GOOD) trace_good++;
			if(ph->lastTraceStatus == ImmaturePointStatus::IPS_BADCONDITION) trace_badcondition++;
			if(ph->lastTraceStatus == ImmaturePointStatus::IPS_OOB) trace_oob++;
			if(ph->lastTraceStatus == ImmaturePointStatus::IPS_OUTLIER) trace_out++;
			if(ph->lastTraceStatus == ImmaturePointStatus::IPS_SKIPPED) trace_skip++;
			if(ph->lastTraceStatus == ImmaturePointStatus::IPS_UNINITIALIZED) trace_uninitialized++;
			trace_total++;
		}
	}
//	printf("ADD: TRACE: %'d points. %'d (%.0f%%) good. %'d (%.0f%%) skip. %'d (%.0f%%) badcond. %'d (%.0f%%) oob. %'d (%.0f%%) out. %'d (%.0f%%) uninit.\n",
//			trace_total,
//			trace_good, 100*trace_good/(float)trace_total,
//			trace_skip, 100*trace_skip/(float)trace_total,
//			trace_badcondition, 100*trace_badcondition/(float)trace_total,
//			trace_oob, 100*trace_oob/(float)trace_total,
//			trace_out, 100*trace_out/(float)trace_total,
//			trace_uninitialized, 100*trace_uninitialized/(float)trace_total);
}


// For each immature point, optimize the inverse depth of the point and create a point Hessian from the immature point if it is activated
void FullSystem::activatePointsMT_Reductor(
		std::vector<PointHessian*>* optimized,
		std::vector<ImmaturePoint*>* toOptimize,
		int min, int max, Vec10* stats, int tid)
{
	ImmaturePointTemporaryResidual* tr = new ImmaturePointTemporaryResidual[frameHessians.size()];

	for(int k = min; k < max; k++)
	{
		(*optimized)[k] = optimizeImmaturePoint((*toOptimize)[k], 1, tr);
	}
	delete[] tr;
}


// Activate points in the new frame that are far enough away from already existing points
void FullSystem::activatePointsMT()
{
	// Adapt the threshold for the distance to other points to accept the current point according to the density of points
	if(ef->nPoints < setting_desiredPointDensity * 0.66)
		currentMinActDist -= 0.8;
	if(ef->nPoints < setting_desiredPointDensity * 0.8)
		currentMinActDist -= 0.5;
	else if(ef->nPoints < setting_desiredPointDensity * 0.9)
		currentMinActDist -= 0.2;
	else if(ef->nPoints < setting_desiredPointDensity)
		currentMinActDist -= 0.1;

	if(ef->nPoints > setting_desiredPointDensity * 1.5)
		currentMinActDist += 0.8;
	if(ef->nPoints > setting_desiredPointDensity * 1.3)
		currentMinActDist += 0.5;
	if(ef->nPoints > setting_desiredPointDensity * 1.15)
		currentMinActDist += 0.2;
	if(ef->nPoints > setting_desiredPointDensity)
		currentMinActDist += 0.1;

	if(currentMinActDist < 0) currentMinActDist = 0;
	if(currentMinActDist > 4) currentMinActDist = 4;

	if(!setting_debugout_runquiet)
		printf("SPARSITY:  MinActDist %f (need %d points, have %d points)!\n",
				currentMinActDist, (int)(setting_desiredPointDensity), ef->nPoints);

	FrameHessian* newestHs = frameHessians.back();

	// Make distance map
	coarseDistanceMap->makeK(&Hcalib);	// Create matrix K for all pyramid levels
	coarseDistanceMap->makeDistanceMap(frameHessians, newestHs);	// Assigns to each pixel a value corresponding to the distance to the nearest point projected in the new view

	//coarseTracker->debugPlotDistMap("distMap");

	std::vector<ImmaturePoint*> toOptimize; toOptimize.reserve(20000);

	for(FrameHessian* host : frameHessians)	// Go through all active frames to keep the points to be optimized
	{
		if(host == newestHs) continue;

		SE3 fhToNew = newestHs->PRE_worldToCam * host->PRE_camToWorld;
		Mat33f R = fhToNew.rotationMatrix().cast<float>();
		Vec3f t = fhToNew.translation().cast<float>();
		Mat33f KRKi = (coarseDistanceMap->K[1] * R * coarseDistanceMap->Ki[0]);
		Vec3f Kt = (coarseDistanceMap->K[1] * t);

		for(unsigned int i = 0; i < host->immaturePoints.size(); i += 1)
		{
			ImmaturePoint* ph = host->immaturePoints[i];
			ph->idxInImmaturePoints = i;

			// Delete points that have never been traced successfully, or that are outlier on the last trace
			if(!std::isfinite(ph->idepth_max) || ph->lastTraceStatus == IPS_OUTLIER)
			{
//				immature_invalid_deleted++;
				// Remove point
				delete ph;
				host->immaturePoints[i] = 0;
				continue;
			}

			// Can activate only if this is true
			bool canActivate = (ph->lastTraceStatus == IPS_GOOD
					|| ph->lastTraceStatus == IPS_SKIPPED
					|| ph->lastTraceStatus == IPS_BADCONDITION
					|| ph->lastTraceStatus == IPS_OOB)
							&& ph->lastTracePixelInterval < 8
							&& ph->quality > setting_minTraceQuality
							&& (ph->idepth_max + ph->idepth_min) > 0;

			// If I cannot activate the point, skip it. Maybe also delete it
			if(!canActivate)
			{
				// If point will be out afterward, delete it instead
				if(ph->host->flaggedForMarginalization || ph->lastTraceStatus == IPS_OOB)
				{
					delete ph;
					host->immaturePoints[i]=0;
				}
				continue;
			}

			float frac_part_dist;
			int u, v;
			if(setting_use_plenoptic_model)
			{
				float zc1 = 1 / (0.5f * (ph->idepth_max + ph->idepth_min));
				float bL1 = 1 / (coarseDistanceMap->fi[0] - (1 / zc1));
				float xc1 = (zc1 / bL1) * (ph->u - coarseDistanceMap->cx[0]) * coarseDistanceMap->sx[0];
				float yc1 = (zc1 / bL1) * (ph->v - coarseDistanceMap->cy[0]) * coarseDistanceMap->sx[0];

				Vec3f Xc2 = R * Vec3f(xc1, yc1, zc1) + t;

				float bL2 = 1 / (coarseDistanceMap->fi[1] - (1.0f / Xc2[2]));

				float xv2_p = (1 / Xc2[2]) * bL2 * Xc2[0] * coarseDistanceMap->sxi[0] + coarseDistanceMap->cx[0];
				float yv2_p = (1 / Xc2[2]) * bL2 * Xc2[1] * coarseDistanceMap->syi[0] + coarseDistanceMap->cy[0];
				float zv2_p = (bL2 - coarseDistanceMap->bL0[0]) * coarseDistanceMap->Bi[0];

				// Get the coordinates in the image in the pyramid level 1 and round to the nearest integer
				u = xv2_p * 0.5 + 0.5;
				v = yv2_p * 0.5 + 0.5;

				float ptpx = xv2_p * 0.5 * (0.5f * (ph->idepth_max + ph->idepth_min)) * Xc2[2];	// (xv2_p * 0.5) / drescale
				frac_part_dist = ptpx - floorf((float)(ptpx));
			}
			else
			{
				// See if we need to activate point due to distance map
				Vec3f ptp = KRKi * Vec3f(ph->u, ph->v, 1) + Kt * (0.5f * (ph->idepth_max + ph->idepth_min));
				// Round u and v to the nearest integer
				u = ptp[0] / ptp[2] + 0.5f;
				v = ptp[1] / ptp[2] + 0.5f;

				frac_part_dist = ptp[0] - floorf((float)(ptp[0]));
			}

			if((u > 0 && v > 0 && u < wG[1] && v < hG[1]))	// Point is in the image
			{
				float dist = coarseDistanceMap->fwdWarpedIDDistFinal[u + wG[1] * v] + frac_part_dist;

				if(dist >= currentMinActDist * ph->my_type)	// If the point is far enough to other points
				{
					coarseDistanceMap->addIntoDistFinal(u, v);
					toOptimize.push_back(ph);
				}
			}
			else	// Point is out of border
			{
				delete ph;
				host->immaturePoints[i] = 0;
			}
		}
	}

//	printf("ACTIVATE: %d. (del %d, notReady %d, marg %d, good %d, marg-skip %d)\n",
//			(int)toOptimize.size(), immature_deleted, immature_notReady, immature_needMarg, immature_want, immature_margskip);

	std::vector<PointHessian*> optimized; optimized.resize(toOptimize.size());

	// For each immature point, optimize the inverse depth of the point and create a point Hessian from the immature point if it is activated
	if(multiThreading)
		treadReduce.reduce(boost::bind(&FullSystem::activatePointsMT_Reductor, this, &optimized, &toOptimize, _1, _2, _3, _4), 0, toOptimize.size(), 50);

	else
		activatePointsMT_Reductor(&optimized, &toOptimize, 0, toOptimize.size(), 0, 0);

	// For all points, if the point is activated insert it and its residuals to the energy function
	for(unsigned k = 0; k < toOptimize.size(); k++)
	{
		PointHessian* newpoint = optimized[k];
		ImmaturePoint* ph = toOptimize[k];

		if(newpoint != 0 && newpoint != (PointHessian*)((long)(-1)))
		{
			newpoint->host->immaturePoints[ph->idxInImmaturePoints] = 0;
			newpoint->host->pointHessians.push_back(newpoint);
			ef->insertPoint(newpoint);
			for(PointFrameResidual* r : newpoint->residuals)
				ef->insertResidual(r);
			if(setting_use_depth_residual && newpoint->iDepthResidual != 0) ef->insertResidual(newpoint->iDepthResidual);
			assert(newpoint->efPoint != 0);
			delete ph;
		}
		else if(newpoint == (PointHessian*)((long)(-1)) || ph->lastTraceStatus == IPS_OOB)
		{
			delete ph;
			ph->host->immaturePoints[ph->idxInImmaturePoints] = 0;
		}
		else
		{
			assert(newpoint == 0 || newpoint == (PointHessian*)((long)(-1)));
		}
	}

	// Remove the 0 values of the immature points in all keyframes while preventing gaps by placing the last element at the position of the removed element
	for(FrameHessian* host : frameHessians)
	{
		for(int i = 0; i < (int)host->immaturePoints.size(); i++)
		{
			if(host->immaturePoints[i] == 0)
			{
				host->immaturePoints[i] = host->immaturePoints.back();
				host->immaturePoints.pop_back();
				i--;
			}
		}
	}
}


void FullSystem::activatePointsOldFirst()
{
	assert(false);
}


// We linearize a point before removing it so that its information can be frozen into the Hessian and preserved through marginalization instead of being lost
void FullSystem::flagPointsForRemoval()
{
	assert(EFIndicesValid);

	std::vector<FrameHessian*> fhsToKeepPoints;
	std::vector<FrameHessian*> fhsToMargPoints;

	// Check the frames to be marginalized and those that do not have to be marginalized
	{
		// Keyframes to keep
		for(int i = ((int)frameHessians.size()) - 1; i >= 0 && i >= ((int)frameHessians.size()); i--)
			if(!frameHessians[i]->flaggedForMarginalization) fhsToKeepPoints.push_back(frameHessians[i]);

		// Keyframes to marginalize
		for(int i = 0; i < (int)frameHessians.size(); i++)
			if(frameHessians[i]->flaggedForMarginalization) fhsToMargPoints.push_back(frameHessians[i]);
	}

	int flag_oob = 0, flag_in = 0, flag_inin = 0, flag_nores = 0;

	for(FrameHessian* host : frameHessians)	// Go through all active keyframes
	{
		for(unsigned int i = 0; i < host->pointHessians.size(); i++)
		{
			PointHessian* ph = host->pointHessians[i];
			if(ph == 0) continue;

			// Outlier points
			if(ph->idepth_scaled < 0 || ph->residuals.size() == 0)
			{
				host->pointHessiansOut.push_back(ph);
				ph->efPoint->stateFlag = EFPointStatus::PS_DROP;
				host->pointHessians[i] = 0;
				flag_nores++;
			}
			else if(ph->isOOB(fhsToKeepPoints, fhsToMargPoints) || host->flaggedForMarginalization)
			{
				flag_oob++;
				if(ph->isInlierNew())
				{
					flag_in++;
					int ngoodRes = 0;
					for(PointFrameResidual* r : ph->residuals)
					{
						r->resetOOB();
						r->linearize(&Hcalib);	// Set the Jacobian for the residual
						r->efResidual->isLinearized = false;
						r->applyRes(true);
						if(r->efResidual->isActive())
						{
							r->efResidual->fixLinearizationF(ef);
							ngoodRes++;
						}
					}

					if (setting_use_depth_residual && ph->iDepthResidual != 0) {
						PointFrameResidual* rid = ph->iDepthResidual;
						rid->resetOOB();
						rid->linearizeiDepthResidual(&Hcalib);	// Set the Jacobian for the residual
						rid->efResidual->isLinearized = false;
						rid->applyRes(true);
						if(rid->efResidual->isActive())
						{
							rid->efResidual->fixLinearizationF(ef);
							ngoodRes++;
						}
					}

					if(ph->idepth_hessian > setting_minIdepthH_marg)
					{
						flag_inin++;
						ph->efPoint->stateFlag = EFPointStatus::PS_MARGINALIZE;
						host->pointHessiansMarginalized.push_back(ph);
					}
					else
					{
						ph->efPoint->stateFlag = EFPointStatus::PS_DROP;
						host->pointHessiansOut.push_back(ph);
					}
				}
				else
				{
					host->pointHessiansOut.push_back(ph);
					ph->efPoint->stateFlag = EFPointStatus::PS_DROP;

					//printf("drop point in frame %d (%d goodRes, %d activeRes)\n", ph->host->idx, ph->numGoodResiduals, (int)ph->residuals.size());
				}

				host->pointHessians[i] = 0;
			}
		}

		// Remove holes in the vector
		for(int i = 0; i < (int)host->pointHessians.size(); i++)
		{
			if(host->pointHessians[i] == 0)
			{
				host->pointHessians[i] = host->pointHessians.back();
				host->pointHessians.pop_back();
				i--;
			}
		}
	}
}


void FullSystem::addActiveFrame(ImageAndExposure* image, int id)
{
	if(isLost) return;
	boost::unique_lock<boost::mutex> lock(trackMutex);

	// Add into allFrameHistory
	FrameHessian* fh = new FrameHessian();
	FrameShell* shell = new FrameShell();
	shell->camToWorld = SE3(); 		// No lock required, as fh is not used anywhere yet
	shell->aff_g2l = AffLight(0, 0);
	shell->marginalizedAt = shell->id = allFrameHistory.size();
	shell->timestamp = image->timestamp;
	shell->incoming_id = id;
	fh->shell = shell;
	allFrameHistory.push_back(shell);

	// Make images / derivatives etc.
	fh->ab_exposure = image->exposure_time;
	fh->makeImages(image->image, image->imageDepth, image->imageDepthVariance, image->imageRGB, &Hcalib);	// Create images for each pyramid level and their associated gradient

	if(!initialized)
	{
		// use initializer!
		if(coarseInitializer->frameID < 0)	// First frame set. fh is kept by coarseInitializer
		{
			coarseInitializer->setFirst(&Hcalib, fh);	// Find points in all pyramid levels and initialize the points (idepth, energy, hessian etc.) and find nearest neighbors
		}
		else if(setting_initialize_with_depth_map)
		{
			// Sub-select points and initialize new frame
			initializeFromInitializer(fh);	// Initialize the previous points in the new frame
			lock.unlock();
			deliverTrackedFrame(fh, true);	// Need a keyframe
		}
		else if(coarseInitializer->trackFrame(fh, outputWrapper))	// If SNAPPED and we are some frames after snapp occured
		{
			// Sub-select points and initialize new frame
			initializeFromInitializer(fh);	// Initialize the previous points in the new frame
			lock.unlock();
			deliverTrackedFrame(fh, true);	// Need a keyframe
		}
		else
		{
			// If still initializing
			fh->shell->poseValid = false;
			delete fh;
		}

		return;
	}
	else	// Do front-end operation
	{
		// SWAP tracking reference?
		if(coarseTracker_forNewKF->refFrameID > coarseTracker->refFrameID)
		{
			boost::unique_lock<boost::mutex> crlock(coarseTrackerSwapMutex);
			CoarseTracker* tmp = coarseTracker; coarseTracker=coarseTracker_forNewKF; coarseTracker_forNewKF=tmp;
		}

		// Frame tracking
		Vec4 tres = trackNewCoarse(fh);
		if(!std::isfinite((double)tres[0]) || !std::isfinite((double)tres[1]) || !std::isfinite((double)tres[2]) || !std::isfinite((double)tres[3]))
		{
			printf("Initial Tracking failed: LOST!\n");
			isLost = true;
			return;
		}

		bool needToMakeKF = false;
		// If the value of setting_keyframesPerSecond is different from 0, the number of keyframes per second is fixed, otherwise it is variable
		if(setting_keyframesPerSecond > 0)
		{
			needToMakeKF = allFrameHistory.size() == 1 ||
					(fh->shell->timestamp - allKeyFramesHistory.back()->timestamp) > 0.95f/setting_keyframesPerSecond;
		}
		else
		{
			Vec2 refToFh = AffLight::fromToVecExposure(coarseTracker->lastRef->ab_exposure, fh->ab_exposure,
					coarseTracker->lastRef_aff_g2l, fh->shell->aff_g2l);

			// Calculate criteria to know if a new keyframe should be created
			// BRIGHTNESS CHECK
			needToMakeKF = allFrameHistory.size()== 1 ||
					setting_kfGlobalWeight*setting_maxShiftWeightT *  sqrtf((double)tres[1]) / (wG[0]+hG[0]) +	// Criteria 2 in Keyframe Creation, only translation, mean square optical flow (calculated in calcRes)
					setting_kfGlobalWeight*setting_maxShiftWeightR *  sqrtf((double)tres[2]) / (wG[0]+hG[0]) +	// Only Rotation but is 0 (calculated in calcRes)
					setting_kfGlobalWeight*setting_maxShiftWeightRT * sqrtf((double)tres[3]) / (wG[0]+hG[0]) +	// Criteria 1 in Keyframe Creation, translation and rotation, mean flow without rotation (calculated in calcRes)
					setting_kfGlobalWeight*setting_maxAffineWeight * fabs(logf((float)refToFh[0])) > 1 ||		// Criteria 3 in Keyframe Creation, relative brightness factor between two frames (calculated in calcRes)
					2 * coarseTracker->firstCoarseRMSE < tres[0];
		}

		for(IOWrap::Output3DWrapper* ow : outputWrapper)
			ow->publishCamPose(fh->shell, &Hcalib);

		lock.unlock();
		deliverTrackedFrame(fh, needToMakeKF);	// Prepare information for the function mappingLoop to make a new keyframe or not
		return;
	}
}


// Prepare information for the function mappingLoop to make a new keyframe or not
void FullSystem::deliverTrackedFrame(FrameHessian* fh, bool needKF)
{
	if(linearizeOperation)	// Play at a specific speed
	{
		// Show image by image
		if(goStepByStep && lastRefStopID != coarseTracker->refFrameID)
		{
			MinimalImageF3 img(wG[0], hG[0], fh->dI);
			IOWrap::displayImage("frameToTrack", &img);
			while(true)
			{
				char k=IOWrap::waitKey(0);
				if(k==' ') break;
				handleKey( k );
			}
			lastRefStopID = coarseTracker->refFrameID;
		}
		else handleKey( IOWrap::waitKey(1) );

		if(needKF) makeKeyFrame(fh);
		else makeNonKeyFrame(fh);
	}
	else	// Play as fast as possible
	{
		boost::unique_lock<boost::mutex> lock(trackMapSyncMutex);
		unmappedTrackedFrames.push_back(fh);	// This is used in mappingLoop
		if(needKF) needNewKFAfter = fh->shell->trackingRef->id;	// This specifies in mappingLoop if a new keyframe is needed
		trackedFrameSignal.notify_all();

		while(coarseTracker_forNewKF->refFrameID == -1 && coarseTracker->refFrameID == -1)
		{
			mappedFrameSignal.wait(lock);
		}

		lock.unlock();
	}
}


// Map the new view to a keyframe or non-keyframe. This function runs in a thread
void FullSystem::mappingLoop()
{
	boost::unique_lock<boost::mutex> lock(trackMapSyncMutex);

	while(runMapping)
	{
		while(unmappedTrackedFrames.size() == 0)
		{
			trackedFrameSignal.wait(lock);
			if(!runMapping) return;
		}

		// Remove the older frame from the list and store it in a FrameHessian structure
		FrameHessian* fh = unmappedTrackedFrames.front();	// unmappedTrackedFrames contains all the new incoming frames
		unmappedTrackedFrames.pop_front();

		// Guaranteed to make a KF for the very first two tracked frames
		if(allKeyFramesHistory.size() <= 2)
		{
			lock.unlock();
			makeKeyFrame(fh);
			lock.lock();
			mappedFrameSignal.notify_all();
			continue;
		}

		if(unmappedTrackedFrames.size() > 3)
			needToKetchupMapping = true;

		if(unmappedTrackedFrames.size() > 0) // If there are other frames to track (other than the current frame), do that first
		{
			lock.unlock();
			makeNonKeyFrame(fh);
			lock.lock();

			if(needToKetchupMapping && unmappedTrackedFrames.size() > 0)
			{
				FrameHessian* fh = unmappedTrackedFrames.front();
				unmappedTrackedFrames.pop_front();
				{
					boost::unique_lock<boost::mutex> crlock(shellPoseMutex);
					assert(fh->shell->trackingRef != 0);
					fh->shell->camToWorld = fh->shell->trackingRef->camToWorld * fh->shell->camToTrackingRef;
					fh->setEvalPT_scaled(fh->shell->camToWorld.inverse(),fh->shell->aff_g2l);
				}
				delete fh;
			}
		}
		else	// If there is only the current frame
		{
			if(setting_realTimeMaxKF || needNewKFAfter >= frameHessians.back()->shell->id)	// If we take as many keyframes as possible or a new keyframe is needed
			{
				lock.unlock();
				makeKeyFrame(fh);
				needToKetchupMapping = false;
				lock.lock();
			}
			else
			{
				lock.unlock();
				makeNonKeyFrame(fh);
				lock.lock();
			}
		}
		mappedFrameSignal.notify_all();
	}
	printf("MAPPING FINISHED!\n");
}


void FullSystem::blockUntilMappingIsFinished()
{
	boost::unique_lock<boost::mutex> lock(trackMapSyncMutex);
	runMapping = false;
	trackedFrameSignal.notify_all();
	lock.unlock();

	mappingThread.join();

}


void FullSystem::makeNonKeyFrame( FrameHessian* fh)
{
	// Needs to be set by mapping thread. no lock required since we are in mapping thread
	{
		boost::unique_lock<boost::mutex> crlock(shellPoseMutex);
		assert(fh->shell->trackingRef != 0);
		fh->shell->camToWorld = fh->shell->trackingRef->camToWorld * fh->shell->camToTrackingRef;
		fh->setEvalPT_scaled(fh->shell->camToWorld.inverse(),fh->shell->aff_g2l);
	}

	traceNewCoarse(fh);
	delete fh;
}


void FullSystem::makeKeyFrame(FrameHessian* fh)
{
	// Needs to be set by mapping thread
	{
		boost::unique_lock<boost::mutex> crlock(shellPoseMutex);
		assert(fh->shell->trackingRef != 0);
		fh->shell->camToWorld = fh->shell->trackingRef->camToWorld * fh->shell->camToTrackingRef;
		fh->setEvalPT_scaled(fh->shell->camToWorld.inverse(), fh->shell->aff_g2l);
	}

	traceNewCoarse(fh);	// Set status of the projection of points from the keyframes to the current frame and set new minimal and maximal depth values for the points

	boost::unique_lock<boost::mutex> lock(mapMutex);

	// =========================== Flag Frames to be Marginalized =========================
	// Flag frames to be marginalized according to the marginalization criteria
	flagFramesForMarginalization();

	// =========================== Add New Frame to Hessian Struct =========================
	fh->idx = frameHessians.size();
	frameHessians.push_back(fh);
	fh->frameID = allKeyFramesHistory.size();
	allKeyFramesHistory.push_back(fh->shell);
	ef->insertFrame(fh, &Hcalib);

	setPrecalcValues();

	// =========================== Add new residuals for old points =========================
	int numFwdResAdde = 0;
	for(FrameHessian* fh1 : frameHessians)	// Go through all active frames
	{
		if(fh1 == fh) continue;

		for(PointHessian* ph : fh1->pointHessians)	// Go through all points
		{
			PointFrameResidual* r = new PointFrameResidual(ph, fh1, fh);
			r->setState(ResState::IN);
			ph->residuals.push_back(r);
			ef->insertResidual(r);
			ph->lastResiduals[1] = ph->lastResiduals[0];
			ph->lastResiduals[0] = std::pair<PointFrameResidual*, ResState>(r, ResState::IN);
			numFwdResAdde += 1;
		}
	}

	// =========================== Activate Points (& flag for marginalization) =========================
	activatePointsMT();	// Activate points in the new frame that are far enough away from already existing points and add them and their residuals to the energy function

	ef->makeIDX();	// Gives index for frames as well as host and target frames for residuals

	// =========================== OPTIMIZE ALL =========================
	fh->frameEnergyTH = frameHessians.back()->frameEnergyTH;
	float rmse = optimize(setting_maxOptIterations, fh);

	// =========================== Figure Out if INITIALIZATION FAILED =========================
	if(allKeyFramesHistory.size() <= 4)
	{
		if(allKeyFramesHistory.size() == 2 && rmse > 20 * benchmark_initializerSlackFactor)
		{
			printf("I THINK INITIALIZATION FAILED! Resetting.\n");
			initFailed = true;
		}
		if(allKeyFramesHistory.size() == 3 && rmse > 13 * benchmark_initializerSlackFactor)
		{
			printf("I THINK INITIALIZATION FAILED! Resetting.\n");
			initFailed = true;
		}
		if(allKeyFramesHistory.size() == 4 && rmse > 9 * benchmark_initializerSlackFactor)
		{
			printf("I THINK INITIALIZATION FAILED! Resetting.\n");
			initFailed = true;
		}
	}

	if(isLost) return;

	// =========================== REMOVE OUTLIER =========================
	removeOutliers();	// Removes points that have no residuals and are therefore outliers

	{
		boost::unique_lock<boost::mutex> crlock(coarseTrackerSwapMutex);
		coarseTracker_forNewKF->makeK(&Hcalib);	// Set the camera parameters for all pyramid levels for the new keyframe
		coarseTracker_forNewKF->setCoarseTrackingRef(frameHessians);	// Set depth data of the last frame in the coarse tracker

		coarseTracker_forNewKF->debugPlotIDepthMap(&minIdJetVisTracker, &maxIdJetVisTracker, outputWrapper);	// Generate depth map with colors
		coarseTracker_forNewKF->debugPlotIDepthMapFloat(outputWrapper);
	}

	debugPlot("post Optimize");

	// =========================== (Activate-)Marginalize Points =========================
	flagPointsForRemoval();	// Mark the points to be marginalized
	ef->dropPointsF();		// Removes points to be marginalized
	getNullspaces(
			ef->lastNullspaces_pose,
			ef->lastNullspaces_scale,
			ef->lastNullspaces_affA,
			ef->lastNullspaces_affB);
	ef->marginalizePointsF();	// Marginalize points and calculate new matrices for the optimization

	// =========================== Add new Immature points & new residuals =========================
	makeNewTraces(fh);	// Select new immature points in the new frame

	for(IOWrap::Output3DWrapper* ow : outputWrapper)
	{
		ow->publishGraph(ef->connectivityMap);
		ow->publishKeyframes(frameHessians, false, &Hcalib);
	}

	// =========================== Marginalize Frames =========================
	for(unsigned int i = 0; i < frameHessians.size(); i++)
		if(frameHessians[i]->flaggedForMarginalization)
			{marginalizeFrame(frameHessians[i]); i = 0;}

	printLogLine();
	//printEigenValLine();

	if (settings_use_auto_balancing_residual_weight) updateiDepthResidualWeightFactor();
}


// Sub-select points and initialize new frame
void FullSystem::initializeFromInitializer(FrameHessian* newFrame)
{
	boost::unique_lock<boost::mutex> lock(mapMutex);

	// Add first frame
	FrameHessian* firstFrame = coarseInitializer->firstFrame;
	firstFrame->idx = frameHessians.size();
	frameHessians.push_back(firstFrame);
	firstFrame->frameID = allKeyFramesHistory.size();
	allKeyFramesHistory.push_back(firstFrame->shell);
	ef->insertFrame(firstFrame, &Hcalib);
	setPrecalcValues();

	firstFrame->pointHessians.reserve(wG[0] * hG[0] * 0.2f);
	firstFrame->pointHessiansMarginalized.reserve(wG[0] * hG[0] * 0.2f);
	firstFrame->pointHessiansOut.reserve(wG[0] * hG[0] * 0.2f);

	float sumID = 1e-5, numID = 1e-5;
	for(int i = 0; i < coarseInitializer->numPoints[0]; i++)
	{
		sumID += coarseInitializer->points[0][i].iR;	// Depth from the original image size (pyramid level 0)
		numID++;
	}
	float rescaleFactor = 1 / (sumID / numID);	// Scale factor for the 3D scene. Rescale to compensate the size to have a mean of 1 for the depth
	if(setting_initialize_with_depth_map) rescaleFactor = 1;

	// Randomly sub-select the points I need
	float keepPercentage = setting_desiredPointDensity / coarseInitializer->numPoints[0];

	if(!setting_debugout_runquiet)
		printf("Initialization: keep %.1f%% (need %d, have %d)!\n", 100*keepPercentage,
				(int)(setting_desiredPointDensity), coarseInitializer->numPoints[0] );

	// Take the same points as for the first initialization
	for(int i = 0; i < coarseInitializer->numPoints[0]; i++)
	{
		if(rand() / (float)RAND_MAX > keepPercentage) continue;

		Pnt* point = coarseInitializer->points[0] + i;
		ImmaturePoint* pt = new ImmaturePoint(point->u + 0.5f, point->v + 0.5f, firstFrame, point->my_type, point->has_depth_available, point->has_depth_selected, &Hcalib);

		if(!std::isfinite(pt->energyTH)) { delete pt; continue; }

		int idx = pt->u + pt->v * wG[0];	// Get the position of the pixel in the image
		if(setting_initialize_with_depth_map && newFrame->dIpDepth[0][idx][0] > 0.0) pt->idepth_max = pt->idepth_min = newFrame->dIpDepth[0][idx][0];
		else if (setting_initialize_with_depth_map) pt->idepth_max = pt->idepth_min = 0.0001;
		else pt->idepth_max = pt->idepth_min = 1;
		PointHessian* ph = new PointHessian(pt, &Hcalib);
		delete pt;
		if(!std::isfinite(ph->energyTH)) {delete ph; continue;}

		ph->setIdepthScaled(point->iR * rescaleFactor);
		ph->setIdepthZero(ph->idepth);
		ph->hasDepthPrior = true;
		ph->setPointStatus(PointHessian::ACTIVE);

		firstFrame->pointHessians.push_back(ph);
		ef->insertPoint(ph);
	}

	SE3 firstToNew = coarseInitializer->thisToNext;	// For debug: Initialize firstToNew with LiFCal
	if (usePosesLiFCal) {
		int firstFrame_id = firstFrame->shell->incoming_id;
		int newFrame_id = newFrame->shell->incoming_id;
		if (cameraPoses->hasPose(firstFrame_id) && cameraPoses->hasPose(newFrame_id)/* && firstFrame_id <= 150*/) {
			firstToNew = cameraPoses->relativePose(firstFrame_id, newFrame_id);
			firstToNew.translation() *= 0.001;
		}
	}
	firstToNew.translation() /= rescaleFactor;

	// Really no lock required, as we are initializing
	{
		boost::unique_lock<boost::mutex> crlock(shellPoseMutex);
		firstFrame->shell->camToWorld = SE3();
		firstFrame->shell->aff_g2l = AffLight(0, 0);
		firstFrame->setEvalPT_scaled(firstFrame->shell->camToWorld.inverse(), firstFrame->shell->aff_g2l);
		firstFrame->shell->trackingRef = 0;
		firstFrame->shell->camToTrackingRef = SE3();

		newFrame->shell->camToWorld = firstToNew.inverse();
		newFrame->shell->aff_g2l = AffLight(0, 0);
		newFrame->setEvalPT_scaled(newFrame->shell->camToWorld.inverse(), newFrame->shell->aff_g2l);
		newFrame->shell->trackingRef = firstFrame->shell;
		newFrame->shell->camToTrackingRef = firstToNew.inverse();
	}

	if (setting_use_depth_residual)
		for(FrameHessian* fh : frameHessians)
		{
			for(PointHessian* ph : fh->pointHessians)
			{
				if (ph->has_depth_selected)
				{
					PointFrameResidual* rid = new PointFrameResidual(ph, fh, fh);
					rid->setState(ResState::IN);
					ph->iDepthResidual = rid;
					ef->insertResidual(rid);
				}
			}
		}

	initialized = true;
	printf("INITIALIZE FROM INITIALIZER (%d pts)!\n", (int)firstFrame->pointHessians.size());
}


// Select new immature points in the new frame
void FullSystem::makeNewTraces(FrameHessian* newFrame)
{
	pixelSelector->allowFast = true;
	//int numPointsTotal = makePixelStatus(newFrame->dI, selectionMap, wG[0], hG[0], setting_desiredDensity);

	// Select points in the new frame and return the number of selected points
	int numPointsTotal = pixelSelector->makeMaps(newFrame, selectionMap, selectionMapidepthAvailable, selectionMapidepthSelected, setting_desiredImmatureDensity);

	newFrame->pointHessians.reserve(numPointsTotal * 1.2f);
	newFrame->pointHessiansMarginalized.reserve(numPointsTotal * 1.2f);
	newFrame->pointHessiansOut.reserve(numPointsTotal * 1.2f);

	for(int y = patternPadding + 1; y < hG[0] - patternPadding - 2; y++)
	for(int x = patternPadding + 1; x < wG[0] - patternPadding - 2; x++)
	{
		int i = x + y * wG[0];
		if(selectionMap[i] == 0) continue;

		ImmaturePoint* impt = new ImmaturePoint(x, y, newFrame, selectionMap[i],selectionMapidepthAvailable[i], selectionMapidepthSelected[i], &Hcalib);
		if(!std::isfinite(impt->energyTH)) delete impt;
		else newFrame->immaturePoints.push_back(impt);
	}
	//printf("MADE %d IMMATURE POINTS!\n", (int)newFrame->immaturePoints.size());
}


void FullSystem::setPrecalcValues()
{
	for(FrameHessian* fh : frameHessians)
	{
		fh->targetPrecalc.resize(frameHessians.size());
		for(unsigned int i = 0; i < frameHessians.size(); i++)
			fh->targetPrecalc[i].set(fh, frameHessians[i], &Hcalib);	// Set transformations between host (fh) and target (all other keyframes)
	}

	ef->setDeltaF(&Hcalib);
}


void FullSystem::printLogLine()
{
	if(frameHessians.size() == 0) return;

	if(!setting_debugout_runquiet)
		printf("LOG %d: %.3f fine. Res: %d A, %d L, %d M; (%'d / %'d) forceDrop. a=%f, b=%f. Window %d (%d)\n",
				allKeyFramesHistory.back()->id,
				statistics_lastFineTrackRMSE,
				ef->resInA,
				ef->resInL,
				ef->resInM,
				(int)statistics_numForceDroppedResFwd,
				(int)statistics_numForceDroppedResBwd,
				allKeyFramesHistory.back()->aff_g2l.a,
				allKeyFramesHistory.back()->aff_g2l.b,
				frameHessians.back()->shell->id - frameHessians.front()->shell->id,
				(int)frameHessians.size());

	if(!setting_logStuff) return;

	if(numsLog != 0)
	{
		(*numsLog) << allKeyFramesHistory.back()->id << " "  <<
				statistics_lastFineTrackRMSE << " "  <<
				(int)statistics_numCreatedPoints << " "  <<
				(int)statistics_numActivatedPoints << " "  <<
				(int)statistics_numDroppedPoints << " "  <<
				(int)statistics_lastNumOptIts << " "  <<
				ef->resInA << " "  <<
				ef->resInL << " "  <<
				ef->resInM << " "  <<
				statistics_numMargResFwd << " "  <<
				statistics_numMargResBwd << " "  <<
				statistics_numForceDroppedResFwd << " "  <<
				statistics_numForceDroppedResBwd << " "  <<
				frameHessians.back()->aff_g2l().a << " "  <<
				frameHessians.back()->aff_g2l().b << " "  <<
				frameHessians.back()->shell->id - frameHessians.front()->shell->id << " "  <<
				(int)frameHessians.size() << " "  << "\n";
		numsLog->flush();
	}
}


void FullSystem::printEigenValLine()
{
	if(!setting_logStuff) return;
	if(ef->lastHS.rows() < 12) return;

	MatXX Hp = ef->lastHS.bottomRightCorner(ef->lastHS.cols()-CPARS,ef->lastHS.cols()-CPARS);
	MatXX Ha = ef->lastHS.bottomRightCorner(ef->lastHS.cols()-CPARS,ef->lastHS.cols()-CPARS);
	int n = Hp.cols()/8;
	assert(Hp.cols()%8==0);

	// sub-select
	for(int i=0;i<n;i++)
	{
		MatXX tmp6 = Hp.block(i*8,0,6,n*8);
		Hp.block(i*6,0,6,n*8) = tmp6;

		MatXX tmp2 = Ha.block(i*8+6,0,2,n*8);
		Ha.block(i*2,0,2,n*8) = tmp2;
	}
	for(int i=0;i<n;i++)
	{
		MatXX tmp6 = Hp.block(0,i*8,n*8,6);
		Hp.block(0,i*6,n*8,6) = tmp6;

		MatXX tmp2 = Ha.block(0,i*8+6,n*8,2);
		Ha.block(0,i*2,n*8,2) = tmp2;
	}

	VecX eigenvaluesAll = ef->lastHS.eigenvalues().real();
	VecX eigenP = Hp.topLeftCorner(n*6,n*6).eigenvalues().real();
	VecX eigenA = Ha.topLeftCorner(n*2,n*2).eigenvalues().real();
	VecX diagonal = ef->lastHS.diagonal();

	std::sort(eigenvaluesAll.data(), eigenvaluesAll.data()+eigenvaluesAll.size());
	std::sort(eigenP.data(), eigenP.data()+eigenP.size());
	std::sort(eigenA.data(), eigenA.data()+eigenA.size());

	int nz = std::max(100,setting_maxFrames*10);

	if(eigenAllLog != 0)
	{
		VecX ea = VecX::Zero(nz); ea.head(eigenvaluesAll.size()) = eigenvaluesAll;
		(*eigenAllLog) << allKeyFramesHistory.back()->id << " " <<  ea.transpose() << "\n";
		eigenAllLog->flush();
	}
	if(eigenALog != 0)
	{
		VecX ea = VecX::Zero(nz); ea.head(eigenA.size()) = eigenA;
		(*eigenALog) << allKeyFramesHistory.back()->id << " " <<  ea.transpose() << "\n";
		eigenALog->flush();
	}
	if(eigenPLog != 0)
	{
		VecX ea = VecX::Zero(nz); ea.head(eigenP.size()) = eigenP;
		(*eigenPLog) << allKeyFramesHistory.back()->id << " " <<  ea.transpose() << "\n";
		eigenPLog->flush();
	}

	if(DiagonalLog != 0)
	{
		VecX ea = VecX::Zero(nz); ea.head(diagonal.size()) = diagonal;
		(*DiagonalLog) << allKeyFramesHistory.back()->id << " " <<  ea.transpose() << "\n";
		DiagonalLog->flush();
	}

	if(variancesLog != 0)
	{
		VecX ea = VecX::Zero(nz); ea.head(diagonal.size()) = ef->lastHS.inverse().diagonal();
		(*variancesLog) << allKeyFramesHistory.back()->id << " " <<  ea.transpose() << "\n";
		variancesLog->flush();
	}

	std::vector<VecX> &nsp = ef->lastNullspaces_forLogging;
	(*nullspacesLog) << allKeyFramesHistory.back()->id << " ";
	for(unsigned int i=0;i<nsp.size();i++)
		(*nullspacesLog) << nsp[i].dot(ef->lastHS * nsp[i]) << " " << nsp[i].dot(ef->lastbS) << " " ;
	(*nullspacesLog) << "\n";
	nullspacesLog->flush();
}


void FullSystem::printFrameLifetimes()
{
	if(!setting_logStuff) return;

	boost::unique_lock<boost::mutex> lock(trackMutex);

	std::ofstream* lg = new std::ofstream();
	lg->open("logs/lifetimeLog.txt", std::ios::trunc | std::ios::out);
	lg->precision(15);

	for(FrameShell* s : allFrameHistory)
	{
		(*lg) << s->id
			<< " " << s->marginalizedAt
			<< " " << s->statistics_goodResOnThis
			<< " " << s->statistics_outlierResOnThis
			<< " " << s->movedByOpt;

		(*lg) << "\n";
	}

	lg->close();
	delete lg;
}


void FullSystem::printEvalLine()
{
	return;
}

}
