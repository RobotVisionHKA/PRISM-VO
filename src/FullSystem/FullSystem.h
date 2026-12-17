/**
* @brief Declaration of the class FullSystem.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file FullSystem.h
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#pragma once
#define MAX_ACTIVE_FRAMES 100

#include <deque>
#include "util/NumType.h"
#include "util/globalCalib.h"
#include "vector"
 
#include <iostream>
#include <fstream>
#include "util/NumType.h"
#include "FullSystem/Residuals.h"
#include "FullSystem/HessianBlocks.h"
#include "util/FrameShell.h"
#include "util/IndexThreadReduce.h"
#include "OptimizationBackend/EnergyFunctional.h"
#include "FullSystem/PixelSelector2.h"

#include <math.h>

namespace prism_vo
{
namespace IOWrap
{
class Output3DWrapper;
}

class PixelSelector;
class PCSyntheticPoint;
class CoarseTracker;
class CameraPoses;
struct FrameHessian;
struct PointHessian;
class CoarseInitializer;
struct ImmaturePointTemporaryResidual;
class ImageAndExposure;
class CoarseDistanceMap;

class EnergyFunctional;


struct DebugResidual
{
	int id;	// Point ID generated with the pointer
	int hostID;	// ID of the host image
	int targetID;	// ID of the target image
	// Point coordinates
	float u;
	float v;
	double r;	// Residual
	float hw;	// Huber weight
	float w;	// Weight
};


template<typename T> inline void deleteOut(std::vector<T*> &v, const int i)
{
	delete v[i];
	v[i] = v.back();
	v.pop_back();
}


template<typename T> inline void deleteOutPt(std::vector<T*> &v, const T* i)
{
	delete i;

	for(unsigned int k=0;k<v.size();k++)
		if(v[k] == i)
		{
			v[k] = v.back();
			v.pop_back();
		}
}


template<typename T> inline void deleteOutOrder(std::vector<T*> &v, const int i)
{
	delete v[i];
	for(unsigned int k=i+1; k<v.size();k++)
		v[k-1] = v[k];
	v.pop_back();
}


template<typename T> inline void deleteOutOrder(std::vector<T*> &v, const T* element)
{
	int i=-1;
	for(unsigned int k=0; k<v.size();k++)
	{
		if(v[k] == element)
		{
			i=k;
			break;
		}
	}
	assert(i!=-1);

	for(unsigned int k=i+1; k<v.size();k++)
		v[k-1] = v[k];
	v.pop_back();

	delete element;
}


inline bool eigenTestNan(const MatXX &m, std::string msg)
{
	bool foundNan = false;
	for(int y=0;y<m.rows();y++)
		for(int x=0;x<m.cols();x++)
		{
			if(!std::isfinite((double)m(y,x))) foundNan = true;
		}

	if(foundNan)
	{
		printf("NAN in %s:\n",msg.c_str());
		std::cout << m << "\n\n";
	}

	return foundNan;
}


class FullSystem {
public:
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW
	FullSystem();
	virtual ~FullSystem();

	// Adds a new frame, and creates point & residual structs
	void addActiveFrame(ImageAndExposure* image, int id);

	// Marginalizes a frame. drops / marginalizes points & residuals
	void marginalizeFrame(FrameHessian* frame);
	void blockUntilMappingIsFinished();

	float optimize(int mnumOptIts, FrameHessian* fh, bool plot=false);

	void printResult(std::string file, bool onlyKeyframes=false);
	void saveDepthWeightFactor(std::string file);

	void debugPlot(std::string name);

	void printFrameLifetimes();
	// Contains pointers to active frames

	std::vector<IOWrap::Output3DWrapper*> outputWrapper;

	bool isLost;
	bool initFailed;
	bool initialized;
	bool linearizeOperation;

	void setGroundTruthPoses(std::string pathGroundTruthPoses);
	void setGammaFunction(float* BInv);
	void setOriginalCalib(const VecXf &originalCalib, int originalW, int originalH);

	std::vector<DebugResidual> debugPhotometricResiduals;	// List of photometric residuals
	std::vector<DebugResidual> debugInverseDepthResiduals;	// List of inverse depth residuals
	std::map<int, std::deque<Eigen::Vector2f>> debugTrails;	// Map of trails
	std::mutex debugMutex;

private:
	CalibHessian Hcalib;

	// Opt single point
	int optimizePoint(PointHessian* point, int minObs, bool flagOOB);
	PointHessian* optimizeImmaturePoint(ImmaturePoint* point, int minObs, ImmaturePointTemporaryResidual* residuals);

	double linAllPointSinle(PointHessian* point, float outlierTHSlack, bool plot);

	// Main pipeline functions
	Vec4 trackNewCoarse(FrameHessian* fh);
	void traceNewCoarse(FrameHessian* fh);
	void activatePoints();
	void activatePointsMT();
	void activatePointsOldFirst();
	void flagPointsForRemoval();
	void makeNewTraces(FrameHessian* newFrame);
	void initializeFromInitializer(FrameHessian* newFrame);
	void flagFramesForMarginalization();

	void removeOutliers();

	// Set precalc values
	void setPrecalcValues();

	// Solve
	void solveSystem(int iteration, double lambda);
	Vec3 linearizeAll(bool fixLinearization);
	bool doStepFromBackup(float stepfacC,float stepfacT,float stepfacR,float stepfacA,float stepfacD);
	void backupState(bool backupLastStep);
	void loadSateBackup();
	double calcLEnergy();
	double calcMEnergy();
	void linearizeAll_Reductor(bool fixLinearization, std::vector<PointFrameResidual*>* toRemove, int min, int max, Vec10* stats, int tid);
	void activatePointsMT_Reductor(std::vector<PointHessian*>* optimized,std::vector<ImmaturePoint*>* toOptimize,int min, int max, Vec10* stats, int tid);
	void applyRes_Reductor(bool copyJacobians, int min, int max, Vec10* stats, int tid);
	void updateiDepthResidualWeightFactor();

	void printOptRes(const Vec3 &res, double resL, double resM, double resPrior, double LExact, float a, float b);

	void debugPlotTracking();
	void debugPlotResiduals(FrameHessian* fh);

	std::vector<VecX> getNullspaces(
			std::vector<VecX> &nullspaces_pose,
			std::vector<VecX> &nullspaces_scale,
			std::vector<VecX> &nullspaces_affA,
			std::vector<VecX> &nullspaces_affB);

	void setNewFrameEnergyTH();

	void printLogLine();
	void printEvalLine();
	void printEigenValLine();
	std::ofstream* calibLog;
	std::ofstream* numsLog;
	std::ofstream* errorsLog;
	std::ofstream* eigenAllLog;
	std::ofstream* eigenPLog;
	std::ofstream* eigenALog;
	std::ofstream* DiagonalLog;
	std::ofstream* variancesLog;
	std::ofstream* nullspacesLog;

	std::ofstream* coarseTrackingLog;

	// Statistics
	long int statistics_lastNumOptIts;
	long int statistics_numDroppedPoints;
	long int statistics_numActivatedPoints;
	long int statistics_numCreatedPoints;
	long int statistics_numForceDroppedResBwd;
	long int statistics_numForceDroppedResFwd;
	long int statistics_numMargResFwd;
	long int statistics_numMargResBwd;
	float statistics_lastFineTrackRMSE;

	// Changed by tracker-thread. protected by trackMutex
	boost::mutex trackMutex;
	std::vector<FrameShell*> allFrameHistory;
	CoarseInitializer* coarseInitializer;
	Vec5 lastCoarseRMSE;

	// Changed by mapper-thread. protected by mapMutex
	boost::mutex mapMutex;
	std::vector<FrameShell*> allKeyFramesHistory;

	EnergyFunctional* ef;
	IndexThreadReduce<Vec10> treadReduce;

	float* selectionMap;
	bool* selectionMapidepthAvailable;
	bool* selectionMapidepthSelected;
	PixelSelector* pixelSelector;
	CoarseDistanceMap* coarseDistanceMap;

	std::vector<FrameHessian*> frameHessians;	// ONLY changed in marginalizeFrame and addFrame. This is the list of the active keyframes
	std::vector<PointFrameResidual*> activeResiduals;
	float currentMinActDist;

	std::vector<float> allResVec;

	// Mutex etc. for tracker exchange
	boost::mutex coarseTrackerSwapMutex;			// If tracker sees that there is a new reference, tracker locks [coarseTrackerSwapMutex] and swaps the two
	CoarseTracker* coarseTracker_forNewKF;			// Set as as reference. protected by [coarseTrackerSwapMutex]
	CoarseTracker* coarseTracker;					// Always used to track new frames. protected by [trackMutex]
	float minIdJetVisTracker, maxIdJetVisTracker;
	float minIdJetVisDebug, maxIdJetVisDebug;
	float minValDepthVariancePlenoptic, maxValDepthVariancePlenoptic;

	float depthResidualWeightFactor;
	std::vector<std::pair<int, float>> allDepthResidualWeightFactorHistory;
	std::mutex depthWeightHistoryMutex;

	// Mutex for camToWorl's in shells (these are always in a good configuration).
	boost::mutex shellPoseMutex;

	CameraPoses* cameraPoses;					// Always used to track new frames. protected by [trackMutex]

	// Tracking always uses the newest KF as reference

	void makeKeyFrame( FrameHessian* fh);
	void makeNonKeyFrame( FrameHessian* fh);
	void deliverTrackedFrame(FrameHessian* fh, bool needKF);
	void mappingLoop();

	// Tracking / mapping synchronization. All protected by [trackMapSyncMutex]
	boost::mutex trackMapSyncMutex;
	boost::condition_variable trackedFrameSignal;
	boost::condition_variable mappedFrameSignal;
	std::deque<FrameHessian*> unmappedTrackedFrames;
	int needNewKFAfter;	// Otherwise, a new KF is needed that has ID bigger than [needNewKFAfter]
	boost::thread mappingThread;
	bool runMapping;
	bool needToKetchupMapping;

	int lastRefStopID;

	double lastSumPhotoJ2 = 0.0;
	double lastSumiDepthJ2 = 0.0;
	int lastCountPhotometricResiduals = 0;
	int lastCountiDepthResiduals = 0;
};

}
