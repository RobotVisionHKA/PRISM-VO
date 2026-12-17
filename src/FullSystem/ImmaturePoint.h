/**
* @brief Declaration of the class ImmaturePoint.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file ImmaturePoint.h
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#pragma once

#include "util/NumType.h"
 
#include "FullSystem/HessianBlocks.h"

namespace prism_vo
{

struct ImmaturePointTemporaryResidual
{
public:
	ResState state_state;
	double state_energy;
	ResState state_NewState;
	double state_NewEnergy;
	FrameHessian* target;
};


enum ImmaturePointStatus {
	IPS_GOOD=0,					// Traced well and good
	IPS_OOB,					// OOB: end tracking & marginalize!
	IPS_OUTLIER,				// Energy too high: if happens again: outlier!
	IPS_SKIPPED,				// Traced well and good (but not actually traced)
	IPS_BADCONDITION,			// Not traced because of bad condition
	IPS_UNINITIALIZED};			// Not even traced once


class ImmaturePoint
{
public:
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
	// Static values
	float color[MAX_RES_PER_POINT];
	float weights[MAX_RES_PER_POINT];
	float weights_idepth[MAX_RES_PER_POINT];

	Vec3b colorRGB[MAX_RES_PER_POINT];

	Mat22f gradH;
	Vec2f gradH_ev;
	Mat22f gradH_eig;
	float energyTH;
	float u,v;
	FrameHessian* host;
	int idxInImmaturePoints;

	float quality;

	float my_type;
	bool has_depth_available;
	bool has_depth_selected;

	float idepth_min;
	float idepth_max;
	ImmaturePoint(int u_, int v_, FrameHessian* host_, float type, bool depthAvailable, bool depthSelected, CalibHessian* HCalib);
	~ImmaturePoint();

	ImmaturePointStatus traceOn(FrameHessian* frame, const Mat33f &hostToFrame_rot, const Vec3f &hostToFrame_trans, const Mat33f &hostToFrame_KRKi, const Vec3f &hostToFrame_Kt, const Vec2f &hostToFrame_affine, CalibHessian* HCalib, bool debugPrint=false);

	ImmaturePointStatus lastTraceStatus;
	Vec2f lastTraceUV;
	float lastTracePixelInterval;

	double linearizeResidual(
			CalibHessian *  HCalib, const float outlierTHSlack,
			ImmaturePointTemporaryResidual* tmpRes,
			float &Hdd, float &bd,
			float idepth);
	double linearizeiDepthResidual(
			CalibHessian *  HCalib, const float outlierTHSlack,
			ImmaturePointTemporaryResidual* tmpRes,
			float &Hdd, float &bd,
			float idepth);

private:
};

}
