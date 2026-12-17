/**
* @brief Declaration of the class EFResidual.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file EnergyFunctionalStructs.h
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#pragma once

#include "util/NumType.h"
#include "vector"
#include <math.h>
#include "OptimizationBackend/RawResidualJacobian.h"
#include "FullSystem/Residuals.h"

namespace prism_vo
{

class PointFrameResidual;
class CalibHessian;
class FrameHessian;
class PointHessian;

class EFResidual;
class EFPoint;
class EFFrame;
class EnergyFunctional;


class EFResidual
{
public:
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

	inline EFResidual(PointFrameResidual* org, EFPoint* point_, EFFrame* host_, EFFrame* target_) :
		data(org), point(point_), host(host_), target(target_)
	{
		isLinearized = false;
		isActiveAndIsGoodNEW = false;
		J = new RawResidualJacobian();
		assert(((long)this) % 16 == 0);
		assert(((long)J) % 16 == 0);

		assert(org->isDepthResidual == (host == target));	// Check if the information in the original residual is consistent with the host and target frames
		isDepthResidual = org->isDepthResidual;				// True if the residual is for the inverse depth, false if it is for the projection
	}

	inline ~EFResidual()
	{
		delete J;
	}

	void takeDataF();

	void fixLinearizationF(EnergyFunctional* ef);

	// structural pointers
	PointFrameResidual* data;
	int hostIDX, targetIDX;
	EFPoint* point;
	EFFrame* host;
	EFFrame* target;
	int idxInAll;
	bool isDepthResidual;	// True if the residual is for the inverse depth, false if it is for the projection

	RawResidualJacobian* J;

	VecNRf res_toZeroF;
	Vec8f JpJdF;	// This is the per-residual vector that stores the cross term between inverse depth and frame parameters (pose + photometric) used to build the Gauss–Newton Hessian

	// Status
	bool isLinearized;

	// If residual is not OOB & not OUTLIER & should be used during accumulations
	bool isActiveAndIsGoodNEW;

	inline const bool &isActive() const {return isActiveAndIsGoodNEW;}
};


enum EFPointStatus {PS_GOOD=0, PS_MARGINALIZE, PS_DROP};


class EFPoint
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
	EFPoint(PointHessian* d, EFFrame* host_) : data(d),host(host_)
	{
		takeData();
		stateFlag=EFPointStatus::PS_GOOD;
	}
	void takeData();

	PointHessian* data;

	float priorF;
	float deltaF;

	// Constant info (never changes in-between)
	int idxInPoints;
	EFFrame* host;

	// Contains all residuals
	std::vector<EFResidual*> residualsAll;

	float bdSumF;
	float HdiF;
	float Hdd_accLF;
	VecCf Hcd_accLF;
	float bd_accLF;
	float Hdd_accAF;
	VecCf Hcd_accAF;
	float bd_accAF;

	EFPointStatus stateFlag;
};


class EFFrame
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
	EFFrame(FrameHessian* d) : data(d)
	{
		takeData();
	}
	void takeData();

	Vec8 prior;				// prior hessian (diagonal)
	Vec8 delta_prior;		// = state-state_prior (E_prior = (delta_prior)' * diag(prior) * (delta_prior)
	Vec8 delta;				// state - state_zero

	std::vector<EFPoint*> points;
	FrameHessian* data;
	int idx;	// idx in frames

	int frameID;
};

}
