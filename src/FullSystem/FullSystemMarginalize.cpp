/**
* @brief Additional functions for the class FullSystem.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file FullSystemMarginalize.cpp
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
#include "FullSystem/ResidualProjections.h"
#include "FullSystem/ImmaturePoint.h"

#include "OptimizationBackend/EnergyFunctional.h"
#include "OptimizationBackend/EnergyFunctionalStructs.h"

#include "IOWrapper/Output3DWrapper.h"

#include "FullSystem/CoarseTracker.h"

namespace prism_vo
{

// Flag frames to be marginalized according to the marginalization criteria
void FullSystem::flagFramesForMarginalization()
{
	if(setting_minFrameAge > setting_maxFrames)
	{
		for(int i = setting_maxFrames; i < (int)frameHessians.size(); i++)
		{
			FrameHessian* fh = frameHessians[i - setting_maxFrames];
			fh->flaggedForMarginalization = true;
		}
		return;
	}

	int flagged = 0;
	// Marginalize all keyframes that have not enough points
	for(int i = 0; i < (int)frameHessians.size(); i++)
	{
		FrameHessian* fh = frameHessians[i];
		int in = fh->pointHessians.size() + fh->immaturePoints.size();
		int out = fh->pointHessiansMarginalized.size() + fh->pointHessiansOut.size();

		Vec2 refToFh = AffLight::fromToVecExposure(frameHessians.back()->ab_exposure, fh->ab_exposure,
				frameHessians.back()->aff_g2l(), fh->aff_g2l());

		// Criteria for marginalizing frames
		if((in < setting_minPointsRemaining * (in + out) || fabs(logf((float)refToFh[0])) > setting_maxLogAffFacInWindow)
				&& ((int)frameHessians.size()) - flagged > setting_minFrames)
		{
//			printf("MARGINALIZE frame %d, as only %'d/%'d points remaining (%'d %'d %'d %'d). VisInLast %'d / %'d. traces %d, activated %d!\n",
//					fh->frameID, in, in+out,
//					(int)fh->pointHessians.size(), (int)fh->immaturePoints.size(),
//					(int)fh->pointHessiansMarginalized.size(), (int)fh->pointHessiansOut.size(),
//					visInLast, outInLast,
//					fh->statistics_tracesCreatedForThisFrame, fh->statistics_pointsActivatedForThisFrame);
			fh->flaggedForMarginalization = true;
			flagged++;
		}
		else
		{
//			printf("May Keep frame %d, as %'d/%'d points remaining (%'d %'d %'d %'d). VisInLast %'d / %'d. traces %d, activated %d!\n",
//					fh->frameID, in, in+out,
//					(int)fh->pointHessians.size(), (int)fh->immaturePoints.size(),
//					(int)fh->pointHessiansMarginalized.size(), (int)fh->pointHessiansOut.size(),
//					visInLast, outInLast,
//					fh->statistics_tracesCreatedForThisFrame, fh->statistics_pointsActivatedForThisFrame);
		}
	}

	// Marginalize one
	// If more than setting_maxFrames are active, marginalize the one (excluding
	// the last one and the second last one) which maximizes a "distance score"
	if((int)frameHessians.size() - flagged >= setting_maxFrames)
	{
		double smallestScore = 1;
		FrameHessian* toMarginalize = 0;
		FrameHessian* latest = frameHessians.back();

		for(FrameHessian* fh : frameHessians)
		{
			if(fh->frameID > latest->frameID - setting_minFrameAge || fh->frameID == 0) continue;
			//if(fh==frameHessians.front() == 0) continue;

			double distScore = 0;
			for(FrameFramePrecalc &ffh : fh->targetPrecalc)
			{
				if(ffh.target->frameID > latest->frameID - setting_minFrameAge + 1 || ffh.target == ffh.host) continue;
				distScore += 1 / (1e-5 + ffh.distanceLL);	// distanceLL is the Euclidean distance between the two frames

			}
			distScore *= -sqrtf(fh->targetPrecalc.back().distanceLL);

			if(distScore < smallestScore)
			{
				smallestScore = distScore;
				toMarginalize = fh;
			}
		}

//		printf("MARGINALIZE frame %d, as it is the closest (score %.2f)!\n",
//				toMarginalize->frameID, smallestScore);
		toMarginalize->flaggedForMarginalization = true;
		flagged++;
	}

//	printf("FRAMES LEFT: ");
//	for(FrameHessian* fh : frameHessians)
//		printf("%d ", fh->frameID);
//	printf("\n");
}


void FullSystem::marginalizeFrame(FrameHessian* frame)
{
	// Marginalize or remove all this frames points

	assert((int)frame->pointHessians.size() == 0);

	ef->marginalizeFrame(frame->efFrame);	// Marginalize frames in the energy function

	// Drop all observations of existing points in that frame

	for(FrameHessian* fh : frameHessians)
	{
		if(fh == frame)
		{
			if (setting_use_depth_residual)
			{
				for(PointHessian* ph : fh->pointHessians)	// It should never come here because the points are already removed but just make sure
				{
					PointFrameResidual* rid = ph->iDepthResidual;
					if(rid && rid->target == frame)
					{
						ph->iDepthResidual = 0;
						ef->dropResidual(rid->efResidual);	// Remove the idepth residual from the energy function
						delete rid;
					}
				}
			}
			continue;
		}	// Drop depth residual from the frame to remove when using depth residuals

		for(PointHessian* ph : fh->pointHessians)
		{
			for(unsigned int i = 0; i < ph->residuals.size(); i++)
			{
				PointFrameResidual* r = ph->residuals[i];
				if(r->target == frame)
				{
					if(ph->lastResiduals[0].first == r)
						ph->lastResiduals[0].first = 0;
					else if(ph->lastResiduals[1].first == r)
						ph->lastResiduals[1].first = 0;

					if(r->host->frameID < r->target->frameID)
						statistics_numForceDroppedResFwd++;
					else
						statistics_numForceDroppedResBwd++;

					ef->dropResidual(r->efResidual);	// Remove the residual from the energy function
					deleteOut<PointFrameResidual>(ph->residuals, i);	// Remove the residual from the PointHessian
					break;
				}
			}
		}
	}

	{
		std::vector<FrameHessian*> v;
		v.push_back(frame);
		for(IOWrap::Output3DWrapper* ow : outputWrapper)
			ow->publishKeyframes(v, true, &Hcalib);
	}

	frame->shell->marginalizedAt = frameHessians.back()->shell->id;
	frame->shell->movedByOpt = frame->w2c_leftEps().norm();

	deleteOutOrder<FrameHessian>(frameHessians, frame);	// Remove the frame from the frameHessians list
	for(unsigned int i = 0; i < frameHessians.size(); i++)
		frameHessians[i]->idx = i;

	setPrecalcValues();
	ef->setAdjointsF(&Hcalib);
}

}
