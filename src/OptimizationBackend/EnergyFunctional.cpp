/**
* @brief Definition of the class EnergyFunctional.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file EnergyFunctional.cpp
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#include "OptimizationBackend/EnergyFunctional.h"
#include "OptimizationBackend/EnergyFunctionalStructs.h"
#include "FullSystem/FullSystem.h"
#include "FullSystem/HessianBlocks.h"
#include "FullSystem/Residuals.h"
#include "OptimizationBackend/AccumulatedSCHessian.h"
#include "OptimizationBackend/AccumulatedTopHessian.h"

#if !defined(__SSE3__) && !defined(__SSE2__) && !defined(__SSE1__)
#include "SSE2NEON.h"
#endif

namespace prism_vo
{

bool EFAdjointsValid = false;
bool EFIndicesValid = false;
bool EFDeltaValid = false;

// Compute geometric and photometric adjustment for all pairs of keyframes
void EnergyFunctional::setAdjointsF(CalibHessian* Hcalib)
{
	if(adHost != 0) delete[] adHost;
	if(adTarget != 0) delete[] adTarget;
	adHost = new Mat88[nFrames*nFrames];
	adTarget = new Mat88[nFrames*nFrames];

	// Compute geometric and photometric adjustment for pairs of frames
	for(int h = 0; h < nFrames; h++)
		for(int t = 0; t < nFrames; t++)
		{
			FrameHessian* host = frames[h]->data;
			FrameHessian* target = frames[t]->data;

			// Get the transformation between the two frames
			SE3 hostToTarget = target->get_worldToCam_evalPT() * host->get_worldToCam_evalPT().inverse();

			// Initialize adjustment matrices to facilitate alignment between pairs of frames
			Mat88 AH = Mat88::Identity();
			Mat88 AT = Mat88::Identity();

			// Adjust pose
			AH.topLeftCorner<6,6>() = -hostToTarget.Adj().transpose();	// Represents how translation and rotation should adjust from the host to the target
			AT.topLeftCorner<6,6>() = Mat66::Identity();

			// Adjust lighting and exposure
			Vec2f affLL = AffLight::fromToVecExposure(host->ab_exposure, target->ab_exposure, host->aff_g2l_0(), target->aff_g2l_0()).cast<float>();
			AT(6,6) = -affLL[0];
			AH(6,6) = affLL[0];
			AT(7,7) = -1;
			AH(7,7) = affLL[0];

			// Factors applied to balance the order of magnitude of the values
			AH.block<3,8>(0,0) *= SCALE_XI_TRANS;
			AH.block<3,8>(3,0) *= SCALE_XI_ROT;
			AH.block<1,8>(6,0) *= SCALE_A;
			AH.block<1,8>(7,0) *= SCALE_B;
			AT.block<3,8>(0,0) *= SCALE_XI_TRANS;
			AT.block<3,8>(3,0) *= SCALE_XI_ROT;
			AT.block<1,8>(6,0) *= SCALE_A;
			AT.block<1,8>(7,0) *= SCALE_B;

			// These matrices are used to adjust the pose, lighting, and exposure parameters between the host and target frames during optimization
			adHost[h+t*nFrames] = AH;	// Represents the adjustment matrix for the host frame in a pair of frames
			adTarget[h+t*nFrames] = AT;	// Represents the adjustment matrix for the target frame in a pair of frames
		}

	cPrior = VecC::Constant(setting_initialCalibHessian);

	if(adHostF != 0) delete[] adHostF;
	if(adTargetF != 0) delete[] adTargetF;
	adHostF = new Mat88f[nFrames*nFrames];
	adTargetF = new Mat88f[nFrames*nFrames];

	// Convert matrices to float
	for(int h = 0; h < nFrames; h++)
		for(int t = 0; t < nFrames; t++)
		{
			adHostF[h+t*nFrames] = adHost[h+t*nFrames].cast<float>();
			adTargetF[h+t*nFrames] = adTarget[h+t*nFrames].cast<float>();
		}

	cPriorF = cPrior.cast<float>();

	EFAdjointsValid = true;
}


EnergyFunctional::EnergyFunctional()
{
	adHost = 0;
	adTarget = 0;

	red = 0;

	adHostF = 0;
	adTargetF = 0;
	adHTdeltaF = 0;

	nFrames = nResiduals = nPoints = 0;

	HM = MatXX::Zero(CPARS,CPARS);
	bM = VecX::Zero(CPARS);

	accSSE_top_L = new AccumulatedTopHessianSSE();
	accSSE_top_A = new AccumulatedTopHessianSSE();
	accSSE_bot = new AccumulatedSCHessianSSE();

	resInA = resInL = resInM = 0;
	currentLambda = 0;
}


EnergyFunctional::~EnergyFunctional()
{
	for(EFFrame* f : frames)
	{
		for(EFPoint* p : f->points)
		{
			for(EFResidual* r : p->residualsAll)
			{
				r->data->efResidual = 0;
				delete r;
			}
			p->data->efPoint = 0;
			delete p;
		}
		f->data->efFrame = 0;
		delete f;
	}

	if(adHost != 0) delete[] adHost;
	if(adTarget != 0) delete[] adTarget;

	if(adHostF != 0) delete[] adHostF;
	if(adTargetF != 0) delete[] adTargetF;
	if(adHTdeltaF != 0) delete[] adHTdeltaF;

	delete accSSE_top_L;
	delete accSSE_top_A;
	delete accSSE_bot;
}


// Get geometric and photometric adjustment for pairs of frames and computes and stores state deviations for frames and points relative to a zero state
void EnergyFunctional::setDeltaF(CalibHessian* HCalib)
{
	if(adHTdeltaF != 0) delete[] adHTdeltaF;
	adHTdeltaF = new Mat18f[nFrames*nFrames];

	for(int h = 0; h < nFrames; h++)
		for(int t = 0; t < nFrames; t++)
		{
			int idx = h + t * nFrames;
			// Get geometric and photometric adjustment for pairs of frames
			// This models the linearized change in residual/error due to deviation of both frames from their zero state
			adHTdeltaF[idx] = frames[h]->data->get_state_minus_stateZero().head<8>().cast<float>().transpose() * adHostF[idx]
							+ frames[t]->data->get_state_minus_stateZero().head<8>().cast<float>().transpose() * adTargetF[idx];
		}

	// Store how much the camera intrinsics have changed from their "zero" reference value
	cDeltaF = HCalib->value_minus_value_zero.cast<float>();

	for(EFFrame* f : frames)
	{
		f->delta = f->data->get_state_minus_stateZero().head<8>();	// Difference relative to a zero state for each frame
		f->delta_prior = (f->data->get_state() - f->data->getPriorZero()).head<8>();	// Difference relative to a prior zero state

		for(EFPoint* p : f->points)
			p->deltaF = p->data->idepth - p->data->idepth_zero;	// Stores how much the depth of each point has changed from its reference
	}

	EFDeltaValid = true;
}


// Accumulates & shifts A / Accumulates data related to active (A) points and frames, and builds up the Hessian matrix (H) and residual vector (b)
void EnergyFunctional::accumulateAF_MT(MatXX &H, VecX &b, bool MT)
{
	if(MT)	// Multi-threading is enabled
	{
		red->reduce(boost::bind(&AccumulatedTopHessianSSE::setZero, accSSE_top_A, nFrames, _1, _2, _3, _4), 0, 0, 0);
		red->reduce(boost::bind(&AccumulatedTopHessianSSE::addPointsInternal<0>,
				accSSE_top_A, &allPoints, this, _1, _2, _3, _4), 0, allPoints.size(), 50);
		accSSE_top_A->stitchDoubleMT(red, H, b, this, false, true);
		resInA = accSSE_top_A->nres[0];
	}
	else
	{
		accSSE_top_A->setZero(nFrames);
		for(EFFrame* f : frames)
			for(EFPoint* p : f->points)
				accSSE_top_A->addPoint<0>(p, this);	// 0 = active
		accSSE_top_A->stitchDoubleMT(red, H, b, this, false, false);
		resInA = accSSE_top_A->nres[0];
	}
}


// Accumulates & shifts L / Accumulates linearized (L) point and frame contributions, and builds up the Hessian matrix (H) and residual vector (b)
void EnergyFunctional::accumulateLF_MT(MatXX &H, VecX &b, bool MT)
{
	if(MT)	// Multi-threading is enabled
	{
		red->reduce(boost::bind(&AccumulatedTopHessianSSE::setZero, accSSE_top_L, nFrames, _1, _2, _3, _4), 0, 0, 0);
		red->reduce(boost::bind(&AccumulatedTopHessianSSE::addPointsInternal<1>,
				accSSE_top_L, &allPoints, this, _1, _2, _3, _4), 0, allPoints.size(), 50);
		accSSE_top_L->stitchDoubleMT(red, H, b, this, true, true);
		resInL = accSSE_top_L->nres[0];
	}
	else
	{
		accSSE_top_L->setZero(nFrames);
		for(EFFrame* f : frames)
			for(EFPoint* p : f->points)
				accSSE_top_L->addPoint<1>(p, this);	// 1 = linearized
		accSSE_top_L->stitchDoubleMT(red, H, b, this, true, false);
		resInL = accSSE_top_L->nres[0];
	}
}


// Accumulates the lower part of the Hessian using the Schur complement (SC) approach, and updates the Hessian matrix (H) and residual vector (b)
void EnergyFunctional::accumulateSCF_MT(MatXX &H, VecX &b, bool MT)
{
	if(MT)	// Multi-threading is enabled
	{
		red->reduce(boost::bind(&AccumulatedSCHessianSSE::setZero, accSSE_bot, nFrames, _1, _2, _3, _4), 0, 0, 0);
		red->reduce(boost::bind(&AccumulatedSCHessianSSE::addPointsInternal,
				accSSE_bot, &allPoints, true, _1, _2, _3, _4), 0, allPoints.size(), 50);
		accSSE_bot->stitchDoubleMT(red, H, b, this, true);
	}
	else
	{
		accSSE_bot->setZero(nFrames);
		for(EFFrame* f : frames)
			for(EFPoint* p : f->points)
				accSSE_bot->addPoint(p, true);
		accSSE_bot->stitchDoubleMT(red, H, b, this, false);
	}
}


// Applies the computed optimization step to update frame states and calibration parameters, adjusts pairwise geometric and photometric transformations
void EnergyFunctional::resubstituteF_MT(VecX x, CalibHessian* HCalib, bool MT)
{
	// x should contain CPARS calibration parameters and 8 * nFrames values for each frame (6 for pose, 2 for photometric parameters)
	assert(x.size() == CPARS + nFrames * 8);

	VecXf xF = x.cast<float>();	// Increment step vector for the parameters
	HCalib->step = - x.head<CPARS>();

	Mat18f* xAd = new Mat18f[nFrames * nFrames];
	VecCf cstep = xF.head<CPARS>();	// Increment step for camera calibration parameters
	if(setting_use_plenoptic_model) cstep.head<CPARS>().setZero();	// Do not optimize camera parameters
	for(EFFrame* h : frames)
	{
		h->data->step.head<8>() = - x.segment<8>(CPARS + 8 * h->idx);	// 6 pose parameters and 2 photometric parameters
		h->data->step.tail<2>().setZero();	// 2 photometric parameters

		for(EFFrame* t : frames)
			xAd[nFrames * h->idx + t->idx] = xF.segment<8>(CPARS + 8 * h->idx).transpose() * adHostF[h->idx + nFrames * t->idx]
					+ xF.segment<8>(CPARS + 8 * t->idx).transpose() * adTargetF[h->idx + nFrames * t->idx];	// Adjustment between pairs of frames
	}

	// Apply the computed optimization step to all 3D points
	if(MT)	// Multi-threading is enabled
		red->reduce(boost::bind(&EnergyFunctional::resubstituteFPt,
						this, cstep, xAd,  _1, _2, _3, _4), 0, allPoints.size(), 50);
	else
		resubstituteFPt(cstep, xAd, 0, allPoints.size(), 0, 0);

	delete[] xAd;
}


// Applies the optimization update to individual points
void EnergyFunctional::resubstituteFPt(const VecCf &xc, Mat18f* xAd, int min, int max, Vec10* stats, int tid)
{
	for(int k = min; k < max; k++)
	{
		EFPoint* p = allPoints[k];

		// Get number of active residuals
		int ngoodres = 0;
		for(EFResidual* r : p->residualsAll) if(r->isActive()) ngoodres++;
		if(ngoodres == 0)
		{
			p->data->step = 0;
			continue;
		}
		
		// Correction term b
		float b = p->bdSumF;
		b -= xc.dot(p->Hcd_accAF + p->Hcd_accLF);

		for(EFResidual* r : p->residualsAll)
		{
			if(!r->isActive()) continue;
			b -= xAd[r->hostIDX*nFrames + r->targetIDX] * r->JpJdF;
		}

		p->data->step = -b * p->HdiF;	// Inverse depth correction step
		assert(std::isfinite(p->data->step));
	}
}


// Computes the quadratic energy function for the Levenberg-Marquardt optimization
double EnergyFunctional::calcMEnergyF()
{
	assert(EFDeltaValid);
	assert(EFAdjointsValid);
	assert(EFIndicesValid);

	VecX delta = getStitchedDeltaF();	// Get a concatenated state difference vector including calibration parameters and per-frame pose corrections
	return delta.dot(2 * bM + HM * delta);	// Return the model energy
}


// Calculate a residual-based energy metric
void EnergyFunctional::calcLEnergyPt(int min, int max, Vec10* stats, int tid)	// We actually do not come in this function
{
	Accumulator11 E;
	E.initialize();
	VecCf dc = cDeltaF;	// Calibration correction vector, holds how much the camera intrinsics (like focal length) have deviated from the reference state

	for(int i = min; i < max; i++)
	{
		EFPoint* p = allPoints[i];
		float dd = p->deltaF;	// Correction to inverse depth, it quantifies how much the current estimate of the inverse depth has changed relative to its reference (zero) state

		for(EFResidual* r : p->residualsAll)
		{
			if(!r->isLinearized || !r->isActive()) continue;

			Mat18f dp;
			RawResidualJacobian* rJ;
			float Jp_delta_x_1, Jp_delta_y_1;
			__m128 Jp_delta_x, Jp_delta_y, delta_a, delta_b;

			if(!(setting_use_depth_residual && r->isDepthResidual))	// Only needed for the projection residuals since the expression for the inverse depth residual is simpler
			{
				dp = adHTdeltaF[r->hostIDX + nFrames * r->targetIDX];	// Frame to frame correction (6 pose parameters and 2 lighting and exposure parameters)
				rJ = r->J;

				// Compute Jp*delta (dot product between residual Jacobians (Jpdxi, Jpdc, Jpdd) and the correction terms (dp, dc, dd)) to linearize the residuals ri(x+delta) = ri(x) + Ji*delta
				Jp_delta_x_1 =  rJ->Jpdxi[0].dot(dp.head<6>())	// Component for the pose
									+ rJ->Jpdc[0].dot(dc)				// Component for the camera parameters
									+ rJ->Jpdd[0] * dd;					// Component for the inverse depth

				Jp_delta_y_1 =  rJ->Jpdxi[1].dot(dp.head<6>())	// Component for the pose
									+ rJ->Jpdc[1].dot(dc)				// Component for the camera parameters
									+ rJ->Jpdd[1] * dd;					// Component for the inverse depth

				Jp_delta_x = _mm_set1_ps(Jp_delta_x_1);
				Jp_delta_y = _mm_set1_ps(Jp_delta_y_1);
				delta_a = _mm_set1_ps((float)(dp[6]));	// Photometric parameter a
				delta_b = _mm_set1_ps((float)(dp[7]));	// Photometric parameter b
			}

			// Computes the contribution of each residual to the energy using SSE (Streaming SIMD Extensions)
			for(int i = 0; i + 3 < patternNum; i += 4)
			{
				__m128 Jdelta;
				if(setting_use_depth_residual && r->isDepthResidual)
				{
					// If the host and target frames are the same, we need to use the depth data
					__m128 delta_d = _mm_set1_ps((float)(dd));
					Jdelta = _mm_mul_ps(_mm_load_ps(((float*)&rJ->Jrdid) + i), delta_d);	// Load the depth residual Jacobian for the inverse depth residual
				}
				else
				{
					// PATTERN: E = (2*res_toZeroF + J*delta) * J*delta.
					Jdelta =                   _mm_mul_ps(_mm_load_ps(((float*)(rJ->JIdx)) + i), Jp_delta_x);
					Jdelta = _mm_add_ps(Jdelta,_mm_mul_ps(_mm_load_ps(((float*)(rJ->JIdx + 1)) + i), Jp_delta_y));
					Jdelta = _mm_add_ps(Jdelta,_mm_mul_ps(_mm_load_ps(((float*)(rJ->JabF)) + i), delta_a));
					Jdelta = _mm_add_ps(Jdelta,_mm_mul_ps(_mm_load_ps(((float*)(rJ->JabF + 1)) + i), delta_b));
				}

				// This is an approximation of the updated squared residual by removing r^2, which is constant to save computation
				// E = SUM(ri + Ji*delta)^2 = ri^2 + 2*ri*Ji*delta + (Ji*delta)^2 = 2*ri*Ji*delta + (Ji*delta)^2
				__m128 r0 = _mm_load_ps(((float*)&r->res_toZeroF) + i);
				r0 = _mm_add_ps(r0, r0);
				r0 = _mm_add_ps(r0, Jdelta);
				Jdelta = _mm_mul_ps(Jdelta, r0);
				E.updateSSENoShift(Jdelta);
			}

			// If there are leftover residuals that weren’t handled by SSE (since it processes in groups of 4), they are computed here using normal floating-point operations
			for(int i = ((patternNum>>2)<<2); i < patternNum; i++)
			{
				float Jdelta;
				if(setting_use_depth_residual && r->isDepthResidual) Jdelta = rJ->Jrdid[i] * dd;
				else Jdelta = rJ->JIdx[0][i] * Jp_delta_x_1 + rJ->JIdx[1][i] * Jp_delta_y_1 +
								rJ->JabF[0][i] * dp[6] + rJ->JabF[1][i] * dp[7];
				E.updateSingleNoShift((float)(Jdelta * (Jdelta + 2 * r->res_toZeroF[i])));	// This is an approximation of the updated squared residual by removing r^2, which is constant to save computation
			}
		}
		E.updateSingle(p->deltaF * p->deltaF * p->priorF);
	}
	E.finish();
	(*stats)[0] += E.A;
}


// Computes the total energy from prior constraints and residual errors
double EnergyFunctional::calcLEnergyF_MT()
{
	assert(EFDeltaValid);
	assert(EFAdjointsValid);
	assert(EFIndicesValid);

	double E = 0;
	for(EFFrame* f : frames)
		E += f->delta_prior.cwiseProduct(f->prior).dot(f->delta_prior);

	E += cDeltaF.cwiseProduct(cPriorF).dot(cDeltaF);	// Prior energy for calibration parameters

	// Calculate a residual-based energy metric
	red->reduce(boost::bind(&EnergyFunctional::calcLEnergyPt,
			this, _1, _2, _3, _4), 0, allPoints.size(), 50);	// Computes how parameter updates affect residual energy

	return E + red->stats[0];
}


// Integrates a new residual into the optimization framework
EFResidual* EnergyFunctional::insertResidual(PointFrameResidual* r)
{
	EFResidual* efr = new EFResidual(r, r->point->efPoint, r->host->efFrame, r->target->efFrame);
	efr->idxInAll = r->point->efPoint->residualsAll.size();
	r->point->efPoint->residualsAll.push_back(efr);

	connectivityMap[(((uint64_t)efr->host->frameID) << 32) + ((uint64_t)efr->target->frameID)][0]++;

	nResiduals++;
	r->efResidual = efr;
	return efr;
}


// Adds a new keyframe to the system and updates all necessary data structures for optimization
EFFrame* EnergyFunctional::insertFrame(FrameHessian* fh, CalibHessian* Hcalib)
{
	EFFrame* eff = new EFFrame(fh);	// Just take some data of the FrameHessian in a new class
	eff->idx = frames.size();
	frames.push_back(eff);	// Add the data of the new keyframe to the list

	nFrames++;
	fh->efFrame = eff;

	assert(HM.cols() == 8 * nFrames + CPARS - 8);	// Check the size before adding the new frame
	// Resize bM and HM by adding the pose parameters (6 parameters) and the lighting and exposure parameters (2 parameters) of the new frame
	bM.conservativeResize(8 * nFrames + CPARS);
	HM.conservativeResize(8 * nFrames + CPARS, 8 * nFrames + CPARS);
	bM.tail<8>().setZero();
	HM.rightCols<8>().setZero();
	HM.bottomRows<8>().setZero();

	EFIndicesValid = false;
	EFAdjointsValid = false;
	EFDeltaValid = false;

	setAdjointsF(Hcalib);	// Compute geometric and photometric adjustment for all pairs of keyframes including the new frame
	makeIDX();	// Give new IDs considering the new keyframe

	for(EFFrame* fh2 : frames)
	{
		// Combine the ID of the new frame and all other keyframes to create a unique key in the map
		connectivityMap[(((uint64_t)eff->frameID) << 32) + ((uint64_t)fh2->frameID)] = Eigen::Vector2i(0,0);
		if(fh2 != eff)
			connectivityMap[(((uint64_t)fh2->frameID) << 32) + ((uint64_t)eff->frameID)] = Eigen::Vector2i(0,0);
	}

	return eff;
}


// Adds a new 3D point into the energy functional and links it to its corresponding host keyframe
EFPoint* EnergyFunctional::insertPoint(PointHessian* ph)
{
	EFPoint* efp = new EFPoint(ph, ph->host->efFrame);
	efp->idxInPoints = ph->host->efFrame->points.size();
	ph->host->efFrame->points.push_back(efp);

	nPoints++;
	ph->efPoint = efp;

	EFIndicesValid = false;

	return efp;
}


// Remove a residual and reorganize the residuals to avoid gaps in the vectors
void EnergyFunctional::dropResidual(EFResidual* r)
{
	EFPoint* p = r->point;
	assert(r == p->residualsAll[r->idxInAll]);

	p->residualsAll[r->idxInAll] = p->residualsAll.back();
	p->residualsAll[r->idxInAll]->idxInAll = r->idxInAll;
	p->residualsAll.pop_back();

	if(r->isActive())
		r->host->data->shell->statistics_goodResOnThis++;
	else
		r->host->data->shell->statistics_outlierResOnThis++;

	connectivityMap[(((uint64_t)r->host->frameID) << 32) + ((uint64_t)r->target->frameID)][0]--;
	nResiduals--;
	r->data->efResidual = 0;
	delete r;
}


void EnergyFunctional::marginalizeFrame(EFFrame* fh)
{
	assert(EFDeltaValid);
	assert(EFAdjointsValid);
	assert(EFIndicesValid);

	assert((int)fh->points.size() == 0);	// Points are already marginalized. The frame can be marginalized only if the points are already marginalized

	int ndim = nFrames * 8 + CPARS - 8;	// New dimension after marginalization (remove the parameters relative to the frame to marginalize)
	int odim = nFrames * 8 + CPARS;		// Old dimension before marginalization

	// Check that the frame is not the last one and move it to the end for easier removal
	if((int)fh->idx != (int)frames.size() - 1)
	{
		int io = fh->idx * 8 + CPARS;	// Index of frame to move to end
		int ntail = 8 * (nFrames - fh->idx - 1);
		assert((io + 8 + ntail) == nFrames * 8 + CPARS);

		// Move the part corresponding to the frame to be marginalized to the end of bM
		Vec8 bTmp = bM.segment<8>(io);
		VecX tailTMP = bM.tail(ntail);
		bM.segment(io,ntail) = tailTMP;
		bM.tail<8>() = bTmp;

		// Move the columns corresponding to the frame to be marginalized to the end of HM
		MatXX HtmpCol = HM.block(0, io, odim, 8);
		MatXX rightColsTmp = HM.rightCols(ntail);
		HM.block(0, io, odim, ntail) = rightColsTmp;
		HM.rightCols(8) = HtmpCol;

		// Move the rows corresponding to the frame to be marginalized to the end of HM
		MatXX HtmpRow = HM.block(io, 0, 8, odim);
		MatXX botRowsTmp = HM.bottomRows(ntail);
		HM.block(io, 0, ntail, odim) = botRowsTmp;
		HM.bottomRows(8) = HtmpRow;
	}

	// Marginalize. First add prior here, instead of to active
	HM.bottomRightCorner<8,8>().diagonal() += fh->prior;
	bM.tail<8>() += fh->prior.cwiseProduct(fh->delta_prior);

	VecX SVec = (HM.diagonal().cwiseAbs() + VecX::Constant(HM.cols(), 10)).cwiseSqrt();
	VecX SVecI = SVec.cwiseInverse();

	// Scale
	MatXX HMScaled = SVecI.asDiagonal() * HM * SVecI.asDiagonal();
	VecX bMScaled =  SVecI.asDiagonal() * bM;

	// Invert bottom part
	Mat88 hpi = HMScaled.bottomRightCorner<8,8>();
	hpi = 0.5f * (hpi + hpi);
	hpi = hpi.inverse();
	hpi = 0.5f * (hpi + hpi);

	// Schur-complement
	MatXX bli = HMScaled.bottomLeftCorner(8, ndim).transpose() * hpi;
	HMScaled.topLeftCorner(ndim, ndim).noalias() -= bli * HMScaled.bottomLeftCorner(8, ndim);
	bMScaled.head(ndim).noalias() -= bli * bMScaled.tail<8>();

	// Unscale
	HMScaled = SVec.asDiagonal() * HMScaled * SVec.asDiagonal();
	bMScaled = SVec.asDiagonal() * bMScaled;

	// Set the hessian matrix and bM with the new scaled values
	HM = 0.5 * (HMScaled.topLeftCorner(ndim, ndim) + HMScaled.topLeftCorner(ndim, ndim).transpose());
	bM = bMScaled.head(ndim);

	// Remove from vector, without changing the order
	for(unsigned int i = fh->idx; i + 1 < frames.size(); i++)
	{
		frames[i] = frames[i + 1];
		frames[i]->idx = i;
	}
	frames.pop_back();	// Remove the frame to be marginalized
	nFrames--;
	fh->data->efFrame = 0;

	assert((int)frames.size() * 8 + CPARS == (int)HM.rows());
	assert((int)frames.size() * 8 + CPARS == (int)HM.cols());
	assert((int)frames.size() * 8 + CPARS == (int)bM.size());
	assert((int)frames.size() == (int)nFrames);

	EFIndicesValid = false;
	EFAdjointsValid = false;
	EFDeltaValid = false;

	makeIDX();	// Give new IDs to the remaining keyframes

	delete fh;
}


// Marginalize points and calculate new matrices for the optimization
void EnergyFunctional::marginalizePointsF()
{
	assert(EFDeltaValid);
	assert(EFAdjointsValid);
	assert(EFIndicesValid);

	allPointsToMarg.clear();
	for(EFFrame* f : frames)
	{
		for(int i = 0; i < (int)f->points.size(); i++)
		{
			EFPoint* p = f->points[i];
			if(p->stateFlag == EFPointStatus::PS_MARGINALIZE)	// Check if the point is marked to be marginalized
			{
				p->priorF *= setting_idepthFixPriorMargFac;
				for(EFResidual* r : p->residualsAll)
					if(r->isActive())
						connectivityMap[(((uint64_t)r->host->frameID) << 32) + ((uint64_t)r->target->frameID)][1]++;
				allPointsToMarg.push_back(p);	// List of points to be marginalized
			}
		}
	}

	accSSE_bot->setZero(nFrames);
	accSSE_top_A->setZero(nFrames);

	for(EFPoint* p : allPointsToMarg)
	{
		accSSE_top_A->addPoint<2>(p, this);	// 2 = marginalize
		accSSE_bot->addPoint(p, false);
		removePoint(p);
	}
	MatXX M, Msc;
	VecX Mb, Mbsc;
	// Calculate new matrices for H and b for both accumulators
	accSSE_top_A->stitchDouble(M, Mb, this, false, false);
	accSSE_bot->stitchDouble(Msc, Mbsc, this);

	resInM += accSSE_top_A->nres[0];

	MatXX H =  M - Msc;
	VecX b =  Mb - Mbsc;

	if(setting_solverMode & SOLVER_ORTHOGONALIZE_POINTMARG)
	{
		// Have a look if prior is there
		bool haveFirstFrame = false;
		for(EFFrame* f : frames) if(f->frameID == 0) haveFirstFrame = true;

		if(!haveFirstFrame)
			orthogonalize(&b, &H);	// Orthogonalizes H and b to prevent numerical instability
	}

	HM += setting_margWeightFac * H;
	bM += setting_margWeightFac * b;

	if(setting_solverMode & SOLVER_ORTHOGONALIZE_FULL)
		orthogonalize(&bM, &HM);

	EFIndicesValid = false;
	makeIDX();
}


// Removes points that are marked for deletion
void EnergyFunctional::dropPointsF()
{
	for(EFFrame* f : frames)
	{
		for(int i = 0; i < (int)f->points.size(); i++)
		{
			EFPoint* p = f->points[i];
			if(p->stateFlag == EFPointStatus::PS_DROP)
			{
				removePoint(p);	// Removes the point from the optimization system
				i--;
			}
		}
	}

	EFIndicesValid = false;
	makeIDX();
}


// Removes the point from the optimization system
void EnergyFunctional::removePoint(EFPoint* p)
{
	// Remove all residuals associated with the point
	for(EFResidual* r : p->residualsAll)
		dropResidual(r);

	// The last point in the list replaces the position of the point being removed
	EFFrame* h = p->host;
	h->points[p->idxInPoints] = h->points.back();
	h->points[p->idxInPoints]->idxInPoints = p->idxInPoints;
	h->points.pop_back();

	nPoints--;
	p->data->efPoint = 0;

	EFIndicesValid = false;

	delete p;
}


// Apply orthogonalization to b and H by projecting onto the orthogonal complement of the nullspaces (it removes the influence of certain nullspaces)
void EnergyFunctional::orthogonalize(VecX* b, MatXX* H)
{
	// Decide to which nullspaces to orthogonalize
	std::vector<VecX> ns;
	ns.insert(ns.end(), lastNullspaces_pose.begin(), lastNullspaces_pose.end());
	ns.insert(ns.end(), lastNullspaces_scale.begin(), lastNullspaces_scale.end());

	// Make Nullspaces matrix
	MatXX N(ns[0].rows(), ns.size());
	for(unsigned int i = 0; i < ns.size(); i++)
		N.col(i) = ns[i].normalized();

	// Compute Npi := N * (N' * N)^-1 = pseudo inverse of N
	Eigen::JacobiSVD<MatXX> svdNN(N, Eigen::ComputeThinU | Eigen::ComputeThinV);

	VecX SNN = svdNN.singularValues();
	double minSv = 1e10, maxSv = 0;
	for(int i = 0; i < SNN.size(); i++)
	{
		if(SNN[i] < minSv) minSv = SNN[i];
		if(SNN[i] > maxSv) maxSv = SNN[i];
	}
	for(int i = 0; i < SNN.size(); i++)
		{ if(SNN[i] > setting_solverModeDelta*maxSv) SNN[i] = 1.0 / SNN[i]; else SNN[i] = 0; }

	MatXX Npi = svdNN.matrixU() * SNN.asDiagonal() * svdNN.matrixV().transpose(); 	// [dim] x 9.
	MatXX NNpiT = N * Npi.transpose(); 	// [dim] x [dim].
	MatXX NNpiTS = 0.5 * (NNpiT + NNpiT.transpose());	// = N * (N' * N)^-1 * N'.

	// Applying Orthogonalization
	if(b!=0) *b -= NNpiTS * *b;
	if(H!=0) *H -= NNpiTS * *H * NNpiTS;
}


void EnergyFunctional::solveSystemF(int iteration, double lambda, CalibHessian* HCalib)
{
	if(setting_solverMode & SOLVER_USE_GN) lambda = 0;
	if(setting_solverMode & SOLVER_FIX_LAMBDA) lambda = 1e-5;

	assert(EFDeltaValid);
	assert(EFAdjointsValid);
	assert(EFIndicesValid);

	MatXX HL_top, HA_top, H_sc;
	VecX  bL_top, bA_top, bM_top, b_sc;

	// Update H and b matrices for Gauss-Newton optimization
	accumulateAF_MT(HA_top, bA_top, multiThreading);	// Accumulates & shifts A / Accumulates data related to active points and frames, and builds up the Hessian matrix (H) and residual vector (b)
	accumulateLF_MT(HL_top, bL_top, multiThreading);	// Accumulates & shifts L / Accumulates linearized point and frame contributions, and builds up the Hessian matrix (H) and residual vector (b)
	accumulateSCF_MT(H_sc, b_sc, multiThreading);		// Accumulates the lower part of the Hessian using the Schur complement approach, and updates the Hessian matrix (H) and residual vector (b)

	bM_top = (bM + HM * getStitchedDeltaF());

	MatXX HFinal_top;
	VecX bFinal_top;

	if(setting_solverMode & SOLVER_ORTHOGONALIZE_SYSTEM)
	{
		// Have a look if prior is there
		bool haveFirstFrame = false;
		for(EFFrame* f : frames) if(f->frameID == 0) haveFirstFrame = true;

		MatXX HT_act = HL_top + HA_top - H_sc;
		VecX bT_act  = bL_top + bA_top - b_sc;

		if(!haveFirstFrame)
			orthogonalize(&bT_act, &HT_act);	// Apply orthogonalization to b and H by projecting onto the orthogonal complement of the nullspaces

		HFinal_top = HT_act + HM;
		bFinal_top = bT_act + bM_top;

		lastHS = HFinal_top;
		lastbS = bFinal_top;

		for(int i = 0; i < 8 * nFrames + CPARS; i++) HFinal_top(i,i) *= (1 + lambda);
	}
	else
	{
		HFinal_top = HL_top + HM + HA_top;
		bFinal_top = bL_top + bM_top + bA_top - b_sc;

		lastHS = HFinal_top - H_sc;
		lastbS = bFinal_top;

		for(int i = 0; i < 8 * nFrames + CPARS; i++) HFinal_top(i,i) *= (1 + lambda);
		HFinal_top -= H_sc * (1.0f / (1 + lambda));
	}

	VecX x;	// Increment step vector for the parameters
	if(setting_solverMode & SOLVER_SVD)
	{
		VecX SVecI = HFinal_top.diagonal().cwiseSqrt().cwiseInverse();
		MatXX HFinalScaled = SVecI.asDiagonal() * HFinal_top * SVecI.asDiagonal();
		VecX bFinalScaled  = SVecI.asDiagonal() * bFinal_top;
		Eigen::JacobiSVD<MatXX> svd(HFinalScaled, Eigen::ComputeThinU | Eigen::ComputeThinV);

		VecX S = svd.singularValues();
		double minSv = 1e10, maxSv = 0;
		for(int i = 0; i < S.size(); i++)
		{
			if(S[i] < minSv) minSv = S[i];
			if(S[i] > maxSv) maxSv = S[i];
		}

		VecX Ub = svd.matrixU().transpose() * bFinalScaled;
		int setZero = 0;
		for(int i = 0; i < Ub.size(); i++)
		{
			if(S[i] < setting_solverModeDelta * maxSv)
			{ Ub[i] = 0; setZero++; }

			if((setting_solverMode & SOLVER_SVD_CUT7) && (i >= Ub.size() - 7))
			{ Ub[i] = 0; setZero++; }

			else Ub[i] /= S[i];
		}
		x = SVecI.asDiagonal() * svd.matrixV() * Ub;
	}
	else
	{
		VecX SVecI = (HFinal_top.diagonal() + VecX::Constant(HFinal_top.cols(), 10)).cwiseSqrt().cwiseInverse();
		MatXX HFinalScaled = SVecI.asDiagonal() * HFinal_top * SVecI.asDiagonal();
		x = SVecI.asDiagonal() * HFinalScaled.ldlt().solve(SVecI.asDiagonal() * bFinal_top);//  SVec.asDiagonal() * svd.matrixV() * Ub;
	}

	if((setting_solverMode & SOLVER_ORTHOGONALIZE_X) || (iteration >= 2 && (setting_solverMode & SOLVER_ORTHOGONALIZE_X_LATER)))
	{
		VecX xOld = x;
		orthogonalize(&x, 0);
	}

	lastX = x;

	//resubstituteF(x, HCalib);
	currentLambda = lambda;
	resubstituteF_MT(x, HCalib, multiThreading);	// Applies the computed optimization step to update frame states and calibration parameters, adjusts pairwise geometric and photometric transformations
	currentLambda = 0;
}


// Give new IDs to the remaining keyframes
void EnergyFunctional::makeIDX()
{
	// Give new IDs to the keyframes
	for(unsigned int idx = 0; idx < frames.size(); idx++)
		frames[idx]->idx = idx;

	allPoints.clear();

	for(EFFrame* f : frames)
		for(EFPoint* p : f->points)
		{
			allPoints.push_back(p);
			// Set new given IDs to host and target frames for all residuals of all points of the keyframes
			for(EFResidual* r : p->residualsAll)
			{
				r->hostIDX = r->host->idx;
				r->targetIDX = r->target->idx;
			}
		}

	EFIndicesValid = true;
}


// Generate a concatenated state difference vector including calibration parameters and per-frame pose corrections
VecX EnergyFunctional::getStitchedDeltaF() const
{
	VecX d = VecX(CPARS + nFrames * 8);	// CPARS camera parameters and each frame contributes 8 variables (6 for the pose and 2 for lighting and exposure)
	d.head<CPARS>() = cDeltaF.cast<double>();
	for(int h = 0; h < nFrames; h++) d.segment<8>(CPARS + 8 * h) = frames[h]->delta;
	return d;
}

}
