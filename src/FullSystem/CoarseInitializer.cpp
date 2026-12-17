/**
* @brief Definition of the class CoarseInitializer.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file CoarseInitializer.cpp
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#include "FullSystem/CoarseInitializer.h"
#include "FullSystem/FullSystem.h"
#include "FullSystem/HessianBlocks.h"
#include "FullSystem/Residuals.h"
#include "FullSystem/PixelSelector.h"
#include "FullSystem/PixelSelector2.h"
#include "FullSystem/ResidualProjections.h"
#include "util/nanoflann.h"

#if !defined(__SSE3__) && !defined(__SSE2__) && !defined(__SSE1__)
#include "SSE2NEON.h"
#endif

namespace prism_vo
{

CoarseInitializer::CoarseInitializer(int ww, int hh) : thisToNext_aff(0, 0), thisToNext(SE3())
{
	for(int lvl = 0; lvl < pyrLevelsUsed; lvl++)
	{
		points[lvl] = 0;
		numPoints[lvl] = 0;
	}

	JbBuffer = new Vec10f[ww*hh];
	JbBuffer_new = new Vec10f[ww*hh];

	frameID = -1;
	fixAffine = true;
	printDebug = false;

	wM.diagonal()[0] = wM.diagonal()[1] = wM.diagonal()[2] = SCALE_XI_ROT;
	wM.diagonal()[3] = wM.diagonal()[4] = wM.diagonal()[5] = SCALE_XI_TRANS;
	wM.diagonal()[6] = SCALE_A;
	wM.diagonal()[7] = SCALE_B;
}


CoarseInitializer::~CoarseInitializer()
{
	for(int lvl = 0; lvl < pyrLevelsUsed; lvl++)
	{
		if(points[lvl] != 0) delete[] points[lvl];
	}

	delete[] JbBuffer;
	delete[] JbBuffer_new;
}


bool CoarseInitializer::trackFrame(FrameHessian* newFrameHessian, std::vector<IOWrap::Output3DWrapper*> &wraps)
{
	newFrame = newFrameHessian;

	for(IOWrap::Output3DWrapper* ow : wraps)
		ow->pushLiveFrame(newFrameHessian);

	int maxIterations[] = {5, 5, 10, 30, 50};

	alphaK = 2.5 * 2.5;	//*freeDebugParam1*freeDebugParam1;
	alphaW = 150 * 150;	//*freeDebugParam2*freeDebugParam2;
	regWeight = 0.8;	//*freeDebugParam4;
	couplingWeight = 1;	//*freeDebugParam5;

	if(!snapped)
	{
		thisToNext.translation().setZero();

		// Initialize all points of all pyramid levels with idepth, iR and lastHessian for the new view
		for(int lvl = 0; lvl < pyrLevelsUsed; lvl++)
		{
			int npts = numPoints[lvl];
			Pnt* ptsl = points[lvl];

			for(int i = 0; i < npts; i++)
			{
				int idx = ptsl[i].u + ptsl[i].v * w[lvl];	// Get the position of the pixel in the image
				if(setting_initialize_with_depth_map && newFrame->dIpDepth[lvl][idx][0] > 0.0) ptsl[i].idepth_new = ptsl[i].iR = newFrame->dIpDepth[lvl][idx][0];
				else if(setting_initialize_with_depth_map) ptsl[i].idepth_new = ptsl[i].iR = 0.0001;
				else ptsl[i].idepth_new = ptsl[i].iR = 1;	// idepth_new is the depth in the new image (compared to idepth from the previous image)
				ptsl[i].lastHessian = 0;
			}
		}
	}

	SE3 refToNew_current = thisToNext;
	AffLight refToNew_aff_current = thisToNext_aff;

	if(firstFrame->ab_exposure > 0 && newFrame->ab_exposure > 0)
		refToNew_aff_current = AffLight(logf(newFrame->ab_exposure / firstFrame->ab_exposure), 0); // Coarse approximation

	Vec3f latestRes = Vec3f::Zero();

	// Start with the coarsest level of the pyramid
	for(int lvl = pyrLevelsUsed - 1; lvl >= 0; lvl--)
	{
		// Get idepth from points one pyramid level above
		if(lvl < pyrLevelsUsed - 1)
			propagateDown(lvl + 1);

		Mat88f H, Hsc; Vec8f b, bsc;
		// Set energy to 0 and initialize new idepth
		resetPoints(lvl);
		// Calculate residuals and H and b
		Vec3f resOld = calcResAndGS(lvl, H, b, Hsc, bsc, refToNew_current, refToNew_aff_current, false);
		// Write new calculated values to the current variables
		applyStep(lvl);

		float lambda = 0.1;
		float eps = 1e-4;
		int fails = 0;

		if(printDebug)
		{
			printf("lvl %d, it %d (l=%f) %s: %.3f+%.5f -> %.3f+%.5f (%.3f->%.3f) (|inc| = %f)! \t",
					lvl, 0, lambda,
					"INITIA",
					sqrtf((float)(resOld[0] / resOld[2])),
					sqrtf((float)(resOld[1] / resOld[2])),
					sqrtf((float)(resOld[0] / resOld[2])),
					sqrtf((float)(resOld[1] / resOld[2])),
					(resOld[0] + resOld[1]) / resOld[2],
					(resOld[0] + resOld[1]) / resOld[2],
					0.0f);
			std::cout << refToNew_current.log().transpose() << " AFF " << refToNew_aff_current.vec().transpose() <<"\n";
		}

		// Stop if transformation is to big or maximal number of iterations is reached or calculation failed
		int iteration = 0;
		while(true)
		{
			// New hessian matrix for Levenberg-Marquardt
			Mat88f Hl = H;
			for(int i = 0; i < 8; i++) Hl(i, i) *= (1 + lambda);
			Hl -= Hsc * (1 / (1 + lambda));
			Vec8f bl = b - bsc * (1 / (1 + lambda));

			Hl = wM * Hl * wM * (0.01f / (w[lvl] * h[lvl]));
			bl = wM * bl * (0.01f / (w[lvl] * h[lvl]));

			// inc contains the transformation data from the previous pose to the current pose
			Vec8f inc;
			if(fixAffine)
			{
				inc.head<6>() = -(wM.toDenseMatrix().topLeftCorner<6,6>() * (Hl.topLeftCorner<6,6>().ldlt().solve(bl.head<6>())));
				inc.tail<2>().setZero();
			}
			else
				inc = -(wM * (Hl.ldlt().solve(bl)));	// =-H^-1 * b

			SE3 refToNew_new = SE3::exp(inc.head<6>().cast<double>()) * refToNew_current;
			AffLight refToNew_aff_new = refToNew_aff_current;
			refToNew_aff_new.a += inc[6];
			refToNew_aff_new.b += inc[7];
			doStep(lvl, lambda, inc);	// Add a step to idepth for the next iteration of projection

			Mat88f H_new, Hsc_new; Vec8f b_new, bsc_new;
			Vec3f resNew = calcResAndGS(lvl, H_new, b_new, Hsc_new, bsc_new, refToNew_new, refToNew_aff_new, false);
			Vec3f regEnergy = calcEC(lvl);	// Calculate old and new difference between the inverse depth and iR

			float eTotalNew = (resNew[0] + resNew[1] + regEnergy[1]);
			float eTotalOld = (resOld[0] + resOld[1] + regEnergy[0]);

			bool accept = eTotalOld > eTotalNew;

			if(printDebug)
			{
				printf("lvl %d, it %d (l=%f) %s: %.5f + %.5f + %.5f -> %.5f + %.5f + %.5f (%.2f->%.2f) (|inc| = %f)! \t",
						lvl, iteration, lambda,
						(accept ? "ACCEPT" : "REJECT"),
						sqrtf((float)(resOld[0] / resOld[2])),
						sqrtf((float)(regEnergy[0] / regEnergy[2])),
						sqrtf((float)(resOld[1] / resOld[2])),
						sqrtf((float)(resNew[0] / resNew[2])),
						sqrtf((float)(regEnergy[1] / regEnergy[2])),
						sqrtf((float)(resNew[1] / resNew[2])),
						eTotalOld / resNew[2],
						eTotalNew / resNew[2],
						inc.norm());
				std::cout << refToNew_new.log().transpose() << " AFF " << refToNew_aff_new.vec().transpose() <<"\n";
			}

			if(accept)
			{
				// Apply new values
				if(resNew[1] == alphaK * numPoints[lvl])	// Energy is saturated, the result is not plausible
					snapped = true;
				H = H_new;
				b = b_new;
				Hsc = Hsc_new;
				bsc = bsc_new;
				resOld = resNew;
				refToNew_aff_current = refToNew_aff_new;
				refToNew_current = refToNew_new;
				applyStep(lvl);
				optReg(lvl);	// Calculate value of point->iR with the values of the nearest neighbors to smooth the values
				lambda *= 0.5;
				fails = 0;
				if(lambda < 0.0001) lambda = 0.0001;
			}
			else
			{
				fails++;
				lambda *= 4;
				if(lambda > 10000) lambda = 10000;
			}

			bool quitOpt = false;

			if(!(inc.norm() > eps) || iteration >= maxIterations[lvl] || fails >= 2)
			{
				Mat88f H, Hsc; Vec8f b, bsc;

				quitOpt = true;
			}

			if(quitOpt) break;
			iteration++;
		}

		latestRes = resOld;
	}

	thisToNext = refToNew_current;
	thisToNext_aff = refToNew_aff_current;

	for(int i = 0; i < pyrLevelsUsed - 1; i++)
		propagateUp(i);

	frameID++;
	if(!snapped) snappedAt = 0;

	if(snapped && snappedAt == 0)
		snappedAt = frameID;

	debugPlot(0, wraps);

	return snapped && frameID > snappedAt + 5;
}


void CoarseInitializer::debugPlot(int lvl, std::vector<IOWrap::Output3DWrapper*> &wraps)
{
	bool needCall = false;
	for(IOWrap::Output3DWrapper* ow : wraps)
		needCall = needCall || ow->needPushDepthImage();
	if(!needCall) return;

	int wl = w[lvl], hl = h[lvl];
	Eigen::Vector3f* colorRef = firstFrame->dIp[lvl];

	MinimalImageB3 iRImg(wl, hl);

	for(int i = 0; i < wl * hl; i++)
		iRImg.at(i) = Vec3b(colorRef[i][0], colorRef[i][0], colorRef[i][0]);

	int npts = numPoints[lvl];

	float nid = 0, sid = 0;
	for(int i = 0; i < npts; i++)
	{
		Pnt* point = points[lvl] + i;
		if(point->isGood)
		{
			nid++;
			sid += point->iR;
		}
	}
	float fac = nid / sid;

	for(int i = 0; i < npts; i++)
	{
		Pnt* point = points[lvl] + i;

		if(!point->isGood)
			iRImg.setPixel9(point->u + 0.5f, point->v + 0.5f, Vec3b(0, 0, 0));

		else
			iRImg.setPixel9(point->u + 0.5f, point->v + 0.5f, makeRainbow3B(point->iR * fac));
	}

	//IOWrap::displayImage("idepth-R", &iRImg, false);
	for(IOWrap::Output3DWrapper* ow : wraps)
		ow->pushDepthImage(&iRImg);
}


// Calculates residual, Hessian and Hessian-block needed for re-substituting depth
Vec3f CoarseInitializer::calcResAndGS(
		int lvl, Mat88f &H_out, Vec8f &b_out,
		Mat88f &H_out_sc, Vec8f &b_out_sc,
		const SE3 &refToNew, AffLight refToNew_aff,
		bool plot)
{
	int wl = w[lvl], hl = h[lvl];
	Eigen::Vector3f* colorRef = firstFrame->dIp[lvl];
	Eigen::Vector3f* colorNew = newFrame->dIp[lvl];

	Mat33f R = refToNew.rotationMatrix().cast<float>();
	Vec3f t = refToNew.translation().cast<float>();
	Eigen::Vector2f r2new_aff = Eigen::Vector2f(exp(refToNew_aff.a), refToNew_aff.b);

	float fxl = fx[lvl];
	float fyl = fy[lvl];
	float cxl = cx[lvl];
	float cyl = cy[lvl];

	Accumulator11 E;
	acc9.initialize();
	E.initialize();

	int npts = numPoints[lvl];
	Pnt* ptsl = points[lvl];

	for(int i = 0; i < npts; i++)
	{
		Pnt* point = ptsl + i;

		point->maxstep = 1e10;

		if(!point->isGood)
		{
			E.updateSingle((float)(point->energy[0]));
			point->energy_new = point->energy;
			point->isGood_new = false;
			continue;
		}

		VecNRf dp0;
		VecNRf dp1;
		VecNRf dp2;
		VecNRf dp3;
		VecNRf dp4;
		VecNRf dp5;
		VecNRf dp6;
		VecNRf dp7;
		VecNRf dd;
		VecNRf r;
		JbBuffer_new[i].setZero();

		// Sum over all residuals from the pattern
		bool isGood = true;
		float energy = 0;

		// The pattern is a multi-pixel scheme to consider several pixels instead of a single one, which can be disturbed by noise
		for(int idx = 0; idx < patternNum; idx++)
		{
			int dx = patternP[idx][0];
			int dy = patternP[idx][1];

			// // Project point to new frame
			float drescale, u, v, Ku, Kv, new_idepth;
			Vec3f KliP;
			bool projIsGood;
			if(setting_use_plenoptic_model) projIsGood = projectPointPlenoptic(point->u, point->v, point->idepth_new, dx, dy, Hcalib, R, t,
													drescale, u, v, Ku, Kv, KliP, new_idepth, lvl);

			else projIsGood = projectPoint(point->u, point->v, point->idepth_new, dx, dy, Hcalib, R, t,
								drescale, u, v, Ku, Kv, KliP, new_idepth, lvl);

			// OOB
			if(!((Ku > 1 && Kv > 1 && Ku < wl - 2 && Kv < hl - 2 && new_idepth > 0) && projIsGood))
			{
				isGood = false;
				break;
			}

			Vec3f hitColor = getInterpolatedElement33(colorNew, Ku, Kv, wl);

			float rlR = getInterpolatedElement31(colorRef, point->u + dx, point->v + dy, wl);

			if(!std::isfinite(rlR) || !std::isfinite((float)hitColor[0]))
			{
				isGood = false;
				break;
			}

			// Residual between the value of the pixel projected from the first image and the value of the pixel in the second image
			float residual = hitColor[0] - r2new_aff[0] * rlR - r2new_aff[1];
			float hw = fabs(residual) < setting_huberTH ? 1 : setting_huberTH / fabs(residual);	// Apply Huber norm
			energy += hw * residual * residual * (2 - hw);

			float dxdd = (t[0] - t[2] * u) * drescale;
			float dydd = (t[1] - t[2] * v) * drescale;

			if(hw < 1) hw = sqrtf(hw);

			float dxInterp = hw * hitColor[1] * fxl;
			float dyInterp = hw * hitColor[2] * fyl;

			// Jacobian entries for the initialization

			// Derivatives pose
			dp0[idx] = new_idepth * dxInterp;
			dp1[idx] = new_idepth * dyInterp;
			dp2[idx] = -new_idepth * (u * dxInterp + v * dyInterp);
			dp3[idx] = -u * v * dxInterp - (1 + v * v) * dyInterp;
			dp4[idx] = (1 + u * u) * dxInterp + u * v * dyInterp;
			dp5[idx] = -v * dxInterp + u * dyInterp;

			// Derivatives affine parameters
			dp6[idx] = - hw * r2new_aff[0] * rlR;
			dp7[idx] = - hw * 1;

			// Derivative inverse depth
			dd[idx] = dxInterp * dxdd + dyInterp * dydd;

			// Residual
			r[idx] = hw * residual;

			// Limit step size
			float maxstep = 1.0f / Vec2f(dxdd * fxl, dydd * fyl).norm();
			if(maxstep < point->maxstep) point->maxstep = maxstep;

			// Immediately compute dp*dd' and dd*dd' in JbBuffer1
			// Buffers for H and b
			JbBuffer_new[i][0] += dp0[idx] * dd[idx];
			JbBuffer_new[i][1] += dp1[idx] * dd[idx];
			JbBuffer_new[i][2] += dp2[idx] * dd[idx];
			JbBuffer_new[i][3] += dp3[idx] * dd[idx];
			JbBuffer_new[i][4] += dp4[idx] * dd[idx];
			JbBuffer_new[i][5] += dp5[idx] * dd[idx];
			JbBuffer_new[i][6] += dp6[idx] * dd[idx];
			JbBuffer_new[i][7] += dp7[idx] * dd[idx];
			JbBuffer_new[i][8] += r[idx]   * dd[idx];
			JbBuffer_new[i][9] += dd[idx]  * dd[idx];
		}

		if(!isGood || energy > point->outlierTH * 20)
		{
			E.updateSingle((float)(point->energy[0]));
			point->isGood_new = false;
			point->energy_new = point->energy;
			continue;
		}

		// Add into energy
		E.updateSingle(energy);
		point->isGood_new = true;
		point->energy_new[0] = energy;

		// Update Hessian matrix
		for(int i = 0; i + 3 < patternNum; i += 4)
			acc9.updateSSE(
					_mm_load_ps(((float*)(&dp0)) + i),
					_mm_load_ps(((float*)(&dp1)) + i),
					_mm_load_ps(((float*)(&dp2)) + i),
					_mm_load_ps(((float*)(&dp3)) + i),
					_mm_load_ps(((float*)(&dp4)) + i),
					_mm_load_ps(((float*)(&dp5)) + i),
					_mm_load_ps(((float*)(&dp6)) + i),
					_mm_load_ps(((float*)(&dp7)) + i),
					_mm_load_ps(((float*)(&r))   + i));

		// This is only used if patternNum is not a multiple of 4
		for(int i = ((patternNum >> 2) << 2); i < patternNum; i++)
			acc9.updateSingle(
					(float)dp0[i], (float)dp1[i], (float)dp2[i], (float)dp3[i],
					(float)dp4[i], (float)dp5[i], (float)dp6[i], (float)dp7[i],
					(float)r[i]);
	}

	// Calculate the total aggregated count
	E.finish();
	acc9.finish();

	// Calculate alpha energy, and decide if we cap it
	Accumulator11 EAlpha;
	EAlpha.initialize();
	for(int i = 0; i < npts; i++)
	{
		Pnt* point = ptsl + i;
		if(!point->isGood_new)
		{
			E.updateSingle((float)(point->energy[1]));
		}
		else
		{
			/*if(useDepthData) point->energy_new[1] = 0;
			else */point->energy_new[1] = (point->idepth_new - 1) * (point->idepth_new - 1);
			E.updateSingle((float)(point->energy_new[1]));
		}
	}

	EAlpha.finish();
	float alphaEnergy = alphaW * (EAlpha.A + refToNew.translation().squaredNorm() * npts);

	//printf("AE = %f * %f + %f\n", alphaW, EAlpha.A, refToNew.translation().squaredNorm() * npts);

	// Compute alpha opt
	float alphaOpt;
	if(alphaEnergy > alphaK * npts)
	{
		alphaOpt = 0;
		alphaEnergy = alphaK * npts;
	}
	else
	{
		alphaOpt = alphaW;
	}

	acc9SC.initialize();
	for(int i = 0; i < npts; i++)
	{
		Pnt* point = ptsl + i;

		if(!point->isGood_new)
			continue;

		point->lastHessian_new = JbBuffer_new[i][9];

		/*if(useDepthData) JbBuffer_new[i][8] += alphaOpt;
		else */JbBuffer_new[i][8] += alphaOpt * (point->idepth_new - 1);
		JbBuffer_new[i][9] += alphaOpt;

		if(alphaOpt == 0)
		{
			JbBuffer_new[i][8] += couplingWeight * (point->idepth_new - point->iR);
			JbBuffer_new[i][9] += couplingWeight;
		}

		JbBuffer_new[i][9] = 1 / (1 + JbBuffer_new[i][9]);
		acc9SC.updateSingleWeighted(
				(float)JbBuffer_new[i][0], (float)JbBuffer_new[i][1], (float)JbBuffer_new[i][2], (float)JbBuffer_new[i][3],
				(float)JbBuffer_new[i][4], (float)JbBuffer_new[i][5], (float)JbBuffer_new[i][6], (float)JbBuffer_new[i][7],
				(float)JbBuffer_new[i][8], (float)JbBuffer_new[i][9]);
	}

	acc9SC.finish();

	//printf("nelements in H: %d, in E: %d, in Hsc: %d / 9!\n", (int)acc9.num, (int)E.num, (int)acc9SC.num*9);
	H_out = acc9.H.topLeftCorner<8,8>();// / acc9.num;
	b_out = acc9.H.topRightCorner<8,1>();// / acc9.num;
	H_out_sc = acc9SC.H.topLeftCorner<8,8>();// / acc9.num;
	b_out_sc = acc9SC.H.topRightCorner<8,1>();// / acc9.num;

	H_out(0, 0) += alphaOpt * npts;
	H_out(1, 1) += alphaOpt * npts;
	H_out(2, 2) += alphaOpt * npts;

	Vec3f tlog = refToNew.log().head<3>().cast<float>();
	b_out[0] += tlog[0] * alphaOpt * npts;
	b_out[1] += tlog[1] * alphaOpt * npts;
	b_out[2] += tlog[2] * alphaOpt * npts;

	return Vec3f(E.A, alphaEnergy , E.num);
}


// Calculate old and new difference between the inverse depth and iR
Vec3f CoarseInitializer::calcEC(int lvl)
{
	if(!snapped) return Vec3f(0, 0, numPoints[lvl]);
	AccumulatorX<2> E;
	E.initialize();
	int npts = numPoints[lvl];

	for(int i = 0; i < npts; i++)
	{
		Pnt* point = points[lvl] + i;
		if(!point->isGood_new) continue;
		float rOld = (point->idepth - point->iR);
		float rNew = (point->idepth_new - point->iR);
		E.updateNoWeight(Vec2f(rOld * rOld, rNew * rNew));

		//printf("%f %f %f!\n", point->idepth, point->idepth_new, point->iR);
	}
	E.finish();

	//printf("ER: %f %f %f!\n", couplingWeight*E.A1m[0], couplingWeight*E.A1m[1], (float)E.num.numIn1m);
	return Vec3f(couplingWeight * E.A1m[0], couplingWeight * E.A1m[1], E.num);
}


// Calculate value of point->iR with the values of the nearest neighbors to smooth the values (iR is a regularized or smoothed version of idepth)
void CoarseInitializer::optReg(int lvl)
{
	int npts = numPoints[lvl];
	Pnt* ptsl = points[lvl];

	// If not snapped, directly assign iR = 1 to all points and return
	if(!snapped)
	{
		for(int i = 0; i < npts; i++)
		{
			int idx = ptsl[i].u + ptsl[i].v * w[lvl];	// Get the position of the pixel in the image
			if(setting_initialize_with_depth_map && newFrame->dIpDepth[lvl][idx][0] > 0.0) ptsl[i].iR = newFrame->dIpDepth[lvl][idx][0];
			else if(setting_initialize_with_depth_map) ptsl[i].iR = 0.0001;
			else ptsl[i].iR = 1;
		}
		return;
	}

	// For all points of the image level
	for(int i = 0; i < npts; i++)
	{
		Pnt* point = ptsl + i;
		if(!point->isGood) continue;

		float idnn[10];
		int nnn = 0;
		// For the 10 nearest neighbors
		for(int j = 0; j < 10; j++)
		{
			if(point->neighbors[j] == -1) continue;
			Pnt* other = ptsl + point->neighbors[j];
			if(!other->isGood) continue;
			idnn[nnn] = other->iR;
			nnn++;
		}

		// New value for point->iR
		if(nnn > 2)
		{
			std::nth_element(idnn, idnn + nnn / 2, idnn + nnn);	// Find the median of the valid iR values of the neighbors
			point->iR = (1 - regWeight) * point->idepth + regWeight * idnn[nnn / 2];	// Apply a weighted average of the current idepth and the median of the iR values of the neighbors
		}
	}
}


// Set values to parent of the image above in the pyramid
void CoarseInitializer::propagateUp(int srcLvl)
{
	assert(srcLvl + 1 < pyrLevelsUsed);
	// Set idepth of target

	int nptss= numPoints[srcLvl];
	int nptst= numPoints[srcLvl + 1];
	Pnt* ptss = points[srcLvl];		// Points of the current pyramid level
	Pnt* ptst = points[srcLvl + 1];	// Points of the smaller image in the pyramid

	// Set to zero
	for(int i = 0; i < nptst; i++)
	{
		Pnt* parent = ptst + i;
		parent->iR = 0;
		parent->iRSumNum = 0;
	}

	for(int i = 0; i < nptss; i++)
	{
		Pnt* point = ptss + i;
		if(!point->isGood) continue;

		Pnt* parent = ptst + point->parent;
		parent->iR += point->iR * point->lastHessian;
		parent->iRSumNum += point->lastHessian;
	}

	for(int i = 0; i < nptst; i++)
	{
		Pnt* parent = ptst + i;
		if(parent->iRSumNum > 0)
		{
			parent->idepth = parent->iR = (parent->iR / parent->iRSumNum);
			parent->isGood = true;
		}
	}

	optReg(srcLvl + 1);	// Calculate value of point->iR with the values of the nearest neighbors to smooth the values
}


// Get idepth from points one pyramid level above
void CoarseInitializer::propagateDown(int srcLvl)
{
	assert(srcLvl > 0);
	// set idepth of target

	int nptst = numPoints[srcLvl - 1];
	Pnt* ptss = points[srcLvl];		// Points of the current pyramid level
	Pnt* ptst = points[srcLvl - 1];	// Points of the bigger image in the pyramid

	for(int i = 0; i < nptst; i++)
	{
		Pnt* point = ptst + i;
		Pnt* parent = ptss + point->parent;	// The parent is the closest point one pyramid level above

		if(!parent->isGood || parent->lastHessian < 0.1) continue;
		if(!point->isGood)
		{
			point->iR = point->idepth = point->idepth_new = parent->iR;
			point->isGood = true;
			point->lastHessian = 0;
		}
		else
		{
			float newiR = (point->iR * point->lastHessian * 2 + parent->iR * parent->lastHessian) / (point->lastHessian * 2 + parent->lastHessian);
			point->iR = point->idepth = point->idepth_new = newiR;
		}
	}

	optReg(srcLvl - 1);	// Calculate value of point->iR with the values of the nearest neighbors to smooth the values
}


// Find points in all pyramid levels and initialize the points (idepth, energy, hessian etc.) and find nearest neighbors
void CoarseInitializer::setFirst(CalibHessian* HCalib, FrameHessian* newFrameHessian)
{
	makeK(HCalib);	// Calculate the K matrix for all levels of the pyramid
	firstFrame = newFrameHessian;

	PixelSelector sel(w[0], h[0]);

	float* statusMap = new float[w[0] * h[0]];
	bool* statusMapB = new bool[w[0] * h[0]];
	bool* idepthMapAvailableB = new bool[w[0] * h[0]];
	bool* idepthMapSelectedB = new bool[w[0] * h[0]];
	bool* idepthMapAvailableBl = new bool[w[0] * h[0]];
	bool* idepthMapSelectedBl = new bool[w[0] * h[0]];

	float densities[] = {0.03, 0.05, 0.15, 0.5, 1};

	for(int lvl = 0; lvl < pyrLevelsUsed; lvl++)
	{
		// Select points and get number of good points
		sel.currentPotential = 3;
		int npts;
		if(lvl == 0)
			npts = sel.makeMaps(firstFrame, statusMap, idepthMapAvailableB, idepthMapSelectedB, densities[lvl] * w[0] * h[0], 1,false, 2);	// Select points with enough gradient in the new frame and return the number of points
		else
			npts = makePixelStatus(firstFrame->dIp[lvl], firstFrame->dIpDepth[lvl], statusMapB, idepthMapAvailableBl, idepthMapSelectedBl, w[lvl], h[lvl], densities[lvl] * w[0] * h[0]);	// Select sparsified points with enough gradient in the image

		if(points[lvl] != 0) delete[] points[lvl];
		points[lvl] = new Pnt[npts];

		// Set idepth map to initially 1 everywhere
		int wl = w[lvl], hl = h[lvl];
		Pnt* pl = points[lvl];
		int nl = 0;

		// Keep the pattern in the image
		for(int y = patternPadding + 1; y < hl - patternPadding - 2; y++)
		for(int x = patternPadding + 1; x < wl - patternPadding - 2; x++)
		{
			//if(x==2) printf("y=%d!\n",y);
			if((lvl != 0 && statusMapB[x + y * wl]) || (lvl == 0 && statusMap[x + y * wl] != 0))
			{
				//assert(patternNum==9);
				pl[nl].u = x + 0.1;
				pl[nl].v = y + 0.1;

				// Take the position of the pixel in the current initial image
				int idx = x + y * wl;	// Get the position of the pixel in the image
				if(setting_initialize_with_depth_map && firstFrame->dIpDepth[lvl][idx][0] > 0.0) pl[nl].idepth = pl[nl].iR = firstFrame->dIpDepth[lvl][idx][0];
				else if(setting_initialize_with_depth_map) pl[nl].idepth = pl[nl].iR = 0.0001;
				else pl[nl].idepth = pl[nl].iR = 1;

				//pl[nl].iR = 1;
				pl[nl].isGood = true;
				pl[nl].energy.setZero();
				pl[nl].lastHessian = 0;
				pl[nl].lastHessian_new = 0;
				pl[nl].my_type = (lvl != 0) ? 1 : statusMap[x + y * wl];

				pl[nl].outlierTH = patternNum * setting_outlierTH;

				nl++;
				assert(nl <= npts);
			}
		}

		numPoints[lvl] = nl;
	}

	delete[] statusMap;
	delete[] statusMapB;

	makeNN();	// Find nearest neighbors and parents for the points

	thisToNext = SE3();
	snapped = false;
	frameID = snappedAt = 0;

	for(int i = 0; i < pyrLevelsUsed; i++)
		dGrads[i].setZero();
}


// Set energy to 0 and initialize new idepth
void CoarseInitializer::resetPoints(int lvl)
{
	Pnt* pts = points[lvl];
	int npts = numPoints[lvl];

	for(int i = 0; i < npts; i++)
	{
		pts[i].energy.setZero();
		// Initialize the inverse depth of the point from the new view
		int idx = pts[i].u + pts[i].v * w[lvl];	// Get the position of the pixel in the image
		if(setting_initialize_with_depth_map && newFrame->dIpDepth[lvl][idx][0] > 0.0) pts[i].idepth_new = newFrame->dIpDepth[lvl][idx][0];
		else pts[i].idepth_new = pts[i].idepth;

		// For the coarsetst pyramid level if the point is not good, then use the inverse depth of the nearest neighbors to initialize
		if(lvl == pyrLevelsUsed - 1 && !pts[i].isGood)
		{
			float snd = 0, sn = 0;

			// For the 10 nearest neighbors
			for(int n = 0; n < 10; n++)
			{
				if(pts[i].neighbors[n] == -1 || !pts[pts[i].neighbors[n]].isGood) continue;
				snd += pts[pts[i].neighbors[n]].iR;
				sn += 1;
			}

			// Set mean of the 10 nearest neighbors with values
			if(sn > 0)
			{
				pts[i].isGood = true;
				pts[i].iR = pts[i].idepth = pts[i].idepth_new = snd / sn;
			}
		}
	}
}


// Add a step to idepth for the next iteration of projection
void CoarseInitializer::doStep(int lvl, float lambda, Vec8f inc)
{
	const float maxPixelStep = 0.25;
	const float idMaxStep = 1e10;
	Pnt* pts = points[lvl];
	int npts = numPoints[lvl];

	for(int i = 0; i < npts; i++)
	{
		if(!pts[i].isGood) continue;

		float b = JbBuffer[i][8] + JbBuffer[i].head<8>().dot(inc);
		float step = - b * JbBuffer[i][9] / (1 + lambda);

		float maxstep = maxPixelStep * pts[i].maxstep;
		if(maxstep > idMaxStep) maxstep = idMaxStep;

		if(step >  maxstep) step = maxstep;
		if(step < -maxstep) step = -maxstep;

		float newIdepth = pts[i].idepth + step;
		if(newIdepth < 1e-3) newIdepth = 1e-3;
		if(newIdepth > 50) newIdepth = 50;
		pts[i].idepth_new = newIdepth;
	}
}


// Write new calculated values (energy, isGood, idepth, lastHessian) to the current variables
void CoarseInitializer::applyStep(int lvl)
{
	Pnt* pts = points[lvl];
	int npts = numPoints[lvl];
	for(int i = 0; i < npts; i++)
	{
		if(!pts[i].isGood)
		{
			pts[i].idepth = pts[i].idepth_new = pts[i].iR;
			continue;
		}
		pts[i].energy = pts[i].energy_new;
		pts[i].isGood = pts[i].isGood_new;
		pts[i].idepth = pts[i].idepth_new;
		pts[i].lastHessian = pts[i].lastHessian_new;
	}
	std::swap<Vec10f*>(JbBuffer, JbBuffer_new);
}


// Calculate the K matrix for all levels of the pyramid
void CoarseInitializer::makeK(CalibHessian* HCalib)
{
	this->Hcalib = HCalib;

	w[0] = wG[0];
	h[0] = hG[0];

	fx[0] = HCalib->fxl();
	fy[0] = HCalib->fyl();
	cx[0] = HCalib->cxl();
	cy[0] = HCalib->cyl();

	for (int level = 1; level < pyrLevelsUsed; ++ level)
	{
		w[level] = w[0] >> level;
		h[level] = h[0] >> level;
		fx[level] = fx[level-1] * 0.5;
		fy[level] = fy[level-1] * 0.5;
		cx[level] = (cx[0] + 0.5) / ((int)1<<level) - 0.5;
		cy[level] = (cy[0] + 0.5) / ((int)1<<level) - 0.5;
	}

	for (int level = 0; level < pyrLevelsUsed; ++ level)
	{
		K[level]  << fx[level], 0.0, cx[level], 0.0, fy[level], cy[level], 0.0, 0.0, 1.0;
		Ki[level] = K[level].inverse();
		fxi[level] = Ki[level](0,0);
		fyi[level] = Ki[level](1,1);
		cxi[level] = Ki[level](0,2);
		cyi[level] = Ki[level](1,2);
	}
}


// Find nearest neighbors and parents for the points
void CoarseInitializer::makeNN()
{
	const float NNDistFactor = 0.05;

	typedef nanoflann::KDTreeSingleIndexAdaptor<
			nanoflann::L2_Simple_Adaptor<float, FLANNPointcloud>,
			FLANNPointcloud,2> KDTree;

	// Build indices
	FLANNPointcloud pcs[PYR_LEVELS];
	KDTree* indexes[PYR_LEVELS];
	for(int i = 0; i < pyrLevelsUsed; i++)
	{
		pcs[i] = FLANNPointcloud(numPoints[i], points[i]);
		indexes[i] = new KDTree(2, pcs[i], nanoflann::KDTreeSingleIndexAdaptorParams(5));
		indexes[i]->buildIndex();
	}

	const int nn = 10;

	// Find NN & parents
	for(int lvl = 0; lvl < pyrLevelsUsed; lvl++)
	{
		Pnt* pts = points[lvl];
		int npts = numPoints[lvl];

		int ret_index[nn];
		float ret_dist[nn];
		nanoflann::KNNResultSet<float, int, int> resultSet(nn);
		nanoflann::KNNResultSet<float, int, int> resultSet1(1);

		for(int i = 0; i < npts; i++)
		{
			resultSet.init(ret_index, ret_dist);
			Vec2f pt = Vec2f(pts[i].u, pts[i].v);
			indexes[lvl]->findNeighbors(resultSet, (float*)&pt, nanoflann::SearchParams());
			int myidx = 0;
			float sumDF = 0;
			for(int k = 0; k < nn; k++)
			{
				pts[i].neighbors[myidx] = ret_index[k];
				float df = expf(-ret_dist[k] * NNDistFactor);
				sumDF += df;
				pts[i].neighborsDist[myidx] = df;
				assert(ret_index[k] >= 0 && ret_index[k] < npts);
				myidx++;
			}
			for(int k = 0; k < nn; k++)
				pts[i].neighborsDist[k] *= 10 / sumDF;

			if(lvl < pyrLevelsUsed - 1)
			{
				resultSet1.init(ret_index, ret_dist);
				pt = pt * 0.5f - Vec2f(0.25f, 0.25f);
				indexes[lvl + 1]->findNeighbors(resultSet1, (float*)&pt, nanoflann::SearchParams());

				pts[i].parent = ret_index[0];
				pts[i].parentDist = expf(-ret_dist[0] * NNDistFactor);

				assert(ret_index[0]>=0 && ret_index[0] < numPoints[lvl + 1]);
			}
			else
			{
				pts[i].parent = -1;
				pts[i].parentDist = -1;
			}
		}
	}

	// Done

	for(int i = 0; i < pyrLevelsUsed; i++)
		delete indexes[i];
}

}
