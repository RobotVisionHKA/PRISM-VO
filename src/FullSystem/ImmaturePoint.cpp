/**
* @brief Definition of the class ImmaturePoint.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file ImmaturePoint.cpp
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#include "FullSystem/ImmaturePoint.h"
#include "util/FrameShell.h"
#include "FullSystem/ResidualProjections.h"

namespace prism_vo
{

ImmaturePoint::ImmaturePoint(int u_, int v_, FrameHessian* host_, float type, bool depthAvailable, bool depthSelected, CalibHessian* HCalib)
: u(u_), v(v_), host(host_), my_type(type), has_depth_available(depthAvailable), has_depth_selected(depthSelected), idepth_min(0), idepth_max(NAN), lastTraceStatus(IPS_UNINITIALIZED)
{
	if(setting_initialize_with_depth_map && has_depth_selected)
	{
		int index = u + v * wG[0];
		idepth_min = host->dIDepth[index][0];
		idepth_max = host->dIDepth[index][0];
	}

	gradH.setZero();

	for(int idx = 0; idx < patternNum; idx++)
	{
		int dx = patternP[idx][0];
		int dy = patternP[idx][1];

		Vec3f ptc = getInterpolatedElement33BiLin(host->dI, u + dx, v + dy, wG[0]);

		color[idx] = ptc[0];
		if(!std::isfinite(color[idx])) {energyTH = NAN; return;}

		if(host->dIRGB) // Check that RGB data exists
		{
			Vec3b rgbF = getInterpolatedElement33BiLin(host->dIRGB, u + dx, v + dy, wG[0]);
			colorRGB[idx] = rgbF;
		}
		else
		{
			colorRGB[idx] = Vec3b(ptc[0],ptc[0],ptc[0]);
		}

		gradH += ptc.tail<2>() * ptc.tail<2>().transpose();

		if(setting_use_depth_residual && has_depth_selected)
		{
			weights_idepth[idx] = 1.0f;
			int idxiDepth = (u + dx) + (v + dy) * wG[0];
			float iDepthVariance_map = host->dIDepthVariance[idxiDepth][0];
			if(iDepthVariance_map > 65530) weights_idepth[idx] = 0.0f;
			else if(settings_use_depth_variance_weighting)
			{
				float iDepthVariance_iv = 1.0 - iDepthVariance_map / 65535.0;
				weights_idepth[idx] = 1.0f / sqrtf(iDepthVariance_iv);	// Use the standard deviation to have 1/sigma and weight the energy with 1/sigma^2
			}

			if(!std::isfinite(weights_idepth[idx]) || weights_idepth[idx] > 1e4f) weights_idepth[idx] = 0.0f;
		}

		weights[idx] = sqrtf(setting_outlierTHSumComponent / (setting_outlierTHSumComponent + ptc.tail<2>().squaredNorm()));
	}

	energyTH = patternNum * setting_outlierTH;
	energyTH *= setting_overallEnergyTHWeight * setting_overallEnergyTHWeight;

	quality = 10000;
}


ImmaturePoint::~ImmaturePoint()
{
}


// Projects the points in the current frame for the minimal and maximal depth.
/*
 * returns
 * * OOB -> point is optimized and marginalized
 * * UPDATED -> point has been updated
 * * SKIP -> point has not been updated
 */
ImmaturePointStatus ImmaturePoint::traceOn(FrameHessian* frame, const Mat33f &hostToFrame_rot, const Vec3f &hostToFrame_trans, const Mat33f &hostToFrame_KRKi, const Vec3f &hostToFrame_Kt, const Vec2f& hostToFrame_affine, CalibHessian* HCalib, bool debugPrint)
{
	if(lastTraceStatus == ImmaturePointStatus::IPS_OOB) return lastTraceStatus;

	debugPrint = false;
	float maxPixSearch = (wG[0] + hG[0]) * setting_maxPixSearch;

	if(debugPrint)
		printf("trace pt (%.1f %.1f) from frame %d to %d. Range %f -> %f. t %f %f %f!\n",
				u, v,
				host->shell->id, frame->shell->id,
				idepth_min, idepth_max,
				hostToFrame_Kt[0], hostToFrame_Kt[1], hostToFrame_Kt[2]);

	// ============== Project min and max. return if one of them is OOB ===================

	float uMin;
	float vMin;
	float drescaleMin, pt_uMin, pt_vMin, new_idepthMin;
	Vec3f KliPMin;
	bool projIsGood;

	// Projection of the point (u,v,1) in the current frame for the minimal depth
	if(setting_use_plenoptic_model && idepth_min != 0) projIsGood = projectPointPlenoptic(u, v, idepth_min, 0, 0, HCalib, hostToFrame_rot, hostToFrame_trans,
							drescaleMin, pt_uMin, pt_vMin, uMin, vMin, KliPMin, new_idepthMin);//////////

	else projIsGood = projectPoint(u, v, idepth_min, 0, 0, HCalib, hostToFrame_rot, hostToFrame_trans,
					drescaleMin, pt_uMin, pt_vMin, uMin, vMin, KliPMin, new_idepthMin);

	// Projection is out of border
	if(!((uMin > 4 && vMin > 4 && uMin < wG[0] - 5 && vMin < hG[0] - 5) && projIsGood))
	{
		if(debugPrint) printf("OOB uMin %f %f - %f %f %f (id %f-%f)!\n",
				u,v,uMin, vMin, (1/drescaleMin), idepth_min, idepth_max);
		lastTraceUV = Vec2f(-1,-1);
		lastTracePixelInterval = 0;
		return lastTraceStatus = ImmaturePointStatus::IPS_OOB;
	}

	float dist;
	float uMax;
	float vMax;

	float drescaleMax, pt_uMax, pt_vMax, new_idepthMax;
	Vec3f KliPMax;

	if(std::isfinite(idepth_max))
	{
		// Project point in the current frame for the maximal depth
		if(setting_use_plenoptic_model) projIsGood = projectPointPlenoptic(u, v, idepth_max, 0, 0, HCalib, hostToFrame_rot, hostToFrame_trans,
								drescaleMax, pt_uMax, pt_vMax, uMax, vMax, KliPMax, new_idepthMax);

		else projIsGood = projectPoint(u, v, idepth_max, 0, 0, HCalib, hostToFrame_rot, hostToFrame_trans,
						drescaleMax, pt_uMax, pt_vMax, uMax, vMax, KliPMax, new_idepthMax);

		// Projection is out of border
		if(!((uMax > 4 && vMax > 4 && uMax < wG[0] - 5 && vMax < hG[0] - 5) && projIsGood))
		{
			if(debugPrint) printf("OOB uMax  %f %f - %f %f!\n",u,v, uMax, vMax);
			lastTraceUV = Vec2f(-1,-1);
			lastTracePixelInterval=0;
			return lastTraceStatus = ImmaturePointStatus::IPS_OOB;
		}

		// ============== Check their distance. everything below 2px is OK (-> skip) ===================
		// Calculate the distance between the projection with the minimal depth and the maximal depth
		dist = (uMin - uMax) * (uMin - uMax) + (vMin - vMax) * (vMin - vMax);
		dist = sqrtf(dist);

		// The distance between the two projections is very small
		if(dist < setting_trace_slackInterval)
		{
			if(debugPrint)
				printf("TOO CERTAIN ALREADY (dist %f)!\n", dist);

			// If the depth is certain enough, take the mean between the max and the min values
			lastTraceUV = Vec2f(uMax + uMin, vMax + vMin) * 0.5;
			lastTracePixelInterval = dist;
			return lastTraceStatus = ImmaturePointStatus::IPS_SKIPPED;
		}
		assert(dist > 0);
	}
	else	// If no maximal depth is provided
	{
		// Set the distance between the projection with the minimal depth and the maximal depth to a value proportional to the image size
		dist = maxPixSearch;

		// Project to arbitrary depth to get direction
		if(setting_use_plenoptic_model) projIsGood = projectPointPlenoptic(u, v, 0.01, 0, 0, HCalib, hostToFrame_rot, hostToFrame_trans,
								drescaleMax, pt_uMax, pt_vMax, uMax, vMax, KliPMax, new_idepthMax);

		else projIsGood = projectPoint(u, v, 0.01, 0, 0, HCalib, hostToFrame_rot, hostToFrame_trans,
						drescaleMax, pt_uMax, pt_vMax, uMax, vMax, KliPMax, new_idepthMax);

		// Direction for the epipolar line
		float dx = uMax - uMin;
		float dy = vMax - vMin;
		float d = 1.0f / sqrtf(dx * dx + dy * dy);

		// Set to [setting_maxPixSearch]
		uMax = uMin + dist * dx * d;
		vMax = vMin + dist * dy * d;

		// Projection is out of border
		// May still be out!
		if(!((uMax > 4 && vMax > 4 && uMax < wG[0]-5 && vMax < hG[0]-5) && projIsGood))
		{
			if(debugPrint) printf("OOB uMax-coarse %f %f %f!\n", uMax, vMax, (1/drescaleMax));
			lastTraceUV = Vec2f(-1,-1);
			lastTracePixelInterval = 0;
			return lastTraceStatus = ImmaturePointStatus::IPS_OOB;
		}
		assert(dist > 0);
	}

	// set OOB if scale change too big
	if(!(idepth_min < 0 || ((1/drescaleMin) > 0.75 && (1/drescaleMin) < 1.5)))
	{
		if(debugPrint) printf("OOB SCALE %f %f %f!\n", uMax, vMax,  (1/drescaleMin));
		lastTraceUV = Vec2f(-1, -1);
		lastTracePixelInterval = 0;
		return lastTraceStatus = ImmaturePointStatus::IPS_OOB;
	}

	// ============== Compute error-bounds on result in pixel. if the new interval is not at least 1/2 of the old, SKIP ===================
	// Direction and distance for the steps of the discret search
	float dx = setting_trace_stepsize * (uMax - uMin);
	float dy = setting_trace_stepsize * (vMax - vMin);

	float a = (Vec2f(dx, dy).transpose() * gradH * Vec2f(dx, dy));
	float b = (Vec2f(dy, -dx).transpose() * gradH * Vec2f(dy, -dx));
	float errorInPixel = 0.2f + 0.2f * (a + b) / a;

	if(errorInPixel * setting_trace_minImprovementFactor > dist && std::isfinite(idepth_max))
	{
		if(debugPrint)
			printf("NO SIGNIFICANT IMPROVMENT (%f)!\n", errorInPixel);
		lastTraceUV = Vec2f(uMax + uMin, vMax + vMin) * 0.5;
		lastTracePixelInterval = dist;
		return lastTraceStatus = ImmaturePointStatus::IPS_BADCONDITION;
	}

	if(errorInPixel > 10) errorInPixel = 10;

	// ============== Do the discrete search ===================
	dx /= dist;
	dy /= dist;

	if(debugPrint)
		printf("trace pt (%.1f %.1f) from frame %d to %d. Range %f (%.1f %.1f) -> %f (%.1f %.1f)! ErrorInPixel %.1f!\n",
				u,v,
				host->shell->id, frame->shell->id,
				idepth_min, uMin, vMin,
				idepth_max, uMax, vMax,
				errorInPixel
				);

	// Reduce interval between the projection with the minimal depth and the maximal depth to a smaller value
	if(dist > maxPixSearch)
	{
		uMax = uMin + maxPixSearch * dx;
		vMax = vMin + maxPixSearch * dy;
		dist = maxPixSearch;
	}

	int numSteps = 1.9999f + dist / setting_trace_stepsize;	// Takes only the integer part and remove the decimals without rounding

	float randShift = uMin * 1000 - floorf(uMin * 1000);	// Get the decimal part of uMin*1000
	float ptx = uMin - randShift * dx;
	float pty = vMin - randShift * dy;

	// Transform the residual pattern according to the projection
	Vec2f rotatetPattern[MAX_RES_PER_POINT];
	for(int idx = 0; idx < patternNum; idx++)
	{
		if(setting_use_plenoptic_model && idepth_min != 0)
		{
			float zc1 = 1 / idepth_min;
			float bL1 = 1 / (HCalib->fli() - (1 / zc1));
			float xc1 = (zc1 / bL1) * (ptx - HCalib->cxl()) * HCalib->sxl();
			float yc1 = (zc1 / bL1) * (pty - HCalib->cyl()) * HCalib->syl();
			Vec3f Xc2 = hostToFrame_rot * Vec3f(xc1, yc1, zc1) + hostToFrame_trans;
			float bL2 = 1 / (HCalib->fli() - (1.0f / Xc2[2]));

			float deltaxc1 = (zc1 / bL1) * patternP[idx][0] * HCalib->sxl();
			float deltayc1 = (zc1 / bL1) * patternP[idx][1] * HCalib->syl();

			Vec4f deltaXc1 = Vec4f(deltaxc1, deltayc1, 0.0f, 0.0f);
			Mat44f hostToFrame_rot_44 = Mat44f::Zero();
			hostToFrame_rot_44.block<3,3>(0,0) = hostToFrame_rot;
			Vec4f RdeltaXc1 = hostToFrame_rot_44 * deltaXc1;

			rotatetPattern[idx][0] = (HCalib->sxli() * bL2 * RdeltaXc1[0] + HCalib->cxl() * RdeltaXc1[2]) * new_idepthMin;
			rotatetPattern[idx][1] = (HCalib->syli() * bL2 * RdeltaXc1[1] + HCalib->cyl() * RdeltaXc1[2]) * new_idepthMin;
		}
		else
		{
			Mat22f Rplane = hostToFrame_KRKi.topLeftCorner<2,2>();
			rotatetPattern[idx] = Rplane * Vec2f(patternP[idx][0], patternP[idx][1]);
		}
	}

	if(!std::isfinite(dx) || !std::isfinite(dy))
	{
		//printf("COUGHT INF / NAN dxdy (%f %f)!\n", dx, dy);

		lastTracePixelInterval = 0;
		lastTraceUV = Vec2f(-1, -1);
		return lastTraceStatus = ImmaturePointStatus::IPS_OOB;
	}

	float errors[100];
	float bestU = 0, bestV = 0, bestEnergy = 1e10;
	int bestIdx = -1;
	if(numSteps >= 100) numSteps = 99;	// Number of steps to search for the best match between the minimal and the maximal value

	// All discrete search steps to find an approximate position for the optimal point
	for(int i = 0; i < numSteps; i++)
	{
		float energy = 0;

		// For all pixels in a pattern for one point
		for(int idx = 0; idx < patternNum; idx++)
		{
			float hitColor = getInterpolatedElement31(frame->dI,
										(float)(ptx + rotatetPattern[idx][0]),
										(float)(pty + rotatetPattern[idx][1]),
										wG[0]);

			if(!std::isfinite(hitColor)) {energy += 1e5; continue;}
			float residual = hitColor - (float)(hostToFrame_affine[0] * color[idx] + hostToFrame_affine[1]);
			float hw = fabs(residual) < setting_huberTH ? 1 : setting_huberTH / fabs(residual);	// Huber norm
			energy += hw * residual * residual * (2 - hw);
		}

		if(debugPrint)
			printf("step %.1f %.1f (id %f): energy = %f!\n",
					ptx, pty, 0.0f, energy);

		errors[i] = energy;
		// A better match was found
		if(energy < bestEnergy)
		{
			bestU = ptx; bestV = pty; bestEnergy = energy; bestIdx = i;
		}

		ptx += dx;
		pty += dy;
	}

	// Find best score outside a +-2px radius (second-best match)
	float secondBest = 1e10;
	for(int i = 0; i < numSteps; i++)
	{
		if((i < bestIdx - setting_minTraceTestRadius || i > bestIdx + setting_minTraceTestRadius) && errors[i] < secondBest)
			secondBest = errors[i];
	}
	float newQuality = secondBest / bestEnergy;
	if(newQuality < quality || numSteps > 10) quality = newQuality;	// The higher the quality value, the more reliable the pixel match is

	// ============== Do GN optimization ===================
	// To be more precise in the search and get a sub-pixel precision, do a Gauss-Newton optimization
	float uBak = bestU, vBak = bestV, gnstepsize = 1, stepBack = 0;
	if(setting_trace_GNIterations > 0) bestEnergy = 1e5;	// If the maximal number of Gauss-Newton iterations is greater than 0
	int gnStepsGood = 0, gnStepsBad = 0;
	// Number of Gauss-Newton optimization steps
	for(int it = 0; it < setting_trace_GNIterations; it++)
	{
		float H = 1, b = 0, energy = 0;

		// For each pixel of the pattern for one point
		for(int idx = 0; idx < patternNum; idx++)
		{
			// Hit color of the best match
			Vec3f hitColor = getInterpolatedElement33(frame->dI,
					(float)(bestU + rotatetPattern[idx][0]),
					(float)(bestV + rotatetPattern[idx][1]), wG[0]);

			if(!std::isfinite((float)hitColor[0])) {energy += 1e5; continue;}
			float residual = hitColor[0] - (hostToFrame_affine[0] * color[idx] + hostToFrame_affine[1]);
			float dResdDist = dx * hitColor[1] + dy * hitColor[2];	// Gradient in the direction of the step
			float hw = fabs(residual) < setting_huberTH ? 1 : setting_huberTH / fabs(residual);

			H += hw * dResdDist * dResdDist;
			b += hw * residual * dResdDist;
			energy += weights[idx] * weights[idx] * hw * residual * residual * (2 - hw);
		}

		if(energy > bestEnergy)	// Less good match
		{
			gnStepsBad++;

			// Do a smaller step from old point
			stepBack *= 0.5;	// It is a sub-pixel precision
			bestU = uBak + stepBack * dx;
			bestV = vBak + stepBack * dy;
			if(debugPrint)
				printf("GN BACK %d: E %f, H %f, b %f. id-step %f. UV %f %f -> %f %f.\n",
						it, energy, H, b, stepBack,
						uBak, vBak, bestU, bestV);
		}
		else	// Better match
		{
			gnStepsGood++;

			float step = -gnstepsize * b / H;
			if(step < -0.5) step = -0.5;
			else if(step > 0.5) step = 0.5;

			if(!std::isfinite(step)) step = 0;

			uBak = bestU;
			vBak = bestV;
			stepBack = step;

			bestU += step * dx;
			bestV += step * dy;
			bestEnergy = energy;

			if(debugPrint)
				printf("GN step %d: E %f, H %f, b %f. id-step %f. UV %f %f -> %f %f.\n",
						it, energy, H, b, step,
						uBak, vBak, bestU, bestV);
		}

		// Stop if the Gauss-Newton step is under a specified threshold
		if(fabsf(stepBack) < setting_trace_GNThreshold) break;
	}

	// ============== Detect energy-based outlier ===================
	if(!(bestEnergy < energyTH * setting_trace_extraSlackOnTH))
	{
		if(debugPrint)
			printf("OUTLIER!\n");

		lastTracePixelInterval = 0;
		lastTraceUV = Vec2f(-1,-1);
		if(lastTraceStatus == ImmaturePointStatus::IPS_OUTLIER)
			return lastTraceStatus = ImmaturePointStatus::IPS_OOB;
		else
			return lastTraceStatus = ImmaturePointStatus::IPS_OUTLIER;
	}

	// ============== Set new interval ===================
	// Take the greatest step size direction to calculate the new minimal and maximal depth
	if(setting_use_plenoptic_model && idepth_min != 0 && std::isfinite(idepth_max))
	{
		float zc2_min = 1 / new_idepthMin;
		float zc2_max = 1 / new_idepthMax;
		float bL2_min = 1 / (HCalib->fli() - (1 / zc2_min));
		float bL2_max = 1 / (HCalib->fli() - (1 / zc2_max));
		float xc2_min = (zc2_min / bL2_min) * ((bestU - errorInPixel * dx) - HCalib->cxl()) * HCalib->sxl();
		float xc2_max = (zc2_max / bL2_max) * ((bestU + errorInPixel * dx) - HCalib->cxl()) * HCalib->sxl();
		float yc2_min = (zc2_min / bL2_min) * ((bestV - errorInPixel * dy) - HCalib->cyl()) * HCalib->syl();
		float yc2_max = (zc2_max / bL2_max) * ((bestV + errorInPixel * dy) - HCalib->cyl()) * HCalib->syl();

		Vec3f Xc2_min = Vec3f(xc2_min, yc2_min, zc2_min);
		Vec3f Xc2_max = Vec3f(xc2_max, yc2_max, zc2_max);

		Vec3f Xc1_min = hostToFrame_rot.inverse() * (Xc2_min - hostToFrame_trans);
		Vec3f Xc1_max = hostToFrame_rot.inverse() * (Xc2_max - hostToFrame_trans);

		if(dx * dx > dy * dy)
		{
			idepth_min = 1 / ((HCalib->fl() / ((u - HCalib->cxl()) * HCalib->sxl())) * (Xc1_min[0] + (u - HCalib->cxl()) * HCalib->sxl()));
			idepth_max = 1 / ((HCalib->fl() / ((u - HCalib->cxl()) * HCalib->sxl())) * (Xc1_max[0] + (u - HCalib->cxl()) * HCalib->sxl()));
		}
		else
		{
			idepth_min = 1 / ((HCalib->fl() / ((v - HCalib->cyl()) * HCalib->syl())) * (Xc1_min[1] + (v - HCalib->cyl()) * HCalib->syl()));
			idepth_max = 1 / ((HCalib->fl() / ((v - HCalib->cyl()) * HCalib->syl())) * (Xc1_max[1] + (v - HCalib->cyl()) * HCalib->syl()));
		}
	}
	else
	{
		Vec3f pr = hostToFrame_KRKi * Vec3f(u, v, 1);
		if(dx * dx > dy * dy)
		{
			idepth_min = (pr[2] * (bestU - errorInPixel * dx) - pr[0]) / (hostToFrame_Kt[0] - hostToFrame_Kt[2] * (bestU - errorInPixel * dx));
			idepth_max = (pr[2] * (bestU + errorInPixel * dx) - pr[0]) / (hostToFrame_Kt[0] - hostToFrame_Kt[2] * (bestU + errorInPixel * dx));
		}
		else
		{
			idepth_min = (pr[2] * (bestV - errorInPixel * dy) - pr[1]) / (hostToFrame_Kt[1] - hostToFrame_Kt[2] * (bestV - errorInPixel * dy));
			idepth_max = (pr[2] * (bestV + errorInPixel * dy) - pr[1]) / (hostToFrame_Kt[1] - hostToFrame_Kt[2] * (bestV + errorInPixel * dy));
		}
	}

	if(idepth_min > idepth_max) std::swap<float>(idepth_min, idepth_max);

	if(!std::isfinite(idepth_min) || !std::isfinite(idepth_max) || (idepth_max < 0))
	{
		//printf("COUGHT INF / NAN minmax depth (%f %f)!\n", idepth_min, idepth_max);

		lastTracePixelInterval = 0;
		lastTraceUV = Vec2f(-1, -1);
		return lastTraceStatus = ImmaturePointStatus::IPS_OUTLIER;
	}

	lastTracePixelInterval = 2 * errorInPixel;
	lastTraceUV = Vec2f(bestU, bestV);

	return lastTraceStatus = ImmaturePointStatus::IPS_GOOD;
}


// Get the approximation of the Hessian matrix (Hdd) and the gradient vector (bd) and the energy from the projection of the point in another keyframe for the idepth part
double ImmaturePoint::linearizeResidual(
		CalibHessian *  HCalib, const float outlierTHSlack,
		ImmaturePointTemporaryResidual* tmpRes,
		float &Hdd, float &bd,
		float idepth)
{
	if(tmpRes->state_state == ResState::OOB)
		{ tmpRes->state_NewState = ResState::OOB; return tmpRes->state_energy; }

	FrameFramePrecalc* precalc = &(host->targetPrecalc[tmpRes->target->idx]);

	// Check OOB due to scale angle change

	float energyLeft = 0;
	const Eigen::Vector3f* dIl = tmpRes->target->dI;
	const Mat33f &PRE_RTll = precalc->PRE_RTll;
	const Vec3f &PRE_tTll = precalc->PRE_tTll;

	Vec2f affLL = precalc->PRE_aff_mode;

	// Project all pixels of the pattern relative to a point in the last frame and calculate the residual, energy, approximation of the Hessian matrix (Hdd) and gradient vector (bd)
	for(int idx = 0; idx < patternNum; idx++)
	{
		int dx = patternP[idx][0];
		int dy = patternP[idx][1];

		float drescale, u, v, new_idepth;
		float Ku, Kv;
		Vec3f KliP;

		if(setting_use_plenoptic_model)
		{
			if(!projectPointPlenoptic(this->u, this->v, idepth, dx, dy, HCalib,
					PRE_RTll, PRE_tTll, drescale, u, v, Ku, Kv, KliP, new_idepth))
				{tmpRes->state_NewState = ResState::OOB; return tmpRes->state_energy;}
		}
		else
		{
			if(!projectPoint(this->u, this->v, idepth, dx, dy, HCalib,
					PRE_RTll, PRE_tTll, drescale, u, v, Ku, Kv, KliP, new_idepth))
				{tmpRes->state_NewState = ResState::OOB; return tmpRes->state_energy;}
		}

		Vec3f hitColor = (getInterpolatedElement33(dIl, Ku, Kv, wG[0]));

		if(!std::isfinite((float)hitColor[0])) {tmpRes->state_NewState = ResState::OOB; return tmpRes->state_energy;}
		float residual = hitColor[0] - (affLL[0] * color[idx] + affLL[1]);

		float hw = fabsf(residual) < setting_huberTH ? 1 : setting_huberTH / fabsf(residual);
		energyLeft += weights[idx] * weights[idx] * hw * residual * residual * (2 - hw);

		// Depth derivatives
		float dxInterp = hitColor[1]*HCalib->fxl();
		float dyInterp = hitColor[2]*HCalib->fyl();
		float d_idepth = derive_idepth(PRE_tTll, u, v, dx, dy, dxInterp, dyInterp, drescale);

		hw *= weights[idx] * weights[idx];

		Hdd += (hw * d_idepth) * d_idepth;	// Approximation of the Hessian matrix
		bd += (hw * residual) * d_idepth;	// Gradient vector
	}

	if(energyLeft > energyTH * outlierTHSlack)
	{
		energyLeft = energyTH * outlierTHSlack;
		tmpRes->state_NewState = ResState::OUTLIER;
	}
	else
	{
		tmpRes->state_NewState = ResState::IN;
	}

	tmpRes->state_NewEnergy = energyLeft;
	return energyLeft;
}


// Get the approximation of the Hessian matrix (Hdd) and the gradient vector (bd) and the energy from the inverse depth residual
double ImmaturePoint::linearizeiDepthResidual(
	CalibHessian *  HCalib, const float outlierTHSlack,
	ImmaturePointTemporaryResidual* tmpRes,
	float &Hdd, float &bd,
	float idepth)
{
	if(tmpRes->state_state == ResState::OOB)
		{ tmpRes->state_NewState = ResState::OOB; return tmpRes->state_energy; }
	
	float energyLeft = 0;
	float ivirtualdepth = fromInvMetricDepthToInvVirtualDepth(idepth);

	int valid_pixels = 0;
	float Hdd_temp = 0;
	float bd_temp = 0;
	// Project all pixels of the pattern relative to a point in the last frame and calculate the residual, energy, approximation of the Hessian matrix (Hdd) and gradient vector (bd)
	for(int idx = 0; idx < patternNum; idx++)
	{
		int dx = patternP[idx][0];
		int dy = patternP[idx][1];

		// Calculate inverse depth residual between the inverse depth value in the host frame and the inverse depth value from the depth map

		int idxiDepth = (this->u + dx) + (this->v + dy) * wG[0];
		float iDepthDM = tmpRes->target->dIDepth[idxiDepth][0];	// Inverse depth from the depth map (DM) (metric unit)
		if(!std::isfinite(iDepthDM)) continue;
		float ivirtualdepthDM = fromInvMetricDepthToInvVirtualDepth(iDepthDM);
		float residualiDepth = ivirtualdepth - ivirtualdepthDM;

		// Energy from the idepth residual
		float hw = fabsf(residualiDepth) < setting_huberTHDepth ? 1 : setting_huberTHDepth / fabsf(residualiDepth);
		energyLeft += weights_idepth[idx] * weights_idepth[idx] * hw * residualiDepth * residualiDepth * (2 - hw);

		hw *= weights_idepth[idx] * weights_idepth[idx];

		// Add the part for the idepth residual in the Hessian matrix and gradient vector
		float dr_did = - (HCalib->Bl() * HCalib->fl() * HCalib->fl()) / ((HCalib->fl() * HCalib->bL0l() * idepth + HCalib->fl() - HCalib->bL0l()) * (HCalib->fl() * HCalib->bL0l() * idepth + HCalib->fl() - HCalib->bL0l()));
		Hdd_temp += hw * dr_did * dr_did;	// Approximation of the Hessian matrix
		bd_temp += hw * residualiDepth * dr_did;	// Gradient vector
		valid_pixels++;
	}

	if (valid_pixels > 0)
	{
		energyLeft = (energyLeft / static_cast<float>(valid_pixels)) * patternNum;
		Hdd += (Hdd_temp / static_cast<float>(valid_pixels)) * patternNum;
		bd += (bd_temp / static_cast<float>(valid_pixels)) * patternNum;
	}
	else
	{
		// If no valid pixels, mark as outlier and return
		tmpRes->state_NewState = ResState::OUTLIER;
		tmpRes->state_NewEnergy = energyLeft;
		return energyLeft;
	}

	if(energyLeft > energyTH * outlierTHSlack)
	{
		energyLeft = energyTH * outlierTHSlack;
		tmpRes->state_NewState = ResState::OUTLIER;
	}
	else
	{
		tmpRes->state_NewState = ResState::IN;
	}

	tmpRes->state_NewEnergy = energyLeft;
	return energyLeft;
}

}
