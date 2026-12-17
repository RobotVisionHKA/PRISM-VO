/**
* @brief Definition of the class CoarseTracker.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file CoarseTracker.cpp
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#include "FullSystem/CoarseTracker.h"
#include "FullSystem/FullSystem.h"
#include "FullSystem/HessianBlocks.h"
#include "FullSystem/Residuals.h"
#include "OptimizationBackend/EnergyFunctionalStructs.h"
#include "IOWrapper/ImageRW.h"
#include "FullSystem/ResidualProjections.h"
#include <algorithm>

#if !defined(__SSE3__) && !defined(__SSE2__) && !defined(__SSE1__)
#include "SSE2NEON.h"
#endif

namespace prism_vo
{

template<int b, typename T>
T* allocAligned(int size, std::vector<T*> &rawPtrVec)
{
    const int padT = 1 + ((1 << b)/sizeof(T));
    T* ptr = new T[size + padT];
    rawPtrVec.push_back(ptr);
    T* alignedPtr = (T*)(( ((uintptr_t)(ptr+padT)) >> b) << b);
    return alignedPtr;
}


CoarseTracker::CoarseTracker(int ww, int hh) : lastRef_aff_g2l(0, 0)
{
	// Make coarse tracking templates
	for(int lvl = 0; lvl < pyrLevelsUsed; lvl++)
	{
		int wl = ww >> lvl;
		int hl = hh >> lvl;

		idepth[lvl] = allocAligned<4,float>(wl * hl, ptrToDelete);
		weightSums[lvl] = allocAligned<4,float>(wl * hl, ptrToDelete);
		weightSums_bak[lvl] = allocAligned<4,float>(wl * hl, ptrToDelete);

		pc_u[lvl] = allocAligned<4,float>(wl * hl, ptrToDelete);
		pc_v[lvl] = allocAligned<4,float>(wl * hl, ptrToDelete);
		pc_idepth[lvl] = allocAligned<4,float>(wl * hl, ptrToDelete);
		pc_color[lvl] = allocAligned<4,float>(wl * hl, ptrToDelete);

	}

	// Warped buffers
	buf_warped_idepth = allocAligned<4,float>(ww * hh, ptrToDelete);
	buf_warped_u = allocAligned<4,float>(ww * hh, ptrToDelete);
	buf_warped_v = allocAligned<4,float>(ww * hh, ptrToDelete);
	buf_warped_dx = allocAligned<4,float>(ww * hh, ptrToDelete);
	buf_warped_dy = allocAligned<4,float>(ww * hh, ptrToDelete);
	buf_warped_residual = allocAligned<4,float>(ww * hh, ptrToDelete);
	buf_warped_weight = allocAligned<4,float>(ww * hh, ptrToDelete);
	buf_warped_refColor = allocAligned<4,float>(ww * hh, ptrToDelete);

	newFrame = 0;
	lastRef = 0;
	debugPlot = debugPrint = true;
	w[0] = h[0] = 0;
	refFrameID = -1;
}


CoarseTracker::~CoarseTracker()
{
	for(float* ptr : ptrToDelete)
		delete[] ptr;
	ptrToDelete.clear();
}


void CoarseTracker::makeK(CalibHessian* HCalib)
{
	this->Hcalib = HCalib;

	w[0] = wG[0];
	h[0] = hG[0];

	fx[0] = HCalib->fxl();
	fy[0] = HCalib->fyl();
	cx[0] = HCalib->cxl();
	cy[0] = HCalib->cyl();

	if(setting_use_plenoptic_model)
	{
		f[0] = HCalib->fl();
		bL0[0] = HCalib->bL0l();
		B[0] = HCalib->Bl();
		s[0] = HCalib->sl();
		sx[0] = HCalib->sxl();
		sy[0] = HCalib->syl();
	}

	for (int level = 1; level < pyrLevelsUsed; ++ level)
	{
		w[level] = w[0] >> level;
		h[level] = h[0] >> level;
		fx[level] = fx[level-1] * 0.5;
		fy[level] = fy[level-1] * 0.5;
		cx[level] = (cx[0] + 0.5) / ((int)1<<level) - 0.5;
		cy[level] = (cy[0] + 0.5) / ((int)1<<level) - 0.5;

		if(setting_use_plenoptic_model)
		{
			f[level] = f[level-1];
			bL0[level] = bL0[level-1];
			B[level] = B[level-1];
			s[level] = s[level-1] / 0.5;
			sx[level] = sx[level-1] / 0.5;
			sy[level] = sy[level-1] / 0.5;
		}
	}

	for (int level = 0; level < pyrLevelsUsed; ++ level)
	{
		K[level]  << fx[level], 0.0, cx[level], 0.0, fy[level], cy[level], 0.0, 0.0, 1.0;
		Ki[level] = K[level].inverse();
		fxi[level] = Ki[level](0,0);
		fyi[level] = Ki[level](1,1);
		cxi[level] = Ki[level](0,2);
		cyi[level] = Ki[level](1,2);

		if(setting_use_plenoptic_model)
		{
			fi[level] = 1 / f[level];
			bL0i[level] = 1 / bL0[level];
			Bi[level] = 1 / B[level];
			si[level] = 1 / s[level];
			sxi[level] = 1 / sx[level];
			syi[level] = 1 / sy[level];
		}
	}
}


// Calculate depth pyramid and weight depth from previously projected points
void CoarseTracker::makeCoarseDepthL0(std::vector<FrameHessian*> frameHessians)
{
	// Make coarse tracking templates for lastRef
	memset(idepth[0], 0, sizeof(float) * w[0] * h[0]);
	memset(weightSums[0], 0, sizeof(float) * w[0] * h[0]);

	for(FrameHessian* fh : frameHessians)
	{
		for(PointHessian* ph : fh->pointHessians)
		{
			if(ph->lastResiduals[0].first != 0 && ph->lastResiduals[0].second == ResState::IN)	// If the point is valid
			{
				// Get previously projected point
				PointFrameResidual* r = ph->lastResiduals[0].first;
				assert(r->efResidual->isActive() && r->target == lastRef);
				int u = r->centerProjectedTo[0] + 0.5f;
				int v = r->centerProjectedTo[1] + 0.5f;
				float new_idepth = r->centerProjectedTo[2];
				float weight = sqrtf(1e-3 / (ph->efPoint->HdiF + 1e-12));

				idepth[0][u + w[0] * v] += new_idepth * weight;
				weightSums[0][u + w[0] * v] += weight;
			}
		}
	}

	// Go through all the levels of the pyramid, starting with the least reduced image to create the depth pyramid
	for(int lvl = 1; lvl < pyrLevelsUsed; lvl++)
	{
		int lvlm1 = lvl - 1;
		int wl = w[lvl], hl = h[lvl], wlm1 = w[lvlm1];

		float* idepth_l = idepth[lvl];
		float* weightSums_l = weightSums[lvl];

		float* idepth_lm = idepth[lvlm1];
		float* weightSums_lm = weightSums[lvlm1];

		// Associate each pixel with the sum of the four pixels of the larger image in the pyramid
		for(int y = 0; y < hl; y++)
			for(int x = 0; x < wl; x++)
			{
				int bidx = 2 * x + 2 * y * wlm1;
				idepth_l[x+y*wl] = 		idepth_lm[bidx] +
										idepth_lm[bidx+1] +
										idepth_lm[bidx+wlm1] +
										idepth_lm[bidx+wlm1+1];

				weightSums_l[x+y*wl] = 	weightSums_lm[bidx] +
										weightSums_lm[bidx+1] +
										weightSums_lm[bidx+wlm1] +
										weightSums_lm[bidx+wlm1+1];
			}
	}

	// Dilate idepth by 1
	for(int lvl = 0; lvl < 2; lvl++)
	{
		int numIts = 1;

		for(int it = 0; it < numIts; it++)
		{
			int wh = w[lvl] * h[lvl] - w[lvl];
			int wl = w[lvl];
			float* weightSumsl = weightSums[lvl];
			float* weightSumsl_bak = weightSums_bak[lvl];
			memcpy(weightSumsl_bak, weightSumsl, w[lvl] * h[lvl] * sizeof(float));
			float* idepthl = idepth[lvl];	// Don't need to make a temp copy of depth, since I only
											// read values with weightSumsl>0, and write ones with weightSumsl<=0.
			
			// For all pixels except the first and last lines
			for(int i = w[lvl]; i < wh; i++)
			{
				if(weightSumsl_bak[i] <= 0)
				{
					// Calculates the average of the diagonal pixel values for which weightSumsl_bak is not negative
					float sum = 0, num = 0, numn = 0;
					if(weightSumsl_bak[i+1+wl] > 0) { sum += idepthl[i+1+wl]; num += weightSumsl_bak[i+1+wl]; numn++;}
					if(weightSumsl_bak[i-1-wl] > 0) { sum += idepthl[i-1-wl]; num += weightSumsl_bak[i-1-wl]; numn++;}
					if(weightSumsl_bak[i+wl-1] > 0) { sum += idepthl[i+wl-1]; num += weightSumsl_bak[i+wl-1]; numn++;}
					if(weightSumsl_bak[i-wl+1] > 0) { sum += idepthl[i-wl+1]; num += weightSumsl_bak[i-wl+1]; numn++;}
					if(numn > 0) {idepthl[i] = sum / numn; weightSumsl[i] = num / numn;}
				}
			}
		}
	}

	// Dilate idepth by 1 (2 on lower levels)
	for(int lvl = 2; lvl < pyrLevelsUsed; lvl++)
	{
		int wh = w[lvl] * h[lvl] - w[lvl];
		int wl = w[lvl];
		float* weightSumsl = weightSums[lvl];
		float* weightSumsl_bak = weightSums_bak[lvl];
		memcpy(weightSumsl_bak, weightSumsl, w[lvl] * h[lvl] * sizeof(float));
		float* idepthl = idepth[lvl];	// Don't need to make a temp copy of depth, since I only
										// read values with weightSumsl>0, and write ones with weightSumsl<=0.
		
		// For all pixels except the first and last lines
		for(int i = w[lvl]; i < wh; i++)
		{
			if(weightSumsl_bak[i] <= 0)
			{
				// Calculates the average of the pixel values above, below and to the side of which weightSumsl_bak is not negative
				float sum = 0, num = 0, numn = 0;
				if(weightSumsl_bak[i+1] > 0) { sum += idepthl[i+1]; num += weightSumsl_bak[i+1]; numn++;}
				if(weightSumsl_bak[i-1] > 0) { sum += idepthl[i-1]; num += weightSumsl_bak[i-1]; numn++;}
				if(weightSumsl_bak[i+wl] > 0) { sum += idepthl[i+wl]; num += weightSumsl_bak[i+wl]; numn++;}
				if(weightSumsl_bak[i-wl] > 0) { sum += idepthl[i-wl]; num += weightSumsl_bak[i-wl]; numn++;}
				if(numn > 0) {idepthl[i] = sum / numn; weightSumsl[i] = num / numn;}
			}
		}
	}

	// Normalize idepths and weights
	for(int lvl = 0; lvl < pyrLevelsUsed; lvl++)
	{
		float* weightSumsl = weightSums[lvl];
		float* idepthl = idepth[lvl];
		Eigen::Vector3f* dIRefl = lastRef->dIp[lvl];

		int wl = w[lvl], hl = h[lvl];

		// Valid pixels with depth
		int lpc_n = 0;
		float* lpc_u = pc_u[lvl];
		float* lpc_v = pc_v[lvl];
		float* lpc_idepth = pc_idepth[lvl];
		float* lpc_color = pc_color[lvl];

		// Passes through all pixels except the two-pixel border around the image to assign values to lpc variables (valid pixels with depth)
		for(int y = 2; y < hl - 2; y++)
			for(int x = 2; x < wl - 2; x++)
			{
				int i = x + y * wl;

				if(weightSumsl[i] > 0)
				{
					idepthl[i] /= weightSumsl[i];	// Weighs the depth
					lpc_u[lpc_n] = x;
					lpc_v[lpc_n] = y;
					lpc_idepth[lpc_n] = idepthl[i];
					lpc_color[lpc_n] = dIRefl[i][0];

					if(!std::isfinite(lpc_color[lpc_n]) || !(idepthl[i] > 0))
					{
						idepthl[i] = -1;
						continue;	// Just skip if something is wrong
					}
					lpc_n++;
				}
				else
					idepthl[i] = -1;

				weightSumsl[i] = 1;
			}

		pc_n[lvl] = lpc_n;
	}
}


// Get H and b for the Gauss-Newton optimization
void CoarseTracker::calcGSSSE(int lvl, Mat88 &H_out, Vec8 &b_out, AffLight aff_g2l)
{
	acc.initialize();

	// Loads values into variables
	__m128 fxl = _mm_set1_ps(fx[lvl]);	// fxl = fx[lvl]
	__m128 fyl = _mm_set1_ps(fy[lvl]);	// fyl = fy[lvl]
	__m128 b0 = _mm_set1_ps(lastRef_aff_g2l.b);	// b0 = lastRef_aff_g2l.b
	__m128 a = _mm_set1_ps((float)(AffLight::fromToVecExposure(lastRef->ab_exposure, newFrame->ab_exposure, lastRef_aff_g2l, aff_g2l)[0]));	// a = (float)(AffLight::fromToVecExposure(lastRef->ab_exposure, newFrame->ab_exposure, lastRef_aff_g2l, aff_g2l)[0])

	__m128 fl, sxl, syl, sxli, syli, Bli;
	if(setting_use_plenoptic_model)
	{
		fl = _mm_set1_ps(f[lvl]);	// fl = f[lvl]
		sxl = _mm_set1_ps(sx[lvl]);	// sxl = sx[lvl]
		syl = _mm_set1_ps(sy[lvl]);	// syl = sy[lvl]
		sxli = _mm_set1_ps(sxi[lvl]);	// sxli = sxi[lvl]
		syli = _mm_set1_ps(syi[lvl]);	// syli = syi[lvl]
		Bli = _mm_set1_ps(Bi[lvl]);	// Bli = Bi[lvl]
	}

	// Assign constants
	__m128 one = _mm_set1_ps(1);	// one = 1
	__m128 minusOne = _mm_set1_ps(-1);	// minusOne = -1
	__m128 zero = _mm_set1_ps(0);	// zero = 0

	int n = buf_warped_n;	// Number of points who give a residual in the energy function without being saturated
	assert(n % 4 == 0);
	for(int i = 0; i < n; i += 4)
	{
		__m128 u = _mm_load_ps(buf_warped_u + i);	// u = *(buf_warped_u + i)
		__m128 v = _mm_load_ps(buf_warped_v + i);	// v = *(buf_warped_v + i)
		__m128 id = _mm_load_ps(buf_warped_idepth + i);	// id = *(buf_warped_idepth + i)

		if(setting_use_plenoptic_model)
		{
			__m128 dx = _mm_load_ps(buf_warped_dx + i);	// dx = *(buf_warped_dx + i)
			__m128 dy = _mm_load_ps(buf_warped_dy + i);	// dy = *(buf_warped_dy + i)
			//__m128 dv = _mm_load_ps(buf_warped_dv + i);	// dy = *(buf_warped_dv + i)

			__m128 fl_sxli = _mm_mul_ps(fl, sxli);	// fl_sxli = fl * sxli
			__m128 fl_syli = _mm_mul_ps(fl, syli);	// fl_syli = fl * syli
			//__m128 fl_fl_Bli = _mm_mul_ps(fl, _mm_mul_ps(fl, Bli));	// fl_Bli = fl * fl * Bli

			__m128 pose_den_1 = _mm_add_ps(_mm_sub_ps(_mm_div_ps(one, id),_mm_add_ps(fl, fl)), _mm_mul_ps(id, _mm_mul_ps(fl, fl)));	// pose_den_1 = (1 / id) - 2 * fl + id * fl * fl
			__m128 pose_den_2 = _mm_add_ps(_mm_sub_ps(one, _mm_add_ps(_mm_mul_ps(id, fl), _mm_mul_ps(id, fl))), _mm_mul_ps(_mm_mul_ps(id, id), _mm_mul_ps(fl, fl)));	// pose_den_2 = 1 - 2 * id * fl + id * id * fl * fl

			// Jacobian matrix
			acc.updateSSE_weighted(
				// Derivatives pose
				_mm_mul_ps(dx, _mm_div_ps(fl_sxli, _mm_sub_ps(_mm_div_ps(one, id), fl))),	// dx * (fl_sxli / ((1 / id) - fl))
				_mm_mul_ps(dy, _mm_div_ps(fl_syli, _mm_sub_ps(_mm_div_ps(one, id), fl))),	// dy * (fl_syli / ((1 / id) - fl))
				_mm_sub_ps(_mm_sub_ps(zero, _mm_mul_ps(dx, _mm_mul_ps(u, _mm_div_ps(fl_sxli, pose_den_1)))),
											_mm_mul_ps(dy, _mm_mul_ps(v, _mm_div_ps(fl_syli, pose_den_1)))),	// -dx * u * (fl_sxli / pose_den_1) - dy * v * (fl_syli / pose_den_1)
				_mm_sub_ps(_mm_sub_ps(_mm_sub_ps(zero, _mm_mul_ps(dx, _mm_mul_ps(u, _mm_mul_ps(v, _mm_div_ps(fl_sxli, pose_den_2))))),
														_mm_mul_ps(dy, _mm_div_ps(fl_syli, _mm_sub_ps(one, _mm_mul_ps(id, fl))))),
														_mm_mul_ps(dy, _mm_mul_ps(v, _mm_mul_ps(v, _mm_div_ps(fl_syli, pose_den_2))))),	// -dx * u * v * (fl_sxli / pose_den_2) - dy * (fl_syli / (1 - id * fl)) - dy * v * v * (fl_syli / pose_den_2)
				_mm_add_ps(_mm_add_ps(_mm_mul_ps(dx, _mm_div_ps(fl_sxli, _mm_sub_ps(one, _mm_mul_ps(id, fl)))),
										_mm_mul_ps(dx, _mm_mul_ps(u, _mm_mul_ps(u, _mm_div_ps(fl_sxli, pose_den_2))))),
										_mm_mul_ps(dy, _mm_mul_ps(v, _mm_mul_ps(u, _mm_div_ps(fl_syli, pose_den_2))))),	// dx * (fl_sxli / (1 - id * fl))) + dx * u * u * (fl_sxli / pose_den_2) + dy * v * u * (fl_syli / pose_den_2)
				_mm_sub_ps(_mm_mul_ps(dy, _mm_mul_ps(u, _mm_div_ps(fl_syli, _mm_sub_ps(one, _mm_mul_ps(id, fl))))),
							_mm_mul_ps(dx, _mm_mul_ps(v, _mm_div_ps(fl_sxli, _mm_sub_ps(one, _mm_mul_ps(id, fl)))))),	// dy * u * (fl_syli / (1 - id * fl))) - dx * v * (fl_sxli / (1 - id * fl)))
				// Derivatives affine parameters
				_mm_mul_ps(a,_mm_sub_ps(b0, _mm_load_ps(buf_warped_refColor + i))),	// a * (b0 - *(buf_warped_refColor + i))
				minusOne,	// -1
				// Residual
				_mm_load_ps(buf_warped_residual + i),	// *(buf_warped_residual + i)
				// Weight
				_mm_load_ps(buf_warped_weight + i));	// *(buf_warped_weight + i)
		}
		else
		{
			__m128 dx = _mm_mul_ps(_mm_load_ps(buf_warped_dx + i), fxl);	// dx = *(buf_warped_dx + i) * fxl
			__m128 dy = _mm_mul_ps(_mm_load_ps(buf_warped_dy + i), fyl);	// dy = *(buf_warped_dy + i) * fyl

			// Jacobian matrix
			acc.updateSSE_weighted(
					// Derivatives pose
					_mm_mul_ps(id, dx),	// id * dx
					_mm_mul_ps(id, dy),	// id * dy
					_mm_sub_ps(zero, _mm_mul_ps(id,_mm_add_ps(_mm_mul_ps(u,dx), _mm_mul_ps(v,dy)))),	// -(id * (u * dx + v * dy))
					_mm_sub_ps(zero, _mm_add_ps(
							_mm_mul_ps(_mm_mul_ps(u,v),dx),
							_mm_mul_ps(dy,_mm_add_ps(one, _mm_mul_ps(v,v))))),	// -((u * v * dx) + (dy * (1 + v * v)))
					_mm_add_ps(
							_mm_mul_ps(_mm_mul_ps(u,v),dy),
							_mm_mul_ps(dx,_mm_add_ps(one, _mm_mul_ps(u,u)))),	// (u * v * dy) + dx * (1 + u * u)
					_mm_sub_ps(_mm_mul_ps(u,dy), _mm_mul_ps(v,dx)),	// u * dy - v * dx
					// Derivatives affine parameters
					_mm_mul_ps(a,_mm_sub_ps(b0, _mm_load_ps(buf_warped_refColor + i))),	// a * (b0 - *(buf_warped_refColor + i))
					minusOne,	// -1
					// Residual
					_mm_load_ps(buf_warped_residual + i),	// *(buf_warped_residual + i)
					// Weight
					_mm_load_ps(buf_warped_weight + i));	// *(buf_warped_weight + i)
		}
	}

	acc.finish();
	H_out = acc.H.topLeftCorner<8,8>().cast<double>() * (1.0f / n);
	b_out = acc.H.topRightCorner<8,1>().cast<double>() * (1.0f / n);

	// Factors applied to balance the order of magnitude of the values
	H_out.block<8,3>(0,0) *= SCALE_XI_ROT;
	H_out.block<8,3>(0,3) *= SCALE_XI_TRANS;
	H_out.block<8,1>(0,6) *= SCALE_A;
	H_out.block<8,1>(0,7) *= SCALE_B;
	H_out.block<3,8>(0,0) *= SCALE_XI_ROT;
	H_out.block<3,8>(3,0) *= SCALE_XI_TRANS;
	H_out.block<1,8>(6,0) *= SCALE_A;
	H_out.block<1,8>(7,0) *= SCALE_B;
	b_out.segment<3>(0) *= SCALE_XI_ROT;
	b_out.segment<3>(3) *= SCALE_XI_TRANS;
	b_out.segment<1>(6) *= SCALE_A;
	b_out.segment<1>(7) *= SCALE_B;
}


// Calculates the projection of a point from the first image onto the scene,
// then reprojects the point into the second image. The residual between the
// value of the pixel after projection and the value of the pixel in the
// second image is calculated.
Vec6 CoarseTracker::calcRes(int lvl, const SE3 &refToNew, AffLight aff_g2l, float cutoffTH)
{
	float E = 0;
	int numTermsInE = 0;
	int numTermsInWarped = 0;
	int numSaturated = 0;

	int wl = w[lvl];
	int hl = h[lvl];
	Eigen::Vector3f* dINewl = newFrame->dIp[lvl];	// newFrame is the current frame to track, so get the image of the current frame for the specified level
	float fxl = fx[lvl];
	float fyl = fy[lvl];
	float cxl = cx[lvl];
	float cyl = cy[lvl];

	Mat33f R = refToNew.rotationMatrix().cast<float>();
	Vec3f t = refToNew.translation().cast<float>();
	Vec2f affLL = AffLight::fromToVecExposure(lastRef->ab_exposure, newFrame->ab_exposure, lastRef_aff_g2l, aff_g2l).cast<float>();	// lastRef is the last keyframe and newFrame is the frame to track

	float sumSquaredShiftT = 0;
	float sumSquaredShiftRT = 0;
	float sumSquaredShiftNum = 0;

	float maxEnergy = 2 * setting_huberTH * cutoffTH - setting_huberTH * setting_huberTH;	// energy for r=setting_coarseCutoffTH

	MinimalImageB3* resImage = 0;

	if(debugPlot)
	{
		resImage = new MinimalImageB3(wl, hl);
		resImage->setConst(Vec3b(255, 255, 255));
	}

	// Data for valid pixels with depth from the last keyframe
	int nl = pc_n[lvl];	// Number of valid pixels with depth
	float* lpc_u = pc_u[lvl];	// x coordinates of the valid pixels with depth
	float* lpc_v = pc_v[lvl];	// y coordinates of the valid pixels with depth
	float* lpc_idepth = pc_idepth[lvl];	// idepth of the valid pixels with depth
	float* lpc_color = pc_color[lvl];	// Color value of the valid pixels with depth

	// For all valid pixels with depth
	for(int i = 0; i < nl; i++)
	{
		float id = lpc_idepth[i];	// This is from the last keyframe, so this is already be optimized
		float x = lpc_u[i];
		float y = lpc_v[i];

		// Project point from the previous image in the current image
		float drescale, u, v, Ku, Kv, new_idepth;
		Vec3f KliP;
		bool projIsGood;
		if(setting_use_plenoptic_model) projIsGood = projectPointPlenoptic(x, y, id, 0, 0, Hcalib, R, t, drescale, u, v, Ku, Kv, KliP, new_idepth, lvl);
		else projIsGood = projectPoint(x, y, id, 0, 0, Hcalib, R, t, drescale, u, v, Ku, Kv, KliP, new_idepth, lvl);

		if(lvl == 0 && i % 32 == 0)
		{
			// Translation only (positive)
			float uT, vT, KuT, KvT, new_idepthT;
			if(setting_use_plenoptic_model) projectPointPlenoptic(x, y, id, 0, 0, Hcalib, Mat33f::Identity(), t, drescale, uT, vT, KuT, KvT, KliP, new_idepthT, lvl);
			else projectPoint(x, y, id, 0, 0, Hcalib, Mat33f::Identity(), t, drescale, uT, vT, KuT, KvT, KliP, new_idepthT, lvl);

			// Translation only (negative)
			float uT2, vT2, KuT2, KvT2, new_idepthT2;
			if(setting_use_plenoptic_model) projectPointPlenoptic(x, y, id, 0, 0, Hcalib, Mat33f::Identity(), -t, drescale, uT2, vT2, KuT2, KvT2, KliP, new_idepthT2, lvl);
			else projectPoint(x, y, id, 0, 0, Hcalib, Mat33f::Identity(), -t, drescale, uT2, vT2, KuT2, KvT2, KliP, new_idepthT2, lvl);

			// Translation and rotation (negative)
			float u3, v3, Ku3, Kv3, new_idepth3;
			if(setting_use_plenoptic_model) projectPointPlenoptic(x, y, id, 0, 0, Hcalib, R, -t, drescale, u3, v3, Ku3, Kv3, KliP, new_idepth3, lvl);
			else projectPoint(x, y, id, 0, 0, Hcalib, R, -t, drescale, u3, v3, Ku3, Kv3, KliP, new_idepth3, lvl);

			// Translation and rotation (positive)
			// Already have it

			sumSquaredShiftT += (KuT - x) * (KuT - x) + (KvT - y) * (KvT - y);		// Squared pixel difference for positive translation
			sumSquaredShiftT += (KuT2 - x) * (KuT2 - x) + (KvT2 - y) * (KvT2 - y);	// Squared pixel difference for negative translation
			sumSquaredShiftRT += (Ku - x) * (Ku - x) + (Kv - y) * (Kv - y);			// Squared pixel difference for positive translation and rotation
			sumSquaredShiftRT += (Ku3 - x) * (Ku3 - x) + (Kv3 - y) * (Kv3 - y);		// Squared pixel difference for negative translation and rotation
			sumSquaredShiftNum += 2;												// Counts the number of transformations applied
		}

		// Check that the projected point is in the image (with a border of 3 pixels)
		if(!((Ku > 2 && Kv > 2 && Ku < wl-3 && Kv < hl-3 && new_idepth > 0) && projIsGood)) continue;

		float refColor = lpc_color[i];	// Color of the pixel in the last keyframe
		Vec3f hitColor = getInterpolatedElement33(dINewl, Ku, Kv, wl);	// Color of the pixel in the current frame
		if(!std::isfinite((float)hitColor[0])) continue;
		float residual = hitColor[0] - (float)(affLL[0] * refColor + affLL[1]);	// Residual between the value of the pixel projected from the first image and the value of the pixel in the second image.
		float hw = fabs(residual) < setting_huberTH ? 1 : setting_huberTH / fabs(residual);	// Get weight for Huber norm

		// Saturate energy if the residual is too large
		if(fabs(residual) > cutoffTH)
		{
			if(debugPlot) resImage->setPixel4(lpc_u[i], lpc_v[i], Vec3b(0, 0, 255));
			E += maxEnergy;
			numTermsInE++;
			numSaturated++;
		}
		else
		{
			if(debugPlot) resImage->setPixel4(lpc_u[i], lpc_v[i], Vec3b(residual + 128, residual + 128, residual + 128));

			E += hw * residual * residual * (2 - hw);	// It's not exactly a Huber threshold, it has to be estimated empirically.
			numTermsInE++;

			buf_warped_idepth[numTermsInWarped] = new_idepth;
			buf_warped_u[numTermsInWarped] = u;
			buf_warped_v[numTermsInWarped] = v;
			buf_warped_dx[numTermsInWarped] = hitColor[1];
			buf_warped_dy[numTermsInWarped] = hitColor[2];
			buf_warped_residual[numTermsInWarped] = residual;
			buf_warped_weight[numTermsInWarped] = hw;
			buf_warped_refColor[numTermsInWarped] = lpc_color[i];
			numTermsInWarped++;
		}
	}

	while(numTermsInWarped % 4 != 0)
	{
		buf_warped_idepth[numTermsInWarped] = 0;
		buf_warped_u[numTermsInWarped] = 0;
		buf_warped_v[numTermsInWarped] = 0;
		buf_warped_dx[numTermsInWarped] = 0;
		buf_warped_dy[numTermsInWarped] = 0;
		buf_warped_residual[numTermsInWarped] = 0;
		buf_warped_weight[numTermsInWarped] = 0;
		buf_warped_refColor[numTermsInWarped] = 0;
		numTermsInWarped++;
	}

	buf_warped_n = numTermsInWarped;

	if(debugPlot)
	{
		IOWrap::displayImage("RES", resImage, false);
		IOWrap::waitKey(0);
		delete resImage;
	}

	Vec6 rs;
	rs[0] = E;
	rs[1] = numTermsInE;
	rs[2] = sumSquaredShiftT / (sumSquaredShiftNum + 0.1);
	rs[3] = 0;
	rs[4] = sumSquaredShiftRT / (sumSquaredShiftNum + 0.1);
	rs[5] = numSaturated / (float)numTermsInE;

	return rs;
}


// Set depth data of the last frame in the coarse tracker
void CoarseTracker::setCoarseTrackingRef(std::vector<FrameHessian*> frameHessians)
{
	assert(frameHessians.size() > 0);
	lastRef = frameHessians.back();
	makeCoarseDepthL0(frameHessians);	// Calculate depth pyramid and weight depth from previously projected points

	refFrameID = lastRef->shell->id;
	lastRef_aff_g2l = lastRef->aff_g2l();

	firstCoarseRMSE = -1;
}


// Select the best transformation (with the smallest residuals) in all the tries
bool CoarseTracker::trackNewestCoarse(
		FrameHessian* newFrameHessian,
		SE3 &lastToNew_out, AffLight &aff_g2l_out,
		int coarsestLvl,
		Vec5 minResForAbort,
		IOWrap::Output3DWrapper* wrap)
{
	debugPlot = setting_render_displayCoarseTrackingFull;
	debugPrint = false;

	assert(coarsestLvl < 5 && coarsestLvl < pyrLevelsUsed);

	lastResiduals.setConstant(NAN);
	lastFlowIndicators.setConstant(1000);

	// Current frame to track
	newFrame = newFrameHessian;
	int maxIterations[] = {10, 20, 50, 50, 50};	// Maximum number of iterations to solve the system for each pyramid level
	float lambdaExtrapolationLimit = 0.001;

	SE3 refToNew_current = lastToNew_out;	// Transformation to be tried from the previous keyframe to the current frame
	AffLight aff_g2l_current = aff_g2l_out;		// Parameters of the previous frame

	bool haveRepeated = false;

	// From the smallest image of the pyramid to the original size
	for(int lvl = coarsestLvl; lvl >= 0; lvl--)
	{
		Mat88 H; Vec8 b;
		float levelCutoffRepeat = 1;
		Vec6 resOld = calcRes(lvl, refToNew_current, aff_g2l_current, setting_coarseCutoffTH * levelCutoffRepeat);

		while(resOld[5] > 0.6 && levelCutoffRepeat < 50)	// While more than 60% of the residuals are saturated
		{
			// Calculate the residuals again with a higher threshold for the residual
			levelCutoffRepeat *= 2;
			resOld = calcRes(lvl, refToNew_current, aff_g2l_current, setting_coarseCutoffTH * levelCutoffRepeat);

			if(!setting_debugout_runquiet)
				printf("INCREASING cutoff to %f (ratio is %f)!\n", setting_coarseCutoffTH * levelCutoffRepeat, resOld[5]);
		}

		// Get H and b for the Gauss-Newton optimization
		calcGSSSE(lvl, H, b, aff_g2l_current);

		// Lambda value for the Levenberg-Marquardt algorithm
		float lambda = 0.01;	// If the optimization is better, the value of lambda is reduced, otherwise it is increased

		if(debugPrint)
		{
			Vec2f relAff = AffLight::fromToVecExposure(lastRef->ab_exposure, newFrame->ab_exposure, lastRef_aff_g2l, aff_g2l_current).cast<float>();
			printf("lvl%d, it %d (l=%f / %f) %s: %.3f->%.3f (%d -> %d) (|inc| = %f)! \t",
					lvl, -1, lambda, 1.0f,
					"INITIA",
					0.0f,
					resOld[0] / resOld[1],
					 0,(int)resOld[1],
					0.0f);
			std::cout << refToNew_current.log().transpose() << " AFF " << aff_g2l_current.vec().transpose() <<" (rel " << relAff.transpose() << ")\n";
		}

		// Gauss-Newton optimization
		for(int iteration = 0; iteration < maxIterations[lvl]; iteration++)
		{
			// Calculate inc from H and b according to the set settings
			Mat88 Hl = H;

			for(int i = 0; i < 8; i++) Hl(i, i) *= (1 + lambda);
			Vec8 inc = Hl.ldlt().solve(-b);	// Solve Hl * inc = -b for inc
			// inc contains the transforation from the pose of the previous frame to the pose of the current frame

			if(setting_affineOptModeA < 0 && setting_affineOptModeB < 0)	// Fix a, b
			{
				inc.head<6>() = Hl.topLeftCorner<6,6>().ldlt().solve(-b.head<6>());
				inc.tail<2>().setZero();
			}

			if(!(setting_affineOptModeA < 0) && setting_affineOptModeB < 0)	// Fix b
			{
				inc.head<7>() = Hl.topLeftCorner<7,7>().ldlt().solve(-b.head<7>());
				inc.tail<1>().setZero();
			}

			if(setting_affineOptModeA < 0 && !(setting_affineOptModeB < 0))	// Fix a
			{
				Mat88 HlStitch = Hl;
				Vec8 bStitch = b;
				HlStitch.col(6) = HlStitch.col(7);
				HlStitch.row(6) = HlStitch.row(7);
				bStitch[6] = bStitch[7];
				Vec7 incStitch = HlStitch.topLeftCorner<7,7>().ldlt().solve(-bStitch.head<7>());
				inc.setZero();
				inc.head<6>() = incStitch.head<6>();
				inc[6] = 0;
				inc[7] = incStitch[6];
			}

			float extrapFac = 1;
			if(lambda < lambdaExtrapolationLimit) extrapFac = sqrt(sqrt(lambdaExtrapolationLimit / lambda));
			inc *= extrapFac;

			Vec8 incScaled = inc;
			incScaled.segment<3>(0) *= SCALE_XI_ROT;
			incScaled.segment<3>(3) *= SCALE_XI_TRANS;
			incScaled.segment<1>(6) *= SCALE_A;
			incScaled.segment<1>(7) *= SCALE_B;

			if(!std::isfinite(incScaled.sum())) incScaled.setZero();

			SE3 refToNew_new = SE3::exp((Vec6)(incScaled.head<6>())) * refToNew_current;
			AffLight aff_g2l_new = aff_g2l_current;
			aff_g2l_new.a += incScaled[6];
			aff_g2l_new.b += incScaled[7];

			// Calculate residual again after optimizing the pose and scaled the data
			Vec6 resNew = calcRes(lvl, refToNew_new, aff_g2l_new, setting_coarseCutoffTH*levelCutoffRepeat);

			// Accept the new optimization if the residuals with the optimized pose are smaller than the ones with the initial pose
			bool accept = (resNew[0] / resNew[1]) < (resOld[0] / resOld[1]);

			if(debugPrint)
			{
				Vec2f relAff = AffLight::fromToVecExposure(lastRef->ab_exposure, newFrame->ab_exposure, lastRef_aff_g2l, aff_g2l_new).cast<float>();
				printf("lvl %d, it %d (l=%f / %f) %s: %.3f->%.3f (%d -> %d) (|inc| = %f)! \t",
						lvl, iteration, lambda,
						extrapFac,
						(accept ? "ACCEPT" : "REJECT"),
						resOld[0] / resOld[1],
						resNew[0] / resNew[1],
						(int)resOld[1], (int)resNew[1],
						inc.norm());
				std::cout << refToNew_new.log().transpose() << " AFF " << aff_g2l_new.vec().transpose() <<" (rel " << relAff.transpose() << ")\n";
			}

			if(accept)
			{
				// Get H and b for the following iteration of the Gauss-Newton optimization
				calcGSSSE(lvl, H, b, aff_g2l_new);
				resOld = resNew;
				aff_g2l_current = aff_g2l_new;
				refToNew_current = refToNew_new;
				lambda *= 0.5;	// Adapt the lambda for Levenberg-Marquardt
			}
			else
			{
				lambda *= 4;	// Adapt the lambda for Levenberg-Marquardt
				if(lambda < lambdaExtrapolationLimit) lambda = lambdaExtrapolationLimit;
			}

			if(!(inc.norm() > 1e-3))
			{
				if(debugPrint)
					printf("inc too small, break!\n");
				break;
			}
		}

		// Set last residual for that level, as well as flow indicators
		lastResiduals[lvl] = sqrtf((float)(resOld[0] / resOld[1]));
		lastFlowIndicators = resOld.segment<3>(2);
		if(lastResiduals[lvl] > 1.5 * minResForAbort[lvl]) return false;	// minResForAbort contains NAN values set in trackNewCoarse()

		if(levelCutoffRepeat > 1 && !haveRepeated)
		{
			lvl++;
			haveRepeated = true;
			printf("REPEAT LEVEL!\n");
		}
	}

	// Set!
	lastToNew_out = refToNew_current;
	aff_g2l_out = aff_g2l_current;

	if((setting_affineOptModeA != 0 && (fabsf(aff_g2l_out.a) > 1.2))
	|| (setting_affineOptModeB != 0 && (fabsf(aff_g2l_out.b) > 200)))
		return false;

	Vec2f relAff = AffLight::fromToVecExposure(lastRef->ab_exposure, newFrame->ab_exposure, lastRef_aff_g2l, aff_g2l_out).cast<float>();

	if((setting_affineOptModeA == 0 && (fabsf(logf((float)relAff[0])) > 1.5))
	|| (setting_affineOptModeB == 0 && (fabsf((float)relAff[1]) > 200)))
		return false;

	if(setting_affineOptModeA < 0) aff_g2l_out.a = 0;
	if(setting_affineOptModeB < 0) aff_g2l_out.b = 0;

	return true;
}


// Generate depth map with colors
void CoarseTracker::debugPlotIDepthMap(float* minID_pt, float* maxID_pt, std::vector<IOWrap::Output3DWrapper*> &wraps)
{
	if(w[1] == 0) return;

	int lvl = 0;

	{
		// Get pixels with valid idepth
		std::vector<float> allID;
		for(int i = 0; i < h[lvl] * w[lvl]; i++)
		{
			if(idepth[lvl][i] > 0)
				allID.push_back(idepth[lvl][i]);
		}
		std::sort(allID.begin(), allID.end());	// Sort values in ascending order
		int n = allID.size() - 1;

		// Get min and max values in a specific range
		float minID, maxID;
		if(n > 0)
		{
			float minID_new = allID[(int)(n * 0.05)];
			float maxID_new = allID[(int)(n * 0.95)];
			minID = minID_new;
			maxID = maxID_new;
		}
		else
		{
			minID = 0;
			maxID = 0;
		}

		if(minID_pt != 0 && maxID_pt != 0)
		{
			if(*minID_pt < 0 || *maxID_pt < 0)
			{
				*maxID_pt = maxID;
				*minID_pt = minID;
			}
			else
			{
				// Slowly adapt: change by maximum 10% of old span
				float maxChange = 0.3*(*maxID_pt - *minID_pt);

				if(minID < *minID_pt - maxChange)
					minID = *minID_pt - maxChange;
				if(minID > *minID_pt + maxChange)
					minID = *minID_pt + maxChange;

				if(maxID < *maxID_pt - maxChange)
					maxID = *maxID_pt - maxChange;
				if(maxID > *maxID_pt + maxChange)
					maxID = *maxID_pt + maxChange;

				*maxID_pt = maxID;
				*minID_pt = minID;
			}
		}

		MinimalImageB3 mf(w[lvl], h[lvl]);
		mf.setBlack();

		for(int i = 0; i < h[lvl] * w[lvl]; i++)
		{
			int c = lastRef->dIp[lvl][i][0] * 0.9f;
			if(c > 255) c = 255;
			mf.at(i) = Vec3b(c, c, c);
		}

		int wl = w[lvl];
		for(int y = 3; y < h[lvl] - 3; y++)
			for(int x = 3; x < wl - 3; x++)
			{
				int idx = x + y * wl;
				float sid = 0, nid = 0;
				float* bp = idepth[lvl] + idx;

				if(bp[0] > 0) {sid += bp[0]; nid++;}
				if(bp[1] > 0) {sid += bp[1]; nid++;}
				if(bp[-1] > 0) {sid += bp[-1]; nid++;}
				if(bp[wl] > 0) {sid += bp[wl]; nid++;}
				if(bp[-wl] > 0) {sid += bp[-wl]; nid++;}

				if(bp[0] > 0 || nid >= 3)
				{
					float id = ((sid / nid) - minID) / ((maxID - minID));
					mf.setPixelCirc(x, y, makeJet3B(id));
					//mf.at(idx) = makeJet3B(id);
				}
			}
		//IOWrap::displayImage("coarseDepth LVL0", &mf, false);

		for(IOWrap::Output3DWrapper* ow : wraps)
			ow->pushDepthImage(&mf);

		if(debugSaveImages)
		{
			char buf[1000];
			snprintf(buf, 1000, "images_out/predicted_%05d_%05d.png", lastRef->shell->id, refFrameID);
			IOWrap::writeImage(buf,&mf);
		}
	}
}


void CoarseTracker::debugPlotIDepthMapFloat(std::vector<IOWrap::Output3DWrapper*> &wraps)
{
	if(w[1] == 0) return;
	int lvl = 0;
	MinimalImageF mim(w[lvl], h[lvl], idepth[lvl]);
	for(IOWrap::Output3DWrapper* ow : wraps)
		ow->pushDepthImageFloat(&mim, lastRef);
}


CoarseDistanceMap::CoarseDistanceMap(int ww, int hh)
{
	fwdWarpedIDDistFinal = new float[ww*hh/4];

	bfsList1 = new Eigen::Vector2i[ww*hh/4];
	bfsList2 = new Eigen::Vector2i[ww*hh/4];

	int fac = 1 << (pyrLevelsUsed-1);

	coarseProjectionGrid = new PointFrameResidual*[2048*(ww*hh/(fac*fac))];
	coarseProjectionGridNum = new int[ww*hh/(fac*fac)];

	w[0]=h[0]=0;
}


CoarseDistanceMap::~CoarseDistanceMap()
{
	delete[] fwdWarpedIDDistFinal;
	delete[] bfsList1;
	delete[] bfsList2;
	delete[] coarseProjectionGrid;
	delete[] coarseProjectionGridNum;
}


// Assigns to each pixel a value corresponding to the distance to the nearest point projected in the new view
void CoarseDistanceMap::makeDistanceMap(
		std::vector<FrameHessian*> frameHessians,
		FrameHessian* frame)
{
	int w1 = w[1];
	int h1 = h[1];
	int wh1 = w1 * h1;
	for(int i = 0; i < wh1; i++)
		fwdWarpedIDDistFinal[i] = 1000;

	// Make coarse tracking templates for latstRef
	int numItems = 0;

	for(FrameHessian* fh : frameHessians)
	{
		if(frame == fh) continue;

		SE3 fhToNew = frame->PRE_worldToCam * fh->PRE_camToWorld;
		Mat33f R = fhToNew.rotationMatrix().cast<float>();
		Vec3f t = fhToNew.translation().cast<float>();
		Mat33f KRKi = (K[1] * R * Ki[0]);
		Vec3f Kt = (K[1] * t);

		for(PointHessian* ph : fh->pointHessians)
		{
			// Projection of each point of the other frames into the most recent frame
			assert(ph->status == PointHessian::ACTIVE);

			float Ku, Kv;
			bool projIsGood;
			if(setting_use_plenoptic_model)
			{
				projIsGood = projectPointPlenoptic(ph->u, ph->v, ph->idepth_scaled, R, t, Hcalib, Ku, Kv);
				// Get the coordinates in the level 1 of the pyramid
				Ku *= 0.5;
				Kv *= 0.5;
			}
			else
			{
				projIsGood = projectPoint(ph->u, ph->v, ph->idepth_scaled, KRKi, Kt, Ku, Kv);
			}

			// Round u and v to the nearest integer
			int u = Ku + 0.5f;
			int v = Kv + 0.5f;
			if(!((u > 0 && v > 0 && u < w[1] && v < h[1]) && projIsGood)) continue;	// Out of border
			fwdWarpedIDDistFinal[u+w1*v] = 0;	// A point is projected at this position
			bfsList1[numItems] = Eigen::Vector2i(u,v);
			numItems++;
		}
	}

	growDistBFS(numItems);	// Calculate the distance to the nearest point for each pixel with the Breadth-first search (BFS) approach
}


void CoarseDistanceMap::makeInlierVotes(std::vector<FrameHessian*> frameHessians)
{

}


// Calculate the distance to the nearest point for each pixel with the Breadth-first search (BFS) approach
void CoarseDistanceMap::growDistBFS(int bfsNum)
{
	assert(w[0] != 0);

	int w1 = w[1], h1 = h[1];

	// Breadth-first search (BFS) approach to create a distance map for up to 40 distance levels
	for(int k = 1; k < 40; k++)
	{
		int bfsNum2 = bfsNum;
		std::swap<Eigen::Vector2i*>(bfsList1, bfsList2);
		bfsNum = 0;

		if(k % 2 == 0)	// For even k check only direct neighbors (left, right, up, down)
		{
			for(int i = 0; i < bfsNum2; i++)	// Iterate of the number of all projected points from other keyframes in the newest keyframe
			{
				// Coordinates of the current pixel
				int x = bfsList2[i][0];
				int y = bfsList2[i][1];

				if(x == 0 || y == 0 || x == w1 - 1 || y == h1 - 1) continue;	// Border of the image

				int idx = x + y * w1;

				if(fwdWarpedIDDistFinal[idx+1] > k)	// Check and update right neighbor
				{
					fwdWarpedIDDistFinal[idx+1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x+1,y); bfsNum++;
				}
				if(fwdWarpedIDDistFinal[idx-1] > k)	// Check and update left neighbor
				{
					fwdWarpedIDDistFinal[idx-1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x-1,y); bfsNum++;
				}
				if(fwdWarpedIDDistFinal[idx+w1] > k)	// Check and update bottom neighbor
				{
					fwdWarpedIDDistFinal[idx+w1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x,y+1); bfsNum++;
				}
				if(fwdWarpedIDDistFinal[idx-w1] > k)	// Check and update top neighbor
				{
					fwdWarpedIDDistFinal[idx-w1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x,y-1); bfsNum++;
				}
			}
		}
		else	// For odd k check direct and diagonal neighbors
		{
			for(int i = 0; i < bfsNum2; i++)
			{
				// Coordinates of the current pixel
				int x = bfsList2[i][0];
				int y = bfsList2[i][1];

				if(x == 0 || y == 0 || x == w1 - 1 || y == h1 - 1) continue;	// Border of the image

				int idx = x + y * w1;

				if(fwdWarpedIDDistFinal[idx+1] > k)	// Check and update right neighbor
				{
					fwdWarpedIDDistFinal[idx+1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x+1,y); bfsNum++;
				}
				if(fwdWarpedIDDistFinal[idx-1] > k)	// Check and update left neighbor
				{
					fwdWarpedIDDistFinal[idx-1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x-1,y); bfsNum++;
				}
				if(fwdWarpedIDDistFinal[idx+w1] > k)	// Check and update bottom neighbor
				{
					fwdWarpedIDDistFinal[idx+w1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x,y+1); bfsNum++;
				}
				if(fwdWarpedIDDistFinal[idx-w1] > k)	// Check and update top neighbor
				{
					fwdWarpedIDDistFinal[idx-w1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x,y-1); bfsNum++;
				}

				if(fwdWarpedIDDistFinal[idx+1+w1] > k)	// Check and update bottom right neighbor
				{
					fwdWarpedIDDistFinal[idx+1+w1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x+1,y+1); bfsNum++;
				}
				if(fwdWarpedIDDistFinal[idx-1+w1] > k)	// Check and update bottom left neighbor
				{
					fwdWarpedIDDistFinal[idx-1+w1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x-1,y+1); bfsNum++;
				}
				if(fwdWarpedIDDistFinal[idx-1-w1] > k)	// Check and update top left neighbor
				{
					fwdWarpedIDDistFinal[idx-1-w1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x-1,y-1); bfsNum++;
				}
				if(fwdWarpedIDDistFinal[idx+1-w1] > k)	// Check and update top right neighbor
				{
					fwdWarpedIDDistFinal[idx+1-w1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x+1,y-1); bfsNum++;
				}
			}
		}
	}
}


void CoarseDistanceMap::addIntoDistFinal(int u, int v)
{
	if(w[0] == 0) return;
	bfsList1[0] = Eigen::Vector2i(u,v);
	fwdWarpedIDDistFinal[u+w[1]*v] = 0;
	growDistBFS(1);
}


void CoarseDistanceMap::makeK(CalibHessian* HCalib)
{
	this->Hcalib = HCalib;

	w[0] = wG[0];
	h[0] = hG[0];

	fx[0] = HCalib->fxl();
	fy[0] = HCalib->fyl();
	cx[0] = HCalib->cxl();
	cy[0] = HCalib->cyl();

	if(setting_use_plenoptic_model)
	{
		f[0] = HCalib->fl();
		bL0[0] = HCalib->bL0l();
		B[0] = HCalib->Bl();
		s[0] = HCalib->sl();
		sx[0] = HCalib->sxl();
		sy[0] = HCalib->syl();
	}

	for (int level = 1; level < pyrLevelsUsed; ++ level)
	{
		w[level] = w[0] >> level;
		h[level] = h[0] >> level;
		fx[level] = fx[level-1] * 0.5;
		fy[level] = fy[level-1] * 0.5;
		cx[level] = (cx[0] + 0.5) / ((int)1<<level) - 0.5;
		cy[level] = (cy[0] + 0.5) / ((int)1<<level) - 0.5;

		if(setting_use_plenoptic_model)
		{
			f[level] = f[level-1];
			bL0[level] = bL0[level-1];
			B[level] = B[level-1];
			s[level] = s[level-1] / 0.5;
			sx[level] = sx[level-1] / 0.5;
			sy[level] = sy[level-1] / 0.5;
		}
	}

	for (int level = 0; level < pyrLevelsUsed; ++ level)
	{
		K[level]  << fx[level], 0.0, cx[level], 0.0, fy[level], cy[level], 0.0, 0.0, 1.0;
		Ki[level] = K[level].inverse();
		fxi[level] = Ki[level](0,0);
		fyi[level] = Ki[level](1,1);
		cxi[level] = Ki[level](0,2);
		cyi[level] = Ki[level](1,2);

		if(setting_use_plenoptic_model)
		{
			fi[level] = 1 / f[level];
			bL0i[level] = 1 / bL0[level];
			Bi[level] = 1 / B[level];
			si[level] = 1 / s[level];
			sxi[level] = 1 / sx[level];
			syi[level] = 1 / sy[level];
		}
	}
}

}
