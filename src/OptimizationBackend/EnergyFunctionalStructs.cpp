/**
* @brief Definition of the class EFResidual.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file EnergyFunctionalStructs.cpp
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#include "OptimizationBackend/EnergyFunctionalStructs.h"
#include "OptimizationBackend/EnergyFunctional.h"
#include "FullSystem/FullSystem.h"
#include "FullSystem/HessianBlocks.h"
#include "FullSystem/Residuals.h"

#if !defined(__SSE3__) && !defined(__SSE2__) && !defined(__SSE1__)
#include "SSE2NEON.h"
#endif

namespace prism_vo
{

void EFResidual::takeDataF()
{
	std::swap<RawResidualJacobian*>(J, data->J);	// Point on the latest Jacobian data without copying large data

	if(setting_use_depth_residual && isDepthResidual)
	{
		JpJdF.setZero();
	}
	else
	{
		Vec2f JI_JI_Jd = J->JIdx2 * J->Jpdd;	// (d[r] / d[x,y]) * (d[r] / d[x,y]) * (d[x,y] / d[idepth]) = (d[r] / d[x,y]) * (d[r] / d[idepth])

		// (d[x,y] / d[xi]) * (d[r] / d[x,y]) * (d[r] / d[idepth]) = (d[r] / d[xi]) * (d[r] / d[idepth])
		for(int i = 0; i < 6; i++)
			JpJdF[i] = J->Jpdxi[0][i] * JI_JI_Jd[0] + J->Jpdxi[1][i] * JI_JI_Jd[1];

		JpJdF.segment<2>(6) = J->JabJIdx * J->Jpdd;	// (d[r] / d[ab]) * (d[r] / d[x,y]) * (d[x,y] / d[idepth]) = (d[r] / d[ab]) * (d[r] / d[idepth])
	}
}


void EFFrame::takeData()
{
	prior = data->getPrior().head<8>();	// getPrior() returns a vector with initial values or zeroes for translation and rotation
	delta = data->get_state_minus_stateZero().head<8>();
	delta_prior =  (data->get_state() - data->getPriorZero()).head<8>();	// getPriorZero() returns a vector with zeroes

	assert(data->frameID != -1);

	frameID = data->frameID;
}


void EFPoint::takeData()
{
	priorF = data->hasDepthPrior ? setting_idepthFixPrior*SCALE_IDEPTH*SCALE_IDEPTH : 0;
	if(setting_solverMode & SOLVER_REMOVE_POSEPRIOR) priorF=0;

	deltaF = data->idepth-data->idepth_zero;
}


void EFResidual::fixLinearizationF(EnergyFunctional* ef)
{
	for(int i=0;i<patternNum;i+=4)
	{
		__m128 rtz;
		if(setting_use_depth_residual && isDepthResidual)
		{
			// If the host and target frames are the same, we need to use the depth data
			// Load the depth residual Jacobian for the inverse depth residual
			__m128 DeltaF = _mm_set1_ps((float)(point->deltaF));	// Keep the value in inverse metric depth and not in inverse virtual depth because we optimize the inverse metric depth and the conversion is already done in Jrdid
			rtz = _mm_load_ps(((float*)&J->resF)+i);
			rtz = _mm_sub_ps(rtz,_mm_mul_ps(_mm_load_ps(((float*)&J->Jrdid) + i), DeltaF));
		}
		else
		{
			Vec8f dp = ef->adHTdeltaF[hostIDX+ef->nFrames*targetIDX];	// Get delta

			// compute Jp*delta
			__m128 Jp_delta_x = _mm_set1_ps(J->Jpdxi[0].dot(dp.head<6>())
											+ J->Jpdc[0].dot(ef->cDeltaF)
											+ J->Jpdd[0] * point->deltaF);
			__m128 Jp_delta_y = _mm_set1_ps(J->Jpdxi[1].dot(dp.head<6>())
											+ J->Jpdc[1].dot(ef->cDeltaF)
											+ J->Jpdd[1] * point->deltaF);
			__m128 delta_a = _mm_set1_ps((float)(dp[6]));
			__m128 delta_b = _mm_set1_ps((float)(dp[7]));

			// PATTERN: rtz = resF - [JI*Jp Ja]*delta.
			rtz = _mm_load_ps(((float*)&J->resF)+i);
			rtz = _mm_sub_ps(rtz,_mm_mul_ps(_mm_load_ps(((float*)(J->JIdx)) + i), Jp_delta_x));
			rtz = _mm_sub_ps(rtz,_mm_mul_ps(_mm_load_ps(((float*)(J->JIdx + 1)) + i), Jp_delta_y));
			rtz = _mm_sub_ps(rtz,_mm_mul_ps(_mm_load_ps(((float*)(J->JabF)) + i), delta_a));
			rtz = _mm_sub_ps(rtz,_mm_mul_ps(_mm_load_ps(((float*)(J->JabF + 1)) + i), delta_b));
		}
		_mm_store_ps(((float*)&res_toZeroF) + i, rtz);
	}

	isLinearized = true;
}

}
