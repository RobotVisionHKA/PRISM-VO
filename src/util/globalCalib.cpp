/**
* @brief Definition of functions to create the pyramid.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file globalCalib.cpp
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#include "util/globalCalib.h"
#include "util/Undistort.h"
#include "stdio.h"
#include <iostream>

namespace prism_vo
{
	int wG[PYR_LEVELS], hG[PYR_LEVELS];
	float fxG[PYR_LEVELS], fyG[PYR_LEVELS],
		  cxG[PYR_LEVELS], cyG[PYR_LEVELS];
	
	float fG[PYR_LEVELS], bL0G[PYR_LEVELS],
		  BG[PYR_LEVELS], sG[PYR_LEVELS],
		  sxG[PYR_LEVELS], syG[PYR_LEVELS];

	float fxiG[PYR_LEVELS], fyiG[PYR_LEVELS],
		  cxiG[PYR_LEVELS], cyiG[PYR_LEVELS];
	
	float fiG[PYR_LEVELS], bL0iG[PYR_LEVELS],
		  BiG[PYR_LEVELS], siG[PYR_LEVELS],
		  sxiG[PYR_LEVELS], syiG[PYR_LEVELS];

	Eigen::Matrix3f KG[PYR_LEVELS], KiG[PYR_LEVELS];

	float wM3G;
	float hM3G;

	// Determines the number of images in the pyramid and calculates the K-matrix parameters for all levels
	void setGlobalCalib(int w, int h,const Eigen::Matrix3f &K)
	{
		int wlvl=w;
		int hlvl=h;
		pyrLevelsUsed=1;
		while(wlvl%2==0 && hlvl%2==0 && wlvl*hlvl > 5000 && pyrLevelsUsed < PYR_LEVELS)
		{
			wlvl /=2;
			hlvl /=2;
			pyrLevelsUsed++;
		}
		printf("using pyramid levels 0 to %d. coarsest resolution: %d x %d!\n",
				pyrLevelsUsed-1, wlvl, hlvl);
		if(wlvl>100 && hlvl > 100)
		{
			printf("\n\n===============WARNING!===================\n "
					"using not enough pyramid levels.\n"
					"Consider scaling to a resolution that is a multiple of a power of 2.\n");
		}
		if(pyrLevelsUsed < 3)
		{
			printf("\n\n===============WARNING!===================\n "
					"I need higher resolution.\n"
					"I will probably segfault.\n");
		}

		wM3G = w-3;
		hM3G = h-3;

		wG[0] = w;
		hG[0] = h;
		KG[0] = K;
		fxG[0] = K(0,0);
		fyG[0] = K(1,1);
		cxG[0] = K(0,2);
		cyG[0] = K(1,2);
		KiG[0] = KG[0].inverse();
		fxiG[0] = KiG[0](0,0);
		fyiG[0] = KiG[0](1,1);
		cxiG[0] = KiG[0](0,2);
		cyiG[0] = KiG[0](1,2);

		for (int level = 1; level < pyrLevelsUsed; ++ level)
		{
			wG[level] = w >> level;
			hG[level] = h >> level;

			fxG[level] = fxG[level-1] * 0.5;
			fyG[level] = fyG[level-1] * 0.5;
			cxG[level] = (cxG[0] + 0.5) / ((int)1<<level) - 0.5;
			cyG[level] = (cyG[0] + 0.5) / ((int)1<<level) - 0.5;

			KG[level]  << fxG[level], 0.0, cxG[level], 0.0, fyG[level], cyG[level], 0.0, 0.0, 1.0;	// synthetic
			KiG[level] = KG[level].inverse();

			fxiG[level] = KiG[level](0,0);
			fyiG[level] = KiG[level](1,1);
			cxiG[level] = KiG[level](0,2);
			cyiG[level] = KiG[level](1,2);
		}
	}

	// Calculates the plenoptic parameters for all levels
	void setGlobalCalib(int w, int h,const Eigen::Matrix3f &K, plenopticParams &plenParams)
	{
		setGlobalCalib(w, h, K);

		fG[0] = plenParams.f_m;
		bL0G[0] = plenParams.bL0_m;
		BG[0] = plenParams.B_m;
		sG[0] = plenParams.s_m;
		sxG[0] = plenParams.sx_m;
		syG[0] = plenParams.sy_m;

		fiG[0] = 1 / fG[0];
		bL0iG[0] = 1 / bL0G[0];
		BiG[0] = 1 / BG[0];
		siG[0] = 1 / sG[0];
		sxiG[0] = 1 / sxG[0];
		syiG[0] = 1 / syG[0];

		for (int level = 1; level < pyrLevelsUsed; ++ level)
		{
			// Scale only values in pixels and not the one in mm
			fG[level] = fG[level-1];
			bL0G[level] = bL0G[level-1];
			BG[level] = BG[level-1];
			sG[level] = sG[level-1] / 0.5;
			sxG[level] = sxG[level-1] / 0.5;
			syG[level] = syG[level-1] / 0.5;

			fiG[level] = 1 / fG[level];
			bL0iG[level] = 1 / bL0G[level];
			BiG[level] = 1 / BG[level];
			siG[level] = 1 / sG[level];
			sxiG[level] = 1 / sxG[level];
			syiG[level] = 1 / syG[level];
		}
	}

	float fromInvMetricDepthToInvVirtualDepth(float id, int lvl)
	{
		return BG[lvl] / (1 / (1 / fG[lvl] - id) - bL0G[lvl]);
	}

}
