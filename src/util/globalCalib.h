/**
* @brief Declaration of functions to create the pyramid.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file globalCalib.h
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#pragma once

#include "util/settings.h"
#include "util/NumType.h"
#include "util/Undistort.h"

namespace prism_vo
{
	extern int wG[PYR_LEVELS], hG[PYR_LEVELS];
	extern float fxG[PYR_LEVELS], fyG[PYR_LEVELS],
		  cxG[PYR_LEVELS], cyG[PYR_LEVELS];
	
	extern float fG[PYR_LEVELS], bL0G[PYR_LEVELS],
		  BG[PYR_LEVELS], sG[PYR_LEVELS],
		  sxG[PYR_LEVELS], syG[PYR_LEVELS];

	extern float fxiG[PYR_LEVELS], fyiG[PYR_LEVELS],
		  cxiG[PYR_LEVELS], cyiG[PYR_LEVELS];
	
	extern float fiG[PYR_LEVELS], bL0iG[PYR_LEVELS],
		  BiG[PYR_LEVELS], siG[PYR_LEVELS],
		  sxiG[PYR_LEVELS], syiG[PYR_LEVELS];

	extern Eigen::Matrix3f KG[PYR_LEVELS],KiG[PYR_LEVELS];

	extern float wM3G;
	extern float hM3G;

	void setGlobalCalib(int w, int h, const Eigen::Matrix3f &K);
	void setGlobalCalib(int w, int h, const Eigen::Matrix3f &K, plenopticParams &plenParams);
	float fromInvMetricDepthToInvVirtualDepth(float id, int lvl=0);

}
