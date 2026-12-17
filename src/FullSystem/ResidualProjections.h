/**
* @brief Functions for the point projection.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file ResidualProjections.h
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#pragma once

#include "util/NumType.h"
#include "FullSystem/FullSystem.h"
#include "FullSystem/HessianBlocks.h"
#include "util/settings.h"

namespace prism_vo
{

EIGEN_STRONG_INLINE float derive_idepth(
		const Vec3f &t, const float &u, const float &v,
		const int &dx, const int &dy, const float &dxInterp,
		const float &dyInterp, const float &drescale)
{
	return (dxInterp*drescale * (t[0]-t[2]*u)
			+ dyInterp*drescale * (t[1]-t[2]*v))*SCALE_IDEPTH;
}


EIGEN_STRONG_INLINE bool projectPoint(
		const float &u_pt,const float &v_pt,
		const float &idepth,
		const Mat33f &KRKi, const Vec3f &Kt,
		float &Ku, float &Kv)
{
	Vec3f ptp = KRKi * Vec3f(u_pt,v_pt, 1) + Kt * idepth;
	Ku = ptp[0] / ptp[2];
	Kv = ptp[1] / ptp[2];
	return Ku > 1.1f && Kv > 1.1f && Ku < wM3G && Kv < hM3G;
}


EIGEN_STRONG_INLINE bool projectPoint(
		const float &u_pt,const float &v_pt,
		const float &idepth,
		const int &dx, const int &dy,
		CalibHessian* const &HCalib,
		const Mat33f &R, const Vec3f &t,
		float &drescale, float &u, float &v,
		float &Ku, float &Kv, Vec3f &KliP, float &new_idepth, int lvl = 0)
{
	float lvlScale = 1.0f / (1 << lvl);

	float fxl = HCalib->fxl() * lvlScale;
	float fyl = HCalib->fyl() * lvlScale;
	float cxl = (HCalib->cxl() + 0.5) * lvlScale - 0.5;
	float cyl = (HCalib->cyl() + 0.5) * lvlScale - 0.5;

	// dx and dy are for the pattern
	KliP = Vec3f(
			(u_pt + dx - cxl) * (1 / fxl),
			(v_pt + dy - cyl) * (1 / fyl),
			1);

	Vec3f ptp = R * KliP + t * idepth;
	drescale = 1.0f / ptp[2];	// 1/(lambda2/lambda)	// The last component of ptp is not changed with the multiplication by K
	new_idepth = idepth * drescale;	// 1/lambda2

	if(!(drescale > 0)) return false;

	u = ptp[0] * drescale;
	v = ptp[1] * drescale;
	Ku = u * fxl + cxl;
	Kv = v * fyl + cyl;

	return Ku > 1.1f && Kv > 1.1f && Ku < (wG[lvl] - 3) && Kv < (hG[lvl] - 3);
}


EIGEN_STRONG_INLINE bool projectPointPlenoptic(
		const float &u_pt,const float &v_pt,
		const float &idepth,
		const Mat33f &R, const Vec3f &t,
		CalibHessian* const &HCalib,
		float &xv2_p, float &yv2_p)
{
	float xc1, yc1, zc1;
	zc1 = 1 / idepth; //1 / (HCalib->fli() - (1 / bL1));
	float bL1 = 1 / (HCalib->fli() - (1 / zc1));
	xc1 = (zc1 / bL1) * (u_pt - HCalib->cxl()) * HCalib->sxl();
	yc1 = (zc1 / bL1) * (v_pt - HCalib->cyl()) * HCalib->syl();

	Vec3f Xc2 = R * Vec3f(xc1, yc1, zc1) + t;

	float bL2 = 1 / (HCalib->fli() - (1.0f / Xc2[2]));

	float zv2_p;
	xv2_p = (1 / Xc2[2]) * bL2 * Xc2[0] * HCalib->sxli() + HCalib->cxl();
	yv2_p = (1 / Xc2[2]) * bL2 * Xc2[1] * HCalib->syli() + HCalib->cyl();
	zv2_p = (bL2 - HCalib->bL0l()) * HCalib->Bli();

	bool OOB_isGood = xv2_p > 1.1f && yv2_p > 1.1f && xv2_p < wM3G && yv2_p < hM3G;
	bool bL1_isGood = bL1 >= HCalib->fl();
	bool bL2_isGood = bL2 >= HCalib->fl();

	return OOB_isGood && bL1_isGood && bL2_isGood;
}


EIGEN_STRONG_INLINE bool projectPointPlenoptic(
		const float &u_pt,const float &v_pt,
		const float &idepth,
		const int &dx, const int &dy,
		CalibHessian* const &HCalib,
		const Mat33f &R, const Vec3f &t,
		float &drescale, float &u, float &v,
		float &xv2_p, float &yv2_p, Vec3f &Xc1, float &new_idepth, int lvl = 0)
{
	float lvlScale = 1.0f / (1 << lvl);

	// Get the calibration parameters for the specified level
	float fl = HCalib->fl();
	float fli = 1.0 / fl;
	float cxl = (HCalib->cxl() + 0.5) * lvlScale - 0.5;
	float cyl = (HCalib->cyl() + 0.5) * lvlScale - 0.5;
	float sxl = HCalib->sxl() / lvlScale;
	float sxli = 1.0 / sxl;
	float syl = HCalib->syl() / lvlScale;
	float syli = 1.0 / syl;
	float bL0l = HCalib->bL0l();
	float Bl = HCalib->Bl();
	float Bli = 1.0 / Bl;

	float xc1, yc1, zc1;
	zc1 = 1 / idepth; //1 / (HCalib->fli() - (1 / bL1));
	float bL1 = 1 / (fli - (1 / zc1));
	// dx and dy are for the pattern
	xc1 = (zc1 / bL1) * (u_pt + dx - cxl) * sxl;
	yc1 = (zc1 / bL1) * (v_pt + dy - cyl) * syl;

	Xc1 = Vec3f(xc1, yc1, zc1);

	Vec3f Xc2 = R * Xc1 + t;
	new_idepth = 1.0f / Xc2[2];
	drescale = new_idepth / idepth;

	if(!(new_idepth > 0)) return false;

	u = Xc2[0] * new_idepth;
	v = Xc2[1] * new_idepth;

	float bL2 = 1 / (fli - (1.0f / Xc2[2]));

	float xv2, yv2, zv2;
	xv2 = bL2 * u;
	yv2 = bL2 * v;
	zv2 = bL2 - bL0l;

	float zv2_p;
	xv2_p = sxli * xv2 + cxl;
	yv2_p = syli * yv2 + cyl;
	zv2_p = Bli * zv2;

	bool OOB_isGood = xv2_p > 1.1f && yv2_p > 1.1f && xv2_p < (wG[lvl] - 3) && yv2_p < (hG[lvl] - 3);
	bool bL1_isGood = bL1 >= fl;
	bool bL2_isGood = bL2 >= fl;

	return OOB_isGood && bL1_isGood && bL2_isGood;
}

}
