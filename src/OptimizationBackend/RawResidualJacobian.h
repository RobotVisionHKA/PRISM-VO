/**
* @brief Declaration of the class RawResidualJacobian.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file RawResidualJacobian.h
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#pragma once

#include "util/NumType.h"

namespace prism_vo
{
struct RawResidualJacobian
{
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
	// ================== New structure: save independently =============
	VecNRf resF;

	// The two rows of d[x,y] / d[xi]
	Vec6f Jpdxi[2];			// 2x6 for the pinhole model

	// The two rows of d[x,y] / d[C]
	VecCf Jpdc[2];			// 2x4

	// The two rows of d[x,y] / d[idepth]
	Vec2f Jpdd;				// 2x1

	// The partial derivative of the depth residual with respect to the inverse depth
	// The value of d[rd] / d[idepth]
	VecNRf Jrdid;			// 8x1

	// The two rows of d[x,y,v] / d[idepth]
	//Vec3f Jpdd_plenoptic;				// 3x1

	// The two columns of d[r] / d[x,y]. This is the image gradient in x and y directions
	VecNRf JIdx[2];			// 8x2 The pattern has 8 pixels

	// The two columns of d[r] / d[ab]
	VecNRf JabF[2];			// 8x2 The pattern has 8 pixels

	// = JIdx^T * JIdx (inner product). Only as a shorthand
	Mat22f JIdx2;				// 2x2

	// = Jab^T * JIdx (inner product). Only as a shorthand
	Mat22f JabJIdx;			// 2x2

	// = Jab^T * Jab (inner product). Only as a shorthand
	Mat22f Jab2;			// 2x2
};

}
