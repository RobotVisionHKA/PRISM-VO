/**
* @brief Declaration of the class AccumulatedTopHessianSSE.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file AccumulatedTopHessian.h
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#pragma once

#include "util/NumType.h"
#include "OptimizationBackend/MatrixAccumulators.h"
#include "vector"
#include <math.h>
#include "util/IndexThreadReduce.h"

namespace prism_vo
{

class EFPoint;
class EnergyFunctional;

class AccumulatedTopHessianSSE
{
public:
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
	inline AccumulatedTopHessianSSE()
	{
		for(int tid=0;tid < NUM_THREADS; tid++)
		{
			nres[tid]=0;
			acc[tid]=0;
			nframes[tid]=0;
		}
	};

	inline ~AccumulatedTopHessianSSE()
	{
		for(int tid=0;tid < NUM_THREADS; tid++)
		{
			if(acc[tid] != 0) delete[] acc[tid];
		}
	};

	inline void setZero(int nFrames, int min=0, int max=1, Vec10* stats=0, int tid=0)
	{
		if(nFrames != nframes[tid])
		{
			if(acc[tid] != 0) delete[] acc[tid];
#if USE_XI_MODEL
			acc[tid] = new Accumulator14[nFrames*nFrames];
#else
			acc[tid] = new AccumulatorApprox[nFrames*nFrames];
#endif
		}

		for(int i=0;i<nFrames*nFrames;i++)
		{ acc[tid][i].initialize(); }

		nframes[tid]=nFrames;
		nres[tid]=0;

	}

	void stitchDouble(MatXX &H, VecX &b, EnergyFunctional const * const EF, bool usePrior, bool useDelta, int tid=0);

	template<int mode> void addPoint(EFPoint* p, EnergyFunctional const * const ef, int tid=0);

	void stitchDoubleMT(IndexThreadReduce<Vec10>* red, MatXX &H, VecX &b, EnergyFunctional const * const EF, bool usePrior, bool MT)
	{
		// Sum up, splitting by bock in square
		if(MT)
		{
			MatXX Hs[NUM_THREADS];
			VecX bs[NUM_THREADS];
			for(int i=0;i<NUM_THREADS;i++)
			{
				assert(nframes[0] == nframes[i]);
				Hs[i] = MatXX::Zero(nframes[0]*8+CPARS, nframes[0]*8+CPARS);
				bs[i] = VecX::Zero(nframes[0]*8+CPARS);
			}

			red->reduce(boost::bind(&AccumulatedTopHessianSSE::stitchDoubleInternal,
				this,Hs, bs, EF, usePrior,  _1, _2, _3, _4), 0, nframes[0]*nframes[0], 0);

			// Sum up results
			H = Hs[0];
			b = bs[0];

			for(int i=1;i<NUM_THREADS;i++)
			{
				H.noalias() += Hs[i];
				b.noalias() += bs[i];
				nres[0] += nres[i];
			}
		}
		else
		{
			H = MatXX::Zero(nframes[0]*8+CPARS, nframes[0]*8+CPARS);
			b = VecX::Zero(nframes[0]*8+CPARS);
			stitchDoubleInternal(&H, &b, EF, usePrior,0,nframes[0]*nframes[0],0,-1);
		}

		// Make diagonal by copying over parts
		for(int h=0;h<nframes[0];h++)
		{
			int hIdx = CPARS+h*8;
			H.block<CPARS,8>(0,hIdx).noalias() = H.block<8,CPARS>(hIdx,0).transpose();

			for(int t=h+1;t<nframes[0];t++)
			{
				int tIdx = CPARS+t*8;
				H.block<8,8>(hIdx, tIdx).noalias() += H.block<8,8>(tIdx, hIdx).transpose();
				H.block<8,8>(tIdx, hIdx).noalias() = H.block<8,8>(hIdx, tIdx).transpose();
			}
		}
	}

	int nframes[NUM_THREADS];

	// acc is the accumulator for the global frame Hessian and gradient (pose + affine + intrinsics). It stores all terms that will end up in the final system matrix H and vector b after Schur complement
	EIGEN_ALIGN16 AccumulatorApprox* acc[NUM_THREADS];

	int nres[NUM_THREADS];

	template<int mode> void addPointsInternal(
			std::vector<EFPoint*>* points, EnergyFunctional const * const ef,
			int min=0, int max=1, Vec10* stats=0, int tid=0)
	{
		for(int i=min;i<max;i++) addPoint<mode>((*points)[i],ef,tid);
	}

private:

	void stitchDoubleInternal(
			MatXX* H, VecX* b, EnergyFunctional const * const EF, bool usePrior,
			int min, int max, Vec10* stats, int tid);
};

}
