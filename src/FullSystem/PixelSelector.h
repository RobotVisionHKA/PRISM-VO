/**
* @brief Functions to select pixels.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file PixelSelector.h
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#pragma once

#include "util/NumType.h"
#include "util/globalFuncs.h"

namespace prism_vo
{

const float minUseGrad_pixsel = 10;

// Select sparsified points with enough gradient
template<int pot>
inline int gridMaxSelection(Eigen::Vector3f* grads, Eigen::Vector3f* depths, bool* map_out, bool* map_idepth_available, bool* map_idepth_selected, int w, int h, float THFac)
{
	float idepthCutoff = std::numeric_limits<float>::infinity();
	if (setting_initialize_with_depth_map) idepthCutoff = computeDepthCutoff(depths, w, h);

	memset(map_out, 0, sizeof(bool)*w*h);
	memset(map_idepth_available, 0, sizeof(bool)*w*h);
	memset(map_idepth_selected, 0, sizeof(bool)*w*h);

	bool depthAvailable = false;
	bool depthSelected = false;

	int numGood = 0;
	for(int y=1;y<h-pot;y+=pot)
	{
		for(int x=1;x<w-pot;x+=pot)
		{
			int bestXXID = -1;
			int bestYYID = -1;
			int bestXYID = -1;
			int bestYXID = -1;

			float bestXX=0, bestYY=0, bestXY=0, bestYX=0;

			Eigen::Vector3f* grads0 = grads+x+y*w;
			Eigen::Vector3f* depths0 = depths+x+y*w;

			for(int dx=0;dx<pot;dx++)
				for(int dy=0;dy<pot;dy++)
				{
					int idx = dx+dy*w;
					Eigen::Vector3f g=grads0[idx];
					float idepth = depths0[idx][0];

					float sqgd = g.tail<2>().squaredNorm();
					float TH = THFac*minUseGrad_pixsel * (0.75f);

					if (sqgd <= TH * TH)
						continue;

					// Compute directional gradient magnitudes
					float agx = fabs((float)g[1]);
					float agy = fabs((float)g[2]);
					float gxpy = fabs((float)(g[1] - g[2]));
					float gxmy = fabs((float)(g[1] + g[2]));

					// Depth-based weighting
					float depthWeight = 1.0f;
					depthAvailable = true;
					depthSelected = true;

					if (setting_initialize_with_depth_map)
					{
						if (!(idepth > 0 && std::isfinite(idepth)))
						{
							depthWeight = setting_depthWeightPenalty;  // Penalize pixels with too far depth (adjustable)
							depthAvailable = false;
							depthSelected = false;
						}

						if (depthAvailable && (idepth < idepthCutoff))
						{
							depthWeight = setting_depthWeightPenalty;  // Penalize pixels with invalid depth (adjustable)
							depthSelected = false;
						}
					}

					// Apply depth weighting
					agx *= depthWeight;
					agy *= depthWeight;
					gxpy *= depthWeight;
					gxmy *= depthWeight;

					// Select local maxima in 4 orientation-like directions
					if (agx > bestXX) { bestXX = agx; bestXXID = idx; }
					if (agy > bestYY) { bestYY = agy; bestYYID = idx; }
					if (gxpy > bestXY) { bestXY = gxpy; bestXYID = idx; }
					if (gxmy > bestYX) { bestYX = gxmy; bestYXID = idx; }
				}

			bool* map0 = map_out+x+y*w;
			bool* mapidepthAvailable = map_idepth_available+x+y*w;
			bool* mapidepthSelected = map_idepth_selected+x+y*w;

			if(bestXXID>=0)
			{
				if(!map0[bestXXID])
					numGood++;
				map0[bestXXID] = true;
				mapidepthAvailable[bestXXID] = depthAvailable;
				mapidepthSelected[bestXXID] = depthSelected;

			}
			if(bestYYID>=0)
			{
				if(!map0[bestYYID])
					numGood++;
				map0[bestYYID] = true;
				mapidepthAvailable[bestYYID] = depthAvailable;
				mapidepthSelected[bestYYID] = depthSelected;

			}
			if(bestXYID>=0)
			{
				if(!map0[bestXYID])
					numGood++;
				map0[bestXYID] = true;
				mapidepthAvailable[bestXYID] = depthAvailable;
				mapidepthSelected[bestXYID] = depthSelected;

			}
			if(bestYXID>=0)
			{
				if(!map0[bestYXID])
					numGood++;
				map0[bestYXID] = true;
				mapidepthAvailable[bestYXID] = depthAvailable;
				mapidepthSelected[bestYXID] = depthSelected;

			}
		}
	}

	return numGood;
}


inline int gridMaxSelection(Eigen::Vector3f* grads, Eigen::Vector3f* depths, bool* map_out, bool* map_idepth_available, bool* map_idepth_selected, int w, int h, int pot, float THFac)
{
	float idepthCutoff = std::numeric_limits<float>::infinity();
	if (setting_initialize_with_depth_map) idepthCutoff = computeDepthCutoff(depths, w, h);

	memset(map_out, 0, sizeof(bool)*w*h);
	memset(map_idepth_available, 0, sizeof(bool)*w*h);
	memset(map_idepth_selected, 0, sizeof(bool)*w*h);

	bool depthAvailable = false;
	bool depthSelected = false;

	int numGood = 0;
	for(int y=1;y<h-pot;y+=pot)
	{
		for(int x=1;x<w-pot;x+=pot)
		{
			int bestXXID = -1;
			int bestYYID = -1;
			int bestXYID = -1;
			int bestYXID = -1;

			float bestXX=0, bestYY=0, bestXY=0, bestYX=0;

			Eigen::Vector3f* grads0 = grads+x+y*w;
			Eigen::Vector3f* depths0 = depths+x+y*w;

			for(int dx=0;dx<pot;dx++)
				for(int dy=0;dy<pot;dy++)
				{
					int idx = dx+dy*w;
					Eigen::Vector3f g=grads0[idx];
					float idepth = depths0[idx][0];

					float sqgd = g.tail<2>().squaredNorm();
					float TH = THFac*minUseGrad_pixsel * (0.75f);

					if (sqgd <= TH * TH)
						continue;

					// Compute directional gradient magnitudes
					float agx = fabs((float)g[1]);
					float agy = fabs((float)g[2]);
					float gxpy = fabs((float)(g[1]-g[2]));
					float gxmy = fabs((float)(g[1]+g[2]));

					// Depth-based weighting
					float depthWeight = 1.0f;
					depthAvailable = true;
					depthSelected = true;

					if (setting_initialize_with_depth_map)
					{
						if (!(idepth > 0 && std::isfinite(idepth)))
						{
							depthWeight = setting_depthWeightPenalty;  // Penalize pixels with invalid depth (adjustable)
							depthAvailable = false;
							depthSelected = false;
						}

						if (depthAvailable && (idepth < idepthCutoff))
						{
							depthWeight = setting_depthWeightPenalty;  // Penalize pixels with too far depth (adjustable)
							depthSelected = false;
						}
					}

					// Apply depth weighting
					agx *= depthWeight;
					agy *= depthWeight;
					gxpy *= depthWeight;
					gxmy *= depthWeight;

					// Select local maxima in 4 orientation-like directions
					if(agx > bestXX) {bestXX=agx; bestXXID=idx;}
					if(agy > bestYY) {bestYY=agy; bestYYID=idx;}
					if(gxpy > bestXY) {bestXY=gxpy; bestXYID=idx;}
					if(gxmy > bestYX) {bestYX=gxmy; bestYXID=idx;}
				}

			bool* map0 = map_out+x+y*w;
			bool* mapidephAvailable = map_idepth_available+x+y*w;
			bool* mapidephSelected = map_idepth_selected+x+y*w;

			if(bestXXID>=0)
			{
				if(!map0[bestXXID])
					numGood++;
				map0[bestXXID] = true;
				mapidephAvailable[bestXXID] = depthAvailable;
				mapidephSelected[bestXXID] = depthSelected;

			}
			if(bestYYID>=0)
			{
				if(!map0[bestYYID])
					numGood++;
				map0[bestYYID] = true;
				mapidephAvailable[bestYYID] = depthAvailable;
				mapidephSelected[bestYYID] = depthSelected;

			}
			if(bestXYID>=0)
			{
				if(!map0[bestXYID])
					numGood++;
				map0[bestXYID] = true;
				mapidephAvailable[bestXYID] = depthAvailable;
				mapidephSelected[bestXYID] = depthSelected;

			}
			if(bestYXID>=0)
			{
				if(!map0[bestYXID])
					numGood++;
				map0[bestYXID] = true;
				mapidephAvailable[bestYXID] = depthAvailable;
				mapidephSelected[bestYXID] = depthSelected;

			}
		}
	}

	return numGood;
}


inline int makePixelStatus(Eigen::Vector3f* grads, Eigen::Vector3f* depths, bool* map, bool* mapidepthAvailable, bool* mapidepthSelected, int w, int h, float desiredDensity, int recsLeft = 5, float THFac = 1)
{
	if(sparsityFactor < 1) sparsityFactor = 1;

	int numGoodPoints;

	// Select sparsified points with enough gradient
	if(sparsityFactor == 1) numGoodPoints = gridMaxSelection<1>(grads, depths, map, mapidepthAvailable, mapidepthSelected, w, h, THFac);
	else if(sparsityFactor == 2) numGoodPoints = gridMaxSelection<2>(grads, depths, map, mapidepthAvailable, mapidepthSelected, w, h, THFac);
	else if(sparsityFactor == 3) numGoodPoints = gridMaxSelection<3>(grads, depths, map, mapidepthAvailable, mapidepthSelected, w, h, THFac);
	else if(sparsityFactor == 4) numGoodPoints = gridMaxSelection<4>(grads, depths, map, mapidepthAvailable, mapidepthSelected, w, h, THFac);
	else if(sparsityFactor == 5) numGoodPoints = gridMaxSelection<5>(grads, depths, map, mapidepthAvailable, mapidepthSelected, w, h, THFac);
	else if(sparsityFactor == 6) numGoodPoints = gridMaxSelection<6>(grads, depths, map, mapidepthAvailable, mapidepthSelected, w, h, THFac);
	else if(sparsityFactor == 7) numGoodPoints = gridMaxSelection<7>(grads, depths, map, mapidepthAvailable, mapidepthSelected, w, h, THFac);
	else if(sparsityFactor == 8) numGoodPoints = gridMaxSelection<8>(grads, depths, map, mapidepthAvailable, mapidepthSelected, w, h, THFac);
	else if(sparsityFactor == 9) numGoodPoints = gridMaxSelection<9>(grads, depths, map, mapidepthAvailable, mapidepthSelected, w, h, THFac);
	else if(sparsityFactor == 10) numGoodPoints = gridMaxSelection<10>(grads, depths, map, mapidepthAvailable, mapidepthSelected, w, h, THFac);
	else if(sparsityFactor == 11) numGoodPoints = gridMaxSelection<11>(grads, depths, map, mapidepthAvailable, mapidepthSelected, w, h, THFac);
	else numGoodPoints = gridMaxSelection(grads, depths, map, mapidepthAvailable, mapidepthSelected, w, h, sparsityFactor, THFac);

	// Number of points is approximately proportional to sparsityFactor^2

	float quotia = numGoodPoints / (float)(desiredDensity);

	int newSparsity = (sparsityFactor * sqrtf(quotia)) + 0.7f;

	if(newSparsity < 1) newSparsity = 1;

	float oldTHFac = THFac;
	if(newSparsity == 1 && sparsityFactor == 1) THFac = 0.5;

	if((abs(newSparsity - sparsityFactor) < 1 && THFac == oldTHFac) ||
			( quotia > 0.8 &&  1.0f / quotia > 0.8) ||
			recsLeft == 0)
	{

		// printf(" \n");
		// All good
		sparsityFactor = newSparsity;
		return numGoodPoints;
	}
	else
	{
		// printf(" -> re-evaluate! \n");
		// Re-evaluate
		sparsityFactor = newSparsity;
		return makePixelStatus(grads, depths, map, mapidepthAvailable, mapidepthSelected, w, h, desiredDensity, recsLeft - 1, THFac);
	}
}

}
