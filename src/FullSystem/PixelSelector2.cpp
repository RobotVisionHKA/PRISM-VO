/**
* @brief Definition of the class PixelSelector.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file PixelSelector2.cpp
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#include "FullSystem/PixelSelector2.h"
 
// 



#include "util/NumType.h"
#include "IOWrapper/ImageDisplay.h"
#include "util/globalCalib.h"
#include "FullSystem/HessianBlocks.h"
#include "util/globalFuncs.h"

namespace prism_vo
{

PixelSelector::PixelSelector(int w, int h)
{
	randomPattern = new unsigned char[w * h];
	std::srand(3141592);	// Want to be deterministic
	for(int i = 0; i < w * h; i++) randomPattern[i] = rand() & 0xFF;

	currentPotential = 3;

	gradHist = new int[100 * (1 + w / 32) * (1 + h / 32)];
	ths = new float[(w / 32) * (h / 32) + 100];
	thsSmoothed = new float[(w / 32) * (h / 32) + 100];

	allowFast = false;
	gradHistFrame = 0;
}


PixelSelector::~PixelSelector()
{
	delete[] randomPattern;
	delete[] gradHist;
	delete[] ths;
	delete[] thsSmoothed;
}


int computeHistQuantil(int* hist, float below)
{
	int th = hist[0] * below + 0.5f;
	for(int i = 0; i < 90; i++)
	{
		th -= hist[i + 1];
		if(th < 0) return i;
	}

	return 90;
}


// Get the region-adaptive gradient threshold by splitting the image into blocks
void PixelSelector::makeHists(const FrameHessian* const fh)
{
	gradHistFrame = fh;
	float * mapmax0 = fh->absSquaredGrad[0];

	int w = wG[0];
	int h = hG[0];

	// Dimensions of the blocks
	int w32 = w / 32;
	int h32 = h / 32;
	thsStep = w32;

	// Loop through each block in the image
	for(int y = 0; y < h32; y++)
		for(int x = 0; x < w32; x++)
		{
			float* map0 = mapmax0 + 32 * x + 32 * y * w;
			int* hist0 = gradHist;	// + 50*(x+y*w32);
			memset(hist0, 0, sizeof(int) * 50);

			// Loop through each pixel in the block
			for(int j = 0; j < 32; j++) for(int i = 0; i < 32; i++)
			{
				int it = i + 32 * x;
				int jt = j + 32 * y;
				if(it > w - 2 || jt > h - 2 || it < 1 || jt < 1) continue;	// Pixel near the border of the image
				int g = sqrtf(map0[i + j * w]);	// Get the gradient magnitude
				if(g > 48) g = 48;
				hist0[g + 1]++;
				hist0[0]++;
			}
			// Compute the quantil-based threshold
			ths[x + y * w32] = computeHistQuantil(hist0, setting_minGradHistCut) + setting_minGradHistAdd;
		}

	// Smooth the thresholds using neighboring blocks
	for(int y = 0; y < h32; y++)
		for(int x = 0; x < w32;x ++)
		{
			float sum = 0, num = 0;
			// Left neighbors
			if(x > 0)
			{
				if(y > 0) 	{num++;		sum += ths[x - 1 + (y - 1) * w32];}
				if(y < h32 - 1) {num++;	sum += ths[x - 1 + (y + 1) * w32];}
				num++; sum += ths[x - 1 + (y) * w32];
			}

			// Right neighbors
			if(x < w32 - 1)
			{
				if(y > 0) 	{num++;		sum += ths[x + 1 + (y - 1) * w32];}
				if(y < h32 - 1) {num++;	sum+=ths[x + 1 + (y + 1) * w32];}
				num++; sum += ths[x + 1 + (y) * w32];
			}

			// Top and bottom neighbors
			if(y > 0) 	{num++;		sum += ths[x + (y - 1) * w32];}
			if(y < h32 - 1) {num++;	sum += ths[x + (y + 1) * w32];}
			num++; sum += ths[x + y * w32];

			// Compute the smoothed threshold
			thsSmoothed[x + y * w32] = (sum / num) * (sum / num);
		}
}


// Select points in the new frame and return the number of selected points
int PixelSelector::makeMaps(const FrameHessian* const fh,
		float* map_out, bool* map_idepth_available, bool* map_idepth_selected, float density, int recursionsLeft, bool plot, float thFactor)
{
	float numHave = 0;
	float numWant = density;
	float quotia;
	int idealPotential = currentPotential;

	{
		// The number of selected pixels behaves approximately as
		// K / (pot+1)^2, where K is a scene-dependent constant.
		// We will allow sub-selecting pixels by up to a quotia of 0.25, otherwise we will re-select.

		// Get the region-adaptive gradient threshold by splitting the image into blocks
		if(fh != gradHistFrame) makeHists(fh);

		// Select! Select points with enough gradient in several regions using different pyramid levels
		// Returns the number of selected pixels at levels 0, 1, and 2 of the pyramid
		Eigen::Vector3i n = this->select(fh, map_out, map_idepth_available, map_idepth_selected, currentPotential, thFactor);

		// Sub-select!
		numHave = n[0] + n[1] + n[2];
		quotia = numWant / numHave;

		// By default, we want to over-sample by 40% just to be sure
		float K = numHave * (currentPotential + 1) * (currentPotential + 1);
		idealPotential = sqrtf(K / numWant) - 1;	// Round down
		if(idealPotential < 1) idealPotential = 1;

		if(recursionsLeft > 0 && quotia > 1.25 && currentPotential > 1)
		{
			// Re-sample to get more points!
			// Potential needs to be smaller
			if(idealPotential >= currentPotential)
				idealPotential = currentPotential - 1;

	//		printf("PixelSelector: have %.2f%%, need %.2f%%. RESAMPLE with pot %d -> %d.\n",
	//				100*numHave/(float)(wG[0]*hG[0]),
	//				100*numWant/(float)(wG[0]*hG[0]),
	//				currentPotential,
	//				idealPotential);
			currentPotential = idealPotential;
			return makeMaps(fh, map_out, map_idepth_available, map_idepth_selected, density, recursionsLeft - 1, plot, thFactor);
		}
		else if(recursionsLeft > 0 && quotia < 0.25)
		{
			// Re-sample to get less points!
			if(idealPotential<=currentPotential)
				idealPotential = currentPotential+1;

	//		printf("PixelSelector: have %.2f%%, need %.2f%%. RESAMPLE with pot %d -> %d.\n",
	//				100*numHave/(float)(wG[0]*hG[0]),
	//				100*numWant/(float)(wG[0]*hG[0]),
	//				currentPotential,
	//				idealPotential);
			currentPotential = idealPotential;
			return makeMaps(fh, map_out, map_idepth_available, map_idepth_selected, density, recursionsLeft - 1, plot, thFactor);
		}
	}

	// Random subsampling of the selected pixels to refine their density
	int numHaveSub = numHave;
	if(quotia < 0.95)
	{
		int wh = wG[0] * hG[0];
		int rn = 0;
		unsigned char charTH = 255 * quotia;
		for(int i = 0; i < wh; i++)
		{
			if(map_out[i] != 0)
			{
				if(randomPattern[rn] > charTH)
				{
					map_out[i] = 0;
					numHaveSub--;
				}
				rn++;
			}
		}
	}

//	printf("PixelSelector: have %.2f%%, need %.2f%%. KEEPCURR with pot %d -> %d. Subsampled to %.2f%%\n",
//			100*numHave/(float)(wG[0]*hG[0]),
//			100*numWant/(float)(wG[0]*hG[0]),
//			currentPotential,
//			idealPotential,
//			100*numHaveSub/(float)(wG[0]*hG[0]));

	currentPotential = idealPotential;

	// Visualization of the selected pixels overlaid on the grayscale image
	if(plot)
	{
		int w = wG[0];
		int h = hG[0];

		MinimalImageB3 img(w, h);

		for(int i = 0; i < w * h; i++)
		{
			float c = fh->dI[i][0] * 0.7;
			if(c > 255) c = 255;
			img.at(i) = Vec3b(c, c, c);
		}
		IOWrap::displayImage("Selector Image", &img);

		for(int y = 0; y < h; y++)
			for(int x = 0; x < w; x++)
			{
				int i = x + y * w;
				if(map_out[i] == 1 && map_idepth_selected[i] == true)
					img.setPixelCirc(x, y, Vec3b(0, 255, 0));
				else if(map_out[i] == 2 && map_idepth_selected[i] == true)
					img.setPixelCirc(x, y, Vec3b(255, 0, 0));
				else if(map_out[i] == 4 && map_idepth_selected[i] == true)
					img.setPixelCirc(x, y, Vec3b(0, 0, 255));
				else if((map_out[i] == 1 || map_out[i] == 2 || map_out[i] == 3) && map_idepth_available[i] == true && map_idepth_selected[i] == false)
					img.setPixelCirc(x, y, Vec3b(255, 255, 0));
				else if((map_out[i] == 1 || map_out[i] == 2 || map_out[i] == 3) && map_idepth_available[i] == false && map_idepth_selected[i] == false)
					img.setPixelCirc(x, y, Vec3b(255, 0, 255));
			}
		IOWrap::displayImage("Selector Pixels", &img);
	}

	return numHaveSub;
}


// Select points with enough gradient in several regions using different pyramid levels
// Returns the number of selected pixels at levels 0, 1, and 2 of the pyramid
// From an image and its gradient pyramid, pick points that are strong, directionally diverse, and evenly distributed across the image at multiple scales
Eigen::Vector3i PixelSelector::select(const FrameHessian* const fh,
		float* map_out, bool* map_idepth_available, bool* map_idepth_selected, int pot, float thFactor)
{
	Eigen::Vector3f const * const map0 = fh->dI;	// Contains intensity, horizontal gradient, vertical gradient

	// For pyramid levels 0, 1, 2
	float * mapmax0 = fh->absSquaredGrad[0];
	float * mapmax1 = fh->absSquaredGrad[1];
	float * mapmax2 = fh->absSquaredGrad[2];

	int w = wG[0];
	int w1 = wG[1];
	int w2 = wG[2];
	int h = hG[0];

	float idepthCutoff = std::numeric_limits<float>::infinity();
	if (setting_initialize_with_depth_map) idepthCutoff = computeDepthCutoff(fh->dIDepth, w, h);

	// Predefined directional vectors sampled from a unit circle
	const Vec2f directions[16] = {
				Vec2f(0,       1.0000),
				Vec2f(0.3827,  0.9239),
				Vec2f(0.1951,  0.9808),
				Vec2f(0.9239,  0.3827),
				Vec2f(0.7071,  0.7071),
				Vec2f(0.3827,  0.9239),
				Vec2f(0.8315,  0.5556),
				Vec2f(0.8315, -0.5556),
				Vec2f(0.5556, -0.8315),
				Vec2f(0.9808,  0.1951),
				Vec2f(0.9239, -0.3827),
				Vec2f(0.7071, -0.7071),
				Vec2f(0.5556,  0.8315),
				Vec2f(0.9808, -0.1951),
				Vec2f(1.0000,  0.0000),
				Vec2f(0.1951, -0.9808)};

	memset(map_out, 0, w * h * sizeof(PixelSelectorStatus));
	memset(map_idepth_available, 0, w * h * sizeof(bool));
	memset(map_idepth_selected, 0, w * h * sizeof(bool));

	// Gradients become weaker at coarser pyramid levels, so thresholds are adjusted accordingly
	float dw1 = setting_gradDownweightPerLevel;
	float dw2 = dw1 * dw1;

	// Selected pixels at each level
	// n2: number of selected fine-level (level 0) pixels
	// n3: medium-level (level 1)
	// n4: coarse-level (level 2)
	int n3 = 0, n2 = 0, n4 = 0;

	bool depthAvailable = true;
	bool depthSelected = true;

	for(int y4 = 0; y4 < h; y4 += (4 * pot)) for(int x4 = 0; x4 < w; x4 += (4 * pot))
	{
		int my3 = std::min((4 * pot), h - y4);
		int mx3 = std::min((4 * pot), w - x4);

		int bestIdx4 = -1;
		float bestVal4 = 0;

		// To diversify selected pixels, random preferred gradient directions are chosen from 16 evenly spaced unit vectors on a circle
		Vec2f dir4 = directions[randomPattern[n2] & 0xF];

		for(int y3 = 0; y3 < my3; y3 += (2 * pot)) for(int x3 = 0; x3 < mx3; x3 += (2* pot))
		{
			int x34 = x3 + x4;
			int y34 = y3 + y4;

			int my2 = std::min((2 * pot), h - y34);
			int mx2 = std::min((2 * pot), w - x34);

			int bestIdx3 = -1;
			float bestVal3 = 0;

			Vec2f dir3 = directions[randomPattern[n2] & 0xF];

			for(int y2 = 0; y2 < my2; y2 += pot) for(int x2 = 0; x2 < mx2; x2 += pot)
			{
				int x234 = x2 + x34;
				int y234 = y2 + y34;

				int my1 = std::min(pot, h - y234);
				int mx1 = std::min(pot, w - x234);

				int bestIdx2 = -1;
				float bestVal2 = 0;

				Vec2f dir2 = directions[randomPattern[n2] & 0xF];

				for(int y1 = 0; y1 < my1; y1 += 1) for(int x1 = 0; x1 < mx1; x1 += 1)
				{
					assert(x1 + x234 < w);
					assert(y1 + y234 < h);

					int idx = x1 + x234 + w * (y1 + y234);
					int xf = x1 + x234;
					int yf = y1 + y234;

					if(xf < 4 || xf >= w - 5 || yf < 4 || yf > h - 4) continue;

					float pixelTH0 = thsSmoothed[(xf >> 5) + (yf >> 5) * thsStep];
					float pixelTH1 = pixelTH0 * dw1;
					float pixelTH2 = pixelTH1 * dw2;

					// Pyramid level 0
					float ag0 = mapmax0[idx];

					if (ag0 <= pixelTH0 * thFactor)
						continue; // skip weak gradients

					Vec2f ag0d = map0[idx].tail<2>();	// Get horizontal gradient and vertical gradient
					float dirNorm = fabsf((float)(ag0d.dot(dir2)));
					if(!setting_selectDirectionDistribution) dirNorm = ag0;

					// Prefer valid depth, but don't skip invalid ones
					float depthWeight = 1.0f;
					depthAvailable = true;
					depthSelected = true;

					if (setting_initialize_with_depth_map)
					{
						float idepth = fh->dIDepth[idx][0];
						if (!(idepth > 0 && std::isfinite(idepth)))
						{
							depthWeight = setting_depthWeightPenalty; // penalize pixels with too far depth (adjustable)
							depthAvailable = false;
							depthSelected = false;
						}

						if (depthAvailable && (idepth < idepthCutoff))
						{
							depthWeight = setting_depthWeightPenalty; // penalize pixels with invalid depth (adjustable)
							depthSelected = false;
						}
					}
					float score = dirNorm * depthWeight;

					if(score > bestVal2)
					{ bestVal2 = score; bestIdx2 = idx; bestIdx3 = -2; bestIdx4 = -2;}

					if(bestIdx3 == -2) continue;

					// Pyramid level 1
					float ag1 = mapmax1[(int)(xf * 0.5f + 0.25f) + (int)(yf * 0.5f + 0.25f) * w1];
					if(ag1 > pixelTH1 * thFactor)
					{
						Vec2f ag0d = map0[idx].tail<2>();
						float dirNorm = fabsf((float)(ag0d.dot(dir3)));
						if(!setting_selectDirectionDistribution) dirNorm = ag1;

						if(dirNorm > bestVal3)
						{ bestVal3 = dirNorm; bestIdx3 = idx; bestIdx4 = -2;}
					}
					if(bestIdx4 == -2) continue;

					// Pyramid level 2
					float ag2 = mapmax2[(int)(xf * 0.25f + 0.125) + (int)(yf * 0.25f + 0.125) * w2];
					if(ag2 > pixelTH2 * thFactor)
					{
						Vec2f ag0d = map0[idx].tail<2>();
						float dirNorm = fabsf((float)(ag0d.dot(dir4)));
						if(!setting_selectDirectionDistribution) dirNorm = ag2;

						if(dirNorm > bestVal4)
						{ bestVal4 = dirNorm; bestIdx4 = idx; }
					}
				}

				if(bestIdx2 > 0)
				{
					map_idepth_available[bestIdx2] = depthAvailable;
					map_idepth_selected[bestIdx2] = depthSelected;
					map_out[bestIdx2] = 1;
					bestVal3 = 1e10;
					n2++;
				}
			}

			if(bestIdx3 > 0)
			{
				map_idepth_available[bestIdx3] = depthAvailable;
				map_idepth_selected[bestIdx3] = depthSelected;
				map_out[bestIdx3] = 2;
				bestVal4 = 1e10;
				n3++;
			}
		}

		if(bestIdx4 > 0)
		{
			map_idepth_available[bestIdx4] = depthAvailable;
			map_idepth_selected[bestIdx4] = depthSelected;
			map_out[bestIdx4] = 4;
			n4++;
		}
	}

	return Eigen::Vector3i(n2, n3, n4);
}

}
