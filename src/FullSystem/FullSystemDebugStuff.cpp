/**
* @brief Additional functions for the class FullSystem.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file FullSystemDebugStuff.cpp
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#include "FullSystem/FullSystem.h"
 
#include "stdio.h"
#include "util/globalFuncs.h"
#include <Eigen/LU>
#include <algorithm>
#include "IOWrapper/ImageDisplay.h"
#include "IOWrapper/ImageRW.h"
#include "util/globalCalib.h"
#include <Eigen/SVD>
#include <Eigen/Eigenvalues>
#include <algorithm>

#include "FullSystem/ImmaturePoint.h"

namespace prism_vo
{
	void FullSystem::debugPlotTracking()
	{
		if(disableAllDisplay) return;
		if(!setting_render_plotTrackingFull) return;
		int wh = hG[0]*wG[0];

		int idx=0;
		for(FrameHessian* f : frameHessians)
		{
			std::vector<MinimalImageB3* > images;

			// Make images for all frames. will be deleted by the FrameHessian's destructor
			for(FrameHessian* f2 : frameHessians)
				if(f2->debugImage == 0) f2->debugImage = new MinimalImageB3(wG[0], hG[0]);

			for(FrameHessian* f2 : frameHessians)
			{
				MinimalImageB3* debugImage=f2->debugImage;
				images.push_back(debugImage);

				Eigen::Vector3f* fd = f2->dI;

				Vec2 affL = AffLight::fromToVecExposure(f2->ab_exposure, f->ab_exposure, f2->aff_g2l(), f->aff_g2l());

				for(int i=0;i<wh;i++)
				{
					// Brightness transfer
					float colL = affL[0] * fd[i][0] + affL[1];
					if(colL<0) colL=0; if(colL>255) colL =255;
					debugImage->at(i) = Vec3b(colL, colL, colL);
				}
			}

			for(PointHessian* ph : f->pointHessians)
			{
				assert(ph->status == PointHessian::ACTIVE);
				if(ph->status == PointHessian::ACTIVE || ph->status == PointHessian::MARGINALIZED)
				{
					for(PointFrameResidual* r : ph->residuals)
						r->debugPlot();
					f->debugImage->setPixel9(ph->u+0.5, ph->v+0.5, makeRainbow3B(ph->idepth_scaled));
				}
			}

			char buf[100];
			snprintf(buf, 100, "IMG %d", idx);
			IOWrap::displayImageStitch(buf, images);
			idx++;
		}

		IOWrap::waitKey(0);
	}


	void FullSystem::debugPlot(std::string name)
	{
		if(disableAllDisplay) return;
		if(!setting_render_renderWindowFrames) return;
		std::vector<MinimalImageB3* > images;

		float minID=0, maxID=0;
		if((int)(freeDebugParam5+0.5f) == 7 || (debugSaveImages&&false))
		{
			std::vector<float> allID;
			for(unsigned int f=0;f<frameHessians.size();f++)
			{
				for(PointHessian* ph : frameHessians[f]->pointHessians)
					if(ph!=0) allID.push_back(ph->idepth_scaled);

				for(PointHessian* ph : frameHessians[f]->pointHessiansMarginalized)
					if(ph!=0) allID.push_back(ph->idepth_scaled);

				for(PointHessian* ph : frameHessians[f]->pointHessiansOut)
					if(ph!=0) allID.push_back(ph->idepth_scaled);
			}
			std::sort(allID.begin(), allID.end());
			int n = allID.size()-1;
			minID = allID[(int)(n*0.05)];
			maxID = allID[(int)(n*0.95)];

			// Slowly adapt: change by maximum 10% of old span
			float maxChange = 0.1*(maxIdJetVisDebug - minIdJetVisDebug);
			if(maxIdJetVisDebug < 0  || minIdJetVisDebug < 0 ) maxChange = 1e5;

			if(minID < minIdJetVisDebug - maxChange)
				minID = minIdJetVisDebug - maxChange;
			if(minID > minIdJetVisDebug + maxChange)
				minID = minIdJetVisDebug + maxChange;

			if(maxID < maxIdJetVisDebug - maxChange)
				maxID = maxIdJetVisDebug - maxChange;
			if(maxID > maxIdJetVisDebug + maxChange)
				maxID = maxIdJetVisDebug + maxChange;

			maxIdJetVisDebug = maxID;
			minIdJetVisDebug = minID;
		}

		int wh = hG[0]*wG[0];
		for(unsigned int f=0;f<frameHessians.size();f++)
		{
			MinimalImageB3* img = new MinimalImageB3(wG[0],hG[0]);
			images.push_back(img);

			Eigen::Vector3f* fd = frameHessians[f]->dI;

			for(int i=0;i<wh;i++)
			{
				int c = fd[i][0]*0.9f;
				if(c>255) c=255;
				img->at(i) = Vec3b(c,c,c);
			}

			if((int)(freeDebugParam5+0.5f) == 0)
			{
				for(PointHessian* ph : frameHessians[f]->pointHessians)
				{
					if(ph==0) continue;

					img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, makeRainbow3B(ph->idepth_scaled));
				}
				for(PointHessian* ph : frameHessians[f]->pointHessiansMarginalized)
				{
					if(ph==0) continue;
					img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, makeRainbow3B(ph->idepth_scaled));
				}
				for(PointHessian* ph : frameHessians[f]->pointHessiansOut)
					img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(255,255,255));
			}
			else if((int)(freeDebugParam5+0.5f) == 1)
			{
				for(PointHessian* ph : frameHessians[f]->pointHessians)
				{
					if(ph==0) continue;
					img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, makeRainbow3B(ph->idepth_scaled));
				}

				for(PointHessian* ph : frameHessians[f]->pointHessiansMarginalized)
					img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(0,0,0));

				for(PointHessian* ph : frameHessians[f]->pointHessiansOut)
					img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(255,255,255));
			}
			else if((int)(freeDebugParam5+0.5f) == 2)
			{

			}
			else if((int)(freeDebugParam5+0.5f) == 3)
			{
				for(ImmaturePoint* ph : frameHessians[f]->immaturePoints)
				{
					if(ph==0) continue;
					if(ph->lastTraceStatus==ImmaturePointStatus::IPS_GOOD ||
							ph->lastTraceStatus==ImmaturePointStatus::IPS_SKIPPED ||
							ph->lastTraceStatus==ImmaturePointStatus::IPS_BADCONDITION)
					{
						if(!std::isfinite(ph->idepth_max))
							img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(0,0,0));
						else
						{
							img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, makeRainbow3B((ph->idepth_min + ph->idepth_max)*0.5f));
						}
					}
				}
			}
			else if((int)(freeDebugParam5+0.5f) == 4)
			{
				for(ImmaturePoint* ph : frameHessians[f]->immaturePoints)
				{
					if(ph==0) continue;

					if(ph->lastTraceStatus==ImmaturePointStatus::IPS_GOOD)
						img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(0,255,0));
					if(ph->lastTraceStatus==ImmaturePointStatus::IPS_OOB)
						img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(255,0,0));
					if(ph->lastTraceStatus==ImmaturePointStatus::IPS_OUTLIER)
						img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(0,0,255));
					if(ph->lastTraceStatus==ImmaturePointStatus::IPS_SKIPPED)
						img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(255,255,0));
					if(ph->lastTraceStatus==ImmaturePointStatus::IPS_BADCONDITION)
						img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(255,255,255));
					if(ph->lastTraceStatus==ImmaturePointStatus::IPS_UNINITIALIZED)
						img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(0,0,0));
				}
			}
			else if((int)(freeDebugParam5+0.5f) == 5)
			{
				for(ImmaturePoint* ph : frameHessians[f]->immaturePoints)
				{
					if(ph==0) continue;

					if(ph->lastTraceStatus==ImmaturePointStatus::IPS_UNINITIALIZED) continue;
					float d = freeDebugParam1 * (sqrtf(ph->quality)-1);
					if(d<0) d=0;
					if(d>1) d=1;
					img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(0,d*255,(1-d)*255));
				}

			}
			else if((int)(freeDebugParam5+0.5f) == 6)
			{
				for(PointHessian* ph : frameHessians[f]->pointHessians)
				{
					if(ph==0) continue;
					if(ph->my_type==0)
						img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(255,0,255));
					if(ph->my_type==1)
						img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(255,0,0));
					if(ph->my_type==2)
						img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(0,0,255));
					if(ph->my_type==3)
						img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(0,255,255));
				}
				for(PointHessian* ph : frameHessians[f]->pointHessiansMarginalized)
				{
					if(ph==0) continue;
					if(ph->my_type==0)
						img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(255,0,255));
					if(ph->my_type==1)
						img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(255,0,0));
					if(ph->my_type==2)
						img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(0,0,255));
					if(ph->my_type==3)
						img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(0,255,255));
				}

			}
			if((int)(freeDebugParam5+0.5f) == 7)
			{
				for(PointHessian* ph : frameHessians[f]->pointHessians)
				{
					img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, makeJet3B((ph->idepth_scaled-minID) / ((maxID-minID))));
				}
				for(PointHessian* ph : frameHessians[f]->pointHessiansMarginalized)
				{
					if(ph==0) continue;
					img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(0,0,0));
				}
			}
		}
		IOWrap::displayImageStitch(name.c_str(), images);
		IOWrap::waitKey(5);

		for(unsigned int i=0;i<images.size();i++)
			delete images[i];

		if((debugSaveImages&&false))
		{
			for(unsigned int f=0;f<frameHessians.size();f++)
			{
				MinimalImageB3* img = new MinimalImageB3(wG[0],hG[0]);
				Eigen::Vector3f* fd = frameHessians[f]->dI;

				for(int i=0;i<wh;i++)
				{
					int c = fd[i][0]*0.9f;
					if(c>255) c=255;
					img->at(i) = Vec3b(c,c,c);
				}

				for(PointHessian* ph : frameHessians[f]->pointHessians)
				{
					img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, makeJet3B((ph->idepth_scaled-minID) / ((maxID-minID))));
				}
				for(PointHessian* ph : frameHessians[f]->pointHessiansMarginalized)
				{
					if(ph==0) continue;
					img->setPixelCirc(ph->u+0.5f, ph->v+0.5f, Vec3b(0,0,0));
				}

				char buf[1000];
				snprintf(buf, 1000, "images_out/kf_%05d_%05d_%02d.png",
						frameHessians.back()->shell->id,  frameHessians.back()->frameID, f);
				IOWrap::writeImage(buf,img);

				delete img;
			}
		}
	}


	// Visualization of the residuals overlaid on the grayscale image
	void FullSystem::debugPlotResiduals(FrameHessian* fh)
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

		// Previous image to display the inverse depth residual
		MinimalImageB3 imgm1(w, h);

		for(int i = 0; i < w * h; i++)
		{
			float c = frameHessians[frameHessians.size() - 2]->dI[i][0] * 0.7;
			if(c > 255) c = 255;
			imgm1.at(i) = Vec3b(c, c, c);
		}

		MinimalImageB3* img_photometric_residuals = img.getClone();
		MinimalImageB3* img_photometric_residuals_hweight = img.getClone();
		MinimalImageB3* img_photometric_residuals_weight = img.getClone();

		std::vector<DebugResidual> local_photometric_residuals;
		{
			std::lock_guard<std::mutex> lock(debugMutex);
			local_photometric_residuals = debugPhotometricResiduals;
		}

		bool plot_residual_trails = false;
		if (plot_residual_trails)
		{
			int max_trail_length = 5;

			// Update trails
			for(const auto& p : local_photometric_residuals)
			{
				auto& trail = debugTrails[p.id];
				trail.push_back(Eigen::Vector2f(p.u, p.v));
				if(trail.size() > max_trail_length) trail.pop_front();
			}

			// Draw trails
			for(auto& kv : debugTrails)
			{
				// Newer optimization step is drawn green and thicker, older optimization step is faded blue (almost black) and thiner
				auto& trail = kv.second;
				for(size_t i = 1; i < trail.size(); i++)
				{
					Eigen::Vector2f p1 = trail[i-1];
					Eigen::Vector2f p2 = trail[i];

					// Age of the optimization (0 = oldest, 1 = newest)
					float age = float(i) / float(max_trail_length-1);

					// Fade factor: square makes old ones fade faster
					float fade = age * age;

					// Base color by age (time)
					Vec3b baseColor = Vec3b(255*(1-age), 255*age, 0); // Blue (old) to green (new) over time

					// Apply fading: faded color is older
					Vec3b col = Vec3b(baseColor[0] * fade, baseColor[1] * fade, baseColor[2] * fade);

					int thickness = 1 + int(4 * age);  // 1..5
					for(int k = 0; k < thickness; k++)
						drawLine(*img_photometric_residuals, p1[0]+k, p1[1], p2[0]+k, p2[1], col);
				}
			}
		}

		double max_val_r  = 0.0;
		float  max_val_hw = 0.0f;
		float  max_val_w  = 0.0f;

		double min_val_r  = 0.0;
		float  min_val_hw = 0.0f;
		float  min_val_w  = 0.0f;

		for(const auto& p : local_photometric_residuals)
		{
			max_val_r  = std::max(max_val_r,  std::abs(p.r));   // residuals often signed
			max_val_hw = std::max(max_val_hw, p.hw);
			max_val_w  = std::max(max_val_w,  p.w);

			min_val_r  = std::min(min_val_r,  std::abs(p.r));   // residuals often signed
			min_val_hw = std::min(min_val_hw, p.hw);
			min_val_w  = std::min(min_val_w,  p.w);
		}

		for(const auto& p : local_photometric_residuals)
		{
			int x = (int)(p.u + 0.5f);
			int y = (int)(p.v + 0.5f);

			if((x >= 3 && x < w-3 && y >= 3 && y < h-3) && p.targetID == fh->frameID)
			{
				img_photometric_residuals->setPixelCirc(x, y, colorFromResidual(abs(p.r), min_val_r, max_val_r));
				img_photometric_residuals_hweight->setPixelCirc(x, y, colorFromResidual(p.hw, min_val_hw, max_val_hw));
				img_photometric_residuals_weight->setPixelCirc(x, y, colorFromResidual(p.w, min_val_w, max_val_w));
			}
		}
		// IOWrap::displayImage("Photometric residuals", img_photometric_residuals);

		std::vector<MinimalImageB3*> images_photometric_residuals = {img_photometric_residuals, img_photometric_residuals_hweight, img_photometric_residuals_weight};
		IOWrap::displayImageStitch("Photometric residuals", images_photometric_residuals, 3, 1);  // 3 columns, 1 row

		if (setting_use_depth_residual)
		{
			MinimalImageB3* img_inverse_depth_residuals = imgm1.getClone();
			MinimalImageB3* img_inverse_depth_residuals_hweight = imgm1.getClone();
			MinimalImageB3* img_inverse_depth_residuals_weight = imgm1.getClone();
			std::vector<DebugResidual> local_inverse_depth_residuals;
			{
				std::lock_guard<std::mutex> lock(debugMutex);
				local_inverse_depth_residuals = debugInverseDepthResiduals;
			}
			for(const auto& p : local_inverse_depth_residuals)
			{
				int x = (int)(p.u + 0.5f);
				int y = (int)(p.v + 0.5f);

				if((x >= 3 && x < w-3 && y >= 3 && y < h-3) && p.targetID == fh->frameID-1 && p.hostID == fh->frameID-1)
				{
					img_inverse_depth_residuals->setPixelCirc(x, y, colorFromResidual(abs(p.r), min_val_r, max_val_r));
					img_inverse_depth_residuals_hweight->setPixelCirc(x, y, colorFromResidual(p.hw, min_val_hw, max_val_hw));
					img_inverse_depth_residuals_weight->setPixelCirc(x, y, colorFromResidual(p.w, min_val_w, max_val_w));
				}
			}
			// IOWrap::displayImage("Inverse depth residuals", img_inverse_depth_residuals);

			std::vector<MinimalImageB3*> images_inverse_depth_residuals = {img_inverse_depth_residuals, img_inverse_depth_residuals_hweight, img_inverse_depth_residuals_weight};
			IOWrap::displayImageStitch("Inverse depth residuals", images_inverse_depth_residuals, 3, 1);  // 3 columns, 1 row
		}
	}

}
