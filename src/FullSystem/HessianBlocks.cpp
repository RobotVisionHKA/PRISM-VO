/**
* @brief Definition of the classes PointHessian and FrameHessian.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file HessianBlocks.cpp
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */
 
#include "FullSystem/HessianBlocks.h"
#include "util/FrameShell.h"
#include "FullSystem/ImmaturePoint.h"
#include "OptimizationBackend/EnergyFunctionalStructs.h"

namespace prism_vo
{

PointHessian::PointHessian(const ImmaturePoint* const rawPoint, CalibHessian* Hcalib)
{
	instanceCounter++;
	host = rawPoint->host;
	hasDepthPrior = false;

	idepth_hessian = 0;
	maxRelBaseline = 0;
	numGoodResiduals = 0;

	// Set static values & initialization
	u = rawPoint->u;
	v = rawPoint->v;
	assert(std::isfinite(rawPoint->idepth_max));
	//idepth_init = rawPoint->idepth_GT;

	my_type = rawPoint->my_type;
	has_depth_available = rawPoint->has_depth_available;
	has_depth_selected = rawPoint->has_depth_selected;

	setIdepthScaled((rawPoint->idepth_max + rawPoint->idepth_min) * 0.5);
	setPointStatus(PointHessian::INACTIVE);

	int n = patternNum;
	memcpy(color, rawPoint->color, sizeof(float) * n);
	memcpy(colorRGB, rawPoint->colorRGB, sizeof(Vec3b) * n);
	memcpy(weights, rawPoint->weights, sizeof(float) * n);
	if (setting_use_depth_residual) memcpy(weights_idepth, rawPoint->weights_idepth, sizeof(float) * n);
	energyTH = rawPoint->energyTH;

	efPoint = 0;

	iDepthResidual = 0;
}


void PointHessian::release()
{
	for(unsigned int i=0;i<residuals.size();i++) delete residuals[i];
	residuals.clear();
	delete iDepthResidual;
}


void FrameHessian::setStateZero(const Vec10 &state_zero)
{
	assert(state_zero.head<6>().squaredNorm() < 1e-20);

	this->state_zero = state_zero;

	for(int i=0;i<6;i++)
	{
		Vec6 eps; eps.setZero(); eps[i] = 1e-3;
		SE3 EepsP = Sophus::SE3::exp(eps);
		SE3 EepsM = Sophus::SE3::exp(-eps);
		SE3 w2c_leftEps_P_x0 = (get_worldToCam_evalPT() * EepsP) * get_worldToCam_evalPT().inverse();
		SE3 w2c_leftEps_M_x0 = (get_worldToCam_evalPT() * EepsM) * get_worldToCam_evalPT().inverse();
		nullspaces_pose.col(i) = (w2c_leftEps_P_x0.log() - w2c_leftEps_M_x0.log())/(2e-3);
	}

	// Scale change
	SE3 w2c_leftEps_P_x0 = (get_worldToCam_evalPT());
	w2c_leftEps_P_x0.translation() *= 1.00001;
	w2c_leftEps_P_x0 = w2c_leftEps_P_x0 * get_worldToCam_evalPT().inverse();
	SE3 w2c_leftEps_M_x0 = (get_worldToCam_evalPT());
	w2c_leftEps_M_x0.translation() /= 1.00001;
	w2c_leftEps_M_x0 = w2c_leftEps_M_x0 * get_worldToCam_evalPT().inverse();
	nullspaces_scale = (w2c_leftEps_P_x0.log() - w2c_leftEps_M_x0.log())/(2e-3);

	// Photometric parameters
	nullspaces_affine.setZero();
	nullspaces_affine.topLeftCorner<2,1>()  = Vec2(1,0);
	assert(ab_exposure > 0);
	nullspaces_affine.topRightCorner<2,1>() = Vec2(0, expf(aff_g2l_0().a)*ab_exposure);
};


void FrameHessian::release()
{
	// Delete point
	// Delete residual
	for(unsigned int i=0;i<pointHessians.size();i++) delete pointHessians[i];
	for(unsigned int i=0;i<pointHessiansMarginalized.size();i++) delete pointHessiansMarginalized[i];
	for(unsigned int i=0;i<pointHessiansOut.size();i++) delete pointHessiansOut[i];
	for(unsigned int i=0;i<immaturePoints.size();i++) delete immaturePoints[i];

	pointHessians.clear();
	pointHessiansMarginalized.clear();
	pointHessiansOut.clear();
	immaturePoints.clear();
}


// Create images for each pyramid level and their associated gradient
void FrameHessian::makeImages(float* color, float* depth, float* depthVariance, Vec3b* colorRGB, CalibHessian* HCalib)
{
	for(int i=0;i<pyrLevelsUsed;i++)
	{
		dIp[i] = new Eigen::Vector3f[wG[i]*hG[i]];
		absSquaredGrad[i] = new float[wG[i]*hG[i]];
		dIpDepth[i] = new Eigen::Vector3f[wG[i]*hG[i]];
		dIpDepthVariance[i] = new Eigen::Vector3f[wG[i]*hG[i]];
	}

	dI = dIp[0];
	dIDepth = dIpDepth[0];
	dIDepthVariance = dIpDepthVariance[0];

	// make d0
	int w=wG[0];
	int h=hG[0];
	dIRGB = new Vec3b[w * h];
	for(int i=0;i<w*h;i++)
	{
		dI[i][0] = color[i];
		dIDepth[i][0] = depth[i];
		dIDepthVariance[i][0] = depthVariance[i];
		dIRGB[i] = colorRGB[i];
	}

	for(int lvl=0; lvl<pyrLevelsUsed; lvl++)
	{
		int wl = wG[lvl], hl = hG[lvl];
		Eigen::Vector3f* dI_l = dIp[lvl];
		Eigen::Vector3f* dIDepth_l = dIpDepth[lvl];
		Eigen::Vector3f* dIDepthVariance_l = dIpDepthVariance[lvl];

		float* dabs_l = absSquaredGrad[lvl];
		if(lvl>0)
		{
			int lvlm1 = lvl-1;
			int wlm1 = wG[lvlm1];
			Eigen::Vector3f* dI_lm = dIp[lvlm1];
			Eigen::Vector3f* dIDepth_lm = dIpDepth[lvlm1];
			Eigen::Vector3f* dIDepthVariance_lm = dIpDepthVariance[lvlm1];

			for(int y=0;y<hl;y++)
				for(int x=0;x<wl;x++)
				{
					dI_l[x + y*wl][0] = getPyramidPixelImage(dI_lm, x, y, wlm1);
					dIDepth_l[x + y*wl][0] = getPyramidPixelDepthMap(dIDepth_lm, dIDepthVariance_lm, x, y, wlm1);
					dIDepthVariance_l[x + y*wl][0] = getPyramidPixelDepthVarMap(dIDepthVariance_lm, x, y, wlm1);
				}
		}

		for(int idx=wl;idx < wl*(hl-1);idx++)
		{
			float dx = 0.5f*(dI_l[idx+1][0] - dI_l[idx-1][0]);	// Horizontal gradient
			float dy = 0.5f*(dI_l[idx+wl][0] - dI_l[idx-wl][0]);	// Vertical gradient

			float dxDepth = 0.5f*(dIDepth_l[idx+1][0] - dIDepth_l[idx-1][0]);	// Horizontal gradient
			float dyDepth = 0.5f*(dIDepth_l[idx+wl][0] - dIDepth_l[idx-wl][0]);	// Vertical gradient

			float dxDepthVariance = 0.5f*(dIDepthVariance_l[idx+1][0] - dIDepthVariance_l[idx-1][0]);	// Horizontal gradient
			float dyDepthVariance = 0.5f*(dIDepthVariance_l[idx+wl][0] - dIDepthVariance_l[idx-wl][0]);	// Vertical gradient

			if(!std::isfinite(dx)) dx=0;
			if(!std::isfinite(dy)) dy=0;

			if(!std::isfinite(dxDepth)) dxDepth=0;
			if(!std::isfinite(dyDepth)) dyDepth=0;

			if(!std::isfinite(dxDepthVariance)) dxDepthVariance=0;
			if(!std::isfinite(dyDepthVariance)) dyDepthVariance=0;

			dI_l[idx][1] = dx;
			dI_l[idx][2] = dy;

			dIDepth_l[idx][1] = dxDepth;
			dIDepth_l[idx][2] = dyDepth;

			dIDepthVariance_l[idx][1] = dxDepthVariance;
			dIDepthVariance_l[idx][2] = dyDepthVariance;

			dabs_l[idx] = dx*dx+dy*dy;

			if(setting_gammaWeightsPixelSelect==1 && HCalib!=0)
			{
				float gw = HCalib->getBGradOnly((float)(dI_l[idx][0]));
				dabs_l[idx] *= gw*gw;	// convert to gradient of original color space (before removing response).
			}
		}
	}
}


void FrameFramePrecalc::set(FrameHessian* host, FrameHessian* target, CalibHessian* HCalib)
{
	this->host = host;
	this->target = target;

	SE3 leftToLeft_0 = target->get_worldToCam_evalPT() * host->get_worldToCam_evalPT().inverse();
	PRE_RTll_0 = (leftToLeft_0.rotationMatrix()).cast<float>();
	PRE_tTll_0 = (leftToLeft_0.translation()).cast<float>();

	SE3 leftToLeft = target->PRE_worldToCam * host->PRE_camToWorld;
	PRE_RTll = (leftToLeft.rotationMatrix()).cast<float>();
	PRE_tTll = (leftToLeft.translation()).cast<float>();
	distanceLL = leftToLeft.translation().norm();

	Mat33f K = Mat33f::Zero();
	K(0,0) = HCalib->fxl();
	K(1,1) = HCalib->fyl();
	K(0,2) = HCalib->cxl();
	K(1,2) = HCalib->cyl();
	K(2,2) = 1;
	PRE_KRKiTll = K * PRE_RTll * K.inverse();
	PRE_RKiTll = PRE_RTll * K.inverse();
	PRE_KtTll = K * PRE_tTll;

	PRE_aff_mode = AffLight::fromToVecExposure(host->ab_exposure, target->ab_exposure, host->aff_g2l(), target->aff_g2l()).cast<float>();
	PRE_b0_mode = host->aff_g2l_0().b;
}

}
