/**
* @brief Additional functions for the class FullSystem.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file FullSystemOptimize.cpp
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
#include "util/globalCalib.h"
#include <Eigen/SVD>
#include <Eigen/Eigenvalues>
#include "FullSystem/ResidualProjections.h"

#include "OptimizationBackend/EnergyFunctional.h"
#include "OptimizationBackend/EnergyFunctionalStructs.h"

#include <cmath>
#include <opencv2/opencv.hpp>

#include <algorithm>

namespace prism_vo
{

void FullSystem::linearizeAll_Reductor(bool fixLinearization, std::vector<PointFrameResidual*>* toRemove, int min, int max, Vec10* stats, int tid)
{
	lastSumPhotoJ2 = 0.0;
	lastSumiDepthJ2 = 0.0;
	lastCountPhotometricResiduals = 0;
	lastCountiDepthResiduals = 0;
	// For all active residuals
	for(int k = min; k < max; k++)
	{
		double energy_residual = 0;
		float u, v;
		PointFrameResidual* r = activeResiduals[k];
		if(setting_use_depth_residual && r->isDepthResidual)
		{
			energy_residual = r->linearizeiDepthResidual(&Hcalib, depthResidualWeightFactor);	// Set the Jacobian for the inverse depth residual and return the depth energy
			u = r->point->u;
			v = r->point->v;

			lastSumiDepthJ2 += r->mean_DepthJacobianEnergy2;
			lastCountiDepthResiduals++;

			if(r->state_NewState == ResState::IN && r->efResidual->isActive())
			{
				if(std::isfinite(energy_residual))
				{
					//std::cout << "IDEPTH RESIDUAL:   " << energy_residual << std::endl;
					std::lock_guard<std::mutex> lock(debugMutex);
					debugInverseDepthResiduals.push_back({(int)(uintptr_t)r->point, r->host->frameID, r->target->frameID, u, v, energy_residual, r->h_weight, r->weight});
				}
			}
		}
		else
		{
			energy_residual = r->linearize(&Hcalib);	// Set the Jacobian for the projection residual and return the projection energy
			u = r->centerProjectedTo[0];
			v = r->centerProjectedTo[1];

			lastSumPhotoJ2 += r->mean_DepthJacobianEnergy2;
			lastCountPhotometricResiduals++;

			if(r->state_NewState == ResState::IN && r->efResidual->isActive())
			{
				if(std::isfinite(energy_residual))
				{
					//std::cout << "PHOTOMETRIC RESIDUAL:   " << energy_residual << std::endl;
					std::lock_guard<std::mutex> lock(debugMutex);
					debugPhotometricResiduals.push_back({(int)(uintptr_t)r->point, r->host->frameID, r->target->frameID, u, v, energy_residual, r->h_weight, r->weight});
				}
			}
		}

		(*stats)[0] += energy_residual;

		if(fixLinearization)
		{
			r->applyRes(true);

			if(r->efResidual->isActive())
			{
				if(r->isNew)
				{
					// Measures the relative baseline shift, which indicates how much the point moves when depth is considered
					PointHessian* p = r->point;
					
					Mat33f R = r->host->targetPrecalc[r->target->idx].PRE_RTll;
					Vec3f t = r->host->targetPrecalc[r->target->idx].PRE_tTll;

					// Projected point assuming infinite depth
					// For a point at an infinity depth, the plenoptic model is extremely close to the pinhole model. So use the pinhole model for the projection also for the plenoptic model
					// An alternative for the plenoptic model is to use a point at a very large depth instead of infinity
					float Ku_inf, Kv_inf;
					projectPoint(p->u, p->v, 0, r->host->targetPrecalc[r->target->idx].PRE_KRKiTll, r->host->targetPrecalc[r->target->idx].PRE_KtTll, Ku_inf, Kv_inf);
					
					// Projected point with real depth
					float Ku, Kv;
					if(setting_use_plenoptic_model) projectPointPlenoptic(p->u, p->v, p->idepth_scaled, R, t, &Hcalib, Ku, Kv);
					else projectPoint(p->u, p->v, p->idepth_scaled, r->host->targetPrecalc[r->target->idx].PRE_KRKiTll, r->host->targetPrecalc[r->target->idx].PRE_KtTll, Ku, Kv);

					float relBS = 0.01 * (Vec2f(Ku_inf, Kv_inf) - Vec2f(Ku, Kv)).norm();	// 0.01 = one pixel

					if(relBS > p->maxRelBaseline)
						p->maxRelBaseline = relBS;

					p->numGoodResiduals++;
				}
			}
			else
			{
				toRemove[tid].push_back(activeResiduals[k]);
			}
		}
	}
}


void FullSystem::updateiDepthResidualWeightFactor()
{
	if(lastCountPhotometricResiduals > 0 && lastCountiDepthResiduals > 0)
	{
		double avgPhoto = lastSumPhotoJ2 / lastCountPhotometricResiduals;
		double avgDepth = lastSumiDepthJ2 / lastCountiDepthResiduals;

		float lambdaMeasured = settings_auto_balancing_weight_factor * sqrt(avgPhoto / (avgDepth + 1e-12));

		// Clamp value to be sure
		lambdaMeasured = std::max(settings_depthWeightAlpha_min, std::min(lambdaMeasured, settings_depthWeightAlpha_max));

		// Exponential moving average (EMA) to smooth the modification of the value
		float logOld = log(depthResidualWeightFactor);
		float logNew = log(lambdaMeasured);

		depthResidualWeightFactor = exp((1 - settings_depthWeightAlpha) * logOld + settings_depthWeightAlpha * logNew);
		//std::cout << "depthResidualWeightFactor:   " << depthResidualWeightFactor << std::endl;
		if(!allKeyFramesHistory.empty() && allKeyFramesHistory.back() != nullptr)
		{
			std::lock_guard<std::mutex> lock(depthWeightHistoryMutex);
			int imageID = allKeyFramesHistory.back()->incoming_id;
			allDepthResidualWeightFactorHistory.emplace_back(imageID, depthResidualWeightFactor);
		}
	}
}


void FullSystem::applyRes_Reductor(bool copyJacobians, int min, int max, Vec10* stats, int tid)
{
	for(int k = min; k < max; k++)
		activeResiduals[k]->applyRes(true);
}


// Set a robust threshold for the new frame to keep residuals
void FullSystem::setNewFrameEnergyTH()
{
	// Collect all residuals and make decision on TH
	allResVec.clear();
	allResVec.reserve(activeResiduals.size() * 2);
	FrameHessian* newFrame = frameHessians.back();

	for(PointFrameResidual* r : activeResiduals)
		if(r->state_NewEnergyWithOutlier >= 0 && r->target == newFrame)
		{
			allResVec.push_back(r->state_NewEnergyWithOutlier);
		}

	if(allResVec.size() == 0)
	{
		newFrame->frameEnergyTH = 12 * 12 * patternNum;
		return;		// Should never happen, but let's make sure
	}

	int nthIdx = setting_frameEnergyTHN * allResVec.size();

	assert(nthIdx < (int)allResVec.size());
	assert(setting_frameEnergyTHN < 1);

	std::nth_element(allResVec.begin(), allResVec.begin()+nthIdx, allResVec.end());
	float nthElement = sqrtf(allResVec[nthIdx]);

	newFrame->frameEnergyTH = nthElement * setting_frameEnergyTHFacMedian;
	newFrame->frameEnergyTH = 26.0f * setting_frameEnergyTHConstWeight + newFrame->frameEnergyTH * (1 - setting_frameEnergyTHConstWeight);
	newFrame->frameEnergyTH = newFrame->frameEnergyTH * newFrame->frameEnergyTH;
	newFrame->frameEnergyTH *= setting_overallEnergyTHWeight * setting_overallEnergyTHWeight;

//
//	int good=0,bad=0;
//	for(float f : allResVec) if(f<newFrame->frameEnergyTH) good++; else bad++;
//	printf("EnergyTH: mean %f, median %f, result %f (in %d, out %d)! \n",
//			meanElement, nthElement, sqrtf(newFrame->frameEnergyTH),
//			good, bad);
}


Vec3 FullSystem::linearizeAll(bool fixLinearization)
{
	double lastEnergyP = 0;
	double lastEnergyR = 0;
	double num = 0;

	std::vector<PointFrameResidual*> toRemove[NUM_THREADS];
	for(int i = 0; i < NUM_THREADS; i++) toRemove[i].clear();

	{
		std::lock_guard<std::mutex> lock(debugMutex);
		debugPhotometricResiduals.clear();
		debugInverseDepthResiduals.clear();
	}

	// Calculate the Jacobian for all the residuals
	if(multiThreading)
	{
		treadReduce.reduce(boost::bind(&FullSystem::linearizeAll_Reductor, this, fixLinearization, toRemove, _1, _2, _3, _4), 0, activeResiduals.size(), 0);
		lastEnergyP = treadReduce.stats[0];
	}
	else
	{
		Vec10 stats;
		linearizeAll_Reductor(fixLinearization, toRemove, 0, activeResiduals.size(), &stats, 0);
		lastEnergyP = stats[0];
	}

	setNewFrameEnergyTH();	// Set a robust threshold for the new frame to keep residuals

	if(fixLinearization)
	{
		for(PointFrameResidual* r : activeResiduals)
		{
			PointHessian* ph = r->point;
			if (!(setting_use_depth_residual && r->isDepthResidual))
			{
				if(ph->lastResiduals[0].first == r)	// Residual of the last frame
					ph->lastResiduals[0].second = r->state_state;
				else if(ph->lastResiduals[1].first == r)	// Residual of the second last frame
					ph->lastResiduals[1].second = r->state_state;
			}
		}

		// Remove residuals to be removed
		int nResRemoved = 0;
		for(int i = 0; i < NUM_THREADS; i++)
		{
			for(PointFrameResidual* r : toRemove[i])
			{
				PointHessian* ph = r->point;

				if(r->isDepthResidual && ph->iDepthResidual == r)
				{
					ph->iDepthResidual = 0;
					ef->dropResidual(r->efResidual);	// Remove the idepth residual
					delete r;
					nResRemoved++;
				}
				else
				{
					if(ph->lastResiduals[0].first == r)
						ph->lastResiduals[0].first = 0;
					else if(ph->lastResiduals[1].first == r)
						ph->lastResiduals[1].first = 0;

					for(unsigned int k = 0; k < ph->residuals.size(); k++)
						if(ph->residuals[k] == r)
						{
							ef->dropResidual(r->efResidual);	// Remove a residual and reorganize the residuals to avoid gaps in the vectors
							deleteOut<PointFrameResidual>(ph->residuals, k);
							nResRemoved++;
							break;
						}
				}
			}
		}
		//printf("FINAL LINEARIZATION: removed %d / %d residuals!\n", nResRemoved, (int)activeResiduals.size());
	}

	return Vec3(lastEnergyP, lastEnergyR, num);
}


// Applies step to linearization point
bool FullSystem::doStepFromBackup(float stepfacC, float stepfacT, float stepfacR, float stepfacA, float stepfacD)
{
	Vec10 pstepfac;
	pstepfac.segment<3>(0).setConstant(stepfacT);
	pstepfac.segment<3>(3).setConstant(stepfacR);
	pstepfac.segment<4>(6).setConstant(stepfacA);

	float sumA = 0, sumB = 0, sumT = 0, sumR = 0, sumID = 0, numID = 0;

	float sumNID = 0;

	if(setting_solverMode & SOLVER_MOMENTUM)
	{
		Hcalib.setValue(Hcalib.value_backup + Hcalib.step);
		for(FrameHessian* fh : frameHessians)
		{
			Vec10 step = fh->step;
			step.head<6>() += 0.5f * (fh->step_backup.head<6>());

			fh->setState(fh->state_backup + step);
			sumA += step[6] * step[6];
			sumB += step[7] * step[7];
			sumT += step.segment<3>(0).squaredNorm();
			sumR += step.segment<3>(3).squaredNorm();

			for(PointHessian* ph : fh->pointHessians)
			{
				float step = ph->step + 0.5f * (ph->step_backup);
				ph->setIdepth(ph->idepth_backup + step);
				sumID += step * step;
				sumNID += fabsf(ph->idepth_backup);
				numID++;

				ph->setIdepthZero(ph->idepth_backup + step);
			}
		}
	}
	else
	{
		Hcalib.setValue(Hcalib.value_backup + stepfacC * Hcalib.step);
		for(FrameHessian* fh : frameHessians)
		{
			fh->setState(fh->state_backup + pstepfac.cwiseProduct(fh->step));
			sumA += fh->step[6] * fh->step[6];
			sumB += fh->step[7] * fh->step[7];
			sumT += fh->step.segment<3>(0).squaredNorm();
			sumR += fh->step.segment<3>(3).squaredNorm();

			for(PointHessian* ph : fh->pointHessians)
			{
				ph->setIdepth(ph->idepth_backup + stepfacD * ph->step);
				sumID += ph->step * ph->step;
				sumNID += fabsf(ph->idepth_backup);
				numID++;

				ph->setIdepthZero(ph->idepth_backup + stepfacD * ph->step);
			}
		}
	}

	sumA /= frameHessians.size();
	sumB /= frameHessians.size();
	sumR /= frameHessians.size();
	sumT /= frameHessians.size();
	sumID /= numID;
	sumNID /= numID;

	if(!setting_debugout_runquiet)
		printf("STEPS: A %.1f; B %.1f; R %.1f; T %.1f. \t",
				sqrtf(sumA) / (0.0005 * setting_thOptIterations),
				sqrtf(sumB) / (0.00005 * setting_thOptIterations),
				sqrtf(sumR) / (0.00005 * setting_thOptIterations),
				sqrtf(sumT) * sumNID / (0.00005 * setting_thOptIterations));

	EFDeltaValid = false;
	setPrecalcValues();

	return sqrtf(sumA) < 0.0005 * setting_thOptIterations &&
			sqrtf(sumB) < 0.00005 * setting_thOptIterations &&
			sqrtf(sumR) < 0.00005 * setting_thOptIterations &&
			sqrtf(sumT) * sumNID < 0.00005 * setting_thOptIterations;
//
//	printf("mean steps: %f %f %f!\n",
//			meanStepC, meanStepP, meanStepD);
}


// Sets linearization point
// Saves the latest state of Hcalib, framehessian and pointhessian
void FullSystem::backupState(bool backupLastStep)
{
	if(setting_solverMode & SOLVER_MOMENTUM)
	{
		if(backupLastStep)
		{
			Hcalib.step_backup = Hcalib.step;
			Hcalib.value_backup = Hcalib.value;
			for(FrameHessian* fh : frameHessians)
			{
				fh->step_backup = fh->step;
				fh->state_backup = fh->get_state();
				for(PointHessian* ph : fh->pointHessians)
				{
					ph->idepth_backup = ph->idepth;
					ph->step_backup = ph->step;
				}
			}
		}
		else
		{
			Hcalib.step_backup.setZero();
			Hcalib.value_backup = Hcalib.value;
			for(FrameHessian* fh : frameHessians)
			{
				fh->step_backup.setZero();
				fh->state_backup = fh->get_state();
				for(PointHessian* ph : fh->pointHessians)
				{
					ph->idepth_backup = ph->idepth;
					ph->step_backup = 0;
				}
			}
		}
	}
	else
	{
		Hcalib.value_backup = Hcalib.value;
		for(FrameHessian* fh : frameHessians)
		{
			fh->state_backup = fh->get_state();
			for(PointHessian* ph : fh->pointHessians)
				ph->idepth_backup = ph->idepth;
		}
	}
}


// sets linearization point
void FullSystem::loadSateBackup()
{
	Hcalib.setValue(Hcalib.value_backup);
	for(FrameHessian* fh : frameHessians)
	{
		fh->setState(fh->state_backup);
		for(PointHessian* ph : fh->pointHessians)
		{
			ph->setIdepth(ph->idepth_backup);

			ph->setIdepthZero(ph->idepth_backup);
		}
	}

	EFDeltaValid=false;
	setPrecalcValues();
}


// Computes the quadratic energy function for the Levenberg-Marquardt optimization
double FullSystem::calcMEnergy()
{
	if(setting_forceAceptStep) return 0;
	// Calculate (x-x0)^T * [2b + H * (x-x0)] for everything saved in L
	return ef->calcMEnergyF();
}


void FullSystem::printOptRes(const Vec3 &res, double resL, double resM, double resPrior, double LExact, float a, float b)
{
	printf("A(%f)=(AV %.3f). Num: A(%'d) + M(%'d); ab %f %f!\n",
			res[0],
			sqrtf((float)(res[0] / (patternNum*ef->resInA))),
			ef->resInA,
			ef->resInM,
			a,
			b
	);
}


float FullSystem::optimize(int mnumOptIts, FrameHessian* fh_in, bool plot)
{
	// Set a higher number of Gauss-Newton iterations if there are fewer keyframes
	if(frameHessians.size() < 2) return 0;
	if(frameHessians.size() < 3) mnumOptIts = 20;
	if(frameHessians.size() < 4) mnumOptIts = 15;

	{
		std::lock_guard<std::mutex> lock(debugMutex);
		debugTrails.clear();
	}

	// Get statistics and active residuals (non-linearized residuals)
	activeResiduals.clear();
	int numPoints = 0;
	int numLRes = 0;	// Number of linearized residuals
	for(FrameHessian* fh : frameHessians)
		for(PointHessian* ph : fh->pointHessians)
		{
			for(PointFrameResidual* r : ph->residuals)
			{
				if(!r->efResidual->isLinearized)
				{
					activeResiduals.push_back(r);
					r->resetOOB();
				}
				else
					numLRes++;
			}

			if(setting_use_depth_residual && ph->iDepthResidual != 0)
			{
				PointFrameResidual* rid = ph->iDepthResidual;
				if(!rid->efResidual->isLinearized)
				{
					activeResiduals.push_back(rid);
					rid->resetOOB();
				}
				else
					numLRes++;
			}
			numPoints++;
		}

	if(!setting_debugout_runquiet)
		printf("OPTIMIZE %d pts, %d active res, %d lin res!\n", ef->nPoints, (int)activeResiduals.size(), numLRes);

	Vec3 lastEnergy = linearizeAll(false);	// Calculate Jacobian and return projection energy
	double lastEnergyL = calcLEnergy();	// Computes the total energy from prior constraints and residual errors
	double lastEnergyM = calcMEnergy();	// Computes the quadratic energy function for the Levenberg-Marquardt optimization

	// Apply all residuals by checking the state and setting the new state
	if(multiThreading)
		treadReduce.reduce(boost::bind(&FullSystem::applyRes_Reductor, this, true, _1, _2, _3, _4), 0, activeResiduals.size(), 50);
	else
		applyRes_Reductor(true, 0, activeResiduals.size(), 0, 0);

	if(!setting_debugout_runquiet)
	{
		printf("Initial Error       \t");
		printOptRes(lastEnergy, lastEnergyL, lastEnergyM, 0, 0, frameHessians.back()->aff_g2l().a, frameHessians.back()->aff_g2l().b);
	}

	debugPlotTracking();

	double lambda = 1e-1;
	float stepsize = 1;
	VecX previousX = VecX::Constant(CPARS + 8 * frameHessians.size(), NAN);

	// Gauss-Newton optimization
	for(int iteration = 0; iteration < mnumOptIts; iteration++)
	{
		// Solve!
		backupState(iteration != 0);	// Saves the latest state of Hcalib, framehessian and pointhessian
		solveSystem(iteration, lambda);
		double incDirChange = (1e-20 + previousX.dot(ef->lastX)) / (1e-20 + previousX.norm() * ef->lastX.norm());
		previousX = ef->lastX;

		if(std::isfinite(incDirChange) && (setting_solverMode & SOLVER_STEPMOMENTUM))
		{
			float newStepsize = exp(incDirChange * 1.4);
			if(incDirChange < 0 && stepsize > 1) stepsize = 1;

			stepsize = sqrtf(sqrtf(newStepsize * stepsize * stepsize * stepsize));
			if(stepsize > 2) stepsize = 2;
			if(stepsize < 0.25) stepsize = 0.25;
		}

		bool canbreak = doStepFromBackup(stepsize, stepsize, stepsize, stepsize, stepsize);

		// Eval new energy!
		Vec3 newEnergy = linearizeAll(false);
		double newEnergyL = calcLEnergy();
		double newEnergyM = calcMEnergy();

		if(!setting_debugout_runquiet)
		{
			printf("%s %d (L %.2f, dir %.2f, ss %.1f): \t",
				(newEnergy[0] + newEnergy[1] + newEnergyL + newEnergyM <
						lastEnergy[0] + lastEnergy[1] + lastEnergyL + lastEnergyM) ? "ACCEPT" : "REJECT",
				iteration,
				log10(lambda),
				incDirChange,
				stepsize);
			printOptRes(newEnergy, newEnergyL, newEnergyM , 0, 0, frameHessians.back()->aff_g2l().a, frameHessians.back()->aff_g2l().b);
		}

		if(setting_forceAceptStep || (newEnergy[0] + newEnergy[1] + newEnergyL + newEnergyM <
				lastEnergy[0] + lastEnergy[1] + lastEnergyL + lastEnergyM))
		{

			if(multiThreading)
				treadReduce.reduce(boost::bind(&FullSystem::applyRes_Reductor, this, true, _1, _2, _3, _4), 0, activeResiduals.size(), 50);
			else
				applyRes_Reductor(true, 0, activeResiduals.size(), 0, 0);

			lastEnergy = newEnergy;
			lastEnergyL = newEnergyL;
			lastEnergyM = newEnergyM;

			lambda *= 0.25;
		}
		else
		{
			loadSateBackup();
			lastEnergy = linearizeAll(false);
			lastEnergyL = calcLEnergy();
			lastEnergyM = calcMEnergy();
			lambda *= 1e2;
		}

		if(canbreak && iteration >= setting_minOptIterations) break;
	}

	Vec10 newStateZero = Vec10::Zero();
	newStateZero.segment<2>(6) = frameHessians.back()->get_state().segment<2>(6);

	frameHessians.back()->setEvalPT(frameHessians.back()->PRE_worldToCam, newStateZero);
	EFDeltaValid = false;
	EFAdjointsValid = false;
	ef->setAdjointsF(&Hcalib);
	setPrecalcValues();

	lastEnergy = linearizeAll(true);

	if(!std::isfinite((double)lastEnergy[0]) || !std::isfinite((double)lastEnergy[1]) || !std::isfinite((double)lastEnergy[2]))
	{
		printf("KF Tracking failed: LOST!\n");
		isLost = true;
	}

	statistics_lastFineTrackRMSE = sqrtf((float)(lastEnergy[0] / (patternNum * ef->resInA)));

	if(calibLog != 0)
	{
		(*calibLog) << Hcalib.value_scaled.transpose() <<
				" " << frameHessians.back()->get_state_scaled().transpose() <<
				" " << sqrtf((float)(lastEnergy[0] / (patternNum*ef->resInA))) <<
				" " << ef->resInM << "\n";
		calibLog->flush();
	}

	{
		boost::unique_lock<boost::mutex> crlock(shellPoseMutex);
		for(FrameHessian* fh : frameHessians)
		{
			fh->shell->camToWorld = fh->PRE_camToWorld;
			fh->shell->aff_g2l = fh->aff_g2l();
		}
	}

	debugPlotTracking();

	// Visualization of the residuals overlaid on the grayscale image
	if(plot) debugPlotResiduals(fh_in);

	return sqrtf((float)(lastEnergy[0] / (patternNum * ef->resInA)));
}


void FullSystem::solveSystem(int iteration, double lambda)
{
	// Get the nullspaces for pose, affine transformation and scale
	ef->lastNullspaces_forLogging = getNullspaces(
			ef->lastNullspaces_pose,
			ef->lastNullspaces_scale,
			ef->lastNullspaces_affA,
			ef->lastNullspaces_affB);

	ef->solveSystemF(iteration, lambda, &Hcalib);
}


double FullSystem::calcLEnergy()
{
	if(setting_forceAceptStep) return 0;

	double Ef = ef->calcLEnergyF_MT();
	return Ef;
}


// Removes points that have no residuals and are therefore outliers
void FullSystem::removeOutliers()
{
	int numPointsDropped = 0;
	for(FrameHessian* fh : frameHessians)
	{
		for(unsigned int i = 0; i < fh->pointHessians.size(); i++)
		{
			PointHessian* ph = fh->pointHessians[i];
			if(ph == 0) continue;

			if(ph->residuals.size() == 0)
			{
				fh->pointHessiansOut.push_back(ph);
				ph->efPoint->stateFlag = EFPointStatus::PS_DROP;
				fh->pointHessians[i] = fh->pointHessians.back();
				fh->pointHessians.pop_back();
				i--;
				numPointsDropped++;
			}
		}
	}
	ef->dropPointsF();
}


// Get the nullspaces for pose, affine transformation and scale
std::vector<VecX> FullSystem::getNullspaces(
		std::vector<VecX> &nullspaces_pose,
		std::vector<VecX> &nullspaces_scale,
		std::vector<VecX> &nullspaces_affA,
		std::vector<VecX> &nullspaces_affB)
{
	nullspaces_pose.clear();
	nullspaces_scale.clear();
	nullspaces_affA.clear();
	nullspaces_affB.clear();

	int n = CPARS + frameHessians.size() * 8;	// 8 state variables per frame
	std::vector<VecX> nullspaces_x0_pre;	// Contains all nullspaces (pose, affine transformation and scale)

	// Nullspace for the pose
	for(int i = 0; i < 6; i++)
	{
		VecX nullspace_x0(n);
		nullspace_x0.setZero();
		for(FrameHessian* fh : frameHessians)
		{
			nullspace_x0.segment<6>(CPARS + fh->idx * 8) = fh->nullspaces_pose.col(i);
			nullspace_x0.segment<3>(CPARS + fh->idx * 8) *= SCALE_XI_TRANS_INVERSE;
			nullspace_x0.segment<3>(CPARS + fh->idx * 8 + 3) *= SCALE_XI_ROT_INVERSE;
		}
		nullspaces_x0_pre.push_back(nullspace_x0);
		nullspaces_pose.push_back(nullspace_x0);
	}

	// Nullspace for the affine parameters
	for(int i = 0; i < 2; i++)
	{
		VecX nullspace_x0(n);
		nullspace_x0.setZero();
		for(FrameHessian* fh : frameHessians)
		{
			nullspace_x0.segment<2>(CPARS + fh->idx * 8 + 6) = fh->nullspaces_affine.col(i).head<2>();
			nullspace_x0[CPARS + fh->idx * 8 + 6] *= SCALE_A_INVERSE;
			nullspace_x0[CPARS + fh->idx * 8 + 7] *= SCALE_B_INVERSE;
		}
		nullspaces_x0_pre.push_back(nullspace_x0);
		if(i == 0) nullspaces_affA.push_back(nullspace_x0);
		if(i == 1) nullspaces_affB.push_back(nullspace_x0);
	}

	// Nullspace for the scale
	if(!setting_use_depth_residual)
	{
		VecX nullspace_x0(n);
		nullspace_x0.setZero();
		for(FrameHessian* fh : frameHessians)
		{
			nullspace_x0.segment<6>(CPARS + fh->idx * 8) = fh->nullspaces_scale;
			nullspace_x0.segment<3>(CPARS + fh->idx * 8) *= SCALE_XI_TRANS_INVERSE;
			nullspace_x0.segment<3>(CPARS + fh->idx * 8 + 3) *= SCALE_XI_ROT_INVERSE;
		}
		nullspaces_x0_pre.push_back(nullspace_x0);
		nullspaces_scale.push_back(nullspace_x0);
	}

	return nullspaces_x0_pre;
}

}
