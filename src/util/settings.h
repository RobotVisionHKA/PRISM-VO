/**
* @brief Parameter declaration.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file settings.h
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#pragma once

#include <string.h>
#include <string>
#include <cmath>

namespace prism_vo
{
#define SOLVER_SVD (int)1
#define SOLVER_ORTHOGONALIZE_SYSTEM (int)2
#define SOLVER_ORTHOGONALIZE_POINTMARG (int)4
#define SOLVER_ORTHOGONALIZE_FULL (int)8
#define SOLVER_SVD_CUT7 (int)16
#define SOLVER_REMOVE_POSEPRIOR (int)32
#define SOLVER_USE_GN (int)64
#define SOLVER_FIX_LAMBDA (int)128
#define SOLVER_ORTHOGONALIZE_X (int)256
#define SOLVER_MOMENTUM (int)512
#define SOLVER_STEPMOMENTUM (int)1024
#define SOLVER_ORTHOGONALIZE_X_LATER (int)2048

// ============== PARAMETERS TO BE DECIDED ON COMPILE TIME =================
#define PYR_LEVELS 6
extern int pyrLevelsUsed;

extern float setting_keyframesPerSecond;
extern bool setting_realTimeMaxKF;
extern float setting_maxShiftWeightT;
extern float setting_maxShiftWeightR;
extern float setting_maxShiftWeightRT;
extern float setting_maxAffineWeight;
extern float setting_kfGlobalWeight;

extern float setting_idepthFixPrior;
extern float setting_idepthFixPriorMargFac;
extern float setting_initialRotPrior;
extern float setting_initialTransPrior;
extern float setting_initialAffBPrior;
extern float setting_initialAffAPrior;
extern float setting_initialCalibHessian;

extern int setting_solverMode;
extern double setting_solverModeDelta;

extern float setting_minIdepthH_act;
extern float setting_minIdepthH_marg;

extern float setting_maxIdepth;
extern float setting_maxPixSearch;
extern float setting_desiredImmatureDensity;
extern float setting_desiredPointDensity;
extern float setting_minPointsRemaining;
extern float setting_maxLogAffFacInWindow;
extern int setting_minFrames;
extern int setting_maxFrames;
extern int setting_minFrameAge;
extern int setting_maxOptIterations;
extern int setting_minOptIterations;
extern float setting_thOptIterations;
extern float setting_outlierTH;
extern float setting_outlierTHSumComponent;

extern int setting_pattern;
extern float setting_margWeightFac;
extern int setting_GNItsOnPointActivation;

extern float setting_minTraceQuality;
extern int setting_minTraceTestRadius;
extern float setting_reTrackThreshold;

extern int setting_minGoodActiveResForMarg;
extern int setting_minGoodResForMarg;
extern int setting_minInlierVotesForMarg;

extern int setting_photometricCalibration;
extern bool setting_useExposure;
extern float setting_affineOptModeA;
extern float setting_affineOptModeB;
extern int setting_gammaWeightsPixelSelect;

extern float setting_depthWeightPenalty;
extern float setting_referenceNearIDeph;
extern float setting_referenceFarIDeph;
extern float setting_minDepthSelectionPercentile;
extern float setting_maxDepthSelectionPercentile;

extern bool setting_depth_map_in_plot;
extern bool setting_initialize_with_depth_map;
extern bool setting_use_plenoptic_model;
extern bool setting_use_depth_residual;
extern bool settings_depth_variance_in_plot;
extern bool settings_use_depth_variance_weighting;
extern bool settings_use_auto_balancing_residual_weight;

extern bool setting_forceAceptStep;

extern float setting_huberTH;
extern float setting_huberTHDepth;
extern float setting_depthResidualWeightFactor;

extern float settings_auto_balancing_weight_factor;
extern float settings_depthWeightAlpha;
extern float settings_depthWeightAlpha_min;
extern float settings_depthWeightAlpha_max;

extern bool settings_extendDepthMap;
extern int settings_extendDepthMapRadius;
extern float settings_weightExtendedDepthVariance;

extern bool setting_logStuff;
extern float benchmarkSetting_fxfyfac;
extern int benchmarkSetting_width;
extern int benchmarkSetting_height;
extern float benchmark_varNoise;
extern float benchmark_varBlurNoise;
extern int benchmark_noiseGridsize;
extern float benchmark_initializerSlackFactor;

extern float setting_frameEnergyTHConstWeight;
extern float setting_frameEnergyTHN;

extern float setting_frameEnergyTHFacMedian;
extern float setting_overallEnergyTHWeight;
extern float setting_coarseCutoffTH;

extern float setting_minGradHistCut;
extern float setting_minGradHistAdd;
extern float setting_gradDownweightPerLevel;
extern bool  setting_selectDirectionDistribution;

extern float setting_trace_stepsize;
extern int setting_trace_GNIterations;
extern float setting_trace_GNThreshold;
extern float setting_trace_extraSlackOnTH;
extern float setting_trace_slackInterval;
extern float setting_trace_minImprovementFactor;

extern bool setting_render_displayCoarseTrackingFull;
extern bool setting_render_renderWindowFrames;
extern bool setting_render_plotTrackingFull;
extern bool setting_render_display3D;
extern bool setting_render_displayResidual;
extern bool setting_render_displayVideo;
extern bool setting_render_displayVideoDepth;
extern bool setting_render_displayVideoDepthVariance;
extern bool setting_render_displayDepth;

extern bool setting_animation_mode;

extern bool setting_fullResetRequested;

extern bool setting_debugout_runquiet;

extern bool disableAllDisplay;

extern bool setting_onlyLogKFPoses;

extern bool debugSaveImages;

extern int sparsityFactor;
extern bool goStepByStep;
extern bool plotStereoImages;
extern bool multiThreading;
extern bool useDepthData;
extern bool useDepthVarianceData;
extern bool useSaveOutputRGB;
extern bool usePosesLiFCal;

// mode=N: 0 photometric calibration, 1 without, 2 perfect images.
void settingsApplyPhotometricMode(int mode);
// modedepth=N: 0 pinhole .. 5 plenoptic + depth residual + variance weighting
// + auto-balancing (needs useDepthData / useDepthVarianceData set first).
void settingsApplyDepthMode(int mode);

extern float freeDebugParam1;
extern float freeDebugParam2;
extern float freeDebugParam3;
extern float freeDebugParam4;
extern float freeDebugParam5;

void handleKey(char k);

extern int staticPattern[10][40][2];
extern int staticPatternNum[10];
extern int staticPatternPadding[10];

#define patternNum 8
#define patternP staticPattern[8]
#define patternPadding 2

}
