/**
* @brief Parameter values.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file settings.cpp
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#include "util/settings.h"
#include <boost/bind.hpp>

namespace prism_vo
{

int pyrLevelsUsed = PYR_LEVELS;

/* Parameters controlling when KF's are taken */
float setting_keyframesPerSecond = 0;   // If !=0, takes a fixed number of KF per second
bool setting_realTimeMaxKF = false;   // If true, takes as many KF's as possible (will break the system if the camera stays stationary)
float setting_maxShiftWeightT= 0.04f * (640+480);
float setting_maxShiftWeightR= 0.0f * (640+480);
float setting_maxShiftWeightRT= 0.02f * (640+480);
float setting_kfGlobalWeight = 1;   // General weight on threshold, the larger the more KF's are taken (e.g., 2 = double the amount of KF's)
float setting_maxAffineWeight= 2;

/* Initial hessian values to fix unobservable dimensions / priors on affine lighting parameters
 */
float setting_idepthFixPrior = 50*50;
float setting_idepthFixPriorMargFac = 600*600;
float setting_initialRotPrior = 1e11;
float setting_initialTransPrior = 1e10;
float setting_initialAffBPrior = 1e14;
float setting_initialAffAPrior = 1e14;
float setting_initialCalibHessian = 5e9;

/* Some modes for solving the resulting linear system (e.g. orthogonalize wrt. unobservable dimensions) */
int setting_solverMode = SOLVER_FIX_LAMBDA | SOLVER_ORTHOGONALIZE_X_LATER;
double setting_solverModeDelta = 0.00001;
bool setting_forceAceptStep = true;

/* Some thresholds on when to activate / marginalize points */
float setting_minIdepthH_act = 100;
float setting_minIdepthH_marg = 50;

float setting_desiredImmatureDensity = 1500; // Immature points per frame
float setting_desiredPointDensity = 2000; // Aimed total points in the active window
float setting_minPointsRemaining = 0.05;  // Marg a frame if less than X% points remain
float setting_maxLogAffFacInWindow = 0.7; // Marg a frame if factor between intensities to current frame is larger than 1/X or X

int   setting_minFrames = 5; // Min frames in window
int   setting_maxFrames = 7; // Max frames in window
int   setting_minFrameAge = 1;
int   setting_maxOptIterations=6; // Max GN iterations
int   setting_minOptIterations=1; // Min GN iterations
float setting_thOptIterations=1.2; // Factor on break threshold for GN iteration (larger = break earlier)

/* Outlier Threshold on photometric energy */
float setting_outlierTH = 12*12;					// Higher -> less strict
float setting_outlierTHSumComponent = 50*50; 		// Higher -> less strong gradient-based reweighting

int setting_pattern = 8;						// Point pattern used. DISABLED
float setting_margWeightFac = 0.5*0.5;          // Factor on hessian when marginalizing, to account for inaccurate linearization points

/* When to re-track a frame */
float setting_reTrackThreshold = 1.5; // Larger = re-track more often

/* Require some minimum number of residuals for a point to become valid */
int   setting_minGoodActiveResForMarg=3;
int   setting_minGoodResForMarg=4;

// 0 = nothing
// 1 = apply inv. response
// 2 = apply inv. response & remove V
int setting_photometricCalibration = 2;
bool setting_useExposure = true;
float setting_affineOptModeA = 1e12; // -1: fix. >=0: optimize (with prior, if > 0)
float setting_affineOptModeB = 1e8; // -1: fix. >=0: optimize (with prior, if > 0)

// Settings to use depth data
bool setting_depth_map_in_plot = true;
bool setting_initialize_with_depth_map = true;
bool setting_use_plenoptic_model = true;
bool setting_use_depth_residual = true;
bool settings_depth_variance_in_plot = true;
bool settings_use_depth_variance_weighting = true;
bool settings_use_auto_balancing_residual_weight = true;

int setting_gammaWeightsPixelSelect = 1; // 1 = use original intensity for pixel selection; 0 = use gamma-corrected intensity

float setting_depthWeightPenalty = 0.7;
float setting_referenceNearIDeph = 1.0 / 0.8;			// Typical "near" inverse depth
float setting_referenceFarIDeph  = 1.0 / 5.0;			// Typical "far" inverse depth
float setting_minDepthSelectionPercentile = 0.2f;		// Lower bound of depth selection percentile
float setting_maxDepthSelectionPercentile = 0.9f;		// Upper bound of depth selection percentile


float setting_huberTH = 9;						// Huber Threshold
float setting_huberTHDepth = 0.009;				// Huber Threshold for the inverse depth
float setting_depthResidualWeightFactor = 12;	// Weight factor for the depth residual

float settings_auto_balancing_weight_factor = 0.2;
float settings_depthWeightAlpha = 0.02;			// Higher value make it more sensitive
float settings_depthWeightAlpha_min = 10;
float settings_depthWeightAlpha_max = 1500;

bool settings_extendDepthMap = true;
int settings_extendDepthMapRadius = 5;
float settings_weightExtendedDepthVariance = 1.5f;

// Parameters controlling adaptive energy threshold computation
float setting_frameEnergyTHConstWeight = 0.5;
float setting_frameEnergyTHN = 0.7f;
float setting_frameEnergyTHFacMedian = 1.5;
float setting_overallEnergyTHWeight = 1;
float setting_coarseCutoffTH = 20;

// Parameters controlling pixel selection
float setting_minGradHistCut = 0.5;
float setting_minGradHistAdd = 7;
float setting_gradDownweightPerLevel = 0.75;
bool  setting_selectDirectionDistribution = true;

/* Settings controling initial immature point tracking */
float setting_maxPixSearch = 0.027; // Max length of the ep. line segment searched during immature point tracking. relative to image resolution
float setting_minTraceQuality = 3;
int setting_minTraceTestRadius = 2;
int setting_GNItsOnPointActivation = 3;
float setting_trace_stepsize = 1.0;				// Stepsize for initial discrete search
int setting_trace_GNIterations = 3;				// Max # GN iterations
float setting_trace_GNThreshold = 0.1;			// GN stop after this stepsize
float setting_trace_extraSlackOnTH = 1.2;		// For energy-based outlier check, be slightly more relaxed by this factor
float setting_trace_slackInterval = 1.5;		// If pixel-interval is smaller than this, leave it be
float setting_trace_minImprovementFactor = 2;	// If pixel-interval is smaller than this, leave it be

// For benchmarking different undistortion settings
float benchmarkSetting_fxfyfac = 0;
int benchmarkSetting_width = 0;
int benchmarkSetting_height = 0;
float benchmark_varNoise = 0;
float benchmark_varBlurNoise = 0;
float benchmark_initializerSlackFactor = 1;
int benchmark_noiseGridsize = 3;

float freeDebugParam1 = 1;
float freeDebugParam2 = 1;
float freeDebugParam3 = 1;
float freeDebugParam4 = 1;
float freeDebugParam5 = 1;

bool debugSaveImages = false;
bool multiThreading = true;
bool disableAllDisplay = false;
bool setting_onlyLogKFPoses = false;
bool setting_logStuff = true;
bool useDepthData = false;
bool useDepthVarianceData = false;
bool useSaveOutputRGB = false;
bool usePosesLiFCal = false;

bool goStepByStep = false;

bool setting_render_displayCoarseTrackingFull=false;
bool setting_render_renderWindowFrames=true;
bool setting_render_plotTrackingFull = false;
bool setting_render_display3D = true;
bool setting_render_displayResidual = true;
bool setting_render_displayVideo = true;
bool setting_render_displayVideoDepth = true;
bool setting_render_displayVideoDepthVariance = true;
bool setting_render_displayDepth = true;

bool setting_animation_mode = false;

bool setting_fullResetRequested = false;

bool setting_debugout_runquiet = false;

int sparsityFactor = 5;	// Not actually a setting, only some legacy stuff for coarse initializer

void handleKey(char k)
{
	char kkk = k;
	switch(kkk)
	{
	case 'd': case 'D':
		freeDebugParam5 = ((int)(freeDebugParam5+1))%10;
		printf("new freeDebugParam5: %f!\n", freeDebugParam5);
		break;
	case 's': case 'S':
		freeDebugParam5 = ((int)(freeDebugParam5-1+10))%10;
		printf("new freeDebugParam5: %f!\n", freeDebugParam5);
		break;
	}
}

int staticPattern[10][40][2] = {
		{{0,0}, 	  {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},	// .
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}},

		{{0,-1},	  {-1,0},	   {0,0},	    {1,0},	     {0,1}, 	  {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},	// +
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}},

		{{-1,-1},	  {1,1},	   {0,0},	    {-1,1},	     {1,-1}, 	  {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},	// x
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}},

		{{-1,-1},	  {-1,0},	   {-1,1},		{-1,0},		 {0,0},		  {0,1},	   {1,-1},		{1,0},		 {1,1},       {-100,-100},	// full-tight
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}},

		{{0,-2},	  {-1,-1},	   {1,-1},		{-2,0},		 {0,0},		  {2,0},	   {-1,1},		{1,1},		 {0,2},       {-100,-100},	// full-spread-9
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}},

		{{0,-2},	  {-1,-1},	   {1,-1},		{-2,0},		 {0,0},		  {2,0},	   {-1,1},		{1,1},		 {0,2},       {-2,-2},   // full-spread-13
		 {-2,2},      {2,-2},      {2,2},       {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}},

		{{-2,-2},     {-2,-1}, {-2,-0}, {-2,1}, {-2,2}, {-1,-2}, {-1,-1}, {-1,-0}, {-1,1}, {-1,2}, 										// full-25
		 {-0,-2},     {-0,-1}, {-0,-0}, {-0,1}, {-0,2}, {+1,-2}, {+1,-1}, {+1,-0}, {+1,1}, {+1,2},
		 {+2,-2}, 	  {+2,-1}, {+2,-0}, {+2,1}, {+2,2}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}},

		{{0,-2},	  {-1,-1},	   {1,-1},		{-2,0},		 {0,0},		  {2,0},	   {-1,1},		{1,1},		 {0,2},       {-2,-2},   // full-spread-21
		 {-2,2},      {2,-2},      {2,2},       {-3,-1},     {-3,1},      {3,-1}, 	   {3,1},       {1,-3},      {-1,-3},     {1,3},
		 {-1,3},      {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}},

		{{0,-2},	  {-1,-1},	   {1,-1},		{-2,0},		 {0,0},		  {2,0},	   {-1,1},		{0,2},		 {-100,-100}, {-100,-100},	// 8 for SSE efficiency
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}},

		{{-4,-4},     {-4,-2}, {-4,-0}, {-4,2}, {-4,4}, {-2,-4}, {-2,-2}, {-2,-0}, {-2,2}, {-2,4}, 										// full-45-SPREAD
		 {-0,-4},     {-0,-2}, {-0,-0}, {-0,2}, {-0,4}, {+2,-4}, {+2,-2}, {+2,-0}, {+2,2}, {+2,4},
		 {+4,-4}, 	  {+4,-2}, {+4,-0}, {+4,2}, {+4,4}, {-200,-200}, {-200,-200}, {-200,-200}, {-200,-200}, {-200,-200},
		 {-200,-200}, {-200,-200}, {-200,-200}, {-200,-200}, {-200,-200}, {-200,-200}, {-200,-200}, {-200,-200}, {-200,-200}, {-200,-200}},
};

int staticPatternNum[10] = {
		1,
		5,
		5,
		9,
		9,
		13,
		25,
		21,
		8,
		25
};

int staticPatternPadding[10] = {
		1,
		1,
		1,
		1,
		2,
		2,
		2,
		3,
		2,
		4
};

// mode=N (PRISM_VO_dataset): 0 photometric calibration, 1 without, 2 perfect images.
void settingsApplyPhotometricMode(int mode)
{
	if(mode == 0)
	{
		printf("PHOTOMETRIC MODE WITH CALIBRATION!\n");
	}
	if(mode == 1)
	{
		printf("PHOTOMETRIC MODE WITHOUT CALIBRATION!\n");
		setting_photometricCalibration = 0;
		setting_affineOptModeA = 0; //-1: fix. >=0: optimize (with prior, if > 0).
		setting_affineOptModeB = 0; //-1: fix. >=0: optimize (with prior, if > 0).
	}
	if(mode == 2)
	{
		printf("PHOTOMETRIC MODE WITH PERFECT IMAGES!\n");
		setting_photometricCalibration = 0;
		setting_affineOptModeA = -1; // -1: fix. >=0: optimize (with prior, if > 0)
		setting_affineOptModeB = -1; // -1: fix. >=0: optimize (with prior, if > 0)
		setting_minGradHistAdd = 3;
	}
}

// modedepth=N (PRISM_VO_dataset): 0 pinhole .. 5 plenoptic + depth residual +
// variance weighting + auto-balancing. useDepthData / useDepthVarianceData
// must be set first.
void settingsApplyDepthMode(int mode)
{
	if(!useDepthData)
	{
		printf("NO DEPTH DATA PROVIDED! USING PINHOLE CAMERA MODEL!\n");
		setting_depth_map_in_plot = false;
		setting_initialize_with_depth_map = false;
		setting_use_plenoptic_model = false;
		setting_use_depth_residual = false;
		settings_depth_variance_in_plot = false;
		settings_use_depth_variance_weighting = false;
		settings_use_auto_balancing_residual_weight = false;
		return;
	}
	if(mode == 0)
	{
		printf("USING PINHOLE CAMERA MODEL!\n");
		setting_depth_map_in_plot = false;
		setting_initialize_with_depth_map = false;
		setting_use_plenoptic_model = false;
		setting_use_depth_residual = false;
		settings_depth_variance_in_plot = false;
		settings_use_depth_variance_weighting = false;
		settings_use_auto_balancing_residual_weight = false;
	}
	if(mode == 1)
	{
		printf("USING DEPTH INITIALIZATION FROM DEPTH MAP!\n");
		setting_depth_map_in_plot = true;
		setting_initialize_with_depth_map = true;
		setting_use_plenoptic_model = false;
		setting_use_depth_residual = false;
		settings_depth_variance_in_plot = false;
		settings_use_depth_variance_weighting = false;
		settings_use_auto_balancing_residual_weight = false;
	}
	if(mode == 2)
	{
		printf("USING DEPTH INITIALIZATION FROM DEPTH MAP AND PLENOPTIC CAMERA MODEL!\n");
		setting_depth_map_in_plot = true;
		setting_initialize_with_depth_map = true;
		setting_use_plenoptic_model = true;
		setting_use_depth_residual = false;
		settings_depth_variance_in_plot = false;
		settings_use_depth_variance_weighting = false;
		settings_use_auto_balancing_residual_weight = false;
	}
	if(mode == 3)
	{
		printf("USING DEPTH INITIALIZATION FROM DEPTH MAP AND PLENOPTIC CAMERA MODEL AND DEPTH RESIDUAL!\n");
		setting_depth_map_in_plot = true;
		setting_use_plenoptic_model = true;
		setting_initialize_with_depth_map = true;
		setting_use_depth_residual = true;
		settings_depth_variance_in_plot = false;
		settings_use_depth_variance_weighting = false;
		settings_use_auto_balancing_residual_weight = false;
	}
	if(mode == 4)
	{
		if (useDepthVarianceData) {
			printf("USING DEPTH INITIALIZATION FROM DEPTH MAP AND PLENOPTIC CAMERA MODEL AND DEPTH RESIDUAL AND DEPTH VARIANCE WEIGHTING!\n");
			settings_depth_variance_in_plot = true;
			settings_use_depth_variance_weighting = true;
		}
		else {
			printf("NO DEPTH VARIANCE DATA PROVIDED! USING DEPTH INITIALIZATION FROM DEPTH MAP AND PLENOPTIC CAMERA MODEL AND DEPTH RESIDUAL!\n");
			settings_depth_variance_in_plot = false;
			settings_use_depth_variance_weighting = false;
		}
		setting_depth_map_in_plot = true;
		setting_use_plenoptic_model = true;
		setting_initialize_with_depth_map = true;
		setting_use_depth_residual = true;
		settings_use_auto_balancing_residual_weight = false;
	}
	if(mode == 5)
	{
		if (useDepthVarianceData) {
			printf("USING DEPTH INITIALIZATION FROM DEPTH MAP AND PLENOPTIC CAMERA MODEL AND DEPTH RESIDUAL AND DEPTH VARIANCE WEIGHTING AND AUTO BALANCING WEIGHT FACTOR!\n");
			settings_depth_variance_in_plot = true;
			settings_use_depth_variance_weighting = true;
		}
		else {
			printf("NO DEPTH VARIANCE DATA PROVIDED! USING DEPTH INITIALIZATION FROM DEPTH MAP AND PLENOPTIC CAMERA MODEL AND DEPTH RESIDUAL AND AUTO BALANCING WEIGHT FACTOR!\n");
			settings_depth_variance_in_plot = false;
			settings_use_depth_variance_weighting = false;
		}
		setting_depth_map_in_plot = true;
		setting_use_plenoptic_model = true;
		setting_initialize_with_depth_map = true;
		setting_use_depth_residual = true;
		settings_use_auto_balancing_residual_weight = true;
	}
}

}
