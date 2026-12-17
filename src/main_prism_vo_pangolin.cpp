/**
* @brief Main file of the code.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file main_prism_vo_pangolin.cpp
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#include <thread>
#include <locale.h>
#include <signal.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <boost/filesystem.hpp>

#include "IOWrapper/Output3DWrapper.h"
#include "IOWrapper/ImageDisplay.h"

#include <boost/thread.hpp>
#include "util/settings.h"
#include "util/globalFuncs.h"
#include "util/DatasetReader.h"
#include "util/LfDepthReader.h"
#include "util/globalCalib.h"

#include "util/NumType.h"
#include "FullSystem/FullSystem.h"
#include "OptimizationBackend/MatrixAccumulators.h"
#include "FullSystem/PixelSelector2.h"

#include "IOWrapper/Pangolin/PangolinPRISMVOViewer.h"
#include "IOWrapper/OutputWrapper/SampleOutputWrapper.h"
#include "IOWrapper/OutputWrapper/SaveOutputWrapperGS.h"
#include "IOWrapper/OutputWrapper/SaveOutputWrapperRGB.h"

std::string vignette = "";
std::string gammaCalib = "";
std::string source = "";
std::string sourceDepth = "";
std::string sourceDepthVariance = "";
std::string pathPosesLiFCal = "";
std::string pathAnimationPoses = "";
std::string outputPath = "";
std::string calib = "";
bool reverse = false;
int start = 0;
int end = 100000;
float playbackSpeed = 0;	// 0 for linearize (play as fast as possible, while sequentializing tracking & mapping). otherwise, factor on timestamps
bool preload = false;
bool useSampleOutput = false;
bool useSaveOutput = false;

int mode = 0;
int mode_depth = 0;

// With the parameter "raw", raw light-field frames are used as input. The live depth estimation (LfDepthReader.h), is configured by its own settings file (with the parameter "depthconfig").
LfDepthReaderConfig lfConfig;

std::string defaultLfDepthBundle()
{
	// RVF's module search path: the first entry of RVF_MODULE_PATH, else /opt/rvf-modules.
	const char* env = getenv("RVF_MODULE_PATH");
	std::string root = env && *env ? std::string(env) : std::string("/opt/rvf-modules");
	root = root.substr(0, root.find(':'));
	return root + "/lf-depth";
}

bool firstRosSpin = false;

using namespace prism_vo;


void my_exit_handler(int s)
{
	printf("Caught signal %d\n", s);
	exit(1);
}


void exitThread()
{
	struct sigaction sigIntHandler;
	sigIntHandler.sa_handler = my_exit_handler;
	sigemptyset(&sigIntHandler.sa_mask);
	sigIntHandler.sa_flags = 0;
	sigaction(SIGINT, &sigIntHandler, NULL);

	firstRosSpin = true;
	while(true) pause();
}


void settingsDefault(int preset)
{
	printf("\n=============== PRESET Settings: ===============\n");
	if(preset == 0 || preset == 1)
	{
		printf("DEFAULT settings:\n"
				"- %s real-time enforcing\n"
				"- 2000 active points\n"
				"- 5-7 active frames\n"
				"- 1-6 LM iteration each KF\n"
				"- original image resolution\n", preset==0 ? "no " : "1x");

		playbackSpeed = (preset==0 ? 0 : 1);
		preload = preset == 1;
		setting_desiredImmatureDensity = 1500;
		setting_desiredPointDensity = 2000;
		setting_minFrames = 5;
		setting_maxFrames = 7;
		setting_maxOptIterations = 6;
		setting_minOptIterations = 1;

		setting_logStuff = false;
	}

	if(preset == 2 || preset == 3)
	{
		printf("FAST settings:\n"
				"- %s real-time enforcing\n"
				"- 800 active points\n"
				"- 4-6 active frames\n"
				"- 1-4 LM iteration each KF\n"
				"- 424 x 320 image resolution\n", preset == 0 ? "no " : "5x");

		playbackSpeed = (preset == 2 ? 0 : 5);
		preload = preset == 3;
		setting_desiredImmatureDensity = 600;
		setting_desiredPointDensity = 800;
		setting_minFrames = 4;
		setting_maxFrames = 6;
		setting_maxOptIterations = 4;
		setting_minOptIterations = 1;

		benchmarkSetting_width = 424;
		benchmarkSetting_height = 320;

		setting_logStuff = false;
	}

	printf("==============================================\n");
}

void parseArgument(char* arg)
{
	int option;
	float foption;
	char buf[1000];

	if(1 == sscanf(arg, "sampleoutput=%d", &option))
	{
		if(option == 1)
		{
			useSampleOutput = true;
			printf("USING SAMPLE OUTPUT WRAPPER!\n");
		}
		return;
	}

	if(1 == sscanf(arg, "saveoutput=%d", &option))
	{
		if(option == 1)
		{
			useSaveOutput = true;
			printf("USING SAVE OUTPUT WRAPPER!\n");
		}
		return;
	}

	if(1 == sscanf(arg, "saveoutputRGB=%d", &option))
	{
		if(option == 1)
		{
			useSaveOutputRGB = true;
			printf("USING SAVE OUTPUT RGB WRAPPER!\n");
		}
		return;
	}

	if(1 == sscanf(arg, "saveoutputpath=%s", buf))
	{
		outputPath = buf;
		if (!boost::filesystem::exists(outputPath)) {
			boost::filesystem::create_directories(outputPath);
		}
		printf("data will be saved to %s if saveoutput=1!\n", outputPath.c_str());
		return;
	}

	if(1 == sscanf(arg, "quiet=%d", &option))
	{
		if(option == 1)
		{
			setting_debugout_runquiet = true;
			printf("QUIET MODE, I'll shut up!\n");
		}
		return;
	}

	if(1 == sscanf(arg, "preset=%d", &option))
	{
		settingsDefault(option);
		return;
	}

	if(1 == sscanf(arg, "nolog=%d", &option))
	{
		if(option == 1)
		{
			setting_logStuff = false;
			printf("DISABLE LOGGING!\n");
		}
		return;
	}

	if(1 == sscanf(arg, "reverse=%d", &option))
	{
		if(option == 1)
		{
			reverse = true;
			printf("REVERSE!\n");
		}
		return;
	}

	if(1 == sscanf(arg, "nogui=%d", &option))
	{
		if(option == 1)
		{
			disableAllDisplay = true;
			printf("NO GUI!\n");
		}
		return;
	}

	if(1 == sscanf(arg, "nomt=%d", &option))
	{
		if(option ==1 )
		{
			multiThreading = false;
			printf("NO MultiThreading!\n");
		}
		return;
	}

	if(1 == sscanf(arg, "start=%d", &option))
	{
		start = option;
		printf("START AT %d!\n",start);
		return;
	}

	if(1 == sscanf(arg, "end=%d", &option))
	{
		end = option;
		printf("END AT %d!\n",end);
		return;
	}

	if(1 == sscanf(arg, "raw=%s", buf))
	{
		lfConfig.rawDir = buf;
		printf("loading RAW light-field frames from %s (live depth estimation by lf-depth)!\n", buf);
		return;
	}

	if(1 == sscanf(arg, "depthconfig=%s", buf))
	{
		lfConfig.depthConfig = buf;
		printf("depth estimation settings file: %s\n", buf);
		return;
	}

	if(1 == sscanf(arg, "lfdepth=%s", buf))
	{
		lfConfig.bundleDir = buf;
		return;
	}

	if(1 == sscanf(arg, "cameramodel=%s", buf))
	{
		lfConfig.cameraModelXml = buf;
		return;
	}

	if(1 == sscanf(arg, "downscale=%d", &option))
	{
		lfConfig.downscale = option;
		return;
	}

	if(4 == sscanf(arg, "crop=%d,%d,%d,%d", &lfConfig.crop[0], &lfConfig.crop[1], &lfConfig.crop[2], &lfConfig.crop[3]))
	{
		return;
	}

	if(2 == sscanf(arg, "pyrlevels=%d,%d", &lfConfig.pyramid.minLevels, &lfConfig.pyramid.maxLevels))
	{
		return;
	}

	if(1 == sscanf(arg, "pyrminsize=%d", &option))
	{
		lfConfig.pyramid.minSize = option;
		return;
	}

	if(1 == sscanf(arg, "gpu=%d", &option))
	{
		lfConfig.device = option;
		return;
	}

	if(1 == sscanf(arg, "savelf=%s", buf))
	{
		lfConfig.saveDir = buf;
		printf("lf-depth outputs will be saved to %s!\n", buf);
		return;
	}

	if(1 == sscanf(arg, "files=%s", buf))
	{
		source = buf;
		printf("loading data from %s!\n", source.c_str());
		return;
	}

	if(1 == sscanf(arg, "filesdepth=%s", buf))
	{
		sourceDepth = buf;
		useDepthData = true;
		printf("loading depth data from %s!\n", sourceDepth.c_str());
		return;
	}

	if(1 == sscanf(arg, "filesdepthvariance=%s", buf))
	{
		sourceDepthVariance = buf;
		useDepthVarianceData = true;
		printf("loading depth variance data from %s!\n", sourceDepthVariance.c_str());
		return;
	}

	if(1 == sscanf(arg, "pathposeslifcal=%s", buf))
	{
		pathPosesLiFCal = buf;
		usePosesLiFCal = true;
		printf("loading LiFCal poses from %s!\n", pathPosesLiFCal.c_str());
		return;
	}

	if(1 == sscanf(arg, "pathanimation=%s", buf))
	{
		pathAnimationPoses = buf;
		playbackSpeed = 0.05;	// To make sure to save all images
		setting_animation_mode = true;
		printf("loading animation poses from %s!\n", pathAnimationPoses.c_str());
		return;
	}

	if(1 == sscanf(arg, "calib=%s", buf))
	{
		calib = buf;
		printf("loading calibration from %s!\n", calib.c_str());
		return;
	}

	if(1 == sscanf(arg, "vignette=%s", buf))
	{
		vignette = buf;
		printf("loading vignette from %s!\n", vignette.c_str());
		return;
	}

	if(1 == sscanf(arg, "gamma=%s", buf))
	{
		gammaCalib = buf;
		printf("loading gammaCalib from %s!\n", gammaCalib.c_str());
		return;
	}

	if(1 == sscanf(arg, "speed=%f", &foption))
	{
		playbackSpeed = foption;
		printf("PLAYBACK SPEED %f!\n", playbackSpeed);
		return;
	}

	if(1 == sscanf(arg, "save=%d", &option))
	{
		if(option == 1)
		{
			debugSaveImages = true;
			if(42 == system("rm -rf images_out")) printf("system call returned 42 - what are the odds?. This is only here to shut up the compiler.\n");
			if(42 == system("mkdir images_out")) printf("system call returned 42 - what are the odds?. This is only here to shut up the compiler.\n");
			if(42 == system("rm -rf images_out")) printf("system call returned 42 - what are the odds?. This is only here to shut up the compiler.\n");
			if(42 == system("mkdir images_out")) printf("system call returned 42 - what are the odds?. This is only here to shut up the compiler.\n");
			printf("SAVE IMAGES!\n");
		}
		return;
	}

	if(1 == sscanf(arg, "mode=%d", &option))
	{
		mode = option;
		settingsApplyPhotometricMode(option);
		return;
	}

	if(1 == sscanf(arg, "modedepth=%d", &option))
	{
		mode_depth = option;
		settingsApplyDepthMode(option);
		return;
	}

	printf("could not parse argument \"%s\"!!!!\n", arg);
}


int main( int argc, char** argv )
{
	for(int i = 1; i < argc; i++)
		parseArgument(argv[i]);

	// Hook crtl+C
	boost::thread exThread = boost::thread(exitThread);

	// Get images and calibration data. Also calculates coordinate correspondences for image distortion
	FrameReader* reader = 0;
	if(!lfConfig.rawDir.empty())
	{
		// Raw light-field frames: focus image, depth and variance come live from the depth estimation
		if(!source.empty() || !sourceDepth.empty() || !sourceDepthVariance.empty() || !calib.empty())
		{
			printf("ERROR: raw= computes images, depth and calibration itself; "
			       "don't combine it with files=, filesdepth=, filesdepthvariance= or calib=\n");
			exit(1);
		}
		if(lfConfig.depthConfig.empty() || lfConfig.cameraModelXml.empty())
		{
			printf("ERROR: raw= needs depthconfig=<depth estimation settings file> and "
			       "cameramodel=<CameraModel.xml>\n");
			exit(1);
		}
		if(lfConfig.bundleDir.empty()) lfConfig.bundleDir = defaultLfDepthBundle();
		lfConfig.gamma = gammaCalib;
		lfConfig.vignette = vignette;
		// As the RVF plugin: depth for every mode but pinhole, variance from mode 4
		useDepthData = mode_depth >= 1;
		useDepthVarianceData = mode_depth >= 4;
		settingsApplyDepthMode(mode_depth);
		try
		{
			reader = new LfDepthReader(lfConfig);
		}
		catch(const std::exception& e)
		{
			printf("ERROR: %s\n", e.what());
			exit(1);
		}
	}
	else
	{
		reader = new ImageFolderReader(source, sourceDepth, sourceDepthVariance, calib, gammaCalib, vignette);
	}

	// Determines the number of images in the pyramid and calculates the K-matrix parameters for all levels (stored in global variables)
	reader->setGlobalCalibration();

	// Reads gamma and photometric calibration parameters
	if(setting_photometricCalibration > 0 && reader->getPhotometricGamma() == 0)
	{
		printf("ERROR: dont't have photometric calibation. Need to use commandline options mode=1 or mode=2 ");
		exit(1);
	}

	int lstart = start;
	int lend = end;
	int linc = 1;
	if(reverse)
	{
		printf("REVERSE!!!!");
		lstart = end - 1;
		if(lstart >= reader->getNumImages())
			lstart = reader->getNumImages() - 1;
		lend = start;
		linc = -1;
	}

	FullSystem* fullSystem = new FullSystem();
	if (usePosesLiFCal) fullSystem->setGroundTruthPoses(pathPosesLiFCal);
	fullSystem->setGammaFunction(reader->getPhotometricGamma());
	fullSystem->linearizeOperation = (playbackSpeed == 0);

	IOWrap::PangolinPRISMVOViewer* viewer = 0;
	if(!disableAllDisplay)
	{
		// Creates the graphical interface
		viewer = new IOWrap::PangolinPRISMVOViewer(wG[0], hG[0], outputPath, false);
		if(setting_animation_mode) viewer->loadAnimation(pathAnimationPoses);
		fullSystem->outputWrapper.push_back(viewer);
	}

	// Make sure the folder path ends with a separator
	if (!outputPath.empty() && outputPath.back() != '/' && outputPath.back() != '\\') {
		outputPath += "/";
	}

	if(useSampleOutput)
		fullSystem->outputWrapper.push_back(new IOWrap::SampleOutputWrapper());

	if(useSaveOutput)
		fullSystem->outputWrapper.push_back(new IOWrap::SaveOutputWrapperGS(outputPath));

	if(useSaveOutputRGB)
		fullSystem->outputWrapper.push_back(new IOWrap::SaveOutputWrapperRGB(outputPath));


	// To make MacOS happy: run this in dedicated thread -- and use this one to run the GUI
	std::thread runthread([&]() {
		std::vector<int> idsToPlay;
		std::vector<double> timesToPlayAt;

		// Load the id of the image to be played and the time at which it is to be played
		for(int i = lstart; i >= 0 && i < reader->getNumImages() && linc * i < linc * lend; i += linc)
		{
			idsToPlay.push_back(i);

			if(timesToPlayAt.size() == 0)
			{
				timesToPlayAt.push_back((double)0);
			}
			else
			{
				double tsThis = reader->getTimestamp(idsToPlay[idsToPlay.size() - 1]);
				double tsPrev = reader->getTimestamp(idsToPlay[idsToPlay.size() - 2]);
				timesToPlayAt.push_back(timesToPlayAt.back() + fabs(tsThis - tsPrev) / playbackSpeed);
			}
		}

		// If this option is selected, all images are preloaded into a vector for direct access later
		std::vector<ImageAndExposure*> preloadedImages;
		if(preload)
		{
			printf("LOADING ALL IMAGES!\n");
			for(int ii = 0; ii < (int)idsToPlay.size(); ii++)
			{
				int i = idsToPlay[ii];
				preloadedImages.push_back(reader->getImage(i));
			}
		}

		struct timeval tv_start;
		gettimeofday(&tv_start, NULL);
		clock_t started = clock();
		double sInitializerOffset = 0;

		// Go through all the images in the sequence
		for(int ii = 0; ii < (int)idsToPlay.size(); ii++)
		{
			if(!fullSystem->initialized)	// If not initialized: reset start time
			{
				gettimeofday(&tv_start, NULL);
				started = clock();
				sInitializerOffset = timesToPlayAt[ii];	// Time at which the program was initialized (may also be during the sequence if the program was lost and needs to be reset)
			}

			int i = idsToPlay[ii];

			// Gets the new image either from the vector if preloaded, or directly from the folder
			ImageAndExposure* img;
			if(preload)
			{
				img = preloadedImages[ii];
			}
			else
			{
				img = reader->getImage(i);
			}

			bool skipFrame = false;

			// If playbackSpeed is 0, there is no set rhythm and the program plays as fast as possible
			if(playbackSpeed != 0)
			{
				struct timeval tv_now; gettimeofday(&tv_now, NULL);
				double sSinceStart = sInitializerOffset + ((tv_now.tv_sec-tv_start.tv_sec) + (tv_now.tv_usec - tv_start.tv_usec) / (1000.0f * 1000.0f));

				if(sSinceStart < timesToPlayAt[ii])	// Wait for the moment at which the frame is to be played if a rhythm is imposed
					usleep((int)((timesToPlayAt[ii] - sSinceStart) * 1000 * 1000));
				else if(sSinceStart > timesToPlayAt[ii] + 0.5 + 0.1 * (ii % 2))	// Skip the frame if the program is too slow to play all the frames in the set rhythm
				{
					printf("SKIPFRAME %d (play at %f, now it is %f)!\n", ii, timesToPlayAt[ii], sSinceStart);
					skipFrame = true;
				}
			}

			// Main function to manage a new frame
			if(!skipFrame) fullSystem->addActiveFrame(img, i);

			delete img;

			// New reset
			if(fullSystem->initFailed || setting_fullResetRequested)
			{
				if(ii < 250 || setting_fullResetRequested)
				{
					printf("RESETTING!\n");

					// Recover viewer data
					std::vector<IOWrap::Output3DWrapper*> wraps = fullSystem->outputWrapper;
					delete fullSystem;

					for(IOWrap::Output3DWrapper* ow : wraps) ow->reset();

					// Recreate FullSystem in the same way as the beginning
					fullSystem = new FullSystem();
					if (usePosesLiFCal) fullSystem->setGroundTruthPoses(pathPosesLiFCal);
					fullSystem->setGammaFunction(reader->getPhotometricGamma());
					fullSystem->linearizeOperation = (playbackSpeed == 0);

					fullSystem->outputWrapper = wraps;

					setting_fullResetRequested = false;
				}
			}

			if(fullSystem->isLost)
			{
					printf("LOST!!\n");
					break;
			}
		}

		fullSystem->blockUntilMappingIsFinished();
		clock_t ended = clock();
		struct timeval tv_end;
		gettimeofday(&tv_end, NULL);

		fullSystem->printResult(outputPath + "result.txt");
		fullSystem->printResult(outputPath + "result_keyframes.txt", true);
		fullSystem->saveDepthWeightFactor(outputPath + "depthWeightFactor.csv");

		// Output statistics
		int numFramesProcessed = abs(idsToPlay[0] - idsToPlay.back());
		double numSecondsProcessed = fabs(reader->getTimestamp(idsToPlay[0]) - reader->getTimestamp(idsToPlay.back()));
		double MilliSecondsTakenSingle = 1000.0f * (ended - started) / (float)(CLOCKS_PER_SEC);
		double MilliSecondsTakenMT = sInitializerOffset + ((tv_end.tv_sec - tv_start.tv_sec) * 1000.0f + (tv_end.tv_usec - tv_start.tv_usec) / 1000.0f);
		printf("\n======================"
				"\n%d Frames (%.1f fps)"
				"\n%.2fms per frame (single core); "
				"\n%.2fms per frame (multi core); "
				"\n%.3fx (single core); "
				"\n%.3fx (multi core); "
				"\n======================\n\n",
				numFramesProcessed, numFramesProcessed / numSecondsProcessed,
				MilliSecondsTakenSingle / numFramesProcessed,
				MilliSecondsTakenMT / (float)numFramesProcessed,
				1000 / (MilliSecondsTakenSingle/numSecondsProcessed),
				1000 / (MilliSecondsTakenMT / numSecondsProcessed));

		//fullSystem->printFrameLifetimes();
		if(setting_logStuff)
		{
			std::ofstream tmlog;
			tmlog.open("logs/time.txt", std::ios::trunc | std::ios::out);
			tmlog << 1000.0f * (ended - started) / (float)(CLOCKS_PER_SEC * reader->getNumImages()) << " "
					<< ((tv_end.tv_sec - tv_start.tv_sec) * 1000.0f + (tv_end.tv_usec - tv_start.tv_usec) / 1000.0f) / (float)reader->getNumImages() << "\n";
			tmlog.flush();
			tmlog.close();
		}

		for(IOWrap::Output3DWrapper* ow : fullSystem->outputWrapper)
			ow->stop();
	});

	// Starts the graphical interface in this thread
	if(viewer != 0)
		viewer->run();

	runthread.join();

	for(IOWrap::Output3DWrapper* ow : fullSystem->outputWrapper)
	{
		ow->join();
		delete ow;
	}

	printf("DELETE FULLSYSTEM!\n");
	delete fullSystem;

	printf("DELETE READER!\n");
	delete reader;

	printf("EXIT NOW!\n");
	return 0;
}
