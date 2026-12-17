/**
* @brief Definition of the class PangolinPRISMVOViewer.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file PangolinPRISMVOViewer.cpp
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#include "PangolinPRISMVOViewer.h"
#include "KeyFrameDisplay.h"

#include "util/settings.h"
#include "util/globalCalib.h"
#include "FullSystem/HessianBlocks.h"
#include "FullSystem/FullSystem.h"
#include "FullSystem/ImmaturePoint.h"

namespace prism_vo
{

namespace IOWrap
{
	void saveCurrentCameraPose(pangolin::OpenGlRenderState& cam,
							   const std::string& pose_filename,
							   int id)
	{
		std::ofstream poseFile(pose_filename, std::ios::app);
		pangolin::OpenGlMatrix mv = cam.GetModelViewMatrix();

		Eigen::Matrix4f M;
		for(int i=0;i<4;i++)
			for(int j=0;j<4;j++)
				M(i,j) = mv.m[j*4+i];

		// Convert to camera-to-world
		Eigen::Matrix4f M_inv = M.inverse();

		Eigen::Matrix3f R = M_inv.block<3,3>(0,0);
		Eigen::Vector3f t = M_inv.block<3,1>(0,3);

		// Convert OpenGL camera frame -> Camera frame
		Eigen::Matrix3f R_convert;
		R_convert << 1,0,0,
					 0,-1,0,
					 0,0,-1;

		R = R * R_convert;

		Eigen::Quaternionf q(R);
		q.normalize();

		poseFile << id << " "
				 << t.x() << " "
				 << t.y() << " "
				 << t.z() << " "
				 << q.x() << " "
				 << q.y() << " "
				 << q.z() << " "
				 << q.w() << "\n";
	}


PangolinPRISMVOViewer::PangolinPRISMVOViewer(int w, int h, std::string output_path, bool startRunThread)
{
	this->w = w;
	this->h = h;
	this->outputPath = output_path;
	this->savedViewPosesPath = output_path + "/view_poses.txt";
	this->animationImagesPath = output_path + "/savedFrames";
	// Clear of create folder
	if(setting_animation_mode)
	{
		boost::filesystem::remove_all(animationImagesPath);
		boost::filesystem::create_directories(animationImagesPath);
	}

	// Clear the file
	std::ofstream file(savedViewPosesPath, std::ios::trunc);
	file.close();

	running=true;

	{
		boost::unique_lock<boost::mutex> lk(openImagesMutex);
		// MinimalImageB3 contains the image dimensions and an array of vectors of size three of the size of the number of pixels in the base image.
		internalVideoImg = new MinimalImageB3(w,h);
		internalVideoDepthImg = new MinimalImageB3(w,h);
		internalVideoDepthVarianceImg = new MinimalImageB3(w,h);
		internalKFImg = new MinimalImageB3(w,h);
		internalResImg = new MinimalImageB3(w,h);
		videoImgChanged = kfImgChanged = resImgChanged = true;
		if(setting_depth_map_in_plot) videoDepthImgChanged = true;
		if(settings_depth_variance_in_plot) videoDepthVarianceImgChanged = true;

		internalVideoImg->setBlack();
		internalVideoDepthImg->setBlack();
		internalVideoDepthVarianceImg->setBlack();
		internalKFImg->setBlack();
		internalResImg->setBlack();
	}

	{
		currentCam = new KeyFrameDisplay();
	}

	needReset = false;

    if(startRunThread)
        runThread = boost::thread(&PangolinPRISMVOViewer::run, this);
}


PangolinPRISMVOViewer::~PangolinPRISMVOViewer()
{
	close();
	runThread.join();
}


// Runs in a thread. Displays the graphical interface
void PangolinPRISMVOViewer::run()
{
	printf("START PANGOLIN!\n");

	if(setting_animation_mode) pangolin::CreateWindowAndBind("Main",1920,1080);	// Make it in the full screen
	else pangolin::CreateWindowAndBind("Main",2*w,2*h);
	const int UI_WIDTH = 180;

	glEnable(GL_DEPTH_TEST);

	// 3D visualization

	// Position of the viewing camera in Pangolin
	float xPosViewCamera = -0;
	float yPosViewCamera = -5;
	float zPosViewCamera = -10;
	if(setting_initialize_with_depth_map)	// Adapt if the scale is too different
	{
		xPosViewCamera *= 1;
		yPosViewCamera *= 1;
		zPosViewCamera *= 1;
	}

	// Display range of the point cloud in relation to the viewing camera in Pangolin
	float nearDistance = 0.1;
	float farDistance = 1000;
	if(setting_initialize_with_depth_map)	// Adapt if the scale is too different
	{
		nearDistance *= 1;
		farDistance *= 1;
	}

	pangolin::OpenGlRenderState Visualization3D_camera(
		pangolin::ProjectionMatrix(w,h,400,400,w/2,h/2,nearDistance,farDistance),
		pangolin::ModelViewLookAt(xPosViewCamera,yPosViewCamera,zPosViewCamera, 0,0,0, pangolin::AxisNegY)
		);

	pangolin::View& Visualization3D_display = pangolin::CreateDisplay()
		.SetBounds(0.0, 1.0, pangolin::Attach::Pix(UI_WIDTH), 1.0, -w/(float)h)
		.SetHandler(new pangolin::Handler3D(Visualization3D_camera));

	// 4 images
	pangolin::View& d_kfDepth = pangolin::Display("imgKFDepth")
	    .SetAspect(w/(float)h);

	pangolin::View& d_video = pangolin::Display("imgVideo")
	    .SetAspect(w/(float)h);

	pangolin::View& d_videoDepth = pangolin::Display("imgVideoDepth")
	    .SetAspect(w/(float)h);

	pangolin::View& d_videoDepthVariance = pangolin::Display("imgVideoDepthVariance")
	    .SetAspect(w/(float)h);

	pangolin::View& d_residual = pangolin::Display("imgResidual")
	    .SetAspect(w/(float)h);

	pangolin::GlTexture texKFDepth(w,h,GL_RGB,false,0,GL_RGB,GL_UNSIGNED_BYTE);
	pangolin::GlTexture texVideo(w,h,GL_RGB,false,0,GL_RGB,GL_UNSIGNED_BYTE);
	pangolin::GlTexture texVideoDepth(w,h,GL_RGB,false,0,GL_RGB,GL_UNSIGNED_BYTE);
	pangolin::GlTexture texVideoDepthVariance(w,h,GL_RGB,false,0,GL_RGB,GL_UNSIGNED_BYTE);
	pangolin::GlTexture texResidual(w,h,GL_RGB,false,0,GL_RGB,GL_UNSIGNED_BYTE);

    pangolin::CreateDisplay()
		  .SetBounds(0.0, 0.3, pangolin::Attach::Pix(UI_WIDTH), 1.0)
		  .SetLayout(pangolin::LayoutEqual)
		  .AddDisplay(d_kfDepth)
		  .AddDisplay(d_video)
		  .AddDisplay(d_videoDepth)
		  .AddDisplay(d_videoDepthVariance)
		  .AddDisplay(d_residual);

	// Parameter reconfigure gui
	pangolin::CreatePanel("ui").SetBounds(0.0, 1.0, 0.0, pangolin::Attach::Pix(UI_WIDTH));

	pangolin::Var<int> settings_pointCloudMode("ui.PC_mode",1,1,4,false);

	pangolin::Var<bool> settings_showKFCameras("ui.KFCam",false,true);
	pangolin::Var<bool> settings_showCurrentCamera("ui.CurrCam",true,true);
	pangolin::Var<bool> settings_showTrajectory("ui.Trajectory",true,true);
	pangolin::Var<bool> settings_showFullTrajectory("ui.FullTrajectory",false,true);
	pangolin::Var<bool> settings_showActiveConstraints("ui.ActiveConst",!setting_animation_mode,true);
	pangolin::Var<bool> settings_showAllConstraints("ui.AllConst",false,true);

	pangolin::Var<bool> settings_show3D("ui.show3D",true,true);
	pangolin::Var<bool> settings_showLiveDepth("ui.showDepth",true,true);
	pangolin::Var<bool> settings_showLiveVideo("ui.showVideo",true,true);
	pangolin::Var<bool> settings_showLiveVideoDepth(
		setting_depth_map_in_plot ? "ui.showVideoDepth" : "internal.showVideoDepth",
		setting_depth_map_in_plot,
		true
		);
	pangolin::Var<bool> settings_showLiveVideoDepthVariance(
		settings_depth_variance_in_plot ? "ui.showVideoDepthVariance" : "internal.showVideoDepthVariance",
		settings_depth_variance_in_plot,
		true
	);
    pangolin::Var<bool> settings_showLiveResidual("ui.showResidual",false,true);

	pangolin::Var<bool> settings_showFramesWindow("ui.showFramesWindow",false,true);
	pangolin::Var<bool> settings_showFullTracking("ui.showFullTracking",false,true);
	pangolin::Var<bool> settings_showCoarseTracking("ui.showCoarseTracking",false,true);

	pangolin::Var<int> settings_sparsity("ui.sparsity",1,1,20,false);
	double default_scaledVarTH = 0.001;
	double min_scaledVarTH = 1e-10;
	double max_scaledVarTH = 1e10;
	if(setting_initialize_with_depth_map) default_scaledVarTH = 1;	// Adapt if the scale is too different
	pangolin::Var<double> settings_scaledVarTH("ui.relVarTH",default_scaledVarTH, min_scaledVarTH, max_scaledVarTH, true);
	pangolin::Var<double> settings_absVarTH("ui.absVarTH",0.001,1e-10,1e10, true);
	pangolin::Var<double> settings_minRelBS("ui.minRelativeBS",0.1,0,1, false);

	pangolin::Var<bool> settings_resetButton("ui.Reset",false,false);

	pangolin::Var<int> settings_nPts("ui.activePoints",setting_desiredPointDensity, 50,5000, false);
	pangolin::Var<int> settings_nCandidates("ui.pointCandidates",setting_desiredImmatureDensity, 50,5000, false);
	pangolin::Var<int> settings_nMaxFrames("ui.maxFrames",setting_maxFrames, 4,10, false);
	pangolin::Var<double> settings_kfFrequency("ui.kfFrequency",setting_kfGlobalWeight,0.1,3, false);
	pangolin::Var<double> settings_gradHistAdd("ui.minGradAdd",setting_minGradHistAdd,0,15, false);

	pangolin::Var<double> settings_trackFps("ui.Track fps",0,0,0,false);
	pangolin::Var<double> settings_mapFps("ui.KF fps",0,0,0,false);

	// Define the size of the cameras displayed in Pangolin
	float cameraSizeFactor = 0.2;
	if(setting_initialize_with_depth_map) cameraSizeFactor *= 1;	// Adapt if the scale is too different

	int keyframe_id = 0;
	int id_last_animation_frame_saved = 0;

	// Register keyboard shortcut
	pangolin::RegisterKeyPressCallback('p', [&](){
		saveCurrentCameraPose(
			Visualization3D_camera,
			savedViewPosesPath, keyframe_id
		);
	});

	// Default hooks for exiting (Esc) and fullscreen (tab)
	while( !pangolin::ShouldQuit() && running )
	{
		keyframe_id = currentCam->id;
		if(setting_animation_mode)
		{
			//  Find the current segment
			framePose kf1, kf2;
			for(int i = 0; i < frames_poses.size()-1; i++) {
				if(keyframe_id >= frames_poses[i].frame && keyframe_id <= frames_poses[i+1].frame) {
					kf1 = frames_poses[i];
					kf2 = frames_poses[i+1];
					break;
				}
			}

			// Compute interpolation parameter
			float t = float(keyframe_id - kf1.frame) / float(kf2.frame - kf1.frame);

			Sophus::SE3f interp =
			kf1.pose * Sophus::SE3f::exp(
				t * (kf1.pose.inverse() * kf2.pose).log()
			);

			// Extrapolate before first / after last keyframe
			if(keyframe_id < frames_poses.front().frame)
				interp = frames_poses.front().pose;
			else if(keyframe_id > frames_poses.back().frame)
				interp = frames_poses.back().pose;

			Eigen::Vector3f pos = interp.translation();
			Eigen::Vector3f forward = interp.rotationMatrix() * Eigen::Vector3f(0,0,1);
			Eigen::Vector3f target = pos + forward;

			Visualization3D_camera.SetModelViewMatrix(
				pangolin::ModelViewLookAt(
					pos.x(), pos.y(), pos.z(),
					target.x(), target.y(), target.z(),
					pangolin::AxisNegY
				)
			);
		}

		// Clear entire screen
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

		if(setting_render_display3D)
		{
			// Activate efficiently by object
			Visualization3D_display.Activate(Visualization3D_camera);
			boost::unique_lock<boost::mutex> lk3d(model3DMutex);
			//pangolin::glDrawColouredCube();
			int refreshed=0;
			for(KeyFrameDisplay* fh : keyframes)
			{
				float blue[3] = {0,0,1};
				if(this->settings_showKFCameras) fh->drawCam(1,blue,cameraSizeFactor/2);


				refreshed += (int)(fh->refreshPC(refreshed < 10, this->settings_scaledVarTH, this->settings_absVarTH,
						this->settings_pointCloudMode, this->settings_minRelBS, this->settings_sparsity));
				fh->drawPC(1);
			}
			if(this->settings_showCurrentCamera) currentCam->drawCam(2,0,cameraSizeFactor);
			drawConstraints();
			lk3d.unlock();
		}

		openImagesMutex.lock();
		if(videoImgChanged) 	texVideo.Upload(internalVideoImg->data,GL_BGR,GL_UNSIGNED_BYTE);
		if(videoDepthImgChanged) 	texVideoDepth.Upload(internalVideoDepthImg->data,GL_BGR,GL_UNSIGNED_BYTE);
		if(videoDepthVarianceImgChanged) 	texVideoDepthVariance.Upload(internalVideoDepthVarianceImg->data,GL_BGR,GL_UNSIGNED_BYTE);
		if(kfImgChanged) 		texKFDepth.Upload(internalKFImg->data,GL_BGR,GL_UNSIGNED_BYTE);
		if(resImgChanged) 		texResidual.Upload(internalResImg->data,GL_BGR,GL_UNSIGNED_BYTE);
		videoImgChanged = videoDepthImgChanged = videoDepthVarianceImgChanged = kfImgChanged = resImgChanged = false;
		openImagesMutex.unlock();

		// Update fps counters
		{
			openImagesMutex.lock();
			float sd=0;
			for(float d : lastNMappingMs) sd+=d;
			settings_mapFps=lastNMappingMs.size()*1000.0f / sd;
			openImagesMutex.unlock();
		}

		{
			model3DMutex.lock();
			float sd=0;
			for(float d : lastNTrackingMs) sd+=d;
			settings_trackFps = lastNTrackingMs.size()*1000.0f / sd;
			model3DMutex.unlock();
		}

		if(setting_render_displayVideo)
		{
			d_video.Activate();
			glColor4f(1.0f,1.0f,1.0f,1.0f);
			texVideo.RenderToViewportFlipY();
		}

		if(setting_render_displayVideoDepth)
		{
			d_videoDepth.Activate();
			glColor4f(1.0f,1.0f,1.0f,1.0f);
			texVideoDepth.RenderToViewportFlipY();
		}

		if(setting_render_displayVideoDepthVariance)
		{
			d_videoDepthVariance.Activate();
			glColor4f(1.0f,1.0f,1.0f,1.0f);
			texVideoDepthVariance.RenderToViewportFlipY();
		}

		if(setting_render_displayDepth)
		{
			d_kfDepth.Activate();
			glColor4f(1.0f,1.0f,1.0f,1.0f);
			texKFDepth.RenderToViewportFlipY();
		}

		if(setting_render_displayResidual)
		{
			d_residual.Activate();
			glColor4f(1.0f,1.0f,1.0f,1.0f);
			texResidual.RenderToViewportFlipY();
		}

	    // Update parameters
	    this->settings_pointCloudMode = settings_pointCloudMode.Get();

	    this->settings_showActiveConstraints = settings_showActiveConstraints.Get();
	    this->settings_showAllConstraints = settings_showAllConstraints.Get();
	    this->settings_showCurrentCamera = settings_showCurrentCamera.Get();
	    this->settings_showKFCameras = settings_showKFCameras.Get();
	    this->settings_showTrajectory = settings_showTrajectory.Get();
	    this->settings_showFullTrajectory = settings_showFullTrajectory.Get();

		setting_render_display3D = settings_show3D.Get();
		setting_render_displayDepth = settings_showLiveDepth.Get();
		setting_render_displayVideo =  settings_showLiveVideo.Get();
		setting_render_displayVideoDepth =  settings_showLiveVideoDepth.Get();
		setting_render_displayVideoDepthVariance =  settings_showLiveVideoDepthVariance.Get();
		setting_render_displayResidual = settings_showLiveResidual.Get();

		setting_render_renderWindowFrames = settings_showFramesWindow.Get();
		setting_render_plotTrackingFull = settings_showFullTracking.Get();
		setting_render_displayCoarseTrackingFull = settings_showCoarseTracking.Get();

	    this->settings_absVarTH = settings_absVarTH.Get();
	    this->settings_scaledVarTH = settings_scaledVarTH.Get();
	    this->settings_minRelBS = settings_minRelBS.Get();
	    this->settings_sparsity = settings_sparsity.Get();

	    setting_desiredPointDensity = settings_nPts.Get();
	    setting_desiredImmatureDensity = settings_nCandidates.Get();
	    setting_maxFrames = settings_nMaxFrames.Get();
	    setting_kfGlobalWeight = settings_kfFrequency.Get();
	    setting_minGradHistAdd = settings_gradHistAdd.Get();

	    if(settings_resetButton.Get())
	    {
	    	printf("RESET!\n");
	    	settings_resetButton.Reset();
	    	setting_fullResetRequested = true;
	    }

		if(setting_animation_mode)
		if(id_last_animation_frame_saved != screenshotFrameId)
		{
			std::lock_guard<std::mutex> lock(screenshotMutex);

			if(screenshotRequested)
			{
				char filename[256];
				std::string format = animationImagesPath + "/frame_%05d.png";
				snprintf(filename, sizeof(filename), format.c_str(), screenshotFrameId);

				pangolin::SaveWindowOnRender(filename);
				id_last_animation_frame_saved = screenshotFrameId;

				screenshotRequested = false;
			}
		}

		// Swap frames and Process Events
		pangolin::FinishFrame();

	    if(needReset) reset_internal();
	}

	printf("QUIT Pangolin thread!\n");
	printf("I'll just kill the whole process.\nSo Long, and Thanks for All the Fish!\n");

	exit(1);
}


void PangolinPRISMVOViewer::close()
{
	running = false;
}


void PangolinPRISMVOViewer::join()
{
	runThread.join();
	printf("JOINED Pangolin thread!\n");
}


void PangolinPRISMVOViewer::reset()
{
	needReset = true;
}


void PangolinPRISMVOViewer::reset_internal()
{
	model3DMutex.lock();
	for(size_t i=0; i<keyframes.size();i++) delete keyframes[i];
	keyframes.clear();
	allFramePoses.clear();
	keyframesByKFID.clear();
	connections.clear();
	model3DMutex.unlock();

	openImagesMutex.lock();
	internalVideoImg->setBlack();
	internalVideoDepthImg->setBlack();
	internalVideoDepthVarianceImg->setBlack();
	internalKFImg->setBlack();
	internalResImg->setBlack();
	videoImgChanged = kfImgChanged = resImgChanged = true;
	if(setting_depth_map_in_plot) videoDepthImgChanged = true;
	if(settings_depth_variance_in_plot) videoDepthVarianceImgChanged = true;
	openImagesMutex.unlock();

	needReset = false;
}


void PangolinPRISMVOViewer::drawConstraints()
{
	if(settings_showAllConstraints)
	{
		// Draw constraints
		glLineWidth(1);
		glBegin(GL_LINES);

		glColor3f(0,1,0);
		glBegin(GL_LINES);
		for(unsigned int i=0;i<connections.size();i++)
		{
			if(connections[i].to == 0 || connections[i].from==0) continue;
			int nAct = connections[i].bwdAct + connections[i].fwdAct;
			int nMarg = connections[i].bwdMarg + connections[i].fwdMarg;
			if(nAct==0 && nMarg>0  )
			{
				Sophus::Vector3f t = connections[i].from->camToWorld.translation().cast<float>();
				glVertex3f((GLfloat) t[0],(GLfloat) t[1], (GLfloat) t[2]);
				t = connections[i].to->camToWorld.translation().cast<float>();
				glVertex3f((GLfloat) t[0],(GLfloat) t[1], (GLfloat) t[2]);
			}
		}
		glEnd();
	}

	if(settings_showActiveConstraints)
	{
		glLineWidth(3);
		glColor3f(0,0,1);
		glBegin(GL_LINES);
		for(unsigned int i=0;i<connections.size();i++)
		{
			if(connections[i].to == 0 || connections[i].from==0) continue;
			int nAct = connections[i].bwdAct + connections[i].fwdAct;

			if(nAct>0)
			{
				Sophus::Vector3f t = connections[i].from->camToWorld.translation().cast<float>();
				glVertex3f((GLfloat) t[0],(GLfloat) t[1], (GLfloat) t[2]);
				t = connections[i].to->camToWorld.translation().cast<float>();
				glVertex3f((GLfloat) t[0],(GLfloat) t[1], (GLfloat) t[2]);
			}
		}
		glEnd();
	}

	if(settings_showTrajectory)
	{
		float colorRed[3] = {1,0,0};
		glColor3f(colorRed[0],colorRed[1],colorRed[2]);
		glLineWidth(3);

		glBegin(GL_LINE_STRIP);
		for(unsigned int i=0;i<keyframes.size();i++)
		{
			glVertex3f((float)keyframes[i]->camToWorld.translation()[0],
					(float)keyframes[i]->camToWorld.translation()[1],
					(float)keyframes[i]->camToWorld.translation()[2]);
		}
		glEnd();
	}

	if(settings_showFullTrajectory)
	{
		float colorGreen[3] = {0,1,0};
		glColor3f(colorGreen[0],colorGreen[1],colorGreen[2]);
		glLineWidth(3);

		glBegin(GL_LINE_STRIP);
		for(unsigned int i=0;i<allFramePoses.size();i++)
		{
			glVertex3f((float)allFramePoses[i][0],
					(float)allFramePoses[i][1],
					(float)allFramePoses[i][2]);
		}
		glEnd();
	}
}


void PangolinPRISMVOViewer::publishGraph(const std::map<uint64_t, Eigen::Vector2i, std::less<uint64_t>, Eigen::aligned_allocator<std::pair<const uint64_t, Eigen::Vector2i>>> &connectivity)
{
    if(!setting_render_display3D) return;
    if(disableAllDisplay) return;

	model3DMutex.lock();
    connections.resize(connectivity.size());
	int runningID=0;
	int totalActFwd=0, totalActBwd=0, totalMargFwd=0, totalMargBwd=0;
    for(std::pair<uint64_t,Eigen::Vector2i> p : connectivity)
	{
		int host = (int)(p.first >> 32);
        int target = (int)(p.first & (uint64_t)0xFFFFFFFF);

		assert(host >= 0 && target >= 0);
		if(host == target && !setting_use_depth_residual)
		{
			assert(p.second[0] == 0 && p.second[1] == 0);
			continue;
		}

		if(host > target) continue;

		connections[runningID].from = keyframesByKFID.count(host) == 0 ? 0 : keyframesByKFID[host];
		connections[runningID].to = keyframesByKFID.count(target) == 0 ? 0 : keyframesByKFID[target];
		connections[runningID].fwdAct = p.second[0];
		connections[runningID].fwdMarg = p.second[1];
		totalActFwd += p.second[0];
		totalMargFwd += p.second[1];

        uint64_t inverseKey = (((uint64_t)target) << 32) + ((uint64_t)host);
		Eigen::Vector2i st = connectivity.at(inverseKey);
		connections[runningID].bwdAct = st[0];
		connections[runningID].bwdMarg = st[1];

		totalActBwd += st[0];
		totalMargBwd += st[1];

		runningID++;
	}

	model3DMutex.unlock();
}


void PangolinPRISMVOViewer::publishKeyframes(
		std::vector<FrameHessian*> &frames,
		bool final,
		CalibHessian* HCalib)
{
	if(!setting_render_display3D) return;
    if(disableAllDisplay) return;

	boost::unique_lock<boost::mutex> lk(model3DMutex);
	for(FrameHessian* fh : frames)
	{
		if(keyframesByKFID.find(fh->frameID) == keyframesByKFID.end())
		{
			KeyFrameDisplay* kfd = new KeyFrameDisplay();
			keyframesByKFID[fh->frameID] = kfd;
			keyframes.push_back(kfd);
		}
		keyframesByKFID[fh->frameID]->setFromKF(fh, HCalib);
	}
}


void PangolinPRISMVOViewer::publishCamPose(FrameShell* frame,
		CalibHessian* HCalib)
{
    if(!setting_render_display3D) return;
    if(disableAllDisplay) return;

	boost::unique_lock<boost::mutex> lk(model3DMutex);
	struct timeval time_now;
	gettimeofday(&time_now, NULL);
	lastNTrackingMs.push_back(((time_now.tv_sec-last_track.tv_sec)*1000.0f + (time_now.tv_usec-last_track.tv_usec)/1000.0f));
	if(lastNTrackingMs.size() > 10) lastNTrackingMs.pop_front();
	last_track = time_now;

	if(!setting_render_display3D) return;

	currentCam->setFromF(frame, HCalib);
	allFramePoses.push_back(frame->camToWorld.translation().cast<float>());
}


void PangolinPRISMVOViewer::pushLiveFrame(FrameHessian* image, float* minDepthVal, float* maxDepthVal, float* minDepthVarianceVal, float* maxDepthVarianceVal)
{
	if(!setting_render_displayVideo) return;
    if(disableAllDisplay) return;

	boost::unique_lock<boost::mutex> lk(openImagesMutex);

	// Get minimal and maximal value for the depth
	if(setting_depth_map_in_plot) boundingValuesDepth(image->dIDepth, minDepthVal, maxDepthVal);
	if(settings_depth_variance_in_plot) boundingValuesDepth(image->dIDepthVariance, minDepthVarianceVal, maxDepthVarianceVal);

	for(int i=0;i<w*h;i++)
	{
		internalVideoImg->data[i][0] =
		internalVideoImg->data[i][1] =
		internalVideoImg->data[i][2] =
			image->dI[i][0]*0.8 > 255.0f ? 255.0 : image->dI[i][0]*0.8;

		if(setting_depth_map_in_plot)
		{
			Vec3b colorDepth = Vec3b(0,0,0);
			if(image->dIDepth[i][0] != 0)
			{
				// Calculate the color to give to the pixel for the display
				if(minDepthVal != 0 && maxDepthVal !=0) colorDepth = makeJet3B((image->dIDepth[i][0] - *minDepthVal)/(*maxDepthVal-*minDepthVal));	// Take values between minDepthVal and maxDepthVal
				else colorDepth = Vec3b(255,255,255);
			}
			internalVideoDepthImg->data[i][0] = colorDepth[0];
			internalVideoDepthImg->data[i][1] = colorDepth[1];
			internalVideoDepthImg->data[i][2] = colorDepth[2];
		}

		if(settings_depth_variance_in_plot)
		{
			Vec3b colorDepthVariance = Vec3b(0,0,0);
			if(image->dIDepthVariance[i][0] != 0 && image->dIDepthVariance[i][0] != 65535)
			{
				// Calculate the color to give to the pixel for the display
				if(minDepthVarianceVal != 0 && maxDepthVarianceVal !=0) colorDepthVariance = makeJet3B((image->dIDepthVariance[i][0] - *minDepthVarianceVal)/(*maxDepthVarianceVal-*minDepthVarianceVal));	// Take values between minDepthVarianceVal and maxDepthVarianceVal
				else colorDepthVariance = Vec3b(255,255,255);
			}
			internalVideoDepthVarianceImg->data[i][0] = colorDepthVariance[0];
			internalVideoDepthVarianceImg->data[i][1] = colorDepthVariance[1];
			internalVideoDepthVarianceImg->data[i][2] = colorDepthVariance[2];
		}
	}

	videoImgChanged=true;
	if(setting_depth_map_in_plot) videoDepthImgChanged=true;
	if(settings_depth_variance_in_plot) videoDepthVarianceImgChanged=true;

	if(setting_animation_mode)
	{
		std::lock_guard<std::mutex> lock(screenshotMutex);
		screenshotRequested = true;
		screenshotFrameId = image->shell->incoming_id;;
	}
}


// Get minimal and maximal value for the depth
void PangolinPRISMVOViewer::boundingValuesDepth(Eigen::Vector3f* depthImage, float* minDepthVal, float* maxDepthVal)
{
	std::vector<float> depthData;

    for (int i = 0; i < w*h; i++)
	{
		if(i % w > 3 && i % w < w - 3 && i > 3 * w && i <  w*h - 3 * w && depthImage[i][0] != 0 && depthImage[i][0] != 65535)	// The pixel is in the image with a border of 3 pixels and it is different from 0
        {
			// If the depth value is not an outlier, then add it to the vector
			if(!depthValueIsOutlier(depthImage, i))
				depthData.push_back(depthImage[i][0]);
		}
    }

	// Sort depth values in ascending order
	std::sort(depthData.begin(), depthData.end());
	int n = depthData.size()-1;

	// Get the new min and max values with a tolerance
	float minVal_new = depthData[(int)(n*0.10)];
	float maxVal_new = depthData[(int)(n*0.95)];

	float minVal, maxVal;
	minVal = minVal_new;
	maxVal = maxVal_new;
	if(minDepthVal!=0 && maxDepthVal!=0)
	{
		if(*minDepthVal < 0 || *maxDepthVal < 0)
		{
			*maxDepthVal = maxVal;
			*minDepthVal = minVal;
		}
		else
		{
			// Slowly adapt: change by maximum 5% of old span
			float maxChange = 0.05*(*maxDepthVal - *minDepthVal);

			if(minVal < *minDepthVal - maxChange)
				minVal = *minDepthVal - maxChange;
			if(minVal > *minDepthVal + maxChange)
				minVal = *minDepthVal + maxChange;

			if(maxVal < *maxDepthVal - maxChange)
				maxVal = *maxDepthVal - maxChange;
			if(maxVal > *maxDepthVal + maxChange)
				maxVal = *maxDepthVal + maxChange;

			*maxDepthVal = maxVal;
			*minDepthVal = minVal;
		}
	}
}


// Check if the depth value of the pixel is an outlier compared to the surrounding pixels
bool PangolinPRISMVOViewer::depthValueIsOutlier(Eigen::Vector3f* depthImage, int index)
{
	std::vector<float> surroundingPixels;
	double sum = 0.0, num = 0.0;

	// For each surrounding pixel, use it if its value is not 0
	if(depthImage[index-2*w][0]>0) {surroundingPixels.push_back(depthImage[index-2*w][0]); sum += depthImage[index-2*w][0]; num += 1.0;}
	if(depthImage[index-w-1][0]>0) {surroundingPixels.push_back(depthImage[index-w-1][0]); sum += depthImage[index-w-1][0]; num += 1.0;}
	if(depthImage[index-w][0]>0) {surroundingPixels.push_back(depthImage[index-w][0]); sum += depthImage[index-w][0]; num += 1.0;}
	if(depthImage[index-w+1][0]>0) {surroundingPixels.push_back(depthImage[index-w+1][0]); sum += depthImage[index-w+1][0]; num += 1.0;}
	if(depthImage[index-2][0]>0) {surroundingPixels.push_back(depthImage[index-2][0]); sum += depthImage[index-2][0]; num += 1.0;}
	if(depthImage[index-1][0]>0) {surroundingPixels.push_back(depthImage[index-1][0]); sum += depthImage[index-1][0]; num += 1.0;}
	if(depthImage[index+1][0]>0) {surroundingPixels.push_back(depthImage[index+1][0]); sum += depthImage[index+1][0]; num += 1.0;}
	if(depthImage[index+2][0]>0) {surroundingPixels.push_back(depthImage[index+2][0]); sum += depthImage[index+2][0]; num += 1.0;}
	if(depthImage[index+w-1][0]>0) {surroundingPixels.push_back(depthImage[index+w-1][0]); sum += depthImage[index+w-1][0]; num += 1.0;}
	if(depthImage[index+w][0]>0) {surroundingPixels.push_back(depthImage[index+w][0]); sum += depthImage[index+w][0]; num += 1.0;}
	if(depthImage[index+w+1][0]>0) {surroundingPixels.push_back(depthImage[index+w+1][0]); sum += depthImage[index+w+1][0]; num += 1.0;}
	if(depthImage[index+2*w][0]>0) {surroundingPixels.push_back(depthImage[index+2*w][0]); sum += depthImage[index+2*w][0]; num += 1.0;}

	double mean = sum / num;

	double variance = 0.0;
	for (float value : surroundingPixels)
	{
		variance += (value - mean) * (value - mean);
	}
	variance /= num;

	double stddev = std::sqrt(variance);

	double threshold = 0.5;
	double lowerBound = mean - threshold * stddev;
	double upperBound = mean + threshold * stddev;

	// Return true if the depth value is out of bounds (outlier) and false otherwise
	return depthImage[index][0] < lowerBound || depthImage[index][0] > upperBound;
}


bool PangolinPRISMVOViewer::needPushDepthImage()
{
    return setting_render_displayDepth;
}


void PangolinPRISMVOViewer::pushDepthImage(MinimalImageB3* image)
{

    if(!setting_render_displayDepth) return;
    if(disableAllDisplay) return;

	boost::unique_lock<boost::mutex> lk(openImagesMutex);

	struct timeval time_now;
	gettimeofday(&time_now, NULL);
	lastNMappingMs.push_back(((time_now.tv_sec-last_map.tv_sec)*1000.0f + (time_now.tv_usec-last_map.tv_usec)/1000.0f));
	if(lastNMappingMs.size() > 10) lastNMappingMs.pop_front();
	last_map = time_now;

	memcpy(internalKFImg->data, image->data, w*h*3);
	kfImgChanged=true;
}


void PangolinPRISMVOViewer::loadAnimation(std::string filenameAnimationPoses)
{
	std::ifstream file(filenameAnimationPoses);

	if(!file.is_open())
	{
		std::cerr << "Could not open camera pose file: " << filenameAnimationPoses << std::endl;
		return;
	}

	float tx,ty,tz,qx,qy,qz,qw;
	int frame;
	std::string line;

	while(std::getline(file, line))
	{
		// Skip empty lines or comments
		if(line.empty() || line[0] == '#')
			continue;

		std::istringstream iss(line);

		if(!(iss >> frame >> tx >> ty >> tz >> qx >> qy >> qz >> qw))
		{
			std::cerr << "Failed to parse line: " << line << std::endl;
			continue;
		}

		Eigen::Quaternionf q(qw,qx,qy,qz);
		Eigen::Vector3f t(tx,ty,tz);

		prism_vo::IOWrap::framePose fp;
		fp.frame = frame;
		fp.pose = Sophus::SE3f(q,t);

		frames_poses.push_back(fp);
	}

	file.close();
}

}

}
