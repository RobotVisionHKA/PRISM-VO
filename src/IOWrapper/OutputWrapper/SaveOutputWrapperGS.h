/**
* @brief Declaration of the class SaveOutputWrapperGS (for grayscale images).
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file SaveOutputWrapperGS.h
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#pragma once

#include "boost/thread.hpp"
#include "util/MinimalImage.h"
#include "IOWrapper/Output3DWrapper.h"

#include "FullSystem/HessianBlocks.h"
#include "util/FrameShell.h"

namespace prism_vo
{

class FrameHessian;
class CalibHessian;
class FrameShell;


namespace IOWrap
{

class SaveOutputWrapperGS : public Output3DWrapper
{
public:
	inline SaveOutputWrapperGS(std::string output_path)
	{
		nbPoints = 0;
		needReset = false;

		std::string output_point_cloud_file_name = "pointCloudGS.ply";
		outputFileNamePoints = output_path + output_point_cloud_file_name;
		outputFileNamePointsTmp = output_path + "tmp_" + output_point_cloud_file_name;

		outputFilePoints.open(outputFileNamePointsTmp);
		printf("OUT: Created SaveOutputWrapperGS\n");
	}

	virtual ~SaveOutputWrapperGS()
	{
		if (outputFilePoints.is_open())
		{
			outputFilePoints.close();
		}
		printf("OUT: Destroyed SaveOutputWrapperGS\n");
	}

	virtual void publishGraph(const std::map<uint64_t, Eigen::Vector2i, std::less<uint64_t>, Eigen::aligned_allocator<std::pair<const uint64_t, Eigen::Vector2i>>> &connectivity) override
	{
		printf("OUT: got graph with %d edges\n", (int)connectivity.size());
	}

	virtual void publishKeyframes(std::vector<FrameHessian*> &frames, bool final, CalibHessian* HCalib) override
	{
		float fx, fy, cx, cy;
		float fxi, fyi, cxi, cyi;

		fx = HCalib->fxl();
		fy = HCalib->fyl();
		cx = HCalib->cxl();
		cy = HCalib->cyl();
		fxi = 1 / fx;
		fyi = 1 / fy;

		if (final)
		{
			for (FrameHessian* f : frames)
			{
				if (f->shell->poseValid)
				{
					auto const& m = f->shell->camToWorld.matrix3x4();

					// Use only marginalized points
					auto const& points = f->pointHessiansMarginalized;

					for (auto const* p : points)
					{
						float depth = 1.0f / p->idepth;
						auto const x = (p->u - cx) * depth * fxi;
						auto const y = (p->v - cy) * depth * fyi;
						auto const z = depth;

						Eigen::Vector4d camPoint(x, y, z, 1.f);
						Eigen::Vector3d worldPoint = m * camPoint;

						float grayValue = static_cast<uint8_t>(std::max(0.f, std::min(255.f, p->color[4]))); // range 0-255; Color of the central point of the pattern

						if (outputFilePoints.is_open())
						{
							outputFilePoints
								<< worldPoint[0] << " "
								<< worldPoint[1] << " "
								<< worldPoint[2] << " "
								<< (int)grayValue << " "
								<< (int)grayValue << " "
								<< (int)grayValue << "\n";

							nbPoints++;
						}
						else
						{
							if (outputFilePoints.is_open())
							{
								outputFilePoints.flush();
								outputFilePoints.close();
							}
						}
					}
				}
			}
		}

		if(needReset) reset_internal();
	}

	virtual void publishCamPose(FrameShell* frame, CalibHessian* HCalib) override
	{
		// Can be used to get the camera pose / intensity pyramid
	}

	virtual void pushLiveFrame(FrameHessian* image, float* minDepthVal = 0, float* maxDepthVal = 0, float* minDepthVarianceVal = 0, float* maxDepthVarianceVal = 0) override
	{
		// Can be used to get the raw image / intensity pyramid
	}

	virtual void boundingValuesDepth(Eigen::Vector3f* depthImage, float* minDepthVal, float* maxDepthVal) override
	{
		// Can be used to generate the deth id for the jet coloring
	}

	virtual bool depthValueIsOutlier(Eigen::Vector3f* depthImage, int index) override
	{
		// Can be used to check if the depth value of a pixel is an outlier
		return false;
	}

	virtual void pushDepthImage(MinimalImageB3* image) override
	{
		// Can be used to get the raw image with depth overlay
	}
	virtual bool needPushDepthImage() override
	{
		return false;
	}

	virtual void pushDepthImageFloat(MinimalImageF* image, FrameHessian* KF) override
	{
		// Can be used to get the image as float
	}

	virtual void loadAnimation(std::string filenameAnimationPoses) override
	{

	}

	virtual void stop() override
	{
		if (outputFilePoints.is_open())
		{
			outputFilePoints.flush();
			outputFilePoints.close();
		}

		std::ofstream pointCloudFile(outputFileNamePoints);

		// PLY header
		pointCloudFile << "ply\n";
		pointCloudFile << "format ascii 1.0\n";
		pointCloudFile << "element vertex " << nbPoints << "\n";
		pointCloudFile << "property float x\n";
		pointCloudFile << "property float y\n";
		pointCloudFile << "property float z\n";
		pointCloudFile << "property uchar red\n";
		pointCloudFile << "property uchar green\n";
		pointCloudFile << "property uchar blue\n";
		pointCloudFile << "end_header\n";

		std::ifstream pointCloudFileTmp(outputFileNamePointsTmp);

		while (!pointCloudFileTmp.eof())
		{
			pointCloudFile.put(pointCloudFileTmp.get());
		}

		pointCloudFile.close();
		pointCloudFileTmp.close();

		std::remove(outputFileNamePointsTmp.c_str());

		printf("PLY grayscale point cloud written to \"%s\".\n", outputFileNamePoints.c_str());
	}

private:
	bool needReset;
	int nbPoints;
	std::ofstream outputFilePoints;
	std::string outputFileNamePoints;
	std::string outputFileNamePointsTmp;

	virtual void reset_internal()
	{
		nbPoints = 0;
	}

};

}

}
