/**
* @brief Declaration of the class SaveOutputWrapperRGB (for color images).
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file SaveOutputWrapperRGB.h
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

class SaveOutputWrapperRGB : public Output3DWrapper
{
public:
	inline SaveOutputWrapperRGB(std::string output_path)
	{
		nbPoints = 0;
		needReset = false;

		std::string output_point_cloud_file_name = "pointCloudRGB.ply";
		outputFileNamePoints = output_path + output_point_cloud_file_name;
		outputFileNamePointsTmp = output_path + "tmp_" + output_point_cloud_file_name;

		outputFilePoints.open(outputFileNamePointsTmp);
		printf("OUT: Created SaveOutputWrapperRGB (PLY)\n");
	}

	virtual ~SaveOutputWrapperRGB()
	{
		if (outputFilePoints.is_open())
		{
			outputFilePoints.close();
		}
		printf("OUT: Destroyed SaveOutputWrapperRGB\n");
	}

	virtual void publishGraph(
		const std::map<uint64_t, Eigen::Vector2i,
		std::less<uint64_t>,
		Eigen::aligned_allocator<std::pair<const uint64_t, Eigen::Vector2i>>> &connectivity) override
	{
		printf("OUT: got graph with %d edges\n", (int)connectivity.size());
	}

	virtual void publishKeyframes(std::vector<FrameHessian*> &frames, bool final, CalibHessian* HCalib) override
	{
		float fx, fy, cx, cy;
		float fxi, fyi;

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

					// Marginalized points only
					auto const& points = f->pointHessiansMarginalized;

					for (auto const* p : points)
					{
						float depth = 1.0f / p->idepth;

						float x = (p->u - cx) * depth * fxi;
						float y = (p->v - cy) * depth * fyi;
						float z = depth;

						Eigen::Vector4d camPoint(x, y, z, 1.f);
						Eigen::Vector3d worldPoint = m * camPoint;

						unsigned char r = p->colorRGB[4](2);
						unsigned char g = p->colorRGB[4](1);
						unsigned char b = p->colorRGB[4](0);

						if (outputFilePoints.is_open())
						{
							outputFilePoints
								<< worldPoint[0] << " "
								<< worldPoint[1] << " "
								<< worldPoint[2] << " "
								<< (int)r << " "
								<< (int)g << " "
								<< (int)b << "\n";

							nbPoints++;
						}
					}
				}
			}
		}

		if(needReset) reset_internal();
	}

	virtual void publishCamPose(FrameShell* frame, CalibHessian* HCalib) override {}
	virtual void pushLiveFrame(FrameHessian* image, float*, float*, float*, float*) override {}
	virtual void boundingValuesDepth(Eigen::Vector3f*, float*, float*) override {}
	virtual bool depthValueIsOutlier(Eigen::Vector3f*, int) override { return false; }
	virtual void pushDepthImage(MinimalImageB3*) override {}
	virtual bool needPushDepthImage() override { return false; }
	virtual void pushDepthImageFloat(MinimalImageF*, FrameHessian*) override {}
	virtual void loadAnimation(std::string) override {}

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

		printf("PLY RGB point cloud written to \"%s\".\n", outputFileNamePoints.c_str());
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
