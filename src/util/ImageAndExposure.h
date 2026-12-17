/**
* @brief Declaration of the class ImageAndExposure.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file ImageAndExposure.h
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#pragma once

#include <cstring>
#include <iostream>
#include "util/MinimalImage.h"

namespace prism_vo
{

class ImageAndExposure
{
public:
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

	float* image;					// Irradiance. between 0 and 256
	float* imageDepth;				// Depth image
	float* imageDepthVariance;		// Depth variance image
	Vec3b* imageRGB;				// RGB image
	int w,h;						// Width and height
	double timestamp;
	float exposure_time;			// Exposure time in ms

	inline ImageAndExposure(int w_, int h_, double timestamp_=0) : w(w_), h(h_), timestamp(timestamp_)
	{
		image = new float[w*h];
		// Zeroed: without depth / variance / RGB input these arrays are never
		// written, but FrameHessian::makeImages reads them unconditionally.
		imageDepth = new float[w*h]();
		imageDepthVariance = new float[w*h]();
		imageRGB = new Vec3b[w*h];
		memset((void*)imageRGB, 0, sizeof(Vec3b) * w * h);
		exposure_time=1;
	}

	inline ~ImageAndExposure()
	{
		delete[] image;
		delete[] imageDepth;
		delete[] imageDepthVariance;
		delete[] imageRGB;
	}

	inline void copyMetaTo(ImageAndExposure &other)
	{
		other.exposure_time = exposure_time;
	}

	inline ImageAndExposure* getDeepCopy()
	{
		ImageAndExposure* img = new ImageAndExposure(w,h,timestamp);
		img->exposure_time = exposure_time;
		memcpy(img->image, image, w*h*sizeof(float));
		memcpy(img->imageDepth, imageDepth, w*h*sizeof(float));
		memcpy(img->imageDepthVariance, imageDepthVariance, w*h*sizeof(float));
		if(imageRGB)
		{
			img->imageRGB = new Vec3b[w*h];  // allocate new RGB image
			memcpy((void*)img->imageRGB, (void*)imageRGB, sizeof(Vec3b) * w * h);
		}
		return img;
	}
};

}
