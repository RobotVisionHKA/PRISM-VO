/**
* @brief Definition of the camera models.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file Undistort.cpp
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#include <sstream>
#include <fstream>
#include <iostream>
#include <vector>
#include <cmath>

#include <Eigen/Core>
#include <iterator>
#include "util/settings.h"
#include "util/globalFuncs.h"
#include "IOWrapper/ImageDisplay.h"
#include "IOWrapper/ImageRW.h"
#include "util/Undistort.h"

namespace prism_vo
{

PhotometricUndistorter::PhotometricUndistorter(
		std::string file,
		std::string noiseImage,
		std::string vignetteImage,
		int w_, int h_)
{
	valid=false;
	vignetteMap=0;
	vignetteMapInv=0;
	w = w_;
	h = h_;
	output = new ImageAndExposure(w,h);
	if(file=="" || vignetteImage=="")
	{
		printf("NO PHOTOMETRIC Calibration!\n");
	}

	// Read G
	std::ifstream f(file.c_str());
	printf("Reading Photometric Calibration from file %s\n",file.c_str());
	if (!f.good())
	{
		printf("PhotometricUndistorter: Could not open file!\n");
		return;
	}

	{
		std::string line;
		std::getline( f, line );
		std::istringstream l1i( line );
		std::vector<float> Gvec = std::vector<float>( std::istream_iterator<float>(l1i), std::istream_iterator<float>() );

		GDepth = Gvec.size();

		if(GDepth < 256)
		{
			printf("PhotometricUndistorter: invalid format! got %d entries in first line, expected at least 256!\n",(int)Gvec.size());
			return;
		}

		for(int i=0;i<GDepth;i++) G[i] = Gvec[i];

		for(int i=0;i<GDepth-1;i++)
		{
			if(G[i+1] <= G[i])
			{
				printf("PhotometricUndistorter: G invalid! it has to be strictly increasing, but it isnt!\n");
				return;
			}
		}

		float min=G[0];
		float max=G[GDepth-1];
		for(int i=0;i<GDepth;i++) G[i] = 255.0 * (G[i] - min) / (max-min);			// make it to 0..255 => 0..255.
	}

	if(setting_photometricCalibration==0)
	{
		for(int i=0;i<GDepth;i++) G[i]=255.0f*i/(float)(GDepth-1);
	}

	printf("Reading Vignette Image from %s\n",vignetteImage.c_str());
	MinimalImage<unsigned short>* vm16 = IOWrap::readImageBW_16U(vignetteImage.c_str());
	MinimalImageB* vm8 = IOWrap::readImageBW_8U(vignetteImage.c_str());
	vignetteMap = new float[w*h];
	vignetteMapInv = new float[w*h];

	if(vm16 != 0)
	{
		if(vm16->w != w ||vm16->h != h)
		{
			printf("PhotometricUndistorter: Invalid vignette image size! got %d x %d, expected %d x %d\n",
					vm16->w, vm16->h, w, h);
			if(vm16!=0) delete vm16;
			if(vm8!=0) delete vm8;
			return;
		}

		float maxV=0;
		for(int i=0;i<w*h;i++)
			if(vm16->at(i) > maxV) maxV = vm16->at(i);

		// Vignette between 0 and 1
		for(int i=0;i<w*h;i++)
			vignetteMap[i] = vm16->at(i) / maxV;
	}
	else if(vm8 != 0)
	{
		if(vm8->w != w ||vm8->h != h)
		{
			printf("PhotometricUndistorter: Invalid vignette image size! got %d x %d, expected %d x %d\n",
					vm8->w, vm8->h, w, h);
			if(vm16!=0) delete vm16;
			if(vm8!=0) delete vm8;
			return;
		}

		float maxV=0;
		for(int i=0;i<w*h;i++)
			if(vm8->at(i) > maxV) maxV = vm8->at(i);

		// Vignette between 0 and 1
		for(int i=0;i<w*h;i++)
			vignetteMap[i] = vm8->at(i) / maxV;
	}
	else
	{
		printf("PhotometricUndistorter: Invalid vignette image\n");
		if(vm16!=0) delete vm16;
		if(vm8!=0) delete vm8;
		return;
	}

	if(vm16!=0) delete vm16;
	if(vm8!=0) delete vm8;

	for(int i=0;i<w*h;i++)
		vignetteMapInv[i] = 1.0f / vignetteMap[i];

	printf("Successfully read photometric calibration!\n");
	valid = true;
}


PhotometricUndistorter::~PhotometricUndistorter()
{
	if(vignetteMap != 0) delete[] vignetteMap;
	if(vignetteMapInv != 0) delete[] vignetteMapInv;
	delete output;
}


void PhotometricUndistorter::unMapFloatImage(float* image)
{
	int wh=w*h;
	for(int i=0;i<wh;i++)
	{
		float BinvC;
		float color = image[i];

		if(color < 1e-3)
			BinvC=0.0f;
        else if(color > GDepth-1.01f)
            BinvC=GDepth-1.1;
		else
		{
			int c = color;
			float a = color-c;
			BinvC=G[c]*(1-a) + G[c+1]*a;
		}

		float val = BinvC;
		if(val < 0) val = 0;
		image[i] = val;
	}
}


template<typename T, typename U, typename V>
void PhotometricUndistorter::processFrame(T* image_in, U* image_in_depth, V* image_in_depth_variance, float exposure_time, float factor)
{
	int wh=w*h;
    float* data = output->image;
    float* dataDepth = output->imageDepth;
    float* dataDepthVariance = output->imageDepthVariance;
	assert(output->w == w && output->h == h);
	assert(data != 0);

	if(!valid || exposure_time <= 0 || setting_photometricCalibration==0) // Disable full photometric calibration
	{
		for(int i=0; i<wh;i++)
		{
			data[i] = factor*image_in[i];
			if(useDepthData) dataDepth[i] = image_in_depth[i];
			if(useDepthVarianceData) dataDepthVariance[i] = image_in_depth_variance[i];
		}
		output->exposure_time = exposure_time;
		output->timestamp = 0;
	}
	else
	{
		for(int i=0; i<wh;i++)
		{
			data[i] = G[image_in[i]];
			if(useDepthData) dataDepth[i] = image_in_depth[i];
			if(useDepthVarianceData) dataDepthVariance[i] = image_in_depth_variance[i];
		}

		if(setting_photometricCalibration==2)
		{
			for(int i=0; i<wh;i++)
				data[i] *= vignetteMapInv[i];
		}

		output->exposure_time = exposure_time;
		output->timestamp = 0;
	}

	if(!setting_useExposure)
		output->exposure_time = 1;

}
template void PhotometricUndistorter::processFrame<unsigned char, unsigned char, unsigned char>(unsigned char* image_in, unsigned char* image_in_depth, unsigned char* image_in_depth_variance, float exposure_time, float factor);
template void PhotometricUndistorter::processFrame<unsigned short, unsigned short, unsigned short>(unsigned short* image_in, unsigned short* image_in_depth, unsigned short* image_in_depth_variance, float exposure_time, float factor);
template void PhotometricUndistorter::processFrame<unsigned char, unsigned short, unsigned short>(unsigned char* image_in, unsigned short* image_in_depth, unsigned short* image_in_depth_variance, float exposure_time, float factor);


Undistort::~Undistort()
{
	if(remapX != 0) delete[] remapX;
	if(remapY != 0) delete[] remapY;
}

// Reads values from the camera's calibration file and calculates coordinates to correct distortion according to the model used.
Undistort* Undistort::getUndistorterForFile(std::string configFilename, std::string gammaFilename, std::string vignetteFilename)
{
	printf("Reading Calibration from file %s",configFilename.c_str());

	std::ifstream f(configFilename.c_str());
	if (!f.good())
	{
		f.close();
		printf(" ... not found. Cannot operate without calibration, shutting down.\n");
		f.close();
		return 0;
	}

	printf(" ... found!\n");
	std::string l1;
	std::getline(f,l1);
	f.close();

	float ic[10];

	Undistort* u;

	// For backwards-compatibility: Use Plenoptic model for 10 parameters
	if(std::sscanf(l1.c_str(), "%f %f %f %f %f %f %f %f %f %f",
			&ic[0], &ic[1], &ic[2], &ic[3],
			&ic[4], &ic[5], &ic[6], &ic[7], &ic[8], &ic[9]) == 10)
	{
		printf("found Plenoptic camera model, building rectifier.\n");
		u = new UndistortPlenoptic(configFilename.c_str(), true);
		if(!u->isValid()) {delete u; return 0; }
	}

    // For backwards-compatibility: Use RadTan model for 8 parameters
	else if(std::sscanf(l1.c_str(), "%f %f %f %f %f %f %f %f",
			&ic[0], &ic[1], &ic[2], &ic[3],
			&ic[4], &ic[5], &ic[6], &ic[7]) == 8)
	{
		printf("found RadTan (OpenCV) camera model, building rectifier.\n");
		u = new UndistortRadTan(configFilename.c_str(), true);
		if(!u->isValid()) {delete u; return 0; }
	}

	// For backwards-compatibility: Use Pinhole / FoV model for 5 parameter
	else if(std::sscanf(l1.c_str(), "%f %f %f %f %f",
			&ic[0], &ic[1], &ic[2], &ic[3], &ic[4]) == 5)
	{
		if(ic[4]==0)
		{
			printf("found PINHOLE camera model, building rectifier.\n");
			u = new UndistortPinhole(configFilename.c_str(), true);
			if(!u->isValid()) {delete u; return 0; }
		}
		else
		{
			printf("found ATAN camera model, building rectifier.\n");
			u = new UndistortFOV(configFilename.c_str(), true);
			if(!u->isValid()) {delete u; return 0; }
		}
	}


	// Clean model selection implementation
	else if(std::sscanf(l1.c_str(), "KannalaBrandt %f %f %f %f %f %f %f %f",
			&ic[0], &ic[1], &ic[2], &ic[3],
			&ic[4], &ic[5], &ic[6], &ic[7]) == 8)
	{
		u = new UndistortKB(configFilename.c_str(), false);
		if(!u->isValid()) {delete u; return 0; }
	}

	else if(std::sscanf(l1.c_str(), "RadTan %f %f %f %f %f %f %f %f",
			&ic[0], &ic[1], &ic[2], &ic[3],
			&ic[4], &ic[5], &ic[6], &ic[7]) == 8)
	{
		u = new UndistortRadTan(configFilename.c_str(), false);
		if(!u->isValid()) {delete u; return 0; }
	}

	else if(std::sscanf(l1.c_str(), "EquiDistant %f %f %f %f %f %f %f %f",
			&ic[0], &ic[1], &ic[2], &ic[3],
			&ic[4], &ic[5], &ic[6], &ic[7]) == 8)
	{
		u = new UndistortEquidistant(configFilename.c_str(), false);
		if(!u->isValid()) {delete u; return 0; }
	}

	else if(std::sscanf(l1.c_str(), "FOV %f %f %f %f %f",
			&ic[0], &ic[1], &ic[2], &ic[3],
			&ic[4]) == 5)
	{
		u = new UndistortFOV(configFilename.c_str(), false);
		if(!u->isValid()) {delete u; return 0; }
	}

	else if(std::sscanf(l1.c_str(), "Pinhole %f %f %f %f %f",
			&ic[0], &ic[1], &ic[2], &ic[3],
			&ic[4]) == 5)
	{
		u = new UndistortPinhole(configFilename.c_str(), false);
		if(!u->isValid()) {delete u; return 0; }
	}

	else if(std::sscanf(l1.c_str(), "Plenoptic %f %f %f %f %f %f %f %f %f %f",
			&ic[0], &ic[1], &ic[2], &ic[3],
			&ic[4], &ic[5], &ic[6], &ic[7], &ic[8], &ic[9]) == 10)
	{
		u = new UndistortPlenoptic(configFilename.c_str(), false);
		if(!u->isValid()) {delete u; return 0; }
	}

	else
	{
		printf("could not read calib file! exit.");
		exit(1);
	}

	u->loadPhotometricCalibration(
				gammaFilename,
				"",
				vignetteFilename);

	return u;
}


void Undistort::loadPhotometricCalibration(std::string file, std::string noiseImage, std::string vignetteImage)
{
	photometricUndist = new PhotometricUndistorter(file, noiseImage, vignetteImage,getOriginalSize()[0], getOriginalSize()[1]);
}


template<typename T, typename U, typename V, typename W>
ImageAndExposure* Undistort::undistort(const MinimalImage<T>* image_raw, const MinimalImage<U>* image_raw_depth, const MinimalImage<V>* image_raw_depth_variance, const MinimalImage<W>* image_raw_RGB, float exposure, double timestamp, float factor) const
{
	// Check color image size
	if(image_raw->w != wOrg || image_raw->h != hOrg)
	{
		printf("Undistort::undistort: wrong image size (%d %d instead of %d %d) \n", image_raw->w, image_raw->h, wOrg, hOrg);
		exit(1);
	}

	// Check depth image size
	if(useDepthData && (image_raw_depth->w != wOrg || image_raw_depth->h != hOrg))
	{
		printf("Undistort::undistort: wrong depth image size (%d %d instead of %d %d) \n", image_raw_depth->w, image_raw_depth->h, w, h);
		exit(1);
	}

	// Check depth variance image size
	if(useDepthVarianceData && (image_raw_depth_variance->w != wOrg || image_raw_depth_variance->h != hOrg))
	{
		printf("Undistort::undistort: wrong depth variance image size (%d %d instead of %d %d) \n", image_raw_depth_variance->w, image_raw_depth_variance->h, w, h);
		exit(1);
	}

	if(useDepthData && useDepthVarianceData) photometricUndist->processFrame<T, U, V>(image_raw->data, image_raw_depth->data, image_raw_depth_variance->data, exposure, factor);
	else if(useDepthData) photometricUndist->processFrame<T, U, V>(image_raw->data, image_raw_depth->data, nullptr, exposure, factor);
	else photometricUndist->processFrame<T, U, V>(image_raw->data, nullptr, nullptr, exposure, factor);
	ImageAndExposure* result = new ImageAndExposure(w, h, timestamp);
	photometricUndist->output->copyMetaTo(*result);

	// Adding noise to the image is enabled for test purposes only
	if (!passthrough)
	{
		float* out_data = result->image;
		float* in_data = photometricUndist->output->image;

		float* out_data_depth = result->imageDepth;
		float* in_data_depth = photometricUndist->output->imageDepth;

		float* out_data_depth_variance = result->imageDepthVariance;
		float* in_data_depth_variance = photometricUndist->output->imageDepthVariance;

		float* noiseMapX=0;
		float* noiseMapY=0;
		if(benchmark_varNoise>0)
		{
			int numnoise=(benchmark_noiseGridsize+8)*(benchmark_noiseGridsize+8);
			noiseMapX=new float[numnoise];
			noiseMapY=new float[numnoise];
			memset(noiseMapX,0,sizeof(float)*numnoise);
			memset(noiseMapY,0,sizeof(float)*numnoise);

			for(int i=0;i<numnoise;i++)
			{
				noiseMapX[i] =  2*benchmark_varNoise * (rand()/(float)RAND_MAX - 0.5f);
				noiseMapY[i] =  2*benchmark_varNoise * (rand()/(float)RAND_MAX - 0.5f);
			}
		}

		Vec3b* out_data_RGB = nullptr;
		const Vec3b* in_data_RGB = nullptr;
		if(image_raw_RGB != nullptr)
		{
			out_data_RGB = result->imageRGB;
			in_data_RGB = image_raw_RGB->data;
		}

		for(int idx = w*h-1;idx>=0;idx--)
		{
			// Get interp. values
			float xx = remapX[idx];
			float yy = remapY[idx];

			if(benchmark_varNoise>0)
			{
				float deltax = getInterpolatedElement11BiCub(noiseMapX, 4+(xx/(float)wOrg)*benchmark_noiseGridsize, 4+(yy/(float)hOrg)*benchmark_noiseGridsize, benchmark_noiseGridsize+8 );
				float deltay = getInterpolatedElement11BiCub(noiseMapY, 4+(xx/(float)wOrg)*benchmark_noiseGridsize, 4+(yy/(float)hOrg)*benchmark_noiseGridsize, benchmark_noiseGridsize+8 );
				float x = idx%w + deltax;
				float y = idx/w + deltay;
				if(x < 0.01) x = 0.01;
				if(y < 0.01) y = 0.01;
				if(x > w-1.01) x = w-1.01;
				if(y > h-1.01) y = h-1.01;

				xx = getInterpolatedElement(remapX, x, y, w);
				yy = getInterpolatedElement(remapY, x, y, w);
			}

			if(xx<0)
			{
				out_data[idx] = 0;
				if(useDepthData) out_data_depth[idx] = 0;
				if(useDepthVarianceData) out_data_depth_variance[idx] = 0;
				if(out_data_RGB) out_data_RGB[idx] = Vec3b(0,0,0);
			}
			else
			{
				// Get integer and rational parts
				int xxi = xx;
				int yyi = yy;
				xx -= xxi;
				yy -= yyi;
				float xxyy = xx*yy;

				// Get array base pointer
				const float* src = in_data + xxi + yyi * wOrg;

				// Interpolate (bilinear)
				out_data[idx] =  xxyy * src[1+wOrg]
									+ (yy-xxyy) * src[wOrg]
									+ (xx-xxyy) * src[1]
									+ (1-xx-yy+xxyy) * src[0];

				if(useDepthData)
				{
					const float* src_depth = in_data_depth + xxi + yyi * wOrg;
					out_data_depth[idx] =  xxyy * src_depth[1+wOrg]
									+ (yy-xxyy) * src_depth[wOrg]
									+ (xx-xxyy) * src_depth[1]
									+ (1-xx-yy+xxyy) * src_depth[0];
				}

				if(useDepthVarianceData)
				{
					const float* src_depth_variance = in_data_depth_variance + xxi + yyi * wOrg;
					out_data_depth_variance[idx] =  xxyy * src_depth_variance[1+wOrg]
									+ (yy-xxyy) * src_depth_variance[wOrg]
									+ (xx-xxyy) * src_depth_variance[1]
									+ (1-xx-yy+xxyy) * src_depth_variance[0];
				}

				if(out_data_RGB)
				{
					const Vec3b* src_RGB = in_data_RGB + xxi + yyi * wOrg;
					Vec3b c00 = src_RGB[0];
					Vec3b c10 = src_RGB[1];
					Vec3b c01 = src_RGB[wOrg];
					Vec3b c11 = src_RGB[wOrg+1];
					Vec3b out_pixel;
					for(int ch=0; ch<3; ch++)
					{
						out_pixel[ch] = xxyy * c11[ch] + (yy-xxyy) * c01[ch] + (xx-xxyy) * c10[ch] + (1-xx-yy+xxyy) * c00[ch];
					}
					out_data_RGB[idx] = out_pixel;
				}
			}
		}

		if(benchmark_varNoise>0)
		{
			delete[] noiseMapX;
			delete[] noiseMapY;
		}

	}
	else
	{
		memcpy(result->image, photometricUndist->output->image, sizeof(float)*w*h);
		if(useDepthData) memcpy(result->imageDepth, photometricUndist->output->imageDepth, sizeof(float)*w*h);
		if(useDepthVarianceData) memcpy(result->imageDepthVariance, photometricUndist->output->imageDepthVariance, sizeof(float)*w*h);
		if(image_raw_RGB != nullptr && result->imageRGB != nullptr) memcpy(result->imageRGB, image_raw_RGB->data, sizeof(Vec3b) * w * h);
	}

	applyBlurNoise(result->image);
	if(useDepthData)
	{
		applyBlurNoise(result->imageDepth);
		convertDepth(result->imageDepth);
	}
	if(useDepthVarianceData) applyBlurNoise(result->imageDepthVariance);

	if (settings_extendDepthMap) extendDepthMap(result->imageDepth, result->imageDepthVariance, settings_extendDepthMapRadius);
	return result;
}
template ImageAndExposure* Undistort::undistort<unsigned char, unsigned char, unsigned char, Vec3b>(const MinimalImage<unsigned char>* image_raw, const MinimalImage<unsigned char>* image_raw_depth, const MinimalImage<unsigned char>* image_raw_depth_variance, const MinimalImage<Vec3b>* image_raw_RGB, float exposure, double timestamp, float factor) const;
template ImageAndExposure* Undistort::undistort<unsigned short, unsigned short, unsigned short, Vec3b>(const MinimalImage<unsigned short>* image_raw, const MinimalImage<unsigned short>* image_raw_depth, const MinimalImage<unsigned short>* image_raw_depth_variance, const MinimalImage<Vec3b>* image_raw_RGB, float exposure, double timestamp, float factor) const;
template ImageAndExposure* Undistort::undistort<unsigned char, unsigned short, unsigned short, Vec3b>(const MinimalImage<unsigned char>* image_raw, const MinimalImage<unsigned short>* image_raw_depth, const MinimalImage<unsigned short>* image_raw_depth_variance, const MinimalImage<Vec3b>* image_raw_RGB, float exposure, double timestamp, float factor) const;


void Undistort::applyBlurNoise(float* img) const
{
	if(benchmark_varBlurNoise==0) return;

	int numnoise=(benchmark_noiseGridsize+8)*(benchmark_noiseGridsize+8);
	float* noiseMapX=new float[numnoise];
	float* noiseMapY=new float[numnoise];
	float* blutTmp=new float[w*h];

	if(benchmark_varBlurNoise>0)
	{
		for(int i=0;i<numnoise;i++)
		{
				noiseMapX[i] =  benchmark_varBlurNoise  * (rand()/(float)RAND_MAX);
				noiseMapY[i] =  benchmark_varBlurNoise  * (rand()/(float)RAND_MAX);
		}
	}

	float gaussMap[1000];
	for(int i=0;i<1000;i++)
		gaussMap[i] = expf((float)(-i*i/(100.0*100.0)));

	// x-blur
	for(int y=0;y<h;y++)
		for(int x=0;x<w;x++)
		{
			float xBlur = getInterpolatedElement11BiCub(noiseMapX,
					4+(x/(float)w)*benchmark_noiseGridsize,
					4+(y/(float)h)*benchmark_noiseGridsize,
					benchmark_noiseGridsize+8 );

			if(xBlur < 0.01) xBlur=0.01;

			int kernelSize = 1 + (int)(1.0f+xBlur*1.5);
			float sumW=0;
			float sumCW=0;
			for(int dx=0; dx <= kernelSize; dx++)
			{
				int gmid = 100.0f*dx/xBlur + 0.5f;
				if(gmid > 900 ) gmid = 900;
				float gw = gaussMap[gmid];

				if(x+dx>0 && x+dx<w)
				{
					sumW += gw;
					sumCW += gw * img[x+dx+y*this->w];
				}

				if(x-dx>0 && x-dx<w && dx!=0)
				{
					sumW += gw;
					sumCW += gw * img[x-dx+y*this->w];
				}
			}

			blutTmp[x+y*this->w] = sumCW / sumW;
		}

	// y-blur
	for(int x=0;x<w;x++)
		for(int y=0;y<h;y++)
		{
			float yBlur = getInterpolatedElement11BiCub(noiseMapY,
					4+(x/(float)w)*benchmark_noiseGridsize,
					4+(y/(float)h)*benchmark_noiseGridsize,
					benchmark_noiseGridsize+8 );

			if(yBlur < 0.01) yBlur=0.01;

			int kernelSize = 1 + (int)(0.9f+yBlur*2.5);
			float sumW=0;
			float sumCW=0;
			for(int dy=0; dy <= kernelSize; dy++)
			{
				int gmid = 100.0f*dy/yBlur + 0.5f;
				if(gmid > 900 ) gmid = 900;
				float gw = gaussMap[gmid];

				if(y+dy>0 && y+dy<h)
				{
					sumW += gw;
					sumCW += gw * blutTmp[x+(y+dy)*this->w];
				}

				if(y-dy>0 && y-dy<h && dy!=0)
				{
					sumW += gw;
					sumCW += gw * blutTmp[x+(y-dy)*this->w];
				}
			}
			img[x+y*this->w] = sumCW / sumW;
		}

	delete[] noiseMapX;
	delete[] noiseMapY;
}


void Undistort::makeOptimalK_crop()
{
	printf("finding CROP optimal new model!\n");
	K.setIdentity();

	// 1. stretch the center lines as far as possible, to get initial coarse quess
	float* tgX = new float[100000];
	float* tgY = new float[100000];
	float minX = 0;
	float maxX = 0;
	float minY = 0;
	float maxY = 0;

	for(int x=0; x<100000;x++)
	{tgX[x] = (x-50000.0f) / 10000.0f; tgY[x] = 0;}
	distortCoordinates(tgX, tgY,tgX, tgY,100000);
	for(int x=0; x<100000;x++)
	{
		if(tgX[x] > 0 && tgX[x] < wOrg-1)
		{
			if(minX==0) minX = (x-50000.0f) / 10000.0f;
			maxX = (x-50000.0f) / 10000.0f;
		}
	}
	for(int y=0; y<100000;y++)
	{tgY[y] = (y-50000.0f) / 10000.0f; tgX[y] = 0;}
	distortCoordinates(tgX, tgY,tgX, tgY,100000);
	for(int y=0; y<100000;y++)
	{
		if(tgY[y] > 0 && tgY[y] < hOrg-1)
		{
			if(minY==0) minY = (y-50000.0f) / 10000.0f;
			maxY = (y-50000.0f) / 10000.0f;
		}
	}
	delete[] tgX;
	delete[] tgY;

	minX *= 1.01;
	maxX *= 1.01;
	minY *= 1.01;
	maxY *= 1.01;

	printf("initial range: x: %.4f - %.4f; y: %.4f - %.4f!\n", minX, maxX, minY, maxY);

	// 2. while there are invalid pixels at the border: shrink square at the side that has invalid pixels, if several to choose from, shrink the wider dimension
	bool oobLeft=true, oobRight=true, oobTop=true, oobBottom=true;
	int iteration=0;
	while(oobLeft || oobRight || oobTop || oobBottom)
	{
		oobLeft=oobRight=oobTop=oobBottom=false;
		for(int y=0;y<h;y++)
		{
			remapX[y*2] = minX;
			remapX[y*2+1] = maxX;
			remapY[y*2] = remapY[y*2+1] = minY + (maxY-minY) * (float)y / ((float)h-1.0f);
		}
		distortCoordinates(remapX, remapY,remapX, remapY,2*h);
		for(int y=0;y<h;y++)
		{
			if(!(remapX[2*y] > 0 && remapX[2*y] < wOrg-1))
				oobLeft = true;
			if(!(remapX[2*y+1] > 0 && remapX[2*y+1] < wOrg-1))
				oobRight = true;
		}

		for(int x=0;x<w;x++)
		{
			remapY[x*2] = minY;
			remapY[x*2+1] = maxY;
			remapX[x*2] = remapX[x*2+1] = minX + (maxX-minX) * (float)x / ((float)w-1.0f);
		}
		distortCoordinates(remapX, remapY,remapX, remapY,2*w);

		for(int x=0;x<w;x++)
		{
			if(!(remapY[2*x] > 0 && remapY[2*x] < hOrg-1))
				oobTop = true;
			if(!(remapY[2*x+1] > 0 && remapY[2*x+1] < hOrg-1))
				oobBottom = true;
		}

		if((oobLeft || oobRight) && (oobTop || oobBottom))
		{
			if((maxX-minX) > (maxY-minY))
				oobBottom = oobTop = false;	// only shrink left/right
			else
				oobLeft = oobRight = false; // only shrink top/bottom
		}

		if(oobLeft) minX *= 0.995;
		if(oobRight) maxX *= 0.995;
		if(oobTop) minY *= 0.995;
		if(oobBottom) maxY *= 0.995;

		iteration++;

		printf("iteration %05d: range: x: %.4f - %.4f; y: %.4f - %.4f!\n", iteration,  minX, maxX, minY, maxY);
		if(iteration > 500)
		{
			printf("FAILED TO COMPUTE GOOD CAMERA MATRIX - SOMETHING IS SERIOUSLY WRONG. ABORTING \n");
			exit(1);
		}
	}

	K(0,0) = ((float)w-1.0f)/(maxX-minX);
	K(1,1) = ((float)h-1.0f)/(maxY-minY);
	K(0,2) = -minX*K(0,0);
	K(1,2) = -minY*K(1,1);
}


void Undistort::makeOptimalK_full()
{
	assert(false);
}


// Reads camera calibration data calculates the association of coordinates to rectify image distortion
void Undistort::readFromFile(const char* configFileName, int nPars, std::string prefix)
{
	photometricUndist=0;
	valid = false;
	passthrough=false;
	remapX = 0;
	remapY = 0;
	
	float outputCalibration[5];

	parsOrg = VecX(nPars);

	// Read parameters
	std::ifstream infile(configFileName);
	assert(infile.good());

	std::string l1,l2,l3,l4;

	std::getline(infile,l1);
	std::getline(infile,l2);
	std::getline(infile,l3);
	std::getline(infile,l4);

	// l1 & l2
	if(nPars == 5) // Fov model
	{
		char buf[1000];
		snprintf(buf, 1000, "%s%%lf %%lf %%lf %%lf %%lf", prefix.c_str());

		if(std::sscanf(l1.c_str(), buf, &parsOrg[0], &parsOrg[1], &parsOrg[2], &parsOrg[3], &parsOrg[4]) == 5 &&
				std::sscanf(l2.c_str(), "%d %d", &wOrg, &hOrg) == 2)
		{
			printf("Input resolution: %d %d\n",wOrg, hOrg);
			printf("In: %f %f %f %f %f\n",
					parsOrg[0], parsOrg[1], parsOrg[2], parsOrg[3], parsOrg[4]);
		}
		else
		{
			printf("Failed to read camera calibration (invalid format?)\nCalibration file: %s\n", configFileName);
			infile.close();
			return;
		}
	}
	else if(nPars == 8) // KB, equi & radtan model
	{
		char buf[1000];
		snprintf(buf, 1000, "%s%%lf %%lf %%lf %%lf %%lf %%lf %%lf %%lf %%lf %%lf", prefix.c_str());

		if(std::sscanf(l1.c_str(), buf,
				&parsOrg[0], &parsOrg[1], &parsOrg[2], &parsOrg[3], &parsOrg[4],
				&parsOrg[5], &parsOrg[6], &parsOrg[7]) == 8 &&
				std::sscanf(l2.c_str(), "%d %d", &wOrg, &hOrg) == 2)
		{
			printf("Input resolution: %d %d\n",wOrg, hOrg);
			printf("In: %s%f %f %f %f %f %f %f %f\n",
					prefix.c_str(),
					parsOrg[0], parsOrg[1], parsOrg[2], parsOrg[3], parsOrg[4], parsOrg[5], parsOrg[6], parsOrg[7]);
		}
		else
		{
			printf("Failed to read camera calibration (invalid format?)\nCalibration file: %s\n", configFileName);
			infile.close();
			return;
		}
	}
	else if(nPars == 10) // Plenoptic model
	{
		char buf[1000];
		snprintf(buf, 1000, "%s%%lf %%lf %%lf %%lf %%lf %%lf %%lf %%lf %%lf %%lf %%lf %%lf", prefix.c_str());

		if(std::sscanf(l1.c_str(), buf,
				&parsOrg[0], &parsOrg[1], &parsOrg[2], &parsOrg[3], &parsOrg[4],
				&parsOrg[5], &parsOrg[6], &parsOrg[7], &parsOrg[8], &parsOrg[9]) == 10 &&
				std::sscanf(l2.c_str(), "%d %d", &wOrg, &hOrg) == 2)
		{
			printf("Input resolution: %d %d\n",wOrg, hOrg);
			printf("In: %s%f %f %f %f %f %f %f %f %f %f\n",
					prefix.c_str(),
					parsOrg[0], parsOrg[1], parsOrg[2], parsOrg[3], parsOrg[4], parsOrg[5], parsOrg[6], parsOrg[7], parsOrg[8], parsOrg[9]);
		}
		else
		{
			printf("Failed to read camera calibration (invalid format?)\nCalibration file: %s\n", configFileName);
			infile.close();
			return;
		}
	}
	else
	{
		printf("called with invalid number of parameters.... forgot to implement me?\n");
		infile.close();
		return;
	}

	if(parsOrg[2] < 1 && parsOrg[3] < 1)
	{
		printf("\n\nFound fx=%f, fy=%f, cx=%f, cy=%f.\n I'm assuming this is the \"relative\" calibration file format,"
				"and will rescale this by image width / height to fx=%f, fy=%f, cx=%f, cy=%f.\n\n",
				parsOrg[0], parsOrg[1], parsOrg[2], parsOrg[3],
				parsOrg[0] * wOrg, parsOrg[1] * hOrg, parsOrg[2] * wOrg - 0.5, parsOrg[3] * hOrg - 0.5 );

		// Rescale and substract 0.5 offset
		// The 0.5 is because I'm assuming the calibration is given such that the pixel at (0,0)
		// contains the integral over intensity over [0,0]-[1,1], whereas I assume the pixel (0,0)
		// to contain a sample of the intensity ot [0,0], which is best approximated by the integral over
		// [-0.5,-0.5]-[0.5,0.5]. Thus, the shift by -0.5
		parsOrg[0] = parsOrg[0] * wOrg;
		parsOrg[1] = parsOrg[1] * hOrg;
		parsOrg[2] = parsOrg[2] * wOrg - 0.5;
		parsOrg[3] = parsOrg[3] * hOrg - 0.5;
	}

	// l3
	if(l3 == "crop")
	{
		outputCalibration[0] = -1;
		printf("Out: Rectify Crop\n");
	}
	else if(l3 == "full")
	{
		outputCalibration[0] = -2;
		printf("Out: Rectify Full\n");
	}
	else if(l3 == "none")
	{
		outputCalibration[0] = -3;
		printf("Out: No Rectification\n");
	}
	else if(std::sscanf(l3.c_str(), "%f %f %f %f %f", &outputCalibration[0], &outputCalibration[1], &outputCalibration[2], &outputCalibration[3], &outputCalibration[4]) == 5)
	{
		printf("Out: %f %f %f %f %f\n",
				outputCalibration[0], outputCalibration[1], outputCalibration[2], outputCalibration[3], outputCalibration[4]);

	}
	else
	{
		printf("Out: Failed to Read Output pars... not rectifying.\n");
		infile.close();
		return;
	}

	// l4
	if(std::sscanf(l4.c_str(), "%d %d", &w, &h) == 2)
	{
		if(benchmarkSetting_width != 0)
		{
			w = benchmarkSetting_width;
			if(outputCalibration[0] == -3)
				outputCalibration[0] = -1;  // Crop instead of none, since probably resolution changed
		}
		if(benchmarkSetting_height != 0)
		{
			h = benchmarkSetting_height;
			if(outputCalibration[0] == -3)
				outputCalibration[0] = -1;  // Crop instead of none, since probably resolution changed
		}

		printf("Output resolution: %d %d\n",w, h);
	}
	else
	{
		printf("Out: Failed to Read Output resolution... not rectifying.\n");
		valid = false;
	}

	remapX = new float[w*h];
	remapY = new float[w*h];

	if(outputCalibration[0] == -1)
		makeOptimalK_crop();
	else if(outputCalibration[0] == -2)
		makeOptimalK_full();
	else if(outputCalibration[0] == -3)
	{
		if(w != wOrg || h != hOrg)
		{
			printf("ERROR: rectification mode none requires input and output dimensions to match!\n\n");
			exit(1);
		}
		K.setIdentity();
		K(0,0) = parsOrg[0];
		K(1,1) = parsOrg[1];
		K(0,2) = parsOrg[2];
		K(1,2) = parsOrg[3];
		passthrough = true;
	}
	else
	{

		if(outputCalibration[2] > 1 || outputCalibration[3] > 1)
		{
			printf("\n\n\nWARNING: given output calibration (%f %f %f %f) seems wrong. It needs to be relative to image width / height!\n\n\n",
					outputCalibration[0],outputCalibration[1],outputCalibration[2],outputCalibration[3]);
		}

		K.setIdentity();
		K(0,0) = outputCalibration[0] * w;
		K(1,1) = outputCalibration[1] * h;
		K(0,2) = outputCalibration[2] * w - 0.5;
		K(1,2) = outputCalibration[3] * h - 0.5;
	}

	if(benchmarkSetting_fxfyfac != 0)
	{
		K(0,0) = fmax(benchmarkSetting_fxfyfac, (float)K(0,0));
		K(1,1) = fmax(benchmarkSetting_fxfyfac, (float)K(1,1));
		passthrough = false; // Cannot pass through when fx / fy have been overwritten
	}

	for(int y=0;y<h;y++)
		for(int x=0;x<w;x++)
		{
			remapX[x+y*w] = x;
			remapY[x+y*w] = y;
		}

	distortCoordinates(remapX, remapY, remapX, remapY, h*w);	// Calculates the association of coordinates to rectify image distortion

	for(int y=0;y<h;y++)
		for(int x=0;x<w;x++)
		{
			// make rounding resistant.
			float ix = remapX[x+y*w];
			float iy = remapY[x+y*w];

			if(ix == 0) ix = 0.001;
			if(iy == 0) iy = 0.001;
			if(ix == wOrg-1) ix = wOrg-1.001;
			if(iy == hOrg-1) iy = hOrg-1.001;

			// Bilinear sampling reads (ix+1, iy+1): both must stay inside the
			// original image. (Upstream the pipeline tests it against wOrg here, which on a
			// non-square image lets the last row through -> reads one row past
			// the end of the buffer.)
			if(ix > 0 && iy > 0 && ix < wOrg-1 &&  iy < hOrg-1)
			{
				remapX[x+y*w] = ix;
				remapY[x+y*w] = iy;
			}
			else
			{
				remapX[x+y*w] = -1;
				remapY[x+y*w] = -1;
			}
		}

	valid = true;

	printf("\nRectified Camera Matrix:\n");
	std::cout << K << "\n\n";
}


UndistortFOV::UndistortFOV(const char* configFileName, bool noprefix)
{
	printf("Creating FOV undistorter\n");

	if(noprefix)
		readFromFile(configFileName, 5);
	else
		readFromFile(configFileName, 5, "FOV ");
}


UndistortFOV::~UndistortFOV()
{
}


void UndistortFOV::distortCoordinates(float* in_x, float* in_y, float* out_x, float* out_y, int n) const
{
	float dist = parsOrg[4];
	float d2t = 2.0f * tan(dist / 2.0f);

	// Current camera parameters
	float fx = parsOrg[0];
	float fy = parsOrg[1];
	float cx = parsOrg[2];
	float cy = parsOrg[3];

	float ofx = K(0,0);
	float ofy = K(1,1);
	float ocx = K(0,2);
	float ocy = K(1,2);

	for(int i=0;i<n;i++)
	{
		float x = in_x[i];
		float y = in_y[i];
		float ix = (x - ocx) / ofx;
		float iy = (y - ocy) / ofy;

		float r = sqrtf(ix*ix + iy*iy);
		float fac = (r==0 || dist==0) ? 1 : atanf(r * d2t)/(dist*r);

		ix = fx*fac*ix+cx;
		iy = fy*fac*iy+cy;

		out_x[i] = ix;
		out_y[i] = iy;
	}
}


UndistortRadTan::UndistortRadTan(const char* configFileName, bool noprefix)
{
	printf("Creating RadTan undistorter\n");

	if(noprefix)
		readFromFile(configFileName, 8);
	else
		readFromFile(configFileName, 8,"RadTan ");
}


UndistortRadTan::~UndistortRadTan()
{
}


void UndistortRadTan::distortCoordinates(float* in_x, float* in_y, float* out_x, float* out_y, int n) const
{
	// RADTAN
	float fx = parsOrg[0];
	float fy = parsOrg[1];
	float cx = parsOrg[2];
	float cy = parsOrg[3];
	float k1 = parsOrg[4];
	float k2 = parsOrg[5];
	float r1 = parsOrg[6];
	float r2 = parsOrg[7];

	float ofx = K(0,0);
	float ofy = K(1,1);
	float ocx = K(0,2);
	float ocy = K(1,2);

	for(int i=0;i<n;i++)
	{
		float x = in_x[i];
		float y = in_y[i];

		// RADTAN
		float ix = (x - ocx) / ofx;
		float iy = (y - ocy) / ofy;
		float mx2_u = ix * ix;
		float my2_u = iy * iy;
		float mxy_u = ix * iy;
		float rho2_u = mx2_u+my2_u;
		float rad_dist_u = k1 * rho2_u + k2 * rho2_u * rho2_u;
		float x_dist = ix + ix * rad_dist_u + 2.0 * r1 * mxy_u + r2 * (rho2_u + 2.0 * mx2_u);
		float y_dist = iy + iy * rad_dist_u + 2.0 * r2 * mxy_u + r1 * (rho2_u + 2.0 * my2_u);
		float ox = fx*x_dist+cx;
		float oy = fy*y_dist+cy;

		out_x[i] = ox;
		out_y[i] = oy;
	}
}


UndistortEquidistant::UndistortEquidistant(const char* configFileName, bool noprefix)
{
	printf("Creating Equidistant undistorter\n");

	if(noprefix)
		readFromFile(configFileName, 8);
	else
		readFromFile(configFileName, 8,"EquiDistant ");
}


UndistortEquidistant::~UndistortEquidistant()
{
}


void UndistortEquidistant::distortCoordinates(float* in_x, float* in_y, float* out_x, float* out_y, int n) const
{
	// EQUI
	float fx = parsOrg[0];
	float fy = parsOrg[1];
	float cx = parsOrg[2];
	float cy = parsOrg[3];
	float k1 = parsOrg[4];
	float k2 = parsOrg[5];
	float k3 = parsOrg[6];
	float k4 = parsOrg[7];

	float ofx = K(0,0);
	float ofy = K(1,1);
	float ocx = K(0,2);
	float ocy = K(1,2);

	for(int i=0;i<n;i++)
	{
		float x = in_x[i];
		float y = in_y[i];

		// EQUI
		float ix = (x - ocx) / ofx;
		float iy = (y - ocy) / ofy;
		float r = sqrt(ix * ix + iy * iy);
		float theta = atan(r);
		float theta2 = theta * theta;
		float theta4 = theta2 * theta2;
		float theta6 = theta4 * theta2;
		float theta8 = theta4 * theta4;
		float thetad = theta * (1 + k1 * theta2 + k2 * theta4 + k3 * theta6 + k4 * theta8);
		float scaling = (r > 1e-8) ? thetad / r : 1.0;
		float ox = fx*ix*scaling + cx;
		float oy = fy*iy*scaling + cy;

		out_x[i] = ox;
		out_y[i] = oy;
	}
}


UndistortKB::UndistortKB(const char* configFileName, bool noprefix)
{
	printf("Creating KannalaBrandt undistorter\n");

	if(noprefix)
		readFromFile(configFileName, 8);
	else
		readFromFile(configFileName, 8,"KannalaBrandt ");
}


UndistortKB::~UndistortKB()
{
}


void UndistortKB::distortCoordinates(float* in_x, float* in_y, float* out_x, float* out_y, int n) const
{
	const float fx = parsOrg[0];
	const float fy = parsOrg[1];
	const float cx = parsOrg[2];
	const float cy = parsOrg[3];
	const float k0 = parsOrg[4];
	const float k1 = parsOrg[5];
	const float k2 = parsOrg[6];
	const float k3 = parsOrg[7];

	const float ofx = K(0,0);
	const float ofy = K(1,1);
	const float ocx = K(0,2);
	const float ocy = K(1,2);


	for(int i=0;i<n;i++)
	{
		float x = in_x[i];
		float y = in_y[i];

		// RADTAN
		float ix = (x - ocx) / ofx;
		float iy = (y - ocy) / ofy;

		const float Xsq_plus_Ysq = ix*ix + iy*iy;
		const float sqrt_Xsq_Ysq = sqrtf(Xsq_plus_Ysq);
		const float theta = atan2f( sqrt_Xsq_Ysq, 1 );
		const float theta2 = theta*theta;
		const float theta3 = theta2*theta;
		const float theta5 = theta3*theta2;
		const float theta7 = theta5*theta2;
		const float theta9 = theta7*theta2;
		const float r = theta + k0*theta3 + k1*theta5 + k2*theta7 + k3*theta9;

		if(sqrt_Xsq_Ysq < 1e-6)
		{
			out_x[i] = fx * ix + cx;
			out_y[i] = fy * iy + cy;
		}
		else
		{
			out_x[i] = (r / sqrt_Xsq_Ysq) * fx * ix + cx;
			out_y[i] = (r / sqrt_Xsq_Ysq) * fy * iy + cy;
		}
	}
}


UndistortPinhole::UndistortPinhole(const char* configFileName, bool noprefix)
{
	if(noprefix)
		readFromFile(configFileName, 5);
	else
		readFromFile(configFileName, 5,"Pinhole ");

}


UndistortPinhole::~UndistortPinhole()
{
}


void UndistortPinhole::distortCoordinates(float* in_x, float* in_y, float* out_x, float* out_y, int n) const
{
	// Current camera parameters
	float fx = parsOrg[0];
	float fy = parsOrg[1];
	float cx = parsOrg[2];
	float cy = parsOrg[3];

	float ofx = K(0,0);
	float ofy = K(1,1);
	float ocx = K(0,2);
	float ocy = K(1,2);

	for(int i=0;i<n;i++)
	{
		float x = in_x[i];
		float y = in_y[i];
		float ix = (x - ocx) / ofx;
		float iy = (y - ocy) / ofy;
		ix = fx*ix+cx;
		iy = fy*iy+cy;
		out_x[i] = ix;
		out_y[i] = iy;
	}
}


UndistortPlenoptic::UndistortPlenoptic(const char* configFileName, bool noprefix)
{
	printf("Creating Plenoptic undistorter\n");

	if(noprefix)
		readFromFile(configFileName, 10);
	else
		readFromFile(configFileName, 10,"Plenoptic ");

	setParameters();
}


UndistortPlenoptic::~UndistortPlenoptic()
{
}


void UndistortPlenoptic::setParameters()
{
	float mm_to_m = 0.001;
	plenopticParameters.s_m = parsOrg[5] * mm_to_m;							// m
	plenopticParameters.sx_m = parsOrg[5] * mm_to_m;						// m
	plenopticParameters.sy_m = parsOrg[5] * mm_to_m;						// m
	plenopticParameters.f_pixel = parsOrg[0];								// pixel
	plenopticParameters.f_m = parsOrg[0] * plenopticParameters.s_m;			// m
	plenopticParameters.cx_pixel = parsOrg[1];								// pixel
	plenopticParameters.cx_m = parsOrg[1] * plenopticParameters.s_m;		// m
	plenopticParameters.cy_pixel = parsOrg[2];								// pixel
	plenopticParameters.cy_m = parsOrg[2] * plenopticParameters.s_m;		// m
	plenopticParameters.bL0_pixel = parsOrg[3];								// pixel
	plenopticParameters.bL0_m = parsOrg[3] * plenopticParameters.s_m;		// m
	plenopticParameters.B_pixel = parsOrg[4];								// pixel
	plenopticParameters.B_m = parsOrg[4] * plenopticParameters.s_m;			// m
}


void UndistortPlenoptic::distortCoordinates(float* in_x, float* in_y, float* out_x, float* out_y, int n) const
{
	// PLENOPTIC
	float f = parsOrg[0];
	float cx = parsOrg[1];
	float cy = parsOrg[2];
	float bL0 = parsOrg[3];
	float B = parsOrg[4];
	float s = parsOrg[5];
	float k1 = parsOrg[6];
	float k2 = parsOrg[7];
	float r1 = parsOrg[8];
	float r2 = parsOrg[9];

	float fx = f;
	float fy = f;

	float ofx = K(0,0);
	float ofy = K(1,1);
	float ocx = K(0,2);
	float ocy = K(1,2);

	for(int i=0;i<n;i++)
	{
		float x = in_x[i];
		float y = in_y[i];

		// PLENOPTIC
		float ix = (x - ocx) / ofx;
		float iy = (y - ocy) / ofy;
		float mx2_u = ix * ix;
		float my2_u = iy * iy;
		float mxy_u = ix * iy;
		float rho2_u = mx2_u+my2_u;
		float rad_dist_u = k1 * rho2_u + k2 * rho2_u * rho2_u;
		float x_dist = ix + ix * rad_dist_u + 2.0 * r1 * mxy_u + r2 * (rho2_u + 2.0 * mx2_u);
		float y_dist = iy + iy * rad_dist_u + 2.0 * r2 * mxy_u + r1 * (rho2_u + 2.0 * my2_u);
		float ox = fx*x_dist+cx;
		float oy = fy*y_dist+cy;

		out_x[i] = ox;
		out_y[i] = oy;
	}
}


void UndistortPlenoptic::convertDepth(float* image_depth) const
{
	for(int idx = w*h-1;idx>=0;idx--)
	{
		// Calculate inverse virtual depth
		float depth_map_val = image_depth[idx];
		float iv = 1.0 - depth_map_val / 65535.0;

		// Is a valid virtual depth value
		if(iv <= 0.5 && iv > 0.0)
		{
			// Calculate virtual depth
			float v = 1.0 / iv;

			// Calculate inverse metric depth
			float b = v * plenopticParameters.B_m;
			float bL = b + plenopticParameters.bL0_m;
			image_depth[idx] = 1.0 / plenopticParameters.f_m - 1.0 / bL;	// Inverse of metric depth
		}
		else
			image_depth[idx] = 0.0;

	}
}


void UndistortPlenoptic::extendDepthMap(float* image_depth, float* image_depth_variance, int radius) const
{
	if (radius <= 0)
		return;

	int width = w;
	int height = h;
	const int size = width * height;

	// Copy original depth map so we don't overwrite valid data during propagation
	std::vector<float> original_depth(image_depth, image_depth + size);
	std::vector<float> original_depth_variance(image_depth_variance, image_depth_variance + size);

	int r2 = radius * radius;

	for (int y = 0; y < height; ++y)
	{
		for (int x = 0; x < width; ++x)
		{
			int idx = y * width + x;

			// Skip already valid pixels
			if (original_depth[idx] > 0.0f)
				continue;

			float nearestDepth = 0.0f;
			float nearestDepthVariance = 0.0f;
			int minDist2 = r2 + 1;

			// Search neighborhood
			for (int dy = -radius; dy <= radius; ++dy)
			{
				int ny = y + dy;
				if (ny < 0 || ny >= height)
					continue;

				for (int dx = -radius; dx <= radius; ++dx)
				{
					int nx = x + dx;
					if (nx < 0 || nx >= width)
						continue;

					int dist2 = dx * dx + dy * dy;
					if (dist2 > r2)
						continue;

					int nidx = ny * width + nx;

					if (original_depth[nidx] > 0.0f && dist2 < minDist2)
					{
						minDist2 = dist2;
						nearestDepth = original_depth[nidx];
						nearestDepthVariance = original_depth_variance[nidx];
					}
				}
			}

			// Assign propagated depth if found
			if (nearestDepth > 0.0f)
			{
				image_depth[idx] = nearestDepth;
				image_depth_variance[idx] = nearestDepthVariance * settings_weightExtendedDepthVariance;
			}
		}
	}
}

}
