/**
* @brief Declaration of the class ImageFolderReader.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file DatasetReader.h
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#pragma once

#include "util/settings.h"
#include "util/globalFuncs.h"
#include "util/globalCalib.h"

#include <sstream>
#include <fstream>
#include <dirent.h>
#include <algorithm>

#include "util/Undistort.h"
#include "IOWrapper/ImageRW.h"

#if HAS_ZIPLIB
	#include "zip.h"
#endif

#include <boost/thread.hpp>

using namespace prism_vo;

inline int getdir (std::string dir, std::vector<std::string> &files)
{
    DIR *dp;
    struct dirent *dirp;
    if((dp  = opendir(dir.c_str())) == NULL)
    {
        return -1;
    }

    while ((dirp = readdir(dp)) != NULL) {
    	std::string name = std::string(dirp->d_name);

    	if(name != "." && name != "..")
    		files.push_back(name);
    }
    closedir(dp);

    std::sort(files.begin(), files.end());

    if(dir.at( dir.length() - 1 ) != '/') dir = dir+"/";
	for(unsigned int i=0;i<files.size();i++)
	{
		if(files[i].at(0) != '/')
			files[i] = dir + files[i];
	}

    return files.size();
}


struct PrepImageItem
{
	int id;
	bool isQueud;
	ImageAndExposure* pt;

	inline PrepImageItem(int _id)
	{
		id=_id;
		isQueud = false;
		pt=0;
	}

	inline void release()
	{
		if(pt!=0) delete pt;
		pt=0;
	}
};


// What PRISM_VO_dataset needs from a frame source: ImageFolderReader (images and
// depth maps from disk) or LfDepthReader (raw light-field frames + RVF's
// lf-depth bundle).
class FrameReader
{
public:
	virtual ~FrameReader() {}
	virtual void setGlobalCalibration() = 0;
	virtual int getNumImages() = 0;
	virtual double getTimestamp(int id) = 0;
	virtual ImageAndExposure* getImage(int id, bool forceLoadDirectly=false) = 0;
	// Vector containing a single row with 256 values, mapping [0..255] to the respective irradiance value.
	virtual float* getPhotometricGamma() = 0;
};

// Contains image data and radial and tangential distortion.
class ImageFolderReader : public FrameReader
{
public:
	ImageFolderReader(std::string path, std::string pathDepth, std::string pathDepthVariance, std::string calibFile, std::string gammaFile, std::string vignetteFile)
	{
		this->path = path;
		this->pathDepth = pathDepth;
		this->pathDepthVariance = pathDepthVariance;
		this->calibfile = calibFile;

#if HAS_ZIPLIB
		ziparchive = 0;
		ziparchiveDepth = 0;
		ziparchiveDepthVariance = 0;
		databuffer = 0;
		databufferDepth = 0;
		databufferDepthVariance = 0;
#endif

		getImagesFromFolder(isZipped, ziparchive, path, files);
		if(useDepthData) getImagesFromFolder(isZippedDepth, ziparchiveDepth, pathDepth, filesDepth);
		if(useDepthVarianceData) getImagesFromFolder(isZippedDepthVariance, ziparchiveDepthVariance, pathDepthVariance, filesDepthVariance);

		// Determines coordinate correspondences to correct image distortion according to the model specified in the calibration file.
		undistort = Undistort::getUndistorterForFile(calibFile, gammaFile, vignetteFile);

		widthOrg = undistort->getOriginalSize()[0];
		heightOrg = undistort->getOriginalSize()[1];
		width=undistort->getSize()[0];
		height=undistort->getSize()[1];

		// load timestamps if possible.
		loadTimestamps();
		printf("ImageFolderReader: got %d files in %s!\n", (int)files.size(), path.c_str());

		if(useDepthData)
		{
			printf("ImageFolderReader: got %d files in %s!\n", (int)filesDepth.size(), pathDepth.c_str());
			if((int)files.size() != (int)filesDepth.size()) printf("Depth data does not correspond to the number of images!\n");
		}

		if(useDepthVarianceData)
		{
			printf("ImageFolderReader: got %d files in %s!\n", (int)filesDepthVariance.size(), pathDepthVariance.c_str());
			if((int)files.size() != (int)filesDepthVariance.size()) printf("Depth variance data does not correspond to the number of images!\n");
		}
	}

	~ImageFolderReader()
	{
#if HAS_ZIPLIB
		if(ziparchive!=0) zip_close(ziparchive);
		if(ziparchiveDepth!=0) zip_close(ziparchiveDepth);
		if(ziparchiveDepthVariance!=0) zip_close(ziparchiveDepthVariance);
		if(databuffer!=0) delete databuffer;
		if(databufferDepth!=0) delete databufferDepth;
		if(databufferDepthVariance!=0) delete databufferDepthVariance;
#endif

		delete undistort;
	};

	Eigen::VectorXf getOriginalCalib()
	{
		return undistort->getOriginalParameter().cast<float>();
	}

	Eigen::Vector2i getOriginalDimensions()
	{
		return  undistort->getOriginalSize();
	}

	void getCalibMono(Eigen::Matrix3f &K, int &w, int &h)
	{
		K = undistort->getK().cast<float>();
		w = undistort->getSize()[0];
		h = undistort->getSize()[1];
	}

	void getCalibPlenoptic(plenopticParams &plenParams)
	{
		plenParams = undistort->getPlenopticParameters();
	}

	void setGlobalCalibration() override
	{
		int w_out, h_out;
		Eigen::Matrix3f K;
		getCalibMono(K, w_out, h_out);
		plenopticParams plenParams;
		if(setting_use_plenoptic_model) getCalibPlenoptic(plenParams);
		setGlobalCalib(w_out, h_out, K);
		if(setting_use_plenoptic_model) setGlobalCalib(w_out, h_out, K, plenParams);
	}

	int getNumImages() override
	{
		return files.size();
	}

	double getTimestamp(int id) override
	{
		if(timestamps.size()==0) return id*0.1f;
		if(id >= (int)timestamps.size()) return 0;
		if(id < 0) return 0;
		return timestamps[id];
	}

	void prepImage(int id, bool as8U=false)
	{

	}

	MinimalImageB* getImageRaw(int id)
	{
		return getImageRaw_internal(id, isZipped, ziparchive, files, 0);
	}

	ImageAndExposure* getImage(int id, bool forceLoadDirectly=false) override
	{
		return getImage_internal(id, isZipped, ziparchive, files, isZippedDepth, ziparchiveDepth, filesDepth, isZippedDepthVariance, ziparchiveDepthVariance, filesDepthVariance, 0);
	}

	// Vector containing a single row with 256 values, mapping [0..255] to the respective irradiance value.
	float* getPhotometricGamma() override
	{
		if(undistort==0 || undistort->photometricUndist==0) return 0;
		return undistort->photometricUndist->getG();
	}


	// Undistorter. [0] always exists, [1-2] only when MT is enabled
	Undistort* undistort;

private:

	void getImagesFromFolder(bool& folderIsZipped, zip_t* &archive, std::string dir, std::vector<std::string> &files)
	{
		folderIsZipped = (dir.length()>4 && dir.substr(dir.length()-4) == ".zip");

		if(folderIsZipped)
		{
#if HAS_ZIPLIB
			int ziperror=0;
			archive = zip_open(dir.c_str(),  ZIP_RDONLY, &ziperror);
			if(ziperror!=0)
			{
				printf("ERROR %d reading archive %s!\n", ziperror, dir.c_str());
				exit(1);
			}

			files.clear();
			int numEntries = zip_get_num_entries(archive, 0);
			for(int k=0;k<numEntries;k++)
			{
				const char* name = zip_get_name(archive, k,  ZIP_FL_ENC_STRICT);
				std::string nstr = std::string(name);
				if(nstr == "." || nstr == "..") continue;
				files.push_back(name);
			}

			printf("got %d entries and %d files!\n", numEntries, (int)files.size());
			std::sort(files.begin(), files.end());
#else
			printf("ERROR: cannot read .zip archive, as compile without ziplib!\n");
			exit(1);
#endif
		}
		else
			getdir (dir, files);
	}

	MinimalImageB* getImageRaw_internal(int id, bool& folderIsZipped, zip_t* &archive, std::vector<std::string> &files, int unused)
	{
		if(!folderIsZipped)
		{
			// Change for zip file
			return IOWrap::readImageBW_8U(files[id]);
		}
		else
		{
#if HAS_ZIPLIB
			if(databuffer==0) databuffer = new char[widthOrg*heightOrg*6+10000];
			zip_file_t* fle = zip_fopen(archive, files[id].c_str(), 0);
			long readbytes = zip_fread(fle, databuffer, (long)widthOrg*heightOrg*6+10000);

			if(readbytes > (long)widthOrg*heightOrg*6)
			{
				printf("read %ld/%ld bytes for file %s. increase buffer!!\n", readbytes,(long)widthOrg*heightOrg*6+10000, files[id].c_str());
				delete[] databuffer;
				databuffer = new char[(long)widthOrg*heightOrg*30];
				fle = zip_fopen(archive, files[id].c_str(), 0);
				readbytes = zip_fread(fle, databuffer, (long)widthOrg*heightOrg*30+10000);

				if(readbytes > (long)widthOrg*heightOrg*30)
				{
					printf("buffer still to small (read %ld/%ld). abort.\n", readbytes,(long)widthOrg*heightOrg*30+10000);
					exit(1);
				}
			}

			return IOWrap::readStreamBW_8U(databuffer, readbytes);
#else
			printf("ERROR: cannot read .zip archive, as compile without ziplib!\n");
			exit(1);
#endif
		}
	}

	MinimalImageB3* getImageRawRGB_internal(int id, bool& folderIsZipped, zip_t* &archive, std::vector<std::string> &files, int unused)
	{
		if(!folderIsZipped)
		{
			// Read RGB image directly from folder
			return IOWrap::readImageRGB_8U(files[id]);
		}
		else
		{
#if HAS_ZIPLIB
			// Allocate buffer if not already allocated
			if(databuffer==0) databuffer = new char[widthOrg*heightOrg*6+10000]; // same size as grayscale buffer
			zip_file_t* fle = zip_fopen(archive, files[id].c_str(), 0);
			long readbytes = zip_fread(fle, databuffer, (long)widthOrg*heightOrg*6+10000);

			// If buffer too small, reallocate larger buffer
			if(readbytes > (long)widthOrg*heightOrg*6)
			{
				printf("read %ld/%ld bytes for file %s. increase buffer!!\n", readbytes,(long)widthOrg*heightOrg*6+10000, files[id].c_str());
				delete[] databuffer;
				databuffer = new char[(long)widthOrg*heightOrg*30];
				fle = zip_fopen(archive, files[id].c_str(), 0);
				readbytes = zip_fread(fle, databuffer, (long)widthOrg*heightOrg*30+10000);

				if(readbytes > (long)widthOrg*heightOrg*30)
				{
					printf("buffer still too small (read %ld/%ld). abort.\n", readbytes,(long)widthOrg*heightOrg*30+10000);
					exit(1);
				}
			}

			// Read RGB image from memory buffer
			return IOWrap::readStreamRGB_8U(databuffer, readbytes);
#else
			printf("ERROR: cannot read .zip archive, as compile without ziplib!\n");
			exit(1);
#endif
		}
	}

	MinimalImageB16* getImageDepthRaw_internal(int id, bool& folderIsZipped, zip_t* &archive, std::vector<std::string> &files, int unused)
	{
		if(!folderIsZipped)
		{
			// Change for zip file
			return IOWrap::readImageBW_16U(files[id]);
		}
		else
		{
#if HAS_ZIPLIB
			if(databufferDepth==0) databufferDepth = new unsigned short[widthOrg*heightOrg*6+10000];
			zip_file_t* fle = zip_fopen(archive, files[id].c_str(), 0);
			long readbytes = zip_fread(fle, databufferDepth, (long)widthOrg*heightOrg*6+10000);

			if(readbytes > (long)widthOrg*heightOrg*6)
			{
				printf("read %ld/%ld bytes for file %s. increase buffer!!\n", readbytes,(long)widthOrg*heightOrg*6+10000, files[id].c_str());
				delete[] databufferDepth;
				databufferDepth = new unsigned short[(long)widthOrg*heightOrg*30];
				fle = zip_fopen(archive, files[id].c_str(), 0);
				readbytes = zip_fread(fle, databufferDepth, (long)widthOrg*heightOrg*30+10000);

				if(readbytes > (long)widthOrg*heightOrg*30)
				{
					printf("buffer still to small (read %ld/%ld). abort.\n", readbytes,(long)widthOrg*heightOrg*30+10000);
					exit(1);
				}
			}

			return IOWrap::readStreamBW_16U(databufferDepth, readbytes);
#else
			printf("ERROR: cannot read .zip archive, as compile without ziplib!\n");
			exit(1);
#endif
		}
	}

	MinimalImageB16* getImageDepthVarianceRaw_internal(int id, bool& folderIsZipped, zip_t* &archive, std::vector<std::string> &files, int unused)
	{
		if(!folderIsZipped)
		{
			// Change for zip file
			return IOWrap::readImageBW_16U(files[id]);
		}
		else
		{
#if HAS_ZIPLIB
			if(databufferDepthVariance==0) databufferDepthVariance = new unsigned short[widthOrg*heightOrg*6+10000];
			zip_file_t* fle = zip_fopen(archive, files[id].c_str(), 0);
			long readbytes = zip_fread(fle, databufferDepthVariance, (long)widthOrg*heightOrg*6+10000);

			if(readbytes > (long)widthOrg*heightOrg*6)
			{
				printf("read %ld/%ld bytes for file %s. increase buffer!!\n", readbytes,(long)widthOrg*heightOrg*6+10000, files[id].c_str());
				delete[] databufferDepthVariance;
				databufferDepthVariance = new unsigned short[(long)widthOrg*heightOrg*30];
				fle = zip_fopen(archive, files[id].c_str(), 0);
				readbytes = zip_fread(fle, databufferDepthVariance, (long)widthOrg*heightOrg*30+10000);

				if(readbytes > (long)widthOrg*heightOrg*30)
				{
					printf("buffer still to small (read %ld/%ld). abort.\n", readbytes,(long)widthOrg*heightOrg*30+10000);
					exit(1);
				}
			}

			return IOWrap::readStreamBW_16U(databufferDepthVariance, readbytes);
#else
			printf("ERROR: cannot read .zip archive, as compile without ziplib!\n");
			exit(1);
#endif
		}
	}

	ImageAndExposure* getImage_internal(int id, bool& folderIsZipped, zip_t* &archive, std::vector<std::string> &files, bool& folderDepthIsZipped, zip_t* &archiveDepth, std::vector<std::string> &filesDepth, bool& folderDepthVarianceIsZipped, zip_t* &archiveDepthVariance, std::vector<std::string> &filesDepthVariance, int unused)
	{
		MinimalImageB* minimg = getImageRaw_internal(id, folderIsZipped, archive, files, 0);
		MinimalImageB3* minimgRGB = nullptr;
		if(useSaveOutputRGB)
		{
			minimgRGB = getImageRawRGB_internal(id, folderIsZipped, archive, files, 0);
		}
		MinimalImageB16* minimgDepth = nullptr;
		if(useDepthData)
		{
			minimgDepth = getImageDepthRaw_internal(id, folderDepthIsZipped, archiveDepth, filesDepth, 0);
		}
		MinimalImageB16* minimgDepthVariance = nullptr;
		if(useDepthVarianceData)
		{
			minimgDepthVariance = getImageDepthVarianceRaw_internal(id, folderDepthVarianceIsZipped, archiveDepthVariance, filesDepthVariance, 0);
		}
		ImageAndExposure* ret2 = undistort->undistort<unsigned char, unsigned short, unsigned short, Vec3b>(
				minimg,
				minimgDepth,
				minimgDepthVariance,
				minimgRGB,
				(exposures.size() == 0 ? 1.0f : exposures[id]),
				(timestamps.size() == 0 ? 0.0 : timestamps[id]));
		delete minimg;
		delete minimgRGB;
		delete minimgDepth;
		delete minimgDepthVariance;
		return ret2;
	}

	inline void loadTimestamps()
	{
		std::ifstream tr;
		std::string timesFile = path.substr(0,path.find_last_of('/')) + "/times.txt";
		tr.open(timesFile.c_str());
		while(!tr.eof() && tr.good())
		{
			std::string line;
			char buf[1000];
			tr.getline(buf, 1000);

			int id;
			double stamp;
			float exposure = 0;

			if(3 == sscanf(buf, "%d %lf %f", &id, &stamp, &exposure))
			{
				timestamps.push_back(stamp);
				exposures.push_back(exposure);
			}

			else if(2 == sscanf(buf, "%d %lf", &id, &stamp))
			{
				timestamps.push_back(stamp);
				exposures.push_back(exposure);
			}
		}
		tr.close();

		// Check if exposures are correct, (possibly skip)
		bool exposuresGood = ((int)exposures.size()==(int)getNumImages()) ;
		for(int i=0;i<(int)exposures.size();i++)
		{
			if(exposures[i] == 0)
			{
				// fix!
				float sum=0,num=0;
				if(i>0 && exposures[i-1] > 0) {sum += exposures[i-1]; num++;}
				if(i+1<(int)exposures.size() && exposures[i+1] > 0) {sum += exposures[i+1]; num++;}

				if(num>0)
					exposures[i] = sum/num;
			}

			if(exposures[i] == 0) exposuresGood=false;
		}

		if((int)getNumImages() != (int)timestamps.size())
		{
			printf("set timestamps and exposures to zero!\n");
			exposures.clear();
			timestamps.clear();
		}

		if((int)getNumImages() != (int)exposures.size() || !exposuresGood)
		{
			printf("set EXPOSURES to zero!\n");
			exposures.clear();
		}

		printf("got %d images and %d timestamps and %d exposures.!\n", (int)getNumImages(), (int)timestamps.size(), (int)exposures.size());
	}

	std::vector<ImageAndExposure*> preloadedImages;
	std::vector<std::string> files;
	std::vector<std::string> filesDepth;
	std::vector<std::string> filesDepthVariance;
	std::vector<double> timestamps;
	std::vector<float> exposures;

	int width, height;
	int widthOrg, heightOrg;

	std::string path;
	std::string pathDepth;
	std::string pathDepthVariance;
	std::string calibfile;

	bool isZipped;
	bool isZippedDepth;
	bool isZippedDepthVariance;

#if HAS_ZIPLIB
	zip_t* ziparchive;
	zip_t* ziparchiveDepth;
	zip_t* ziparchiveDepthVariance;
	char* databuffer;
	unsigned short* databufferDepth;
	unsigned short* databufferDepthVariance;
#endif
};
