/**
* @brief Declaration of the class CameraPoses.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file CameraPoses.h
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#pragma once

#include <Eigen/Core>
#include <sophus/se3.hpp>

#include <unordered_map>
#include <string>

namespace prism_vo
{

class CameraPoses
{
public:
	/// Load poses from text file
	explicit CameraPoses(const std::string& filename);

	/// Return transform from image idA to image idB (camera A to camera B)
	Sophus::SE3d relativePose(int idA, int idB) const;

	/// World to camera pose of a given image
	const Sophus::SE3d& getPose(int id) const;

	/// Check if an image ID exists
	bool hasPose(int id) const;

private:
	void loadFromFile(const std::string& filename);

	std::unordered_map<int, Sophus::SE3d> poses_; // World to camera
};

}
