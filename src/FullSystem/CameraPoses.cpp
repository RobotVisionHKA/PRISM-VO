/**
* @brief Definition of the class CameraPoses.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file CameraPoses.cpp
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#include "CameraPoses.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace prism_vo
{
	CameraPoses::CameraPoses(const std::string& filename)
	{
		loadFromFile(filename);
	}

	bool CameraPoses::hasPose(int id) const
	{
		return poses_.find(id) != poses_.end();
	}

	void CameraPoses::loadFromFile(const std::string& filename)
	{
		std::ifstream file(filename);
		if (!file.is_open())
			throw std::runtime_error("Cannot open pose file: " + filename);

		std::string line;
		while (std::getline(file, line))
		{
			std::istringstream iss(line);

			std::string idStr;
			iss >> idStr;               // Read id as string
			int id = std::stoi(idStr);  // Convert

			Eigen::Matrix4d T;
			for (int r = 0; r < 4; ++r)
				for (int c = 0; c < 4; ++c)
				{
					std::string valueStr;
					iss >> valueStr;            // Read as string
					T(r, c) = std::stod(valueStr); // Convert
				}

			Eigen::Matrix3d R = T.block<3,3>(0,0);
			Eigen::Vector3d t = T.block<3,1>(0,3);

			poses_.emplace(id, Sophus::SE3d(R, t));
		}
	}

	Sophus::SE3d CameraPoses::relativePose(int idA, int idB) const
	{
		if (!hasPose(idA) || !hasPose(idB))
			throw std::runtime_error("Requested image ID does not exist");

		const Sophus::SE3d& Tcw_A = getPose(idA);
		const Sophus::SE3d& Tcw_B = getPose(idB);

		// Transform from camera A to camera B
		return Tcw_B * Tcw_A.inverse();
	}

	const Sophus::SE3d& CameraPoses::getPose(int id) const
	{
		auto it = poses_.find(id);
		if (it == poses_.end())
			throw std::runtime_error("Requested image ID does not exist");

		return it->second;
	}
}
