/**
* @brief Functions to read and write images.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file ImageRW.h
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#pragma once

#include "util/NumType.h"
#include "util/MinimalImage.h"

namespace prism_vo
{
namespace IOWrap
{

MinimalImageB* readImageBW_8U(std::string filename);
MinimalImageB3* readImageRGB_8U(std::string filename);
MinimalImage<unsigned short>* readImageBW_16U(std::string filename);

MinimalImageB* readStreamBW_8U(char* data, int numBytes);
MinimalImageB3* readStreamRGB_8U(char* data, int numBytes);
MinimalImageB16* readStreamBW_16U(unsigned short* data, int numBytes);

void writeImage(std::string filename, MinimalImageB* img);
void writeImage(std::string filename, MinimalImageB3* img);
void writeImage(std::string filename, MinimalImageF* img);
void writeImage(std::string filename, MinimalImageF3* img);

}

}
