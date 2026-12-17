/**
* @brief Functions for the display of images.
 *
 * @project PRISM-VO
 * @authors Aymeric Fleith, Julian Zirbel, Daniel Cremers, Niclas Zeller
 * @date 2026
 * @file ImageDisplay_dummy.cpp
 * @license GNU General Public License Version 3 (GPLv3)
 *
 * @copyright 2026 Technical University of Munich / Karlsruhe University of Applied Sciences
 */

#include "IOWrapper/ImageDisplay.h"

namespace prism_vo
{

namespace IOWrap
{
void displayImage(const char* windowName, const MinimalImageB* img, bool autoSize) {};
void displayImage(const char* windowName, const MinimalImageB3* img, bool autoSize) {};
void displayImage(const char* windowName, const MinimalImageF* img, bool autoSize) {};
void displayImage(const char* windowName, const MinimalImageF3* img, bool autoSize) {};
void displayImage(const char* windowName, const MinimalImageB16* img, bool autoSize) {};


void displayImageStitch(const char* windowName, const std::vector<MinimalImageB*> images, int cc, int rc) {};
void displayImageStitch(const char* windowName, const std::vector<MinimalImageB3*> images, int cc, int rc) {};
void displayImageStitch(const char* windowName, const std::vector<MinimalImageF*> images, int cc, int rc) {};
void displayImageStitch(const char* windowName, const std::vector<MinimalImageF3*> images, int cc, int rc) {};

int waitKey(int milliseconds) {return 0;};
void closeAllWindows() {};

}

}
