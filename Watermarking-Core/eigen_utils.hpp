#pragma once
#include "buffer.hpp"
#include "eigen_rgb_array.hpp"
#include <cstdint>

// CImg is only declared to avoid including the whole CImg header here
namespace cimg_library {
template <typename T>
struct CImg;
} // namespace cimg_library
using Gray8BufferIO = cimg_library::CImg<uint8_t>;

/*!
 *  \brief  Utility functions for Eigen operations
 *  \author Dimitris Karatzas
 */
namespace eigen_utils {
// rows of a column-major plane -> row-major
void eigenToRows(const Gray8Buffer& plane, int firstRow, int rowCount, uint8_t* destination);
ImageBuffer cimgToEigenGray(const Gray8BufferIO& grayImage, bool parallel = true, int orientation = 1);
// writes the first "stripRows" rows of a planar RGB strip to the image row "firstRow" and below, "rgb" may be null
void rgbStripToEigen(const Gray8BufferIO& strip, int firstRow, int stripRows, int imageRows, EigenArrayU8RGB* rgb, Eigen::ArrayXXf& gray, int orientation, bool parallel);
ImageBuffer u8RgbToFloatGray(const EigenArrayU8RGB& rgb, bool parallel = true);
ImageBuffer u8GrayToFloat(const Gray8Buffer& gray, bool parallel = true);
void pitchedRowMajorU8ToColMajorFloat(const uint8_t* source, int rows, int cols, int srcPitch, float* destination, bool parallel = true);
void setThreadsToPhysicalCores();
// waiting OpenMP threads spin for by default and take the cores from the image and video codecs!
class ShortThreadWait {
  public:
    ShortThreadWait();
    ~ShortThreadWait();
    ShortThreadWait(const ShortThreadWait&) = delete;
    ShortThreadWait& operator=(const ShortThreadWait&) = delete;

  private:
    int previousMs;
};
inline EigenArrayU8RGB makeEigenRGBu8(int rows, int cols) { return {Gray8Buffer(rows, cols), Gray8Buffer(rows, cols), Gray8Buffer(rows, cols)}; }
} // namespace eigen_utils
