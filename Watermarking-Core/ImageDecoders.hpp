#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>

// CImg is only declared, its header is slow to compile and includes windows.h
namespace cimg_library {
template <typename T>
struct CImg;
} // namespace cimg_library
using Gray8BufferIO = cimg_library::CImg<uint8_t>;

/*!
 *  \brief  BMP and TIFF decoders for the layouts CImg misreads, and the image properties it does not report
 *  \author Dimitris Karatzas
 */
namespace ImageDecoders {
// BMP without RLE compression as RGB, short palettes and bit masks included
Gray8BufferIO loadBmp(const std::string& imageFile);

// the first page of a TIFF as stored, "orientation" receives its tag (1-8)
Gray8BufferIO loadTiff(const std::string& imageFile, int& orientation);

// EXIF orientation (1-8) of a PNG or WebP file, 1 when it has none
int pngOrientation(std::istream& file);
int webpOrientation(std::istream& file);

// true for a JPEG with RGB components instead of YCbCr, the same rules as libjpeg
bool jpegStoresRgb(const uint8_t* jpeg, size_t size);
} // namespace ImageDecoders
