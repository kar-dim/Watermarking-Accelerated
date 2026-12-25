#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <string>

// CImg is only declared, its header is slow to compile and includes windows.h
namespace cimg_library {
template <typename T>
struct CImg;
} // namespace cimg_library
using Gray8BufferIO = cimg_library::CImg<uint8_t>;

/*!
 *  \brief  Decoders that check the image size before they allocate, and the image properties CImg does not report
 *  \author Dimitris Karatzas
 */
namespace ImageDecoders {
// takes a decoded image in strips that stay in the CPU cache instead of one large image
struct StripReceiver {
    // stored size and EXIF orientation, false asks for the whole image
    std::function<bool(int width, int height, int channels, int orientation)> start;
    // the planes of the strip are as tall as the strip image, "rows" of them are filled
    std::function<void(const Gray8BufferIO& strip, int firstRow, int rows)> next;
};

// 8-bit PNG as stored, palettes as RGB and transparency as an alpha channel, "orientation" receives its EXIF orientation (1-8)
// empty when the receiver took the image
Gray8BufferIO loadPng(const std::string& imageFile, int& orientation, const StripReceiver* receiver = nullptr);

// grayscale or RGB JPEG as stored, "orientation" is only passed to the receiver
Gray8BufferIO loadJpeg(const std::string& imageFile, int orientation = 1, const StripReceiver* receiver = nullptr);

// BMP without RLE compression as RGB, short palettes and bit masks included
Gray8BufferIO loadBmp(const std::string& imageFile);

// the first page of a TIFF as stored, "orientation" receives its tag (1-8)
Gray8BufferIO loadTiff(const std::string& imageFile, int& orientation);

// EXIF orientation (1-8) of a WebP file, 1 when it has none
int webpOrientation(std::istream& file);

// pixels of a PNG, JPEG or BMP according to its header, 0 when unknown
size_t pixelCount(const std::string& imageFile);

// true for a JPEG with RGB components instead of YCbCr, the same rules as libjpeg
bool jpegStoresRgb(const uint8_t* jpeg, size_t size);
} // namespace ImageDecoders
