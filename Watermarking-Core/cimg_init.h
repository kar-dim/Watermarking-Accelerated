#pragma once
#define cimg_display 0 // disable display features to save build time and binary size
#define cimg_verbosity 0
#define cimg_no_system_calls
#define cimg_use_png
#define cimg_use_jpeg
#define cimg_use_openmp
#define cimg_use_webp
#define cimg_use_tiff
// CImg reads some file headers itself, same limit as InternalUtils::checkedElements for 8-bit pixels
#define cimg_max_buf_size ((cimg_ulong)1 << 31)
#include <CImg.h>
#include <cstdint>

/*!
 *  \brief  CImg configuration, codec flags, and Gray8BufferIO image type alias
 *  \author Dimitris Karatzas
 */
// the 8-bit image of the loaders and savers (planar, row-major)
using Gray8BufferIO = cimg_library::CImg<uint8_t>;
