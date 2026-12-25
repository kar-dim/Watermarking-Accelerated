#pragma once

#include "buffer.hpp"
#include "ImageFileBuffer.hpp"
#include "include/WatermarkCore.hpp"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

/*!
 *  \brief  Helper functions dealing with GPU/Eigen types and image loading/saving (internal)
 *  \author Dimitris Karatzas
 */
namespace InternalUtils {
// "reuse" is an image that is no longer needed, new buffers cost thousands of page faults
WatermarkCore::PreloadedHandle preloadImageSerial(const std::string& imagePath, bool lumaOnly = false, WatermarkCore::PreloadedHandle reuse = {});
// binds the image and leaves the previous image of the session in "image"
void exchangePreloadedImage(WatermarkCore::ImageSession* session, const WatermarkCore::PreloadedHandle& image);
// detection needs only the luma, "lumaOnly" leaves the RGB planes empty
ImageFileBuffer loadImage(const std::string& imageFile, bool captureOriginal = false, bool parallel = true, bool lumaOnly = false, ImageFileBuffer reuse = {});
void saveImageAtomic(const std::string& imagePath, const std::string& suffix, const ImageOutputBuffer& watermark, const std::vector<uint8_t>& alphaChannel);
// "deviceDone" runs once the pixels left the GPU and may release "watermark"
void saveImage(const std::string& imagePath, const std::string& suffix, const ImageOutputBuffer& watermark, const std::vector<uint8_t>& alphaChannel, const std::function<void()>& deviceDone = {});
ImageBuffer castToFloatGray(const ImageOutputBuffer& buffer, const bool isRGB);
// images loading at once in ImagePrefetcher, also the nvJPEG decoders
int batchLoadThreads();
} // namespace InternalUtils
